"""Keep track of where the robot is while it moves (dead reckoning).

Positions come from what each move actually did (the wheel rotation counts in
the MoveResult), not from what it was asked to do, so a move cut short by a
wall or the ultrasonic is mapped correctly. When the robot has a working gyro,
heading changes come from the gyro, which doesn't suffer from wheel slip.

World frame: the robot starts at (0, 0) facing +y. x is to the right of the
start direction. Heading is in degrees, 0 = +y, positive = clockwise (right),
the same convention as `Brick.turn`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..brick import Brick, BrickError, MissingDevice, MoveResult


@dataclass
class Pose:
    x_mm: float = 0.0
    y_mm: float = 0.0
    heading_deg: float = 0.0

    def ahead(self, forward_mm: float, right_mm: float = 0.0) -> tuple[float, float]:
        """World point `forward_mm` in front of and `right_mm` to the right of this pose."""
        h = math.radians(self.heading_deg)
        return (
            self.x_mm + forward_mm * math.sin(h) + right_mm * math.cos(h),
            self.y_mm + forward_mm * math.cos(h) - right_mm * math.sin(h),
        )


@dataclass
class Mark:
    x_mm: float
    y_mm: float
    kind: str  # "obstacle" (ultrasonic) or "brick" (camera)


@dataclass
class Tracker:
    """Wraps a Brick: call drive()/turn() on the tracker and it updates the map."""

    brick: Brick
    use_gyro: bool | None = None  # None = use it if the robot has one that answers
    log_path: Path | None = None
    scan_after_moves: bool = True  # read the ultrasonic after every move
    max_scan_mm: float = 1500.0  # ignore ultrasonic echoes further than this
    # If the gyro and the wheels disagree by more than this in one move, the gyro
    # reading is treated as a glitch (or a gyro mounted upside down) and ignored.
    gyro_sanity_deg: float = 45.0
    gyro_rejects: int = 0
    # The gyro reading lags the robot by a moment after a move (a 6.4 deg turn read
    # 4 deg, then 6). Read it until two readings this far apart agree.
    gyro_settle_s: float = 0.08
    gyro_settle_tries: int = 8
    pose: Pose = field(default_factory=Pose)
    path: list[Pose] = field(default_factory=list)
    marks: list[Mark] = field(default_factory=list)

    def __post_init__(self):
        if self.use_gyro is None:
            self.use_gyro = self._gyro_works()
        self._gyro_start = self._read_gyro() if self.use_gyro else 0.0
        self.path.append(Pose(**asdict(self.pose)))
        self._log("start", gyro=self.use_gyro)

    # --- moves --------------------------------------------------------------
    def drive(self, distance_mm: float, speed: int = 30) -> MoveResult:
        return self._move(lambda: self.brick.drive(distance_mm, speed), "drive", distance_mm)

    def turn(self, degrees: float, speed: int = 20, correct_beyond: float | None = None,
             max_corrections: int = 2) -> MoveResult:
        """Turn on the spot. With `correct_beyond` and a working gyro, follow up with
        small turns while the settled gyro says the robot is still more than that
        many degrees from where it was asked to face (wheels slipping on a soft or
        slick floor). Returns the last move's result."""
        target = self.pose.heading_deg + degrees
        result = self._move(lambda: self.brick.turn(degrees, speed), "turn", degrees)
        if correct_beyond is None or not self.use_gyro:
            return result
        for _ in range(max_corrections):
            error = target - self.pose.heading_deg
            if abs(error) <= correct_beyond or result.stalled:
                break
            limit = self.brick.config.max_turn_deg
            error = max(-limit, min(limit, error))
            result = self._move(lambda: self.brick.turn(error, speed), "turn_correction", error)
        return result

    def _move(self, do, kind: str, amount: float) -> MoveResult:
        result = do()
        self.apply(result, self._gyro_heading())
        self._log(kind, asked=amount, result=result.summary())
        if self.scan_after_moves:
            self.scan()
        return result

    def apply(self, result: MoveResult, gyro_heading: float | None = None) -> Pose:
        """Update the pose from what a move did. `gyro_heading` (absolute, since the
        tracker started) replaces the wheel-based heading when given."""
        cfg = self.brick.config
        left = result.motor_degrees.get(cfg.left_motor, 0)
        right = result.motor_degrees.get(cfg.right_motor, 0)
        forward_mm = (left + right) / 2 / 360 * cfg.wheel_circumference_mm
        wheel_heading = self.pose.heading_deg + (left - right) / 2 * cfg.wheel_diameter_mm / cfg.axle_track_mm
        new_heading = wheel_heading
        if gyro_heading is not None:
            if abs(gyro_heading - wheel_heading) <= self.gyro_sanity_deg:
                new_heading = gyro_heading
            else:
                self.gyro_rejects += 1
                self._log("gyro_rejected", gyro=gyro_heading, wheels=wheel_heading)
        # Move along the average of the old and new headings (exact for pure
        # drives and pure turns, close enough for anything in between).
        mid = Pose(self.pose.x_mm, self.pose.y_mm, (self.pose.heading_deg + new_heading) / 2)
        x, y = mid.ahead(forward_mm)
        self.pose = Pose(x, y, new_heading)
        self.path.append(Pose(**asdict(self.pose)))
        return self.pose

    # --- sensing ------------------------------------------------------------
    def scan(self) -> float | None:
        """Read the ultrasonic and mark whatever it sees ahead on the map."""
        if self.brick.config.ultrasonic_port is None:
            return None
        try:
            ahead = self.brick.distance_mm()
        except BrickError:
            return None
        if ahead is not None and ahead <= self.max_scan_mm:
            self.add_mark(ahead, 0.0, "obstacle")
        return ahead

    def add_mark(self, forward_mm: float, right_mm: float, kind: str) -> Mark:
        """Mark something seen relative to the robot (e.g. the brick from the camera)."""
        x, y = self.pose.ahead(forward_mm, right_mm)
        mark = Mark(x, y, kind)
        self.marks.append(mark)
        self._log("mark", **asdict(mark))
        return mark

    def distance_travelled_mm(self) -> float:
        return sum(math.dist((a.x_mm, a.y_mm), (b.x_mm, b.y_mm)) for a, b in zip(self.path, self.path[1:]))

    # --- helpers ------------------------------------------------------------
    def _gyro_works(self) -> bool:
        if self.brick.config.gyro_port is None:
            return False
        try:
            self.brick.heading()
            return True
        except (MissingDevice, BrickError):
            return False

    def _read_gyro(self) -> float:
        return self.brick.heading()

    def _gyro_heading(self) -> float | None:
        if not self.use_gyro:
            return None
        try:
            reading = self._read_gyro()
            for _ in range(self.gyro_settle_tries):
                if self.gyro_settle_s:
                    time.sleep(self.gyro_settle_s)
                previous, reading = reading, self._read_gyro()
                if abs(reading - previous) < 0.5:
                    break
            return reading - self._gyro_start
        except BrickError:
            return None  # fall back to the wheels for this move

    def _log(self, event: str, **data) -> None:
        if self.log_path is None:
            return
        entry = {"t": round(time.time(), 3), "event": event, "pose": asdict(self.pose)} | data
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
