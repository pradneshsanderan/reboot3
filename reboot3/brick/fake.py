"""A simulated robot for tests and for developing without the brick switched on.

It tracks position and heading on a flat floor. Tests can set what the colour
sensor sees, press the touch sensor, put a wall ahead (the ultrasonic sees it and
driving into it stalls), or make turns slip the way wheels do on a smooth floor.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .base import Brick, MoveResult, RobotConfig


@dataclass
class FakeWorld:
    x_mm: float = 0.0
    y_mm: float = 0.0
    heading_deg: float = 0.0  # 0 = facing +y, positive = clockwise
    arm_deg: float = 0.0
    colour: str = "none"
    reflected: int = 0
    pressed: bool = False
    volts: float = 8.0
    # A straight wall across the floor this far (mm) in front of the start, at
    # right angles to the start direction. The ultrasonic sees it when facing it,
    # and driving into it stalls the robot. None = open floor.
    wall_after_mm: float | None = None
    # The arm stalls past this angle, like a gripper closing on a brick.
    arm_limit_deg: float | None = None
    # The robot really turns this many times what it was asked (wheels slipping).
    # The wheel counts still report the commanded turn; the gyro sees the real one.
    turn_slip: float = 1.0
    # Random slip on top of that, as a fraction (0.03 = each turn or drive is off
    # by ~3%). The wheel counts still report the commanded move.
    turn_sd: float = 0.0
    drive_sd: float = 0.0
    rng: random.Random = field(default_factory=random.Random, repr=False)
    log: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.wall_y_mm = None if self.wall_after_mm is None else self.y_mm + self.wall_after_mm

    def wall_ahead_mm(self, max_angle_deg: float = 60.0) -> float | None:
        """Distance to the wall along the current heading, or None if not facing it
        (an ultrasonic misses walls hit at a glancing angle)."""
        if self.wall_y_mm is None:
            return None
        c = math.cos(math.radians(self.heading_deg))
        if c < math.cos(math.radians(max_angle_deg)):
            return None
        return max((self.wall_y_mm - self.y_mm) / c, 0.0)


class FakeBrick(Brick):
    def __init__(self, config: RobotConfig | None = None, world: FakeWorld | None = None):
        super().__init__(config)
        self.world = world or FakeWorld()
        self._heading_offset = 0.0

    def drive(self, distance_mm: float, speed: int = 30) -> MoveResult:
        self._check_limit(distance_mm, self.config.max_drive_mm, "drive distance (mm)")
        self._check_speed(speed)
        w = self.world
        allowed, ahead = self._room_ahead(distance_mm)
        blocked = allowed < distance_mm
        travel, stalled = allowed, False
        wall = w.wall_ahead_mm(max_angle_deg=89.9)
        if travel > 0 and wall is not None and travel > wall:
            travel, stalled = wall, True
        real = travel * (1 + w.rng.gauss(0, w.drive_sd)) if w.drive_sd else travel
        rad = math.radians(w.heading_deg)
        w.x_mm += real * math.sin(rad)
        w.y_mm += real * math.cos(rad)
        w.log.append(f"drive {distance_mm:g}")
        deg = self.config.wheel_degrees_for_distance(travel)
        return MoveResult(
            completed=not (stalled or blocked),
            stalled=stalled,
            blocked=blocked and not stalled,
            obstacle_mm=ahead if blocked else None,
            motor_degrees={self.config.left_motor: deg, self.config.right_motor: deg},
        )

    def turn(self, degrees: float, speed: int = 20) -> MoveResult:
        self._check_limit(degrees, self.config.max_turn_deg, "turn (degrees)")
        self._check_speed(speed)
        w = self.world
        slip = w.turn_slip * (1 + w.rng.gauss(0, w.turn_sd)) if w.turn_sd else w.turn_slip
        w.heading_deg += degrees * slip
        self.world.log.append(f"turn {degrees:g}")
        deg = self.config.wheel_degrees_for_turn(degrees)
        return MoveResult(
            completed=True,
            motor_degrees={self.config.left_motor: deg, self.config.right_motor: -deg},
        )

    def move_arm(self, degrees: float, speed: int = 30) -> MoveResult:
        self._check_limit(degrees, self.config.max_arm_deg, "arm move (degrees)")
        self._check_speed(speed)
        port = self._require(self.config.arm_motor, "arm motor")
        w = self.world
        target, stalled = w.arm_deg + degrees, False
        if w.arm_limit_deg is not None and degrees > 0 and target > w.arm_limit_deg:
            target, stalled = max(w.arm_limit_deg, w.arm_deg), True
        moved = round(target - w.arm_deg)
        w.arm_deg = target
        w.log.append(f"arm {degrees:g}")
        return MoveResult(completed=not stalled, stalled=stalled, motor_degrees={port: moved})

    def stop(self) -> None:
        self.world.log.append("stop")

    def colour(self) -> str:
        self._require(self.config.colour_port, "colour sensor")
        return self.world.colour

    def reflected_light(self) -> int:
        self._require(self.config.colour_port, "colour sensor")
        return self.world.reflected

    def heading(self) -> float:
        self._require(self.config.gyro_port, "gyro sensor")
        return self.world.heading_deg - self._heading_offset

    def reset_heading(self) -> None:
        self._require(self.config.gyro_port, "gyro sensor")
        self._heading_offset = self.world.heading_deg

    def is_pressed(self) -> bool:
        self._require(self.config.touch_port, "touch sensor")
        return self.world.pressed

    def distance_mm(self) -> float | None:
        self._require(self.config.ultrasonic_port, "ultrasonic sensor")
        wall = self.world.wall_ahead_mm()
        return wall if wall is not None and wall < 2500 else None

    def battery_volts(self) -> float:
        return self.world.volts

    def ports(self) -> dict[str, str]:
        c = self.config
        result = {name: "empty" for name in "ABCD"} | {str(n): "empty" for n in (1, 2, 3, 4)}
        result[c.left_motor] = result[c.right_motor] = "large motor"
        if c.arm_motor is not None:
            result[c.arm_motor] = "medium motor"
        for port, kind in [(c.touch_port, "touch sensor"), (c.gyro_port, "gyro sensor"),
                           (c.colour_port, "colour sensor"), (c.ultrasonic_port, "ultrasonic sensor")]:
            if port is not None:
                result[str(port)] = kind
        return result
