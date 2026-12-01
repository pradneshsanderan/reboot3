"""The interface every brick backend implements.

The agent, MCP server and studio only ever talk to `Brick`, so backends (stock
firmware today, Pybricks or a simulator later) can be swapped without touching them.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RobotConfig:
    """How the robot is built and wired. Defaults match the EV3 Education
    Robot Educator driving base. A port set to None means nothing is fitted there.
    `RobotConfig.from_ports()` builds one from what the brick reports is plugged in."""

    left_motor: str = "B"
    right_motor: str = "C"
    arm_motor: str | None = "A"
    touch_port: int | None = 1
    gyro_port: int | None = 2
    colour_port: int | None = 3
    ultrasonic_port: int | None = 4
    # Effective values, calibrated on the real robot (2026-12-02): a 500 mm drive
    # went 610 mm with 56 mm; with 104 mm, a 360 deg spin measured 346 deg and
    # 90 deg turns measured ~86 deg (gyro, freshly calibrated).
    wheel_diameter_mm: float = 68.0
    axle_track_mm: float = 108.0  # effective distance between the wheels' contact points

    # Safety limits
    max_speed: int = 60  # percent of motor max
    max_drive_mm: float = 1500.0  # longest single drive command
    max_turn_deg: float = 360.0  # largest single turn command
    max_arm_deg: float = 720.0
    low_battery_volts: float = 7.0
    # Forward drives stop this far short of anything the ultrasonic sensor sees.
    min_clearance_mm: float = 100.0

    @classmethod
    def from_ports(cls, ports: dict[str, str], **overrides) -> "RobotConfig":
        """Work out the wiring from `Brick.ports()` output.

        The two large motors drive the wheels, the lower-lettered one on the left
        (true for the Robot Educator base, B/C, and for A/B builds). A medium motor
        is the arm. Sensors are matched by type; a sensor the brick can't identify
        counts as missing. Anything in `overrides` wins.
        """
        large = sorted(p for p in "ABCD" if ports.get(p) == "large motor")
        if len(large) != 2:
            raise ValueError(f"expected two large motors for the wheels, found {large or 'none'}")
        medium = [p for p in "ABCD" if ports.get(p) == "medium motor"]

        def sensor(kind: str) -> int | None:
            found = [n for n in (1, 2, 3, 4) if ports.get(str(n)) == kind]
            return found[0] if found else None

        values = dict(
            left_motor=large[0],
            right_motor=large[1],
            arm_motor=medium[0] if medium else None,
            touch_port=sensor("touch sensor"),
            gyro_port=sensor("gyro sensor"),
            colour_port=sensor("colour sensor"),
            ultrasonic_port=sensor("ultrasonic sensor"),
        )
        values.update(overrides)
        return cls(**values)

    def describe(self) -> str:
        parts = [f"wheels {self.left_motor} (left) + {self.right_motor} (right)"]
        for name, port in [("arm", self.arm_motor), ("touch", self.touch_port),
                           ("gyro", self.gyro_port), ("colour", self.colour_port),
                           ("ultrasonic", self.ultrasonic_port)]:
            parts.append(f"{name} {port if port is not None else '-'}")
        return ", ".join(parts)

    @property
    def wheel_circumference_mm(self) -> float:
        return math.pi * self.wheel_diameter_mm

    def wheel_degrees_for_distance(self, mm: float) -> int:
        return round(mm / self.wheel_circumference_mm * 360)

    def wheel_degrees_for_turn(self, robot_degrees: float) -> int:
        """Wheel rotation needed for the robot to spin `robot_degrees` on the spot."""
        return round(robot_degrees * self.axle_track_mm / self.wheel_diameter_mm)


@dataclass
class MoveResult:
    """What actually happened when the robot was asked to move."""

    completed: bool  # finished the full move
    stalled: bool = False  # a motor was blocked (e.g. hit a wall, gripper closed on something)
    timed_out: bool = False
    blocked: bool = False  # cut short (or not started) because something was too close ahead
    obstacle_mm: float | None = None  # what the ultrasonic saw ahead when it blocked the move
    motor_degrees: dict[str, int] = field(default_factory=dict)  # degrees each motor turned
    seconds: float = 0.0

    def summary(self) -> str:
        if self.completed:
            status = "completed"
        elif self.blocked:
            ahead = f" {self.obstacle_mm:.0f} mm ahead" if self.obstacle_mm is not None else ""
            status = f"stopped short: something{ahead}"
        elif self.stalled:
            status = "stopped early: a motor stalled"
        elif self.timed_out:
            status = "stopped early: timed out"
        else:
            status = "stopped early"
        moved = ", ".join(f"{p}={d}deg" for p, d in self.motor_degrees.items())
        return f"{status} in {self.seconds:.1f}s ({moved})"


class SafetyError(ValueError):
    """A command was refused because it breaks a safety limit."""


class MissingDevice(LookupError):
    """The robot has no motor or sensor of the kind a call needs."""


class Brick(ABC):
    """A robot built from one EV3 brick.

    Movement calls block until the move finishes, stalls or times out, and always
    leave the motors stopped. Sign conventions: positive distance drives forward,
    positive turn degrees turn right (clockwise seen from above).
    """

    def __init__(self, config: RobotConfig | None = None):
        self.config = config or RobotConfig()

    # --- movement -----------------------------------------------------------
    @abstractmethod
    def drive(self, distance_mm: float, speed: int = 30) -> MoveResult: ...

    @abstractmethod
    def turn(self, degrees: float, speed: int = 20) -> MoveResult: ...

    @abstractmethod
    def move_arm(self, degrees: float, speed: int = 30) -> MoveResult: ...

    @abstractmethod
    def stop(self) -> None:
        """Stop every motor immediately."""

    # --- sensors ------------------------------------------------------------
    @abstractmethod
    def colour(self) -> str:
        """Colour under the colour sensor: none, black, blue, green, yellow, red, white, brown."""

    @abstractmethod
    def reflected_light(self) -> int:
        """Reflected light intensity, 0-100."""

    @abstractmethod
    def heading(self) -> float:
        """Gyro heading in degrees since the last reset_heading(), positive = turned right."""

    @abstractmethod
    def reset_heading(self) -> None: ...

    @abstractmethod
    def is_pressed(self) -> bool: ...

    @abstractmethod
    def distance_mm(self) -> float | None:
        """Distance to whatever the ultrasonic sensor sees ahead, or None if nothing
        is in range."""

    @abstractmethod
    def battery_volts(self) -> float: ...

    @abstractmethod
    def ports(self) -> dict[str, str]:
        """What is plugged into each port, e.g. {"A": "medium motor", "1": "touch sensor"}."""

    def close(self) -> None:
        """Release the connection. Motors are stopped first."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- shared safety checks ----------------------------------------------
    def _check_speed(self, speed: int) -> int:
        if not 0 < speed <= 100:
            raise SafetyError(f"speed must be 1-100, got {speed}")
        return min(speed, self.config.max_speed)

    def _check_limit(self, value: float, limit: float, what: str) -> None:
        if abs(value) > limit:
            raise SafetyError(f"{what} {value} is over the limit of {limit} per command")

    @staticmethod
    def _require(port, what: str):
        if port is None:
            raise MissingDevice(f"this robot has no {what}")
        return port

    def _room_ahead(self, distance_mm: float) -> tuple[float, float | None]:
        """How far a drive may go before getting within min_clearance_mm of an
        obstacle, plus the distance the ultrasonic read (None if not checked or
        nothing in range). Reverse drives and robots without the sensor are not limited."""
        if distance_mm <= 0 or self.config.ultrasonic_port is None:
            return distance_mm, None
        ahead = self.distance_mm()
        if ahead is None:
            return distance_mm, None
        return min(distance_mm, max(ahead - self.config.min_clearance_mm, 0.0)), ahead
