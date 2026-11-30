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
    Robot Educator driving base."""

    left_motor: str = "B"
    right_motor: str = "C"
    arm_motor: str = "A"
    touch_port: int = 1
    gyro_port: int = 2
    colour_port: int = 3
    wheel_diameter_mm: float = 56.0
    axle_track_mm: float = 114.0  # distance between the wheels' contact points

    # Safety limits
    max_speed: int = 60  # percent of motor max
    max_drive_mm: float = 1500.0  # longest single drive command
    max_turn_deg: float = 360.0  # largest single turn command
    max_arm_deg: float = 720.0
    low_battery_volts: float = 7.0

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
    motor_degrees: dict[str, int] = field(default_factory=dict)  # degrees each motor turned
    seconds: float = 0.0

    def summary(self) -> str:
        if self.completed:
            status = "completed"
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
