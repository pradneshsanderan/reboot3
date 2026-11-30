"""A simulated robot for tests and for developing without the brick switched on.

It tracks position and heading on a flat floor. Tests can set what the colour
sensor sees, press the touch sensor, or put a wall in the way to make moves stall.
"""

from __future__ import annotations

import math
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
    # Driving forward further than this (mm) stalls the robot, like hitting a wall.
    wall_after_mm: float | None = None
    # The arm stalls past this angle, like a gripper closing on a brick.
    arm_limit_deg: float | None = None
    log: list[str] = field(default_factory=list)


class FakeBrick(Brick):
    def __init__(self, config: RobotConfig | None = None, world: FakeWorld | None = None):
        super().__init__(config)
        self.world = world or FakeWorld()
        self._heading_offset = 0.0

    def drive(self, distance_mm: float, speed: int = 30) -> MoveResult:
        self._check_limit(distance_mm, self.config.max_drive_mm, "drive distance (mm)")
        self._check_speed(speed)
        w = self.world
        travel, stalled = distance_mm, False
        if w.wall_after_mm is not None and distance_mm > w.wall_after_mm:
            travel, stalled = max(w.wall_after_mm, 0.0), True
        if w.wall_after_mm is not None:
            w.wall_after_mm -= travel
        rad = math.radians(w.heading_deg)
        w.x_mm += travel * math.sin(rad)
        w.y_mm += travel * math.cos(rad)
        w.log.append(f"drive {distance_mm:g}")
        deg = self.config.wheel_degrees_for_distance(travel)
        return MoveResult(
            completed=not stalled,
            stalled=stalled,
            motor_degrees={self.config.left_motor: deg, self.config.right_motor: deg},
        )

    def turn(self, degrees: float, speed: int = 20) -> MoveResult:
        self._check_limit(degrees, self.config.max_turn_deg, "turn (degrees)")
        self._check_speed(speed)
        self.world.heading_deg += degrees
        self.world.log.append(f"turn {degrees:g}")
        deg = self.config.wheel_degrees_for_turn(degrees)
        return MoveResult(
            completed=True,
            motor_degrees={self.config.left_motor: deg, self.config.right_motor: -deg},
        )

    def move_arm(self, degrees: float, speed: int = 30) -> MoveResult:
        self._check_limit(degrees, self.config.max_arm_deg, "arm move (degrees)")
        self._check_speed(speed)
        w = self.world
        target, stalled = w.arm_deg + degrees, False
        if w.arm_limit_deg is not None and degrees > 0 and target > w.arm_limit_deg:
            target, stalled = max(w.arm_limit_deg, w.arm_deg), True
        moved = round(target - w.arm_deg)
        w.arm_deg = target
        w.log.append(f"arm {degrees:g}")
        return MoveResult(completed=not stalled, stalled=stalled, motor_degrees={self.config.arm_motor: moved})

    def stop(self) -> None:
        self.world.log.append("stop")

    def colour(self) -> str:
        return self.world.colour

    def reflected_light(self) -> int:
        return self.world.reflected

    def heading(self) -> float:
        return self.world.heading_deg - self._heading_offset

    def reset_heading(self) -> None:
        self._heading_offset = self.world.heading_deg

    def is_pressed(self) -> bool:
        return self.world.pressed

    def battery_volts(self) -> float:
        return self.world.volts

    def ports(self) -> dict[str, str]:
        c = self.config
        result = {name: "empty" for name in "ABCD"} | {str(n): "empty" for n in (1, 2, 3, 4)}
        result[c.left_motor] = result[c.right_motor] = "large motor"
        result[c.arm_motor] = "medium motor"
        result[str(c.touch_port)] = "touch sensor"
        result[str(c.gyro_port)] = "gyro sensor"
        result[str(c.colour_port)] = "colour sensor"
        return result
