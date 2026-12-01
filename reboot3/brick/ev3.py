"""Backend for a stock-firmware EV3, using LEGO direct commands over Bluetooth.

Nothing runs on the brick. Every motor command is bounded (a fixed number of
degrees), so the brick stops on its own even if the Bluetooth link drops mid-move.
"""

from __future__ import annotations

import math
import struct
import threading
import time
from typing import Protocol

from . import protocol as p
from .base import Brick, MoveResult, RobotConfig


class Transport(Protocol):
    """Anything that can carry one direct command and return its reply body."""

    def exchange(self, message: bytes) -> bytes: ...

    def close(self) -> None: ...


class SerialTransport:
    """Bluetooth SPP (a virtual COM port) or USB-serial."""

    def __init__(self, port: str, timeout: float = 3.0):
        import serial  # imported here so tests don't need pyserial

        self._ser = serial.Serial(port, 115200, timeout=timeout)

    def exchange(self, message: bytes) -> bytes:
        self._ser.write(message)
        length = struct.unpack("<H", self._read(2))[0]
        return self._read(length)

    def _read(self, n: int) -> bytes:
        data = self._ser.read(n)
        if len(data) != n:
            raise TimeoutError("no reply from the brick (is it on, with Bluetooth enabled?)")
        return data

    def close(self) -> None:
        self._ser.close()


RAMP_MAX_DEG = 90  # longest speed-up / slow-down at each end of a drive (wheel degrees)


def ramped_drive(ports: str, signed_speed: int, degrees: int) -> bytes:
    """A straight drive that eases in and out. Starting and braking at full speed
    tips the robot (the phone sits high), so up to a third of the move is spent
    speeding up and another third slowing down."""
    ramp = min(RAMP_MAX_DEG, degrees // 3)
    return p.op_step_ramp(ports, signed_speed, ramp, degrees - 2 * ramp, ramp)


class EV3Brick(Brick):
    POLL_SECONDS = 0.05
    STALL_SECONDS = 0.4  # no motor progress for this long while busy = stalled
    STALL_MIN_DEGREES = 3

    def __init__(self, transport: Transport, config: RobotConfig | None = None):
        super().__init__(config)
        self._transport = transport
        self._counter = 0
        self._lock = threading.Lock()
        self._heading_offset = 0.0

    @classmethod
    def connect(cls, port: str = "COM8", config: RobotConfig | None = None) -> "EV3Brick":
        """Open the brick. Without a config, the wiring is read from the brick itself."""
        brick = cls(SerialTransport(port), config)
        if config is None:
            try:
                brick.config = RobotConfig.from_ports(brick.ports())
            except Exception:
                brick.close()
                raise
        if brick.config.gyro_port is not None:
            try:
                brick.calibrate_gyro()
            except p.BrickError:
                pass  # a dead gyro is handled where it's read; the wheels still work
        return brick

    # --- low level ----------------------------------------------------------
    def send(self, ops: bytes, reply_bytes: int = 0) -> bytes:
        with self._lock:
            self._counter = (self._counter + 1) & 0xFFFF
            reply = self._transport.exchange(p.frame(self._counter, ops, reply_bytes))
            return p.parse_reply(reply, self._counter)

    def _read_si(self, port_no: int, mode: int, retries: int = 12) -> float:
        """Sensor readings are NaN for a moment after a mode switch; wait that out.

        The gyro also drops out for a few tenths of a second about once a second,
        so allow up to ~0.6 s of NaNs before giving up."""
        for _ in range(retries):
            value = struct.unpack("<f", self.send(p.op_read_si(port_no, mode), 4))[0]
            if not math.isnan(value):
                return value
            time.sleep(0.05)
        raise p.BrickError(f"sensor on port {port_no + 1} gave no reading")

    # --- movement -----------------------------------------------------------
    def drive(self, distance_mm: float, speed: int = 30) -> MoveResult:
        cfg = self.config
        self._check_limit(distance_mm, cfg.max_drive_mm, "drive distance (mm)")
        speed = self._check_speed(speed)
        allowed_mm, ahead = self._room_ahead(distance_mm)
        degrees = cfg.wheel_degrees_for_distance(abs(allowed_mm))
        if degrees == 0:
            if allowed_mm < distance_mm:
                return MoveResult(completed=False, blocked=True, obstacle_mm=ahead)
            return MoveResult(completed=True)
        signed_speed = speed if distance_mm > 0 else -speed
        ports = self._sorted(cfg.left_motor, cfg.right_motor)
        watch = cfg.ultrasonic_port if distance_mm > 0 else None
        result = self._run(ramped_drive(ports, signed_speed, degrees), ports, degrees, speed, watch)
        if allowed_mm < distance_mm and not result.blocked:
            result.completed, result.blocked, result.obstacle_mm = False, True, ahead
        return result

    def turn(self, degrees: float, speed: int = 20) -> MoveResult:
        cfg = self.config
        self._check_limit(degrees, cfg.max_turn_deg, "turn (degrees)")
        speed = self._check_speed(speed)
        wheel_deg = cfg.wheel_degrees_for_turn(abs(degrees))
        if wheel_deg == 0:
            return MoveResult(completed=True)
        ports = self._sorted(cfg.left_motor, cfg.right_motor)
        # With turn=200 the lower-lettered port runs at +speed and the other at -speed.
        # Turning right means the left wheel goes forward.
        left_is_first = ports[0] == cfg.left_motor
        right_turn = degrees > 0
        signed_speed = speed if right_turn == left_is_first else -speed
        return self._run(p.op_step_sync(ports, signed_speed, 200, wheel_deg), ports, wheel_deg, speed)

    def move_arm(self, degrees: float, speed: int = 30) -> MoveResult:
        cfg = self.config
        self._check_limit(degrees, cfg.max_arm_deg, "arm move (degrees)")
        speed = self._check_speed(speed)
        if round(abs(degrees)) == 0:
            return MoveResult(completed=True)
        signed_speed = speed if degrees > 0 else -speed
        port = self._require(cfg.arm_motor, "arm motor")
        return self._run(p.op_step_speed(port, signed_speed, round(abs(degrees))), port, abs(degrees), speed)

    def stop(self) -> None:
        self.send(p.op_stop("ABCD"))

    def _run(
        self, start_ops: bytes, ports: str, target_degrees: float, speed: int,
        watch_port: int | None = None,
    ) -> MoveResult:
        """Start a bounded move, then poll until it ends, stalls or times out.

        With `watch_port`, the ultrasonic sensor there is read on every poll and the
        move stops once something is closer than min_clearance_mm."""
        start_counts = self._tachos(ports)
        started = time.monotonic()
        # A large motor turns roughly 10 deg/s per 1% of speed. Allow double that
        # time plus two seconds for ramp-up before giving up.
        timeout = 2.0 + 2 * target_degrees / (10 * speed)
        self.send(start_ops)

        last_progress_at = started
        last_counts = start_counts
        stalled = timed_out = blocked = False
        obstacle = None
        while True:
            time.sleep(self.POLL_SECONDS)
            busy, counts, ahead_mm = self._busy_and_tachos(ports, watch_port)
            now = time.monotonic()
            if not busy:
                break
            if ahead_mm is not None and ahead_mm < self.config.min_clearance_mm:
                blocked, obstacle = True, ahead_mm
                break
            if any(abs(counts[q] - last_counts[q]) >= self.STALL_MIN_DEGREES for q in ports):
                last_progress_at, last_counts = now, counts
            elif now - last_progress_at > self.STALL_SECONDS:
                stalled = True
                break
            if now - started > timeout:
                timed_out = True
                break

        if stalled or timed_out or blocked:
            self.send(p.op_stop(ports))
        end_counts = self._tachos(ports)
        moved = {q: end_counts[q] - start_counts[q] for q in ports}
        return MoveResult(
            completed=not (stalled or timed_out or blocked),
            stalled=stalled,
            timed_out=timed_out,
            blocked=blocked,
            obstacle_mm=obstacle,
            motor_degrees=moved,
            seconds=time.monotonic() - started,
        )

    def _tachos(self, ports: str) -> dict[str, int]:
        ops = b"".join(p.op_tacho(q, at=4 * i) for i, q in enumerate(ports))
        data = self.send(ops, 4 * len(ports))
        return {q: struct.unpack_from("<i", data, 4 * i)[0] for i, q in enumerate(ports)}

    def _busy_and_tachos(
        self, ports: str, ultrasonic_port: int | None = None,
    ) -> tuple[bool, dict[str, int], float | None]:
        """One round trip: busy flag at offset 0, an int32 per motor from offset 4,
        then (optionally) the ultrasonic distance as a float32 after those."""
        ops = p.op_busy(ports, at=0) + b"".join(
            p.op_tacho(q, at=4 + 4 * i) for i, q in enumerate(ports)
        )
        us_at = 4 + 4 * len(ports)
        size = us_at
        if ultrasonic_port is not None:
            ops += p.op_read_si(p.sensor_port(ultrasonic_port), p.US_MODE_CM, at=us_at)
            size += 4
        data = self.send(ops, size)
        counts = {q: struct.unpack_from("<i", data, 4 + 4 * i)[0] for i, q in enumerate(ports)}
        ahead = None
        if ultrasonic_port is not None:
            ahead = p.ultrasonic_mm(struct.unpack_from("<f", data, us_at)[0])
        return data[0] != 0, counts, ahead

    @staticmethod
    def _sorted(*ports: str) -> str:
        return "".join(sorted(ports))

    # --- sensors ------------------------------------------------------------
    def _sensor(self, port: int | None, what: str) -> int:
        return p.sensor_port(self._require(port, what))

    def colour(self) -> str:
        value = int(self._read_si(self._sensor(self.config.colour_port, "colour sensor"), 2))
        return p.COLOURS[value] if 0 <= value < len(p.COLOURS) else "none"

    def reflected_light(self) -> int:
        return round(self._read_si(self._sensor(self.config.colour_port, "colour sensor"), 0))

    def heading(self) -> float:
        # The EV3 gyro reports clockwise as positive, which matches our convention.
        port = self._sensor(self.config.gyro_port, "gyro sensor")
        return self._read_si(port, 0) - self._heading_offset

    def calibrate_gyro(self) -> None:
        """Make the gyro re-measure its drift and re-zero. The robot must be still.

        A gyro nudged while powering up drifts (we saw ~19 deg/s at rest).
        Switching it to rate mode and back to angle mode recalibrates it."""
        port = self._sensor(self.config.gyro_port, "gyro sensor")
        self._read_si(port, 1)  # rate mode
        time.sleep(0.5)
        self._read_si(port, 0)  # back to angle mode: recalibrates
        time.sleep(1.0)
        self.reset_heading()

    def reset_heading(self) -> None:
        self._heading_offset = self._read_si(self._sensor(self.config.gyro_port, "gyro sensor"), 0)

    def is_pressed(self) -> bool:
        return self._read_si(self._sensor(self.config.touch_port, "touch sensor"), 0) > 0.5

    def distance_mm(self) -> float | None:
        port = self._sensor(self.config.ultrasonic_port, "ultrasonic sensor")
        return p.ultrasonic_mm(self._read_si(port, p.US_MODE_CM))

    def battery_volts(self) -> float:
        return struct.unpack("<f", self.send(p.op_battery_volts(), 4))[0]

    def ports(self) -> dict[str, str]:
        result = {}
        for name in "ABCD":
            t = self.send(p.op_device_type(p.motor_sensor_port(name)), 2)[0]
            result[name] = p.DEVICE_TYPES.get(t, f"type {t}")
        for n in (1, 2, 3, 4):
            t = self.send(p.op_device_type(p.sensor_port(n)), 2)[0]
            result[str(n)] = p.DEVICE_TYPES.get(t, f"type {t}")
        return result

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._transport.close()
