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
        return cls(SerialTransport(port), config)

    # --- low level ----------------------------------------------------------
    def send(self, ops: bytes, reply_bytes: int = 0) -> bytes:
        with self._lock:
            self._counter = (self._counter + 1) & 0xFFFF
            reply = self._transport.exchange(p.frame(self._counter, ops, reply_bytes))
            return p.parse_reply(reply, self._counter)

    def _read_si(self, port_no: int, mode: int, retries: int = 5) -> float:
        """Sensor readings are NaN for a moment after a mode switch; wait that out."""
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
        degrees = cfg.wheel_degrees_for_distance(abs(distance_mm))
        if degrees == 0:
            return MoveResult(completed=True)
        signed_speed = speed if distance_mm > 0 else -speed
        ports = self._sorted(cfg.left_motor, cfg.right_motor)
        return self._run(p.op_step_sync(ports, signed_speed, 0, degrees), ports, degrees, speed)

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
        port = cfg.arm_motor
        return self._run(p.op_step_speed(port, signed_speed, round(abs(degrees))), port, abs(degrees), speed)

    def stop(self) -> None:
        self.send(p.op_stop("ABCD"))

    def _run(self, start_ops: bytes, ports: str, target_degrees: float, speed: int) -> MoveResult:
        """Start a bounded move, then poll until it ends, stalls or times out."""
        start_counts = self._tachos(ports)
        started = time.monotonic()
        # A large motor turns roughly 10 deg/s per 1% of speed. Allow double that
        # time plus two seconds for ramp-up before giving up.
        timeout = 2.0 + 2 * target_degrees / (10 * speed)
        self.send(start_ops)

        last_progress_at = started
        last_counts = start_counts
        stalled = timed_out = False
        while True:
            time.sleep(self.POLL_SECONDS)
            busy, counts = self._busy_and_tachos(ports)
            now = time.monotonic()
            if not busy:
                break
            if any(abs(counts[q] - last_counts[q]) >= self.STALL_MIN_DEGREES for q in ports):
                last_progress_at, last_counts = now, counts
            elif now - last_progress_at > self.STALL_SECONDS:
                stalled = True
                break
            if now - started > timeout:
                timed_out = True
                break

        if stalled or timed_out:
            self.send(p.op_stop(ports))
        end_counts = self._tachos(ports)
        moved = {q: end_counts[q] - start_counts[q] for q in ports}
        return MoveResult(
            completed=not (stalled or timed_out),
            stalled=stalled,
            timed_out=timed_out,
            motor_degrees=moved,
            seconds=time.monotonic() - started,
        )

    def _tachos(self, ports: str) -> dict[str, int]:
        ops = b"".join(p.op_tacho(q, at=4 * i) for i, q in enumerate(ports))
        data = self.send(ops, 4 * len(ports))
        return {q: struct.unpack_from("<i", data, 4 * i)[0] for i, q in enumerate(ports)}

    def _busy_and_tachos(self, ports: str) -> tuple[bool, dict[str, int]]:
        """One round trip: busy flag at offset 0, then an int32 per motor from offset 4."""
        ops = p.op_busy(ports, at=0) + b"".join(
            p.op_tacho(q, at=4 + 4 * i) for i, q in enumerate(ports)
        )
        data = self.send(ops, 4 + 4 * len(ports))
        counts = {q: struct.unpack_from("<i", data, 4 + 4 * i)[0] for i, q in enumerate(ports)}
        return data[0] != 0, counts

    @staticmethod
    def _sorted(*ports: str) -> str:
        return "".join(sorted(ports))

    # --- sensors ------------------------------------------------------------
    def colour(self) -> str:
        value = int(self._read_si(p.sensor_port(self.config.colour_port), 2))
        return p.COLOURS[value] if 0 <= value < len(p.COLOURS) else "none"

    def reflected_light(self) -> int:
        return round(self._read_si(p.sensor_port(self.config.colour_port), 0))

    def heading(self) -> float:
        # The EV3 gyro reports clockwise as positive, which matches our convention.
        return self._read_si(p.sensor_port(self.config.gyro_port), 0) - self._heading_offset

    def reset_heading(self) -> None:
        self._heading_offset = self._read_si(p.sensor_port(self.config.gyro_port), 0)

    def is_pressed(self) -> bool:
        return self._read_si(p.sensor_port(self.config.touch_port), 0) > 0.5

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
