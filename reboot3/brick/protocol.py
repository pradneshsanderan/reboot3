"""Encoding for LEGO's EV3 direct-command protocol.

Pure functions only, no I/O, so everything here is unit-testable. Reference: the
"EV3 Communication Developer Kit" and "EV3 Firmware Developer Kit" from LEGO.

A direct command is:  [length:u16][counter:u16][type:u8][globals:u16-ish][opcodes...]
and its reply is:     [length:u16][counter:u16][status:u8][global variables...]
"""

from __future__ import annotations

import math
import struct

# Message types
DIRECT_COMMAND_REPLY = 0x00
DIRECT_REPLY_OK = 0x02
DIRECT_REPLY_ERROR = 0x04

# Opcodes
OP_UI_READ = 0x81
OP_INPUT_DEVICE = 0x99
OP_INPUT_READSI = 0x9D
OP_OUTPUT_STOP = 0xA3
OP_OUTPUT_TEST = 0xA9
OP_OUTPUT_STEP_SPEED = 0xAE
OP_OUTPUT_TIME_SPEED = 0xAF
OP_OUTPUT_STEP_SYNC = 0xB0
OP_OUTPUT_GET_COUNT = 0xB3

# Sub-codes
UI_GET_VBATT = 0x01
INPUT_GET_TYPEMODE = 0x05

LAYER = 0  # the brick itself (daisy-chained bricks would be 1-3)

# Motor ports as the bitmask the OUTPUT_* opcodes take
PORT_BITS = {"A": 0x01, "B": 0x02, "C": 0x04, "D": 0x08}
# Motor ports as the index GET_COUNT takes
PORT_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3}

# Device type ids reported by INPUT_DEVICE GET_TYPEMODE
DEVICE_TYPES = {
    7: "large motor",
    8: "medium motor",
    16: "touch sensor",
    29: "colour sensor",
    30: "ultrasonic sensor",
    32: "gyro sensor",
    33: "infrared sensor",
    125: "unknown device",
    126: "empty",
    127: "port error",
}

# Ultrasonic sensor: mode 0 (US-DIST-CM) reads 0-255 cm; 255 means nothing in range.
US_MODE_CM = 0
US_MAX_CM = 250.0


def ultrasonic_mm(cm: float) -> float | None:
    """Convert a US-DIST-CM reading to mm, or None if nothing is in range (or NaN)."""
    if math.isnan(cm) or cm >= US_MAX_CM or cm < 0:
        return None
    return cm * 10.0


# Colour sensor COL-COLOR mode values
COLOURS = ["none", "black", "blue", "green", "yellow", "red", "white", "brown"]


def lc(value: int) -> bytes:
    """Encode an integer constant parameter in the shortest form."""
    if -31 <= value <= 31:
        return bytes([value & 0x3F])
    if -127 <= value <= 127:
        return b"\x81" + struct.pack("<b", value)
    if -32767 <= value <= 32767:
        return b"\x82" + struct.pack("<h", value)
    return b"\x83" + struct.pack("<i", value)


def gv(offset: int) -> bytes:
    """Encode a reference to a global (reply) variable at a byte offset."""
    if 0 <= offset < 32:
        return bytes([0x60 | offset])
    if offset < 256:
        return b"\xe1" + bytes([offset])
    raise ValueError(f"global offset {offset} out of range")


def motor_sensor_port(port: str) -> int:
    """INPUT_* opcodes address motor ports A-D as 16-19."""
    return 16 + PORT_INDEX[port]


def sensor_port(port: int) -> int:
    """INPUT_* opcodes address sensor ports 1-4 as 0-3."""
    if port not in (1, 2, 3, 4):
        raise ValueError(f"sensor port must be 1-4, got {port}")
    return port - 1


def frame(counter: int, ops: bytes, reply_bytes: int) -> bytes:
    """Wrap opcodes into a complete direct command that asks for a reply."""
    if not 0 <= reply_bytes <= 1019:
        raise ValueError("reply_bytes must be 0-1019")
    body = (
        struct.pack("<HB", counter & 0xFFFF, DIRECT_COMMAND_REPLY)
        + bytes([reply_bytes & 0xFF, reply_bytes >> 8])  # no local variables
        + ops
    )
    return struct.pack("<H", len(body)) + body


class BrickError(IOError):
    """The brick rejected a command or replied with something unexpected."""


def parse_reply(reply: bytes, expected_counter: int) -> bytes:
    """Check a reply body (without its length prefix) and return the globals."""
    if len(reply) < 3:
        raise BrickError(f"reply too short: {reply!r}")
    counter, status = struct.unpack("<HB", reply[:3])
    if counter != expected_counter & 0xFFFF:
        raise BrickError(f"reply counter {counter} does not match {expected_counter}")
    if status == DIRECT_REPLY_ERROR:
        raise BrickError("brick rejected the command")
    if status != DIRECT_REPLY_OK:
        raise BrickError(f"unexpected reply status 0x{status:02x}")
    return reply[3:]


# --- opcode builders --------------------------------------------------------

def op_battery_volts(at: int = 0) -> bytes:
    return bytes([OP_UI_READ, UI_GET_VBATT]) + gv(at)  # float32


def op_device_type(port_no: int, at: int = 0) -> bytes:
    """Writes type at `at` and mode at `at + 1` (one byte each)."""
    return bytes([OP_INPUT_DEVICE, INPUT_GET_TYPEMODE]) + lc(LAYER) + lc(port_no) + gv(at) + gv(at + 1)


def op_read_si(port_no: int, mode: int, at: int = 0) -> bytes:
    """Read a sensor in SI units as float32. Type 0 leaves the detected type alone."""
    return bytes([OP_INPUT_READSI]) + lc(LAYER) + lc(port_no) + lc(0) + lc(mode) + gv(at)


def op_tacho(port: str, at: int = 0) -> bytes:
    """Motor position in degrees as int32."""
    return bytes([OP_OUTPUT_GET_COUNT]) + lc(LAYER) + lc(PORT_INDEX[port]) + gv(at)


def op_busy(ports: str, at: int = 0) -> bytes:
    """One byte: non-zero while any of `ports` is still running a timed/stepped move."""
    return bytes([OP_OUTPUT_TEST]) + lc(LAYER) + lc(port_mask(ports)) + gv(at)


def op_step_speed(port: str, speed: int, degrees: int, brake: bool = True) -> bytes:
    """Run one motor through `degrees` of rotation at `speed` (-100..100), then stop."""
    return (
        bytes([OP_OUTPUT_STEP_SPEED]) + lc(LAYER) + lc(PORT_BITS[port]) + lc(speed)
        + lc(0) + lc(degrees) + lc(0) + lc(int(brake))
    )


def op_step_ramp(
    ports: str, speed: int, ramp_up: int, constant: int, ramp_down: int, brake: bool = True,
) -> bytes:
    """Run motors through ramp_up + constant + ramp_down degrees, speeding up over
    the first part and slowing down over the last, so the robot doesn't lurch."""
    return (
        bytes([OP_OUTPUT_STEP_SPEED]) + lc(LAYER) + lc(port_mask(ports)) + lc(speed)
        + lc(ramp_up) + lc(constant) + lc(ramp_down) + lc(int(brake))
    )


def op_time_speed(port: str, speed: int, ms: int, brake: bool = True) -> bytes:
    """Run one motor for `ms` milliseconds at `speed` (-100..100), then stop."""
    return (
        bytes([OP_OUTPUT_TIME_SPEED]) + lc(LAYER) + lc(PORT_BITS[port]) + lc(speed)
        + lc(0) + lc(ms) + lc(0) + lc(int(brake))
    )


def op_step_sync(ports: str, speed: int, turn: int, degrees: int, brake: bool = True) -> bytes:
    """Run two motors in sync for `degrees` of the faster motor.

    turn: -200..200. 0 = straight, +/-200 = the motors turn in opposite directions
    (spin on the spot).
    """
    return (
        bytes([OP_OUTPUT_STEP_SYNC]) + lc(LAYER) + lc(port_mask(ports)) + lc(speed)
        + lc(turn) + lc(degrees) + lc(int(brake))
    )


def op_stop(ports: str = "ABCD", brake: bool = True) -> bytes:
    return bytes([OP_OUTPUT_STOP]) + lc(LAYER) + lc(port_mask(ports)) + lc(int(brake))


def port_mask(ports: str) -> int:
    mask = 0
    for p in ports:
        mask |= PORT_BITS[p]
    return mask
