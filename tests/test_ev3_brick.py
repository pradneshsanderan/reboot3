"""EV3Brick against a scripted transport, so no hardware is needed."""

import struct

import pytest

from reboot3.brick import EV3Brick, MissingDevice, RobotConfig, SafetyError
from reboot3.brick import protocol as p
from reboot3.brick.ev3 import ramped_drive


class ScriptedTransport:
    """Replies OK to everything. Reply variables come from `replies` (a function of
    the opcodes sent) or are zero-filled."""

    def __init__(self, replies=None):
        self.sent: list[bytes] = []  # opcode bytes of each command
        self.replies = replies or (lambda ops, n: bytes(n))
        self.closed = False

    def exchange(self, message: bytes) -> bytes:
        counter = struct.unpack_from("<H", message, 2)[0]
        reply_bytes = message[5] | (message[6] << 8)
        ops = message[7:]
        self.sent.append(ops)
        return struct.pack("<HB", counter, p.DIRECT_REPLY_OK) + self.replies(ops, reply_bytes)

    def close(self):
        self.closed = True


def make(replies=None, config=None):
    """Robot Educator wiring without the ultrasonic, unless a config is given."""
    t = ScriptedTransport(replies)
    return EV3Brick(t, config or RobotConfig(ultrasonic_port=None)), t


def test_battery():
    brick, _ = make(lambda ops, n: struct.pack("<f", 7.9))
    assert brick.battery_volts() == pytest.approx(7.9)


def test_drive_sends_bounded_synced_move_on_b_and_c():
    brick, t = make()
    result = brick.drive(213.6)  # one wheel turn on a 68 mm wheel = 213.6 mm
    assert result.completed
    moves = [ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SPEED]
    assert moves == [ramped_drive("BC", 30, 360)]


def test_drive_backwards_uses_negative_speed():
    brick, t = make()
    brick.drive(-100)
    move = next(ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SPEED)
    assert move == ramped_drive("BC", -30, brick.config.wheel_degrees_for_distance(100))


def test_drive_ramps_up_and_down():
    # 360 deg: 90 up, 180 steady, 90 down. A short 84 deg step: 28 / 28 / 28.
    assert ramped_drive("BC", 30, 360) == p.op_step_ramp("BC", 30, 90, 180, 90)
    assert ramped_drive("BC", 30, 84) == p.op_step_ramp("BC", 30, 28, 28, 28)


def test_turn_right_runs_left_wheel_forward():
    brick, t = make()
    brick.turn(90)
    move = next(ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SYNC)
    assert move == p.op_step_sync("BC", 20, 200, brick.config.wheel_degrees_for_turn(90))


def test_turn_left_flips_speed():
    brick, t = make()
    brick.turn(-90)
    move = next(ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SYNC)
    assert move == p.op_step_sync("BC", -20, 200, brick.config.wheel_degrees_for_turn(90))


def test_speed_is_capped():
    brick, t = make()
    brick.drive(100, speed=100)
    move = next(ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SPEED)
    assert move[3:5] == p.lc(brick.config.max_speed)


@pytest.mark.parametrize("call", [
    lambda b: b.drive(5000),
    lambda b: b.turn(720),
    lambda b: b.drive(100, speed=0),
    lambda b: b.move_arm(10_000),
])
def test_unsafe_commands_are_refused_before_anything_is_sent(call):
    brick, t = make()
    with pytest.raises(SafetyError):
        call(brick)
    assert t.sent == []


def test_stall_is_detected_and_motors_stopped(monkeypatch):
    monkeypatch.setattr(EV3Brick, "STALL_SECONDS", 0.1)
    monkeypatch.setattr(EV3Brick, "POLL_SECONDS", 0.01)

    def replies(ops, n):
        data = bytearray(n)
        if ops[0] == p.OP_OUTPUT_TEST:
            data[0] = 1  # still busy, but the tacho counts never change
        return bytes(data)

    brick, t = make(replies)
    result = brick.move_arm(90)
    assert result.stalled and not result.completed
    assert p.op_stop("A") in t.sent


def test_nan_sensor_reading_is_retried():
    calls = {"n": 0}

    def replies(ops, n):
        if ops[0] == p.OP_INPUT_READSI:
            calls["n"] += 1
            return struct.pack("<f", float("nan") if calls["n"] < 3 else 5.0)
        return bytes(n)

    brick, _ = make(replies)
    assert brick.colour() == "red"


def test_heading_reset_uses_offset():
    angle = {"v": 40.0}
    brick, _ = make(lambda ops, n: struct.pack("<f", angle["v"]))
    brick.reset_heading()
    angle["v"] = 130.0
    assert brick.heading() == pytest.approx(90.0)


def test_close_stops_motors_then_closes():
    brick, t = make()
    brick.close()
    assert t.sent[-1] == p.op_stop("ABCD")
    assert t.closed


ROVER = RobotConfig(left_motor="A", right_motor="B", arm_motor=None, touch_port=None,
                    gyro_port=None, colour_port=None, ultrasonic_port=1)


def ultrasonic(cm_values):
    """Replies where every ultrasonic read returns the next value in `cm_values`
    (the last one repeats) and the motors finish after one poll."""
    seq = list(cm_values)
    state = {"polls": 0}

    def replies(ops, n):
        data = bytearray(n)
        if ops[0] == p.OP_OUTPUT_TEST:
            state["polls"] += 1
            data[0] = 1 if state["polls"] < 3 else 0
        # A standalone read, or one appended to a poll. (Matching the byte anywhere
        # would also hit a move whose degrees happen to encode as 0x9D.)
        if ops[0] == p.OP_INPUT_READSI or (ops[0] == p.OP_OUTPUT_TEST and p.OP_INPUT_READSI in ops):
            cm = seq.pop(0) if len(seq) > 1 else seq[0]
            struct.pack_into("<f", data, n - 4, cm)
        return bytes(data)
    return replies


def test_drive_on_a_b_rover_uses_a_and_b():
    brick, t = make(ultrasonic([255.0]), ROVER)
    assert brick.drive(213.6).completed
    move = next(ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SPEED)
    assert move == ramped_drive("AB", 30, 360)


def test_drive_is_shortened_to_keep_clearance():
    brick, t = make(ultrasonic([30.0, 255.0]), ROVER)  # wall 300 mm ahead
    result = brick.drive(500)
    assert result.blocked and not result.completed and result.obstacle_mm == pytest.approx(300)
    move = next(ops for ops in t.sent if ops[0] == p.OP_OUTPUT_STEP_SPEED)
    assert move == ramped_drive("AB", 30, brick.config.wheel_degrees_for_distance(200))


def test_drive_refused_when_too_close_and_nothing_moves():
    brick, t = make(ultrasonic([6.0]), ROVER)
    result = brick.drive(100)
    assert result.blocked and result.obstacle_mm == pytest.approx(60)
    assert not any(ops[0] in (p.OP_OUTPUT_STEP_SYNC, p.OP_OUTPUT_STEP_SPEED) for ops in t.sent)


def test_obstacle_appearing_mid_drive_stops_motors():
    brick, t = make(ultrasonic([255.0, 255.0, 5.0]), ROVER)
    result = brick.drive(300)
    assert result.blocked and result.obstacle_mm == pytest.approx(50)
    assert p.op_stop("AB") in t.sent


def test_reversing_ignores_the_ultrasonic():
    brick, t = make(ultrasonic([5.0]), ROVER)
    assert brick.drive(-100).completed


def test_distance_none_when_nothing_in_range():
    brick, _ = make(ultrasonic([255.0]), ROVER)
    assert brick.distance_mm() is None


def test_missing_gyro_raises_before_sending():
    brick, t = make(config=ROVER)
    with pytest.raises(MissingDevice):
        brick.heading()
    assert t.sent == []
