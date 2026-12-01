import struct

import pytest

from reboot3.brick import protocol as p


@pytest.mark.parametrize(
    "value, encoded",
    [
        (0, b"\x00"),
        (5, b"\x05"),
        (-1, b"\x3f"),
        (31, b"\x1f"),
        (32, b"\x81\x20"),
        (-100, b"\x81\x9c"),
        (200, b"\x82\xc8\x00"),
        (-200, b"\x82\x38\xff"),
        (100_000, b"\x83\xa0\x86\x01\x00"),
    ],
)
def test_lc_picks_shortest_encoding(value, encoded):
    assert p.lc(value) == encoded


def test_gv_short_and_long_forms():
    assert p.gv(0) == b"\x60"
    assert p.gv(8) == b"\x68"
    assert p.gv(40) == b"\xe1\x28"


def test_frame_layout():
    msg = p.frame(counter=7, ops=b"\xab\xcd", reply_bytes=4)
    length, counter, kind = struct.unpack_from("<HHB", msg)
    assert length == len(msg) - 2
    assert counter == 7
    assert kind == p.DIRECT_COMMAND_REPLY
    assert msg[5:7] == b"\x04\x00"  # 4 global bytes, no locals
    assert msg[7:] == b"\xab\xcd"


def test_parse_reply_returns_globals():
    assert p.parse_reply(struct.pack("<HB", 7, p.DIRECT_REPLY_OK) + b"\x01\x02", 7) == b"\x01\x02"


def test_parse_reply_rejects_error_and_wrong_counter():
    with pytest.raises(p.BrickError):
        p.parse_reply(struct.pack("<HB", 7, p.DIRECT_REPLY_ERROR), 7)
    with pytest.raises(p.BrickError):
        p.parse_reply(struct.pack("<HB", 8, p.DIRECT_REPLY_OK), 7)


def test_battery_matches_lego_reference_bytes():
    # opUI_READ GET_VBATT GV0, as in LEGO's communication developer kit examples
    assert p.op_battery_volts() == b"\x81\x01\x60"


def test_step_sync_encoding():
    ops = p.op_step_sync("BC", speed=30, turn=0, degrees=720)
    # layer 0, ports B+C, speed 30, turn 0, 720 degrees (LC2), brake
    assert ops == bytes([p.OP_OUTPUT_STEP_SYNC]) + b"\x00\x06\x1e\x00\x82\xd0\x02\x01"


def test_port_mask():
    assert p.port_mask("BC") == 0x06
    assert p.port_mask("ABCD") == 0x0F


def test_sensor_port_range():
    assert p.sensor_port(1) == 0
    with pytest.raises(ValueError):
        p.sensor_port(5)


def test_step_ramp_encoding():
    ops = p.op_step_ramp("AB", speed=30, ramp_up=90, constant=180, ramp_down=90)
    assert ops == bytes([p.OP_OUTPUT_STEP_SPEED]) + b"\x00\x03\x1e" + b"\x81\x5a\x82\xb4\x00\x81\x5a\x01"
