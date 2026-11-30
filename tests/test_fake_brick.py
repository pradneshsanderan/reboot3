import pytest

from reboot3.brick import FakeBrick, SafetyError
from reboot3.brick.fake import FakeWorld


def test_drive_and_turn_track_position():
    brick = FakeBrick()
    brick.drive(100)
    brick.turn(90)
    brick.drive(50)
    assert brick.world.x_mm == pytest.approx(50)
    assert brick.world.y_mm == pytest.approx(100)
    assert brick.heading() == pytest.approx(90)


def test_wall_stalls_drive():
    brick = FakeBrick(world=FakeWorld(wall_after_mm=60))
    result = brick.drive(100)
    assert result.stalled
    assert brick.world.y_mm == pytest.approx(60)


def test_arm_stalls_on_object():
    brick = FakeBrick(world=FakeWorld(arm_limit_deg=45))
    result = brick.move_arm(90)
    assert result.stalled
    assert result.motor_degrees == {"A": 45}


def test_same_safety_limits_as_real_brick():
    with pytest.raises(SafetyError):
        FakeBrick().drive(10_000)


def test_ports_follow_config():
    ports = FakeBrick().ports()
    assert ports["B"] == "large motor" and ports["3"] == "colour sensor"
