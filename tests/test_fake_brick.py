import pytest

from reboot3.brick import FakeBrick, RobotConfig, SafetyError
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
    brick = FakeBrick(RobotConfig(ultrasonic_port=None), FakeWorld(wall_after_mm=60))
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


def test_ultrasonic_stops_drive_short_of_wall():
    brick = FakeBrick(world=FakeWorld(wall_after_mm=300))
    result = brick.drive(500)
    assert result.blocked and not result.completed and not result.stalled
    assert brick.world.y_mm == pytest.approx(200)  # 100 mm clearance kept
    assert brick.distance_mm() == pytest.approx(100)


def test_drive_refused_when_already_too_close():
    brick = FakeBrick(world=FakeWorld(wall_after_mm=80))
    result = brick.drive(50)
    assert result.blocked and brick.world.y_mm == 0
    assert brick.drive(-50).completed  # backing away is always allowed


def test_missing_sensors_raise_clearly():
    from reboot3.brick import MissingDevice
    brick = FakeBrick(RobotConfig(left_motor="A", right_motor="B", arm_motor=None,
                                  touch_port=None, gyro_port=None, colour_port=None,
                                  ultrasonic_port=1))
    with pytest.raises(MissingDevice):
        brick.heading()
    with pytest.raises(MissingDevice):
        brick.move_arm(10)
    assert brick.distance_mm() is None  # open floor
