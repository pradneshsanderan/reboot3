import pytest

from reboot3.brick import RobotConfig

ROVER = {"A": "large motor", "B": "large motor", "C": "empty", "D": "empty",
         "1": "ultrasonic sensor", "2": "gyro sensor", "3": "empty", "4": "empty"}


def test_from_ports_reads_the_a_b_rover():
    c = RobotConfig.from_ports(ROVER)
    assert (c.left_motor, c.right_motor, c.arm_motor) == ("A", "B", None)
    assert (c.ultrasonic_port, c.gyro_port) == (1, 2)
    assert c.touch_port is None and c.colour_port is None


def test_unidentified_gyro_counts_as_missing():
    c = RobotConfig.from_ports(ROVER | {"2": "unknown device"})
    assert c.gyro_port is None


def test_from_ports_robot_educator():
    ports = {"A": "medium motor", "B": "large motor", "C": "large motor", "D": "empty",
             "1": "touch sensor", "2": "gyro sensor", "3": "colour sensor", "4": "ultrasonic sensor"}
    c = RobotConfig.from_ports(ports)
    assert c == RobotConfig()


def test_from_ports_needs_two_wheels():
    with pytest.raises(ValueError):
        RobotConfig.from_ports({"A": "large motor"})


def test_overrides_win():
    assert RobotConfig.from_ports(ROVER, left_motor="B", right_motor="A").left_motor == "B"
