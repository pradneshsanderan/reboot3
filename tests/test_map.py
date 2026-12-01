import json

import pytest

from reboot3.brick import FakeBrick, RobotConfig
from reboot3.brick.fake import FakeWorld
from reboot3.map import Tracker

NO_GYRO = RobotConfig(left_motor="A", right_motor="B", arm_motor=None, touch_port=None,
                      gyro_port=None, colour_port=None, ultrasonic_port=1)
WITH_GYRO = RobotConfig(left_motor="A", right_motor="B", arm_motor=None, touch_port=None,
                        gyro_port=2, colour_port=None, ultrasonic_port=1)


def drive_square(t: Tracker, side=500):
    for _ in range(4):
        t.drive(side)
        t.turn(90)


def test_square_closes_on_wheels():
    t = Tracker(FakeBrick(NO_GYRO))
    assert not t.use_gyro
    drive_square(t)
    # Wheel counts are rounded to whole degrees, so allow a few mm.
    assert abs(t.pose.x_mm) < 10 and abs(t.pose.y_mm) < 10
    assert t.pose.heading_deg == pytest.approx(360, abs=1)
    assert t.distance_travelled_mm() == pytest.approx(2000, abs=10)


def test_first_leg_goes_forward_then_right():
    t = Tracker(FakeBrick(NO_GYRO))
    t.drive(500)
    assert t.pose.y_mm == pytest.approx(500, abs=3) and abs(t.pose.x_mm) < 1
    t.turn(90)
    t.drive(200)
    assert t.pose.x_mm == pytest.approx(200, abs=3)


def test_gyro_corrects_wheel_slip():
    world = FakeWorld(turn_slip=0.9)  # each 90 deg turn really turns 81 deg
    wheels = Tracker(FakeBrick(NO_GYRO, FakeWorld(turn_slip=0.9)))
    gyro = Tracker(FakeBrick(WITH_GYRO, world))
    assert gyro.use_gyro
    for t in (wheels, gyro):
        t.drive(500)
        t.turn(90)
        t.drive(500)
    assert gyro.pose.heading_deg == pytest.approx(81)
    assert gyro.pose.x_mm == pytest.approx(world.x_mm, abs=3)
    assert gyro.pose.y_mm == pytest.approx(world.y_mm, abs=3)
    assert wheels.pose.heading_deg == pytest.approx(90, abs=1)  # wrong: it believes the wheels


def test_wild_gyro_reading_is_ignored():
    brick = FakeBrick(WITH_GYRO)
    t = Tracker(brick)
    t.drive(100)
    brick.world.heading_deg = 2700  # glitch like the ones seen on port 2
    t.drive(100)
    assert t.gyro_rejects == 1
    assert t.pose.heading_deg == pytest.approx(0, abs=1)


def test_blocked_drive_maps_only_the_distance_moved():
    t = Tracker(FakeBrick(NO_GYRO, FakeWorld(wall_after_mm=400)))
    result = t.drive(1000)
    assert result.blocked
    assert t.pose.y_mm == pytest.approx(300, abs=3)
    # The ultrasonic scan after the move marks the wall about 400 mm from the start.
    assert t.marks[-1].kind == "obstacle" and t.marks[-1].y_mm == pytest.approx(400, abs=5)


def test_brick_mark_is_placed_relative_to_robot():
    t = Tracker(FakeBrick(NO_GYRO), scan_after_moves=False)
    t.turn(90)  # now facing +x
    m = t.add_mark(300, 50, "brick")  # 300 ahead, 50 to the right
    assert m.x_mm == pytest.approx(300, abs=3) and m.y_mm == pytest.approx(-50, abs=3)


def test_log_file(tmp_path):
    log = tmp_path / "run.jsonl"
    t = Tracker(FakeBrick(NO_GYRO), log_path=log)
    t.drive(100)
    events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
    assert events[:2] == ["start", "drive"]


def test_render_map():
    cv2 = pytest.importorskip("cv2")
    from reboot3.map.render import render_map

    t = Tracker(FakeBrick(NO_GYRO, FakeWorld(wall_after_mm=800)))
    drive_square(t, 300)
    t.add_mark(200, 0, "brick")
    img = render_map(t, (400, 300))
    assert img.shape == (300, 400, 3)
    # Something was drawn in the brick colour.
    assert ((img[:, :, 2] > 200) & (img[:, :, 0] < 80)).any()
