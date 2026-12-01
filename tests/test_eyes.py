"""Detection and camera tests on frames saved from the real robot's phone.

tests/data/
  brick_centre.jpg          raw phone frame (needs rotating 90 deg), brick just right of centre
  no_brick.jpg              raw phone frame (needs rotating 90 deg), floor only
  brick_edge_with_door.jpg  upright frame, brick at the bottom edge, wooden door and desk in view
  pink_flowers_no_brick.jpg raw phone frame (needs rotating 90 deg), pink-flowered bedsheet, no brick
"""

from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from reboot3.eyes import FakeCamera, GroundModel, find_red_brick, rotate  # noqa: E402

DATA = Path(__file__).parent / "data"


def frame(name, rot=0):
    img = cv2.imread(str(DATA / name))
    assert img is not None, name
    return rotate(img, rot)


def test_finds_brick_in_centre():
    det = find_red_brick(frame("brick_centre.jpg", 90))
    assert det is not None
    assert det.side == "centre"
    assert 0 < det.offset < 0.15  # just right of centre
    assert 0.45 < det.bottom_fraction < 0.65 and not det.near


def test_no_brick_on_plain_floor():
    assert find_red_brick(frame("no_brick.jpg", 90)) is None


def test_wood_is_not_a_brick():
    det = find_red_brick(frame("brick_edge_with_door.jpg"))
    assert det is not None
    # The brick at the bottom edge, not the desk at the top-left or the door.
    assert det.y > 440 and det.near
    assert 360 < det.centre[0] < 450


def test_pink_flowers_are_not_a_brick():
    assert find_red_brick(frame("pink_flowers_no_brick.jpg", 90)) is None


def test_blank_and_tiny_red_are_ignored():
    img = np.full((640, 480, 3), 200, np.uint8)
    assert find_red_brick(img) is None
    img[100:105, 100:105] = (30, 30, 220)  # a 25 px red speck
    assert find_red_brick(img) is None


def test_rotation_moves_far_floor_to_top():
    raw = frame("brick_centre.jpg")
    up = rotate(raw, 90)
    assert raw.shape == (480, 640, 3) and up.shape == (640, 480, 3)
    with pytest.raises(ValueError):
        rotate(raw, 45)


def test_fake_camera_rotates_and_loops():
    cam = FakeCamera([DATA / "brick_centre.jpg", DATA / "no_brick.jpg"], rotate_deg=90)
    shapes = [cam.read().image.shape for _ in range(3)]
    assert shapes == [(640, 480, 3)] * 3
    assert cam.read().number == 4


def test_ground_model_round_trip():
    g = GroundModel(height_mm=100, tilt_deg=35)
    fwd, right = g.to_floor(240, 320, 480, 640)  # image centre
    assert fwd == pytest.approx(100 / np.tan(np.radians(35)))
    assert right == pytest.approx(0)
    # Lower in the frame = closer; right of centre = to the right.
    near, _ = g.to_floor(240, 600, 480, 640)
    assert near < fwd
    assert g.to_floor(400, 320, 480, 640)[1] > 0
    # With a shallow tilt the top of the frame is above the horizon: no floor there.
    assert GroundModel(height_mm=100, tilt_deg=20).to_floor(240, 0, 480, 640) is None


def test_solve_tilt_hits_the_measured_distance():
    g = GroundModel(height_mm=120)
    g.solve_tilt(py=400, frame_h=640, forward_mm=250)
    fwd, _ = g.to_floor(240, 400, 480, 640)
    assert fwd == pytest.approx(250)
    assert g.calibrated
