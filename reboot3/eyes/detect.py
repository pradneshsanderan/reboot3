"""Find a red LEGO brick in a camera frame.

Plain colour thresholding in HSV. It's deliberately simple, so it is fast, and
easy to debug and tune. The thresholds were set from frames of the real robot:
the brick reads at OpenCV hue 174-179 or 0-3, saturation 120-200, brightness
125-215. Two things nearby come close:
  - wood (a door, a desk) is orange-red, hue 6-9 and mostly darker, so the low
    hue band stops at 5 and there is a brightness floor;
  - pink flowers on a bedsheet are hue 170-173, saturation ~106, so the high
    hue band starts at 174 and saturation must be at least 110.
That margin is thin, so each blob's median hue is checked too: the flowers
that leak through are pinker overall (median hue 174) than the brick
(176-180). The robot's CameraEyes also rejects blobs too small for a brick at
the distance they appear to be. Colour alone will be fooled by other red or pink things,
so the robot should look at the floor. Retune if the lighting or the brick
changes; scripts/look.py shows the mask live (K).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RedThresholds:
    # OpenCV hue runs 0-179 (degrees / 2). Red wraps around 0.
    hue_low_max: int = 5  # 0..5 (0-10 deg); orange-red wood starts around 6
    hue_high_min: int = 174  # 174..179 (348-358 deg); pink starts below this
    # A whole blob's median hue must lie in this range (negative = just below 180).
    # The brick's medians are -4..0; bedsheet flowers that leak in sit at -6.
    blob_hue_min: int = -5
    blob_hue_max: int = 4
    sat_min: int = 110  # of 255
    val_min: int = 115  # of 255; dark reds/browns fall below this
    min_area_px: int = 120  # ignore specks smaller than this (at 480x640)


@dataclass
class Detection:
    x: int  # bounding box, pixels
    y: int
    w: int
    h: int
    area_px: int  # red pixels in the blob
    hue: float  # median hue of the blob; reds just below 180 count as negative
    frame_w: int
    frame_h: int

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def offset(self) -> float:
        """Horizontal position: -1 = left edge, 0 = centre, +1 = right edge."""
        return (self.centre[0] - self.frame_w / 2) / (self.frame_w / 2)

    @property
    def side(self) -> str:
        if self.offset < -0.15:
            return "left"
        if self.offset > 0.15:
            return "right"
        return "centre"

    @property
    def bottom_fraction(self) -> float:
        """How far down the frame the brick's lowest edge is: 0 = top, 1 = bottom.
        With the camera tilted at the floor, bigger means closer."""
        return (self.y + self.h) / self.frame_h

    @property
    def near(self) -> bool:
        return self.bottom_fraction > 0.92

    def describe(self) -> str:
        return f"red brick {self.side} (offset {self.offset:+.2f}), {'near' if self.near else 'ahead'}"


def red_mask(frame_bgr: np.ndarray, t: RedThresholds = RedThresholds()) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    def band(h_lo: int, h_hi: int) -> np.ndarray:
        lo = np.array([h_lo, t.sat_min, t.val_min], np.uint8)
        hi = np.array([h_hi, 255, 255], np.uint8)
        return cv2.inRange(hsv, lo, hi)

    low, high = band(0, t.hue_low_max), band(t.hue_high_min, 179)
    mask = cv2.bitwise_or(low, high)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # drop single-pixel noise
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)  # fill studs/shadows


def find_red_bricks(frame_bgr: np.ndarray, t: RedThresholds = RedThresholds()) -> list[Detection]:
    """Every red blob that could be the brick, largest first.

    A blob must be big enough and its median hue must be brick red: a few
    pixels of a pink flower can pass the per-pixel band, but the blob as a
    whole is too pink."""
    mask = red_mask(frame_bgr, t)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    fh, fw = frame_bgr.shape[:2]
    hue = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16)
    hue = np.where(hue > 90, hue - 180, hue)
    found = []
    for i in sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA]):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < t.min_area_px:
            break
        median = float(np.median(hue[labels == i]))
        if t.blob_hue_min <= median <= t.blob_hue_max:
            found.append(Detection(x, y, w, h, area, median, fw, fh))
    return found


def find_red_brick(frame_bgr: np.ndarray, t: RedThresholds = RedThresholds()) -> Detection | None:
    """The largest blob that could be the brick, or None."""
    found = find_red_bricks(frame_bgr, t)
    return found[0] if found else None


def draw_detection(frame_bgr: np.ndarray, det: Detection | None) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    # Centre band: inside it the brick counts as "centre".
    for x in (int(w * 0.425), int(w * 0.575)):
        cv2.line(out, (x, 0), (x, h), (200, 200, 200), 1)
    if det is None:
        cv2.putText(out, "no red brick", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, "no red brick", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return out
    cv2.rectangle(out, (det.x, det.y), (det.x + det.w, det.y + det.h), (0, 255, 0), 2)
    cx, cy = (round(v) for v in det.centre)
    cv2.drawMarker(out, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    label = det.describe()
    cv2.putText(out, label, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, label, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
