"""Draw a Tracker as a top-down map image (needs OpenCV: pip install -e .[vision]).

The view fits everything seen so far, with at least 1 m around the start, and
draws a 10 cm grid, the path, the robot as an arrow, ultrasonic hits as grey dots
and brick sightings as red dots.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .tracker import Tracker

BG = (250, 250, 247)
GRID = (226, 226, 222)
GRID_M = (200, 200, 195)
PATH = (180, 110, 40)  # BGR: a steel blue
ROBOT = (40, 40, 40)
START = (120, 160, 60)
OBSTACLE = (130, 130, 130)
BRICK = (40, 40, 220)
TEXT = (80, 80, 80)


def render_map(tracker: Tracker, size: tuple[int, int] = (480, 480), min_span_mm: float = 1000.0) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), BG, np.uint8)

    xs = [p.x_mm for p in tracker.path] + [m.x_mm for m in tracker.marks]
    ys = [p.y_mm for p in tracker.path] + [m.y_mm for m in tracker.marks]
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys), min_span_mm) * 1.25
    scale = min(w, h) / span  # pixels per mm

    def to_px(x: float, y: float) -> tuple[int, int]:
        return round(w / 2 + (x - cx) * scale), round(h / 2 - (y - cy) * scale)

    # Grid every 100 mm, darker every metre.
    left, right = cx - w / 2 / scale, cx + w / 2 / scale
    bottom, top = cy - h / 2 / scale, cy + h / 2 / scale
    for g in range(math.floor(left / 100), math.ceil(right / 100) + 1):
        x = to_px(g * 100, 0)[0]
        cv2.line(img, (x, 0), (x, h), GRID_M if g % 10 == 0 else GRID, 1)
    for g in range(math.floor(bottom / 100), math.ceil(top / 100) + 1):
        y = to_px(0, g * 100)[1]
        cv2.line(img, (0, y), (w, y), GRID_M if g % 10 == 0 else GRID, 1)

    for m in tracker.marks:
        colour = BRICK if m.kind == "brick" else OBSTACLE
        cv2.circle(img, to_px(m.x_mm, m.y_mm), 6 if m.kind == "brick" else 3, colour, -1, cv2.LINE_AA)

    pts = np.array([to_px(p.x_mm, p.y_mm) for p in tracker.path], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, PATH, 2, cv2.LINE_AA)
    cv2.circle(img, to_px(0, 0), 5, START, -1, cv2.LINE_AA)

    # Robot: an arrow along its heading, roughly robot-sized (min 14 px).
    pose = tracker.pose
    length = max(120 * scale, 14)
    tip = pose.ahead(length / scale)
    cv2.circle(img, to_px(pose.x_mm, pose.y_mm), max(round(60 * scale), 5), ROBOT, 2, cv2.LINE_AA)
    cv2.arrowedLine(img, to_px(pose.x_mm, pose.y_mm), to_px(*tip), ROBOT, 2, cv2.LINE_AA, tipLength=0.35)

    # Scale bar (10 cm) and readout.
    bar = round(100 * scale)
    cv2.line(img, (12, h - 14), (12 + bar, h - 14), TEXT, 2)
    cv2.putText(img, "10 cm", (16 + bar, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT, 1, cv2.LINE_AA)
    source = "gyro" if tracker.use_gyro else "wheels"
    lines = [
        f"x {pose.x_mm:6.0f} mm   y {pose.y_mm:6.0f} mm",
        f"heading {pose.heading_deg % 360:5.1f} deg ({source})",
        f"travelled {tracker.distance_travelled_mm() / 1000:.2f} m",
    ]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT, 1, cv2.LINE_AA)
    return img
