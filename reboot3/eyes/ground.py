"""Where on the floor a pixel is, for a camera tilted down at a flat floor.

A pinhole model: the camera sits `height_mm` above the floor, tilted
`tilt_deg` below horizontal, with focal length `focal_px` (pixels). A pixel
below the horizon maps to a floor point `forward_mm` ahead of the camera and
`right_mm` to its right.

The defaults are guesses until calibrated. Measure the lens height, then put
the brick a known distance ahead and let `solve_tilt` find the tilt
(scripts/look.py --calibrate does this).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class GroundModel:
    height_mm: float = 100.0
    tilt_deg: float = 35.0
    # Phone main cameras at 4:3 see about 68 deg across the long side. With the
    # frame rotated to 480x640 the long side is vertical: 320 / tan(34 deg) ~ 477.
    focal_px: float = 477.0
    calibrated: bool = False

    def to_floor(self, px: float, py: float, frame_w: int, frame_h: int) -> tuple[float, float] | None:
        """Floor point for pixel (px, py), or None if the pixel is at or above the horizon."""
        dy = py - frame_h / 2
        dx = px - frame_w / 2
        below = math.radians(self.tilt_deg) + math.atan2(dy, self.focal_px)
        if below <= math.radians(1):
            return None
        forward = self.height_mm / math.tan(below)
        # Distance along the ray, then sideways in proportion.
        slant = math.hypot(self.height_mm, forward)
        ray = math.hypot(self.focal_px, dy)
        right = dx / ray * slant
        return forward, right

    def solve_tilt(self, py: float, frame_h: int, forward_mm: float) -> float:
        """Set the tilt so that pixel row `py` lands `forward_mm` ahead."""
        below = math.atan2(self.height_mm, forward_mm)
        self.tilt_deg = math.degrees(below - math.atan2(py - frame_h / 2, self.focal_px))
        self.calibrated = True
        return self.tilt_deg
