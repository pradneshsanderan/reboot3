"""The robot's eyes: phone camera, red-brick detection, floor positions.

Needs OpenCV: pip install -e .[vision]
"""

from .camera import FakeCamera, Frame, IPWebcam, rotate
from .detect import Detection, RedThresholds, draw_detection, find_red_brick, find_red_bricks
from .ground import GroundModel
from .settings import CameraSettings

__all__ = [
    "CameraSettings", "Detection", "FakeCamera", "Frame", "GroundModel", "IPWebcam", "RedThresholds",
    "draw_detection", "find_red_brick", "find_red_bricks", "rotate",
]
