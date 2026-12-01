"""Camera settings saved between runs (camera.json in the working directory).

look.py writes it when you calibrate; drive.py reads it, so the stream address,
rotation and floor calibration only need setting once.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .ground import GroundModel

DEFAULT_PATH = Path("camera.json")


@dataclass
class CameraSettings:
    url: str | None = None
    rotate_deg: int = 0
    height_mm: float = 100.0
    tilt_deg: float = 35.0
    focal_px: float = 477.0
    calibrated: bool = False
    # How far the lens is in front of the midpoint between the wheels (mm), so
    # what the camera sees is placed correctly on the map.
    lens_ahead_mm: float = 0.0

    def ground(self) -> GroundModel:
        return GroundModel(self.height_mm, self.tilt_deg, self.focal_px, self.calibrated)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "CameraSettings":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: Path = DEFAULT_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
