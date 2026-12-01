"""The robot's eyes: a phone camera streamed over Wi-Fi.

`IPWebcam` reads the MJPEG stream from the Android "IP Webcam" app on a
background thread and always hands out the newest frame, so a slow consumer
never falls behind the stream. Frames are rotated to suit how the phone is
mounted. `FakeCamera` plays back saved images for tests.
"""

from __future__ import annotations

import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate(frame: np.ndarray, degrees_clockwise: int) -> np.ndarray:
    if degrees_clockwise not in ROTATIONS:
        raise ValueError(f"rotation must be one of {sorted(ROTATIONS)}, got {degrees_clockwise}")
    code = ROTATIONS[degrees_clockwise]
    return frame if code is None else cv2.rotate(frame, code)


@dataclass
class Frame:
    image: np.ndarray  # BGR, already rotated
    received_at: float  # time.monotonic() when it arrived
    number: int

    @property
    def age_s(self) -> float:
        return time.monotonic() - self.received_at


class IPWebcam:
    """Live frames from http://<phone>:8080/video.

        cam = IPWebcam("http://192.168.0.207:8080", rotate_deg=90)
        frame = cam.read()          # newest Frame, or None before the first one
        cam.close()
    """

    def __init__(self, url: str, rotate_deg: int = 0, connect_timeout_s: float = 5.0):
        self.base_url = url.rstrip("/")
        self.rotate_deg = rotate_deg
        rotate(np.zeros((2, 2, 3), np.uint8), rotate_deg)  # validate early
        self._latest: Frame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._arrivals: list[float] = []
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="ipwebcam")
        self._thread.start()
        deadline = time.monotonic() + connect_timeout_s
        while self._latest is None and time.monotonic() < deadline and not self._stop.is_set():
            time.sleep(0.05)
        if self._latest is None:
            self.close()
            raise ConnectionError(
                f"no video from {self.base_url}/video ({self.error or 'timed out'}). "
                "Is the IP Webcam server running and the phone on the same Wi-Fi?"
            )

    def _run(self) -> None:
        number = 0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(f"{self.base_url}/video")
            if not cap.isOpened():
                self.error = "could not open the stream"
                time.sleep(1.0)
                continue
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    self.error = "stream dropped, reconnecting"
                    break
                number += 1
                now = time.monotonic()
                frame = Frame(rotate(img, self.rotate_deg), now, number)
                with self._lock:
                    self._latest = frame
                    self._arrivals = [t for t in self._arrivals if now - t < 2.0] + [now]
                self.error = None
            cap.release()

    def read(self) -> Frame | None:
        with self._lock:
            return self._latest

    @property
    def fps(self) -> float:
        with self._lock:
            a = self._arrivals
            return (len(a) - 1) / (a[-1] - a[0]) if len(a) > 1 and a[-1] > a[0] else 0.0

    def snapshot_seconds(self) -> float:
        """Time for one full-quality snapshot request: a rough lower bound on lag."""
        started = time.monotonic()
        with urllib.request.urlopen(f"{self.base_url}/shot.jpg", timeout=5) as r:
            r.read()
        return time.monotonic() - started

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeCamera:
    """Plays back image files (or arrays) in a loop, rotated like the real camera."""

    def __init__(self, images: list[str | Path | np.ndarray], rotate_deg: int = 0):
        self._images = [cv2.imread(str(i)) if not isinstance(i, np.ndarray) else i for i in images]
        if any(i is None for i in self._images):
            raise FileNotFoundError("could not read one of the images")
        self.rotate_deg = rotate_deg
        self._n = 0
        self.fps = 0.0

    def read(self) -> Frame:
        img = self._images[self._n % len(self._images)]
        self._n += 1
        return Frame(rotate(img, self.rotate_deg), time.monotonic(), self._n)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
