"""See what the robot sees: the phone camera with red-brick detection drawn on.

    python scripts/look.py http://192.168.0.207:8080 --rotate 90
    python scripts/look.py                      # reuse the address saved in camera.json

Keys (click the window first):
  S   save the current frame to frames/ (for tests and tuning)
  K   show the red mask instead of the picture
  L   measure lag (one snapshot round trip)
  C   calibrate the floor: put the brick --distance mm ahead of the lens
      (measured along the floor to the brick's near edge), then press C
  X   quit (Esc works too)

The address, rotation and calibration are saved to camera.json, which
drive.py reads.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from reboot3.eyes import CameraSettings, IPWebcam, draw_detection, find_red_brick
from reboot3.eyes.detect import red_mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", help="IP Webcam address, e.g. http://192.168.0.207:8080")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="clockwise rotation for the frames")
    ap.add_argument("--height", type=float, help="lens height above the floor (mm), for calibration")
    ap.add_argument("--distance", type=float, default=250.0, help="brick distance for calibration (mm)")
    args = ap.parse_args()

    settings = CameraSettings.load()
    if args.url:
        settings.url = args.url
    if args.rotate is not None:
        settings.rotate_deg = args.rotate
    if args.height:
        settings.height_mm = args.height
    if not settings.url:
        ap.error("give the IP Webcam address (it is saved for next time)")
    settings.save()

    print(f"Connecting to {settings.url} ...")
    cam = IPWebcam(settings.url, settings.rotate_deg)
    print("Streaming. Click the window, then S save, K mask, L lag, C calibrate, X quit.")
    Path("frames").mkdir(exist_ok=True)
    show_mask, message, message_until = False, "", 0.0
    ground = settings.ground()

    def say(text: str) -> None:
        nonlocal message, message_until
        print(" ", text)
        message, message_until = text, time.monotonic() + 4

    try:
        while True:
            frame = cam.read()
            det = find_red_brick(frame.image)
            if show_mask:
                view = cv2.cvtColor(red_mask(frame.image), cv2.COLOR_GRAY2BGR)
            else:
                view = draw_detection(frame.image, det)
            if det is not None:
                spot = ground.to_floor(det.centre[0], det.y + det.h, frame.image.shape[1], frame.image.shape[0])
                if spot:
                    tag = "" if ground.calibrated else " (uncalibrated)"
                    cv2.putText(view, f"~{spot[0]:.0f} mm ahead{tag}", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
            stats = f"{cam.fps:4.1f} fps  frame age {frame.age_s * 1000:3.0f} ms"
            cv2.putText(view, stats, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, stats, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            if message and time.monotonic() < message_until:
                cv2.putText(view, message, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.imshow("Reboot3 - look", view)

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("x"), 27) or cv2.getWindowProperty("Reboot3 - look", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                name = Path("frames") / time.strftime("frame_%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(str(name), frame.image)
                say(f"saved {name}")
            elif key == ord("k"):
                show_mask = not show_mask
            elif key == ord("l"):
                say(f"snapshot round trip {cam.snapshot_seconds() * 1000:.0f} ms")
            elif key == ord("c"):
                if det is None:
                    say("calibrate: no red brick in view")
                else:
                    tilt = ground.solve_tilt(det.y + det.h, frame.image.shape[0], args.distance)
                    settings.tilt_deg, settings.calibrated = tilt, True
                    settings.save()
                    say(f"calibrated: tilt {tilt:.1f} deg at height {settings.height_mm:.0f} mm (saved)")
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
