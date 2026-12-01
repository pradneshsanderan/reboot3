"""Drive the robot from the keyboard and watch it on a live map.

    python scripts/drive.py COM8                       real brick, map window
    python scripts/drive.py COM8 --camera              + the phone camera (address from camera.json)
    python scripts/drive.py COM8 --camera http://192.168.0.207:8080 --rotate 90
    python scripts/drive.py --fake                     simulated robot, no hardware
    python scripts/drive.py COM8 --console             no windows, keys in the terminal

The wiring is read from the brick, so any layout with two large motors works.
Each key press is one small, bounded move, so letting go of the keyboard can
never leave the robot driving. Every run saves its moves and the final map to
runs/drive_<time>/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from reboot3.brick import Brick, BrickError, EV3Brick, FakeBrick, MissingDevice, RobotConfig, SafetyError
from reboot3.brick.fake import FakeWorld
from reboot3.map import Tracker

STEP_MM = 50
STEP_DEG = 15
ARM_DEG = 45

HELP = f"""\
up / W     forward {STEP_MM} mm      down / S   back {STEP_MM} mm
left / A   turn left {STEP_DEG} deg   right / D  turn right {STEP_DEG} deg
Q / E      arm -/+{ARM_DEG} deg      space      stop everything
U          ultrasonic distance  G          gyro heading
C          colour   T  touch    B          battery
M          save the map now     H          this help
X / Esc    quit"""

# The simulated robot matches the real rover: wheels on A/B, ultrasonic 1, gyro 2,
# with a wall 1.2 m ahead so the ultrasonic has something to find.
FAKE_CONFIG = RobotConfig(left_motor="A", right_motor="B", arm_motor=None, touch_port=None,
                          gyro_port=2, colour_port=None, ultrasonic_port=1)


def actions(tracker: Tracker, save_map) -> dict:
    brick = tracker.brick

    def ultrasonic() -> str:
        d = tracker.scan()
        return "ultrasonic: nothing in range" if d is None else f"ultrasonic: {d:.0f} mm ahead"

    return {
        "w": lambda: tracker.drive(STEP_MM).summary(),
        "s": lambda: tracker.drive(-STEP_MM).summary(),
        "a": lambda: tracker.turn(-STEP_DEG).summary(),
        "d": lambda: tracker.turn(STEP_DEG).summary(),
        "q": lambda: brick.move_arm(-ARM_DEG).summary(),
        "e": lambda: brick.move_arm(ARM_DEG).summary(),
        " ": lambda: (brick.stop(), "stopped")[1],
        "u": ultrasonic,
        "g": lambda: f"gyro heading: {brick.heading():.0f} deg (map heading {tracker.pose.heading_deg:.0f})",
        "c": lambda: f"colour: {brick.colour()}",
        "t": lambda: f"touch: {'pressed' if brick.is_pressed() else 'not pressed'}",
        "b": lambda: f"battery: {brick.battery_volts():.2f} V",
        "m": lambda: f"map saved to {save_map()}",
        "h": lambda: HELP,
    }


def run_action(table: dict, key: str) -> str | None:
    action = table.get(key)
    if action is None:
        return None
    try:
        return action()
    except SafetyError as e:
        return f"refused: {e}"
    except MissingDevice as e:
        return f"can't: {e}"
    except BrickError as e:
        return f"brick error: {e}"


# --- console mode -------------------------------------------------------------

def read_key() -> str:
    """One key press, with arrow keys mapped to w/a/s/d."""
    if sys.platform == "win32":
        import msvcrt

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # arrow keys arrive as a prefix + code
            return {"H": "w", "P": "s", "K": "a", "M": "d"}.get(msvcrt.getwch(), "")
        return ch.lower()

    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            return {"[A": "w", "[B": "s", "[D": "a", "[C": "d"}.get(seq, "")
        return ch.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def console_loop(table: dict, tracker: Tracker) -> None:
    print(HELP)
    while True:
        key = read_key()
        if key in ("x", "\x03", "\x1b"):
            return
        out = run_action(table, key)
        if out:
            p = tracker.pose
            print(f"  {out}\n    at x {p.x_mm:.0f} y {p.y_mm:.0f} mm, heading {p.heading_deg:.0f} deg")


# --- window mode --------------------------------------------------------------

# cv2.waitKeyEx codes for the arrow keys (Windows, then Linux/GTK).
ARROWS = {2490368: "w", 2621440: "s", 2424832: "a", 2555904: "d",
          65362: "w", 65364: "s", 65361: "a", 65363: "d"}


def window_loop(table: dict, tracker: Tracker, camera, settings) -> None:
    import cv2
    import numpy as np

    from reboot3.eyes import draw_detection, find_red_brick
    from reboot3.map.render import render_map

    ground = settings.ground() if settings else None
    status = ["Click this window, then drive with the arrow keys. H for help."]
    show_help = False
    last_move_at = 0.0
    pending_sighting = False

    def wrap(text: str, width: int) -> list[str]:
        out = []
        for line in text.splitlines():
            while len(line) > width:
                out.append(line[:width])
                line = "  " + line[width:]
            out.append(line)
        return out

    while True:
        panels = []
        height = 640
        if camera is not None:
            frame = camera.read()
            det = find_red_brick(frame.image) if frame else None
            if frame is not None:
                # After a move, wait for a frame taken after the robot stopped, then
                # put the brick (if seen) on the map.
                if pending_sighting and frame.received_at > last_move_at + 0.15:
                    pending_sighting = False
                    if det is not None and ground is not None:
                        h_img, w_img = frame.image.shape[:2]
                        spot = ground.to_floor(det.centre[0], det.y + det.h, w_img, h_img)
                        if spot:
                            tracker.add_mark(spot[0] + settings.lens_ahead_mm, spot[1], "brick")
                view = draw_detection(frame.image, det)
                height = view.shape[0]
                panels.append(view)
        map_img = render_map(tracker, (480, height))
        if show_help:
            overlay = map_img.copy()
            cv2.rectangle(overlay, (0, 70), (480, 70 + 18 * 8), (255, 255, 255), -1)
            map_img = cv2.addWeighted(overlay, 0.85, map_img, 0.15, 0)
            for i, line in enumerate(HELP.splitlines()):
                cv2.putText(map_img, line, (8, 86 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        panels.append(map_img)
        screen = np.hstack(panels)
        bar = np.full((44, screen.shape[1], 3), 235, np.uint8)
        for i, line in enumerate(wrap(status[-1], screen.shape[1] // 8)[:2]):
            cv2.putText(bar, line, (8, 17 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.imshow("Reboot3 - drive", np.vstack([screen, bar]))

        code = cv2.waitKeyEx(20)
        if cv2.getWindowProperty("Reboot3 - drive", cv2.WND_PROP_VISIBLE) < 1:
            return  # window closed with the mouse
        if code == -1:
            continue
        key = ARROWS.get(code) or (chr(code & 0xFF).lower() if code & 0xFF < 128 else "")
        if key in ("x", "\x1b"):
            return
        if key == "h":
            show_help = not show_help
            continue
        out = run_action(table, key)
        if out:
            print(" ", out)
            status.append(out)
            if key in "wsad":
                last_move_at, pending_sighting = time.monotonic(), camera is not None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default="COM8", help="the brick's Bluetooth COM port")
    ap.add_argument("--fake", action="store_true", help="simulated robot, no hardware")
    ap.add_argument("--camera", nargs="?", const="saved", help="show the phone camera (address, or saved one)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="clockwise frame rotation")
    ap.add_argument("--console", action="store_true", help="no windows: keys and output in the terminal")
    ap.add_argument("--no-gyro", action="store_true", help="map from the wheels only, even if a gyro answers")
    args = ap.parse_args()

    if args.fake:
        brick: Brick = FakeBrick(FAKE_CONFIG, FakeWorld(wall_after_mm=1200))
        print("Simulated robot.")
    else:
        print(f"Connecting to {args.port}...")
        brick = EV3Brick.connect(args.port)
    print(f"Wiring: {brick.config.describe()}")

    run_dir = Path("runs") / time.strftime("drive_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    camera = settings = None
    with brick:
        volts = brick.battery_volts()
        print(f"Battery {volts:.2f} V.")
        if volts < brick.config.low_battery_volts:
            print("Warning: battery is low, motors will be weak.")
        tracker = Tracker(brick, use_gyro=False if args.no_gyro else None, log_path=run_dir / "moves.jsonl")
        print(f"Mapping heading from the {'gyro' if tracker.use_gyro else 'wheel counts'}.")

        def save_map() -> Path:
            import cv2

            from reboot3.map.render import render_map
            path = run_dir / "map.png"
            cv2.imwrite(str(path), render_map(tracker, (800, 800)))
            return path

        try:
            if args.console:
                console_loop(actions(tracker, save_map), tracker)
            else:
                if args.camera:
                    from reboot3.eyes import CameraSettings, IPWebcam

                    settings = CameraSettings.load()
                    if args.camera != "saved":
                        settings.url = args.camera
                    if args.rotate is not None:
                        settings.rotate_deg = args.rotate
                    if not settings.url:
                        sys.exit("No camera address: pass --camera http://<phone>:8080 or run look.py first.")
                    print(f"Camera {settings.url} (rotate {settings.rotate_deg})"
                          + ("" if settings.calibrated else ", floor not calibrated: brick positions are rough"))
                    camera = IPWebcam(settings.url, settings.rotate_deg)
                window_loop(actions(tracker, save_map), tracker, camera, settings)
        finally:
            if camera is not None:
                camera.close()
            try:
                print(f"Map saved to {save_map()}")
            except ImportError:
                pass
            if tracker.gyro_rejects:
                print(f"Ignored {tracker.gyro_rejects} gyro reading(s) that disagreed with the wheels.")
    print(f"Motors stopped. Moves logged to {run_dir / 'moves.jsonl'}. Bye.")


if __name__ == "__main__":
    main()
