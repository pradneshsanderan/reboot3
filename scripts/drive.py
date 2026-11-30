"""Drive the robot from the keyboard.

    python scripts/drive.py [COM8]      real brick
    python scripts/drive.py --fake      simulated robot, no hardware

Each key press is one small, bounded move, so letting go of the keyboard can never
leave the robot driving.
"""

from __future__ import annotations

import sys

from reboot3.brick import Brick, EV3Brick, FakeBrick, SafetyError

STEP_MM = 50
STEP_DEG = 15
ARM_DEG = 45

HELP = f"""
  up / W      forward {STEP_MM} mm        down / S    back {STEP_MM} mm
  left / A    turn left {STEP_DEG} deg     right / D   turn right {STEP_DEG} deg
  Q / E       arm -{ARM_DEG} / +{ARM_DEG} deg      space       stop everything
  C           read colour          G           read gyro heading
  T           read touch sensor    B           battery
  H           this help            X           quit
"""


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


def handle(brick: Brick, key: str) -> str | None:
    actions = {
        "w": lambda: brick.drive(STEP_MM).summary(),
        "s": lambda: brick.drive(-STEP_MM).summary(),
        "a": lambda: brick.turn(-STEP_DEG).summary(),
        "d": lambda: brick.turn(STEP_DEG).summary(),
        "q": lambda: brick.move_arm(-ARM_DEG).summary(),
        "e": lambda: brick.move_arm(ARM_DEG).summary(),
        " ": lambda: (brick.stop(), "stopped")[1],
        "c": lambda: f"colour: {brick.colour()}",
        "g": lambda: f"heading: {brick.heading():.0f} deg",
        "t": lambda: f"touch: {'pressed' if brick.is_pressed() else 'not pressed'}",
        "b": lambda: f"battery: {brick.battery_volts():.2f} V",
        "h": lambda: HELP,
    }
    action = actions.get(key)
    return action() if action else None


def main() -> None:
    args = sys.argv[1:]
    if "--fake" in args:
        brick: Brick = FakeBrick()
        print("Simulated robot.")
    else:
        port = args[0] if args else "COM8"
        print(f"Connecting to {port}...")
        brick = EV3Brick.connect(port)

    with brick:
        volts = brick.battery_volts()
        print(f"Connected. Battery {volts:.2f} V.")
        if volts < brick.config.low_battery_volts:
            print("Warning: battery is low, motors will be weak.")
        print(HELP)
        while True:
            key = read_key()
            if key in ("x", "\x03"):  # x or Ctrl+C
                break
            try:
                out = handle(brick, key)
            except SafetyError as e:
                out = f"refused: {e}"
            if out:
                print(" ", out)
    print("Motors stopped. Bye.")


if __name__ == "__main__":
    main()
