"""Build a RobotSession for the real robot or the simulator, from command-line flags."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..brick import EV3Brick, FakeBrick, RobotConfig
from ..brick.fake import FakeWorld
from .prompts import DEFAULT_MISSION, MISSIONS
from .tools import CameraEyes, RobotSession, SimEyes

# The simulated robot matches the real rover: wheels on A/B, ultrasonic 1, gyro 2.
SIM_CONFIG = RobotConfig(left_motor="A", right_motor="B", arm_motor=None, touch_port=None,
                         gyro_port=2, colour_port=None, ultrasonic_port=1)
# Off to the left, out of view at the start, so the agent has to search.
SIM_BRICK_AT = (-500.0, 700.0)
SIM_WALL_AFTER_MM = 1500.0


def add_robot_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--port", default="COM8", help="the brick's Bluetooth COM port")
    ap.add_argument("--sim", action="store_true", help="simulated robot and camera, no hardware")
    ap.add_argument("--brick-at", default=None, metavar="X,Y",
                    help=f"simulator only: where the brick is, mm (default {SIM_BRICK_AT[0]:g},{SIM_BRICK_AT[1]:g})")
    ap.add_argument("--camera", default="saved",
                    help="phone camera address, 'saved' (camera.json, the default) or 'none'")
    ap.add_argument("--mission", default=DEFAULT_MISSION, choices=sorted(MISSIONS))
    ap.add_argument("--no-photos", action="store_true", help="don't save a photo for every look")
    ap.add_argument("--max-calls", type=int, default=0,
                    help="end a run after this many tool calls (default 0: no limit)")
    ap.add_argument("--runs-dir", default="runs", help="where each run's log folder goes (default runs/)")


def sim_session(brick_at=SIM_BRICK_AT, **kwargs) -> RobotSession:
    world = FakeWorld(wall_after_mm=SIM_WALL_AFTER_MM)
    brick = FakeBrick(SIM_CONFIG, world)
    return RobotSession(brick, SimEyes(world, tuple(brick_at)), **kwargs)


def open_session(args: argparse.Namespace, agent: str, model: str | None = None,
                 log=lambda msg: print(msg, file=sys.stderr)) -> RobotSession:
    common = dict(agent=agent, model=model, mission=args.mission, save_photos=not args.no_photos,
                  runs_dir=Path(getattr(args, "runs_dir", "runs")), max_calls=getattr(args, "max_calls", 0))
    if args.sim:
        brick_at = SIM_BRICK_AT
        if args.brick_at:
            brick_at = tuple(float(v) for v in args.brick_at.split(","))
        log(f"Simulated robot; brick at {brick_at[0]:g},{brick_at[1]:g} mm.")
        return sim_session(brick_at, **common)

    log(f"Connecting to the brick on {args.port}...")
    brick = EV3Brick.connect(args.port)
    log(f"Wiring: {brick.config.describe()}. Battery {brick.battery_volts():.2f} V.")
    eyes, error = None, None
    if args.camera != "none":
        try:
            from ..eyes import CameraSettings, IPWebcam

            settings = CameraSettings.load()
            if args.camera != "saved":
                settings.url = args.camera
            if not settings.url:
                raise ConnectionError("no camera address: run look.py first or pass --camera")
            eyes = CameraEyes(IPWebcam(settings.url, settings.rotate_deg), settings)
            log(f"Camera {settings.url}" + ("" if settings.calibrated else " (floor not calibrated)"))
        except (ConnectionError, ImportError) as e:
            error = str(e)
            log(f"No camera: {error}")
    return RobotSession(brick, eyes, camera_error=error, **common)
