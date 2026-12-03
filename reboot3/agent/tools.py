"""The robot's tools for an AI agent: one set shared by every agent.

Claude Code reaches them through the MCP server (scripts/mcp_server.py) and
local models through the Ollama loop (scripts/agent_ollama.py). Both get the
same names, descriptions and limits, and both log to runs/ in the same format,
so runs can be compared fairly.

Every tool returns a JSON-friendly dict. Refusals and hardware errors come
back as {"ok": false, "error": ...} instead of raising, so a model can read
what went wrong and try something else.

Directions: positive turn degrees and positive bearings are to the RIGHT, so
`turn(bearing_deg)` faces whatever was seen.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

from ..brick import Brick, BrickError, MissingDevice, SafetyError
from ..map import Tracker

# Limits for the agent, tighter than the driver's own.
MAX_DRIVE_MM = 500.0
MAX_TURN_DEG = 180.0
TURN_TOLERANCE_DEG = 3.0  # turns are topped up while the gyro says they're further off than this
CLEARANCE_MM = 150.0  # forward drives stop this far short of anything the ultrasonic sees
SCAN_STEP_DEG = 45.0  # the camera sees about 53 deg across, so 8 steps cover a full circle

# Tool profiles, to measure what the tool design is worth. 'bounded' is the normal
# one. 'coarse' allows drives up to the driver's own 1500 mm limit and drops the
# prompt's advice to approach in small steps; every safety stop stays.
TOOL_PROFILES = {"bounded": 500.0, "coarse": 1500.0}


def tool_specs(max_drive_mm: float = MAX_DRIVE_MM) -> list[dict]:
    return [
    {
        "name": "look",
        "description": (
            "Take a photo with the robot's camera and check it for the red brick. Returns whether "
            "the brick is in view, its bearing (degrees, positive = to the right, so turn(bearing) "
            "faces it) and its distance from the robot's centre in mm, plus what the ultrasonic "
            "sensor reads straight ahead. The camera sees about 26 deg to each side and cannot see "
            "the floor closer than about 150 mm."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "scan",
        "description": (
            "Turn on the spot through a full circle in 45 deg steps, looking at each step, and "
            "end facing the way you started. Use it when the brick isn't in view. Returns the "
            "nearest brick sighting (bearing and distance from where the robot now faces) and "
            "the ultrasonic reading in each direction. Slow (about 8 turns)."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "drive",
        "description": (
            f"Drive straight. Positive mm = forward, negative = backward. At most {max_drive_mm:.0f} "
            f"mm per call. Forward drives stop {CLEARANCE_MM:.0f} mm short of anything the "
            "ultrasonic sensor sees, and report it. Returns how far the robot really moved."
        ),
        "parameters": {
            "type": "object",
            "properties": {"distance_mm": {"type": "number", "description": "mm, positive = forward"}},
            "required": ["distance_mm"],
        },
    },
    {
        "name": "turn",
        "description": (
            f"Turn on the spot. Positive degrees = right (clockwise), negative = left. At most "
            f"{MAX_TURN_DEG:.0f} deg per call. Returns the measured turn (gyro)."
        ),
        "parameters": {
            "type": "object",
            "properties": {"degrees": {"type": "number", "description": "positive = right"}},
            "required": ["degrees"],
        },
    },
    {
        "name": "where_am_i",
        "description": (
            "The robot's position and heading since the mission started (start = x 0, y 0, "
            "heading 0; x is to the right of the start direction), distance travelled, battery, "
            "the ultrasonic reading ahead, and where the red brick was last seen, as a bearing "
            "and distance from the robot now."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "stop",
        "description": "Stop both motors immediately.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "mission_done",
        "description": (
            "Call once when the mission is finished, or when you give up. success = true only if "
            "you believe the mission was achieved. Ends the run and saves its log."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "success": {"type": "boolean"},
                "note": {"type": "string", "description": "one or two sentences on what happened"},
            },
            "required": ["success", "note"],
        },
    },
    ]


TOOL_SPECS: list[dict] = tool_specs()
TOOL_NAMES = [t["name"] for t in TOOL_SPECS]


# --- seeing -------------------------------------------------------------------

@dataclass
class Sighting:
    """The brick as seen from the robot's centre (the midpoint between the wheels)."""

    bearing_deg: float  # positive = right
    distance_mm: float | None  # None if it's too near the horizon to place on the floor
    near: bool = False  # at the bottom edge of the view: close enough to stop by

    def forward_right(self) -> tuple[float, float] | None:
        if self.distance_mm is None:
            return None
        b = math.radians(self.bearing_deg)
        return self.distance_mm * math.cos(b), self.distance_mm * math.sin(b)


class Eyes(Protocol):
    def see(self, after: float = 0.0, save_to: Path | None = None) -> Sighting | None:
        """Look for the brick in a frame taken after time.monotonic() `after`."""


class CameraEyes:
    """The phone camera plus the red-brick detector and the floor calibration."""

    # A 2x4 brick measures 32 x 16 mm and shows as roughly 35-45 mm across on
    # the real robot's frames. Anything that would be under this size at the
    # distance it appears to be is a speck of something else (bedsheet flowers
    # came out at ~10 mm).
    MIN_BRICK_MM = 20.0

    def __init__(self, camera, settings, settle_s: float = 0.3, wait_s: float = 2.0):
        self.camera = camera
        self.settings = settings
        self.ground = settings.ground()
        self.settle_s = settle_s  # the stream lags; ignore frames from just after a move
        self.wait_s = wait_s

    def see(self, after: float = 0.0, save_to: Path | None = None) -> Sighting | None:
        from ..eyes import draw_detection, find_red_bricks

        deadline = time.monotonic() + self.wait_s
        frame = self.camera.read()
        while (frame is None or frame.received_at < after + self.settle_s) and time.monotonic() < deadline:
            time.sleep(0.03)
            frame = self.camera.read()
        if frame is None:
            raise BrickError("no picture from the camera")
        h, w = frame.image.shape[:2]
        det, spot = None, None
        for candidate in find_red_bricks(frame.image):
            spot = self.ground.to_floor(candidate.centre[0], candidate.y + candidate.h, w, h)
            if self.size_mm(candidate, spot) >= self.MIN_BRICK_MM:
                det = candidate
                break
        if save_to is not None:
            import cv2

            cv2.imwrite(str(save_to), draw_detection(frame.image, det))
            # The raw frame too, so a wrong call can be checked pixel by pixel later.
            cv2.imwrite(str(save_to.with_name(save_to.stem + "_raw" + save_to.suffix)), frame.image)
        if det is None:
            return None
        cx = det.centre[0]
        if spot is None:
            bearing = math.degrees(math.atan2(cx - w / 2, self.ground.focal_px))
            return Sighting(round(bearing, 1), None, det.near)
        forward = spot[0] + self.settings.lens_ahead_mm
        right = spot[1]
        return Sighting(round(math.degrees(math.atan2(right, forward)), 1),
                        round(math.hypot(forward, right)), det.near)

    def size_mm(self, det, spot: tuple[float, float] | None) -> float:
        """Roughly how big the blob is in the real world, from its pixel size and how
        far from the lens it sits. Infinite when that can't be told: near the
        horizon, or cut off by the bottom edge of the frame."""
        if spot is None or det.near:
            return math.inf
        slant = math.hypot(self.ground.height_mm, spot[0], spot[1])
        return max(det.w, det.h) * slant / self.ground.focal_px


@dataclass(frozen=True)
class SimRealism:
    """How much the simulator behaves like the real robot. IDEAL is a perfect
    camera and perfect wheels. REALISTIC is set from the real robot where it has
    been measured, and assumed where it hasn't (marked)."""

    max_range_mm: float = 2500.0  # how far the camera can spot the brick
    distance_sd: float = 0.0  # error of a sighting's distance, as a fraction
    bearing_sd_deg: float = 0.0  # error of a sighting's bearing
    miss_rate: float = 0.0  # chance a look misses a brick that is in view
    false_alarm_rate: float = 0.0  # chance a look reports a brick where there is none
    turn_sd: float = 0.0  # random slip per turn, as a fraction
    drive_sd: float = 0.0  # random slip per drive, as a fraction
    # Distance over-read that grows with range, like a camera whose tilt has shifted:
    # sightings read (1 + far_overread_per_mm * (d - 150)) times the true distance d.
    far_overread_per_mm: float = 0.0


IDEAL = SimRealism()
REALISTIC = SimRealism(
    max_range_mm=1200.0,  # measured: the real camera first spotted the brick at 1176 mm
    distance_sd=0.06,  # assumed; checked against tape measurements in the real trials
    bearing_sd_deg=1.5,  # assumed; the real looks agreed to within ~2 deg
    miss_rate=0.05,  # assumed
    false_alarm_rate=0.03,  # assumed: pink bedsheet flowers once passed for the brick
    turn_sd=0.03,  # measured: real turns of 6-90 deg landed within 2 deg
    drive_sd=0.03,  # assumed
)
# REALISTIC plus the camera fault found in the real trials: accurate up close
# (1.04x at ~200 mm, against a tape) but a median 1.45x at 430-670 mm and up to
# 2.16x, as the phone mount's tilt had shifted. A straight line through those.
TILTED_CAMERA = replace(REALISTIC, far_overread_per_mm=0.0012)
REALISM = {"ideal": IDEAL, "realistic": REALISTIC, "tilted-camera": TILTED_CAMERA}


class SimEyes:
    """A pretend camera for the simulated robot: sees a brick placed on the fake floor."""

    def __init__(self, world, brick_xy: tuple[float, float], half_fov_deg: float = 26.5,
                 min_forward_mm: float = 150.0, realism: SimRealism = IDEAL, rng=None):
        import random

        self.world = world
        self.brick_xy = brick_xy
        self.half_fov_deg = half_fov_deg
        self.min_forward_mm = min_forward_mm
        self.realism = realism
        self.max_range_mm = realism.max_range_mm
        self.rng = rng or random.Random()

    def relative(self) -> tuple[float, float]:
        """(bearing deg, distance mm) of the brick from the robot's true pose."""
        dx, dy = self.brick_xy[0] - self.world.x_mm, self.brick_xy[1] - self.world.y_mm
        bearing = math.degrees(math.atan2(dx, dy)) - self.world.heading_deg
        return _wrap(bearing), math.hypot(dx, dy)

    def see(self, after: float = 0.0, save_to: Path | None = None) -> Sighting | None:
        r, rng = self.realism, self.rng
        bearing, dist = self.relative()
        forward = dist * math.cos(math.radians(bearing))
        in_view = abs(bearing) <= self.half_fov_deg and forward >= self.min_forward_mm and dist <= self.max_range_mm
        if in_view and r.miss_rate and rng.random() < r.miss_rate:
            in_view = False
        if not in_view:
            if r.false_alarm_rate and rng.random() < r.false_alarm_rate:
                # Something brick-coloured on the floor somewhere in view.
                fake_b = rng.uniform(-self.half_fov_deg, self.half_fov_deg)
                fake_d = rng.uniform(250, min(900, self.max_range_mm))
                return Sighting(round(fake_b, 1), round(fake_d), near=False)
            return None
        # The real camera calls it near when its bottom edge reaches the bottom of the
        # frame, about 170-200 mm ahead of the robot's centre.
        near = forward < 200
        if r.far_overread_per_mm:
            dist *= 1 + r.far_overread_per_mm * max(dist - 150, 0)
        if r.distance_sd:
            dist *= 1 + rng.gauss(0, r.distance_sd)
        if r.bearing_sd_deg:
            bearing += rng.gauss(0, r.bearing_sd_deg)
        return Sighting(round(bearing, 1), round(dist), near=near)


def _wrap(deg: float) -> float:
    """Angle in (-180, 180]."""
    deg = (deg + 180) % 360 - 180
    return 180.0 if deg == -180 else deg


# --- the session ----------------------------------------------------------------

class RobotSession:
    """Runs tool calls against one robot and logs them.

    A run starts at the first tool call and ends at mission_done (or close()).
    Its log goes to runs/agent_<time>_<agent>/: steps.jsonl (every tool call and
    result), moves.jsonl (the map tracker), photos from look/scan, map.png and
    summary.json. The robot's current spot is the origin of each new run.
    """

    def __init__(self, brick: Brick, eyes: Eyes | None = None, *, agent: str = "unknown",
                 model: str | None = None, mission: str | None = None,
                 runs_dir: Path = Path("runs"), save_photos: bool = True,
                 camera_error: str | None = None, max_calls: int = 0, tool_profile: str = "bounded"):
        self.brick = brick
        self.tool_profile = tool_profile
        self.max_drive_mm = TOOL_PROFILES[tool_profile]
        self.tool_specs = tool_specs(self.max_drive_mm)
        # With max_calls, a run ends after that many tool calls, and later calls are
        # refused (they don't start a new run), so every agent gets the same budget.
        self.max_calls = max_calls
        self.call_limit_hit = False
        self.eyes = eyes
        self.camera_error = camera_error
        self.agent, self.model, self.mission = agent, model, mission
        self.runs_dir = runs_dir
        self.save_photos = save_photos
        if brick.config.min_clearance_mm < CLEARANCE_MM:
            brick.config = replace(brick.config, min_clearance_mm=CLEARANCE_MM)
        self.tracker: Tracker | None = None
        self.run_dir: Path | None = None
        self._last_move = 0.0

    # --- run lifecycle ------------------------------------------------------
    def start_run(self) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        label = "_".join(_slug(p) for p in (self.agent, self.model) if p)
        self.run_dir = self.runs_dir / f"agent_{stamp}_{label}"
        n = 2
        while self.run_dir.exists():
            self.run_dir = self.runs_dir / f"agent_{stamp}_{label}_{n}"
            n += 1
        self.run_dir.mkdir(parents=True)
        self.tracker = Tracker(self.brick, log_path=self.run_dir / "moves.jsonl", scan_after_moves=False)
        self._started = time.time()
        self._steps = 0
        self._errors = 0
        self._tools: Counter = Counter()
        self._outcome: dict | None = None
        self._closest_mm: float | None = None
        self._log({"event": "start", "agent": self.agent, "model": self.model, "mission": self.mission,
                   "robot": self.brick.config.describe(), "gyro": self.tracker.use_gyro,
                   "camera": self.eyes is not None})
        return self.run_dir

    def end_run(self, success: bool | None = None, note: str = "") -> dict | None:
        """Write summary.json and map.png. Returns the summary (None if no run is open)."""
        if self.tracker is None:
            return None
        self._outcome = self._outcome or {"success_claimed": success, "note": note}
        summary = self.summary()
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        try:
            import cv2

            from ..map.render import render_map
            cv2.imwrite(str(self.run_dir / "map.png"), render_map(self.tracker, (800, 800)))
        except ImportError:
            pass
        self.tracker = None
        return summary

    def summary(self) -> dict:
        p = self.tracker.pose
        out = {
            "agent": self.agent, "model": self.model, "mission": self.mission,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._started)),
            "seconds": round(time.time() - self._started, 1),
            "tool_calls": self._steps, "errors": self._errors, "tools": dict(self._tools),
            "distance_travelled_mm": round(self.tracker.distance_travelled_mm()),
            "final_pose": {"x_mm": round(p.x_mm), "y_mm": round(p.y_mm), "heading_deg": round(p.heading_deg, 1)},
            **(self._outcome or {"success_claimed": None, "note": "run not finished"}),
        }
        if isinstance(self.eyes, SimEyes):  # the simulator knows the truth
            bearing, dist = self.eyes.relative()
            out["sim"] = {"final_distance_to_brick_mm": round(dist),
                          "final_bearing_deg": round(bearing, 1),
                          "closest_to_brick_mm": round(self._closest_mm if self._closest_mm is not None else dist),
                          "brick_at": list(self.eyes.brick_xy)}
        return out

    def close(self) -> None:
        if self.tracker is not None:
            self.end_run(None, "session closed before mission_done")
        self.brick.close()
        camera = getattr(self.eyes, "camera", None)
        if camera is not None:
            camera.close()

    # --- calling tools ------------------------------------------------------
    def call(self, name: str, args: dict | None = None) -> dict:
        """Run one tool and log it. Never raises for bad input or hardware trouble."""
        if self.call_limit_hit:
            return {"ok": False, "error": f"the run is over: it used all {self.max_calls} tool calls"}
        if self.tracker is None:
            self.start_run()
        args = dict(args or {})
        self._steps += 1
        self._tools[name] += 1
        started = time.time()
        try:
            fn = getattr(self, f"tool_{name}", None) if name in TOOL_NAMES else None
            if fn is None:
                result = {"ok": False, "error": f"unknown tool {name!r}; tools are {', '.join(TOOL_NAMES)}"}
            else:
                result = fn(**_clean_args(name, args))
        except (SafetyError, MissingDevice, BrickError, ValueError, TypeError) as e:
            result = {"ok": False, "error": str(e)}
        if result.get("ok") is False:
            self._errors += 1
        self._track_truth()
        run_dir = self.run_dir
        self._log({"event": "tool", "step": self._steps, "tool": name, "args": args, "result": result,
                   "seconds": round(time.time() - started, 2)}, run_dir)
        if name == "mission_done" and result.get("ok"):
            result["summary"] = self.end_run()
        elif self.max_calls and self._steps >= self.max_calls:
            self.brick.stop()
            self.call_limit_hit = True
            result["summary"] = self.end_run(None, f"stopped: reached the limit of {self.max_calls} tool calls")
            result["note"] = "that was the last tool call allowed; the run is over"
        return result

    def note(self, text: str) -> None:
        """Log what the model said between tool calls."""
        if self.call_limit_hit:
            return
        if self.tracker is None:
            self.start_run()
        self._log({"event": "say", "text": text})

    # --- the tools ----------------------------------------------------------
    def tool_drive(self, distance_mm: float) -> dict:
        if abs(distance_mm) > self.max_drive_mm:
            return {"ok": False, "error": f"at most {self.max_drive_mm:.0f} mm per drive; split it into steps"}
        before = self.tracker.pose
        result = self.tracker.drive(distance_mm)
        self._last_move = time.monotonic()
        after = self.tracker.pose
        moved = math.hypot(after.x_mm - before.x_mm, after.y_mm - before.y_mm)
        out = {"ok": True, "moved_mm": round(math.copysign(moved, distance_mm)), "completed": result.completed}
        if result.blocked:
            out["note"] = (f"stopped short: something {result.obstacle_mm:.0f} mm ahead"
                           if result.obstacle_mm is not None else "stopped short: something ahead")
        elif result.stalled:
            out["note"] = "stopped early: a wheel stalled (hit something?)"
        elif not result.completed:
            out["note"] = result.summary()
        return out | {"pose": self._pose()}

    def tool_turn(self, degrees: float) -> dict:
        if abs(degrees) > MAX_TURN_DEG:
            return {"ok": False, "error": f"at most {MAX_TURN_DEG:.0f} deg per turn"}
        before = self.tracker.pose.heading_deg
        result = self.tracker.turn(degrees, correct_beyond=TURN_TOLERANCE_DEG)
        self._last_move = time.monotonic()
        out = {"ok": True, "turned_deg": round(self.tracker.pose.heading_deg - before, 1),
               "completed": result.completed}
        if not result.completed:
            out["note"] = result.summary()
        return out | {"pose": self._pose()}

    def tool_look(self) -> dict:
        sighting = self._see("look")
        out = {"ok": True, **self._describe(sighting)}
        out["ultrasonic_ahead_mm"] = self._ultrasonic()
        return out

    def tool_scan(self) -> dict:
        steps = round(360 / SCAN_STEP_DEG)
        seen: list[tuple[float, float, float | None, bool]] = []  # world x, y (or angle), distance, near
        ultrasonic = []
        start_heading = self.tracker.pose.heading_deg
        for i in range(steps):
            s = self._see(f"scan{i}")
            pose = self.tracker.pose
            ultrasonic.append({"direction_deg": round(_wrap(pose.heading_deg - start_heading)),
                               "mm": self._ultrasonic()})
            if s is not None:
                fr = s.forward_right()
                if fr is not None:
                    x, y = pose.ahead(*fr)
                    seen.append((x, y, s.distance_mm, s.near))
                else:
                    seen.append((pose.heading_deg + s.bearing_deg, math.nan, None, s.near))
            self.tracker.turn(SCAN_STEP_DEG, correct_beyond=TURN_TOLERANCE_DEG)
            self._last_move = time.monotonic()
        out = {"ok": True, "brick_seen": bool(seen), "times_seen": len(seen)}
        if seen:
            placed = [s for s in seen if s[2] is not None]
            if placed:
                x, y, _, near = min(placed, key=lambda s: s[2])
                out |= self._relative(x, y) | {"near": near}
            else:
                angle = seen[0][0]
                out |= {"bearing_deg": round(_wrap(angle - self.tracker.pose.heading_deg), 1),
                        "distance_mm": None, "note": "seen far off, distance unknown"}
        out["ultrasonic"] = ultrasonic
        out["pose"] = self._pose()
        return out

    def tool_where_am_i(self) -> dict:
        out = {"ok": True, "pose": self._pose(),
               "distance_travelled_mm": round(self.tracker.distance_travelled_mm()),
               "ultrasonic_ahead_mm": self._ultrasonic()}
        try:
            volts = self.brick.battery_volts()
            out["battery_volts"] = round(volts, 2)
            if volts < self.brick.config.low_battery_volts:
                out["battery_warning"] = "battery low: moves may fall short"
        except BrickError:
            pass
        bricks = [m for m in self.tracker.marks if m.kind == "brick"]
        if bricks:
            last = bricks[-1]
            out["brick_last_seen"] = self._relative(last.x_mm, last.y_mm) | {
                "at": {"x_mm": round(last.x_mm), "y_mm": round(last.y_mm)}}
        else:
            out["brick_last_seen"] = None
        return out

    def tool_stop(self) -> dict:
        self.brick.stop()
        return {"ok": True}

    def tool_mission_done(self, success: bool, note: str = "") -> dict:
        self._outcome = {"success_claimed": bool(success), "note": note}
        return {"ok": True}

    # --- helpers ------------------------------------------------------------
    def _see(self, label: str) -> Sighting | None:
        if self.eyes is None:
            raise MissingDevice(f"no camera connected{': ' + self.camera_error if self.camera_error else ''}")
        photo = None
        if self.save_photos and isinstance(self.eyes, CameraEyes):
            photo = self.run_dir / f"step{self._steps:03d}_{label}.jpg"
        s = self.eyes.see(after=self._last_move, save_to=photo)
        fr = s.forward_right() if s else None
        if fr is not None:
            self.tracker.add_mark(*fr, "brick")
        return s

    def _describe(self, s: Sighting | None) -> dict:
        if s is None:
            return {"brick_seen": False}
        out = {"brick_seen": True, "bearing_deg": s.bearing_deg, "distance_mm": s.distance_mm, "near": s.near}
        if s.distance_mm is None:
            out["note"] = "seen far off, distance unknown"
        return out

    def _relative(self, x: float, y: float) -> dict:
        p = self.tracker.pose
        dx, dy = x - p.x_mm, y - p.y_mm
        bearing = _wrap(math.degrees(math.atan2(dx, dy)) - p.heading_deg)
        return {"bearing_deg": round(bearing, 1), "distance_mm": round(math.hypot(dx, dy))}

    def _ultrasonic(self) -> float | None:
        if self.brick.config.ultrasonic_port is None:
            return None
        try:
            d = self.brick.distance_mm()
        except BrickError:
            return None
        return None if d is None else round(d)

    def _pose(self) -> dict:
        p = self.tracker.pose
        return {"x_mm": round(p.x_mm), "y_mm": round(p.y_mm), "heading_deg": round(p.heading_deg, 1)}

    def _track_truth(self) -> None:
        if isinstance(self.eyes, SimEyes):
            d = self.eyes.relative()[1]
            self._closest_mm = d if self._closest_mm is None else min(self._closest_mm, d)

    def _log(self, entry: dict, run_dir: Path | None = None) -> None:
        run_dir = run_dir or self.run_dir
        entry = {"t": round(time.time(), 3)} | entry
        with open(run_dir / "steps.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")


def _clean_args(name: str, args: dict) -> dict:
    """Check and coerce a model's arguments against the tool's schema. Small models
    often send numbers as strings or add extra keys."""
    spec = next(t for t in TOOL_SPECS if t["name"] == name)["parameters"]
    props = spec["properties"]
    out = {}
    for key, schema in props.items():
        if key not in args:
            if key in spec["required"]:
                raise ValueError(f"{name} needs {key!r}")
            continue
        value = args[key]
        if schema["type"] == "number":
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number, got {value!r}") from None
            if not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        elif schema["type"] == "boolean":
            if isinstance(value, str):
                value = value.strip().lower() in ("true", "yes", "1")
            value = bool(value)
        elif schema["type"] == "string":
            value = str(value)
        out[key] = value
    return out


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in ".-" else "-" for c in text)
