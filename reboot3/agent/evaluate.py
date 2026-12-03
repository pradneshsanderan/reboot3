"""Repeatable trials of a mission, so agents can be compared on the same placements.

An evaluation is a folder, evals/<name>/, holding one line per trial in
results.jsonl and each trial's run log under trial_NN/. scripts/evaluate.py
runs trials; `report()` turns one or more evaluations into a table.

How a trial is scored (find-brick): success means the robot called
mission_done and ended with its centre 150-300 mm from the brick, facing it
(within FACING_DEG), without touching it. In the simulator all of that comes
from the simulated truth. On the real robot a person measures it with a tape
and types it in.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUCCESS_MM = (150.0, 300.0)
FACING_DEG = 20.0
# The brick counts as touched if the robot's centre came this close to it: the
# rover's front is ~100 mm ahead of its centre and the brick is 16-32 mm across.
TOUCH_MM = 115.0
# Placements: as far as the camera reliably sees (~1.2 m), at any angle, so
# most trials need a scan before the brick is in view.
PLACE_MM = (500.0, 1100.0)
PLACE_DEG = (-150.0, 150.0)


@dataclass
class Placement:
    distance_mm: float
    bearing_deg: float  # from the start direction, positive = right

    @property
    def xy(self) -> tuple[float, float]:
        b = math.radians(self.bearing_deg)
        return round(self.distance_mm * math.sin(b)), round(self.distance_mm * math.cos(b))

    def describe(self) -> str:
        """Where to put the brick, in the robot's own directions (forward = the way it faces)."""
        x, y = self.xy
        ahead = f"{abs(y)} mm {'in FRONT of' if y >= 0 else 'BEHIND'} the robot"
        side = f"{abs(x)} mm to its {'RIGHT' if x >= 0 else 'LEFT'}"
        hour = round((self.bearing_deg % 360) / 30) % 12 or 12
        return (f"{ahead} and {side} (measured from the robot's centre, between the wheels). "
                f"That's {self.distance_mm:.0f} mm away at {hour} o'clock, with 12 o'clock straight ahead.")


def placements(n: int, seed: int = 1, distance_mm: tuple[float, float] = PLACE_MM) -> list[Placement]:
    """The same seed gives the same placements, so every agent faces the same trials.

    A different `distance_mm` range (for a smaller room) keeps each trial's angle
    and scales its distance into the new range, so trial k is still the same
    direction in both."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        d, bearing = rng.uniform(*PLACE_MM), round(rng.uniform(*PLACE_DEG))
        lo, hi = distance_mm
        d = lo + (d - PLACE_MM[0]) / (PLACE_MM[1] - PLACE_MM[0]) * (hi - lo)
        out.append(Placement(round(d, -1), bearing))
    return out


@dataclass
class Trial:
    trial: int
    agent: str  # "claude" or "ollama"
    model: str
    world: str  # "sim" or "real"
    placement: dict
    success: bool = False
    failure: str | None = None  # why it failed, see score()
    final_distance_mm: float | None = None
    final_bearing_deg: float | None = None
    touched: bool | None = None
    facing: bool | None = None  # real robot: judged by eye (sim: from final_bearing_deg)
    claimed: bool | None = None  # what the agent said in mission_done
    seconds: float | None = None
    tool_calls: int | None = None
    tool_errors: int | None = None
    turns: int | None = None  # model calls (Claude: num_turns)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None  # Claude Code's figure for what the tokens would cost on the API
    run_dir: str | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)


def score(t: Trial) -> Trial:
    """Fill in success and, if it failed, the first reason that applies."""
    lo, hi = SUCCESS_MM
    if t.run_dir is None:
        t.failure = "no run (crashed or never called a tool)"
    elif t.touched:
        t.failure = "touched the brick"
    elif t.claimed is None:
        t.failure = "never called mission_done"
    elif t.claimed is False:
        t.failure = "gave up"
    elif t.final_distance_mm is None:
        t.failure = "not measured"
    elif t.final_distance_mm < lo:
        t.failure = "stopped too close"
    elif t.final_distance_mm > hi:
        t.failure = "stopped too far" if t.final_distance_mm < 600 else "stopped somewhere else"
    elif t.facing is False or (t.final_bearing_deg is not None and abs(t.final_bearing_deg) > FACING_DEG):
        t.failure = "not facing the brick"
    else:
        t.failure = None
    t.success = t.failure is None
    return t


def fill_from_summary(t: Trial, run_dir: Path) -> Trial:
    """Copy what the run's own log knows into the trial."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    try:  # relative to the project, so results don't carry local paths
        t.run_dir = run_dir.resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix()
    except ValueError:
        t.run_dir = run_dir.as_posix()
    t.claimed = summary.get("success_claimed")
    t.seconds = summary.get("seconds")
    t.tool_calls = summary.get("tool_calls")
    t.tool_errors = summary.get("errors")
    sim = summary.get("sim")
    if sim:
        t.final_distance_mm = sim["final_distance_to_brick_mm"]
        t.final_bearing_deg = sim.get("final_bearing_deg")
        t.touched = sim["closest_to_brick_mm"] < TOUCH_MM
    if summary.get("note"):
        t.extra["agent_note"] = summary["note"]
    return t


def latest_run(runs_dir: Path) -> Path | None:
    runs = sorted((d for d in runs_dir.glob("agent_*") if (d / "summary.json").exists()),
                  key=lambda d: d.stat().st_mtime)
    return runs[-1] if runs else None


def append(results: Path, t: Trial) -> None:
    with open(results, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(t)) + "\n")


def load(results: Path) -> list[Trial]:
    if not results.exists():
        return []
    return [Trial(**json.loads(line)) for line in results.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- the report -------------------------------------------------------------------

def _median(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _fmt(v, digits=0, unit="") -> str:
    if v is None:
        return "-"
    return f"{v:.{digits}f}{unit}"


def report(evals: list[Path]) -> str:
    """A Markdown table, one row per agent, model and world, plus the failure counts."""
    groups: dict[tuple, list[Trial]] = {}
    for e in evals:
        for t in load(e / "results.jsonl"):
            groups.setdefault((e.name, t.agent, t.model, t.world), []).append(t)
    lines = [
        "| Evaluation | Agent | Model | World | Success | Median final distance | Median time | Median tool calls | Median cost | Failures |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (name, agent, model, world), trials in sorted(groups.items()):
        ok = sum(t.success for t in trials)
        failures: dict[str, int] = {}
        for t in trials:
            if t.failure:
                failures[t.failure] = failures.get(t.failure, 0) + 1
        fail_text = ", ".join(f"{k} {v}" for k, v in sorted(failures.items(), key=lambda kv: -kv[1])) or "-"
        lines.append(
            f"| {name} | {agent} | {model} | {world} | {ok}/{len(trials)} ({100 * ok / len(trials):.0f}%) "
            f"| {_fmt(_median(t.final_distance_mm for t in trials), 0, ' mm')} "
            f"| {_fmt(_median(t.seconds for t in trials), 0, ' s')} "
            f"| {_fmt(_median(t.tool_calls for t in trials))} "
            f"| {_fmt(_median(t.cost_usd for t in trials), 3, ' USD') if any(t.cost_usd for t in trials) else '-'} "
            f"| {fail_text} |")
    return "\n".join(lines)
