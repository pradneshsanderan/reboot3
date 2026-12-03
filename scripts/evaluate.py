"""Run repeatable trials of the find-brick mission and compare agents.

    python scripts/evaluate.py sim-claude  --agent claude --sim --trials 20
    python scripts/evaluate.py sim-qwen7b  --agent ollama --model qwen2.5:7b --sim --trials 20
    python scripts/evaluate.py real-claude --agent claude --port COM8 --trials 10 --distance 400,700
    python scripts/evaluate.py --report evals/*

Each evaluation is a folder evals/<name>/ with results.jsonl (one line per
trial) and the trials' run logs. Placements come from --seed, so evaluations
with the same seed face the same trials. Rerunning a name picks up where it
stopped: trials already in results.jsonl are skipped.

Claude runs through Claude Code in print mode (`claude -p`), from an empty
temporary folder with only the robot's MCP server and no other tools, so it
sees nothing but the mission and the tools (no project notes or memory). Its
tokens count against your Claude Code plan. On the real robot, disconnect the
`robot` server in any open Claude Code session first: only one program can
hold the COM port.

On the real robot, before each trial you put the robot at the start mark and
the brick where the script says. After it, you measure the distance from the
robot's centre (the midpoint between the wheels) to the brick and type it in.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reboot3.agent import add_robot_args, open_session, system_prompt  # noqa: E402
from reboot3.agent.evaluate import (  # noqa: E402
    Placement, Trial, append, fill_from_summary, latest_run, load, placements, report, score,
)

MAX_CALLS = 40
CLAUDE_PROMPT = "Start the mission. Use only the robot tools."


def world_args(args, p: Placement, trial: int = 0) -> list[str]:
    tools = f"--tool-profile={getattr(args, 'tool_profile', 'bounded')}"
    if args.sim:
        x, y = p.xy
        realism = getattr(args, "sim_realism", "ideal")
        # "=" form: a value starting with "-" would otherwise read as an option.
        # The noise seed depends only on the seed and trial, so every agent gets
        # the same misses, false alarms and slips on trial k.
        return ["--sim", f"--brick-at={x},{y}", "--no-photos", f"--sim-realism={realism}",
                f"--sim-seed={getattr(args, 'seed', 1) * 1000 + trial}", tools]
    return ["--port", args.port, tools]


def run_claude(args, trial_dir: Path, w_args: list[str]) -> dict:
    """One trial through `claude -p`. Returns what Claude Code reports (tokens, cost, turns)."""
    claude = shutil.which("claude")
    if claude is None:
        raise SystemExit("claude (Claude Code) isn't on PATH")
    server = {"command": sys.executable,
              "args": [str(ROOT / "scripts" / "mcp_server.py"), *w_args,
                       "--runs-dir", str(trial_dir), "--max-calls", str(MAX_CALLS)]}
    config = trial_dir / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"robot": server}}, indent=2), encoding="utf-8")
    small_steps = getattr(args, "tool_profile", "bounded") == "bounded"
    prompt = f"{system_prompt(args.mission, small_steps=small_steps)}\n\n{CLAUDE_PROMPT}"
    cmd = [claude, "-p", prompt, "--mcp-config", str(config), "--strict-mcp-config",
           "--tools", "", "--allowedTools", "mcp__robot", "--output-format", "json",
           "--no-session-persistence"]
    if args.model:
        cmd += ["--model", args.model]
    with tempfile.TemporaryDirectory(prefix="reboot3-eval-") as workdir:
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, encoding="utf-8",
                              timeout=args.timeout)
    (trial_dir / "claude_stdout.json").write_text(proc.stdout, encoding="utf-8")
    if proc.stderr.strip():
        (trial_dir / "claude_stderr.txt").write_text(proc.stderr, encoding="utf-8")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"is_error": True, "result": proc.stdout[-500:] or proc.stderr[-500:]}


def run_ollama(args, trial_dir: Path, w_args: list[str]) -> dict:
    from reboot3.agent.ollama import ollama_chat, run_mission

    ap = argparse.ArgumentParser()
    add_robot_args(ap)
    robot_args = ap.parse_args([*w_args, "--runs-dir", str(trial_dir), "--max-calls", str(MAX_CALLS),
                                "--mission", args.mission])
    session = open_session(robot_args, agent="ollama", model=args.model)
    try:
        with open(trial_dir / "ollama_transcript.txt", "w", encoding="utf-8") as log, \
                contextlib.redirect_stdout(log):
            run_mission(session, ollama_chat(args.host, args.model), args.mission, MAX_CALLS)
    finally:
        session.close()
    return {}


def ask(prompt: str, kind: type = str, allow_blank: bool = True) -> Any:
    while True:
        answer = input(prompt).strip()
        if not answer and allow_blank:
            return None
        try:
            if kind is bool:
                if answer.lower() in ("y", "yes", "n", "no"):
                    return answer.lower().startswith("y")
                raise ValueError
            return kind(answer)
        except ValueError:
            print("  didn't understand that, try again")


def run_trial(args, i: int, p: Placement, eval_dir: Path) -> Trial | None:
    trial_dir = eval_dir / f"trial_{i:02d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    model = args.model or ("default" if args.agent == "claude" else "")
    world = f"sim-{args.sim_realism}" if args.sim and args.sim_realism != "ideal" else ("sim" if args.sim else "real")
    if args.tool_profile != "bounded":
        world += f", {args.tool_profile} tools"
    t = Trial(trial=i, agent=args.agent, model=model, world=world,
              placement={"distance_mm": p.distance_mm, "bearing_deg": p.bearing_deg, "xy_mm": p.xy})
    print(f"\nTrial {i}: brick {p.describe()}")
    if not args.sim:
        print("  Put the robot on the start mark, facing the start direction, and the brick there.")
        if input("  Enter to start, q to stop for now: ").strip().lower().startswith("q"):
            return None

    started = time.time()
    w_args = world_args(args, p, i)
    info = run_claude(args, trial_dir, w_args) if args.agent == "claude" else run_ollama(args, trial_dir, w_args)
    run = latest_run(trial_dir)
    if run is not None:
        fill_from_summary(t, run)
    else:
        t.seconds = round(time.time() - started, 1)
    if info.get("error"):
        t.extra["error"] = info["error"]
    if args.agent == "claude":
        usage = info.get("usage") or {}
        t.input_tokens = sum(usage.get(k) or 0 for k in
                             ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")) or None
        t.output_tokens = usage.get("output_tokens")
        t.cost_usd = info.get("total_cost_usd")
        t.turns = info.get("num_turns")
        models = info.get("modelUsage") or {}
        if models and not args.model:
            t.model = max(models, key=lambda m: (models[m] or {}).get("outputTokens", 0))
        if info.get("is_error"):
            t.extra["claude_error"] = str(info.get("result"))[:300]

    if not args.sim and run is None:
        # Nothing reached the robot (brick asleep, COM port busy...): not a real
        # attempt, so don't count it. The same trial runs again next time.
        print("  The agent never reached the robot, so this trial isn't counted.")
        print(f"  What it said: {str(info.get('result', ''))[:300]}")
        print("  Check the brick is on and nothing else has the COM port, then rerun the same command.")
        return None
    if not args.sim and run is not None:
        print(f"  Agent says: {t.extra.get('agent_note', '')}")
        t.final_distance_mm = ask("  Measured distance, robot centre to brick, mm (blank = not measured): ", float)
        t.touched = ask("  Did it touch or move the brick? y/n: ", bool, allow_blank=False)
        t.facing = ask("  Is it facing the brick (within about 20 deg)? y/n: ", bool, allow_blank=False)
        t.note = ask("  Anything to note (e.g. false alarm, stalled)? ", str) or ""
    score(t)
    print(f"  {'SUCCESS' if t.success else f'FAILED: {t.failure}'}"
          f"  final {t.final_distance_mm} mm, {t.tool_calls} tool calls, {t.seconds} s")
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="evaluation name: results go to evals/<name>/")
    ap.add_argument("--agent", choices=["claude", "ollama"])
    ap.add_argument("--model", default=None, help="Ollama model, or a Claude model alias (default: Claude Code's)")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--tool-profile", default="bounded", choices=["bounded", "coarse"],
                    help="'coarse' allows 1500 mm drives and drops the small-steps advice")
    ap.add_argument("--sim-realism", default="ideal", choices=["ideal", "realistic", "tilted-camera"],
                    help="simulator: perfect camera and wheels, or noisy like the real robot")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--distance", default="500,1100", metavar="MIN,MAX",
                    help="brick distance range in mm (default 500,1100; 400,700 for a small room)")
    ap.add_argument("--mission", default="find-brick")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama server")
    ap.add_argument("--timeout", type=float, default=1200, help="seconds before a Claude trial is cut off")
    ap.add_argument("--report", nargs="+", metavar="EVAL_DIR", help="print the results table for these evaluations")
    args = ap.parse_args()

    if args.report:
        print(report([Path(d) for d in args.report]))
        return
    if not args.name or not args.agent:
        ap.error("give an evaluation name and --agent (or --report)")
    if args.agent == "ollama" and not args.model:
        ap.error("--model is required for ollama")

    eval_dir = ROOT / "evals" / args.name
    eval_dir.mkdir(parents=True, exist_ok=True)
    results = eval_dir / "results.jsonl"
    done = {t.trial for t in load(results)}
    distance = tuple(float(v) for v in args.distance.split(","))
    for i, p in enumerate(placements(args.trials, args.seed, distance), start=1):
        if i in done:
            continue
        t = run_trial(args, i, p, eval_dir)
        if t is None:
            break
        append(results, t)
    print()
    print(report([eval_dir]))


if __name__ == "__main__":
    main()
