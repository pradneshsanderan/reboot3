"""The evaluation: placements, scoring, the call limit and the report."""

import json

from reboot3.agent.evaluate import Trial, append, fill_from_summary, latest_run, placements, report, score
from reboot3.agent.setup import sim_session


def test_placements_repeat_with_the_seed():
    a, b = placements(5, seed=3), placements(5, seed=3)
    assert [(p.distance_mm, p.bearing_deg) for p in a] == [(p.distance_mm, p.bearing_deg) for p in b]
    assert placements(5, seed=4)[0].bearing_deg != a[0].bearing_deg or placements(5, seed=4)[0].distance_mm != a[0].distance_mm
    for p in a:
        assert 500 <= p.distance_mm <= 1100 and -150 <= p.bearing_deg <= 150


def trial(**kw):
    base = dict(trial=1, agent="claude", model="m", world="sim", placement={}, run_dir="x", claimed=True,
                final_distance_mm=250, final_bearing_deg=2, touched=False)
    return score(Trial(**(base | kw)))


def test_scoring():
    assert trial().success
    assert trial(final_distance_mm=120).failure == "stopped too close"
    assert trial(final_distance_mm=400).failure == "stopped too far"
    assert trial(final_distance_mm=900).failure == "stopped somewhere else"
    assert trial(final_bearing_deg=40).failure == "not facing the brick"
    assert trial(facing=False, final_bearing_deg=None).failure == "not facing the brick"
    assert trial(touched=True).failure == "touched the brick"
    assert trial(claimed=False).failure == "gave up"
    assert trial(claimed=None).failure == "never called mission_done"
    assert trial(run_dir=None).failure.startswith("no run")


def test_sim_run_fills_a_trial(tmp_path):
    s = sim_session((0, 600), runs_dir=tmp_path, agent="test")
    s.call("drive", {"distance_mm": 350})
    s.call("mission_done", {"success": True, "note": "there"})
    t = fill_from_summary(Trial(trial=1, agent="test", model="", world="sim", placement={}), latest_run(tmp_path))
    score(t)
    assert t.success and t.final_distance_mm == 250 and t.tool_calls == 2


def test_call_limit_ends_the_run_and_refuses_more(tmp_path):
    s = sim_session((0, 600), runs_dir=tmp_path, agent="test", max_calls=3)
    for _ in range(3):
        assert s.call("look")["ok"]
    r = s.call("look")
    assert r["ok"] is False and "over" in r["error"]
    runs = list(tmp_path.glob("agent_*"))
    assert len(runs) == 1  # no new run was started
    summary = json.loads((runs[0] / "summary.json").read_text())
    assert summary["tool_calls"] == 3 and "limit" in summary["note"]


def test_report_table(tmp_path):
    e = tmp_path / "e"
    e.mkdir()
    append(e / "results.jsonl", trial(seconds=30, tool_calls=8))
    append(e / "results.jsonl", trial(trial=2, final_distance_mm=500, seconds=50, tool_calls=12))
    table = report([e])
    assert "| claude | m | sim | 1/2 (50%) |" in table and "stopped too far 1" in table


def test_negative_brick_positions_reach_the_simulator():
    # Bug: "--brick-at -918,281" read as an unknown option, so every brick on the
    # left crashed the server before the agent could call a tool.
    import argparse
    import importlib.util
    from pathlib import Path

    from reboot3.agent.evaluate import Placement
    from reboot3.agent.setup import add_robot_args

    spec = importlib.util.spec_from_file_location("evaluate_script", Path(__file__).parent.parent / "scripts/evaluate.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    ap = argparse.ArgumentParser()
    add_robot_args(ap)
    args = ap.parse_args(script.world_args(argparse.Namespace(sim=True), Placement(950, -75)))
    assert args.brick_at == "-918,246"


def test_a_smaller_room_keeps_the_angles_and_scales_the_distances():
    full, near = placements(10, seed=1), placements(10, seed=1, distance_mm=(400, 700))
    assert [p.bearing_deg for p in full] == [p.bearing_deg for p in near]
    assert all(400 <= p.distance_mm <= 700 for p in near)
    # The order of distances is kept: further in the full room, further in the small one.
    assert sorted(range(10), key=lambda i: full[i].distance_mm) == sorted(range(10), key=lambda i: (near[i].distance_mm, full[i].distance_mm))
