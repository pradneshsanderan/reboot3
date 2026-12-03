"""The evaluation: placements, scoring, the call limit and the report."""

import json

import pytest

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
    assert "| e | claude | m | sim | 1/2 (50%) |" in table and "stopped too far 1" in table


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
    args = ap.parse_args(script.world_args(argparse.Namespace(sim=True, seed=1), Placement(950, -75), 3))
    assert args.brick_at == "-918,246" and args.sim_seed == 1003 and args.sim_realism == "ideal"


def test_a_smaller_room_keeps_the_angles_and_scales_the_distances():
    full, near = placements(10, seed=1), placements(10, seed=1, distance_mm=(400, 700))
    assert [p.bearing_deg for p in full] == [p.bearing_deg for p in near]
    assert all(400 <= p.distance_mm <= 700 for p in near)
    # The order of distances is kept: further in the full room, further in the small one.
    assert sorted(range(10), key=lambda i: full[i].distance_mm) == sorted(range(10), key=lambda i: (near[i].distance_mm, full[i].distance_mm))


def test_realistic_sim_is_noisy_but_repeatable(tmp_path):
    from reboot3.agent.tools import REALISTIC

    def looks(seed):
        s = sim_session((0, 700), "realistic", seed, runs_dir=tmp_path, agent="test")
        out = [s.call("look") for _ in range(30)]
        s.close()
        return [(r.get("bearing_deg"), r.get("distance_mm")) for r in out]

    a, b = looks(7), looks(7)
    assert a == b  # same seed, same noise
    assert looks(8) != a
    distances = [d for _, d in a if d is not None]
    assert len(set(distances)) > 5  # noisy, not the true 700 every time
    assert all(abs(d - 700) < 300 for d in distances)
    assert REALISTIC.max_range_mm == 1200


def test_realistic_sim_cant_see_past_the_real_cameras_range(tmp_path):
    s = sim_session((0, 1500), "realistic", 1, runs_dir=tmp_path, agent="test")
    seen = [s.call("look").get("distance_mm") for _ in range(20)]
    # Only false alarms, which are never placed beyond 900 mm.
    assert all(d is None or d <= 900 for d in seen)
    ideal = sim_session((0, 1500), runs_dir=tmp_path, agent="test")
    assert ideal.call("look")["distance_mm"] == 1500


def test_realistic_sim_wheels_slip_unseen_by_the_odometry(tmp_path):
    s = sim_session((0, 3000), "realistic", 2, runs_dir=tmp_path, agent="test")
    for _ in range(3):
        s.call("drive", {"distance_mm": 300})  # the sim's wall is 1.5 m ahead
    believed = s.tracker.pose.y_mm
    actual = s.brick.world.y_mm
    assert believed == pytest.approx(900, abs=5)
    assert actual != pytest.approx(believed, abs=1)


def test_tilted_camera_over_reads_far_more_than_near(tmp_path):
    from reboot3.agent.tools import TILTED_CAMERA, replace

    quiet = replace(TILTED_CAMERA, distance_sd=0, bearing_sd_deg=0, miss_rate=0, false_alarm_rate=0)
    import reboot3.agent.tools as tools
    tools.REALISM["_quiet_tilt"] = quiet
    try:
        near = sim_session((0, 300), "_quiet_tilt", 1, runs_dir=tmp_path, agent="t").call("look")["distance_mm"]
        far = sim_session((0, 650), "_quiet_tilt", 1, runs_dir=tmp_path, agent="t").call("look")["distance_mm"]
    finally:
        del tools.REALISM["_quiet_tilt"]
    assert 300 < near < 380  # ~1.18x at 300 mm
    assert 1000 < far < 1100  # ~1.6x at 650 mm, as the real camera read


def test_coarse_profile_allows_long_drives_and_drops_the_advice(tmp_path):
    from reboot3.agent.prompts import system_prompt

    bounded = sim_session((0, 3000), runs_dir=tmp_path, agent="t")
    coarse = sim_session((0, 3000), runs_dir=tmp_path, agent="t", tool_profile="coarse")
    assert bounded.call("drive", {"distance_mm": 1000})["ok"] is False
    assert coarse.call("drive", {"distance_mm": 1000})["ok"] is True
    assert "1500 mm" in next(t for t in coarse.tool_specs if t["name"] == "drive")["description"]
    assert "small steps" in system_prompt() and "small steps" not in system_prompt(small_steps=False)
