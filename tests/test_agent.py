"""The agent's tools, the Ollama loop and the MCP server, on the simulated robot."""

import json
import math
import sys
from pathlib import Path

import pytest

from reboot3.agent import TOOL_NAMES, sim_session
from reboot3.agent.ollama import ollama_tools, run_mission

ROOT = Path(__file__).parent.parent


@pytest.fixture
def session(tmp_path):
    s = sim_session(runs_dir=tmp_path, agent="test")
    yield s
    s.close()


def steps(s):
    return [json.loads(line) for line in (s.run_dir / "steps.jsonl").read_text().splitlines()]


def test_brick_out_of_view_at_start(session):
    r = session.call("look")
    assert r == {"ok": True, "brick_seen": False, "ultrasonic_ahead_mm": 1500}


def test_scan_finds_brick_and_ends_where_it_started(session):
    r = session.call("scan")
    assert r["ok"] and r["brick_seen"]
    # The brick is at (-500, 700): 35.5 deg left, 860 mm away.
    assert r["bearing_deg"] == pytest.approx(-35.5, abs=1)
    assert r["distance_mm"] == pytest.approx(860, abs=5)
    assert abs(r["pose"]["heading_deg"]) < 0.5 or abs(abs(r["pose"]["heading_deg"]) - 360) < 0.5
    assert len(r["ultrasonic"]) == 8 and r["ultrasonic"][0] == {"direction_deg": 0, "mm": 1500}


def test_turn_to_bearing_then_drive_reaches_brick(session):
    session.call("turn", {"degrees": -35.5})
    seen = session.call("look")
    assert seen["brick_seen"] and abs(seen["bearing_deg"]) < 1
    session.call("drive", {"distance_mm": 500})
    session.call("drive", {"distance_mm": seen["distance_mm"] - 500 - 250})
    near = session.call("look")
    assert near["brick_seen"] and near["distance_mm"] == pytest.approx(250, abs=10) and not near["near"]
    where = session.call("where_am_i")
    assert where["brick_last_seen"]["distance_mm"] == pytest.approx(250, abs=10)
    assert where["battery_volts"] == 8.0
    done = session.call("mission_done", {"success": True, "note": "stopped by the brick"})
    summary = done["summary"]
    assert summary["success_claimed"] is True
    assert summary["sim"]["final_distance_to_brick_mm"] == pytest.approx(250, abs=10)
    assert summary["tool_calls"] == 7 and summary["errors"] == 0
    assert (session.run_dir / "summary.json").exists() and (session.run_dir / "map.png").exists()


def test_limits_and_bad_arguments_come_back_as_errors(session):
    assert session.call("drive", {"distance_mm": 600})["ok"] is False
    assert session.call("turn", {"degrees": -200})["ok"] is False
    assert "needs 'degrees'" in session.call("turn", {})["error"]
    assert "must be a number" in session.call("drive", {"distance_mm": "far"})["error"]
    assert "unknown tool" in session.call("fly", {})["error"]
    # Small models often send numbers as strings.
    assert session.call("drive", {"distance_mm": "100"})["moved_mm"] == 100
    log = steps(session)
    assert log[0]["event"] == "start" and [e["tool"] for e in log[1:]] == ["drive", "turn", "turn", "drive", "fly", "drive"]


def test_drive_stops_short_of_a_wall(tmp_path):
    s = sim_session(runs_dir=tmp_path)
    s.brick.world.wall_y_mm = 400.0
    r = s.call("drive", {"distance_mm": 500})
    assert r["moved_mm"] == pytest.approx(250, abs=2)  # 150 mm clearance
    assert "stopped short" in r["note"]
    assert s.call("drive", {"distance_mm": 100})["moved_mm"] == 0
    s.close()


def test_no_camera_is_an_error_not_a_crash(tmp_path):
    from reboot3.agent.setup import SIM_CONFIG
    from reboot3.agent.tools import RobotSession
    from reboot3.brick import FakeBrick

    s = RobotSession(FakeBrick(SIM_CONFIG), None, runs_dir=tmp_path, camera_error="timed out")
    r = s.call("look")
    assert r["ok"] is False and "no camera connected: timed out" in r["error"]
    s.close()
    assert json.loads((s.run_dir / "summary.json").read_text())["success_claimed"] is None


def test_new_run_after_mission_done(session):
    session.call("look")
    first = session.run_dir
    session.call("mission_done", {"success": "false", "note": "test"})
    session.call("look")
    assert session.run_dir != first


def test_camera_eyes_on_a_real_photo(tmp_path):
    pytest.importorskip("cv2")
    from reboot3.agent.tools import CameraEyes
    from reboot3.eyes import CameraSettings, FakeCamera

    settings = CameraSettings(rotate_deg=90, height_mm=230, tilt_deg=43.1, calibrated=True, lens_ahead_mm=100)
    eyes = CameraEyes(FakeCamera([ROOT / "tests/data/brick_centre.jpg"], 90), settings, settle_s=0)
    s = eyes.see(save_to=tmp_path / "look.jpg")
    assert s is not None and 0 < s.bearing_deg < 8 and 300 < s.distance_mm < 1500
    assert (tmp_path / "look.jpg").exists() and (tmp_path / "look_raw.jpg").exists()
    eyes.camera = FakeCamera([ROOT / "tests/data/no_brick.jpg"], 90)
    assert eyes.see() is None


def test_camera_eyes_ignore_red_too_small_for_its_distance(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from reboot3.agent.tools import CameraEyes
    from reboot3.eyes import CameraSettings, FakeCamera

    settings = CameraSettings(rotate_deg=0, height_mm=230, tilt_deg=43.1, calibrated=True, lens_ahead_mm=100)

    def eyes_on(box):
        img = np.full((640, 480, 3), 200, np.uint8)
        x, y, size = box
        img[y:y + size, x:x + size] = (30, 30, 220)  # brick red
        cv2.imwrite(str(tmp_path / "f.jpg"), img)
        return CameraEyes(FakeCamera([tmp_path / "f.jpg"], 0), settings, settle_s=0)

    # Low in the frame (about 250 mm away), like the bedsheet flower that fooled
    # the robot: 12 px across is ~6 mm, far too small for a brick.
    assert eyes_on((230, 540, 12)).see() is None
    # The same spot, 70 px across (~37 mm), as the real brick looked at 196 mm.
    s = eyes_on((200, 500, 70)).see()
    assert s is not None and s.distance_mm < 400


# --- the Ollama loop, with a scripted stand-in for the model ---------------------

def scripted_model():
    """Plays a simple strategy: scan, turn to the brick, close in, stop. Sends
    arguments as a JSON string once, and once replies with no tool call."""
    state = {"turn": 0}

    def chat(messages, tools):
        assert [t["function"]["name"] for t in tools] == TOOL_NAMES
        state["turn"] += 1
        last = json.loads(messages[-1]["content"]) if messages[-1]["role"] == "tool" else None
        n = state["turn"]
        if n == 1:
            return {"role": "assistant", "content": "I'll look around first."}  # no tool call
        if n == 2:
            return call("scan")
        if n == 3:
            return call("turn", json.dumps({"degrees": last["bearing_deg"]}))
        if last.get("brick_seen") and last["distance_mm"] <= 300:
            return call("mission_done", {"success": True, "note": "next to the brick"})
        if last.get("brick_seen"):
            return call("drive", {"distance_mm": min(500, last["distance_mm"] - 250)})
        return call("look")

    def call(name, args=None):
        return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args or {}}}]}

    return chat


def test_ollama_loop_runs_a_mission(session):
    summary = run_mission(session, scripted_model(), "find-brick", echo=lambda _: None)
    assert summary["success_claimed"] is True
    assert summary["sim"]["final_distance_to_brick_mm"] == pytest.approx(250, abs=15)
    assert summary["tools"]["scan"] == 1 and summary["errors"] == 0


def test_ollama_loop_gives_up_on_a_silent_model(session):
    silent = lambda messages, tools: {"role": "assistant", "content": "hmm"}
    summary = run_mission(session, silent, "find-brick", echo=lambda _: None)
    assert summary["success_claimed"] is None and summary["tool_calls"] == 0


def test_ollama_loop_stops_at_the_call_limit(session):
    looker = lambda m, t: {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]}
    summary = run_mission(session, looker, "find-brick", max_tool_calls=5, echo=lambda _: None)
    assert summary["tool_calls"] == 5


def test_tool_specs_are_valid_for_ollama():
    for t in ollama_tools():
        f = t["function"]
        assert f["parameters"]["type"] == "object"
        assert set(f["parameters"]["required"]) <= set(f["parameters"]["properties"])


# --- the MCP server ---------------------------------------------------------------

def test_mcp_server_over_stdio(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "scripts/mcp_server.py"), "--sim"],
                                   cwd=str(tmp_path))

    async def go():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = await client.list_tools()
            assert [t.name for t in tools.tools] == TOOL_NAMES
            r = await client.call_tool("scan", {})
            scan = json.loads(r.content[0].text)
            assert scan["brick_seen"] and not r.is_error
            r = await client.call_tool("drive", {"distance_mm": 900})
            assert r.is_error
            prompts = await client.list_prompts()
            assert [p.name for p in prompts.prompts] == ["find_brick"]
            p = await client.get_prompt("find_brick")
            assert "red LEGO brick" in p.messages[0].content.text
            r = await client.call_tool("mission_done", {"success": False, "note": "test"})
            assert json.loads(r.content[0].text)["summary"]["agent"] == "claude-code"

    anyio.run(go)
    runs = list((tmp_path / "runs").iterdir())
    assert len(runs) == 1 and (runs[0] / "summary.json").exists()
