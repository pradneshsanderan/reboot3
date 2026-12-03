"""The robot as an MCP server, so Claude Code (or any MCP client) can drive it.

Registered in this project's .mcp.json as two servers:
    robot      the real robot on COM8, with the phone camera from camera.json
    robot-sim  the simulated robot and camera, for trying things with no hardware

Run by hand to check it starts (it then waits for an MCP client on stdin):
    python scripts/mcp_server.py --sim
    python scripts/mcp_server.py --port COM8

The brick is only connected on the first tool call, so Claude Code can start
with the robot switched off. Each mission's log goes to runs/agent_<time>_claude-code/.
The tools, descriptions and limits are the same ones the Ollama agent gets
(reboot3/agent/tools.py).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
from pathlib import Path

import anyio
import anyio.to_thread
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from reboot3.agent import open_session, system_prompt
from reboot3.agent.tools import TOOL_PROFILES, tool_specs
from reboot3.agent.prompts import MISSIONS
from reboot3.brick import BrickError


def build_server(args: argparse.Namespace) -> tuple[Server, dict]:
    state: dict = {"session": None}
    lock = threading.Lock()  # one robot action at a time

    def session():
        if state["session"] is None:
            state["session"] = open_session(args, agent="claude-code")
        return state["session"]

    def run_tool(name: str, arguments: dict) -> dict:
        with lock, contextlib.redirect_stdout(sys.stderr):  # stdout is the MCP channel
            try:
                return session().call(name, arguments)
            except (BrickError, OSError) as e:
                state["session"] = None
                return {"ok": False, "error": f"can't reach the robot: {e}. Is the brick on and paired?"}

    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=t["name"], description=t["description"], input_schema=t["parameters"])
            for t in tool_specs(TOOL_PROFILES[args.tool_profile])
        ])

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        result = await anyio.to_thread.run_sync(run_tool, params.name, params.arguments or {})
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result))],
            is_error=result.get("ok") is False,
        )

    async def list_prompts(ctx, params) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=[
            types.Prompt(name=name.replace("-", "_"), description=text.split(".")[0])
            for name, text in MISSIONS.items()
        ])

    async def get_prompt(ctx, params: types.GetPromptRequestParams) -> types.GetPromptResult:
        mission = params.name.replace("_", "-")
        if mission not in MISSIONS:
            raise ValueError(f"no mission called {params.name}")
        session().mission = mission
        return types.GetPromptResult(messages=[types.PromptMessage(
            role="user", content=types.TextContent(
                type="text", text=system_prompt(mission, small_steps=args.tool_profile == "bounded")))])

    return Server(
        "robot-sim" if args.sim else "robot",
        version="0.1.0",
        instructions=system_prompt(args.mission, small_steps=args.tool_profile == "bounded"),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_prompts=list_prompts,
        on_get_prompt=get_prompt,
    ), state


def main() -> None:
    from reboot3.agent.setup import add_robot_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    args = ap.parse_args()
    args.runs_dir = str(Path(args.runs_dir).resolve())
    # camera.json and runs/ live in the project folder, wherever the client starts us from.
    os.chdir(Path(__file__).resolve().parent.parent)
    server, state = build_server(args)

    async def serve():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        if state["session"] is not None:
            with contextlib.redirect_stdout(sys.stderr):
                state["session"].close()  # stops the motors and saves the run's log


if __name__ == "__main__":
    main()
