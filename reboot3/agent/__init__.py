"""An AI agent drives the robot: shared tools, prompts, and the local-model loop.

Claude Code uses the tools through scripts/mcp_server.py; local models through
scripts/agent_ollama.py.
"""

from .prompts import DEFAULT_MISSION, MISSIONS, system_prompt
from .setup import add_robot_args, open_session, sim_session
from .tools import TOOL_NAMES, TOOL_SPECS, RobotSession, Sighting, SimEyes

__all__ = [
    "DEFAULT_MISSION", "MISSIONS", "RobotSession", "Sighting", "SimEyes", "TOOL_NAMES", "TOOL_SPECS",
    "add_robot_args", "open_session", "sim_session", "system_prompt",
]
