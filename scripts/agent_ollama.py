"""Run a mission with a local model through Ollama, using the same tools as Claude Code.

    ollama pull qwen2.5:7b
    python scripts/agent_ollama.py --sim                              simulated robot
    python scripts/agent_ollama.py --port COM8                        the real robot
    python scripts/agent_ollama.py --sim --model llama3.1:8b
    python scripts/agent_ollama.py --sim --host http://192.168.0.207:11434 --model qwen2.5:1.5b   (on the phone)

Pick a model that supports tool calling. Each run logs to
runs/agent_<time>_ollama_<model>/ in the same format as the Claude Code runs.
"""

from __future__ import annotations

import argparse
import json

from reboot3.agent import add_robot_args, open_session
from reboot3.agent.ollama import DEFAULT_HOST, ollama_chat, run_mission


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama server (default {DEFAULT_HOST})")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--max-calls", type=int, default=40, help="give up after this many tool calls")
    args = ap.parse_args()

    session = open_session(args, agent="ollama", model=args.model)
    try:
        summary = run_mission(session, ollama_chat(args.host, args.model), args.mission, args.max_calls)
        print(json.dumps(summary, indent=2))
        print(f"Log: {session.run_dir}")
    except RuntimeError as e:  # Ollama not running, model not pulled, ...
        session.brick.stop()
        print(f"Error: {e}")
    except KeyboardInterrupt:
        session.brick.stop()
        print("Stopped.")
    finally:
        session.close()


if __name__ == "__main__":
    main()
