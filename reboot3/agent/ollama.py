"""Run a mission with a local model served by Ollama (laptop or phone).

The loop: send the conversation and the tool list to Ollama's /api/chat, run
whatever tools the model asks for, send back the results, and repeat until it
calls mission_done or runs out of steps. Talks plain HTTP, so it needs no extra
packages, and the host can be any machine running Ollama (e.g. the phone, in
Termux: http://192.168.0.207:11434).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable

from .prompts import system_prompt
from .tools import TOOL_SPECS, RobotSession

DEFAULT_HOST = "http://localhost:11434"

Chat = Callable[[list[dict], list[dict]], dict]  # (messages, tools) -> assistant message


def ollama_chat(host: str, model: str, num_ctx: int = 8192, timeout_s: float = 300.0,
                max_reply_tokens: int = 4096) -> Chat:
    """`max_reply_tokens` caps one reply, thinking included: a thinking model that
    loses the brick can otherwise reason for many minutes before its next move."""
    url = host.rstrip("/") + "/api/chat"

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": model, "messages": messages, "tools": tools, "stream": False,
                "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": max_reply_tokens}}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.loads(r.read())["message"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            raise RuntimeError(f"Ollama said {e.code}: {detail}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"can't reach Ollama at {host} ({e.reason}). Is `ollama serve` running?") from None
        except TimeoutError:
            raise RuntimeError(f"the model took more than {timeout_s:.0f} s to reply") from None

    return chat


def ollama_tools() -> list[dict]:
    return [{"type": "function", "function": t} for t in TOOL_SPECS]


def run_mission(session: RobotSession, chat: Chat, mission: str, max_tool_calls: int = 40,
                max_nudges: int = 3, echo: Callable[[str], None] = print) -> dict:
    """Run one mission to the end. Returns the run's summary."""
    messages = [{"role": "system", "content": system_prompt(mission, small_steps=session.tool_profile == "bounded")},
                {"role": "user", "content": "Start the mission."}]
    tools = [{"type": "function", "function": t} for t in session.tool_specs]
    session.start_run()
    calls = nudges = 0
    ended = False
    while not ended:
        reply = chat(messages, tools)
        tool_calls = reply.get("tool_calls") or []
        text = (reply.get("content") or "").strip()
        if text:
            session.note(text)
            echo(f"model: {text}")
        messages.append({"role": "assistant", "content": reply.get("content") or "",
                         **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            nudges += 1
            if nudges > max_nudges:
                session.note(f"stopped: the model made no tool call {nudges} times in a row")
                break
            messages.append({"role": "user", "content":
                             "Use the tools to carry on. Call mission_done when you have finished or given up."})
            continue
        nudges = 0
        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):  # some models send the arguments as a JSON string
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_unparsed": args}
            result = session.call(name, args if isinstance(args, dict) else {})
            calls += 1
            echo(f"  {name}({json.dumps(args)}) -> {json.dumps({k: v for k, v in result.items() if k != 'summary'})}")
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(
                {k: v for k, v in result.items() if k != "summary"})})
            if name == "mission_done" and result.get("ok"):
                ended = True
                break
            if calls >= max_tool_calls:
                session.note(f"stopped: reached the limit of {max_tool_calls} tool calls")
                ended = True
                break
    if session.tracker is not None:  # ended without mission_done
        return session.end_run(None, "the model did not call mission_done")
    return result["summary"]
