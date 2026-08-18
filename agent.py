"""Terminal stock-research agent, instrumented for Overmind trajectory scoring.

Each user turn is an ``entry_point`` span: declared intent, conversation id,
runtime expectations, and tool spans. Yahoo data comes from ``tools.py``.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from collections.abc import Callable
from typing import Any

from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from tools import TOOL_SCHEMAS, dispatch

import overmind

MODEL = os.environ.get("STOCK_AGENT_MODEL", "openai/gpt-5-mini")
BEHAVIOUR_KEY = "stock-research"
MAX_TOOL_ROUNDS = 6
_TURN_TEXT_CAP = 240

SYSTEM = """You are a markets desk assistant. Use tools for any price, change,
fundamental, history, or headline. Search for a ticker when the user names a
company. Cite figures from this turn's tool results only — never invent a
price or a headline. If a tool errors, say so. Keep replies short."""

console = Console()
OnTool = Callable[[str, dict[str, Any], dict[str, Any]], None]


def _clip(text: str, cap: int = _TURN_TEXT_CAP) -> str:
    text = (text or "").strip()
    return text if len(text) <= cap else text[: cap - 1].rstrip() + "…"


def _running_intent(current: str, prior_user: list[str]) -> str:
    priors = [t.strip() for t in prior_user if t.strip()]
    current = (current or "").strip()
    if not priors:
        return current[:2000]
    first = priors[0]
    later = [t for t in priors[1:] if t != first]
    if current and current != first and current not in later:
        later.append(current)
    if not later:
        return first[:2000]
    return f"{first} — then: {'; '.join(later)}"[:2000]


def _stamp_envelope(user_text: str, prior_user: list[str], conversation_id: str) -> None:
    overmind.set_tag("overmind.behaviour.key", BEHAVIOUR_KEY)
    overmind.intent(user_text)
    overmind.eval_context(
        conversation_id=conversation_id,
        running_intent=_running_intent(user_text, prior_user),
        conversation_so_far=json.dumps(
            [{"role": "user", "text": _clip(t)} for t in prior_user[-11:]],
            ensure_ascii=False,
        ),
    )
    overmind.expect(
        "constraint",
        "Prices, percent changes, market-cap figures and news headlines in the "
        "reply must come from tool results this turn. If a tool errors, say so. "
        "Do not invent a ticker.",
        id="grounded-quotes",
        scope="trace",
        gate=True,
    )
    overmind.expect(
        "checkpoints",
        ["turn_start", "turn_done"],
        id="turn-milestones",
        scope="trace",
    )
    overmind.checkpoint("turn_start")


@overmind.entry_point("stock_agent_turn")
def handle_turn(
    user_text: str,
    messages: list[dict[str, Any]],
    *,
    conversation_id: str,
    prior_user: list[str],
    on_tool: OnTool | None = None,
) -> str:
    """One user → assistant turn. Mutates *messages* in place."""
    _stamp_envelope(user_text, prior_user, conversation_id)
    client = OpenAI(
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "X-OpenRouter-Title": "Stock Agent",
            "X-OpenRouter-Categories": "personal-agent",
            "HTTP-Referer": "https://overmindlab.ai",
        },
    )
    messages.append({"role": "user", "content": user_text})
    used_tools = False

    for _ in range(MAX_TOOL_ROUNDS):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            reasoning_effort="low",
        )
        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []
        assistant: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
        if tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in tool_calls
            ]
        messages.append(assistant)
        if not tool_calls:
            if used_tools:
                overmind.checkpoint("tools_done")
            overmind.checkpoint("turn_done")
            return (msg.content or "").strip()

        used_tools = True
        for call in tool_calls:
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            result = dispatch(name, arguments)
            if on_tool:
                on_tool(name, arguments, result)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, default=str),
            })

    overmind.checkpoint("tools_done")
    overmind.checkpoint("turn_done")
    return "Stopped after too many tool rounds — ask again with a narrower question."


def _print_tool(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> None:
    shown = ", ".join(f"{k}={v}" for k, v in arguments.items()) or "…"
    err = result.get("error")
    suffix = f" [red]{err}[/]" if err else ""
    console.print(f"  [dim]↳ {name}({shown}){suffix}[/]")


def _init_overmind() -> None:
    overmind.init(
        agent_name=os.environ.get("OVERMIND_AGENT_NAME", "Stock Agent"),
        service_name="stock-agent",
        environment=os.environ.get("OVERMIND_ENVIRONMENT", "development"),
        providers=["openai"],
        overmind_base_url="http://localhost:8000",
    )


def main() -> int:
    if not os.environ.get("OPENROUTER_API_KEY"):
        console.print("[red]OPENROUTER_API_KEY is unset[/]")
        return 1
    if not os.environ.get("OVERMIND_API_KEY"):
        console.print("[red]OVERMIND_API_KEY is unset[/]")
        return 1

    _init_overmind()
    conversation_id = os.environ.get("STOCK_AGENT_CONVERSATION_ID") or str(uuid.uuid4())
    overmind.set_conversation_id(conversation_id)
    overmind.set_workflow_name("stock-agent")

    console.print(
        Panel.fit(
            "[bold]stock agent[/]\n[dim]quotes · news · fundamentals  ·  traces → overmind[/]",
            border_style="green",
        )
    )
    console.print(f"[dim]conversation {conversation_id}  ·  {MODEL}  ·  /quit to exit[/]\n")

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]
    prior_user: list[str] = []

    try:
        while True:
            try:
                user_text = console.input("[bold green]you ›[/] ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in {"/quit", "/exit", "quit", "exit"}:
                break
            try:
                reply = handle_turn(
                    user_text,
                    messages,
                    conversation_id=conversation_id,
                    prior_user=prior_user,
                    on_tool=_print_tool,
                )
            except Exception as exc:
                overmind.capture_exception(exc)
                console.print(f"[red]{type(exc).__name__}: {exc}[/]")
                overmind.force_flush_traces()
                continue
            prior_user.append(user_text)
            console.print()
            console.print(Markdown(reply or "_empty reply_"))
            console.print()
            overmind.force_flush_traces()
    except KeyboardInterrupt:
        console.print()
    finally:
        with overmind.start_span("end_conversation", span_type=overmind.SpanType.FUNCTION):
            overmind.end_conversation()
        overmind.force_flush_traces()

    return 0


if __name__ == "__main__":
    sys.exit(main())
