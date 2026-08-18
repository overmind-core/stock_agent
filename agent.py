"""Terminal stock-research agent, traced with Overmind."""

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

from overmind_shim import TRACING_ENABLED, capture_exception, entry_point, force_flush_traces, set_conversation_id
from tools import TOOL_SCHEMAS, dispatch

MODEL = os.environ.get("STOCK_AGENT_MODEL", "openai/gpt-5-mini")
MAX_TOOL_ROUNDS = 6

SYSTEM = """You are a markets desk assistant. Use tools for any price, change,
fundamental, history, or headline. Search for a ticker when the user names a
company. Cite figures from this turn's tool results only — never invent a
price or a headline. If a tool errors, say so. Keep replies short."""

console = Console()
OnTool = Callable[[str, dict[str, Any], dict[str, Any]], None]


@entry_point("stock_agent_turn")
def handle_turn(
    user_text: str,
    messages: list[dict[str, Any]],
    *,
    on_tool: OnTool | None = None,
) -> str:
    """One user → assistant turn. Mutates *messages* in place."""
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
            return (msg.content or "").strip()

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

    return "Stopped after too many tool rounds — ask again with a narrower question."


def _print_tool(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> None:
    shown = ", ".join(f"{k}={v}" for k, v in arguments.items()) or "…"
    err = result.get("error")
    suffix = f" [red]{err}[/]" if err else ""
    console.print(f"  [dim]↳ {name}({shown}){suffix}[/]")


def main() -> int:
    if not os.environ.get("OPENROUTER_API_KEY"):
        console.print("[red]OPENROUTER_API_KEY is unset[/]")
        return 1

    conversation_id = os.environ.get("STOCK_AGENT_CONVERSATION_ID") or str(uuid.uuid4())
    set_conversation_id(conversation_id)

    if not TRACING_ENABLED:
        console.print("[yellow]OVERMIND_API_KEY is unset — tracing disabled[/]")

    console.print(
        Panel.fit(
            "[bold]stock agent[/]\n[dim]quotes · news · fundamentals  ·  traces → overmind[/]",
            border_style="green",
        )
    )
    console.print(f"[dim]conversation {conversation_id}  ·  {MODEL}  ·  /quit to exit[/]\n")

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]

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
                reply = handle_turn(user_text, messages, on_tool=_print_tool)
            except Exception as exc:
                capture_exception(exc)
                console.print(f"[red]{type(exc).__name__}: {exc}[/]")
                force_flush_traces()
                continue
            console.print()
            console.print(Markdown(reply or "_empty reply_"))
            console.print()
            force_flush_traces()
    except KeyboardInterrupt:
        console.print()
    finally:
        force_flush_traces()

    return 0


if __name__ == "__main__":
    sys.exit(main())
