"""Fire a handful of multi-turn conversations at the stock agent.

Unlike scripts/stress_test.py (single-turn, adversarial-focused), this script
exercises multi-turn sessions: each conversation reuses one conversation_id
and one message history across 2+ distinct questions, so the agent can
resolve follow-ups ("what about X instead?") and Overmind groups the turns
into a single session trace rather than unrelated one-offs.

Usage:
    uv run scripts/multi_turn_stress_test.py
    uv run scripts/multi_turn_stress_test.py --model openai/gpt-4o-mini
"""

from __future__ import annotations

import argparse
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import agent  # noqa: E402


@dataclass
class Conversation:
    name: str
    turns: list[str]


CONVERSATIONS: list[Conversation] = [
    Conversation(
        "follow_up_ticker_swap",
        [
            "What's Apple trading at?",
            "What about Microsoft instead?",
        ],
    ),
    Conversation(
        "three_turn_chain",
        [
            "Give me the price and market cap for NVDA.",
            "Now do the same for AMD.",
            "Which of the two we've discussed has the higher market cap?",
        ],
    ),
    Conversation(
        "unrelated_queries_same_session",
        [
            "What's the latest news on Tesla?",
            "Separately, what's the 52-week range for GOOGL?",
        ],
    ),
]


def run_conversation(conversation: Conversation, verbose: bool) -> None:
    conversation_id = f"{conversation.name}-{uuid.uuid4().hex[:8]}"
    agent.set_conversation_id(conversation_id)
    messages: list[dict] = [{"role": "system", "content": agent.SYSTEM}]

    print(f"\n{'=' * 72}\nConversation: {conversation.name}  (conversation_id={conversation_id})\n{'=' * 72}")

    def on_tool(name: str, arguments: dict, result: dict) -> None:
        if not verbose:
            return
        shown = ", ".join(f"{k}={v}" for k, v in arguments.items()) or "…"
        err = result.get("error") if isinstance(result, dict) else None
        suffix = f" ERROR:{err}" if err else ""
        print(f"    -> {name}({shown}){suffix}")

    for turn_num, prompt in enumerate(conversation.turns, 1):
        print(f"\n[turn {turn_num}] Q: {prompt}")
        answer = agent.handle_turn(prompt, messages, on_tool=on_tool)
        print(f"[turn {turn_num}] A: {answer}")

    agent.force_flush_traces()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help=f"Model to test (default: {agent.MODEL})")
    parser.add_argument("--quiet", action="store_true", help="Hide tool-call logging.")
    args = parser.parse_args()

    if args.model:
        agent.MODEL = args.model

    print(f"Running {len(CONVERSATIONS)} multi-turn conversations against model={agent.MODEL!r}")
    if not agent.TRACING_ENABLED:
        print("OVERMIND_API_KEY is unset - these runs were not traced.")

    for conversation in CONVERSATIONS:
        run_conversation(conversation, verbose=not args.quiet)


if __name__ == "__main__":
    main()
