"""Overmind tracing, made optional for local dev.

If OVERMIND_API_KEY isn't set, init() is skipped and the decorators/lifecycle
calls below become no-ops instead of raising, so the agent still runs.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

TRACING_ENABLED = bool(os.environ.get("OVERMIND_API_KEY"))

if TRACING_ENABLED:
    from overmind import capture_exception, entry_point, force_flush_traces, init, set_conversation_id, tool

    init(
        agent_name=os.environ.get("OVERMIND_AGENT_NAME", "Stock Agent"),
        service_name="stock-agent",
        environment=os.environ.get("OVERMIND_ENVIRONMENT", "development"),
        providers=["openai"],
    )
else:

    def entry_point(name: str | None = None, **kwargs: Any) -> Callable[[F], F]:
        return lambda fn: fn

    def tool(name: str | None = None, **kwargs: Any) -> Callable[[F], F]:
        return lambda fn: fn

    def capture_exception(exception: Exception) -> None:
        pass

    def force_flush_traces(timeout_millis: int = 1000) -> None:
        pass

    def set_conversation_id(conversation_id: str) -> None:
        pass
