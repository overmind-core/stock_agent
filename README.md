# Stock agent

Terminal chat that looks up Yahoo Finance quotes, news, fundamentals, and
history. Every turn is an Overmind `entry_point` span, grouped into a session
by conversation id, with each Yahoo Finance call as a `@tool` span.

## Run

```bash
uv venv
uv pip install -r requirements.txt
cp .env.example .env   # fill in OPENROUTER_API_KEY, and OVERMIND_API_KEY for tracing
uv run agent.py
```

`OPENROUTER_API_KEY` is required. `OVERMIND_API_KEY` is optional — without it
the agent still runs, just with tracing disabled (see `overmind_shim.py`).

Optional: `STOCK_AGENT_MODEL` (default `gpt-5-mini`), `STOCK_AGENT_CONVERSATION_ID`
(reuse a session), `OVERMIND_API_URL` (defaults to the hosted Overmind console;
point it at a local platform instance, e.g. `http://localhost:8000`, for local dev),
`OVERMIND_AGENT_ID` (console UUID — set this if the platform already discovered
this repo's agent via a GitHub scan, so traces attach to that record instead of
an unlabeled one auto-created from `agent_name`).

Type `/quit` to end the conversation and flush traces.

## Tracing

Tracing only turns on when `OVERMIND_API_KEY` is set — see `overmind_shim.py`,
which no-ops the calls below otherwise.

| Signal | How |
|---|---|
| Agent identity | `overmind.init(agent_name="Stock Agent", service_name="stock-agent", providers=["openai"])` |
| Conversation | `set_conversation_id` — groups a session's turns together |
| Turn span | `@entry_point("stock_agent_turn")` on `handle_turn` |
| Tool spans | `@tool()` on `get_price` / `get_news` / `get_fundamentals` / `get_history` / `search_ticker` |
