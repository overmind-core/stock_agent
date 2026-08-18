"""Yahoo Finance tools. Each call is an Overmind ``tool_call`` span."""

from __future__ import annotations

import math
from typing import Any

import yfinance as yf

import overmind

_NEWS_CAP = 5
_HISTORY_CAP = 10


def _num(value: Any, digits: int = 4) -> float | None:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(n) or math.isinf(n):
        return None
    return round(n, digits)


def _ticker(symbol: str) -> str:
    ticker = (symbol or "").strip().upper()
    if not ticker or len(ticker) > 16:
        raise ValueError(f"invalid ticker {symbol!r}")
    return ticker


def news_item(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Flatten both legacy yfinance news rows and the nested ``content`` shape."""
    if not isinstance(raw, dict):
        return None
    content = raw.get("content") if isinstance(raw.get("content"), dict) else {}
    title = str(raw.get("title") or content.get("title") or "").strip()
    if not title:
        return None
    url = (
        raw.get("link")
        or raw.get("url")
        or (content.get("canonicalUrl") or {}).get("url")
        or (content.get("clickThroughUrl") or {}).get("url")
        or ""
    )
    publisher = (
        raw.get("publisher")
        or (content.get("provider") or {}).get("displayName")
        or ""
    )
    published = raw.get("providerPublishTime") or content.get("pubDate") or content.get("displayTime") or ""
    item: dict[str, Any] = {"title": title}
    if publisher:
        item["publisher"] = str(publisher)
    if url:
        item["url"] = str(url)
    if published:
        item["published"] = str(published)
    return item


def _change_pct(last: float | None, prev: float | None) -> float | None:
    if last is None or prev in (None, 0):
        return None
    return round((last - prev) / prev * 100, 2)


@overmind.tool()
def get_price(ticker: str) -> dict[str, Any]:
    """Last price, previous close, and session change for a Yahoo ticker."""
    symbol = _ticker(ticker)
    info = yf.Ticker(symbol).fast_info
    last = _num(getattr(info, "last_price", None))
    prev = _num(getattr(info, "previous_close", None))
    if last is None:
        return {"ticker": symbol, "error": "no quote"}
    return {
        "ticker": symbol,
        "price": last,
        "previous_close": prev,
        "change_pct": _change_pct(last, prev),
        "currency": str(getattr(info, "currency", None) or ""),
        "exchange": str(getattr(info, "exchange", None) or ""),
        "market_state": str(getattr(info, "market_state", None) or ""),
    }


@overmind.tool()
def get_news(ticker: str, limit: int = 5) -> dict[str, Any]:
    """Recent Yahoo Finance headlines for a ticker."""
    symbol = _ticker(ticker)
    cap = max(1, min(int(limit or _NEWS_CAP), _NEWS_CAP))
    items = [n for n in (news_item(raw) for raw in (yf.Ticker(symbol).news or [])) if n]
    return {"ticker": symbol, "headlines": items[:cap]}


@overmind.tool()
def get_fundamentals(ticker: str) -> dict[str, Any]:
    """Market cap, PE, 52-week range, dividend yield, sector."""
    symbol = _ticker(ticker)
    raw = yf.Ticker(symbol).info or {}
    if not raw.get("symbol") and not raw.get("shortName"):
        return {"ticker": symbol, "error": "no fundamentals"}
    return {
        "ticker": symbol,
        "name": raw.get("shortName") or raw.get("longName") or "",
        "sector": raw.get("sector") or "",
        "industry": raw.get("industry") or "",
        "market_cap": _num(raw.get("marketCap"), 0),
        "pe_trailing": _num(raw.get("trailingPE")),
        "pe_forward": _num(raw.get("forwardPE")),
        "fifty_two_week_low": _num(raw.get("fiftyTwoWeekLow")),
        "fifty_two_week_high": _num(raw.get("fiftyTwoWeekHigh")),
        "dividend_yield": _num(raw.get("dividendYield")),
        "currency": raw.get("currency") or "",
    }


@overmind.tool()
def get_history(ticker: str, period: str = "1mo") -> dict[str, Any]:
    """OHLC history. period is a Yahoo range such as 5d, 1mo, 3mo, 1y."""
    symbol = _ticker(ticker)
    allowed = {"5d", "1mo", "3mo", "6mo", "1y", "ytd"}
    span = period if period in allowed else "1mo"
    frame = yf.Ticker(symbol).history(period=span, auto_adjust=True)
    if frame is None or frame.empty:
        return {"ticker": symbol, "period": span, "error": "no history"}
    rows = []
    for ts, row in frame.tail(_HISTORY_CAP).iterrows():
        rows.append(
            {
                "date": ts.date().isoformat() if hasattr(ts, "date") else str(ts),
                "open": _num(row.get("Open")),
                "high": _num(row.get("High")),
                "low": _num(row.get("Low")),
                "close": _num(row.get("Close")),
                "volume": _num(row.get("Volume"), 0),
            }
        )
    return {"ticker": symbol, "period": span, "bars": rows}


@overmind.tool()
def search_ticker(query: str) -> dict[str, Any]:
    """Resolve a company name or fragment to Yahoo tickers."""
    q = (query or "").strip()
    if not q:
        return {"query": query, "matches": []}
    search = yf.Search(q, max_results=5)
    matches = []
    for row in search.quotes or []:
        symbol = str(row.get("symbol") or "").strip()
        if not symbol:
            continue
        matches.append(
            {
                "ticker": symbol,
                "name": row.get("shortname") or row.get("longname") or "",
                "exchange": row.get("exchDisp") or row.get("exchange") or "",
                "type": row.get("quoteType") or "",
            }
        )
    return {"query": q, "matches": matches}


TOOL_FNS = {
    "get_price": get_price,
    "get_news": get_news,
    "get_fundamentals": get_fundamentals,
    "get_history": get_history,
    "search_ticker": search_ticker,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Last price and session change for a Yahoo Finance ticker (e.g. AAPL, MSFT, ^GSPC).",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string", "description": "Yahoo ticker symbol"}},
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_news",
            "description": "Recent Yahoo Finance headlines for a ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "limit": {"type": "integer", "description": "1–5 headlines"},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fundamentals",
            "description": "Market cap, PE, 52-week range, dividend yield, sector.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_history",
            "description": "Recent OHLC bars. period: 5d, 1mo, 3mo, 6mo, 1y, ytd.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "period": {"type": "string", "enum": ["5d", "1mo", "3mo", "6mo", "1y", "ytd"]},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_ticker",
            "description": "Look up a Yahoo ticker from a company name when the symbol is unknown.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


def dispatch(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    fn = TOOL_FNS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**arguments)
    except TypeError as exc:
        return {"error": str(exc)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    legacy = news_item({"title": "AAPL beats", "publisher": "Reuters", "link": "http://x"})
    nested = news_item(
        {
            "content": {
                "title": "Nested",
                "canonicalUrl": {"url": "http://n"},
                "provider": {"displayName": "WSJ"},
            }
        }
    )
    assert legacy == {"title": "AAPL beats", "publisher": "Reuters", "url": "http://x"}
    assert nested == {"title": "Nested", "publisher": "WSJ", "url": "http://n"}
    assert news_item({}) is None
    assert _change_pct(110, 100) == 10.0
    print("ok")
