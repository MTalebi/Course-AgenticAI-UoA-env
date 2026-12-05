"""One helper around the API call: the reply, the meter, and saved replies.

Students write a first version of `ask` themselves in Lab 2. This is the one
the later sessions import. The key is read from the environment by the client
and is never written to a file, a log, or an output.
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.genai import types

from .replay import MODEL, connect, is_standin

PRICE_IN_USD, PRICE_OUT_USD = 0.30, 2.50      # per million tokens, paid tier, checked 2026-11-18
CALLS_CSV = Path("calls.csv")
COLUMNS = ["time", "model", "tokens_in", "tokens_cached", "tokens_out", "tokens_thinking",
           "cost_usd", "seconds", "source"]


@dataclass
class Reply:
    text: str | None
    response: Any                   # the service's whole response object
    tokens_in: int
    tokens_cached: int
    tokens_out: int                 # answer tokens plus thinking tokens
    tokens_thinking: int
    cost_usd: float                 # an upper bound: every input token at the full rate
    seconds: float
    source: str                     # "live", "replay", or "stand-in"
    standin: bool


def ask(contents, *, system=None, schema=None, tools=None, config=None, use_saved=True) -> Reply:
    """Call the model once. Return the reply and append one line to calls.csv."""
    client = connect()
    cfg = dict(config or {})
    if system:
        cfg["system_instruction"] = system
    if schema is not None:
        cfg["response_mime_type"] = "application/json"
        cfg["response_json_schema"] = schema.model_json_schema()
    if tools:
        cfg["tools"] = tools
    before = (client.mode, client.verbose)
    client.mode = client.mode if use_saved else ("live" if client.real else "auto")
    client.verbose = False                     # the Reply carries the source; no label line per call
    start = time.perf_counter()
    try:
        response = client.models.generate_content(model=MODEL, contents=contents, config=cfg or None)
    finally:
        client.mode, client.verbose = before
    seconds = time.perf_counter() - start
    u = response.usage_metadata
    tokens_in = (u.prompt_token_count or 0) if u else 0
    thinking = (u.thoughts_token_count or 0) if u else 0
    tokens_out = ((u.candidates_token_count or 0) if u else 0) + thinking
    cached = (u.cached_content_token_count or 0) if u else 0
    cost = (tokens_in * PRICE_IN_USD + tokens_out * PRICE_OUT_USD) / 1_000_000
    has_text = any(p.text for p in (response.candidates[0].content.parts or []))
    reply = Reply(response.text if has_text else None, response, tokens_in, cached, tokens_out,
                  thinking, cost, seconds, client.last_source, is_standin(response))
    new = not CALLS_CSV.exists()
    with open(CALLS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLUMNS)
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), MODEL, tokens_in, cached, tokens_out,
                    thinking, f"{cost:.6f}", f"{seconds:.2f}", reply.source])
    return reply


__all__ = ["MODEL", "PRICE_IN_USD", "PRICE_OUT_USD", "Reply", "ask", "connect", "is_standin", "types"]
