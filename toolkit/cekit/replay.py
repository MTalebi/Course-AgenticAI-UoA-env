"""The client the notebooks use: live, replay, or stand-in, behind the same calls.

`connect()` returns an object with the calls of the service's own client that
the course uses (`client.models.generate_content`, `count_tokens`,
`embed_content`, and `client.aio.models.generate_content`). For each request
it decides, in this order:

1. replay    a saved reply for this request exists in the `recorded/`
             folder next to the notebook: return it, with no network call;
2. live      an API key is set: call the service, save the reply, return it;
3. stand-in  neither: return a hand-written reply from `recorded/standins.json`
             that has the right shape only.

A saved reply is found by the exact request. Two differences between machines
do not count: rounding noise in a number, and the compression of a picture.

A stand-in is an illustration, not a model reply. It is labeled when it is
served, `is_standin(response)` is true for it, and the helpers in
`cekit.evals` and `cekit.notebook` refuse to count it.

Set CEKIT_LLM_MODE=offline to forbid network calls even with a key, or
CEKIT_LLM_MODE=live to ignore saved replies and call the service every time.
The key is read from the environment and is never written anywhere.
"""
from __future__ import annotations

import base64
import datetime as _dt
import enum
import hashlib
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

MODEL = "gemini-3.5-flash-lite"            # the one place where the model name is written
STANDIN_LABEL = "illustration, not a model reply"


def have_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _mode_setting() -> str:
    return os.environ.get("CEKIT_LLM_MODE", "auto").lower()


class BudgetError(RuntimeError):
    """The estimated cost of new live calls passed CEKIT_BUDGET_USD."""


class MissingReplyError(RuntimeError):
    """No saved reply, no key, and no stand-in for a request."""


# ---- a stable key for a request ----------------------------------------------
def _file_key(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _canon(obj: Any, file_key: Callable[[bytes], str] = _file_key) -> Any:
    """Turn a request into plain data that hashes the same way every time."""
    from pydantic import BaseModel
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, bytes):
        return file_key(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, type):
        if issubclass(obj, BaseModel):
            return obj.model_json_schema()
        if issubclass(obj, enum.Enum):
            return [m.value for m in obj]
        return obj.__name__
    if isinstance(obj, BaseModel):
        return _canon(obj.model_dump(exclude_none=True), file_key)
    if isinstance(obj, dict):
        return {str(k): _canon(v, file_key) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
                if v is not None and k != "thought_signature"}
    if isinstance(obj, (list, tuple)):
        return [_canon(v, file_key) for v in obj]
    if callable(obj):
        return getattr(obj, "__name__", "callable")
    return type(obj).__name__


def _inline(obj: Any, file_key: Callable[[bytes], str] = _file_key) -> Any:
    """Shorten image bytes that were base64-encoded inside a dumped request."""
    if isinstance(obj, dict):
        if "data" in obj and "mime_type" in obj and isinstance(obj["data"], str) and len(obj["data"]) > 200:
            raw = base64.b64decode(obj["data"]) if not obj["data"].startswith("sha256:") else b""
            return {"mime_type": obj["mime_type"], "data": file_key(raw)}
        return {k: _inline(v, file_key) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_inline(v, file_key) for v in obj]
    return obj


def request_key(kind: str, model: str, contents: Any, config: Any) -> str:
    plain = _inline(_canon({"kind": kind, "model": model, "contents": contents, "config": config}))
    return _digest(plain)


def _digest(plain: Any) -> str:
    return hashlib.sha256(json.dumps(plain, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]


# The same request can differ in two details from one machine to the next. A tool result can carry the
# rounding noise of the solver (an equilibrium error of 3.8e-13 kN on one processor, -1.1e-13 on another),
# and a picture drawn or cut out by code is compressed differently. The portable key leaves both out, so
# that a reply recorded on one machine is found on another.
_TINY = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?e-(?:0[7-9]|[1-9]\d+)(?![\w.])", re.I)
_MINUS_ZERO = re.compile(r"(?<![\w.])-(0(?:\.0+)?)(?![\w.])")
_MODEL_KEY = "cekit-model"                  # the PNG text entry that cekit.frame2d.render_png writes


def _without_noise(obj: Any) -> Any:
    """The same data with rounding noise (below 1e-6 in size) written as 0, in numbers and inside text."""
    if isinstance(obj, float):
        return 0.0 if abs(obj) < 1e-6 else obj
    if isinstance(obj, str):
        return _MINUS_ZERO.sub(r"\1", _TINY.sub("0.0", obj))
    if isinstance(obj, dict):
        return {k: _without_noise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_without_noise(v) for v in obj]
    return obj


def _picture_key(raw: bytes) -> str:
    """A picture by what it shows: the frame model written into the file, otherwise its pixels."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if image.info.get(_MODEL_KEY):
                return f"model:{image.info[_MODEL_KEY]}"
            pixels = image.convert("RGBA")
            return f"pixels:{pixels.width}x{pixels.height}:{hashlib.sha256(pixels.tobytes()).hexdigest()}"
    except OSError:                            # not a picture
        return _file_key(raw)


def portable_key(kind: str, model: str, contents: Any, config: Any) -> str:
    """The key of a request without rounding noise and picture compression, the same on every machine."""
    request = {"kind": kind, "model": model, "contents": contents, "config": config}
    return _digest(_without_noise(_inline(_canon(request, _picture_key), _picture_key)))


def _text_view(contents: Any, config: Any) -> tuple[str, int]:
    """All the text of a request (for matching a stand-in) and its number of model turns."""
    texts: list[str] = []
    turns = 0

    def walk(o: Any) -> None:
        nonlocal turns
        if isinstance(o, str):
            texts.append(o)
        elif isinstance(o, dict):
            if o.get("role") == "model":
                turns += 1
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(_canon(contents))
    cfg = _canon(config) or {}
    if isinstance(cfg, dict) and cfg.get("system_instruction"):
        walk(cfg["system_instruction"])
    return "\n".join(texts), turns


# ---- the store of saved replies -----------------------------------------------
class Store:
    """Saved replies (`replies.jsonl`) and stand-ins (`standins.json`) of one folder."""

    def __init__(self, folder: str | Path = "recorded"):
        self.folder = Path(folder)
        self.saved: dict[str, list[dict]] = {}       # by the exact request
        self.portable: dict[str, list[dict]] = {}    # the same replies by their portable key, where one is saved
        self.standins: list[dict] = []
        self.seen: Counter[str] = Counter()          # how often each request was made in this session
        self.served: Counter[str] = Counter()        # "replay", "live", "stand-in"
        self.dates: set[str] = set()
        self.load()

    def load(self) -> None:
        self.saved.clear()
        self.portable.clear()
        path = self.folder / "replies.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._index(rec)
                    self.dates.add(rec.get("date", "")[:10])
        path = self.folder / "standins.json"
        self.standins = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def _index(self, rec: dict) -> None:
        self.saved.setdefault(rec["key"], []).append(rec)
        if rec.get("portable"):
            self.portable.setdefault(rec["portable"], []).append(rec)

    def find(self, kind: str, model: str, contents: Any, config: Any) -> tuple[str, list[dict], int]:
        """The key of a request, the replies saved for it, and how often this session has made it before.

        The exact request is looked up first. The portable key is used only when nothing is saved under it."""
        key = found_by = request_key(kind, model, contents, config)
        saved = self.saved.get(key, [])
        if not saved and self.portable:
            found_by = portable_key(kind, model, contents, config)
            saved = self.portable.get(found_by, [])
        k = self.seen[found_by]
        self.seen[found_by] += 1
        return key, saved, k

    def append(self, key: str, kind: str, model: str, preview: str, response: dict, portable: str = "") -> dict:
        from google import genai
        rec = {"key": key, "portable": portable, "kind": kind, "model": model,
               "date": _dt.datetime.now().isoformat(timespec="seconds"),
               "sdk": f"google-genai {genai.__version__}", "request": preview[:160], "response": response}
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / "replies.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._index(rec)
        self.dates.add(rec["date"][:10])
        return rec

    def find_standin(self, text: str, turn: int, kind: str) -> dict | None:
        for entry in self.standins:
            match = entry.get("match", [])
            match = [match] if isinstance(match, str) else match
            if entry.get("kind", "generate") != kind:
                continue
            if "turn" in entry and entry["turn"] != turn:
                continue
            if all(m in text for m in match):
                return entry
        return None


def _estimate_tokens(text: str) -> int:
    """About 4 characters per token (the service's own rule of thumb). An estimate."""
    return max(1, round(len(text) / 4))


def _standin_response(entry: dict, k: int, request_text: str) -> dict:
    replies = entry["replies"]
    spec = replies[k % len(replies)]
    if "calls" in spec:
        parts = [{"function_call": {"name": c["name"], "args": c.get("args", {}),
                                    "id": f"standin-call-{k}-{i}"}} for i, c in enumerate(spec["calls"])]
        out_text = json.dumps(spec["calls"])
    else:
        out_text = spec["text"] if "text" in spec else json.dumps(spec["json"])
        parts = [{"text": out_text}]
    n_in, n_out = _estimate_tokens(request_text), _estimate_tokens(out_text)
    return {"candidates": [{"content": {"role": "model", "parts": parts},
                            "finish_reason": spec.get("finish_reason", "STOP")}],
            "usage_metadata": {"prompt_token_count": n_in, "candidates_token_count": n_out,
                               "total_token_count": n_in + n_out},
            "model_version": "stand-in", "response_id": f"standin-{entry.get('slot', '?')}"}


def is_standin(response: Any) -> bool:
    """True when a response (or a cekit Reply) is a stand-in and not a model reply."""
    if getattr(response, "standin", False):
        return True
    rid = getattr(response, "response_id", None) or ""
    return str(rid).startswith("standin-") or getattr(response, "_standin", False)


def _saved_response(saved: dict, config: Any):
    """A saved reply as the kit's response object, with `parsed` as the kit sets it on a live reply.

    The kit fills `parsed` from the request's response schema: a model object for a Pydantic class,
    an Enum member for an Enum. Saved as JSON, it becomes a dict or a plain string, and a plain
    string does not load back (found on 2026-12-17 with an Enum schema), so it is rebuilt here."""
    import enum
    from google.genai import types
    from pydantic import BaseModel
    data = dict(saved)
    parsed = data.pop("parsed", None)
    response = types.GenerateContentResponse.model_validate(data)
    if parsed is None:
        return response
    schema = config.get("response_schema") if isinstance(config, dict) else getattr(config, "response_schema", None)
    try:
        if isinstance(schema, type) and issubclass(schema, enum.Enum):
            response.parsed = schema(parsed)
        elif isinstance(schema, type) and issubclass(schema, BaseModel) and isinstance(parsed, dict):
            response.parsed = schema.model_validate(parsed)
        elif isinstance(parsed, (dict, list)):
            response.parsed = parsed
    except (ValueError, TypeError):
        pass
    return response


# ---- the client ----------------------------------------------------------------
class _Models:
    def __init__(self, owner: "ReplayClient"):
        self._o = owner

    def generate_content(self, *, model: str, contents: Any, config: Any = None):
        from google.genai import types
        o, st = self._o, self._o.store
        key, saved, k = st.find("generate", model, contents, config)
        text, turn = _text_view(contents, config)
        if o.mode != "live" and k < len(saved):
            rec = saved[k]
            o._note("replay", f"recorded {rec['date'][:10]}, {rec['model']}")
            return _saved_response(rec["response"], config)
        if o.real is not None:
            o._check_budget()
            response = o.real.models.generate_content(model=model, contents=contents, config=config)
            if o.save:                          # a reader's live run is not saved into the book
                st.append(key, "generate", model, text[-160:], response.model_dump(mode="json", exclude_none=True),
                          portable_key("generate", model, contents, config))
            u = response.usage_metadata
            if u:                               # paid-tier prices of 2026-11-18, every input token at the full rate
                out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
                o.spent_usd += ((u.prompt_token_count or 0) * 0.30 + out * 2.50) / 1e6
            o._note("live", f"live {_dt.date.today().isoformat()}, {model}")
            return response
        entry = st.find_standin(text, turn, "generate")
        if entry is None:
            raise MissingReplyError(
                "No saved reply and no stand-in for this request, and no API key is set.\n"
                f"  request key {key}, model turns so far {turn}\n  request text ends: ...{text[-200:]!r}\n"
                f"Add a stand-in to {st.folder / 'standins.json'} or record with tools/record_replies.py.")
        o._note("stand-in", f"stand-in {entry.get('slot', '?')}: {STANDIN_LABEL}")
        return types.GenerateContentResponse.model_validate(_standin_response(entry, k, text))

    def count_tokens(self, *, model: str, contents: Any, config: Any = None):
        from google.genai import types
        o, st = self._o, self._o.store
        key, saved, _ = st.find("count", model, contents, config)
        if o.mode != "live" and saved:
            return types.CountTokensResponse.model_validate(saved[0]["response"])
        text, _ = _text_view(contents, config)
        if o.real is not None:
            response = o.real.models.count_tokens(model=model, contents=contents, config=config)
            if o.save:                          # a reader's live run is not saved into the book
                st.append(key, "count", model, text[-160:], response.model_dump(mode="json", exclude_none=True),
                          portable_key("count", model, contents, config))
            return response
        o._note("stand-in", "estimate by the 4-characters-per-token rule, not the tokenizer")
        response = types.CountTokensResponse(total_tokens=_estimate_tokens(text))
        object.__setattr__(response, "_standin", True)
        return response

    def embed_content(self, *, model: str, contents: Any, config: Any = None):
        from google.genai import types
        o, st = self._o, self._o.store
        key, saved, _ = st.find("embed", model, contents, config)
        if o.mode != "live" and saved:
            return types.EmbedContentResponse.model_validate(saved[0]["response"])
        text, _ = _text_view(contents, config)
        if o.real is not None:
            response = o.real.models.embed_content(model=model, contents=contents, config=config)
            if o.save:                          # a reader's live run is not saved into the book
                st.append(key, "embed", model, text[-160:], response.model_dump(mode="json", exclude_none=True),
                          portable_key("embed", model, contents, config))
            return response
        raise MissingReplyError(
            "No saved embedding for this text and no API key is set. Embeddings have no stand-in: "
            "a made-up vector would carry no meaning. Record with tools/record_replies.py.")


class _AioModels:
    def __init__(self, sync: _Models):
        self._sync = sync

    async def generate_content(self, *, model: str, contents: Any, config: Any = None):
        return self._sync.generate_content(model=model, contents=contents, config=config)


class _Aio:
    def __init__(self, sync: _Models):
        self.models = _AioModels(sync)


class ReplayClient:
    """The service's client in live mode; saved replies and stand-ins otherwise."""

    def __init__(self, recorded: str | Path = "recorded", verbose: bool = True):
        self.store = Store(recorded)
        self.verbose = verbose
        self.last_source = ""
        self.spent_usd = 0.0
        self.save = True                       # False for a reader's own live run (cekit.start)
        setting = _mode_setting()
        self.real = None
        if have_key() and setting != "offline":
            from google import genai
            from google.genai import types
            # The service's page says the kit retries 429 and 5xx up to four times; the pinned kit (3.7.0)
            # makes one attempt unless told (tools/pattern_check.md, difference 1). Pattern P13's options:
            retry = types.HttpRetryOptions(attempts=5, initial_delay=1.0, max_delay=60.0)
            self.real = genai.Client(http_options=types.HttpOptions(retry_options=retry))
        self.mode = "live" if (setting == "live" and self.real is not None) else "auto"
        self.models = _Models(self)
        self.aio = _Aio(self.models)

    def _check_budget(self) -> None:
        budget = float(os.environ.get("CEKIT_BUDGET_USD", "0.5"))   # per kernel; tools/record_replies.py sets 5
        if self.spent_usd > budget:
            raise BudgetError(f"New live calls in this session cost about ${self.spent_usd:.2f}, above the "
                              f"limit of ${budget:.2f} (CEKIT_BUDGET_USD). Nothing more is sent.")

    def _note(self, source: str, line: str) -> None:
        self.store.served[source] += 1
        self.last_source = source
        if self.verbose:
            print(f"[{line}]")

    def describe(self) -> str:
        """One line for the first cell of a notebook."""
        n_saved = sum(len(v) for v in self.store.saved.values())
        dates = sorted(d for d in self.store.dates if d)
        when = (dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}") if dates else "none yet"
        if self.real is not None and self.mode == "live":
            mode = "live (every model call goes to the service with your key)"
        elif self.real is not None:
            mode = "live where no reply is saved (a key is set; saved replies are reused)"
        elif n_saved:
            mode = "default, the saved replies (no network call, no key, no cost)"
        else:
            mode = "default, but no replies are saved for this page (every model reply shown is a labeled stand-in)"
        lines = [f"mode: {mode}"]
        if n_saved:
            lines.append(f"saved replies: {n_saved}, recorded with the course model on {when}")
        if n_saved and self.real is None:
            lines.append("a request with no saved reply gets a labeled stand-in: the shape of a reply, not a model reply")
        return "\n".join(lines)


_clients: dict[str, ReplayClient] = {}


def connect(recorded: str | Path = "recorded", verbose: bool = True, fresh: bool = False) -> ReplayClient:
    """The client for this notebook. With a key and no saved reply this calls the
    service exactly as `genai.Client()` would; the result is then saved."""
    key = str(Path(recorded).resolve())
    if fresh or key not in _clients:
        _clients[key] = ReplayClient(recorded, verbose)
    return _clients[key]
