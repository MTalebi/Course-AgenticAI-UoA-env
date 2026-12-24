"""Helpers for the first cell of every notebook and for measured tables.

`start()` prints what a reader needs to know before trusting any output:
package versions, the model name, the mode (live, replay, or stand-in), and
the dates of the saved replies. `measured()` shows a table that needs real
model runs, or says "Not measured yet" when those runs do not exist yet. A stand-in
reply never reaches a count: `measured()` and `tally()` refuse it.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import platform
import warnings
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable

from .replay import MODEL, BudgetError, MissingReplyError, ReplayClient, connect, have_key, is_standin

CORE = ("cekit", "google-genai", "pydantic", "numpy")


def quiet() -> None:
    """Silence library chatter once, so that nothing prints to stderr in the built book."""
    for name in ("google_genai", "google_genai.types", "google_genai.models", "httpx", "mcp",
                 "langchain", "langgraph", "matplotlib.font_manager"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module=r"google\.genai.*")
    warnings.filterwarnings("ignore", message=".*non-text parts.*")
    try:                                         # in a notebook kernel: show every Matplotlib figure as a picture,
        from IPython import get_ipython          # also figures not made through pyplot (cekit.frame2d.plot)
        shell = get_ipython()
        if shell is not None and "IPKernelApp" in shell.config:
            shell.run_line_magic("matplotlib", "inline")
    except Exception:
        pass
    try:
        import matplotlib
        matplotlib.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "axes.spines.top": False,
                                    "axes.spines.right": False, "font.size": 10})
    except ImportError:
        pass


MODES = ("ask", "default", "live")


def go_to(folder: str | None) -> None:
    """Make `folder` (a chapter folder such as "ch01") the working folder, so that the chapter's helper
    modules and its recorded/ folder are found. A kernel started for the page's Run button starts at the top
    of the course files, not in the chapter's folder; in Jupyter on a laptop the folder is usually right already."""
    if not folder:
        return
    here = Path.cwd()
    if here.name == folder:
        return
    for candidate in (here / folder, here / "book" / folder, here / "Course_Materials" / "book" / folder,
                      here.parent / folder):
        if candidate.is_dir():
            os.chdir(candidate)
            return


KEY_PROMPT = "Gemini API key, or Enter for the saved replies: "


def _prompt_key() -> str:
    """A hidden prompt; the empty string when the reader presses Enter or the front end cannot ask."""
    try:
        from getpass import getpass
        return getpass(KEY_PROMPT).strip()
    except Exception:                       # a front end that cannot ask (no input box)
        return ""


def _ask_for_key(always: bool = False) -> bool:
    """Ask for the API key with a hidden prompt and keep it in this kernel's environment only.
    Without `always`, a key already in the environment is used without asking."""
    if have_key() and not always:
        return True
    key = _prompt_key()
    if key:
        os.environ["GEMINI_API_KEY"] = key
        return True
    return False if always else have_key()


def start(mode: str = "default", extra: Iterable[str] = (), recorded: str | Path = "recorded",
          folder: str | None = None) -> ReplayClient:
    """The first cell of every notebook. Choose the mode, print versions, model, mode, and the date of the
    saved replies; return the client.

    mode="ask"      (the setting in every notebook, because the book's web pages cannot edit a cell) a
                    hidden prompt asks for a key: Enter with nothing typed gives "default", a key gives
                    "live" with that key.
    mode="default"  the replies saved with the book (and labeled stand-ins where none is saved);
                    no network call, no key, no cost, even when a key is set.
    mode="live"     every model call goes to the service with your own key. If no key is set in the
                    environment, a hidden prompt asks for it; it is kept only while the kernel runs and is
                    never written to a file. Replies from a live run are not saved into the book's folder.

    A mode set in the environment (CEKIT_LLM_MODE, used by the book's own check, build, and recording
    tools) takes precedence over `mode`.
    """
    quiet()
    go_to(folder)
    if mode not in MODES:
        raise ValueError(f'mode must be "ask", "default", or "live", not {mode!r}')
    from_env = os.environ.get("CEKIT_LLM_MODE")
    keep_replies = from_env is not None
    if from_env is None:
        if mode == "ask":
            mode = "live" if _ask_for_key(always=True) else "default"
        elif mode == "live" and not _ask_for_key():
            print('No API key was given, so this run uses the saved replies (mode "default"). '
                  'Run this cell again to enter a key.')
            mode = "default"
        os.environ["CEKIT_LLM_MODE"] = "live" if mode == "live" else "offline"
    parts = [f"Python {platform.python_version()}"]
    for name in (*CORE, *extra):
        try:
            parts.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            parts.append(f"{name} NOT INSTALLED")
    try:
        client = connect(recorded, fresh=True)
    finally:
        if from_env is None:                  # the choice belongs to this kernel's first cell only
            del os.environ["CEKIT_LLM_MODE"]
    client.save = keep_replies
    print(" | ".join(parts))
    print(f"model: {MODEL} | run on {_dt.date.today().isoformat()}")
    print(client.describe())
    return client


def tally(answers: Iterable[Any], responses: Iterable[Any] = (), title: str = "") -> Counter | None:
    """Count equal answers and print them with the denominator.
    If any of `responses` is a stand-in, print "Not measured yet" and count nothing."""
    answers = list(answers)
    if any(is_standin(r) for r in responses):
        print(f"Not measured yet ({len(answers)} runs planned): these replies are stand-ins, so there is nothing to count.")
        return None
    counts = Counter(answers)
    if title:
        print(title)
    for value, n in counts.most_common():
        print(f"  {n:3d} of {len(answers)}  {value}")
    return counts


def measured(name: str, run: Callable[[], dict], planned: str,
             recorded: str | Path = "recorded") -> dict | None:
    """The saved result of an experiment that needs real model runs.

    - `recorded/measured_<name>.json` exists: return its content.
    - Otherwise run the experiment. If every reply came from the model (live now
      or saved earlier), save the result with its date and model and return it.
    - If any reply was a stand-in: print "Not measured yet: <planned>" and return None.
    """
    path = Path(recorded) / f"measured_{name}.json"
    client = connect(recorded)
    if path.exists() and client.mode != "live":
        return json.loads(path.read_text(encoding="utf-8"))
    before, verbose = client.store.served["stand-in"], client.verbose
    client.verbose = False
    result = None
    try:
        result = run()
    except MissingReplyError:                      # no saved reply and no key: nothing to measure yet
        pass
    except BudgetError as err:                     # a key, but the run would pass the cost limit of this kernel
        client.verbose = verbose
        print(f"Not measured yet: {planned}. Stopped: {err} Raise CEKIT_BUDGET_USD to run it, or use the recorded runs.")
        return None
    finally:
        client.verbose = verbose
    if result is None or client.store.served["stand-in"] > before:
        print(f"Not measured yet: {planned}. No recorded runs yet; with an API key, this cell runs the experiment.")
        return None
    record = {"name": name, "model": MODEL, "date": _dt.date.today().isoformat(), "status": "measured", **result}
    if client.save:                                # a reader's own live run does not replace the book's record
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return record


def label(record: dict | None) -> str:
    """The evidence label of a measured record: 'measured, <model>, <date>'."""
    if record is None:
        return "Not measured yet"
    return f"measured, {record['model']}, {record['date']}"
