"""check_setup(): is this computer ready for the labs? Prints one line per item."""
from __future__ import annotations

import os
import sys
from importlib import metadata

NEEDED = ["google-genai", "pydantic", "numpy", "matplotlib", "pillow", "networkx", "pandas", "jupyterlab"]
LATER = ["scikit-image", "mcp", "PyNiteFEA", "langgraph", "langchain", "langchain-google-genai"]


def _line(ok: bool | None, text: str) -> None:
    mark = {True: "[ok]     ", False: "[MISSING]", None: "[note]   "}[ok]
    print(mark, text)


def check_setup(call: bool = True) -> bool:
    """Check Python, the packages, the key, and one call. Returns True when the labs can run live.
    The key itself is never printed."""
    ready = True
    v = sys.version_info
    ok = (v.major, v.minor) >= (3, 11)
    _line(ok, f"Python {v.major}.{v.minor}.{v.micro} (3.11 or later is needed)")
    ready &= ok
    for name in NEEDED:
        try:
            _line(True, f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            _line(False, f"{name}: install it with the course requirements file")
            ready = False
    missing_later = [n for n in LATER if not _installed(n)]
    if missing_later:
        _line(None, "needed from Session 5 on, not installed yet: " + ", ".join(missing_later))
    names = [n for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY") if os.environ.get(n)]
    if len(names) == 2:
        _line(None, "both GEMINI_API_KEY and GOOGLE_API_KEY are set; GOOGLE_API_KEY wins. Set only one.")
    if not names:
        _line(None, "no API key found in the environment: the notebooks run from saved replies "
                    "and labeled stand-ins. For live calls, set GEMINI_API_KEY (see the setup page).")
        return False
    _line(True, f"an API key is set in {names[-1]} (its value is not shown)")
    if call and ready:
        try:
            from google import genai
            reply = genai.Client().models.generate_content(
                model="gemini-3.5-flash-lite", contents="Reply with the single word: ready")
            _line(True, f"one call returned: {reply.text.strip()[:40]!r}")
        except Exception as err:                       # show the service's message, never the key
            _line(False, f"the call failed: {type(err).__name__}: {str(err)[:200]}")
            ready = False
    return ready


def _installed(name: str) -> bool:
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False
