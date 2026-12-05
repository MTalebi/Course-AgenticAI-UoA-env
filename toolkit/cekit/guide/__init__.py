"""The Mini Design Guide of the course: its table of uses as data.

The guide is a teaching document (an owner's design criteria for a fictitious
building). Its live loads are the guide's teaching values, not the building
code's, and must not be used for design. The lookup is code; choosing the row
is the decision of Session 4.
"""

from __future__ import annotations

import json
from pathlib import Path

USES_FILE = Path(__file__).parent / "uses.json"

with open(USES_FILE, encoding="utf-8") as _handle:
    _LIVE_LOAD_KPA: dict[str, float] = {
        row["use"]: float(row["live_load_kPa"]) for row in json.load(_handle)["uses"]
    }

USES: list[str] = list(_LIVE_LOAD_KPA)


def live_load_kPa(use: str) -> float:
    """Live load in kPa for one use of clause 3.1 of the Mini Design Guide (teaching values).

    use is one of USES, for example 'light_storage'; case, spaces, and hyphens
    are forgiven. Any other word, 'cannot_tell' included, raises KeyError with
    the list of uses in the message.
    """
    key = str(use).strip().lower().replace(" ", "_").replace("-", "_")
    if key not in _LIVE_LOAD_KPA:
        raise KeyError(f"Unknown use {use!r}. Clause 3.1 lists: {', '.join(USES)}.")
    return _LIVE_LOAD_KPA[key]


# ------------------------------------------------- the text of the guide

import re

GUIDE_FILE = Path(__file__).parent / "mini_design_guide.md"
CLAUSES_FILE = Path(__file__).parent / "clauses.json"

_CLAUSE_HEADING = re.compile(r"^### (\d+\.\d+) (.+)$")
_REFERENCE = re.compile(r"\b(?:[Cc]lause|Table) (\d+\.\d+)")


def guide_text() -> str:
    """The whole Mini Design Guide as Markdown text (a teaching document; not for design)."""
    return GUIDE_FILE.read_text(encoding="utf-8")


def load_clauses() -> list[dict]:
    """Cut the Mini Design Guide into its numbered clauses, in document order.

    Returns a list of {'id': '4.3', 'title': ..., 'text': ...}. A clause starts
    at a heading '### 4.3 Title' and ends before the next heading of any level.
    A table is a clause too: Table 8.2 is the clause with id '8.2'. This is the
    piece size for the retrieval lesson: one clause per piece, so a rule is
    never cut away from its condition. clauses.json holds the same list; a
    test keeps the two in step.
    """
    clauses: list[dict] = []
    current: dict | None = None
    for line in guide_text().splitlines():
        heading = _CLAUSE_HEADING.match(line)
        if heading:
            current = {"id": heading.group(1), "title": heading.group(2).strip(), "text": []}
            clauses.append(current)
        elif line.startswith("#") or line.startswith("End of document"):
            current = None
        elif current is not None:
            current["text"].append(line)
    for clause in clauses:
        clause["text"] = "\n".join(clause["text"]).strip()
    return clauses


def clause_references(clause: dict) -> list[str]:
    """Ids of the other clauses and tables that the text of one clause names, in order, no repeats."""
    found: list[str] = []
    for number in _REFERENCE.findall(clause["text"]):
        if number != clause["id"] and number not in found:
            found.append(number)
    return found


def build_corpus(pages: int, guide_pages: float | None = None) -> list[dict]:
    """Filler documents that bring the collection (guide + filler) to about `pages` pages.

    One page is counted as 500 words. Returns a list of {'id', 'title', 'text'},
    one item per clause or note of a filler document: other fictitious
    projects' criteria, specification sections, and meeting notes, written by
    code from templates with other values than the guide's. The same call
    always returns the same list, and a larger collection starts with the
    smaller one. See cekit/guide/corpus.py.
    """
    from cekit.guide.corpus import build_corpus as _build
    return _build(pages, guide_pages)
