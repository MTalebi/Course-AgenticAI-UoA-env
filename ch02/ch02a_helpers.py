"""Code that Chapter 2a (Session 3) needs and that is not the point of its lessons.

Six things, all ordinary Python; nothing here calls a language model:

1. the unit tables and `si_values`: a filled form (values with their units as
   written) becomes SI values. The conversion is done here, in code;
2. `design_from_record`: SI values in, line loads and the lightest passing W
   shape out, through `cekit.steel.line_loads` and `select_beam`;
3. `read_with_patterns`: the pattern-matching baseline of the session. It was
   written while reading the ten development emails of T1 and nothing else,
   and it returns a record of the same shape as the designed form;
4. the scorer: `scored_fields`, `score_reading`, `outcome`, and `truth_record`
   (the truth of a case written as a filled form, to test the scorer), and
   `b01_form` (a correct form of email B01 typed by hand, to test the checks);
5. the scorer of the weak form of rule 2 (`score_weak_table`);
6. `scripted_client`: a test double that serves replies written by hand, to
   test the retry loop. Its replies are marked as stand-ins and are never counted.

Teaching code with a stated scope: simply supported floor beams under uniform
load, as in example E1. Not for design.
"""
from __future__ import annotations

import json
import re
from typing import Any

from cekit.errors import NoSectionError
from cekit.evals import score_fields
from cekit.steel import line_loads, select_beam

# ---- units: exact definitions, used once, here ----------------------------------
LBF_N = 4.4482216152605                       # 1 lbf in newtons (exact by definition)
LENGTH_M = {"m": 1.0, "mm": 0.001, "ft": 0.3048, "in": 0.0254}
AREA_LOAD_KPA = {"kPa": 1.0, "psf": LBF_N / 0.3048**2 / 1000}
LINE_LOAD_KN_M = {"kN/m": 1.0, "kip/ft": LBF_N / 0.3048}

DEFAULT_FY_MPA = 350                          # the convention of this session when no grade is given
DEFAULT_DEFLECTION_RATIO = 360                # the convention for "the usual limit"

SI_FIELDS = ("span_m", "spacing_m", "dead_load_kPa", "beam_self_weight_kN_per_m", "live_load_kPa",
             "dead_line_load_kN_per_m", "live_line_load_kN_per_m", "factored_line_load_kN_per_m",
             "support", "deflection_ratio", "Fy_MPa")


def to_m(value: float, unit: str) -> float:
    """A length as written -> meters."""
    return value * LENGTH_M[unit]


def _plain(record: Any) -> dict:
    """A Pydantic object or a dictionary -> a plain dictionary."""
    return record.model_dump() if hasattr(record, "model_dump") else dict(record)


def _convert(pair: dict | None, table: dict) -> float | None:
    if pair is None or pair["unit"] not in table:
        return None
    return pair["value"] * table[pair["unit"]]


def si_values(record: Any) -> dict:
    """A filled form (values and units as written) -> the SI values the design needs.

    Dead loads given in parts are added here. An area load and a line load are
    kept apart: which one a request states decides how `design_from_record`
    computes the line loads. Nothing is guessed: a value the form does not
    hold stays None.
    """
    r = _plain(record)
    dead = r.get("dead_loads") or []
    area = [d["value"] * AREA_LOAD_KPA[d["unit"]] for d in dead if d["unit"] in AREA_LOAD_KPA]
    line = [d["value"] * LINE_LOAD_KN_M[d["unit"]] for d in dead if d["unit"] in LINE_LOAD_KN_M]
    return {
        "span_m": _convert(r.get("span"), LENGTH_M),
        "spacing_m": _convert(r.get("spacing"), LENGTH_M),
        "dead_load_kPa": sum(area) if area else None,
        "beam_self_weight_kN_per_m": _convert(r.get("beam_self_weight"), LINE_LOAD_KN_M),
        "live_load_kPa": _convert(r.get("live_load"), AREA_LOAD_KPA),
        "dead_line_load_kN_per_m": sum(line) if line else None,
        "live_line_load_kN_per_m": _convert(r.get("live_load"), LINE_LOAD_KN_M),
        "factored_line_load_kN_per_m": _convert(r.get("factored_load"), LINE_LOAD_KN_M),
        "support": r.get("support"),
        "deflection_ratio": r.get("deflection_ratio"),
        "Fy_MPa": r.get("Fy_MPa"),
    }


def what_is_missing(si: dict) -> list[str]:
    """The values without which no beam can be selected, by the names of the test set."""
    area = si["dead_load_kPa"] is not None or si["live_load_kPa"] is not None
    missing = []
    if si["span_m"] is None:
        missing.append("span")
    if area and si["spacing_m"] is None:
        missing.append("spacing")
    if (si["dead_load_kPa"] is None and si["dead_line_load_kN_per_m"] is None
            and si["factored_line_load_kN_per_m"] is None):
        missing.append("dead_load")
    if si["live_load_kPa"] is None and si["live_line_load_kN_per_m"] is None:
        missing.append("live_load")
    return missing


def design_from_record(record: Any) -> dict:
    """A filled form -> {"ask": [...]} or the line loads and the lightest passing W shape.

    Three ways a request can state its loads, and what code does with each:
    area loads and a spacing -> `line_loads`; unfactored line loads -> `line_loads`
    on a strip 1 m wide (only the factors are left to apply); a factored and a
    live line load -> used as stated.
    """
    si = si_values(record)
    missing = what_is_missing(si)
    if missing:
        return {"ask": missing, "si": si}
    if si["support"] != "simply_supported":
        return {"ask": ["support: the teaching function covers simply supported beams only"], "si": si}
    if si["dead_load_kPa"] is not None:
        ll = line_loads(si["dead_load_kPa"], si["live_load_kPa"], si["spacing_m"],
                        si["beam_self_weight_kN_per_m"] or 0.0)
        w_live, w_factored = ll.w_live_kN_m, ll.w_factored_kN_m
    elif si["dead_line_load_kN_per_m"] is not None:
        ll = line_loads(si["dead_line_load_kN_per_m"], si["live_line_load_kN_per_m"], 1.0)
        w_live, w_factored = ll.w_live_kN_m, ll.w_factored_kN_m
    else:
        w_live, w_factored = si["live_line_load_kN_per_m"], si["factored_line_load_kN_per_m"]
    try:
        beam = select_beam(si["span_m"], w_factored, w_live, Fy_MPa=si["Fy_MPa"] or DEFAULT_FY_MPA,
                           deflection_ratio=si["deflection_ratio"] or DEFAULT_DEFLECTION_RATIO)
        section = beam.section
    except NoSectionError:
        beam, section = None, "no_section_passes"
    return {"ask": [], "si": si, "w_live_kN_m": w_live, "w_factored_kN_m": w_factored,
            "section": section, "beam": beam}


# ---- the pattern-matching baseline -------------------------------------------------
# Written on the development part of T1 (emails B01 to B10) and on nothing else.
# The word lists below are the wordings of those ten emails, plus a few spelled-out
# variants ("self-weight", "bms at", "usual deflection limit") and the two other
# support types, which none of the ten uses.
_NUMBER_UNIT = re.compile(r"(?<![\w./])(\d+(?:\.\d+)?)\s*(kPa|psf|kN/m|kip/ft|mm|m|ft|in)\b(?!/)")
_SPACING_AFTER = re.compile(r"^\s*(spacing|apart|on center|c/c|centers)", re.I)
_SPACING_BEFORE = re.compile(r"(@|\bbeams at|\bbms at)\s*$", re.I)
_SELF_WEIGHT = re.compile(r"(beam itself|s\.w\.|self[- ]weight)[^;.]{0,8}$", re.I)
_KEYWORDS = re.compile(r"\b(factored|dead|DL|live|LL)\b", re.I)
_RATIO = re.compile(r"\b(?:L|span)\s*/\s*(\d{3})\b")
_USUAL_LIMIT = re.compile(r"\busual\s+(?:defl\.?|deflection)\s+limit", re.I)
_FY = re.compile(r"(?:\bFy\s*=?\s*(\d{3})\b|\b(\d{3})\s*MPa\b|\bGrade\s+(\d{3})\b|\b(\d{3})W\b)")


def _kind(word: str) -> str:
    word = word.lower()
    return "factored" if word == "factored" else "dead" if word in ("dead", "dl") else "live"


def _load_kind(before: str, after: str) -> str | None:
    """Which load a number is: the word right after it, or the nearest word before it in its sentence."""
    m = re.match(r"\s*(factored|dead|live)\b", after, re.I)
    if m:
        return _kind(m.group(1))
    if _SELF_WEIGHT.search(before):
        return "self_weight"
    sentence = re.split(r"(?<=[a-z0-9)])\.\s", before)[-1]
    found = _KEYWORDS.findall(sentence)
    return _kind(found[-1]) if found else None


def read_with_patterns(text: str) -> dict:
    """The static-rule reader: regular expressions anchored on the words around each number.

    Returns a record of the same shape as the designed form of Section 3.3, so
    that the same validation, the same conversion, and the same design function
    run after it. A value it does not find stays None.
    """
    rec: dict[str, Any] = {"span": None, "spacing": None, "dead_loads": [], "beam_self_weight": None,
                           "live_load": None, "factored_load": None, "support": "simply_supported",
                           "deflection_ratio": None, "Fy_MPa": None, "missing": [], "assumptions": []}
    for m in _NUMBER_UNIT.finditer(text):
        value, unit = float(m.group(1)), m.group(2)
        before, after = text[:m.start()], text[m.end():]
        pair = {"value": value, "unit": unit}
        if unit in LENGTH_M:
            if _SPACING_AFTER.search(after) or _SPACING_BEFORE.search(before):
                rec["spacing"] = rec["spacing"] or pair
            elif re.search(r"span\w*\W+(of\s+)?$", before, re.I) or re.match(r"\s*span", after, re.I):
                rec["span"] = rec["span"] or pair
            continue
        kind = _load_kind(before, after)
        if kind == "self_weight" and unit in LINE_LOAD_KN_M:
            rec["beam_self_weight"] = pair
        elif kind == "dead":
            rec["dead_loads"].append({"description": "dead load", **pair})
        elif kind == "live":
            rec["live_load"] = rec["live_load"] or pair
        elif kind == "factored":
            rec["factored_load"] = rec["factored_load"] or pair
    if re.search(r"\bcantilever", text, re.I):
        rec["support"] = "cantilever"
    elif re.search(r"\bfixed[- ](fixed|at both ends)", text, re.I):
        rec["support"] = "fixed_fixed"
    ratio = _RATIO.search(text)
    if ratio:
        rec["deflection_ratio"] = int(ratio.group(1))
    elif _USUAL_LIMIT.search(text):
        rec["deflection_ratio"] = DEFAULT_DEFLECTION_RATIO
        rec["assumptions"].append("deflection_ratio = 360 (the usual limit)")
    fy = _FY.search(text)
    if fy:
        rec["Fy_MPa"] = int(next(g for g in fy.groups() if g))
    else:
        rec["Fy_MPa"] = DEFAULT_FY_MPA
        rec["assumptions"].append("Fy_MPa = 350 (no steel grade is given)")
    rec["missing"] = what_is_missing(si_values(rec))
    return rec


# ---- the scorer --------------------------------------------------------------------
def scored_fields(case: dict) -> dict:
    """The SI values a reader has to get right for one case: those the truth holds.

    A field that the request does not state (None in the truth) is not scored
    here; whether the reader noticed a missing value is scored by `outcome`.
    """
    return {k: v for k, v in case["truth"]["si"].items() if v is not None}


def score_reading(record: Any, case: dict, tolerance: float = 0.01) -> dict[str, bool]:
    """Field by field: does the reading agree with the truth of the case (numbers within 1 percent)?"""
    got = {k: v for k, v in si_values(record).items() if v is not None}
    return score_fields(scored_fields(case), got, tolerance)


def outcome(design: dict) -> str:
    """What the program did for one request, as one comparable string."""
    return "ask: " + ", ".join(design["ask"]) if design["ask"] else design["section"]


def true_outcome(case: dict) -> str:
    truth = case["truth"]
    return "ask: " + ", ".join(truth["missing"]) if truth["missing"] else truth["section"]


def truth_record(case: dict) -> dict:
    """The truth of a case written as a filled form: what a perfect reader would return.

    Used only to test the scorer and the code after the form. It is not a model
    reply and it is never counted as one.
    """
    stated, truth = case["truth"]["stated"], case["truth"]
    return {"span": stated["span"], "spacing": stated["spacing"], "dead_loads": stated["dead_loads"],
            "beam_self_weight": stated["beam_self_weight"], "live_load": stated["live_load"],
            "factored_load": stated["factored_load"], "support": stated["support"],
            "deflection_ratio": truth["si"]["deflection_ratio"], "Fy_MPa": truth["si"]["Fy_MPa"],
            "missing": truth["missing"], "assumptions": truth["assumptions"]}


def b01_form() -> dict:
    """A correct designed form of email B01, typed by hand with the words it quotes.

    Used to test the checks and the retry loop with no model. It is not a model
    reply and it is never counted as one.
    """
    return {"span": {"source": "span 8 m", "value": 8, "unit": "m"},
            "spacing": {"source": "2.5 m spacing", "value": 2.5, "unit": "m"},
            "dead_loads": [{"description": "floor dead load", "source": "Dead load is 3.6 kPa", "value": 3.6, "unit": "kPa"}],
            "beam_self_weight": {"description": "the beam itself", "source": "0.6 kN/m", "value": 0.6, "unit": "kN/m"},
            "live_load": {"description": "floor live load", "source": "Live load 4.8 kPa", "value": 4.8, "unit": "kPa"},
            "factored_load": None, "support": "simply_supported", "deflection_ratio": 360, "Fy_MPa": DEFAULT_FY_MPA,
            "missing": [], "assumptions": ["Fy_MPa = 350 (no steel grade is given)"]}


def score_table(reader, cases: list[dict]) -> dict:
    """Run a reader (text -> record) on cases; count fields and outcomes against the truth.

    A reader that gives up (ValueError: no valid record) scores an empty record.
    """
    rows = []
    for case in cases:
        try:
            record = reader(case["text"])
        except ValueError:
            record = {}
        fields = score_reading(record, case)
        got = outcome(design_from_record(record))
        rows.append({"id": case["id"], "fields_right": sum(fields.values()), "fields": len(fields),
                     "wrong_fields": [k for k, ok in fields.items() if not ok],
                     "outcome": got, "true_outcome": true_outcome(case), "outcome_right": got == true_outcome(case)})
    return _totals(rows)


def _totals(rows: list[dict]) -> dict:
    return {"rows": rows, "fields_right": sum(r["fields_right"] for r in rows),
            "fields": sum(r["fields"] for r in rows),
            "outcomes_right": sum(r["outcome_right"] for r in rows), "cases": len(rows)}


# ---- the weak form of rule 2: one field for a derived quantity -----------------------
def weak_truth(case: dict) -> dict:
    """What the weak form would have to hold for a case: the span and two line loads."""
    truth = case["truth"]
    loads = truth["line_loads"] or {}
    values = {"span_m": truth["si"]["span_m"], "factored_load_kN_per_m": loads.get("w_factored_kN_m"),
              "live_load_kN_per_m": loads.get("w_live_kN_m")}
    return {k: v for k, v in values.items() if v is not None}


def weak_outcome(record: Any) -> str:
    """The weak form has no way to say that a value is missing: it always gives a shape or none."""
    r = _plain(record)
    try:
        return select_beam(r["span_m"], r["factored_load_kN_per_m"], r["live_load_kN_per_m"],
                           deflection_ratio=r.get("deflection_ratio") or DEFAULT_DEFLECTION_RATIO).section
    except (NoSectionError, KeyError, TypeError):
        return "no_section_passes"


def score_weak_table(reader, cases: list[dict]) -> dict:
    """The same count as `score_table`, for a reader that returns the weak form."""
    rows = []
    for case in cases:
        try:
            record = _plain(reader(case["text"]))
        except ValueError:
            record = {}
        fields = score_fields(weak_truth(case), record, 0.01)
        got = weak_outcome(record)
        rows.append({"id": case["id"], "fields_right": sum(fields.values()), "fields": len(fields),
                     "wrong_fields": [k for k, ok in fields.items() if not ok],
                     "outcome": got, "true_outcome": true_outcome(case), "outcome_right": got == true_outcome(case)})
    return _totals(rows)


# ---- small things for the notebook ---------------------------------------------------
def numbers_in(text: str) -> list[str]:
    """Every number written in a text, as written."""
    return re.findall(r"\d+(?:\.\d+)?", text)


def show_si(si: dict) -> str:
    """The SI values that are not None, on one line."""
    return ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in si.items() if v is not None)


class _Scripted:
    """A stand-in for the client that serves replies written by hand, in order."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any = None):
        from google.genai import types
        k = len(self.requests)
        self.requests.append(list(contents) if isinstance(contents, list) else contents)   # as sent, not the list the caller keeps changing
        reply = self.replies[min(k, len(self.replies) - 1)]
        text = reply if isinstance(reply, str) else json.dumps(reply)
        which = f"{k + 1} of {len(self.replies)}" if k < len(self.replies) else "the last one again"
        print(f"[scripted reply, {which}: written by hand to test the loop, not a model reply]")
        return types.GenerateContentResponse.model_validate(
            {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finish_reason": "STOP"}],
             "response_id": "standin-scripted"})


def scripted_client(*replies) -> _Scripted:
    """A test double: `client.models.generate_content` returns the given replies one after another.

    Use it to test code around the call (a retry loop) with a first reply that
    is wrong on purpose. Its replies carry the stand-in mark, so no count
    accepts them as model replies.
    """
    return _Scripted(replies)
