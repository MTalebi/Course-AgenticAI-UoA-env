"""Code that Chapter 4 (Session 6) needs and that is not the point of its lessons.

1. a form in the shape of Session 3's for a beam request (values with their
   units as written) and `extract_request`, the reader of Session 3 set to
   one retry: one call, validation, the error sent back once;
2. the code steps of the pipeline: `compute_line_loads`, `note_values`
   (every value a note may show, formatted once), and the three report
   designs: a template (A), slots (B), and a number check for free text (C);
3. small tools for measuring: `labeled` (says where the replies of a cell came
   from), `with_usage` (calls, tokens, and cost of one case), `score_case`,
   and `stage_counts`;
4. the tests of Lab 6 (`test_step1` to `test_step3`).

The unit conversion, the pattern-matching baseline, and the scorer of the
reading come from the helper file of Session 3 (`../ch02/ch02a_helpers.py`).
Teaching code with a stated scope: simply supported floor beams under uniform
load (example E1). Not for design.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "ch02"))
from ch02a_helpers import (DEFAULT_DEFLECTION_RATIO, DEFAULT_FY_MPA, read_with_patterns,  # noqa: E402
                           score_reading, si_values, true_outcome, truth_record, what_is_missing)

import cekit.llm as llm  # noqa: E402
from cekit import replay  # noqa: E402
from cekit.errors import NoSectionError  # noqa: E402
from cekit.llm import ask, types  # noqa: E402
from cekit.steel import DEAD_FACTOR, LIVE_FACTOR, LineLoads, line_loads, select_beam  # noqa: E402


# ---- which client, and where the replies of a cell came from -------------------------
def use_client(client) -> None:
    """Make `cekit.llm.ask` use this client. Needed only when the notebook is not in the
    folder of its saved replies (the solution notebooks): `ask` looks in ./recorded."""
    replay._clients[str(Path("recorded").resolve())] = client


@contextmanager
def labeled():
    """Print, after the block, how many model calls it made and where the replies came from."""
    store = replay.connect().store
    before = Counter(store.served)
    yield
    made = Counter(store.served) - before
    words = {"stand-in": "stand-in: {n} model {c}, illustration, not a model reply",
             "replay": "recorded: {n} model {c} answered from saved replies", "live": "live: {n} model {c}"}
    for source, n in made.items():
        print("[" + words[source].format(n=n, c="call" if n == 1 else "calls") + "]")
    if not made:
        print("[no model call]")


# ---- the form of Session 3 ---------------------------------------------------------------
class Length(BaseModel):
    value: float = Field(gt=0, description="The number as written.")
    unit: Literal["m", "mm", "ft", "in"]


class Load(BaseModel):
    value: float = Field(gt=0, description="The number as written.")
    unit: Literal["kPa", "psf", "kN/m", "kip/ft"]


class DeadLoad(Load):
    description: str = Field(description="What this part of the dead load is, in the words of the request.")


class BeamRequest(BaseModel):
    """The form the model fills: only what the request states, with units as written."""
    span: Optional[Length] = Field(description="Span as written. Null if not stated.")
    spacing: Optional[Length] = Field(description="Beam spacing as written. Null if not stated.")
    dead_loads: list[DeadLoad] = Field(description="Each dead load as written. Do not add them.")
    beam_self_weight: Optional[Load] = Field(description="Weight of the beam itself. Null if not stated.")
    live_load: Optional[Load] = Field(description="Live load as written. Null if not stated.")
    factored_load: Optional[Load] = Field(description="A factored line load, only if the request states one.")
    support: Literal["simply_supported", "cantilever", "fixed_fixed"]
    deflection_ratio: Optional[int] = Field(description="N in the limit span/N. Null if not stated.")
    Fy_MPa: Optional[int] = Field(description="Steel yield strength in MPa. Null if not stated.")
    missing: list[str] = Field(description="Needed values the request does not state.")
    assumptions: list[str] = Field(description="Conventions applied, one sentence each.")

    @model_validator(mode="after")
    def ranges(self):
        si = si_values(self)
        if si["span_m"] is not None and not 1.0 <= si["span_m"] <= 20.0:
            raise ValueError(f"span of {si['span_m']:.2f} m is outside 1 to 20 m; check the value and its unit")
        if si["spacing_m"] is not None and not 0.3 <= si["spacing_m"] <= 6.0:
            raise ValueError(f"spacing of {si['spacing_m']:.2f} m is outside 0.3 to 6 m; check the value and its unit")
        if self.deflection_ratio is not None and not 100 <= self.deflection_ratio <= 1000:
            raise ValueError(f"deflection ratio {self.deflection_ratio} is outside 100 to 1000")
        return self


READ_SYSTEM = (
    "Fill the form from the request for a steel floor beam. Copy each value and its unit as written. "
    "Do not convert, add, multiply, or factor anything. Leave a field null when the request does not state it, "
    "and name it in `missing` when no beam can be selected without it (span, spacing, dead_load, live_load). "
    "Two conventions: when no steel grade is given, set Fy_MPa to 350 and say so in `assumptions`; "
    "when the request says the usual deflection limit, set deflection_ratio to 360 and say so in `assumptions`. "
    "Numbers that are not inputs (job numbers, dates, phone extensions) go nowhere.")


def _user(text: str):
    return types.Content(role="user", parts=[types.Part(text=text)])


def extract_once(text: str) -> BeamRequest:
    """The model alone: one call, the schema, no retry. Raises ValidationError on a record that fails."""
    return BeamRequest.model_validate_json(ask(text, system=READ_SYSTEM, schema=BeamRequest).text)


def extract_request(text: str, tries: int = 2) -> BeamRequest:
    """The reader of Session 3 (Algorithm A3), set to one retry:
    a call, validation in code, the error sent back once."""
    contents = [_user(text)]
    for _ in range(tries):
        reply = ask(contents, system=READ_SYSTEM, schema=BeamRequest)   # the model call
        try:
            return BeamRequest.model_validate_json(reply.text)          # code checks the record
        except ValidationError as err:                                  # the error goes back
            contents.append(reply.response.candidates[0].content)
            contents.append(_user(f"The record failed these checks:\n{err}\n"
                                  "Return a corrected record."))
    raise ValueError(f"no valid record after {tries} tries")


# ---- code steps of the pipeline ------------------------------------------------------------
def what_to_ask(si: dict) -> list[str]:
    """The questions to send back before anything is computed: the missing values of Session 3,
    and a support the teaching function does not cover (as in Session 3's `design_from_record`)."""
    ask_back = what_is_missing(si)
    if si["support"] != "simply_supported":
        ask_back.append("support: the teaching function covers simply supported beams only")
    return ask_back


def compute_line_loads(si: dict) -> LineLoads:
    """SI values -> line loads in kN/m. Three ways a request can state its loads:
    area loads and a spacing; unfactored line loads; a factored and a live line load (used as stated,
    and the dead line load is then not known)."""
    if si["dead_load_kPa"] is not None:
        return line_loads(si["dead_load_kPa"], si["live_load_kPa"], si["spacing_m"],
                          si["beam_self_weight_kN_per_m"] or 0.0)
    if si["dead_line_load_kN_per_m"] is not None:
        return line_loads(si["dead_line_load_kN_per_m"], si["live_line_load_kN_per_m"], 1.0)
    return LineLoads(None, si["live_line_load_kN_per_m"], si["factored_line_load_kN_per_m"])


def _trim(x: float, decimals: int = 2) -> str:
    return f"{x:.{decimals}f}".rstrip("0").rstrip(".")


def note_values(si: dict, loads: LineLoads, beam) -> dict[str, str]:
    """Every value a note may show, formatted once, by code. The slot names of design B."""
    v = {
        "section": beam.section, "mass_kg_m": f"{beam.mass_kg_m:.1f}", "section_class": str(beam.section_class),
        "span_m": _trim(si["span_m"]), "Fy_MPa": str(si["Fy_MPa"] or DEFAULT_FY_MPA),
        "w_live_kN_m": f"{loads.w_live_kN_m:.1f}", "w_factored_kN_m": f"{loads.w_factored_kN_m:.1f}",
        "Mf_kNm": f"{beam.Mf_kNm:.1f}", "Mr_kNm": f"{beam.Mr_kNm:.1f}",
        "Vf_kN": f"{beam.Vf_kN:.1f}", "Vr_kN": f"{beam.Vr_kN:.1f}",
        "deflection_mm": f"{beam.deflection_mm:.1f}", "deflection_limit_mm": f"{beam.deflection_limit_mm:.1f}",
        "deflection_ratio": str(int(beam.deflection_ratio)),
        "ratio_moment": f"{beam.ratio_moment:.2f}", "ratio_shear": f"{beam.ratio_shear:.2f}",
        "ratio_deflection": f"{beam.ratio_deflection:.2f}",
        "governing": beam.governing,
        "verdict": "passes the teaching checks" if beam.passes else "does not pass the teaching checks",
    }
    if loads.w_dead_kN_m is not None:
        v["w_dead_kN_m"] = f"{loads.w_dead_kN_m:.1f}"
        v["dead_factor"], v["live_factor"] = _trim(DEAD_FACTOR), _trim(LIVE_FACTOR)
    return v


SLOT_MEANING = {
    "section": "the W shape selected", "mass_kg_m": "its mass, kg/m", "section_class": "its section class",
    "span_m": "span, m", "Fy_MPa": "yield strength, MPa", "w_dead_kN_m": "dead line load, kN/m",
    "w_live_kN_m": "live line load, kN/m", "w_factored_kN_m": "factored line load, kN/m",
    "dead_factor": "load factor on dead load", "live_factor": "load factor on live load",
    "Mf_kNm": "factored moment, kN m", "Mr_kNm": "moment resistance, kN m",
    "Vf_kN": "factored shear, kN", "Vr_kN": "shear resistance, kN",
    "deflection_mm": "live-load deflection, mm", "deflection_limit_mm": "deflection limit, mm",
    "deflection_ratio": "N in the limit span/N", "ratio_moment": "moment demand over resistance",
    "ratio_shear": "shear demand over resistance", "ratio_deflection": "deflection over its limit",
    "governing": "the check with the largest ratio, one word", "verdict": "the computed outcome, in words",
}


def results_table(v: dict[str, str]) -> str:
    """The results table of a note, built by code."""
    return "\n".join([
        "| Check | Demand | Resistance or limit | Ratio |", "|---|---|---|---|",
        f"| Moment | {v['Mf_kNm']} kN m | {v['Mr_kNm']} kN m | {v['ratio_moment']} |",
        f"| Shear | {v['Vf_kN']} kN | {v['Vr_kN']} kN | {v['ratio_shear']} |",
        f"| Live-load deflection | {v['deflection_mm']} mm | {v['deflection_limit_mm']} mm | {v['ratio_deflection']} |"])


# ---- design A: a template, no model -----------------------------------------------------------
def template_note(v: dict[str, str], assumptions: list[str] = ()) -> str:
    """Design A. An f-string: the same words every time, every number from `v`."""
    return "\n\n".join([
        f"**Calculation note: floor beam {v['section']}**",
        f"**Given.** Simply supported beam, span {v['span_m']} m, factored load {v['w_factored_kN_m']} kN/m, "
        f"live load {v['w_live_kN_m']} kN/m, Fy = {v['Fy_MPa']} MPa, deflection limit span/{v['deflection_ratio']}.",
        "**Assumptions.** " + ("; ".join(assumptions) if assumptions else "None."),
        "**Method.** The lightest W shape of the course table that passes the moment, shear, and "
        "live-load deflection checks of the teaching function.",
        results_table(v),
        f"**Adequacy.** {v['section']} {v['verdict']}; the {v['governing']} check governs.",
        "**Limits.** Teaching function: simply supported, uniform load, laterally supported. Not a design check."])


# ---- design B: the model writes around slots ------------------------------------------------------
class CalcNote(BaseModel):
    """The parts of a note the model words. Values appear only as slot names in braces."""
    given: str = Field(description="One or two sentences: what was given. Slot names in braces for every value.")
    method: str = Field(description="One sentence: how the section was selected. No values.")
    adequacy: str = Field(description="One sentence that contains {section}, {verdict}, and {governing}.")
    limits: str = Field(description="One sentence: the scope of the teaching function.")


def slot_request(v: dict[str, str], reader: str = "a checking engineer") -> str:
    """The request of design B: the slot names and their meaning. No value is sent."""
    slots = "\n".join(f"- {{{name}}}: {SLOT_MEANING[name]}" for name in v)
    return (f"Write the four parts of a calculation note for {reader}, for a steel floor beam selected by code. "
            "Wherever a value belongs, write its slot name in braces, for example {Mr_kNm}. "
            "Write no digit yourself, anywhere. The adequacy sentence must contain {verdict}.\n"
            f"The slots you may use:\n{slots}")


SLOT = re.compile(r"\{(\w+)\}")


def check_slots(note: CalcNote, v: dict[str, str]) -> list[str]:
    """Design B's check. Every slot name must exist in the values; no digit outside a slot;
    the adequacy sentence must carry the computed verdict."""
    problems = []
    for part, text in note.model_dump().items():
        problems += [f"{part}: unknown slot {{{name}}}" for name in SLOT.findall(text) if name not in v]
        outside = SLOT.sub(" ", text)
        if re.search(r"\d", outside):
            problems.append(f"{part}: a digit outside a slot: {re.search(r'[^ ]*[0-9][^ ]*', outside).group(0)!r}")
    if "{verdict}" not in note.adequacy:
        problems.append("adequacy: the sentence does not contain {verdict}")
    return problems


def fill_note(note: CalcNote, v: dict[str, str], assumptions: list[str] = ()) -> str:
    """Code fills the slots and adds the parts that code writes: title, assumptions, the table."""
    part = {k: SLOT.sub(lambda m: v[m.group(1)], text) for k, text in note.model_dump().items()}
    return "\n\n".join([
        f"**Calculation note: floor beam {v['section']}**", f"**Given.** {part['given']}",
        "**Assumptions.** " + ("; ".join(assumptions) if assumptions else "None."),
        f"**Method.** {part['method']}", results_table(v),
        f"**Adequacy.** {part['adequacy']}", f"**Limits.** {part['limits']}"])


class NoteError(ValueError):
    """A note failed its check and was not released."""


def write_note_slots(v: dict[str, str], assumptions: list[str] = (), reader: str = "a checking engineer") -> str:
    """Design B, complete: one model call for the wording, the slot check, the fill."""
    reply = ask(slot_request(v, reader), schema=CalcNote)                       # the model call
    note = CalcNote.model_validate_json(reply.text)
    problems = check_slots(note, v)
    if problems:
        raise NoteError("the draft failed the slot check: " + "; ".join(problems))
    return fill_note(note, v, assumptions)


# ---- design C: free text, and a number check in code -------------------------------------------------
# A number not inside a word or a slot; a unit may follow with no space ("20.5mm" gives 20.5).
NUMBER = re.compile(r"(?<![\w.{])\d+(?:[.,]\d+)?(?![\d}]|[.,]\d)")
SHAPE = re.compile(r"\bW\d+x\d+\b", re.I)
RATIO_AS_WRITTEN = re.compile(r"\b(?:L|span|portée)\s*/\s*(\d+)")


def numbers_in(text: str) -> list[str]:
    """The numbers written in a text, as written. Section names are taken out first."""
    return NUMBER.findall(SHAPE.sub(" ", text))


def check_numbers(text: str, v: dict[str, str], allowed: tuple = ()) -> list[str]:
    """Design C's check. Return every number (and every section name) of the text that equals no
    computed value at its display rounding and is not on the allowed list. An empty list: all matched."""
    def as_float(s: str) -> float | None:
        try:
            return float(s.replace(",", "."))
        except ValueError:
            return None
    known = {as_float(s) for s in v.values()} | {float(a) for a in allowed}
    wrong = [name for name in SHAPE.findall(text) if name.lower() != v["section"].lower()]
    wrong += [n for n in RATIO_AS_WRITTEN.findall(text) if as_float(n) not in known]
    rest = RATIO_AS_WRITTEN.sub(" ", SHAPE.sub(" ", text))
    wrong += [n for n in NUMBER.findall(rest) if as_float(n) not in known]
    return wrong


def facts_for_writer(v: dict[str, str]) -> str:
    """The computed values as lines of text, for the request of design C."""
    return "\n".join(f"{SLOT_MEANING[k]}: {val}" for k, val in v.items())


def write_free(v: dict[str, str], reader: str, feedback: tuple[str, str] | None = None) -> str:
    """Design C's writer: the model writes freely from the values. `feedback` is (previous note, message)."""
    request = (f"Write a short calculation note for {reader}. Use only these results and change no number; "
               f"write every number exactly as given:\n{facts_for_writer(v)}")
    contents = [_user(request)]
    if feedback:
        contents += [types.Content(role="model", parts=[types.Part(text=feedback[0])]), _user(feedback[1])]
    return ask(contents).text                                                    # the model call


def checked_note(write: Callable[[tuple | None], str], v: dict[str, str], allowed: tuple = ()) -> str:
    """Generate, check, revise, with at most one revision: an unmatched number sends the note back once."""
    note = write(None)
    for round_ in (1, 2):
        wrong = check_numbers(note, v, allowed)
        if not wrong:
            return note
        if round_ == 2:
            raise NoteError(f"note withheld: after one revision these numbers still match no computed value: {wrong}")
        note = write((note, f"These numbers match no computed value: {', '.join(wrong)}. "
                            "Write the note again with every number exactly as given."))


# ---- the chain, with the reader and the writer as arguments ---------------------------------------------
def pipeline(text: str, read: Callable = extract_request, write: Callable = write_note_slots) -> dict:
    """Algorithm A6 without the scores: read (model or rule), compute, select, word, check.
    Returns every intermediate object, or {"ask": [...]} when a needed value is missing.
    A note that fails its own check is withheld (note None, the reason in note_problems), and the
    objects before it are kept, so that the stages before the note are still scored."""
    req = read(text)
    si = si_values(req)
    out: dict[str, Any] = {"request": req, "si": si, "ask": what_to_ask(si)}
    if out["ask"]:
        return out
    out["loads"] = loads = compute_line_loads(si)
    try:
        out["beam"] = beam = select_beam(si["span_m"], loads.w_factored_kN_m, loads.w_live_kN_m,
                                         Fy_MPa=si["Fy_MPa"] or DEFAULT_FY_MPA,
                                         deflection_ratio=si["deflection_ratio"] or DEFAULT_DEFLECTION_RATIO)
    except NoSectionError:
        return out | {"beam": None, "section": "no_section_passes"}
    out["values"] = v = note_values(si, loads, beam)
    assumptions = req.assumptions if hasattr(req, "assumptions") else req.get("assumptions", [])
    try:
        out["note"] = write(v, assumptions)
    except (NoteError, ValidationError) as err:          # the note step failed; the stages before it stand
        out["note"], out["note_problems"] = None, [f"note withheld: {err}"]
        return out
    out["note_problems"] = check_numbers(out["note"], v)
    return out


def rule_pipeline(text: str) -> dict:
    """The static baseline of the whole pipeline: pattern matching reads, a template writes. No model call."""
    return pipeline(text, read=read_with_patterns, write=template_note)


def outcome_of(out: dict | None) -> str:
    """What a pipeline run did, as one comparable string (the same form as the truth of T1)."""
    if not out:
        return "nothing returned"
    if out.get("ask"):
        return "ask: " + ", ".join(out["ask"])
    beam = out.get("beam")
    return beam.section if beam is not None else out.get("section", "no_section_passes")


# ---- measuring -----------------------------------------------------------------------------------
@dataclass
class Run:
    """One run of a function, with the usage of the model calls it made."""
    value: Any
    calls: int
    tokens_in: int
    tokens_out: int            # answer tokens plus thinking tokens
    cost_usd: float            # an upper bound: every input token at the full rate


def with_usage(fn: Callable) -> Callable:
    """Wrap a function so that its result carries the calls, tokens, and cost it used.

    While fn runs, every reply that this notebook's client returns is metered in memory, with the
    arithmetic of `cekit.llm.ask` (the same numbers that `ask` writes to calls.csv).
    `cekit.evals.run_cases` reads tokens_in, tokens_out, and cost_usd from the result.
    """
    def wrapped(argument):
        models, used = replay.connect().models, []
        original = models.generate_content

        def metered(**request):
            response = original(**request)
            used.append(response.usage_metadata)
            return response
        models.generate_content = metered
        try:
            value = fn(argument)
        finally:
            del models.generate_content                    # back to the client's own method
        t_in = sum((u.prompt_token_count or 0) for u in used if u)
        t_out = sum((u.candidates_token_count or 0) + (u.thoughts_token_count or 0) for u in used if u)
        return Run(value, len(used), t_in, t_out, (t_in * llm.PRICE_IN_USD + t_out * llm.PRICE_OUT_USD) / 1e6)
    return wrapped


def score_case(out: dict | None, case: dict) -> dict[str, bool | None]:
    """One case, stage by stage. None means the stage did not apply (no note when the program asks)."""
    if not out:
        return {"inputs": False, "design": False, "note": None, "end_to_end": False}
    fields = score_reading(out["request"], case)
    design = outcome_of(out) == true_outcome(case)
    note = None if "note" not in out else not out["note_problems"]
    return {"inputs": all(fields.values()), "design": design, "note": note,
            "end_to_end": design and note is not False}


def stage_counts(results: list, cases: list[dict]) -> dict:
    """Counts per stage over the first trial of each case, with the denominators."""
    by_id = {c["id"]: c for c in cases}
    scores = [score_case(getattr(r.output, "value", r.output), by_id[r.case_id]) for r in results if r.repeat == 0]
    notes = [s["note"] for s in scores if s["note"] is not None]
    return {"cases": len(scores), "inputs": sum(s["inputs"] for s in scores),
            "design": sum(s["design"] for s in scores), "notes_written": len(notes), "notes_pass": sum(notes),
            "end_to_end": sum(s["end_to_end"] for s in scores)}


def mark_passed(results: list, cases: list[dict], key: str = "end_to_end") -> list:
    """Set the `passed` flag of every run from `score_case`, for `summary_table`."""
    by_id = {c["id"]: c for c in cases}
    for r in results:
        r.passed = bool(score_case(getattr(r.output, "value", r.output), by_id[r.case_id])[key])
    return results


def mixed_cases(results: list) -> list[str]:
    """The cases that passed in some trials and failed in others."""
    seen: dict[str, set] = {}
    for r in results:
        seen.setdefault(r.case_id, set()).add(bool(r.passed))
    return [case_id for case_id, flags in seen.items() if len(flags) == 2]


def interval_text(passed: int, total: int) -> str:
    from cekit.evals import pass_rate_interval
    low, high = pass_rate_interval(passed, total)
    return f"{passed} of {total} (95 percent interval {low:.0%} to {high:.0%})"


# ---- routing: the second handler ---------------------------------------------------------------------
class ConcreteRequest(BaseModel):
    """The form for a rectangular concrete beam in flexure (example E2): only what the text states."""
    b_mm: float = Field(gt=0, description="Width in mm.")
    d_mm: Optional[float] = Field(description="Effective depth in mm. Null if not stated.")
    h_mm: Optional[float] = Field(description="Overall depth in mm. Null if not stated.")
    cover_mm: Optional[float] = Field(description="Clear cover in mm. Null if not stated.")
    stirrup: Optional[str] = Field(description="Stirrup size, for example 10M. Null if not stated.")
    bar_count: int = Field(gt=0, description="Number of tension bars.")
    bar_size: Literal["10M", "15M", "20M", "25M", "30M", "35M"]
    fc_MPa: Optional[float] = Field(description="Concrete strength in MPa. Null if not stated.")
    fy_MPa: Optional[float] = Field(description="Steel yield strength in MPa. Null if not stated.")


def concrete_from_text(text: str) -> dict:
    """The concrete handler of the router: one call fills the form, code computes d, As, and Mr."""
    from cekit.concrete import BAR_AREA_MM2, effective_depth, flexural_resistance
    req = ConcreteRequest.model_validate_json(
        ask(text, system="Fill the form from the problem statement. Copy values as written; compute nothing.",
            schema=ConcreteRequest).text)
    if req.fc_MPa is None:
        return {"request": req, "ask": ["fc_MPa"]}
    d = req.d_mm if req.d_mm is not None else effective_depth(req.h_mm, req.cover_mm, req.stirrup, req.bar_size)
    As = req.bar_count * BAR_AREA_MM2[req.bar_size]
    res = flexural_resistance(req.b_mm, d, As, req.fc_MPa, req.fy_MPa or 400)
    return {"request": req, "ask": [], "d_mm": d, "As_mm2": As, "Mr_kNm": res.Mr_kNm,
            "assumptions": [] if req.fy_MPa else ["fy_MPa = 400 (no steel grade is given)"]}


# ---- the tests of Lab 6 ----------------------------------------------------------------------------
def _b01() -> dict:
    from cekit.evals import load_cases
    return load_cases("beam_requests_30", "development")[0]


def _line(ok: bool, text: str) -> bool:
    print(("PASS  " if ok else "FAIL  ") + text)
    return ok


def test_step1(design_from_text: Callable) -> bool:
    """Step 1: T1 case 1 gives 30.0 kN/m and W410x46; a request with no spacing gives a question."""
    from cekit.evals import load_cases
    out = design_from_text(_b01()["text"])
    if out is None:
        print("not done yet: design_from_text returns None")
        return False
    ok = _line(abs(out["loads"].w_factored_kN_m - 30.0) < 1e-9, "factored line load of case B01 is 30.0 kN/m")
    ok &= _line(out["beam"].section == "W410x46", "section of case B01 is W410x46")
    b11 = load_cases("beam_requests_30")[0]
    ok &= _line(design_from_text(b11["text"]).get("ask") == ["spacing"], "case B11 (no spacing) returns ask = ['spacing']")
    return ok


_GOOD = dict(given="Span {span_m} m, factored load {w_factored_kN_m} kN/m.", method="Lightest passing W shape.",
             adequacy="{section} {verdict}; {governing} governs.", limits="Teaching function only.")


def test_step2(slot_problems: Callable, write_note: Callable | None = None) -> bool:
    """Step 2: the slot check accepts a good draft and names an unknown slot and a typed digit."""
    v = _e1_values()
    try:
        got = slot_problems(CalcNote(**_GOOD), v)
    except NotImplementedError:
        got = None
    if got is None:
        print("not done yet: slot_problems returns None")
        return False
    ok = _line(got == [], "a draft with known slots and no digit has no problems")
    ok &= _line(any("Mx_kNm" in p for p in slot_problems(CalcNote(**_GOOD | {"given": "Moment {Mx_kNm}."}), v)),
                "an unknown slot {Mx_kNm} is named")
    ok &= _line(bool(slot_problems(CalcNote(**_GOOD | {"given": "Span 8 m, load {w_factored_kN_m} kN/m."}), v)),
                "a digit typed outside a slot is reported")
    if write_note is not None:
        note = write_note(v)
        if note is None:
            print("not done yet: write_note returns None")
            return False
        ok &= _line("{" not in note and "278.7" in note, "the printed note has every slot filled")
    return ok


def test_step3(number_problems: Callable) -> bool:
    """Step 3: the number check accepts the template note and names an edited number."""
    v = _e1_values()
    note = template_note(v)
    got = number_problems(note, v)
    if got is None:
        print("not done yet: number_problems returns None")
        return False
    ok = _line(got == [], "the template note of case B01 has no unmatched number")
    edited = note.replace("278.7", "287.7")
    ok &= _line(number_problems(edited, v) == ["287.7"], "an edited note is rejected and the message names 287.7")
    ok &= _line(number_problems(note.replace("W410x46", "W410x54", 1), v) != [], "a changed section name is reported")
    return ok


def _e1_values() -> dict[str, str]:
    """The note values of case B01 (example E1), from the truth of the test set: no model call."""
    si = si_values(truth_record(_b01()))
    loads = compute_line_loads(si)
    return note_values(si, loads, select_beam(si["span_m"], loads.w_factored_kN_m, loads.w_live_kN_m))
