"""Helpers of Chapter 7 (Session 10): code that the chapter and Lab 10 need and that is not the lesson.

The lesson's own code (the repair call, the self-healing loop, the plan, the picture check) is
written in the notebook cells. Here are: the test set T10 as objects, the detectors in layers,
the score, the tests of Lab 10, the sizing desk of the planning section, and the cases of the
picture check. Teaching code with a stated scope; not for design.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from google.genai import types

import cekit
from cekit.frame2d import (E8_GROUPS, FrameModel, NodeLoad, best_design, check_frame, check_model, compare_models,
                           portal_frame, render_png, solve, two_bay_two_story)
from cekit.llm import MODEL
from cekit.repair import apply_repair, detectors, diagnosis_record, repair_dict, rule_table_repair
from cekit.sections import list_sections

HERE = Path(__file__).parent
OUT = Path(tempfile.gettempdir()) / "cekit_ch07_views"   # rendered pictures of models (made at run time)


# ---- the test set T10 ------------------------------------------------------------------------
def load_t10(part: str = "all") -> list[dict]:
    """The cases of T10 with the models as FrameModel objects.

    Each case gets `model` (as it arrived), `intended` (the truth), `part` ("development" or
    "test"), `expected` (the expected repair) and `settled` (False when only the engineer can say).
    """
    data = json.loads(cekit.data_path("faulty_models_15.json").read_text(encoding="utf-8"))
    cases = []
    for name in ("development", "test"):
        for case in data[name]:
            truth = case["truth"]
            cases.append({**case, "part": name, "model": FrameModel.model_validate(case["faulty_model"]),
                          "intended": FrameModel.model_validate(truth["intended_model"]),
                          "expected": truth["expected_repair"],
                          "settled": truth["expected_outcome"] == "repair"})
    return [c for c in cases if part in ("all", c["part"])]


# ---- detectors in layers ---------------------------------------------------------------------
def structure_size_mm(model: FrameModel) -> float:
    xs, ys = [n.x_m for n in model.nodes], [n.y_m for n in model.nodes]
    return 1000 * max(max(xs) - min(xs), max(ys) - min(ys), 1.0)


def unguarded(model: FrameModel) -> dict:
    """What a linear solver with no stability test does with this model, on this machine."""
    try:
        result = solve(model, guard=False)
    except np.linalg.LinAlgError as error:
        return {"error": f"LinAlgError: {error}", "largest_mm": None, "equilibrium_error_kN": None, "result": None}
    except ValueError as error:
        return {"error": f"cannot be assembled: {error}", "largest_mm": None, "equilibrium_error_kN": None,
                "result": None}
    return {"error": None, "largest_mm": result.max_displacement_mm()[1],
            "equilibrium_error_kN": result.equilibrium_error_kN, "result": result}


def unguarded_line(model: FrameModel) -> str:
    """One line for the table of unguarded solves: no error and a number, or the error."""
    u = unguarded(model)
    if u["error"]:
        return u["error"]
    size = u["largest_mm"]
    shown = f"{size:.2f} mm" if size < 1e4 else f"{size:.1e} mm"
    return f"no error; largest displacement {shown}"


def layers(model: FrameModel) -> dict[str, bool]:
    """Four detectors, cheapest first, all code. True means: this detector fires.

    count: fewer than three restrained directions (no solve needed).
    rank: the stiffness matrix of the free directions is short of full rank.
    size: the unguarded solver's largest displacement is more than a tenth of the structure's size.
    equilibrium: the unguarded solver's loads and reactions do not add to zero (more than 0.001 kN).
    The last two read the numbers of an unguarded solve, so they can differ between machines.
    """
    fired = detectors(model)
    u = unguarded(model)
    if u["error"]:
        return {"count": fired["count"], "rank": fired["rank"], "size": True, "equilibrium": True}
    return {"count": fired["count"], "rank": fired["rank"],
            "size": bool(u["largest_mm"] > 0.1 * structure_size_mm(model)),
            "equilibrium": bool(u["equilibrium_error_kN"] > 1e-3)}


def fired_names(model: FrameModel) -> list[str]:
    """The names of the detectors of cekit.repair that fire (definition, count, rank)."""
    return [name for name, on in detectors(model).items() if on and name != "any"]


# ---- choosers that are not a model -----------------------------------------------------------
def rule_chooser(request: str, record: dict, tried: list[dict]) -> dict:
    """The static baseline as a chooser for the loop. It ignores the request and the list of tries."""
    return rule_table_repair(record)


def scripted(*repairs: dict) -> Callable:
    """A chooser that returns the given repairs in order. Typed by us; it is not a model reply."""
    queue = list(repairs)

    def choose(request: str, record: dict, tried: list[dict]) -> dict:
        return queue.pop(0) if queue else {"type": "ask_engineer", "question": "No more repairs in the script."}
    return choose


# ---- the score -------------------------------------------------------------------------------
def score(case: dict, outcome: dict) -> dict[str, bool]:
    """Score one outcome of a repair loop against the truth of its case.

    detected: a detector fired on the model as it arrived.
    stable: the loop applied a repair and every detector passes on the result.
    equal: the result is the intended model (compare_models with the truth). Only for settled cases.
    asked: the loop stopped and asked. The right answer for the cases the request does not settle.
    correct: `equal` for a settled case, `asked` for the others.
    """
    final = outcome.get("model") or case["model"]
    asked = str(outcome.get("status", "")).startswith("ask")
    repaired = outcome.get("status") == "repaired"
    stable = repaired and not detectors(final)["any"]
    equal = repaired and compare_models(case["intended"], final).equal
    return {"detected": detectors(case["model"])["any"], "stable": bool(stable), "equal": bool(equal and case["settled"]),
            "asked": asked, "correct": bool(equal) if case["settled"] else asked}


def tally_scores(cases: list[dict], outcomes: list[dict]) -> dict:
    """Counts over a list of cases: detected, stable, equal (of the settled cases), asked (of the others), correct."""
    rows = [score(c, o) for c, o in zip(cases, outcomes)]
    settled = [r for c, r in zip(cases, rows) if c["settled"]]
    unsettled = [r for c, r in zip(cases, rows) if not c["settled"]]
    return {"n": len(cases), "detected": sum(r["detected"] for r in rows), "stable": sum(r["stable"] for r in rows),
            "equal": sum(r["equal"] for r in settled), "n_settled": len(settled),
            "asked": sum(r["asked"] for r in unsettled), "n_unsettled": len(unsettled),
            "correct": sum(r["correct"] for r in rows),
            "stable_not_correct": [c["id"] for c, r in zip(cases, rows) if r["stable"] and not r["correct"]]}


def show_counts(name: str, counts: dict | None) -> None:
    if counts is None:
        print(f"{name:28s} not measured yet")
        return
    print(f"{name:28s} detected {counts['detected']:2d} of {counts['n']}   stable {counts['stable']:2d} of {counts['n']}   "
          f"equal to intended {counts['equal']:2d} of {counts['n_settled']}   "
          f"asked {counts['asked']} of {counts['n_unsettled']}   correct {counts['correct']:2d} of {counts['n']}")


def lean(outcome: dict) -> dict:
    """An outcome without the model object, so that it can be saved as JSON."""
    return {k: v for k, v in outcome.items() if k != "model"} | {
        "final_model": outcome["model"].model_dump() if outcome.get("model") is not None else None}


def fat(outcome: dict) -> dict:
    """The reverse of lean."""
    model = outcome.get("final_model")
    return {**outcome, "model": FrameModel.model_validate(model) if model else None}


# ---- tests of Lab 10 (and of the chapter's own code) -----------------------------------------
def _report(lines: list[tuple[str, str]]) -> bool:
    for name, problem in lines:
        print(f"  {'ok  ' if not problem else 'FAIL'}  {name}" + (f": {problem}" if problem else ""))
    return not any(problem for _, problem in lines)


def check_detector_table(table: dict | None) -> bool:
    """The test of Lab 10, step 1: `table` maps a case id to the names of the detectors that fired."""
    if not table:
        print("not done yet: fill `table` with one entry per case, then run this cell again")
        return False
    lines = []
    for case in load_t10():
        want = sorted(fired_names(case["model"]))
        got = table.get(case["id"])
        got = sorted(got) if got is not None else None
        lines.append((f"{case['id']} ({case['fault_type']}): {', '.join(want) or 'none'}",
                      "" if got == want else f"your table says {got}"))
    return _report(lines)


def check_repair_step(repair_context: Callable | None, self_heal: Callable | None) -> bool:
    """The tests of Lab 10, step 2. They use no model: the choosers are the rule table and scripts."""
    if repair_context is None or self_heal is None:
        print("not done yet: write repair_context and self_heal, then run this cell again")
        return False
    cases = {c["id"]: c for c in load_t10()}
    f1, lines = cases["T10-01"], []

    def test(name: str, fn: Callable[[], str | None]) -> None:
        try:
            lines.append((name, fn() or ""))
        except Exception as error:                                   # a failed test is a line, not a crash
            lines.append((name, f"{type(error).__name__}: {error}"))

    record = diagnosis_record(f1["model"])
    tried = [{"repair": {"type": "add_support", "nodes": ["N1"], "support": "pin"}, "result": "Node N1 already has a support"}]

    def context_has_request():
        text = repair_context(f1["request"], record, tried)
        missing = [w for w in (f1["request"], record["summary"], "already has a support") if w not in text]
        return f"missing from the context: {missing}" if missing else None

    def rule_table_reads_no_request():
        if f1["request"] in json.dumps(record):
            return "the diagnosis record holds the request"
        a = self_heal(f1["model"], f1["request"], rule_chooser)
        b = self_heal(f1["model"], "A different request: fixed supports everywhere.", rule_chooser)
        return None if a["changes"] == b["changes"] else "the rule table's repair changed with the request"

    def lists_changes():
        for chooser in (rule_chooser, scripted({"type": "ask_engineer", "question": "?"})):
            out = self_heal(f1["model"], f1["request"], chooser)
            if not isinstance(out.get("changes"), list):
                return "the output has no list 'changes'"
        out = self_heal(f1["model"], f1["request"], rule_chooser)
        return None if out["status"] == "repaired" and len(out["changes"]) == 1 else f"got {out['status']}, {out['changes']}"

    def original_untouched():
        before = f1["model"].model_dump()
        self_heal(f1["model"], f1["request"], rule_chooser)
        return None if f1["model"].model_dump() == before else "the model that was passed in was changed"

    def stops_after_three():
        bad = {"type": "add_support", "nodes": ["N1"], "support": "pin"}          # N1 already has a support
        seen = []

        def chooser(request, record, tried):
            seen.append(len(tried))
            return bad
        out = self_heal(f1["model"], f1["request"], chooser)
        if seen != [0, 1, 2]:
            return f"the chooser was called with {seen} earlier tries; expected [0, 1, 2]"
        return None if out["status"].startswith("stopped") and out["changes"] == [] else f"status {out['status']!r}"

    def nothing_detected():
        out = self_heal(cases["T10-03"]["model"], cases["T10-03"]["request"], rule_chooser)
        return None if out["status"] == "nothing detected" and out["changes"] == [] else f"status {out['status']!r}"

    test("the repair context holds the request, the diagnosis, and the earlier tries", context_has_request)
    test("the rule table reads the diagnosis only", rule_table_reads_no_request)
    test("the output always holds the list of applied repairs", lists_changes)
    test("the model passed in is not changed", original_untouched)
    test("the loop stops after three attempts and remembers each one", stops_after_three)
    test("a model on which no detector fires comes back unchanged", nothing_detected)
    return _report(lines)


def check_score(score_fn: Callable | None = None) -> bool:
    """A case where 'the solver runs' is true and 'equal to the intended model' is false."""
    score_fn = score_fn or score
    case = load_t10("development")[0]                                                     # T10-01, the F1 truss
    pin = apply_repair(case["model"], {"type": "add_support", "nodes": ["N3"], "support": "pin"})
    roller = apply_repair(case["model"], {"type": "add_support", "nodes": ["N3"], "support": "roller"})
    solve(pin)                                                                            # runs: no error
    with_pin = score_fn(case, {"status": "repaired", "model": pin, "changes": [{}]})
    with_roller = score_fn(case, {"status": "repaired", "model": roller, "changes": [{}]})
    return _report([
        ("a pin at N3: stable, and not the intended model", "" if with_pin["stable"] and not with_pin["correct"] else str(with_pin)),
        ("a roller at N3: stable, and the intended model", "" if with_roller["stable"] and with_roller["correct"] else str(with_roller)),
    ])


# ---- the sizing desk ------------------------------------------------------------
COLUMN_SHAPES = [s.name for s in list_sections(max_depth_mm=320)]
BEAM_SHAPES = [s.name for s in list_sections()]
E8_START = {"exterior_columns": "W250x73", "interior_columns": "W250x73", "floor_beams": "W410x60", "roof_beams": "W410x60"}
E8_LEAST_KG = 1619.1                        # checked: the exhaustive search of the plan (40,000 analyses)


class SizingDesk:
    """A frame whose section groups can be changed, with three tools. Every number is computed here."""

    def __init__(self, build: Callable[..., FrameModel], start: dict[str, str], candidates: dict[str, list[str]],
                 drift_limit_mm: float | None = 8.0, drift_factor: float = 0.625):
        self.build, self.sections, self.candidates = build, dict(start), candidates
        self.drift_limit_mm, self.drift_factor = drift_limit_mm, drift_factor
        self.analyses = 0
        self.fail_once: str | None = None                       # a seeded tool fault: this group fails one time

    def _check(self, sections: dict[str, str]):
        self.analyses += 1
        model = self.build(**sections)
        return check_frame(model, solve(model), drift_limit_mm=self.drift_limit_mm, drift_factor=self.drift_factor)

    def _need_group(self, group: str) -> None:
        if group not in self.sections:
            raise ValueError(f"No group {group!r}. Groups: {', '.join(self.sections)}.")

    def check_design(self) -> dict:
        """Analyze the current design and check every member and every story drift."""
        check = self._check(self.sections)
        return {"passes": check.passes, "mass_kg": round(check.mass_kg, 1), "sections": dict(self.sections),
                "story_drifts_mm": [round(d, 2) for d in check.story_drifts_mm], "drift_limit_mm": self.drift_limit_mm,
                "largest_interaction": round(check.max_interaction, 3), "governing_member": check.governing_member}

    def set_section(self, group: str, section: str) -> dict:
        """Give one group a section, then check the design."""
        self._need_group(group)
        if section not in self.candidates[group]:
            raise ValueError(f"{section!r} is not allowed for {group}. Allowed: {', '.join(self.candidates[group])}.")
        self.sections[group] = section
        return self.check_design()

    def lightest_passing(self, group: str) -> dict:
        """Give one group the lightest section with which the whole design passes, the other groups kept."""
        self._need_group(group)
        if self.fail_once == group:
            self.fail_once = None
            raise RuntimeError("The section table did not answer (a fault seeded for this demonstration). Try the step again.")
        for name in self.candidates[group]:                      # lightest first
            if self._check({**self.sections, group: name}).passes:
                self.sections[group] = name
                return {"group": group, "section": name, **self.check_design()}
        raise ValueError(f"No section for {group} passes with the other groups as they are.")

    def functions(self) -> dict[str, Callable]:
        return {"check_design": self.check_design, "set_section": self.set_section,
                "lightest_passing": self.lightest_passing}

    def mass_kg(self) -> float:
        self.analyses -= 1                                       # a read for the display, not a step of the search
        return self.check_design()["mass_kg"]


def _decl(name: str, description: str, properties: dict | None = None) -> dict:
    properties = properties or {}
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)}}


DESK_DECLS = [
    _decl("check_design", "Analyze the current design; return whether every member and story drift passes, and the mass."),
    _decl("set_section", "Give one section group a section, then check the design.",
          {"group": {"type": "string"}, "section": {"type": "string", "description": "A W shape name, for example W310x39."}}),
    _decl("lightest_passing", "Give one group the lightest section with which the whole design passes, "
          "with the other groups kept as they are. The result depends on the other groups.",
          {"group": {"type": "string"}}),
]
DESK_SYSTEM = ("You size a steel frame by section groups. Use the tools for every number. "
               "Reply in two sentences when you are finished.")
DESK_CONFIG = types.GenerateContentConfig(system_instruction=DESK_SYSTEM,
                                          tools=[types.Tool(function_declarations=DESK_DECLS)],
                                          thinking_config=types.ThinkingConfig(thinking_level="medium"))


def e8_desk(start: dict[str, str] | None = None) -> SizingDesk:
    """E8, the two-bay, two-story frame: four groups, columns no deeper than 320 mm, drift limit 8 mm."""
    candidates = {g: (COLUMN_SHAPES if "columns" in g else BEAM_SHAPES) for g in E8_GROUPS}
    return SizingDesk(two_bay_two_story, start or E8_START, candidates)


def e3_desk(columns: list[str] | None = None, beams: list[str] | None = None) -> SizingDesk:
    """E3, the portal frame: two groups."""
    build = lambda columns, beam: portal_frame(column_section=columns, beam_section=beam)
    return SizingDesk(build, {"columns": "W250x73", "beam": "W410x60"},
                      {"columns": columns or COLUMN_SHAPES, "beam": beams or BEAM_SHAPES})


E8_TASK = ("Reduce the mass of the two-bay, two-story frame. It has four section groups: exterior_columns, "
           "interior_columns, floor_beams, roof_beams. Every member and both story drifts must pass.")


def one_pass(order: list[str], start: dict[str, str] | None = None) -> dict:
    """The static resizing rule: for each group in a fixed order, take the lightest section that passes.

    No model. Passes over the groups are repeated until nothing changes (at most three).
    """
    desk, masses = e8_desk(start), []
    for _ in range(3):
        before = dict(desk.sections)
        for group in order:
            masses.append(desk.lightest_passing(group)["mass_kg"])
        if desk.sections == before:
            break
    return {"order": list(order), "mass_kg": masses[-1], "after_each_step_kg": masses[: len(order)],
            "sections": dict(desk.sections), "analyses": desk.analyses}


def checklist(steps: list[dict], marks: dict[int, str], masses: dict[int, float] | None = None) -> str:
    """The plan as text, with a mark per step: [x] finished, [!] failed, [ ] open."""
    lines = []
    for k, step in enumerate(steps, start=1):
        mark = {"finished": "x", "failed": "!"}.get(marks.get(k, ""), " ")
        arg = f"({step['group']})" if step.get("group") else "()"
        tail = f"   -> {masses[k]:.1f} kg" if masses and k in masses else ""
        lines.append(f"[{mark}] {k}. {step['name']}: {step['tool']}{arg}. Finished when: {step['finished_when']}{tail}")
    return "\n".join(lines)


def run_agent(task: str, desk: SizingDesk, client: Any, max_steps: int = 20) -> dict:
    """The agent loop of Session 7 (pattern P11) on a sizing desk, with no plan. Counts calls and tokens.

    `client` is the notebook's client (cekit.start()), so that saved replies and stand-ins come from its folder.
    """
    functions, tokens, calls_made = desk.functions(), 0, []
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]
    for step in range(1, max_steps + 1):
        response = client.models.generate_content(model=MODEL, contents=contents, config=DESK_CONFIG)
        tokens += (response.usage_metadata.total_token_count or 0) if response.usage_metadata else 0
        contents.append(response.candidates[0].content)
        if not response.function_calls:
            return {"status": "answered", "api_calls": step, "tokens": tokens, "tool_calls": calls_made}
        results = []
        for call in response.function_calls:
            args = call.args or {}                                  # a call with no arguments has args None
            try:
                result = functions[call.name](**args)
            except Exception as error:                              # an error is also a result
                result = {"error": str(error)}
            calls_made.append({"name": call.name, "args": dict(args), "mass_kg": result.get("mass_kg")})
            results.append(types.Part.from_function_response(name=call.name, response={"result": result}, id=call.id))
        contents.append(types.Content(role="user", parts=results))
    return {"status": "stopped: step limit reached", "api_calls": max_steps, "tokens": tokens, "tool_calls": calls_made}


def sizing_tasks() -> list[dict]:
    """Five long tasks (E8, four groups) and five short tasks (E1 as one member, and E3)."""
    def beam(span_m: float, w_kN_m: float) -> Callable:
        def build(beam: str) -> FrameModel:
            return FrameModel.model_validate({
                "nodes": [{"id": "N1", "x_m": 0, "y_m": 0}, {"id": "N2", "x_m": span_m, "y_m": 0}],
                "members": [{"id": "B1", "start": "N1", "end": "N2", "section": beam}],
                "supports": [{"node": "N1", "ux": True, "uy": True, "rz": False},
                             {"node": "N2", "ux": False, "uy": True, "rz": False}],
                "member_loads": [{"member": "B1", "w_kN_m": w_kN_m}]})
        return build
    starts = [E8_START,
              {**E8_START, "floor_beams": "W530x82", "roof_beams": "W530x82"},
              {**E8_START, "exterior_columns": "W310x97", "interior_columns": "W310x97"},
              {**E8_START, "interior_columns": "W310x52", "roof_beams": "W360x45"},
              {"exterior_columns": "W310x52", "interior_columns": "W310x52", "floor_beams": "W460x52", "roof_beams": "W410x46"}]
    tasks = [{"id": f"long-{k + 1}", "kind": "long", "text": E8_TASK, "desk": (lambda s=s: e8_desk(s))}
             for k, s in enumerate(starts)]
    for k, (span, w) in enumerate([(8.0, 30.0), (6.0, 20.0)], start=1):
        text = (f"Find the lightest W shape for a simply supported beam of {span:g} m under {w:g} kN/m factored load. "
                "One section group: beam. Strength only; the member check must pass.")
        tasks.append({"id": f"short-{k}", "kind": "short", "text": text,
                      "desk": (lambda b=beam(span, w): SizingDesk(b, {"beam": "W410x60"}, {"beam": BEAM_SHAPES}, None, 1.0))})
    portal = "Portal frame E3, groups: columns, beam. Every member and the story drift must pass. "
    tasks += [
        {"id": "short-3", "kind": "short", "text": portal + "Keep the beam. Find the lightest columns.",
         "desk": lambda: e3_desk(beams=["W410x60"])},
        {"id": "short-4", "kind": "short", "text": portal + "Keep the columns. Find the lightest beam.",
         "desk": lambda: e3_desk(columns=["W250x73"])},
        {"id": "short-5", "kind": "short", "text": portal + "Reduce the mass of the frame.", "desk": e3_desk},
    ]
    return tasks


def least_mass_kg(desk: SizingDesk) -> float:
    """The true least mass of a task, by exhaustive search (the checked value for E8, which takes a minute)."""
    if set(desk.sections) == set(E8_GROUPS):
        return E8_LEAST_KG
    groups = {"columns": ["C1", "C2"], "beam": ["B1"]} if "columns" in desk.sections else {"beam": ["B1"]}
    found = best_design(desk.build(**desk.sections), groups, desk.candidates,
                        drift_limit_mm=desk.drift_limit_mm, drift_factor=desk.drift_factor)
    return round(found[0].mass_kg, 1)


# ---- the cases of the picture check ---------------------------------------------
def _sketch(name: str) -> tuple[Path, FrameModel]:
    truth = json.loads(cekit.data_path(f"sketches/{name}.json").read_text(encoding="utf-8"))
    return cekit.data_path(f"sketches/{name}.png"), FrameModel.model_validate(truth["model"])


PORTAL_WORDS = ("Portal frame, one bay of 6 m, columns 4 m high, W250x73, fixed bases, beam W410x60. Factored loads: "
                "40 kN horizontal at the top of the left column, to the right, and 24 kN/m gravity on the beam.")
TWO_BAY_WORDS = ("Two-bay frame, one story. Bays of 6 m, columns 4 m high, W250x73, all three bases fixed. Both beams "
                 "W410x60. Factored loads: 40 kN horizontal at the top of the left column, to the right, and 24 kN/m "
                 "gravity on both beams.")


def geometry_faults() -> list[dict]:
    """Three models that solve and are wrong, each with the sketch and the request it was built from.

    G1: a member (the middle column) connected to the wrong node. G2: the horizontal load at the wrong joint.
    G3: a bay is missing. No detector of the unguarded-solve table fires for any of them.
    """
    portal_png, portal = _sketch("sketch_02_portal_frame")
    two_png, two_bay = _sketch("sketch_05_two_bay_frame")
    g1 = two_bay.model_copy(deep=True)
    next(m for m in g1.members if m.id == "C11").end = "N01"            # the middle column leans to the left joint
    g2 = portal.model_copy(deep=True)
    g2.node_loads = [NodeLoad(node="N3", fx_kN=40.0)]                   # at the right joint, not the left
    g3 = two_bay.model_copy(deep=True)
    g3.nodes = [n for n in g3.nodes if n.id not in ("N20", "N21")]
    g3.members = [m for m in g3.members if m.id not in ("C21", "B21")]
    g3.supports = [s for s in g3.supports if s.node != "N20"]
    g3.member_loads = [w for w in g3.member_loads if w.member != "B21"]
    return [
        {"id": "G1", "what": "the middle column is connected to the wrong node at its top", "model": g1,
         "intended": two_bay, "sketch": two_png, "request": TWO_BAY_WORDS},
        {"id": "G2", "what": "the horizontal load is at the wrong joint", "model": g2,
         "intended": portal, "sketch": portal_png, "request": PORTAL_WORDS},
        {"id": "G3", "what": "the second bay is missing", "model": g3,
         "intended": two_bay, "sketch": two_png, "request": TWO_BAY_WORDS},
    ]


def eyes_cases() -> list[dict]:
    """The cases of the picture-check experiment: 8 wrong models and 8 right ones, each with a sketch.

    Wrong: G1 to G3, and the five T10 cases that have a sketch (as they arrived). Right: the true
    model of each of the eight T5 sketches. `wrong` is the truth; `request` is None where T5 has no words.
    """
    cases = [{**g, "wrong": True} for g in geometry_faults()]
    for case in load_t10():
        if case["sketch"].endswith(".png"):
            cases.append({"id": case["id"], "what": case["fault"], "model": case["model"], "intended": case["intended"],
                          "sketch": cekit.data_path(case["sketch"]), "request": case["request"], "wrong": True})
    index = json.loads(cekit.data_path("sketches/index.json").read_text(encoding="utf-8"))
    for entry in index["development"] + index["test"]:
        if entry.get("source") == "code":
            png, model = _sketch(Path(entry["file"]).stem)
            cases.append({"id": entry["id"], "what": "nothing: the model is the one in the sketch", "model": model,
                          "intended": model, "sketch": png, "request": None, "wrong": False})
    return cases


def view_png(model: FrameModel, name: str) -> Path:
    """Render a model to a PNG file in a folder of the system's temporary directory and return the path."""
    OUT.mkdir(exist_ok=True)
    return render_png(model, OUT / f"{name}.png")


def side_by_side(left: Path, right: Path, height: int = 330):
    """Two pictures next to each other, for the page. The model call gets the two files, not this image."""
    from PIL import Image
    images = [Image.open(p).convert("RGB") for p in (left, right)]
    images = [im.resize((round(im.width * height / im.height), height)) for im in images]
    sheet = Image.new("RGB", (sum(im.width for im in images) + 20, height), "white")
    x = 0
    for im in images:
        sheet.paste(im, (x, 0))
        x += im.width + 20
    return sheet


def model_summary(model: FrameModel) -> str:
    """The model as a short text: nodes, members, supports, loads. For the text check of the picture-check experiment."""
    forms = {(True, True, True): "fixed", (True, True, False): "pin", (False, True, False): "roller"}

    def member(m) -> str:                                    # section values given in the model are shown too
        given = [f"{name} = {value:g} {unit}" for name, value, unit in (("A", m.A_mm2, "mm2"), ("I", m.I_mm4, "mm4"))
                 if value is not None]
        return f"{m.id} {m.start}-{m.end} {m.section}" + (f" ({', '.join(given)})" if given else "")
    lines = ["Nodes (m): " + "; ".join(f"{n.id} ({n.x_m:g}, {n.y_m:g})" for n in model.nodes),
             "Members: " + "; ".join(member(m) for m in model.members),
             "Supports: " + "; ".join(f"{s.node} {forms.get((s.ux, s.uy, s.rz), f'ux={s.ux} uy={s.uy} rz={s.rz}')}"
                                      for s in model.supports),
             "Node loads (kN, x to the right, y up): " + ("; ".join(
                 f"{l.node} fx={l.fx_kN:g} fy={l.fy_kN:g}" for l in model.node_loads) or "none"),
             "Member loads (kN/m, downward positive): " + ("; ".join(
                 f"{l.member} {l.w_kN_m:g}" for l in model.member_loads) or "none")]
    return "\n".join(lines)


def quiet_numbers(model: FrameModel) -> str:
    """One line of the numbers a program would look at: detectors, equilibrium, largest displacement."""
    result = solve(model)
    node, size = result.max_displacement_mm()
    return (f"check_model: {len(check_model(model))} problems | detectors fired: {fired_names(model) or 'none'} | "
            f"equilibrium error {result.equilibrium_error_kN:.1e} kN | largest displacement {size:.1f} mm at {node}")


def found_chart(record: dict | None):
    """The figure of the measured picture-check experiment: wrong models found by picture, by text, by both.

    `record` is the result of measured("d10_eyes_vs_text", ...). With no record nothing is drawn.
    """
    if record is None:
        return None
    import matplotlib.pyplot as plt
    n = record["n_wrong"]
    labels = ["by the picture check", "by the text check", "by both"]
    values = [record["found_by_picture"], record["found_by_text"], record["found_by_both"]]
    fig, ax = plt.subplots(figsize=(5.6, 2.2))
    ax.barh(labels[::-1], values[::-1], color="#0072B2")
    for i, v in enumerate(values[::-1]):
        ax.text(v + 0.1, i, f"{v} of {n}", va="center", fontsize=9)
    ax.set_xlim(0, n + 1.5)
    ax.set_xlabel(f"wrong models found, of {n} ({record['model']}, {record['date']})")
    return fig


def count_calls(client: Any, run: Callable[[], Any]) -> tuple[Any, dict]:
    """Run `run()` and count the model calls it makes through `client`, with their total tokens.

    Returns (what run returned, {"calls": n, "tokens": n}). The client is restored afterwards.
    """
    seen = {"calls": 0, "tokens": 0}
    original = client.models.generate_content

    def counted(**kwargs):
        response = original(**kwargs)
        seen["calls"] += 1
        usage = response.usage_metadata
        seen["tokens"] += (usage.total_token_count or 0) if usage else 0
        return response

    client.models.generate_content = counted
    try:
        return run(), seen
    finally:
        del client.models.generate_content                     # back to the class's own method
