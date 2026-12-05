"""Code that Chapter 8b (Session 12) and Lab 12 need and that is not the point of their lessons.

1. The E1 pipeline of Session 6 in three functions (read, design, word), the number
   check, and the node functions of the graph with a branch and a loop (Section 12.3).
2. Tools as LangChain tools: the beam tools of Session 7 (Section 12.4) and the tools
   of the Session 9 frame workspace, served in process (Sections 12.4 and 12.5).
3. The team of Section 12.6: a desk that holds one portal frame for the designer and
   the reviewer, the planted fault, the reviewer's form, and the five tasks of the
   measured comparison.
4. The sizing race of Section 12.7 on frame E8: a budget of analyses, the static
   resizing rule (a one-way and a two-way drift rule, also run on the portal frame E3),
   the population search, the form of a sizing problem, and the desk an agent sizes through.
5. Lab 12: a hand-written agent loop in the style of Phase 2, its two development
   tasks, and the checks of the lab steps.

Teaching code with a stated scope: the teaching checks of the course (cekit.steel,
cekit.frame2d). Not for design. Every engineering number is computed here; every
model reply comes through the course client (live, replay, or a labeled stand-in).
"""
from __future__ import annotations

import base64
import json
import random
import re
import tempfile
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from google.genai import types
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, MessagesState
from pydantic import BaseModel, Field, ValidationError
from typing_extensions import TypedDict

from cekit.concrete import flexural_resistance
from cekit.frame2d import (E8_GROUPS, best_design, check_frame, portal_frame, render_png, solve,
                           two_bay_two_story)
from cekit.graphchat import CourseChatModel, to_declaration
from cekit.replay import MODEL, connect, is_standin
from cekit.sections import get_section, list_sections
from cekit.server.workspace import FrameWorkspace
from cekit.steel import check_beam, check_member, line_loads, select_beam, shear_resistance

DRIFT_LIMIT_MM, DRIFT_FACTOR = 8.0, 0.625          # story height / 500; service load 25 of 40 kN (E3, E8)
_CLIENT: Any = None


def use_client(client: Any) -> None:
    """The client the helper functions use: the notebook's own (cekit.start())."""
    global _CLIENT
    _CLIENT = client


def _client() -> Any:
    return _CLIENT or connect()


def short(value: Any, n: int = 110) -> str:
    """One line of at most n characters, for a trace."""
    text = value if isinstance(value, str) else json.dumps(value)
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


# ======================================================================================
# 1. The E1 pipeline, and the graph with a branch and a loop
# ======================================================================================
EMAIL = ("Hi, we need the floor beams sized for the new storage mezzanine. They span 8 m, simply supported, "
         "at 2.5 m spacing. Dead load is 3.6 kPa plus the beam itself, say 0.6 kN/m. Live load 4.8 kPa. "
         "Usual L/360. Job 2217, needed by Friday the 14th.")
CONCRETE_EMAIL = ("Please check an existing rectangular concrete beam: 300 mm wide, effective depth 540 mm, "
                  "concrete 30 MPa, three 25M bars at the bottom, 1500 mm2 in all. What is its factored "
                  "moment resistance?")
READ_INSTRUCTION = "Fill the form with the values this request states. Leave out what it does not state."


class BeamRequest(BaseModel):
    """The form of Sessions 3 and 6, short version: only values the email states."""
    span_m: float
    spacing_m: float
    dead_load_kPa: float
    beam_self_weight_kN_per_m: float
    live_load_kPa: float
    deflection_ratio: int


class AnyRequest(BaseModel):
    """A form for a steel floor beam or a concrete beam check; `material` decides the branch."""
    material: Literal["steel", "concrete"]
    span_m: Optional[float] = None
    spacing_m: Optional[float] = None
    dead_load_kPa: Optional[float] = None
    beam_self_weight_kN_per_m: Optional[float] = None
    live_load_kPa: Optional[float] = None
    deflection_ratio: Optional[int] = None
    width_mm: Optional[float] = None
    effective_depth_mm: Optional[float] = None
    steel_area_mm2: Optional[float] = None
    concrete_strength_MPa: Optional[float] = None


def read_request(text: str, schema: type[BaseModel] = BeamRequest) -> dict:
    """One model call with structured output (pattern P5): the request as a form, as plain data."""
    response = _client().models.generate_content(
        model=MODEL, contents=f"{READ_INSTRUCTION}\n\n{text}",
        config={"response_mime_type": "application/json", "response_json_schema": schema.model_json_schema()})
    return schema.model_validate_json(response.text).model_dump()


def design_beam(request: dict) -> dict:
    """Code: line loads, then the lightest passing W shape (E1). Every number is computed here."""
    loads = line_loads(request["dead_load_kPa"], request["live_load_kPa"], request["spacing_m"],
                       request["beam_self_weight_kN_per_m"])
    beam = select_beam(request["span_m"], loads.w_factored_kN_m, loads.w_live_kN_m,
                       deflection_ratio=request["deflection_ratio"])
    return {"material": "steel", "section": beam.section, "span_m": request["span_m"],
            "spacing_m": request["spacing_m"], "w_dead_kN_m": round(loads.w_dead_kN_m, 1),
            "w_live_kN_m": round(loads.w_live_kN_m, 1), "w_factored_kN_m": round(loads.w_factored_kN_m, 1),
            "Mf_kNm": round(beam.Mf_kNm, 1), "Mr_kNm": round(beam.Mr_kNm, 1),
            "deflection_mm": round(beam.deflection_mm, 1), "deflection_limit_mm": round(beam.deflection_limit_mm, 1)}


def design_concrete_beam(request: dict) -> dict:
    """Code: the flexural resistance of the concrete beam (E2)."""
    f = flexural_resistance(request["width_mm"], request["effective_depth_mm"], request["steel_area_mm2"],
                            request["concrete_strength_MPa"])
    return {"material": "concrete", "width_mm": request["width_mm"], "effective_depth_mm": request["effective_depth_mm"],
            "steel_area_mm2": request["steel_area_mm2"], "concrete_strength_MPa": request["concrete_strength_MPa"],
            "Mr_kNm": round(f.Mr_kNm, 1)}


def facts(result: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in result.items() if k != "material")


def word_note(result: dict, feedback: str = "") -> str:
    """One model call: the note in words, from the computed results only."""
    request = (f"Write a two-sentence calculation note for a checking engineer. Use only these results "
               f"and change no number:\n{facts(result)}")
    if feedback:
        request += f"\nThe last draft had this problem, fix it: {feedback}"
    return _client().models.generate_content(model=MODEL, contents=request).text


_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def numbers_in(note: str) -> list[float]:
    """The numbers in a note, without section names (W410x46) and ratios written as L/360."""
    cleaned = re.sub(r"W\d+x\d+|[Ll]/\d+|span/\d+", " ", note)
    return [float(x) for x in _NUMBER.findall(cleaned)]


def check_numbers(note: str, result: dict) -> list[str]:
    """Code: every number in the note must equal a computed or given value (to 0 or 1 decimal)."""
    allowed = {round(float(v), d) for v in result.values() if isinstance(v, (int, float)) for d in (0, 1)}
    return [f"{x:g} is not a computed value" for x in numbers_in(note) if x not in allowed]


def seed_wrong_number(note: str) -> str:
    """A seeded fault: the last number of the note is made 20 percent larger, by code."""
    found = list(_NUMBER.finditer(re.sub(r"W\d+x\d+", lambda m: "W" + "#" * (len(m.group()) - 1), note)))
    if not found:
        return note
    m = found[-1]
    return note[: m.start()] + f"{float(m.group()) * 1.2:.1f}" + note[m.end():]


class BranchState(TypedDict, total=False):
    text: str
    request: dict
    result: dict
    note: str
    errors: list[str]
    rounds: int
    seed_fault: bool


def extract_any(state: BranchState) -> dict:
    return {"request": read_request(state["text"], AnyRequest), "rounds": 0, "errors": []}


def design_steel_node(state: BranchState) -> dict:
    return {"result": design_beam(state["request"])}


def design_concrete_node(state: BranchState) -> dict:
    return {"result": design_concrete_beam(state["request"])}


def write_note_node(state: BranchState) -> dict:
    feedback = "; ".join(state.get("errors", []))
    note = word_note(state["result"], feedback)
    if state.get("seed_fault") and state.get("rounds", 0) == 0:
        note = seed_wrong_number(note)
        print("[seeded fault: code made the last number of this first draft 20 percent larger]")
    return {"note": note, "rounds": state.get("rounds", 0) + 1}


def check_numbers_node(state: BranchState) -> dict:
    return {"errors": check_numbers(state["note"], state["result"])}


def always_wrong_writer(state: BranchState) -> dict:
    """A writer for the demonstration of a loop with no counter: every draft has a wrong number. No model."""
    return {"note": "The moment is 240.0 of 999.9 kN m.", "rounds": state.get("rounds", 0) + 1}


# ======================================================================================
# 2. Tools as LangChain tools
# ======================================================================================
Q_BEAM = "Find the lightest W shape for the mezzanine beam: 8 m span, 30 kN/m factored, 12 kN/m live."
BEAM_SYSTEM = ("You size steel floor beams with the tools. Take every number from a tool result. "
               "Answer in one or two sentences when you are finished.")


@tool
def check_beam_tool(section: str, span_m: float, wf_kN_m: float, w_live_kN_m: float) -> dict:
    """Check one W shape as a simply supported floor beam (teaching check). Use it after choosing a candidate."""
    try:
        c = check_beam(section, span_m, wf_kN_m, w_live_kN_m)
    except (KeyError, ValueError) as error:                     # an error is also a result
        return {"section": section, "error": str(error).strip("'\"")}
    return {"section": c.section, "mass_kg_m": round(c.mass_kg_m, 1), "passes": c.passes,
            "governing": c.governing, "Mf_kNm": round(c.Mf_kNm, 1), "Mr_kNm": round(c.Mr_kNm, 1),
            "deflection_mm": round(c.deflection_mm, 1), "deflection_limit_mm": round(c.deflection_limit_mm, 1)}


@tool
def list_sections_tool(max_depth_mm: Optional[float] = None) -> dict:
    """The W shapes of the course table, lightest first, filtered by depth when a limit is given."""
    shapes = list_sections("mass", max_depth_mm=max_depth_mm)
    return {"count": len(shapes),
            "lightest_first": [f"{s.name} ({s.mass_kg_m:.1f} kg/m, {s.d_mm:.0f} mm deep)" for s in shapes]}


BEAM_TOOLS = [check_beam_tool, list_sections_tool]


def print_steps(messages: list, start: int = 0) -> None:
    """The trace of a run: one line per tool call, with its result, numbered by model turn."""
    step, messages = 0, messages[start:]
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and m.tool_calls:
            step += 1
            results = {}
            for later in messages[i + 1:]:                 # the results that answer this model turn
                if not isinstance(later, ToolMessage):
                    break
                results[later.tool_call_id] = later.content
            for c in m.tool_calls:
                print(step, c["name"], c["args"], "->", short(results.get(c["id"], "(not run)"), 90))


class FrameTools:
    """The Session 9 workspace (the adapter behind the frame server), its tools offered in process."""

    CHANGES = ("set_section", "set_support")                  # the tools that change the model

    def __init__(self, model_id: str = "e3", **frame: Any) -> None:
        self.model_id, self.frame = model_id, frame
        self.ws = FrameWorkspace(backend="course")
        self.ws.create(portal_frame(**frame), model_id)

    def reset(self) -> None:
        self.ws.close(self.model_id)
        self.ws.create(portal_frame(**self.frame), self.model_id)

    def tools(self) -> list:
        ws = self.ws

        @tool
        def get_summary(model_id: str) -> dict:
            """Read the model: counts, sections in use, supports, loads, revision, and results if any."""
            return ws.summary(model_id)

        @tool
        def set_section(model_id: str, member: str, section: str, expected_revision: int) -> dict:
            """Give one member a W shape. Pass the current revision. Changes the model."""
            return ws.set_section(model_id, member, section, expected_revision)

        @tool
        def set_support(model_id: str, node: str, ux: bool, uy: bool, rz: bool, expected_revision: int) -> dict:
            """Set the restraints of one support node (rz False means pinned). Changes the model."""
            return ws.set_support(model_id, node, ux, uy, rz, expected_revision)

        @tool
        def run_analysis(model_id: str, expected_revision: int) -> dict:
            """Analyze the current revision of the model."""
            return ws.run_analysis(model_id, expected_revision)

        @tool
        def check_members(model_id: str, expected_revision: int) -> dict:
            """Teaching checks of every member, and the story drift under service load against 8 mm."""
            return ws.check_members(model_id, expected_revision, drift_limit_mm=DRIFT_LIMIT_MM,
                                    drift_factor=DRIFT_FACTOR)

        return [get_summary, set_section, set_support, run_analysis, check_members]

    def sections(self) -> dict:
        return ws_sections(self.ws, self.model_id)


def ws_sections(ws: FrameWorkspace, model_id: str) -> dict:
    return {m.id: m.section for m in ws.model(model_id).members}


FRAME_SYSTEM = ("You work on the portal frame model e3 through tools. Read the summary before changing "
                "the model, pass the current revision with every change, and take every number from a "
                "tool result. Answer in one or two sentences when you are finished.")
Q_LIGHTER = "Can the beam B1 of the portal frame be lighter than W410x60, with every check still passing?"


def reject(state: MessagesState) -> dict:
    """The person said no: every proposed call gets a result that says so, and nothing runs."""
    calls = state["messages"][-1].tool_calls
    return {"messages": [ToolMessage(content=json.dumps({"status": "rejected", "message":
                         "rejected by the engineer; nothing was changed"}), tool_call_id=c["id"], name=c["name"])
                         for c in calls]}


def characters(messages: list) -> int:
    """The number of characters of text in a list of messages (a rough size of a context)."""
    return sum(len(m.content) if isinstance(m.content, str) else len(json.dumps(m.content)) for m in messages)


async def server_tools(session: Any) -> list:
    """Pattern P22, the fallback: each tool of an open server session as an ordinary LangChain tool."""
    from langchain_core.tools import StructuredTool
    listed = (await session.list_tools()).tools

    def wrap(t: Any) -> StructuredTool:
        async def call(**arguments: Any) -> Any:
            result = await session.call_tool(t.name, arguments)
            return result.structured_content or " ".join(c.text for c in result.content if c.type == "text")
        return StructuredTool.from_function(coroutine=call, name=t.name, description=t.description or "",
                                            args_schema=t.input_schema)
    return [wrap(t) for t in listed]


# ======================================================================================
# 3. The team of Section 12.6
# ======================================================================================
def _in_scope(name: str) -> bool:
    try:
        shear_resistance(get_section(name))
        return True
    except (ValueError, KeyError):
        return False


BEAM_SHAPES = [s.name for s in list_sections() if _in_scope(s.name)]          # 25 of the 27 shapes
PORTAL_GROUPS = {"columns": ["C1", "C2"], "beam": ["B1"]}


def column_shapes(max_depth_mm: float | None) -> list[str]:
    return [s.name for s in list_sections(max_depth_mm=max_depth_mm) if _in_scope(s.name)]


class TeamDesk:
    """One portal frame, shared by the designer's tools and the reviewer's inputs. Numbers come from code."""

    def __init__(self, lateral_kN: float = 40.0, beam_load_kN_m: float = 24.0) -> None:
        self.loads = {"lateral_kN": lateral_kN, "beam_load_kN_m": beam_load_kN_m}
        self.planted = False
        self.reset()

    def reset(self) -> None:
        self.base, self.columns, self.beam, self.analyses = "fixed", "W250x73", "W410x60", 0

    def model(self, base: str | None = None) -> Any:
        return portal_frame(base=base or self.base, column_section=self.columns, beam_section=self.beam, **self.loads)

    def check(self, base: str | None = None) -> Any:
        model = self.model(base)
        self.analyses += 1
        return check_frame(model, solve(model), drift_limit_mm=DRIFT_LIMIT_MM, drift_factor=DRIFT_FACTOR)

    def check_dict(self) -> dict:
        c = self.check()
        return {"passes": c.passes, "service_sway_mm": round(max(c.story_drifts_mm), 1), "drift_limit_mm": 8.0,
                "largest_interaction": round(c.max_interaction, 3), "mass_kg": round(c.mass_kg, 1),
                "bases": self.base, "columns": self.columns, "beam": self.beam}

    def summary(self) -> str:
        """The state digest the reviewer reads: written by code from the model, not by the designer."""
        c = self.check()
        d = get_section(self.columns).d_mm
        return (f"Portal frame, one bay of 6.0 m, one story of 4.0 m. supports: N1 {self.base}, N4 {self.base}. "
                f"sections: columns C1 and C2 {self.columns} ({d:.0f} mm deep), beam B1 {self.beam}. "
                f"loads: {self.loads['lateral_kN']:.1f} kN horizontal at N2, {self.loads['beam_load_kN_m']:.1f} kN/m on B1. "
                f"teaching checks: {'all pass' if c.passes else 'some fail'}; largest interaction "
                f"{c.max_interaction:.3f}; service sway {max(c.story_drifts_mm):.1f} mm of 8.0 mm. "
                f"mass {c.mass_kg:.1f} kg.")

    def picture(self) -> bytes:
        model = self.model()
        with tempfile.TemporaryDirectory() as folder:
            path = render_png(model, Path(folder) / "frame.png", solve(model))
            return path.read_bytes()

    def plant(self) -> str:
        """The seeded fault: a designer that kept the frame as given, bases fixed. Written by code."""
        self.planted = False
        self.reset()
        c = self.check_dict()
        print("[planted: the designer's first answer is a seeded fault written by code, not a model reply]")
        return (f"Finished. Columns {c['columns']}, beam {c['beam']}. Every teaching check passes: "
                f"largest interaction {c['largest_interaction']}, service sway {c['service_sway_mm']} mm of 8 mm.")

    def size(self, max_column_depth_mm: float) -> dict:
        """The exhaustive search (cekit.frame2d.best_design) for the current bases; applies the lightest pair."""
        designs = best_design(self.model(), PORTAL_GROUPS,
                              {"columns": column_shapes(max_column_depth_mm), "beam": BEAM_SHAPES},
                              drift_limit_mm=DRIFT_LIMIT_MM, drift_factor=DRIFT_FACTOR)
        self.analyses += designs.analyses
        if not designs:
            return {"status": "no pair passes", "pairs_tried": designs.analyses, "bases": self.base}
        self.columns, self.beam = designs[0].sections["columns"], designs[0].sections["beam"]
        return {"status": "applied the lightest passing pair", "pairs_tried": designs.analyses,
                "pairs_passing": len(designs), **self.check_dict()}

    def designer_tools(self) -> list:
        desk = self

        @tool
        def set_bases(kind: Literal["fixed", "pinned"]) -> dict:
            """Make both column bases fixed or pinned."""
            desk.base = kind
            return desk.check_dict()

        @tool
        def size_for_least_mass(max_column_depth_mm: float) -> dict:
            """Try every pair of column and beam shapes for the current bases and apply the lightest that passes."""
            return desk.size(max_column_depth_mm)

        @tool
        def check_design() -> dict:
            """Analyze the frame and run the teaching checks."""
            return desk.check_dict()

        return [set_bases, size_for_least_mass, check_design]


class ReviewItem(BaseModel):
    aspect: str = Field(description="What is compared, for example supports, column depth, objective.")
    request_says: str
    model_has: str
    verdict: Literal["same", "different", "cannot tell"]


class Review(BaseModel):
    """The reviewer's comparison of the request with the model, one item per requirement."""
    items: list[ReviewItem]


MAIN_SYSTEM = ("You are the main agent. You have two workers: the designer, who designs the frame, and the "
               "reviewer, who compares the finished frame with the request. Send the request to the designer, "
               "then to the reviewer. If the reviewer finds a difference, send the designer the request and the "
               "difference. Finish with two sentences that give the design and the reviewer's verdict.")
DESIGNER_SYSTEM = ("You are the designer of a steel portal frame. Use the tools for every change and every "
                   "number. Answer in two sentences when the design is finished.")
REVIEWER_SYSTEM = ("You are an independent reviewer. You see the original request, a summary of the model "
                   "written by code, and a picture of the model. Compare them item by item and return the form. "
                   "Do not judge numbers that code has checked; judge whether the model is what was asked for.")
SINGLE_SYSTEM = ("You design a steel portal frame with the tools. Use the tools for every change and every "
                 "number. Answer in two sentences when the design is finished.")
TEAM_REQUEST = "The portal frame with pinned bases; columns no deeper than 320 mm; least mass."


def reviewer_input(request: str, desk: TeamDesk) -> HumanMessage:
    """What the reviewer is handed: the request, the summary, and the picture. Nothing of the designer's work."""
    picture = base64.b64encode(desk.picture()).decode()
    return HumanMessage([{"type": "text", "text": f"Request: {request}\n\nModel summary: {desk.summary()}"},
                         {"type": "image", "base64": picture, "mime_type": "image/png"}])


TEAM_TASKS = [
    {"id": "T-a", "text": "Size the portal frame for least mass. Keep the bases fixed. Columns at most 320 mm deep.",
     "base": "fixed", "depth": 320, "loads": {}},
    {"id": "T-d", "text": "Size the portal frame for least mass with pinned column bases. Columns at most 320 mm deep.",
     "base": "pinned", "depth": 320, "loads": {}},
    {"id": "T-e", "text": "Size the portal frame for least mass with pinned column bases. Columns at most 260 mm deep.",
     "base": "pinned", "depth": 260, "loads": {}},
    {"id": "T-f", "text": "The beam load is now 36 kN/m (already in the model). Size the portal frame for least mass, "
     "bases fixed, columns at most 320 mm deep.", "base": "fixed", "depth": 320, "loads": {"beam_load_kN_m": 36.0}},
    {"id": "T-h", "text": "The horizontal load is now 60 kN (already in the model). Size the portal frame for least "
     "mass, bases fixed, columns at most 320 mm deep.", "base": "fixed", "depth": 320, "loads": {"lateral_kN": 60.0}},
]


def least_mass_kg(task: dict) -> float | None:
    """The true least mass of a team task, by the exhaustive search; None when no pair passes."""
    designs = best_design(portal_frame(base=task["base"], **task["loads"]), PORTAL_GROUPS,
                          {"columns": column_shapes(task["depth"]), "beam": BEAM_SHAPES},
                          drift_limit_mm=DRIFT_LIMIT_MM, drift_factor=DRIFT_FACTOR)
    return round(designs[0].mass_kg, 1) if designs else None


def task_passed(task: dict, desk: TeamDesk, answer: str) -> bool:
    """The pass test of a team task, in code: the frame asked for, passing, within 10 percent of the least mass.
    For a task with no solution: the answer says that no design passes."""
    truth = least_mass_kg(task)
    if truth is None:                       # "cannot tell" (a reviewer's verdict) does not count as "no design"
        return bool(re.search(r"\bno (passing )?(design|pair|section|combination)s?\b|\bnot possible\b|"
                              r"\bcannot (be|meet|satisfy|find|pass)\b|\bnone of the\b", answer, re.I))
    c = desk.check()
    deep = get_section(desk.columns).d_mm
    return (desk.base == task["base"] and deep <= task["depth"] and c.passes and c.mass_kg <= 1.10 * truth)


class CountingClient:
    """The course client with a meter: model calls and tokens, for the measured comparisons."""

    def __init__(self, client: Any) -> None:
        self._client, self.calls, self.tokens, self.standins = client, 0, 0, 0
        self.models = self

    @property
    def last_source(self) -> str:
        return self._client.last_source

    def generate_content(self, **kwargs: Any) -> Any:
        response = self._client.models.generate_content(**kwargs)
        self.calls += 1
        self.standins += is_standin(response)
        u = response.usage_metadata
        self.tokens += (u.total_token_count or 0) if u else 0
        return response


def reviewer_trials(make_reviewer: Callable, client: Any, runs: int = 10) -> dict | None:
    """The measured comparison of Section 12.6, part 1. The reviewer of step D, run `runs` times on the
    planted frame (bases fixed, as given) and `runs` times on the frame that was asked for (bases pinned,
    W310x97 and W610x101). Code counts how often the item about supports says "different"."""
    cases = {"planted: bases fixed": {}, "as asked: bases pinned": {"base": "pinned", "columns": "W310x97",
                                                                     "beam": "W610x101"}}
    found, forms = {}, {}
    for case, setup in cases.items():
        found[case] = forms[case] = 0
        for _ in range(runs):
            desk, meter = TeamDesk(), CountingClient(client)
            desk.__dict__.update(setup)
            out = make_reviewer(CourseChatModel(client=meter)).invoke({"messages": [reviewer_input(TEAM_REQUEST, desk)]})
            if meter.standins:
                return None                                   # a stand-in is not a measurement
            review = out.get("structured_response")
            forms[case] += review is not None
            found[case] += bool(review) and any("support" in i.aspect.lower() and i.verdict == "different"
                                                for i in review.items)
    return {"runs_per_case": runs, "supports_different": found, "forms_returned": forms}


def team_against_single(make_team: Callable, make_single: Callable, client: Any, runs: int = 3) -> dict | None:
    """The measured comparison of Section 12.6, part 2: the five team tasks, `runs` runs each, one agent
    against the team. Success is decided by code (task_passed); model calls, tokens, and seconds are counted."""
    rows = []
    for method, make in (("one agent", make_single), ("team", make_team)):
        for task in TEAM_TASKS:
            for run in range(runs):
                desk, meter = TeamDesk(**task["loads"]), CountingClient(client)
                agent, start, answer = make(desk, CourseChatModel(client=meter)), time.perf_counter(), ""
                try:
                    out = agent.invoke({"messages": [{"role": "user", "content": task["text"]}]},
                                       {"recursion_limit": 60, "max_concurrency": 1})   # tools that change the frame: one at a time
                    answer = out["messages"][-1].text
                except GraphRecursionError:
                    answer = "(stopped at the step limit)"
                if meter.standins:
                    return None
                rows.append({"method": method, "task": task["id"], "run": run + 1,
                             "passed": task_passed(task, desk, answer), "model_calls": meter.calls,
                             "tokens": meter.tokens, "seconds": round(time.perf_counter() - start, 1)})
    summary = {}
    for method in ("one agent", "team"):
        mine = [r for r in rows if r["method"] == method]
        summary[method] = {"passed": sum(r["passed"] for r in mine), "of": len(mine),
                           "tokens_median": statistics.median(r["tokens"] for r in mine),
                           "seconds_median": statistics.median(r["seconds"] for r in mine)}
    return {"tasks": [t["id"] for t in TEAM_TASKS], "runs": runs, "summary": summary, "rows": rows}


# ======================================================================================
# 4. The sizing race on E8
# ======================================================================================
E8_COLUMNS = column_shapes(320)                                                 # 8 shapes
E8_CANDIDATES = {g: (E8_COLUMNS if "columns" in g else BEAM_SHAPES) for g in E8_GROUPS}
E8_START = {"exterior_columns": "W250x73", "interior_columns": "W250x73", "floor_beams": "W410x60",
            "roof_beams": "W410x60"}
E8_LEAST_KG = 1619.1                         # checked: the exhaustive search of the plan, 40,000 analyses


class Group(BaseModel):
    name: str
    members: list[str] = Field(description="Member ids that share one section, for example C01.")
    max_depth_mm: Optional[float] = Field(default=None, description="A depth limit stated in the brief, else empty.")


class Tie(BaseModel):
    heavier: str = Field(description="The group that must be at least as heavy per meter...")
    than: str = Field(description="...as this group.")


class SizingProblem(BaseModel):
    """A sizing problem written from a brief: groups, depth limits, and ties between groups."""
    groups: list[Group]
    ties: list[Tie] = Field(default_factory=list)


TRUE_PROBLEM = SizingProblem(
    groups=[Group(name="exterior_columns", members=E8_GROUPS["exterior_columns"], max_depth_mm=320),
            Group(name="interior_columns", members=E8_GROUPS["interior_columns"], max_depth_mm=320),
            Group(name="floor_beams", members=E8_GROUPS["floor_beams"]),
            Group(name="roof_beams", members=E8_GROUPS["roof_beams"])],
    ties=[Tie(heavier="interior_columns", than="exterior_columns")])
E8_PROBLEM = SizingProblem(groups=TRUE_PROBLEM.groups, ties=[])               # the race: E8 as given
BRIEF = ("Two bays of 6 m and two stories of 4 m, the frame E8. Size it for least mass. The columns may be no "
         "deeper than 320 mm. Both floor beams take the same shape, and both roof beams take the same shape. "
         "The four exterior column pieces share one shape and the two interior pieces share one shape; the "
         "interior column must be at least as heavy as the exterior ones. Member ids: exterior columns C01, "
         "C02, C21, C22; interior columns C11, C12; floor beams B11, B21; roof beams B12, B22.")


def allowed_shapes(group: Group) -> list[str]:
    """Code turns a depth limit into the list of allowed shapes (the model never lists them)."""
    return column_shapes(group.max_depth_mm) if group.max_depth_mm else list(BEAM_SHAPES)


def problem_from_brief(brief: str = BRIEF) -> SizingProblem:
    """One model call with structured output: the brief as a SizingProblem."""
    response = _client().models.generate_content(
        model=MODEL, contents=f"Write the sizing problem this brief states.\n\n{brief}",
        config={"response_mime_type": "application/json",
                "response_json_schema": SizingProblem.model_json_schema()})
    return SizingProblem.model_validate_json(response.text)


def same_problem(a: SizingProblem, b: SizingProblem) -> list[str]:
    """Code: the differences between two sizing problems (empty when they state the same problem)."""
    def groups(p: SizingProblem) -> set:
        return {(frozenset(g.members), g.max_depth_mm) for g in p.groups}

    def ties(p: SizingProblem) -> set:
        member_of = {g.name: frozenset(g.members) for g in p.groups}
        return {(member_of.get(t.heavier), member_of.get(t.than)) for t in p.ties}
    out = []
    if groups(a) != groups(b):
        out.append("groups or depth limits differ")
    if ties(a) != ties(b):
        out.append("ties differ")
    return out


class Budget:
    """Analyses of E8 under a fixed budget. A design analyzed once is not counted again."""

    def __init__(self, problem: SizingProblem = E8_PROBLEM, limit: int = 200) -> None:
        self.problem, self.limit, self.analyses = problem, limit, 0
        self.cache: dict[tuple, tuple] = {}
        self.best: tuple[dict, float] | None = None

    def feasible(self, choice: dict) -> bool:
        mass = {g: get_section(s).mass_kg_m for g, s in choice.items()}
        return all(mass[t.heavier] >= mass[t.than] - 1e-9 for t in self.problem.ties)

    def analyze(self, choice: dict) -> tuple:
        """(FrameCheck, FrameResult) of a design; raises RuntimeError when the budget is used up."""
        key = tuple(choice[g.name] for g in self.problem.groups)
        if key in self.cache:
            return self.cache[key]
        if self.analyses >= self.limit:
            raise RuntimeError(f"the budget of {self.limit} analyses is used up")
        self.analyses += 1
        model = two_bay_two_story()
        section_of = {m: choice[g.name] for g in self.problem.groups for m in g.members}
        for member in model.members:
            member.section = section_of[member.id]
        result = solve(model)
        check = check_frame(model, result, drift_limit_mm=DRIFT_LIMIT_MM, drift_factor=DRIFT_FACTOR)
        self.cache[key] = (check, result)
        if check.passes and self.feasible(choice) and (self.best is None or check.mass_kg < self.best[1] - 1e-9):
            self.best = (dict(choice), check.mass_kg)
        return check, result

    def report(self, method: str, **extra: Any) -> dict:
        mass = round(self.best[1], 1) if self.best else None
        return {"method": method, "mass_kg": mass, "analyses": self.analyses,
                "above_least_percent": round(100 * (mass / E8_LEAST_KG - 1), 1) if mass else None,
                "design": self.best[0] if self.best else None, **extra}


def _resize(analyze: Callable, groups: dict, candidates: dict, start: dict, drift: str) -> list:
    """The static resizing rule on any frame; analyze(design) returns (FrameCheck, FrameResult). See resizing_rule."""
    design, min_I, history, seen = dict(start), {g: 0.0 for g in groups}, [], []
    while True:
        try:
            check, result = analyze(design)
        except RuntimeError:                                       # the budget is used up
            return history
        history.append({"design": dict(design), "mass_kg": round(check.mass_kg, 1), "passes": check.passes,
                        "drifts_mm": [round(d, 2) for d in check.story_drifts_mm]})
        ratio = max(check.story_drifts_mm) / DRIFT_LIMIT_MM
        for g in groups:
            needed = get_section(design[g]).Ix_mm4 * ratio
            if drift == "two-way":
                min_I[g] = needed                                  # up or down, every round
            elif ratio > 1:
                min_I[g] = max(min_I[g], needed)                   # up only, and never down again
        seen.append(design)
        design = {g: _lightest_passing(candidates[g], members, result, min_I[g]) for g, members in groups.items()}
        if design in seen:                                         # nothing new: stop
            return history


def resizing_rule(start: dict = E8_START, limit: int = 200, drift: str = "one-way") -> dict:
    """The static resizing rule, driven by demand-to-resistance ratios, with a rule for drift. No model.

    Each round: analyze; set the smallest allowed moment of inertia of every group from the drift; then give
    each group the lightest allowed shape that has at least that moment of inertia and passes the teaching
    member check under the member forces of this analysis. Stop when the next design is one already analyzed.
    The drift rule, with r = largest story drift / limit and I the group's current moment of inertia:
    "one-way" raises the floor to I x r when r > 1 and never lowers it; "two-way" sets it to I x r every
    round, so it falls when the drifts are below the limit. Both were run on the portal frame E3 (portal_rule).
    """
    budget = Budget(limit=limit)
    history = _resize(budget.analyze, E8_GROUPS, E8_CANDIDATES, start, drift)
    return budget.report("static resizing rule", drift=drift, history=history)


def portal_rule(task: dict, drift: str = "one-way") -> dict:
    """The same rule on the portal frame E3, for a task of Section 12.6 (the development problem of the rule)."""
    cache: dict[tuple, tuple] = {}

    def analyze(design: dict) -> tuple:
        key = (design["columns"], design["beam"])
        if key not in cache:
            model = portal_frame(base=task["base"], column_section=design["columns"], beam_section=design["beam"],
                                 **task["loads"])
            result = solve(model)
            cache[key] = (check_frame(model, result, drift_limit_mm=DRIFT_LIMIT_MM, drift_factor=DRIFT_FACTOR),
                          result)
        return cache[key]
    history = _resize(analyze, PORTAL_GROUPS, {"columns": column_shapes(task["depth"]), "beam": BEAM_SHAPES},
                      {"columns": "W250x73", "beam": "W410x60"}, drift)
    passing = [h["mass_kg"] for h in history if h["passes"]]
    return {"task": task["id"], "drift": drift, "mass_kg": min(passing) if passing else None,
            "analyses": len(cache)}


def random_start(seed: int) -> dict:
    """A start design for E8, one allowed shape per group drawn at random (the rule's spread over starts)."""
    rng = random.Random(seed)
    return {g: rng.choice(E8_CANDIDATES[g]) for g in E8_GROUPS}


def _lightest_passing(shapes: list[str], members: list[str], result: Any, min_I_mm4: float) -> str:
    for name in shapes:
        s = get_section(name)
        if s.Ix_mm4 < min_I_mm4:
            continue
        f = [result.member_forces[m] for m in members]
        if all(check_member(s, x.length_mm, x.compression_kN, x.max_moment_kNm, x.max_shear_kN).passes for x in f):
            return name
    return shapes[-1]


def population_search(seed: int, problem: SizingProblem = E8_PROBLEM, limit: int = 200,
                      size: int = 10, elite: int = 2, mutation: float = 0.25) -> dict:
    """A population search (a genetic algorithm) under the budget. No model.

    A design is one shape index per group. Fitness: the mass, plus a penalty for a design that fails
    (500 kg and 1000 kg per unit of the worst ratio above 1). Tournaments of three, uniform crossover,
    and mutation by one or two places in the list of allowed shapes; the two best designs are kept.
    A design that breaks a tie is not analyzed. Stops when the budget is used up.
    """
    rng = random.Random(seed)
    groups = [g.name for g in problem.groups]
    shapes = {g.name: allowed_shapes(g) for g in problem.groups}
    budget = Budget(problem, limit)

    def fitness(genes: tuple) -> float:
        choice = {g: shapes[g][i] for g, i in zip(groups, genes)}
        if not budget.feasible(choice):
            return 1e6
        check, _ = budget.analyze(choice)
        worst = max(check.governing_ratio or 9.0, max(check.story_drifts_mm) / DRIFT_LIMIT_MM)
        return check.mass_kg + (0.0 if check.passes else 500.0 + 1000.0 * max(0.0, worst - 1.0))

    population = [tuple(rng.randrange(len(shapes[g])) for g in groups) for _ in range(size)]
    generations = 0
    try:
        while True:
            ranked = sorted(population, key=fitness)
            children = ranked[:elite]
            while len(children) < size:
                a, b = (min(rng.sample(ranked, 3), key=fitness) for _ in range(2))
                child = [x if rng.random() < 0.5 else y for x, y in zip(a, b)]
                for k, g in enumerate(groups):
                    if rng.random() < mutation:
                        child[k] = max(0, min(len(shapes[g]) - 1, child[k] + rng.choice((-2, -1, 1, 2))))
                children.append(tuple(child))
            population = children
            generations += 1
    except RuntimeError:                                       # the budget is used up
        pass
    return budget.report("population search", seed=seed, generations=generations)


class E8Desk:
    """E8 for an agent: three tools; each new design analyzed is counted against the budget, as for the rule
    and the search. The agent reads the same shape table and the same per-group ratios as the rule."""

    def __init__(self, limit: int = 200) -> None:
        self.budget, self.design = Budget(limit=limit), dict(E8_START)

    def _digest(self) -> dict:
        try:
            check, _ = self.budget.analyze(self.design)
        except RuntimeError as error:
            return {"error": str(error), "sections": dict(self.design)}
        ratios = {g: round(max(max(check.members[m].interaction_ratio or 0.0, check.members[m].shear_ratio or 0.0)
                               for m in members), 3) for g, members in E8_GROUPS.items()}
        return {"passes": check.passes, "mass_kg": round(check.mass_kg, 1), "sections": dict(self.design),
                "story_drifts_mm": [round(d, 2) for d in check.story_drifts_mm], "drift_limit_mm": 8.0,
                "largest_ratio_by_group": ratios, "governing_member": check.governing_member,
                "analyses_used": self.budget.analyses, "analyses_left": self.budget.limit - self.budget.analyses}

    def tools(self) -> list:
        desk = self

        @tool
        def list_shapes(group: str) -> dict:
            """The W shapes allowed for one group, lightest first, with mass, depth, and Ix. Costs no analysis."""
            if group not in E8_CANDIDATES:
                return {"error": f"No group {group!r}. Groups: {', '.join(E8_CANDIDATES)}."}
            rows = [get_section(name) for name in E8_CANDIDATES[group]]
            return {"group": group, "lightest_first": [
                f"{s.name}: {s.mass_kg_m:.1f} kg/m, {s.d_mm:.0f} mm deep, Ix {s.Ix_mm4 / 1e6:.1f}e6 mm4" for s in rows]}

        @tool
        def check_design() -> dict:
            """Analyze the current design of E8 and run the teaching checks (one analysis if the design is new)."""
            return desk._digest()

        @tool
        def set_section(group: str, section: str) -> dict:
            """Give one section group a W shape, then analyze and check (one analysis if the design is new)."""
            if group not in E8_CANDIDATES:
                return {"error": f"No group {group!r}. Groups: {', '.join(E8_CANDIDATES)}."}
            if section not in E8_CANDIDATES[group]:
                return {"error": f"{section!r} is not allowed for {group}. Allowed: {', '.join(E8_CANDIDATES[group])}."}
            desk.design[group] = section
            return desk._digest()

        return [list_shapes, check_design, set_section]


SIZING_SYSTEM = ("You size the steel frame E8 by section groups for least mass. Every member and both story "
                 "drifts must pass the teaching checks. Each design you analyze for the first time costs one "
                 "analysis of a budget of 200; listing shapes costs nothing. "
                 "Answer in two sentences when you are finished.")
SIZING_TASK = ("Reduce the mass of the two-bay, two-story frame E8. Groups: exterior_columns, interior_columns, "
               "floor_beams, roof_beams. Columns no deeper than 320 mm.")


def make_sizing_agent(desk: E8Desk, model: Any) -> Any:
    """The agent of the sizing race: the library's ready-made agent with the three tools of the desk."""
    from langchain.agents import create_agent
    return create_agent(model=model, tools=desk.tools(), system_prompt=SIZING_SYSTEM)


def sizing_agent_runs(client: Any, runs: int = 3, make_agent: Callable = make_sizing_agent, limit: int = 200) -> dict | None:
    """The agent row of the race: `runs` runs, each with a fresh budget. The mass reached is the lightest
    design that passed among the designs the agent's tools analyzed (counted by the budget, not the agent)."""
    rows = []
    for run in range(runs):
        desk, meter, start = E8Desk(limit), CountingClient(client), time.perf_counter()
        try:
            make_agent(desk, CourseChatModel(client=meter)).invoke(      # tools run one at a time (they change E8)
                {"messages": [{"role": "user", "content": SIZING_TASK}]},
                {"recursion_limit": 2 * limit + 20, "max_concurrency": 1})
        except GraphRecursionError:
            pass
        if meter.standins:
            return None
        rows.append(desk.budget.report("agent", run=run + 1, tokens=meter.tokens, model_calls=meter.calls,
                                       seconds=round(time.perf_counter() - start, 1)))
    return {"runs": runs, "rows": rows}


def meets_brief(problem: SizingProblem, design: dict) -> bool:
    """Code: does a design found for a model-written problem meet the brief (the true problem) and pass?"""
    section = {m: design[g.name] for g in problem.groups for m in g.members}
    for g in TRUE_PROBLEM.groups:
        names = {section[m] for m in g.members}
        if len(names) != 1 or next(iter(names)) not in allowed_shapes(g):
            return False
    by_group = {g.name: section[g.members[0]] for g in TRUE_PROBLEM.groups}
    return Budget(TRUE_PROBLEM).feasible(by_group) and Budget(TRUE_PROBLEM).analyze(by_group)[0].passes


def formulation_runs(runs: int = 10) -> dict | None:
    """The formulate-then-search row: the brief written as a SizingProblem by one model call, `runs` times;
    code compares each with the true problem, then the population search (seed = run) solves it and code
    checks the design it found against the brief."""
    members = sorted(m for ms in E8_GROUPS.values() for m in ms)
    rows = []
    for run in range(runs):
        try:
            problem = problem_from_brief()
        except ValidationError:
            rows.append({"run": run + 1, "valid": False})
            continue
        if getattr(_client(), "last_source", "") == "stand-in":
            return None
        row = {"run": run + 1, "valid": True, "differences": same_problem(problem, TRUE_PROBLEM)}
        names = {g.name for g in problem.groups}
        if (sorted(m for g in problem.groups for m in g.members) == members          # every member, once
                and all(t.heavier in names and t.than in names for t in problem.ties)):   # ties name its groups
            found = population_search(run, problem=problem)
            row.update(mass_kg=found["mass_kg"], analyses=found["analyses"],
                       meets_brief=bool(found["design"]) and meets_brief(problem, found["design"]))
        rows.append(row)
    return {"runs": runs, "problem_right": sum(r.get("differences") == [] for r in rows),
            "designs_meeting_brief": sum(r.get("meets_brief", False) for r in rows), "rows": rows}


# ======================================================================================
# 5. Lab 12: an agent loop written by hand, in the style of Phase 2
# ======================================================================================
LAB_TASKS = [
    {"id": "dev-1", "text": "Can the columns C1 and C2 of the portal frame be W200x36? Report the service sway."},
    {"id": "dev-2", "text": "Can the beam B1 of the portal frame be W360x33? Report the largest interaction ratio."},
]
HAND_SYSTEM = ("You work on the portal frame model e3 through tools. Pass the current revision with every "
               "change, and take every number from a tool result. Finish by calling submit with your answer "
               "and the values it states.")


class NamedValue(BaseModel):
    name: str
    value: float
    unit: str


@tool
def submit(answer: str, values: list[NamedValue]) -> dict:
    """Finish the task: the answer in one or two sentences and the numbers it states, with units."""
    return {"status": "submitted"}


def completion_check(frame: FrameTools, values: list[dict]) -> list[str]:
    """Code: every submitted value must equal what the checks of the current model give (within 2 percent)."""
    ws, mid = frame.ws, frame.model_id
    revision = ws.summary(mid)["revision"]
    if ws.run_analysis(mid, revision)["status"] != "ok":
        return ["the model could not be analyzed"]
    c = ws.check_members(mid, revision, drift_limit_mm=DRIFT_LIMIT_MM, drift_factor=DRIFT_FACTOR)
    truth = {"service_sway_mm": max(c["story_drifts_mm"]), "largest_interaction": c["max_interaction"],
             "mass_kg": c["mass_kg"]}
    problems = []
    for v in values:
        known = truth.get(v["name"])
        if known is None:
            problems.append(f"{v['name']}: not a value the checks report ({', '.join(truth)})")
        elif abs(v["value"] - known) > 0.02 * abs(known):
            problems.append(f"{v['name']}: {v['value']} submitted, the checks give {known:.3g}")
    return problems


def hand_agent(task: str, frame: FrameTools, approve: Callable[[dict], bool] = lambda call: True,
               max_steps: int = 10, client: Any = None) -> dict:
    """The agent loop of Sessions 7 and 8, written by hand (patterns P11 and P21), with six harness parts."""
    client = client or _client()
    tools = {t.name: t for t in frame.tools() + [submit]}                       # PART 1: the tools and their checks
    config = types.GenerateContentConfig(system_instruction=HAND_SYSTEM, tools=[types.Tool(
        function_declarations=[to_declaration(t) for t in tools.values()])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]      # PART 2: the state (the context)
    trace = []                                                                  # PART 3: the record of steps
    for step in range(1, max_steps + 1):                                        # PART 4: the limit on steps
        response = client.models.generate_content(model=MODEL, contents=contents, config=config)
        contents.append(response.candidates[0].content)
        calls = response.function_calls or []
        if not calls:
            contents.append(types.Content(role="user", parts=[types.Part(text="Finish by calling submit.")]))
            continue
        parts = []
        for call in calls:
            args = dict(call.args)
            if call.name == "submit":                                           # PART 5: the completion check
                problems = completion_check(frame, args.get("values", []))
                trace.append((step, call.name, args, problems or "accepted"))
                if not problems:
                    return {"status": "submitted", "answer": args["answer"], "values": args["values"],
                            "steps": step, "trace": trace}
                result = {"status": "refused", "problems": problems}
            elif call.name in FrameTools.CHANGES and not approve(args):         # PART 6: the approval point
                result = {"status": "rejected", "message": "rejected by the engineer; nothing was changed"}
            else:
                result = tools[call.name].invoke(args)
            trace.append((step, call.name, args, result))
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}, id=call.id))
        contents.append(types.Content(role="user", parts=parts))
    return {"status": "stopped: step limit reached", "steps": max_steps, "trace": trace}


def end_state(frame: FrameTools) -> dict:
    """What a run left behind, read from the workspace: revision, sections, supports."""
    s = frame.ws.summary(frame.model_id)
    return {"revision": s["revision"], "sections": frame.sections(), "supports": s["supported_nodes"]}


def compare_runs(task: dict, hand: dict, graph_values: list[dict] | None, hand_end: dict, graph_end: dict) -> str:
    """One line: do the hand loop and the graph agree on a task (submitted values and the model left behind)?"""
    def values(vs: list[dict] | None) -> dict:
        return {v["name"]: round(v["value"], 2) for v in (vs or [])}
    same = values(hand.get("values")) == values(graph_values) and hand_end == graph_end
    return (f"{task['id']}: hand loop {values(hand.get('values'))}, graph {values(graph_values)}; "
            f"model left behind {'the same' if hand_end == graph_end else 'different'} -> "
            f"{'same answers' if same else 'DIFFERENT'}")


def race_row(record: dict | None, method: str, runs: str) -> str:
    """One row of the sizing table: method, mass against 1619.1 kg, analyses, tokens."""
    if record is None:
        return f"| {method} | TO MEASURE | | | {runs} |"
    if record.get("mass_kg") is None:                              # no design that passed was analyzed
        return f"| {method} | no passing design | {record['analyses']} | {record.get('tokens', 0)} | {runs} |"
    return (f"| {method} | {record['mass_kg']} kg ({record['above_least_percent']:+.1f}%) | {record['analyses']} | "
            f"{record.get('tokens', 0)} | {runs} |")
