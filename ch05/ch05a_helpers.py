"""Code that notebook 5a (Session 7) and Lab 7 need and that is not the point of the lesson.

The tools the model may ask for (thin wrappers around cekit, with short
results and errors written as instructions), their function declarations, the
portal frame with five tools around it, a trace table, a character count of
the context, a scripted client that tests a student's loop with no model, and
the small helpers of the comparison with a fixed program. Everything here is
ordinary Python; nothing in this file calls a language model.
"""
from __future__ import annotations

import json
import re
import time

from google.genai import types

from cekit import agent_tasks, steel
from cekit.errors import CekitError
from cekit.frame2d import FrameModel, Support, check_frame, portal_frame, solve
from cekit.replay import MissingReplyError
from cekit.sections import get_section
from cekit.sections import list_sections as _list_sections

SYSTEM = ("You help a structural engineer. Use the tools for every number; do not compute or recall "
          "section properties yourself. When the tools have answered the request, reply in two or three "
          "sentences and quote the tool's numbers with their units.")


# ---- declarations ------------------------------------------------------------------
def decl(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    """A function declaration: the description of one tool that is sent to the model."""
    properties = properties or {}
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties) if required is None else required}}


def make_config(declarations: list[dict], system: str = SYSTEM) -> types.GenerateContentConfig:
    """The settings of every call of a loop: instructions, the tools, thinking level medium (pattern P11)."""
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=declarations)],
        thinking_config=types.ThinkingConfig(thinking_level="medium"))


def _section(name: str):
    try:
        return get_section(name)
    except KeyError as err:                      # the message of cekit already names the closest shapes
        raise ValueError(err.args[0]) from None


# ---- the calculator of the first tool example ---------------------------------------------------------
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


_NUMBERS = {"a": {"type": "number", "description": "First number."},
            "b": {"type": "number", "description": "Second number."}}
ADD_DECL = decl("add", "Add two numbers and return the sum.", _NUMBERS)
MULTIPLY_DECL = decl("multiply", "Multiply two numbers and return the product.", _NUMBERS)


# ---- the beam tools ------------------------------------------------------------------
def check_beam(section: str, span_m: float, wf_kN_m: float, w_live_kN_m: float) -> dict:
    """Tool: the teaching check of one W shape as a floor beam, as a short record with units in the names."""
    c = steel.check_beam(_section(section), span_m, wf_kN_m, w_live_kN_m)
    return {"section": c.section, "mass_kg_m": round(c.mass_kg_m, 1), "passes": c.passes,
            "governing": c.governing, "Mf_kNm": round(c.Mf_kNm, 1), "Mr_kNm": round(c.Mr_kNm, 1),
            "deflection_mm": round(c.deflection_mm, 1), "deflection_limit_mm": round(c.deflection_limit_mm, 1)}


def list_sections(max_depth_mm: float | None = None) -> dict:
    """Tool: the W shapes of the course table, lightest first, already filtered by depth."""
    shapes = _list_sections("mass", max_depth_mm=max_depth_mm)
    return {"count": len(shapes),
            "lightest_first": [f"{s.name} ({s.mass_kg_m:.1f} kg/m, {s.d_mm:.0f} mm deep)" for s in shapes]}


def line_loads(dead_kPa: float, live_kPa: float, spacing_m: float, self_weight_kN_m: float = 0.0) -> dict:
    """Tool: area loads and a spacing into line loads (dead, live, factored 1.25 D + 1.5 L), in kN/m."""
    w = steel.line_loads(dead_kPa, live_kPa, spacing_m, self_weight_kN_m)
    return {"w_dead_kN_m": round(w.w_dead_kN_m, 2), "w_live_kN_m": round(w.w_live_kN_m, 2),
            "wf_kN_m": round(w.w_factored_kN_m, 2)}


def beam_reaction(span_m: float, wf_kN_m: float) -> dict:
    """Tool: the factored end reaction of a simply supported beam under uniform load."""
    return {"reaction_kN": round(steel.beam_demand(span_m, wf_kN_m)["Vf_kN"], 1)}


def check_column(section: str, Cf_kN: float, length_m: float) -> dict:
    """Tool: the teaching check of one W shape as a pin-ended column under axial load."""
    c = steel.check_column(_section(section), Cf_kN, length_m * 1000)
    return {"section": c.section, "mass_kg_m": round(c.mass_kg_m, 1), "passes": c.passes,
            "Cf_kN": round(c.Cf_kN, 1), "Cr_kN": round(c.Cr_kN, 1)}


_SECTION = {"type": "string", "description": "W shape name, for example W410x46."}
CHECK_BEAM_DECL = decl(
    "check_beam",
    "Check one W shape as a simply supported floor beam. Use it after choosing a candidate section.",
    {"section": _SECTION,
     "span_m": {"type": "number", "description": "Span in meters."},
     "wf_kN_m": {"type": "number", "description": "Factored uniform load in kN/m."},
     "w_live_kN_m": {"type": "number", "description": "Unfactored live load in kN/m."}})
LIST_SECTIONS_DECL = decl(
    "list_sections",
    "List the W shapes of the course table, lightest first, with mass and depth. "
    "Give max_depth_mm to get only the shapes that are not deeper than a limit.",
    {"max_depth_mm": {"type": "number", "description": "Largest allowed section depth in mm. Leave out for all shapes."}},
    required=[])
LINE_LOADS_DECL = decl(
    "line_loads",
    "Turn area loads and a beam spacing into line loads on one beam: dead, live, and factored (1.25 D + 1.5 L).",
    {"dead_kPa": {"type": "number", "description": "Dead load in kPa."},
     "live_kPa": {"type": "number", "description": "Live load in kPa."},
     "spacing_m": {"type": "number", "description": "Beam spacing in meters."},
     "self_weight_kN_m": {"type": "number", "description": "Self weight of the beam in kN/m, if stated."}},
    required=["dead_kPa", "live_kPa", "spacing_m"])
BEAM_REACTION_DECL = decl(
    "beam_reaction", "Factored end reaction of a simply supported beam under a uniform load.",
    {"span_m": {"type": "number", "description": "Span in meters."},
     "wf_kN_m": {"type": "number", "description": "Factored uniform load in kN/m."}})
CHECK_COLUMN_DECL = decl(
    "check_column",
    "Check one W shape as a pin-ended column under a factored axial load. Use it after choosing a candidate.",
    {"section": _SECTION,
     "Cf_kN": {"type": "number", "description": "Factored axial compression in kN."},
     "length_m": {"type": "number", "description": "Column length in meters (pinned at both ends)."}})

BEAM_FUNCTIONS = {"check_beam": check_beam, "list_sections": list_sections}
BEAM_DECLS = [CHECK_BEAM_DECL, LIST_SECTIONS_DECL]
CHAIN_FUNCTIONS = {**BEAM_FUNCTIONS, "line_loads": line_loads, "beam_reaction": beam_reaction,
                   "check_column": check_column, "multiply": multiply}
CHAIN_DECLS = [*BEAM_DECLS, LINE_LOADS_DECL, BEAM_REACTION_DECL, CHECK_COLUMN_DECL, MULTIPLY_DECL]


# ---- weak versions of the same tools ---------------------------------
WEAK_CHECK_BEAM_DECL = decl(
    "cb", "Beam check.",
    {"s": {"type": "string"}, "L": {"type": "number"}, "w1": {"type": "number"}, "w2": {"type": "number"}})


def check_beam_long(section: str, span_m: float, wf_kN_m: float, w_live_kN_m: float) -> dict:
    """The weak version of rule 3: everything the check holds, 20 fields, at full precision."""
    return steel.check_beam(_section(section), span_m, wf_kN_m, w_live_kN_m).as_dict()


def list_sections_all() -> dict:
    """The weak version of rule 3: all 27 rows with all 16 columns, in file order, for the model to sort."""
    return {"sections": [s.as_dict() for s in _list_sections("name")]}


WEAK_LIST_DECL = decl("ls", "Sections.")
WEAK_FUNCTIONS = {"cb": lambda s, L, w1, w2: check_beam_long(s, L, w1, w2), "ls": list_sections_all}
WEAK_DECLS = [WEAK_CHECK_BEAM_DECL, WEAK_LIST_DECL]


def check_beam_bare_error(section: str, span_m: float, wf_kN_m: float, w_live_kN_m: float) -> dict:
    """The weak version of rule 4: the same check, but a failure says only "error"."""
    try:
        return check_beam(section, span_m, wf_kN_m, w_live_kN_m)
    except (ValueError, CekitError):
        raise ValueError("error") from None


# ---- the portal frame with five tools around it -----------------------------------------
class FrameTools:
    """The portal frame E3 and five small tools. Two of them change the model; three only read."""
    DRIFT_LIMIT_MM, DRIFT_FACTOR = 8.0, 0.625            # story height / 500; service load 25 of 40 kN
    CHANGES = ("set_section", "set_support")             # rule 6: the tools that change the model

    def __init__(self, **frame) -> None:
        self.model: FrameModel = portal_frame(**frame)
        self.result = None

    def get_summary(self) -> dict:
        m = self.model
        return {"columns": m.members[0].section, "beam": m.members[1].section,
                "bases": "fixed" if m.supports[0].rz else "pinned",
                "loads": "40 kN horizontal at the beam level and 24 kN/m on the beam (factored)",
                "analysis_is_current": self.result is not None}

    def set_support(self, base: str) -> dict:
        if base not in ("fixed", "pinned"):
            raise ValueError(f"Unknown base condition {base!r}. Use 'fixed' or 'pinned'.")
        self.model.supports = [Support(node=s.node, ux=True, uy=True, rz=(base == "fixed"))
                               for s in self.model.supports]
        self.result = None
        return {"bases": base, "note": "the model changed; run the analysis again"}

    def set_section(self, group: str, section: str) -> dict:
        if group not in ("columns", "beam"):
            raise ValueError(f"Unknown group {group!r}. Use 'columns' or 'beam'.")
        name = _section(section).name
        for member in self.model.members:
            if (group == "columns") == member.id.startswith("C"):
                member.section = name
        self.result = None
        return {group: name, "note": "the model changed; run the analysis again"}

    def run_analysis(self) -> dict:
        self.result = solve(self.model)
        sway = self.result.displacements["N2"].ux_mm
        return {"sway_factored_mm": round(sway, 2), "sway_service_mm": round(sway * self.DRIFT_FACTOR, 2)}

    def check_members(self) -> dict:
        if self.result is None:
            raise ValueError("No current analysis: the model changed since the last run. Call run_analysis first.")
        c = check_frame(self.model, self.result, self.DRIFT_LIMIT_MM, self.DRIFT_FACTOR)
        return {"passes_teaching_checks": c.passes, "largest_interaction": round(c.max_interaction, 3),
                "governing_member": c.governing_member, "service_sway_mm": round(max(c.story_drifts_mm), 2),
                "sway_limit_mm": self.DRIFT_LIMIT_MM, "mass_kg": round(c.mass_kg, 1)}

    def functions(self) -> dict:
        names = ("get_summary", "set_section", "set_support", "run_analysis", "check_members")
        return {**{name: getattr(self, name) for name in names}, "list_sections": list_sections}


FRAME_DECLS = [
    decl("get_summary", "Read the current frame: sections, base condition, loads, and whether the analysis is current."),
    decl("set_section", "Change the section of both columns or of the beam. This changes the model.",
         {"group": {"type": "string", "enum": ["columns", "beam"]}, "section": _SECTION}),
    decl("set_support", "Set both column bases to fixed or pinned. This changes the model.",
         {"base": {"type": "string", "enum": ["fixed", "pinned"]}}),
    decl("run_analysis", "Analyze the current frame. Returns the sway at the beam level in mm, factored and service."),
    decl("check_members", "Teaching member checks and the service sway against the 8 mm limit. "
                          "Use it after run_analysis."),
    LIST_SECTIONS_DECL,
]


# ---- reading a trace ---------------------------------------------------------------------
def _short(value, width: int) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= width else text[: width - 3] + "..."


def show_trace(trace: list[dict], source: str = "", width: int = 78) -> None:
    """Print a trace as a table: step, tool, arguments, key result, and the tokens sent in that step.

    The token count is the service's own count of the context of that API call.
    When the reply was a stand-in there is no such count, and the column says so.
    """
    standin = source == "stand-in"
    print(f"{'step':>4s}  {'tool':14s} {'arguments':34s} {'tokens in':>10s}  result")
    for row in trace:
        tokens = "Not measured yet" if standin or row.get("tokens_in") is None else str(row["tokens_in"])
        print(f"{row['step']:4d}  {row['tool']:14s} {_short(row['args'], 34):34s} {tokens:>10s}  "
              f"{_short(row['result'], width)}")
    steps = max((row["step"] for row in trace), default=0)
    print(f"{len(trace)} tool calls in {steps} steps, then one more API call for the answer in words")


def context_chars(task: str, trace: list[dict], declarations: list[dict], system: str = SYSTEM) -> list[dict]:
    """The size of the context in characters, counted by code, as it is sent in each API call.

    Call k carries the instructions, the tool descriptions, the request, and
    every tool call and result of the steps before k. Characters, not tokens:
    the service counts tokens, about 4 characters each as a rule of thumb.
    """
    fixed = {"instructions": len(system), "tool descriptions": len(json.dumps(declarations)), "request": len(task)}
    rows, calls, results = [], 0, 0
    last = max((row["step"] for row in trace), default=0)
    for k in range(1, last + 2):
        rows.append({"api_call": k, **fixed, "tool calls so far": calls, "tool results so far": results,
                     "total": sum(fixed.values()) + calls + results})
        for row in trace:
            if row["step"] == k:
                calls += len(json.dumps({"name": row["tool"], "args": row["args"]}))
                results += len(json.dumps(row["result"]))
    return rows


class Meter:
    """Count the API calls, tokens, and seconds of everything run inside a `with` block.

        with Meter(client) as m:
            answer = run_agent(...)
        print(m.calls, m.tokens_in, m.tokens_out, m.seconds)
    """

    def __init__(self, client) -> None:
        self.client, self.calls, self.tokens_in, self.tokens_out, self.seconds = client, 0, 0, 0, 0.0

    def __enter__(self) -> "Meter":
        models, self._start = self.client.models, time.perf_counter()
        original = models.generate_content

        def counted(**kwargs):
            response = original(**kwargs)
            usage = response.usage_metadata
            self.calls += 1
            self.tokens_in += (usage.prompt_token_count or 0) if usage else 0
            self.tokens_out += ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0
            return response
        models.generate_content = counted
        return self

    def __exit__(self, *error) -> None:
        del self.client.models.generate_content          # back to the client's own method
        self.seconds = time.perf_counter() - self._start


# ---- a scripted client: testing a loop with no model ---------------------------------------
def _reply(spec: dict, k: int) -> types.GenerateContentResponse:
    if "calls" in spec:
        parts = [{"function_call": {"name": c["name"], "args": c.get("args", {}), "id": f"test-{k}-{i}"}}
                 for i, c in enumerate(spec["calls"])]
    else:
        parts = [{"text": spec["text"]}]
    return types.GenerateContentResponse.model_validate({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finish_reason": "STOP"}],
        "usage_metadata": {"prompt_token_count": 0, "candidates_token_count": 0, "total_token_count": 0}})


class ScriptedClient:
    """Stands where the client stands and replies from a script. It keeps what it was sent."""

    def __init__(self, script: list[dict], repeat_last: bool = False) -> None:
        self.script, self.repeat_last = script, repeat_last
        self.requests: list[list] = []
        self.replies: list = []
        self.models = self
        self.verbose, self.last_source = False, "test"

    def generate_content(self, *, model, contents, config=None):
        k = len(self.requests)
        self.requests.append(list(contents))
        if k >= len(self.script) and not self.repeat_last:
            raise AssertionError("the loop called the model again after its final answer")
        reply = _reply(self.script[min(k, len(self.script) - 1)], k)
        self.replies.append(reply)
        return reply


def _run_scripted(run_agent, script, functions, repeat_last=False, **kwargs):
    """Run a loop with the notebook's `client` replaced by a scripted one for the duration of the test."""
    space = run_agent.__globals__
    scripted, real = ScriptedClient(script, repeat_last), space.get("client")
    space["client"] = scripted
    try:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            answer = run_agent("test task", functions, make_config([ADD_DECL, MULTIPLY_DECL]), **kwargs)
    finally:
        space["client"] = real
    return answer, scripted


def check_loop(run_agent) -> bool:
    """Five tests of an agent loop, run with a scripted client and no model. Prints one line per test."""
    def boom(a, b):
        raise ValueError("b must not be zero")
    functions = {"add": add, "multiply": multiply, "divide": boom}
    lines = []

    def test(name: str, fn) -> None:
        try:
            problem = fn()
        except NotImplementedError as todo:
            problem = f"not done yet ({todo})"
        except Exception as err:                       # a failing loop must not stop the notebook
            problem = f"{type(err).__name__}: {err}"
        lines.append((name, problem))

    def ends_on_words():
        answer, c = _run_scripted(run_agent, [{"calls": [{"name": "add", "args": {"a": 2, "b": 3}}]},
                                              {"text": "The sum is 5."}], functions)
        if answer != "The sum is 5.":
            return f"expected the model's final text, got {answer!r}"
        return "" if len(c.requests) == 2 else f"expected 2 API calls, counted {len(c.requests)}"

    def whole_reply_goes_back():
        _, c = _run_scripted(run_agent, [{"calls": [{"name": "add", "args": {"a": 2, "b": 3}}]},
                                         {"text": "done"}], functions)
        sent = c.requests[1]
        if [getattr(m, "role", None) for m in sent] != ["user", "model", "user"]:
            return "the second call must carry three messages with the roles user, model, user"
        if sent[1] is not c.replies[0].candidates[0].content:
            return "append response.candidates[0].content itself; do not rebuild the model's message"
        part = sent[2].parts[0].function_response
        if part is None or part.id != "test-0-0" or part.response != {"result": 5}:
            return "the tool result must be a function response with the call's id and {'result': ...}"
        return ""

    def several_calls():
        _, c = _run_scripted(run_agent, [{"calls": [{"name": "add", "args": {"a": 1, "b": 1}},
                                                    {"name": "multiply", "args": {"a": 3, "b": 4}}]},
                                         {"text": "done"}], functions)
        parts = c.requests[1][2].parts
        got = [p.function_response.response for p in parts if p.function_response]
        return "" if got == [{"result": 2}, {"result": 12}] else "two calls in one reply need two results in one user message"

    def error_is_a_result():
        answer, c = _run_scripted(run_agent, [{"calls": [{"name": "divide", "args": {"a": 1, "b": 0}}]},
                                              {"calls": [{"name": "no_such_tool", "args": {}}]},
                                              {"text": "recovered"}], functions)
        first = c.requests[1][2].parts[0].function_response.response["result"]
        if not (isinstance(first, dict) and "b must not be zero" in str(first.get("error", ""))):
            return "a tool that raises must come back as {'error': <the message>}"
        return "" if answer == "recovered" else "an unknown tool name must also come back as an error result"

    def step_limit():
        answer, c = _run_scripted(run_agent, [{"calls": [{"name": "add", "args": {"a": 1, "b": 1}}]}],
                                  functions, repeat_last=True, max_steps=4)
        if len(c.requests) != 4:
            return f"with max_steps=4 the loop must make 4 API calls; it made {len(c.requests)}"
        return "" if "step limit" in str(answer) else "at the limit, return a string that says 'step limit'"

    for name, fn in (("ends when the model answers in words", ends_on_words),
                     ("the model's whole reply and the result go back", whole_reply_goes_back),
                     ("several calls in one reply", several_calls),
                     ("an error is also a result", error_is_a_result),
                     ("the step limit stops the loop", step_limit)):
        test(name, fn)
    if all(problem.startswith("not done yet") for _, problem in lines):
        print(f"  {lines[0][1]}: {len(lines)} tests are waiting")
        return False
    for name, problem in lines:
        print(f"  {'ok  ' if not problem else 'FAIL'}  {name}" + (f": {problem}" if problem else ""))
    return not any(problem for _, problem in lines)


def check_declaration(declaration, name: str = "multiply") -> bool:
    """Lab 7, step 1: is this a usable function declaration for a tool with the numbers a and b?"""
    if declaration is None:
        print("  not done yet: write the declaration")
        return False
    problems = []
    if declaration.get("name") != name:
        problems.append(f"the name must be {name!r}, the key of the function in FUNCTIONS")
    if len(str(declaration.get("description", "")).split()) < 3:
        problems.append("the description should say in a few words what the tool does")
    parameters = declaration.get("parameters", {})
    if parameters.get("type") != "object" or set(parameters.get("properties", {})) != {"a", "b"}:
        problems.append("parameters must be an object with the properties a and b")
    elif any(p.get("type") != "number" for p in parameters["properties"].values()):
        problems.append("a and b must have the type number")
    if sorted(parameters.get("required", [])) != ["a", "b"]:
        problems.append("a and b must both be required")
    try:
        types.Tool(function_declarations=[declaration])
    except Exception as err:
        problems.append(f"the kit does not accept it: {err}")
    for problem in problems:
        print("  FAIL ", problem)
    if not problems:
        print("  ok    the declaration has a name, a purpose, and two required numbers")
    return not problems


def check_one_round(one_round) -> bool:
    """Lab 7, step 1: test one tool round with a scripted client and no model."""
    space = one_round.__globals__
    scripted, real = ScriptedClient([{"text": "The product is 7006652."}]), space.get("client")
    first = _reply({"calls": [{"name": "multiply", "args": {"a": 1234, "b": 5678}}]}, 0)
    contents = [types.Content(role="user", parts=[types.Part(text="test")])]
    space["client"] = scripted
    try:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            second = one_round(first, contents, {"add": add, "multiply": multiply},
                               make_config([ADD_DECL, MULTIPLY_DECL]))
    except NotImplementedError as todo:
        print(f"  not done yet: {todo}")
        return False
    except Exception as err:
        print(f"  FAIL  {type(err).__name__}: {err}")
        return False
    finally:
        space["client"] = real
    problem = ""
    if [getattr(m, "role", None) for m in contents] != ["user", "model", "user"]:
        problem = "after one round the context must hold three messages: user, model, user"
    elif contents[1] is not first.candidates[0].content:
        problem = "append response.candidates[0].content itself; do not rebuild the model's message"
    else:
        part = contents[2].parts[0].function_response
        if part is None or part.id != "test-0-0" or part.response != {"result": 7006652}:
            problem = "the tool result must be a function response with the call's id and {'result': 7006652}"
        elif second is None or second.text != "The product is 7006652.":
            problem = "return the response of the second API call"
    print("  ok    one tool round: the reply and the result went back, and the next response came out"
          if not problem else f"  FAIL  {problem}")
    return not problem


# ---- the comparison with a fixed program, and Lab 7, step 4 ---------------------------------------
def toolset_for(task: dict) -> tuple[dict, types.GenerateContentConfig, FrameTools | None]:
    """The tools an agent gets for one task of T9: the beam and column tools, or the frame tools."""
    if task["initial_state"]["type"] == "frame_model":
        desk = FrameTools()
        return desk.functions(), make_config(FRAME_DECLS), desk
    return dict(CHAIN_FUNCTIONS), make_config(CHAIN_DECLS), None


def run_fixed(task: dict) -> dict:
    """The fixed program on one task: its answer, or the reason it has no procedure. No model call."""
    start = time.perf_counter()
    try:
        submission = agent_tasks.fixed_pipeline(task)
    except agent_tasks.NoProcedureError:
        return {"id": task["id"], "kind": task["kind"], "has_procedure": False,
                "why": task.get("why_no_form", ""), "seconds": time.perf_counter() - start}
    ok, why = agent_tasks.passes(task, submission)
    return {"id": task["id"], "kind": task["kind"], "has_procedure": True, "passes": ok,
            "answer": submission["summary"], "seconds": time.perf_counter() - start}


def names_truth(task: dict, answer: str) -> bool:
    """A first, lenient test of an answer in words: does the text name the checked answer?

    Sizing: every checked section name occurs in the text. What-if: a number
    within 2 percent of the checked value occurs in the text. An answer that
    lists several shapes passes if the right one is among them, so this test
    is no proof of a right answer; Session 8 replaces it with a `submit` tool
    whose fields a pass test can read.
    """
    truth, text = task["truth"], (answer or "").replace("X", "x").replace(" x ", "x")
    if "value" in truth:
        numbers = [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", text)]
        return any(abs(x - truth["value"]) <= 0.02 * abs(truth["value"]) for x in numbers)
    wanted = [truth[k] for k in ("beam_section", "column_section") if k in truth]
    return bool(wanted) and all(name in text for name in wanted)


def live_or_none(client, run, planned: str):
    """Run an experiment that counts model behavior. With stand-ins or no reply at all: print "Not measured yet", return None."""
    before, verbose = client.store.served["stand-in"], client.verbose
    client.verbose = False
    try:
        result = run()
    except MissingReplyError:
        result = None
    finally:
        client.verbose = verbose
    if result is None or client.store.served["stand-in"] > before:
        print(f"Not measured yet: {planned}. These replies would be stand-ins, so there is nothing to count; "
              "run this cell with a key.")
        return None
    return result
