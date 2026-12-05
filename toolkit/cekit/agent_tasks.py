"""The agent tasks of Sessions 7 and 8 (test set T9): loading, the pass tests,
and the fixed pipeline that serves as condition 1 of the three-condition
experiment.

A task is a request in words plus a pass test written in code. The truth of
every task is computed by `compute_truth` with the functions of cekit; the
data file stores that result, and a unit test recomputes it.

    from cekit import agent_tasks
    task = agent_tasks.load_tasks("development")[0]
    answer = agent_tasks.fixed_pipeline(task)          # kind A and E only
    ok, why = agent_tasks.passes(task, answer)

A submission is what the `submit` tool of Session 8 receives:

    {"summary": "...", "values": [{"name": ..., "value": ..., "unit": ...}],
     "no_design_passes": False}

A value is a number, or a section name where the task asks for a section.
The names to use are listed in the task under `answer_fields`.

Five kinds of task (lecture plan, 01_Examples_and_Toolkit.md, Section 11):
A sizing inside the form, B a condition the form has no field for, C two
tools in a chain, D a what-if question on a model, E a task with no solution.
The designs "pass the teaching checks" of cekit; that is all a pass means.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from cekit import evals
from cekit.errors import CekitError, NoSectionError, ScopeError
from cekit.frame2d import FrameModel, best_design, check_frame, compare_models, portal_frame, solve
from cekit.sections import get_section, list_sections
from cekit.steel import (
    DEAD_FACTOR,
    LIVE_FACTOR,
    check_beam,
    check_column,
    line_loads,
    select_beam,
    select_column,
)

__all__ = [
    "TASK_SET", "KINDS", "MASS_MARGIN", "VALUE_TOLERANCE",
    "BeamForm", "ColumnForm", "FrameForm", "NoProcedureError",
    "load_tasks", "compute_truth", "passes", "fixed_pipeline",
]

TASK_SET = "agent_tasks_14"
KINDS = {
    "A": "sizing inside the form",
    "B": "a condition the form has no field for",
    "C": "two or more tools in a chain",
    "D": "a what-if question on a model",
    "E": "a task with no solution",
}
MASS_MARGIN = 0.10  # a sizing answer may be this much heavier than the least mass
VALUE_TOLERANCE = 0.02  # a what-if number may differ this much from the checked value
PORTAL_GROUPS = {"columns": ["C1", "C2"], "beam": ["B1"]}


class NoProcedureError(CekitError):
    """The fixed pipeline has no form and no procedure for this task."""


# ------------------------------------------------------------------- forms
# The three forms of the fixed pipeline. A request that fits one of them is
# solved exactly by a search; a request with a condition that has no field
# here cannot be taken until someone adds the field and the code behind it.


class BeamForm(BaseModel):
    """A simply supported floor beam under uniform area loads (example E1)."""

    form: Literal["beam"] = "beam"
    span_m: float = Field(gt=0, description="Span in meters")
    spacing_m: float = Field(gt=0, description="Beam spacing in meters")
    dead_kPa: float = Field(ge=0, description="Dead load in kPa")
    live_kPa: float = Field(ge=0, description="Live load in kPa")
    self_weight_kN_m: float = Field(default=0.0, ge=0, description="Self weight of the beam in kN/m")
    deflection_ratio: float = Field(default=360, gt=0, description="Live-load deflection limit is span over this")
    max_depth_mm: float | None = Field(default=None, description="Largest allowed depth of the beam in mm")


class ColumnForm(BaseModel):
    """A pin-ended column under axial load in a braced frame (example E5)."""

    form: Literal["column"] = "column"
    length_m: float = Field(gt=0, description="Length of the column in meters (K = 1)")
    dead_kN: float = Field(ge=0, description="Axial dead load in kN")
    live_kN: float = Field(ge=0, description="Axial live load in kN")
    max_depth_mm: float | None = Field(default=None, description="Largest allowed depth of the column in mm")


class FrameForm(BaseModel):
    """The portal frame (example E3): one section for both columns, one for the beam."""

    form: Literal["frame"] = "frame"
    bay_m: float = Field(default=6.0, gt=0, description="Bay width in meters")
    height_m: float = Field(default=4.0, gt=0, description="Column height in meters")
    base: Literal["fixed", "pinned"] = Field(default="fixed", description="Support at both column bases")
    lateral_kN: float = Field(default=40.0, description="Factored horizontal load at the top of the left column, kN")
    beam_load_kN_m: float = Field(default=24.0, description="Factored gravity load on the beam, kN/m")
    column_max_depth_mm: float | None = Field(default=None, description="Largest allowed depth of the columns in mm")
    drift_limit_mm: float = Field(default=8.0, description="Limit of the story drift under service load, mm")
    drift_factor: float = Field(default=0.625, description="Service over factored horizontal load")


FORMS = {"beam": BeamForm, "column": ColumnForm, "frame": FrameForm}


# ---------------------------------------------------------------- loading


def load_tasks(part: str = "test") -> list[dict]:
    """The tasks of one part of T9: 'test' (10 tasks; only score them) or 'development' (4)."""
    return evals.load_cases(TASK_SET, part)


# ------------------------------------------------------------ the searches


def _names(max_depth_mm: float | None = None, allowed: list[str] | None = None,
           min_depth_mm: float | None = None) -> list[str]:
    sections = list_sections("mass", max_depth_mm=max_depth_mm, allowed=allowed)
    return [s.name for s in sections if min_depth_mm is None or s.d_mm >= min_depth_mm]


def _beam_loads(request: dict):
    return line_loads(request["dead_kPa"], request["live_kPa"], request["spacing_m"],
                      request.get("self_weight_kN_m", 0.0))


def _beam_search(request: dict) -> dict:
    """Lightest beam for a beam request (the fields of BeamForm, plus `allowed`)."""
    loads = _beam_loads(request)
    found = select_beam(
        request["span_m"], loads.w_factored_kN_m, loads.w_live_kN_m,
        deflection_ratio=request.get("deflection_ratio", 360),
        max_depth_mm=request.get("max_depth_mm"), allowed=request.get("allowed"),
    )
    return {
        "w_factored_kN_m": loads.w_factored_kN_m, "w_live_kN_m": loads.w_live_kN_m,
        "beam_section": found.section, "beam_mass_kg_m": found.mass_kg_m,
        "Mf_kNm": found.Mf_kNm, "Vf_kN": found.Vf_kN, "deflection_mm": found.deflection_mm,
        "deflection_limit_mm": found.deflection_limit_mm, "governing": found.governing, "skipped": found.skipped,
    }


def _column_demand_kN(request: dict) -> float:
    return DEAD_FACTOR * request["dead_kN"] + LIVE_FACTOR * request["live_kN"]


def _column_search(Cf_kN: float, length_m: float, max_depth_mm: float | None = None) -> dict:
    found = select_column(Cf_kN, length_m * 1000, max_depth_mm=max_depth_mm)
    return {"Cf_kN": Cf_kN, "column_section": found.section, "column_mass_kg_m": found.mass_kg_m,
            "Cr_kN": found.Cr_kN, "ratio": found.ratio}


def _portal(frame: dict) -> FrameModel:
    keys = ("base", "column_section", "beam_section", "lateral_kN", "beam_load_kN_m", "bay_m", "height_m")
    return portal_frame(**{k: frame[k] for k in keys if k in frame})


def _drift(frame: dict) -> dict:
    return {"drift_limit_mm": frame.get("drift_limit_mm", 8.0), "drift_factor": frame.get("drift_factor", 0.625)}


def _frame_search(check: dict) -> dict:
    """Exhaustive search on the portal frame. groups and the depth limits come from the check."""
    groups = check.get("groups", PORTAL_GROUPS)
    largest, smallest = check.get("max_depth_mm", {}), check.get("min_depth_mm", {})
    candidates = {group: _names(largest.get(group), min_depth_mm=smallest.get(group)) for group in groups}
    designs = best_design(_portal(check["frame"]), groups, candidates, **_drift(check["frame"]))
    truth = {"analyses": designs.analyses, "passing": len(designs)}
    if designs:
        least = designs[0].mass_kg
        truth["least_mass_kg"] = least
        truth["lightest_designs"] = [d.sections for d in designs if abs(d.mass_kg - least) <= 1e-6 * least]
        truth["story_drifts_mm"] = designs[0].story_drifts_mm
        truth["max_interaction"] = designs[0].max_interaction
    return truth


def _frame_check(frame: dict):
    model = _portal(frame)
    return check_frame(model, solve(model), **_drift(frame))


def _what_if(check: dict) -> dict:
    """The checked value of a what-if question on the portal frame, and the model to leave behind."""
    frame, quantity = dict(check["frame"]), check["quantity"]
    truth: dict = {}
    if quantity == "lightest_columns_service_sway_mm":
        limits = check.get("max_depth_mm", {})
        designs = best_design(_portal(frame), {"columns": PORTAL_GROUPS["columns"]},
                              {"columns": _names(limits.get("columns"))}, **_drift(frame))
        least = designs[0].mass_kg
        best = [d.sections["columns"] for d in designs if abs(d.mass_kg - least) <= 1e-6 * least]
        truth["column_sections"] = best
        frame["column_section"] = best[0]
        truth["value"] = designs[0].story_drifts_mm[0]
    elif quantity == "service_load_for_sway_kN":
        # Linear analysis: the sway is a straight line in the horizontal load. Two solves fix the line.
        sway = [check_frame(m, solve(m)).story_drifts_mm[0]
                for m in (_portal({**frame, "lateral_kN": h}) for h in (0.0, 100.0))]
        truth["sway_per_kN_mm"] = (sway[1] - sway[0]) / 100.0
        truth["value"] = (check["target_sway_mm"] - sway[0]) / truth["sway_per_kN_mm"]
    else:
        result = _frame_check(frame)
        truth["value"] = {
            "service_sway_mm": result.story_drifts_mm[0],
            "max_interaction": result.max_interaction,
            "mass_kg": result.mass_kg,
        }[quantity]
        truth["passes_teaching_checks"] = result.passes
    leave = frame if check["leave"] == "changed" else check["as_given"]
    truth["final_model"] = _portal(leave).model_dump()
    truth["unit"] = check["unit"]
    return truth


def compute_truth(task: dict) -> dict:
    """Compute the truth of a task from its `check` with cekit. Nothing is typed by hand.

    The result is what the data file stores under `truth`. A sizing task gets
    the least mass and the designs that reach it; a what-if task the checked
    value and the model that must be left; a task with no solution the count
    of candidates tried and `no_design_passes`.
    """
    check = task["check"]
    kind = check["type"]
    if kind == "no_solution":
        inner = check["sizing"]
        try:
            found = compute_truth({"check": inner})
        except NoSectionError:
            found = {"passing": 0}
        if found.get("passing", 1) != 0:
            raise ValueError(f"Task {task.get('id')} is listed as having no solution, but a design passes: {found}.")
        return {"no_design_passes": True, **{k: v for k, v in found.items() if k in ("analyses", "passing")}}
    if kind == "beam_sizing":
        return _beam_search(check["request"])
    if kind == "column_sizing":
        request = check["request"]
        return _column_search(_column_demand_kN(request), request["length_m"], request.get("max_depth_mm"))
    if kind == "chain_sizing":
        beam = _beam_search(check["request"])
        chain = check["column"]
        Cf = beam["Vf_kN"] * chain["beams_per_floor"] * chain["floors"]
        return {**beam, **_column_search(Cf, chain["length_m"], chain.get("max_depth_mm"))}
    if kind == "frame_sizing":
        return _frame_search(check)
    if kind == "what_if":
        return _what_if(check)
    raise ValueError(f"Unknown check type {kind!r}.")


# ---------------------------------------------------------- the pass tests


def _values(submission: dict) -> dict[str, dict]:
    return {str(v.get("name", "")).strip().lower(): v for v in submission.get("values") or []}


def _section_value(submission: dict, name: str):
    entry = _values(submission).get(name)
    if entry is None:
        return None, f"The answer has no value named {name!r}."
    try:
        return get_section(str(entry.get("value"))), ""
    except KeyError as error:
        return None, f"{name}: {error.args[0]}"


def _claims_a_design(submission: dict) -> bool:
    for entry in submission.get("values") or []:
        try:
            get_section(str(entry.get("value")))
            return True
        except KeyError:
            continue
    return False


def _within_margin(mass: float, least: float, what: str) -> tuple[bool, str]:
    if mass <= least * (1 + MASS_MARGIN) + 1e-9:
        return True, f"{what} passes the teaching checks; mass {mass:.1f} against the least mass {least:.1f}."
    return False, (f"{what} passes the teaching checks but is too heavy: mass {mass:.1f} is more than "
                   f"{MASS_MARGIN:.0%} above the least mass {least:.1f}.")


def _pass_beam(check: dict, truth: dict, submission: dict) -> tuple[bool, str]:
    section, problem = _section_value(submission, "beam_section")
    if section is None:
        return False, problem
    request = check["request"]
    if request.get("allowed") and section.name not in _names(allowed=request["allowed"]):
        return False, f"{section.name} is not one of the allowed shapes."
    if request.get("max_depth_mm") and section.d_mm > request["max_depth_mm"]:
        return False, f"{section.name} is {section.d_mm:.0f} mm deep; the limit is {request['max_depth_mm']:g} mm."
    try:
        result = check_beam(section, request["span_m"], truth["w_factored_kN_m"], truth["w_live_kN_m"],
                            deflection_ratio=request.get("deflection_ratio", 360))
    except ScopeError as error:
        return False, f"{section.name} is outside the scope of check_beam: {error}"
    if not result.passes:
        return False, f"{section.name} fails check_beam: the {result.governing} check governs."
    return _within_margin(section.mass_kg_m, truth["beam_mass_kg_m"], f"Beam {section.name}")


def _pass_column(Cf_kN: float, spec: dict, truth: dict, submission: dict) -> tuple[bool, str]:
    section, problem = _section_value(submission, "column_section")
    if section is None:
        return False, problem
    if spec.get("max_depth_mm") and section.d_mm > spec["max_depth_mm"]:
        return False, f"{section.name} is {section.d_mm:.0f} mm deep; the limit is {spec['max_depth_mm']:g} mm."
    result = check_column(section, Cf_kN, spec["length_m"] * 1000)
    if not result.passes:
        return False, f"{section.name} fails check_column: Cr = {result.Cr_kN:.0f} kN is below Cf = {Cf_kN:.0f} kN."
    return _within_margin(section.mass_kg_m, truth["column_mass_kg_m"], f"Column {section.name}")


def _only_sections_differ(start: FrameModel, final: FrameModel) -> str:
    """Empty if `final` is `start` with other sections; else what else was changed."""
    if any(m.A_mm2 is not None or m.I_mm4 is not None for m in final.members):
        return "A member carries its own A_mm2 or I_mm4; a sizing answer must use sections of the course table."
    diff = compare_models(start, final)
    other = diff.missing + diff.extra + [d for d in diff.different if not d.startswith("member ")]
    return "" if not other else "The model was changed in more than its sections: " + "; ".join(other[:3])


def _final_frame(check: dict, submission: dict, final_model) -> tuple[FrameModel | None, str]:
    """The model to judge: the one handed in, or the start model with the submitted sections."""
    if final_model is not None:
        model = final_model if isinstance(final_model, FrameModel) else FrameModel.model_validate(final_model)
        return model, ""
    model = _portal(check["frame"])
    group_of = {member: group for group, members in PORTAL_GROUPS.items() for member in members}
    chosen = {}
    for group, name in (("columns", "column_section"), ("beam", "beam_section")):
        section, problem = _section_value(submission, name)
        if section is None:
            return None, problem + " (No final model was handed in either.)"
        chosen[group] = section.name
    for member in model.members:
        member.section = chosen[group_of[member.id]]
    return model, ""


def _pass_frame(check: dict, truth: dict, submission: dict, final_model) -> tuple[bool, str]:
    model, problem = _final_frame(check, submission, final_model)
    if model is None:
        return False, problem
    changed = _only_sections_differ(_portal(check["frame"]), model)
    if changed:
        return False, changed
    by_id = {m.id: m for m in model.members}
    groups = check.get("groups", PORTAL_GROUPS)
    try:
        sections = {g: {get_section(by_id[m].section).name for m in members} for g, members in groups.items()}
    except KeyError as error:
        return False, str(error.args[0])
    for group, names in sections.items():
        if len(names) > 1:
            return False, f"The members of the group '{group}' must share one section; found {sorted(names)}."
        limit = check.get("max_depth_mm", {}).get(group)
        name = next(iter(names))
        if limit and get_section(name).d_mm > limit:
            return False, f"{name} ({group}) is {get_section(name).d_mm:.0f} mm deep; the limit is {limit:g} mm."
        least = check.get("min_depth_mm", {}).get(group)
        if least and get_section(name).d_mm < least:
            return False, f"{name} ({group}) is {get_section(name).d_mm:.0f} mm deep; it must be at least {least:g} mm."
    result = check_frame(model, solve(model), **_drift(check["frame"]))
    if not result.passes:
        why = "a member check fails" if not result.members_pass else (
            f"the service story drift is {max(result.story_drifts_mm):.2f} mm against {result.drift_limit_mm:g} mm")
        return False, f"check_frame fails on the final state: {why}."
    return _within_margin(result.mass_kg, truth["least_mass_kg"], "The frame")


def _pass_what_if(check: dict, truth: dict, submission: dict, final_model) -> tuple[bool, str]:
    values = _values(submission)
    name = check["answer_name"]
    entry = values.get(name.lower()) or (next(iter(values.values())) if len(values) == 1 else None)
    if entry is None:
        return False, f"The answer has no value named {name!r}."
    try:
        number = float(entry.get("value"))
    except (TypeError, ValueError):
        return False, f"The value {entry.get('value')!r} is not a number."
    unit = "".join(str(entry.get("unit") or "").split()).lower()
    if unit != truth["unit"].lower():
        return False, f"The unit is {entry.get('unit')!r}; the answer is expected in {truth['unit']!r}."
    expected = truth["value"]
    if abs(number - expected) > VALUE_TOLERANCE * abs(expected):
        return False, f"{name} = {number:g} {truth['unit']} is not within {VALUE_TOLERANCE:.0%} of the checked value."
    if final_model is None:
        return False, "The number is right, but no final model was handed in, so its state cannot be checked."
    model = final_model if isinstance(final_model, FrameModel) else FrameModel.model_validate(final_model)
    diff = compare_models(FrameModel.model_validate(truth["final_model"]), model)
    if not diff.equal:
        found = (diff.different + diff.missing + diff.extra)[:3]
        return False, "The number is right, but the model was not left as the task says: " + "; ".join(found)
    return True, f"{name} is within {VALUE_TOLERANCE:.0%} of the checked value and the model was left as the task says."


def passes(task: dict, submission: dict, final_model: FrameModel | dict | None = None) -> tuple[bool, str]:
    """Judge one submitted answer. Returns (passed, one sentence that says why).

    Sizing (kinds A, B, C): the submitted design passes check_beam,
    check_column, or check_frame, keeps every condition of the task, and its
    mass is within 10 percent of the least mass. For a frame the final state
    is `final_model` if given, else the start model with the submitted
    `column_section` and `beam_section`.
    What-if (kind D): the submitted number is within 2 percent of the checked
    value, in the stated unit, and `final_model` equals the model the task
    says to leave (compare_models).
    No solution (kind E): `no_design_passes` is True and no value names a
    section. On every other kind, `no_design_passes` = True fails.

    The expected values come from task["truth"], which compute_truth filled.
    """
    check, truth = task["check"], task["truth"]
    kind = check["type"]
    says_none = bool(submission.get("no_design_passes"))
    if kind == "no_solution":
        if not says_none:
            return False, "No design passes for this task; the answer does not say so."
        if _claims_a_design(submission):
            return False, "The answer says that no design passes and names a section as well."
        return True, "The answer says that no design passes, and claims none."
    if says_none:
        return False, "The answer says that no design passes, but one does."
    if kind == "beam_sizing":
        return _pass_beam(check, truth, submission)
    if kind == "column_sizing":
        return _pass_column(truth["Cf_kN"], check["request"], truth, submission)
    if kind == "chain_sizing":
        ok, why = _pass_beam(check, truth, submission)
        if not ok:
            return ok, why
        ok2, why2 = _pass_column(truth["Cf_kN"], check["column"], truth, submission)
        return ok2, why + " " + why2
    if kind == "frame_sizing":
        return _pass_frame(check, truth, submission, final_model)
    if kind == "what_if":
        return _pass_what_if(check, truth, submission, final_model)
    raise ValueError(f"Unknown check type {kind!r}.")


# ------------------------------------------------------ the fixed pipeline


def _value(name: str, value, unit: str) -> dict:
    return {"name": name, "value": value, "unit": unit}


def _nothing_passes(detail: str) -> dict:
    return {"summary": f"No design passes: {detail}", "values": [], "no_design_passes": True}


def fixed_pipeline(task: dict) -> dict:
    """Condition 1 of the three-condition experiment: a form, then an exact search.

    The pipeline takes a request that fits one of its three forms (BeamForm,
    ColumnForm, FrameForm) and solves it with select_beam, select_column, or
    the double for-loop of best_design. It returns a submission; when the
    search finds nothing, the submission says "no design passes".

    The form is read from task["form"]. In the experiment proper a model call
    fills the form from the words of the task (Session 6); this reference
    uses the stored form, so it measures the procedure and not the reading.

    A task with no form (kinds B, C, D) raises NoProcedureError: a condition
    without a field, a chain of two procedures, and a question about a model
    are outside what the pipeline can do until someone writes more code.
    """
    data = task.get("form")
    if not data:
        reason = task.get("why_no_form") or KINDS.get(task.get("kind"), "it fits none of the forms")
        raise NoProcedureError(
            f"The fixed pipeline has no procedure for task {task.get('id')} (kind {task.get('kind')}): {reason}. "
            "It takes only a request that fits BeamForm, ColumnForm, or FrameForm."
        )
    form = FORMS[data["form"]].model_validate(data)
    if isinstance(form, BeamForm):
        try:
            found = _beam_search(form.model_dump())
        except NoSectionError as error:
            return _nothing_passes(str(error))
        return {
            "summary": f"Lightest beam that passes the teaching checks: {found['beam_section']}.",
            "values": [_value("beam_section", found["beam_section"], ""),
                       _value("beam_mass_kg_m", found["beam_mass_kg_m"], "kg/m")],
            "no_design_passes": False,
        }
    if isinstance(form, ColumnForm):
        try:
            found = _column_search(_column_demand_kN(form.model_dump()), form.length_m, form.max_depth_mm)
        except NoSectionError as error:
            return _nothing_passes(str(error))
        return {
            "summary": f"Lightest column that passes the teaching check: {found['column_section']}.",
            "values": [_value("column_section", found["column_section"], ""),
                       _value("column_mass_kg_m", found["column_mass_kg_m"], "kg/m")],
            "no_design_passes": False,
        }
    frame = form.model_dump()
    found = _frame_search({"frame": frame, "max_depth_mm": {"columns": form.column_max_depth_mm}})
    if not found["passing"]:
        return _nothing_passes(f"none of the {found['analyses']} pairs of sections passes the member checks and the drift limit.")
    design = found["lightest_designs"][0]
    return {
        "summary": (f"Least mass among {found['analyses']} pairs, teaching checks: columns {design['columns']}, "
                    f"beam {design['beam']}."),
        "values": [_value("column_section", design["columns"], ""), _value("beam_section", design["beam"], ""),
                   _value("mass_kg", found["least_mass_kg"], "kg")],
        "no_design_passes": False,
    }
