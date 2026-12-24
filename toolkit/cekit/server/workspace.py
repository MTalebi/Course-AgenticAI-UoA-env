"""The adapter of Session 9: frame models kept open in an existing program.

`FrameWorkspace` is the thin layer between an agent and an analysis program.
It keeps frame models open by name (`model_id`), gives every change a
revision number, and reports after every action what the program now holds.

    from cekit.frame2d import FrameSpec
    from cekit.server.workspace import FrameWorkspace

    ws = FrameWorkspace()                      # PyNite behind it; backend="course" for the course solver
    spec = FrameSpec(bays=1, stories=1, bay_width_m=6, story_height_m=4, column_section="W250x73",
                     beam_section="W410x60", base="fixed", story_loads_kN=[40], beam_loads_kN_m=[24])
    ws.create_frame(spec, "portal")            # revision 1
    ws.set_section("portal", "B11", "W410x46", expected_revision=1)   # read-back, revision 2
    ws.run_analysis("portal", expected_revision=2)

Every public method returns ONE envelope, a plain dictionary:

    status      "ok", "error", or "verification_failed"
    warnings    a list of sentences
    model_id    the handle of the open model (None when no model is involved)
    revision    the model's revision after the call (None when no model is open under that name)
    verified    True or False when the call made a check (the read-back equals the request;
                equilibrium and the second solver agree); None when the call checked nothing
    error       on failure only: {"code", "message", "recovery"}

and the values of the tool as further keys. A method does not raise for a
wrong request: the error comes back in the envelope, written so that a
language model can act on it. Numbers in an envelope are rounded to six
significant figures to keep results short.

Units: m, kN, kN/m for models; mm, rad, kN, kN m for results. Scope: plane
frames and trusses, one load case, linear elastic, first-order; the member
check is the teaching check of cekit.steel.check_member. Not for design.
"""

from __future__ import annotations

import functools
import inspect
import math
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from cekit._frame_checks import story_levels
from cekit._frame_models import definition_problems
from cekit.errors import (
    CekitError,
    InvalidChangeError,
    StaleResultsError,
    StaleRevisionError,
    UnknownNameError,
    UnstableModelError,
    WorkspaceError,
)
from cekit.frame2d import (
    FrameCheck,
    FrameModel,
    FrameResult,
    FrameSpec,
    Member,
    check_frame,
    check_model,
    compare_models,
    make_frame,
    render_png,
    solve,
)
from cekit.frame2d import diagnose as diagnose_model
from cekit.sections import get_section
from cekit.sections import list_sections as table_sections
from cekit.server._backends import CourseBackend, PyniteBackend, cross_check_percent, load_model

BACKENDS = {"pynite": PyniteBackend, "course": CourseBackend}
ENVELOPE_KEYS = ("status", "warnings", "model_id", "revision", "verified")
EQUILIBRIUM_TOLERANCE_KN = 0.001  # loads plus reactions must add to zero within 1 N
CROSS_CHECK_TOLERANCE_PERCENT = 0.01  # the two solvers must agree to four significant figures
NAMES_SHOWN = 12  # an error message or a digest lists at most this many names


# ------------------------------------------------------------- the envelope


def tidy(value: Any) -> Any:
    """Round every float inside plain data to six significant figures."""
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(item) for item in value]
    return value


def envelope(
    model_id: str | None,
    revision: int | None,
    status: str = "ok",
    verified: bool | None = None,
    warnings: list[str] | None = None,
    **values: Any,
) -> dict:
    """The one result form of every tool: five fixed keys, then the tool's own values."""
    fixed = {"status": status, "warnings": list(warnings or []), "model_id": model_id,
             "revision": revision, "verified": verified}
    return {**fixed, **tidy(values)}


def error_envelope(error: Exception, model_id: str | None = None, revision: int | None = None) -> dict:
    """An error as feedback: what failed (`message`) and what to do next (`recovery`)."""
    message = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
    recovery = getattr(error, "recovery", "")
    if isinstance(error, ValidationError):
        message = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors())
        recovery = "Correct the listed inputs and call again."
    if isinstance(error, UnstableModelError):
        recovery = "Call diagnose to see which nodes move, add the missing support or member, then run the analysis again."
    detail = {"code": type(error).__name__, "message": message, "recovery": recovery}
    return envelope(model_id, revision, status="error", verified=False, error=detail)


def tool_method(method: Callable[..., dict]) -> Callable[..., dict]:
    """Make a method answer with an error envelope where it would raise a known error."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(self: "FrameWorkspace", *args: Any, **kwargs: Any) -> dict:
        model_id = signature.bind_partial(self, *args, **kwargs).arguments.get("model_id")
        try:
            return method(self, *args, **kwargs)
        except (CekitError, KeyError, ValueError) as error:  # a pydantic ValidationError is a ValueError
            held = self._models.get(model_id) if isinstance(model_id, str) else None
            return error_envelope(error, model_id if isinstance(model_id, str) else None,
                                  held.revision if held else None)

    return wrapper


# ---------------------------------------------------------------- records


@dataclass
class ReadBack:
    """What the program now contains for the thing that changed.

    `now` and `was` are read from the backend's own objects after and before
    the change (None: the thing does not exist). `text` is one line for a
    reader, for example "B1 is now W410x46 (was W360x45); revision 4".
    """

    target: str
    now: dict | None
    was: dict | None
    revision: int
    text: str

    def as_dict(self) -> dict:
        """Plain data for a tool result."""
        return asdict(self)


@dataclass
class _Analysis:
    """Results as stored: always together with the revision they were computed for."""

    revision: int
    result: FrameResult
    check: FrameCheck
    solver: str
    equilibrium_error_kN: float
    cross_check_error_percent: float | None
    verified: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class _OpenModel:
    backend: Any  # a CourseBackend or a PyniteBackend
    revision: int = 1
    analysis: _Analysis | None = None


def _some(names: list[str]) -> str:
    """Names as text, cut after NAMES_SHOWN: 'B1, C1, C2' or 'N00, N01, ... and 18 more'."""
    shown = ", ".join(names[:NAMES_SHOWN])
    return shown if len(names) <= NAMES_SHOWN else f"{shown}, and {len(names) - NAMES_SHOWN} more"


def _words(state: dict | None) -> str:
    """A read-back state in a few words."""
    if state is None:
        return "absent"
    if len(state) == 1:
        return str(next(iter(state.values())))
    return ", ".join(f"{key}={value}" for key, value in tidy(state).items())


def _matches(now: dict | None, expected: dict) -> bool:
    """True if the state read back shows every expected value."""
    if now is None:
        return False
    for key, want in expected.items():
        got = now.get(key)
        if isinstance(want, float) and isinstance(got, (int, float)):
            if not math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-9):
                return False
        elif got != want:
            return False
    return True


def _table_name(section: str) -> str:
    """The table's own spelling of a section name; an unknown name lists the three closest."""
    try:
        return get_section(section).name
    except KeyError as error:
        raise UnknownNameError(str(error.args[0]), "Use one of the listed names, or call list_sections.") from None


def _need(kind: str, name: str, known: list[str]) -> None:
    if name not in known:
        listed = f"{kind.capitalize()}s are {_some(known)}." if known else f"The model has no {kind}s yet."
        raise UnknownNameError(f"{kind.capitalize()} {name} not found. {listed}", f"Use one of the listed {kind} ids.")


def _node_load(model: FrameModel, node: str) -> dict:
    """Total load on one node, as the program holds it."""
    loads = [load for load in model.node_loads if load.node == node]
    return {key: sum(getattr(load, key) for load in loads) + 0.0 for key in ("fx_kN", "fy_kN", "mz_kNm")}


def _member_load(model: FrameModel, member: str) -> dict:
    return {"w_kN_m": sum(load.w_kN_m for load in model.member_loads if load.member == member) + 0.0}


def _support(model: FrameModel, node: str) -> dict:
    held = {"ux": False, "uy": False, "rz": False}
    for support in model.supports:
        if support.node == node:
            held = {key: held[key] or getattr(support, key) for key in held}
    return held


def _worst_members(analysis: _Analysis, top: int, with_forces: bool) -> list[dict]:
    """The `top` members with the highest ratio of the teaching member check, highest first."""
    rows = []
    for name, check in analysis.check.members.items():
        ratios = [r for r in (check.interaction_ratio, check.shear_ratio) if r is not None]
        row = {"member": name, "section": check.section, "ratio": max(ratios) if ratios else None,
               "governs": check.governing}
        if with_forces:
            forces = analysis.result.member_forces[name]
            row |= {"compression_kN": forces.compression_kN, "max_moment_kNm": forces.max_moment_kNm,
                    "max_shear_kN": forces.max_shear_kN}
        rows.append(row)
    rows.sort(key=lambda row: -1.0 if row["ratio"] is None else row["ratio"], reverse=True)
    return rows[:top] if top > 0 else rows


def _digest(model: FrameModel, analysis: _Analysis, top: int, with_forces: bool = False) -> dict:
    """The short form of an analysis result: checks, largest movement, sway, worst members."""
    node, size = analysis.result.max_displacement_mm()
    levels = story_levels(model)[1:]
    return {
        "results_revision": analysis.revision,
        "solver": analysis.solver,
        "equilibrium_error_kN": analysis.equilibrium_error_kN,
        "cross_check_error_percent": analysis.cross_check_error_percent,
        "max_displacement": {"node": node, "mm": size},
        "sway_by_level_mm": [max(abs(analysis.result.displacements[n].ux_mm) for n in level) for level in levels],
        "worst_members": _worst_members(analysis, top, with_forces),
    }


# ---------------------------------------------------------------- adapter


class FrameWorkspace:
    """Frame models kept open in an analysis program, each change with a revision number.

    backend="pynite": PyNite analyzes, and the course solver checks every
    result (`cross_check_error_percent`). backend="course": the course solver
    alone, for machines without PyNite. Query methods (summary, get_results,
    check_members, diagnose, render_view, list_sections) change nothing;
    action methods change the model or its stored results.
    """

    def __init__(self, backend: str = "pynite", view_folder: str | Path | None = None) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}. Use 'pynite' or 'course'.")
        self.backend = backend
        self._models: dict[str, _OpenModel] = {}
        self._view_folder = Path(view_folder) if view_folder else None

    # ---- helpers that raise; the public methods turn these errors into envelopes

    def _held(self, model_id: str) -> _OpenModel:
        if model_id not in self._models:
            names = f"Open models: {_some(sorted(self._models))}." if self._models else "No model is open."
            raise UnknownNameError(f"No model named {model_id!r}. {names}",
                                   "Use an open model_id, or create one with create_frame.")
        return self._models[model_id]

    def _require_revision(self, model_id: str, expected_revision: int) -> _OpenModel:
        """The open model, if the caller knows its current revision; else StaleRevisionError."""
        held = self._held(model_id)
        if expected_revision != held.revision:
            recovery = (f"Call get_summary to read the current state, then repeat the call "
                        f"with expected_revision={held.revision}.")
            raise StaleRevisionError(
                f"The model is at revision {held.revision}; this call expected revision {expected_revision}. "
                f"Nothing was changed. {recovery}", recovery, held.revision)
        return held

    def _current_analysis(self, model_id: str, expected_revision: int) -> tuple[_OpenModel, _Analysis]:
        """Results that belong to the current revision; else StaleResultsError."""
        held = self._held(model_id)
        recovery = f"Run the analysis again: run_analysis with expected_revision={held.revision}."
        if expected_revision != held.revision:
            raise StaleResultsError(
                f"You asked for results of revision {expected_revision}; the model is at revision "
                f"{held.revision}. Results of an older revision are not returned. {recovery}", recovery, held.revision)
        if held.analysis is None:
            raise StaleResultsError(f"No analysis has been run; the model is at revision {held.revision}. {recovery}",
                                    recovery, held.revision)
        if held.analysis.revision != held.revision:
            raise StaleResultsError(
                f"Results are for revision {held.analysis.revision}; the model is at revision {held.revision}. "
                f"{recovery}", recovery, held.revision)
        return held, held.analysis

    def model(self, model_id: str) -> FrameModel:
        """The model the program now holds, as a FrameModel (plain Python use; raises if unknown)."""
        return self._held(model_id).backend.read_model()

    def _open(self, model: FrameModel, model_id: str) -> dict:
        if not model_id or not isinstance(model_id, str):
            raise InvalidChangeError("model_id must be a short name, for example 'portal'.", "Pass a model_id.")
        if model_id in self._models:
            raise InvalidChangeError(
                f"A model named {model_id!r} is already open (revision {self._models[model_id].revision}).",
                "Use it (get_summary), close it (close_model), or choose another model_id.")
        problems = definition_problems(model)
        if problems:
            raise InvalidChangeError("The model cannot be built: " + " ".join(problems),
                                     "Correct the listed items and create the model again.")
        backend = BACKENDS[self.backend]()
        load_model(backend, model)
        self._models[model_id] = _OpenModel(backend)
        held_model = backend.read_model()
        counts = {"nodes": len(held_model.nodes), "members": len(held_model.members),
                  "supports": len(held_model.supports)}
        verified = not model.nodes or compare_models(model, held_model).equal
        text = (f"{model_id} now holds {counts['nodes']} nodes, {counts['members']} members, "
                f"{counts['supports']} supports; revision 1")
        read_back = ReadBack(f"model {model_id}", counts, None, 1, text)
        warnings = check_model(held_model) if model.nodes else ["The model is empty: add nodes, members, supports."]
        return envelope(model_id, 1, "ok" if verified else "verification_failed", verified, warnings,
                        read_back=read_back.as_dict())

    def _change(self, model_id: str, expected_revision: int, target: str,
                read: Callable[[FrameModel], dict | None], apply: Callable[[Any], None], expected: dict) -> dict:
        """Act, read back, compare: the three steps of every action on an open model."""
        held = self._require_revision(model_id, expected_revision)
        was = read(held.backend.read_model())
        apply(held.backend)
        held.revision += 1
        now = read(held.backend.read_model())
        verified = _matches(now, expected)
        is_, was_ = ("are", "were") if target == "sections" else ("is", "was")
        before = "new" if was is None else f"{was_} {_words(was)}"
        text = f"{target} {is_} now {_words(now)} ({before}); revision {held.revision}"
        warnings = [] if verified else [f"The program holds {_words(now)}, not the requested {_words(expected)}."]
        read_back = ReadBack(target, now, was, held.revision, text)
        return envelope(model_id, held.revision, "ok" if verified else "verification_failed", verified, warnings,
                        read_back=read_back.as_dict())

    # ---- actions: create and close

    @tool_method
    def create(self, model: FrameModel | dict, model_id: str) -> dict:
        """Open a model under the name `model_id`; revision 1. Units of the model: m, kN, kN/m."""
        return self._open(FrameModel.model_validate(model), model_id)

    @tool_method
    def create_frame(self, spec: FrameSpec | dict, model_id: str = "frame") -> dict:
        """The coarse tool: one call, and make_frame builds every node, member, support, and load."""
        spec = FrameSpec.model_validate(spec)
        _table_name(spec.column_section), _table_name(spec.beam_section)
        return self._open(make_frame(spec), model_id)

    @tool_method
    def close(self, model_id: str) -> dict:
        """Close a model and forget its results."""
        self._held(model_id)
        del self._models[model_id]
        return envelope(model_id, None, closed=True, open_models=sorted(self._models))

    # ---- actions: changes, each with read-back and a new revision

    @tool_method
    def set_section(self, model_id: str, member: str, section: str, expected_revision: int) -> dict:
        """Change one member's section. Returns what the program now holds and the new revision."""
        return self._set_sections(model_id, {member: section}, expected_revision, one=member)

    @tool_method
    def set_sections(self, model_id: str, sections: dict[str, str], expected_revision: int) -> dict:
        """Change the sections of several members in one call: {"B1": "W410x46", "B2": "W410x46"}."""
        return self._set_sections(model_id, sections, expected_revision)

    def _set_sections(self, model_id: str, sections: dict[str, str], expected_revision: int, one: str = "") -> dict:
        held = self._require_revision(model_id, expected_revision)
        if not sections:
            raise InvalidChangeError("No member was named.", "Pass at least one member and its section.")
        known = [m.id for m in held.backend.read_model().members]
        wanted = {}
        for member, section in sections.items():  # check everything first: change all or nothing
            _need("member", member, known)
            wanted[member] = _table_name(section)

        def read(model: FrameModel) -> dict:
            now = {m.id: m.section for m in model.members if m.id in wanted}
            return {"section": now[one]} if one else now

        def apply(backend: Any) -> None:
            for member, section in wanted.items():
                backend.set_section(member, section)

        expected = {"section": wanted[one]} if one else wanted
        return self._change(model_id, expected_revision, one or "sections", read, apply, expected)

    @tool_method
    def set_support(self, model_id: str, node: str, ux: bool, uy: bool, rz: bool, expected_revision: int) -> dict:
        """Set the restrained directions at one node (all False removes the support)."""
        held = self._require_revision(model_id, expected_revision)
        _need("node", node, [n.id for n in held.backend.read_model().nodes])
        wanted = {"ux": bool(ux), "uy": bool(uy), "rz": bool(rz)}
        return self._change(model_id, expected_revision, f"support at {node}", lambda m: _support(m, node),
                            lambda b: b.set_support(node, **wanted), wanted)

    @tool_method
    def add_load(self, model_id: str, expected_revision: int, node: str = "", fx_kN: float = 0.0,
                 fy_kN: float = 0.0, mz_kNm: float = 0.0, member: str = "", w_kN_m: float = 0.0,
                 replace: bool = False) -> dict:
        """Add a load at a node (fx_kN to the right, fy_kN up, mz_kNm counterclockwise) or a uniform
        gravity load on a horizontal member (w_kN_m, positive downward). Name a node or a member,
        not both. Loads add up; replace=True first removes the loads already on that node or member.
        """
        held = self._require_revision(model_id, expected_revision)
        model = held.backend.read_model()
        if bool(node) == bool(member):
            raise InvalidChangeError("Name either a node or a member for the load.",
                                     "Pass node with fx_kN, fy_kN, mz_kNm, or member with w_kN_m.")
        if node:
            _need("node", node, [n.id for n in model.nodes])
            added = {"fx_kN": float(fx_kN), "fy_kN": float(fy_kN), "mz_kNm": float(mz_kNm)}
            start = {key: 0.0 for key in added} if replace else _node_load(model, node)
            read: Callable[[FrameModel], dict] = lambda m: _node_load(m, node)
            add: Callable[[Any], None] = lambda b: b.add_node_load(node, **added)
        else:
            self._need_loadable(model, member)
            added = {"w_kN_m": float(w_kN_m)}
            start = {"w_kN_m": 0.0} if replace else _member_load(model, member)
            read = lambda m: _member_load(m, member)
            add = lambda b: b.add_member_load(member, added["w_kN_m"])

        def apply(backend: Any) -> None:
            if replace:
                backend.clear_loads(node=node, member=member)
            add(backend)

        expected = {key: start[key] + value for key, value in added.items()}
        return self._change(model_id, expected_revision, f"load on {node or member}", read, apply, expected)

    @staticmethod
    def _need_loadable(model: FrameModel, member: str) -> None:
        _need("member", member, [m.id for m in model.members])
        held = next(m for m in model.members if m.id == member)
        y = {n.id: n.y_m for n in model.nodes}
        if held.kind != "frame" or abs(y[held.start] - y[held.end]) > 1e-6:
            raise InvalidChangeError(f"Member {member} cannot carry a member load: it must be a horizontal frame member.",
                                     "Load its end nodes instead (node with fy_kN).")

    @tool_method
    def add_node(self, model_id: str, node: str, x_m: float, y_m: float, expected_revision: int) -> dict:
        """The fine tool: add one node at (x_m, y_m) in meters."""
        held = self._require_revision(model_id, expected_revision)
        if node in [n.id for n in held.backend.read_model().nodes]:
            raise InvalidChangeError(f"Node {node} already exists.", "Choose another node id.")
        wanted = {"x_m": float(x_m), "y_m": float(y_m)}

        def read(model: FrameModel) -> dict | None:
            found = [n for n in model.nodes if n.id == node]
            return {"x_m": found[0].x_m, "y_m": found[0].y_m} if found else None

        return self._change(model_id, expected_revision, f"node {node}", read,
                            lambda b: b.add_node(node, **wanted), wanted)

    @tool_method
    def add_member(self, model_id: str, member: str, start: str, end: str, section: str,
                   expected_revision: int, kind: str = "frame") -> dict:
        """The fine tool: add one member between two existing nodes."""
        held = self._require_revision(model_id, expected_revision)
        model = held.backend.read_model()
        if member in [m.id for m in model.members]:
            raise InvalidChangeError(f"Member {member} already exists.", "Choose another member id.")
        for node in (start, end):
            _need("node", node, [n.id for n in model.nodes])
        if start == end:
            raise InvalidChangeError(f"Member {member} would start and end at {start}.", "Name two different nodes.")
        new = Member(id=member, start=start, end=end, section=_table_name(section), kind=kind)
        wanted = {"start": start, "end": end, "section": new.section, "kind": new.kind}

        def read(model: FrameModel) -> dict | None:
            found = [m for m in model.members if m.id == member]
            return {key: getattr(found[0], key) for key in wanted} if found else None

        return self._change(model_id, expected_revision, f"member {member}", read, lambda b: b.add_member(new), wanted)

    # ---- action: the analysis, stored with its revision

    @tool_method
    def run_analysis(self, model_id: str, expected_revision: int) -> dict:
        """Analyze the model and store the results with the revision they belong to.

        The result carries its own checks: `equilibrium_error_kN` (loads plus
        reactions), and with PyNite `cross_check_error_percent`, the largest
        difference from the course solver on the same model. `verified` is
        True when both are within tolerance. An unstable model is refused
        before the program runs (rank test of cekit.frame2d.solve).
        """
        held = self._require_revision(model_id, expected_revision)
        model = held.backend.read_model()
        problems = definition_problems(model)
        if problems or not model.members:
            raise InvalidChangeError("The model cannot be analyzed: " + (" ".join(problems) or "it has no members."),
                                     "Correct the listed items, then run the analysis again.")
        reference = solve(model)  # raises UnstableModelError with a diagnosis
        result, cross = reference, None
        if self.backend != "course":
            result = self._run_program(held)
            cross = cross_check_percent(result, reference)
        warnings = []
        if result.equilibrium_error_kN > EQUILIBRIUM_TOLERANCE_KN:
            warnings.append(f"Loads and reactions do not balance: {result.equilibrium_error_kN:.3g} kN left over.")
        if cross is not None and cross > CROSS_CHECK_TOLERANCE_PERCENT:
            warnings.append(f"The two solvers differ by {cross:.3g} percent.")
        check = check_frame(model, result)
        if check.not_checked:
            warnings.append(f"No member check (section not in the course table): {_some(check.not_checked)}.")
        verified = result.equilibrium_error_kN <= EQUILIBRIUM_TOLERANCE_KN and (
            cross is None or cross <= CROSS_CHECK_TOLERANCE_PERCENT)
        held.analysis = _Analysis(held.revision, result, check, self.backend, result.equilibrium_error_kN,
                                  cross, verified, warnings)
        return self._results_envelope(model_id, held, model, top=3)

    @staticmethod
    def _run_program(held: _OpenModel) -> FrameResult:
        try:
            return held.backend.analyze()
        except Exception as error:  # the program's own failures become feedback
            raise WorkspaceError(f"The analysis program stopped: {error}",
                                 "Call diagnose, correct the model, then run the analysis again.") from error

    def _results_envelope(self, model_id: str, held: _OpenModel, model: FrameModel, top: int,
                          with_forces: bool = False, **more: Any) -> dict:
        analysis = held.analysis
        status = "ok" if analysis.verified else "verification_failed"
        return envelope(model_id, held.revision, status, analysis.verified, analysis.warnings,
                        **_digest(model, analysis, top, with_forces), **more)

    # ---- queries: they change nothing

    @tool_method
    def summary(self, model_id: str, detail: bool = False) -> dict:
        """The state digest: counts, sections in use, supports, loads, revision, and, when results exist
        for this revision, the three worst members and the largest displacement. detail=True adds
        the whole model as a FrameModel dictionary (long).
        """
        held = self._held(model_id)
        model = held.backend.read_model()
        in_use: dict[str, int] = {}
        for member in model.members:
            in_use[member.section] = in_use.get(member.section, 0) + 1
        values: dict[str, Any] = {
            "nodes": len(model.nodes),
            "members": len(model.members),
            "supports": len(model.supports),
            "member_ids": _some([m.id for m in model.members]),
            "sections_in_use": in_use,
            "supported_nodes": {s.node: "+".join(k for k in ("ux", "uy", "rz") if getattr(s, k))
                                for s in model.supports[:NAMES_SHOWN]},
            "loads": {
                "node_loads": len(model.node_loads),
                "member_loads": len(model.member_loads),
                "total_horizontal_kN": sum(load.fx_kN for load in model.node_loads),
                "total_gravity_kN": self._gravity_kN(model),
            },
            "results": "none for this revision; call run_analysis",
        }
        verified, status, warnings = None, "ok", []
        current = held.analysis is not None and held.analysis.revision == held.revision
        if current:
            values["results"] = _digest(model, held.analysis, top=3)
            verified, warnings = held.analysis.verified, held.analysis.warnings
            status = "ok" if verified else "verification_failed"
        if detail:
            values["model"] = model.model_dump(exclude_none=True)
        return envelope(model_id, held.revision, status, verified, warnings, **values)

    @staticmethod
    def _gravity_kN(model: FrameModel) -> float:
        """Total downward load in kN: member loads times length, minus upward node loads."""
        x = {n.id: n.x_m for n in model.nodes}
        span = {m.id: abs(x[m.end] - x[m.start]) for m in model.members}
        on_members = sum(load.w_kN_m * span[load.member] for load in model.member_loads)
        return on_members - sum(load.fy_kN for load in model.node_loads)

    @tool_method
    def get_results(self, model_id: str, expected_revision: int, top: int = 3, detail: bool = False) -> dict:
        """Results of the current revision in short form: checks, largest displacement, sway of each
        level, and the `top` members with the highest ratios and their forces. detail=True adds
        every displacement, reaction, and member force (long). Results of another revision are refused.
        """
        held, analysis = self._current_analysis(model_id, expected_revision)
        more = analysis.result.as_dict() if detail else {}
        more.pop("equilibrium_error_kN", None)
        return self._results_envelope(model_id, held, held.backend.read_model(), top, with_forces=True, **more)

    @tool_method
    def check_members(self, model_id: str, expected_revision: int, drift_limit_mm: float | None = None,
                      drift_factor: float = 1.0, top: int = 3) -> dict:
        """cekit.frame2d.check_frame on the results of the current revision (teaching check).

        Every member: axial plus bending interaction and shear, not above 1.0.
        Every story: drift times `drift_factor` against `drift_limit_mm` (None:
        reported, not checked). Not the beam-column check of the steel standard.
        """
        held, analysis = self._current_analysis(model_id, expected_revision)
        check = check_frame(held.backend.read_model(), analysis.result, drift_limit_mm, drift_factor)
        judged = _Analysis(analysis.revision, analysis.result, check, analysis.solver, 0.0, None, True)
        status = "ok" if analysis.verified else "verification_failed"
        return envelope(
            model_id, held.revision, status, analysis.verified, analysis.warnings,
            passes=check.passes, members_pass=check.members_pass, drift_passes=check.drift_passes,
            governing_member=check.governing_member, governing_ratio=check.governing_ratio,
            max_interaction=check.max_interaction, story_drifts_mm=check.story_drifts_mm,
            drift_limit_mm=check.drift_limit_mm, drift_factor=check.drift_factor, mass_kg=check.mass_kg,
            worst_members=_worst_members(judged, top, with_forces=False), not_checked=check.not_checked,
            scope="teaching check: no lateral-torsional buckling, no second-order effects, no beam deflection",
        )

    @tool_method
    def diagnose(self, model_id: str) -> dict:
        """Say whether the model can move, and if so which nodes move and how (cekit.frame2d.diagnose)."""
        held = self._held(model_id)
        model = held.backend.read_model()
        problems = check_model(model)
        if definition_problems(model) or not model.members:
            return envelope(model_id, held.revision, stable=None, problems=problems or ["The model has no members."])
        found = diagnose_model(model)
        return envelope(model_id, held.revision, stable=found.stable, summary=found.summary,
                        free_motions=found.free_motions, moving_nodes=found.moving_nodes[:NAMES_SHOWN],
                        untouched_nodes=found.untouched_nodes, close_node_pairs=found.close_node_pairs,
                        connected_parts=len(found.connected_parts), problems=problems)

    @tool_method
    def render_view(self, model_id: str, show_results: bool = True) -> dict:
        """Draw the current model with node and member labels; return the path of the PNG file.

        The deformed shape is added only when results exist for the current revision.
        """
        held = self._held(model_id)
        model = held.backend.read_model()
        if not model.nodes:
            raise InvalidChangeError("The model is empty: there is nothing to draw.", "Add nodes and members first.")
        current = held.analysis is not None and held.analysis.revision == held.revision
        result = held.analysis.result if (show_results and current) else None
        if self._view_folder is None:
            self._view_folder = Path(tempfile.mkdtemp(prefix="cekit_views_"))
        self._view_folder.mkdir(parents=True, exist_ok=True)
        path = render_png(model, self._view_folder / f"{model_id}_rev{held.revision}.png", result)
        return envelope(model_id, held.revision, path=str(path), shows_deformed_shape=result is not None)

    @tool_method
    def list_sections(self, max_depth_mm: float | None = None) -> dict:
        """The W shapes of the course table, lightest first: name, mass in kg/m, depth in mm."""
        rows = [{"name": s.name, "mass_kg_m": s.mass_kg_m, "d_mm": s.d_mm}
                for s in table_sections(max_depth_mm=max_depth_mm)]
        return envelope(None, None, count=len(rows), sections=rows)
