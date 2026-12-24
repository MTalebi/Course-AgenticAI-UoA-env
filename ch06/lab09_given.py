"""Lab 9, the given part: an adapter over PyNite and a tool server with every tool but one.

    lab       the adapter: frame models kept open in PyNite, each with a revision number
    server    the tool server; ten tools are registered below
    held(model_id), ok(...), refuse(...)   what you need to write the eleventh tool, set_section

Read this file before you write your tool: every tool below has the same three
lines, and `tool_result` is the helper of pattern P19. The server prints nothing
to standard output except protocol messages. Units: m, kN, kN/m in; mm, kN,
kN m out. Teaching checks; not for design.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Literal

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from cekit.server.workspace import FrameWorkspace, envelope

server = MCPServer("Lab 9 frame tools",
                   instructions="Inputs use SI units. Read the summary before changing a model. "
                                "Pass the current revision with every change.",
                   log_level="WARNING")
lab = FrameWorkspace("pynite")          # the adapter; PyNite is the program behind it

QUERY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
ACT = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def tool_result(operation: Callable[[], dict]) -> CallToolResult:
    """Run one adapter call and wrap its envelope; a failure becomes feedback, not a crash."""
    try:
        payload = operation()
    except Exception as exc:
        payload = {"status": "error", "warnings": [],
                   "error": {"code": type(exc).__name__, "message": str(exc),
                             "recovery": getattr(exc, "recovery", "")}}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))],
                          structuredContent=payload, isError=payload["status"] != "ok")


# ---- what you need for your own tool ------------------------------------------------
def held(model_id: str) -> Any:
    """The open model: `.backend` is the program (PyNite) and `.revision` the current revision.

    `.backend.read_model()` returns what PyNite now holds, as a FrameModel
    (its `.members` have `.id` and `.section`). `.backend.set_section(member,
    section)` changes one member inside PyNite. You raise `.revision` yourself.
    An unknown model_id raises an error whose message lists the open models.
    """
    return lab._held(model_id)


def ok(model_id: str, revision: int, verified: bool | None = None, **values: Any) -> dict:
    """The envelope of a call that worked: status, warnings, model_id, revision, verified, your values."""
    return envelope(model_id, revision, "ok", verified, **values)


def refuse(model_id: str, code: str, message: str, recovery: str) -> dict:
    """The envelope of a refused call: what failed and what to do next. Nothing must have changed."""
    revision = lab._models[model_id].revision if model_id in lab._models else None
    return envelope(model_id, revision, "error", False,
                    error={"code": code, "message": message, "recovery": recovery})


# ---- the ten given tools ----------------------------------------------------------
@server.tool(annotations=ACT)
def create_frame(model_id: str, bays: int, stories: int, bay_width_m: float, story_height_m: float,
                 column_section: str, beam_section: str, base: Literal["fixed", "pinned"],
                 story_loads_kN: list[float], beam_loads_kN_m: list[float]) -> CallToolResult:
    """Create a regular frame in one call; code computes every node and member. Names: node N21 is on
    column line 2 at level 1 (both counted from 0); column C12 is on line 1 in story 2; beam B21 is in
    bay 2 at level 1. Starts at revision 1."""
    spec = dict(bays=bays, stories=stories, bay_width_m=bay_width_m, story_height_m=story_height_m,
                column_section=column_section, beam_section=beam_section, base=base,
                story_loads_kN=story_loads_kN, beam_loads_kN_m=beam_loads_kN_m)
    return tool_result(lambda: lab.create_frame(spec, model_id))


@server.tool(annotations=ACT)
def create_model(model_id: str) -> CallToolResult:
    """Create an empty model, to be filled with add_node, add_member, set_support, add_load. Revision 1."""
    return tool_result(lambda: lab.create({"nodes": [], "members": [], "supports": []}, model_id))


@server.tool(annotations=QUERY)
def get_summary(model_id: str, detail: bool = False) -> CallToolResult:
    """Read the current model: counts, sections, loads, revision. detail=true adds the whole model (long)."""
    return tool_result(lambda: lab.summary(model_id, detail))


@server.tool(annotations=ACT)
def run_analysis(model_id: str, expected_revision: int) -> CallToolResult:
    """Analyze the model and store the results for this revision. Returns the sway of each level, the
    worst members, equilibrium_error_kN, cross_check_error_percent (difference from a second solver)."""
    return tool_result(lambda: lab.run_analysis(model_id, expected_revision))


@server.tool(annotations=QUERY)
def check_members(model_id: str, expected_revision: int, drift_limit_mm: float = 0.0,
                  drift_factor: float = 1.0) -> CallToolResult:
    """Teaching check of every member and of the story drift: sway times drift_factor against
    drift_limit_mm (0 means no drift limit). Needs results of the current revision."""
    limit = drift_limit_mm if drift_limit_mm > 0 else None
    return tool_result(lambda: lab.check_members(model_id, expected_revision, limit, drift_factor))


@server.tool(annotations=QUERY)
def list_sections(max_depth_mm: float = 0.0) -> CallToolResult:
    """List the W shapes of the course table, lightest first. max_depth_mm=0 means no limit."""
    return tool_result(lambda: lab.list_sections(max_depth_mm if max_depth_mm > 0 else None))


@server.tool(annotations=ACT)
def add_node(model_id: str, node: str, x_m: float, y_m: float, expected_revision: int) -> CallToolResult:
    """Add one node at x_m (to the right) and y_m (up), in meters."""
    return tool_result(lambda: lab.add_node(model_id, node, x_m, y_m, expected_revision))


@server.tool(annotations=ACT)
def add_member(model_id: str, member: str, start: str, end: str, section: str,
               expected_revision: int) -> CallToolResult:
    """Add one frame member between two existing nodes."""
    return tool_result(lambda: lab.add_member(model_id, member, start, end, section, expected_revision))


@server.tool(annotations=ACT)
def set_support(model_id: str, node: str, ux: bool, uy: bool, rz: bool, expected_revision: int) -> CallToolResult:
    """Set which movements a support prevents at one node: ux horizontal, uy vertical, rz rotation."""
    return tool_result(lambda: lab.set_support(model_id, node, ux, uy, rz, expected_revision))


@server.tool(annotations=ACT)
def add_load(model_id: str, expected_revision: int, node: str = "", fx_kN: float = 0.0,
             member: str = "", w_kN_m: float = 0.0) -> CallToolResult:
    """Add a horizontal load at a node (fx_kN, to the right) or a uniform gravity load on a beam (w_kN_m)."""
    return tool_result(lambda: lab.add_load(model_id, expected_revision, node, fx_kN, 0.0, 0.0, member, w_kN_m))
