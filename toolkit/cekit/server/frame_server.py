"""The frame tool server of Session 9 (pattern P19): FrameWorkspace offered as tools.

Run it:    python -m cekit.server.frame_server [--backend pynite|course]
Test it:   python -m cekit.server.protocol_check

The server talks on standard input and output, so it prints nothing else to
standard output; logging goes to standard error. The protocol keeps no session
between calls: an open model is named by its handle, `model_id`, in every call.

Query tools change nothing. Action tools change a model or its stored results,
and every action that changes a model needs `expected_revision`. The labels
(`ToolAnnotations`) are hints for the host; the adapter is what enforces them.
Inputs are flat (numbers, strings, lists) so that any model service can take
the schemas. Units: m, kN, kN/m in; mm, kN, kN m out. Teaching checks; not for design.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Callable, Literal

from mcp.server import MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

from cekit.frame2d import FrameModel
from cekit.server.workspace import BACKENDS, FrameWorkspace

server = MCPServer(
    "Frame tools",
    instructions="Inputs use SI units. Read the summary before changing a model. "
                 "Pass the current revision with every change.",
    log_level="WARNING",
)
ws = FrameWorkspace()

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
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structuredContent=payload,
        isError=payload["status"] != "ok",
    )


# ------------------------------------------------------------------ queries


@server.tool(annotations=QUERY)
def get_summary(model_id: str, detail: bool = False) -> CallToolResult:
    """Read the current model: counts, sections, loads, revision, and the worst members if results exist.
    detail=true adds every node, member, support, and load (long; ask for it only when needed)."""
    return tool_result(lambda: ws.summary(model_id, detail))


@server.tool(annotations=QUERY)
def get_results(model_id: str, expected_revision: int, top: int = 3, detail: bool = False) -> CallToolResult:
    """Read the analysis results of the current revision: sway of each level in mm, the largest
    displacement, and the `top` members with the highest ratios and their forces in kN and kN m.
    Results of an older revision are refused. detail=true adds every displacement, reaction, and
    member force (long)."""
    return tool_result(lambda: ws.get_results(model_id, expected_revision, top, detail))


@server.tool(annotations=QUERY)
def check_members(model_id: str, expected_revision: int, drift_limit_mm: float = 0.0,
                  drift_factor: float = 1.0, top: int = 3) -> CallToolResult:
    """Teaching check of every member (axial plus bending, and shear, not above 1.0) and of the story
    drift: sway times drift_factor against drift_limit_mm (0 means no drift limit). Needs results of
    the current revision. Not the beam-column check of the steel standard."""
    limit = drift_limit_mm if drift_limit_mm > 0 else None
    return tool_result(lambda: ws.check_members(model_id, expected_revision, limit, drift_factor, top))


@server.tool(annotations=QUERY)
def diagnose(model_id: str) -> CallToolResult:
    """Say whether the model can move without resistance, and if so which nodes move and in which direction."""
    return tool_result(lambda: ws.diagnose(model_id))


@server.tool(annotations=QUERY)
def render_view(model_id: str) -> CallToolResult:
    """Draw the current model with node and member labels (and the deformed shape if results are
    current). Returns the picture as image content and the path of the PNG file."""
    result = tool_result(lambda: ws.render_view(model_id))
    if not result.is_error:
        png = Path(result.structured_content["path"]).read_bytes()
        result.content.append(ImageContent(type="image", data=base64.b64encode(png).decode("ascii"),
                                           mimeType="image/png"))
    return result


@server.tool(annotations=QUERY)
def list_sections(max_depth_mm: float = 0.0) -> CallToolResult:
    """List the W shapes of the course table, lightest first, with mass in kg/m and depth in mm.
    max_depth_mm keeps shapes no deeper than that value (0 means no limit)."""
    return tool_result(lambda: ws.list_sections(max_depth_mm if max_depth_mm > 0 else None))


# ------------------------------------------------------------------ actions


@server.tool(annotations=ACT)
def create_frame(model_id: str, bays: int, stories: int, bay_width_m: float, story_height_m: float,
                 column_section: str, beam_section: str, base: Literal["fixed", "pinned"],
                 story_loads_kN: list[float], beam_loads_kN_m: list[float]) -> CallToolResult:
    """Create a regular frame in one call; code computes every node and member. story_loads_kN:
    horizontal load at each level, first level first, at the left column line. beam_loads_kN_m: gravity
    load on the beams of each level. Names: node N21 is on column line 2 at level 1 (both counted
    from 0); column C12 is on line 1 in story 2; beam B21 is in bay 2 at level 1. Starts at revision 1."""
    spec = dict(bays=bays, stories=stories, bay_width_m=bay_width_m, story_height_m=story_height_m,
                column_section=column_section, beam_section=beam_section, base=base,
                story_loads_kN=story_loads_kN, beam_loads_kN_m=beam_loads_kN_m)
    return tool_result(lambda: ws.create_frame(spec, model_id))


@server.tool(annotations=ACT)
def create_model(model_id: str, model_json: str = "") -> CallToolResult:
    """Create a model from a whole frame model written as JSON text (its form is the resource
    frame://input-schema), or an empty model when model_json is empty, to be filled with add_node,
    add_member, set_support, and add_load. Starts at revision 1."""
    empty = {"nodes": [], "members": [], "supports": []}
    return tool_result(lambda: ws.create(json.loads(model_json) if model_json.strip() else empty, model_id))


@server.tool(annotations=ACT)
def close_model(model_id: str) -> CallToolResult:
    """Close a model and forget its results."""
    return tool_result(lambda: ws.close(model_id))


@server.tool(annotations=ACT)
def set_section(model_id: str, member: str, section: str, expected_revision: int) -> CallToolResult:
    """Change one member's section. Returns what the model now holds and the new revision."""
    return tool_result(lambda: ws.set_section(model_id, member, section, expected_revision))


@server.tool(annotations=ACT)
def set_sections(model_id: str, sections: dict[str, str], expected_revision: int) -> CallToolResult:
    """Change the sections of several members in one call, for example {"C01": "W310x39", "C11": "W310x39"}.
    All are changed or none. Returns what the model now holds and the new revision."""
    return tool_result(lambda: ws.set_sections(model_id, sections, expected_revision))


@server.tool(annotations=ACT)
def set_support(model_id: str, node: str, ux: bool, uy: bool, rz: bool, expected_revision: int) -> CallToolResult:
    """Set which movements a support prevents at one node: ux horizontal, uy vertical, rz rotation.
    Fixed is true, true, true; pinned is true, true, false; all false removes the support."""
    return tool_result(lambda: ws.set_support(model_id, node, ux, uy, rz, expected_revision))


@server.tool(annotations=ACT)
def add_load(model_id: str, expected_revision: int, node: str = "", fx_kN: float = 0.0, fy_kN: float = 0.0,
             mz_kNm: float = 0.0, member: str = "", w_kN_m: float = 0.0, replace: bool = False) -> CallToolResult:
    """Add a load at a node (fx_kN to the right, fy_kN up, mz_kNm counterclockwise) or a uniform gravity
    load on a horizontal member (w_kN_m, positive downward). Name a node or a member, not both. Loads
    add up; replace=true first removes the loads already there. Returns the total load now held."""
    return tool_result(lambda: ws.add_load(model_id, expected_revision, node, fx_kN, fy_kN, mz_kNm,
                                           member, w_kN_m, replace))


@server.tool(annotations=ACT)
def add_node(model_id: str, node: str, x_m: float, y_m: float, expected_revision: int) -> CallToolResult:
    """Add one node at x_m (to the right) and y_m (up), in meters. For regular frames prefer create_frame."""
    return tool_result(lambda: ws.add_node(model_id, node, x_m, y_m, expected_revision))


@server.tool(annotations=ACT)
def add_member(model_id: str, member: str, start: str, end: str, section: str, expected_revision: int,
               kind: Literal["frame", "truss"] = "frame") -> CallToolResult:
    """Add one member between two existing nodes. kind "truss" carries axial force only."""
    return tool_result(lambda: ws.add_member(model_id, member, start, end, section, expected_revision, kind))


@server.tool(annotations=ACT)
def run_analysis(model_id: str, expected_revision: int) -> CallToolResult:
    """Analyze the model (linear, first-order) and store the results for this revision. Returns the
    sway of each level, the worst members, equilibrium_error_kN, cross_check_error_percent (difference
    from a second, independent solver) and verified. An unstable model is refused with a diagnosis."""
    return tool_result(lambda: ws.run_analysis(model_id, expected_revision))


# ----------------------------------------------------------------- resource


@server.resource("frame://input-schema", mime_type="application/json")
def input_schema() -> str:
    """The input form of a frame model, with units."""
    return json.dumps(FrameModel.model_json_schema())


def use_backend(backend: str) -> FrameWorkspace:
    """Start a fresh workspace on the named backend ('pynite' or 'course') for the tools above."""
    global ws
    ws = FrameWorkspace(backend)
    return ws


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Frame tool server on standard input and output.")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="pynite",
                        help="the program behind the tools (default: pynite)")
    use_backend(parser.parse_args(argv).backend)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
