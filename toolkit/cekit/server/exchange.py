"""Fast against slow: count the calls and the characters of an exchange, with no model.

Every tool call costs an agent one call of the model, and every result is
added to the context it pays for again at each later step. This helper builds
the same frame twice through the tools of the frame server,

    fast   one `create_frame` call, then the analysis and the short results
    slow   `add_node`, `add_member`, `set_support`, `add_load` one by one, then
           the analysis and the long results (`detail=true`)

and counts calls and characters. The counts are exact and repeat on every run:
they are properties of the interface, not of a model. Tokens, seconds, and
whether a model gets the frame right have to be measured with a model (Lab 9).

    from cekit.server.exchange import compare_exchange
    for row in compare_exchange():
        print(row)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

from cekit.frame2d import FrameModel, FrameSpec, compare_models, make_frame

Call = tuple[str, dict]

# The frame of slide 9.3-2 and Lab 9: 30 nodes, 44 members, 6 supports. The sections and loads are
# example inputs for counting calls; this is not a checked design.
FIVE_BY_FOUR = FrameSpec(
    bays=5, stories=4, bay_width_m=6.0, story_height_m=4.0, column_section="W310x97", beam_section="W410x60",
    base="fixed", story_loads_kN=[30.0, 30.0, 30.0, 20.0], beam_loads_kN_m=[30.0, 30.0, 30.0, 18.0],
)
NEEDS_REVISION = {"set_section", "set_sections", "set_support", "add_load", "add_node", "add_member",
                  "run_analysis", "get_results", "check_members"}


def coarse_calls(spec: FrameSpec, model_id: str = "fast") -> list[Call]:
    """The fast build: one call of the coarse tool."""
    return [("create_frame", {"model_id": model_id, **spec.model_dump()})]


def fine_calls(spec: FrameSpec, model_id: str = "slow") -> list[Call]:
    """The slow build of the same frame: one call per node, member, support, and load."""
    model = make_frame(spec)
    calls: list[Call] = [("create_model", {"model_id": model_id})]
    calls += [("add_node", {"node": n.id, "x_m": n.x_m, "y_m": n.y_m}) for n in model.nodes]
    calls += [("add_member", {"member": m.id, "start": m.start, "end": m.end, "section": m.section})
              for m in model.members]
    calls += [("set_support", {"node": s.node, "ux": s.ux, "uy": s.uy, "rz": s.rz}) for s in model.supports]
    calls += [("add_load", {"node": load.node, "fx_kN": load.fx_kN}) for load in model.node_loads]
    calls += [("add_load", {"member": load.member, "w_kN_m": load.w_kN_m}) for load in model.member_loads]
    return [(name, {"model_id": model_id, **args}) for name, args in calls]


def analysis_calls(model_id: str, detail: bool) -> list[Call]:
    """Analyze and read the results: the digest (short) or every value (long)."""
    return [("run_analysis", {"model_id": model_id}), ("get_results", {"model_id": model_id, "detail": detail})]


@dataclass
class ExchangeCount:
    """What one sequence of tool calls cost, before any model is involved."""

    label: str
    calls: int = 0
    argument_chars: int = 0  # the JSON text of all arguments
    result_chars: int = 0  # the JSON text of all results
    errors: int = 0
    revision: int | None = None

    def with_revision(self, name: str, arguments: dict) -> dict:
        """The arguments of the next call, with the revision the last result reported."""
        return {**arguments, "expected_revision": self.revision} if name in NEEDS_REVISION else arguments

    def note(self, arguments: dict, result: dict) -> None:
        self.calls += 1
        self.argument_chars += len(json.dumps(arguments))
        self.result_chars += len(json.dumps(result))
        self.errors += result.get("status") != "ok"
        self.revision = result.get("revision", self.revision)

    def as_dict(self) -> dict:
        return asdict(self)


def run_calls(call: Callable[[str, dict], dict], calls: list[Call], label: str) -> ExchangeCount:
    """Make the calls in order through `call(tool_name, arguments) -> envelope`, and count."""
    count = ExchangeCount(label)
    for name, arguments in calls:
        arguments = count.with_revision(name, arguments)
        count.note(arguments, call(name, arguments))
    return count


async def run_calls_on_server(session: Any, calls: list[Call], label: str) -> ExchangeCount:
    """The same count through a running server (`session` is an open mcp.ClientSession)."""
    count = ExchangeCount(label)
    for name, arguments in calls:
        arguments = count.with_revision(name, arguments)
        result = await session.call_tool(name, arguments)
        count.note(arguments, result.structured_content or {"status": "error"})
    return count


def local_caller(backend: str = "course") -> Callable[[str, dict], dict]:
    """Call the server's tool functions in this process: the same envelopes, no protocol in between."""
    from cekit.server import frame_server

    frame_server.use_backend(backend)
    return lambda name, arguments: getattr(frame_server, name)(**arguments).structured_content


def compare_exchange(spec: FrameSpec = FIVE_BY_FOUR, backend: str = "course", analyze: bool = True) -> list[dict]:
    """Build one frame the fast way and the slow way; return one row of counts for each.

    Each row: label, calls, argument_chars, result_chars, errors, the counts of
    nodes, members, and supports the server then holds, and `same_as_intended`
    (cekit.frame2d.compare_models against make_frame(spec)).
    """
    call = local_caller(backend)
    rows = []
    for label, build, detail in (("fast", coarse_calls, False), ("slow", fine_calls, True)):
        calls = build(spec, label) + (analysis_calls(label, detail) if analyze else [])
        count = run_calls(call, calls, label)
        held = FrameModel.model_validate(call("get_summary", {"model_id": label, "detail": True})["model"])
        row = count.as_dict() | {"nodes": len(held.nodes), "members": len(held.members),
                                 "supports": len(held.supports),
                                 "same_as_intended": compare_models(make_frame(spec), held).equal}
        row.pop("revision")
        rows.append(row)
    return rows


if __name__ == "__main__":
    for line in compare_exchange():
        print(line)
