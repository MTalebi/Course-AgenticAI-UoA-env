"""Structures as graphs (example E6): the joint graph of a frame, and a load takedown.

Two different graphs live here.

1. `structure_graph(model)`: joints are nodes and members are edges. One line
   of NetworkX then answers "is everything connected?".
2. A load path: things (panels, beams, girders, columns) and the relation
   "is supported by". A language model can extract those relations from a text
   (`Element` and `SupportEdge` are the forms it fills). `takedown` then
   computes every share in code. No form here has a field for a share.

How `takedown` places loads (the convention; read it before you use `at_m`)
---------------------------------------------------------------------------
- A panel carries `load in kPa x length_m x width_m` and passes half of it to
  each of its two supports. On the supporting beam that half is a uniform line
  load over the whole length of the beam, so its resultant sits at midspan.
- A beam or a girder is simply supported at its two ends. Each of its two
  support edges is one end: `end="first"` or `end="second"`. When `end` is not
  given, the edge listed first in `edges` is the first end.
- When a member (or a column) lands on a beam or girder, it lands as a point
  load at `at_m`, measured in meters from the FIRST end of the member below.
  That edge must state `at_m`; code does not guess a position.
- Every load P on a member at distance x from its first end goes to the ends by
  the lever rule: P (L - x) / L to the first end and P x / L to the second,
  with L the `length_m` of the member. A uniform load has x = L / 2, so a beam
  that carries only panel loads gives half to each end, and its length is then
  not needed.
- A column passes all it receives to the one thing below it, or to the ground
  when nothing is below it. `at_m` is ignored when the support is a column.

Scope: gravity loads on one floor (or floors stacked through columns), simply
supported members, panels that span one way between two parallel supports and
load them over their full length. Self-weight is whatever the kPa value
includes. A teaching function, not a design tool.

Units: m, kPa, kN.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal

import networkx as nx
from pydantic import BaseModel, Field

from cekit.errors import LoadPathError

__all__ = [
    "Element", "SupportEdge", "LoadPathError", "check_load_path", "load_path_graph",
    "takedown", "floor_bay_E6", "floor_bay_E6b", "structure_graph",
]

MEMBER_KINDS = ("beam", "girder")
EQUILIBRIUM_TOLERANCE = 1e-9  # relative; top load against bottom load


class Element(BaseModel):
    """One thing in a load path: a slab panel, a beam, a girder, or a column."""

    id: str = Field(description="Short unique name as written in the text, for example S1, B2, G1, C3.")
    kind: Literal["panel", "beam", "girder", "column"] = Field(
        description="panel: a slab area. beam: carries panels. girder: carries beams. column: carries members down."
    )
    length_m: float | None = Field(
        default=None, gt=0,
        description="Stated length in meters: the span of a beam or girder, the long side of a panel. Null if not stated.",
    )
    width_m: float | None = Field(
        default=None, gt=0,
        description="Panels only: the stated width in meters, measured between its two supports. Null otherwise.",
    )
    use: str | None = Field(
        default=None,
        description="Panels only: the use of the area in the words of the text (for example 'office'). Null if not stated.",
    )


class SupportEdge(BaseModel):
    """One relation: `supported` is supported by `by`."""

    supported: str = Field(description="id of the element that is carried.")
    by: str = Field(description="id of the element that carries it.")
    end: Literal["first", "second"] | None = Field(
        default=None,
        description="Which end of the supported beam or girder rests here. Null for panels and columns, or if not stated.",
    )
    at_m: float | None = Field(
        default=None, ge=0,
        description=(
            "Where the supported element lands on `by`, in meters from the first end of `by`, "
            "as the text states it. Null when `by` is a column or the text gives no position."
        ),
    )


def _as_elements(elements: Iterable[Any]) -> list[Element]:
    return [e if isinstance(e, Element) else Element.model_validate(e) for e in elements]


def _as_edges(edges: Iterable[Any]) -> list[SupportEdge]:
    return [e if isinstance(e, SupportEdge) else SupportEdge.model_validate(e) for e in edges]


def load_path_graph(elements: Iterable[Any], edges: Iterable[Any]) -> nx.DiGraph:
    """The load path as a directed graph: an edge points from the supported thing to its support.

    Node attributes: kind, length_m, width_m, use. Edge attributes: end, at_m.
    Edges that name an unknown element are left out (check_load_path reports them).
    """
    graph = nx.DiGraph()
    for e in _as_elements(elements):
        graph.add_node(e.id, kind=e.kind, length_m=e.length_m, width_m=e.width_m, use=e.use)
    for edge in _as_edges(edges):
        if edge.supported in graph and edge.by in graph:
            graph.add_edge(edge.supported, edge.by, end=edge.end, at_m=edge.at_m)
    return graph


def _member_ends(member: Element, supports: list[SupportEdge]) -> tuple[SupportEdge, SupportEdge] | str:
    """Order the two support edges of a beam or girder as (first end, second end), or say why not."""
    a, b = supports
    if a.end is not None and a.end == b.end:
        return (
            f"{member.id}: both supports ({a.by} and {b.by}) are marked as its {a.end} end. "
            "Mark one 'first' and the other 'second', or leave both empty."
        )
    if a.end == "second" or b.end == "first":
        return b, a
    return a, b


def check_load_path(
    elements: Iterable[Any], edges: Iterable[Any], panel_loads_kPa: dict[str, float] | None = None
) -> list[str]:
    """Problems that stop a takedown, found without computing anything.

    An empty list means "ready for takedown". Each line names the element and
    says what to change, so it can go back to a language model as it is.
    With panel_loads_kPa the loads are checked too (one per panel, not negative).
    """
    elements, edges = _as_elements(elements), _as_edges(edges)
    problems: list[str] = []

    by_id: dict[str, Element] = {}
    for e in elements:
        if e.id in by_id:
            problems.append(f"{e.id}: this id is used by more than one element. Give every element its own id.")
        by_id[e.id] = e
    known = ", ".join(by_id) or "none"

    supports: dict[str, list[SupportEdge]] = {i: [] for i in by_id}
    carried: dict[str, list[SupportEdge]] = {i: [] for i in by_id}
    seen: set[tuple[str, str]] = set()
    for edge in edges:
        unknown = [name for name in (edge.supported, edge.by) if name not in by_id]
        if unknown:
            problems.append(
                f"Edge {edge.supported} -> {edge.by}: no element has the id {' or '.join(map(repr, unknown))}. "
                f"Known ids: {known}."
            )
            continue
        if edge.supported == edge.by:
            problems.append(f"{edge.supported}: an element cannot support itself. Remove this edge.")
            continue
        if (edge.supported, edge.by) in seen:
            problems.append(f"Edge {edge.supported} -> {edge.by} is listed twice. List each support once.")
            continue
        seen.add((edge.supported, edge.by))
        supports[edge.supported].append(edge)
        carried[edge.by].append(edge)

    for e in elements:
        mine = supports[e.id]
        names = ", ".join(s.by for s in mine) or "none"
        if e.kind == "panel":
            if len(mine) != 2:
                problems.append(
                    f"{e.id}: a panel needs exactly two supports (the two beams it spans between); "
                    f"it has {len(mine)} ({names})."
                )
            if e.length_m is None or e.width_m is None:
                problems.append(f"{e.id}: a panel needs length_m and width_m; its area times the load is what it carries.")
            for s in mine:
                if by_id[s.by].kind not in MEMBER_KINDS:
                    problems.append(
                        f"{e.id}: a panel rests on beams or girders, but {s.by} is a {by_id[s.by].kind}. "
                        "Name the beam between them."
                    )
            if carried[e.id]:
                problems.append(
                    f"{e.id}: a panel supports nothing in this graph, but "
                    f"{', '.join(c.supported for c in carried[e.id])} is said to rest on it. Check the direction of the edge."
                )
        elif e.kind in MEMBER_KINDS:
            if len(mine) != 2:
                problems.append(
                    f"{e.id}: a {e.kind} needs exactly two supports, one at each end; it has {len(mine)} ({names})."
                )
            else:
                ordered = _member_ends(e, mine)
                if isinstance(ordered, str):
                    problems.append(ordered)
            landings = [c for c in carried[e.id] if by_id[c.supported].kind != "panel"]
            if landings and e.length_m is None:
                problems.append(
                    f"{e.id}: {', '.join(c.supported for c in landings)} lands on it, so the lever rule needs its length_m."
                )
            for c in landings:
                if c.at_m is None:
                    problems.append(
                        f"Edge {c.supported} -> {e.id}: at_m is missing. State where {c.supported} lands on {e.id}, "
                        f"in meters from the first end of {e.id}. Code does not guess a position."
                    )
                elif e.length_m is not None and c.at_m > e.length_m + 1e-9:
                    problems.append(
                        f"Edge {c.supported} -> {e.id}: at_m = {c.at_m:g} m is beyond the length of {e.id} ({e.length_m:g} m)."
                    )
        else:  # column
            if len(mine) > 1:
                problems.append(
                    f"{e.id}: a column rests on at most one thing (or on the ground: no edge); it has {len(mine)} ({names})."
                )
            for s in mine:
                if by_id[s.by].kind == "panel":
                    problems.append(f"{e.id}: a column cannot rest on the panel {s.by}.")

    graph = load_path_graph(elements, edges)
    try:
        cycle = nx.find_cycle(graph)
    except nx.NetworkXNoCycle:
        cycle = []
    if cycle:
        path = " -> ".join([cycle[0][0]] + [v for _, v in cycle])
        problems.append(
            f"The supports form a cycle: {path}. A load path only goes down; remove or reverse one of these edges."
        )

    if panel_loads_kPa is not None:
        for e in elements:
            if e.kind == "panel" and e.id not in panel_loads_kPa:
                problems.append(f"{e.id}: no load in panel_loads_kPa. Give the factored area load of every panel in kPa.")
        for name, q in panel_loads_kPa.items():
            if name not in by_id or by_id[name].kind != "panel":
                problems.append(f"panel_loads_kPa names {name!r}, which is not a panel in the element list.")
            elif not q >= 0:
                problems.append(f"{name}: the load must be zero or more kPa (downward); got {q!r}.")
    return problems


def takedown(
    elements: Iterable[Any], edges: Iterable[Any], panel_loads_kPa: dict[str, float]
) -> dict[str, float]:
    """Pass the panel loads down the load path; return the load each element carries, in kN.

    elements: Element objects (or plain dictionaries with the same fields).
    edges: SupportEdge objects (or dictionaries): "supported is supported by by".
    panel_loads_kPa: the area load of every panel in kPa, already factored if
        factored column loads are wanted.

    Returns {element id: total load it carries in kN}, in the topological
    order in which the loads were passed down (every element after all that
    rests on it). For a column on the ground the value is its load at the base.

    The rules are in the module docstring: a panel gives half to each of its
    two supports; a beam or girder is simply supported and shares every load
    between its two ends by the lever rule, from the position `at_m` at which
    the load lands. There is no share argument: shares are never an input.

    Before any arithmetic it runs check_load_path. If that finds a problem
    (a beam without two supports, a cycle, a missing position, ...) it raises
    LoadPathError, whose message lists every problem and what to change.
    After the arithmetic it checks that the load reaching the ground equals
    the load on the panels.
    """
    elements, edges = _as_elements(elements), _as_edges(edges)
    problems = check_load_path(elements, edges, panel_loads_kPa)
    if problems:
        raise LoadPathError(
            "The load path cannot be computed. Fix these and call takedown again:\n- " + "\n- ".join(problems),
            problems,
        )

    by_id = {e.id: e for e in elements}
    supports: dict[str, list[SupportEdge]] = {i: [] for i in by_id}
    for edge in edges:
        supports[edge.supported].append(edge)

    # What lands on each element: (load in kN, distance from its first end in m, or None for a uniform load).
    arriving: dict[str, list[tuple[float, float | None]]] = {i: [] for i in by_id}
    carries: dict[str, float] = {}

    for name in nx.topological_sort(load_path_graph(elements, edges)):
        e, mine = by_id[name], supports[name]
        if e.kind == "panel":
            total = panel_loads_kPa[name] * e.length_m * e.width_m
            for s in mine:
                arriving[s.by].append((total / 2, None))
        else:
            total = sum(load for load, _ in arriving[name])
            if e.kind == "column":
                for s in mine:
                    arriving[s.by].append((total, s.at_m))
            else:
                first, second = _member_ends(e, mine)
                to_second = sum(
                    load * (0.5 if x is None else x / e.length_m) for load, x in arriving[name]
                )
                arriving[first.by].append((total - to_second, first.at_m))
                arriving[second.by].append((to_second, second.at_m))
        carries[name] = total

    top = sum(carries[e.id] for e in elements if e.kind == "panel")
    bottom = sum(carries[e.id] for e in elements if e.kind != "panel" and not supports[e.id])
    if abs(top - bottom) > EQUILIBRIUM_TOLERANCE * max(1.0, top):
        raise LoadPathError(
            f"Internal check failed: {top:.6g} kN on the panels but {bottom:.6g} kN at the bottom of the load path."
        )
    return carries


def _bay(x2_m: float, uses: tuple[str, str], dead_kPa: float = 4.0) -> tuple[list[Element], list[SupportEdge], dict[str, float]]:
    """The 6 m by 8 m bay of Section 7 with the middle beam B2 at x2_m from the C1 side."""
    from cekit.guide import live_load_kPa
    from cekit.steel import DEAD_FACTOR, LIVE_FACTOR

    bay_m, length_m = 6.0, 8.0
    elements = [
        Element(id="S1", kind="panel", length_m=length_m, width_m=x2_m, use=uses[0]),
        Element(id="S2", kind="panel", length_m=length_m, width_m=bay_m - x2_m, use=uses[1]),
        Element(id="B1", kind="beam", length_m=length_m),
        Element(id="B2", kind="beam", length_m=length_m),
        Element(id="B3", kind="beam", length_m=length_m),
        Element(id="G1", kind="girder", length_m=bay_m),
        Element(id="G2", kind="girder", length_m=bay_m),
        Element(id="C1", kind="column"),
        Element(id="C2", kind="column"),
        Element(id="C3", kind="column"),
        Element(id="C4", kind="column"),
    ]
    edges = [
        SupportEdge(supported="S1", by="B1"),
        SupportEdge(supported="S1", by="B2"),
        SupportEdge(supported="S2", by="B2"),
        SupportEdge(supported="S2", by="B3"),
        SupportEdge(supported="B1", by="C1", end="first"),
        SupportEdge(supported="B1", by="C3", end="second"),
        SupportEdge(supported="B3", by="C2", end="first"),
        SupportEdge(supported="B3", by="C4", end="second"),
        SupportEdge(supported="B2", by="G1", end="first", at_m=x2_m),
        SupportEdge(supported="B2", by="G2", end="second", at_m=x2_m),
        SupportEdge(supported="G1", by="C1", end="first"),
        SupportEdge(supported="G1", by="C2", end="second"),
        SupportEdge(supported="G2", by="C3", end="first"),
        SupportEdge(supported="G2", by="C4", end="second"),
    ]
    loads = {
        panel: DEAD_FACTOR * dead_kPa + LIVE_FACTOR * live_load_kPa(use)
        for panel, use in zip(("S1", "S2"), uses)
    }
    return elements, edges, loads


def floor_bay_E6() -> tuple[list[Element], list[SupportEdge], dict[str, float]]:
    """Example E6, the symmetric bay: (elements, edges, panel_loads_kPa).

    A 6 m by 8 m bay. Panels S1 and S2 (3 m by 8 m, office) span between the
    beams B1, B2, B3. B1 and B3 frame into the corner columns; B2 lands at
    midspan (3 m) of the girders G1 (on C1, C2) and G2 (on C3, C4).
    Dead 4.0 kPa, live 2.4 kPa (office, from the guide's table), factored
    1.25 x 4.0 + 1.5 x 2.4 = 8.6 kPa. takedown gives 103.2 kN on every column.
    """
    return _bay(3.0, ("office", "office"))


def floor_bay_E6b() -> tuple[list[Element], list[SupportEdge], dict[str, float]]:
    """Example E6b, the off-center bay: (elements, edges, panel_loads_kPa).

    As E6, but B2 is 2 m from the C1 side, so S1 is 2 m wide (office, 8.6 kPa)
    and S2 is 4 m wide and a storage area (light storage, live 4.8 kPa,
    factored 12.2 kPa). takedown gives 122.4 kN on C1 and C3 and 141.6 kN on
    C2 and C4, 528.0 kN in all.
    """
    return _bay(2.0, ("office", "light storage"))


def structure_graph(model: Any) -> nx.Graph:
    """A frame model as a graph: joints are nodes, members are edges.

    model: a cekit.frame2d.FrameModel, or any object (or dictionary) with
    `nodes` (each with `id`, and optionally `x_m`, `y_m`) and `members` (each
    with `id`, `start`, `end`, and optionally `section`, `kind`).

    Node attributes: x_m, y_m when the model has them. Edge attributes: id,
    section, kind, and `ids` (the ids of all members between the same two
    joints; normally one). Every node of the model is in the graph, also one
    that no member touches, so `networkx.is_connected(g)` and
    `networkx.number_connected_components(g)` answer "is everything connected?".

    A member that names a joint missing from `nodes` raises ValueError, with
    the member and the known joints in the message.
    """
    def get(item: Any, name: str, default: Any = None) -> Any:
        return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)

    graph = nx.Graph()
    for node in get(model, "nodes", []) or []:
        attributes = {k: get(node, k) for k in ("x_m", "y_m") if get(node, k) is not None}
        graph.add_node(get(node, "id"), **attributes)
    for member in get(model, "members", []) or []:
        member_id, start, end = get(member, "id"), get(member, "start"), get(member, "end")
        missing = [n for n in (start, end) if n not in graph]
        if missing:
            raise ValueError(
                f"Member {member_id} names the joint {' and '.join(map(repr, missing))}, which is not in the model's nodes. "
                f"Known joints: {', '.join(map(str, graph.nodes))}."
            )
        if graph.has_edge(start, end):
            graph[start][end]["ids"].append(member_id)
        else:
            graph.add_edge(
                start, end, id=member_id, ids=[member_id],
                section=get(member, "section"), kind=get(member, "kind"),
            )
    return graph
