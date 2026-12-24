"""Data models of a plane frame, the generator of regular frames, and the checks
that need no solving. Import these names from cekit.frame2d.

The classes are Pydantic models, so the same classes serve as structured-output
schemas: a language model fills them, and code checks and solves them.

Units of a model: meters and kilonewtons. Positive x is to the right, positive
y is up. Teaching code with a stated scope; not for design.
"""

from __future__ import annotations

import math
from typing import Literal

import networkx as nx
from pydantic import BaseModel, Field, model_validator

from cekit.sections import get_section

CLOSE_NODES_MM = 1.0  # two nodes closer than this are reported as one place


class Node(BaseModel):
    """A joint of the model."""

    id: str = Field(description="Unique name of the node, for example N2")
    x_m: float = Field(description="Horizontal position in meters, positive to the right")
    y_m: float = Field(description="Vertical position in meters, positive up")


class Member(BaseModel):
    """A straight member between two nodes."""

    id: str = Field(description="Unique name of the member, for example C1 or B1")
    start: str = Field(description="Id of the node at the first end")
    end: str = Field(description="Id of the node at the second end")
    section: str = Field(description="Section name from the course table, for example W410x60")
    kind: Literal["frame", "truss"] = Field(
        default="frame",
        description="frame: carries axial force, shear, and moment. truss: axial force only, pinned ends",
    )
    A_mm2: float | None = Field(
        default=None,
        description="Optional cross-section area in mm^2; replaces the table value in the analysis",
    )
    I_mm4: float | None = Field(
        default=None,
        description="Optional moment of inertia in mm^4; replaces the table value in the analysis",
    )


class Support(BaseModel):
    """The restrained directions at one node."""

    node: str = Field(description="Id of the supported node")
    ux: bool = Field(description="True if horizontal movement is prevented")
    uy: bool = Field(description="True if vertical movement is prevented")
    rz: bool = Field(description="True if rotation is prevented")


class NodeLoad(BaseModel):
    """Forces and a moment applied at one node."""

    node: str = Field(description="Id of the loaded node")
    fx_kN: float = Field(default=0, description="Horizontal force in kN, positive to the right")
    fy_kN: float = Field(default=0, description="Vertical force in kN, positive up")
    mz_kNm: float = Field(default=0, description="Moment in kN m, positive counterclockwise")


class MemberLoad(BaseModel):
    """A uniform gravity load on a horizontal frame member."""

    member: str = Field(description="Id of the loaded member (it must be horizontal)")
    w_kN_m: float = Field(description="Gravity load in kN per meter of member, positive downward")


class FrameModel(BaseModel):
    """A complete plane frame or truss model: geometry, supports, and one load case."""

    nodes: list[Node] = Field(description="All nodes")
    members: list[Member] = Field(description="All members")
    supports: list[Support] = Field(description="All supports")
    node_loads: list[NodeLoad] = Field(default_factory=list, description="Loads at nodes")
    member_loads: list[MemberLoad] = Field(default_factory=list, description="Uniform loads on members")
    E_MPa: float = Field(default=200000, description="Modulus of elasticity in MPa, one value for all members")


class FrameSpec(BaseModel):
    """The few parameters of a regular frame. make_frame builds the model from them."""

    bays: int = Field(ge=1, le=9, description="Number of bays (1 to 9)")
    stories: int = Field(ge=1, le=9, description="Number of stories (1 to 9)")
    bay_width_m: float = Field(gt=0, description="Width of every bay in meters")
    story_height_m: float = Field(gt=0, description="Height of every story in meters")
    column_section: str = Field(description="Section name of every column, for example W250x73")
    beam_section: str = Field(description="Section name of every beam, for example W410x60")
    base: Literal["fixed", "pinned"] = Field(description="Support at every column base")
    story_loads_kN: list[float] = Field(
        description="Horizontal load in kN at each level, first level first, positive to the right; "
        "applied at the left column line"
    )
    beam_loads_kN_m: list[float] = Field(
        description="Gravity load in kN/m on the beams of each level, first level first, positive downward"
    )

    @model_validator(mode="after")
    def _one_load_per_level(self) -> "FrameSpec":
        for name in ("story_loads_kN", "beam_loads_kN_m"):
            if len(getattr(self, name)) != self.stories:
                raise ValueError(
                    f"{name} needs one value per level: {self.stories} values for "
                    f"{self.stories} stories, got {len(getattr(self, name))}."
                )
        return self


def make_frame(spec: FrameSpec) -> FrameModel:
    """Build a regular frame from its parameters. Code computes every coordinate.

    Names: node N21 is on column line 2 (0 at the left) at level 1 (0 at the
    base); column C12 is on line 1 in story 2; beam B21 is in bay 2 at level 1.
    Horizontal story loads act at the left column line. Units: m, kN, kN/m.
    """
    lines = range(spec.bays + 1)
    levels = range(spec.stories + 1)
    nodes = [
        Node(id=f"N{i}{j}", x_m=i * spec.bay_width_m, y_m=j * spec.story_height_m)
        for i in lines
        for j in levels
    ]
    columns = [
        Member(id=f"C{i}{j}", start=f"N{i}{j - 1}", end=f"N{i}{j}", section=spec.column_section)
        for i in lines
        for j in levels[1:]
    ]
    beams = [
        Member(id=f"B{i}{j}", start=f"N{i - 1}{j}", end=f"N{i}{j}", section=spec.beam_section)
        for j in levels[1:]
        for i in lines[1:]
    ]
    supports = [Support(node=f"N{i}0", ux=True, uy=True, rz=spec.base == "fixed") for i in lines]
    node_loads = [
        NodeLoad(node=f"N0{j}", fx_kN=spec.story_loads_kN[j - 1])
        for j in levels[1:]
        if spec.story_loads_kN[j - 1] != 0
    ]
    member_loads = [
        MemberLoad(member=f"B{i}{j}", w_kN_m=spec.beam_loads_kN_m[j - 1])
        for j in levels[1:]
        for i in lines[1:]
        if spec.beam_loads_kN_m[j - 1] != 0
    ]
    return FrameModel(
        nodes=nodes,
        members=columns + beams,
        supports=supports,
        node_loads=node_loads,
        member_loads=member_loads,
    )


# ----------------------------------------------------------------- helpers


def member_length_m(model: FrameModel, member: Member) -> float:
    """Length of a member in meters, from the coordinates of its end nodes."""
    xy = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    (x1, y1), (x2, y2) = xy[member.start], xy[member.end]
    return math.hypot(x2 - x1, y2 - y1)


def section_properties(member: Member) -> tuple[float, float]:
    """Return (A in mm^2, I in mm^4) used in the analysis of one member.

    The values come from the course table by section name, unless the member
    carries its own A_mm2 or I_mm4. A truss member needs only an area, so its
    I is returned as 0. An unknown section name raises KeyError.
    """
    need_table = member.A_mm2 is None or (member.kind == "frame" and member.I_mm4 is None)
    table = get_section(member.section) if need_table else None
    area = member.A_mm2 if member.A_mm2 is not None else table.A_mm2
    if member.kind == "truss":
        return area, 0.0
    inertia = member.I_mm4 if member.I_mm4 is not None else table.Ix_mm4
    return area, inertia


def restrained_directions(model: FrameModel) -> int:
    """Count the restrained directions (ux, uy, rz) over all supports."""
    held = {(s.node, d) for s in model.supports for d in ("ux", "uy", "rz") if getattr(s, d)}
    return len(held)


def connected_parts(model: FrameModel) -> list[list[str]]:
    """Groups of node ids joined by members, largest group first."""
    graph = nx.Graph()
    graph.add_nodes_from(n.id for n in model.nodes)
    known = set(graph.nodes)
    graph.add_edges_from((m.start, m.end) for m in model.members if m.start in known and m.end in known)
    order = {n.id: k for k, n in enumerate(model.nodes)}
    parts = [sorted(part, key=order.get) for part in nx.connected_components(graph)]
    return sorted(parts, key=lambda part: (-len(part), order[part[0]]))


def close_node_pairs(model: FrameModel) -> list[list[str]]:
    """Pairs of nodes closer than 1 mm (usually one joint entered twice)."""
    pairs = []
    for k, a in enumerate(model.nodes):
        for b in model.nodes[k + 1 :]:
            if math.hypot(a.x_m - b.x_m, a.y_m - b.y_m) * 1000 < CLOSE_NODES_MM:
                pairs.append([a.id, b.id])
    return pairs


# ------------------------------------------------------------- check_model


def _duplicates(ids: list[str]) -> list[str]:
    return sorted({i for i in ids if ids.count(i) > 1})


def definition_problems(model: FrameModel) -> list[str]:
    """Problems that make the model impossible to assemble (names, lengths, sections)."""
    problems: list[str] = []
    for what, ids in (("node", [n.id for n in model.nodes]), ("member", [m.id for m in model.members])):
        problems += [f"Two {what}s have the id {i}." for i in _duplicates(ids)]
    xy = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    member_ids = {m.id: m for m in model.members}
    for m in model.members:
        missing = [end for end in (m.start, m.end) if end not in xy]
        if missing:
            problems.append(f"Member {m.id} names a missing node: {', '.join(missing)}.")
        elif member_length_m(model, m) * 1000 < CLOSE_NODES_MM:
            problems.append(f"Member {m.id} has zero length (from {m.start} to {m.end}).")
        problems += _section_problems(m)
    for s in model.supports:
        if s.node not in xy:
            problems.append(f"A support names a missing node: {s.node}.")
    for load in model.node_loads:
        if load.node not in xy:
            problems.append(f"A node load names a missing node: {load.node}.")
    for load in model.member_loads:
        problems += _member_load_problems(model, load, member_ids, xy)
    return problems


def _section_problems(member: Member) -> list[str]:
    try:
        area, inertia = section_properties(member)
    except KeyError as error:
        return [f"Member {member.id}: {error.args[0]}"]
    if area <= 0 or (member.kind == "frame" and inertia <= 0):
        return [f"Member {member.id} has a section property that is zero or negative."]
    return []


def _member_load_problems(model: FrameModel, load: MemberLoad, members: dict, xy: dict) -> list[str]:
    member = members.get(load.member)
    if member is None:
        return [f"A member load names a missing member: {load.member}."]
    if member.start not in xy or member.end not in xy:
        return []
    if member.kind == "truss":
        return [f"Member load on {member.id}, which is a truss member: load its nodes instead."]
    if abs(xy[member.start][1] - xy[member.end][1]) * 1000 > CLOSE_NODES_MM:
        return [f"Member load on {member.id}, which is not horizontal."]
    return []


def check_model(model: FrameModel) -> list[str]:
    """List the problems that can be found without solving. Empty means ready to solve.

    Checked: ids used twice, a member, support, or load that names a missing
    node or member, two nodes at the same place, a member of zero length, an
    unknown or zero section, fewer than three restrained directions, a part
    not connected to the rest, and a member load on a member that is not
    horizontal. Passing this check does not prove that the model is stable:
    solve tests the rank of the stiffness matrix as well.
    """
    problems = definition_problems(model)
    for a, b in close_node_pairs(model):
        problems.append(f"Nodes {a} and {b} are at the same place.")
    count = restrained_directions(model)
    if count < 3:
        problems.append(
            f"Only {count} restrained directions: a plane structure needs at least three to be stable."
        )
    parts = connected_parts(model)
    for part in parts[1:]:
        problems.append(f"Not connected to the rest of the model: {', '.join(part)}.")
    return problems
