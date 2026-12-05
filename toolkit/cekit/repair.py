"""The repair step of a self-healing analysis (Session 10): a fixed list of
repairs, the code that applies one, and the rule-table baseline.

A repair is chosen, never written freely: the model (or the rule table)
returns one entry of REPAIRS with its arguments, and apply_repair changes a
copy of the frame model. Whether the repaired model is the intended one is
decided by cekit.frame2d.compare_models against the truth, not here.

    from cekit import frame2d, repair
    record = repair.diagnosis_record(model)        # facts for the repair step
    choice = repair.rule_table_repair(record)      # the baseline: no request
    fixed = repair.apply_repair(model, choice)

The rule table reads the diagnosis record only. It cannot read the request
that produced the model; that is the one thing the model call adds.
Teaching code with a stated scope; not for design.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from cekit._frame_models import member_length_m
from cekit.errors import UnstableModelError
from cekit.frame2d import (
    FrameModel,
    Member,
    Support,
    check_model,
    diagnose,
    solve,
)

__all__ = [
    "REPAIRS", "SUPPORT_FORMS", "Repair", "repair_dict", "same_repair",
    "apply_repair", "detectors", "candidate_repairs", "diagnosis_record",
    "rule_table_repair",
]

# The repair vocabulary: type -> what it does and its arguments.
REPAIRS: dict[str, str] = {
    "add_support": "Add a support at one or more nodes that have none. "
                   "Arguments: nodes (list of node ids), support ('roller', 'pin', or 'fixed').",
    "change_support": "Replace the support at one or more nodes that have one. "
                      "Arguments: nodes (list of node ids), support ('roller', 'pin', or 'fixed').",
    "add_member": "Add a member between two nodes. Arguments: start, end, section, "
                  "kind ('frame' or 'truss'), and optionally A_mm2 and I_mm4.",
    "merge_nodes": "Join two nodes that were entered at the same place. Arguments: keep, remove.",
    "flip_load": "Reverse the direction of the loads at one node or on one member. "
                 "Arguments: node or member.",
    "set_section": "Give one member a section. Arguments: member, section, and optionally "
                   "A_mm2 and I_mm4 (they replace the table values; left out, the table is used).",
    "ask_engineer": "Change nothing and ask, because the request does not settle the repair. "
                    "Arguments: question.",
}

# A support form -> (ux, uy, rz). A roller holds the vertical direction only.
SUPPORT_FORMS: dict[str, tuple[bool, bool, bool]] = {
    "roller": (False, True, False),
    "pin": (True, True, False),
    "fixed": (True, True, True),
}

ZERO_SECTION = "section property that is zero"  # the wording of check_model
MECHANISM = "moves as a mechanism"  # the wording of diagnose
SLIDE = "can slide"
BIG_CONDITION = 1e12


class Repair(BaseModel):
    """One repair, as a flat form that a language model can fill.

    Only the arguments of the chosen type are filled; the rest stay empty.
    """

    type: Literal[
        "add_support", "change_support", "add_member", "merge_nodes",
        "flip_load", "set_section", "ask_engineer",
    ] = Field(description="Which repair")
    nodes: list[str] | None = Field(default=None, description="add_support, change_support: node ids")
    support: Literal["roller", "pin", "fixed"] | None = Field(
        default=None, description="add_support, change_support: roller holds uy; pin holds ux and uy; fixed holds all"
    )
    start: str | None = Field(default=None, description="add_member: node id at the first end")
    end: str | None = Field(default=None, description="add_member: node id at the second end")
    section: str | None = Field(default=None, description="add_member, set_section: section name")
    kind: Literal["frame", "truss"] | None = Field(default=None, description="add_member: frame or truss")
    A_mm2: float | None = Field(default=None, description="add_member, set_section: area in mm^2, if not from the table")
    I_mm4: float | None = Field(default=None, description="add_member, set_section: inertia in mm^4, if not from the table")
    keep: str | None = Field(default=None, description="merge_nodes: the node id that stays")
    remove: str | None = Field(default=None, description="merge_nodes: the node id that goes")
    node: str | None = Field(default=None, description="flip_load: node whose loads are reversed")
    member: str | None = Field(default=None, description="flip_load, set_section: member id")
    question: str | None = Field(default=None, description="ask_engineer: the question")
    reason: str | None = Field(default=None, description="One sentence: why this repair")


def repair_dict(repair: Repair | dict) -> dict:
    """A repair as a plain dictionary without empty fields. Raises ValueError for an unknown type."""
    data = repair.model_dump() if isinstance(repair, BaseModel) else dict(repair)
    data = {key: value for key, value in data.items() if value is not None}
    if data.get("type") not in REPAIRS:
        raise ValueError(f"Unknown repair type {data.get('type')!r}. Choose one of: {', '.join(REPAIRS)}.")
    return data


def same_repair(a: Repair | dict | None, b: Repair | dict | None) -> bool:
    """True if two repairs do the same thing (the reason and the question are not compared)."""
    if a is None or b is None:
        return a is None and b is None
    x, y = (_canonical(repair_dict(r)) for r in (a, b))
    return x == y


def _canonical(data: dict) -> dict:
    data = {k: v for k, v in data.items() if k not in ("reason", "question")}
    if "nodes" in data:
        data["nodes"] = sorted(data["nodes"])
    if data["type"] == "add_member":
        data["start"], data["end"] = sorted((data["start"], data["end"]))
    if "section" in data:
        data["section"] = "".join(str(data["section"]).split()).upper()
    return data


# ------------------------------------------------------------ apply_repair


def _need(data: dict, *names: str) -> list:
    missing = [name for name in names if data.get(name) in (None, [], "")]
    if missing:
        raise ValueError(f"Repair {data['type']} needs: {', '.join(missing)}. {REPAIRS[data['type']]}")
    return [data[name] for name in names]


def _set_supports(model: FrameModel, data: dict, must_exist: bool) -> None:
    nodes, form = _need(data, "nodes", "support")
    if form not in SUPPORT_FORMS:
        raise ValueError(f"Unknown support {form!r}. Choose one of: {', '.join(SUPPORT_FORMS)}.")
    known = {n.id for n in model.nodes}
    supported = {s.node for s in model.supports}
    for node in nodes:
        if node not in known:
            raise ValueError(f"No node {node!r} in the model. Nodes: {', '.join(sorted(known))}.")
        if must_exist and node not in supported:
            raise ValueError(f"Node {node} has no support to change: use add_support.")
        if not must_exist and node in supported:
            raise ValueError(f"Node {node} already has a support: use change_support.")
    ux, uy, rz = SUPPORT_FORMS[form]
    model.supports = [s for s in model.supports if s.node not in nodes]
    model.supports += [Support(node=node, ux=ux, uy=uy, rz=rz) for node in nodes]
    order = {n.id: k for k, n in enumerate(model.nodes)}
    model.supports.sort(key=lambda s: order[s.node])


def _add_member(model: FrameModel, data: dict) -> None:
    start, end, section = _need(data, "start", "end", "section")
    known = {n.id for n in model.nodes}
    for node in (start, end):
        if node not in known:
            raise ValueError(f"No node {node!r} in the model. Nodes: {', '.join(sorted(known))}.")
    if start == end:
        raise ValueError("A member needs two different nodes.")
    if any({m.start, m.end} == {start, end} for m in model.members):
        raise ValueError(f"A member between {start} and {end} is already in the model.")
    used = {m.id for m in model.members}
    name = f"{start}-{end}"
    while name in used:
        name += "'"
    model.members.append(
        Member(id=name, start=start, end=end, section=section, kind=data.get("kind") or "frame",
               A_mm2=data.get("A_mm2"), I_mm4=data.get("I_mm4"))
    )


def _merge_nodes(model: FrameModel, data: dict) -> None:
    keep, remove = _need(data, "keep", "remove")
    xy = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    for node in (keep, remove):
        if node not in xy:
            raise ValueError(f"No node {node!r} in the model. Nodes: {', '.join(sorted(xy))}.")
    if keep == remove:
        raise ValueError("merge_nodes needs two different nodes.")
    gap_mm = math.dist(xy[keep], xy[remove]) * 1000
    if gap_mm > 1.0:
        raise ValueError(
            f"Nodes {keep} and {remove} are {gap_mm:.0f} mm apart: merge_nodes joins only nodes entered at the same place."
        )
    model.nodes = [n for n in model.nodes if n.id != remove]
    for member in model.members:
        member.start = keep if member.start == remove else member.start
        member.end = keep if member.end == remove else member.end
    model.members = [m for m in model.members if m.start != m.end]
    held = {d: any(getattr(s, d) for s in model.supports if s.node in (keep, remove)) for d in ("ux", "uy", "rz")}
    had_support = any(s.node in (keep, remove) for s in model.supports)
    model.supports = [s for s in model.supports if s.node not in (keep, remove)]
    if had_support:
        model.supports.append(Support(node=keep, **held))
    for load in model.node_loads:
        load.node = keep if load.node == remove else load.node


def _flip_load(model: FrameModel, data: dict) -> None:
    node, member = data.get("node"), data.get("member")
    if (node is None) == (member is None):
        raise ValueError("flip_load needs a node or a member (one of the two).")
    if node is not None:
        loads = [load for load in model.node_loads if load.node == node]
        if not loads:
            raise ValueError(f"No load at node {node!r}.")
        for load in loads:
            load.fx_kN, load.fy_kN, load.mz_kNm = -load.fx_kN, -load.fy_kN, -load.mz_kNm
        return
    loads = [load for load in model.member_loads if load.member == member]
    if not loads:
        raise ValueError(f"No load on member {member!r}.")
    for load in loads:
        load.w_kN_m = -load.w_kN_m


def _set_section(model: FrameModel, data: dict) -> None:
    member_id, section = _need(data, "member", "section")
    for member in model.members:
        if member.id == member_id:
            member.section = section
            member.A_mm2, member.I_mm4 = data.get("A_mm2"), data.get("I_mm4")
            return
    raise ValueError(f"No member {member_id!r} in the model.")


def apply_repair(model: FrameModel, repair: Repair | dict) -> FrameModel:
    """Apply one repair to a copy of the model and return the copy.

    The given model is not changed. ask_engineer changes nothing: the copy is
    returned as it is, and the loop that called stops and asks. A repair that
    cannot be applied (a missing node, a support that is already there, ...)
    raises ValueError with a message that says what to change. The function
    does not judge the result: run the detectors on the returned model.
    """
    data = repair_dict(repair)
    fixed = model.model_copy(deep=True)
    kind = data["type"]
    if kind == "add_support":
        _set_supports(fixed, data, must_exist=False)
    elif kind == "change_support":
        _set_supports(fixed, data, must_exist=True)
    elif kind == "add_member":
        _add_member(fixed, data)
    elif kind == "merge_nodes":
        _merge_nodes(fixed, data)
    elif kind == "flip_load":
        _flip_load(fixed, data)
    elif kind == "set_section":
        _set_section(fixed, data)
    return fixed


# --------------------------------------------------------------- detectors


def detectors(model: FrameModel) -> dict[str, bool]:
    """Which detector fires for this model, cheapest first. All are code.

    definition: check_model reports a problem other than the support count
    (a node entered twice, a zero section property, a part not connected, ...).
    count: fewer than three restrained directions. rank: the model can be
    assembled and its stiffness matrix is singular. any: one of the three.
    No detector fires for a wrong load direction: the structure is sound.
    """
    problems = check_model(model)
    count = any("restrained directions" in p for p in problems)
    definition = any("restrained directions" not in p for p in problems)
    try:
        solve(model)
        rank = False
    except UnstableModelError:
        rank = True
    except ValueError:
        rank = False  # cannot be assembled: the definition detector has it
    return {"definition": definition, "count": count, "rank": rank, "any": definition or count or rank}


# -------------------------------------------------------- candidate repairs


def _passes_detectors(model: FrameModel) -> bool:
    return not detectors(model)["any"]


def _signature(member: Member) -> tuple:
    return (member.section, member.kind, member.A_mm2, member.I_mm4)


def _member_arguments(signature: tuple) -> dict:
    section, kind, area, inertia = signature
    arguments = {"section": section, "kind": kind, "A_mm2": area, "I_mm4": inertia}
    return {key: value for key, value in arguments.items() if value is not None}


def _is_vertical(xy: dict, start: str, end: str) -> bool:
    return abs(xy[start][0] - xy[end][0]) < 1e-3


def _signatures(model: FrameModel, xy: dict, vertical: bool, skip: str | None = None) -> list[tuple]:
    """Section signatures in use, those of members with the same direction first, most used first."""
    usable = [m for m in model.members if m.id != skip and m.start in xy and m.end in xy
              and (m.A_mm2 is None or m.A_mm2 > 0) and (m.I_mm4 is None or m.I_mm4 > 0)]
    alike = Counter(_signature(m) for m in usable if _is_vertical(xy, m.start, m.end) == vertical)
    others = Counter(_signature(m) for m in usable)
    ordered = [s for s, _ in alike.most_common()]
    return ordered + [s for s, _ in others.most_common() if s not in ordered]


def _support_nodes(model: FrameModel, xy: dict) -> list[str]:
    """Unsupported nodes where a support is plausible: the lowest level and the free ends.

    Ordered by height, then by distance from the supports already there
    (farthest first), then by the order of the model.
    """
    supported = {s.node for s in model.supports}
    degree = Counter(end for m in model.members for end in (m.start, m.end))
    lowest = min(y for _, y in xy.values())
    nodes = [n.id for n in model.nodes if n.id not in supported and (xy[n.id][1] - lowest < 1e-3 or degree[n.id] <= 1)]
    anchors = [xy[s] for s in supported if s in xy]
    far = {n: min((math.dist(xy[n], a) for a in anchors), default=0.0) for n in nodes}
    order = {n.id: k for k, n in enumerate(model.nodes)}
    return sorted(nodes, key=lambda n: (round(xy[n][1], 3), -round(far[n], 3), order[n]))


def _form_of(support: Support) -> str | None:
    held = (support.ux, support.uy, support.rz)
    return next((name for name, form in SUPPORT_FORMS.items() if form == held), None)


def _support_candidates(model: FrameModel, xy: dict) -> list[dict]:
    truss_only = {n.id for n in model.nodes} - {e for m in model.members if m.kind == "frame" for e in (m.start, m.end)}
    found = []
    for support in model.supports:
        for form in SUPPORT_FORMS:
            if form != _form_of(support) and not (form == "fixed" and support.node in truss_only):
                found.append({"type": "change_support", "nodes": [support.node], "support": form})
    if len(model.supports) > 1 and len({(s.ux, s.uy, s.rz) for s in model.supports}) == 1:
        everyone = [s.node for s in model.supports]
        for form in SUPPORT_FORMS:
            if form != _form_of(model.supports[0]) and not (form == "fixed" and set(everyone) & truss_only):
                found.append({"type": "change_support", "nodes": everyone, "support": form})
    for node in _support_nodes(model, xy):
        for form in SUPPORT_FORMS:
            if not (form == "fixed" and node in truss_only):
                found.append({"type": "add_support", "nodes": [node], "support": form})
    return found


def _on_segment(p: tuple, a: tuple, b: tuple) -> bool:
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    dot = (p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])
    return abs(cross) < 1e-6 and 1e-9 < dot < math.dist(a, b) ** 2 - 1e-9


def _member_candidates(model: FrameModel, xy: dict) -> list[dict]:
    joined = {frozenset((m.start, m.end)) for m in model.members}
    ids = [n.id for n in model.nodes]
    pairs = []
    for k, a in enumerate(ids):
        for b in ids[k + 1 :]:
            if frozenset((a, b)) in joined or math.dist(xy[a], xy[b]) < 1e-3:
                continue
            if any(_on_segment(xy[c], xy[a], xy[b]) for c in ids if c not in (a, b)):
                continue  # another node lies on the line between them
            pairs.append((round(math.dist(xy[a], xy[b]), 6), a, b))
    found = []
    for _, a, b in sorted(pairs, key=lambda pair: pair[0]):
        for signature in _signatures(model, xy, _is_vertical(xy, a, b))[:2]:
            found.append({"type": "add_member", "start": a, "end": b, **_member_arguments(signature)})
    return found


def _section_candidates(model: FrameModel, xy: dict) -> list[dict]:
    found = []
    for member in model.members:
        if not any(member.id in p and ZERO_SECTION in p for p in check_model(model)):
            continue
        own = {"type": "set_section", "member": member.id, "section": member.section}
        options = [own] + [
            {"type": "set_section", "member": member.id,
             **{k: v for k, v in _member_arguments(s).items() if k != "kind"}}
            for s in _signatures(model, xy, _is_vertical(xy, member.start, member.end), skip=member.id)
            if s[1] == member.kind
        ]
        found += [o for k, o in enumerate(options) if o not in options[:k]]
    return found


def candidate_repairs(model: FrameModel, limit: int = 12) -> list[dict]:
    """The repairs offered to the repair step for this model, as plain dictionaries.

    Code tries the repairs of REPAIRS with arguments taken from the model
    itself and keeps those after which every detector passes (check_model is
    clean and the stiffness matrix has full rank). When no detector fires on
    the model as it is, the list holds one flip_load per loaded node and
    member instead, since a wrong direction is all that such a model can
    hide from the detectors. ask_engineer is always the last entry.

    The list says which repairs make the model solvable. It does not say
    which one was intended: several usually pass, and only the request tells
    them apart. At most `limit` repairs are listed before ask_engineer.
    The repair step may also write a repair that is not in the list.
    """
    ask = {"type": "ask_engineer"}
    xy = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    if any(m.start not in xy or m.end not in xy for m in model.members):
        return [ask]
    if _passes_detectors(model):
        flips = [{"type": "flip_load", "node": node} for node in dict.fromkeys(l.node for l in model.node_loads)]
        flips += [{"type": "flip_load", "member": m} for m in dict.fromkeys(l.member for l in model.member_loads)]
        return flips[:limit] + [ask]
    pairs = [(a, b) for a in xy for b in xy if a < b and math.dist(xy[a], xy[b]) * 1000 < 1.0]
    order = {n.id: k for k, n in enumerate(model.nodes)}
    merges = [
        {"type": "merge_nodes", "keep": min(pair, key=order.get), "remove": max(pair, key=order.get)} for pair in pairs
    ]
    tries = merges + _section_candidates(model, xy) + _support_candidates(model, xy) + _member_candidates(model, xy)
    kept = []
    for repair in tries:
        try:
            if _passes_detectors(apply_repair(model, repair)):
                kept.append(repair)
        except (ValueError, KeyError):
            continue
    return kept[:limit] + [ask]


# -------------------------------------------------------- diagnosis record


def diagnosis_record(model: FrameModel) -> dict:
    """Everything the repair step is told about a model, as plain data.

    The fields of cekit.frame2d.diagnose (the condition number is replaced by
    a flag, because its value differs between machines), plus `problems` from
    check_model, `detectors`, the `supports` now in the model, and
    `candidate_repairs`. If the model cannot be assembled (an unknown or zero
    section, a missing node), diagnose has nothing to compute: the stability
    fields are None and `cannot_assemble` holds the reason.

    The record holds no word of the request. rule_table_repair reads this
    record and nothing else.
    """
    try:
        fields = diagnose(model).as_dict()
        fields["ill_conditioned"] = bool(fields.pop("condition_number") > BIG_CONDITION)
        fields["cannot_assemble"] = None
    except (ValueError, KeyError) as error:
        fields = dict.fromkeys(
            ("stable", "free_directions", "rank", "restrained_directions", "connected_parts", "untouched_nodes",
             "close_node_pairs", "free_motions", "moving_nodes", "summary", "ill_conditioned")
        )
        fields["cannot_assemble"] = str(error)
    fields["problems"] = check_model(model)
    fields["detectors"] = detectors(model)
    fields["supports"] = [s.model_dump() for s in model.supports]
    fields["candidate_repairs"] = candidate_repairs(model)
    return fields


# ---------------------------------------------------------- the rule table


def _restraints_added(repair: dict, supports: list[dict]) -> int:
    now = {s["node"]: (s["ux"], s["uy"], s["rz"]) for s in supports}
    form = SUPPORT_FORMS[repair["support"]]
    return sum(
        sum(1 for new, old in zip(form, now.get(node, (False, False, False))) if new and not old)
        for node in repair["nodes"]
    )


def _restraints_removed(repair: dict, supports: list[dict]) -> int:
    now = {s["node"]: (s["ux"], s["uy"], s["rz"]) for s in supports}
    form = SUPPORT_FORMS[repair["support"]]
    return sum(
        sum(1 for new, old in zip(form, now.get(node, (False, False, False))) if old and not new)
        for node in repair["nodes"]
    )


def rule_table_repair(diagnosis: dict) -> dict | None:
    """The static baseline: choose a repair from the diagnosis record alone.

    `diagnosis` is the dictionary of diagnosis_record. The rules, in order:

    1. No detector fired: return None. The table has nothing to act on (so it
       never finds a wrong load direction).
    2. Two nodes at the same place: merge them.
    3. A member with a zero section property: give it a section, the name it
       already carries if the table knows it, else the one most used by
       members of the same direction.
    4. A part not connected, or a part that moves as a mechanism: add the
       shortest member that makes every detector pass.
    5. The whole model slides or rotates (or several motions at once): change
       or add supports with the fewest new restraints that make every
       detector pass, removing none; a slide prefers changing a support that
       is there, a rotation prefers adding one. Ties: the first in the list.
    6. Nothing fits: ask_engineer.

    Every choice comes from `candidate_repairs`, so the table never proposes
    a repair that leaves the model unstable. It never reads the request, so
    among repairs that all pass it can only take the smallest change.
    """
    if not diagnosis["detectors"]["any"]:
        return None
    offered = [r for r in diagnosis["candidate_repairs"] if r["type"] != "ask_engineer"]

    def first(kind: str) -> dict | None:
        return next((r for r in offered if r["type"] == kind), None)

    problems = diagnosis["problems"]
    motions = diagnosis["free_motions"] or []
    choice = None
    if diagnosis["close_node_pairs"] or any("same place" in p for p in problems):
        choice = first("merge_nodes")
    if choice is None and any(ZERO_SECTION in p for p in problems):
        choice = first("set_section")
    if choice is None and (any("Not connected" in p for p in problems) or any(MECHANISM in m for m in motions)):
        choice = first("add_member")
    if choice is None:
        supports = diagnosis["supports"]
        slide = len(motions) == 1 and SLIDE in motions[0]
        prefer = ("change_support", "add_support") if slide else ("add_support", "change_support")
        options = [
            r for r in offered
            if r["type"] in prefer and _restraints_removed(r, supports) == 0
        ]
        if options:
            choice = min(options, key=lambda r: (_restraints_added(r, supports), prefer.index(r["type"])))
    if choice is None:
        choice = first("add_member") or first("set_section")
    if choice is None:
        return {"type": "ask_engineer", "question": "No repair in the list fits the diagnosis. What was intended?",
                "reason": "rule table: nothing fits"}
    return {**choice, "reason": "rule table: the smallest change after which every detector passes"}
