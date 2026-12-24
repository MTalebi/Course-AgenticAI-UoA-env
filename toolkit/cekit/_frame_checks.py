"""check_frame, best_design, and compare_models. Import these names from cekit.frame2d.

check_frame is what "every member passes" means everywhere in the course: the
teaching member check of cekit.steel.check_member for every member, and the
drift of every story. It is NOT the beam-column check of the steel standard,
and it has no beam deflection check. Teaching code; not for design.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

from cekit._frame_models import FrameModel, Member, member_length_m
from cekit._frame_solver import FrameResult, member_extremes, solve
from cekit._frame_stiffness import build_system, local_stiffness
from cekit.sections import Section, get_section
from cekit.steel import MemberCheck, check_member

# ---------------------------------------------------------------- check_frame


@dataclass
class FrameCheck:
    """Result of check_frame. Units are in the field names.

    story_drifts_mm are already multiplied by drift_factor, lowest story
    first. governing_ratio is the largest of the interaction and shear ratios
    over all members (None if the governing member is outside the scope of the
    check). not_checked lists members whose section is not in the course table.
    """

    members: dict[str, MemberCheck]
    story_drifts_mm: list[float]
    drift_limit_mm: float | None
    drift_factor: float
    drift_passes: bool
    members_pass: bool
    passes: bool
    governing_member: str
    governing_ratio: float | None
    max_interaction: float | None
    mass_kg: float
    not_checked: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        """Plain data for a tool result."""
        data = asdict(self)
        data["members"] = {name: check.as_dict() for name, check in self.members.items()}
        return data


def story_levels(model: FrameModel) -> list[list[str]]:
    """Node ids grouped by height, lowest level first (heights compared to the millimeter)."""
    by_height: dict[int, list[str]] = {}
    for node in model.nodes:
        by_height.setdefault(round(node.y_m * 1000), []).append(node.id)
    return [by_height[height] for height in sorted(by_height)]


def story_drifts(sway_by_level_mm: list[float], drift_factor: float) -> list[float]:
    """Drift of each story: the difference of the sways of its two levels, times the factor."""
    pairs = zip(sway_by_level_mm[1:], sway_by_level_mm[:-1])
    return [abs(upper - lower) * drift_factor for upper, lower in pairs]


def _table_section(member: Member) -> Section | None:
    try:
        return get_section(member.section)
    except KeyError:
        return None


def _worst(checks: dict[str, MemberCheck]) -> tuple[str, float | None, float | None]:
    """(governing member, its ratio, the largest interaction ratio). Out of scope governs first."""
    for name, check in checks.items():
        if not check.in_scope:
            return name, None, None
    ratio = {name: max(c.interaction_ratio, c.shear_ratio) for name, c in checks.items()}
    governing = max(ratio, key=ratio.get)
    return governing, ratio[governing], max(c.interaction_ratio for c in checks.values())


def check_frame(
    model: FrameModel,
    result: FrameResult,
    drift_limit_mm: float | None = None,
    drift_factor: float = 1.0,
) -> FrameCheck:
    """Check every member and every story of a solved frame (teaching check).

    Members: cekit.steel.check_member with the member's axial force, largest
    moment, and largest shear from `result`, its own length, and Fy = 350 MPa.
    Drift: the sway of a level is the largest horizontal displacement of its
    nodes; the drift of a story is the difference between its two levels,
    multiplied by `drift_factor` (for example 0.625 to go from factored to
    service horizontal load) and compared with `drift_limit_mm`. With no limit
    the drift is reported and not checked. mass_kg adds length times mass per
    meter over the members whose section is in the course table.
    """
    checks, not_checked, mass = {}, [], 0.0
    for member in model.members:
        section = _table_section(member)
        if section is None:
            not_checked.append(member.id)
            continue
        f = result.member_forces[member.id]
        checks[member.id] = check_member(section, f.length_mm, f.compression_kN, f.max_moment_kNm, f.max_shear_kN)
        mass += member_length_m(model, member) * section.mass_kg_m
    sways = [max(abs(result.displacements[n].ux_mm) for n in level) for level in story_levels(model)]
    drifts = story_drifts(sways, drift_factor)
    drift_ok = drift_limit_mm is None or all(d <= drift_limit_mm for d in drifts)
    members_ok = not not_checked and all(c.passes for c in checks.values())
    governing, ratio, interaction = _worst(checks) if checks else ("", None, None)
    return FrameCheck(
        members=checks,
        story_drifts_mm=drifts,
        drift_limit_mm=drift_limit_mm,
        drift_factor=drift_factor,
        drift_passes=drift_ok,
        members_pass=members_ok,
        passes=drift_ok and members_ok,
        governing_member=governing,
        governing_ratio=ratio,
        max_interaction=interaction,
        mass_kg=mass,
        not_checked=not_checked,
    )


# ---------------------------------------------------------------- best_design


@dataclass
class Design:
    """One passing design of best_design: the section of each group and its results."""

    sections: dict[str, str]
    mass_kg: float
    story_drifts_mm: list[float]
    max_interaction: float
    governing_member: str

    def as_dict(self) -> dict:
        return asdict(self)


class DesignList(list):
    """The passing designs, lightest first, with the number of analyses that were run."""

    analyses: int = 0

    def as_dict(self) -> dict:
        return {"analyses": self.analyses, "passing": len(self), "designs": [d.as_dict() for d in self]}


class _FastFrame:
    """The same analysis as solve, prepared so that only the sections change.

    The stiffness of a member is EA times one fixed matrix plus EI times
    another (see local_stiffness). Those fixed matrices are built once here,
    added up per group, and each trial design then costs a few matrix
    additions and one small solve. A test compares the result with solve.
    """

    def __init__(self, model: FrameModel, groups: dict[str, list[str]]) -> None:
        solve(model)  # raises UnstableModelError or ValueError before the search starts
        self.system = system = build_system(model)
        self.E = model.E_MPa
        self.free = system.free
        self.F_free = system.F[self.free]
        group_of = {member: g for g, group in enumerate(groups.values()) for member in group}
        self.group_index = np.array([group_of.get(el.id, -1) for el in system.elements])
        n = len(self.free)
        self.K_fixed = np.zeros((n, n))
        self.K_axial = np.zeros((len(groups), n, n))
        self.K_bending = np.zeros((len(groups), n, n))
        position = {dof: k for k, dof in enumerate(self.free)}
        for el, g in zip(system.elements, self.group_index):
            rows = [k for k, dof in enumerate(el.dofs) if dof in position]
            where = [position[el.dofs[k]] for k in rows]
            pick = np.ix_(rows, rows)
            if g < 0:
                self.K_fixed[np.ix_(where, where)] += el.k_global[pick]
                continue
            bending = 0.0 if el.kind == "truss" else 1.0
            self.K_axial[g][np.ix_(where, where)] += (el.T.T @ local_stiffness(1.0, 0.0, el.L) @ el.T)[pick]
            self.K_bending[g][np.ix_(where, where)] += (el.T.T @ local_stiffness(0.0, bending, el.L) @ el.T)[pick]
        self.dofs = np.array([el.dofs for el in system.elements])
        self.G_axial = np.array([local_stiffness(1.0, 0.0, el.L) @ el.T for el in system.elements])
        self.G_bending = np.array(
            [local_stiffness(0.0, 0.0 if el.kind == "truss" else 1.0, el.L) @ el.T for el in system.elements]
        )
        self.fixed_end = np.array([el.fixed_end for el in system.elements])
        self.EA_start = np.array([el.EA for el in system.elements])
        self.EI_start = np.array([el.EI for el in system.elements])

    def analyze(self, areas_mm2: list[float], inertias_mm4: list[float]) -> tuple[np.ndarray, np.ndarray]:
        """Solve for one design. Returns (all displacements, end forces per member in N and N mm)."""
        EA_group = self.E * np.asarray(areas_mm2)
        EI_group = self.E * np.asarray(inertias_mm4)
        K = self.K_fixed + np.tensordot(EA_group, self.K_axial, 1) + np.tensordot(EI_group, self.K_bending, 1)
        U = np.zeros(len(self.system.F))
        U[self.free] = np.linalg.solve(K, self.F_free)
        grouped = self.group_index >= 0
        EA = np.where(grouped, EA_group[self.group_index], self.EA_start)
        EI = np.where(grouped, EI_group[self.group_index], self.EI_start)
        d = U[self.dofs]
        forces = EA[:, None] * np.einsum("mij,mj->mi", self.G_axial, d)
        forces += EI[:, None] * np.einsum("mij,mj->mi", self.G_bending, d)
        return U, forces - self.fixed_end


def _check_groups(model: FrameModel, groups: dict[str, list[str]], candidates: dict[str, list[str]]) -> None:
    ids = {m.id for m in model.members}
    listed = [member for group in groups.values() for member in group]
    unknown = sorted(set(listed) - ids)
    if unknown:
        raise ValueError(f"groups name members that are not in the model: {', '.join(unknown)}.")
    if len(listed) != len(set(listed)):
        raise ValueError("A member is listed in more than one group.")
    if set(groups) != set(candidates):
        raise ValueError("groups and candidates must have the same keys.")


def best_design(
    model: FrameModel,
    groups: dict[str, list[str]],
    candidates: dict[str, list[str]],
    drift_limit_mm: float | None = None,
    drift_factor: float = 1.0,
) -> DesignList:
    """Try every combination of candidate sections and return the passing designs, lightest first.

    groups: group name -> ids of the members that share one section.
    candidates: group name -> section names to try for that group.
    A design passes when check_frame would pass it (the teaching member check
    for every member and the story drifts; drift_limit_mm=None ignores drift).
    The returned list has the attribute `analyses`, the number of combinations
    that were analyzed. Equal masses keep the order of `candidates`.

    Members in a group take A and I from the course table (their own A_mm2 or
    I_mm4, if any, is not used); members outside every group keep their section.
    The cost grows as the product of the candidate counts: this is the
    exhaustive search, the static reference for every sizing task.
    """
    _check_groups(model, groups, candidates)
    fast = _FastFrame(model, groups)
    names = list(groups)
    options = [[get_section(name) for name in candidates[g]] for g in names]
    by_id = {m.id: m for m in model.members}
    lengths_m = {m.id: member_length_m(model, m) for m in model.members}
    group_length_m = [sum(lengths_m[m] for m in groups[g]) for g in names]
    fixed = {el.id: _table_section(by_id[el.id]) for el, g in zip(fast.system.elements, fast.group_index) if g < 0}
    if None in fixed.values():
        unknown = ", ".join(m for m, s in fixed.items() if s is None)
        raise ValueError(f"These members are in no group and their section is not in the course table: {unknown}.")
    fixed_mass = sum(lengths_m[m] * s.mass_kg_m for m, s in fixed.items())
    levels = [[3 * fast.system.node_ids.index(n) for n in level] for level in story_levels(model)]

    found = DesignList()
    for combination in itertools.product(*options):
        found.analyses += 1
        U, forces = fast.analyze([s.A_mm2 for s in combination], [s.Ix_mm4 for s in combination])
        drifts = story_drifts([float(np.abs(U[level]).max()) for level in levels], drift_factor)
        if drift_limit_mm is not None and any(d > drift_limit_mm for d in drifts):
            continue
        checks = {}
        for el, g, f in zip(fast.system.elements, fast.group_index, forces):
            section = combination[g] if g >= 0 else fixed[el.id]
            compression, moment, shear = (float(v) for v in member_extremes(f, el.w, el.L))
            checks[el.id] = check = check_member(section, el.L, compression / 1e3, moment / 1e6, shear / 1e3)
            if not check.passes:
                break
        else:
            mass = fixed_mass + sum(L * s.mass_kg_m for L, s in zip(group_length_m, combination))
            governing, _, interaction = _worst(checks)
            sections = {g: s.name for g, s in zip(names, combination)}
            found.append(Design(sections, mass, drifts, interaction, governing))
    found.sort(key=lambda design: round(design.mass_kg, 6))
    return found


# ------------------------------------------------------------- compare_models


@dataclass
class ModelDiff:
    """Result of compare_models: what the second model lacks, adds, or has differently."""

    missing: list[str] = field(default_factory=list)  # in truth, not in got
    extra: list[str] = field(default_factory=list)  # in got, not in truth
    different: list[str] = field(default_factory=list)  # in both, with another value
    equal: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


def _match_nodes(truth: FrameModel, got: FrameModel, tol_m: float) -> dict[str, str]:
    """Map got-node id -> truth-node id for nodes at the same place (closest first)."""
    pairs = sorted(
        (np.hypot(t.x_m - g.x_m, t.y_m - g.y_m), t.id, g.id) for t in truth.nodes for g in got.nodes
    )
    mapping: dict[str, str] = {}
    used = set()
    for distance, t_id, g_id in pairs:
        if distance <= tol_m and t_id not in used and g_id not in mapping:
            mapping[g_id] = t_id
            used.add(t_id)
    return mapping


def _same(a: float, b: float, tolerance: float = 0.01) -> bool:
    return abs(a - b) <= tolerance * max(abs(a), abs(b)) + 1e-9


def _section_name(name: str) -> str:
    try:
        return get_section(name).name
    except KeyError:
        return name.strip().upper()


def _same_member(a: Member, b: Member) -> bool:
    if a.kind != b.kind or _section_name(a.section) != _section_name(b.section):
        return False
    for x, y in ((a.A_mm2, b.A_mm2), (a.I_mm4, b.I_mm4)):
        if (x is None) != (y is None) or (x is not None and not _same(x, y)):
            return False
    return True


def _compare_table(kind: str, truth: dict, got: dict, same, diff: ModelDiff) -> None:
    """Compare two dictionaries keyed by place; values are compared with `same`."""
    for key, value in truth.items():
        if key not in got:
            diff.missing.append(f"{kind} at {key}: {value}")
        elif not same(value, got[key]):
            diff.different.append(f"{kind} at {key}: expected {value}, got {got[key]}")
    for key, value in got.items():
        if key not in truth:
            diff.extra.append(f"{kind} at {key}: {value}")


def _supports(model: FrameModel, name_of: dict[str, str]) -> dict[str, str]:
    held: dict[str, set[str]] = {}
    for s in model.supports:
        directions = {d for d in ("ux", "uy", "rz") if getattr(s, d)}
        if directions and s.node in name_of:
            held.setdefault(name_of[s.node], set()).update(directions)
    return {node: "+".join(d for d in ("ux", "uy", "rz") if d in ds) for node, ds in held.items()}


def _node_loads(model: FrameModel, name_of: dict[str, str]) -> dict[str, tuple]:
    total: dict[str, np.ndarray] = {}
    for load in model.node_loads:
        if load.node in name_of:
            total[name_of[load.node]] = total.get(name_of[load.node], np.zeros(3)) + [
                load.fx_kN,
                load.fy_kN,
                load.mz_kNm,
            ]
    return {node: tuple(float(v) for v in values) for node, values in total.items() if np.any(values)}


def compare_models(truth: FrameModel, got: FrameModel, tol_m: float = 0.05) -> ModelDiff:
    """Say whether `got` is the same structure as `truth`. Names do not have to match.

    Nodes are matched by coordinates within tol_m; then members by their two
    end nodes (either order), kind, and section; supports by their restrained
    directions; loads by place and value within 1 percent. The lists use the
    node names of `truth`. `equal` is True when all three lists are empty.
    """
    diff = ModelDiff()
    to_truth = _match_nodes(truth, got, tol_m)
    same_name = {n.id: n.id for n in truth.nodes}
    for node in truth.nodes:
        if node.id not in to_truth.values():
            diff.missing.append(f"node {node.id} at ({node.x_m:g}, {node.y_m:g}) m")
    for node in got.nodes:
        if node.id not in to_truth:
            diff.extra.append(f"node {node.id} at ({node.x_m:g}, {node.y_m:g}) m")

    def members(model: FrameModel, name_of: dict[str, str]) -> dict[str, Member]:
        table = {}
        for m in model.members:
            if m.start in name_of and m.end in name_of:
                table["-".join(sorted((name_of[m.start], name_of[m.end])))] = m
            elif model is got:
                diff.extra.append(f"member {m.id} ({m.start} to {m.end})")
        return table

    truth_members, got_members = members(truth, same_name), members(got, to_truth)
    for key, member in truth_members.items():
        if key not in got_members:
            diff.missing.append(f"member {member.id} ({key}, {member.section})")
        elif not _same_member(member, got_members[key]):
            other = got_members[key]
            diff.different.append(
                f"member {member.id} ({key}): expected {member.kind} {member.section}, got {other.kind} {other.section}"
            )
    for key, member in got_members.items():
        if key not in truth_members:
            diff.extra.append(f"member {member.id} ({key}, {member.section})")

    _compare_table("support", _supports(truth, same_name), _supports(got, to_truth), lambda a, b: a == b, diff)
    same_vector = lambda a, b: all(_same(x, y) for x, y in zip(a, b))
    _compare_table(
        "node load (fx kN, fy kN, mz kN m)",
        _node_loads(truth, same_name),
        _node_loads(got, to_truth),
        same_vector,
        diff,
    )

    def member_loads(model: FrameModel, table: dict[str, Member]) -> dict[str, float]:
        key_of = {m.id: key for key, m in table.items()}
        total: dict[str, float] = {}
        for load in model.member_loads:
            if load.member in key_of:
                total[key_of[load.member]] = total.get(key_of[load.member], 0.0) + load.w_kN_m
        return {key: w for key, w in total.items() if w != 0}

    _compare_table(
        "member load (kN/m) on member",
        member_loads(truth, truth_members),
        member_loads(got, got_members),
        _same,
        diff,
    )
    if not _same(truth.E_MPa, got.E_MPa):
        diff.different.append(f"E_MPa: expected {truth.E_MPa:g}, got {got.E_MPa:g}")
    diff.equal = not (diff.missing or diff.extra or diff.different)
    return diff
