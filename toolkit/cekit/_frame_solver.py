"""solve, FrameResult, diagnose, Diagnosis. Import these names from cekit.frame2d.

solve never returns numbers for a singular stiffness matrix: it tests the rank
first and raises UnstableModelError with a Diagnosis. Results are in mm, rad,
kN, and kN m. Teaching code with a stated scope (first-order, linear elastic).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from cekit._frame_models import (
    FrameModel,
    close_node_pairs,
    connected_parts,
    restrained_directions,
)
from cekit._frame_stiffness import Element, System, build_system, rank_test
from cekit.errors import UnstableModelError

SMALL = 1e-6  # a part of a free motion below this share of the largest part is taken as zero


# ------------------------------------------------------------------ results


@dataclass(frozen=True)
class Displacement:
    """Movement of one node: mm and radians, in the global axes."""

    ux_mm: float
    uy_mm: float
    rz_rad: float


@dataclass(frozen=True)
class Reaction:
    """Support reaction at one node: kN and kN m, in the global axes."""

    rx_kN: float
    ry_kN: float
    mz_kNm: float


@dataclass(frozen=True)
class MemberForces:
    """Forces in one member. Compression is positive in `compression_kN`.

    end_forces holds the six end forces in the member's own axes: axial, shear
    (kN), and moment (kN m) at the first end, then the same at the second end.
    """

    length_mm: float
    compression_kN: float
    max_moment_kNm: float
    max_shear_kN: float
    end_forces: tuple[float, ...]

    @property
    def tension_kN(self) -> float:
        """Axial force with tension positive (the sign used for trusses)."""
        return -self.compression_kN


@dataclass
class FrameResult:
    """Result of one linear analysis."""

    displacements: dict[str, Displacement]
    reactions: dict[str, Reaction]
    member_forces: dict[str, MemberForces]
    equilibrium_error_kN: float  # largest of |sum of forces| in x and in y; near zero when correct

    def max_displacement_mm(self) -> tuple[str, float]:
        """The node that moves most and the size of its movement in mm."""
        size = {n: math.hypot(d.ux_mm, d.uy_mm) for n, d in self.displacements.items()}
        node = max(size, key=size.get)
        return node, size[node]

    def as_dict(self) -> dict:
        """Plain data (numbers, strings, lists) with the unit in every key name."""
        return {
            "displacements": {n: asdict(d) for n, d in self.displacements.items()},
            "reactions": {n: asdict(r) for n, r in self.reactions.items()},
            "member_forces": {
                m: {
                    "length_mm": f.length_mm,
                    "compression_kN": f.compression_kN,
                    "max_moment_kNm": f.max_moment_kNm,
                    "max_shear_kN": f.max_shear_kN,
                    "end_forces_kN_kNm": list(f.end_forces),
                }
                for m, f in self.member_forces.items()
            },
            "equilibrium_error_kN": self.equilibrium_error_kN,
        }


def member_extremes(end_forces: np.ndarray, w: float, L: float) -> tuple[float, float, float]:
    """(compression, largest |moment|, largest |shear|) of one member, in N and N mm.

    end_forces are the six end forces in member axes; w is the uniform load
    along the member's own y axis. The moment is checked at both ends and,
    under a uniform load, at the point of zero shear.
    """
    N1, V1, M1, _, V2, _ = end_forces
    stations = [0.0, L]
    if w != 0.0 and 0 < -V1 / w < L:
        stations.append(-V1 / w)
    moment = max(abs(-M1 + V1 * x + w * x * x / 2) for x in stations)
    return N1, moment, max(abs(V1), abs(V2))


def _member_forces(el: Element, U: np.ndarray) -> MemberForces:
    f = el.k_local @ el.T @ U[el.dofs] - el.fixed_end
    compression, moment, shear = member_extremes(f, el.w, el.L)
    in_kN = tuple(float(v) / (1e6 if k % 3 == 2 else 1e3) for k, v in enumerate(f))
    return MemberForces(el.L, float(compression) / 1e3, float(moment) / 1e6, float(shear) / 1e3, in_kN)


def _result(model: FrameModel, system: System, U: np.ndarray) -> FrameResult:
    residual = system.K @ U - system.F  # zero at free directions, the reactions at restrained ones
    displacements = {n: Displacement(*map(float, U[3 * k : 3 * k + 3])) for k, n in enumerate(system.node_ids)}
    reactions = {}
    for node in dict.fromkeys(s.node for s in model.supports):
        k = 3 * system.node_ids.index(node)
        held = [dof in system.restrained for dof in (k, k + 1, k + 2)]
        r = np.where(held, residual[k : k + 3], 0.0)
        reactions[node] = Reaction(float(r[0]) / 1e3, float(r[1]) / 1e3, float(r[2]) / 1e6)
    # Equilibrium: applied loads plus reactions must add to zero in x and in y.
    total = system.F.copy()
    total[system.restrained] += residual[system.restrained]
    error = max(abs(total[0::3].sum()), abs(total[1::3].sum())) / 1e3
    forces = {el.id: _member_forces(el, U) for el in system.elements}
    return FrameResult(displacements, reactions, forces, float(error))


def solve(model: FrameModel, guard: bool = True) -> FrameResult:
    """Analyze a plane frame or truss by the direct stiffness method.

    Before solving, the rank of the free stiffness matrix is computed. If it
    is short the model can move, and UnstableModelError is raised with a
    Diagnosis in its `diagnosis` attribute. A model that cannot be assembled
    (a missing node, an unknown section, ...) raises ValueError.

    guard=False skips the rank test. It exists only to show what an unguarded
    solver returns for an unstable model; never use its numbers.
    """
    system = build_system(model)
    free = system.free
    K_free = system.K[np.ix_(free, free)]
    if guard and rank_test(K_free).rank < len(free):
        diagnosis = diagnose(model)
        raise UnstableModelError(diagnosis.summary, diagnosis)
    U = np.zeros(len(system.F))
    if free:
        U[free] = np.linalg.solve(K_free, system.F[free])
    return _result(model, system, U)


# ---------------------------------------------------------------- diagnosis


@dataclass
class Diagnosis:
    """What can be said about the stability of a model. Short text and lists.

    free_motions has one sentence per independent motion that the model does
    not resist; moving_nodes lists, for the same motions, each node that moves
    and its directions (ux, uy, rz).
    """

    stable: bool
    free_directions: int
    rank: int
    restrained_directions: int
    condition_number: float
    connected_parts: list[list[str]]
    untouched_nodes: list[str]
    close_node_pairs: list[list[str]]
    free_motions: list[str] = field(default_factory=list)
    moving_nodes: list[str] = field(default_factory=list)
    summary: str = ""

    def as_dict(self) -> dict:
        """Plain data for a tool result."""
        return asdict(self)


def diagnose(model: FrameModel) -> Diagnosis:
    """Say whether the model can move, and if so which nodes move and in which direction.

    The free motions come from the null space of the free stiffness matrix:
    each one is a set of displacements that needs no force. A model that
    cannot be assembled raises ValueError (see check_model).
    """
    system = build_system(model)
    touched = {system.node_ids[dof // 3] for el in system.elements for dof in el.dofs}
    untouched = [n for n in system.node_ids if n not in touched]
    K_free = system.K[np.ix_(system.free, system.free)]
    # Nodes that no member touches are reported by name; the null space is
    # computed for the rest, so that its vectors describe the structure.
    kept = [dof for dof in system.free if system.node_ids[dof // 3] in touched]
    test = rank_test(system.K[np.ix_(kept, kept)])
    motions, movers = [], []
    for vector in test.null_vectors:
        sentence, moving = _describe_motion(model, system, kept, vector)
        motions.append(sentence)
        movers += [m for m in moving if m not in movers]
    for node in untouched:
        if any(dof // 3 == system.node_ids.index(node) for dof in system.free):
            motions.append(f"Node {node} is not held by any member or support: it moves freely.")
            movers.append(f"{node}: free")
    condition = float(np.linalg.cond(K_free)) if system.free else 1.0
    diagnosis = Diagnosis(
        stable=not motions,
        free_directions=len(system.free),
        rank=test.rank,
        restrained_directions=restrained_directions(model),
        condition_number=condition,
        connected_parts=connected_parts(model),
        untouched_nodes=untouched,
        close_node_pairs=close_node_pairs(model),
        free_motions=motions,
        moving_nodes=movers,
    )
    diagnosis.summary = _summary(diagnosis)
    return diagnosis


def _summary(d: Diagnosis) -> str:
    if d.stable:
        return f"Stable: the stiffness matrix has full rank ({d.rank} of {d.free_directions})."
    text = (
        f"Unstable model: the stiffness matrix has rank {d.rank} for {d.free_directions} free directions, "
        f"with {d.restrained_directions} restrained directions. " + " ".join(d.free_motions)
    )
    if len(d.free_motions) > 1:
        text += " Any combination of these motions is also possible."
    return text


def _describe_motion(model: FrameModel, system: System, dofs: list[int], vector: np.ndarray) -> tuple[str, list[str]]:
    """One sentence for a null-space vector, and the list of nodes that move."""
    U = np.zeros(len(system.F))
    U[dofs] = vector
    xy = np.array([[n.x_m * 1000, n.y_m * 1000] for n in model.nodes])
    size = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1.0)
    ux, uy, rz = U[0::3], U[1::3], U[2::3] * size  # rotations made comparable with translations
    largest = max(np.abs(ux).max(), np.abs(uy).max(), np.abs(rz).max())
    ux, uy, rz = ux / largest, uy / largest, rz / largest
    moving = []
    for k, node in enumerate(system.node_ids):
        parts = [name for name, value in (("ux", ux[k]), ("uy", uy[k]), ("rz", rz[k])) if abs(value) > SMALL]
        if parts:
            moving.append(f"{node}: {', '.join(parts)}")
    rigid = _rigid_motion(system, xy, ux, uy)
    if rigid is None:
        return "A part of the model moves as a mechanism: " + "; ".join(moving) + ".", moving
    return rigid + " Nodes that move: " + "; ".join(moving) + ".", moving


def _rigid_motion(system: System, xy: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> str | None:
    """A sentence if every node moves as one rigid body (a slide or a rotation), else None.

    A rigid motion is ux = a - t*y, uy = b + t*x for every node. The three
    numbers a, b, t are fitted by least squares; a near-zero misfit means rigid.
    """
    n = len(ux)
    A = np.zeros((2 * n, 3))
    A[:n, 0] = 1
    A[:n, 2] = -xy[:, 1]
    A[n:, 1] = 1
    A[n:, 2] = xy[:, 0]
    target = np.concatenate([ux, uy])
    (a, b, t), *_ = np.linalg.lstsq(A, target, rcond=None)
    if np.linalg.norm(A @ [a, b, t] - target) > SMALL * max(np.linalg.norm(target), 1e-300):
        return None
    size = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1.0)
    if abs(t) * size < SMALL * max(abs(a), abs(b)):
        if abs(b) < SMALL * abs(a):
            return "The whole model can slide horizontally (in x): no support stops it."
        if abs(a) < SMALL * abs(b):
            return "The whole model can slide vertically (in y): no support stops it."
        length = math.hypot(a, b)
        return f"The whole model can slide along the direction ({a / length:.2f}, {b / length:.2f})."
    center = np.array([-b / t, a / t])
    distance = np.hypot(*(xy - center).T)
    nearest = int(distance.argmin())
    if distance[nearest] < 1.0:
        return f"The whole model can rotate about node {system.node_ids[nearest]}: no support stops it."
    return f"The whole model can rotate about the point x = {center[0] / 1000:.2f} m, y = {center[1] / 1000:.2f} m."
