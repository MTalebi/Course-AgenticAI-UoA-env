"""The direct stiffness method for a plane frame: the part shown in class.

Steps: (1) one 6 x 6 stiffness matrix per member in its own axes, (2) rotate it
to the global axes, (3) add it into the structure matrix K, (4) build the load
vector F, (5) separate the free directions from the restrained ones.
Solving K u = F for the free directions is in _frame_solver.py.

Each node has three directions (degrees of freedom): ux, uy, rz.
Internal units: N and mm (so moments are N mm and E is in MPa).
Scope: Euler-Bernoulli members with axial deformation, no shear deformation,
no second-order (P-delta) effects. Teaching code; not for design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cekit._frame_models import FrameModel, definition_problems, section_properties

DIRECTIONS = ("ux", "uy", "rz")


def local_stiffness(EA: float, EI: float, L: float) -> np.ndarray:
    """6 x 6 stiffness matrix of one member in its own axes (x along the member).

    EA in N, EI in N mm^2, L in mm. Order of the six directions: axial, shear,
    and rotation at the first end, then the same at the second end.
    A truss member is the same matrix with EI = 0.
    """
    a = EA / L
    b = 12 * EI / L**3
    c = 6 * EI / L**2
    d = 4 * EI / L
    e = 2 * EI / L
    return np.array(
        [
            [a, 0, 0, -a, 0, 0],
            [0, b, c, 0, -b, c],
            [0, c, d, 0, -c, e],
            [-a, 0, 0, a, 0, 0],
            [0, -b, -c, 0, b, -c],
            [0, c, e, 0, -c, d],
        ]
    )


def rotation_matrix(cos: float, sin: float) -> np.ndarray:
    """6 x 6 matrix T that turns global end displacements into member axes."""
    R = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
    T = np.zeros((6, 6))
    T[:3, :3] = R
    T[3:, 3:] = R
    return T


def truss_stiffness_global(EA: float, L: float, cos: float, sin: float) -> np.ndarray:
    """6 x 6 global stiffness of a truss member, written out in closed form.

    The same matrix as T' k T with EI = 0 (the rotation rows stay zero). The
    closed form is the one found in every textbook for trusses.
    """
    cc, cs, ss = cos * cos, cos * sin, sin * sin
    k = np.zeros((6, 6))
    block = EA / L * np.array([[cc, cs], [cs, ss]])
    for i, sign_i in ((0, 1), (3, -1)):
        for j, sign_j in ((0, 1), (3, -1)):
            k[i : i + 2, j : j + 2] = sign_i * sign_j * block
    return k


def fixed_end_forces(w: float, L: float) -> np.ndarray:
    """Equivalent end loads of a uniform load w (N/mm, along the member's own y axis)."""
    return np.array([0, w * L / 2, w * L**2 / 12, 0, w * L / 2, -w * L**2 / 12])


@dataclass
class Element:
    """One member, prepared for the analysis. Units: N, mm."""

    id: str
    kind: str  # "frame" or "truss"
    dofs: list[int]  # the six positions of its end directions in K
    L: float  # length in mm
    T: np.ndarray  # rotation matrix
    EA: float
    EI: float
    w: float  # uniform load along the member's own y axis, N/mm

    @property
    def k_global(self) -> np.ndarray:
        if self.kind == "truss":
            return truss_stiffness_global(self.EA, self.L, self.T[0, 0], self.T[0, 1])
        return self.T.T @ self.k_local @ self.T

    @property
    def k_local(self) -> np.ndarray:
        return local_stiffness(self.EA, self.EI, self.L)

    @property
    def fixed_end(self) -> np.ndarray:
        return fixed_end_forces(self.w, self.L)


@dataclass
class System:
    """The assembled structure. K in N/mm (and N mm/rad), F in N (and N mm)."""

    node_ids: list[str]
    elements: list[Element]
    K: np.ndarray
    F: np.ndarray  # nodal loads plus the equivalent end loads of member loads
    F_nodal: np.ndarray  # the nodal loads alone
    free: list[int]  # directions that can move and are solved for
    restrained: list[int]  # directions held by a support
    idle: list[int]  # rotations of nodes that only truss members touch (not used)

    def dof(self, node_id: str, direction: str) -> int:
        return 3 * self.node_ids.index(node_id) + DIRECTIONS.index(direction)

    def label(self, dof: int) -> tuple[str, str]:
        return self.node_ids[dof // 3], DIRECTIONS[dof % 3]


def build_elements(model: FrameModel) -> list[Element]:
    """Turn every member of the model into an Element (lengths in mm, forces in N)."""
    index = {node.id: k for k, node in enumerate(model.nodes)}
    xy_mm = {node.id: (node.x_m * 1000, node.y_m * 1000) for node in model.nodes}
    gravity = {m.id: 0.0 for m in model.members}
    for load in model.member_loads:
        gravity[load.member] += load.w_kN_m  # kN/m is the same number as N/mm
    elements = []
    for member in model.members:
        (x1, y1), (x2, y2) = xy_mm[member.start], xy_mm[member.end]
        L = math.hypot(x2 - x1, y2 - y1)
        cos, sin = (x2 - x1) / L, (y2 - y1) / L
        area, inertia = section_properties(member)
        i, j = index[member.start], index[member.end]
        elements.append(
            Element(
                id=member.id,
                kind=member.kind,
                dofs=[3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2],
                L=L,
                T=rotation_matrix(cos, sin),
                EA=model.E_MPa * area,
                EI=model.E_MPa * inertia,
                # A downward load points along -y of a member drawn left to right (cos = 1)
                # and along +y of a member drawn right to left (cos = -1).
                w=-gravity[member.id] * cos,
            )
        )
    return elements


def assemble_stiffness(elements: list[Element], n_dof: int) -> np.ndarray:
    """Add every member's stiffness, rotated to global axes, into K."""
    K = np.zeros((n_dof, n_dof))
    for el in elements:
        K[np.ix_(el.dofs, el.dofs)] += el.k_global
    return K


def assemble_loads(model: FrameModel, elements: list[Element]) -> tuple[np.ndarray, np.ndarray]:
    """Return (F, F_nodal) in N and N mm: all loads, and the nodal loads alone."""
    index = {node.id: k for k, node in enumerate(model.nodes)}
    F_nodal = np.zeros(3 * len(model.nodes))
    for load in model.node_loads:
        k = 3 * index[load.node]
        F_nodal[k : k + 3] += [load.fx_kN * 1e3, load.fy_kN * 1e3, load.mz_kNm * 1e6]
    F = F_nodal.copy()
    for el in elements:
        F[el.dofs] += el.T.T @ el.fixed_end
    return F, F_nodal


def split_directions(model: FrameModel, elements: list[Element]) -> tuple[list[int], list[int], list[int]]:
    """Sort all directions into free, restrained, and idle.

    Idle: the rotation of a node that no frame member touches. Nothing gives
    it stiffness and nothing needs it, so it is left out of the equations.
    """
    index = {node.id: k for k, node in enumerate(model.nodes)}
    held = {3 * index[s.node] + d for s in model.supports for d, name in enumerate(DIRECTIONS) if getattr(s, name)}
    has_bending = {dof for el in elements if el.kind == "frame" for dof in (el.dofs[2], el.dofs[5])}
    free, restrained, idle = [], [], []
    for dof in range(3 * len(model.nodes)):
        if dof % 3 == 2 and dof not in has_bending:
            idle.append(dof)
        elif dof in held:
            restrained.append(dof)
        else:
            free.append(dof)
    return free, restrained, idle


def build_system(model: FrameModel) -> System:
    """Assemble K and F for a model. Raises ValueError if the model cannot be assembled."""
    problems = definition_problems(model)
    if problems:
        raise ValueError("The model cannot be assembled. " + " ".join(problems))
    elements = build_elements(model)
    K = assemble_stiffness(elements, 3 * len(model.nodes))
    F, F_nodal = assemble_loads(model, elements)
    free, restrained, idle = split_directions(model, elements)
    return System([n.id for n in model.nodes], elements, K, F, F_nodal, free, restrained, idle)


@dataclass
class RankTest:
    """Result of the rank test on the free stiffness matrix."""

    size: int
    rank: int
    null_vectors: list[np.ndarray]  # one per free motion, in the order of the free directions


def rank_test(K_free: np.ndarray, tolerance: float = 1e-9) -> RankTest:
    """Rank of the free stiffness matrix, and the motions that it does not resist.

    Translations and rotations have very different stiffness values, so each
    row and column is first divided by the square root of its diagonal term.
    An eigenvalue below `tolerance` times the largest one counts as zero; its
    eigenvector is a motion that needs no force: the model can move that way.
    """
    n = K_free.shape[0]
    if n == 0:
        return RankTest(0, 0, [])
    diagonal = np.diag(K_free)
    scale = np.where(diagonal > 0, 1 / np.sqrt(np.where(diagonal > 0, diagonal, 1)), 1.0)
    values, vectors = np.linalg.eigh(K_free * np.outer(scale, scale))
    largest = max(float(np.abs(values).max()), 1e-300)
    is_zero = np.abs(values) <= tolerance * largest
    null_vectors = [scale * vectors[:, k] for k in np.flatnonzero(is_zero)]
    return RankTest(n, n - len(null_vectors), null_vectors)
