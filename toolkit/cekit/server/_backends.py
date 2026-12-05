"""The two programs behind the adapter: PyNite, and the course's own solver.

A backend keeps ONE frame model open in its program and offers the same few
verbs for both programs: change something, read the state back, analyze.
`read_model` and `analyze` return what the program itself holds, converted to
the course's data models, so the adapter (workspace.py) never has to trust
what was asked for.

Units on this side of a backend: m, kN, kN/m, mm^2, mm^4, MPa (the units of
cekit.frame2d). PyNite is given N and mm; the conversion happens here and
nowhere else. Scope: plane frames and trusses, one load case, linear elastic,
first-order. Teaching code; not for design.
"""

from __future__ import annotations

import contextlib
import math
import sys

from cekit._frame_models import section_properties
from cekit._frame_solver import Displacement, MemberForces, Reaction
from cekit.frame2d import (
    FrameModel,
    FrameResult,
    Member,
    MemberLoad,
    Node,
    NodeLoad,
    Support,
    solve,
)
from cekit.sections import get_section

CASE, COMBO = "Case 1", "Combo 1"  # the one load case, under PyNite's default names
CUSTOM_MARK = "#"  # "W250x73#C1": a section whose A or I was given on member C1, not taken from the table
NOMINAL_J_MM4 = 1.0e6  # torsion constant handed to PyNite; a plane frame has no torsion


def load_model(backend: "CourseBackend | PyniteBackend", model: FrameModel) -> None:
    """Enter a whole FrameModel into a backend through its single-item verbs."""
    backend.set_modulus(model.E_MPa)
    for node in model.nodes:
        backend.add_node(node.id, node.x_m, node.y_m)
    for member in model.members:
        backend.add_member(member)
    for support in model.supports:
        backend.set_support(support.node, support.ux, support.uy, support.rz)
    for load in model.node_loads:
        backend.add_node_load(load.node, load.fx_kN, load.fy_kN, load.mz_kNm)
    for load in model.member_loads:
        backend.add_member_load(load.member, load.w_kN_m)


# ------------------------------------------------------------ course solver


class CourseBackend:
    """The course's own solver (cekit.frame2d.solve) behind the adapter.

    The "program" here is simply a FrameModel that this object owns.
    """

    name = "course"

    def __init__(self) -> None:
        self._model = FrameModel(nodes=[], members=[], supports=[])

    def set_modulus(self, E_MPa: float) -> None:
        self._model.E_MPa = E_MPa

    def add_node(self, node: str, x_m: float, y_m: float) -> None:
        self._model.nodes.append(Node(id=node, x_m=x_m, y_m=y_m))

    def add_member(self, member: Member) -> None:
        self._model.members.append(member.model_copy())

    def set_section(self, member: str, section: str) -> None:
        """Give a member a section of the course table (any A or I given on the member is dropped)."""
        held = next(m for m in self._model.members if m.id == member)
        held.section, held.A_mm2, held.I_mm4 = section, None, None

    def set_support(self, node: str, ux: bool, uy: bool, rz: bool) -> None:
        self._model.supports = [s for s in self._model.supports if s.node != node]
        if ux or uy or rz:
            self._model.supports.append(Support(node=node, ux=ux, uy=uy, rz=rz))

    def add_node_load(self, node: str, fx_kN: float, fy_kN: float, mz_kNm: float) -> None:
        self._model.node_loads.append(NodeLoad(node=node, fx_kN=fx_kN, fy_kN=fy_kN, mz_kNm=mz_kNm))

    def add_member_load(self, member: str, w_kN_m: float) -> None:
        self._model.member_loads.append(MemberLoad(member=member, w_kN_m=w_kN_m))

    def clear_loads(self, node: str = "", member: str = "") -> None:
        """Remove every load on one node or on one member."""
        self._model.node_loads = [load for load in self._model.node_loads if load.node != node]
        self._model.member_loads = [load for load in self._model.member_loads if load.member != member]

    def read_model(self) -> FrameModel:
        """A copy of the model this backend holds."""
        return self._model.model_copy(deep=True)

    def analyze(self) -> FrameResult:
        """Solve the held model. Results in mm, rad, kN, kN m."""
        return solve(self._model)


# ------------------------------------------------------------------ PyNite


class PyniteBackend:
    """PyNite (package PyNiteFEA) behind the adapter: a program nobody in the course wrote.

    PyNite is three-dimensional. A plane frame is entered in its X-Y plane,
    with the three out-of-plane directions (DZ, RX, RY) held at every node.
    A truss member is a PyNite member with the in-plane moment released at
    both ends. Units given to PyNite: N and mm.
    """

    name = "pynite"

    def __init__(self) -> None:
        try:
            from Pynite import FEModel3D
        except ImportError as error:  # pragma: no cover - depends on the machine
            raise ImportError(
                "PyNite is not installed (pip install PyNiteFEA). "
                "Use FrameWorkspace(backend='course') or start the server with --backend course."
            ) from error
        self.program = FEModel3D()
        self.program.add_material("steel", 200000.0, 77000.0, 0.3, 7.85e-9)
        self.program.add_load_combo(COMBO, {CASE: 1.0})

    # ---- changes: each one is a call of PyNite's own interface

    def set_modulus(self, E_MPa: float) -> None:
        self.program.materials["steel"].E = E_MPa

    def add_node(self, node: str, x_m: float, y_m: float) -> None:
        self.program.add_node(node, x_m * 1000, y_m * 1000, 0.0)
        self.program.def_support(node, False, False, True, True, True, False)

    def add_member(self, member: Member) -> None:
        name = self._section_for(member)
        self.program.add_member(member.id, member.start, member.end, "steel", name)
        if member.kind == "truss":
            self.program.def_releases(member.id, Rzi=True, Rzj=True)

    def set_section(self, member: str, section: str) -> None:
        """Give a member a section of the course table."""
        held = self.program.members[member]
        kind = "truss" if _is_truss(held) else "frame"
        name = self._section_for(Member(id=member, start="", end="", section=section, kind=kind))
        held.section = self.program.sections[name]

    def set_support(self, node: str, ux: bool, uy: bool, rz: bool) -> None:
        self.program.def_support(node, ux, uy, True, True, True, rz)

    def add_node_load(self, node: str, fx_kN: float, fy_kN: float, mz_kNm: float) -> None:
        for direction, value in (("FX", fx_kN * 1e3), ("FY", fy_kN * 1e3), ("MZ", mz_kNm * 1e6)):
            if value:
                self.program.add_node_load(node, direction, value, CASE)

    def add_member_load(self, member: str, w_kN_m: float) -> None:
        # kN/m is the same number as N/mm. PyNite's capital "FY" is the global Y axis: downward is negative.
        self.program.add_member_dist_load(member, "FY", -w_kN_m, -w_kN_m, case=CASE)

    def clear_loads(self, node: str = "", member: str = "") -> None:
        """Remove every load on one node or on one member."""
        if node:
            self.program.nodes[node].NodeLoads = []
        if member:
            self.program.members[member].DistLoads = []

    def _section_for(self, member: Member) -> str:
        """Make sure PyNite has the section this member needs; return PyNite's name for it."""
        custom = member.A_mm2 is not None or member.I_mm4 is not None
        table_name = member.section if custom else get_section(member.section).name
        name = f"{table_name}{CUSTOM_MARK}{member.id}" if custom else table_name
        area, inertia = section_properties(member)
        weak = inertia if custom else get_section(member.section).Iy_mm4
        if name in self.program.sections:
            del self.program.sections[name]
        # PyNite's Iz is the in-plane (strong-axis) moment of inertia. A truss member has released
        # ends and no load along its length, so its inertia never enters the answer; 1.0 is a placeholder.
        self.program.add_section(name, area, weak or 1.0, inertia or 1.0, NOMINAL_J_MM4)
        return name

    # ---- read-back: everything below reads PyNite's own objects

    def read_model(self) -> FrameModel:
        """The model PyNite now holds, as a FrameModel (m, kN, kN/m)."""
        nodes = self.program.nodes.values()
        return FrameModel(
            nodes=[Node(id=n.name, x_m=n.X / 1000, y_m=n.Y / 1000) for n in nodes],
            members=[_read_member(m) for m in self.program.members.values()],
            supports=[
                Support(node=n.name, ux=n.support_DX, uy=n.support_DY, rz=n.support_RZ)
                for n in nodes
                if n.support_DX or n.support_DY or n.support_RZ
            ],
            node_loads=[load for n in nodes if (load := _read_node_load(n)) is not None],
            member_loads=[
                MemberLoad(member=m.name, w_kN_m=w)
                for m in self.program.members.values()
                if (w := _read_member_load_kN_m(m)) != 0
            ],
            E_MPa=self.program.materials["steel"].E,
        )

    def analyze(self) -> FrameResult:
        """Run PyNite's linear analysis and read its result objects. Results in mm, rad, kN, kN m."""
        helpers = self._hold_truss_rotations()
        try:
            with contextlib.redirect_stdout(sys.stderr):  # a tool server must keep standard output clean
                self.program.analyze_linear(check_statics=False)
        finally:
            for node in helpers:
                node.support_RZ = False
        return self._read_result()

    def _hold_truss_rotations(self) -> list:
        """Hold, for the analysis only, the rotation of nodes that only truss members touch.

        Nothing resists that rotation, so PyNite would call the model unstable.
        The course solver leaves the same directions out. Returns the nodes to release again.
        """
        stiff = set()
        for member in self.program.members.values():
            if not _is_truss(member):
                stiff.update((member.i_node.name, member.j_node.name))
        helpers = [n for n in self.program.nodes.values() if n.name not in stiff and not n.support_RZ]
        for node in helpers:
            node.support_RZ = True
        return helpers

    def _read_result(self) -> FrameResult:
        nodes = self.program.nodes.values()
        displacements = {n.name: Displacement(float(n.DX[COMBO]), float(n.DY[COMBO]), float(n.RZ[COMBO])) for n in nodes}
        reactions = {
            n.name: Reaction(float(n.RxnFX[COMBO]) / 1e3, float(n.RxnFY[COMBO]) / 1e3, float(n.RxnMZ[COMBO]) / 1e6)
            for n in nodes
            if n.support_DX or n.support_DY or n.support_RZ
        }
        forces = {m.name: _read_member_forces(m) for m in self.program.members.values()}
        return FrameResult(displacements, reactions, forces, self._equilibrium_error_kN())

    def _equilibrium_error_kN(self) -> float:
        """Largest of |sum of forces in x| and |sum in y|: PyNite's loads plus PyNite's reactions."""
        fx = fy = 0.0
        for node in self.program.nodes.values():
            fx += float(node.RxnFX[COMBO]) + sum(p for d, p, _ in node.NodeLoads if d == "FX")
            fy += float(node.RxnFY[COMBO]) + sum(p for d, p, _ in node.NodeLoads if d == "FY")
        for member in self.program.members.values():
            fy += -_read_member_load_kN_m(member) * member.L()  # N/mm times mm
        return max(abs(fx), abs(fy)) / 1e3


def _is_truss(member) -> bool:
    """True if PyNite holds the member with the in-plane moment released at both ends."""
    return bool(member.Releases[5] and member.Releases[11])


def _read_member(member) -> Member:
    """One PyNite member as a course Member. A and I are filled in only for a custom section."""
    name, _, custom = member.section.name.partition(CUSTOM_MARK)
    kind = "truss" if _is_truss(member) else "frame"
    return Member(
        id=member.name,
        start=member.i_node.name,
        end=member.j_node.name,
        section=name,
        kind=kind,
        A_mm2=member.section.A if custom else None,
        I_mm4=member.section.Iz if custom and kind == "frame" else None,
    )


def _read_node_load(node) -> NodeLoad | None:
    total = {"FX": 0.0, "FY": 0.0, "MZ": 0.0}
    for direction, value, _case in node.NodeLoads:
        total[direction] += value
    if not any(total.values()):
        return None
    return NodeLoad(node=node.name, fx_kN=total["FX"] / 1e3, fy_kN=total["FY"] / 1e3, mz_kNm=total["MZ"] / 1e6)


def _read_member_load_kN_m(member) -> float:
    """Total uniform gravity load on a PyNite member in kN/m, positive downward."""
    return -sum(load[1] for load in member.DistLoads if load[0] == "FY")


def _read_member_forces(member) -> MemberForces:
    """Forces of one PyNite member, in the course's form (kN, kN m; compression positive)."""
    f = [float(v) for v in member.f(COMBO).flatten()]  # twelve end forces in member axes, N and N mm
    in_plane = (f[0], f[1], f[5], f[6], f[7], f[11])  # axial, shear, moment at each end
    moment = max(abs(member.max_moment("Mz", COMBO)), abs(member.min_moment("Mz", COMBO)))
    shear = max(abs(member.max_shear("Fy", COMBO)), abs(member.min_shear("Fy", COMBO)))
    end_forces = tuple(v / (1e6 if k % 3 == 2 else 1e3) for k, v in enumerate(in_plane))
    return MemberForces(float(member.L()), f[0] / 1e3, float(moment) / 1e6, float(shear) / 1e3, end_forces)


def _quantities(result: FrameResult) -> dict[str, list[float]]:
    """The numbers of a result, grouped by kind and listed in a fixed order."""
    d, r, f = result.displacements, result.reactions, result.member_forces
    return {
        "translation_mm": [v for n in sorted(d) for v in (d[n].ux_mm, d[n].uy_mm)],
        "rotation_rad": [d[n].rz_rad for n in sorted(d)],
        "reaction_kN": [v for n in sorted(r) for v in (r[n].rx_kN, r[n].ry_kN)],
        "reaction_kNm": [r[n].mz_kNm for n in sorted(r)],
        "axial_kN": [f[m].compression_kN for m in sorted(f)],
        "moment_kNm": [f[m].max_moment_kNm for m in sorted(f)],
        "shear_kN": [f[m].max_shear_kN for m in sorted(f)],
    }


def cross_check_percent(got: FrameResult, reference: FrameResult) -> float:
    """Largest difference between two results of the same model, in percent.

    Each kind of quantity (translations, rotations, reaction forces, reaction
    moments, axial forces, moments, shears) is compared value by value. The
    difference is divided by the largest value of that kind in the model, so
    that a value near zero cannot blow the percentage up.
    """
    a, b = _quantities(got), _quantities(reference)
    worst = 0.0
    for kind in b:
        scale = max((abs(v) for v in a[kind] + b[kind]), default=0.0)
        if len(a[kind]) != len(b[kind]):
            return float("inf")
        if scale > 1e-9:
            worst = max(worst, max(abs(x - y) for x, y in zip(a[kind], b[kind])) / scale * 100)
    return worst if math.isfinite(worst) else float("inf")
