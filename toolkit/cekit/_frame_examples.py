"""Ready-made models of the course examples E3, E4, E8 and the faults F1 to F5.

Import these names from cekit.frame2d. The numbers are those of the lecture
plan (01_Examples_and_Toolkit.md, Sections 4 and 5). Units: m, kN, kN/m.
"""

from __future__ import annotations

from typing import Literal

from cekit._frame_models import (
    FrameModel,
    FrameSpec,
    Member,
    MemberLoad,
    Node,
    NodeLoad,
    Support,
    make_frame,
)

# E3 hand-check values (rounded): columns, then beam. A in mm^2, I in mm^4.
E3_ROUNDED = {"column": (9290.0, 113e6), "beam": (7610.0, 216e6)}

# E4: every truss member has EA = 200,000 MPa x 2000 mm^2.
TRUSS_AREA_MM2 = 2000.0
TRUSS_SECTION = "BAR-2000"  # a label only; the area comes from A_mm2

# E8: the four section groups (member ids from make_frame).
E8_GROUPS: dict[str, list[str]] = {
    "exterior_columns": ["C01", "C02", "C21", "C22"],
    "interior_columns": ["C11", "C12"],
    "floor_beams": ["B11", "B21"],
    "roof_beams": ["B12", "B22"],
}


def portal_frame(
    base: Literal["fixed", "pinned"] = "fixed",
    rounded: bool = False,
    column_section: str = "W250x73",
    beam_section: str = "W410x60",
    lateral_kN: float = 40.0,
    beam_load_kN_m: float = 24.0,
    bay_m: float = 6.0,
    height_m: float = 4.0,
) -> FrameModel:
    """E3, the portal frame: nodes N1 to N4, members C1, B1, C2.

    Factored loads: `lateral_kN` to the right at N2 and `beam_load_kN_m`
    downward on B1. rounded=True uses the rounded A and I of the hand-check
    table (9290 mm^2 and 113e6 mm^4; 7610 mm^2 and 216e6 mm^4) instead of the
    table values of the named sections.
    """
    col = dict(zip(("A_mm2", "I_mm4"), E3_ROUNDED["column"])) if rounded else {}
    beam = dict(zip(("A_mm2", "I_mm4"), E3_ROUNDED["beam"])) if rounded else {}
    fixed = base == "fixed"
    node_loads = [NodeLoad(node="N2", fx_kN=lateral_kN)] if lateral_kN else []
    member_loads = [MemberLoad(member="B1", w_kN_m=beam_load_kN_m)] if beam_load_kN_m else []
    return FrameModel(
        nodes=[
            Node(id="N1", x_m=0, y_m=0),
            Node(id="N2", x_m=0, y_m=height_m),
            Node(id="N3", x_m=bay_m, y_m=height_m),
            Node(id="N4", x_m=bay_m, y_m=0),
        ],
        members=[
            Member(id="C1", start="N1", end="N2", section=column_section, **col),
            Member(id="B1", start="N2", end="N3", section=beam_section, **beam),
            Member(id="C2", start="N4", end="N3", section=column_section, **col),
        ],
        supports=[
            Support(node="N1", ux=True, uy=True, rz=fixed),
            Support(node="N4", ux=True, uy=True, rz=fixed),
        ],
        node_loads=node_loads,
        member_loads=member_loads,
    )


def warren_truss(load_kN: float = 100.0) -> FrameModel:
    """E4, the Warren truss: pin at N1, roller at N3, `load_kN` downward at N2.

    Members are named by their end nodes (N1-N2, ...). All are truss members
    with A = 2000 mm^2 given on the member, since no table section is meant.
    """
    xy = {"N1": (0, 0), "N2": (4, 0), "N3": (8, 0), "N4": (2, 3), "N5": (6, 3)}
    pairs = [("N1", "N2"), ("N2", "N3"), ("N4", "N5"), ("N1", "N4"), ("N4", "N2"), ("N2", "N5"), ("N5", "N3")]
    return FrameModel(
        nodes=[Node(id=n, x_m=x, y_m=y) for n, (x, y) in xy.items()],
        members=[
            Member(id=f"{a}-{b}", start=a, end=b, section=TRUSS_SECTION, kind="truss", A_mm2=TRUSS_AREA_MM2)
            for a, b in pairs
        ],
        supports=[
            Support(node="N1", ux=True, uy=True, rz=False),
            Support(node="N3", ux=False, uy=True, rz=False),
        ],
        node_loads=[NodeLoad(node="N2", fy_kN=-load_kN)],
    )


def two_bay_two_story(
    exterior_columns: str = "W250x73",
    interior_columns: str = "W250x73",
    floor_beams: str = "W410x60",
    roof_beams: str = "W410x60",
) -> FrameModel:
    """E8: two bays of 6 m, two stories of 4 m, fixed bases, four section groups.

    Factored loads: 30 kN at the first level and 20 kN at the roof, at the left
    column line; 30 kN/m on the floor beams and 18 kN/m on the roof beams.
    The groups are in E8_GROUPS. The defaults are the start design.
    """
    spec = FrameSpec(
        bays=2,
        stories=2,
        bay_width_m=6.0,
        story_height_m=4.0,
        column_section=exterior_columns,
        beam_section=floor_beams,
        base="fixed",
        story_loads_kN=[30.0, 20.0],
        beam_loads_kN_m=[30.0, 18.0],
    )
    model = make_frame(spec)
    chosen = {
        "exterior_columns": exterior_columns,
        "interior_columns": interior_columns,
        "floor_beams": floor_beams,
        "roof_beams": roof_beams,
    }
    section_of = {member: chosen[group] for group, members in E8_GROUPS.items() for member in members}
    for member in model.members:
        member.section = section_of[member.id]
    return model


FAULTS = {
    "F1": "warren_truss: the roller at N3 is removed",
    "F2": "warren_truss: the diagonal N4-N2 is removed",
    "F3": "warren_truss: the pin at N1 is turned into a roller",
    "F4": "warren_truss: the load at N2 acts upward",
    "F5": "portal_frame: no horizontal restraint at either base (uy and rz held), gravity load only",
}


def faulty(model_name: str, fault: str, with_lateral: bool = False) -> FrameModel:
    """Return a course example with one seeded fault (F1 to F5 of the plan, Section 5).

    model_name is "warren_truss" for F1 to F4 and "portal_frame" for F5.
    F5 uses the rounded section values and the gravity load only;
    with_lateral=True adds the 40 kN horizontal load.
    """
    fault = fault.upper()
    expected = {"F1": "warren_truss", "F2": "warren_truss", "F3": "warren_truss", "F4": "warren_truss", "F5": "portal_frame"}
    if expected.get(fault) != model_name:
        options = "; ".join(f"{k} ({v})" for k, v in FAULTS.items())
        raise ValueError(f"No fault {fault!r} for model {model_name!r}. Available: {options}.")
    if fault == "F5":
        model = portal_frame(rounded=True, lateral_kN=40.0 if with_lateral else 0.0)
        model.supports = [Support(node=n, ux=False, uy=True, rz=True) for n in ("N1", "N4")]
        return model
    model = warren_truss()
    if fault == "F1":
        model.supports = [s for s in model.supports if s.node != "N3"]
    elif fault == "F2":
        model.members = [m for m in model.members if m.id != "N4-N2"]
    elif fault == "F3":
        model.supports[0] = Support(node="N1", ux=False, uy=True, rz=False)
    elif fault == "F4":
        model.node_loads = [NodeLoad(node="N2", fy_kN=100.0)]
    return model
