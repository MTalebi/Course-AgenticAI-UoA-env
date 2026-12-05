"""Plane frames and trusses: data models, generator, solver, checks, search, plots.

The examples E3 (portal frame), E4 (Warren truss), and E8 (two-bay, two-story
frame) of the course are built on this module. A language model fills the
data models (FrameSpec, FrameModel); this code checks, solves, and judges them.

    from cekit import frame2d
    model = frame2d.portal_frame()
    result = frame2d.solve(model)
    check = frame2d.check_frame(model, result, drift_limit_mm=8, drift_factor=0.625)

Units: a model is written in meters and kilonewtons; results are in mm, rad,
kN, and kN m. Scope: linear elastic, first-order, Euler-Bernoulli members with
axial deformation; one load case. The member check is the teaching check of
cekit.steel.check_member. Teaching code: not a complete design check.

The code is split over private files so that each stays short:
_frame_models (data models, make_frame, check_model), _frame_stiffness (the
direct stiffness core), _frame_solver (solve, diagnose), _frame_checks
(check_frame, best_design, compare_models), _frame_plot, _frame_examples.
"""

from cekit._frame_checks import (
    Design,
    DesignList,
    FrameCheck,
    ModelDiff,
    best_design,
    check_frame,
    compare_models,
)
from cekit._frame_examples import (
    E8_GROUPS,
    FAULTS,
    faulty,
    portal_frame,
    two_bay_two_story,
    warren_truss,
)
from cekit._frame_models import (
    FrameModel,
    FrameSpec,
    Member,
    MemberLoad,
    Node,
    NodeLoad,
    Support,
    check_model,
    make_frame,
)
from cekit._frame_plot import plot, render_png
from cekit._frame_solver import (
    Diagnosis,
    Displacement,
    FrameResult,
    MemberForces,
    Reaction,
    diagnose,
    solve,
)
from cekit.errors import UnstableModelError

__all__ = [
    "Node", "Member", "Support", "NodeLoad", "MemberLoad", "FrameModel", "FrameSpec",
    "make_frame", "check_model", "solve", "diagnose", "Diagnosis", "UnstableModelError",
    "FrameResult", "Displacement", "Reaction", "MemberForces",
    "check_frame", "FrameCheck", "best_design", "Design", "DesignList",
    "compare_models", "ModelDiff", "plot", "render_png",
    "portal_frame", "warren_truss", "two_bay_two_story", "faulty", "E8_GROUPS", "FAULTS",
]
