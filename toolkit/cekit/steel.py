"""Steel teaching functions: the floor beam (E1), the column (E5), the line
loads, and the teaching member check for frames.

Every function here is a teaching function with a stated scope. None of them
is a complete design check, and none may be used for design. The formulas are
those of the course plan (01_Examples_and_Toolkit.md, Sections 2, 4.1, and 6);
the instructor checks them against the current standard.

Units: kN and m for loads and spans, mm and MPa for section values.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Iterable

from cekit.errors import NoSectionError, ScopeError
from cekit.sections import Section, get_section, list_sections

__all__ = [
    "PHI", "E_STEEL_MPA", "ScopeError", "NoSectionError",
    "LineLoads", "BeamCheck", "ColumnCheck", "MemberCheck",
    "line_loads", "beam_demand", "class_limits", "section_class",
    "moment_resistance", "shear_web_limit", "shear_resistance",
    "deflection_ss_udl", "check_beam", "select_beam",
    "column_resistance", "check_column", "select_column", "check_member",
]

PHI = 0.90              # resistance factor for steel
E_STEEL_MPA = 200000.0  # modulus of elasticity
DEAD_FACTOR = 1.25
LIVE_FACTOR = 1.5
N_COLUMN = 1.34         # exponent of the column curve


def _section(section: Section | str) -> Section:
    """Accept a Section or a section name."""
    return section if isinstance(section, Section) else get_section(section)


# ----------------------------------------------------------------- loads

@dataclass(frozen=True)
class LineLoads:
    """Line loads on a beam, in kN/m."""

    w_dead_kN_m: float
    w_live_kN_m: float
    w_factored_kN_m: float

    def as_dict(self) -> dict:
        return asdict(self)


def line_loads(
    dead_kPa: float, live_kPa: float, spacing_m: float, self_weight_kN_m: float = 0.0
) -> LineLoads:
    """Area loads and a beam spacing -> line loads in kN/m (teaching function).

    Dead = dead_kPa x spacing_m + self_weight_kN_m. Live = live_kPa x spacing_m.
    Factored = 1.25 dead + 1.5 live. No live-load reduction is taken.
    This is the only place in the course where loads are multiplied and factored.
    """
    w_dead = dead_kPa * spacing_m + self_weight_kN_m
    w_live = live_kPa * spacing_m
    return LineLoads(w_dead, w_live, DEAD_FACTOR * w_dead + LIVE_FACTOR * w_live)


def beam_demand(span_m: float, w_kN_m: float) -> dict:
    """Factored moment and shear of a simply supported beam under a uniform load.

    Teaching function. Returns {'Mf_kNm': w L^2 / 8, 'Vf_kN': w L / 2}.
    """
    return {"Mf_kNm": w_kN_m * span_m**2 / 8, "Vf_kN": w_kN_m * span_m / 2}


# ------------------------------------------------------------ resistances

def class_limits(Fy_MPa: float = 350) -> dict:
    """Slenderness limits in bending for Classes 1, 2, 3 (teaching function).

    Flange b/(2t): 145, 170, 200 over sqrt(Fy). Web h/w: 1100, 1700, 1900 over
    sqrt(Fy). Fy in MPa.
    """
    root = math.sqrt(Fy_MPa)
    return {
        "flange_b_2t": [145 / root, 170 / root, 200 / root],
        "web_h_w": [1100 / root, 1700 / root, 1900 / root],
    }


def _class_of(value: float, limits: list[float]) -> int:
    for number, limit in enumerate(limits, start=1):
        if value <= limit:
            return number
    return 4


def section_class(section: Section | str, Fy_MPa: float = 350) -> int:
    """Section class in bending, 1 to 4: the worse of flange and web (teaching function)."""
    s = _section(section)
    limits = class_limits(Fy_MPa)
    return max(_class_of(s.b_2t, limits["flange_b_2t"]), _class_of(s.h_w, limits["web_h_w"]))


def moment_resistance(section: Section | str, Fy_MPa: float = 350) -> float:
    """Factored moment resistance Mr in kN m (teaching function).

    Scope: laterally supported member, Class 1, 2, or 3 section.
    Class 1 or 2: Mr = phi Zx Fy. Class 3: Mr = phi Sx Fy. phi = 0.90.
    A Class 4 section raises ScopeError.
    """
    s = _section(section)
    cls = section_class(s, Fy_MPa)
    if cls > 3:
        raise ScopeError(
            f"{s.name} is a Class 4 section at Fy = {Fy_MPa:g} MPa (b/2t = {s.b_2t}, h/w = {s.h_w}); "
            "moment_resistance covers Classes 1 to 3 only. Choose another section."
        )
    modulus_mm3 = s.Zx_mm3 if cls <= 2 else s.Sx_mm3
    return PHI * modulus_mm3 * Fy_MPa / 1e6


def shear_web_limit(Fy_MPa: float = 350) -> float:
    """Largest web slenderness h/w inside the scope of shear_resistance: 1014 / sqrt(Fy)."""
    return 1014 / math.sqrt(Fy_MPa)


def shear_resistance(section: Section | str, Fy_MPa: float = 350) -> float:
    """Factored shear resistance Vr in kN (teaching function).

    Vr = phi d w (0.66 Fy), valid for a web slenderness h/w not above
    1014 / sqrt(Fy) (54.2 for Fy = 350 MPa). A more slender web raises
    ScopeError; the course has no second shear formula.
    """
    s = _section(section)
    limit = shear_web_limit(Fy_MPa)
    if s.h_w > limit:
        raise ScopeError(
            f"{s.name} is outside the scope of shear_resistance: web slenderness h/w = {s.h_w} "
            f"is above the limit 1014/sqrt(Fy) = {limit:.1f}. Choose another section."
        )
    return PHI * s.d_mm * s.w_mm * 0.66 * Fy_MPa / 1e3


def deflection_ss_udl(
    span_m: float, w_kN_m: float, Ix_mm4: float, E_MPa: float = E_STEEL_MPA
) -> float:
    """Midspan deflection in mm of a simply supported beam under a uniform load.

    Teaching function. delta = 5 w L^4 / (384 E Ix). A load in kN/m equals N/mm.
    """
    span_mm = span_m * 1000
    return 5 * w_kN_m * span_mm**4 / (384 * E_MPa * Ix_mm4)


# ------------------------------------------------------------------ beam

@dataclass
class BeamCheck:
    """Result of check_beam and select_beam. Units are in the field names.

    A ratio is demand over resistance (or deflection over its limit); a check
    passes when its ratio is not above 1.0. `governing` names the check with
    the largest ratio: 'moment', 'shear', or 'deflection'. With the deflection
    check turned off the three deflection-limit fields are None.
    `skipped` is filled by select_beam: lighter shapes outside the scope.
    """

    section: str
    mass_kg_m: float
    d_mm: float
    section_class: int
    span_m: float
    wf_kN_m: float
    w_live_kN_m: float
    Mf_kNm: float
    Vf_kN: float
    Mr_kNm: float
    Vr_kN: float
    deflection_mm: float
    deflection_ratio: float | None
    deflection_limit_mm: float | None
    ratio_moment: float
    ratio_shear: float
    ratio_deflection: float | None
    passes: bool
    governing: str
    skipped: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def check_beam(
    section: Section | str,
    span_m: float,
    wf_kN_m: float,
    w_live_kN_m: float,
    Fy_MPa: float = 350,
    deflection_ratio: float | None = 360,
) -> BeamCheck:
    """Check one W shape as a floor beam (teaching function, not a design check).

    Scope: simply supported, uniform load, laterally supported, Class 1 to 3
    section, web slenderness h/w not above 1014/sqrt(Fy). Outside this scope
    the function raises ScopeError and says which condition failed.

    wf_kN_m is the factored load (strength), w_live_kN_m the unfactored live
    load (deflection). The live-load deflection limit is span/deflection_ratio;
    deflection_ratio=None turns the deflection check off.
    """
    s = _section(section)
    demand = beam_demand(span_m, wf_kN_m)
    Mr = moment_resistance(s, Fy_MPa)
    Vr = shear_resistance(s, Fy_MPa)
    deflection = deflection_ss_udl(span_m, w_live_kN_m, s.Ix_mm4)
    ratios = {"moment": demand["Mf_kNm"] / Mr, "shear": demand["Vf_kN"] / Vr}
    limit_mm = None
    if deflection_ratio is not None:
        limit_mm = span_m * 1000 / deflection_ratio
        ratios["deflection"] = deflection / limit_mm
    governing = max(ratios, key=ratios.get)
    return BeamCheck(
        section=s.name, mass_kg_m=s.mass_kg_m, d_mm=s.d_mm,
        section_class=section_class(s, Fy_MPa),
        span_m=span_m, wf_kN_m=wf_kN_m, w_live_kN_m=w_live_kN_m,
        Mf_kNm=demand["Mf_kNm"], Vf_kN=demand["Vf_kN"], Mr_kNm=Mr, Vr_kN=Vr,
        deflection_mm=deflection, deflection_ratio=deflection_ratio,
        deflection_limit_mm=limit_mm,
        ratio_moment=ratios["moment"], ratio_shear=ratios["shear"],
        ratio_deflection=ratios.get("deflection"),
        passes=ratios[governing] <= 1.0, governing=governing,
    )


def select_beam(
    span_m: float,
    wf_kN_m: float,
    w_live_kN_m: float,
    Fy_MPa: float = 350,
    deflection_ratio: float | None = 360,
    max_depth_mm: float | None = None,
    allowed: Iterable[str] | None = None,
) -> BeamCheck:
    """The lightest W shape of the course table that passes check_beam (teaching function).

    "Lightest" means smallest mass, then smallest depth, then the name in
    alphabetical order. max_depth_mm and allowed narrow the candidates.
    deflection_ratio=None selects for strength only. A shape outside the scope
    of check_beam is skipped, and the shapes skipped before the answer was
    found are listed in the result as `skipped`. Raises NoSectionError when no
    candidate passes.
    """
    skipped: list[str] = []
    candidates = list_sections("mass", max_depth_mm=max_depth_mm, allowed=allowed)
    for section in candidates:
        try:
            result = check_beam(section, span_m, wf_kN_m, w_live_kN_m, Fy_MPa, deflection_ratio)
        except ScopeError:
            skipped.append(section.name)
            continue
        if result.passes:
            result.skipped = skipped
            return result
    raise NoSectionError(
        f"No section passes: none of the {len(candidates)} candidate shapes carries "
        f"wf = {wf_kN_m:g} kN/m and w_live = {w_live_kN_m:g} kN/m on a span of {span_m:g} m "
        f"with these limits (skipped as outside the scope: {skipped or 'none'}). "
        "Relax a limit or report that no shape in the course table passes.",
        skipped=skipped,
    )


# ---------------------------------------------------------------- column

def column_resistance(section: Section | str, KL_mm: float, Fy_MPa: float = 350) -> float:
    """Factored axial compressive resistance Cr in kN, weak axis (teaching function).

    Cr = phi A Fy (1 + lambda^(2n))^(-1/n), n = 1.34, phi = 0.90,
    lambda = (KL / ry) sqrt(Fy / (pi^2 E)). KL_mm is the effective length in
    millimeters. Scope: flexural buckling about the weak axis only.
    """
    s = _section(section)
    slenderness = _column_lambda(s, KL_mm, Fy_MPa)
    return PHI * s.A_mm2 * Fy_MPa * (1 + slenderness ** (2 * N_COLUMN)) ** (-1 / N_COLUMN) / 1e3


def _column_lambda(s: Section, KL_mm: float, Fy_MPa: float) -> float:
    return (KL_mm / s.ry_mm) * math.sqrt(Fy_MPa / (math.pi**2 * E_STEEL_MPA))


@dataclass
class ColumnCheck:
    """Result of check_column and select_column. Units are in the field names."""

    section: str
    mass_kg_m: float
    d_mm: float
    KL_mm: float
    KL_over_r: float
    slenderness_lambda: float
    Cf_kN: float
    Cr_kN: float
    ratio: float
    passes: bool

    def as_dict(self) -> dict:
        return asdict(self)


def check_column(
    section: Section | str, Cf_kN: float, KL_mm: float, Fy_MPa: float = 350
) -> ColumnCheck:
    """Check one W shape as an axially loaded column, weak axis (teaching function)."""
    s = _section(section)
    Cr = column_resistance(s, KL_mm, Fy_MPa)
    return ColumnCheck(
        section=s.name, mass_kg_m=s.mass_kg_m, d_mm=s.d_mm, KL_mm=KL_mm,
        KL_over_r=KL_mm / s.ry_mm, slenderness_lambda=_column_lambda(s, KL_mm, Fy_MPa),
        Cf_kN=Cf_kN, Cr_kN=Cr, ratio=Cf_kN / Cr, passes=Cf_kN <= Cr,
    )


def select_column(
    Cf_kN: float, KL_mm: float, Fy_MPa: float = 350, max_depth_mm: float | None = None
) -> ColumnCheck:
    """The lightest W shape of the course table with Cr not below Cf (teaching function).

    Cf_kN is the factored axial compression, KL_mm the effective length in
    millimeters. Order as in select_beam. Raises NoSectionError when none passes.
    """
    candidates = list_sections("mass", max_depth_mm=max_depth_mm)
    for section in candidates:
        result = check_column(section, Cf_kN, KL_mm, Fy_MPa)
        if result.passes:
            return result
    raise NoSectionError(
        f"No section passes: none of the {len(candidates)} candidate shapes has "
        f"Cr of at least {Cf_kN:g} kN at KL = {KL_mm:g} mm. "
        "Relax a limit or report that no shape in the course table passes."
    )


# ---------------------------------------------------------- member check

@dataclass
class MemberCheck:
    """Result of check_member, the teaching member check. Units are in the field names.

    axial_kN is positive in compression. `in_scope` is False when the section
    is outside the scope of the shear or moment function; then `passes` is
    False, `scope_note` says why, and the affected values are None.
    `governing` is 'interaction', 'shear', or 'scope'.
    """

    section: str
    length_mm: float
    axial_kN: float
    moment_kNm: float
    shear_kN: float
    axial_resistance_kN: float
    Mr_kNm: float | None
    Vr_kN: float | None
    axial_ratio: float
    bending_ratio: float | None
    interaction_ratio: float | None
    shear_ratio: float | None
    passes: bool
    governing: str
    in_scope: bool = True
    scope_note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _try(function, s: Section, Fy_MPa: float) -> tuple[float | None, str]:
    """A resistance, or None and the scope message."""
    try:
        return function(s, Fy_MPa), ""
    except ScopeError as error:
        return None, str(error)


def check_member(
    section: Section | str,
    length_mm: float,
    axial_kN: float,
    moment_kNm: float,
    shear_kN: float,
    Fy_MPa: float = 350,
) -> MemberCheck:
    """The teaching member check for one member of a plane frame.

    Teaching check: NOT the beam-column check of the steel standard. It leaves
    out second-order effects, notional loads, and lateral-torsional buckling.

    axial_kN: factored axial force, compression positive. moment_kNm and
    shear_kN: the largest factored moment and shear along the member (the sign
    is ignored), from a first-order analysis.

    - axial ratio: Cf / Cr in compression (column_resistance with K = 1, the
      member's own length, weak axis); Tf / (phi A Fy) in tension;
    - bending ratio: Mf / Mr (moment_resistance; laterally supported);
    - interaction ratio = axial ratio + bending ratio, not above 1.0;
    - shear ratio: Vf / Vr, not above 1.0 (shear_resistance and its scope).

    A section outside the scope does not raise here: the result has
    passes=False and in_scope=False, so a search loop can go on.
    """
    s = _section(section)
    if axial_kN > 0:
        axial_resistance = column_resistance(s, length_mm, Fy_MPa)
    else:
        axial_resistance = PHI * s.A_mm2 * Fy_MPa / 1e3
    axial_ratio = abs(axial_kN) / axial_resistance
    Mr, note_m = _try(moment_resistance, s, Fy_MPa)
    Vr, note_v = _try(shear_resistance, s, Fy_MPa)
    bending = None if Mr is None else abs(moment_kNm) / Mr
    interaction = None if bending is None else axial_ratio + bending
    shear = None if Vr is None else abs(shear_kN) / Vr
    in_scope = interaction is not None and shear is not None
    if not in_scope:
        governing = "scope"
    else:
        governing = "interaction" if interaction >= shear else "shear"
    return MemberCheck(
        section=s.name, length_mm=length_mm, axial_kN=axial_kN,
        moment_kNm=moment_kNm, shear_kN=shear_kN,
        axial_resistance_kN=axial_resistance, Mr_kNm=Mr, Vr_kN=Vr,
        axial_ratio=axial_ratio, bending_ratio=bending,
        interaction_ratio=interaction, shear_ratio=shear,
        passes=in_scope and interaction <= 1.0 and shear <= 1.0,
        governing=governing, in_scope=in_scope,
        scope_note=" ".join(n for n in (note_m, note_v) if n),
    )
