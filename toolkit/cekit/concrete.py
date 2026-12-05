"""Reinforced concrete beam in flexure (example E2).

Teaching functions with a stated scope: singly reinforced rectangular section,
one layer of tension steel, normal-density concrete. They are not complete
design checks and must not be used for design. The formulas are those of the
course plan (01_Examples_and_Toolkit.md, Section 3); the instructor checks
them against the current standard.

Units: mm, mm2, MPa; moments in kN m.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from cekit.errors import NoBarChoiceError, ScopeError

__all__ = [
    "PHI_C", "PHI_S", "BAR_AREA_MM2", "BAR_DIAMETER_MM", "ScopeError", "NoBarChoiceError",
    "FlexureResult", "BarChoice", "stress_block", "flexural_resistance",
    "effective_depth", "required_steel", "min_steel", "pick_bars",
]

PHI_C = 0.65  # resistance factor for concrete
PHI_S = 0.85  # resistance factor for reinforcing steel

BAR_AREA_MM2 = {"10M": 100, "15M": 200, "20M": 300, "25M": 500, "30M": 700, "35M": 1000}
BAR_DIAMETER_MM = {"10M": 11.3, "15M": 16.0, "20M": 19.5, "25M": 25.2, "30M": 29.9, "35M": 35.7}

PICK_SIZES = ("15M", "20M", "25M", "30M", "35M")  # sizes that pick_bars may use
PICK_COUNTS = range(2, 7)                         # 2 to 6 bars


def _bar(size: str, table: dict[str, float]) -> float:
    key = str(size).strip().upper()
    if key not in table:
        raise KeyError(f"Unknown bar size {size!r}. Use one of {', '.join(table)}.")
    return table[key]


@dataclass
class FlexureResult:
    """Result of flexural_resistance. Units are in the field names.

    steel_yields is True when c/d is not above c_over_d_limit = 700/(700 + fy).
    """

    alpha1: float
    beta1: float
    a_mm: float
    c_mm: float
    c_over_d: float
    c_over_d_limit: float
    steel_yields: bool
    Mr_kNm: float

    def as_dict(self) -> dict:
        return asdict(self)


def stress_block(fc_MPa: float) -> tuple[float, float]:
    """alpha1 = 0.85 - 0.0015 f'c and beta1 = 0.97 - 0.0025 f'c, neither below 0.67."""
    return max(0.85 - 0.0015 * fc_MPa, 0.67), max(0.97 - 0.0025 * fc_MPa, 0.67)


def flexural_resistance(
    b_mm: float, d_mm: float, As_mm2: float, fc_MPa: float, fy_MPa: float = 400
) -> FlexureResult:
    """Factored moment resistance of a singly reinforced rectangular beam (teaching function).

    a = phi_s As fy / (alpha1 phi_c f'c b), c = a / beta1,
    Mr = phi_s As fy (d - a/2), with phi_c = 0.65 and phi_s = 0.85.
    b_mm is the width, d_mm the effective depth, As_mm2 the tension steel area.
    The result says whether the steel yields; Mr is computed as if it does.
    """
    alpha1, beta1 = stress_block(fc_MPa)
    a = PHI_S * As_mm2 * fy_MPa / (alpha1 * PHI_C * fc_MPa * b_mm)
    c = a / beta1
    limit = 700 / (700 + fy_MPa)
    return FlexureResult(
        alpha1=alpha1, beta1=beta1, a_mm=a, c_mm=c, c_over_d=c / d_mm,
        c_over_d_limit=limit, steel_yields=c / d_mm <= limit,
        Mr_kNm=PHI_S * As_mm2 * fy_MPa * (d_mm - a / 2) / 1e6,
    )


def effective_depth(h_mm: float, cover_mm: float, stirrup: str, bar: str) -> float:
    """Effective depth d in mm for one layer of bars (teaching function).

    d = h - cover - stirrup diameter - half the bar diameter, with the nominal
    diameters of BAR_DIAMETER_MM. stirrup and bar are sizes such as '10M', '25M'.
    """
    return h_mm - cover_mm - _bar(stirrup, BAR_DIAMETER_MM) - _bar(bar, BAR_DIAMETER_MM) / 2


def required_steel(
    Mf_kNm: float, b_mm: float, d_mm: float, fc_MPa: float, fy_MPa: float = 400
) -> float:
    """Tension steel area in mm2 for which Mr equals Mf (teaching function).

    Solves Mf = phi_s As fy (d - a/2) for As (the smaller root of the
    quadratic). Raises ScopeError when the section cannot reach Mf as a singly
    reinforced section. Compare the result with min_steel yourself.
    """
    alpha1, _ = stress_block(fc_MPa)
    k = PHI_S * fy_MPa / (alpha1 * PHI_C * fc_MPa * b_mm)  # a = k As
    qa = PHI_S * fy_MPa * k / 2
    qb = -PHI_S * fy_MPa * d_mm
    qc = Mf_kNm * 1e6
    discriminant = qb**2 - 4 * qa * qc
    if discriminant < 0:
        raise ScopeError(
            f"A singly reinforced section b = {b_mm:g} mm, d = {d_mm:g} mm cannot reach "
            f"Mf = {Mf_kNm:g} kN m. Use a larger section."
        )
    return (-qb - math.sqrt(discriminant)) / (2 * qa)


def min_steel(b_mm: float, h_mm: float, fc_MPa: float, fy_MPa: float = 400) -> float:
    """Minimum tension steel in mm2: As,min = 0.2 sqrt(f'c) b h / fy (teaching function)."""
    return 0.2 * math.sqrt(fc_MPa) * b_mm * h_mm / fy_MPa


@dataclass
class BarChoice:
    """Result of pick_bars. Units are in the field names.

    `rejected` lists arrangements with a smaller or equal area that had enough
    steel but too little clear spacing, as short text.
    """

    count: int
    size: str
    label: str
    As_mm2: float
    As_required_mm2: float
    clear_spacing_mm: float
    min_clear_spacing_mm: float
    rejected: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _clear_spacing(count: int, size: str, b_mm: float, cover_mm: float, stirrup: str) -> float:
    """Clear distance between bars of one layer inside the stirrup, in mm."""
    inside = b_mm - 2 * cover_mm - 2 * _bar(stirrup, BAR_DIAMETER_MM)
    return (inside - count * BAR_DIAMETER_MM[size]) / (count - 1)


def pick_bars(
    As_required_mm2: float, b_mm: float, cover_mm: float = 40, stirrup: str = "10M"
) -> BarChoice:
    """Choose bars of one size for a required steel area (teaching function).

    Rule: the smallest total area at or above the requirement, from 2 to 6
    bars of one size from 15M to 35M; among equal areas the fewest bars; a
    choice is kept only if the clear spacing in the width b is at least the
    larger of 1.4 bar diameters and 30 mm. The spacing rule is a teaching rule.
    Raises NoBarChoiceError when no arrangement fits.
    """
    candidates = sorted(
        (count * BAR_AREA_MM2[size], count, size)
        for size in PICK_SIZES
        for count in PICK_COUNTS
        if count * BAR_AREA_MM2[size] >= As_required_mm2
    )
    rejected: list[str] = []
    for area, count, size in candidates:
        clear = _clear_spacing(count, size, b_mm, cover_mm, stirrup)
        minimum = max(1.4 * BAR_DIAMETER_MM[size], 30.0)
        if clear >= minimum:
            return BarChoice(count, size, f"{count}-{size}", area, As_required_mm2,
                             clear, minimum, rejected)
        rejected.append(f"{count}-{size}: clear spacing {clear:.1f} mm is below {minimum:.1f} mm")
    raise NoBarChoiceError(
        f"No arrangement of 2 to 6 bars (15M to 35M) gives {As_required_mm2:g} mm2 in a width "
        f"of {b_mm:g} mm with the spacing rule. Use a wider section or two layers (outside this scope)."
    )
