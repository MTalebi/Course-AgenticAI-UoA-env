"""The course section table: 27 W shapes read from data/sections.csv.

The values come from the public AISC Shapes Database v16.0, converted to SI
units. Teaching table: it is a small extract and must not be used for design.
"""

from __future__ import annotations

import csv
import difflib
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Iterable

DATA_FILE = Path(__file__).parent / "data" / "sections.csv"


@dataclass(frozen=True)
class Section:
    """One W shape. Units are in the field names (mm, mm2, mm3, mm4, kg/m).

    b_mm is the flange width, t_mm the flange thickness, w_mm the web
    thickness. b_2t is the flange slenderness b/(2t) and h_w the web
    slenderness h/w, both as listed in the AISC table.
    """

    name: str
    us_name: str
    mass_kg_m: float
    A_mm2: float
    d_mm: float
    b_mm: float
    t_mm: float
    w_mm: float
    Ix_mm4: float
    Zx_mm3: float
    Sx_mm3: float
    rx_mm: float
    ry_mm: float
    Iy_mm4: float
    b_2t: float
    h_w: float

    def as_dict(self) -> dict:
        """Plain data, for a tool result."""
        return asdict(self)


def _normalize(name: str) -> str:
    """'w 410 X 46' -> 'W410x46'."""
    return "".join(str(name).split()).upper().replace("X", "x")


@lru_cache(maxsize=1)
def _table() -> dict[str, Section]:
    """Read the CSV file once. Keys are SI names in file order."""
    table: dict[str, Section] = {}
    with open(DATA_FILE, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            values = {
                f.name: row[f.name] if f.type == "str" else float(row[f.name])
                for f in fields(Section)
            }
            table[values["name"]] = Section(**values)
    return table


@lru_cache(maxsize=1)
def _lookup() -> dict[str, Section]:
    """Normalized SI names and US names -> Section."""
    lookup: dict[str, Section] = {}
    for section in _table().values():
        lookup[_normalize(section.name)] = section
        lookup[_normalize(section.us_name)] = section
    return lookup


def get_section(name: str) -> Section:
    """Return one section of the course table (teaching table).

    Accepts the SI name in any spacing and case ('W410x46', 'w410X46',
    'W 410 x 46') and the US name ('W16x31'). An unknown name raises KeyError
    with the three closest SI names in the message.
    """
    lookup = _lookup()
    key = _normalize(name)
    if key in lookup:
        return lookup[key]
    si_names = list(_table())
    closest = difflib.get_close_matches(key, si_names, n=3, cutoff=0.0)
    raise KeyError(
        f"Unknown section {name!r}. Closest names in the course table: "
        f"{', '.join(closest)}. Use one of the 27 names of list_sections()."
    )


def _mass_key(section: Section) -> tuple[float, float, str]:
    """Lightest first; equal masses (to 0.1 kg/m): shallower first, then by name."""
    return (round(section.mass_kg_m, 1), section.d_mm, section.name)


_SORT_FIELDS = {"mass": "mass_kg_m", "depth": "d_mm"}


def list_sections(
    sort_by: str = "mass",
    max_depth_mm: float | None = None,
    allowed: Iterable[str] | None = None,
) -> list[Section]:
    """Return the sections of the course table in a stated order (teaching table).

    sort_by: 'mass' (the default; the order in which "lightest" is decided:
    mass rounded to 0.1 kg/m, then depth, then name), 'depth', 'name', or any
    numeric field of Section such as 'Ix_mm4'.
    max_depth_mm: keep sections whose actual depth d_mm is not above this value.
    allowed: keep only these names (any form that get_section accepts).
    """
    sections = list(_table().values())
    if allowed is not None:
        keep = {get_section(name).name for name in allowed}
        sections = [s for s in sections if s.name in keep]
    if max_depth_mm is not None:
        sections = [s for s in sections if s.d_mm <= max_depth_mm]
    if sort_by == "mass":
        return sorted(sections, key=_mass_key)
    if sort_by == "name":
        return sorted(sections, key=lambda s: s.name)
    field = _SORT_FIELDS.get(sort_by, sort_by)
    numeric = {f.name for f in fields(Section) if f.type != "str"}
    if field not in numeric:
        raise ValueError(
            f"Cannot sort by {sort_by!r}. Use 'mass', 'depth', 'name', or one of {sorted(numeric)}."
        )
    return sorted(sections, key=lambda s: (getattr(s, field), s.name))
