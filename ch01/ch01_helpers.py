"""Code that Chapter 1 needs and that is not the point of its lessons.

The toy language model, the synthetic concrete-strength data, the six tools
around the portal frame (demonstration D1.5), the small repair list of D1.6,
and the number check of D1.4. Everything here is ordinary Python; nothing
calls a language model.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from cekit.frame2d import FrameModel, Support, check_frame, portal_frame, solve
from cekit.sections import list_sections

HERE = Path(__file__).parent

# ---- the toy language model (D1.8) --------------------------------------------
def load_words(path: str | Path = HERE / "data" / "beam_paragraph.txt") -> list[str]:
    text = Path(path).read_text(encoding="utf-8").lower()
    return re.findall(r"[a-z]+|[.,]", text)


def count_followers(words: list[str]) -> dict[str, Counter]:
    """For every word, how often each other word came right after it."""
    follows: dict[str, Counter] = defaultdict(Counter)
    for a, b in zip(words, words[1:]):
        follows[a][b] += 1
    return follows


def write(follows, start: str, n_words: int, temperature: float, seed: int) -> str:
    """Generate text one word at a time by sampling from the counts."""
    rng = random.Random(seed)
    out = [start]
    for _ in range(n_words):
        options = follows[out[-1]]
        weights = [n ** (1 / temperature) for n in options.values()]
        out.append(rng.choices(list(options), weights=weights)[0])
    return " ".join(out).replace(" .", ".").replace(" ,", ",")


# ---- a rule learned from examples (Section 1.4) --------------------------------
def strength_data() -> tuple[np.ndarray, np.ndarray]:
    """Twelve synthetic points: water-cement ratio and 28-day strength in MPa.
    Made from an Abrams-type curve, f'c = 96 / 7^(w/c), with 4 percent random scatter."""
    rng = np.random.default_rng(7)
    wc = np.round(np.linspace(0.35, 0.70, 12), 3)
    fc = np.round(96.0 / 7.0 ** wc * (1 + rng.normal(0, 0.04, wc.size)), 1)
    return wc, fc


# ---- the form of D1.1 ------------------------------------------------------------
class BeamRequest(BaseModel):
    """The form the model fills: only values the email states."""
    span_m: float
    spacing_m: float
    dead_load_kPa: float
    beam_self_weight_kN_per_m: float
    live_load_kPa: float
    deflection_ratio: int


# ---- D1.4: every number in a note must be a computed value -------------------------
def numbers_in(note: str) -> list[float]:
    """The numbers written in a note, without section names such as W410x46 and span/360."""
    cleaned = re.sub(r"W\d+x\d+|[Ll]/\d+|span/\d+|portée/\d+", " ", note)
    return [float(x.replace(",", ".")) for x in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?", cleaned)]


def check_note(note: str, computed: dict[str, float], decimals: int = 1) -> list[float]:
    """Return the numbers of the note that equal no computed value (after rounding)."""
    allowed = {round(v, d) for v in computed.values() for d in range(decimals + 1)}
    return [x for x in numbers_in(note) if x not in allowed]


# ---- D1.5: six tools around the portal frame ----------------------------------------
class FrameDesk:
    """The portal frame E3 with six small tools around it. Each tool returns plain data."""
    DRIFT_LIMIT_MM, DRIFT_FACTOR = 8.0, 0.625        # story height / 500; service load 25 of 40 kN

    def __init__(self) -> None:
        self.model: FrameModel = portal_frame()
        self.result = None

    def get_summary(self) -> dict:
        m = self.model
        return {"columns": m.members[0].section, "beam": m.members[1].section,
                "bases": "fixed" if m.supports[0].rz else "pinned",
                "analysis_is_current": self.result is not None}

    def set_support(self, base: str) -> dict:
        fixed = (base == "fixed")
        self.model.supports = [Support(node=s.node, ux=True, uy=True, rz=fixed) for s in self.model.supports]
        self.result = None
        return {"bases": base, "note": "run the analysis again"}

    def set_section(self, group: str, section: str) -> dict:
        for member in self.model.members:
            if (group == "columns") == member.id.startswith("C"):
                member.section = section
        self.result = None
        return {group: section, "note": "run the analysis again"}

    def list_sections(self, max_depth_mm: float) -> dict:
        shapes = list_sections(sort_by="mass", max_depth_mm=max_depth_mm)
        return {"lightest_first": [f"{s.name} ({s.mass_kg_m:.1f} kg/m)" for s in shapes[:6]]}

    def run_analysis(self) -> dict:
        self.result = solve(self.model)
        sway = self.result.displacements["N2"].ux_mm
        return {"sway_factored_mm": round(sway, 2), "sway_service_mm": round(sway * self.DRIFT_FACTOR, 2)}

    def check_members(self) -> dict:
        if self.result is None:
            return {"error": "no current analysis; call run_analysis first"}
        c = check_frame(self.model, self.result, self.DRIFT_LIMIT_MM, self.DRIFT_FACTOR)
        return {"passes_teaching_checks": c.passes, "largest_interaction": round(c.max_interaction, 3),
                "service_sway_mm": round(max(c.story_drifts_mm), 2), "limit_mm": self.DRIFT_LIMIT_MM,
                "mass_kg": round(c.mass_kg, 1)}

    def tools(self) -> dict:
        return {name: getattr(self, name) for name in
                ("get_summary", "set_support", "set_section", "list_sections", "run_analysis", "check_members")}


def _decl(name: str, description: str, properties: dict | None = None) -> dict:
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {},
                           "required": list(properties or {})}}


DECLARATIONS = [
    _decl("get_summary", "Read the current frame: sections, base condition, whether the analysis is current."),
    _decl("set_support", "Set both column bases.", {"base": {"type": "string", "enum": ["fixed", "pinned"]}}),
    _decl("set_section", "Change the section of the columns or of the beam.",
          {"group": {"type": "string", "enum": ["columns", "beam"]},
           "section": {"type": "string", "description": "W shape name, for example W250x73."}}),
    _decl("list_sections", "List the lightest W shapes no deeper than a limit.",
          {"max_depth_mm": {"type": "number", "description": "Largest section depth in mm."}}),
    _decl("run_analysis", "Analyze the frame. Returns the sway at the beam level in mm."),
    _decl("check_members", "Teaching member checks and the service sway against the 8 mm limit."),
]

# ---- D1.6: a short list of repairs -----------------------------------------------------
class Repair(BaseModel):
    reason: str = Field(description="One sentence: why this repair matches the request.")
    action: Literal["add_roller", "add_pin", "ask_engineer"]
    node: str = Field(description="The node the repair applies to, for example N3.")


def apply_repair(model: FrameModel, repair: Repair) -> FrameModel:
    """Code applies the chosen repair to a copy of the model."""
    fixed = model.model_copy(deep=True)
    if repair.action == "add_roller":
        fixed.supports.append(Support(node=repair.node, ux=False, uy=True, rz=False))
    elif repair.action == "add_pin":
        fixed.supports.append(Support(node=repair.node, ux=True, uy=True, rz=False))
    return fixed
