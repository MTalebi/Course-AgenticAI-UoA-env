"""Code that Chapter 2b (Session 4) needs and that is not the point of its lessons.

Everything here is ordinary Python; nothing calls a language model.

1. Section 4.2: the keyword rule for the use of a floor (the static baseline,
   written on the ten development descriptions of T3), a longer rule made from
   the words of clause 3.2, the confusion table, and the beam that follows
   from a use.
2. Section 4.3: the applied loads of a frame model and the equilibrium check.
3. Section 4.4: the form for a floor framing as a graph (things and triples),
   the cleaning of names, the conversion to `cekit.graphs`, and the scorer.
4. Section 4.5: a drawing function for a simply supported beam, the check of
   a drawing, and the runner that tests a generated function in the sandbox.
5. Lab 4: the conversion of a graph from the student's own form for `takedown`.

Teaching code with a stated scope. Not for design.
"""
from __future__ import annotations

import inspect
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from cekit.frame2d import FrameModel, check_model, compare_models, solve
from cekit.errors import UnstableModelError
from cekit.graphs import Element, SupportEdge, takedown
from cekit.guide import USES, live_load_kPa, load_clauses
from cekit.sandbox import check_imports, run_script
from cekit.steel import BeamCheck, line_loads, select_beam

USE_KEYS: tuple[str, ...] = (*USES, "cannot_tell")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def class_numbers(name: str, planned: str, folder: str | Path = "recorded") -> dict | None:
    """The class's own numbers from a lab, typed in by the instructor after the hand-in
    (recorded/class_<name>.json). With no file: print TO MEASURE and return None."""
    path = Path(folder) / f"class_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"TO MEASURE: {planned}. Entered after the class hands in; this book states no result until then.")
    return None


# ---- 4.2 the static rule: keywords in front of the table ----------------------------
# Written while reading the ten development descriptions of T3, the row names of
# Table 3.1, and the 2.4 m height of clause 3.2, and nothing else. The first row
# whose word occurs in the description decides (the order follows clause 3.2).
KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("corridor_or_exit", ("corridor", "exit", "stair", "landing")),
    ("heavy_storage", ("pallet", "heavy storage")),
    ("light_storage", ("shelving", "storeroom", "light storage")),
    ("mechanical_room", ("mechanical", "electrical", "switchgear", "transformer")),
    ("classroom", ("classroom", "training")),
    ("assembly", ("assembly", "lunch")),
    ("retail", ("retail",)),
    ("roof_without_access", ("roof",)),                  # before "office": "Roof over the office block"
    ("office", ("office", "workstation")),
    ("residential", ("residential",)),
    ("parking_for_cars", ("parking",)),
]
HEIGHT = re.compile(r"(\d+(?:\.\d+)?)\s*m\b(?!2)")      # "to 1.8 m"; not "3 m2"


def _by_keywords(text: str, table: list[tuple[str, tuple[str, ...]]]) -> str:
    low = text.lower()
    for use, words in table:
        if any(word in low for word in words):
            if use == "light_storage":                   # clause 3.2 (d): higher than 2.4 m is heavy storage
                heights = [float(h) for h in HEIGHT.findall(low)]
                if not heights:
                    return "cannot_tell"                 # shelving, but no stored height
                return "heavy_storage" if max(heights) > 2.4 else "light_storage"
            return use
    return "cannot_tell"


def keyword_rule(text: str) -> str:
    """The static rule: a room description -> a use key of Table 3.1, or 'cannot_tell'."""
    return _by_keywords(text, KEYWORDS)


# A longer rule: the same code with every noun that clause 3.2 itself names, rule by
# rule, in the order of the clause. Written from the clause text, but by a builder who
# had already read the test descriptions, so its test score is not a clean one (the
# chapter says so).
KEYWORDS_LONG: list[tuple[str, tuple[str, ...]]] = [
    ("cannot_tell", ("multi-purpose", "flex space", "shell space", "tenant area", "not yet decided",
                     "truck", "van ", "vans", "forklift", "machinery", "tank")),
    ("corridor_or_exit", ("corridor", "exit", "stair", "landing", "ramp", "vestibule", "lobby")),
    ("heavy_storage", ("pallet", "racking", "compact", "mobile shelving", "stack room", "heavy storage")),
    ("light_storage", ("shelving", "storeroom", "stored", "storage", "light storage")),
    ("mechanical_room", ("mechanical", "electrical", "switchgear", "transformer", "air handling", "boiler",
                         "pump", "server", "elevator machine")),
    ("classroom", ("classroom", "training", "teaching")),
    ("assembly", ("assembly", "lunch", "cafeteria", "fitness", "reading area", "waiting", "terrace")),
    ("retail", ("retail", "customers", "sale", "display of goods")),
    ("roof_without_access", ("roof",)),
    ("office", ("office", "workstation", "open-plan", "reception desk", "dispatch", "control room",
                "copy room", "washroom", "locker room")),
    ("residential", ("residential", "suite", "bunk", "beds")),
    ("parking_for_cars", ("parking",)),
]
SEATS = re.compile(r"(\d+)\s*seats|seats\s*(?:for\s*)?(\d+)")


def keyword_rule_long(text: str) -> str:
    """The longer static rule: every noun of clause 3.2, plus its two numbers (2.4 m, 12 seats)."""
    low = text.lower()
    if "meeting room" in low or "boardroom" in low:      # clause 3.2 (g) and (i): the seats decide
        seats = [int(a or b) for a, b in SEATS.findall(low)]
        return "cannot_tell" if not seats else ("assembly" if max(seats) > 12 else "office")
    return _by_keywords(text, KEYWORDS_LONG)


def decision_context() -> str:
    """What the model is given to choose a use: the row keys of Table 3.1 and clause 3.2 in full.
    The loads of the table are left out on purpose: the model picks the row, code reads the number."""
    clause = next(c for c in load_clauses() if c["id"] == "3.2")
    rows = ", ".join(USES)
    return (f"Rows of Table 3.1 (keys): {rows}. A twelfth answer is allowed: cannot_tell.\n\n"
            f"Clause 3.2 {clause['title']}\n{clause['text']}")


def beam_for_use(use: str, span_m: float = 8.0, spacing_m: float = 2.5, dead_kPa: float = 3.6,
                 self_weight_kN_m: float = 0.6, deflection_ratio: int = 360) -> BeamCheck:
    """The mezzanine beam of example E1 for one use: the table gives the live load,
    `line_loads` the line loads, `select_beam` the lightest passing W shape. All code."""
    loads = line_loads(dead_kPa, live_load_kPa(use), spacing_m, self_weight_kN_m)
    return select_beam(span_m, loads.w_factored_kN_m, loads.w_live_kN_m, deflection_ratio=deflection_ratio)


# The confusion table groups the eleven rows so that it fits on a page.
GROUPS = {"light_storage": "light storage", "heavy_storage": "heavy storage", "assembly": "assembly",
          "office": "office", "corridor_or_exit": "corridor or exit", "cannot_tell": "cannot tell"}
GROUP_ORDER = ["office", "assembly", "corridor or exit", "light storage", "heavy storage", "other rows", "cannot tell"]


def group_of(use: str) -> str:
    return GROUPS.get(use, "other rows")


def confusion(truths: list[str], answers: list[str]) -> dict[tuple[str, str], int]:
    """Counts by (group of the true use, group of the returned use). A wrong row inside
    'other rows' still counts as wrong in `count_correct`; the table only groups the display."""
    return dict(Counter((group_of(t), group_of(a)) for t, a in zip(truths, answers)))


def count_correct(truths: list[str], answers: list[str]) -> int:
    return sum(t == a for t, a in zip(truths, answers))


def false_cannot_tell(truths: list[str], answers: list[str]) -> int:
    """How often the method said cannot_tell when the truth was a use."""
    return sum(a == "cannot_tell" and t != "cannot_tell" for t, a in zip(truths, answers))


def plot_confusions(tables: dict[str, tuple[list[str], list[str]] | None]):
    """Figure F4.2: one confusion table per method, side by side. A method whose value is
    None (not measured yet) gets an empty panel that says so."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tables), figsize=(5.4 * len(tables), 4.6), squeeze=False)
    n = len(GROUP_ORDER)
    for ax, (title, pair) in zip(axes[0], tables.items()):
        ax.set_xticks(range(n), GROUP_ORDER, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(n), GROUP_ORDER, fontsize=8)
        ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlabel("returned"); ax.set_ylabel("true use (clause 3.2)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
        if pair is None:
            ax.set_title(f"{title}\nTO MEASURE", fontsize=10)
            ax.text((n - 1) / 2, (n - 1) / 2, "no recorded runs yet", ha="center", va="center", color="#5F6B76")
            continue
        truths, answers = pair
        table = confusion(truths, answers)
        ax.set_title(f"{title}\n{count_correct(truths, answers)} of {len(truths)} correct", fontsize=10)
        for (t, a), k in table.items():
            i, j = GROUP_ORDER.index(t), GROUP_ORDER.index(a)
            same = t == a
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#DCEBF7" if same else "#FADBD8"))
            ax.text(j, i, str(k), ha="center", va="center", fontsize=11, fontweight="bold" if same else "normal")
        for k in range(n + 1):
            ax.axhline(k - 0.5, color="#C9CED3", lw=0.6); ax.axvline(k - 0.5, color="#C9CED3", lw=0.6)
    fig.tight_layout()
    return fig


# ---- 4.3 a generated frame model: the check after solving ---------------------------
def applied_loads(model: FrameModel) -> tuple[float, float]:
    """The loads on a model, added up by code: (horizontal to the right, vertical downward), in kN."""
    xy = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    members = {m.id: m for m in model.members}
    fx = sum(load.fx_kN for load in model.node_loads)
    down = -sum(load.fy_kN for load in model.node_loads)
    for load in model.member_loads:
        m = members[load.member]
        down += load.w_kN_m * abs(xy[m.end][0] - xy[m.start][0])
    return fx, down


def equilibrium_problems(model: FrameModel, result, expect_down_kN: float | None = None,
                         expect_right_kN: float | None = None, tolerance_kN: float = 0.01) -> list[str]:
    """Reactions against loads. An empty list means they balance.

    The reactions are compared with the loads the model holds and, when given, with the
    totals a person added up from the request (`expect_down_kN`, `expect_right_kN`). The
    second comparison is the one with teeth: a load the model left out is in neither the
    model nor its reactions.
    """
    fx, down = applied_loads(model)
    rx = sum(r.rx_kN for r in result.reactions.values()) + 0.0
    ry = sum(r.ry_kN for r in result.reactions.values()) + 0.0
    rx, ry = (0.0 if abs(rx) < 5e-4 else rx), (0.0 if abs(ry) < 5e-4 else ry)
    problems = []
    if abs(ry - down) > tolerance_kN or abs(rx + fx) > tolerance_kN:
        problems.append(f"The reactions ({ry:.2f} kN up, {rx:.2f} kN horizontal) do not balance the loads of the "
                        f"model ({down:.2f} kN down, {fx:.2f} kN to the right).")
    if expect_down_kN is not None and abs(ry - expect_down_kN) > tolerance_kN:
        problems.append(f"The vertical reactions add to {ry:.1f} kN, but the gravity loads of the request add to "
                        f"{expect_down_kN:.1f} kN. A load is missing, doubled, or on a member of the wrong length.")
    if expect_right_kN is not None and abs(-rx - expect_right_kN) > tolerance_kN:
        problems.append(f"The horizontal reactions add to {-rx:.1f} kN, but the horizontal loads of the request add "
                        f"to {expect_right_kN:.1f} kN. A load is missing, doubled, or has the wrong sign.")
    return problems


def model_problems(model: FrameModel, expect_down_kN: float | None = None,
                   expect_right_kN: float | None = None) -> list[str]:
    """Every check of Section 4.3 in one list: before solving (`check_model`), the
    stability test of the solver, and equilibrium after solving. Each line says what
    is wrong in words that can go back to the model as they are."""
    problems = check_model(model)
    if problems:
        if any("missing node" in p for p in problems):
            problems.append("The nodes of the model are: " + ", ".join(n.id for n in model.nodes) + ".")
        return problems
    try:
        result = solve(model)
    except UnstableModelError as error:
        return [f"The model can move: {error}"]
    return equilibrium_problems(model, result, expect_down_kN, expect_right_kN)


def equal_runs(truth: FrameModel, produce: Callable[[], FrameModel], n: int = 10) -> list[bool]:
    """Call `produce` n times; for each result say whether it is the same structure as `truth`
    (`compare_models`). A reply that is not a valid model counts as not equal."""
    out = []
    for _ in range(n):
        try:
            out.append(compare_models(truth, produce()).equal)
        except (ValidationError, ValueError, KeyError):
            out.append(False)
    return out


# ---- 4.4 a floor framing as a graph ---------------------------------------------------
RELATIONS = ("is_supported_by", "has_use")


class Thing(BaseModel):
    """One thing of the framing, as the text names it."""
    id: str = Field(description="The name as written in the text, for example S1, B2, G1, C3.")
    kind: Literal["panel", "beam", "girder", "column"]
    length_m: float | None = Field(description="Stated length in meters (the long side of a panel). Null if not stated.")
    width_m: float | None = Field(description="Panels only: the stated width in meters. Null otherwise.")


class Triple(BaseModel):
    """One fact: (subject, relation, object)."""
    subject: str = Field(description="Name of a thing.")
    relation: Literal["is_supported_by", "has_use"]
    object: str = Field(description="is_supported_by: the name of the thing below. has_use: the use in the words of the text.")
    at_m: float | None = Field(description="is_supported_by only: where the subject lands on the object, in meters, "
                                           "as the text states it. Null if the text gives no position.")
    measured_from: str | None = Field(description="The support that distance is measured from, as stated "
                                                  "(for example C1). Null if at_m is null.")


class FramingGraph(BaseModel):
    """What the model returns for a framing description. There is no field for a load or a share."""
    things: list[Thing]
    triples: list[Triple]


_PREFIX = {"slab": "S", "panel": "S", "deck": "S", "beam": "B", "girder": "G", "column": "C", "col": "C"}


def clean_name(name: str) -> str:
    """One name per thing: 'B-1', 'b1', 'beam 1', and 'Beam B1' all become 'B1'."""
    low = name.strip().lower()
    m = re.fullmatch(r"(?:(slab|panel|deck|beam|girder|column|col)\.?\s*)?(?:(panel)\s*)?([a-z])?[\s\-_.]*(\d+)", low)
    if not m:
        return name.strip()
    word, _, letter, number = m.groups()
    if letter is None and word is None:
        return name.strip()
    return f"{(letter or _PREFIX[word]).upper()}{int(number)}"


def clean_graph(graph: FramingGraph) -> FramingGraph:
    """Clean the names, and drop things and triples that are listed twice after cleaning."""
    graph = FramingGraph.model_validate(graph.model_dump())
    things, seen = [], set()
    for t in graph.things:
        t = t.model_copy(update={"id": clean_name(t.id)})
        if t.id not in seen:
            seen.add(t.id)
            things.append(t)
    triples, seen3 = [], set()
    for t in graph.triples:
        obj = clean_name(t.object) if t.relation == "is_supported_by" else t.object
        t = t.model_copy(update={"subject": clean_name(t.subject), "object": obj,
                                 "measured_from": clean_name(t.measured_from) if t.measured_from else None})
        if (t.subject, t.relation, t.object) not in seen3:
            seen3.add((t.subject, t.relation, t.object))
            triples.append(t)
    return FramingGraph(things=things, triples=triples)


def to_load_path(graph: FramingGraph) -> tuple[list[Element], list[SupportEdge]]:
    """The cleaned graph in the form `cekit.graphs.takedown` takes. Code orders the two ends
    of a beam or girder: its first end is the support that a stated distance is measured from."""
    graph = FramingGraph.model_validate(graph.model_dump())
    uses = {t.subject: t.object for t in graph.triples if t.relation == "has_use"}
    elements = [Element(id=t.id, kind=t.kind, length_m=t.length_m,
                        width_m=t.width_m if t.kind == "panel" else None, use=uses.get(t.id)) for t in graph.things]
    supports = [t for t in graph.triples if t.relation == "is_supported_by"]
    first_end = {}                                       # member -> the support its distances are measured from
    for t in supports:
        if t.at_m is not None and t.measured_from:
            first_end[t.object] = t.measured_from
    edges = []
    for t in supports:
        end = None
        if t.subject in first_end:
            end = "first" if t.object == first_end[t.subject] else "second"
        edges.append(SupportEdge(supported=t.subject, by=t.object, end=end, at_m=t.at_m))
    return elements, edges


def edge_key(edge: Any) -> tuple:
    """(supported, by, position): what has to agree for an extracted edge to count as found."""
    e = edge if isinstance(edge, dict) else edge.model_dump()
    return (e["supported"], e["by"], None if e.get("at_m") is None else round(e["at_m"], 2))


def score_edges(truth_edges: list, got_edges: list) -> dict:
    """Edges found of edges present, and extra edges."""
    truth, got = {edge_key(e) for e in truth_edges}, {edge_key(e) for e in got_edges}
    return {"present": len(truth), "found": len(truth & got), "extra": len(got - truth)}


def score_extraction(case: dict, graph: Any) -> dict:
    """Score one extracted graph against the hand-made graph of a T8 case: edges found of
    edges present, extra edges, and whether the column loads equal the truth (the panel
    loads are taken from the truth file, so only the extraction is scored)."""
    truth = case["truth"]
    elements, edges = to_load_path(clean_graph(graph))
    score = score_edges(truth["edges"], edges)
    try:
        carries = takedown(elements, edges, truth["panel_loads_kPa"])
        score["columns_equal"] = all(abs(carries.get(c, -1.0) - kN) < 0.05 for c, kN in truth["column_loads_kN"].items())
    except ValueError:                                   # LoadPathError: the graph breaks a rule
        score["columns_equal"] = False
    return score


def mentions(text: str, values: tuple[float, ...], tolerance: float = 0.05) -> bool:
    """True when every value occurs among the numbers written in a text."""
    found = [float(x) for x in _NUMBER.findall(text or "")]
    return all(any(abs(f - v) <= tolerance for f in found) for v in values)


# ---- 4.5 a drawing function you wrote, and the check of any drawing -------------------
def beam_svg(span_m: float, load_kN_m: float | None = None, reactions_kN: tuple[float, float] | None = None,
             caption: str = "") -> str:
    """Draw a simply supported beam as SVG text. Every number in a label is an argument."""
    w, h, x0, x1, y = 520, 210, 60, 460, 120
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
           f'<line class="beam" x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#1F2933" stroke-width="5"/>']
    for x in (x0, x1):
        out.append(f'<polygon class="support" points="{x},{y + 3} {x - 13},{y + 26} {x + 13},{y + 26}" '
                   f'fill="#DCEBF7" stroke="#0072B2" stroke-width="1.5"/>')
    if load_kN_m is not None:
        arrows = "".join(f'<line x1="{x}" y1="{y - 42}" x2="{x}" y2="{y - 7}" stroke="#C8730A" stroke-width="1.4"/>'
                         f'<polygon points="{x - 4},{y - 12} {x + 4},{y - 12} {x},{y - 4}" fill="#C8730A"/>'
                         for x in range(x0, x1 + 1, 40))
        out.append(f'<g class="load"><line x1="{x0}" y1="{y - 42}" x2="{x1}" y2="{y - 42}" stroke="#C8730A" '
                   f'stroke-width="1.4"/>{arrows}</g>')
        out.append(f'<text x="{(x0 + x1) / 2}" y="{y - 52}" text-anchor="middle" font-family="Helvetica, Arial" '
                   f'font-size="14">{load_kN_m:g} kN/m</text>')
    if reactions_kN is not None:
        for x, r in zip((x0, x1), reactions_kN):
            out.append(f'<text x="{x}" y="{y + 46}" text-anchor="middle" font-family="Helvetica, Arial" '
                       f'font-size="14">{r:g} kN</text>')
    out.append(f'<text x="{(x0 + x1) / 2}" y="{y + 22}" text-anchor="middle" font-family="Helvetica, Arial" '
               f'font-size="14">{span_m:g} m</text>')
    if caption:
        out.append(f'<text x="{w / 2}" y="{h - 14}" text-anchor="middle" font-family="Helvetica, Arial" '
                   f'font-size="12" fill="#5F6B76">{caption}</text>')
    out.append("</svg>")
    return "\n".join(out)


def check_drawing(svg_text: str, supports: int, loads: int, allowed_numbers: set[float]) -> list[str]:
    """Three checks of a drawing: it parses as XML; it has the expected number of elements
    with class 'support' and class 'load'; every number in a text label is an allowed value."""
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as error:
        return [f"The drawing does not parse as XML: {error}."]
    problems = []
    classes = Counter(c for el in root.iter() for c in (el.get("class") or "").split())
    for name, expected in (("support", supports), ("load", loads)):
        if classes[name] != expected:
            problems.append(f"Expected {expected} element(s) with class '{name}', found {classes[name]}.")
    for el in root.iter():
        if el.tag.endswith("text"):
            for number in _NUMBER.findall("".join(el.itertext())):
                if float(number) not in allowed_numbers:
                    problems.append(f"The label '{''.join(el.itertext()).strip()}' holds {number}, "
                                    f"which is not a value of the inputs or the results.")
    return problems


# ---- 4.5 a generated function, tested in the sandbox -----------------------------------
def test_in_sandbox(code: str, tests: Callable, name: str = "column_resistance") -> list[str]:
    """Run `tests(<the generated function>)` in the sandbox and return its list of failures.

    `code` is the text of the generated function. It may import `math` and nothing else.
    `tests` is a function that takes the generated function and returns a list of sentences,
    one per failed test (empty when all pass). Its source text is sent to the sandbox with
    the code, so the generated code never runs in the notebook's own process.
    """
    refused = check_imports(code, allowed_imports=("math",))
    if refused:
        return ["The code was refused before running: " + " ".join(refused)]
    script = (code.rstrip() + "\n\n" + inspect.getsource(tests) + "\n"
              f"import json\nprint('FAILURES=' + json.dumps({tests.__name__}({name})))\n")
    result = run_script(script, timeout_s=20, allowed_imports=("math", "json"))
    if not result.ok:
        last = (result.stderr.strip().splitlines() or ["no output"])[-1]
        return [f"The code did not run to its end: {last}"]
    # The last such line: the tests print it after the generated code has run, so a line that
    # the generated code itself printed cannot stand in for it.
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("FAILURES=")]
    if not lines:
        return ["The tests printed no result: the code may have stopped the script early."]
    return json.loads(lines[-1][len("FAILURES="):])


def strip_fence(text: str) -> str:
    """The code inside a Markdown fence, if the reply has one; else the text as it is."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip() + "\n"


# ---- Lab 4, step 4: any extracted graph into the form of `takedown` ---------------------
def load_path_from(graph: Any) -> tuple[list[Element], list[SupportEdge]]:
    """Clean an extracted graph and convert it for `cekit.graphs.takedown`, whatever fields
    the student's form has. A field the form does not ask for (for example `at_m` or
    `measured_from`) is taken as null, so that the load-path check can say what is missing."""
    import copy

    data = copy.deepcopy(graph if isinstance(graph, dict) else graph.model_dump())
    for thing in data.get("things", []):
        thing.setdefault("length_m", None)
        thing.setdefault("width_m", None)
    for triple in data.get("triples", []):
        triple.setdefault("at_m", None)
        triple.setdefault("measured_from", None)
    return to_load_path(clean_graph(FramingGraph.model_validate(data)))
