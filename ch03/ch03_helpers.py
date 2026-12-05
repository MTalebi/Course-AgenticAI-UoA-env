"""Code that Chapter 3 needs and that is not the point of its lessons.

Picture handling (bytes, crops, side-by-side views), the tuned image-code
baseline for the bar count, and the batch experiments behind the measured
tables. The lessons themselves (the forms, the calls, the conversion to
pixels, the measuring inside a box) are written out in the notebook.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, ValidationError

import cekit
from cekit.concrete import BAR_AREA_MM2, effective_depth, flexural_resistance
from cekit.flow import BLUE
from cekit.frame2d import FrameModel, compare_models, plot
from cekit.llm import MODEL
from cekit.sections import get_section
from cekit.vision import (Circle, bar_spacing_mm, bottom_row, find_circles, iou, list_sheets,
                          load_sheet, outline_size_px, to_pixels)

HERE = Path(__file__).parent
JSON = {"response_mime_type": "application/json"}
CLEAN_SKETCHES = HERE / "data" / "clean_sketches"     # T5 drawn without the hand-drawn style (make_data.py)


# ---- the forms (the notebook shows them; the experiments reuse them) -------------
LEGEND = ("Legend. A triangle is a pin. A triangle on a line or on circles is a roller. "
          "A hatched block is a fixed support. An arrow with a number is a point load in kN. "
          "A row of arrows is a uniform load in kN/m. Dimensions are in meters.")
SKETCH_REQUEST = ("Fill the form for the structure in this sketch: nodes first, then the members between "
                  "them, then supports, then loads. Put anything you cannot read in `unreadable`; do not guess.")


class SketchModel(FrameModel):
    unreadable: list[str] = Field(default_factory=list,
                                  description="Labels, symbols, or values that could not be read. Empty if none.")


Label = Literal["section_outline", "bar_callout", "width_label", "depth_label"]
MARK_REQUEST = ("Mark these four items on the drawing sheet, for the beam section only: section_outline (the "
                "outer rectangle of the beam section), bar_callout (the text that calls out the bottom bars), "
                "width_label (the number of the width dimension), depth_label (the number of the depth "
                "dimension). The box_2d should be [ymin, xmin, ymax, xmax] normalized to 0-1000.")


class Mark(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalized to 0-1000.")
    label: Label


class Marks(BaseModel):
    marks: list[Mark]


class Dimension(BaseModel):
    value_mm: float = Field(description="The number written on the dimension, in millimeters.")


class BarCallout(BaseModel):
    count: int = Field(description="Number of bars in the callout, for example 3 in 3-25M BOT.")
    size: Literal["10M", "15M", "20M", "25M", "30M", "35M"]
    position: Literal["bottom", "top"]


class SheetNotes(BaseModel):
    fc_MPa: float = Field(description="Concrete strength from the general notes, in MPa.")
    fy_MPa: float = Field(description="Reinforcing steel grade from the general notes, in MPa.")
    cover_mm: float = Field(description="Clear cover from the general notes, in mm.")
    stirrup_size: Literal["10M", "15M"] = Field(description="Bar size of the stirrup callout, for example 10M in 10M @ 200.")


class PhotoMark(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalized to 0-1000.")
    label: Literal["crack", "scale_card"]


class PhotoMarks(BaseModel):
    marks: list[PhotoMark]


PHOTO_REQUEST = ("Mark the crack and the scale card. "
                 "The box_2d should be [ymin, xmin, ymax, xmax] normalized to 0-1000.")
NOTES_REQUEST = "Read the general notes of this drawing sheet and the stirrup callout of the beam section."


def class_numbers(name: str, planned: str, folder: str | Path = "recorded") -> dict | None:
    """The class's own numbers from a lab, typed in by the instructor after the hand-in
    (recorded/class_<name>.json). With no file: print TO MEASURE and return None."""
    path = Path(folder) / f"class_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"TO MEASURE: {planned}. Entered after the class hands in; this book states no result until then.")
    return None


# ---- pictures --------------------------------------------------------------------
def png_bytes(image: Image.Image) -> bytes:
    """A PIL image as PNG bytes, the form the request takes."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def image_part(source) -> types.Part:
    """An image file (path: PNG, JPEG, or WEBP) or a PIL image as the image part of a request."""
    if isinstance(source, (str, Path)):
        kind = {".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}.get(Path(source).suffix.lower(), "png")
        return types.Part.from_bytes(data=Path(source).read_bytes(), mime_type=f"image/{kind}")
    return types.Part.from_bytes(data=png_bytes(source), mime_type="image/png")


def crop(image: Image.Image, box: Sequence[float], pad: int = 8) -> Image.Image:
    """The part of the image inside a pixel box, with a small margin."""
    left, top, right, bottom = box
    return image.crop((max(0, left - pad), max(0, top - pad),
                       min(image.width, right + pad), min(image.height, bottom + pad)))


def grow(box: Sequence[float], by: float = 30) -> tuple[float, float, float, float]:
    """The pixel box made larger by `by` pixels on every side."""
    left, top, right, bottom = box
    return (left - by, top - by, right + by, bottom + by)


def fit(image: Image.Image, width: int = 700) -> Image.Image:
    """The image scaled to a display width."""
    return image.convert("RGB").resize((width, round(width * image.height / image.width)), Image.LANCZOS)


def ring(image: Image.Image, circles: Sequence[Circle], color: str = BLUE) -> Image.Image:
    """A copy of the image with a ring around every found circle (to show what image code found).
    Blue, the color of code in the book's figures."""
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    for c in circles:
        r = c.diameter_px / 2 + 7
        draw.ellipse((c.cx_px - r, c.cy_px - r, c.cx_px + r, c.cy_px + r), outline=color, width=4)
    return out


def side_by_side(left: Image.Image, right, titles: tuple[str, str], height_in: float = 3.6):
    """Two pictures in one figure. `right` is a PIL image or a FrameModel (drawn with frame2d.plot)."""
    import matplotlib.pyplot as plt
    if isinstance(right, FrameModel):
        figure = plot(right)
        figure.canvas.draw()
        right = Image.fromarray(np.asarray(figure.canvas.buffer_rgba()))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, height_in))
    for ax, picture, title in zip(axes, (left, right), titles):
        ax.imshow(picture.convert("RGB"))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig


# ---- image code alone, written with care (the baseline of Section 5.4) ------------
def bars_by_size_rule(image: Image.Image, min_diameter_px: float) -> list[Circle]:
    """Image code alone: the filled circles of at least a given diameter, over the whole sheet."""
    return [c for c in find_circles(image) if c.filled and c.diameter_px >= min_diameter_px]


def tune_size_rule(sheet_names: Sequence[str]) -> float:
    """Choose the diameter threshold on development sheets: halfway between the largest filled
    circle that is not a bar of the section and the smallest one that is."""
    largest_other, smallest_bar = 0.0, 1e9
    for name in sheet_names:
        image, truth = load_sheet(name)
        left, top, right, bottom = truth["section_box_px"]
        for c in find_circles(image):
            if not c.filled:
                continue
            inside = left <= c.cx_px <= right and top <= c.cy_px <= bottom
            if inside:
                smallest_bar = min(smallest_bar, c.diameter_px)
            else:
                largest_other = max(largest_other, c.diameter_px)
    return (largest_other + smallest_bar) / 2


def outline_matches_labels(width_px: float, depth_px: float, b_mm: float, h_mm: float,
                           tolerance: float = 0.05) -> bool:
    """The check of Section 5.3 on the scale: the outline that code measured has the depth over width
    of the two labels, within 5 percent (on the twelve sheets with the true box it is within 0.3 percent)."""
    return abs(depth_px / width_px - h_mm / b_mm) <= tolerance * h_mm / b_mm


# ---- one sheet, start to finish (the chain of Section 5.3, as one function) --------
def read_crop(client, image: Image.Image, box, schema, question: str):
    """One small call: a crop of the picture and a question, answered in a form."""
    response = client.models.generate_content(
        model=MODEL, contents=[image_part(crop(image, box)), question],
        config={**JSON, "response_json_schema": schema.model_json_schema()})
    return schema.model_validate_json(response.text)


def mark_sheet(client, name: str) -> dict[str, tuple[int, int, int, int]]:
    """The markup call for one sheet of T6: label -> pixel box."""
    image, _ = load_sheet(name)
    response = client.models.generate_content(
        model=MODEL, contents=[image_part(cekit.data_path(f"sheets/{name}.png")), MARK_REQUEST],
        config={**JSON, "response_json_schema": Marks.model_json_schema()})
    marks = Marks.model_validate_json(response.text).marks
    return {m.label: to_pixels(m.box_2d, *image.size) for m in marks}


def sheet_chain(client, name: str) -> dict:
    """Mark, then measure, for one sheet. Returns what the model returned and what code computed.
    The stop rule of Algorithm A5: a missing label, a box that is not a box, nothing to measure in
    it, a reply that does not fit its form, an outline whose depth over width is not that of the two
    labels, or a count that disagrees with the callout stops the sheet, and the reason is kept."""
    image, _ = load_sheet(name)
    out = {"sheet": name, "section_box_px": None, "bars_counted": 0, "callout": None, "agree": False}
    try:
        boxes = mark_sheet(client, name)
        missing = [k for k in ("section_outline", "width_label", "depth_label", "bar_callout") if k not in boxes]
        if missing:
            return {**out, "stop": f"label missing: {', '.join(missing)}"}
        out["section_box_px"] = list(boxes["section_outline"])
        row = bottom_row(find_circles(image, box=boxes["section_outline"]))
        width_px, depth_px = outline_size_px(image, grow(boxes["section_outline"]))
        b = read_crop(client, image, boxes["width_label"], Dimension,
                      f"This crop of sheet {name} shows the width dimension. Read the number.").value_mm
        h = read_crop(client, image, boxes["depth_label"], Dimension,
                      f"This crop of sheet {name} shows the depth dimension. Read the number.").value_mm
        callout = read_crop(client, image, boxes["bar_callout"], BarCallout,
                            f"This crop of sheet {name} shows a bar callout. Read it.")
        response = client.models.generate_content(
            model=MODEL, contents=[image_part(cekit.data_path(f"sheets/{name}.png")), NOTES_REQUEST],
            config={**JSON, "response_json_schema": SheetNotes.model_json_schema()})
        notes = SheetNotes.model_validate_json(response.text)
    except (ValueError, ValidationError) as error:     # to_pixels, outline_size_px, or a form
        return {**out, "stop": f"{type(error).__name__}: {str(error)[:200]}"}
    out.update(bars_counted=len(row), callout=callout.model_dump(), agree=len(row) == callout.count, b_mm=b, h_mm=h)
    if not out["agree"]:
        out["stop"] = f"the two readings disagree: {len(row)} circles, callout {callout.count}"
    elif b <= 0 or not outline_matches_labels(width_px, depth_px, b, h):
        out["stop"] = f"the outline measured ({depth_px / width_px:.2f}) is not the shape of the labels"
    elif len(row) > 1:
        try:
            out["clear_spacing_mm"] = min(bar_spacing_mm(row, width_px / b))
            d = effective_depth(h, notes.cover_mm, notes.stirrup_size, callout.size)
            out["Mr_kNm"] = flexural_resistance(b, d, callout.count * BAR_AREA_MM2[callout.size],
                                                notes.fc_MPa, notes.fy_MPa).Mr_kNm
        except (ValueError, ZeroDivisionError) as error:    # a value read that the functions refuse
            out["stop"] = f"{type(error).__name__}: {str(error)[:200]}"
    return out


# ---- the experiments behind the measured tables -------------------------------------
def sketch_cases(part: str | None = None) -> list[dict]:
    """The code-drawn sketches of T5 with their true models: part 'development', 'test', or both."""
    index = json.loads(cekit.data_path("sketches/index.json").read_text(encoding="utf-8"))
    entries = index["development"] + index["test"] if part is None else index[part]
    cases = []
    for e in entries:
        truth = json.loads(cekit.data_path(f"sketches/{e['truth_file']}").read_text(encoding="utf-8"))
        cases.append({"id": e["id"], "path": cekit.data_path(f"sketches/{e['file']}"),
                      "structure": e["structure"], "truth": FrameModel.model_validate(truth["model"])})
    return cases


def class_sketch_cases(folder: str | Path) -> list[dict]:
    """The class's own hand sketches: photos in `folder` named with their assigned T4 id first,
    for example T4-03_mine.jpg. The truth is the model of that T4 structure."""
    t4 = json.loads(cekit.data_path("frame_descriptions_12.json").read_text(encoding="utf-8"))
    truths = {c["id"]: c["truth"]["model"] for c in t4["development"] + t4["test"]}
    cases = []
    for path in sorted(Path(folder).glob("T4-*")):
        case_id = path.name[:5]
        if case_id in truths and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            cases.append({"id": f"{case_id} ({path.name})", "path": path, "structure": "a class sketch",
                          "truth": FrameModel.model_validate(truths[case_id])})
    return cases


def read_sketch(client, picture) -> SketchModel:
    """Code C5.1 as a function: a sketch (path or PIL image) into the form."""
    response = client.models.generate_content(
        model=MODEL, contents=[image_part(picture), LEGEND, SKETCH_REQUEST],
        config={**JSON, "response_json_schema": SketchModel.model_json_schema()})
    return SketchModel.model_validate_json(response.text)


def run_sketches(client, cases: list[dict], clean: bool = False) -> dict:
    """Read every sketch once and compare with the true model. With clean=True the picture is the
    same structure drawn by the same script with straight lines (data/clean_sketches/): the same
    symbols, labels, dimensions, and section names, without the hand-drawn style."""
    rows = []
    for case in cases:
        picture = CLEAN_SKETCHES / case["path"].name if clean else case["path"]
        try:
            got = read_sketch(client, picture)
        except ValidationError as error:              # the reply did not fit the form: not equal
            rows.append({"id": case["id"], "equal": False, "unreadable": [], "missing": [], "extra": [],
                         "different": [f"the reply does not fit the form: {str(error)[:160]}"]})
            continue
        diff = compare_models(case["truth"], got)
        rows.append({"id": case["id"], "equal": diff.equal, "unreadable": got.unreadable,
                     "missing": diff.missing, "extra": diff.extra, "different": diff.different})
    return {"n": len(rows), "equal": sum(r["equal"] for r in rows), "rows": rows}


class DirectAnswer(BaseModel):
    count: int = Field(description="The number of bottom bars in the beam section.")
    clear_spacing_mm: float = Field(description="The clear spacing between neighboring bottom bars, in mm.")


DIRECT_QUESTION = ("How many bottom bars does the beam section on this sheet have, and what is their clear "
                   "spacing in mm?")


def run_direct_question(client, name: str, n: int = 10) -> dict:
    """Ask for the numbers directly, n times (Section 5.3, attempt 2). The answer comes in a form,
    so that code reads the two numbers without guessing which number in a sentence is which.
    Code only tallies."""
    answers = []
    for _ in range(n):
        response = client.models.generate_content(
            model=MODEL, contents=[image_part(cekit.data_path(f"sheets/{name}.png")), DIRECT_QUESTION],
            config={**JSON, "response_json_schema": DirectAnswer.model_json_schema()})
        try:
            answer = DirectAnswer.model_validate_json(response.text)
            answers.append({"text": response.text, "count": answer.count, "spacing_mm": answer.clear_spacing_mm})
        except ValidationError:
            answers.append({"text": response.text, "count": None, "spacing_mm": None})
    _, truth = load_sheet(name)
    return {"n": n, "sheet": name, "question": DIRECT_QUESTION, "answers": answers,
            "true_count": truth["bottom_bars"]["count"], "true_spacing_mm": truth["clear_spacing_mm"]}


def run_sheets(client, names: Sequence[str]) -> dict:
    """The chain on several sheets, scored against the truth files. A stopped sheet counts as
    not right in every part that it did not reach."""
    rows = []
    for name in names:
        image, truth = load_sheet(name)
        out = sheet_chain(client, name)
        box, true_box = out["section_box_px"], truth["section_box_px"]
        holds_all = box is not None and all(box[0] <= b["cx_px"] <= box[2] and box[1] <= b["cy_px"] <= box[3]
                                            for b in truth["bars"])
        callout = out["callout"] or {}
        rows.append({**out, "true_count": truth["bottom_bars"]["count"],
                     "iou": iou(box, true_box) if box is not None else 0.0,
                     "box_holds_every_bar": holds_all,
                     "count_right": out["bars_counted"] == truth["bottom_bars"]["count"],
                     "callout_right": callout.get("count") == truth["bottom_bars"]["count"]
                                      and callout.get("size") == truth["bottom_bars"]["size"],
                     "spacing_within_2mm": "clear_spacing_mm" in out
                                           and abs(out["clear_spacing_mm"] - truth["clear_spacing_mm"]) <= 2})
    return {"n": len(rows), "rows": rows, "mean_iou": float(np.mean([r["iou"] for r in rows])),
            **{key: sum(r[key] for r in rows) for key in
               ("count_right", "box_holds_every_bar", "callout_right", "spacing_within_2mm")}}


def run_bar_boxes(client, names: Sequence[str]) -> dict:
    """The comparison of slide 5.3-9: clear spacing from boxes the model draws around each bar,
    against clear spacing from find_circles inside the section box. Both against the truth.
    The scale is the truth file's, so that only the boxes are being tested."""
    class BarBox(BaseModel):
        box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalized to 0-1000.")

    class BarBoxes(BaseModel):
        bars: list[BarBox]
    rows = []
    for name in names:
        image, truth = load_sheet(name)
        response = client.models.generate_content(
            model=MODEL,
            contents=[image_part(cekit.data_path(f"sheets/{name}.png")),
                      "Mark every bottom bar of the beam section, one box per bar. "
                      "The box_2d should be [ymin, xmin, ymax, xmax] normalized to 0-1000."],
            config={**JSON, "response_json_schema": BarBoxes.model_json_schema()})
        try:
            boxes = sorted(to_pixels(m.box_2d, *image.size)
                           for m in BarBoxes.model_validate_json(response.text).bars)
        except (ValueError, ValidationError):          # not a box on the 0 to 1000 scale, or not the form
            boxes = []
        gaps = [(b[0] - a[2]) / truth["px_per_mm"] for a, b in zip(boxes, boxes[1:])]
        rows.append({"sheet": name, "bars_from_boxes": len(boxes), "spacing_from_boxes_mm": min(gaps) if gaps else None,
                     "true_spacing_mm": truth["clear_spacing_mm"]})
    return {"n": len(rows), "rows": rows}


class CrackAnswer(BaseModel):
    length_mm: float = Field(description="The length of the crack, in mm.")


CRACK_QUESTION = "The card in this picture is 100 mm wide. How long is the crack, in mm?"


def run_crack_question(client, path: Path, n: int = 10) -> dict:
    """Ask for the crack length directly, n times (Section 5.3), in a form. Code only tallies."""
    answers = []
    for _ in range(n):
        response = client.models.generate_content(
            model=MODEL, contents=[image_part(path), CRACK_QUESTION],
            config={**JSON, "response_json_schema": CrackAnswer.model_json_schema()})
        try:
            answers.append(CrackAnswer.model_validate_json(response.text).length_mm)
        except ValidationError:
            answers.append(None)
    return {"n": n, "question": CRACK_QUESTION, "answers_mm": answers}


def run_crack_decision(client, folder: Path) -> dict | None:
    """Crack or no crack on labeled crops in `folder` (crack/*.jpg and sound/*.jpg). None if the crops are not there."""
    class Decision(BaseModel):
        surface: Literal["crack", "no_crack"]
    files = [(p, "crack") for p in sorted((folder / "crack").glob("*.jpg"))] + \
            [(p, "no_crack") for p in sorted((folder / "sound").glob("*.jpg"))]
    if not files:
        return None
    table = {"crack": {"crack": 0, "no_crack": 0}, "no_crack": {"crack": 0, "no_crack": 0}}
    for path, label in files:
        response = client.models.generate_content(
            model=MODEL,
            contents=[types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg"),
                      "Does this concrete surface show a crack?"],
            config={**JSON, "response_json_schema": Decision.model_json_schema()})
        table[label][Decision.model_validate_json(response.text).surface] += 1
    return {"n": len(files), "table_true_then_returned": table}


def table_rows_wrong(rows: list[dict]) -> list[str]:
    """Check rows read from the picture of the section table against the table itself. Returns the problems."""
    problems = []
    for row in rows:
        try:
            s = get_section(row["section"])
        except Exception:
            problems.append(f"{row['section']}: no such section in the course table")
            continue
        for key, true in (("mass_kg_m", s.mass_kg_m), ("depth_mm", s.d_mm), ("Ix_1e6_mm4", s.Ix_mm4 / 1e6)):
            if abs(row[key] - true) > 0.006 * true + 0.06:
                problems.append(f"{row['section']}: {key} read as {row[key]:g}, the table has {true:.1f}")
    return problems


TEST_SHEETS = [n for n in list_sheets() if load_sheet(n)[1]["part"] == "test"]
DEV_SHEETS = [n for n in list_sheets() if load_sheet(n)[1]["part"] == "development"]
