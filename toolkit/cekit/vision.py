"""Boxes, overlays, and classic image measurements for Session 5 (example E7).

The division of work in the course: a vision-language model says WHAT is in a
picture and roughly WHERE (a labeled box). The functions here do the rest with
ordinary image code and no model: convert the box to pixels, draw it, score it,
and count and measure inside it.

Box conventions (two, and they differ on purpose)
-------------------------------------------------
- `box_2d` is what the model service returns: `[ymin, xmin, ymax, xmax]`, y
  first, on a scale of 0 to 1000 whatever the image size.
- A pixel box is `(left, top, right, bottom)` in pixels, x first, the order
  Pillow uses. `to_pixels` converts the first into the second. Every other
  function here takes pixel boxes.

Pixel coordinates have their origin at the top left corner, x to the right and
y downward. A circle center of (10.0, 20.0) is the middle of the pixel in
column 10, row 20.

Scope: clean drawings (dark ink on light paper) for `find_circles`; photos with
a dark feature on a lighter surface for `dark_length_px`. Teaching functions.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = [
    "Circle", "to_pixels", "to_box_2d", "draw_boxes", "iou", "find_circles", "dark_length_px",
    "bottom_row", "bar_spacing_mm", "outline_size_px", "list_sheets", "load_sheet",
    "DARK_THRESHOLD", "MIN_FILL", "MAX_FILL", "ASPECT_TOLERANCE", "MAX_RADIUS_SPREAD", "SHEETS_DIR",
]

SHEETS_DIR = Path(__file__).parent / "data" / "sheets"

# find_circles: the thresholds of the roundness test, in one place.
DARK_THRESHOLD = 128        # a pixel is "ink" when its gray value (0 black, 255 white) is below this
ASPECT_TOLERANCE = 0.10     # bounding box: the sides differ by at most this fraction of the shorter one (plus 1 px)
MIN_FILL, MAX_FILL = 0.85, 1.18   # filled area / area of the ellipse inscribed in the bounding box (a square gives 1.27)
MAX_RADIUS_SPREAD = 0.08    # boundary pixels lie within this fraction of the radius from the circle (plus 0.75 px)
# The values were set on drawn discs, rings, squares, octagons, and ellipses of 4 to 48 pixels at random
# sub-pixel positions: every disc and ring of 5 pixels or more passes, every square of any size fails.

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Circle:
    """One round shape found by find_circles; all values in pixels of the full image."""

    cx_px: float        # center, x from the left edge
    cy_px: float        # center, y from the top edge
    diameter_px: float  # diameter of the circle with the same area as the filled shape
    filled: bool        # True for a solid disc (a bar), False for an outline (a bubble)

    def as_dict(self) -> dict:
        """Plain data, for a tool result or a JSON file."""
        return asdict(self)


def to_pixels(box_2d: Sequence[float], width: int, height: int) -> Box:
    """Convert a model's box to pixels.

    box_2d: [ymin, xmin, ymax, xmax] on a scale of 0 to 1000 (y FIRST).
    width, height: size of the image in pixels.
    Returns (left, top, right, bottom) in pixels (x first), as Pillow expects.

    The conversion is the one of the service's documentation (pattern P9):
    int(value / 1000 * size). Getting the order wrong is the most common
    mistake; a box that looks transposed on the overlay has it wrong.
    """
    if len(box_2d) != 4:
        raise ValueError(f"box_2d needs four numbers [ymin, xmin, ymax, xmax]; got {list(box_2d)!r}.")
    ymin, xmin, ymax, xmax = box_2d
    if not all(0 <= v <= 1000 for v in (ymin, xmin, ymax, xmax)):
        raise ValueError(f"box_2d values are on a scale of 0 to 1000; got {list(box_2d)!r}. Are these pixels already?")
    if ymin > ymax or xmin > xmax:
        raise ValueError(f"box_2d is [ymin, xmin, ymax, xmax] with min <= max; got {list(box_2d)!r}.")
    return (int(xmin / 1000 * width), int(ymin / 1000 * height),
            int(xmax / 1000 * width), int(ymax / 1000 * height))


def to_box_2d(box: Sequence[float], width: int, height: int) -> list[int]:
    """The reverse of to_pixels: a pixel box (left, top, right, bottom) as [ymin, xmin, ymax, xmax] on 0 to 1000.

    Rounded outward, so that to_pixels of the result still contains the pixel box
    (to within one unit of the 0 to 1000 scale). Used to write truth files.
    """
    left, top, right, bottom = box
    return [max(0, math.floor(top / height * 1000)), max(0, math.floor(left / width * 1000)),
            min(1000, math.ceil(bottom / height * 1000)), min(1000, math.ceil(right / width * 1000))]


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over union of two boxes: shared area / total covered area, from 0 to 1.

    Both boxes in the same convention with x first: (left, top, right, bottom).
    Two boxes without area give 0.
    """
    al, at, ar, ab = box_a
    bl, bt, br, bb = box_b
    shared = max(0.0, min(ar, br) - max(al, bl)) * max(0.0, min(ab, bb) - max(at, bt))
    union = max(0.0, ar - al) * max(0.0, ab - at) + max(0.0, br - bl) * max(0.0, bb - bt) - shared
    return shared / union if union > 0 else 0.0


_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf")


def draw_boxes(image: Image.Image, boxes: Sequence[Sequence[float]], labels: Sequence[str] | None = None) -> Image.Image:
    """Draw pixel boxes with their labels on a copy of the image (the overlay a person checks).

    boxes: pixel boxes (left, top, right, bottom); convert a model's box_2d
    with to_pixels first. labels: one text per box, or None.
    Returns a new RGB image; the input is not changed.
    """
    if labels is not None and len(labels) != len(boxes):
        raise ValueError(f"{len(boxes)} boxes but {len(labels)} labels; give one label per box or None.")
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    line = max(2, round(min(out.size) / 300))
    try:
        font = ImageFont.load_default(size=max(12, round(min(out.size) / 50)))
    except TypeError:  # older Pillow: the default font has one size
        font = ImageFont.load_default()
    for i, box in enumerate(boxes):
        left, top, right, bottom = (float(v) for v in box)
        color = _COLORS[i % len(_COLORS)]
        draw.rectangle((left, top, right, bottom), outline=color, width=line)
        if labels is not None and labels[i]:
            text = str(labels[i])
            tl, tt, tr, tb = draw.textbbox((0, 0), text, font=font)
            w, h = tr - tl + 6, tb - tt + 6
            y = top - h if top - h >= 0 else top
            draw.rectangle((left, y, left + w, y + h), fill=color)
            draw.text((left + 3 - tl, y + 3 - tt), text, fill="white", font=font)
    return out


def _gray(image: Any) -> np.ndarray:
    """Gray values 0 (black) to 255 (white) as a 2D array; transparent pixels count as white paper."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            rgba = image.convert("RGBA")
            paper = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(paper, rgba)
        return np.asarray(image.convert("L"), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=2)
    if array.ndim != 2:
        raise ValueError(f"Expected an image; got an array of shape {array.shape}.")
    if array.dtype != np.uint8 and array.size and array.max() <= 1.0:
        array = array * 255
    return np.clip(array, 0, 255).astype(np.uint8)


def _crop(gray: np.ndarray, box: Sequence[float] | None) -> tuple[np.ndarray, int, int]:
    """The part of the image inside a pixel box, and the offset of its top left corner."""
    height, width = gray.shape
    if box is None:
        return gray, 0, 0
    if len(box) != 4:
        raise ValueError(f"box needs four pixel values (left, top, right, bottom); got {list(box)!r}.")
    left, top = max(0, int(math.floor(box[0]))), max(0, int(math.floor(box[1])))
    right, bottom = min(width, int(math.ceil(box[2]))), min(height, int(math.ceil(box[3])))
    if right <= left or bottom <= top:
        raise ValueError(
            f"box {tuple(box)!r} has no area inside the image of {width} x {height} pixels. "
            "Pixel boxes are (left, top, right, bottom); convert a model's box_2d with to_pixels first."
        )
    return gray[top:bottom, left:right], left, top


def find_circles(
    image: Any, box: Sequence[float] | None = None, min_diameter_px: float = 4, *, threshold: int = DARK_THRESHOLD
) -> list[Circle]:
    """Find round dark shapes with classic image code (no model). Returns centers and diameters in pixels.

    image: a PIL image, a file path, or a NumPy array (gray or RGB).
    box: a pixel box (left, top, right, bottom); with it, only that region is
        searched. The returned coordinates are always those of the full image.
    min_diameter_px: smaller shapes are ignored (dots of text, specks).
    threshold: gray value below which a pixel is ink (0 black, 255 white).

    The three steps:
    1. Threshold: every pixel darker than `threshold` is ink.
    2. Connected components: ink pixels that touch (edge to edge) form one shape.
       The holes of each shape are filled, so the outline of a circle and a
       solid disc are treated alike.
    3. Roundness test on each filled shape: its bounding box is nearly square
       (ASPECT_TOLERANCE), its area is that of the ellipse inscribed in that
       box (MIN_FILL to MAX_FILL), and its boundary keeps one distance from
       its centroid (MAX_RADIUS_SPREAD). Below about 5 pixels a disc and a
       square are the same few pixels, and the test is not reliable.

    What it does not know: what a circle means. On a drawing sheet a grid
    bubble, a section mark, and the dot of a dimension line pass the same test
    as a reinforcing bar (`Circle.filled` tells a disc from an outline, and no
    more than that). A disc that touches a line is one shape with the line and
    is not found. A shape cut by the edge of the box is not found.

    Sorted from left to right, then top to bottom.
    """
    from scipy import ndimage
    from skimage import measure

    gray = _gray(image)
    region, left, top = _crop(gray, box)
    ink = region < threshold
    labels = measure.label(ink, connectivity=1)
    found: list[Circle] = []
    for index, where in enumerate(ndimage.find_objects(labels), start=1):
        if where is None:
            continue
        rows, cols = where
        height, width = rows.stop - rows.start, cols.stop - cols.start
        if min(height, width) < min_diameter_px - 1 or abs(height - width) > 1 + ASPECT_TOLERANCE * min(height, width):
            continue
        # A shape cut by the border of the searched region is not a whole circle.
        if rows.start == 0 or cols.start == 0 or rows.stop == region.shape[0] or cols.stop == region.shape[1]:
            continue
        shape = labels[where] == index
        solid = ndimage.binary_fill_holes(shape)
        area = float(solid.sum())
        diameter = math.sqrt(4 * area / math.pi)
        if diameter < min_diameter_px:
            continue
        fill = area / (math.pi / 4 * height * width)
        if not MIN_FILL <= fill <= MAX_FILL:
            continue
        ys, xs = np.nonzero(solid)
        cy, cx = ys.mean(), xs.mean()
        edge = solid & ~ndimage.binary_erosion(solid)
        ey, ex = np.nonzero(edge)
        distance = np.hypot(ey - cy, ex - cx) + 0.5  # boundary pixel centers sit half a pixel inside
        if np.abs(distance - diameter / 2).max() > MAX_RADIUS_SPREAD * diameter / 2 + 0.75:
            continue
        found.append(Circle(
            cx_px=float(cx + cols.start + left), cy_px=float(cy + rows.start + top),
            diameter_px=diameter, filled=bool(shape.sum() >= 0.9 * area),
        ))
    return sorted(found, key=lambda c: (c.cx_px, c.cy_px))


def dark_length_px(image: Any, box: Sequence[float], *, threshold: int | None = None) -> float:
    """Length in pixels of the dark feature inside a pixel box (a crack on a lighter surface).

    Steps: crop to the box; threshold (pixels darker than `threshold` are the
    feature; with threshold=None the value is chosen from the crop by Otsu's
    method, which suits photos); thin the dark region to a line one pixel wide
    (skimage.morphology.skeletonize); add up the line: 1 for each step along a
    row or column and sqrt(2) for each diagonal step.

    Returns 0.0 when nothing in the box is dark. Branches count: the result is
    the total length of the thinned line, so a box around one crack and little
    else gives the best number. Millimeters need a scale: divide by pixels per
    millimeter from something of known size in the same picture.
    """
    from skimage.filters import threshold_otsu
    from skimage.morphology import skeletonize

    region, _, _ = _crop(_gray(image), box)
    if threshold is None:
        if int(region.max()) - int(region.min()) < 16:   # an even surface: nothing to separate
            return 0.0
        threshold = threshold_otsu(region)
        dark = region <= threshold
    else:
        dark = region < threshold
    if not dark.any():
        return 0.0
    line = skeletonize(dark)
    straight = (line[:, 1:] & line[:, :-1]).sum() + (line[1:, :] & line[:-1, :]).sum()
    # A diagonal step counts only where no straight path joins the same two pixels.
    down_right = line[1:, 1:] & line[:-1, :-1] & ~line[1:, :-1] & ~line[:-1, 1:]
    down_left = line[1:, :-1] & line[:-1, 1:] & ~line[1:, 1:] & ~line[:-1, :-1]
    return float(straight + math.sqrt(2) * (down_right.sum() + down_left.sum()))


def bottom_row(circles: Sequence[Circle], filled_only: bool = True) -> list[Circle]:
    """The lowest row of circles, from left to right: the bottom bars of a section.

    A circle belongs to the row when its center is within half its diameter of
    the lowest center. With filled_only (the default) outlines are left out.
    """
    pool = [c for c in circles if c.filled or not filled_only]
    if not pool:
        return []
    lowest = max(pool, key=lambda c: c.cy_px)
    row = [c for c in pool if abs(c.cy_px - lowest.cy_px) <= max(c.diameter_px, lowest.diameter_px) / 2]
    return sorted(row, key=lambda c: c.cx_px)


def bar_spacing_mm(circles: Sequence[Circle], px_per_mm: float) -> list[float]:
    """Clear spacing in mm between neighboring circles of one row, from left to right.

    circles: the bars of one layer (for example bottom_row(find_circles(...))).
    px_per_mm: the scale of the picture, pixels per millimeter, from a known
        dimension (the labeled width of the section over its width in pixels).
    Clear spacing = distance between two centers minus half of each diameter.
    Returns n - 1 values for n circles (an empty list for fewer than two).
    """
    if not px_per_mm > 0:
        raise ValueError(f"px_per_mm must be positive; got {px_per_mm!r}.")
    row = sorted(circles, key=lambda c: c.cx_px)
    return [
        (math.hypot(b.cx_px - a.cx_px, b.cy_px - a.cy_px) - (a.diameter_px + b.diameter_px) / 2) / px_per_mm
        for a, b in zip(row, row[1:])
    ]


def outline_size_px(
    image: Any, box: Sequence[float] | None = None, *, threshold: int = DARK_THRESHOLD
) -> tuple[float, float]:
    """Width and height in pixels of the largest outlined rectangle in the region (the section outline).

    Takes the connected dark shape with the largest filled area, fills it, and
    reads the two side lengths from its second moments of area, so a sheet
    that was scanned a little crooked gives the true sides and not those of
    the upright bounding box. Sides are measured to the outer edge of the line.
    Returns (width_px, height_px): the side closer to horizontal first.

    With the labeled width b in mm, px_per_mm = width_px / b.
    Scope: the outline must lie fully inside the box and must be a rectangle;
    a line that touches it (a leader, a dimension line) distorts the result.
    """
    from scipy import ndimage
    from skimage import measure

    region, _, _ = _crop(_gray(image), box)
    labels = measure.label(region < threshold, connectivity=2)
    best, best_area = None, 0.0
    for index, where in enumerate(ndimage.find_objects(labels), start=1):
        if where is None:
            continue
        rows, cols = where
        if (rows.stop - rows.start) * (cols.stop - cols.start) <= best_area:
            continue
        solid = ndimage.binary_fill_holes(labels[where] == index)
        if solid.sum() > best_area:
            best, best_area = solid, float(solid.sum())
    if best is None:
        raise ValueError("Nothing dark was found in the region, so there is no outline to measure.")
    props = measure.regionprops(best.astype(np.uint8))[0]
    # A filled rectangle with sides a >= b has the second moments of an ellipse with axes 2a/sqrt(3), 2b/sqrt(3).
    long_side = props.axis_major_length * math.sqrt(3) / 2
    short_side = props.axis_minor_length * math.sqrt(3) / 2
    # orientation: angle between the row axis (vertical) and the major axis.
    long_is_vertical = abs(math.cos(props.orientation)) >= abs(math.sin(props.orientation))
    return (short_side, long_side) if long_is_vertical else (long_side, short_side)


def list_sheets() -> list[str]:
    """Names of the drawing sheets of test set T6 that ship with cekit, for example 'sheet_01'."""
    return sorted(p.stem for p in SHEETS_DIR.glob("sheet_*.png"))


def load_sheet(name: str | int) -> tuple[Image.Image, dict]:
    """One drawing sheet of T6 and its truth: (PIL image, dictionary).

    name: 'sheet_01' or the number 1 (1 to 12). The truth holds b, h, cover,
    the bars with their centers and diameters in pixels, the section box in
    pixels and as box_2d, the scale, the clear spacing, d, and Mr. Code drew
    the sheet, so the truth is exact. Do not show the truth to the model.
    """
    stem = f"sheet_{name:02d}" if isinstance(name, int) else str(name).removesuffix(".png")
    path = SHEETS_DIR / f"{stem}.png"
    if not path.exists():
        raise FileNotFoundError(f"No sheet {stem!r} in {SHEETS_DIR}. Found: {list_sheets()}.")
    with Image.open(path) as picture:
        picture.load()
    with open(path.with_suffix(".json"), encoding="utf-8") as handle:
        truth = json.load(handle)
    return picture, truth
