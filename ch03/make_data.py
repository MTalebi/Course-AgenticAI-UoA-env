"""Make the pictures of Chapter 3 that are not in the toolkit. Run by hand:  python make_data.py

1. data/crack_demo.png and .json: a DRAWN picture of a concrete surface with one
   crack and a scale card, for demonstration D5.4. It is made by code so that the
   true length is known exactly. It is not a photograph; the ten site photos of
   the plan are to be supplied by the instructor.
2. data/section_table_photo.png and .json: six rows of the course section table
   printed as a picture and warped as if photographed at an angle (Section 3.2).
3. data/clean_sketches/: the eight sketches of test set T5 drawn by the same script
   (tools/make_frame_testsets.py, draw_sketch) with straight lines in place of the
   hand-drawn style. Same symbols, labels, dimensions, and section names, so that
   the "clean computer drawing" row of Section 5.2 is given the same information.

All are drawn from fixed inputs, so the files are the same on every run.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from cekit.sections import get_section
from cekit.vision import to_box_2d

DATA = Path(__file__).parent / "data"
FONT = font_manager.findfont("DejaVu Sans")
FONT_BOLD = font_manager.findfont("DejaVu Sans:bold")

CARD_WIDTH_MM = 100.0
PX_PER_MM = 1.6
TABLE_ROWS = ["W200x36", "W250x33", "W310x39", "W360x45", "W410x46", "W410x60"]


def crack_picture(seed: int = 5104) -> tuple[Image.Image, dict]:
    """A gray textured surface, one wandering dark crack, and a scale card 100 mm wide."""
    rng = np.random.default_rng(seed)
    width, height = 1200, 800
    coarse = rng.normal(0, 1, (height // 8, width // 8))
    texture = np.asarray(Image.fromarray(coarse).resize((width, height), Image.BICUBIC)) * 5
    surface = 176 + texture + rng.normal(0, 3.5, (height, width))
    picture = Image.fromarray(np.clip(surface, 0, 255).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(picture)

    # The crack: a polyline that wanders from left to right. Its length is the truth.
    points = [(170.0, 300.0)]
    while points[-1][0] < 760:
        x, y = points[-1]
        points.append((x + rng.uniform(22, 40), float(np.clip(y + rng.normal(4, 16), 170, 470))))
    draw.line(points, fill=(52, 50, 48), width=4, joint="curve")
    length_px = sum(math.dist(a, b) for a, b in zip(points, points[1:]))

    # The scale card: a light card with a dark edge and tick marks, 100 mm by 60 mm.
    left, top = 820, 560
    card_w, card_h = CARD_WIDTH_MM * PX_PER_MM, 60 * PX_PER_MM
    draw.rectangle((left, top, left + card_w, top + card_h), fill=(240, 238, 232), outline=(30, 30, 30), width=3)
    font = ImageFont.truetype(FONT, 17)
    draw.text((left + 14, top + 14), "SCALE CARD", fill=(150, 150, 150), font=font)
    draw.text((left + 14, top + 44), "100 mm wide", fill=(150, 150, 150), font=font)
    picture = picture.filter(ImageFilter.GaussianBlur(0.6))

    xs, ys = [p[0] for p in points], [p[1] for p in points]
    crack_box = (int(min(xs)) - 14, int(min(ys)) - 14, int(max(xs)) + 14, int(max(ys)) + 14)
    card_box = (left - 12, top - 12, int(left + card_w) + 12, int(top + card_h) + 12)
    truth = {
        "file": "crack_demo.png",
        "source": "drawn by code (book/ch03/make_data.py); not a photograph",
        "image_width_px": width, "image_height_px": height,
        "card_width_mm": CARD_WIDTH_MM, "px_per_mm": PX_PER_MM,
        "crack_length_px": round(length_px, 1), "crack_length_mm": round(length_px / PX_PER_MM, 1),
        "marks": {
            "crack": {"box_px": list(crack_box), "box_2d": to_box_2d(crack_box, width, height)},
            "scale_card": {"box_px": list(card_box), "box_2d": to_box_2d(card_box, width, height)},
        },
        "conventions": "Pixel boxes are [left, top, right, bottom]; box_2d is [ymin, xmin, ymax, xmax] on 0 to 1000.",
    }
    return picture, truth


def table_picture() -> tuple[Image.Image, dict]:
    """Six rows of the course section table as a printed page, warped as a photo taken at an angle."""
    columns = [("Section", 40), ("Mass kg/m", 250), ("Depth mm", 430), ("Ix 10^6 mm^4", 600)]
    page = Image.new("RGB", (860, 420), (250, 249, 245))
    draw = ImageDraw.Draw(page)
    bold, plain = ImageFont.truetype(FONT_BOLD, 24), ImageFont.truetype(FONT, 24)
    for text, x in columns:
        draw.text((x, 30), text, fill=(20, 20, 20), font=bold)
    draw.line((30, 70, 830, 70), fill=(20, 20, 20), width=2)
    rows = []
    for i, name in enumerate(TABLE_ROWS):
        s = get_section(name)
        row = {"section": s.name, "mass_kg_m": round(s.mass_kg_m, 1), "depth_mm": round(s.d_mm),
               "Ix_1e6_mm4": round(s.Ix_mm4 / 1e6, 1)}
        rows.append(row)
        y = 90 + i * 50
        for value, (_, x) in zip((row["section"], f"{row['mass_kg_m']:.1f}", f"{row['depth_mm']}",
                                  f"{row['Ix_1e6_mm4']:.1f}"), columns):
            draw.text((x, y), value, fill=(20, 20, 20), font=plain)
    # Perspective: the right side of the page is farther from the camera. PIL wants the
    # eight coefficients that map output pixels back to page pixels.
    w, h = page.size
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(40, 30), (w - 30, 95), (w - 50, h - 10), (25, h + 60)]
    a = []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    coefficients = np.linalg.solve(np.array(a, dtype=float), np.array(src, dtype=float).reshape(8))
    photo = page.transform((w + 20, h + 90), Image.PERSPECTIVE, tuple(coefficients), Image.BICUBIC,
                           fillcolor=(96, 92, 88))
    truth = {"file": "section_table_photo.png",
             "source": "drawn and warped by code (book/ch03/make_data.py); not a photograph",
             "rows": rows}
    return photo, truth


def clean_sketches() -> list[str]:
    """The sketches of T5 drawn by their own script, with the hand-drawn style switched off."""
    script = Path(__file__).resolve().parents[2] / "tools" / "make_frame_testsets.py"
    spec = importlib.util.spec_from_file_location("make_frame_testsets", script)
    testsets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(testsets)
    # Straight lines in place of the hand-drawn style, and the font the hand-drawn sketches fall back to.
    testsets.plt.xkcd = lambda *args, **kwargs: testsets.plt.rc_context({"font.family": "DejaVu Sans"})
    out = DATA / "clean_sketches"
    out.mkdir(exist_ok=True)
    for entry in testsets.sketch_list():
        testsets.draw_sketch(entry["model"], out / entry["file"], entry["title"], entry["dims"],
                             entry.get("note", ""))
    return sorted(p.name for p in out.glob("*.png"))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, (picture, truth) in {"crack_demo": crack_picture(), "section_table_photo": table_picture()}.items():
        picture.save(DATA / f"{name}.png")
        (DATA / f"{name}.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote", name, picture.size)
    print("wrote clean_sketches/", clean_sketches())
