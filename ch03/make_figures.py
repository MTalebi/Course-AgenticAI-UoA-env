"""Draw the figures of Chapter 3 into figures/. Run by hand after a change:  python make_figures.py

F5.1 and F5.3 hold a picture of the toolkit (a sketch, a drawing sheet), so they are
saved as PNG. F5.4 and F5.5 are line drawings and are saved as SVG. F5.2 is drawn by
the notebook itself from the model that came back.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

import cekit
from cekit.flow import BLUE, BLUE_FILL, GRAY, GRAY_FILL, INK, ORANGE, ORANGE_FILL, Flow
from cekit.vision import load_sheet, to_pixels

OUT = Path(__file__).parent / "figures"


def f5_1_tokens() -> None:
    """A picture cut into a grid; three patches become three tokens, in one row with the text tokens.
    The token row is drawn under the picture, so that the three arrows keep their order and do not cross."""
    from matplotlib.patches import ConnectionPatch
    sketch = Image.open(cekit.data_path("sketches/sketch_01_beam.png")).convert("RGB").crop((100, 200, 900, 500))
    fig = plt.figure(figsize=(10.2, 4.5))
    ax = fig.add_axes([0.03, 0.42, 0.50, 0.50])
    ax.imshow(sketch)
    cols, rows = 8, 3
    w, h = sketch.width / cols, sketch.height / rows
    for i in range(cols + 1):
        ax.axvline(i * w, color=GRAY, lw=0.7)
    for j in range(rows + 1):
        ax.axhline(j * h, color=GRAY, lw=0.7)
    picked = [(1, 1), (4, 1), (7, 1)]                  # in reading order: left to right, top to bottom
    for c, r in picked:
        ax.add_patch(Rectangle((c * w, r * h), w, h, fill=False, ec=ORANGE, lw=2.5))
    ax.set_xlim(0, sketch.width); ax.set_ylim(sketch.height, 0); ax.axis("off")
    ax.set_title("the picture, cut into patches", fontsize=10, color=INK)
    fig.text(0.57, 0.70, "each patch becomes one token\n(the grid is drawn coarse here)", fontsize=9.5,
             color=ORANGE, va="center")

    bx = fig.add_axes([0.0, 0.0, 1.0, 0.36]); bx.set_xlim(0, 100); bx.set_ylim(0, 36); bx.axis("off")
    y, size, x_img = 16.0, 7.0, [6.0, 17.0, 28.0]
    for k, x in enumerate(x_img):
        bx.add_patch(FancyBboxPatch((x, y), size, 10, boxstyle="round,pad=0.3", fc=ORANGE_FILL, ec=ORANGE, lw=1.5))
        bx.text(x + size / 2, y + 5, f"img\n{k + 1}", ha="center", va="center", fontsize=8.5, color=INK)
    bx.text(39.0, y + 5, "...", ha="center", va="center", fontsize=14, color=GRAY)
    words = ["Describe", "what", "you", "see", "."]
    x0 = 44.0
    for k, word in enumerate(words):
        bx.add_patch(FancyBboxPatch((x0 + k * 10.5, y), 8.5, 10, boxstyle="round,pad=0.3", fc=GRAY_FILL, ec=GRAY,
                                    lw=1.2))
        bx.text(x0 + k * 10.5 + 4.25, y + 5, word, ha="center", va="center", fontsize=8, color=INK)
    bx.text(20.5, y - 2.0, "image tokens", ha="center", va="top", fontsize=9.5, color=ORANGE, weight="bold")
    bx.text(x0 + 25.0, y - 2.0, "text tokens of the question", ha="center", va="top", fontsize=9.5, color=GRAY,
            weight="bold")
    bx.annotate("", xy=(96, 7.0), xytext=(6, 7.0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    bx.text(51, 1.2, "one sequence of tokens goes into the model, in one call", ha="center", fontsize=9.5,
            color=INK)
    for (c, r), x in zip(picked, x_img):
        fig.add_artist(ConnectionPatch(xyA=((c + 0.5) * w, (r + 1) * h), coordsA=ax.transData,
                                       xyB=(x + size / 2, y + 10.6), coordsB=bx.transData,
                                       arrowstyle="->", color=ORANGE, lw=1.3))
    fig.savefig(OUT / "F5_1.png", dpi=150, facecolor="white")
    plt.close(fig)


def f5_3_pixels() -> None:
    """One returned box on sheet 1, its four numbers, and the arithmetic for one corner."""
    sheet, truth = load_sheet(1)
    box_2d = truth["section_box_2d"]
    left, top, right, bottom = to_pixels(box_2d, *sheet.size)
    fig = plt.figure(figsize=(10.2, 4.3))
    ax = fig.add_axes([0.01, 0.02, 0.57, 0.90])
    ax.imshow(sheet.convert("RGB"))
    ax.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, ec=ORANGE, lw=2.2))
    ax.plot([left], [top], "o", color=ORANGE, ms=7)
    ax.annotate(f"(left, top) = ({left}, {top}) px", xy=(left, top), xytext=(left - 250, top - 120), fontsize=9,
                color=INK, bbox=dict(fc="white", ec=GRAY, lw=0.6), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.plot([right], [bottom], "o", color=ORANGE, ms=7)
    ax.annotate(f"(right, bottom) = ({right}, {bottom}) px", xy=(right, bottom), xytext=(right + 60, bottom + 170),
                fontsize=9, color=INK, bbox=dict(fc="white", ec=GRAY, lw=0.6), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.axis("off")
    ax.set_title(f"the image: {sheet.width} pixels wide, {sheet.height} pixels high", fontsize=9.5, color=INK)
    tx = fig.add_axes([0.60, 0.0, 0.40, 1.0]); tx.axis("off"); tx.set_xlim(0, 10); tx.set_ylim(0, 10)
    ymin, xmin, ymax, xmax = box_2d
    tx.text(0.2, 9.0, "What the model returns", fontsize=10.5, weight="bold", color=ORANGE)
    tx.text(0.2, 8.2, f"box_2d = [{ymin}, {xmin}, {ymax}, {xmax}]", fontsize=10.5, family="monospace", color=INK)
    tx.text(0.2, 7.5, "          ymin xmin ymax xmax", fontsize=10.5, family="monospace", color=GRAY)
    tx.text(0.2, 6.8, "y first; a scale of 0 to 1000,\nwhatever the size of the image", fontsize=9.5, color=INK, va="top")
    tx.text(0.2, 4.9, "What code computes", fontsize=10.5, weight="bold", color=BLUE)
    lines = [f"left   = int({xmin} / 1000 x {sheet.width}) = {left}",
             f"top    = int({ymin} / 1000 x {sheet.height}) = {top}",
             f"right  = int({xmax} / 1000 x {sheet.width}) = {right}",
             f"bottom = int({ymax} / 1000 x {sheet.height}) = {bottom}"]
    for i, line in enumerate(lines):
        tx.text(0.2, 4.1 - i * 0.7, line, fontsize=9.8, family="monospace", color=INK)
    tx.text(0.2, 1.0, "(left, top, right, bottom): x first,\nthe order image code expects", fontsize=9.5, color=INK, va="top")
    fig.savefig(OUT / "F5_3.png", dpi=150, facecolor="white")
    plt.close(fig)


def f5_4_iou() -> None:
    """Two overlapping boxes, the shared area and the total covered area, and the ratio."""
    a, b = (40, 30, 240, 190), (120, 80, 330, 250)        # left, top, right, bottom
    shared = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    inter, union = area(shared), area(a) + area(b) - area(shared)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1))
    for ax, title in zip(axes, ("two boxes", f"shared area = {inter:,}", f"total covered area = {union:,}")):
        ax.set_xlim(0, 370); ax.set_ylim(280, 0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title, fontsize=10, color=INK)
    for k, ax in enumerate(axes):
        if k == 2:
            for r in (a, b):
                ax.add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc=GRAY_FILL, ec="none", hatch="..."))
        if k == 1:
            ax.add_patch(Rectangle((shared[0], shared[1]), shared[2] - shared[0], shared[3] - shared[1],
                                   fc=BLUE_FILL, ec="none", hatch="///"))
        ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1], fill=False, ec=BLUE, lw=2))
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=ORANGE, lw=2, ls="--"))
    axes[0].text(a[0] + 6, a[1] + 20, "truth (drawn by code)", fontsize=8.5, color=BLUE)
    axes[0].text(b[2] - 6, b[3] - 10, "returned by the model", fontsize=8.5, color=ORANGE, ha="right")
    fig.text(0.5, 0.03, f"intersection over union = {inter:,} / {union:,} = {inter / union:.2f}",
             ha="center", fontsize=11, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.12, wspace=0.05)
    fig.savefig(OUT / "F5_4.svg", facecolor="white")
    plt.close(fig)


def f5_5_chain(full: bool = True) -> Flow:
    f = Flow(dx=178, dy=118, title="F5.5 Mark, then measure")
    f.data("sheet", "drawing sheet", 0, 0, sub="PIL.Image", w=125)
    f.llm("mark", "mark the places", 1, 0, sub="where and what", w=140)
    f.data("boxes", "labeled boxes", 2, 0, sub="list[Mark]", w=125)
    f.code("measure", "count and measure\ninside the box", 3.05, 0, sub="find_circles", w=155, h=70)
    f.edge("sheet", "mark"); f.edge("mark", "boxes"); f.edge("boxes", "measure")
    if full:
        f.llm("read", "read the crops", 2, 1, sub="callout, b, h", w=140)
        f.decision("same", "same count?", 4.2, 1, who="code", w=140)
        f.code("compute", "As, spacing, d, Mr", 5.3, 1, sub="flexural_resistance", w=150)
        f.stop("stop", "show both to\nthe engineer", 4.2, 2.05, w=140)
        f.edge("boxes", "read", "crops")
        f.edge("read", "same"); f.note("BarCallout", 2.72, 0.93, size=11.5)
        f.elbow("measure", "same", "list[Circle]", sides="bl")
        f.edge("same", "compute", "yes"); f.edge("same", "stop", "no")
    else:
        f.data("circles", "bars found", 4.1, 0, sub="list[Circle]", w=120)
        f.edge("measure", "circles")
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f5_1_tokens()
    f5_3_pixels()
    f5_4_iou()
    f5_5_chain(False).save(OUT / "F5_5a.svg")
    f5_5_chain(True).save(OUT / "F5_5.svg")
    print("wrote", sorted(p.name for p in OUT.glob("*")))
