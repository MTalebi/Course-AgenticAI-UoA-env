"""plot and render_png: a picture of a frame model. Import them from cekit.frame2d.

The figure is built without pyplot, on the Agg canvas, so no window opens and
the code runs on a machine with no display. Node and member labels are always
drawn: a model that looks at the picture needs them to name what it sees.

Support symbols: a hatched block is a fixed base, a triangle is a pin, a
triangle on rollers and a line is a roller.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle

from cekit._frame_models import FrameModel
from cekit._frame_solver import FrameResult
from cekit.replay import _MODEL_KEY

MEMBER_COLOR = "#1f2933"
LABEL_COLOR = "#1d4ed8"
LOAD_COLOR = "#c2410c"
DEFORMED_COLOR = "#0f766e"
SUPPORT_COLOR = "#1f2933"
LABEL_BOX = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)


def _extent_m(model: FrameModel) -> float:
    xs = [n.x_m for n in model.nodes]
    ys = [n.y_m for n in model.nodes]
    return max(max(xs) - min(xs), max(ys) - min(ys), 1.0)


def _draw_members(ax, model: FrameModel, xy: dict) -> None:
    for m in model.members:
        (x1, y1), (x2, y2) = xy[m.start], xy[m.end]
        truss = m.kind == "truss"
        ax.plot([x1, x2], [y1, y2], color=MEMBER_COLOR, linewidth=1.6 if truss else 2.8, zorder=2,
                solid_capstyle="round")
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, m.id, color=LABEL_COLOR, fontsize=9, ha="center", va="center",
                bbox=LABEL_BOX, zorder=6)


def _draw_nodes(ax, model: FrameModel, size: float) -> None:
    truss_nodes = {end for m in model.members if m.kind == "truss" for end in (m.start, m.end)}
    for n in model.nodes:
        hinge = n.id in truss_nodes
        ax.plot(n.x_m, n.y_m, "o", markersize=5.5 if hinge else 4, zorder=4,
                markerfacecolor="white" if hinge else MEMBER_COLOR, markeredgecolor=MEMBER_COLOR)
        ax.text(n.x_m + 0.02 * size, n.y_m + 0.025 * size, n.id, fontsize=9, fontweight="bold",
                ha="left", va="bottom", color=MEMBER_COLOR, bbox=LABEL_BOX, zorder=6)


def _place(points: list[tuple[float, float]], x: float, y: float, s: float, sideways: bool) -> np.ndarray:
    """Scale a symbol drawn below the origin, turn it to the left if `sideways`, and move it to (x, y)."""
    p = np.array(points, dtype=float) * s
    if sideways:
        p = np.column_stack([p[:, 1], p[:, 0]])
    return p + [x, y]


def _triangle(ax, x, y, s, sideways) -> None:
    ax.add_patch(Polygon(_place([(0, 0), (-0.6, -1), (0.6, -1)], x, y, s, sideways), closed=True,
                         facecolor="white", edgecolor=SUPPORT_COLOR, linewidth=1.5, zorder=3))


def _ground_line(ax, x, y, s, sideways, depth) -> None:
    line = _place([(-0.9, depth), (0.9, depth)], x, y, s, sideways)
    ax.plot(line[:, 0], line[:, 1], color=SUPPORT_COLOR, linewidth=1.5, zorder=3)


def _rollers(ax, x, y, s, sideways, depth) -> None:
    for center in _place([(-0.35, depth - 0.2), (0.35, depth - 0.2)], x, y, s, sideways):
        ax.add_patch(Circle(center, 0.2 * s, facecolor="white", edgecolor=SUPPORT_COLOR, linewidth=1.2, zorder=3))
    _ground_line(ax, x, y, s, sideways, depth - 0.4)


def _block(ax, x, y, s, sideways) -> None:
    corner = _place([(-0.8, -0.5), (0.8, 0)], x, y, s, sideways)
    (x0, y0), (x1, y1) = corner.min(axis=0), corner.max(axis=0)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="white", edgecolor=SUPPORT_COLOR,
                           hatch="////", linewidth=1.5, zorder=3))


def _draw_support(ax, x: float, y: float, held: tuple[bool, bool, bool], s: float) -> None:
    """One support symbol. The symbol hangs below the node, or to its left when only ux is held."""
    ux, uy, rz = held
    sideways = ux and not uy
    if ux and uy and rz:
        _block(ax, x, y, s, False)  # fixed
    elif ux and uy:
        _triangle(ax, x, y, s, False)  # pin
        _ground_line(ax, x, y, s, False, -1.0)
    elif rz and (ux or uy):
        _block(ax, x, y, s, sideways)  # rotation held, free to slide: a block on rollers
        _rollers(ax, x, y, s, sideways, -0.5)
    elif ux or uy:
        _triangle(ax, x, y, s, sideways)  # roller
        _rollers(ax, x, y, s, sideways, -1.0)
    elif rz:
        ax.add_patch(Rectangle((x - 0.3 * s, y - 0.3 * s), 0.6 * s, 0.6 * s, fill=False,
                               edgecolor=SUPPORT_COLOR, linewidth=1.5, zorder=3))


def _draw_supports(ax, model: FrameModel, xy: dict, size: float) -> None:
    held: dict[str, list[bool]] = {}
    for s in model.supports:
        flags = held.setdefault(s.node, [False, False, False])
        held[s.node] = [a or b for a, b in zip(flags, (s.ux, s.uy, s.rz))]
    for node, flags in held.items():
        _draw_support(ax, *xy[node], tuple(flags), 0.05 * size)


def _arrow(ax, tail, head, width=1.6) -> None:
    ax.annotate("", xy=head, xytext=tail, zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=LOAD_COLOR, linewidth=width, shrinkA=0, shrinkB=0))


def _draw_loads(ax, model: FrameModel, xy: dict, size: float) -> None:
    length = 0.14 * size
    for load in model.node_loads:
        x, y = xy[load.node]
        for value, (dx, dy) in ((load.fx_kN, (1, 0)), (load.fy_kN, (0, 1))):
            if value == 0:
                continue
            sign = 1 if value > 0 else -1
            tail = (x - sign * dx * length, y - sign * dy * length)
            _arrow(ax, tail, (x, y), width=2.0)
            ax.text(tail[0] - sign * dx * 0.01 * size, tail[1] - sign * dy * 0.01 * size, f"{abs(value):g} kN",
                    color=LOAD_COLOR, fontsize=9, ha="right" if sign * dx > 0 else "left" if dx else "center",
                    va="center" if dx else ("bottom" if sign < 0 else "top"), zorder=6)
        if load.mz_kNm:
            ax.text(x, y - 0.06 * size, f"M = {load.mz_kNm:g} kN m", color=LOAD_COLOR, fontsize=9, ha="center")
    members = {m.id: m for m in model.members}
    for load in model.member_loads:
        (x1, y1), (x2, y2) = xy[members[load.member].start], xy[members[load.member].end]
        sign = 1 if load.w_kN_m >= 0 else -1  # positive is downward
        top = max(y1, y2) + 0.09 * size
        ax.plot([x1, x2], [top, top], color=LOAD_COLOR, linewidth=1.2, zorder=5)
        for x in np.linspace(x1, x2, 7):
            ends = ((x, top), (x, top - 0.07 * size)) if sign > 0 else ((x, top - 0.07 * size), (x, top))
            _arrow(ax, *ends, width=1.0)
        ax.text((x1 + x2) / 2, top + 0.012 * size, f"{abs(load.w_kN_m):g} kN/m", color=LOAD_COLOR, fontsize=9,
                ha="center", va="bottom", zorder=6)


def _deformed_curve(p1, p2, d1, d2, scale: float, bending: bool) -> np.ndarray:
    """Points of the deformed member: a cubic through the moved ends with their rotations.

    The curve does not include the sag from a load on the member itself.
    """
    (x1, y1), (x2, y2) = p1, p2
    L = math.hypot(x2 - x1, y2 - y1)
    cos, sin = (x2 - x1) / L, (y2 - y1) / L
    to_local = lambda d: (d.ux_mm * cos + d.uy_mm * sin, -d.ux_mm * sin + d.uy_mm * cos)
    (u1, v1), (u2, v2) = to_local(d1), to_local(d2)
    t = np.linspace(0, 1, 21)
    axial = (u1 + (u2 - u1) * t) / 1000
    if bending:
        r1, r2 = d1.rz_rad * L * 1000, d2.rz_rad * L * 1000  # end slopes times length, in mm
        v = ((1 - 3 * t**2 + 2 * t**3) * v1 + (t - 2 * t**2 + t**3) * r1
             + (3 * t**2 - 2 * t**3) * v2 + (-(t**2) + t**3) * r2) / 1000
    else:
        v = (v1 + (v2 - v1) * t) / 1000
    along = t * L + scale * axial
    across = scale * v
    return np.column_stack([x1 + along * cos - across * sin, y1 + along * sin + across * cos])


def _draw_deformed(ax, model: FrameModel, result: FrameResult, xy: dict, size: float) -> None:
    _, largest_mm = result.max_displacement_mm()
    if largest_mm <= 0:
        return
    scale = 0.08 * size / (largest_mm / 1000)
    for m in model.members:
        curve = _deformed_curve(xy[m.start], xy[m.end], result.displacements[m.start],
                                result.displacements[m.end], scale, m.kind == "frame")
        ax.plot(curve[:, 0], curve[:, 1], "--", color=DEFORMED_COLOR, linewidth=1.5, zorder=3)
    ax.text(0.01, 0.01, f"Deformed shape drawn {scale:,.0f} times larger; largest movement {largest_mm:.3g} mm",
            transform=ax.transAxes, fontsize=8, color=DEFORMED_COLOR, ha="left", va="bottom")


def plot(
    model: FrameModel,
    result: FrameResult | None = None,
    show_loads: bool = True,
    show_deformed: bool = False,
) -> Figure:
    """Draw the model with node labels, member labels, supports, and loads.

    With a `result` and show_deformed=True the deformed shape is added as a
    dashed line, enlarged so that it can be seen. Returns a Matplotlib Figure
    (in a notebook, the figure shows when it is the last line of a cell).
    Lengths on the picture are in meters.
    """
    figure = Figure(figsize=(8, 5.5), dpi=100)
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(111)
    xy = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    known = [m for m in model.members if m.start in xy and m.end in xy]
    drawable = model.model_copy(update={"members": known})
    size = _extent_m(model)
    _draw_members(ax, drawable, xy)
    _draw_supports(ax, FrameModel(nodes=model.nodes, members=[], supports=[s for s in model.supports if s.node in xy]),
                   xy, size)
    if show_loads:
        loads = drawable.model_copy(update={
            "node_loads": [load for load in model.node_loads if load.node in xy],
            "member_loads": [load for load in model.member_loads if load.member in {m.id for m in known}],
        })
        _draw_loads(ax, loads, xy, size)
    if result is not None and show_deformed:
        _draw_deformed(ax, drawable, result, xy, size)
    _draw_nodes(ax, model, size)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.18)
    ax.axis("off")
    figure.tight_layout()
    return figure


def render_png(model: FrameModel, path: str | Path, result: FrameResult | None = None) -> Path:
    """Save the picture of the model as a PNG file and return its path.

    With a `result` the deformed shape is drawn as well. No window is opened.
    """
    figure = plot(model, result=result, show_deformed=result is not None)
    path = Path(path)
    figure.savefig(path, dpi=150, facecolor="white", metadata={_MODEL_KEY: _model_key(model, result is not None)})
    return path


def _model_key(model: FrameModel, deformed: bool) -> str:
    """A short key of what the picture shows. It goes into the PNG file as a text entry, so that a saved reply
    about the picture is found on a machine that draws the same picture with slightly different pixels."""
    def rounded(obj):
        if isinstance(obj, float):
            return float(f"{obj:.6g}")
        if isinstance(obj, dict):
            return {k: rounded(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rounded(v) for v in obj]
        return obj
    shown = {"model": rounded(model.model_dump(mode="json")), "deformed": deformed}
    return hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()[:16]
