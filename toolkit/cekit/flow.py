"""Flowcharts in the course's one visual grammar, written as static SVG.

A figure is described as nodes on a grid and arrows between them, and saved as
an SVG file that every viewer shows the same way (the built book, JupyterLab,
plain Jupyter). The grammar is that of the lecture plan, Section 8:

    model call          rounded box, orange, tag "LLM"
    step done by code   square box, blue, tag "Python"
    data                gray sheet with a folded corner, type in monospace
    decision            diamond, in the color of who decides, tag repeats it
    person              green box, tag "Person"
    stop or failure     red box with a double border, tag "STOP"

Meaning is never carried by color alone: shape and tag repeat it.

    f = Flow()
    f.data("email", "email", 0, 0)
    f.llm("read", "read the request", 1, 0)
    f.code("design", "select_beam", 2, 0)
    f.edge("email", "read"); f.edge("read", "design", "BeamRequest")
    f.save("figures/F3_1.svg")
"""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path

BLUE, BLUE_FILL = "#0072B2", "#DCEBF7"
ORANGE, ORANGE_FILL = "#C8730A", "#FCE8CC"
GREEN, GREEN_FILL = "#00795C", "#D9F0E8"
RED, RED_FILL = "#B3261E", "#FADBD8"
GRAY, GRAY_FILL = "#5F6B76", "#F1F3F5"
INK = "#1F2933"
FONT = "Helvetica, Arial, sans-serif"
MONO = "Consolas, Menlo, monospace"
STYLE = {  # kind: (stroke, fill, tag)
    "llm": (ORANGE, ORANGE_FILL, "LLM"), "code": (BLUE, BLUE_FILL, "Python"),
    "data": (GRAY, GRAY_FILL, ""), "person": (GREEN, GREEN_FILL, "Person"),
    "stop": (RED, RED_FILL, "STOP"), "plain": (GRAY, "#FFFFFF", ""),
    "decision_llm": (ORANGE, ORANGE_FILL, "LLM decides"),
    "decision_code": (BLUE, BLUE_FILL, "Python decides"),
}


@dataclass
class _Node:
    id: str
    kind: str
    text: str
    col: float
    row: float
    w: float
    h: float
    sub: str = ""


@dataclass
class Flow:
    """A flowchart on a grid. `dx` and `dy` are the grid spacings in pixels."""
    dx: float = 190
    dy: float = 110
    margin: float = 30
    nodes: dict[str, _Node] = field(default_factory=dict)
    parts: list[str] = field(default_factory=list)   # arrows and notes, drawn under the nodes
    extra: list[str] = field(default_factory=list)   # raw SVG drawn last
    title: str = ""

    # ---- nodes -----------------------------------------------------------
    def _add(self, id, kind, text, col, row, w, h, sub=""):
        self.nodes[id] = _Node(id, kind, text, col, row, w, h, sub)
        return self

    def llm(self, id, text, col, row, sub="", w=150, h=62):
        """A model call."""
        return self._add(id, "llm", text, col, row, w, h, sub)

    def code(self, id, text, col, row, sub="", w=150, h=62):
        """A step done by code."""
        return self._add(id, "code", text, col, row, w, h, sub)

    def data(self, id, text, col, row, sub="", w=130, h=54):
        """Data passed between steps; `sub` is its Python type."""
        return self._add(id, "data", text, col, row, w, h, sub)

    def decision(self, id, text, col, row, who="code", w=150, h=84):
        """A decision; `who` is "code" or "llm"."""
        return self._add(id, f"decision_{who}", text, col, row, w, h)

    def person(self, id, text, col, row, sub="", w=150, h=62):
        return self._add(id, "person", text, col, row, w, h, sub)

    def stop(self, id, text, col, row, sub="", w=150, h=62):
        """A stop, a failure, or a refused action."""
        return self._add(id, "stop", text, col, row, w, h, sub)

    def plain(self, id, text, col, row, sub="", w=150, h=62):
        return self._add(id, "plain", text, col, row, w, h, sub)

    # ---- geometry --------------------------------------------------------
    def _center(self, n: _Node) -> tuple[float, float]:
        return (self.margin + 85 + n.col * self.dx, self.margin + 50 + n.row * self.dy)

    def _port(self, n: _Node, side: str) -> tuple[float, float]:
        x, y = self._center(n)
        return {"l": (x - n.w / 2, y), "r": (x + n.w / 2, y),
                "t": (x, y - n.h / 2), "b": (x, y + n.h / 2)}[side]

    # ---- arrows ----------------------------------------------------------
    def edge(self, a, b, label="", sides="", dashed=False, color=INK, label_dy=-7):
        """A straight arrow from node a to node b. `sides` such as "rl" or "bt"
        picks the two ports; left empty, the dominant direction decides."""
        na, nb = self.nodes[a], self.nodes[b]
        (xa, ya), (xb, yb) = self._center(na), self._center(nb)
        if not sides:
            if abs(xb - xa) >= abs(yb - ya):
                sides = "rl" if xb > xa else "lr"
            else:
                sides = "bt" if yb > ya else "tb"
        p, q = self._port(na, sides[0]), self._port(nb, sides[1])
        self._path([p, q], label, dashed, color, label_dy)
        return self

    def loop(self, a, b, label="", via="top", offset=38, dashed=False, color=INK):
        """A return arrow from a to b that leaves and enters on the `via` side
        ("top", "bottom", "left", "right") and runs `offset` pixels outside."""
        na, nb = self.nodes[a], self.nodes[b]
        s = via[0]
        p, q = self._port(na, s), self._port(nb, s)
        if s in "tb":
            y = (min(p[1], q[1]) - offset) if s == "t" else (max(p[1], q[1]) + offset)
            pts = [p, (p[0], y), (q[0], y), q]
        else:
            x = (min(p[0], q[0]) - offset) if s == "l" else (max(p[0], q[0]) + offset)
            pts = [p, (x, p[1]), (x, q[1]), q]
        self._path(pts, label, dashed, color, -7 if s != "b" else 16, mid=1)
        return self

    def elbow(self, a, b, label="", sides="rt", dashed=False, color=INK):
        """An arrow with one right-angle bend, from a port of a to a port of b."""
        p, q = self._port(self.nodes[a], sides[0]), self._port(self.nodes[b], sides[1])
        corner = (q[0], p[1]) if sides[0] in "lr" else (p[0], q[1])
        self._path([p, corner, q], label, dashed, color, -7, mid=0)
        return self

    def _path(self, pts, label, dashed, color, label_dy, mid=0):
        d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        marker = "arrow_gray" if color == GRAY else "arrow_red" if color == RED else "arrow"
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{dash} '
                          f'marker-end="url(#{marker})"/>')
        if label:
            (x1, y1), (x2, y2) = pts[mid], pts[mid + 1]
            self.note(label, (x1 + x2) / 2, (y1 + y2) / 2 + label_dy, color=color, size=11.5, px=True)

    def note(self, text, x, y, color=INK, size=12, px=False, anchor="middle", mono=False, bold=False):
        """Free text. With px=False, x and y are grid coordinates (col, row)."""
        if not px:
            x, y = self.margin + 85 + x * self.dx, self.margin + 50 + y * self.dy
        lines = text.split("\n")
        y0 = y - (len(lines) - 1) * size * 0.6
        for i, line in enumerate(lines):
            self.parts.append(
                f'<text x="{x:.1f}" y="{y0 + i * size * 1.2:.1f}" text-anchor="{anchor}" '
                f'font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color}" '
                f'{"font-weight=\"bold\" " if bold else ""}paint-order="stroke" stroke="#FFFFFF" '
                f'stroke-width="3">{escape(line)}</text>')
        return self

    # ---- drawing ---------------------------------------------------------
    def _node_svg(self, n: _Node) -> str:
        stroke, fill, tag = STYLE[n.kind]
        x, y = self._center(n)
        x0, y0 = x - n.w / 2, y - n.h / 2
        out = []
        if n.kind.startswith("decision"):
            pts = f"{x},{y0} {x + n.w / 2},{y} {x},{y0 + n.h} {x0},{y}"
            out.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        elif n.kind == "data":
            c = 12
            pts = f"{x0},{y0} {x0 + n.w - c},{y0} {x0 + n.w},{y0 + c} {x0 + n.w},{y0 + n.h} {x0},{y0 + n.h}"
            out.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
            out.append(f'<path d="M {x0 + n.w - c},{y0} v {c} h {c}" fill="none" stroke="{stroke}" stroke-width="1.2"/>')
        else:
            rx = 16 if n.kind == "llm" else 0
            out.append(f'<rect x="{x0}" y="{y0}" width="{n.w}" height="{n.h}" rx="{rx}" fill="{fill}" '
                       f'stroke="{stroke}" stroke-width="2"/>')
            if n.kind == "stop":
                out.append(f'<rect x="{x0 + 4}" y="{y0 + 4}" width="{n.w - 8}" height="{n.h - 8}" fill="none" '
                           f'stroke="{stroke}" stroke-width="1"/>')
        if tag:
            ty = y0 + 12 if not n.kind.startswith("decision") else y0 - 5
            tx = x0 + n.w - 7 if not n.kind.startswith("decision") else x
            anchor = "end" if not n.kind.startswith("decision") else "middle"
            out.append(f'<text x="{tx}" y="{ty}" text-anchor="{anchor}" font-family="{FONT}" font-size="9.5" '
                       f'font-weight="bold" fill="{stroke}">{tag}</text>')
        lines = n.text.split("\n")
        n_lines = len(lines) + (1 if n.sub else 0)
        ty = y - (n_lines - 1) * 7.5 + 4 + (4 if tag and not n.kind.startswith("decision") else 0)
        for line in lines:
            out.append(f'<text x="{x}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12.5" '
                       f'fill="{INK}">{escape(line)}</text>')
            ty += 15
        if n.sub:
            out.append(f'<text x="{x}" y="{ty:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10.5" '
                       f'fill="{GRAY}">{escape(n.sub)}</text>')
        return "\n".join(out)

    def svg(self, pad_right=0.0, pad_bottom=0.0, pad_top=0.0) -> str:
        """The figure as an SVG string."""
        xs = [self._center(n)[0] + n.w / 2 for n in self.nodes.values()]
        ys = [self._center(n)[1] + n.h / 2 for n in self.nodes.values()]
        width = max(xs) + self.margin + pad_right
        height = max(ys) + self.margin + pad_bottom + pad_top
        defs = "".join(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{color}"/></marker>'
            for name, color in (("arrow", INK), ("arrow_gray", GRAY), ("arrow_red", RED)))
        body = "\n".join(self.parts + [self._node_svg(n) for n in self.nodes.values()] + self.extra)
        title = f"<title>{escape(self.title)}</title>" if self.title else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
                f'viewBox="0 {-pad_top:.0f} {width:.0f} {height:.0f}" role="img">{title}<defs>{defs}</defs>'
                f'<rect x="0" y="{-pad_top:.0f}" width="{width:.0f}" height="{height:.0f}" fill="#FFFFFF"/>\n{body}\n</svg>\n')

    def save(self, path, **pads) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg(**pads), encoding="utf-8", newline="\n")
        return path

    def _repr_svg_(self) -> str:
        return self.svg()
