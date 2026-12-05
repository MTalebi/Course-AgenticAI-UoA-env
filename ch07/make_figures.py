"""Draw the figures of Chapter 7 (Session 10) into figures/. Run by hand after a change:  python make_figures.py

F10.4 is a chart of measured counts; the notebook draws it from the recorded runs when they exist.
"""
import re
from pathlib import Path

from cekit.flow import BLUE, BLUE_FILL, FONT, GRAY, INK, MONO, ORANGE, ORANGE_FILL, RED, Flow

OUT = Path(__file__).parent / "figures"


def _text(x, y, s, size=12.5, color=INK, bold=False, mono=False, anchor="start", italic=False) -> str:
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{MONO if mono else FONT}" font-size="{size}" '
            f'fill="{color}"{" font-weight=\"bold\"" if bold else ""}{" font-style=\"italic\"" if italic else ""}>{s}</text>')


def _truss(x0: float, y0: float, s: float) -> str:
    """The Warren truss E4, drawn small: five joints, seven bars, a pin, a roller, one load."""
    xy = {"N1": (0, 0), "N2": (4, 0), "N3": (8, 0), "N4": (2, 3), "N5": (6, 3)}
    bars = [("N1", "N2"), ("N2", "N3"), ("N4", "N5"), ("N1", "N4"), ("N4", "N2"), ("N2", "N5"), ("N5", "N3")]
    p = {n: (x0 + x * s, y0 - y * s) for n, (x, y) in xy.items()}
    out = [f'<line x1="{p[a][0]}" y1="{p[a][1]}" x2="{p[b][0]}" y2="{p[b][1]}" stroke="{INK}" stroke-width="1.8"/>'
           for a, b in bars]
    out += [f'<circle cx="{x}" cy="{y}" r="2.6" fill="#FFFFFF" stroke="{INK}" stroke-width="1.2"/>' for x, y in p.values()]
    for node, roller in (("N1", False), ("N3", True)):
        x, y = p[node]
        out.append(f'<polygon points="{x},{y + 3} {x - 6},{y + 13} {x + 6},{y + 13}" fill="#FFFFFF" stroke="{INK}" stroke-width="1.2"/>')
        if roller:
            out += [f'<circle cx="{x + d}" cy="{y + 16}" r="2.2" fill="#FFFFFF" stroke="{INK}" stroke-width="1"/>' for d in (-3.5, 3.5)]
    x, y = p["N2"]
    out.append(f'<path d="M {x},{y + 4} v 20 m -4,-7 l 4,7 l 4,-7" fill="none" stroke="{ORANGE}" stroke-width="1.6"/>')
    out.append(_text(x + 7, y + 24, "100 kN", 10, ORANGE))
    return "\n".join(out)


def f10_1_ladder() -> str:
    """The feedback ladder: three sources, strongest at the top, one example each from the truss E4."""
    w, h = 900, 446
    rows = [
        ("1. A result computed by code", BLUE, BLUE_FILL, "Python",
         "rank 7 of 8 free directions; the truss can rotate about N1", True,
         "Can tell: what is wrong, exactly, and the same every time.",
         "Cannot tell: what was intended. It checks only what someone wrote a check for."),
        ("2. A picture of the result", ORANGE, ORANGE_FILL, "LLM looks",
         "", False,
         "Can tell: a missing support, a load in the wrong place, a missing bay.",
         "Cannot tell: exact positions and values. The reading can be wrong."),
        ("3. The model's second look at its own text", ORANGE, ORANGE_FILL, "LLM",
         '"Please review your answer."', False,
         "Can tell: nothing new. The context holds the same information as before.",
         "Cannot tell: whether the first answer was wrong. The weakest of the three."),
    ]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F10.1 The feedback ladder: a result computed by code, a picture of the result, the model\'s own review</title>'
             f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>']
    parts.append(_text(14, 22, "strongest", 11.5, GRAY, italic=True))
    parts.append(_text(14, h - 8, "weakest", 11.5, GRAY, italic=True))
    parts.append(f'<path d="M 26,32 V {h - 26} m -5,-9 l 5,9 l 5,-9" fill="none" stroke="{GRAY}" stroke-width="1.4"/>')
    for i, (name, stroke, fill, tag, example, mono, can, cannot) in enumerate(rows):
        x, y, bw, bh = 48 + i * 34, 32 + i * 134, 300, 118
        rx = 0 if stroke == BLUE else 16
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(_text(x + bw - 8, y + 14, tag, 9.5, stroke, bold=True, anchor="end"))
        parts.append(_text(x + 12, y + 30, name, 13, INK, bold=True))
        if i == 1:
            parts.append(_truss(x + 92, y + 84, 12))
        elif mono:
            parts.append(_text(x + 12, y + 60, "rank 7 of 8 free directions;", 11.5, INK, mono=True))
            parts.append(_text(x + 12, y + 77, "the truss can rotate about N1", 11.5, INK, mono=True))
        else:
            parts.append(_text(x + 12, y + 68, example, 12.5, INK, italic=True))
        tx = x + bw + 18
        parts.append(_text(tx, y + 50, can, 12.5, INK))
        parts.append(_text(tx, y + 72, cannot, 12.5, GRAY))
    parts.append("</svg>\n")
    return "\n".join(parts)


def f10_2_cycle(full: bool = True) -> Flow:
    """Detect, diagnose, repair, retest. The core first, then the counter and the two exits."""
    f = Flow(dx=205, dy=132, title="F10.2 Detect, diagnose, repair, retest")
    f.code("detect", "detect", 0, 0, sub="detectors(model)", w=150)
    f.code("diagnose", "diagnose", 1, 0, sub="diagnosis_record(model)", w=178)
    f.llm("choose", "choose a repair\nfrom the menu", 2.1, 0, sub="Repair", w=160, h=70)
    f.code("apply", "apply to a copy,\nrun the detectors", 3.2, 0, sub="apply_repair", w=160, h=70)
    f.edge("detect", "diagnose", "fired")
    f.edge("diagnose", "choose", "facts")
    f.edge("choose", "apply", "Repair")
    if not full:
        return f
    f.data("request", "the request that\nproduced the model", 2.1, -0.95, sub="str", w=170, h=66)
    f.edge("request", "choose", sides="bt")
    f.data("tried", "repairs tried,\nand why each failed", 2.1, 1, sub="list[dict]", w=170, h=66)
    # Algorithm A10, steps 5 to 7: a failed try goes on the list, and the list goes into the next choice.
    f.edge("apply", "tried", "", sides="br")
    f.edge("tried", "choose", sides="tb")
    x_up, y_up = f._port(f.nodes["choose"], "b")
    f.note("attempt k of 3", x_up - 10, y_up + 34, bold=True, anchor="end", px=True)
    f.plain("pass", "passed: the model and\nthe list of changes", 4.4, 0, w=170, h=66)
    f.edge("apply", "pass", "passes")
    f.stop("stop", "stopped:\nask the engineer", 4.4, 1, w=170, h=66)
    f.edge("apply", "stop", "", sides="bt", color=RED, dashed=True)
    ax, ay = f._port(f.nodes["apply"], "b")                  # labels beside the two diagonals, not on them
    f.note("fails, k < 3", ax - 82, ay + 36, size=11.5, anchor="end", px=True)
    f.note("fails, k = 3", ax + 128, ay + 18, size=11.5, anchor="start", color=RED, px=True)
    # Step 4: the chooser itself can stop the loop (ask_engineer), before anything is applied.
    cx, cy = f._port(f.nodes["choose"], "t")
    sx, sy = f._port(f.nodes["stop"], "r")
    f._path([(cx + 55, cy), (cx + 55, cy - 40), (sx + 25, cy - 40), (sx + 25, sy), (sx, sy)],
            "ask_engineer", True, RED, -7, mid=1)
    f.plain("none", "nothing fired:\nmodel unchanged", 0, 1, w=150, h=62)
    f.edge("detect", "none", "", sides="bt", dashed=True, color=GRAY)
    return f


def f10_3_plan() -> Flow:
    """Plan, then act: the plan call, the checklist held by the program, the loop, the revision arrow."""
    f = Flow(dx=215, dy=120, title="F10.3 Plan, then act")
    f.data("task", "the task", 0, 0, sub="str", w=120)
    f.llm("plan", "write the plan", 0.95, 0, sub="Plan", w=150)
    f.data("list", "checklist held by\nthe program", 2.0, 0, sub="list[Step] + marks", w=170, h=70)
    f.llm("act", "one call with the\ntools of Session 7\ndoes step k", 3.4, 0, w=160, h=80)
    f.decision("done", "step\nfinished?", 3.4, 1.15, who="code", w=150, h=88)
    f.plain("end", "all steps marked:\nreport", 4.55, 1.15, w=150, h=62)
    f.llm("revise", "revise the plan\nfrom step k", 3.4, 2.3, sub="Plan", w=160, h=70)
    f.stop("stop", "stopped after\ntwo revisions", 4.55, 2.3, w=150)
    f.edge("task", "plan"); f.edge("plan", "list", "Plan")
    f.edge("list", "act", "shown at every step")
    f.edge("act", "done", sides="bt")
    f.edge("done", "end", "last step")
    f.edge("done", "revise", sides="bt")
    f.note("no: the failure", 3.44, 1.75, anchor="start", size=11.5)
    f.edge("revise", "stop", "third failure", color=RED, dashed=True)
    lx, ly = f._port(f.nodes["list"], "b")
    dx_, dy_ = f._port(f.nodes["done"], "l")
    rx_, ry_ = f._port(f.nodes["revise"], "l")
    f._path([(dx_, dy_), (lx + 32, dy_), (lx + 32, ly)], "yes: mark it, next step", False, INK, -7, mid=0)
    f._path([(rx_, ry_), (lx - 32, ry_), (lx - 32, ly)], "revised steps replace the open ones", False, INK, -7, mid=0)
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "F10_1.svg").write_text(f10_1_ladder(), encoding="utf-8", newline="\n")
    f10_2_cycle(False).save(OUT / "F10_2a.svg")
    f10_2_cycle(True).save(OUT / "F10_2.svg", pad_top=95, pad_right=10)
    # The arrow into the diamond comes from above, where Flow puts the "Python decides" tag: move the tag to the
    # right of the arrow so that the two do not overlap.
    svg = f10_3_plan().svg()
    svg = re.sub(r'<text x="([\d.]+)" y="([\d.]+)" text-anchor="middle"([^>]*)>Python decides</text>',
                 lambda m: f'<text x="{float(m.group(1)) + 8:.1f}" y="{float(m.group(2)) + 4:.1f}" '
                           f'text-anchor="start"{m.group(3)}>Python decides</text>', svg)
    (OUT / "F10_3.svg").write_text(svg, encoding="utf-8", newline="\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
