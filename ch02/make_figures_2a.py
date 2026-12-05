"""Draw the figures of Chapter 2a (Session 3) into figures/. Run by hand after a change:
    python make_figures_2a.py
"""
from html import escape
from pathlib import Path

from cekit.flow import (BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, MONO, ORANGE, ORANGE_FILL, RED,
                        Flow)

OUT = Path(__file__).parent / "figures"


def _text(x, y, s, size=12, color=INK, mono=False, bold=False, anchor="start", italic=False):
    return (f'<text x="{x}" y="{y}" font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}"{" font-weight=\"bold\"" if bold else ""}'
            f'{" font-style=\"italic\"" if italic else ""}>{escape(s)}</text>')


def f3_1_three_ways() -> str:
    """Three columns: the request, a typical reply (illustration), what can still go wrong."""
    cols = [
        ("1. In words", ['"Read the email and', ' answer as JSON."'],
         ["Sure, here is the JSON:", '{"span": 8, "spacing": 2.5,', ' "dead": "3.6 kPa", ...}'],
         ["Text around the JSON.", "Field names change between runs.", "Types change (number or text)."], GRAY),
        ("2. With a template to copy", ['"Fill this template:', ' {"span_m": ..., "spacing_m": ...}"'],
         ['{"span_m": 8, "spacing_m": 2.5,', ' "dead_load_kPa": 3.6, ...}', ""],
         ["A field left out or added.", "A value of the wrong type.", "Nothing enforces the template."], GRAY),
        ("3. With a schema the service enforces", ["contents = email", "config = {schema: BeamRequest}"],
         ['{"span_m": 8.0, "spacing_m": 2.5,', ' "dead_load_kPa": 3.6, ...}', ""],
         ["The shape is fixed: fields and types.", "The values can still be wrong.", "So code checks them."], ORANGE),
    ]
    w, h, cw = 960, 372, 300
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F3.1 Three ways to ask for a form: in words, with a template, with a schema the service enforces</title>'
             f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>']
    for i, (title, request, reply, wrong, color) in enumerate(cols):
        x = 15 + i * (cw + 15)
        parts.append(f'<rect x="{x}" y="10" width="{cw}" height="{h - 20}" rx="10" fill="#FFFFFF" stroke="{color}" '
                     f'stroke-width="{2.4 if color == ORANGE else 1.3}"/>')
        parts.append(_text(x + 14, 34, title, 14, INK, bold=True))
        parts.append(_text(x + 14, 58, "The request", 11, GRAY, bold=True))
        parts.append(f'<rect x="{x + 12}" y="66" width="{cw - 24}" height="50" fill="{GRAY_FILL}" stroke="{GRAY}" stroke-width="1"/>')
        for k, line in enumerate(request):
            parts.append(_text(x + 20, 86 + k * 17, line, 11.5, INK, mono=True))
        parts.append(_text(x + 14, 140, "A typical reply (illustration)", 11, GRAY, bold=True))
        parts.append(f'<rect x="{x + 12}" y="148" width="{cw - 24}" height="66" rx="12" fill="{ORANGE_FILL}" stroke="{ORANGE}" stroke-width="1.3"/>')
        parts.append(_text(x + cw - 20, 161, "LLM", 9.5, ORANGE, bold=True, anchor="end"))
        for k, line in enumerate(reply):
            parts.append(_text(x + 20, 172 + k * 16, line, 11, INK, mono=True))
        parts.append(_text(x + 14, 240, "What can still go wrong", 11, GRAY, bold=True))
        for k, line in enumerate(wrong):
            parts.append(_text(x + 20, 262 + k * 20, line, 12, RED if i < 2 or k == 1 else INK))   # col 3: only "values can be wrong" in red
        if i == 2:
            parts.append(f'<rect x="{x + 12}" y="322" width="{cw - 24}" height="28" fill="{BLUE_FILL}" stroke="{BLUE}" stroke-width="1.3"/>')
            parts.append(_text(x + cw - 20, 334, "Python", 9.5, BLUE, bold=True, anchor="end"))
            parts.append(_text(x + 20, 341, "validate, then compute", 12, INK))
    parts.append("</svg>\n")
    return "\n".join(parts)


def f3_2_constrained() -> str:
    """A partly written JSON line and the next-token bars; tokens that would break the schema are grayed out."""
    w, h = 860, 356
    bars = [('8', 0.46, True), ('"', 0.21, False), ('about', 0.12, False), ('7', 0.08, True),
            ('eight', 0.06, False), ('null', 0.04, False), ('26', 0.03, True)]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F3.2 Constrained decoding: only tokens that keep the output valid for the schema can be picked</title>'
             f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>']
    parts.append(_text(20, 28, "The schema says: span_m is a number", 12.5, GRAY))
    parts.append(f'<rect x="20" y="40" width="330" height="40" fill="{GRAY_FILL}" stroke="{GRAY}" stroke-width="1.2"/>')
    parts.append(_text(32, 66, '{"span_m": ', 16, INK, mono=True))
    parts.append(f'<rect x="146" y="50" width="34" height="22" fill="#FFFFFF" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="4 3"/>')
    parts.append(_text(190, 66, "next token?", 12, ORANGE, bold=True))
    parts.append(_text(20, 112, "Next-token probabilities (made-up values, an illustration)", 12.5, GRAY))
    x0, y0, bh, scale = 120, 126, 20, 900
    for k, (tok, p, ok) in enumerate(bars):
        y = y0 + k * (bh + 7)
        fill, stroke, ink = (ORANGE_FILL, ORANGE, INK) if ok else ("#ECEEF0", "#B6BDC4", "#8A939C")
        parts.append(_text(x0 - 10, y + 15, tok, 13, ink, mono=True, anchor="end"))
        parts.append(f'<rect x="{x0}" y="{y}" width="{p * scale:.0f}" height="{bh}" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
        note = "allowed: keeps the output a number" if ok else "not allowed: would break the schema"
        parts.append(_text(x0 + p * scale + 10, y + 15, note, 11.5, ink))
        if not ok:
            parts.append(f'<path d="M {x0},{y + bh / 2} h {p * scale:.0f}" stroke="#8A939C" stroke-width="1.2"/>')
    parts.append(_text(20, h - 14, "One of the allowed tokens is picked. A wrong number (7, 26) is as valid for the schema as the right one.",
                       12.5, INK, bold=True))
    parts.append("</svg>\n")
    return "\n".join(parts)


def f3_3_validate_retry_ask() -> Flow:
    f = Flow(dx=200, dy=120, title="F3.3 Validate, retry, ask")
    f.data("text", "request", 0, 0, sub="str", w=110)
    f.llm("call", "fill the form", 1, 0, sub="schema in, JSON out", w=160)
    f.decision("valid", "passes the\nchecks?", 2.1, 0, who="code", w=160, h=92)
    f.decision("missing", "missing\nis empty?", 3.25, 0, who="code", w=150, h=92)
    f.data("record", "checked record", 4.35, 0, sub="BeamForm", w=130)
    f.person("ask", "ask the engineer", 3.25, 1.05, sub="for the missing value", w=170)
    f.stop("stop", "no valid record", 2.1, 1.05, sub="after 3 tries", w=150)
    f.edge("text", "call"); f.edge("call", "valid")
    f.edge("valid", "missing", "yes"); f.edge("missing", "record", "yes")
    f.edge("missing", "ask", sides="bt")
    f.edge("valid", "stop", sides="bt")
    f.note("no", 3.25 + 0.09, 0.66, anchor="start")
    f.note("no, tries used up", 2.1 + 0.05, 0.66, anchor="start")
    # the return arrow leaves the upper-left edge of the diamond, so that it does not cross the "Python decides" tag
    n, call = f.nodes["valid"], f.nodes["call"]
    (xv, yv), (xq, yq) = f._center(n), f._port(call, "t")
    p = (xv - 0.62 * n.w / 2, yv - 0.38 * n.h / 2)
    y = yq - 34
    f._path([p, (p[0], y), (xq, y), (xq, yq)], "no: send the error text back (at most 2 retries)", False, INK, -7, mid=1)
    return f


def f3_4_text_in_design_out(full: bool = True) -> Flow:
    """Two rows, both left to right: the reading and its check, then the computing."""
    f = Flow(dx=176, dy=124, title="F3.4 Text in, design out")
    f.data("email", "email", 0, 0, sub="str", w=100)
    f.llm("read", "fill the form", 1, 0, sub="one API call", w=140)
    f.data("form", "record", 2, 0, sub="BeamForm", w=110)
    f.code("check", "validate", 3, 0, sub="ranges, rules, evidence", w=156)
    f.edge("email", "read"); f.edge("read", "form"); f.edge("form", "check")
    if full:
        f.person("ask", "ask the engineer", 4.15, 0, sub="a value is missing", w=160)
        f.edge("check", "ask", "missing", dashed=True)
        f.code("si", "convert units", 0.2, 1, sub="si_values", w=130)
        f.code("loads", "line_loads", 1.25, 1, sub="9.6, 12.0, 30.0 kN/m", w=160)
        f.code("select", "select_beam", 2.35, 1, sub="checks every shape", w=150)
        f.data("result", "result", 3.4, 1, sub="W410x46", w=110)
        (xa, ya), (xb, yb) = f._port(f.nodes["check"], "b"), f._port(f.nodes["si"], "t")
        ym = (ya + yb) / 2
        f._path([(xa, ya), (xa, ym), (xb, ym), (xb, yb)], "", False, INK, -7)
        f.note("checked record", (xa + xb) / 2, ym - 7, size=12, px=True)
        f.edge("si", "loads"); f.edge("loads", "select"); f.edge("select", "result")
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "F3_1.svg").write_text(f3_1_three_ways(), encoding="utf-8", newline="\n")
    (OUT / "F3_2.svg").write_text(f3_2_constrained(), encoding="utf-8", newline="\n")
    f3_3_validate_retry_ask().save(OUT / "F3_3.svg", pad_top=30)
    f3_4_text_in_design_out(False).save(OUT / "F3_4a.svg")
    f3_4_text_in_design_out(True).save(OUT / "F3_4.svg")
    print("wrote", sorted(p.name for p in OUT.glob("F3_*")))
