"""Draw the figures of Chapter 2b (Session 4) into figures/. Run by hand after a change:
    python make_figures_2b.py
Figure F4.2 (the two confusion tables) is drawn in the notebook from the counts themselves
(`ch02b_helpers.plot_confusions`), because one of its two halves needs recorded runs.
"""
from html import escape
from pathlib import Path

from cekit.flow import (BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, MONO, ORANGE, ORANGE_FILL, RED,
                        Flow)
from cekit.graphs import floor_bay_E6, floor_bay_E6b, takedown

OUT = Path(__file__).parent / "figures"


def _text(x, y, s, size=12, color=INK, mono=False, bold=False, anchor="start", italic=False):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}"{" font-weight=\"bold\"" if bold else ""}'
            f'{" font-style=\"italic\"" if italic else ""}>{escape(s)}</text>')


def _svg(w, h, title, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
            f'<title>{escape(title)}</title><defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="{GRAY}"/></marker></defs>'
            f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n' + "\n".join(parts) + "\n</svg>\n")


# ---- F4.1 five places for a model call ------------------------------------------------
def f4_1_five_places(markers: bool) -> Flow:
    f = Flow(dx=172, dy=110, title="F4.1 Five places for a model call in the beam program of example E1")
    f.data("inputs", "inputs", 0, 0, sub="span, loads, room", w=120)
    f.decision("use", "which use?", 0.98, 0, who="code", w=132, h=84)
    f.code("demand", "compute the demand", 2.02, 0, sub="table, line_loads", w=150)
    f.code("next", "take the next shape", 3.06, 0, sub="lightest first", w=150)
    f.decision("pass", "passes\ncheck_beam?", 4.12, 0, who="code", w=150, h=92)
    f.code("report", "report", 5.1, 0, sub="section, checks", w=124)
    for a, b in [("inputs", "use"), ("use", "demand"), ("demand", "next"), ("next", "pass")]:
        f.edge(a, b)
    f.edge("pass", "report", "yes")
    f.loop("pass", "next", "no: the next shape", via="bottom", offset=30)
    if markers:
        places = [("inputs", "1", "front door", "read words or pictures"),
                  ("use", "2", "decision point", "choose among options"),
                  ("demand", "3", "generator", "produce a model, drawing, code"),
                  ("pass", "4", "checker", "review against criteria"),
                  ("report", "5", "back door", "word the report")]
        for node, number, name, what in places:
            x, _ = f._center(f.nodes[node])
            y = -62
            f.extra.append(f'<circle cx="{x}" cy="{y}" r="13" fill="{ORANGE_FILL}" stroke="{ORANGE}" stroke-width="2"/>')
            f.extra.append(_text(x, y + 5, number, 14, ORANGE, bold=True, anchor="middle"))
            f.extra.append(_text(x, y + 30, name, 12.5, ORANGE, bold=True, anchor="middle"))
            f.extra.append(_text(x, y + 45, what, 10.5, GRAY, anchor="middle"))
            f.extra.append(_text(x, y - 20, "LLM", 9.5, ORANGE, bold=True, anchor="middle"))
    return f


# ---- F4.2a the model picks the row, code reads the number ------------------------------
def f4_2a_decision_line() -> Flow:
    f = Flow(dx=150, dy=110, title="F4.2a The model picks the row of the table; code reads the number and computes the rest")
    f.data("text", "description", 0, 0, sub="str", w=112)
    f.llm("pick", "pick the row", 1, 0, sub="one API call", w=124)
    f.data("use", "use", 1.95, 0, sub="UseDecision", w=112)
    f.code("table", "read the table", 2.95, 0, sub="live_load_kPa", w=128)
    f.code("loads", "line loads", 3.95, 0, sub="line_loads", w=118)
    f.code("select", "select and check", 4.98, 0, sub="select_beam", w=132)
    f.data("out", "section", 5.98, 0, sub="BeamCheck", w=106)
    for a, b in zip(["text", "pick", "use", "table", "loads", "select"], ["pick", "use", "table", "loads", "select", "out"]):
        f.edge(a, b)
    return f


# ---- F4.3 a frame as a graph ---------------------------------------------------------------
def f4_3_frame_as_graph() -> str:
    w, h = 900, 430
    p = [_text(20, 24, "The frame model", 13, INK, bold=True), _text(450, 24, "The same model as a graph: joints are nodes, members are edges", 13, INK, bold=True)]

    def frame(x0, y0, extra):
        pts = {"N1": (x0, y0 + 120), "N2": (x0, y0), "N3": (x0 + 180, y0), "N4": (x0 + 180, y0 + 120)}
        out = []
        for a, b, name in [("N1", "N2", "C1"), ("N2", "N3", "B1"), ("N4", "N3", "C2")]:
            (xa, ya), (xb, yb) = pts[a], pts[b]
            out.append(f'<line x1="{xa}" y1="{ya}" x2="{xb}" y2="{yb}" stroke="{INK}" stroke-width="4"/>')
            out.append(_text((xa + xb) / 2 + (10 if xa == xb else 0), (ya + yb) / 2 - (8 if ya == yb else 0), name, 11.5, BLUE,
                             anchor="start" if xa == xb else "middle"))
        for n in ("N1", "N4"):
            x, y = pts[n]
            out.append(f'<rect x="{x - 16}" y="{y}" width="32" height="8" fill="{INK}"/>')
        if extra:
            pts |= {"N5": (x0 + 240, y0 + 30), "N6": (x0 + 300, y0 + 30)}
            out.append(f'<line x1="{x0 + 240}" y1="{y0 + 30}" x2="{x0 + 300}" y2="{y0 + 30}" stroke="{RED}" stroke-width="4"/>')
            out.append(_text(x0 + 270, y0 + 22, "X1", 11.5, RED, anchor="middle"))
        for n, (x, y) in pts.items():
            out.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="#FFFFFF" stroke="{INK}" stroke-width="1.6"/>')
            right = n == "N6"
            out.append(_text(x + (9 if right else -9), y - 8, n, 11, GRAY, anchor="start" if right else "end"))
        return out

    def graph(x0, y0, extra):
        pts = {"N1": (x0, y0 + 110), "N2": (x0 + 40, y0 + 10), "N3": (x0 + 170, y0 + 10), "N4": (x0 + 210, y0 + 110)}
        out = []
        edges = [("N1", "N2", "C1"), ("N2", "N3", "B1"), ("N3", "N4", "C2")]
        if extra:
            pts |= {"N5": (x0 + 270, y0 + 30), "N6": (x0 + 330, y0 + 90)}
            edges.append(("N5", "N6", "X1"))
        for a, b, name in edges:
            (xa, ya), (xb, yb) = pts[a], pts[b]
            color = RED if name == "X1" else GRAY
            out.append(f'<line x1="{xa}" y1="{ya}" x2="{xb}" y2="{yb}" stroke="{color}" stroke-width="1.8"/>')
            out.append(_text((xa + xb) / 2 + 8, (ya + yb) / 2 - 6, name, 11, color))
        for n, (x, y) in pts.items():
            red = n in ("N5", "N6")
            out.append(f'<circle cx="{x}" cy="{y}" r="16" fill="{"#FADBD8" if red else GRAY_FILL}" '
                       f'stroke="{RED if red else GRAY}" stroke-width="1.6"/>')
            out.append(_text(x, y + 4, n, 11.5, INK, anchor="middle", mono=True))
        return out

    p += frame(60, 60, False) + graph(450, 60, False)
    p.append(_text(450, 200, "one part: nx.is_connected(g) is True", 12, BLUE, mono=True))
    p.append(f'<line x1="20" y1="222" x2="{w - 20}" y2="222" stroke="#C9CED3" stroke-width="1"/>')
    p.append(_text(20, 246, "A model with one member that touches nothing", 13, INK, bold=True))
    p += frame(60, 276, True) + graph(450, 276, True)
    p.append(_text(450, 416, "two parts: nx.number_connected_components(g) is 2", 12, RED, mono=True))
    return _svg(w, h, "F4.3 A frame as a graph: the portal frame, and a model with a member that is not connected", p)


# ---- F4.4 a floor as a graph ------------------------------------------------------------------
def f4_4_floor_as_graph(off_center: bool) -> str:
    elements, edges, loads = floor_bay_E6b() if off_center else floor_bay_E6()
    carries = takedown(elements, edges, loads)
    x2 = 2.0 if off_center else 3.0
    w, h = 880, 440
    p = [_text(20, 24, "The framing plan" + (" (E6b, B2 off center)" if off_center else " (E6)"), 13, INK, bold=True),
         _text(330, 24, 'The load path as a graph: an arrow means "is supported by"', 13, INK, bold=True)]
    # plan: x across 6 m (the girders), y along 8 m (the beams)
    ox, oy, s = 50, 70, 34
    X = lambda x: ox + x * s
    Y = lambda y: oy + (8 - y) * s
    panel_fill = {False: GRAY_FILL, True: "#D5DADF"}
    for name, xa, xb, storage in (("S1", 0, x2, False), ("S2", x2, 6, off_center)):
        p.append(f'<rect x="{X(xa)}" y="{Y(8)}" width="{(xb - xa) * s}" height="{8 * s}" fill="{panel_fill[storage]}"/>')
        p.append(_text(X((xa + xb) / 2), Y(4) - 4, name, 13, INK, anchor="middle", bold=True))
        p.append(_text(X((xa + xb) / 2), Y(4) + 13, f"{loads[name]:g} kPa", 11, BLUE, anchor="middle"))
        if off_center:
            p.append(_text(X((xa + xb) / 2), Y(4) + 28, "storage" if storage else "office", 10.5, GRAY, anchor="middle", italic=True))
    for name, x in (("B1", 0), ("B2", x2), ("B3", 6)):
        p.append(f'<line x1="{X(x)}" y1="{Y(0)}" x2="{X(x)}" y2="{Y(8)}" stroke="{INK}" stroke-width="3"/>')
        p.append(_text(X(x) + 6, Y(6.6), name, 11.5, INK))
    for name, y in (("G1", 0), ("G2", 8)):
        p.append(f'<line x1="{X(0)}" y1="{Y(y)}" x2="{X(6)}" y2="{Y(y)}" stroke="{INK}" stroke-width="5"/>')
        p.append(_text(X(4.6), Y(y) + (18 if y == 0 else -9), name, 11.5, INK))
    for name, x, y in (("C1", 0, 0), ("C2", 6, 0), ("C3", 0, 8), ("C4", 6, 8)):
        p.append(f'<rect x="{X(x) - 7}" y="{Y(y) - 7}" width="14" height="14" fill="{INK}"/>')
        p.append(_text(X(x) + (-12 if x == 0 else 12), Y(y) + (20 if y == 0 else -10), name, 11.5, INK,
                       anchor="end" if x == 0 else "start"))
    p.append(_text(X(x2 / 2), Y(0) + 34, f"{x2:g} m", 11, GRAY, anchor="middle"))
    p.append(_text(X((x2 + 6) / 2), Y(0) + 34, f"{6 - x2:g} m", 11, GRAY, anchor="middle"))
    p.append(_text(X(0) - 30, Y(4), "8 m", 11, GRAY, anchor="middle"))
    # graph
    gx = 330
    pos = {"S1": (gx + 170, 70), "S2": (gx + 350, 70), "B1": (gx + 70, 165), "B2": (gx + 260, 165), "B3": (gx + 450, 165),
           "G1": (gx + 195, 265), "G2": (gx + 325, 265),
           "C1": (gx + 60, 375), "C3": (gx + 190, 375), "C2": (gx + 330, 375), "C4": (gx + 460, 375)}
    bw, bh = 86, 44
    for e in edges:
        (xa, ya), (xb, yb) = pos[e.supported], pos[e.by]
        p.append(f'<line x1="{xa}" y1="{ya + bh / 2}" x2="{xb}" y2="{yb - bh / 2 - 2}" stroke="{GRAY}" stroke-width="1.4" '
                 f'marker-end="url(#tip)"/>')
        if e.at_m is not None:
            p.append(f'<rect x="{(xa + xb) / 2 - 22}" y="{(ya + yb) / 2 - 11}" width="44" height="17" fill="#FFFFFF"/>')
            p.append(_text((xa + xb) / 2, (ya + yb) / 2 + 2, f"at {e.at_m:g} m", 10.5, GRAY, anchor="middle"))
    for name, (x, y) in pos.items():
        p.append(f'<rect x="{x - bw / 2}" y="{y - bh / 2}" width="{bw}" height="{bh}" fill="{GRAY_FILL}" stroke="{GRAY}" stroke-width="1.4"/>')
        p.append(_text(x, y - 4, name, 12.5, INK, anchor="middle", bold=True, mono=True))
        p.append(_text(x, y + 14, f"{carries[name]:.1f} kN", 11.5, BLUE, anchor="middle"))
    p.append(_text(gx + 20, h - 14, "Names and arrows: read from the text by the model.  Numbers in blue: computed by code (takedown).", 11.5, GRAY))
    return _svg(w, h, "F4.4 A floor as a graph: the framing plan and its load path, with the loads after the takedown", p)


# ---- F4.5 generate, check, return the error -----------------------------------------------------
def f4_5_generate_check(full: bool) -> Flow:
    f = Flow(dx=200, dy=124, title="F4.5 Generate, check, return the error")
    f.data("request", "request", 0, 0, sub="str", w=110)
    f.llm("gen", "generate", 1, 0, sub="schema in, object out", w=164)
    f.decision("check", "passes the\nchecks?", 2.15, 0, who="code", w=160, h=92)
    f.code("use", "use the object", 3.3, 0, sub="solve, compute, draw", w=160)
    f.edge("request", "gen"); f.edge("gen", "check"); f.edge("check", "use", "yes")
    if full:
        f.stop("stop", "show the person\nthe last error", 2.15, 1.08, w=160)
        f.edge("check", "stop", "no, rounds used up", sides="bt", label_dy=4)
        f.loop("check", "gen", "no: send the exact error text back (at most 2 rounds)", via="top", offset=34)
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f4_1_five_places(False).save(OUT / "F4_1a.svg", pad_bottom=36)
    f4_1_five_places(True).save(OUT / "F4_1.svg", pad_bottom=36, pad_top=92)
    f4_2a_decision_line().save(OUT / "F4_2a.svg")
    (OUT / "F4_3.svg").write_text(f4_3_frame_as_graph(), encoding="utf-8", newline="\n")
    (OUT / "F4_4a.svg").write_text(f4_4_floor_as_graph(False), encoding="utf-8", newline="\n")
    (OUT / "F4_4.svg").write_text(f4_4_floor_as_graph(True), encoding="utf-8", newline="\n")
    f4_5_generate_check(False).save(OUT / "F4_5a.svg")
    f4_5_generate_check(True).save(OUT / "F4_5.svg", pad_top=30)
    print("wrote", sorted(p.name for p in OUT.glob("F4_*")))
