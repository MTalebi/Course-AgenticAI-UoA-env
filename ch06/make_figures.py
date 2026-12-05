"""Draw the figures of Chapter 6 (Session 9) into figures/. Run by hand after a change:
    python make_figures.py

F9.3 carries counts of calls and characters. They are computed here from the
frame server's own tools (no model), and the notebook asserts the same values.
"""
from html import escape
from pathlib import Path

from cekit.flow import (BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, MONO, ORANGE, ORANGE_FILL, RED,
                        RED_FILL, Flow)

OUT = Path(__file__).parent / "figures"


def _text(x, y, s, size=12, color=INK, mono=False, bold=False, anchor="start", italic=False):
    return (f'<text x="{x}" y="{y}" font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}"{" font-weight=\"bold\"" if bold else ""}'
            f'{" font-style=\"italic\"" if italic else ""}>{escape(s)}</text>')


def _box(x, y, w, h, kind, lines, sub=""):
    """One box in the course grammar at pixel position (x, y): 'llm', 'code', 'data', 'plain', 'stop'."""
    stroke, fill, tag, rx = {"llm": (ORANGE, ORANGE_FILL, "LLM", 14), "code": (BLUE, BLUE_FILL, "Python", 0),
                             "data": (GRAY, GRAY_FILL, "", 0), "plain": (GRAY, "#FFFFFF", "", 0),
                             "stop": (RED, RED_FILL, "STOP", 0)}[kind]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>']
    if kind == "stop":
        out.append(f'<rect x="{x + 4}" y="{y + 4}" width="{w - 8}" height="{h - 8}" fill="none" stroke="{stroke}" stroke-width="1"/>')
    if tag:
        out.append(_text(x + w - 7, y + 12, tag, 9.5, stroke, bold=True, anchor="end"))
    n = len(lines) + (1 if sub else 0)
    ty = y + h / 2 - (n - 1) * 7.5 + 4 + (4 if tag else 0)
    for line in lines:
        out.append(_text(x + w / 2, f"{ty:.1f}", line, 12.5, INK, anchor="middle"))
        ty += 15
    if sub:
        out.append(_text(x + w / 2, f"{ty:.1f}", sub, 10.5, GRAY, mono=True, anchor="middle"))
    return "\n".join(out)


def _arrow(x1, y1, x2, y2, label="", color=INK, dy=-7):
    out = [f'<path d="M {x1},{y1} L {x2},{y2}" fill="none" stroke="{color}" stroke-width="1.6" marker-end="url(#a)"/>']
    if label:
        out.append(_text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, 11, color, mono=True, anchor="middle"))
    return "\n".join(out)


def _svg(w, h, title, parts):
    defs = (f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
            f'<title>{escape(title)}</title>{defs}<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
            + "\n".join(parts) + "\n</svg>\n")


# ---- F9.1 -------------------------------------------------------------------------
PROGRAMS = [("an analysis package", "today: PyNite", "its programming interface"),
            ("a solver run from", "the command line", "input and output files"),
            ("a design spreadsheet", "", "cells read and written"),
            ("a research code", "in Python or MATLAB", "its functions")]


def f9_1_where(full: bool = True) -> str:
    rows = PROGRAMS if full else PROGRAMS[:1]
    h = 40 + 92 * len(rows) + 30
    mid = 40 + 92 * len(rows) / 2
    parts = [_box(20, mid - 36, 140, 72, "llm", ["an agent", "(the model decides)"])]
    for k, (name, second, door) in enumerate(rows):
        y = 40 + 92 * k
        parts.append(_arrow(160, mid, 250, y + 31))
        parts.append(_box(252, y, 150, 62, "code", ["adapter"], "open, change, run, read"))
        parts.append(_arrow(402, y + 31, 588, y + 31, door))
        parts.append(_box(590, y, 190, 62, "plain", [name] + ([second] if second else [])))
    parts.append(_text(90, mid + 56, "calls plain functions", 11.5, GRAY, anchor="middle", italic=True))
    parts.append(_text(325, 24, "a thin layer of your Python", 11.5, BLUE, anchor="middle", bold=True))
    parts.append(_text(685, 24, "existing, trusted software", 11.5, GRAY, anchor="middle", bold=True))
    parts.append(_text(495, h - 12, "the door: what the program itself offers", 11.5, GRAY, anchor="middle", italic=True))
    return _svg(800, h, "F9.1 Where the engineering lives: four kinds of existing software, the door of each, "
                        "and an adapter in front of each", parts)


# ---- F9.2 -------------------------------------------------------------------------
def f9_2_host(full: bool = True) -> str:
    servers = [("tool server", "frame tools", "PyNite", "a frame solver")]
    if full:
        servers.append(("tool server", "design tables", "a spreadsheet", "section tables"))
    h = 70 + 110 * len(servers) + 20
    mid = 70 + 110 * len(servers) / 2 - 24
    parts = [f'<rect x="14" y="36" width="392" height="{h - 50}" rx="10" fill="#FFFFFF" stroke="{GRAY}" stroke-width="1.4" stroke-dasharray="7 4"/>',
             _text(26, 56, "host: the AI application (your loop, a coding agent, a chat program)", 11.5, GRAY, bold=True),
             _box(30, mid, 150, 66, "llm", ["the model"], "asks for a tool")]
    for k, (name, what, program, sub) in enumerate(servers):
        y = 70 + 110 * k
        parts.append(_arrow(180, mid + 33, 248, y + 31))
        parts.append(_box(250, y, 140, 62, "code", [f"client {k + 1}"], "one per server"))
        parts.append(_arrow(390, y + 21, 508, y + 21, "tools/list"))
        parts.append(_arrow(390, y + 43, 508, y + 43, "tools/call", dy=16))
        parts.append(_box(510, y, 150, 62, "code", [name], what))
        parts.append(_arrow(660, y + 31, 718, y + 31))
        parts.append(_box(720, y, 150, 62, "plain", [program], sub))
    parts.append(_text(585, 56, "servers", 11.5, BLUE, anchor="middle", bold=True))
    parts.append(_text(795, 56, "existing programs", 11.5, GRAY, anchor="middle", bold=True))
    return _svg(890, h, "F9.2 Host, clients, servers: the host holds the model and one client per server; "
                        "each server stands in front of an existing program", parts)


# ---- F9.3 -------------------------------------------------------------------------
def exchange_counts() -> dict:
    """Calls and characters of the two builds of the five-bay frame (no model, no analysis)."""
    from ch06_helpers import context_sizes, sizes_of
    from cekit.server.exchange import FIVE_BY_FOUR, coarse_calls, fine_calls, local_caller

    call = local_caller("course")
    slow = sizes_of(call, fine_calls(FIVE_BY_FOUR, "slow"))
    fast = sizes_of(call, coarse_calls(FIVE_BY_FOUR, "fast"))
    return {"slow_calls": len(slow), "fast_calls": len(fast),
            "slow_context": context_sizes(slow), "fast_context": context_sizes(fast)}


def f9_3_eighty_or_one(c: dict) -> str:
    w, h = 900, 400
    shown = ["create_model", "add_node N00", "add_node N01", "add_node N02", "...", "add_member C01", "...",
             "set_support N00", "...", "add_load B54"]
    at = [0, 1, 2, 3, None, 31, None, 75, None, c["slow_calls"] - 1]
    biggest = c["slow_context"][-1]
    parts = [_text(20, 26, f"One item per call: {c['slow_calls']} tool calls", 14, INK, bold=True),
             _text(20, 44, "each call is one more model call, and it is sent everything before it", 11.5, GRAY)]
    for k, (name, i) in enumerate(zip(shown, at)):
        y = 58 + k * 28
        if i is None:
            parts.append(_text(95, y + 15, "...", 14, GRAY, anchor="middle"))
            continue
        parts.append(f'<rect x="20" y="{y}" width="150" height="22" fill="{BLUE_FILL}" stroke="{BLUE}" stroke-width="1.2"/>')
        parts.append(_text(28, y + 15, name, 11, INK, mono=True))
        bar = 4 + 250 * c["slow_context"][i] / biggest
        parts.append(f'<rect x="184" y="{y + 3}" width="{bar:.0f}" height="16" fill="{GRAY_FILL}" stroke="{GRAY}" stroke-width="1"/>')
        parts.append(_text(184 + bar + 6, y + 15, f"{c['slow_context'][i]:,}", 10.5, GRAY))
    parts.append(_text(184, 58 + len(shown) * 28 + 12, "context sent with this call, characters", 11, GRAY, italic=True))
    parts.append(_text(20, 378, f"Sent in total over {len(c['slow_context'])} model calls: {sum(c['slow_context']):,} characters",
                       12.5, INK, bold=True))
    x = 560
    parts.append(f'<path d="M 530,16 L 530,{h - 12}" stroke="{GRAY}" stroke-width="1" stroke-dasharray="5 4"/>')
    parts.append(_text(x, 26, "One coarse tool: 1 tool call", 14, INK, bold=True))
    parts.append(_text(x, 44, "the model supplies nine values; code builds the frame", 11.5, GRAY))
    parts.append(_box(x, 70, 300, 62, "llm", ["create_frame"], "bays=5, stories=4, ... (9 values)"))
    parts.append(_arrow(x + 150, 132, x + 150, 168))
    parts.append(_box(x, 170, 300, 62, "code", ["make_frame"], "30 nodes, 44 members, 6 supports"))
    parts.append(_arrow(x + 150, 232, x + 150, 268))
    parts.append(_box(x, 270, 300, 54, "data", ["read-back"], "revision 1"))
    parts.append(_text(x, 378, f"Sent in total over {len(c['fast_context'])} model calls: {sum(c['fast_context']):,} characters",
                       12.5, INK, bold=True))
    return _svg(w, h, "F9.3 Eighty calls or one: building a frame one item per call against one call of a coarse "
                      "tool, with the context that each way sends", parts)


# ---- F9.4 -------------------------------------------------------------------------
def f9_4_echo(full: bool = True) -> str:
    h = 330 if full else 150
    parts = [_text(20, 24, "An echo", 14, INK, bold=True),
             _box(20, 44, 190, 62, "data", ["request"], "set B1 to W410x46"),
             _arrow(210, 75, 268, 75),
             _box(270, 44, 170, 62, "code", ["tool repeats", "the request"]),
             _arrow(440, 75, 498, 75),
             _box(500, 44, 230, 62, "data", ["result"], '"section of B1 set to W410x46"'),
             _text(745, 70, "The same words back.", 12, RED), _text(745, 88, "Did the program accept it?", 12, RED)]
    if full:
        parts += [_text(20, 160, "Read-back", 14, INK, bold=True),
                  _box(20, 180, 190, 62, "data", ["request"], "B11 to W410x46, revision 1"),
                  _arrow(210, 211, 248, 211),
                  _box(250, 180, 140, 62, "code", ["change", "the program"]),
                  _arrow(390, 211, 428, 211),
                  _box(430, 180, 130, 62, "plain", ["the program"], "PyNite"),
                  _arrow(560, 211, 598, 211),
                  _box(600, 180, 140, 62, "code", ["read", "the program"]),
                  _arrow(670, 242, 670, 268),
                  _box(430, 270, 480, 46, "data", [], "B11 is now W410x46 (was W410x60); revision 2"),
                  _text(755, 206, "What the program", 12, BLUE), _text(755, 224, "now holds, and", 12, BLUE),
                  _text(755, 242, "the new revision.", 12, BLUE)]
    return _svg(930, h, "F9.4 Echo against read-back: a tool that repeats the request, and a tool that changes "
                        "the program, reads it, and returns what it read", parts)


# ---- F9.5 -------------------------------------------------------------------------
def f9_5_record() -> str:
    cells = [("Expected", "the intended change", ["intent:", "B11 -> W410x46", "at revision 1"], "data"),
             ("Observed", "read from the program", ["read_back.now:", "section W410x46", "revision 2"], "code"),
             ("Difference", "compared by code", ["none", "(or: what differs,", " or: refused)"], "code"),
             ("Next action", "continue, correct, or stop", ["run_analysis", "expected_revision=2", ""], "llm")]
    parts = []
    for k, (name, what, lines, kind) in enumerate(cells):
        x = 20 + k * 220
        parts.append(_box(x, 20, 190, 62, kind if kind != "data" else "data", [name], what))
        if k < 3:
            parts.append(_arrow(x + 190, 51, x + 218, 51))
        parts.append(f'<rect x="{x}" y="98" width="190" height="66" fill="#FFFFFF" stroke="{GRAY}" stroke-width="1" stroke-dasharray="4 3"/>')
        for i, line in enumerate(lines):
            parts.append(_text(x + 10, 118 + i * 17, line, 11, INK, mono=True))
    parts.append(_text(20, 186, "Under each part: what fills it. Observed and difference come from the tool result, "
                                "not from the model's memory of what it did.", 11.5, GRAY, italic=True))
    return _svg(900, 200, "F9.5 The reflection record: expected, observed, difference, next action, each filled "
                          "from a tool result", parts)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "F9_1a.svg").write_text(f9_1_where(False), encoding="utf-8", newline="\n")
    (OUT / "F9_1.svg").write_text(f9_1_where(True), encoding="utf-8", newline="\n")
    (OUT / "F9_2a.svg").write_text(f9_2_host(False), encoding="utf-8", newline="\n")
    (OUT / "F9_2.svg").write_text(f9_2_host(True), encoding="utf-8", newline="\n")
    counts = exchange_counts()
    (OUT / "F9_3.svg").write_text(f9_3_eighty_or_one(counts), encoding="utf-8", newline="\n")
    (OUT / "F9_4a.svg").write_text(f9_4_echo(False), encoding="utf-8", newline="\n")
    (OUT / "F9_4.svg").write_text(f9_4_echo(True), encoding="utf-8", newline="\n")
    (OUT / "F9_5.svg").write_text(f9_5_record(), encoding="utf-8", newline="\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
    print({k: (v if isinstance(v, int) else (len(v), sum(v))) for k, v in counts.items()})
