"""Draw the figures of Chapter 4 (Session 6) into figures/. Run by hand after a change:
    python make_figures.py
"""
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cekit.evals import pass_rate_interval
from cekit.flow import (BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, MONO, ORANGE, ORANGE_FILL, RED, Flow)

OUT = Path(__file__).parent / "figures"


def f6_1_pipeline(full: bool = True) -> Flow:
    """The E1 pipeline: five steps, the data on the arrows, and under each step what can go wrong."""
    f = Flow(dx=196, title="F6.1 The E1 pipeline: read, compute the line loads, select and check, word the note, check its numbers")
    x0 = 0.72
    f.data("email", "email", 0, 0, sub="str", w=78, h=50)
    f.llm("read", "read the\nstated inputs", x0, 0, w=132)
    f.code("loads", "compute the\nline loads", x0 + 1, 0, w=132)
    f.code("design", "select and\ncheck", x0 + 2, 0, w=132)
    f.llm("word", "word the\nnote", x0 + 3, 0, w=132)
    f.code("check", "check the\nnote's numbers", x0 + 4, 0, w=132)
    f.data("note", "checked\nnote", x0 + 4.8, 0, sub="str", w=82, h=56)
    f.edge("email", "read")
    f.edge("read", "loads", "BeamRequest", label_dy=-40)
    f.edge("loads", "design", "LineLoads", label_dy=-40)
    f.edge("design", "word", "BeamCheck", label_dy=-40)
    f.edge("word", "check", "draft note", label_dy=-40)
    f.edge("check", "note")
    if full:
        under = [("a wrong value or unit", "validation; the test set"),
                 ("a wrong formula", "unit tests, once"),
                 ("a shape outside the scope", "ScopeError: skipped, listed"),
                 ("a digit, an unknown slot", "the slot check"),
                 ("a number equal to another\nvalue by chance", "a person reads the note")]
        for k, (wrong, caught) in enumerate(under):
            col = x0 + k
            f.note("can go wrong:", col, 0.50, color=RED, size=10.5, bold=True)
            f.note(wrong, col, 0.72 if "\n" in wrong else 0.66, color=INK, size=11)
            f.note("caught by:", col, 0.98, color=GRAY, size=10.5, bold=True)
            f.note(caught, col, 1.13, color=INK, size=11)
    return f


def f6_2_routing(full: bool = True) -> Flow:
    f = Flow(dx=215, dy=78, title="F6.2 Routing: one model call classifies the request, code calls the matching function")
    f.data("req", "request", 0, 1.5, sub="str", w=84, h=50)
    f.llm("classify", "classify the\nrequest", 0.72, 1.5, w=132)
    f.decision("which", "which kind?", 1.62, 1.5, who="llm", w=140, h=84)
    f.code("steel", "steel beam pipeline", 3.0, 0, w=176, h=50)
    f.code("concrete", "concrete beam pipeline", 3.0, 1, w=176, h=50)
    f.edge("req", "classify"); f.edge("classify", "which")
    f.edge("which", "steel", "steel_beam", sides="rl")
    f.edge("which", "concrete", "concrete_beam", sides="rl", label_dy=-10)
    if full:
        f.code("column", "column check", 3.0, 2, w=176, h=50)
        f.code("frame", "frame analysis", 3.0, 3, w=176, h=50)
        f.stop("out", "out of scope:\nreturn a message", 1.62, 3.25, w=150, h=58)
        f.edge("which", "column", "column", sides="rl", label_dy=17)
        f.edge("which", "frame", "frame_analysis", sides="rl", label_dy=14)
        f.edge("which", "out", "not_supported", sides="bt", color=RED, label_dy=4)
    return f


def f6_3_generate_check_revise() -> Flow:
    f = Flow(dx=205, dy=120, title="F6.3 Generate, check, revise: at most 2 rounds")
    f.llm("gen", "generate", 0, 0, sub="a draft", w=130)
    f.code("check", "check", 1, 0, sub="in code", w=130)
    f.decision("ok", "passes?", 2, 0, who="code", w=130, h=80)
    f.data("done", "accepted", 3, 0, w=110, h=50)
    f.stop("stop", "stopped: report\nthe failed check", 2, 1.05, w=150, h=58)
    f.edge("gen", "check", "draft"); f.edge("check", "ok")
    f.edge("ok", "done", "yes")
    f.edge("ok", "stop", "no, and round 2 is used", sides="bt", color=RED, label_dy=4)
    f.loop("ok", "gen", "no: the error text goes back (at most 2 rounds)", via="top", offset=42)
    x, y = f._center(f.nodes["ok"])               # the decision's tag again, with a white halo over the arrow
    f.note("Python decides", x, y - 80 / 2 - 5, color=BLUE, size=9.5, px=True, bold=True)
    return f


def _t(x, y, s, size=12, color=INK, mono=False, bold=False, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}"{" font-weight=\"bold\"" if bold else ""}>{escape(s)}</text>')


def _who(x, y, kind, label):
    stroke, fill, tag, rx = (ORANGE, ORANGE_FILL, "LLM", 12) if kind == "llm" else (BLUE, BLUE_FILL, "Python", 0)
    return (f'<rect x="{x}" y="{y}" width="250" height="34" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
            + _t(x + 243, y + 12, tag, 9.5, stroke, bold=True, anchor="end") + _t(x + 10, y + 22, label, 12))


def f6_4_three_designs() -> str:
    cols = [("A. A template", "fixed words, no model call", "code", "code",
             ["Nothing to check: every", "character comes from code."], "The baseline: the same words every time."),
            ("B. The model writes around slots", "sentences with {Mr_kNm} in them", "llm", "code",
             ["Every slot name exists.", "No digit outside a slot."], "The model types no digit."),
            ("C. The model writes freely", "any wording, any language", "llm", "llm",
             ["Code reads every number back", "and matches it to a computed value."], "One revision, then stop.")]
    w, h, cw = 900, 330, 285
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F6.4 Three report designs: who writes the words, who writes the numbers, and the check</title>'
             f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
             _t(15, 22, "fixed", 11, GRAY, bold=True), _t(w - 15, 22, "free", 11, GRAY, bold=True, anchor="end"),
             f'<path d="M 55,18 L {w - 50},18" stroke="{GRAY}" stroke-width="1.2" marker-end="url(#a)"/>'
             f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
             f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{GRAY}"/></marker></defs>']
    for i, (title, sub, words, numbers, check, last) in enumerate(cols):
        x = 12 + i * (cw + 10)
        parts.append(f'<rect x="{x}" y="34" width="{cw}" height="{h - 44}" rx="8" fill="#FFFFFF" stroke="{GRAY}" stroke-width="1.3"/>')
        parts += [_t(x + 14, 58, title, 14, INK, bold=True), _t(x + 14, 76, sub, 11.5, GRAY, mono=(i == 1)),
                  _t(x + 14, 102, "The words", 11, GRAY, bold=True),
                  _who(x + 14, 108, words, "written by the model" if words == "llm" else "written by code"),
                  _t(x + 14, 166, "The numbers", 11, GRAY, bold=True),
                  _who(x + 14, 172, numbers, "typed by the model" if numbers == "llm" else "supplied by code"),
                  _t(x + 14, 232, "The check, in code", 11, GRAY, bold=True)]
        parts += [_t(x + 14, 251 + 17 * k, line, 12) for k, line in enumerate(check)]
        parts.append(_t(x + 14, 304, last, 11.5, GRAY))
    parts.append("</svg>\n")
    return "\n".join(parts)


def f6_5_intervals():
    rows = [(10, 10), (18, 20), (20, 20), (45, 50), (95, 100)]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for y, (k, n) in enumerate(reversed(rows)):
        low, high = pass_rate_interval(k, n)
        ax.barh(y, (high - low) * 100, left=low * 100, height=0.42, color=BLUE)
        ax.plot([k / n * 100], [y], "o", color="white", markeredgecolor=INK, markersize=6, zorder=3)
        ax.text(low * 100 - 1.2, y, f"{low:.0%}", va="center", ha="right", fontsize=9.5)
        ax.text(high * 100 + 2.2, y, f"{high:.0%}", va="center", ha="left", fontsize=9.5)
    ax.set_yticks(range(len(rows)), [f"{k} of {n}" for k, n in reversed(rows)])
    ax.set_xlim(0, 110); ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("pass rate, percent: the observed rate (circle) and its 95 percent interval (bar)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "F6_5.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f6_1_pipeline(False).save(OUT / "F6_1a.svg", pad_top=14)
    f6_1_pipeline(True).save(OUT / "F6_1.svg", pad_top=14, pad_bottom=92)
    f6_2_routing(False).save(OUT / "F6_2a.svg", pad_top=8)
    f6_2_routing(True).save(OUT / "F6_2.svg", pad_top=8)
    f6_3_generate_check_revise().save(OUT / "F6_3.svg", pad_top=30)
    (OUT / "F6_4.svg").write_text(f6_4_three_designs(), encoding="utf-8", newline="\n")
    f6_5_intervals()
    print("wrote", sorted(p.name for p in OUT.glob("*")))
