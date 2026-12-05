"""Draw the figures of notebook 8a (Session 11) into figures/. Run by hand after a change:  python make_figures_8a.py

F11.1 comes in two stages (retrieve; then answer and check). F11.2 is the reference graph around the
clause that retrieval found for the question about the sign at the stairs; its edges are the ones that
`cekit.guide.clause_references` finds in the guide, and a check below keeps the drawing and the guide in
step. F11.3 is a chart of counts that the notebook computes, so the notebook draws it.
"""
from html import escape
from pathlib import Path

from cekit.flow import BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, MONO, RED, Flow
from cekit.guide import clause_references, load_clauses

OUT = Path(__file__).parent / "figures"


class _Flow(Flow):
    """Flow with one more kind: a call to the embedding model, drawn as a model call with its own tag."""

    def embed(self, id, text, col, row, sub="", w=150, h=62):
        return self._add(id, "embed", text, col, row, w, h, sub)

    def _node_svg(self, n):
        if n.kind != "embed":
            return super()._node_svg(n)
        n.kind = "llm"
        try:
            return super()._node_svg(n).replace(">LLM</text>", ">embedding model</text>", 1)
        finally:
            n.kind = "embed"


def f11_1(full: bool) -> Flow:
    """Retrieve, then answer. Stage 1: the clauses and the question become embeddings and code ranks them.
    Stage 2 adds the model call, the structured answer, and the grounding check in code."""
    f = _Flow(dx=215, dy=118, title="F11.1 Retrieve, then answer")
    f.data("guide", "the guide", 0, 0, sub="str", w=120)
    f.code("cut", "cut into clauses", 1, 0, sub="load_clauses()", w=150)
    f.embed("embed", "embed each clause\nonce, save", 2, 0, sub="embed_content", w=160, h=66)
    f.data("table", "embeddings table", 3, 0, sub="50 x 768 floats", w=150)
    f.data("question", "the question", 0, 1, sub="str", w=120)
    f.embed("qembed", "embed the\nquestion", 2, 1, sub="768 floats", w=160, h=66)
    f.code("rank", "cosine similarity,\ntake the top 5", 3, 1, sub="numpy", w=150, h=66)
    f.edge("guide", "cut")
    f.edge("cut", "embed", "50")
    f.edge("embed", "table")
    f.edge("question", "qembed")
    f.edge("qembed", "rank")
    f.edge("table", "rank", sides="bt")
    if not full:
        return f
    f.data("top", "the question and\nthe top clauses", 4, 1, sub="str", w=150, h=62)
    f.llm("answer", "answer only from\nthese clauses", 4, 2, sub="Answer", w=160, h=66)
    f.decision("check", "every clause cited\nwas sent? every\nnumber in it?", 2.55, 2, who="code", w=200, h=104)
    f.plain("ok", "the answer, its\nclauses, found", 1.0, 2, w=150, h=62)
    f.stop("stop", "not supported by\nthe provided text", 1.0, 3, w=160, h=62)
    f.edge("rank", "top")
    f.edge("top", "answer", sides="bt")
    f.edge("answer", "check", "Answer")
    f.edge("check", "ok", "yes")
    f.elbow("check", "stop", "no", sides="br")
    return f


# ---- F11.2 the reference graph -----------------------------------------------------------
NODES = {  # id: (label, x, y, role)  role: found | added | other
    "3.8": ("3.8 Posting of floor loads", 130, 170, "found"),
    "3.1": ("Table 3.1 Uses and live loads", 420, 80, "added"),
    "3.2": ("3.2 Choosing a row of Table 3.1", 420, 260, "added"),
    "4.3": ("4.3 Deflection of storage\nmezzanine members", 720, 80, "other"),
    "4.2": ("4.2 Deflection of\nfloor members", 720, 260, "other"),
    "4.5": ("4.5 Members that carry\ntwo kinds of floor", 1000, 170, "other"),
    "5.3": ("5.3 Camber", 1000, 330, "other"),
}
W, H = 220, 58


def _edges() -> list[tuple[str, str]]:
    clauses = {c["id"]: c for c in load_clauses()}
    return [(a, b) for a in NODES for b in clause_references(clauses[a]) if b in NODES]


def _port(a: str, b: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """The two points where the straight line between the two box centers leaves box a and enters box b."""
    (xa, ya), (xb, yb) = NODES[a][1:3], NODES[b][1:3]

    def exit_point(x0, y0, x1, y1):
        dx, dy = x1 - x0, y1 - y0
        t = min(abs((W / 2) / dx) if dx else 1e9, abs((H / 2) / dy) if dy else 1e9)
        return x0 + dx * t, y0 + dy * t
    return exit_point(xa, ya, xb, yb), exit_point(xb, yb, xa, ya)


def f11_2() -> str:
    width, height = 1150, 440
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
             f'role="img"><title>F11.2 Clauses that refer to clauses</title><defs><marker id="arrow" viewBox="0 0 10 10" '
             f'refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" '
             f'fill="{INK}"/></marker></defs><rect width="{width}" height="{height}" fill="#FFFFFF"/>']
    edges = _edges()
    total = sum(len(clause_references(c)) for c in load_clauses())
    for a, b in edges:
        (x1, y1), (x2, y2) = _port(a, b)
        shift = (6 if a < b else -6) if (b, a) in edges else 0     # two arrows between one pair: side by side
        parts.append(f'<path d="M {x1 + shift:.1f},{y1:.1f} L {x2 + shift:.1f},{y2:.1f}" stroke="{INK}" stroke-width="1.5" '
                     f'fill="none" marker-end="url(#arrow)"/>')
    for node, (label, x, y, role) in NODES.items():
        stroke = BLUE if role != "other" else GRAY
        fill = BLUE_FILL if role == "found" else "#FFFFFF" if role == "added" else GRAY_FILL
        width_ = 3.2 if role == "found" else 2 if role == "added" else 1.4
        dash = ' stroke-dasharray="7 4"' if role == "added" else ""
        parts.append(f'<rect x="{x - W / 2}" y="{y - H / 2}" width="{W}" height="{H}" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="{width_}"{dash}/>')
        lines = label.split("\n")
        for i, line in enumerate(lines):
            ty = y + 5 - (len(lines) - 1) * 8 + i * 16
            parts.append(f'<text x="{x}" y="{ty}" text-anchor="middle" font-family="{FONT}" font-size="13" fill="{INK}">'
                         f'{escape(line)}</text>')
    tag = lambda x, y, s, c=BLUE: (f'<text x="{x}" y="{y}" text-anchor="middle" font-family="{FONT}" font-size="11.5" '
                                   f'font-weight="bold" fill="{c}">{escape(s)}</text>')
    parts.append(tag(130, 128, "found by retrieval"))
    parts.append(tag(420, 38, "added: one step out"))
    parts.append(tag(420, 308, "added: one step out"))
    parts.append(f'<text x="720" y="345" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{GRAY}" '
                 f'font-style="italic">an arrow means "refers to"</text>')
    legend_y = 400
    parts.append(f'<text x="20" y="{legend_y}" font-family="{FONT}" font-size="12" fill="{INK}">Built by code: a regular '
                 f'expression finds "clause 4.2" and "Table 3.1" in the text of each clause. '
                 f'{len(edges)} of the guide\'s {total} references are drawn here.</text>')
    parts.append(f'<text x="20" y="{legend_y + 20}" font-family="{MONO}" font-size="11" fill="{GRAY}">'
                 f'refers_to = {{c["id"]: clause_references(c) for c in clauses}}</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f11_1(False).save(OUT / "F11_1a.svg")
    f11_1(True).save(OUT / "F11_1.svg")
    (OUT / "F11_2.svg").write_text(f11_2(), encoding="utf-8", newline="\n")
    edges = _edges()
    assert ("3.8", "3.1") in edges and ("3.8", "3.2") in edges and ("5.3", "4.2") in edges
    print("wrote F11_1a.svg, F11_1.svg, F11_2.svg;", len(edges), "edges in F11.2")
