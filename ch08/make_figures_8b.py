"""Draw the figures of notebook 8b (Session 12) into figures/. Run by hand after a change:

    python make_figures_8b.py

F12.1 and F12.3 are drawn from the graphs themselves: the script builds the graph of step A and the
graph of step B with the same builder calls as the notebook, reads the nodes and edges that LangGraph
reports (`graph.get_graph()`), and draws exactly those in the course grammar. The library's own picture
(`draw_mermaid_png`) sends the diagram to an outside web service, so it is not used. A conditional edge
is drawn as a diamond, the course's sign for a decision. The notebook asserts that its graphs have the
same edges as these drawings.

F12.2 and F12.4 are drawings of the graphs of Sections 12.3 and 12.5 (the script checks their edges
too). F12.5, F12.6, and F12.7 are diagrams. F6.1 and F7.3 are reused from their chapters.
"""
import re
from html import escape
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from cekit.flow import BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, ORANGE_FILL, RED, RED_FILL, Flow
from ch08b_helpers import BEAM_TOOLS

OUT = Path(__file__).parent / "figures"

# The edges each drawing shows: (source, target, conditional). The notebook asserts the same lists.
STEP_A_EDGES = [("__start__", "extract", False), ("design", "write_note", False),
                ("extract", "design", False), ("write_note", "__end__", False)]
STEP_B_EDGES = [("__start__", "call_model", False), ("call_model", "__end__", True),
                ("call_model", "tools", True), ("tools", "call_model", False)]


def edges_of(graph) -> list[tuple[str, str, bool]]:
    """The edges LangGraph reports for a compiled graph, sorted."""
    return sorted((e.source, e.target, bool(e.conditional)) for e in graph.get_graph().edges)


def step_a_graph():
    """The graph of step A (pattern P14), with node functions that are never run here."""
    class State(TypedDict):
        text: str
        request: dict
        result: dict
        note: str
        errors: list[str]

    builder = StateGraph(State)
    for name in ("extract", "design", "write_note"):
        builder.add_node(name, lambda state: {})
    builder.add_edge(START, "extract")
    builder.add_edge("extract", "design")
    builder.add_edge("design", "write_note")
    builder.add_edge("write_note", END)
    return builder.compile()


def step_b_graph():
    """The graph of step B (pattern P16): the model node, the tool node, one conditional edge."""
    builder = StateGraph(MessagesState)
    builder.add_node("call_model", lambda state: {"messages": [AIMessage("")]})
    builder.add_node("tools", ToolNode(BEAM_TOOLS))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    return builder.compile()


class _Flow(Flow):
    """Flow whose decision tags sit at the upper left of the diamond, so that an arrow can leave from the top."""

    def _node_svg(self, n):
        out = super()._node_svg(n)
        if not n.kind.startswith("decision"):
            return out
        x, y = self._center(n)
        return re.sub(r'<text x="[^"]+" y="[^"]+" text-anchor="middle"( font-family="[^"]+" font-size="9.5")',
                      f'<text x="{x - n.w * 0.27:.1f}" y="{y - n.h * 0.3:.1f}" text-anchor="end"\\1', out, count=1)


def end_box(f: Flow, id: str, text: str, col: float, row: float) -> None:
    f.plain(id, text, col, row, w=86, h=40)


def f12_1() -> Flow:
    """The pipeline of step A, drawn from the graph's own list of nodes and edges."""
    edges = edges_of(step_a_graph())
    assert edges == STEP_A_EDGES, edges
    f = Flow(dx=190, dy=110, title="F12.1 The pipeline as a graph (step A), drawn from graph.get_graph()")
    end_box(f, "__start__", "START", 0, 0)
    f.llm("extract", "extract", 1, 0, sub="read_request()", w=140)
    f.code("design", "design", 2, 0, sub="design_beam()", w=140)
    f.llm("write_note", "write_note", 3, 0, sub="word_note()", w=140)
    end_box(f, "__end__", "END", 4, 0)
    returns = {"extract": "request", "design": "result", "write_note": "note"}
    for source, target, _ in edges:
        f.edge(source, target, returns.get(source, ""))
    f.data("state", "the state: one dictionary for the run", 2, 1.15, sub="text, request, result, note, errors", w=430, h=56)
    for node in ("extract", "design", "write_note"):
        x = f._center(f.nodes[node])[0]
        f.parts.append(f'<path d="M {x:.1f},{f._port(f.nodes[node], "b")[1] + 2:.1f} V '
                       f'{f._port(f.nodes["state"], "t")[1] - 2:.1f}" stroke="{GRAY}" stroke-width="1.2" '
                       f'stroke-dasharray="3 4" fill="none"/>')
    f.note("Each node reads the state and returns only the fields it changes (above each arrow).", 2, 1.78,
           color=GRAY, size=11.5)
    return f


def f12_2() -> Flow:
    """The loop with a counter of Section 12.3: three labeled exits from one conditional edge."""
    f = _Flow(dx=195, dy=118, title="F12.2 A loop with a counter")
    f.data("result", "result", 0, 0.6, sub="dict, from design", w=120)
    f.llm("write_note", "write_note", 1, 0.6, sub="rounds + 1", w=140)
    f.code("check", "check_numbers", 2, 0.6, sub="check_numbers()", w=150)
    f.decision("after", "after_check", 3, 0.6, who="code", w=150, h=88)
    end_box(f, "end_ok", "END", 4.2, 0.6)
    f.stop("end_fail", "END", 3, 1.75, sub="errors kept: failed", w=150, h=56)
    f.edge("result", "write_note")
    f.edge("write_note", "check", "note")
    f.edge("check", "after", "errors")
    f.edge("after", "end_ok", "passed")
    f.loop("after", "write_note", "failed, round below 2: back with the errors", via="top", offset=34)
    f.edge("after", "end_fail", "", sides="bt")
    f.note("failed, limit reached", 3.08, 1.18, size=11.5, anchor="start")
    f.note("rounds is a field of the state. Without it the loop would stop only at the library's step limit.",
           2.1, 2.42, color=GRAY, size=11.5)
    return f


def f12_3() -> Flow:
    """The agent loop of step B, drawn from the graph: the conditional edge becomes one diamond."""
    edges = edges_of(step_b_graph())
    assert edges == STEP_B_EDGES, edges
    f = Flow(dx=185, dy=118, title="F12.3 The agent loop as a graph (step B), drawn from graph.get_graph()")
    end_box(f, "__start__", "START", 0, 0)
    f.llm("call_model", "call_model", 1, 0, sub="model.invoke(messages)", w=160)
    f.decision("cond", "a tool call\nin the reply?", 2.2, 0, who="code", w=150, h=92)
    f.code("tools", "tools", 2.2, 1.3, sub="ToolNode(tools)", w=150)
    end_box(f, "__end__", "END", 3.4, 0)
    f.data("messages", "the state: messages", 0.45, 1.3, sub="list; each node adds to it", w=200, h=56)
    for source, target, conditional in edges:
        if source == "call_model" and conditional:
            continue                                   # drawn through the diamond below
        if (source, target) == ("tools", "call_model"):
            f.elbow("tools", "call_model", "", sides="lb")
            f.note("results", 1.45, 1.22, size=11.5)
        else:
            f.edge(source, target)
    f.edge("call_model", "cond")
    f.edge("cond", "__end__", "no")
    f.edge("cond", "tools", "", sides="bt")
    f.note("yes", 2.26, 0.75, size=11.5, anchor="start")
    f.note("tools_condition", 2.16, 0.75, color=BLUE, size=10.5, mono=True, anchor="end")
    return f


def pause(f: Flow, x: float, y: float) -> None:
    """The pause marker: a red circle with two bars."""
    f.extra.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="13" fill="{RED_FILL}" stroke="{RED}" stroke-width="2"/>'
                   f'<rect x="{x - 6:.1f}" y="{y - 7:.1f}" width="4" height="14" fill="{RED}"/>'
                   f'<rect x="{x + 2:.1f}" y="{y - 7:.1f}" width="4" height="14" fill="{RED}"/>')


def f12_4() -> Flow:
    """The agent graph of step C: a planned stop before a tool that changes the model, three answers."""
    f = _Flow(dx=150, dy=108, title="F12.4 A planned stop before a tool that changes the model")
    end_box(f, "__start__", "START", 0, 0)
    f.llm("call_model", "call_model", 0, 1, sub="model.invoke(messages)", w=160)
    f.decision("after", "what does the\nreply ask for?", 1.75, 1, who="code", w=160, h=100)
    end_box(f, "__end__", "END", 1.75, 0)
    f.code("tools", "tools", 4.05, 1, sub="ToolNode: runs the call", w=170)
    f.person("approve", "approve", 1.75, 2.45, sub='interrupt("set B1 to W410x46?")', w=230)
    f.code("reject", "reject", 0, 2.45, sub="result: rejected", w=140)
    f.code("edit", "edit", 4.05, 2.45, sub="new arguments", w=140)
    f.edge("__start__", "call_model")
    f.edge("call_model", "after")
    f.edge("after", "__end__", "")
    f.note("no tool call", 1.8, 0.33, size=11.5, anchor="start")
    f.edge("after", "tools", "a tool that reads")
    f.edge("after", "approve", "", sides="bt")
    f.note("a tool that changes the model", 1.86, 1.62, size=11.5, anchor="start")
    ax, ay = f._center(f.nodes["after"])
    pause(f, ax, ay + 50 + 32)
    f.note("the run stops here; the state is saved", 1.86, 1.86, color=RED, size=11.5, anchor="start")
    f.edge("approve", "reject", "reject")
    f.edge("reject", "call_model", "", sides="tb")
    f.note("nothing changed", 0.08, 1.75, size=11.5, anchor="start")
    f.edge("approve", "edit", "edit")
    tx, ty = f._center(f.nodes["tools"])
    px, py = f._center(f.nodes["approve"])
    f._path([(px + 80, py - 31), (px + 80, py - 46), (tx - 40, py - 46), (tx - 40, ty + 31)], "approve",
            False, INK, -7, mid=1)
    f._path([(tx + 40, ty + 1.45 * 108 - 31), (tx + 40, ty + 31)], "", False, INK, -7)
    cx, cy = f._center(f.nodes["call_model"])
    top = cy - 1.45 * 108
    f._path([(tx, ty - 31), (tx, top), (cx + 60, top), (cx + 60, cy - 31)], "results go back to the model",
            False, INK, -7, mid=1)
    f.note("A checkpointer (InMemorySaver) saves the state after every node, under a thread_id.", 2.0, 3.15,
           color=GRAY, size=11.5)
    return f


def context_bar(f: Flow, node: str, segments: list[tuple[str, str]]) -> None:
    """A small bar inside an agent's box: what its context holds, one segment per kind of content."""
    x, y = f._center(f.nodes[node])
    widths = [5.6 * len(text) + 10 for text, _ in segments]
    x0, y0 = x - sum(widths) / 2, y + 22
    for (text, fill), w in zip(segments, widths):
        f.extra.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="17" fill="{fill}" '
                       f'stroke="{GRAY}" stroke-width="1"/><text x="{x0 + w / 2:.1f}" y="{y0 + 12.5:.1f}" '
                       f'text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="{INK}">{escape(text)}</text>')
        x0 += w


def hand_off(f: Flow, main: str, worker: str, side: int, down: str, up: str) -> None:
    """Two arrows between the main agent and a worker, each with the text that passes."""
    mx, my = f._center(f.nodes[main])
    wx, wy = f._center(f.nodes[worker])
    bottom, top = my + f.nodes[main].h / 2, wy - f.nodes[worker].h / 2
    y1, y2 = bottom + 22, bottom + 46
    f._path([(mx + side * 85, bottom), (mx + side * 85, y1), (wx + side * 28, y1), (wx + side * 28, top)], "", False, INK, -7)
    f._path([(wx - side * 28, top), (wx - side * 28, y2), (mx + side * 50, y2), (mx + side * 50, bottom)], "", False, GRAY, -7)
    mid = (y2 + top) / 2 + 3
    f.note(down, wx + side * 38, mid, size=11, anchor="end" if side < 0 else "start", px=True)
    f.note(up, wx - side * 38, mid, size=11, color=GRAY, anchor="start" if side < 0 else "end", px=True)


def f12_5() -> Flow:
    """A main agent with two worker agents as its tools; each with its own context; hand-offs as text."""
    f = Flow(dx=200, dy=128, title="F12.5 A main agent and its workers")
    f.data("request", "the request", 0, 0, sub="str", w=120)
    f.llm("main", "main agent", 1.4, 0, sub="tools: designer, reviewer", w=240, h=96)
    end_box(f, "answer", "answer", 2.75, 0)
    f.llm("designer", "designer agent", 0.6, 1.5, sub="its own create_agent", w=240, h=96)
    f.llm("reviewer", "reviewer agent", 2.2, 1.5, sub="answers with a Review form", w=240, h=96)
    f.code("tools", "set_bases, size_for_least_mass,\ncheck_design", 0.6, 2.75, sub="code changes the frame", w=230, h=66)
    f.data("frame", "the frame", 1.4, 3.6, sub="one model", w=120)
    f.code("inputs", "summary and picture", 2.2, 2.75, sub="written by code from the model", w=220)
    f.edge("request", "main")
    f.edge("main", "answer")
    hand_off(f, "main", "designer", -1, "only this passes:\nthe request in words", "only this passes:\nits last answer")
    hand_off(f, "main", "reviewer", 1, "only this passes:\nthe request in words", "only this passes:\nthe Review form")
    f.edge("designer", "tools", "", sides="bt")
    f.elbow("tools", "frame", "", sides="bl")
    f.elbow("frame", "inputs", "", sides="rb")
    f.edge("inputs", "reviewer", "", sides="tb")
    context_bar(f, "main", [("instructions", "#FFFFFF"), ("request", GRAY_FILL), ("two answers", ORANGE_FILL)])
    context_bar(f, "designer", [("instructions", "#FFFFFF"), ("request", GRAY_FILL), ("calls and results", BLUE_FILL)])
    context_bar(f, "reviewer", [("instructions", "#FFFFFF"), ("request", GRAY_FILL), ("summary", BLUE_FILL),
                                ("picture", BLUE_FILL)])
    f.note("The bar inside each agent is its own context. Nothing else is shared.", 1.4, 4.2, color=GRAY, size=11.5)
    return f


def f12_6() -> Flow:
    """Three loops around the same analysis and check; what proposes the next design differs."""
    f = Flow(dx=150, dy=112, title="F12.6 Three ways to size a structure, one analysis and check")
    columns = [(0.3, "a rule", f.code, "resizing rule", "ratio: lightest passing;\ndrift: I x drift / limit"),
               (2.3, "a population", f.code, "population search", "select, cross, mutate"),
               (4.3, "a model", f.llm, "agent", "reads the results,\nsets one group")]
    for col, heading, kind, name, sub in columns:
        f.note(heading, col, -0.42, bold=True, size=13.5)
        p, c, r = f"prop{col}", f"check{col}", f"res{col}"
        kind(p, name, col, 0.25, sub="", w=200, h=70)
        f.nodes[p].text = name + "\n" + sub
        f.code(c, "analyze and check", col, 1.45, sub="solve, check_frame", w=200)
        f.data(r, "results", col, 2.55, sub="ratios, drifts, mass", w=170)
        f.edge(p, c, "next design")
        f.edge(c, r)
        f.loop(r, p, "", via="left", offset=26)
    f.note("Each method: at most 200 analyses on frame E8. The least mass, 1619.1 kg, was found once by trying all "
           "40,000 designs.", 2.3, 3.25, color=GRAY, size=11.5)
    return f


LADDER = [   # name, three lines (method, check, measured table), sessions
    ("1. One call", ["structured output in a schema", "check: validation and range checks", "table: Phase 1, ten runs per item"], "Sessions 1 to 5"),
    ("2. A pipeline", ["model steps in an order you fixed", "check: every number checked by code", "table: Lab 6, 20 emails"], "Session 6"),
    ("3. An agent loop", ["the model picks the next tool", "check: harness, completion check", "table: Session 8, three conditions"], "Sessions 7 to 11"),
    ("4. A team", ["separate contexts and roles", "check: an independent reviewer", "table: one agent against the team"], "Session 12"),
]


def f12_7() -> str:
    """The ladder of F1.2 with three lines of text on each step: method, check, measured table."""
    w, h, sw, rise, base = 940, 380, 220, 66, 310
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F12.7 The course in one page: the ladder with the method, the check, and the measured table '
             f'of each step</title><rect width="{w}" height="{h}" fill="#FFFFFF"/>']
    for i, (name, lines, sessions) in enumerate(LADDER):
        x, top = 16 + i * (sw + 9), base - (i + 1) * rise - 30
        parts.append(f'<rect x="{x}" y="{top}" width="{sw}" height="{base + 40 - top}" fill="#F1F3F5" '
                     f'stroke="{GRAY}" stroke-width="1.2"/>')
        parts.append(f'<text x="{x + 12}" y="{top + 24}" font-family="{FONT}" font-size="15" font-weight="bold" '
                     f'fill="{INK}">{escape(name)}</text>')
        for j, line in enumerate(lines):
            color = (INK, BLUE, GRAY)[j]
            parts.append(f'<text x="{x + 12}" y="{top + 46 + j * 17}" font-family="{FONT}" font-size="11.5" '
                         f'fill="{color}">{escape(line)}</text>')
        parts.append(f'<text x="{x + 12}" y="{base + 32}" font-family="{FONT}" font-size="11.5" fill="{GRAY}">'
                     f'{sessions}</text>')
    parts.append(f'<text x="16" y="{base + 62}" font-family="{FONT}" font-size="12.5" fill="{INK}">The model decides; '
                 f'code computes and checks every number. Use the lowest step that does the job, and report counts.</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f12_1().save(OUT / "F12_1.svg", pad_bottom=34)
    f12_2().save(OUT / "F12_2.svg", pad_bottom=44)
    f12_3().save(OUT / "F12_3.svg")
    f12_4().save(OUT / "F12_4.svg", pad_top=10, pad_bottom=44)
    f12_5().save(OUT / "F12_5.svg", pad_right=40, pad_bottom=50)
    f12_6().save(OUT / "F12_6.svg", pad_bottom=30)
    (OUT / "F12_7.svg").write_text(f12_7(), encoding="utf-8", newline="\n")
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("F12_*.svg"))))
