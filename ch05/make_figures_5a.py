"""Draw the figures of notebook 5a (Session 7) into figures/. Run by hand after a change:

    python make_figures_5a.py

F7.3, the agent loop, recurs in later chapters: it is saved only as ../figures/agent_loop.svg, and
every chapter, this one included, shows it from there. Its first stage is figures/F7_3a.svg.
F7.4 replays the scripted run of demonstration D7.3 (recorded/standins.json) through the real
tools and counts characters; run tools/make_ch05a_standins.py first.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "ch05a"          # the same ids on every run: no change without a reason
import matplotlib.pyplot as plt  # noqa: E402

from ch05a_helpers import BEAM_DECLS, BEAM_FUNCTIONS, context_chars  # noqa: E402

from cekit.flow import BLUE, GRAY, GREEN, INK, ORANGE, RED, Flow  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "figures"
TASK = "Find the lightest W shape for the mezzanine beam: 8 m span, 30 kN/m factored, 12 kN/m live."


def f7_1_engineer_loop() -> Flow:
    f = Flow(dx=185, title="F7.1 The engineer's loop: analyze, read the results, decide, change, analyze again")
    f.code("analyze", "analyze\nthe model", 0, 0, w=130)
    f.data("results", "results", 1, 0, sub="sway, forces, ratios", w=140)
    f.person("decide", "read the results,\ndecide what to change", 2.05, 0, w=170)
    f.code("change", "change\nthe model", 3.15, 0, w=130)
    f.plain("done", "done:\nreport the answer", 2.05, 1.05, w=170, h=54)
    f.edge("analyze", "results"); f.edge("results", "decide"); f.edge("decide", "change", "not yet")
    f.edge("decide", "done")
    f.note("good enough", 2.42, 0.56, anchor="start", size=11.5)
    f.loop("change", "analyze", "and analyze again", via="top", offset=34)
    return f


def f7_2_tool_round() -> Flow:
    f = Flow(dy=98, title="F7.2 One tool round: four messages")
    w = 400
    f.person("m1", 'user: "What is 1234 times 5678, plus 91?"', 0.9, 0, w=w, h=50)
    f.llm("m2", "model: a tool call", 0.9, 1, sub='multiply(a=1234, b=5678)', w=w, h=58)
    f.code("m3", "your code: the tool result", 0.9, 2, sub="7006652", w=w, h=58)
    f.llm("m4", "model: the next request, or the answer in words", 0.9, 3, w=w, h=50)
    f.edge("m1", "m2"); f.edge("m2", "m3"); f.edge("m3", "m4")
    x = 2.25
    f.note("API call 1", x, 0.5, color=ORANGE, anchor="start", bold=True)
    f.note("your program runs multiply(1234, 5678).\nNothing was computed before this line.", x, 1.5,
           color=BLUE, anchor="start")
    f.note("API call 2: the whole context again,\nnow with the call and its result", x, 2.5, color=ORANGE,
           anchor="start")
    return f


def f7_3_agent_loop(full: bool = True) -> Flow:
    f = Flow(dx=200, dy=128, title="F7.3 The agent loop")
    f.data("ctx", "context", 0, 0, sub="list[Content]", w=140, h=62)
    f.llm("call", "one API call", 1, 0, sub="generate_content", w=150)
    f.decision("dec", "tool call or\nfinal answer?", 2.05, 0, who="llm", w=170, h=92)
    f.data("ans", "final answer\nin words", 3.2, 0, sub="str", w=140, h=66)
    f.edge("ctx", "call"); f.edge("call", "dec"); f.edge("dec", "ans", "words")
    if full:
        f.code("run", "run the tool", 2.05, 1, sub="functions[name](**args)", w=190)
        f.code("add", "add the call and its\nresult to the context", 0.75, 1, w=180, h=66)
        f.stop("stop", "step limit\nreached", 3.2, 1, w=140)
        f.edge("dec", "run")
        f.note("tool call", 2.1, 0.55, anchor="start", size=11.5)
        f.edge("run", "add", "result")
        f.elbow("add", "ctx", "", sides="lb")
        f.note("step k of N", 0.05, 0.62, color=INK, bold=True, anchor="start")
        f.edge("run", "stop", "k = N", color=RED, dashed=True)
    return f


def f7_4_growing_context() -> None:
    standins = json.loads((HERE / "recorded" / "standins.json").read_text(encoding="utf-8"))
    script = [e for e in standins if str(e.get("slot", "")).startswith("D7.3 beam step")]
    trace = []
    for entry in sorted(script, key=lambda e: e["turn"]):
        for call in entry["replies"][0]["calls"]:
            try:
                result = BEAM_FUNCTIONS[call["name"]](**call["args"])
            except Exception as err:
                result = {"error": str(err)}
            trace.append({"step": entry["turn"] + 1, "tool": call["name"], "args": call["args"], "result": result})
    rows = {r["api_call"]: r for r in context_chars(TASK, trace, BEAM_DECLS)}
    parts = [("instructions", GRAY), ("tool descriptions", "#AEB6BF"), ("request", GREEN),
             ("tool calls so far", ORANGE), ("tool results so far", BLUE)]
    shown = [1, 3, 6]
    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    for i, k in enumerate(shown):
        left = 0
        for name, color in parts:
            ax.barh(i, rows[k][name], left=left, color=color, edgecolor="white", label=name if i == 0 else None)
            left += rows[k][name]
        ax.text(left + 60, i, f"{left:,} characters", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(shown)), [f"sent in step {k}" for k in shown])
    ax.invert_yaxis()
    ax.set_xlim(0, max(rows[k]["total"] for k in shown) * 1.22)
    ax.set_xlabel("size of the context in characters (scripted run of D7.3; token counts are to be measured)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncols=5, loc="upper center", bbox_to_anchor=(0.45, 1.2),
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "F7_4.svg", metadata={"Date": None})
    plt.close(fig)


def f7_5_preview() -> Flow:
    f = Flow(dx=290, title="F7.5 Preview of Session 9: your loop, a tool server, the engineering software")
    f.code("loop", "your agent loop", 0, 0, sub="today's loop", w=160)
    f.code("server", "a tool server", 1, 0, sub="tools in a standard form", w=175)
    f.plain("software", "existing engineering\nsoftware", 2, 0, sub="a frame solver", w=170, h=66)
    f.edge("loop", "server", "tool call"); f.edge("server", "software", "its own calls")
    f.loop("software", "loop", "the result, back through the server", via="bottom", offset=34)
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f7_1_engineer_loop().save(OUT / "F7_1.svg", pad_top=30)
    f7_2_tool_round().save(OUT / "F7_2.svg", pad_right=310)
    f7_3_agent_loop(False).save(OUT / "F7_3a.svg")
    f7_3_agent_loop(True).save(HERE.parent / "figures" / "agent_loop.svg")
    f7_4_growing_context()
    f7_5_preview().save(OUT / "F7_5.svg", pad_bottom=40)
    print("wrote", sorted(p.name for p in OUT.glob("F7_*")), "and ../figures/agent_loop.svg")
