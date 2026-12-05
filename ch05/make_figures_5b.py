"""Draw the figures of notebook 5b (Session 8) into figures/. Run by hand after a change:

    python make_figures_5b.py

F8.1 is the agent loop of Session 7, reused unchanged from ../figures/agent_loop.svg (not drawn here).
F8.2 is the same loop inside its harness, in two stages (F8_2a, F8_2).
F8.3 is the three-condition experiment; the counts of its first column are computed here by code
(the fixed pipeline makes no model call). The two loop columns say TO MEASURE.
F8.4 is the layout of the cause chart; it holds no counts until failed runs have been read and labeled.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ch05b_helpers import FAILURE_TYPES, class_table, run_experiment  # noqa: E402

from cekit import agent_tasks  # noqa: E402
from cekit.flow import BLUE, BLUE_FILL, FONT, GRAY, INK, RED, Flow  # noqa: E402

OUT = Path(__file__).parent / "figures"


def f8_2_harness(full: bool = True) -> Flow:
    """The loop of F7.3 (same seven elements, same arrangement, wider spacing) with the harness around it."""
    f = Flow(dx=100, dy=100, title="F8.2 The agent loop inside its harness")
    f.data("ctx", "context", 0, 0, sub="list[Content]", w=140, h=62)
    f.llm("call", "one API call", 3.9, 0, sub="generate_content", w=150)
    f.decision("dec", "tool call or\nsubmit?" if full else "tool call or\nfinal answer?", 5.95, 0, who="llm", w=170, h=92)
    f.code("before", "validate the arguments,\ncheck the permission level", 5.95, 1.5, w=200, h=58)
    f.code("run", "run the tool", 5.95, 2.95, sub="tool.run(**kwargs)", w=190)
    f.code("after", "result envelope,\nread back after a change", 3.45, 2.95, w=190, h=62)
    f.code("add", "add the call and its\nresult to the context", 1.0, 2.95, w=180, h=66)
    f.person("person", "a person approves\nor refuses", 8.35, 1.5, w=150, h=58)
    f.edge("call", "dec")
    f.edge("dec", "before")
    f.note("tool call", 6.05, 0.82, anchor="start", size=11.5)
    f.edge("before", "run", "valid, allowed")
    f.edge("before", "person", "irreversible", color=GRAY)
    f.elbow("person", "run", "", sides="br", color=GRAY)               # approved: the tool runs
    f.note("yes", 8.43, 2.45, color=GRAY, size=11.5, anchor="start")
    f.edge("run", "after", "result")
    f.edge("after", "add", "envelope")
    f.elbow("add", "ctx", "", sides="lb")
    f.note("step k of N", 0.45, 1.75 if not full else 2.3, bold=True, anchor="start")
    f.note("2  before the tool runs", 7.1, 1.05, color=BLUE, bold=True, anchor="start", size=12)
    f.note("3  after the tool runs", 3.45, 2.42, color=BLUE, bold=True, size=12)
    if not full:
        f.edge("ctx", "call")
        f.data("ans", "final answer\nin words", 8.35, 0, sub="str", w=150, h=66)
        f.edge("dec", "ans", "words")
        return f
    f.code("every", "limits, repeat detection,\none trace record", 1.95, 0, w=190, h=62)
    f.stop("stop", "a limit is hit, or the\nsame call a third time", 1.95, 1.45, w=190, h=58)
    f.code("final", "completion check,\nnumber check", 8.35, 0, w=160, h=62)
    f.plain("done", "accepted:\nthe run ends", 10.35, 0, w=120, h=58)
    f.edge("ctx", "every"); f.edge("every", "call")
    f.edge("every", "stop", color=RED, dashed=True)
    f.edge("dec", "final", "submit")
    f.edge("final", "done", "pass")
    f.loop("final", "ctx", "refused: the failing check goes back as a result", via="top", offset=44, color=RED)
    f.note("1  every step", 1.95, -0.52, color=BLUE, bold=True, size=12)
    f.note("4  at the end", 8.35, -0.52, color=BLUE, bold=True, size=12)
    f.parts.insert(0, f'<rect x="8" y="-52" width="1232" height="496" rx="18" fill="#F6FAFD" stroke="{BLUE}" '
                      f'stroke-width="1.6" stroke-dasharray="9 6"/>'
                      f'<text x="24" y="430" font-family="{FONT}" font-size="12.5" font-weight="bold" fill="{BLUE}">'
                      f'the harness: ordinary Python around the loop</text>')
    return f


def f8_3_experiment() -> Flow:
    tasks = agent_tasks.load_tasks("test")
    table = class_table(run_experiment(tasks, trials=3, conditions=("fixed pipeline",)), conditions=("fixed pipeline",))
    counts = [f"{column.split('.')[0]}: {table.iloc[0][column]}" for column in table.columns[:-1]]
    f = Flow(dx=300, dy=120, title="F8.3 The three-condition experiment")
    cols = (0.12, 1.12, 2.12)
    f.data("task", "one task: a request in words\nand a pass test in code", cols[1], 0, sub="10 test tasks x 3 trials",
           w=250, h=72)
    f.code("c1", "the fixed pipeline", cols[0], 1, sub="form, then exact search", w=220)
    f.llm("c2", "the loop, no harness", cols[1], 1, sub="Session 7", w=220)
    f.llm("c3", "the loop in the harness", cols[2], 1, sub="today", w=220)
    f.elbow("task", "c1", sides="lt"); f.edge("task", "c2"); f.elbow("task", "c3", sides="rt")
    for i, name in enumerate(("c1", "c2", "c3")):
        f.code(f"p{i}", "the same pass test", cols[i], 2, sub="agent_tasks.passes", w=220, h=54)
        f.edge(name, f"p{i}")
        f.note("passed runs of all runs", cols[i], 2.52, bold=True, size=12)
    f.note(",  ".join(counts[:3]) + "\n" + ",  ".join(counts[3:]) + "\n(computed by code, no model call)",
           cols[0], 2.9, size=11.5)
    f.note("TO MEASURE", cols[1], 2.82, size=12, color=GRAY)
    f.note("TO MEASURE", cols[2], 2.82, size=12, color=GRAY)
    x, y = f.margin + 85 + cols[2] * f.dx, f.margin + 50 + f.dy
    f.parts.insert(0, f'<rect x="{x - 126}" y="{y - 47}" width="252" height="94" rx="4" fill="{BLUE_FILL}" stroke="{BLUE}" '
                      f'stroke-width="1.6" stroke-dasharray="7 5"/>')
    f.note("Kinds of task: A sizing inside the form, B a condition the form has no field for, C tools in a chain,\n"
           "D a what-if question on a model, E a task with no solution.", cols[1], 3.42, size=11.5, color=GRAY)
    return f


def f8_4_layout() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.barh(range(len(FAILURE_TYPES)), [0] * len(FAILURE_TYPES), color=BLUE)
    ax.set_yticks(range(len(FAILURE_TYPES)), FAILURE_TYPES)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xticks([])
    ax.set_xlabel("failed runs with this cause (count at the end of each bar)")
    ax.text(5, 3, "TO MEASURE\nno failed run has been read and labeled yet", ha="center", va="center",
            fontsize=11, color=GRAY)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "F8_4.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f8_2_harness(False).save(OUT / "F8_2a.svg", pad_top=10, pad_bottom=30)
    f8_2_harness(True).save(OUT / "F8_2.svg", pad_top=60, pad_bottom=40, pad_right=12)
    f8_3_experiment().save(OUT / "F8_3.svg", pad_bottom=150, pad_right=20)
    f8_4_layout()
    print("wrote", sorted(p.name for p in OUT.glob("F8_*")))
