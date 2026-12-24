"""Draw the figures of Chapter 1b (Session 2) into figures/. Run by hand after a change:

    python make_figures_1b.py

F2.2 to F2.5 are diagrams. F2.1 is a plot of real embeddings: it is drawn only
when the measured record recorded/measured_f21_word_map.json exists, and never
from invented coordinates.
"""
import json
from html import escape
from pathlib import Path

from cekit.flow import BLUE, BLUE_FILL, FONT, GRAY, GRAY_FILL, INK, MONO, ORANGE, ORANGE_FILL, Flow

HERE = Path(__file__).parent
OUT = HERE / "figures"


def _svg(w: int, h: int, title: str, body: list[str]) -> str:
    defs = (f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
            f'<title>{escape(title)}</title>{defs}<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def _text(x, y, s, size=12.5, color=INK, anchor="start", bold=False, mono=False, italic=False) -> str:
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{MONO if mono else FONT}" font-size="{size}" '
            f'fill="{color}"{" font-weight=\"bold\"" if bold else ""}{" font-style=\"italic\"" if italic else ""}>'
            f'{escape(s)}</text>')


# ---- F2.2 Attention on one sentence (an illustration) --------------------------------
ATTENTION_TOKENS = ["The", "engineer", "replaced", "the", "beam", "because", "it", "had", "cracked", "."]
ATTENTION_WEIGHTS = {"The": 0.02, "engineer": 0.12, "replaced": 0.08, "the": 0.05, "beam": 0.62, "because": 0.11}


def f2_2_attention() -> str:
    w, h, y = 900, 300, 215
    xs = [50 + i * 88 for i in range(len(ATTENTION_TOKENS))]
    body = []
    it = ATTENTION_TOKENS.index("it")
    for i, (tok, weight) in enumerate(zip(ATTENTION_TOKENS[:it], ATTENTION_WEIGHTS.values())):
        x1, x2 = xs[it], xs[i]
        rise = 40 + (it - i) * 22
        body.append(f'<path d="M {x1},{y - 20} C {x1},{y - 20 - rise} {x2},{y - 20 - rise} {x2},{y - 20}" fill="none" '
                    f'stroke="{ORANGE}" stroke-width="{1 + weight * 12:.1f}" stroke-opacity="{0.35 + weight * 0.65:.2f}"/>')
        body.append(_text(x2, y + 34, f"{weight:.2f}", 11.5, ORANGE, "middle", bold=weight > 0.5))
    for i, tok in enumerate(ATTENTION_TOKENS):
        here = tok == "it"
        fill, stroke = (ORANGE_FILL, ORANGE) if here else (GRAY_FILL, GRAY)
        body.append(f'<rect x="{xs[i] - 38}" y="{y - 18}" width="76" height="32" rx="4" fill="{fill}" '
                    f'stroke="{stroke}" stroke-width="{2 if here else 1.2}"/>')
        body.append(_text(xs[i], y + 3, tok, 13, INK, "middle", bold=here))
    body.append(_text(xs[it], y + 34, "this token", 11.5, ORANGE, "middle", bold=True))
    body.append(_text(20, y + 62, "Under each earlier token: the weight it gets when the model processes \"it\". "
                      "The six weights add to 1.", 12))
    body.append(_text(20, 24, "Illustration: these weights are made up to show the idea. "
                      "They are not read from a model.", 12.5, GRAY, italic=True))
    return _svg(w, h, "F2.2 Attention on one sentence (illustration): arcs from the token it to the earlier tokens, "
                      "the thickest to beam", body)


# ---- F2.3 The path through the model ----------------------------------------------------
def f2_3_path() -> Flow:
    f = Flow(dx=178, title="F2.3 The path through the model: tokens, embeddings plus position, N layers, "
                           "probabilities, pick one")
    f.code("tok", "1. tokens", 0, 0, sub="tokenizer", w=140)
    f.llm("emb", "2. embeddings\n+ position", 1, 0, w=140, h=70)
    f.llm("layers", "3. N layers", 2, 0, sub="attention + small network", w=170, h=70)
    f.data("probs", "4. probabilities", 3.05, 0, sub="one per token", w=140, h=58)
    f.code("pick", "5. pick one", 4.0, 0, sub="sampling", w=120)
    for a, b in (("tok", "emb"), ("emb", "layers"), ("layers", "probs"), ("probs", "pick")):
        f.edge(a, b)
    under = ["text is cut into\ntokens, each a number",
             "each token becomes a list\nof numbers; its place in\nthe text is added",
             "each layer mixes the lists\nby attention and refines\nthem; repeated N times",
             "the last list gives a\nprobability for every\ntoken in the vocabulary",
             "one token is picked\nand added to the text"]
    for col, text in zip((0, 1, 2, 3.05, 4.0), under):
        f.note(text, col, 0.98, size=11.5, color=INK)
    x1 = f.margin + 85 + 1 * f.dx - 82
    x2 = f.margin + 85 + 2 * f.dx + 97
    f.extra.append(f'<rect x="{x1}" y="{f.margin + 2}" width="{x2 - x1}" height="126" rx="10" fill="none" '
                   f'stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="6 5"/>')
    cx, bottom = f.margin + 85 + 2 * f.dx, f.margin + 50 + 35          # the return arrow under the layers box
    f.extra.append(f'<path d="M {cx + 55},{bottom} V {bottom + 16} H {cx - 55} V {bottom + 1}" fill="none" '
                   f'stroke="{INK}" stroke-width="1.6" marker-end="url(#arrow)"/>')
    f.extra.append(_text(cx, bottom + 31, "layer k of N", 11.5, INK, "middle"))
    f.extra.append(_text((x1 + x2) / 2, f.margin - 6, "inside the model (set by training)", 11.5, ORANGE, "middle", bold=True))
    return f


# ---- F2.4 Anatomy of a request and a response -----------------------------------------
REQUEST_ROWS = [("model name", "which model answers", "model=MODEL"),
                ("system instruction", "task, rules, and style for every turn", "config.system_instruction"),
                ("contents", "a list of messages, each with a role", "contents=[Content(role, parts)]"),
                ("largest output", "a limit in tokens, thinking included", "config.max_output_tokens"),
                ("thinking level", "minimal, low, medium, high", "config.thinking_config"),
                ("output format", "plain text here, a form from Session 3 on", "config.response_mime_type")]
RESPONSE_ROWS = [("text", "the answer as a string", "response.text"),
                 ("the model's whole reply", "the message to append to the history", "response.candidates[0].content"),
                 ("stop reason", "finished, or cut at the limit", "response.candidates[0].finish_reason"),
                 ("token counts", "input, output, thinking, cached", "response.usage_metadata")]


def _card(x, y, w, title, rows, stroke, fill) -> tuple[list[str], int]:
    row_h, head = 52, 38
    h = head + row_h * len(rows)
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#FFFFFF" stroke="{stroke}" stroke-width="2"/>',
           f'<rect x="{x}" y="{y}" width="{w}" height="{head}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
           _text(x + 14, y + 25, title, 14.5, INK, bold=True)]
    for i, (name, what, field) in enumerate(rows):
        top = y + head + i * row_h
        if i:
            out.append(f'<line x1="{x}" y1="{top}" x2="{x + w}" y2="{top}" stroke="{GRAY}" stroke-width="0.8"/>')
        out.append(_text(x + 14, top + 20, name, 13, INK, bold=True))
        out.append(_text(x + 14, top + 38, what, 11.5, INK))
        out.append(_text(x + w - 12, top + 20, field, 10.5, GRAY, "end", mono=True))
    return out, h


def f2_4_anatomy() -> str:
    w = 980
    left, h_left = _card(20, 50, 420, "The request (your program builds it)", REQUEST_ROWS, BLUE, BLUE_FILL)
    right, h_right = _card(540, 50, 420, "The response (the service returns it)", RESPONSE_ROWS, GRAY, GRAY_FILL)
    h = 50 + max(h_left, h_right) + 50
    cy = 50 + h_left / 2
    body = left + right
    body.append(f'<rect x="452" y="{cy - 34}" width="76" height="68" rx="16" fill="{ORANGE_FILL}" stroke="{ORANGE}" stroke-width="2"/>')
    body.append(_text(521, cy - 21, "LLM", 9.5, ORANGE, "end", bold=True))
    body.append(_text(490, cy + 2, "language", 11.5, INK, "middle"))
    body.append(_text(490, cy + 17, "model", 11.5, INK, "middle"))
    body.append(f'<path d="M 440,{cy} L 451,{cy}" stroke="{INK}" stroke-width="1.6" marker-end="url(#arrow)"/>')
    body.append(f'<path d="M 528,{cy} L 539,{cy}" stroke="{INK}" stroke-width="1.6" marker-end="url(#arrow)"/>')
    body.append(_text(490, cy - 46, "one API call", 12, INK, "middle", bold=True))
    body.append(_text(20, 30, "response = client.models.generate_content(model=MODEL, contents=..., config=...)", 12.5, INK, mono=True))
    body.append(_text(20, h - 16, "Nothing else is sent, and nothing is kept by the service after the response.", 12.5, INK))
    return _svg(w, h, "F2.4 Anatomy of a request and a response: two cards with the Python name of every field", body)


# ---- F2.5 The growing list -------------------------------------------------------------
def f2_5_growing_list() -> str:
    w, h = 900, 345
    msg_w, msg_h, gap, top = 200, 34, 8, 78
    labels = ["user: message 1", "model: reply 1", "user: message 2", "model: reply 2", "user: message 3"]
    body = [_text(20, 26, "history, a list kept by your program. Every turn sends the whole list.", 13, INK, bold=True)]
    for turn in (1, 2, 3):
        x = 60 + (turn - 1) * 290
        n = 2 * turn - 1
        body.append(_text(x + msg_w / 2, 58, f"Turn {turn}: the request holds {n} message{'s' if n > 1 else ''}", 12.5, INK, "middle", bold=True))
        for i in range(n):
            y = top + i * (msg_h + gap)
            is_model, new = labels[i].startswith("model"), i == n - 1
            stroke, fill = (ORANGE, ORANGE_FILL) if is_model else (GRAY, GRAY_FILL)
            body.append(f'<rect x="{x}" y="{y}" width="{msg_w}" height="{msg_h}" rx="{12 if is_model else 0}" fill="{fill}" '
                        f'stroke="{stroke}" stroke-width="{2.6 if new else 1.2}"/>')
            body.append(_text(x + 12, y + 22, labels[i], 12, INK, bold=new, mono=True))
            if new:
                body.append(_text(x + msg_w + 8, y + 22, "new", 11.5, INK, bold=True))
        if n > 1:
            y1, y2 = top, top + (n - 1) * (msg_h + gap) - gap
            bx = x - 14
            body.append(f'<path d="M {bx + 8},{y1} H {bx} V {y2} H {bx + 8}" fill="none" stroke="{BLUE}" stroke-width="1.8"/>')
            body.append(f'<text x="{bx - 8}" y="{(y1 + y2) / 2}" text-anchor="middle" font-family="{FONT}" font-size="11.5" '
                        f'font-weight="bold" fill="{BLUE}" transform="rotate(-90 {bx - 8} {(y1 + y2) / 2})">sent again</text>')
    yb = top + 5 * (msg_h + gap) + 26
    body.append(_text(20, yb, "The reply of each turn is appended by your code. The service keeps none of it.", 12.5, INK))
    body.append(_text(20, yb + 20, "Gray square boxes are messages with the role user; orange rounded boxes are messages with the role model.", 11.5, GRAY))
    return _svg(w, h, "F2.5 The growing list: turn 1 sends one message, turn 2 sends three, turn 3 sends five", body)


def f2_1_word_map() -> bool:
    record = HERE / "recorded" / "measured_f21_word_map.json"
    if not record.exists():
        return False
    import matplotlib
    matplotlib.use("Agg")
    from ch01b_helpers import plot_word_map
    ax = plot_word_map(json.loads(record.read_text(encoding="utf-8")))
    ax.figure.savefig(OUT / "F2_1.svg", bbox_inches="tight")
    return True


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "F2_2.svg").write_text(f2_2_attention(), encoding="utf-8", newline="\n")
    f2_3_path().save(OUT / "F2_3.svg", pad_bottom=100, pad_top=14)
    (OUT / "F2_4.svg").write_text(f2_4_anatomy(), encoding="utf-8", newline="\n")
    (OUT / "F2_5.svg").write_text(f2_5_growing_list(), encoding="utf-8", newline="\n")
    drawn = f2_1_word_map()
    print("F2.1:", "drawn from the measured record" if drawn else "not measured yet (no recorded embeddings; not drawn)")
    print("wrote", sorted(p.name for p in OUT.glob("F2_*")))
