"""Draw the figures of Chapter 1 into figures/. Run by hand after a change:  python make_figures.py"""
from pathlib import Path

from cekit.flow import BLUE, BLUE_FILL, FONT, GRAY, INK, ORANGE, ORANGE_FILL, Flow

OUT = Path(__file__).parent / "figures"


def f1_3_map() -> str:
    rings = [("Artificial intelligence", "methods for tasks that normally need human judgment",
              "a rule written by a person: if deflection > span/360, the beam fails"),
             ("Machine learning", "the rule comes from examples", "a line fitted to strength against water-cement ratio"),
             ("Deep learning", "neural networks with many layers", "a network that predicts a beam's deflection from span and load"),
             ("Generative models", "produce new content", "a model that writes a paragraph about that beam"),
             ("Large language models", "generative models for text, with billions of parameters",
              "the course model reads an email that asks for a beam")]
    w, h = 860, 470
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F1.3 The map of terms: artificial intelligence, machine learning, deep learning, generative models, large language models</title>'
             f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>']
    for i, (name, what, example) in enumerate(rings):
        x, y = 12 + i * 22, 10 + i * 84
        last = i == len(rings) - 1
        fill, stroke = (ORANGE_FILL, ORANGE) if last else ("#FFFFFF" if i % 2 else "#F1F3F5", GRAY)
        parts.append(f'<rect x="{x}" y="{y}" width="{w - 2 * x}" height="{h - y - 10 - i * 6}" rx="14" fill="{fill}" stroke="{stroke}" stroke-width="{2.5 if last else 1.3}"/>')
        parts.append(f'<text x="{x + 16}" y="{y + 26}" font-family="{FONT}" font-size="15" font-weight="bold" fill="{INK}">{name}</text>')
        parts.append(f'<text x="{x + 16}" y="{y + 46}" font-family="{FONT}" font-size="12.5" fill="{INK}">{what}</text>')
        parts.append(f'<text x="{x + 16}" y="{y + 65}" font-family="{FONT}" font-size="12" font-style="italic" fill="{GRAY}">Structural example: {example}</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def f1_3b_network(layers=(1, 16, 16, 1)) -> str:
    """A small neural network: every line is one weight, every unit after the input has one bias."""
    w, h, top, bottom = 620, 330, 30, 62
    xs = [80 + i * (w - 160) / (len(layers) - 1) for i in range(len(layers))]
    ys = [[top + (h - top - bottom) * (k + 0.5) / n for k in range(n)] for n in layers]
    n_lines = sum(a * b for a, b in zip(layers, layers[1:]))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
             f'<title>F1.3b A small neural network with layers of {", ".join(map(str, layers))} units: '
             f'{n_lines} lines, each one parameter</title><rect width="{w}" height="{h}" fill="#FFFFFF"/>']
    for i in range(len(layers) - 1):
        for ya in ys[i]:
            for yb in ys[i + 1]:
                parts.append(f'<line x1="{xs[i]:.0f}" y1="{ya:.1f}" x2="{xs[i + 1]:.0f}" y2="{yb:.1f}" stroke="{GRAY}" stroke-width="0.5" stroke-opacity="0.55"/>')
    for i, column in enumerate(ys):
        for y in column:
            parts.append(f'<circle cx="{xs[i]:.0f}" cy="{y:.1f}" r="5.5" fill="{BLUE_FILL}" stroke="{BLUE}" stroke-width="1.3"/>')
    names = ["input: one number", "16 units", "16 units", "output: one number"]
    for x, name in zip(xs, names):
        parts.append(f'<text x="{x:.0f}" y="{h - 36}" text-anchor="middle" font-family="{FONT}" font-size="12.5" fill="{INK}">{name}</text>')
    parts.append(f'<text x="{w / 2}" y="{h - 12}" text-anchor="middle" font-family="{FONT}" font-size="12" font-style="italic" fill="{GRAY}">'
                 f'{n_lines} lines and {sum(layers[1:])} units after the input: {n_lines + sum(layers[1:])} parameters, all set by training</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def f1_4_writing_loop(full: bool = True) -> Flow:
    f = Flow(dx=185, title="F1.4 The writing loop")
    f.data("text", "text so far", 0, 0, sub='"The beam is simply"', w=160)
    f.code("tok", "tokenizer", 1, 0, sub="text -> tokens", w=130)
    f.llm("model", "language model", 2, 0, sub="tokens -> probabilities", w=165)
    f.data("probs", "a probability for\nevery next token", 3.05, 0, w=150, h=62)
    f.edge("text", "tok"); f.edge("tok", "model"); f.edge("model", "probs")
    if full:
        f.code("pick", "pick one\n(sampling)", 4.05, 0, w=120)
        f.edge("probs", "pick")
        f.loop("pick", "text", "add the token to the text, and repeat until the end token is picked",
               via="bottom", offset=40)
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "F1_3.svg").write_text(f1_3_map(), encoding="utf-8", newline="\n")
    (OUT / "F1_3b.svg").write_text(f1_3b_network(), encoding="utf-8", newline="\n")
    f1_4_writing_loop(False).save(OUT / "F1_4a.svg")
    f1_4_writing_loop(True).save(OUT / "F1_4.svg", pad_bottom=45)
    print("wrote", sorted(p.name for p in OUT.glob("*")))
