"""Code that Chapter 1b (Session 2) needs and that is not the point of its lessons.

The word list and the projection behind figure F2.1, the readers that score
the recorded answers of Section 2.2, the arithmetic behind the plot of a long
conversation, and the table of error codes. Everything here is ordinary
Python. The only function that calls the service is `embed`, which is pattern
P12 of the course's code patterns with nothing changed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
EMBEDDING_MODEL = "gemini-embedding-2"          # the embedding model of pattern P12

# ---- F2.1 and D2.1: embeddings ---------------------------------------------------
WORD_GROUPS: dict[str, list[str]] = {
    "members": ["beam", "girder", "joist", "column", "pier", "footing", "slab", "truss", "brace", "wall"],
    "materials": ["steel", "concrete", "timber", "masonry", "aluminum"],
    "units": ["kN", "MPa", "mm", "kPa", "kg"],
    "actions": ["bending", "shear", "torsion", "buckling", "deflection"],
    "loads": ["snow", "wind", "earthquake", "traffic", "occupancy"],
}
GROUP_COLORS = {"members": "#0072B2", "materials": "#C8730A", "units": "#5F6B76",
                "actions": "#00795C", "loads": "#8E44AD"}
GROUP_MARKERS = {"members": "o", "materials": "s", "units": "^", "actions": "D", "loads": "v"}


def embed(client, text: str) -> np.ndarray:
    """The embedding of one text: a list of 768 numbers (pattern P12, one text per call)."""
    from google.genai import types
    result = client.models.embed_content(
        model=EMBEDDING_MODEL, contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768))
    return np.array(result.embeddings[0].values)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """How closely two lists of numbers point in the same direction: 1 is the same
    direction, 0 is at right angles, -1 is opposite."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def project_2d(E: np.ndarray) -> tuple[np.ndarray, float]:
    """Principal component analysis with NumPy: the coordinates of every row along
    the two directions of largest spread, and the share of the spread they carry."""
    centered = E - E.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    share = float((s[:2] ** 2).sum() / (s ** 2).sum())
    return centered @ vt[:2].T, share


def word_map(client) -> dict:
    """Embed the 30 words, project them to two dimensions, and count for how many
    words the closest other word (in all 768 numbers) is in the same group."""
    words = [w for group in WORD_GROUPS.values() for w in group]
    groups = [g for g, members in WORD_GROUPS.items() for _ in members]
    E = np.array([embed(client, w) for w in words])
    xy, share = project_2d(E)
    unit = E / np.linalg.norm(E, axis=1, keepdims=True)
    scores = unit @ unit.T
    np.fill_diagonal(scores, -2.0)
    nearest = [words[int(i)] for i in scores.argmax(axis=1)]
    same = sum(groups[words.index(n)] == g for n, g in zip(nearest, groups))
    return {"n": len(words), "embedding_model": EMBEDDING_MODEL, "dimensions": int(E.shape[1]),
            "words": words, "groups": groups, "xy": np.round(xy, 4).tolist(),
            "share_of_spread_in_2d": round(share, 3), "nearest_word": nearest,
            "nearest_in_same_group": int(same)}


def plot_word_map(record: dict, ax=None):
    """Figure F2.1 from a measured record: each word next to its point, no axis numbers."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7.2, 5.0))
    for (x, y), word, group in zip(record["xy"], record["words"], record["groups"]):
        ax.plot(x, y, GROUP_MARKERS[group], color=GROUP_COLORS[group], markersize=6)
        ax.annotate(word, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9)
    for group in WORD_GROUPS:                       # a direct legend: marker shape and color per group
        ax.plot([], [], GROUP_MARKERS[group], color=GROUP_COLORS[group], label=group)
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"F2.1 A map of {record['n']} engineering words "
                 f"(measured, {record['embedding_model']}, {record.get('date', '')})", fontsize=10)
    return ax


# ---- Section 2.2: readers for the recorded answers ---------------------------------
def _no_section_names(text: str | None) -> str:
    """The reply without section names such as W410x46, whose digits are not an answer."""
    return re.sub(r"W\s?\d+\s?[xX]\s?\d+", " ", text or "")


def first_number(text: str | None) -> float | None:
    """The first number written in a reply, or None. Section names are skipped and
    thousands separators are removed."""
    found = re.findall(r"-?\d[\d,]*\.?\d*", _no_section_names(text))
    return float(found[0].replace(",", "")) if found else None


def last_number(text: str | None) -> float | None:
    """The last number written in a reply, or None."""
    found = re.findall(r"-?\d[\d,]*\.?\d*", _no_section_names(text))
    return float(found[-1].replace(",", "").rstrip(".")) if found else None


def factors_in(text: str | None) -> set[str]:
    """The load factors written in a reply: numbers such as 1.25, 1.5, 0.9 next to D or L, or alone."""
    return set(re.findall(r"(?<![\d.])[01]\.\d{1,2}(?!\d)", (text or "")))


NBC_FACTORS = {"1.25", "1.5", "1.50", "1.4", "1.40", "0.9", "0.90"}      # the dead and live factors of the course toolkit


def combination_kind(text: str | None) -> str:
    """Sort a reply about the dead-plus-live combination into a bin by the factors it writes.
    Code reads the factors; it does not judge the wording around them."""
    found = factors_in(text)
    ours = {"1.25"} <= found and bool(found & {"1.5", "1.50"})
    others = found - NBC_FACTORS
    if ours and not others:
        return "1.25D + 1.5L"
    if ours:
        return "1.25D + 1.5L and other factors"
    if others:
        return "other factors only"
    return "no factors written"


def new_numbers(reply: str | None, request: str) -> list[str]:
    """The numbers written in a reply that are not in the request (section names removed first)."""
    strip = lambda t: re.sub(r"W\d+x\d+", " ", t or "", flags=re.I)
    given = set(re.findall(r"\d+(?:\.\d+)?", strip(request)))
    seen = re.findall(r"\d+(?:\.\d+)?", strip(reply))
    return sorted({x for x in seen if x not in given}, key=float)


# ---- class numbers handed in after a lab ---------------------------------------------
def class_numbers(name: str, planned: str, folder: str | Path = "recorded") -> dict | None:
    """The class's own numbers from a lab, typed in by the instructor after the hand-in
    (recorded/class_<name>.json). With no file: print TO MEASURE and return None."""
    path = Path(folder) / f"class_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"TO MEASURE: {planned}. Entered after the class hands in; this book states no result until then.")
    return None


# ---- Section 2.3: the cost of a long conversation --------------------------------------
TEN_QUESTIONS = [
    "A simply supported steel floor beam spans 8 m. Keep this in mind.",
    "Its factored load is 30 kN/m and its live load is 12 kN/m.",
    "Which checks does a floor beam like this need?",
    "Which section property does the moment check use?",
    "Which section property does the deflection check use?",
    "What changes if the deflection limit is span/240 and not span/360?",
    "What changes if the beam may be no deeper than 360 mm?",
    "What changes if the span becomes 9 m?",
    "Which of my numbers would a table lookup need?",
    "List every value I have given you, one per line.",
]


def tokens_estimate(text: str) -> int:
    """About 4 characters per token (the service's rule of thumb). An estimate."""
    return max(1, round(len(text) / 4))


def chat_input_tokens(questions: list[str], reply_tokens: int) -> list[int]:
    """Input tokens of every turn when each turn sends the whole history again.
    Questions are sized by the 4-characters rule; every reply is taken as `reply_tokens`."""
    sent, history = [], 0
    for q in questions:
        history += tokens_estimate(q)               # the new question joins the list
        sent.append(history)                        # this turn sends the whole list
        history += reply_tokens                     # the reply joins the list
    return sent


# ---- Section 2.3: when a call fails ---------------------------------------------------
ERRORS = {
    429: ("A limit on requests or tokens was reached", "wait, then send the request again"),
    503: ("The service is busy or down", "wait, then send the request again"),
    402: ("The prepaid balance is used up", "stop and tell the user; sending it again does not help"),
    400: ("The request is wrong", "stop; the request has to be fixed before it is sent again"),
    403: ("The request is not allowed", "stop; the request has to be fixed before it is sent again"),
}


def what_to_do(code: int) -> str:
    meaning, action = ERRORS.get(code, ("An error this table does not list", "stop and show the message"))
    return f"{code}: {meaning}. What the program does: {action}."
