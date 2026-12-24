"""Code that Chapter 8a (Session 11) and Lab 11 need and that is not the point of their lessons.

Four groups, all ordinary Python:

1. vectors     `embed` (pattern P12, unchanged) and `WordVectors`, a retriever that only counts
               words. `clause_vectors` returns saved embeddings when they exist and word-count
               vectors when they do not, and prints which of the two it returned.
2. scoring     the questions of test set T7, and counts that only code computes (was the right
               clause among the pieces found; how many pieces came from another project).
3. the agent   a small tool loop (pattern P11), the beam tools, a notes file, and `search_guide`.
4. context     a scripted sequence of twelve tool calls on a frame, with no model involved, to
               count the characters a loop's context would hold at every step.

A count of characters is exact. A count of tokens made from it (4 characters per token, the
service's rule of thumb) is an estimate and is labeled so wherever it is shown.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from cekit import guide
from cekit.llm import PRICE_IN_USD, PRICE_OUT_USD
from cekit.replay import MODEL, MissingReplyError

EMBEDDING_MODEL = "gemini-embedding-2"          # the embedding model of pattern P12
GUIDE_DOCUMENT = "TRL-DC2-S-001"                # the document number of the Mini Design Guide
CHARS_PER_TOKEN = 4                             # the service's rule of thumb: an estimate
RECORDED = Path("recorded")                     # the folder of saved replies and embeddings; a lab solution
                                                # elsewhere sets ch08a_helpers.RECORDED = Path("../ch08/recorded")


def class_numbers(name: str, planned: str, folder: str | Path | None = None) -> dict | None:
    """The class's own numbers from a lab, typed in by the instructor after the hand-in
    (recorded/class_<name>.json). With no file: print "Not measured yet" and return None."""
    path = Path(folder or RECORDED) / f"class_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"Not measured yet: {planned}. Entered after the class hands in; this book states no result until then.")
    return None


def estimate_tokens(text_or_chars: str | int) -> int:
    """An estimate of the tokens in a text (or in a number of characters): 4 characters per token."""
    chars = text_or_chars if isinstance(text_or_chars, int) else len(text_or_chars)
    return round(chars / CHARS_PER_TOKEN)


def input_cost_usd(tokens: int) -> float:
    """The price of sending this many input tokens once, at the paid-tier price checked on 2026-11-18."""
    return tokens * PRICE_IN_USD / 1_000_000


# ---- 1. pieces and vectors ------------------------------------------------------------
def guide_pieces() -> list[dict]:
    """The Mini Design Guide cut into its clauses: {'id', 'title', 'text', 'source'}, source 'guide'."""
    return [dict(clause, source="guide") for clause in guide.load_clauses()]


def collection(pages: int) -> list[dict]:
    """The guide's clauses followed by filler documents, about `pages` pages in all (500 words a page).
    A filler piece has the code of its project as `source`, for example 'D0001'."""
    filler = guide.build_corpus(pages)
    return guide_pieces() + [dict(item, source=item["id"].split("-")[0]) for item in filler]


def piece_text(piece: dict) -> str:
    """What is turned into a vector, and what is sent to the model: number, heading, and text."""
    return f"[{piece['id']}] {piece['title']}\n{piece['text']}"


def embed(client, text: str) -> np.ndarray:
    """The embedding of one text: a list of 768 numbers (pattern P12, one text per call)."""
    from google.genai import types
    result = client.models.embed_content(
        model=EMBEDDING_MODEL, contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768))
    return np.array(result.embeddings[0].values)


STOP_WORDS = set("a an and are as at be by do does for from how in is it its many must no not of on or "
                 "our than that the this to what when which with".split())


def word_list(text: str) -> list[str]:
    """The words of a text in lower case, without the most common words and without a plural or
    '-ing' ending. Numbers such as 4.3 and 450 are kept as words."""
    words = [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOP_WORDS]
    out = []
    for w in words:
        for ending in ("ing", "es", "s"):
            if len(w) > 4 and w.endswith(ending):
                w = w[: -len(ending)]
                break
        out.append(w)
    return out


class WordVectors:
    """Vectors that only count words: one row per text, one column per word of the collection.

    A word that occurs in few texts weighs more than a word that occurs in most of them
    (the weight is 1 + log(N / number of texts with the word)). No model is involved: two texts
    get a high score when they share rare words, whatever the words mean. `E` is the table
    (stored sparsely, because most entries are zero) and `vector(text)` gives the row for a new text.
    """

    def __init__(self, texts: list[str]):
        documents = [Counter(word_list(t)) for t in texts]
        in_texts = Counter(w for d in documents for w in d)
        self.column = {w: j for j, w in enumerate(sorted(in_texts))}
        self.weight = np.array([1 + math.log(len(texts) / in_texts[w]) for w in self.column])
        rows, cols, values = [], [], []
        for i, d in enumerate(documents):
            for w, n in d.items():
                rows.append(i); cols.append(self.column[w]); values.append((1 + math.log(n)) * self.weight[self.column[w]])
        self.E = sparse.csr_matrix((values, (rows, cols)), shape=(len(texts), len(self.column)))

    def vector(self, text: str) -> np.ndarray:
        v = np.zeros(len(self.column))
        for w, n in Counter(word_list(text)).items():
            if w in self.column:
                v[self.column[w]] = (1 + math.log(n)) * self.weight[self.column[w]]
        return v


def row_norms(E) -> np.ndarray:
    """The length of every row of a table of vectors (dense or sparse)."""
    if sparse.issparse(E):
        return np.sqrt(np.asarray(E.multiply(E).sum(axis=1)).ravel())
    return np.linalg.norm(E, axis=1)


def cosine_scores(E, q: np.ndarray) -> np.ndarray:
    """Cosine similarity of q with every row of E. For a dense E this is the line of pattern P12:
    E @ q / (np.linalg.norm(E, axis=1) * np.linalg.norm(q)). A text that shares no word with the
    question has a zero vector here and gets the score 0."""
    lengths = row_norms(E) * np.linalg.norm(q)
    return np.asarray(E @ q).ravel() / np.where(lengths == 0, 1.0, lengths)


def clause_vectors(client, pieces: list[dict], name: str = "guide", embed_new: bool = True,
                   folder: str | Path | None = None, quiet: bool = False):
    """A table of vectors for the pieces, the function that turns a question into a vector, and
    the kind of vector: 'embeddings' or 'word counts'.

    1. `recorded/embeddings_<name>.npy` exists with one row per piece: load it (no call for the pieces).
    2. Otherwise, when embed_new is true, embed every piece once (pattern P12) and save the table.
    3. With no saved table and no service: word-count vectors, computed here by code.
    One line says which of the three happened, so a result is not mistaken for another kind.
    """
    texts = [piece_text(p) for p in pieces]
    path = Path(folder or RECORDED) / f"embeddings_{name}.npy"
    E = None
    if path.exists():
        saved = np.load(path)
        E = saved if len(saved) == len(texts) else None
    if E is None and embed_new:
        try:
            E = np.array([embed(client, t) for t in texts])          # once; saved to disk
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, E)
        except MissingReplyError:
            E = None
    if E is not None:
        if not quiet:
            print(f"[vectors: embeddings, {EMBEDDING_MODEL}, {E.shape[1]} numbers per piece, {len(E)} pieces]")
        return E, (lambda question: embed(client, question)), "embeddings"
    words = WordVectors(texts)
    if not quiet:
        print(f"[vectors: word counts, computed by code, {words.E.shape[1]} numbers per piece, {len(texts)} pieces. "
              f"No embedding model was used; the embeddings of these pieces are not recorded yet]")
    return words.E, words.vector, "word counts"


def top_pieces(pieces: list[dict], E, q: np.ndarray, k: int = 5) -> list[tuple[dict, float]]:
    """The k pieces whose vectors are closest to q, each with its score, best first."""
    scores = cosine_scores(E, q)
    order = np.argsort(scores)[::-1][:k]                 # the line of pattern P12
    return [(pieces[i], float(scores[i])) for i in order]


# ---- 2. the questions and the counts that code computes ---------------------------------
def load_questions(part: str | None = None) -> list[dict]:
    """The questions of test set T7. part is 'development' (5 questions), 'test' (13: 10 with an
    answer in the guide and 3 without), or None for all 18."""
    from cekit import data_path
    data = json.loads(data_path("guide_questions_15.json").read_text(encoding="utf-8"))
    parts = [part] if part else ["development", "test"]
    return [dict(case, part=p) for p in parts for case in data[p]]


def retrieval_row(case: dict, found: list[dict]) -> dict:
    """What code can say about the pieces found for one question, with no model call.

    answer_clause   the clause that answers the question is among the pieces (None for a question
                    whose answer is not in the guide)
    all_clauses     every clause the answer needs is among the pieces
    other_projects  how many of the pieces come from another project's documents
    """
    ids = [p["id"] for p in found]
    truth = case["truth"]["clauses"]
    return {"id": case["id"], "kind": case["kind"], "part": case["part"], "found": ids,
            "answer_clause": (truth[0] in ids) if truth else None,
            "all_clauses": all(t in ids for t in truth) if truth else None,
            "other_projects": sum(p.get("source", "guide") != "guide" for p in found)}


def count(rows: list[dict], key: str) -> tuple[int, int]:
    """(how many rows have key true, how many rows have a truth for it)."""
    scored = [r for r in rows if r[key] is not None]
    return sum(bool(r[key]) for r in scored), len(scored)


def numbers_in(text: str) -> set[str]:
    """Every number written in a text, as its digits. A clause or table number that follows the
    word 'clause', 'clauses', or 'Table' is a reference, not a value, and is left out."""
    text = re.sub(r"\b(?:[Cc]lauses?|Tables?)\s+\d+\.\d+(?:(?:,| and| or)\s+\d+\.\d+)*", " ", text)
    text = re.sub(r"\[(?:D\d{4}-)?[\w.-]+\]", " ", text)
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def _as_number(n: str) -> float:
    return float(n)


def required_values(case: dict) -> set[str]:
    """The values a right answer must state: the numbers in the first sentence of the truth file's
    reference answer, clause and table numbers left out (span/450 gives {'450'})."""
    first = re.split(r"\.\s", case["truth"]["answer"], maxsplit=1)[0]
    return numbers_in(first)


def answer_is_right(case: dict, answer) -> bool:
    """Score one answer against the truth file, by code. A question with an answer in the guide:
    found is true and every required value occurs among the numbers of the answer (1.1 equals 1.10).
    A question without: found is false."""
    if not case["truth"]["found"]:
        return not answer.found
    stated = {_as_number(n) for n in numbers_in(answer.text)}
    return bool(answer.found) and all(_as_number(v) in stated for v in required_values(case))


# ---- 3. the agent of step D ---------------------------------------------------------------
BEAM_SYSTEM = ("You size steel floor beams with the tools. Take every number from a tool result. "
               "Where the owner's design criteria may give a limit, look it up before you choose a section, "
               "and give the clause number. Save a note on any decision that a later job needs.")


def _number(description: str) -> dict:
    return {"type": "number", "description": description}


BEAM_DECLARATIONS = [
    {"name": "line_loads",
     "description": "Line loads on a floor beam from area loads and the beam spacing. Returns dead, live, and factored load in kN/m.",
     "parameters": {"type": "object", "properties": {
         "dead_kPa": _number("Dead area load in kPa."), "live_kPa": _number("Live area load in kPa."),
         "spacing_m": _number("Beam spacing in meters."),
         "self_weight_kN_m": _number("Self-weight of the beam in kN/m.")},
         "required": ["dead_kPa", "live_kPa", "spacing_m"]}},
    {"name": "select_beam",
     "description": "The lightest W shape of the course table that passes the teaching checks as a simply supported floor beam.",
     "parameters": {"type": "object", "properties": {
         "span_m": _number("Span in meters."), "wf_kN_m": _number("Factored uniform load in kN/m."),
         "w_live_kN_m": _number("Unfactored live load in kN/m."),
         "deflection_ratio": _number("The live-load deflection limit is span divided by this number.")},
         "required": ["span_m", "wf_kN_m", "w_live_kN_m", "deflection_ratio"]}},
    {"name": "check_beam",
     "description": "Check one W shape as a simply supported floor beam. Use it after choosing a candidate section.",
     "parameters": {"type": "object", "properties": {
         "section": {"type": "string", "description": "W shape name, for example W410x46."},
         "span_m": _number("Span in meters."), "wf_kN_m": _number("Factored uniform load in kN/m."),
         "w_live_kN_m": _number("Unfactored live load in kN/m."),
         "deflection_ratio": _number("The live-load deflection limit is span divided by this number.")},
         "required": ["section", "span_m", "wf_kN_m", "w_live_kN_m", "deflection_ratio"]}},
]
KNOWLEDGE_DECLARATIONS = [
    {"name": "search_guide",
     "description": "Search the owner's design criteria (the Mini Design Guide) and return the closest clauses with "
                    "their numbers. Use it for any limit, load, or rule that the owner may have set.",
     "parameters": {"type": "object", "properties": {
         "question": {"type": "string", "description": "What to look up, in a full sentence."}},
         "required": ["question"]}},
    {"name": "save_note",
     "description": "Save one short note outside the conversation: a decision with its reason, a preference, or an attempt that failed.",
     "parameters": {"type": "object", "properties": {
         "note": {"type": "string", "description": "One or two sentences, with clause numbers and values."}},
         "required": ["note"]}},
    {"name": "read_notes",
     "description": "Read the notes saved in earlier runs. Call it at the start of a task.",
     "parameters": {"type": "object", "properties": {}}},
]


def _beam_digest(b) -> dict:
    """A short result for the model to read: the section, the verdict, and the governing numbers."""
    return {"section": b.section, "mass_kg_m": round(b.mass_kg_m, 1), "passes": b.passes, "governing": b.governing,
            "Mf_kNm": round(b.Mf_kNm, 1), "Mr_kNm": round(b.Mr_kNm, 1),
            "deflection_mm": round(b.deflection_mm, 1), "deflection_limit_mm": round(b.deflection_limit_mm, 1)}


def beam_tools() -> dict:
    """The three beam tools of the Session 8 agent as plain functions that return short results."""
    from cekit.steel import check_beam, line_loads, select_beam

    def tool_line_loads(dead_kPa, live_kPa, spacing_m, self_weight_kN_m=0.0):
        return {k: round(v, 2) for k, v in line_loads(dead_kPa, live_kPa, spacing_m, self_weight_kN_m).as_dict().items()}

    def tool_select_beam(span_m, wf_kN_m, w_live_kN_m, deflection_ratio):
        return _beam_digest(select_beam(span_m, wf_kN_m, w_live_kN_m, deflection_ratio=deflection_ratio))

    def tool_check_beam(section, span_m, wf_kN_m, w_live_kN_m, deflection_ratio):
        return _beam_digest(check_beam(section, span_m, wf_kN_m, w_live_kN_m, deflection_ratio=deflection_ratio))

    return {"line_loads": tool_line_loads, "select_beam": tool_select_beam, "check_beam": tool_check_beam}


class Notes:
    """A memory in its simplest form: a file of notes outside the context, one JSON line per note."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def save_note(self, note: str) -> dict:
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"date": _dt.date.today().isoformat(), "note": note}, ensure_ascii=False) + "\n")
        return {"saved": True, "notes_on_file": len(self.read_notes()["notes"])}

    def read_notes(self) -> dict:
        if not self.path.exists():
            return {"notes": []}
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return {"notes": [json.loads(line) for line in lines if line.strip()]}


def run_agent(client, task: str, functions: dict, declarations: list[dict], system: str = BEAM_SYSTEM,
              max_steps: int = 12, show: bool = True) -> dict:
    """The agent loop of pattern P11. Returns the answer, the trace, and the usage of every call.

    One pass of the loop is one call of the model. An error raised by a tool goes back to the
    model as a result. The loop stops when the model answers in words or at the step limit.
    """
    from google.genai import types
    config = types.GenerateContentConfig(
        system_instruction=system, tools=[types.Tool(function_declarations=declarations)],
        thinking_config=types.ThinkingConfig(thinking_level="medium"))
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]
    trace, usage, verbose = [], [], client.verbose
    client.verbose = False
    try:
        for step in range(1, max_steps + 1):
            response = client.models.generate_content(model=MODEL, contents=contents, config=config)
            u = response.usage_metadata
            usage.append({"step": step, "tokens_in": u.prompt_token_count or 0,
                          "tokens_cached": u.cached_content_token_count or 0})
            contents.append(response.candidates[0].content)          # the model's whole reply
            if not response.function_calls:
                return {"answer": response.text, "trace": trace, "usage": usage, "source": client.last_source}
            results = []
            for call in response.function_calls:
                args = dict(call.args or {})                         # None for a tool without arguments
                try:
                    result = functions[call.name](**args)
                except Exception as err:                             # an error is also a result
                    result = {"error": f"{type(err).__name__}: {err}"}
                trace.append({"step": step, "tool": call.name, "args": args, "result": result})
                if show:
                    print(step, call.name, args, "->", json.dumps(result, ensure_ascii=False)[:150])
                results.append(types.Part.from_function_response(
                    name=call.name, response={"result": result}, id=call.id))
            contents.append(types.Content(role="user", parts=results))
    finally:
        client.verbose = verbose
    return {"answer": "stopped: step limit reached", "trace": trace, "usage": usage, "source": client.last_source}


# ---- 4. what fills the context: a scripted sequence of tool calls, no model --------------
FRAME_TASK = ("Frame F1 is a two-bay, two-story steel frame: bays of 6 m, stories of 4 m, fixed bases, W250x33 "
              "columns and W410x46 beams, factored loads of 30 kN and 20 kN at the two levels and 30 and 18 kN/m "
              "on the beams. Find columns for which every member passes the check and the story drift under "
              "service loads (0.625 times the factored drift) meets the owner's limit. Report the sections and the drift.")
FRAME_SPEC = dict(bays=2, stories=2, bay_width_m=6.0, story_height_m=4.0, column_section="W250x33",
                  beam_section="W410x46", base="fixed", story_loads_kN=[30.0, 20.0], beam_loads_kN_m=[30.0, 18.0])
COLUMNS = ["C01", "C02", "C11", "C12", "C21", "C22"]
SEGMENTS = ["instructions", "tool descriptions", "task and current state", "retrieved knowledge", "history"]
SEGMENT_COLORS = {"instructions": "#5F6B76", "tool descriptions": "#9AA5B1", "task and current state": "#0072B2",
                  "retrieved knowledge": "#00795C", "history": "#C8730A"}


def drift_limit_mm(story_height_m: float = 4.0, ratio: float = 440) -> float:
    """Clause 4.6 of the Mini Design Guide as arithmetic: the story height divided by 440 (teaching value)."""
    return story_height_m * 1000 / ratio


def frame_script() -> list[tuple[str, dict]]:
    """Twelve tool calls that a loop could make on the frame task: W250x33 columns fail, W250x45
    pass, then the lighter W310x39 is tried and also passes. Written by hand: it is the layout of
    a run, not a record of what a model chose."""
    limit = round(drift_limit_mm(), 2)
    check = {"model_id": "F1", "drift_limit_mm": limit, "drift_factor": 0.625}
    return [
        ("search_guide", {"question": "What is the limit on story drift under wind load?"}),
        ("create_frame", {"model_id": "F1", **FRAME_SPEC}),
        ("run_analysis", {"model_id": "F1"}),
        ("get_results", {"model_id": "F1"}),
        ("check_members", dict(check)),
        ("list_sections", {}),
        ("set_sections", {"model_id": "F1", "sections": {c: "W250x45" for c in COLUMNS}}),
        ("run_analysis", {"model_id": "F1"}),
        ("check_members", dict(check)),
        ("set_sections", {"model_id": "F1", "sections": {c: "W310x39" for c in COLUMNS}}),   # lighter, also passes
        ("run_analysis", {"model_id": "F1"}),
        ("check_members", dict(check)),
    ]


def frame_declarations() -> list[dict]:
    """The function declarations of the Session 9 frame server's tools, plus search_guide."""
    import asyncio
    from cekit.server import frame_server
    from cekit.server.bridge import to_declaration
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:            # a thread of its own: a notebook already runs an event loop
        listed = pool.submit(asyncio.run, frame_server.server.list_tools()).result()
    tools = getattr(listed, "tools", listed)
    return [to_declaration(t) for t in tools] + [KNOWLEDGE_DECLARATIONS[0]]


def one_line(name: str, result: dict) -> str:
    """One step of history shortened by code: the tool and what its result settled."""
    if name == "search_guide":
        return "search_guide: " + ", ".join(f"clause {c['clause']}" for c in result["clauses"])
    if "error" in result and result.get("status") == "error":
        return f"{name}: error {result['error']['code']}"
    keep = {k: result[k] for k in ("revision", "passes", "drift_passes", "story_drifts_mm", "governing_ratio",
                                   "sway_by_level_mm") if k in result}
    if "read_back" in result and result["read_back"]:
        keep["now"] = result["read_back"]["text"]
    return f"{name}: {json.dumps(keep)}"


def scripted_context(long_results: bool, digest_state: bool = False, keep_last: int | None = None,
                     search=None) -> list[dict]:
    """Run the twelve scripted calls on the frame server's own tool functions and record, for every
    step, the characters each part of the context would hold when that call is made.

    long_results   results with every value (detail=true) and five whole clauses from the search;
                   false: the server's digests and the one closest clause (control 1)
    digest_state   the context carries a fresh summary of the model, written by code (control 2)
    keep_last      steps older than the last `keep_last` are replaced by one line each (control 3)

    Returns one dict per step: the characters per segment, their total, and the characters that
    had already been sent at the step before (`repeated`).
    """
    from cekit.server.bridge import SYSTEM
    from cekit.server.exchange import local_caller
    call = local_caller("course")
    call("close_model", {"model_id": "F1"})
    fixed = {"instructions": len(SYSTEM), "tool descriptions": len(json.dumps(frame_declarations()))}
    history: list[tuple[str, str, str]] = []         # (the call, its result, its one-line form)
    revision, steps, state, previous_total = None, [], "", 0
    for k, (name, args) in enumerate(frame_script(), start=1):
        old = history[:-keep_last] if keep_last is not None and len(history) > keep_last else []
        recent = history[len(old):]
        knowledge = sum(len(c) + len(r) for c, r, _ in recent if c.startswith('{"name": "search_guide"'))
        hist = sum(len(line) for _, _, line in old) + sum(len(c) + len(r) for c, r, _ in recent) - knowledge
        row = {"step": k, "tool": name, **fixed, "task and current state": len(FRAME_TASK) + len(state),
               "retrieved knowledge": knowledge, "history": hist}
        row["total"] = sum(row[s] for s in SEGMENTS)
        row["repeated"] = min(previous_total, row["total"])
        previous_total = row["total"]
        steps.append(row)
        if name == "search_guide":
            found = search(args["question"], 5 if long_results else 1)
            result = {"clauses": [{"clause": p["id"], "title": p["title"], "text": p["text"]} for p in found]}
        else:
            if name in ("run_analysis", "get_results", "check_members", "set_sections"):
                args = {**args, "expected_revision": revision}
            if long_results and name in ("get_results",):
                args = {**args, "detail": True}
            result = call(name, args)
            revision = result.get("revision") if result.get("revision") is not None else revision
            if long_results and name in ("create_frame", "set_sections", "run_analysis"):
                result = {**result, "model": call("get_summary", {"model_id": "F1", "detail": True})}
        history.append((json.dumps({"name": name, "args": args}), json.dumps(result), one_line(name, result)))
        if digest_state and revision is not None:
            state = json.dumps(call("get_summary", {"model_id": "F1"}))
    scripted_context.last_result = result                    # kept for the notebook to show
    scripted_context.last_state = state
    scripted_context.last_lines = [line for _, _, line in history]
    return steps


def repeated_share(steps: list[dict]) -> float:
    """The share of all characters sent over the run that had already been sent at an earlier step."""
    return sum(s["repeated"] for s in steps) / sum(s["total"] for s in steps)


def plot_context_bars(before: list[dict], after: list[dict], at=(1, 4, 8, 12), axes=None):
    """One stacked bar per step, five segments, the total at the bar end; then the
    same steps after the three controls. Characters counted by code on the scripted sequence."""
    import matplotlib.pyplot as plt
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(8.6, 5.4), sharex=True)
    for ax, steps, title in zip(axes, (before, after), ("long results, the whole history kept",
                                                         "after the three controls")):
        rows = [s for s in steps if s["step"] in at][::-1]
        left = np.zeros(len(rows))
        names = [f"step {s['step']}" for s in rows]
        for segment in SEGMENTS:
            widths = np.array([s[segment] for s in rows], dtype=float)
            ax.barh(names, widths, left=left, color=SEGMENT_COLORS[segment], edgecolor="white", label=segment)
            left += widths
        for y, s in enumerate(rows):
            ax.text(s["total"] + 300, y, f"{s['total']:,} characters, about {estimate_tokens(s['total']):,} tokens",
                    va="center", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    axes[-1].set_xlabel("characters in the context when the call is made (counted by code; tokens are an estimate)")
    axes[0].set_xlim(0, max(s["total"] for s in before) * 1.5)
    return axes


def run_frame_agent(client, search, short_results: bool) -> dict:
    """The frame task run by a model (for the measured tables; it needs the service or saved replies).
    The tools are the frame server's own functions, called in this process, plus search_guide."""
    from cekit.server.bridge import SYSTEM
    from cekit.server.exchange import local_caller
    call = local_caller("course")
    call("close_model", {"model_id": "F1"})
    declarations = frame_declarations()

    def tool(name):
        def run(**args):
            if not short_results and name in ("get_results", "get_summary"):
                args = {**args, "detail": True}
            return call(name, args)
        return run

    functions = {d["name"]: tool(d["name"]) for d in declarations}
    functions["search_guide"] = lambda question: {"clauses": [
        {"clause": p["id"], "title": p["title"], "text": p["text"]} for p in search(question, 1 if short_results else 5)]}
    run = run_agent(client, FRAME_TASK, functions, declarations, system=SYSTEM, max_steps=16, show=False)
    return {"steps": len(run["usage"]), "usage": run["usage"], "answer": run["answer"],
            "tools_called": [t["tool"] for t in run["trace"]]}


# ---- 5. retrieval pieces that the notebook and the lab share ---------------------------
def fixed_size_pieces(text: str, size: int = 300) -> list[str]:
    """The other way to cut a document: every `size` characters, wherever that falls."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def word_cosine(a: str, b: str) -> float:
    """Cosine similarity of two texts on word counts alone (no model): 0 when they share no word."""
    vectors = WordVectors([a, b])
    E = vectors.E.toarray()
    lengths = np.linalg.norm(E[0]) * np.linalg.norm(E[1])
    return float(E[0] @ E[1] / lengths) if lengths else 0.0


def by_source(pieces: list[dict], source: str = "guide") -> list[dict]:
    """Only the pieces of one document: the filter by document number that a collection allows."""
    return [p for p in pieces if p.get("source", "guide") == source]


def with_references(found: list[dict], all_pieces: list[dict]) -> list[dict]:
    """The pieces found plus the guide clauses they refer to, one step out (Algorithm A11, step 3).
    Only references inside the guide are followed: a filler clause that says 'clause 4.2' means
    its own project's clause 4.2, which is not the guide's."""
    by_id = {p["id"]: p for p in all_pieces if p.get("source", "guide") == "guide"}
    out = list(found)
    for p in found:
        if p.get("source", "guide") != "guide":
            continue
        for ref in guide.clause_references(p):
            if ref in by_id and by_id[ref] not in out:
                out.append(by_id[ref])
    return out


def search_tool(retrieve, k: int = 3):
    """`search_guide(question)` as a tool: the k closest clauses, each with its number and text."""
    def search_guide(question: str) -> dict:
        return {"clauses": [{"clause": p["id"], "title": p["title"], "text": p["text"]} for p in retrieve(question, k)]}
    return search_guide


def word_retriever(pieces: list[dict]):
    """A retriever on word counts (no model): retrieve(question, k) -> the k closest pieces."""
    words = WordVectors([piece_text(p) for p in pieces])

    def retrieve(question: str, k: int = 5) -> list[dict]:
        return [p for p, _ in top_pieces(pieces, words.E, words.vector(question), k)]
    return retrieve


def word_search_table(sizes=(0, 10, 100, 1000), questions: list[dict] | None = None) -> list[dict]:
    """What code alone can say at each size of the collection, with word search and 5 pieces:
    pieces in the collection, characters sent per question when everything is pasted and when
    only the 5 pieces are sent, right clause among the 5, and pieces from other projects."""
    questions = questions or load_questions()
    rows = []
    for size in sizes:
        pieces = guide_pieces() if size == 0 else collection(size)
        retrieve = word_retriever(pieces)
        found = [retrieve(q["question"], 5) for q in questions]
        scored = [retrieval_row(q, f) for q, f in zip(questions, found)]
        rows.append({"pages": size or "guide alone", "pieces": len(pieces),
                     "chars_pasted": sum(len(piece_text(p)) + 2 for p in pieces),
                     "chars_retrieved": round(sum(sum(len(piece_text(p)) + 2 for p in f) for f in found) / len(found)),
                     "right_clause": count(scored, "answer_clause"),
                     "other_project_pieces": (sum(r["other_projects"] for r in scored), 5 * len(scored)),
                     "rows": scored})
    return rows


# ---- 6. the measured experiments (they need the service or saved replies) ---------------
from pydantic import BaseModel, Field  # noqa: E402


class Answer(BaseModel):
    """The structured answer of step B."""
    text: str = Field(description="The answer, with the clause number after each statement.")
    clauses_used: list[str] = Field(description="Numbers of the clauses the answer uses, for example 4.3.")
    found: bool = Field(description="False when the answer is not in the clauses given.")


RULES = ("Answer only from the clauses below. Give the clause number for each statement. "
         "If the answer is not in these clauses, set found to false and write: not in the provided text.")
RULES_NO_DOCUMENT = ("Answer the question. Give the source of each value if you can. "
                     "If you cannot answer it, set found to false.")
PRICE_EMBED_USD = 0.20                     # per million tokens, paid tier, checked 2026-11-18


def grounding_problems(answer: Answer, sent: list[dict]) -> list[str]:
    """The grounding check of step B: at least one clause is cited, every cited clause was sent,
    every number is in a cited clause."""
    sent_ids = {p["id"]: p for p in sent}
    problems = [f"cites clause {c}, which was not sent" for c in answer.clauses_used if c not in sent_ids]
    if not answer.clauses_used:
        problems.append("cites no clause")
    cited = numbers_in(" ".join(sent_ids[c]["text"] for c in answer.clauses_used if c in sent_ids))
    stated = numbers_in(answer.text) - set(answer.clauses_used)   # "(4.3)" names a clause, it is not a value
    problems += [f"the number {n} is in no cited clause" for n in sorted(stated) if n not in cited]
    return problems if answer.found else []


def answer_with_usage(client, question: str, sent: list[dict] | None) -> tuple[Answer, dict]:
    """The call of step B (or, with sent=None, the same question with no document), with its usage."""
    import time
    if sent is None:
        contents = f"{RULES_NO_DOCUMENT}\n\nQuestion: {question}"
    else:
        contents = f"{RULES}\n\nQuestion: {question}\n\nClauses:\n" + "\n\n".join(piece_text(p) for p in sent)
    start = time.perf_counter()
    response = client.models.generate_content(
        model=MODEL, contents=contents,
        config={"response_mime_type": "application/json", "response_json_schema": Answer.model_json_schema()})
    seconds = time.perf_counter() - start
    u = response.usage_metadata
    usage = {"tokens_in": u.prompt_token_count or 0,
             "tokens_out": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
             "seconds": round(seconds, 2)}
    return Answer.model_validate_json(response.text), usage


def embedding_retriever(client, pieces: list[dict], name: str):
    """retrieve(question, k) on real embeddings, saved as recorded/embeddings_<name>.npy.
    With no saved table and no service it raises MissingReplyError: a table of word counts must
    never stand in for embeddings inside a measured experiment."""
    E, to_vector, kind = clause_vectors(client, pieces, name, embed_new=True, quiet=True)
    if kind != "embeddings":
        raise MissingReplyError(f"the embeddings of '{name}' are not recorded and no API key is set")

    def retrieve(question: str, k: int = 5) -> list[dict]:
        return [p for p, _ in top_pieces(pieces, E, to_vector(question), k)]
    return retrieve


def _row(case, arm, answer, usage, sent=None, extra_cost=0.0):
    cost = (usage["tokens_in"] * PRICE_IN_USD + usage["tokens_out"] * PRICE_OUT_USD) / 1e6 + extra_cost
    row = {"id": case["id"], "part": case["part"], "kind": case["kind"], "arm": arm,
           "found": answer.found, "clauses_used": answer.clauses_used, "text": answer.text,
           "right": answer_is_right(case, answer), "cost_usd": cost, **usage,
           "cites_other_project": any("-" in c for c in answer.clauses_used)}
    if sent is not None:
        row["grounding_problems"] = grounding_problems(answer, sent)
        row["sent"] = [p["id"] for p in sent]
        truth = case["truth"]["clauses"]
        row["right_clause_sent"] = (truth[0] in row["sent"]) if truth else None
    return row


def run_three_sentences(client, sentences: list[str]) -> dict:
    """The three similarity numbers of 11.2 from the embedding model (3 embedding calls)."""
    A, B, C = (embed(client, s) for s in sentences)
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    return {"n": 3, "sentences": sentences, "embedding_model": EMBEDDING_MODEL,
            "pairs": {"first and second": round(cos(A, B), 3), "first and third": round(cos(A, C), 3),
                      "second and third": round(cos(B, C), 3)}}


def run_three_rows(client, questions: list[dict] | None = None) -> dict:
    """11.2-7: the 18 questions three ways: no document, the whole guide pasted, retrieval of 5."""
    questions = questions or load_questions()
    pieces = guide_pieces()
    retrieve = embedding_retriever(client, pieces, "guide")
    rows = []
    for case in questions:
        rows.append(_row(case, "no document", *answer_with_usage(client, case["question"], None)))
        rows.append(_row(case, "guide pasted", *answer_with_usage(client, case["question"], pieces), sent=pieces))
        sent = retrieve(case["question"], 5)
        embed_cost = estimate_tokens(case["question"]) * PRICE_EMBED_USD / 1e6
        rows.append(_row(case, "retrieval", *answer_with_usage(client, case["question"], sent), sent=sent,
                         extra_cost=embed_cost))
    return {"n_questions": len(questions), "embedding_model": EMBEDDING_MODEL, "rows": rows}


def three_counts(rows: list[dict], arm: str) -> dict:
    """The counts of one arm: right clause sent (of 15), answers right (of 18), 'not found' said
    where right (of 3), and the mean cost per question."""
    mine = [r for r in rows if r["arm"] == arm]
    answerable = [r for r in mine if r["kind"] != "not_in_guide"]
    clause = [r["right_clause_sent"] for r in answerable if r.get("right_clause_sent") is not None]
    return {"arm": arm, "right clause sent": (sum(clause), len(clause)) if clause else None,
            "answers right": (sum(r["right"] for r in mine), len(mine)),
            "'not found' said where right": (sum(r["right"] for r in mine if r["kind"] == "not_in_guide"),
                                             sum(r["kind"] == "not_in_guide" for r in mine)),
            "cost per question, USD": sum(r["cost_usd"] for r in mine) / len(mine)}


def run_collection(client, sizes=(10, 100, 1000), questions: list[dict] | None = None) -> dict:
    """11.2-7a: the guide inside growing collections; everything pasted against retrieval of 5."""
    questions = questions or load_questions()
    rows = []
    for size in sizes:
        pieces = collection(size)
        retrieve = embedding_retriever(client, pieces, f"collection_{size}")
        for case in questions:
            row = _row(case, "everything pasted", *answer_with_usage(client, case["question"], pieces), sent=pieces)
            rows.append({**row, "pages": size})
            sent = retrieve(case["question"], 5)
            row = _row(case, "retrieval", *answer_with_usage(client, case["question"], sent), sent=sent,
                       extra_cost=estimate_tokens(case["question"]) * PRICE_EMBED_USD / 1e6)
            rows.append({**row, "pages": size})
    return {"sizes": list(sizes), "embedding_model": EMBEDDING_MODEL, "rows": rows}


def run_graph(client, runs: int = 3) -> dict:
    """11.3-4: the four two-clause questions, retrieval of 5 with and without the referenced clauses."""
    pieces = guide_pieces()
    retrieve = embedding_retriever(client, pieces, "guide")
    rows = []
    for case in [q for q in load_questions() if q["kind"] == "two_clauses"]:
        found = retrieve(case["question"], 5)
        for arm, sent in (("5 pieces", found), ("5 pieces and their references", with_references(found, pieces))):
            for _ in range(runs):
                rows.append(_row(case, arm, *answer_with_usage(client, case["question"], sent), sent=sent))
    return {"runs_per_question": runs, "embedding_model": EMBEDDING_MODEL, "rows": rows}


def run_frame(client, search) -> dict:
    """11.4-1 and 11.4-3: the frame task run by the model with long results and with short ones."""
    out = {}
    for name, short in (("long results", False), ("short results", True)):
        out[name] = run_frame_agent(client, search, short_results=short)
    return out


def run_step_d(client, task: str, functions: dict, declarations: list[dict], n: int = 10) -> dict:
    """Step D run n times: did the agent look the limit up before it chose, and which section did it end with?
    Each run gets an empty notes file of its own, so that no run reads what an earlier run saved."""
    import tempfile
    runs = []
    for _ in range(n):
        memory = Notes(Path(tempfile.mkdtemp()) / "notes.jsonl")
        fresh = {**functions, "save_note": memory.save_note, "read_notes": memory.read_notes}
        run = run_agent(client, task, fresh, declarations, show=False)
        tools = [t["tool"] for t in run["trace"]]
        sized = [t for t in run["trace"] if t["tool"] in ("select_beam", "check_beam")]
        first_size = tools.index(sized[0]["tool"]) if sized else None
        runs.append({"tools": tools,
                     "searched_first": "search_guide" in tools[:first_size] if sized else False,
                     "ratios": [t["args"].get("deflection_ratio") for t in sized],
                     "last_section": sized[-1]["result"].get("section") if sized else None,
                     "answer": run["answer"]})
    return {"n": n, "task": task, "runs": runs}


# ---- 7. the lab's checks ----------------------------------------------------------------
def check(label_: str, got, expected) -> bool:
    ok = got == expected
    print(f"{'ok  ' if ok else 'NOT YET'}  {label_}: {got!r}" + ("" if ok else f"   (expected {expected!r})"))
    return ok


def reference_references() -> dict[str, list[str]]:
    """The clause-reference graph of the guide, built by cekit (the lab's reference)."""
    return {c["id"]: refs for c in guide.load_clauses() if (refs := guide.clause_references(c))}


def show_counts(c: dict) -> str:
    """One line for the counts of three_counts."""
    clause = "none sent" if c["right clause sent"] is None else "%d of %d" % c["right clause sent"]
    return (f"{c['arm']:13s} right clause sent {clause:9s} | answers right %d of %d | " % c["answers right"]
            + "'not in the provided text' where right %d of %d | " % c["'not found' said where right"]
            + f"${c['cost per question, USD']:.4f} per question")
