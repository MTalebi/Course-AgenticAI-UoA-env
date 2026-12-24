"""Code that Chapter 6 (Session 9) needs and that is not the point of its lessons.

- `start_server` keeps a tool server process open across the cells of a notebook.
- `raw_exchange` sends hand-written protocol messages and returns the lines that come back.
- `Traced` records every tool call that goes through a session.
- `sizes_of`, `context_sizes` count the characters of an exchange, with no model.
- `build_with_model`, `in_thread` are the measured experiment: a model builds the five-bay frame three ways (they need real model replies).
- `start_lab_server`, `test_set_section`, `show_test`, `check_build` are the tests and the start of Lab 9;
  `model_build_or_none` is its measured model run.

Nothing here calls a language model except `build_with_model` and `model_build_or_none`, through the
course client.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).parent
FRAME_SERVER = ("-m", "cekit.server.frame_server")
PORTAL = dict(bays=1, stories=1, bay_width_m=6.0, story_height_m=4.0, column_section="W250x73",
              beam_section="W410x60", base="fixed", story_loads_kN=[40.0], beam_loads_kN_m=[24.0])


# ---- a server that stays open across notebook cells ---------------------------------
class OpenServer:
    """One tool server process and one client session, kept open until `stop()`.

    A notebook runs every cell as its own task, and a connection has to be
    closed by the task that opened it. So a background task owns the
    connection (pattern P20 inside `_run`), and the cells only make calls.
    """

    def __init__(self, args: tuple[str, ...] | list[str], cwd: str | Path | None = None) -> None:
        self.params = StdioServerParameters(command=sys.executable, args=list(args),
                                            cwd=str(cwd) if cwd else None)
        self.session: ClientSession | None = None
        self.protocol_version = ""
        self._stop, self._ready = asyncio.Event(), asyncio.Event()
        self._error: BaseException | None = None
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        try:
            with open(os.devnull, "w") as quiet:                     # the server's log goes nowhere
                async with stdio_client(self.params, errlog=quiet) as (read, write):
                    async with ClientSession(read, write) as session:
                        started = await session.initialize()
                        self.protocol_version = str(started.protocol_version)
                        self.session = session
                        self._ready.set()
                        await self._stop.wait()
        except BaseException as error:                               # reported by start()
            self._error = error
            self._ready.set()

    async def start(self) -> "OpenServer":
        self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        if self._error is not None:
            raise RuntimeError(f"The server did not start ({' '.join(self.params.args)}): {self._error!r}")
        return self

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task

    async def call(self, name: str, **arguments: Any) -> dict:
        """Call one tool; return its envelope (or, when the kit refused the input, its text)."""
        result = await self.session.call_tool(name, arguments)
        return feedback(result)


def feedback(result: Any) -> dict:
    """The envelope of a tool result; a refusal by the kit itself becomes a small dictionary."""
    if result.structured_content:
        return result.structured_content
    text = " ".join(part.text for part in result.content if part.type == "text")
    return {"status": "error" if result.is_error else "ok", "text": text}


async def start_server(args: tuple[str, ...] | list[str] = FRAME_SERVER, cwd: str | Path | None = None) -> OpenServer:
    """Start a server process (default: the course's frame server) and keep it open."""
    return await OpenServer(args, cwd).start()


# ---- the protocol's own messages, written by hand -----------------------------------
def raw_exchange(server_args: list[str], requests: list[dict], timeout_s: float = 30.0) -> list[tuple[dict, dict]]:
    """Send JSON-RPC requests to a server on standard input; return (request, reply) pairs.

    The opening handshake of protocol version 2025-11-25 is sent first and is
    not returned. One request is written, then one line is read.
    """
    hello = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
             "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                        "clientInfo": {"name": "by-hand", "version": "0"}}}
    server = subprocess.Popen([sys.executable, *server_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)
    watchdog = threading.Timer(timeout_s, server.kill)
    watchdog.start()
    pairs = []
    try:
        server.stdin.write(json.dumps(hello) + "\n")
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        server.stdin.flush()
        server.stdout.readline()
        for ident, request in enumerate(requests, start=1):
            message = {"jsonrpc": "2.0", "id": ident, **request}
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()
            pairs.append((message, json.loads(server.stdout.readline())))
    finally:
        watchdog.cancel()
        server.kill()
        server.wait()
    return pairs


# ---- a record of every call ----------------------------------------------------------
class Traced:
    """A session that records every tool call: name, arguments, envelope, error flag, characters.

    `only` limits the tools that `list_tools` shows (the host's own choice of
    what to offer the model); calls still go to the same server. `empty_create`
    offers `create_model` for an empty model only: the course server's
    `create_model` also takes a whole model as JSON text, a one-call way around
    the fine tools, which the fine condition of the three-way experiment must not offer.
    """

    def __init__(self, session: Any, only: set[str] | None = None, empty_create: bool = False) -> None:
        self.session, self.only, self.empty_create, self.calls = session, only, empty_create, []

    async def list_tools(self) -> Any:
        listing = await self.session.list_tools()
        if self.only is not None:
            listing.tools = [tool for tool in listing.tools if tool.name in self.only]
        for tool in listing.tools:
            if self.empty_create and tool.name == "create_model":
                tool.input_schema.get("properties", {}).pop("model_json", None)
                tool.description = ("Create an empty model, to be filled with add_node, add_member, "
                                    "set_support, and add_load. Starts at revision 1.")
        return listing

    async def call_tool(self, name: str, arguments: dict) -> Any:
        result = await self.session.call_tool(name, arguments)
        envelope = feedback(result)
        self.calls.append({"tool": name, "arguments": arguments, "envelope": envelope,
                           "is_error": bool(result.is_error),
                           "chars": len(json.dumps(arguments)) + len(json.dumps(envelope))})
        return result

    def show(self) -> None:
        """One line per call: step, tool, the arguments that matter, and the line a reader needs."""
        for step, call in enumerate(self.calls, start=1):
            args = {k: v for k, v in call["arguments"].items() if k != "model_id"}
            print(f"{step:2d} {call['tool']}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
            print(f"      -> {one_line(call['envelope'])}")


def one_line(envelope: dict) -> str:
    """The part of an envelope a reader looks at first."""
    if envelope.get("status") != "ok":
        error = envelope.get("error", {})
        return f"{envelope.get('status', 'error').upper()}: {error.get('message') or envelope.get('text', '')}"
    if "read_back" in envelope:
        return envelope["read_back"]["text"]
    if "sway_by_level_mm" in envelope:
        return (f"revision {envelope['revision']}: sway {envelope['sway_by_level_mm']} mm, verified "
                f"{envelope['verified']}, cross-check {envelope['cross_check_error_percent']} percent")
    if "passes" in envelope:
        return (f"revision {envelope['revision']}: passes {envelope['passes']}, governing ratio "
                f"{envelope['governing_ratio']}, drifts {envelope['story_drifts_mm']} mm")
    if "sections" in envelope:
        return f"{envelope['count']} shapes, lightest first: " + ", ".join(s["name"] for s in envelope["sections"][:4]) + ", ..."
    if "nodes" in envelope:
        return (f"revision {envelope['revision']}: {envelope['nodes']} nodes, {envelope['members']} members, "
                f"sections {envelope['sections_in_use']}")
    return json.dumps(envelope)[:160]


# ---- counting an exchange, with no model ---------------------------------------------
def sizes_of(call: Callable[[str, dict], dict], calls: list[tuple[str, dict]]) -> list[dict]:
    """Make the calls in order (cekit.server.exchange supplies them); one row of sizes per call."""
    from cekit.server.exchange import ExchangeCount

    count, rows = ExchangeCount("sizes"), []
    for name, arguments in calls:
        arguments = count.with_revision(name, arguments)
        envelope = call(name, arguments)
        count.note(arguments, envelope)
        rows.append({"tool": name, "argument_chars": len(json.dumps(arguments)),
                     "result_chars": len(json.dumps(envelope)), "ok": envelope.get("status") == "ok"})
    return rows


def context_sizes(rows: list[dict], task_chars: int = 400) -> list[int]:
    """Characters of context sent at each model call when the model makes these tool calls one by one.

    Call k is sent the task and every earlier call with its result (the agent
    loop of Session 7 sends the history again each time).
    """
    sent, held = [], task_chars
    for row in rows:
        sent.append(held)
        held += row["argument_chars"] + row["result_chars"]
    return sent + [held]                                     # the last call, which writes the answer


# ---- the measured part: a model builds the frame three ways --------------------
FINE_TOOLS = {"create_model", "add_node", "add_member", "set_support", "add_load", "get_summary"}
COARSE_TOOLS = {"create_frame", "get_summary"}
FRAME_IN_WORDS = (
    "Build this frame as model '{model_id}' and stop when get_summary shows it complete. Five bays of 6 m, "
    "four stories of 4 m, with the base of the left column at x = 0 m, y = 0 m (x to the right, y up); "
    "every column W310x97, every beam W410x60, every column base fixed. Horizontal "
    "loads of 30, 30, 30, and 20 kN at levels 1 to 4, at the left column line. Gravity loads on the beams "
    "of 30, 30, 30, and 18 kN/m at levels 1 to 4."
)


def in_thread(async_function: Callable, *args: Any) -> Any:
    """Run an async function to its end from ordinary code, on a thread of its own.

    `cekit.notebook.measured` calls its experiment as an ordinary function,
    and a notebook already has an event loop running.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, async_function, *args).result()


def _same_frame(envelope: dict) -> bool:
    from cekit.frame2d import FrameModel, compare_models, make_frame
    from cekit.server.exchange import FIVE_BY_FOUR

    if "model" not in envelope:
        return False
    return compare_models(make_frame(FIVE_BY_FOUR), FrameModel.model_validate(envelope["model"])).equal


async def model_build(session: Any, way: str, tools: set[str], max_steps: int) -> dict:
    """One build of the five-bay frame by a model, through `session`, with only `tools` offered."""
    from cekit.replay import connect, is_standin
    from cekit.server.bridge import run_agent_with_server

    client = connect()
    traced = Traced(session, only=tools, empty_create=True)       # the fine tools are one item per call
    used = {"in": 0, "out": 0, "calls": 0, "standin": False}
    inner = client.aio.models.generate_content

    async def metered(**request: Any) -> Any:                          # count what each model call used
        response = await inner(**request)
        usage = response.usage_metadata
        used["in"] += (usage.prompt_token_count or 0) if usage else 0
        used["out"] += (usage.candidates_token_count or 0) if usage else 0
        used["calls"] += 1
        used["standin"] = used["standin"] or is_standin(response)
        return response

    class Metered:                                                     # the same client, one method wrapped
        class aio:                                                     # noqa: N801
            class models:                                              # noqa: N801
                generate_content = staticmethod(metered)

    start = time.perf_counter()
    words = await run_agent_with_server(FRAME_IN_WORDS.format(model_id=way), traced, max_steps, Metered)
    seconds = time.perf_counter() - start
    held = feedback(await session.call_tool("get_summary", {"model_id": way, "detail": True}))
    return {"way": way, "model_calls": used["calls"], "tool_calls": len(traced.calls),
            "tokens_in": used["in"], "tokens_out": used["out"], "seconds": round(seconds, 1),
            "correct": _same_frame(held), "standin": used["standin"], "last_words": (words or "")[:200]}


async def _both_builds(max_steps: int) -> list[dict]:
    from cekit.server.protocol_check import open_session

    from cekit.replay import MissingReplyError

    missing = None
    async with open_session("pynite") as session:
        try:
            rows = [await model_build(session, "fine", FINE_TOOLS, max_steps),
                    await model_build(session, "coarse", COARSE_TOOLS, 6)]
        except MissingReplyError as error:          # raised again after the connection is closed
            missing = error
    if missing is not None:
        raise missing
    return rows


SCRIPT_TASK = (
    "Write one Python script that builds this frame and prints it. Reply with the script only, no fences.\n"
    "The frame: five bays of 6 m, four stories of 4 m, with the base of the left column at x = 0 m, y = 0 m "
    "(x to the right, y up); every column W310x97, every beam W410x60, every column "
    "base fixed; horizontal loads of 30, 30, 30, and 20 kN at levels 1 to 4 at the left column line; gravity "
    "loads on the beams of 30, 30, 30, and 18 kN/m at levels 1 to 4.\n"
    "Names: node N21 is on column line 2 at level 1 (both counted from 0); column C12 is on line 1 in story 2 "
    "(from N11 to N12); beam B21 is in bay 2 at level 1 (from N11 to N21).\n"
    "Allowed imports: json, and FrameWorkspace from cekit.server.workspace. Its methods return a dictionary "
    "with 'status', 'revision', and on failure 'error'; pass the revision of the last result as "
    "expected_revision:\n"
    "  ws = FrameWorkspace(); ws.create({'nodes': [], 'members': [], 'supports': []}, 'five')  # revision 1\n"
    "  ws.add_node(model_id, node, x_m, y_m, expected_revision)\n"
    "  ws.add_member(model_id, member, start, end, section, expected_revision)\n"
    "  ws.set_support(model_id, node, ux, uy, rz, expected_revision)\n"
    "  ws.add_load(model_id, expected_revision, node='', fx_kN=0.0, member='', w_kN_m=0.0)\n"
    "End with: print(json.dumps(ws.summary('five', detail=True)['model']))"
)


def script_build(client: Any = None, max_tries: int = 3) -> dict:
    """The third way: the model writes one script; the sandbox runs it; errors go back, at most 3 tries."""
    from cekit.frame2d import FrameModel, compare_models, make_frame
    from cekit.replay import MODEL, connect, is_standin
    from cekit.sandbox import run_script
    from cekit.server.exchange import FIVE_BY_FOUR

    client = client or connect()
    history: list[Any] = [SCRIPT_TASK]
    used = {"in": 0, "out": 0, "standin": False}
    start, correct, tries = time.perf_counter(), False, 0
    for tries in range(1, max_tries + 1):
        response = client.models.generate_content(model=MODEL, contents="\n\n".join(history))
        usage = response.usage_metadata
        used["in"] += (usage.prompt_token_count or 0) if usage else 0
        used["out"] += (usage.candidates_token_count or 0) if usage else 0
        used["standin"] = used["standin"] or is_standin(response)
        code = (response.text or "").strip().removeprefix("```python").removeprefix("```").removesuffix("```")
        ran = run_script(code, timeout_s=60, allowed_imports=("cekit", "json"))
        try:                                                           # the acceptance test, in code
            built = FrameModel.model_validate_json(ran.stdout) if ran.ok else None
            correct = built is not None and compare_models(make_frame(FIVE_BY_FOUR), built).equal
        except ValueError:
            correct = False
        if correct:
            break
        history += [f"Your script:\n{code}", f"What happened when it ran:\n{(ran.stderr or ran.stdout)[-1500:]}\n"
                                              "The frame is not as specified. Send the corrected script."]
    return {"way": "script", "model_calls": tries, "tool_calls": tries, "tokens_in": used["in"],
            "tokens_out": used["out"], "seconds": round(time.perf_counter() - start, 1), "correct": correct,
            "standin": used["standin"], "last_words": ""}


def build_with_model(max_steps: int = 140) -> dict:
    """The three-way experiment with a model: the five-bay frame through the fine tools, through the coarse tool, and by one script.

    Needs real model replies (a key, or recorded runs); `cekit.notebook.measured`
    prints not measured yet otherwise. One run of each way.
    """
    rows = in_thread(_both_builds, max_steps)
    return {"n": 1, "rows": rows + [script_build()]}


async def model_build_or_none(session: Any, way: str, tools: set[str], max_steps: int) -> dict | None:
    """Lab 9, step 4: the same build on your own server; None (and a printed line) with no model replies."""
    from cekit.replay import MissingReplyError

    try:
        row = await model_build(session, way, tools, max_steps)
    except MissingReplyError:
        row = None
    if row is None or row["standin"]:
        print(f"Not measured yet: the {way} build by the model (steps, tokens, seconds, correct). It needs a key.")
        return None
    return row


async def start_lab_server(server_file: str | Path, given_folder: str | Path = HERE) -> OpenServer:
    """Start the server file a lab cell wrote, with the folder of lab09_given.py on its import path."""
    code = (f"import runpy, sys; sys.path.insert(0, {str(Path(given_folder).resolve())!r}); "
            f"runpy.run_path({str(server_file)!r}, run_name='__main__')")
    return await OpenServer(["-c", code]).start()


# ---- Lab 9 ---------------------------------------------------------------------------
async def test_set_section(session: Any, model_id: str = "t2") -> list[tuple[str, bool, str]]:
    """The provided test of Lab 9, step 2. Returns (check, passed, what was seen) lines; never raises.

    It creates the portal frame under `model_id`, changes the beam with the
    right revision, repeats the change with the old revision, and looks at
    what came back each time.
    """
    lines: list[tuple[str, bool, str]] = []

    async def call(name: str, **arguments: Any) -> tuple[dict, bool]:
        result = await session.call_tool(name, arguments)
        return feedback(result), bool(result.is_error)

    await call("create_frame", model_id=model_id, **PORTAL)
    first, failed = await call("set_section", model_id=model_id, member="B11", section="W410x46", expected_revision=1)
    back = first.get("read_back") or {}
    lines.append(("the change is accepted at revision 1", not failed and first.get("status") == "ok",
                  first.get("error", {}).get("message", "") or first.get("text", "") or "ok"))
    lines.append(("the result carries the new revision 2", first.get("revision") == 2, f"revision {first.get('revision')}"))
    lines.append(("read-back: now W410x46, was W410x60",
                  back.get("now") == {"section": "W410x46"} and back.get("was") == {"section": "W410x60"},
                  f"now {back.get('now')}, was {back.get('was')}"))
    lines.append(("one line says what changed", "W410x46" in str(back.get("text", "")) and "W410x60" in str(back.get("text", "")),
                  str(back.get("text", ""))))
    held, _ = await call("get_summary", model_id=model_id)
    lines.append(("the program itself holds W410x46", held.get("sections_in_use", {}).get("W410x46") == 1,
                  f"sections in use {held.get('sections_in_use')}"))
    stale, failed = await call("set_section", model_id=model_id, member="B11", section="W410x60", expected_revision=1)
    message = stale.get("error", {}).get("message", "") or stale.get("text", "")
    lines.append(("a call with revision 1 after the change is refused", failed and stale.get("status") == "error", message[:110]))
    lines.append(("the refusal names the current revision 2", failed and "revision 2" in message, message[:110]))
    held, _ = await call("get_summary", model_id=model_id)
    lines.append(("the refused call changed nothing", held.get("sections_in_use", {}).get("W410x46") == 1
                  and held.get("revision") == 2, f"revision {held.get('revision')}, {held.get('sections_in_use')}"))
    unknown, failed = await call("set_section", model_id=model_id, member="B7", section="W410x46", expected_revision=2)
    message = unknown.get("error", {}).get("message", "") or unknown.get("text", "")
    lines.append(("an unknown member is refused with the list of members", failed and "B11" in message, message[:110]))
    return lines


def show_test(lines: list[tuple[str, bool, str]]) -> bool:
    """Print the lines of a test; return True when every check passed."""
    for check, passed, seen in lines:
        print(f"{'ok  ' if passed else 'NOT YET'}  {check}   [{seen}]")
    done = all(passed for _, passed, _ in lines)
    print(f"\n{sum(p for _, p, _ in lines)} of {len(lines)} checks pass." + ("" if done else "  Step 2 is not done yet."))
    return done


async def check_build(session: Any, model_id: str) -> tuple[bool, str]:
    """The provided test of Lab 9, step 4: is the model on the server the intended five-bay frame?"""
    held = feedback(await session.call_tool("get_summary", {"model_id": model_id, "detail": True}))
    if held.get("status") != "ok":
        return False, "no such model yet"
    counts = f"{held['nodes']} nodes, {held['members']} members, {held['supports']} supports"
    return _same_frame(held), counts
