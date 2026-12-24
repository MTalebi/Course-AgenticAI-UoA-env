"""The protocol test of the frame server: a real client, a real server process, no model.

    python -m cekit.server.protocol_check [--backend pynite|course] [--verbose]

It starts `cekit.server.frame_server` as a separate process (pattern P20) and
checks, through the protocol alone:

1. the tool list: every expected tool, each with a description and a query or
   action label; and the one resource, the input schema of a frame model;
2. every tool, called once on the portal frame E3, with the fixed envelope in
   every result and the checked sway of 6.437 mm;
3. read-back: a section change reports the old value, the new value, and the
   new revision;
4. a stale revision is refused with the current revision and a recovery hint,
   and results of an older revision are refused;
5. a wrong input is refused with a message a reader can act on.

Exit code 0 when every check passes. If a server is wrong here, no model will
fix it: run this before connecting an agent.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from cekit.server.workspace import ENVELOPE_KEYS

QUERY_TOOLS = {"get_summary", "get_results", "check_members", "diagnose", "render_view", "list_sections"}
ACTION_TOOLS = {"create_frame", "create_model", "close_model", "set_section", "set_sections", "set_support",
                "add_load", "add_node", "add_member", "run_analysis"}
SCHEMA_URI = "frame://input-schema"
E3_SWAY_MM = 6.437  # portal frame E3 from section names (01_Examples_and_Toolkit.md, Section 4)
PORTAL = dict(bays=1, stories=1, bay_width_m=6.0, story_height_m=4.0, column_section="W250x73",
              beam_section="W410x60", base="fixed", story_loads_kN=[40.0], beam_loads_kN_m=[24.0])


def server_command(backend: str) -> list[str]:
    """The command that starts the frame server with the Python that runs this file."""
    return [sys.executable, "-m", "cekit.server.frame_server", "--backend", backend]


@asynccontextmanager
async def open_session(backend: str = "pynite", verbose: bool = False) -> AsyncIterator[ClientSession]:
    """Start the frame server as a process and yield an initialized client session (pattern P20)."""
    command = server_command(backend)
    params = StdioServerParameters(command=command[0], args=command[1:])
    with open(os.devnull, "w") as quiet:
        async with stdio_client(params, errlog=sys.stderr if verbose else quiet) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


def need(condition: bool, message: str) -> None:
    """One check: stop with the message when the condition does not hold."""
    if not condition:
        raise AssertionError(message)


class Checker:
    """Calls tools through the session, checks the envelope of every result, and keeps a log."""

    def __init__(self, session: ClientSession) -> None:
        self.session = session
        self.called: set[str] = set()
        self.log: list[str] = []

    def passed(self, line: str) -> None:
        self.log.append(f"ok   {line}")

    async def call(self, name: str, **arguments: Any) -> dict:
        """A call that must succeed; returns the envelope."""
        result = await self.session.call_tool(name, arguments)
        self.called.add(name)
        text = " ".join(c.text for c in result.content if c.type == "text")
        need(not result.is_error, f"{name} failed: {text}")
        envelope = result.structured_content
        need(isinstance(envelope, dict) and all(key in envelope for key in ENVELOPE_KEYS),
             f"{name}: the result lacks an envelope key {ENVELOPE_KEYS}: {envelope}")
        need(json.loads(text.split("\n")[0]) == envelope, f"{name}: text and structured content differ")
        return envelope

    async def refused(self, name: str, code: str, **arguments: Any) -> dict:
        """A call the adapter must refuse; returns the `error` part of the envelope."""
        result = await self.session.call_tool(name, arguments)
        envelope = result.structured_content or {}
        need(result.is_error and envelope.get("status") == "error", f"{name} should have been refused: {envelope}")
        need(all(key in envelope for key in (*ENVELOPE_KEYS, "error")), f"{name}: incomplete error envelope")
        error = envelope["error"]
        need(error["code"] == code, f"{name}: expected {code}, got {error['code']}: {error['message']}")
        need(bool(error["message"]) and bool(error["recovery"]), f"{name}: no message or no recovery hint")
        return error


async def check_listing(c: Checker) -> None:
    tools = {tool.name: tool for tool in (await c.session.list_tools()).tools}
    need(set(tools) == QUERY_TOOLS | ACTION_TOOLS, f"tool list differs: {sorted(tools)}")
    for name, tool in tools.items():
        need(bool(tool.description), f"{name} has no description")
        need(tool.input_schema.get("type") == "object", f"{name} has no input schema")
        need(tool.annotations is not None and tool.annotations.read_only_hint == (name in QUERY_TOOLS),
             f"{name} is not labeled as {'a query' if name in QUERY_TOOLS else 'an action'}")
    c.passed(f"{len(tools)} tools listed: {len(QUERY_TOOLS)} queries, {len(ACTION_TOOLS)} actions")
    resources = [str(r.uri) for r in (await c.session.list_resources()).resources]
    need(SCHEMA_URI in resources, f"resource {SCHEMA_URI} is not offered: {resources}")
    schema = json.loads((await c.session.read_resource(SCHEMA_URI)).contents[0].text)
    need({"nodes", "members", "supports"} <= set(schema["properties"]), "the resource is not the frame model schema")
    c.passed(f"resource {SCHEMA_URI} is the input schema of a frame model")


async def check_portal(c: Checker, backend: str) -> None:
    """Create E3 with the coarse tool, analyze it, and read it in every way."""
    made = await c.call("create_frame", model_id="portal", **PORTAL)
    need(made["revision"] == 1 and made["read_back"]["now"] == {"nodes": 4, "members": 3, "supports": 2},
         f"create_frame read-back: {made}")
    summary = await c.call("get_summary", model_id="portal")
    need((summary["nodes"], summary["members"], summary["revision"]) == (4, 3, 1), f"summary: {summary}")
    c.passed("create_frame and get_summary: 4 nodes, 3 members, revision 1")
    run = await c.call("run_analysis", model_id="portal", expected_revision=1)
    need(abs(run["sway_by_level_mm"][0] - E3_SWAY_MM) < 0.0005, f"sway {run['sway_by_level_mm']} is not {E3_SWAY_MM}")
    need(run["verified"] is True and run["equilibrium_error_kN"] < 1e-6, f"analysis not verified: {run}")
    if backend == "pynite":
        need(run["cross_check_error_percent"] < 0.01, f"the two solvers differ: {run['cross_check_error_percent']}")
    c.passed(f"run_analysis: sway {run['sway_by_level_mm'][0]:.3f} mm, verified, "
             f"cross-check {run['cross_check_error_percent']} percent")
    short = await c.call("get_results", model_id="portal", expected_revision=1)
    long = await c.call("get_results", model_id="portal", expected_revision=1, detail=True)
    need(len(short["worst_members"]) == 3 and "displacements" in long and "displacements" not in short,
         "get_results: the short and the long form are not as described")
    check = await c.call("check_members", model_id="portal", expected_revision=1, drift_limit_mm=8.0, drift_factor=0.625)
    need(check["passes"] is True and abs(check["governing_ratio"] - 0.294) < 0.001, f"check_members: {check}")
    c.passed("get_results (short and long) and check_members: governing ratio 0.294, passes")
    view = await c.session.call_tool("render_view", {"model_id": "portal"})
    c.called.add("render_view")
    need(not view.is_error and [part.type for part in view.content] == ["text", "image"], "render_view: no image")
    need((await c.call("diagnose", model_id="portal"))["stable"] is True, "diagnose: E3 reported unstable")
    need((await c.call("list_sections", max_depth_mm=320.0))["count"] == 8, "list_sections: expected 8 shapes")
    c.passed("render_view returns an image; diagnose: stable; list_sections: 8 shapes up to 320 mm deep")


async def check_reflection(c: Checker) -> None:
    """Read-back, the revision number, and the two refusals built on it."""
    change = await c.call("set_section", model_id="portal", member="B11", section="w410x46", expected_revision=1)
    back = change["read_back"]
    need(back["now"] == {"section": "W410x46"} and back["was"] == {"section": "W410x60"} and back["revision"] == 2,
         f"set_section read-back: {back}")
    need(back["text"] == "B11 is now W410x46 (was W410x60); revision 2", f"read-back text: {back['text']}")
    c.passed(f"read-back: {back['text']}")
    stale = await c.refused("set_section", "StaleRevisionError", model_id="portal", member="B11",
                            section="W410x60", expected_revision=1)
    need("revision 2" in stale["message"] and "expected_revision=2" in stale["recovery"], f"stale message: {stale}")
    c.passed(f"stale revision refused: {stale['message']}")
    old = await c.refused("get_results", "StaleResultsError", model_id="portal", expected_revision=2)
    need("revision 1" in old["message"] and "revision 2" in old["message"], f"stale results message: {old}")
    await c.refused("check_members", "StaleResultsError", model_id="portal", expected_revision=1)
    c.passed(f"stale results refused: {old['message']}")
    batch = await c.call("set_sections", model_id="portal", sections={"C01": "W310x39", "C11": "W310x39"},
                         expected_revision=2)
    pin = await c.call("set_support", model_id="portal", node="N00", ux=True, uy=True, rz=False, expected_revision=3)
    load = await c.call("add_load", model_id="portal", expected_revision=4, node="N01", fx_kN=20.0)
    need(batch["read_back"]["was"] == {"C01": "W250x73", "C11": "W250x73"}, f"set_sections: {batch}")
    need(pin["read_back"]["now"]["rz"] is False and pin["read_back"]["was"]["rz"] is True, f"set_support: {pin}")
    need(load["read_back"]["now"]["fx_kN"] == 60.0 and load["revision"] == 5, f"add_load: {load}")
    again = await c.call("run_analysis", model_id="portal", expected_revision=5)
    need(again["results_revision"] == 5 and again["verified"] is True, f"second analysis: {again}")
    c.passed("set_sections, set_support, add_load: each reports before and after; analysis of revision 5 verified")


async def check_wrong_inputs(c: Checker) -> None:
    """Three wrong inputs: each must come back as a result with a readable message, not as a crash."""
    section = await c.refused("set_section", "UnknownNameError", model_id="portal", member="B11",
                              section="W999x1", expected_revision=5)
    need("Closest names" in section["message"], f"unknown section: {section}")
    member = await c.refused("set_section", "UnknownNameError", model_id="portal", member="B7",
                             section="W410x46", expected_revision=5)
    need("Members are C01, C11, B11" in member["message"], f"unknown member: {member}")
    await c.refused("get_summary", "UnknownNameError", model_id="no-such-model")
    typed = await c.session.call_tool("set_section", {"model_id": "portal", "member": "B11",
                                                      "section": "W410x46", "expected_revision": "five"})
    text = " ".join(part.text for part in typed.content if part.type == "text")
    need(typed.is_error and "expected_revision" in text, f"a text where a number belongs was not refused: {text}")
    need((await c.call("get_summary", model_id="portal"))["revision"] == 5, "a refused call changed the model")
    c.passed("wrong inputs refused with a message: unknown section, unknown member, unknown model, wrong type")


async def check_fine_tools(c: Checker) -> None:
    """The fine-grained tools on an empty model, and closing."""
    await c.call("create_model", model_id="small")
    await c.call("add_node", model_id="small", node="A", x_m=0.0, y_m=0.0, expected_revision=1)
    await c.call("add_node", model_id="small", node="B", x_m=3.0, y_m=0.0, expected_revision=2)
    beam = await c.call("add_member", model_id="small", member="AB", start="A", end="B", section="W310x39",
                        expected_revision=3)
    need(beam["read_back"]["now"] == {"start": "A", "end": "B", "section": "W310x39", "kind": "frame"}
         and beam["revision"] == 4, f"add_member: {beam}")
    await c.call("set_support", model_id="small", node="A", ux=True, uy=True, rz=True, expected_revision=4)
    await c.call("add_load", model_id="small", expected_revision=5, node="B", fy_kN=-10.0)
    tip = await c.call("run_analysis", model_id="small", expected_revision=6)
    need(tip["verified"] is True and tip["max_displacement"]["node"] == "B", f"cantilever: {tip}")
    closed = await c.call("close_model", model_id="small")
    need(closed["closed"] is True and closed["open_models"] == ["portal"], f"close_model: {closed}")
    c.passed("create_model, add_node, add_member on an empty model; close_model")


async def check(backend: str = "pynite", verbose: bool = False) -> list[str]:
    """Run every check against a freshly started server; return the log lines. Raises AssertionError."""
    async with open_session(backend, verbose) as session:
        c = Checker(session)
        await check_listing(c)
        await check_portal(c, backend)
        await check_reflection(c)
        await check_wrong_inputs(c)
        await check_fine_tools(c)
        missed = (QUERY_TOOLS | ACTION_TOOLS) - c.called
        need(not missed, f"tools never called: {sorted(missed)}")
        c.passed(f"every tool called at least once ({len(c.called)} tools)")
        return c.log


def run(backend: str = "pynite", verbose: bool = False) -> list[str]:
    """The protocol test from ordinary (not async) code, for example from a test."""
    return anyio.run(check, backend, verbose)


def raw_stdout(backend: str = "pynite", timeout_s: float = 60.0) -> list[str]:
    """Talk to the server with hand-written protocol messages and return every line it printed.

    Used to check that standard output carries protocol messages only: each
    returned line must be one JSON-RPC message. One request is written, then
    one line is read, so the requests are answered in order. The last request
    lacks arguments on purpose: a refusal must not print anything else either.
    """
    hello = {"protocolVersion": "2025-11-25", "capabilities": {},
             "clientInfo": {"name": "raw-check", "version": "0"}}
    calls = [("create_frame", {"model_id": "portal", **PORTAL}),
             ("run_analysis", {"model_id": "portal", "expected_revision": 1}),
             ("render_view", {"model_id": "portal"}),
             ("set_section", {"model_id": "portal"})]
    requests = [{"method": "initialize", "params": hello}]
    requests += [{"method": "tools/call", "params": {"name": name, "arguments": arguments}} for name, arguments in calls]
    server = subprocess.Popen(server_command(backend), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)
    watchdog = threading.Timer(timeout_s, server.kill)  # a server that hangs is stopped
    watchdog.start()
    printed: list[str] = []
    try:
        for ident, request in enumerate(requests, start=1):
            server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": ident, **request}) + "\n")
            if ident == 1:  # the handshake ends with a notification, which gets no answer
                server.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            server.stdin.flush()
            printed.append(server.stdout.readline())
        server.stdin.close()
        printed += server.stdout.read().splitlines()
    finally:
        watchdog.cancel()
        server.kill()
        server.wait()
    return [line.strip() for line in printed if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Protocol test of the frame tool server (no model involved).")
    parser.add_argument("--backend", choices=["pynite", "course"], default="pynite")
    parser.add_argument("--verbose", action="store_true", help="show what the server writes to standard error")
    args = parser.parse_args(argv)
    try:
        for line in run(args.backend, args.verbose):
            print(line)
    except AssertionError as failure:
        print(f"FAIL {failure}")
        return 1
    print(f"Protocol check passed (backend: {args.backend}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
