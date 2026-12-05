"""Pattern P21: a tool server's tools in your own agent loop.

This is the agent loop of Session 7 with two lines changed: the tool list
comes from the server (`session.list_tools()`), and each call goes to the
server (`session.call_tool`). `session` is an open `mcp.ClientSession`, for
example from `cekit.server.protocol_check.open_session()`.

Input schemas. A tool's input schema is JSON Schema; a model service's function
declarations accept only part of it. On 2026-12-04, with google-genai 3.7.0 and
mcp 2.3.0, every schema of the frame server passed the kit's own validation with
no keyword removed (the keywords in use: type, properties, required, title,
default, enum, items, additionalProperties). Whether the service itself accepts
all of them can only be confirmed with a live call, which was not possible on
that day (no key). If the service refuses one, add its name to DROP_KEYWORDS and
record it here: nothing has been dropped so far.
"""

from __future__ import annotations

from typing import Any

from google.genai import types

from cekit.replay import MODEL, connect

SYSTEM = (
    "You work on plane frame models through tools. Read the summary before changing a model. "
    "Pass the current revision with every change, and read what each result says the model now holds. "
    "Take every number in your answer from a tool result, with its unit."
)
DROP_KEYWORDS: tuple[str, ...] = ()  # schema keywords the model service refuses (none recorded)


def _without(schema: Any, drop: tuple[str, ...]) -> Any:
    """A copy of a JSON schema without the named keywords, at every level."""
    if isinstance(schema, dict):
        return {key: _without(value, drop) for key, value in schema.items() if key not in drop}
    if isinstance(schema, list):
        return [_without(item, drop) for item in schema]
    return schema


def to_declaration(tool: Any) -> dict:
    """One tool of the server's list as a function declaration for the model service."""
    return {"name": tool.name, "description": tool.description,
            "parameters": _without(tool.input_schema, DROP_KEYWORDS)}


def _feedback(result: Any) -> Any:
    """What the model reads: the envelope, or the text when the kit refused the input itself."""
    return result.structured_content or " ".join(c.text for c in result.content if c.type == "text")


async def run_agent_with_server(task: str, session: Any, max_steps: int = 12, client: Any = None) -> str:
    """Run the agent loop on `task` with the tools of the server behind `session`.

    One pass of the loop is one call of the model. Returns the model's final
    words, or "stopped: step limit reached". `client` defaults to the course
    client (`cekit.replay.connect()`: live, replay, or stand-in).
    """
    client = client or connect()
    tools = (await session.list_tools()).tools
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=[to_declaration(t) for t in tools])],
        thinking_config=types.ThinkingConfig(thinking_level="medium"),
    )
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]
    for step in range(1, max_steps + 1):
        response = await client.aio.models.generate_content(model=MODEL, contents=contents, config=config)
        contents.append(response.candidates[0].content)      # the model's whole reply, unchanged
        calls = response.function_calls
        if not calls:                                        # the model answered in words
            return response.text
        results = []
        for call in calls:
            result = await session.call_tool(call.name, dict(call.args))
            results.append(types.Part.from_function_response(
                name=call.name,
                response={"result": _feedback(result), "is_error": result.is_error},
                id=call.id))
        contents.append(types.Content(role="user", parts=results))
    return "stopped: step limit reached"
