"""A LangChain chat model that sends every call through the course client (Session 12).

LangGraph and LangChain talk to a model through a "chat model" object. The
service's own chat model, `ChatGoogleGenerativeAI`, calls the network directly,
so a notebook that uses it cannot run from saved replies or from stand-ins.
`CourseChatModel` is the same kind of object with the course client behind it:

    import cekit
    from cekit.graphchat import CourseChatModel

    client = cekit.start()
    model = CourseChatModel(client=client).bind_tools(tools)     # in place of ChatGoogleGenerativeAI(...)
    reply = model.invoke(messages)                               # one API call

Each `invoke` is one `client.models.generate_content` call, so the three modes
of `cekit.replay` apply unchanged: a saved reply, a live call that is saved, or
a labeled stand-in. `is_standin(reply)` is true for a reply built from a
stand-in, and `reply.response_metadata["source"]` says which mode served it.

What it translates, and nothing more:
- a system message becomes the system instruction;
- a human message becomes a user turn (text, and images given as content
  blocks `{"type": "image", "base64": ..., "mime_type": ...}`);
- a model message is sent back as the service returned it, whole (the rule of
  pattern P10: the reply carries data the service wants to see again);
- tool messages become function responses in one user turn;
- tools bound with `bind_tools` become function declarations, and its
  `tool_choice` becomes the service's function-calling mode: "any" (also
  "required" or True) makes the reply call one of the tools, a tool's name
  makes it call that tool, "none" forbids calls, None or "auto" leaves the
  choice to the model. `create_agent(..., response_format=ToolStrategy(...))`
  binds with tool_choice "any", so the structured answer is always a call.

Not supported: streaming, structured output through `with_structured_output`,
and asynchronous calls other than through LangChain's default thread wrapper.
A structured answer from an agent works through a tool:
`create_agent(..., response_format=ToolStrategy(Schema))` (tested).
"""
from __future__ import annotations

import base64
import json
import uuid
from typing import Any, Sequence

from google.genai import types
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field

from .replay import MODEL, connect, is_standin

RAW = "service_content"          # where the service's own reply is kept on an AIMessage


def to_declaration(tool: Any) -> dict:
    """A LangChain tool (or a plain function) as a function declaration of the model service."""
    spec = convert_to_openai_tool(tool)["function"]
    return {"name": spec["name"], "description": spec.get("description", ""),
            "parameters": spec.get("parameters", {"type": "object", "properties": {}})}


def calling_config(tool_choice: Any) -> dict | None:
    """LangChain's tool_choice as the service's function_calling_config (None: the service's default, AUTO)."""
    if tool_choice in (None, False, "auto"):
        return None
    if tool_choice == "none":
        return {"mode": "NONE"}
    if tool_choice in (True, "any", "required"):
        return {"mode": "ANY"}
    if isinstance(tool_choice, dict):                       # {"type": "function", "function": {"name": ...}}
        tool_choice = tool_choice.get("name") or tool_choice.get("function", {}).get("name")
    if isinstance(tool_choice, str) and tool_choice:
        return {"mode": "ANY", "allowed_function_names": [tool_choice]}
    raise ValueError(f"CourseChatModel cannot use tool_choice={tool_choice!r}.")


def _user_parts(content: Any) -> list[types.Part]:
    """The parts of a human message: text, and images given as content blocks."""
    if isinstance(content, str):
        return [types.Part(text=content)]
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(types.Part(text=block))
        elif block.get("type") == "text":
            parts.append(types.Part(text=block["text"]))
        elif block.get("type") == "image" and "base64" in block:
            parts.append(types.Part(inline_data=types.Blob(data=base64.b64decode(block["base64"]),
                                                             mime_type=block["mime_type"])))
        else:
            raise ValueError(f"CourseChatModel cannot send a content block of type {block.get('type')!r}.")
    return parts


def _tool_response(message: ToolMessage) -> types.Part:
    content = message.content
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            pass
    response = content if isinstance(content, dict) else {"result": content}
    call_id = message.tool_call_id if message.tool_call_id and not message.tool_call_id.startswith("call-") else None
    return types.Part.from_function_response(name=message.name or "tool", response=response, id=call_id)


def _model_content(message: AIMessage) -> types.Content:
    """The model's turn as the service returned it, or rebuilt when it did not come from this class."""
    raw = message.additional_kwargs.get(RAW)
    if raw:
        return types.Content.model_validate(raw)
    parts = [types.Part(text=message.content)] if isinstance(message.content, str) and message.content else []
    parts += [types.Part(function_call=types.FunctionCall(name=c["name"], args=c["args"])) for c in message.tool_calls]
    return types.Content(role="model", parts=parts)


def to_contents(messages: Sequence[BaseMessage]) -> tuple[list[types.Content], str | None]:
    """LangChain messages as the `contents` of one request, and the system instruction."""
    system: list[str] = []
    contents: list[types.Content] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            system.append(message.text)
        elif isinstance(message, HumanMessage):
            contents.append(types.Content(role="user", parts=_user_parts(message.content)))
        elif isinstance(message, AIMessage):
            contents.append(_model_content(message))
        elif isinstance(message, ToolMessage):
            part = _tool_response(message)
            last = contents[-1] if contents else None
            if last is not None and last.role == "user" and last.parts and last.parts[0].function_response:
                last.parts.append(part)                 # several results of one model turn share one user turn
            else:
                contents.append(types.Content(role="user", parts=[part]))
        else:
            raise ValueError(f"CourseChatModel cannot send a message of type {type(message).__name__}.")
    return contents, ("\n".join(system) or None)


def to_message(response: Any, source: str = "") -> AIMessage:
    """The service's response as a LangChain message, with the whole reply kept for the next call."""
    content = response.candidates[0].content
    parts = (content.parts if content else None) or []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    turn = uuid.uuid4().hex[:8]          # an id of our own when the service gives none: unique in the whole run
    calls = [{"name": p.function_call.name, "args": dict(p.function_call.args or {}),
              "id": p.function_call.id or f"call-{turn}-{i}", "type": "tool_call"}
             for i, p in enumerate(parts) if p.function_call]
    u = response.usage_metadata
    tokens_in = (u.prompt_token_count or 0) if u else 0
    tokens_out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
    raw = content.model_dump(mode="json", exclude_none=True) if content else {"role": "model", "parts": []}
    return AIMessage(
        content=text, tool_calls=calls, additional_kwargs={RAW: raw},
        response_metadata={"source": source, "standin": is_standin(response), "model": MODEL,
                           "response_id": response.response_id or ""},
        usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out,
                        "total_tokens": tokens_in + tokens_out})


class CourseChatModel(BaseChatModel):
    """The course model as a LangChain chat model: live, replay, or stand-in (see the module text)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Any = Field(default=None, exclude=True)        # a cekit ReplayClient; connect() when None
    declarations: list[dict] = Field(default_factory=list)
    tool_choice: Any = None
    thinking_level: str | None = None

    @property
    def _llm_type(self) -> str:
        return "cekit-course-model"

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any) -> "CourseChatModel":
        """A copy of the model that offers these tools with every call (tool_choice: see the module text)."""
        calling_config(tool_choice)                         # refuse a value it cannot send, here and not later
        return self.model_copy(update={"declarations": [to_declaration(t) for t in tools],
                                       "tool_choice": tool_choice})

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        client = self.client or connect()
        contents, system = to_contents(messages)
        config: dict[str, Any] = {}
        if system:
            config["system_instruction"] = system
        if self.declarations:
            config["tools"] = [{"function_declarations": self.declarations}]
            config["automatic_function_calling"] = {"disable": True}
            mode = calling_config(self.tool_choice)
            if mode:
                config["tool_config"] = {"function_calling_config": mode}
        if self.thinking_level:
            config["thinking_config"] = {"thinking_level": self.thinking_level}
        response = client.models.generate_content(model=MODEL, contents=contents, config=config or None)
        message = to_message(response, getattr(client, "last_source", ""))
        return ChatResult(generations=[ChatGeneration(message=message)])


def message_is_standin(message: Any) -> bool:
    """True when a LangChain message was built from a stand-in reply."""
    return bool(getattr(message, "response_metadata", {}).get("standin"))


__all__ = ["CourseChatModel", "calling_config", "to_contents", "to_declaration", "to_message", "message_is_standin"]
