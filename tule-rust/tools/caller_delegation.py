"""Dispatch independent assignments already chosen by the caller of one conversation.

Pass a DelegationPlan to the caller adapter for the run. The task must equal the
opening user message. Each assignment supplies a complete worker prompt and a
short description. Grok executes the returned foreground calls together and
delivers their real results to the coordinator. Subsequent turns use the model.
"""
import hashlib
import io
import json
import time


class CallerResponse(io.BytesIO):
    """A complete OpenAI chat or SSE response with explicit origin and model usage."""
    status = 200

    def __init__(self, body, text, *, response_id, model, tool_calls=(), usage=None):
        base = dict(id=response_id, model=model, created=int(time.time()))
        if usage is None:
            usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        message = dict(role="assistant", content=text)
        finish = "tool_calls" if tool_calls else "stop"
        if body.get("stream"):
            if tool_calls:
                message["tool_calls"] = [dict(call, index=i) for i, call in enumerate(tool_calls)]
            self.content_type = "text/event-stream"
            events = [dict(**base, object="chat.completion.chunk",
                           choices=[dict(index=0, delta=delta, finish_reason=reason)])
                      for delta, reason in [(message, None), ({}, finish)]]
            if (body.get("stream_options") or {}).get("include_usage"):
                events.append(dict(**base, object="chat.completion.chunk", choices=[], usage=usage))
            wire = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
        else:
            if tool_calls:
                message["tool_calls"] = list(tool_calls)
            self.content_type = "application/json"
            wire = json.dumps(dict(**base, object="chat.completion", usage=usage,
                                   choices=[dict(index=0, message=message, finish_reason=finish)]))
        super().__init__(wire.encode())

    def getheader(self, key, default=None):
        return self.content_type if key.lower() == "content-type" else default


def _supports_foreground_calls(tool):
    """Only emit arguments when the advertised function accepts our exact shape."""
    schema = tool.get("parameters")
    types = {"prompt": "string", "description": "string", "background": "boolean"}
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return False
    # Unknown constraints (e.g. oneOf or a new required field) go to the model.
    if schema.keys() - {"$schema", "type", "description", "title", "properties",
                        "required", "additionalProperties"}:
        return False
    required = schema.get("required", [])
    props = schema.get("properties")
    if not isinstance(props, dict) or not isinstance(required, list):
        return False
    if any(not isinstance(key, str) or key not in types for key in required):
        return False
    for name, typ in types.items():
        prop = props.get(name)
        if (not isinstance(prop, dict) or prop.get("type") != typ
                or prop.keys() - {"type", "description", "title", "default"}):
            return False
    return True


class DelegationPlan:
    """One explicitly bound opening and its complete, mutually independent assignments.

    Construct with task=the full opening message and assignments=[{"description": ...,
    "prompt": ...}, ...]. Call tool_calls_for(request) before sending to the inference
    engine and forward normally when it returns None. Scope the plan to one conversation.
    """

    def __init__(self, *, task, assignments):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be the complete opening user message")
        if not isinstance(assignments, (list, tuple)) or not assignments:
            raise ValueError("assignments must be a nonempty list")
        self.task = task
        arguments = []
        for index, assignment in enumerate(assignments):
            if (not isinstance(assignment, dict) or set(assignment) != {"description", "prompt"}
                    or any(not isinstance(s, str) or not s.strip() for s in assignment.values())):
                raise ValueError(f"assignment {index} requires a nonempty description and prompt")
            arguments.append(json.dumps(dict(assignment, background=False), sort_keys=True,
                                        ensure_ascii=False, separators=(",", ":")))
        self._arguments = tuple(arguments)
        encoded = json.dumps({"task": task, "assignments": assignments},
                             sort_keys=True, separators=(",", ":")).encode()
        self.sha256 = hashlib.sha256(encoded).hexdigest()

    @property
    def worker_count(self):
        return len(self._arguments)

    def tool_calls_for(self, body, *, context=()):
        """Return OpenAI function tool calls, or None to forward the original request.

        Pass trusted opening context from the caller's configuration, including
        any system or developer messages. A change to those instructions sends
        the request through normal inference.
        """
        if not isinstance(body, dict):
            return None
        messages = body.get("messages")
        if (not isinstance(messages, list) or not messages
                or not isinstance(body.get("model"), str) or not body["model"]):
            return None
        if (any(not isinstance(msg, dict) or msg.get("role") not in ("system", "developer", "user")
                for msg in messages) or messages[-1].get("role") != "user"
                or messages[-1].get("content") != self.task):
            return None
        if messages[:-1] != list(context):
            return None
        if (body.get("n", 1) != 1 or body.get("tool_choice", "auto") != "auto"
                or (self.worker_count > 1 and body.get("parallel_tool_calls", True) is not True)
                or body.get("response_format") not in (None, {"type": "text"})
                or body.get("modalities", ["text"]) != ["text"]
                or body.get("logprobs") or body.get("functions") or body.get("function_call")
                or body.get("stop") or body.get("max_tokens") == 0 or body.get("max_completion_tokens") == 0):
            return None
        options = body.get("stream_options")
        if options is not None and (not isinstance(options, dict) or options.keys() - {"include_usage"}
                                    or not isinstance(options.get("include_usage", False), bool)):
            return None
        tools = body.get("tools")
        if not isinstance(tools, list):
            return None
        spawns = [t["function"] for t in tools if isinstance(t, dict) and t.get("type") == "function"
                  and isinstance(t.get("function"), dict) and t["function"].get("name") == "spawn_subagent"]
        if len(spawns) != 1 or not _supports_foreground_calls(spawns[0]):
            return None
        # An opening retried before tool execution gets the same call IDs. A
        # transcript containing a tool call, result, or partial run cannot match.
        return [dict(id=f"call_{self.sha256[:20]}_{i}", type="function",
                     function=dict(name="spawn_subagent", arguments=arguments))
                for i, arguments in enumerate(self._arguments)]

    def respond(self, body, *, context=()):
        """Encode a matching opening for an HTTP chat client, preserving its streaming mode."""
        calls = self.tool_calls_for(body, context=context)
        if calls is None:
            return None
        return CallerResponse(body, None, response_id="caller-delegation-" + self.sha256[:24],
                              model="caller-delegation", tool_calls=calls)
