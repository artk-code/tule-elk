#!/usr/bin/env python3
"""Validate a Grok benchmark configuration without running inference.

Example (capabilities and requests are captured JSON, never rewritten):
  python tools/harness_preflight.py --grok-config /path/config.toml \
    --profile llama3.2:1b --capabilities-file capabilities.json \
    --request initial.json --request followup.json \
    --apply-template-url http://127.0.0.1:18088/apply-template \
    --api-key-env TULEELK_API_KEY --prompt-reserve-tokens 32768 --out preflight.json

Use --inventory with --grok-config to inspect model windows without credentials.
Captured --rendered-template JSON files can replace the live template-only calls.
The prompt reserve must include rendered instructions, tools and tool history;
it is supplied by the caller, not inferred from character counts. Passing this
check proves configuration/protocol compatibility, not long-context correctness
or successful model execution. No tools, schemas, replies or limits are removed.
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import sys
import tomllib
import urllib.error
import urllib.request


class PreflightError(ValueError):
    def __init__(self, errors):
        self.errors = errors if isinstance(errors, list) else [errors]
        super().__init__("; ".join(self.errors))


def positive(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def unlimited(value):
    return value is None or (isinstance(value, int) and not isinstance(value, bool) and value == -1)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def grok_inventory(path):
    """Read only public routing/limit fields; never copy API credentials."""
    data = tomllib.loads(pathlib.Path(path).read_text())
    return {
        alias: {"alias": alias, **{key: profile.get(key) for key in (
            "model", "base_url", "context_window", "max_completion_tokens", "api_backend"
        )}}
        for alias, profile in data.get("model", {}).items()
    }


def unwrap_request(value):
    # Historical benchmark_proxy.py records both original and forwarded JSON.
    return value.get("forwarded", value) if isinstance(value, dict) else value


def schema_issues(schema, supported, max_depth):
    """Check advertised keyword compatibility in schema positions, never data."""
    issues = set()
    pending = [(schema, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > max_depth:
            issues.add("schema nesting exceeds backend limit")
            continue
        if isinstance(value, bool):
            continue
        if not isinstance(value, dict):
            issues.add("subschema must be an object or boolean")
            continue
        unknown = set(value) - supported
        if unknown:
            issues.add("unsupported schema keywords: " + ", ".join(sorted(unknown)))
        for key, child in value.items():
            if key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
                if not isinstance(child, dict):
                    issues.add(key + " must be an object")
                else:
                    pending.extend((item, depth + 1) for item in child.values())
            elif key in ("allOf", "anyOf", "oneOf", "prefixItems"):
                if not isinstance(child, list) or not child:
                    issues.add(key + " must be a nonempty array")
                else:
                    pending.extend((item, depth + 1) for item in child)
            elif key == "items" and isinstance(child, list):
                pending.extend((item, depth + 1) for item in child)
            elif key in ("items", "additionalItems", "additionalProperties", "not", "if", "then", "else", "contains", "propertyNames"):
                pending.append((child, depth + 1))
    return sorted(issues)


def inspect_history(messages, names, max_calls):
    errors, pending, seen = [], {}, set()
    completed = 0
    if not isinstance(messages, list) or not messages:
        return ["messages must be a nonempty array"], 0
    for message in messages:
        if not isinstance(message, dict):
            errors.append("message must be an object")
            continue
        calls = message.get("tool_calls", [])
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            errors.append("message role is unsupported")
        if calls:
            if role != "assistant" or not isinstance(calls, list):
                errors.append("tool_calls must belong to an assistant message")
                continue
            if pending:
                errors.append("assistant call arrives before previous tool replies")
            if max_calls is not None and len(calls) > max_calls:
                errors.append("tool calls per turn exceed backend limit")
            for call in calls:
                if not isinstance(call, dict):
                    errors.append("tool call must be an object")
                    continue
                identity, function = call.get("id"), call.get("function", {})
                if not isinstance(identity, str) or not identity or identity in seen:
                    errors.append("tool call IDs must be present and unique")
                elif call.get("type") != "function" or not isinstance(function, dict) or not isinstance(function.get("name"), str) or function.get("name") not in names:
                    errors.append("tool call must name a declared function")
                else:
                    seen.add(identity)
                    pending[identity] = function["name"]
                    try:
                        arguments = function.get("arguments")
                        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                        if not isinstance(arguments, dict):
                            raise ValueError()
                    except (ValueError, TypeError):
                        errors.append("tool call arguments must be a complete JSON object")
        elif role == "tool":
            identity = message.get("tool_call_id")
            if not isinstance(identity, str) or identity not in pending:
                errors.append("tool reply is unmatched, duplicated or missing its call ID")
            elif not isinstance(message.get("content"), str):
                errors.append("tool reply content must be text")
            else:
                del pending[identity]
                completed += 1
        elif pending:
            errors.append("tool replies are discarded or interrupted in message history")
    if pending:
        errors.append("message history is missing tool replies")
    return errors, completed


def fetch_templates(url, requests, api_key=None):
    """Invoke only the explicitly supplied template endpoint, never generation."""
    if not url.startswith(("http://", "https://")):
        raise PreflightError("template endpoint must be an HTTP or HTTPS URL")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    results = []
    for request in requests:
        call = urllib.request.Request(url, data=json.dumps(unwrap_request(request)).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(call, timeout=60) as response:
                results.append(json.load(response))
        except urllib.error.HTTPError as error:
            raise PreflightError("template validation failed with HTTP " + str(error.code)) from None
    return results


def preflight(profile, capabilities, requests, prompt_reserve_tokens, allow_lower_context=False, rendered_templates=None):
    if not isinstance(profile, dict) or not isinstance(capabilities, dict):
        raise PreflightError("profile and capabilities must be JSON objects")
    errors = []
    context = capabilities.get("context", {})
    if not isinstance(context, dict):
        raise PreflightError("capabilities context must be an object")
    configured, maximum = context.get("configured_tokens"), context.get("model_max_tokens")
    window, budget = profile.get("context_window"), profile.get("max_completion_tokens")
    if not all(positive(v) for v in (configured, maximum, window)):
        errors.append("profile and capabilities must advertise positive context token limits")
    elif configured != window or configured > maximum:
        errors.append("harness context must equal configured server context and not exceed model maximum")
    elif not allow_lower_context and configured != maximum:
        errors.append("full-context baseline requires configured context equal to model maximum")
    if profile.get("output_policy", "unlimited") != "unlimited" or not unlimited(budget):
        errors.append("baseline requires unlimited output; finite caps are development runs only")
    if not positive(prompt_reserve_tokens):
        errors.append("a positive prompt/tool/history token reserve is required")
    elif positive(window) and prompt_reserve_tokens >= window:
        errors.append("prompt/tool/history reserve exceeds context or leaves no output space")
    if profile.get("api_backend") != "chat_completions":
        errors.append("this Grok preflight requires chat_completions routing")
    if capabilities.get("model") != profile.get("model"):
        errors.append("server model alias differs from selected harness profile")
    features, limits = capabilities.get("features", {}), capabilities.get("limits", {})
    if not isinstance(features, dict) or not isinstance(limits, dict):
        raise PreflightError("capabilities features and limits must be objects")
    if not features.get("tools"):
        errors.append("backend does not advertise tool calling")
    max_tools, max_calls, depth = (limits.get(k) for k in ("max_tools", "max_tool_calls_per_turn", "tool_schema_depth"))
    unlimited_calls = ("max_tool_calls_per_turn" in limits and max_calls is None
                       and features.get("parallel_tool_calls") is True)
    if not (positive(max_tools) and positive(depth) and (positive(max_calls) or unlimited_calls)):
        errors.append("backend must advertise tool count, call count and schema depth limits")
        max_tools, max_calls, depth = 0, 0, 0
    keywords = capabilities.get("tool_schema_subset")
    if not isinstance(keywords, list) or not keywords or not all(isinstance(k, str) for k in keywords):
        errors.append("backend must advertise its supported tool schema keywords")
        keywords = []
    supported = {k.split(" (", 1)[0] for k in keywords}
    requests = [unwrap_request(request) for request in requests]
    if len(requests) < 2:
        errors.append("initial and tool-reply followup request fixtures are required")
    if not isinstance(rendered_templates, list) or len(rendered_templates) != len(requests):
        errors.append("one actual /apply-template result per request is required")
        rendered_templates = []
    prior_messages, prior_tools, streaming, stream_options, completed = None, None, None, None, 0
    hashes, tool_names = [], set()
    for index, request in enumerate(requests):
        prefix = f"request {index}: "
        if not isinstance(request, dict):
            errors.append(prefix + "must be an object")
            continue
        hashes.append(digest(request))
        if request.get("model") != profile.get("model"):
            errors.append(prefix + "model differs from selected harness profile")
        caps = [request[k] for k in ("max_tokens", "max_completion_tokens", "max_output_tokens") if k in request]
        if any(not unlimited(v) for v in caps):
            errors.append(prefix + "baseline requires unlimited output; request has a finite or invalid generation cap")
        stream = request.get("stream", False)
        if not isinstance(stream, bool) or (stream and features.get("streaming") is not True):
            errors.append(prefix + "streaming mode is invalid or unsupported")
        if streaming is not None and stream != streaming:
            errors.append(prefix + "streaming differs across the tool roundtrip")
        streaming = stream
        options = request.get("stream_options", {})
        if not isinstance(options, dict) or (stream and options.get("include_usage") is not True):
            errors.append(prefix + "streaming benchmark must explicitly request usage counters")
        if stream_options is not None and options != stream_options:
            errors.append(prefix + "stream options differ across the tool roundtrip")
        stream_options = options
        if request.get("parallel_tool_calls") is not None and not isinstance(request.get("parallel_tool_calls"), bool):
            errors.append(prefix + "parallel_tool_calls must be boolean")
        elif request.get("parallel_tool_calls") is True and features.get("parallel_tool_calls") is not True:
            errors.append(prefix + "parallel tool calls are requested but unsupported")
        tools = request.get("tools")
        names = set()
        if not isinstance(tools, list) or not tools:
            errors.append(prefix + "nonempty tool declarations are required")
            tools = []
        elif len(tools) > max_tools:
            errors.append(prefix + "tool declarations exceed backend limit")
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or tool.get("type") != "function" or not isinstance(function.get("name"), str):
                errors.append(prefix + "only named function declarations are supported")
                continue
            name = function["name"]
            if not name or name in names:
                errors.append(prefix + "tool names must be nonempty and unique")
            names.add(name)
            errors.extend(prefix + name + ": " + issue for issue in schema_issues(function.get("parameters"), supported, depth))
        choice = request.get("tool_choice", "auto")
        if isinstance(choice, dict):
            selected = choice.get("function")
            if choice.get("type") != "function" or not isinstance(selected, dict) or not isinstance(selected.get("name"), str) or selected.get("name") not in names:
                errors.append(prefix + "tool choice must select a declared function")
        elif choice not in ("auto", "required"):
            errors.append(prefix + "tool calling must remain enabled")
        messages = request.get("messages")
        history_errors, replies = inspect_history(messages, names, max_calls)
        errors.extend(prefix + error for error in history_errors)
        completed = max(completed, replies)
        if prior_messages is not None and (not isinstance(messages, list) or messages[:len(prior_messages)] != prior_messages):
            errors.append(prefix + "prior messages/tool history were changed or discarded")
        if prior_tools is not None and tools != prior_tools:
            errors.append(prefix + "tool declarations changed or were discarded after a reply")
        prior_messages = messages if isinstance(messages, list) else []
        prior_tools = tools
        tool_names.update(names)
    if completed == 0:
        errors.append("fixtures contain no complete assistant-call/tool-reply roundtrip")
    prompt_counts = []
    render_hashes = []
    for index, rendered in enumerate(rendered_templates):
        prefix = f"rendered request {index}: "
        request = requests[index]
        if not isinstance(rendered, dict) or not isinstance(request, dict):
            errors.append(prefix + "must be an object")
            continue
        count = rendered.get("prompt_tokens")
        if not positive(count):
            errors.append(prefix + "actual model prompt token count is required")
        else:
            prompt_counts.append(count)
            if positive(window) and count >= window:
                errors.append(prefix + "actual prompt leaves no output space in context")
            if positive(prompt_reserve_tokens) and count > prompt_reserve_tokens:
                errors.append(prefix + "actual prompt exceeds declared prompt/tool/history reserve")
        if (rendered.get("context_length") != configured
                or not unlimited(rendered.get("max_output_tokens"))
                or rendered.get("output_policy") != "unlimited"):
            errors.append(prefix + "context or unlimited output policy changed during template preparation")
        if positive(count) and positive(window) and rendered.get("available_output_tokens") != window - count:
            errors.append(prefix + "remaining context output allowance is incorrect")
        tools = request.get("tools", [])
        if not isinstance(tools, list) or rendered.get("tools_declared") != len(tools) or rendered.get("tools_enabled") is not True:
            errors.append(prefix + "tool declarations were disabled or discarded during template preparation")
        prompt = rendered.get("prompt")
        if not isinstance(prompt, str):
            errors.append(prefix + "rendered model prompt text is required")
        else:
            render_hashes.append(hashlib.sha256(prompt.encode()).hexdigest())
            for tool in tools if isinstance(tools, list) else []:
                name = tool.get("function", {}).get("name") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else None
                if isinstance(name, str) and name not in prompt:
                    errors.append(prefix + "a declared function name is missing from model prompt")
            for message in request.get("messages", []) if isinstance(request.get("messages"), list) else []:
                if isinstance(message, dict) and message.get("role") == "tool" and isinstance(message.get("content"), str):
                    content = message["content"]
                    if not any(form in prompt for form in (content, json.dumps(content, ensure_ascii=False), json.dumps(content, ensure_ascii=True))):
                        errors.append(prefix + "tool reply content is missing from model prompt")
    if errors:
        raise PreflightError(errors)
    return {
        "valid": True, "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": profile["model"], "context": context, "full_model_context": configured == maximum,
        "output_policy": "unlimited", "max_completion_tokens": None,
        "available_output_tokens": [window - count for count in prompt_counts],
        "declared_prompt_tool_history_reserve_tokens": prompt_reserve_tokens,
        "streaming": streaming, "tools": sorted(tool_names), "completed_tool_replies_in_history": completed,
        "request_sha256": hashes, "capabilities_sha256": digest(capabilities),
        "rendered_prompt_tokens": prompt_counts, "rendered_prompt_sha256": render_hashes,
        "limits": limits, "note": "Template/protocol compatibility preflight; this does not execute the model or claim a full-window prefill test.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--grok-config", type=pathlib.Path)
    source.add_argument("--profile-file", type=pathlib.Path)
    parser.add_argument("--profile")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--capabilities-file", type=pathlib.Path)
    parser.add_argument("--request", action="append", type=pathlib.Path, default=[])
    rendered = parser.add_mutually_exclusive_group()
    rendered.add_argument("--rendered-template", action="append", type=pathlib.Path)
    rendered.add_argument("--apply-template-url", help="Authenticated template-only endpoint; no inference")
    parser.add_argument("--api-key-env", help="Environment variable containing the optional template API bearer token")
    parser.add_argument("--prompt-reserve-tokens", type=int)
    parser.add_argument("--allow-lower-context", action="store_true", help="Explicit diagnostic exception, never a full-context baseline")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    try:
        if args.grok_config:
            inventory = grok_inventory(args.grok_config)
            if args.inventory:
                report = inventory
            else:
                if args.profile not in inventory:
                    raise PreflightError("select an existing Grok profile")
                profile = inventory[args.profile]
        else:
            profile = json.loads(args.profile_file.read_text())
            if args.inventory:
                raise PreflightError("--inventory requires --grok-config")
        if not args.inventory:
            if not args.capabilities_file:
                raise PreflightError("--capabilities-file is required")
            requests = [json.loads(path.read_text()) for path in args.request]
            if args.apply_template_url:
                key = os.environ.get(args.api_key_env) if args.api_key_env else None
                if args.api_key_env and not key:
                    raise PreflightError("the requested API-key environment variable is unset")
                templates = fetch_templates(args.apply_template_url, requests, key)
            else:
                templates = [json.loads(path.read_text()) for path in args.rendered_template or []]
            report = preflight(profile, json.loads(args.capabilities_file.read_text()),
                requests, args.prompt_reserve_tokens, args.allow_lower_context, templates)
        code = 0
    except (PreflightError, OSError, ValueError, TypeError) as error:
        report = {"valid": False, "errors": error.errors if isinstance(error, PreflightError) else [str(error)]}
        code = 2
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")
    return code


if __name__ == "__main__":
    sys.exit(main())
