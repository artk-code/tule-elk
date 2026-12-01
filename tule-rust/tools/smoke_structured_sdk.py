#!/usr/bin/env python3
"""Exercise native JSON masks through real OpenAI SDK requests on a local model."""
import argparse
import json
import pathlib
import platform

import openai
from openai import OpenAI
from smoke_support import max_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18088/v1")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=args.url, api_key="local-test-key", max_retries=0, timeout=600,
                    _strict_response_validation=args.strict)
    result = {"sdk_version": openai.__version__, "python_version": platform.python_version(),
              "strict_response_validation": args.strict,
              "context": max_window(args.url, "tuleelk-local"), "max_output_tokens": 16384, "checks": []}

    def save():
        (args.out / "structured-output.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    expected = {"answer": 42, "greeting": "héllo 🐦"}
    schema = {
        "type": "object",
        "properties": {"answer": {"const": 42}, "greeting": {"const": expected["greeting"]}},
        "required": ["answer", "greeting"],
        "additionalProperties": False,
    }
    definition = {"name": "answer", "strict": True, "schema": schema}
    messages = [{"role": "user", "content": "Reply with JSON containing answer 42 and the greeting héllo 🐦."}]
    chat_args = dict(model="tuleelk-local", messages=messages, temperature=0, max_tokens=16384,
                     response_format={"type": "json_schema", "json_schema": definition})
    # Even an overwhelming bias for either Llama 3 end token cannot end partial JSON.
    response = client.chat.completions.create(**chat_args, logit_bias={"128001": 100, "128009": 100})
    result["chat"] = response.model_dump()
    save()
    assert response.choices[0].finish_reason == "stop"
    assert json.loads(response.choices[0].message.content) == expected
    result["checks"].append("chat-schema-unicode-and-eog-mask")

    chunks = list(client.chat.completions.create(**chat_args, stream=True, stream_options={"include_usage": True}))
    text = "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices)
    result["chat_stream_text"] = text
    assert json.loads(text) == expected
    assert any(choice.finish_reason == "stop" for chunk in chunks for choice in chunk.choices)
    assert chunks[-1].usage and chunks[-1].usage.completion_tokens > 0
    result["checks"].append("chat-schema-sse")

    response_args = dict(model="tuleelk-local", input=messages, temperature=0, max_output_tokens=16384,
                         text={"format": {"type": "json_schema", **definition}}, store=False)
    response = client.responses.create(**response_args)
    result["responses"] = response.model_dump()
    save()
    assert response.status == "completed"
    assert json.loads(response.output_text) == expected
    result["checks"].append("responses-schema")

    events = list(client.responses.create(**response_args, stream=True))
    text = "".join(event.delta for event in events if event.type == "response.output_text.delta")
    result["responses_stream_text"] = text
    assert json.loads(text) == expected
    assert events[-1].type == "response.completed"
    result["checks"].append("responses-schema-sse")

    response = client.chat.completions.create(model="tuleelk-local", messages=[{
        "role": "user", "content": 'Reply with this JSON object and nothing else: {"ok": true}.'
    }], temperature=0, max_tokens=16384, response_format={"type": "json_object"})
    result["json_object"] = response.model_dump()
    save()
    assert response.choices[0].finish_reason == "stop"
    assert isinstance(json.loads(response.choices[0].message.content), dict)
    result["checks"].append("json-object")

    short_args = {**response_args, "max_output_tokens": 1}
    response = client.responses.create(**short_args)
    result["truncated"] = response.model_dump()
    assert response.status == "incomplete" and response.incomplete_details.reason == "max_output_tokens"
    result["checks"].append("truncation-is-incomplete")
    result["passed"] = True
    save()
    print("Six real-model structured-output checks passed")


if __name__ == "__main__":
    main()
