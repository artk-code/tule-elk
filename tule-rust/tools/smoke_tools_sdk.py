#!/usr/bin/env python3
"""Real native-model tool calls and replies, with tools enabled throughout."""
import argparse
import json
import pathlib
import platform

import openai
from openai import OpenAI
from smoke_support import max_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--url', default='http://127.0.0.1:18088/v1')
p.add_argument('--out', type=pathlib.Path, required=True)
p.add_argument('--strict', action='store_true')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
c = OpenAI(base_url=a.url, api_key='local-test-key', max_retries=0, timeout=600,
           _strict_response_validation=a.strict)
f = {'name': 'get_weather', 'description': 'Get the current weather for a city.',
     'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                    'required': ['city'], 'additionalProperties': False}}
tool = {'type': 'function', 'function': f}
user = {'role': 'user', 'content': 'What is the weather in Paris? Use get_weather to find out.'}
kwargs = {'model': 'tuleelk-local', 'temperature': 0, 'max_tokens': 16384}
records = {'sdk_version': openai.__version__, 'python_version': platform.python_version(),
           'strict_response_validation': a.strict,
           'context': max_window(a.url, 'tuleelk-local'), 'max_output_tokens': 16384,
           'followup_tool_choice': 'auto', 'checks': []}
result_text = '{"city":"Paris","forecast":"sunny"}'


def save():
    (a.out / 'tool-roundtrip.json').write_text(json.dumps(records, indent=2) + '\n')


def assert_call(call):
    assert call.name == f['name'] and json.loads(call.arguments) == {'city': 'Paris'}


r = c.chat.completions.create(messages=[user], tools=[tool], tool_choice='required', **kwargs)
records['modern_call'] = r.model_dump()
save()
assert r.choices[0].finish_reason == 'tool_calls'
call = r.choices[0].message.tool_calls[0]
assert_call(call.function)
history = [user, r.choices[0].message.model_dump(exclude_none=True),
           {'role': 'tool', 'tool_call_id': call.id, 'content': result_text}]
reply = c.chat.completions.create(messages=history, tools=[tool], tool_choice='auto', **kwargs)
records['modern_reply'] = reply.model_dump()
save()
assert reply.choices[0].finish_reason == 'stop'
assert 'sunny' in (reply.choices[0].message.content or '').lower()
records['checks'].append('modern-call-and-result-tools-still-enabled')

r = c.chat.completions.create(messages=[user], functions=[f], function_call={'name': f['name']}, **kwargs)
records['legacy_call'] = r.model_dump()
save()
assert r.choices[0].finish_reason == 'function_call'
assert_call(r.choices[0].message.function_call)
reply = c.chat.completions.create(messages=[user, r.choices[0].message.model_dump(exclude_none=True),
    {'role': 'function', 'name': f['name'], 'content': result_text}], functions=[f], function_call='auto', **kwargs)
records['legacy_reply'] = reply.model_dump()
save()
assert reply.choices[0].finish_reason == 'stop' and 'sunny' in (reply.choices[0].message.content or '').lower()
records['checks'].append('legacy-call-and-result-functions-still-enabled')

chunks = list(c.chat.completions.create(messages=[user], tools=[tool], tool_choice='required', stream=True, **kwargs))
calls = [d for chunk in chunks for choice in chunk.choices for d in (choice.delta.tool_calls or [])]
assert calls and json.loads(''.join(d.function.arguments or '' for d in calls)) == {'city': 'Paris'}
assert any(choice.finish_reason == 'tool_calls' for chunk in chunks for choice in chunk.choices)
message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': calls[0].id, 'type': 'function',
           'function': {'name': f['name'], 'arguments': json.dumps({'city': 'Paris'})}}]}
chunks = list(c.chat.completions.create(messages=[user, message, {'role': 'tool', 'tool_call_id': calls[0].id,
    'content': result_text}], tools=[tool], tool_choice='auto', stream=True, **kwargs))
reply = ''.join(choice.delta.content or '' for chunk in chunks for choice in chunk.choices)
records['chat_stream_reply'] = reply
save()
assert 'sunny' in reply.lower()
records['checks'].append('chat-sse-call-and-result-tools-still-enabled')

response_args = dict(tools=[{'type': 'function', **f}], store=False, model='tuleelk-local', temperature=0, max_output_tokens=16384)
r = c.responses.create(input=[user], tool_choice='required', **response_args)
records['responses_call'] = r.model_dump()
save()
call = r.output[0]
assert call.type == 'function_call'
assert_call(call)
reply = c.responses.create(input=[user, call.model_dump(exclude_none=True),
    {'type': 'function_call_output', 'call_id': call.call_id, 'output': result_text}], tool_choice='auto', **response_args)
records['responses_reply'] = reply.model_dump()
save()
assert reply.status == 'completed' and 'sunny' in reply.output_text.lower()
records['checks'].append('responses-call-and-result-tools-still-enabled')

events = list(c.responses.create(input=[user], tool_choice='required', stream=True, **response_args))
assert events[-1].type == 'response.completed'
call = next(event.item for event in events if event.type == 'response.output_item.done')
assert_call(call)
events = list(c.responses.create(input=[user, call.model_dump(exclude_none=True),
    {'type': 'function_call_output', 'call_id': call.call_id, 'output': result_text}], tool_choice='auto', stream=True, **response_args))
reply = ''.join(event.delta for event in events if event.type == 'response.output_text.delta')
records['responses_stream_reply'] = reply
save()
assert events[-1].type == 'response.completed' and 'sunny' in reply.lower()
records['checks'].append('responses-sse-call-and-result-tools-still-enabled')
records['passed'] = True
save()
print('Five native tool-call/reply paths passed with tools enabled and full context')
