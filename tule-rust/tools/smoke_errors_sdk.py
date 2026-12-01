#!/usr/bin/env python3
"""Local SDK error semantics; tiny limits here deliberately test failure, not speed."""
import argparse
import json
import pathlib

import openai
from openai import OpenAI
from smoke_support import max_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--url', default='http://127.0.0.1:18089/v1')
p.add_argument('--busy-url', help='Optional second server already running an independent job')
p.add_argument('--out', type=pathlib.Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
c = OpenAI(base_url=a.url, api_key='local-test-key', max_retries=0, timeout=600,
           _strict_response_validation=True)
r = {'context': max_window(a.url, 'tuleelk-local'), 'purpose': 'intentional negative protocol checks', 'checks': []}


def save():
    (a.out / 'sdk-errors.json').write_text(json.dumps(r, indent=2) + '\n')


def expected(label, action, error_type, status=None):
    try:
        action()
    except error_type as error:
        if status is not None:
            assert error.status_code == status
        else:
            assert getattr(error, 'status_code', None) is None, 'expected an in-stream error after HTTP200'
        r['checks'].append({'name': label, 'passed': True, 'exception': type(error).__name__,
                            'status': getattr(error, 'status_code', None)})
        save()
    else:
        raise AssertionError(label + ' returned success')


expected('missing-model', lambda: c.chat.completions.create(model='missing', messages=[{'role': 'user', 'content': 'Hi'}]), openai.NotFoundError, 404)
bad = OpenAI(base_url=a.url, api_key='wrong', max_retries=0, timeout=30)
expected('authentication', lambda: bad.models.list(), openai.AuthenticationError, 401)
expected('malformed-number', lambda: c.chat.completions.create(model='tuleelk-local', messages=[{'role': 'user', 'content': 'Hi'}], temperature='hot'), openai.BadRequestError, 400)
expected('invalid-schema-before-sse', lambda: c.chat.completions.create(model='tuleelk-local', messages=[{'role': 'user', 'content': 'Hi'}], stream=True,
    response_format={'type': 'json_schema', 'json_schema': {'name': 'invalid', 'schema': {'typoMinLength': 5}}}), openai.BadRequestError, 400)
tool = {'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}}
body = dict(model='tuleelk-local', messages=[{'role': 'user', 'content': 'Call f.'}], tools=[tool], tool_choice='required', temperature=0, max_tokens=2)
expected('truncated-call-nonstream', lambda: c.chat.completions.create(**body), openai.InternalServerError, 502)


def chat_stream_error():
    with c.chat.completions.create(**body, stream=True) as stream:
        for chunk in stream:
            assert not any(choice.delta.tool_calls for choice in chunk.choices)


expected('truncated-chat-sse-never-exposes-call', chat_stream_error, openai.APIError)


def response_stream_error():
    events = []
    with c.responses.create(model='tuleelk-local', input='Call f.', tools=[{'type': 'function', **tool['function']}],
        tool_choice='required', temperature=0, max_output_tokens=2, stream=True, store=False) as stream:
        for event in stream:
            events.append(event)
            assert event.type not in ('response.completed', 'response.function_call_arguments.delta', 'response.function_call_arguments.done')
            if event.type == 'response.output_item.added':
                assert event.item.type != 'function_call'
    assert events[-1].type == 'response.failed'
    assert events[-1].response.status == 'failed' and events[-1].response.error.message
    r['checks'].append({'name': 'truncated-responses-sse-never-exposes-call', 'passed': True,
                        'status': 200, 'terminal_event': events[-1].type})
    save()


response_stream_error()
if a.busy_url:
    busy = OpenAI(base_url=a.busy_url, api_key='local-test-key', max_retries=0, timeout=30)
    expected('busy-worker', lambda: busy.chat.completions.create(model='tuleelk-local', messages=[{'role': 'user', 'content': 'Hi'}], max_tokens=16384), openai.RateLimitError, 429)
r['passed'] = True
save()
print(len(r['checks']), 'SDK error checks passed with full context; small budgets were deliberate negative cases')
