#!/usr/bin/env python3
"""Local inference APIs using model-max context and a 16,384-token output budget."""
import argparse
import json
import pathlib
import platform

import openai
from openai import OpenAI
from smoke_support import max_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--url', default='http://127.0.0.1:18088/v1')
p.add_argument('--model', default='tuleelk-local')
p.add_argument('--out', type=pathlib.Path, required=True)
p.add_argument('--strict', action='store_true', help='Validate SDK response types; request float embeddings')
a = p.parse_args()
context = max_window(a.url, a.model)
client = OpenAI(base_url=a.url, api_key='local-test-key', max_retries=0, timeout=600,
                _strict_response_validation=a.strict)
checks = []
messages = [{'role': 'user', 'content': 'Say exactly Hello and then stop.'}]


def checked(name, fn):
    value = fn()
    assert value is not None and value != '', name + ' returned empty output'
    checks.append({'name': name, 'passed': True, 'detail': value})
    print(name, 'passed', flush=True)


checked('models', lambda: client.models.list().data[0].id)
checked('chat', lambda: client.chat.completions.create(model=a.model, messages=messages,
    temperature=0, max_tokens=16384).choices[0].message.content)


def chat_stream():
    chunks = list(client.chat.completions.create(model=a.model, messages=messages,
        temperature=0, max_tokens=16384, stream=True, stream_options={'include_usage': True}))
    assert 0 < chunks[-1].usage.completion_tokens <= 16384
    assert any(choice.finish_reason == 'stop' for chunk in chunks for choice in chunk.choices)
    return ''.join(choice.delta.content or '' for chunk in chunks for choice in chunk.choices)


checked('chat-stream', chat_stream)
checked('legacy-completion', lambda: client.completions.create(model=a.model,
    prompt='The capital of France is', temperature=0, max_tokens=16384, stop=['\n']).choices[0].text)


def legacy_stream():
    # The SDK's legacy CompletionChoice enum cannot represent the standard
    # nonterminal finish_reason:null. Preserve the wire protocol and decode
    # this stream through the SDK's ordinary (lenient) parser.
    legacy = OpenAI(base_url=a.url, api_key='local-test-key', max_retries=0, timeout=600)
    chunks = list(legacy.completions.create(model=a.model, prompt='The capital of France is',
        temperature=0, max_tokens=16384, stop=['\n'], stream=True))
    assert any(choice.finish_reason == 'stop' for chunk in chunks for choice in chunk.choices)
    text = ''.join(choice.text for chunk in chunks for choice in chunk.choices)
    assert text
    return {'text': text, 'sdk_strict_validation': False, 'nonterminal_finish_reason_null': True}


checked('legacy-completion-stream', legacy_stream)


def response():
    r = client.responses.create(model=a.model, input=messages, temperature=0, max_output_tokens=16384)
    assert r.output_text and r.status == 'completed'
    fetched = client.responses.retrieve(r.id)
    assert fetched.id == r.id
    client.responses.delete(r.id)
    try:
        client.responses.retrieve(r.id)
    except openai.NotFoundError:
        pass
    else:
        raise AssertionError('Deleted response is still retrievable')
    return r.output_text


checked('responses-retain-retrieve-delete', response)


def response_stream():
    events = list(client.responses.create(model=a.model, input=messages, temperature=0,
        max_output_tokens=16384, stream=True, store=False))
    assert events[0].type == 'response.created' and events[-1].type == 'response.completed'
    return ''.join(e.delta for e in events if e.type == 'response.output_text.delta')


checked('responses-stream', response_stream)


def embedding():
    r = client.embeddings.create(model=a.model, input='Hello', **({'encoding_format': 'float'} if a.strict else {}))
    v = r.data[0].embedding
    assert len(v) == 2048 and abs(sum(x*x for x in v)-1) < 1e-5
    return {'dimensions': len(v), 'unit_norm': True}


checked('embeddings-float' if a.strict else 'embeddings-default-base64-decoding', embedding)
a.out.mkdir(parents=True, exist_ok=True)
(a.out / 'sdk-smoke.json').write_text(json.dumps({'sdk_version': openai.__version__,
    'python_version': platform.python_version(), 'base_url': a.url, 'context': context,
    'max_output_tokens': 16384, 'strict_response_validation': a.strict, 'checks': checks}, indent=2) + '\n')
