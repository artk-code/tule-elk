#!/usr/bin/env python3
"""Native multi-turn call/result/reply using all24 unchanged Grok declarations."""
import argparse
import json
import pathlib
import tempfile
import urllib.request

from openai import OpenAI
from smoke_support import max_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--url', default='http://127.0.0.1:18088/v1')
p.add_argument('--tools', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / 'tests/fixtures/grok-24-tool-definitions.json')
p.add_argument('--out', type=pathlib.Path, required=True)
p.add_argument('--dev-max-output-tokens', type=int, help='optional finite cap for this diagnostic only')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
tools = json.loads(a.tools.read_text())
assert len(tools) == 24
context = max_window(a.url, 'tuleelk-local')
client = OpenAI(base_url=a.url, api_key='local-test-key', max_retries=0, timeout=1800)
marker = 'TULE_ELK_CONTEXT_TOOL_REPLY_OK'
records = {'context': context, 'max_output_tokens': a.dev_max_output_tokens,
           'output_policy': 'unlimited' if a.dev_max_output_tokens is None else 'capped-development',
           'tools_declared': [tool['function']['name'] for tool in tools],
           'purpose': 'function-protocol correctness, not a performance benchmark',
           'turns': [], 'checks': []}


def save():
    (a.out / 'grok-tool-roundtrip.json').write_text(json.dumps(records, indent=2) + '\n')


def template(body, label):
    origin = a.url.rstrip('/')[:-3]
    req = urllib.request.Request(origin + '/apply-template', data=json.dumps(body).encode(),
        headers={'Authorization': 'Bearer local-test-key', 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as response:
        rendered = json.load(response)
    (a.out / (label + '-request.json')).write_text(json.dumps(body, indent=2) + '\n')
    (a.out / (label + '-rendered.json')).write_text(json.dumps(rendered, indent=2) + '\n')
    assert rendered['tools_declared'] == len(tools) and rendered['tools_enabled']
    assert rendered['context_length'] == context['model_max_tokens']
    assert rendered['max_output_tokens'] == a.dev_max_output_tokens
    assert rendered['available_output_tokens'] == (a.dev_max_output_tokens or (rendered['context_length'] - rendered['prompt_tokens']))
    assert all(tool['function']['name'] in rendered['prompt'] for tool in tools)
    print(label, 'prompt tokens:', rendered['prompt_tokens'], flush=True)
    return rendered['prompt_tokens']


def parse_chunks(chunks):
    text = ''.join(choice.delta.content or '' for chunk in chunks for choice in chunk.choices)
    calls = {}
    finish = None
    for chunk in chunks:
        for choice in chunk.choices:
            finish = choice.finish_reason or finish
            for delta in choice.delta.tool_calls or []:
                call = calls.setdefault(delta.index, {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                call['id'] = delta.id or call['id']
                if delta.function:
                    call['function']['name'] += delta.function.name or ''
                    call['function']['arguments'] += delta.function.arguments or ''
    return text, [calls[i] for i in sorted(calls)], finish


with tempfile.TemporaryDirectory(prefix='tuleelk-context-fixture-') as work:
    directory = pathlib.Path(work)
    fixture = directory / marker
    fixture.write_text(marker + '\n')
    messages = [{'role': 'user', 'content': 'Use list_dir on ' + str(directory) + '. Then reply with the exact filename returned by the tool.'}]
    for index in range(8):
        body = dict(model='tuleelk-local', messages=messages.copy(), tools=tools,
            tool_choice={'type': 'function', 'function': {'name': 'list_dir'}} if index == 0 else 'auto',
            parallel_tool_calls=False, temperature=0, stream=True,
            stream_options={'include_usage': True})
        if a.dev_max_output_tokens is not None:
            assert a.dev_max_output_tokens > 0
            body['max_tokens'] = a.dev_max_output_tokens
        label = f'turn-{index:02d}'
        prompt_tokens = template(body, label)
        chunks = list(client.chat.completions.create(**body))
        text, calls, finish = parse_chunks(chunks)
        turn = {'prompt_tokens': prompt_tokens, 'chunks': [chunk.model_dump() for chunk in chunks],
                'text': text, 'calls': calls, 'finish_reason': finish}
        records['turns'].append(turn)
        save()  # Preserve complete evidence even if any following check fails.
        if not calls:
            assert finish == 'stop' and marker in text, 'missing final filename; see saved complete stream'
            records['reply'] = text
            records['checks'].append('all-24-retained-enabled-through-final-reply')
            records['passed'] = True
            save()
            print('All24 Grok tools retained; completed', index, 'tool turns and final reply', flush=True)
            break
        assert finish == 'tool_calls' and len(calls) == 1
        messages.append({'role': 'assistant', 'content': text or None, 'tool_calls': calls})
        for call in calls:
            name = call['function']['name']
            args = json.loads(call['function']['arguments'])
            if name == 'list_dir':
                assert pathlib.Path(args['target_directory']).resolve() == directory.resolve()
                output = json.dumps({'files': sorted(path.name for path in directory.iterdir())})
            elif name == 'read_file':
                assert pathlib.Path(args['target_file']).resolve() == fixture.resolve()
                output = fixture.read_text()
            else:
                raise AssertionError('Unexpected operation for filename fixture: ' + name)
            records['checks'].append('executed-' + name)
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': output})
            save()
    else:
        raise AssertionError('Filename fixture exceeded8 diagnostic tool turns; no limits/tools were reduced')
