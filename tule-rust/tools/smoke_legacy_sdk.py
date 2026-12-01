#!/usr/bin/env python3
"""Legacy OpenAI 0.28 SDK at model-max context; requires openai[datalib]."""
import argparse
import json
import pathlib
import platform

import openai
from smoke_support import max_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--url', default='http://127.0.0.1:18088/v1')
p.add_argument('--out', type=pathlib.Path, required=True)
a = p.parse_args()
context = max_window(a.url, 'tuleelk-local')
openai.api_key = 'local-test-key'
openai.api_base = a.url
r = openai.ChatCompletion.create(model='tuleelk-local', messages=[{
    'role': 'user', 'content': 'Say exactly Hello and then stop.'}], temperature=0, max_tokens=16384)
assert 'hello' in r.choices[0].message.content.lower() and r.choices[0].finish_reason == 'stop'
c = openai.Completion.create(model='tuleelk-local', prompt='The capital of France is',
    temperature=0, max_tokens=16384, stop=['\n'])
assert 'Paris' in c.choices[0].text and c.choices[0].finish_reason == 'stop'
e = openai.Embedding.create(model='tuleelk-local', input='Hello')
assert len(e.data[0].embedding) == 2048
a.out.mkdir(parents=True, exist_ok=True)
(a.out / 'sdk-smoke.json').write_text(json.dumps({'sdk_version': openai.__version__,
    'python_version': platform.python_version(), 'context': context, 'max_output_tokens': 16384,
    'checks': ['ChatCompletion', 'Completion', 'Embedding'], 'passed': True}, indent=2) + '\n')
print('OpenAI SDK', openai.__version__, 'legacy chat/completion/embedding passed')
