#!/usr/bin/env python3
"""Verify the real API default can finish a reply longer than the old128-token cap."""
import argparse
import json
import pathlib
import platform

import openai
from openai import OpenAI
from smoke_support import max_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--url', default='http://127.0.0.1:18089/v1')
p.add_argument('--out', type=pathlib.Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
context = max_window(a.url, 'tuleelk-local')
text = ' '.join(f'r{i:04d}' for i in range(96))
schema = {'type': 'object', 'properties': {'data': {'const': text}}, 'required': ['data'], 'additionalProperties': False}
c = OpenAI(base_url=a.url, api_key='local-test-key', max_retries=0, timeout=600)
# Deliberately omit every output-cap field. The schema forces more than128 tokens.
r = c.chat.completions.create(model='tuleelk-local', messages=[{'role': 'user', 'content': 'Return the JSON object requested by the schema.'}],
    temperature=0, response_format={'type': 'json_schema', 'json_schema': {'name': 'default_budget', 'strict': True, 'schema': schema}})
record = {'sdk_version': openai.__version__, 'python_version': platform.python_version(), 'context': context,
          'requested_max_output_tokens': 'omitted', 'expected_default_max_output_tokens': None, 'output_policy': 'unlimited', 'response': r.model_dump()}
(a.out / 'default-output-budget.json').write_text(json.dumps(record, indent=2) + '\n')
assert r.choices[0].finish_reason == 'stop'
assert json.loads(r.choices[0].message.content) == {'data': text}
assert 128 < r.usage.completion_tokens < record['context']['configured_tokens']
record['passed'] = True
(a.out / 'default-output-budget.json').write_text(json.dumps(record, indent=2) + '\n')
print('Omitted output cap completed', r.usage.completion_tokens, 'tokens with full model context')
