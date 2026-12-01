import copy
import datetime
import errno
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location('benchmark_grok', TOOLS / 'benchmark_grok.py')
B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(B)


class GrokBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        model = self.root / 'model.gguf'; model.write_bytes(b'fixed mock model bytes')
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        self.gate = self.root / 'correctness.json'
        evidence = self.root / 'mock-correctness-only.json'; evidence.write_text('{"mock_test_only":true}')
        self.gate.write_text(json.dumps({'passed': True, 'model_sha256': digest, 'context': 64,
            'checks': [{'name': name, 'passed': True, 'evidence': str(evidence), 'sha256': hashlib.sha256(evidence.read_bytes()).hexdigest()}
                for name in ['numerical-parity', 'tool-roundtrip', 'context-and-output-policy']]}))
        self.config = {'label': 'mock correctness test only', 'url': 'http://127.0.0.1:9', 'model': 'fixed-model',
            'context': 64, 'target_pid': os.getpid(), 'work': str(self.root / 'shared-work'),
            'grok_home': str(self.root / 'shared-home'), 'out': str(self.root / 'case'),
            'model_artifact': {'path': str(model), 'sha256': digest, 'max_context': 64},
            'sampler': {'seed': 1234, 'temperature': .6, 'top_p': .95},
            'correctness_gate': str(self.gate), 'memory_interval_seconds': .01,
            'moving_average_seconds': .01,
            'server_probe': {'path': '/settings', 'checks': [
                {'pointer': '/context', 'equals': 64, 'proves': 'context'},
                {'pointer': '/seed', 'equals': 1234, 'proves': 'sampler.seed'}]}}
        self.config_path = self.root / 'config.json'

    def tearDown(self):
        self.temp.cleanup()

    def checked(self):
        self.config_path.write_text(json.dumps(self.config))
        return B.load_config(self.config_path)

    def test_config_and_grok_toml_have_no_implicit_generation_or_turn_limits(self):
        config = self.checked()
        text = B.grok_config(config, 'http://127.0.0.1:12345')
        settings = tomllib.loads(text)
        profile = settings['model']['benchmark-model']
        self.assertEqual(settings['models']['session_summary'], settings['models']['default'])
        self.assertNotIn('max_completion_tokens', profile)
        self.assertEqual(profile['context_window'], 64)
        self.assertEqual(profile['temperature'], .6)
        self.assertEqual(profile['top_p'], .95)
        environment = B.grok_environment(config, Path(config['grok_home']), 'http://127.0.0.1:12345')
        self.assertEqual(environment['NO_PROXY'], '127.0.0.1,localhost,::1')
        self.assertEqual(environment['GROK_MEMORY'], '1')
        self.config['model_artifact']['max_context'] = 128
        with self.assertRaisesRegex(ValueError, 'full supported context'):
            self.checked()

    def test_prepare_can_record_pending_gate_but_cannot_execute_it(self):
        gate = json.loads(self.gate.read_text()); gate['passed'] = False
        self.gate.write_text(json.dumps(gate))
        result = B.run(self.checked())
        self.assertTrue(result['prepared']); self.assertFalse(result['executed'])
        manifest = json.loads((self.root / 'case/manifest.json').read_text())
        self.assertFalse(manifest['correctness_gate_passed'])
        self.assertEqual(manifest['output_policy'], 'unlimited')
        self.config['out'] = str(self.root / 'case-two')
        with self.assertRaisesRegex(ValueError, 'remain on hold'):
            B.run(self.checked(), execute=True)
        self.assertFalse(Path(self.config['work']).exists())

    def test_seed_server_evidence_and_model_identity_are_required(self):
        self.config['server_probe']['checks'].pop()
        with self.assertRaisesRegex(ValueError, 'sampler.seed'):
            self.checked()
        self.config['server_probe']['checks'].append({'pointer': '/seed', 'equals': 7, 'proves': 'sampler.seed'})
        with self.assertRaisesRegex(ValueError, 'differs from profile'):
            self.checked()

    def test_verified_task_budget_requires_memory_and_deadline(self):
        config = {"peak_vram_limit_gib": 8, "task_timeout_seconds": 30}
        result = {"passed": True, "development": False, "agent_turn_seconds": 24,
                  "memory": {"session": {"global_vram_bytes": {"sampled_peak": 7 * (1 << 30)}}}}
        B.score_budget(result, config)
        self.assertTrue(result["comparable_baseline"])
        self.assertEqual(result["peak_gib_seconds"], 168)
        for failed in ({"task_timeout": True}, {"agent_turn_seconds": 31}, {"memory": {}},
                       {"memory": {"session": {"global_vram_bytes": {"sampled_peak": 9 * (1 << 30)}}}},
                       {"passed": False}):
            case = {**result, **failed}
            B.score_budget(case, config)
            self.assertFalse(case["passed_budget"])
            self.assertIsNone(case["peak_gib_seconds"])

    def test_archive_preserves_rust_source_across_filesystems(self):
        work = self.root / "work"
        work.mkdir()
        (work / "fizzbuzz.rs").write_text("generated source")
        archive = self.root / "saved"
        with patch("os.rename", side_effect=OSError(errno.EXDEV, "cross-device link")):
            B.archive_directory(work, archive)
        self.assertFalse(work.exists())
        self.assertEqual((archive / "fizzbuzz.rs").read_text(), "generated source")

    def test_completion_requires_final_assistant_and_every_subagent_ended(self):
        home = self.root / 'home'
        directory = home / 'sessions/project/root'; directory.mkdir(parents=True)
        history = directory / 'chat_history.jsonl'
        history.write_text(json.dumps({'type': 'assistant', 'tool_calls': [{'id': 'pending'}]}) + '\n')
        usage = directory / 'usage.json'
        usage.write_text(json.dumps({'turns': [{'endedAt': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'modelCalls': 7}]}))
        self.assertIsNone(B.completed_turn(home))
        history.write_text(json.dumps({'type': 'assistant', 'content': 'Done'}) + '\n')
        self.assertIsNotNone(B.completed_turn(home))
        child = home / 'sessions/project/subagent'; child.mkdir()
        (child / 'chat_history.jsonl').write_text(json.dumps({'type': 'assistant', 'content': 'Done'}) + '\n')
        (child / 'usage.json').write_text(json.dumps({'turns': [{}]}))
        self.assertIsNone(B.completed_turn(home))

    def test_exact_capture_audit_rejects_caps_missing_replies_and_sampler_drift(self):
        directory = self.root / 'captures'; directory.mkdir()
        tools = json.loads((Path(__file__).resolve().parent / 'fixtures/grok-24-tool-definitions.json').read_text())
        first = {'model': 'fixed-model', 'messages': [{'role': 'system', 'content': 'system rules'}, {'role': 'user', 'content': 'task'}],
            'tools': tools, 'temperature': .6, 'top_p': .95, 'stream': True}
        second = copy.deepcopy(first)
        second['messages'].extend([
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'write', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'written'}])
        records = [{'id': i, 'path': '/v1/chat/completions', 'status': 200, 'complete': True,
            'stream_completed': True, 'finish_reason': 'tool_calls' if i == 0 else 'stop'} for i in range(2)]
        (directory / 'requests.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
        (directory / '0000-request.json').write_text(json.dumps(first))
        def audit(request):
            (directory / '0001-request.json').write_text(json.dumps(request))
            return B.audit_requests(directory, 'fixed-model', tools, self.config['sampler'])
        self.assertTrue(audit(second)['passed'])
        title = {'model': 'fixed-model', 'tools': [{'type': 'function', 'function': {'name': 'session_title'}}]}
        (directory / '0002-request.json').write_text(json.dumps(title))
        with (directory / 'requests.jsonl').open('a') as capture:
            capture.write(json.dumps({'id': 2, 'path': '/v1/chat/completions', 'status': 200}) + '\n')
        result = audit(second)
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual((result['primary_requests'], result['auxiliary_requests']), (2, 1))
        for mutate in [lambda request: request.update(max_tokens=16384),
                       lambda request: request.update(temperature=.7),
                       lambda request: request['messages'].pop(),
                       lambda request: request['tools'].pop(),
                       lambda request: request['messages'][0].update(content='discarded earlier prompt')]:
            request = copy.deepcopy(second); mutate(request)
            self.assertFalse(audit(request)['passed'])

    def test_full_mock_tool_roundtrip_warmup_peak_metrics_and_rust_validation(self):
        owner = self
        seen = []
        class Target(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_GET(self):
                body = json.dumps({'context': 64, 'seed': 1234}).encode()
                self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length']))); seen.append(request)
                if not request.get('stream'):
                    body = json.dumps({'choices': [{'message': {'content': B.reference_output().decode()}, 'finish_reason': 'stop'}]}).encode()
                    self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body); return
                has_reply = any(message.get('role') == 'tool' for message in request['messages'])
                delta = {'content': 'Done'} if has_reply else {'tool_calls': [{'index': 0, 'id': 'call_write', 'type': 'function', 'function': {'name': 'write', 'arguments': '{}'}}]}
                events = [{'id': 'test', 'created': 0, 'object': 'chat.completion.chunk', 'model': 'fixed-model',
                    'choices': [{'index': 0, 'delta': delta, 'finish_reason': 'stop' if has_reply else 'tool_calls'}],
                    'usage': {'prompt_tokens': 100, 'completion_tokens': 3}}]
                body = (''.join('data: ' + json.dumps(event) + '\n\n' for event in events) + 'data: [DONE]\n\n').encode()
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        target = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Target)
        target.daemon_threads = True
        threading.Thread(target=target.serve_forever, daemon=True).start()
        self.config['url'] = 'http://127.0.0.1:' + str(target.server_port)
        fixture = Path(__file__).resolve().parent / 'fixtures/grok-24-tool-definitions.json'
        fake = self.root / 'fake-grok'
        fake.write_text('''#!/usr/bin/env python3
import datetime,json,os,pathlib,sys,tomllib,urllib.request
assert '--max-turns' not in sys.argv
home=pathlib.Path(os.environ['GROK_HOME']);c=tomllib.loads((home/'config.toml').read_text())['model']['benchmark-model']
assert 'max_completion_tokens' not in c
work=pathlib.Path(sys.argv[sys.argv.index('--cwd')+1]);prompt=pathlib.Path(sys.argv[sys.argv.index('--prompt-file')+1]).read_text()
tools=json.loads(pathlib.Path(FIXTURE).read_text());messages=[{'role':'user','content':prompt}]
def call():
 body={'model':c['model'],'messages':messages.copy(),'tools':tools,'stream':True,'stream_options':{'include_usage':True},'temperature':c['temperature'],'top_p':c['top_p']}
 req=urllib.request.Request(c['base_url']+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req) as response: response.read()
call()
(work/'fizzbuzz.rs').write_text('fn main() { for n in 1..=100 { if n % 15 == 0 { println!("FizzBuzz"); } else if n % 3 == 0 { println!("Fizz"); } else if n % 5 == 0 { println!("Buzz"); } else { println!("{}", n); } } }')
messages.extend([{'role':'assistant','content':None,'tool_calls':[{'id':'call_write','type':'function','function':{'name':'write','arguments':'{}'}}]},{'role':'tool','tool_call_id':'call_write','content':'written'}]);call()
session=home/'sessions/project/root';session.mkdir(parents=True)
(session/'chat_history.jsonl').write_text(json.dumps({'type':'assistant','content':'Done'})+'\\n')
(session/'usage.json').write_text(json.dumps({'turns':[{'endedAt':datetime.datetime.now(datetime.timezone.utc).isoformat(),'modelCalls':2}]}))
print('Done')
'''.replace('FIXTURE', repr(str(fixture))))
        fake.chmod(0o755); self.config['grok_binary'] = str(fake)
        try:
            result = B.run(self.checked(), execute=True)
        finally:
            target.shutdown(); target.server_close()
        self.assertTrue(result.get('passed'), result)
        self.assertTrue(result['comparable_baseline'])
        self.assertEqual(len(seen), 3)
        self.assertFalse(any(key in seen[0] for key in B.CAP_KEYS))
        out = self.root / 'case'
        self.assertTrue((out / 'files/fizzbuzz.rs').exists())
        self.assertTrue((out / 'memory/memory.csv.gz').exists())
        self.assertTrue((out / 'validation.json').exists())
        audit = json.loads((out / 'request-audit.json').read_text())
        self.assertEqual(audit['primary_requests'], 2)
        self.assertEqual(audit['total_usage_including_auxiliary'], {'input_tokens': 200, 'output_tokens': 6})
        self.assertFalse(Path(self.config['work']).exists())
        self.assertFalse(Path(self.config['grok_home']).exists())
        archived = tomllib.loads((out / 'grok-home/config.toml').read_text())
        self.assertEqual(archived['model']['benchmark-model']['api_key'], 'REDACTED_LOCAL_CREDENTIAL')


if __name__ == '__main__':
    unittest.main()
