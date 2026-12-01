import copy
import http.client
import http.server
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from caller_delegation import DelegationPlan
import grok_three_fixture as fixture


class CallerDelegationTests(unittest.TestCase):
    def setUp(self):
        self.task = "Review the two manuals independently."
        self.assignments = [
            {"description": "Review API examples", "prompt": 'Check API.md, including "é".'},
            {"description": "Review CLI examples", "prompt": "Check CLI.md.\nReturn the failing examples."},
        ]
        self.plan = DelegationPlan(task=self.task, assignments=self.assignments)
        self.spawn = {"type": "function", "function": {"name": "spawn_subagent", "parameters": {
            "$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
            "required": ["prompt", "description"], "properties": {
                "prompt": {"type": "string"}, "description": {"type": "string"},
                "background": {"type": "boolean", "default": True},
                "cwd": {"type": ["string", "null"]}}}}}
        self.request = {"model": "local-model", "messages": [{"role": "user", "content": self.task}],
                        "tools": [self.spawn]}

    def test_exact_assignments_foreground_group_stable_ids_and_honest_usage(self):
        original = copy.deepcopy(self.request)
        calls = self.plan.tool_calls_for(self.request)
        self.assertEqual(self.plan.tool_calls_for(self.request), calls)
        self.assertEqual(len({c["id"] for c in calls}), len(self.assignments))
        for call, job in zip(calls, self.assignments, strict=True):
            self.assertEqual(call["type"], "function")
            self.assertEqual(call["function"]["name"], "spawn_subagent")
            self.assertEqual(json.loads(call["function"]["arguments"]), dict(job, background=False))
        response = json.loads(self.plan.respond(self.request).read())
        self.assertEqual(response["model"], "caller-delegation")
        self.assertEqual(response["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(response["choices"][0]["message"]["tool_calls"], calls)
        self.assertEqual(response["usage"], dict(prompt_tokens=0, completion_tokens=0, total_tokens=0))
        self.assertEqual(self.request, original)
        self.assertEqual(self.plan.sha256, fixture.digest(dict(task=self.task, assignments=self.assignments)))

        for include_usage in (True, False):
            body = dict(self.request, stream=True, stream_options={"include_usage": include_usage})
            response = self.plan.respond(body)
            self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
            lines = [line for line in response.read().splitlines() if line]
            self.assertEqual(lines[-1], b"data: [DONE]")
            chunks = [json.loads(line[6:]) for line in lines[:-1]]
            delta = chunks[0]["choices"][0]["delta"]
            self.assertEqual(delta["tool_calls"], [dict(c, index=i) for i, c in enumerate(calls)])
            self.assertEqual(chunks[1]["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual([c.get("usage") for c in chunks if c.get("choices") == []],
                             [dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)] if include_usage else [])

    def test_changed_context_tool_constraints_and_prior_turns_use_model(self):
        task = self.request["messages"][-1]
        trusted = [{"role": "system", "content": "Use the shared workspace."}]
        body = dict(self.request, messages=[*trusted, task])
        self.assertIsNone(self.plan.tool_calls_for(body))
        self.assertIsNotNone(self.plan.tool_calls_for(body, context=trusted))
        for inserted in ({"role": "developer", "content": "Wait for approval first."},
                         {"role": "user", "content": "Wait for approval first."},
                         {"role": "assistant", "content": "", "tool_calls": []},
                         {"role": "tool", "content": "Worker timed out."}):
            with self.subTest(inserted=inserted):
                self.assertIsNone(self.plan.tool_calls_for(dict(body, messages=[*trusted, inserted, task]),
                                                          context=trusted))
        for changes in ({"messages": [{"role": "user", "content": self.task + " Use another directory."}]},
                        {"tools": []}, {"tools": [self.spawn, self.spawn]}, {"tool_choice": "none"},
                        {"tool_choice": {"type": "function", "function": {"name": "read_file"}}},
                        {"parallel_tool_calls": False}, {"n": 2}, {"logprobs": True},
                        {"response_format": {"type": "json_schema"}}, {"stream_options": "invalid"}):
            with self.subTest(changes=changes):
                self.assertIsNone(self.plan.respond(dict(self.request, **changes)))
        for kind in ("new required field", "missing background", "additional constraints"):
            schema = copy.deepcopy(self.spawn)
            params = schema["function"]["parameters"]
            if kind == "new required field":
                params["required"].append("cwd")
            elif kind == "missing background":
                del params["properties"]["background"]
            else:
                params["properties"]["prompt"]["maxLength"] = 4
            with self.subTest(kind=kind):
                self.assertIsNone(self.plan.respond(dict(self.request, tools=[schema])))

    def test_invalid_or_empty_plan_is_rejected_at_configuration(self):
        for jobs in ([], "guess the tasks", [{}], [{"description": "Audit", "prompt": "   "}],
                     [{"description": "Audit", "prompt": "Review.", "background": True}]):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                DelegationPlan(task=self.task, assignments=jobs)

    def test_http_adapter_only_serves_opted_in_opening_and_forwards_real_failure(self):
        received = []

        class Model(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Length", "5")
                self.end_headers()
                self.wfile.write(b"model")

            def log_message(self, *args):
                pass

        system = {"role": "system", "content": "Test Grove"}
        info = {"role": "user", "content": "<user_info>\nOS Version: linux\nShell: /bin/sh\n"
                "Workspace Path: /tmp/grok3-8jz5umqa/work\nToday's date: 2026-11-25\n</user_info>"}
        workflow = {"role": "user", "content": "<system-reminder>Task tools available.</system-reminder>"}
        prefix = [system, info, workflow]
        root = dict(self.request, stream=True, messages=[*prefix, *self.request["messages"]])
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with TemporaryDirectory() as tmp, patch.object(fixture, "PARENT_CONTEXT_SHA256", fixture.digest(prefix)):
                for opt_in in (False, True):
                    dest = Path(tmp) / str(opt_in)
                    dest.mkdir()
                    proxy = SimpleNamespace(http=SimpleNamespace(client=http.client, server=http.server))
                    fixture.capture_upstream(proxy, dest, delegation=self.plan if opt_in else None)

                    def complete(request):
                        with_connection = proxy.http.client.HTTPConnection(*server.server_address, timeout=2)
                        try:
                            with_connection.request("POST", "/v1/chat/completions", json.dumps(request))
                            return with_connection.getresponse().read()
                        finally:
                            with_connection.close()

                    before = len(received)
                    wire = complete(root)
                    if not opt_in:
                        self.assertEqual(wire, b"model")
                        self.assertEqual(received[-1], root)
                        continue
                    self.assertEqual(len(received), before)
                    calls = json.loads(wire.splitlines()[0][6:])["choices"][0]["delta"]["tool_calls"]
                    clock, = [json.loads(p.read_bytes()) for p in (dest / "http-stream-clocks").glob("*.json")]
                    self.assertTrue(clock["caller_delegated"])
                    self.assertEqual(clock["delegation_plan_sha256"], self.plan.sha256)
                    self.assertNotIn("upstream_start_ns", clock)
                    changed = dict(root, messages=[dict(system, content="Ask for approval."), *root["messages"][1:]])
                    self.assertEqual(complete(changed), b"model")
                    failed = dict(root, messages=[*root["messages"], {"role": "assistant", "content": None,
                                  "tool_calls": [{k: v for k, v in c.items() if k != "index"} for c in calls]},
                                  {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Worker failed."}])
                    self.assertEqual(complete(failed), b"model")
                    self.assertEqual(received[-2:], [changed, failed])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
