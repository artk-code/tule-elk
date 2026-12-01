import copy
import hashlib
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from grok_three_fixture import capture_upstream
from verified_workers import VerifiedWorkers


class VerifiedWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "fizzbuzz.c"
        self.file.write_text("valid")
        self.runs = []
        self.gate = VerifiedWorkers(self.root, self.root, self.validate)
        self.body = {"model": "inkling", "stream": True, "stream_options": {"include_usage": True},
                     "tools": [{"function": {"name": "wait_commands_or_subagents"}}],
                     "messages": [{"role": "system", "content": ""},
                                  {"role": "user", "content": f"Write {self.file}."},
                                  {"role": "assistant", "tool_calls": [{"id": "w", "function": {
                                      "name": "write", "arguments": json.dumps({
                                          "file_path": str(self.file), "content": "valid"})}}]},
                                  {"role": "tool", "tool_call_id": "w", "content": "File created."}]}
        self.body["messages"][0]["content"] = ("<user_info>\nOS: linux\nShell: /bin/bash\nWorkspace Path: "
            "/tmp/grok3-8jz5umqa/work\nCurrent Date: 2026-11-25\n</user_info>")

    def validate(self, case):
        source = (case / "files" / self.file.name).read_bytes()
        self.runs.append(source)
        dest = case / "validation"
        dest.mkdir()
        (dest / (self.file.name + ".stdout")).write_bytes(b"bad\n")
        return {"generated_sources_unchanged": True, "programs": [{
            "file": self.file.name, "source_sha256": hashlib.sha256(source).hexdigest(),
            "passed": source == b"valid", "compile_returncode": 0, "run_returncode": 0}]}

    def test_pass_terminates_stream_without_a_model_and_retries_share_check(self):
        proxy = SimpleNamespace(http=SimpleNamespace(client=SimpleNamespace(HTTPConnection=object),
                                                     server=None))
        capture_upstream(proxy, self.root, workers=self.gate)
        def send(_):
            conn = proxy.http.client.HTTPConnection()
            conn.request("POST", "/v1/chat/completions", json.dumps(self.body))
            return conn.getresponse().read()
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(send, range(3)))
        self.assertEqual(self.runs, [b"valid"])
        for wire in results:
            self.assertIn(b'"finish_reason": "stop"', wire)
            self.assertIn(b'"completion_tokens": 0', wire)
            self.assertTrue(wire.endswith(b"data: [DONE]\n\n"))

    def test_failure_keeps_tools_and_repaired_source_requires_new_check(self):
        self.file.write_text("bad")
        b = copy.deepcopy(self.body)
        b["messages"][-2]["tool_calls"][0]["function"]["arguments"] = json.dumps({
            "file_path": str(self.file), "content": "bad"})
        self.assertIsNone(self.gate.check(b))
        self.assertIn("First difference at line 1", b["messages"][-1]["content"])
        self.assertEqual(b["tools"], self.body["tools"])
        self.file.write_text("valid")
        self.assertIn("100 expected output lines", self.gate.check(self.body))
        self.assertEqual(self.runs, [b"bad", b"valid"])

    def test_stale_source_and_changed_during_validation_do_not_close(self):
        self.file.write_text("different bytes")
        self.assertIsNone(self.gate.check(self.body))
        self.assertFalse(self.runs)
        self.file.write_text("valid")
        def change(case):
            self.file.write_text("changed")
            return self.validate(case)
        self.gate.validate = change
        self.assertIsNone(self.gate.check(self.body))

    def test_parent_reuses_passing_revisions_and_repairs_only_changed_files(self):
        work = self.root / "inputs"
        work.mkdir()
        dest = self.root / "run"
        dest.mkdir()
        def validate(case):
            self.file, = (case / "files").iterdir()
            return self.validate(case)
        gate = VerifiedWorkers(work, dest, validate)
        reports = []
        for name in gate.names:
            path = work / name
            path.write_text("valid")
            b = copy.deepcopy(self.body)
            b["messages"][1]["content"] = f"Write {path}."
            b["messages"][-2]["tool_calls"][0]["function"]["arguments"] = json.dumps({
                "file_path": str(path), "content": "valid"})
            reports.append(gate.check(b))
        parent = {"model": "inkling", "tools": [{"function": {"name": n}} for n in
                            ("spawn_subagent", "run_terminal_command", "write", "search_replace", "read_file")],
                  "messages": [{"role": "assistant", "content": ""},
                               {"role": "tool", "content": "\n".join(reports)}]}
        for case in ("partial", "extra", "new task", "explicit tool"):
            b = copy.deepcopy(parent)
            extra = work / "scratch"
            if case == "partial":
                b["messages"][-1]["content"] = reports[0]
            elif case == "extra":
                extra.touch()
            elif case == "new task":
                b["messages"].insert(1, {"role": "user", "content": "Run another check"})
            else:
                b["tool_choice"] = "required"
            tools = copy.deepcopy(b["tools"])
            gate.check(b)
            self.assertEqual(b["tools"], tools)
            extra.unlink(missing_ok=True)
        for expected_runs in (3, 4):
            if expected_runs == 4:
                (work / "fizzbuzz.rs").write_text("bad")
            b = copy.deepcopy(parent)
            review = gate.check(b)
            self.assertEqual(b["tools"], [])
            self.assertEqual(b["tool_choice"], "none")
            def respond(path, text):
                wire = review.respond({"choices": [{"finish_reason": "stop", "message": {
                    "content": json.dumps({"repair_path": path, "text": text})}}],
                    "usage": {"completion_tokens": 12}}).read()
                return json.loads(wire)
            if expected_runs == 3:
                self.assertEqual(respond("", "All correct")["choices"][0]["finish_reason"], "stop")
                (work / "fizzbuzz.rs").write_text("bad")
                stale = respond("", "All correct")["choices"][0]["message"]
                self.assertEqual(stale["tool_calls"][0]["function"]["name"], "read_file")
            else:
                with self.assertRaises(ValueError):
                    respond("", "All correct")
                repair = respond(str(work / "fizzbuzz.rs"), "valid")["choices"][0]["message"]
                self.assertEqual(repair["tool_calls"][0]["function"]["name"], "search_replace")
                self.assertEqual(json.loads(repair["tool_calls"][0]["function"]["arguments"])["old_string"], "bad")
            self.assertEqual(len(self.runs), expected_runs)
            if expected_runs == 4:
                self.assertIn("First difference at line 1", b["messages"][-1]["content"])

    def test_symlink_is_not_an_assigned_regular_revision(self):
        original = self.root / "original"
        self.file.rename(original)
        self.file.symlink_to(original)
        self.assertIsNone(self.gate.check(self.body))
        self.assertFalse(self.runs)

    def test_parent_wrong_worker_and_unpaired_results_are_ignored(self):
        for change in ("parent", "another worker", "id"):
            b = copy.deepcopy(self.body)
            if change == "parent":
                b["tools"].append({"function":{"name":"spawn_subagent"}})
            elif change == "another worker":
                b["messages"][1]["content"] = f"Write {self.root}/fizzbuzz.cpp"
            else:
                b["messages"][-1]["tool_call_id"] = "unrelated"
            self.assertIsNone(self.gate.check(b))
        self.assertFalse(self.runs)
