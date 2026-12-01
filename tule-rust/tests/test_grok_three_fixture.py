import copy
import http.client
import http.server
import threading
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import grok_three_fixture as fixture


class FixtureTests(unittest.TestCase):
    def test_unknown_context_layout_is_detected(self):
        with self.assertRaisesRegex(ValueError, "date header"):
            fixture.prepare({"tools": [{"function": {"name": "spawn_subagent"}}],
                             "messages": [{"role": "system", "content": "system"},
                                          {"role": "user", "content": "new context format"}]})

    def test_transport_pins_parent_and_worker_dates_and_preserves_task_and_tool_content(self):
        sent = []

        class Receiver:
            def request(self, method, url, body, headers, *, encode_chunked):
                sent.append(json.loads(body))

        client = SimpleNamespace(HTTPConnection=Receiver)
        proxy = SimpleNamespace(http=SimpleNamespace(client=client, server=None))
        parent = "<user_info>\nOS Version: linux\nShell: /bin/sh\nWorkspace Path: /tmp/grok3-8jz5umqa/work\nToday's date: DATE\n</user_info>"
        worker = parent.replace("OS Version:", "OS:").replace("/bin/sh", "/bin/bash").replace("Today's date:", "Current Date:")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            fixture.capture_upstream(proxy, dest)
            for role, header in (("user", parent), ("system", worker)):
                for date in ("2026-11-25", "2026-11-26"):
                    context = {"role": role, "content": header.replace("DATE", date)}
                    messages = ([{"role": "system", "content": "system"}, context] if role == "user" else [context])
                    messages += [{"role": "user", "content": "Analyze 2026-11-26"},
                                 {"role": "assistant", "model_id": "model", "content": "Ok"},
                                 {"role": "tool", "content": parent.replace("DATE", date)}]
                    doc = {"messages": messages, "temperature": 0.6, "seed": 1234}
                    expected = copy.deepcopy(doc)
                    expected["messages"][int(role == "user")]["content"] = header.replace("DATE", "2026-11-25")
                    del expected["messages"][-2]["model_id"]
                    proxy.http.client.HTTPConnection().request("POST", "/v1/chat/completions", json.dumps(doc))
                    self.assertEqual(sent[-1], expected)
                    saved = dest / "effective" / (fixture.digest(doc) + ".json")
                    self.assertEqual(json.loads(saved.read_bytes()), expected)

    def test_stream_receipts_cover_raw_bytes_with_distinct_concurrent_request_files(self):
        role = b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
        text = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        done = b'data: [DONE]\n\n'
        wire = role + text + done
        class Upstream(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(wire)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with TemporaryDirectory() as tmp:
                dest = Path(tmp)
                proxy = SimpleNamespace(http=SimpleNamespace(client=http.client, server=http.server))
                fixture.capture_upstream(proxy, dest)
                connections = [proxy.http.client.HTTPConnection(*server.server_address) for _ in range(2)]
                for connection in connections:
                    connection.request("POST", "/v1/chat/completions", json.dumps({"stream": True}))
                for i, connection in enumerate(connections):
                    response = connection.getresponse()
                    reader = response.readline if i == 0 else lambda: response.read1(7)
                    self.assertEqual(b"".join(iter(reader, b"")), wire)
                    connection.close()
                clocks = [json.loads(path.read_bytes()) for path in (dest/"http-stream-clocks").glob("*.json")]
                self.assertEqual(len(clocks), 2)
                for clock in clocks:
                    self.assertEqual(clock["received_sha256"], fixture.digest({"stream": True}))
                    offsets, times = zip(*clock["receipts"])
                    self.assertEqual(offsets[-1], len(wire))
                    self.assertEqual(sorted(set(offsets)), list(offsets))
                    self.assertEqual(sorted(times), list(times))
                    self.assertLessEqual(clock["upstream_start_ns"], clock["headers_ns"])
                    self.assertLessEqual(clock["headers_ns"], times[0])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_program_success_without_a_completed_agent_turn_has_no_score(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "validation").mkdir()
            (dest / "memory").mkdir()
            verified = {"passed": True, "programs": [
                {"file": name, "passed": True} for name in ("fizzbuzz.c", "fizzbuzz.cpp", "fizzbuzz.rs")]}
            (dest / "validation/report.json").write_text(json.dumps(verified))
            memory = {"phases": {"task": {"global_vram_bytes": {"sampled_peak": 2 << 30},
                                           "host_used_bytes": {"sampled_peak": 3 << 30}}}}
            (dest / "memory/memory-summary.json").write_text(json.dumps(memory))
            task = {"process_wall_seconds": 12, "active_requests_at_drain": [],
                    "grok_returncode_before_cleanup": 1}
            (dest / "task.json").write_text(json.dumps(task))
            self.assertIsNone(fixture.live_score(dest)["wall_vram_gib_s"])
            task.update(task_wall_seconds=10, agent_turn_completed=True, grok_returncode_before_cleanup=0)
            (dest / "task.json").write_text(json.dumps(task))
            self.assertEqual(fixture.live_score(dest)["wall_vram_gib_s"], 20)
