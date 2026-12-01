import hashlib
import http.client
import http.server
import importlib.util
import json
import pathlib
import socket
import tempfile
import threading
import time
import unittest


SOURCE = pathlib.Path(__file__).resolve().parents[1] / "tools" / "benchmark_proxy.py"
SPEC = importlib.util.spec_from_file_location("native_benchmark_proxy", SOURCE)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


class BenchmarkProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.temp.name) / "proxy"
        self.seen = []
        self.release = threading.Event()
        self.secret = "test-authorization-secret"
        owner = self

        class Upstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def run(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                owner.seen.append({"method": self.command, "path": self.path,
                    "body": body, "headers": dict(self.headers)})
                if self.headers.get("Authorization") != "Bearer " + owner.secret:
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path.startswith("/sse"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("X-Request-ID", "upstream-stream")
                    self.end_headers()
                    first = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"write","arguments":"{"}}]}}]}\n\n'
                    tail = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]},"finish_reason":"tool_calls"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":12000,"completion_tokens":20}}\n\ndata: [DONE]\n\n'
                    owner.expected_sse = first + tail
                    # Arbitrary wire chunk boundaries split event lines.
                    for chunk in (first[:13], first[13:]):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    owner.release.wait(3)
                    self.wfile.write(f"{len(tail):x}\r\n".encode() + tail + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                elif self.path.startswith("/early"):
                    body = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/responses"):
                    terminal = "response.failed" if self.path.endswith("failed") else "response.completed"
                    body = b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
                    body += ("data: " + json.dumps({"type": terminal, "response": {"usage": {
                        "input_tokens": 12000, "output_tokens": 1}}}) + "\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/drop"):
                    self.send_response(200)
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    self.wfile.write(b"truncated")
                    self.wfile.flush()
                    self.close_connection = True
                elif self.path.startswith("/bad"):
                    body = b'{"error":{"type":"invalid_request_error","message":"bad field"}}'
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Request-ID", "upstream-error")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    response = body or b'{"data":[]}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(response)))
                    self.send_header("X-Request-ID", "upstream-echo")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(response)

            do_GET = do_POST = do_DELETE = do_HEAD = run

        self.upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.upstream.daemon_threads = True
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        target = "http://127.0.0.1:" + str(self.upstream.server_port)
        self.proxy, self.active, self.lock = P.start_proxy(target, self.out, port=0, timeout=2)

    def tearDown(self):
        self.release.set()
        self.proxy.shutdown()
        self.proxy.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()
        self.temp.cleanup()

    def connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.proxy.server_port, timeout=3)

    def headers(self):
        return {"Authorization": "Bearer " + self.secret, "Content-Type": "application/json",
            "Accept": "text/event-stream", "X-Request-ID": "client-request"}

    def records(self, count=1):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            path = self.out / "requests.jsonl"
            if path.exists():
                with self.lock:
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                if len(rows) >= count:
                    return rows
            time.sleep(.01)
        self.fail("proxy did not flush completion metadata")

    def test_authentication_exact_body_caps_tools_and_headers_are_preserved(self):
        body = b'{  "model":"llama", "max_tokens":16384, "context_length":131072, "tools":[{"name":"unchanged"}], "stream":false, "prompt":"caf\xc3\xa9" }\n'
        headers = self.headers()
        headers.update({"Connection": "keep-alive, X-Private-Hop", "X-Private-Hop": "remove-me"})
        conn = self.connection()
        conn.request("POST", "/v1/chat/completions?api_key=query-secret", body, headers)
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("X-Request-ID"), "upstream-echo")
        self.assertEqual(response.read(), body)
        conn.close()
        self.assertEqual(self.seen[0]["body"], body)
        self.assertEqual(self.seen[0]["headers"]["Authorization"], "Bearer " + self.secret)
        self.assertEqual(self.seen[0]["headers"]["X-Request-ID"], "client-request")
        self.assertNotIn("X-Private-Hop", self.seen[0]["headers"])
        self.assertEqual(self.seen[0]["path"], "/v1/chat/completions?api_key=query-secret")
        row = self.records()[0]
        self.assertEqual(row["request_sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(row["max_tokens"], 16384)
        self.assertTrue(row["query_present"])
        self.assertEqual((self.out / "0000-request.body").read_bytes(), body)
        self.assertEqual((self.out / "0000-request.json").read_bytes(), body)
        self.assertEqual((self.out / "0000-response.raw").read_bytes(), body)
        saved = b"".join(path.read_bytes() for path in self.out.iterdir())
        self.assertNotIn(self.secret.encode(), saved)
        self.assertNotIn(b"query-secret", saved)

    def test_sse_forwards_before_completion_and_records_tools_usage_done(self):
        conn = self.connection()
        conn.request("POST", "/sse", b'{"stream":true}', self.headers())
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        first = response.readline() + response.readline()
        self.assertIn(b"tool_calls", first)
        self.assertFalse(self.release.is_set(), "proxy waited for the complete upstream response")
        self.release.set()
        body = first + response.read()
        conn.close()
        self.assertEqual(body, self.expected_sse)
        self.assertEqual((self.out / "0000-response.raw").read_bytes(), body)
        row = self.records()[0]
        self.assertTrue(row["sse_done"])
        self.assertTrue(row["stream_completed"])
        self.assertEqual(row["finish_reason"], "tool_calls")
        self.assertEqual(row["usage"], {"prompt_tokens": 12000, "completion_tokens": 20})
        self.assertGreaterEqual(row["first_content_seconds"], 0)

    def test_upstream_http_errors_are_forwarded_without_repair(self):
        conn = self.connection()
        conn.request("POST", "/bad", b'{"unsupported":true}', self.headers())
        response = conn.getresponse()
        self.assertEqual(response.status, 400)
        self.assertEqual(response.getheader("X-Request-ID"), "upstream-error")
        body = response.read()
        conn.close()
        self.assertEqual(body, b'{"error":{"type":"invalid_request_error","message":"bad field"}}')
        row = self.records()[0]
        self.assertEqual(row["status"], 400)
        self.assertTrue(row["api_error"])
        self.assertEqual((self.out / "0000-response.raw").read_bytes(), body)

    def test_responses_terminal_events_usage_and_failure_status_are_recorded(self):
        for path in ("/responses", "/responses-failed"):
            conn = self.connection()
            conn.request("POST", path, b'{"stream":true}', self.headers())
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b"hello", response.read())
            conn.close()
        rows = self.records(2)
        self.assertEqual(rows[0]["response_terminal_event"], "response.completed")
        self.assertEqual(rows[0]["usage"], {"input_tokens": 12000, "output_tokens": 1})
        self.assertTrue(rows[0]["stream_completed"])
        self.assertNotIn("api_error", rows[0])
        self.assertTrue(rows[1]["api_error"])
        self.assertEqual(rows[1]["response_terminal_event"], "response.failed")

    def test_incomplete_sse_and_transport_are_not_reported_as_successful_streams(self):
        conn = self.connection()
        conn.request("GET", "/early", headers=self.headers())
        response = conn.getresponse()
        self.assertIn(b"partial", response.read())
        conn.close()
        row = self.records()[0]
        self.assertTrue(row["complete"])
        self.assertFalse(row["stream_completed"])
        conn = self.connection()
        conn.request("GET", "/drop", headers=self.headers())
        response = conn.getresponse()
        with self.assertRaises(http.client.IncompleteRead):
            response.read()
        conn.close()
        row = self.records(2)[1]
        self.assertEqual(row["error"], "upstream_transport_failure")
        self.assertNotIn("complete", row)

    def test_get_head_methods_empty_bodies_and_immutable_directory(self):
        for method in ("GET", "HEAD"):
            conn = self.connection()
            conn.request(method, "/v1/models", headers=self.headers())
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.read(), b"" if method == "HEAD" else b'{"data":[]}')
            conn.close()
        self.records(2)
        self.assertEqual([r["method"] for r in self.seen], ["GET", "HEAD"])
        self.assertEqual((self.out / "0000-request.body").read_bytes(), b"")
        with self.assertRaises(FileExistsError):
            P.start_proxy("http://127.0.0.1:1", self.out)
        for bad in ("http://user:secret@localhost:1", "http://localhost:1?api_key=secret", "file:///tmp/socket"):
            with self.assertRaises(ValueError):
                P.start_proxy(bad, self.out / "unused")

    def test_chunked_request_is_explicitly_rejected_instead_of_dropping_its_body(self):
        conn = self.connection()
        conn.request("POST", "/echo", iter([b"part1", b"part2"]), self.headers(), encode_chunked=True)
        response = conn.getresponse()
        self.assertEqual(response.status, 501)
        self.assertEqual(json.loads(response.read())["error"]["code"], "chunked_requests_unsupported")
        conn.close()
        self.assertEqual(self.seen, [])
        self.assertEqual(self.records()[0]["status"], 501)

    def test_unreachable_upstream_returns_safe_502_without_credentials(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        out = pathlib.Path(self.temp.name) / "unreachable"
        proxy, _, _ = P.start_proxy(f"http://127.0.0.1:{port}", out, timeout=.2)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=2)
            conn.request("POST", "/v1/chat/completions", b"{}", self.headers())
            response = conn.getresponse()
            self.assertEqual(response.status, 502)
            data = response.read()
            self.assertEqual(json.loads(data)["error"]["code"], "upstream_transport_failure")
            self.assertNotIn(self.secret.encode(), data)
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()
        self.assertNotIn(self.secret, (out / "requests.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
