#!/usr/bin/env python3
"""Transparent, authenticated local benchmark instrumentation.

This proxy never changes request JSON, sampling, context, tool declarations or
output limits. It stores exact payload bytes as immutable benchmark artifacts.
Headers, credentials and URL query strings are never written to metadata. Payload
captures necessarily contain the prompts and responses being benchmarked.

  python tools/benchmark_proxy.py --target http://127.0.0.1:18088 \
      --listen-port 11437 --out tests/results/example/proxy
"""

import argparse
import hashlib
import http.client
import http.server
import itertools
import json
import os
import pathlib
import signal
import threading
import time
import urllib.parse


HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade",
}


def forward_headers(headers, request=False):
    excluded = set(HOP_HEADERS)
    excluded.update(token.strip().lower() for token in headers.get("Connection", "").split(","))
    if request:
        excluded.update({"host", "content-length"})
    return [(key, value) for key, value in headers.items() if key.lower() not in excluded]


def start_proxy(target, out, host="127.0.0.1", port=0, timeout=3600, max_request_bytes=16 * 1024 * 1024):
    """Start a proxy thread; caller owns server.shutdown() and server_close()."""
    parsed = urllib.parse.urlsplit(target)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("target must be an HTTP(S) base URL without credentials, query or fragment")
    target_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "requests.jsonl").exists() or any(out.glob("*-request.*")) or any(out.glob("*-response.raw")):
        raise FileExistsError("proxy output already contains immutable request artifacts; choose a fresh directory")
    lock, counter, active = threading.Lock(), itertools.count(), set()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def fail(self, status, code):
            body = json.dumps({"error": {"message": code.replace("_", " "), "type": "proxy_error", "param": None, "code": code}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(body)
            return body

        def forward(self):
            with lock:
                identity = next(counter)
                active.add(identity)
            record = {"id": identity, "path": urllib.parse.urlsplit(self.path).path,
                "query_present": bool(urllib.parse.urlsplit(self.path).query), "method": self.command,
                "started_monotonic": time.monotonic()}
            connection, sent_headers = None, False
            try:
                if self.headers.get("Transfer-Encoding"):
                    record.update(status=501, error="chunked_requests_unsupported")
                    self.fail(501, record["error"])
                    return
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) > 1:
                    raise ValueError("invalid_content_length")
                length = int(lengths[0]) if lengths else 0
                if length < 0:
                    raise ValueError("invalid_content_length")
                if length > max_request_bytes:
                    record.update(status=413, error="request_body_too_large")
                    self.fail(413, record["error"])
                    return
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("incomplete_request_body")
                with (out / f"{identity:04d}-request.body").open("xb") as saved:
                    saved.write(body)
                record["request_bytes"] = len(body)
                record["request_sha256"] = hashlib.sha256(body).hexdigest()
                try:
                    request = json.loads(body)
                except (ValueError, UnicodeError):
                    request = None
                if isinstance(request, dict):
                    # A JSON-suffixed capture is the same original byte sequence,
                    # allowing existing harness-preflight tools to read it.
                    with (out / f"{identity:04d}-request.json").open("xb") as saved:
                        saved.write(body)
                    record["max_tokens"] = request.get("max_tokens", request.get("max_completion_tokens", request.get("max_output_tokens")))
                    if isinstance(request.get("model"), str):
                        record["model"] = request["model"]
                    if isinstance(request.get("temperature"), (int, float)):
                        record["temperature"] = request["temperature"]
                    record["tool_count"] = len(request["tools"]) if isinstance(request.get("tools"), list) else 0
                    record["stream_requested"] = request.get("stream") is True
                connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
                connection = connection_type(parsed.hostname, target_port, timeout=timeout)
                # http.client supplies target Host and the exact payload length.
                # All other end-to-end headers, including Authorization, survive.
                headers = dict(forward_headers(self.headers, request=True))
                connection.request(self.command, prefix + self.path, body=body if length or self.command in ("POST", "PUT", "PATCH") else None, headers=headers)
                upstream = connection.getresponse()
                record["status"] = upstream.status
                self.send_response(upstream.status)
                for key, value in forward_headers(upstream.headers):
                    self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                sent_headers, self.close_connection = True, True
                streaming = "text/event-stream" in upstream.getheader("Content-Type", "").lower()
                record["streaming"] = streaming
                encoded = upstream.getheader("Content-Encoding", "identity").lower() not in ("", "identity")
                if encoded:
                    record["encoded_response_metrics_unavailable"] = True
                event_lines = []
                line_buffer = bytearray()

                def event(raw):
                    if raw.strip() == b"[DONE]":
                        record["sse_done"] = True
                        return
                    try:
                        value = json.loads(raw)
                    except (ValueError, UnicodeError):
                        return
                    if not isinstance(value, dict):
                        return
                    usage = value.get("usage") or (value.get("response", {}).get("usage") if isinstance(value.get("response"), dict) else None)
                    if isinstance(usage, dict):
                        record["usage"] = usage
                    if isinstance(value.get("timings"), dict):
                        record["timings"] = value["timings"]
                    if value.get("error") or (isinstance(value.get("response"), dict) and value["response"].get("error")):
                        record["api_error"] = True
                    if value.get("type") in ("response.completed", "response.incomplete", "response.failed"):
                        record["response_terminal_event"] = value["type"]
                        if value["type"] == "response.failed":
                            record["api_error"] = True
                    content = value.get("type") in ("response.output_text.delta", "response.function_call_arguments.delta") and bool(value.get("delta"))
                    for choice in value.get("choices", []) if isinstance(value.get("choices"), list) else []:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta") or choice.get("message") or {}
                        if isinstance(delta, dict):
                            content |= any(bool(delta.get(key)) for key in ("content", "reasoning", "reasoning_content", "tool_calls", "function_call"))
                        if choice.get("finish_reason"):
                            record["finish_reason"] = choice["finish_reason"]
                    if content and "first_content_seconds" not in record:
                        record["first_content_seconds"] = time.monotonic() - record["started_monotonic"]

                with (out / f"{identity:04d}-response.raw").open("xb") as saved:
                    while True:
                        # read1 forwards currently available bytes without waiting
                        # for a whole event, line, or compressed response to end.
                        chunk = upstream.read1(64 * 1024)
                        if not chunk:
                            break
                        if "first_byte_seconds" not in record:
                            record["first_byte_seconds"] = time.monotonic() - record["started_monotonic"]
                        saved.write(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if streaming and not encoded:
                            line_buffer.extend(chunk)
                            while b"\n" in line_buffer:
                                line, _, remaining = line_buffer.partition(b"\n")
                                line_buffer[:] = remaining
                                line = line.rstrip(b"\r")
                                if line.startswith(b"data:"):
                                    data = line[5:]
                                    event_lines.append(data[1:] if data.startswith(b" ") else data)
                                elif not line and event_lines:
                                    event(b"\n".join(event_lines))
                                    event_lines.clear()
                if upstream.length not in (None, 0):
                    raise http.client.IncompleteRead(b"", upstream.length)
                if not streaming and not encoded:
                    event((out / f"{identity:04d}-response.raw").read_bytes())
                record["complete"] = True
                if streaming and not encoded:
                    record["stream_completed"] = bool(record.get("sse_done") or record.get("response_terminal_event"))
            except (BrokenPipeError, ConnectionResetError):
                record["disconnected"] = True
            except ValueError:
                record.update(status=400, error="invalid_request_framing")
                if not sent_headers:
                    try:
                        self.fail(400, "invalid_request_framing")
                    except OSError:
                        pass
            except (OSError, http.client.HTTPException):
                record["error"] = "upstream_transport_failure"
                if not sent_headers:
                    record["status"] = 502
                    try:
                        self.fail(502, "upstream_transport_failure")
                    except OSError:
                        pass
            finally:
                if connection:
                    connection.close()
                record["wall_seconds"] = time.monotonic() - record["started_monotonic"]
                with lock:
                    with (out / "requests.jsonl").open("a") as saved:
                        saved.write(json.dumps(record) + "\n")
                        saved.flush()
                        os.fsync(saved.fileno())
                    active.discard(identity)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = forward

    class Server(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = Server((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, active, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=11437)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    server, _, _ = start_proxy(args.target, args.out, args.listen_host, args.listen_port)
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stopped.set())
    print(json.dumps({"listening": server.server_address, "captures": str(args.out)}), flush=True)
    try:
        stopped.wait()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
