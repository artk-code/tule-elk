"""Pinned input and outgoing request captures for the three-language Grok fixture."""
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

FIXTURE_DATE = "2026-11-25"
PARENT_VERIFIES = (
    "Delegate one source file to each language worker. Ask each worker to write its file "
    "and report its path without compiling or running it. As the parent, compile and "
    "verify all three programs once. If one fails, repair and recheck only that program."
)
CALLER_VERIFIES = (
    "Delegate each source file to one worker and give it the absolute destination path. "
    "Ask workers to write their file without compiling or running it. The caller compiles "
    "and checks the saved revision against all 100 expected lines after each write. "
    "A passing worker returns the verified path and source SHA-256 automatically. "
    "Use that receipt for that revision. Check any outstanding task requirements, and "
    "repair and recheck only a missing, changed, or failing deliverable."
)
# Match only the context header Grok emits for this fixture.
PARENT_HEADER = re.compile(r"\A(<user_info>\nOS Version: linux\nShell: /bin/sh\nWorkspace Path: /tmp/grok3-8jz5umqa/work\nToday's date: )\d{4}-\d{2}-\d{2}(\n</user_info>)")
WORKER_HEADER = re.compile(r"(?m)^(<user_info>\nOS: linux\nShell: /bin/bash\nWorkspace Path: /tmp/grok3-8jz5umqa/work\nCurrent Date: )\d{4}-\d{2}-\d{2}(\n</user_info>)")
# Normalized system instructions, workspace rules, and workflow metadata shared
# by the pinned Qwen and GLM coordinator openings across all three engines.
PARENT_CONTEXT_SHA256 = "63339f7c9b79802a9651f9860ab73136f3548bae62aed52d7801978490f150a0"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare(document):
    messages = document.get("messages", [])
    names = {t.get("function", {}).get("name") for t in document.get("tools", [])}
    for i, pattern, role, marker in ((0, WORKER_HEADER, "system", "wait_commands_or_subagents"),
                                      (1, PARENT_HEADER, "user", "spawn_subagent")):
        count = 0
        if i < len(messages) and messages[i].get("role") == role:
            msg = messages[i]
            if isinstance(msg.get("content"), str):
                msg["content"], count = pattern.subn(r"\g<1>" + FIXTURE_DATE + r"\2", msg["content"], count=1)
        if marker in names and count != 1:
            raise ValueError(f"missing expected {role} date header in three-language benchmark")
    for msg in messages:
        if msg.get("role") == "assistant":
            msg.pop("model_id", None)


def _grok_opening_context(messages):
    if len(messages) == 4 and digest(messages[:-1]) == PARENT_CONTEXT_SHA256:
        return messages[:-1]
    return ()


class _TimedResponse:
    """Record when each byte range reached the proxy, retaining the exact SSE body."""
    def __init__(self, response, clock):
        self.response = response
        self.clock = clock
        self.offset = 0

    def __getattr__(self, name):
        return getattr(self.response, name)

    def _stamp(self, data):
        if data:
            self.offset += len(data)
            self.clock["receipts"].append((self.offset, time.monotonic_ns()))
        return data

    def readline(self, *args):
        return self._stamp(self.response.readline(*args))

    def read1(self, *args):
        return self._stamp(self.response.read1(*args))

    def read(self, *args):
        return self._stamp(self.response.read(*args))


def capture_upstream(proxy, dest, *, workers=None, delegation=None):
    """Capture requests and optionally serve a caller-declared independent opening."""
    directory = dest / "effective"
    directory.mkdir()
    clocks = dest / "http-stream-clocks"
    clocks.mkdir()
    connection = proxy.http.client.HTTPConnection

    class FixtureConnection(connection):
        clock = None
        local_response = None
        review = None

        def request(self, method, url, body=None, headers=None, *, encode_chunked=False):
            if method == "POST" and url == "/v1/chat/completions" and body:
                document = json.loads(body)
                received = digest(document)
                streaming = document.get("stream") is True
                prepare(document)
                opening = (delegation.respond(document, context=_grok_opening_context(document.get("messages", [])))
                           if delegation is not None else None)
                terminal = workers.check(document) if workers is not None and opening is None else None
                body = json.dumps(document).encode()
                # Identical concurrent requests share a capture. Publish complete bytes atomically.
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as saved:
                    saved.write(body)
                Path(saved.name).replace(directory / (received + ".json"))
                if opening is not None:
                    self.local_response = opening
                    self.clock = {"received_sha256": received, "effective_sha256": digest(document),
                                  "caller_delegated": True, "delegation_plan_sha256": delegation.sha256,
                                  "worker_count": delegation.worker_count, "streaming": streaming,
                                  "caller_response_ready_ns": time.monotonic_ns(), "receipts": []}
                    return
                if streaming:
                    self.clock = {"received_sha256": received, "effective_sha256": digest(document),
                                  "upstream_start_ns": time.monotonic_ns(), "receipts": []}
                if terminal is not None:
                    from verified_workers import CoordinatorReview, WorkerResponse
                if terminal is not None and isinstance(terminal, CoordinatorReview):
                    self.review = terminal
                elif terminal is not None:
                    self.local_response = WorkerResponse(document, terminal)
                    if self.clock is not None:
                        self.clock["caller_verified"] = True
                    return
            return super().request(method, url, body, headers or {}, encode_chunked=encode_chunked)

        def getresponse(self):
            # http.client may close the connection internally before returning a
            # valid response when the upstream sends Connection: close.
            clock, self.clock = self.clock, None
            try:
                if self.local_response is None:
                    response = super().getresponse()
                    if self.review is not None:
                        review, self.review = self.review, None
                        if response.status == 200:
                            response = review.respond(json.loads(response.read()))
                else:
                    response, self.local_response = self.local_response, None
            finally:
                self.clock = clock
            if clock is None:
                return response
            clock["headers_ns"] = time.monotonic_ns()
            return _TimedResponse(response, clock)

        def close(self):
            try:
                super().close()
            finally:
                clock, self.clock = self.clock, None
                if clock is not None:
                    with tempfile.NamedTemporaryFile(dir=clocks, mode="w", delete=False) as saved:
                        json.dump(clock, saved, separators=(",", ":"))
                    Path(saved.name).replace(clocks / (Path(saved.name).name + ".json"))

    proxy.http = SimpleNamespace(client=SimpleNamespace(HTTPConnection=FixtureConnection),
                                 server=proxy.http.server)


def summarize(dest):
    totals = {}
    opening = None
    for record in sorted(map(json.loads, (dest / "proxy/requests.jsonl").read_text().splitlines()),
                         key=lambda row: row["id"]):
        if record["path"] != "/v1/chat/completions":
            continue
        capture = dest / "proxy" / f"{record['id']:04d}-request.json"
        received = json.loads(capture.read_bytes())["forwarded"]
        body = json.loads((dest / "effective" / (digest(received) + ".json")).read_bytes())
        names = {t.get("function", {}).get("name") for t in received.get("tools", [])}
        if "spawn_subagent" in names:
            caller = "parent"
            if opening is None:
                opening = digest(body)
        elif names == {"session_title"}:
            caller = "title"
        elif names:
            caller = "worker"
        else:
            caller = "other"
        group = totals.setdefault(caller, {"requests": 0, "reported_output_tokens": 0})
        group["requests"] += 1
        group["reported_output_tokens"] += (record.get("usage") or {}).get("completion_tokens", 0)
    return {"date": FIXTURE_DATE, "effective_opening_sha256": opening, "callers": totals}


def live_score(dest):
    """Score a finished, independently compiled three-language workflow."""
    def read(name):
        return json.loads((dest / name).read_bytes())

    timing = read("task.json")
    validation = read("validation/report.json")
    programs = {p["file"]: p["passed"] for p in validation["programs"]}
    required = {"fizzbuzz.c", "fizzbuzz.cpp", "fizzbuzz.rs"}
    verified = (validation["passed"] is True and required.issubset(programs)
                and all(programs[name] is True for name in required))
    task_memory = read("memory/memory-summary.json")["phases"]["task"]
    driver = task_memory["global_vram_bytes"]["sampled_peak"] / (1 << 30)
    ram = task_memory["host_used_bytes"]["sampled_peak"] / (1 << 30)
    wall = timing.get("task_wall_seconds")
    completed = (timing.get("agent_turn_completed") is True
                 and timing.get("grok_returncode_before_cleanup") in (None, 0)
                 and timing.get("active_requests_at_drain") == []
                 and isinstance(wall, (float, int)) and wall > 0)
    eligible = verified and completed
    return {"programs": programs, "agent_completed": completed, "score_eligible": eligible,
            "process_wall_s": timing["process_wall_seconds"], "task_wall_s": wall,
            "peak_driver_gib": driver, "peak_linux_gib": ram,
            "wall_vram_gib_s": wall * driver if eligible else None}


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description="Score a recorded three-language Grok case.")
    cli.add_argument("case", type=Path)
    result = live_score(cli.parse_args().case)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["score_eligible"] else 1)
