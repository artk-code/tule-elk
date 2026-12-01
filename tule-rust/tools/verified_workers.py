"""Caller-side completion for single-file workers in the three-language fixture."""
import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import uuid
from pathlib import Path

from caller_delegation import CallerResponse


class VerifiedWorkers:
    def __init__(self, work, dest, validate):
        self.work = Path(work)
        self.dest = Path(dest) / "worker-checks"
        self.dest.mkdir()
        self.validate = validate
        self.names = ("fizzbuzz.c", "fizzbuzz.cpp", "fizzbuzz.rs")
        self.issued = {name: set() for name in self.names}
        self.locks = {name: threading.Lock() for name in self.names}

    def snapshot(self, path):
        try:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                return f.read() if stat.S_ISREG(os.fstat(f.fileno()).st_mode) else None
        except OSError:
            return None

    def revision_check(self, path, source):
        """Validate once per revision within this run's fixed validation environment."""
        digest = hashlib.sha256(source).hexdigest()
        receipt = self.dest / (path.name + "-" + digest)
        if not receipt.is_dir():
            with tempfile.TemporaryDirectory(dir=self.dest) as tmp:
                case = Path(tmp) / "case"
                (case / "files").mkdir(parents=True)
                (case / "files" / path.name).write_bytes(source)
                # The existing validator skips absent siblings. Only this snapshot is compiled.
                report = self.validate(case)
                row = next(r for r in report["programs"] if r["file"] == path.name)
                if row.get("source_sha256") != digest or not report["generated_sources_unchanged"]:
                    raise RuntimeError("validator returned a different source revision")
                (case / "receipt.json").write_text(json.dumps(row))
                case.rename(receipt)
        row = json.loads((receipt / "receipt.json").read_text())
        return digest, receipt, row

    def review_coordinator(self, body):
        return prepare_verified_review(body, self.issued, self.current_checks, self.first_changed)

    def first_changed(self, checks):
        for path, check in checks.items():
            if self.snapshot(Path(path)) != check["source"].encode():
                return path
        return None

    def current_checks(self):
        # Unexpected files may require cleanup or other work outside this review.
        if {item.name for item in self.work.iterdir()} != set(self.names):
            return
        sources = {}
        checks = []
        for name in self.names:
            path = self.work / name
            with self.locks[name]:
                source = self.snapshot(path)
                if source is None:
                    return
                try:
                    code = source.decode("utf-8")
                except UnicodeDecodeError:
                    return
                digest, receipt, row = self.revision_check(path, source)
                sources[path] = source
                checks.append({"path": str(path), "sha256": digest, "source": code, "passed": row["passed"],
                               "verification": "Passed compilation and all 100 output lines."
                               if row["passed"] else self.failure_detail(path, receipt, row)})
        if any(self.snapshot(path) != source for path, source in sources.items()):
            return
        return checks

    def check(self, body):
        """Return a terminal report or attach a failing check to the genuine tool result."""
        messages = body.get("messages", [])
        names = {t.get("function", {}).get("name") for t in body.get("tools", [])}
        if "spawn_subagent" in names:
            return self.review_coordinator(body)
        if "wait_commands_or_subagents" not in names or len(messages) < 4:
            return None
        assignment = messages[1]
        call, result = messages[-2:]
        if (assignment.get("role") != "user" or not isinstance(assignment.get("content"), str)
                or result.get("role") != "tool" or call.get("role") != "assistant"
                or not isinstance(result.get("content"), str)):
            return None
        paths = [self.work / n for n in self.names
                 if re.search(re.escape(str(self.work / n)) + r"(?![\w/-]|\.[\w/])", assignment["content"])]
        calls = call.get("tool_calls", [])
        if len(paths) != 1 or len(calls) != 1 or not result.get("tool_call_id") or calls[0].get("id") != result["tool_call_id"]:
            return None
        path = paths[0]
        fn = calls[0].get("function", {})
        try:
            args = json.loads(fn["arguments"])
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(args, dict):
            return None
        if fn.get("name") == "write":
            if args.get("file_path") != str(path) or not isinstance(args.get("content"), str):
                return None
        elif fn.get("name") == "search_replace":
            if args.get("file_path", args.get("target_file")) != str(path):
                return None
        elif fn.get("name") == "run_terminal_command":
            if str(path) not in str(args.get("command", "")) or not result["content"].startswith("exit: 0\n"):
                return None
        else:
            return None

        with self.locks[path.name]:
            source = self.snapshot(path)
            if source is None or (fn["name"] == "write" and source != args["content"].encode()):
                return None
            digest, receipt, row = self.revision_check(path, source)
            if self.snapshot(path) != source:
                return None
            if row["passed"]:
                report = f"{path} — verified revision {digest}. Compiled successfully and matched all 100 expected output lines."
                self.issued[path.name].add(report)
                return report
            detail = self.failure_detail(path, receipt, row)
            result["content"] += f"\nParent verification failed for {path.name} revision {digest}: {detail}\nRepair only this file."
            return None

    @staticmethod
    def failure_detail(path, receipt, row):
        if row.get("compile_returncode") not in (None, 0):
            with (receipt / "validation" / (path.name + ".compile.log")).open("rb") as log:
                detail = log.read(2048).decode(errors="replace")
        else:
            detail = row.get("error") or f"exit={row.get('run_returncode')}, stdout must match all 100 expected lines byte for byte."
            output = receipt / "validation" / (path.name + ".stdout")
            if output.is_file():
                with output.open("rb") as f:
                    actual = f.read(4096).splitlines(keepends=True)
                for n in range(1, 101):
                    want = (("Fizz" if n % 3 == 0 else "") + ("Buzz" if n % 5 == 0 else "") or str(n)) + "\n"
                    got = actual[n-1] if n <= len(actual) else b""
                    if got != want.encode():
                        detail += f" First difference at line {n}: expected {want!r}, got {got[:100]!r}."
                        break
        return detail


def prepare_verified_review(body, issued, current_checks, first_changed):
    """Activate final review after all caller-issued handoffs arrive.

    issued maps required deliverables to the exact handoff lines issued in this
    run. current_checks must return evidence for current inputs and acceptance
    criteria, or None if broader actions are still needed.
    """
    if (not issued or body.get("tool_choice", "auto") != "auto"
            or (body.get("response_format") or {}).get("type", "text") != "text"):
        return
    messages = body.get("messages", [])
    if not messages or messages[-1].get("role") != "tool":
        return
    # Start only after the caller has received each worker's terminal handoff.
    # A later user turn can introduce new requirements and needs its full toolset.
    delivered = set()
    seen_assistant = False
    for msg in messages:
        if msg.get("role") == "assistant":
            seen_assistant = True
        if seen_assistant and msg.get("role") == "user":
            return
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            delivered.update(msg["content"].splitlines())
    if any(handoffs.isdisjoint(delivered) for handoffs in issued.values()):
        return
    checks = current_checks()
    if not checks or not isinstance(messages[-1].get("content"), str):
        return
    if not {"search_replace", "read_file"}.issubset(
            t.get("function", {}).get("name") for t in body.get("tools", [])):
        return
    return CoordinatorReview(body, checks, first_changed)


class CoordinatorReview:
    """A constrained decision: finish, or repair one specific reviewed artifact."""
    def __init__(self, body, checks, first_changed):
        self.first_changed = first_changed
        self.client = dict(body)
        self.checks = {c["path"]: c for c in checks}
        failed = [c["path"] for c in checks if not c["passed"]]
        self.targets = failed or ["", *self.checks]
        body.update(tools=[], tool_choice="none", stream=False)
        body.pop("stream_options", None)
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "verified_review", "strict": True, "schema": {
                "type": "object", "additionalProperties": False, "required": ["repair_path", "text"],
                "properties": {"repair_path": {"type": "string", "enum": self.targets},
                               "text": {"type": "string"}}}}}
        body["messages"] = [m for m in body["messages"] if m.get("role") in ("system", "developer", "user")]
        body["messages"].append({"role": "user", "content": (
            "Final review. The caller has collected all workers. Use the attached current "
            "sources and authoritative check results. Inspect remaining requirements. "
            "On success set repair_path to the empty string and text to the final user report. "
            "Only for a specific defect, select that file's repair_path and set text to its "
            "complete corrected source. The caller checks a changed file automatically.\n"
            + json.dumps(checks, ensure_ascii=False))})

    def respond(self, result):
        choice = result["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("incomplete coordinator review")
        decision = json.loads(choice["message"]["content"])
        path, text = decision["repair_path"], decision["text"]
        if path not in self.targets or not isinstance(text, str) or not text.strip():
            raise ValueError("invalid coordinator decision")
        call = None
        changed = self.first_changed(self.checks)
        if changed:
            call = {"name": "read_file", "arguments": json.dumps({"target_file": changed})}
        elif path:
            source = self.checks[path]["source"]
            if source == text:
                raise ValueError("repair leaves the reviewed revision unchanged")
            call = {"name": "search_replace", "arguments": json.dumps({
                "file_path": path, "old_string": source, "new_string": text})}
        return WorkerResponse(self.client, "" if call else text, usage=result["usage"], call=call)


class WorkerResponse(CallerResponse):
    """Encode caller results in the original chat or SSE format, preserving review usage."""

    def __init__(self, body, text, *, usage=None, call=None):
        calls = [{"id": "call_" + uuid.uuid4().hex, "type": "function", "function": call}] if call else []
        super().__init__(body, text, response_id="handoff-" + hashlib.sha256(text.encode()).hexdigest()[:24],
                         model=body["model"], usage=usage, tool_calls=calls)
