#!/usr/bin/env python3
"""Resume a captured Responses write/validate conversation on a running local engine.

The trusted validator module supplies validate(case), reads case/files and writes
its artifacts under case/validation. Return {passed, programs}, with each row's
relative file, passed, source_sha256, compile_returncode and run_returncode. The
module supplies feedback(row, artifact_dir) or EXPECTED stdout bytes for all
programs. The default feedback reads FILE.compile.log, FILE.stdout, FILE.stderr
and the row's stdout newline count (lines). Run model-generated code inside the
validator's own sandbox, as in the three-language Grok validator.
"""

import argparse
from functools import partial
import hashlib
import http.client
import importlib.util
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit

from repair_feedback import RepeatedFailureTracker, stdout_feedback, validated_tool_results


def completed_response(raw, streamed):
    if not streamed:
        response = json.loads(raw)
    else:
        events = []
        for frame in raw.replace(b"\r\n", b"\n").split(b"\n\n"):
            data = b"\n".join(line[5:].lstrip(b" ") for line in frame.split(b"\n") if line.startswith(b"data:"))
            if data and data != b"[DONE]":
                events.append(json.loads(data))
        terminals = [e for e in events if e.get("type") in {"error", "response.failed", "response.incomplete", "response.completed"}]
        if len(terminals) != 1 or terminals[0] is not events[-1] or terminals[0]["type"] != "response.completed":
            raise ValueError("The stream did not end with one completed response")
        response = terminals[0]["response"]
        for index, item in enumerate(response["output"]):
            if item.get("type") == "function_call":
                group = [e for e in events if e.get("output_index") == index]
                done = [e["item"] for e in group if e["type"] == "response.output_item.done"]
                deltas = [e["delta"] for e in group if e["type"] == "response.function_call_arguments.delta"]
                args_done = [e["arguments"] for e in group if e["type"] == "response.function_call_arguments.done"]
                if (done != [item]
                        or (deltas and "".join(deltas) != item["arguments"])
                        or any(a != item["arguments"] for a in args_done)):
                    raise ValueError("Completed tool call differs from the streamed arguments or item")
    if response.get("status") != "completed" or response.get("error") or not isinstance(response.get("output"), list):
        raise ValueError("Response did not complete successfully")
    return response


def relative_name(file_path, model_workspace):
    if not isinstance(file_path, str) or "\0" in file_path:
        raise ValueError("Invalid write path")
    path = PurePosixPath(file_path)
    if path.is_absolute():
        path = path.relative_to(model_workspace)
    if not path.parts or ".." in path.parts:
        raise ValueError(f"Write path leaves the supplied workspace: {file_path!r}")
    return str(path)


def parse_writes(items, model_workspace):
    writes = []
    names, ids = set(), set()
    for item in items:
        if item.get("type") in {"message", "reasoning"}:
            continue
        if item.get("type") != "function_call" or item.get("name") != "write" or item.get("status", "completed") != "completed":
            raise ValueError("Only completed write function calls can be executed")
        args = json.loads(item["arguments"])
        name = relative_name(args["file_path"], model_workspace)
        call_id = item["call_id"]
        if not isinstance(call_id, str) or not call_id or call_id in ids or name in names:
            raise ValueError("A write batch must have unique filenames and call IDs")
        if not isinstance(args["content"], str):
            raise ValueError("Write content must be a string")
        names.add(name)
        ids.add(call_id)
        writes.append((call_id, name, args["content"].encode("utf-8")))
    return writes


def copy_files(source, destination):
    for entry in source.rglob("*"):
        if entry.is_symlink() or not (entry.is_file() or entry.is_dir()):
            raise ValueError(f"Only regular files and directories can seed a repair: {entry}")
    shutil.copytree(source, destination)


def opening_writes(history, files, model_workspace):
    """Only seed the tracker from returned historical writes that match the supplied files."""
    batch, last, receipts = [], [], set()
    for item in history:
        if item.get("type") == "function_call":
            batch.append(item)
        elif item.get("type") == "function_call_output":
            if batch:
                last, batch, receipts = batch, [], set()
            receipts.add(item["call_id"])
    completed = [item for item in last if item.get("name") == "write" and item["call_id"] in receipts]
    return [name for _, name, content in parse_writes(completed, model_workspace)
            if (files / name).is_file() and (files / name).read_bytes() == content]


def validate_case(case, validate):
    audit = validate(case)
    (case / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def run_repair(request_wire, initial_files, model_workspace, output, attempts, validate, feedback, exchange):
    """exchange(wire) returns (HTTP status, response bytes). Each turn gets its own case directory."""
    body = json.loads(request_wire)
    history = body["input"]
    if isinstance(history, str):
        history = [{"role": "user", "content": history}]
    if not isinstance(history, list) or attempts < 1:
        raise ValueError("Provide a Responses input and a positive attempt count")
    model_workspace = PurePosixPath(model_workspace)
    if not model_workspace.is_absolute() or ".." in model_workspace.parts:
        raise ValueError("The model workspace must be an absolute POSIX path")
    initial_files = Path(initial_files).resolve(strict=True)
    output = Path(output).resolve()
    if output == initial_files or initial_files in output.parents:
        raise ValueError("Output must be outside the seed directory")
    output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "attempts": [], "opening_request_sha256": hashlib.sha256(request_wire).hexdigest()}
    try:
        opening = output / "opening"
        files = opening / "files"
        copy_files(initial_files, files)
        initial = validate_case(opening, validate)
        tracker = RepeatedFailureTracker(feedback)
        tracker.observe(opening_writes(history, files, model_workspace), initial, opening / "validation")
        report["passed"] = initial["passed"]
        for number in range(1, attempts + 1):
            if report["passed"]:
                break
            case = output / f"turn-{number}"
            case.mkdir()
            wire = request_wire if number == 1 else json.dumps(body).encode()
            (case / "request.json").write_bytes(wire)
            started = time.monotonic()
            status, raw = exchange(wire)
            row = {"turn": number, "http": status, "response_wall_seconds": time.monotonic() - started}
            report["attempts"].append(row)
            (case / "response.raw").write_bytes(raw)
            if status != 200:
                raise ValueError(f"Responses request returned HTTP {status}")
            response = completed_response(raw, body.get("stream", False))
            writes = parse_writes(response["output"], model_workspace)
            row.update(writes=[name for _, name, _ in writes], usage=response.get("usage"))
            if not writes:
                report["stopped"] = "no_writes"
                break
            # A conflicting path must not leave a partially written case.
            with TemporaryDirectory(dir=case) as temporary:
                staged = Path(temporary) / "files"
                copy_files(files, staged)
                for _, name, content in writes:
                    target = staged / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
                staged.rename(case / "files")
            files = case / "files"
            audit = validate_case(case, validate)
            report["passed"] = row["passed"] = audit["passed"]
            row["programs"] = {p["file"]: p["passed"] for p in audit["programs"]}
            records = validated_tool_results(((call_id, name) for call_id, name, _ in writes), audit,
                                             case / "validation", feedback, tracker)
            row["recovery_followup"] = records[-1].get("role") == "user"
            history.extend(response["output"])
            history.extend(records)
            body["input"] = history
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def local_exchange(endpoint, api_key=None):
    url = urlsplit(endpoint)
    if url.scheme != "http" or url.path != "/v1/responses" or url.query or url.fragment or url.username is not None:
        raise ValueError("Use a local http://HOST:PORT/v1/responses endpoint")
    if url.hostname != "localhost" and not ipaddress.ip_address(url.hostname).is_loopback:
        raise ValueError("The endpoint must be local")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    def exchange(wire):
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
        try:
            conn.request("POST", url.path, body=wire, headers=headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()
    return exchange


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--endpoint", required=True)
    cli.add_argument("--api-key-env", help="Optional environment variable holding the local bearer key")
    cli.add_argument("--request", required=True, type=Path)
    cli.add_argument("--initial-files", required=True, type=Path)
    cli.add_argument("--model-workspace", required=True, help="Absolute workspace named in the recorded prompt")
    cli.add_argument("--validator", required=True, type=Path, help="Trusted Python validator module")
    cli.add_argument("--output", required=True, type=Path, help="Fresh directory for all writes and traces")
    cli.add_argument("--attempts", type=int, default=6)
    args = cli.parse_args()
    path = args.validator.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("repair_validator", path)
    if spec is None or spec.loader is None:
        cli.error("--validator must name a Python module")
    validator = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    sys.modules[spec.name] = validator
    spec.loader.exec_module(validator)
    if hasattr(validator, "feedback"):
        feedback = validator.feedback
    else:
        feedback = partial(stdout_feedback, expected=validator.EXPECTED)
    exchange = local_exchange(args.endpoint, os.environ[args.api_key_env] if args.api_key_env else None)
    report = run_repair(args.request.read_bytes(), args.initial_files, args.model_workspace, args.output,
                        args.attempts, validator.validate, feedback, exchange)
    print(f"{len(report['attempts'])} repair turns, passed={report['passed']}. Trace in {args.output / 'report.json'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
