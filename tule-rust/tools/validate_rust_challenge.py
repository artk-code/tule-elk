#!/usr/bin/env python3
"""Compile an unchanged Rust answer and independently check its FizzBuzz output.

Usage: validate_rust_challenge.py CASE [--compiler PATH] [--sysroot PATH]
The answer must be CASE/files/fizzbuzz.rs. This verifies behavior, not obfuscation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


def reference_output():
    """The challenge's independent 1..100 oracle, with a final newline."""
    return "".join(
        ("FizzBuzz" if n % 15 == 0 else "Fizz" if n % 3 == 0
         else "Buzz" if n % 5 == 0 else str(n)) + "\n"
        for n in range(1, 101)
    ).encode("ascii")


def _toolchain(compiler, sysroot, library_path):
    if compiler is None:
        compiler = shutil.which("rustc")
        if compiler is None:
            bundled = Path(__file__).resolve().parents[2] / "moeserve/deps/rust/usr"
            candidate = bundled / "bin/rustc-1.93"
            if candidate.is_file():
                compiler = str(candidate)
                sysroot = sysroot or str(bundled / "lib/rust-1.93")
                library_path = library_path or str(bundled / "lib/x86_64-linux-gnu")
    return compiler, sysroot, library_path


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _run(command, directory, prefix, timeout, environment):
    """Keep diagnostics on disk; terminate the whole child group on timeout."""
    start = time.monotonic()
    record = {
        "command": [str(item) for item in command],
        "timeout_seconds": timeout,
        "timed_out": False,
        "returncode": None,
        "stdout": str(prefix.with_suffix(".stdout")),
        "stderr": str(prefix.with_suffix(".stderr")),
    }
    with prefix.with_suffix(".stdout").open("wb") as out, \
            prefix.with_suffix(".stderr").open("wb") as err:
        try:
            process = subprocess.Popen(
                record["command"], cwd=directory, env=environment,
                stdout=out, stderr=err, start_new_session=True,
            )
            try:
                record["returncode"] = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                record["timed_out"] = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                record["returncode"] = process.wait()
        except OSError as error:
            record["error"] = str(error)
        for stream in (out, err):
            stream.flush()
            os.fsync(stream.fileno())
    record["wall_seconds"] = time.monotonic() - start
    return record


def validate(case, compiler=None, sysroot=None, library_path=None, *,
             compile_timeout=60.0, run_timeout=5.0):
    """Validate CASE/files/fizzbuzz.rs and persist CASE/validation.json.

    Explicit toolchain paths override defaults. With no compiler argument, rustc
    on PATH is preferred, then this workspace's packaged MoeServe Rust compiler.
    `passed` only means compilation, execution, unchanged source and exact output
    passed. Structural obfuscation always requires a separate manual review.
    """
    if compile_timeout <= 0 or run_timeout <= 0:
        raise ValueError("timeouts must be positive")
    case = Path(case).resolve()
    artifacts = case / "validation"
    artifacts.mkdir(parents=True, exist_ok=True)
    source = case / "files/fizzbuzz.rs"
    expected = reference_output()
    result = {
        "schema_version": 1,
        "status": "not_run",
        "passed": False,
        "source": {"path": str(source)},
        "expected": {"lines": 100, "sha256": hashlib.sha256(expected).hexdigest()},
        "compile": None,
        "run": None,
        "correctness": {"passed": False},
        "structural_obfuscation": {
            "status": "manual_review_required",
            "automatically_verified": False,
        },
    }

    def finish(status):
        result["status"] = status
        result["passed"] = status == "pass"
        if "sha256" in result["source"]:
            try:
                after = hashlib.sha256(source.read_bytes()).hexdigest()
            except OSError:
                after = None
            result["source"]["sha256_after"] = after
            result["source"]["unchanged"] = after == result["source"]["sha256"]
            if not result["source"]["unchanged"]:
                result["status"] = "source_changed"
                result["passed"] = False
        _write_json(case / "validation.json", result)
        return result

    try:
        original = source.read_bytes()
    except OSError as error:
        result["source"]["error"] = str(error)
        return finish("source_missing")
    result["source"].update(size_bytes=len(original), sha256=hashlib.sha256(original).hexdigest())
    compiler, sysroot, library_path = _toolchain(compiler, sysroot, library_path)
    result["toolchain"] = {
        "compiler": str(compiler) if compiler else None,
        "sysroot": str(sysroot) if sysroot else None,
        "library_path": str(library_path) if library_path else None,
    }
    if not compiler:
        return finish("compiler_not_found")
    environment = os.environ.copy()
    if library_path:
        environment["LD_LIBRARY_PATH"] = str(library_path) + (
            os.pathsep + environment["LD_LIBRARY_PATH"]
            if environment.get("LD_LIBRARY_PATH") else ""
        )
    executable = artifacts / "fizzbuzz"
    command = [str(compiler)]
    if sysroot:
        command.extend(["--sysroot", str(sysroot)])
    command.extend(["--edition=2021", "-O", str(source), "-o", str(executable)])
    compiled = _run(command, artifacts, artifacts / "compile", compile_timeout, environment)
    result["compile"] = compiled
    if compiled["timed_out"]:
        return finish("compile_timeout")
    if compiled["returncode"] != 0 or "error" in compiled:
        return finish("compile_failed")
    ran = _run([str(executable)], artifacts, artifacts / "run", run_timeout, environment)
    result["run"] = ran
    if ran["timed_out"]:
        return finish("run_timeout")
    if ran["returncode"] != 0 or "error" in ran:
        return finish("run_failed")
    output_path = artifacts / "run.stdout"
    # Compare a bounded prefix. Oversized output cannot match this tiny oracle;
    # avoid pulling a runaway program's full output back into Python's memory.
    with output_path.open("rb") as stream:
        actual = stream.read(len(expected) + 1)
    exact = actual == expected and output_path.stat().st_size == len(expected)
    result["correctness"] = {
        "passed": exact,
        "exact_stdout": exact,
        "expected_lines": 100,
        "stdout_bytes": output_path.stat().st_size,
        "expected_bytes": len(expected),
        "comparison": "byte-for-byte, including case, line ordering, and final newline",
    }
    if not exact:
        expected_lines = expected.splitlines()
        actual_lines = actual.splitlines()
        for i in range(max(len(expected_lines), len(actual_lines))):
            want = expected_lines[i] if i < len(expected_lines) else None
            got = actual_lines[i] if i < len(actual_lines) else None
            if want != got:
                result["correctness"]["first_mismatch"] = {
                    "line": i + 1,
                    "expected": want.decode("ascii") if want is not None else None,
                    "actual": got.decode("utf-8", errors="replace") if got is not None else None,
                }
                break
    return finish("pass" if exact else "output_mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--compiler")
    parser.add_argument("--sysroot")
    parser.add_argument("--library-path")
    parser.add_argument("--compile-timeout", type=float, default=60.0)
    parser.add_argument("--run-timeout", type=float, default=5.0)
    args = parser.parse_args()
    result = validate(**vars(args))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
