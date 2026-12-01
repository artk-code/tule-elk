"""Client-side retry feedback for the Grok write-and-validate harness.

Keep one RepeatedFailureTracker per repair conversation. Supply its feedback
callback to distinguish validator results for different inputs. After executing a turn's
writes and appending their actual tool results, call observe with the filenames
written in that turn, the validator report, and its artifact directory. Append
the returned user message if present. An empty list of writes breaks a streak.
"""

import hashlib
import io


_RETRY_INSTRUCTION = (
    "Replace the failing approach with a fresh implementation using safe standard library "
    "operations. Preserve all original requirements and use the available tool to write the replacement."
)
RECOVERY_PROMPT = "The last two attempts wrote identical files and had the same validation failure. " + _RETRY_INSTRUCTION
PREVIEW_BYTES = 96


def byte_preview(value):
    if not value:
        return "<end of output>"
    if len(value) > PREVIEW_BYTES:
        return f"{value[:PREVIEW_BYTES]!r} (first {PREVIEW_BYTES} bytes)"
    return repr(value)


def stdout_feedback(row, folder, expected):
    """Render the real compiler diagnostic, execution failure or first stdout difference."""
    lines = list(io.BytesIO(expected))
    if row["passed"]:
        return f"The compile and all {len(lines)} output lines passed independent validation."
    name = row["file"]
    compiled = row.get("compile_returncode")
    if compiled is None:
        return f"Validation failed. {row.get('error', 'The compiler did not return an exit status.')}"
    if compiled != 0:
        log = (folder / (name + ".compile.log")).read_bytes().decode("utf-8", errors="backslashreplace")
        return log or f"Compilation failed with exit status {compiled}."
    status = row.get("run_returncode")
    if status != 0:
        reason = (f"The program exited with status {status}." if status is not None
                  else row.get("error", "The validator could not execute the program."))
        stderr = folder / (name + ".stderr")
        if stderr.is_file():
            with stderr.open("rb") as stream:
                excerpt = stream.read(PREVIEW_BYTES + 1)
            reason += f" Stderr was {byte_preview(excerpt)}." if excerpt else " Stderr was empty."
        return f"Validation failed. {reason}"
    stdout = folder / (name + ".stdout")
    expected_newlines = expected.count(b"\n")
    detail = (f"Validation failed. The program compiled and exited with status 0. "
              f"Expected {len(expected)} stdout bytes and {expected_newlines} newlines. "
              f"Actual stdout had {stdout.stat().st_size} bytes and {row['lines']} newlines.")
    with stdout.open("rb") as stream:
        for number, wanted in enumerate([*lines, b""], 1):
            actual = stream.readline(max(PREVIEW_BYTES, len(wanted)) + 1)
            if actual != wanted:
                return f"{detail} First differing line {number}. Expected {byte_preview(wanted)}. Actual {byte_preview(actual)}."
    return detail


def validated_tool_results(writes, audit, folder, feedback, tracker=None):
    """Pair executed (call ID, filename) writes with real validator results in reverse call order."""
    writes = list(writes)
    rows = {row["file"]: row for row in audit["programs"]}
    results = []
    diagnostics = {}
    for call_id, name in reversed(writes):
        detail = feedback(rows[name], folder)
        diagnostics[name] = detail
        results.append({"type": "function_call_output", "call_id": call_id,
                        "output": f"The file {name} was written. {detail}"})
    if tracker is not None:
        prompt = tracker.observe((name for _, name in writes), audit, folder, diagnostics)
        if prompt is not None:
            results.append(prompt)
    return results


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _failure_signature(row, directory):
    source = row.get("source_sha256")
    compiled = row.get("compile_returncode")
    if row.get("passed") is not False or not source or compiled is None:
        return None

    if compiled != 0:
        phase, status, artifacts = "compile", compiled, ("compile.log",)
    else:
        status = row.get("run_returncode")
        if status is None:
            return None
        if status != 0:
            phase, artifacts = "run", ("stdout", "stderr")
        else:
            phase, artifacts = "stdout", ("stdout",)

    # Use complete output, including binary data beyond the feedback preview.
    try:
        evidence = tuple(_digest(directory / (row["file"] + "." + suffix)) for suffix in artifacts)
    except OSError:
        return None
    return source, phase, status, evidence


class RepeatedFailureTracker:
    def __init__(self, feedback=None):
        self._feedback = feedback
        self._previous = {}
        self._already_prompted = set()

    def observe(self, written_files, audit, validation_dir, diagnostics=None):
        """Return one follow-up per streak of identical writes and observed failures."""
        current = dict.fromkeys(written_files)
        if audit.get("generated_sources_unchanged", True):
            for row in audit["programs"]:
                name = row["file"]
                if name in current:
                    signature = _failure_signature(row, validation_dir)
                    if signature is not None and self._feedback is not None:
                        # A different test or expectation can produce the same erroneous stdout.
                        detail = diagnostics[name] if diagnostics is not None else self._feedback(row, validation_dir)
                        signature += (hashlib.sha256(detail.encode()).digest(),)
                    current[name] = signature

        repeated = {name for name, signature in current.items()
                    if signature is not None and self._previous.get(name) == signature}
        newly_repeated = repeated - self._already_prompted
        single_write_repeated = len(current) == 1 and current.keys() == self._previous.keys()
        self._previous = current
        self._already_prompted = repeated
        if newly_repeated:
            prompt = RECOVERY_PROMPT
            if not single_write_repeated:
                prompt = ("At least one file was written with identical contents and had the same "
                          "validation failure on the last two attempts. " + _RETRY_INSTRUCTION)
            return {"role": "user", "content": prompt}
        return None
