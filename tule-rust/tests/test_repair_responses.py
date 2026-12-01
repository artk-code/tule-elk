import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from repair_feedback import RECOVERY_PROMPT, stdout_feedback
from repair_responses import completed_response, local_exchange, parse_writes, run_repair


def write_call(call_id, content, path="/recorded/work/src/answer"):
    return {"type": "function_call", "id": "item-" + call_id, "call_id": call_id, "name": "write",
            "status": "completed", "arguments": json.dumps({"file_path": path, "content": content})}


def stream_for(*calls):
    response = {"status": "completed", "output": list(calls)}
    events = []
    for index, call in enumerate(calls):
        events.append({"type": "response.function_call_arguments.delta", "output_index": index, "delta": call["arguments"]})
        events.append({"type": "response.output_item.done", "output_index": index, "item": call})
    events.append({"type": "response.completed", "response": response})
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)


class RepairClientTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.seed = self.root / "seed"
        (self.seed / "src").mkdir(parents=True)
        (self.seed / "src/answer").write_bytes(b"wrong")
        history = [{"role": "user", "content": "Write the answer."}, write_call("opening", "wrong"),
                   {"type": "function_call_output", "call_id": "opening", "output": "Incorrect result."}]
        self.body = {"input": history, "model": "local", "stream": True, "temperature": 0,
                     "tools": [{"type": "function", "name": "write", "parameters": {}}]}
        self.wire = (json.dumps(self.body, indent=1) + "\n").encode()

    @staticmethod
    def validate(case):
        content = (case / "files/src/answer").read_bytes()
        artifacts = case / "validation/src"
        artifacts.mkdir(parents=True)
        (artifacts / "answer.stdout").write_bytes(content)
        row = dict(file="src/answer", passed=content == b"right", compile_returncode=0, run_returncode=0,
                   lines=content.count(b"\n"), source_sha256=hashlib.sha256(content).hexdigest())
        return {"passed": row["passed"], "programs": [row], "generated_sources_unchanged": True}

    def run_client(self, exchange):
        return run_repair(self.wire, self.seed, "/recorded/work", self.root / "result", 4, self.validate,
                          lambda row, directory: stdout_feedback(row, directory, b"right"), exchange)

    def test_resumes_exact_wire_then_preserves_tool_feedback_and_fixes_file(self):
        first, second = write_call("first", "wrong"), write_call("second", "right")
        with patch("repair_responses.http.client.HTTPConnection") as connection:
            reply = connection.return_value.getresponse.return_value
            reply.status = 200
            reply.read.side_effect = [stream_for(first), stream_for(second)]
            report = self.run_client(local_exchange("http://127.0.0.1:12345/v1/responses"))
        sent = connection.return_value.request.call_args_list
        self.assertEqual(sent[0].kwargs["body"], self.wire)
        next_body = json.loads(sent[1].kwargs["body"])
        receipt, guidance = next_body["input"][-2:]
        self.assertEqual(next_body, {**self.body, "input": [*self.body["input"], first, receipt, guidance]})
        self.assertEqual(receipt["call_id"], "first")
        self.assertIn("Expected b'right'. Actual b'wrong'.", receipt["output"])
        self.assertEqual(guidance, {"role": "user", "content": RECOVERY_PROMPT})
        self.assertTrue(report["passed"])
        self.assertEqual([r["passed"] for r in report["attempts"]], [False, True])
        self.assertEqual((self.seed / "src/answer").read_bytes(), b"wrong")
        self.assertEqual((self.root / "result/turn-2/files/src/answer").read_bytes(), b"right")

    def test_incomplete_or_conflicting_stream_cannot_write(self):
        first = write_call("first", "changed")
        raw = stream_for(first)
        truncated = raw[:raw.rindex(b"data:")]
        with self.assertRaisesRegex(ValueError, "completed response"):
            self.run_client(lambda wire: (200, truncated))
        self.assertFalse((self.root / "result/turn-1/files").exists())
        self.assertEqual((self.root / "result/turn-1/response.raw").read_bytes(), truncated)
        mismatched = raw.replace(b"changed", b"other", 1)
        with self.assertRaisesRegex(ValueError, "differs"):
            completed_response(mismatched, True)

    def test_paths_and_tool_types_are_checked_before_writing(self):
        first = write_call("one", "changed")
        for path in ("../escape", "/outside/work/escape", "/recorded/work/../escape", "."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                parse_writes([first, write_call("two", "ignored", path)], "/recorded/work")
        with self.assertRaisesRegex(ValueError, "Only completed write"):
            parse_writes([first, dict(write_call("two", "ignored"), name="other")], "/recorded/work")
        conflict = write_call("two", "ignored", "src/answer/child")
        with self.assertRaises(OSError):
            self.run_client(lambda wire: (200, stream_for(first, conflict)))
        self.assertFalse((self.root / "result/turn-1/files").exists())
        self.assertEqual((self.seed / "src/answer").read_bytes(), b"wrong")

    def test_symlink_in_seed_is_rejected_before_any_request(self):
        (self.seed / "link").symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "regular files"):
            self.run_client(lambda wire: self.fail("seed was not rejected"))


if __name__ == "__main__":
    unittest.main()
