import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from repair_feedback import RECOVERY_PROMPT, RepeatedFailureTracker


class RepairFeedbackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.row = dict(file="candidate", source_sha256=hashlib.sha256(b"source").hexdigest(),
                        passed=False, compile_returncode=0, run_returncode=0)
        self.audit = dict(programs=[self.row], generated_sources_unchanged=True)
        self.tracker = RepeatedFailureTracker()
        self.message = {"role": "user", "content": RECOVERY_PROMPT}

    def write(self, suffix, data):
        (self.folder / (self.row["file"] + "." + suffix)).write_bytes(data)

    def observe(self, writes=None):
        names = [self.row["file"]] if writes is None else writes
        return self.tracker.observe(names, self.audit, self.folder)

    def test_same_source_and_complete_binary_output_prompt_once_per_streak(self):
        prefix = b"bad\x00\n" * 100
        self.write("stdout", prefix + b"a")
        self.assertIsNone(self.observe())
        self.write("stdout", prefix + b"b")
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)
        self.assertIsNone(self.observe())
        self.row["source_sha256"] = hashlib.sha256(b"changed source").hexdigest()
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)

    def test_compilation_requires_matching_diagnostics_and_exit_code(self):
        self.row.update(compile_returncode=1, run_returncode=None)
        self.write("compile.log", b"wrong type")
        self.assertIsNone(self.observe())
        self.write("compile.log", b"missing type")
        self.assertIsNone(self.observe())
        self.row["compile_returncode"] = 2
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)

    def test_runtime_failure_uses_status_stdout_and_stderr(self):
        self.row["run_returncode"] = 2
        self.write("stdout", b"work so far")
        self.write("stderr", b"error")
        self.assertIsNone(self.observe())
        self.write("stdout", b"more work")
        self.assertIsNone(self.observe())
        self.write("stderr", b"different error")
        self.assertIsNone(self.observe())
        self.row["run_returncode"] = 3
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)
        self.row["run_returncode"] = 0
        self.assertIsNone(self.observe())

    def test_only_consecutive_validated_writes_to_the_same_file_count(self):
        self.write("stdout", b"mismatch")
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe([]))
        self.assertIsNone(self.observe())
        self.row["file"] = "another"
        self.write("stdout", b"mismatch")
        self.assertIsNone(self.observe())
        self.row["passed"] = True
        self.assertIsNone(self.observe())
        self.row["passed"] = False
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)

    def test_partial_batch_reports_only_the_repeated_failure(self):
        self.audit["programs"].append(dict(self.row, file="second"))
        writes = ["candidate", "second"]
        self.write("stdout", b"mismatch")
        other_output = self.folder / "second.stdout"
        other_output.write_bytes(b"first error")
        self.assertIsNone(self.observe(writes))
        other_output.write_bytes(b"changed error")
        followup = self.observe(writes)
        self.assertEqual(followup["role"], "user")
        self.assertTrue(followup["content"].startswith("At least one file"))
        self.assertIn("Preserve all original requirements", followup["content"])

    def test_same_stdout_for_a_different_validation_case_is_progress(self):
        self.tracker = RepeatedFailureTracker(lambda row, _: row["test_case"])
        self.write("stdout", b"wrong")
        self.row["test_case"] = "first input"
        self.assertIsNone(self.observe())
        self.row["test_case"] = "second input"
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)

    def test_incomplete_or_unverified_evidence_cannot_trigger_recovery(self):
        self.assertIsNone(self.observe())  # No stdout artifact.
        self.assertIsNone(self.observe())
        self.write("stdout", b"mismatch")
        self.row["run_returncode"] = None
        self.assertIsNone(self.observe())
        self.assertIsNone(self.observe())
        self.row["run_returncode"] = 0
        self.assertIsNone(self.observe())
        self.audit["generated_sources_unchanged"] = False
        self.assertIsNone(self.observe())
        self.audit["generated_sources_unchanged"] = True
        self.assertIsNone(self.observe())
        self.assertEqual(self.observe(), self.message)


if __name__ == "__main__":
    unittest.main()
