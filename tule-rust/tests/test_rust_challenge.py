"""Independent behavior checks for the Rust challenge validator (stdlib only)."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[1] / "tools/validate_rust_challenge.py"
SPEC = importlib.util.spec_from_file_location("validate_rust_challenge", MODULE)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)

CORRECT = '''fn main() {
    for n in 1..=100 {
        if n % 15 == 0 { println!("FizzBuzz"); }
        else if n % 3 == 0 { println!("Fizz"); }
        else if n % 5 == 0 { println!("Buzz"); }
        else { println!("{}", n); }
    }
}'''


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.case = Path(self.temp.name)
        (self.case / "files").mkdir()

    def answer(self, source):
        path = self.case / "files/fizzbuzz.rs"
        path.write_text(source)
        return path

    def real_validate(self, source, **options):
        if not validator._toolchain(None, None, None)[0]:
            self.skipTest("no Rust compiler available")
        self.answer(source)
        return validator.validate(self.case, **options)

    def test_correct_output_preserves_source_and_requires_obfuscation_review(self):
        result = self.real_validate(CORRECT)
        self.assertEqual(result["status"], "pass")
        self.assertTrue(result["passed"])
        self.assertTrue(result["source"]["unchanged"])
        self.assertEqual(result["source"]["sha256"], hashlib.sha256(CORRECT.encode()).hexdigest())
        self.assertEqual(result["structural_obfuscation"]["status"], "manual_review_required")
        self.assertFalse(result["structural_obfuscation"]["automatically_verified"])
        self.assertEqual((self.case / "validation/run.stdout").read_bytes(), validator.reference_output())
        self.assertEqual(json.loads((self.case / "validation.json").read_text()), result)

    def test_truncation_is_not_success(self):
        result = self.real_validate(CORRECT.replace("1..=100", "1..=99"))
        self.assertEqual(result["status"], "output_mismatch")
        self.assertEqual(result["correctness"]["first_mismatch"]["line"], 100)

    def test_case_matters(self):
        result = self.real_validate(CORRECT.replace('"Fizz"', '"fizz"'))
        self.assertEqual(result["status"], "output_mismatch")
        self.assertEqual(result["correctness"]["first_mismatch"],
                         {"line": 3, "expected": "Fizz", "actual": "fizz"})

    def test_compile_error_keeps_diagnostics_and_does_not_run_stale_binary(self):
        self.answer("this is not Rust")
        if not validator._toolchain(None, None, None)[0]:
            self.skipTest("no Rust compiler available")
        stale = self.case / "validation"
        stale.mkdir()
        (stale / "fizzbuzz").write_text("stale binary must never run")
        result = validator.validate(self.case)
        self.assertEqual(result["status"], "compile_failed")
        self.assertIsNone(result["run"])
        self.assertIn("error", (stale / "compile.stderr").read_text())

    def test_nonzero_exit_is_failure_even_with_correct_output(self):
        result = self.real_validate(CORRECT.replace("\n}", "\n    std::process::exit(2);\n}"))
        self.assertEqual(result["status"], "run_failed")
        self.assertEqual(result["run"]["returncode"], 2)
        self.assertFalse(result["passed"])

    def test_run_timeout(self):
        result = self.real_validate("fn main() { loop { std::thread::sleep(std::time::Duration::from_secs(1)); } }",
                                    run_timeout=0.1)
        self.assertEqual(result["status"], "run_timeout")
        self.assertTrue(result["run"]["timed_out"])
        self.assertFalse(result["passed"])

    def test_compile_timeout(self):
        self.answer(CORRECT)
        fake = self.case / "slow-compiler"
        fake.write_text("#!/bin/sh\nsleep 30\n")
        fake.chmod(0o755)
        result = validator.validate(self.case, compiler=str(fake), compile_timeout=0.1)
        self.assertEqual(result["status"], "compile_timeout")
        self.assertTrue(result["compile"]["timed_out"])
        self.assertIsNone(result["run"])

    def test_missing_source_writes_failure_record(self):
        result = validator.validate(self.case)
        self.assertEqual(result["status"], "source_missing")
        self.assertTrue((self.case / "validation.json").is_file())


if __name__ == "__main__":
    unittest.main()
