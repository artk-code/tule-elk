import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_memory import MemorySampler, summarize_series


class SummaryTests(unittest.TestCase):
    def test_irregular_samples_are_time_weighted(self):
        result = summarize_series([(0, 10), (.1, 30), (1, 0)], 0, 1, .5)
        self.assertAlmostEqual(result["time_weighted_mean"], 28)
        self.assertEqual(result["sampled_peak"], 30)
        self.assertAlmostEqual(result["max_rolling_mean"], 30)

    def test_shifted_transition_is_rolling_maximum(self):
        result = summarize_series([(0, 0), (.25, 100), (.75, 0), (2, 0)], 0, 2, 1)
        self.assertAlmostEqual(result["max_rolling_mean"], 50)
        self.assertAlmostEqual(result["time_weighted_mean"], 25)

    def test_clips_to_phase_using_preceding_sample(self):
        result = summarize_series([(0, 10), (1, 30), (2, 0)], .5, 1.5, .5)
        self.assertAlmostEqual(result["time_weighted_mean"], 20)
        self.assertAlmostEqual(result["max_rolling_mean"], 30)
        self.assertAlmostEqual(result["coverage_seconds"], 1)

    def test_unavailable_intervals_are_not_zero(self):
        result = summarize_series([(0, 10), (.5, None), (1.5, 30)], 0, 2, 1)
        self.assertAlmostEqual(result["time_weighted_mean"], 20)
        self.assertAlmostEqual(result["coverage_seconds"], 1)
        self.assertIsNone(result["max_rolling_mean"])

    def test_absent_and_short_intervals(self):
        result = summarize_series([], 0, .5, 1)
        self.assertIsNone(result["sampled_peak"])
        self.assertIsNone(result["time_weighted_mean"])
        self.assertIsNone(result["max_rolling_mean"])
        self.assertEqual(result["coverage_seconds"], 0)

    def test_rejects_duplicate_times(self):
        with self.assertRaises(ValueError):
            summarize_series([(0, 1), (0, 2)], 0, 1)

    def test_sampler_persists_process_and_phase_data(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = MemorySampler(lambda: os.getpid(), interval=.002, window=.005).start()
            sampler.phase("task")
            time.sleep(.015)
            result = sampler.stop(temp)
            self.assertIn("task", result["phases"])
            self.assertIn(os.getpid(), result["pids_observed"])
            self.assertGreater(result["phases"]["task"]["process_rss_bytes"]["sampled_peak"], 0)
            with gzip.open(Path(temp) / "memory.csv.gz", "rt") as f:
                self.assertIn("process_rss_bytes", f.readline())
            self.assertEqual(json.loads((Path(temp) / "memory-summary.json").read_text())["samples"], result["samples"])


if __name__ == "__main__":
    unittest.main()
