#!/usr/bin/env python3
"""Run the two Tule Elk GLM Vulkan paths with fixed token IDs and measure VRAM."""

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

from benchmark_grok import file_sha256, write_json
from benchmark_memory import MemorySampler

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


def run_case(args, path, mode, cap):
    path.mkdir()
    process = None
    sampler = MemorySampler(lambda: process.pid if process is not None else None,
                            interval=args.sample_interval).start()
    command = [str(args.binary), str(args.model), str(args.input), mode,
               str(cap * 1024 - args.reserve_mib), str(args.trials),
               str(args.warmups), str(args.threads)]
    t0 = time.monotonic()
    result = {"cap_gib": cap, "mode": mode, "command": command, "passed": False}
    try:
        with (path / "stdout.json").open("wb") as stdout, (path / "stderr.log").open("wb") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
            sampler.phase("replay_process")
            try:
                code = process.wait(timeout=args.process_timeout)
            except subprocess.TimeoutExpired:
                result["timed_out"] = True
                process.kill()
                code = process.wait()
        result["returncode"] = code
        if code == 0:
            report = json.loads((path / "stdout.json").read_text())
            if report["mode"] != mode or len(report["trials"]) != args.trials:
                raise ValueError("replay output differs from requested mode or trial count")
            result.update(report=report, passed=True)
    except (OSError, ValueError, KeyError) as error:
        result["error"] = str(error)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        result["process_wall_seconds"] = time.monotonic() - t0
        memory = sampler.stop(path / "memory")
        for name, key in (("peak_vram_gib", "global_vram_bytes"),
                          ("peak_gtt_gib", "global_gtt_bytes"),
                          ("peak_process_rss_gib", "process_rss_bytes")):
            value = memory["session"].get(key, {}).get("sampled_peak")
            result[name] = value / GIB if value is not None else None
        result["sample_gap_seconds_max"] = memory["sample_gap_seconds_max"]
        result["fits_vram"] = result["peak_vram_gib"] is not None and result["peak_vram_gib"] <= cap
    if result["passed"]:
        for key in ("wall_seconds", "prefill_seconds", "decode_seconds", "readbacks", "dispatches",
                    "activation_upload_bytes", "activation_readback_bytes"):
            result["median_" + key] = statistics.median(trial[key] for trial in result["report"]["trials"])
    write_json(path / "case.json", result)
    return result


def compare(matrix, batched, tolerance, time_ratio):
    if not (matrix["passed"] and batched["passed"]):
        return {"same_top_tokens": False, "passed": False}
    matrix_trials = matrix["report"]["trials"]
    batched_trials = batched["report"]["trials"]
    reference = matrix_trials[0]["top_predictions"]
    all_trials = matrix_trials + batched_trials
    tokens = [token for token, _ in reference]
    same = all([token for token, _ in trial["top_predictions"]] == tokens for trial in all_trials)
    max_error = max(abs(logit - expected)
                    for trial in all_trials
                    for (_, logit), (_, expected) in zip(trial["top_predictions"], reference))
    parity = same and max_error <= tolerance
    wall_ratio = batched["median_wall_seconds"] / matrix["median_wall_seconds"]
    for case in (matrix, batched):
        if parity and case["fits_vram"]:
            case["peak_gib_seconds"] = case["peak_vram_gib"] * case["median_wall_seconds"]
    return {"same_top_tokens": same, "max_selected_logit_delta": max_error,
            "logit_tolerance": tolerance, "passes_parity": parity,
            "batched_wall_ratio_to_matrix": wall_ratio,
            "passes_wall_limit": wall_ratio <= time_ratio,
            "passed": parity and batched["fits_vram"] and wall_ratio <= time_ratio}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/glm_replay")
    parser.add_argument("--input", type=Path, default=ROOT / "tests/fixtures/glm-fixed-replay.json")
    parser.add_argument("--vram-gib", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--reserve-mib", type=int, default=3584,
                        help="estimated space outside encoded weight caching (default 3584 MiB)")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--process-timeout", type=float, default=300)
    parser.add_argument("--sample-interval", type=float, default=.005)
    parser.add_argument("--top-logit-tolerance", type=float, default=.002)
    parser.add_argument("--max-batched-wall-ratio", type=float, default=1.25)
    args = parser.parse_args()
    numeric = (args.sample_interval, args.process_timeout, args.top_logit_tolerance, args.max_batched_wall_ratio)
    if (len(set(args.vram_gib)) != len(args.vram_gib) or args.reserve_mib < 0
        or not all(map(math.isfinite, numeric))
        or args.reserve_mib >= min(args.vram_gib) * 1024 or args.trials < 1
        or args.warmups < 0 or args.threads < 1 or args.sample_interval <= 0
        or args.process_timeout <= 0 or args.top_logit_tolerance < 0 or args.max_batched_wall_ratio <= 0):
        parser.error("invalid replay limits or counts")
    for field in ("model", "input", "binary"):
        path = getattr(args, field).resolve(strict=True)
        setattr(args, field, path)
    args.out.mkdir(parents=True, exist_ok=False)
    identity = {field + "_sha256": file_sha256(getattr(args, field)) for field in ("model", "input", "binary")}
    write_json(args.out / "identity.json", identity)
    comparisons = []
    for i, cap in enumerate(args.vram_gib):
        order = ("matrix", "batched") if i % 2 == 0 else ("batched", "matrix")
        cases = {mode: run_case(args, args.out / f"{cap}gib-{mode}", mode, cap) for mode in order}
        comparison = compare(cases["matrix"], cases["batched"], args.top_logit_tolerance, args.max_batched_wall_ratio)
        comparisons.append({"cap_gib": cap, **comparison, **cases})
    report = {"identity": identity, "comparisons": comparisons,
              "peak_scope": "sampled machine VRAM throughout each process, including load and warmup",
              "wall_scope": "median fixed prefill and forced decode after identical warmup in each process"}
    write_json(args.out / "report.json", report)
    for row in comparisons:
        for mode in ("matrix", "batched"):
            case = row[mode]
            print(f"{row['cap_gib']} GiB {mode}: peak {case['peak_vram_gib']}, "
                  f"wall {case.get('median_wall_seconds')}, readbacks {case.get('median_readbacks')}")
    return 0 if all(row["passed"] for row in comparisons) else 1


if __name__ == "__main__":
    raise SystemExit(main())
