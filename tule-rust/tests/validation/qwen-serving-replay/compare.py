"""Compare every FP32 score with native replay on and off on one Vulkan device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import statistics


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("probe", type=Path, help="release build of the inkling_decode_replay example")
    parser.add_argument("weights", type=Path)
    parser.add_argument("fixture", type=Path, help="JSON arrays named prompt and continuation")
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", default=32768, type=int)
    parser.add_argument("--batch", default=128, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for mode in ("control", "replay"):
        raw = args.out / (mode + ".f32")
        env = dict(os.environ, TULE_BENCH_RAW=str(raw),
                   TULEELK_QWEN_DECODE_HOST_PROFILE="summary",
                   TULEELK_QWEN_NATIVE_GRAPH=str(int(mode == "replay")),
                   TULEELK_QWEN_DECODE_PLAN=str(int(mode == "replay")))
        with (args.out / (mode + ".log")).open("w") as log:
            run = subprocess.run([args.probe.resolve(), args.weights, args.fixture,
                                  str(args.context), str(args.batch)], env=env,
                                 stderr=log, stdout=subprocess.PIPE, check=True)
        (args.out / (mode + ".json")).write_bytes(run.stdout)
        measurements = json.loads(run.stdout)
        before, after = measurements["before"], measurements["after"]
        delta = {k: v - before[k] for k, v in after.items() if type(v) is int and type(before[k]) is int}
        with raw.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        results[mode] = dict(score_sha256=sha, score_bytes=raw.stat().st_size,
                             rows=len(measurements["rows"]), stats=delta,
                             tokens_per_s=1/statistics.mean(measurements["step_seconds"]))
    text = json.dumps(results, indent=2)
    (args.out / "comparison.json").write_text(text + "\n")
    print(text)
    a, b = results["control"], results["replay"]
    assert a["score_bytes"] > 0 and a["score_bytes"] == b["score_bytes"]
    assert a["score_sha256"] == b["score_sha256"], "full-vocabulary logits diverged"
    assert b["stats"]["resident_decode_native_replays"] > 0, "native replay was never exercised"
    for run in (a, b):
        steps = run["rows"] - 1
        assert run["stats"]["resident_decode_steps"] == steps
        assert run["stats"]["resident_decode_submissions"] == steps
        assert run["stats"]["uploads"] == 0


if __name__ == "__main__":
    main()
