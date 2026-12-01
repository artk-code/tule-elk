#!/usr/bin/env python3
"""Compare explicit-token native probes with llama.cpp completion diagnostics.

This checks numerical/architecture behavior, not generation speed or task quality.
Quantized runtimes may accumulate differently; probability deltas are always
reported, and callers may provide an explicit maximum allowed delta.
"""
import argparse
import json
import math
import pathlib


def compare(native, reference, maximum_delta=None):
    prefixes = native["prefixes"]
    if not prefixes or len(prefixes) != len(reference):
        raise ValueError("native/reference prefix counts differ or are empty")
    result = []
    for left, right in zip(prefixes, reference):
        if left["tokens"] != right["request"]["prompt"]:
            raise ValueError("native/reference token IDs differ")
        expected = right["response"]["completion_probabilities"][0]["top_logprobs"]
        actual = left["top_logprobs"]
        a = {entry["id"]: entry["logprob"] for entry in actual}
        b = {entry["id"]: entry["logprob"] for entry in expected}
        if len(a) != len(actual) or len(b) != len(expected):
            raise ValueError("duplicate log probability token IDs")
        if len(a) < 16 or len(b) < 16 or not all(
            math.isfinite(value) for value in [*a.values(), *b.values()]
        ):
            raise ValueError("insufficient or nonfinite log probabilities")
        ids_a = [entry["id"] for entry in actual[:16]]
        ids_b = [entry["id"] for entry in expected[:16]]
        common = a.keys() & b.keys()
        maximum = max(abs(a[token] - b[token]) for token in common)
        matched = ids_a[0] == ids_b[0] and set(ids_a) == set(ids_b)
        if maximum_delta is not None:
            matched = matched and maximum <= maximum_delta
        result.append({
            "tokens": left["tokens"],
            "native_top1": ids_a[0],
            "reference_top1": ids_b[0],
            "top16_order_equal": ids_a == ids_b,
            "top16_set_overlap": len(set(ids_a) & set(ids_b)),
            "top64_overlap": len(common),
            "max_common_logprob_difference": maximum,
            "native_top16": ids_a,
            "reference_top16": ids_b,
            "matched_top1_and_top16_set": matched,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=pathlib.Path)
    parser.add_argument("reference", type=pathlib.Path)
    parser.add_argument("--max-logprob-delta", type=float)
    args = parser.parse_args()
    if args.max_logprob_delta is not None and (
        not math.isfinite(args.max_logprob_delta) or args.max_logprob_delta < 0
    ):
        parser.error("--max-logprob-delta must be finite and nonnegative")
    summary = compare(json.loads(args.native.read_text()),
                      json.loads(args.reference.read_text()), args.max_logprob_delta)
    print(json.dumps(summary, indent=2))
    return 0 if all(case["matched_top1_and_top16_set"] for case in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
