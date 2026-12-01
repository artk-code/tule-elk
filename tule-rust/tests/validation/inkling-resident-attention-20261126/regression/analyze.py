"""Compare archived Grok CLI traces without adding overlapping worker request times."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def load(path):
    return json.loads(path.read_bytes())


def analyze(directory):
    proxy = directory / "proxy"
    records = [r for r in map(json.loads, (proxy / "requests.jsonl").open()) if r.get("usage")]
    usage = {}
    workers = []
    opening = None
    for r in sorted(records, key=lambda item: item["id"]):
        body = load(proxy / f"{r['id']:04}-request.json")["forwarded"]
        if (directory / "effective").is_dir():
            key = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            body = load(directory / "effective" / f"{key}.json")
        tool_count = len(body.get("tools", []))
        if tool_count == 24:
            if opening is None:
                opening = body
            role = "parent"
        elif tool_count == 20:
            prompt = body["messages"][1]["content"]
            language = re.search(r"fizzbuzz\.(cpp|rs|c)\b", prompt).group(1)
            role = f"worker_{language}"
            workers.append(r)
        elif tool_count == 1:
            role = "title"
        else:
            raise ValueError(f"unexpected tool schema in request {r['id']}")
        totals = usage.setdefault(role, dict(requests=0, output_tokens=0))
        totals["requests"] += 1
        totals["output_tokens"] += r["usage"]["completion_tokens"]
    window = (max(r["started_monotonic"] + r["wall_seconds"] for r in workers)
              - min(r["started_monotonic"] for r in workers))
    forwards = {"single_row": 0, "multiple_rows": 0}
    forward_seconds = {k: 0. for k in forwards}
    for line in (directory / "server.log").open():
        if line.startswith('{"inkling_forward"'):
            row = json.loads(line)["inkling_forward"]
            group = "single_row" if row["batch"] == 1 else "multiple_rows"
            forwards[group] += 1
            forward_seconds[group] += sum(row["exclusive_ms"].values()) / 1000
    task = load(directory / "task.json")
    memory = load(directory / "memory/memory-summary.json")["phases"]["task"]
    opening_hash = hashlib.sha256(json.dumps(opening, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(usage=usage, window_from_first_worker_to_last_response_seconds=window,
                task_wall_seconds=task["task_wall_seconds"], forward_counts=forwards,
                forward_seconds=forward_seconds, milliseconds_per_single_row=1000*forward_seconds["single_row"]/forwards["single_row"],
                other_wall_seconds=task["task_wall_seconds"]-sum(forward_seconds.values()),
                server_peak_rss_bytes=memory["process_rss_bytes"]["sampled_peak"],
                end_host_cache_bytes=load(directory/"backend-at-end.json")["prefix_cache"]["retained_bytes"],
                opening_sha256=opening_hash), opening


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument("--require-identical-opening", action="store_true")
    args = parser.parse_args()
    before, left = analyze(args.earlier)
    after, right = analyze(args.later)
    identical = left == right
    dates = []
    for request in (left, right):
        text = request["messages"][1]["content"]
        match = re.search(r"(?m)^Today's date: (\d{4}-\d{2}-\d{2})$", text)
        dates.append(match[1] if match else None)
        if match:
            request["messages"][1]["content"] = text[:match.start(1)] + "<date>" + text[match.end(1):]
    print(json.dumps(dict(earlier=before, later=after, openings_equal=identical,
                          dates=dates, equal_after_masking_only_date=left == right), indent=2))
    if args.require_identical_opening and not identical:
        parser.exit(1, "The opening requests differ. Use a frozen request for the engine comparison.\n")


if __name__ == "__main__":
    main()
