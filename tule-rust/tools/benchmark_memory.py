"""Linux process/system memory samples with separate UMA accounting domains."""

from bisect import bisect_right
import csv
import gzip
import json
from pathlib import Path
import threading
import time


def summarize_series(points, start, end, window=1.0):
    """Summarize held samples, excluding intervals whose value is unavailable.

    A rolling mean is reported only when its entire window has valid samples.
    Candidate endpoints include both sample transitions and transitions shifted
    by one window, which finds the maximum for a piecewise-constant signal.
    """
    if end <= start or window <= 0:
        raise ValueError("Require end > start and a positive rolling window")
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError("Sample times must strictly increase")
    times = [t for t, _ in points]
    at = bisect_right(times, start) - 1
    value = points[at][1] if at >= 0 else None
    clipped = [(start, value)]
    clipped.extend((t, v) for t, v in points if start < t < end)
    clipped.append((end, None))
    knots = [t for t, _ in clipped]
    areas = [0.0]
    coverage = [0.0]
    valid = []
    for (ta, va), (tb, _) in zip(clipped, clipped[1:]):
        dt = tb - ta
        areas.append(areas[-1] + (va * dt if va is not None else 0))
        coverage.append(coverage[-1] + (dt if va is not None else 0))
        if va is not None:
            valid.append((ta, va))

    def integral(t, prefix, covered=False):
        i = min(bisect_right(knots, t) - 1, len(knots) - 2)
        v = clipped[i][1]
        slope = (1 if covered else v) if v is not None else 0
        return prefix[i] + slope * (t - knots[i])

    rolling = None
    if end - start >= window:
        candidates = {start + window, end}
        candidates.update(t for t in knots if start + window <= t <= end)
        candidates.update(t + window for t in knots if start + window <= t + window <= end)
        for t in candidates:
            covered = integral(t, coverage, True) - integral(t - window, coverage, True)
            if abs(covered - window) <= 1e-7:
                mean = (integral(t, areas) - integral(t - window, areas)) / window
                rolling = mean if rolling is None else max(rolling, mean)
    peak = max(valid, key=lambda item: item[1]) if valid else (None, None)
    return {
        "sampled_peak": peak[1],
        "sampled_peak_at_monotonic": peak[0],
        "time_weighted_mean": areas[-1] / coverage[-1] if coverage[-1] else None,
        "max_rolling_mean": rolling,
        "rolling_window_seconds": window,
        "coverage_seconds": coverage[-1],
        "duration_seconds": end - start,
    }


class MemorySampler:
    """Sample an optional changing inference PID and the local AMD GPU.

    Call start(), phase(name) at boundaries, then stop(outdir). pid_supplier
    returns an integer PID or None. Multiple phase occurrences are kept, with
    suffixes in the phases mapping rather than overwriting earlier intervals.
    """

    def __init__(self, pid_supplier, interval=.02, window=1.0):
        if interval <= 0 or window <= 0:
            raise ValueError("Interval and window must be positive")
        self.pid_supplier = pid_supplier
        self.interval = interval
        self.window = window
        self.rows = []
        self.markers = []
        self.errors = {}
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.thread = None
        self.started = None
        self.finished = None
        self.device = Path("/sys/class/drm/card1/device")
        self.temperature = self._temperature_path()

    def _temperature_path(self):
        for label in sorted(self.device.glob("hwmon/hwmon*/temp*_label")):
            try:
                if label.read_text().strip().lower() == "edge":
                    return label.with_name(label.name.replace("_label", "_input"))
            except OSError:
                pass
        return None

    def _error(self, scope, exc):
        key = scope + ":" + type(exc).__name__
        self.errors[key] = self.errors.get(key, 0) + 1

    def _sample(self):
        with self.lock:
            row = {"monotonic_seconds": time.monotonic()}
            row["seconds"] = row["monotonic_seconds"] - self.started
            for kind in ("vram", "gtt"):
                try:
                    row["global_" + kind + "_bytes"] = int(
                        (self.device / ("mem_info_" + kind + "_used")).read_text())
                except (OSError, ValueError) as exc:
                    self._error(kind, exc)
            try:
                mem = {k: int(v.split()[0]) * 1024 for k, v in (
                    line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
                row.update(host_used_bytes=mem["MemTotal"] - mem["MemAvailable"],
                           host_available_bytes=mem["MemAvailable"],
                           host_swap_used_bytes=mem["SwapTotal"] - mem["SwapFree"])
            except (OSError, ValueError, KeyError) as exc:
                self._error("host", exc)
            try:
                pid = self.pid_supplier()
                if pid is not None:
                    pid = int(pid)
                    if pid <= 0:
                        raise ValueError("PID must be positive")
                    row["pid"] = pid
                    status = dict(line.split(":", 1) for line in Path(
                        f"/proc/{pid}/status").read_text().splitlines() if ":" in line)
                    fields = {"rss": "VmRSS", "anon": "RssAnon", "file": "RssFile",
                              "swap": "VmSwap", "hwm": "VmHWM"}
                    for label, field in fields.items():
                        if field in status:
                            row["process_" + label + "_bytes"] = int(status[field].split()[0]) * 1024
            except (OSError, ValueError, TypeError) as exc:
                self._error("process", exc)
            if self.temperature:
                try:
                    row["edge_temperature_celsius"] = int(self.temperature.read_text()) / 1000
                except (OSError, ValueError) as exc:
                    self._error("temperature", exc)
            self.rows.append(row)

    def _loop(self):
        while not self.event.wait(self.interval):
            self._sample()

    def start(self):
        if self.started is not None:
            raise RuntimeError("Sampler can only be started once")
        self.started = time.monotonic()
        self.markers.append({"phase": "setup", "monotonic_seconds": self.started})
        self._sample()
        self.thread = threading.Thread(target=self._loop, name="benchmark-memory", daemon=True)
        self.thread.start()
        return self

    def phase(self, name):
        if self.started is None or self.finished is not None:
            raise RuntimeError("Sampler is not running")
        if not isinstance(name, str) or not name:
            raise ValueError("Phase needs a nonempty name")
        self._sample()
        with self.lock:
            self.markers.append({"phase": name, "monotonic_seconds": self.rows[-1]["monotonic_seconds"]})

    def stop(self, outdir):
        if self.thread is None or self.finished is not None:
            raise RuntimeError("Sampler is not running")
        self.event.set()
        self.thread.join()
        self._sample()
        self.finished = time.monotonic()
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        metrics = sorted(set().union(*(row.keys() for row in self.rows)) - {
            "monotonic_seconds", "seconds", "pid"})

        def summarize(begin, end):
            return {key: summarize_series(
                [(row["monotonic_seconds"], row.get(key)) for row in self.rows],
                begin, end, self.window) for key in metrics}

        phases = {}
        boundaries = self.markers + [{"monotonic_seconds": self.finished}]
        for marker, following in zip(boundaries, boundaries[1:]):
            begin, end = marker["monotonic_seconds"], following["monotonic_seconds"]
            if end <= begin:
                continue
            name = marker["phase"]
            count = 2
            while name in phases:
                name = marker["phase"] + "#" + str(count)
                count += 1
            phases[name] = summarize(begin, end)
        columns = ["seconds", "monotonic_seconds", "phase", "pid"] + metrics
        marker_times = [m["monotonic_seconds"] for m in self.markers]
        with gzip.open(outdir / "memory.csv.gz", "wt", newline="") as f:
            writer = csv.DictWriter(f, columns)
            writer.writeheader()
            for sample in self.rows:
                row = dict(sample)
                i = max(0, bisect_right(marker_times, row["monotonic_seconds"]) - 1)
                row["phase"] = self.markers[i]["phase"]
                writer.writerow(row)
        summary = {
            "interval_seconds": self.interval,
            "rolling_window_seconds": self.window,
            "samples": len(self.rows),
            "started_monotonic": self.started,
            "finished_monotonic": self.finished,
            "wall_seconds": self.finished - self.started,
            "sample_gap_seconds_max": max((b["monotonic_seconds"] - a["monotonic_seconds"]
                for a, b in zip(self.rows, self.rows[1:])), default=0),
            "pids_observed": sorted({r["pid"] for r in self.rows if "pid" in r}),
            "session": summarize(self.started, self.finished),
            "phases": phases,
            "phase_markers": self.markers,
            "sampling_errors": self.errors,
            "note": "Peaks are sampled, not guaranteed device high-water marks. VmHWM is a process-lifetime RSS high-water mark. Global VRAM/GTT include other clients. Host used is MemTotal-MemAvailable. UMA counters can overlap; do not add VRAM, GTT or process RSS together. Means use held samples and report available coverage; unavailable intervals are not zero. Rolling means require a complete available window.",
        }
        (outdir / "memory-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
