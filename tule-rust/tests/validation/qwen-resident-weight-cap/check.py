"""Exercise the actual Qwen3 MoE Vulkan server with default, fitting and small caps."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request


def api(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def run_case(args, name, cap=None, extra=()):
    case = args.output / name
    case.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    command = [str(args.binary.resolve()), "serve", "--model", str(args.model.resolve()),
               "--name", "qwen", "--backend", "vulkan", "--ctx", "32768", "--threads", "8",
               "--prefill-batch", "128", "--listen", address]
    if name == "max-vram":
        command.extend(["--memory-profile", "1"])
    command.extend(extra)
    if cap is not None:
        command.extend(["--gpu-weight-budget-mib", str(cap)])
    (case / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    url = "http://" + address
    with (case / "server.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    before = api(url, "/capabilities")["backend"]
                    break
                except urllib.error.URLError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"Server failed to start, see {case / 'server.log'}")
            reply = api(url, "/v1/completions", {"model": "qwen", "prompt": "Count upward.\n1\n2\n3\n",
                                                "max_tokens": 4, "temperature": 0, "seed": 1})
            after = api(url, "/capabilities")["backend"]
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    result = {"before": before, "after": after, "completion": reply}
    (case / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    assert reply["usage"]["completion_tokens"] == 4, reply
    first, last = before["resident"], after["resident"]
    assert first["weight_budget_bytes"] == last["weight_budget_bytes"]
    if cap is not None:
        if "--memory-profile" in extra:
            assert 0 < first["weight_budget_bytes"] <= cap << 20
        else:
            assert first["weight_budget_bytes"] == cap << 20
    if name in {"small", "stream", "max-system", "mixed-fallback"}:
        assert not before.get("full_gpu") and not after.get("full_gpu")
        assert first["uploads"] == first["weight_bytes"] == 0
        assert last["uploads"] > 0 and 0 < last["weight_bytes"] <= last["weight_budget_bytes"]
        assert last["full_graph_submissions"] == 0
    else:
        assert before.get("full_gpu") and after.get("full_gpu")
        if args.dense:
            assert "dense" in after["matrix_execution"]
        else:
            assert "Qwen MoE" in after["matrix_execution"]
        assert last["full_graph_submissions"] > first["full_graph_submissions"]
        if not args.dense:
            assert last["routed_gpu_steps"] > first["routed_gpu_steps"]
        assert first["uploads"] > 0 and last["uploads"] == first["uploads"]
        assert 0 < first["weight_bytes"] == last["weight_bytes"]
        assert first["evictions"] == last["evictions"] == 0
        assert first["host_weight_bytes"] == last["host_weight_bytes"]
        if name in {"balanced", "mixed"}:
            assert before["weight_placement"] == after["weight_placement"] == "mixed"
            assert 0 < first["host_weight_bytes"] <= first["host_weight_budget_bytes"]
            assert last["weight_bytes"] <= last["weight_budget_bytes"]
        else:
            assert before["weight_placement"] == "vram" and last["host_weight_bytes"] == 0
        assert first["device_kv_bytes"] == 0 < last["device_kv_bytes"]
        if cap is not None:
            assert last["weight_bytes"] <= cap << 20
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--small-mib", type=int, default=1024)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = run_case(args, "max-vram")
    size = baseline["before"]["resident"]["weight_bytes"]
    fitting_mib = (size + (1 << 20) - 1) >> 20
    if not 0 < args.small_mib < fitting_mib:
        raise ValueError("small-mib must fit one projection and stay below the full resident graph")
    fitting = run_case(args, "fitting", fitting_mib)
    assert fitting["before"]["resident"]["weight_bytes"] == size
    assert fitting["completion"]["choices"][0]["text"] == baseline["completion"]["choices"][0]["text"]
    for name, flags in [("mixed", ["--resident-placement", "mixed"]),
                        ("balanced", ["--memory-profile", "2"])]:
        result = run_case(args, name, extra=flags)
        stats = result["after"]["resident"]
        assert stats["weight_bytes"] + stats["host_weight_bytes"] == size
        assert result["completion"]["choices"][0]["text"] == baseline["completion"]["choices"][0]["text"]
    run_case(args, "stream", args.small_mib, ["--resident-placement", "stream"])
    run_case(args, "mixed-fallback", args.small_mib,
             ["--memory-profile", "2", "--gpu-host-expert-budget-mib", "1"])
    run_case(args, "max-system", extra=["--memory-profile", "3"])
    for mode in ["vram", "mixed"]:
        command = [str(args.binary.resolve()), "eval", "--model", str(args.model.resolve()),
                   "--backend", "vulkan", "--resident-placement", mode, "--ctx", "16", "--tokens", "1",
                   "--gpu-weight-budget-mib", "1"]
        if mode == "mixed":
            command.extend(["--gpu-host-expert-budget-mib", "1"])
        p = subprocess.run(command, capture_output=True, text=True, timeout=120)
        (args.output / f"strict-{mode}.txt").write_text(p.stderr)
        assert p.returncode and "requested resident Vulkan graph" in p.stderr, p.stderr
    print(f"Passed strict, uncapped, {fitting_mib} MiB resident, mixed and fallback HTTP cases")


if __name__ == "__main__":
    main()
