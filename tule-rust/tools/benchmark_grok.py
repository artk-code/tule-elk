#!/usr/bin/env python3
"""One immutable Rust FizzBuzz Grok case after a completed identical warmup.

Default operation only prepares files. --execute runs an already configured
server after its correctness gate passes; this tool never starts, reconfigures,
unloads or stops inference servers. Reuse the same work/home paths for every
provider in a cohort; successful runs archive them to leave those paths fresh.
Generation and Grok turns are unlimited by default. Explicit dev limits label a
run as development, never as a comparable baseline. The instrumentation proxy
preserves all payload bytes, tools, replies, sampling and output policy.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time
import urllib.request

from benchmark_memory import MemorySampler
from benchmark_proxy import start_proxy
from harness_preflight import inspect_history
from validate_rust_challenge import reference_output, validate

ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path("/home/artk/inference-research/harness")
CAP_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def archive_directory(source, destination):
    # Work/home are often under /tmp so the Grok socket path stays short.
    # The result tree may live on a different filesystem.
    if source.exists() and not destination.exists():
        shutil.move(source, destination)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    value = json.loads(Path(path).read_text())
    for key in ("label", "url", "model", "context", "target_pid", "work", "grok_home", "out", "model_artifact", "sampler", "correctness_gate"):
        if key not in value:
            raise ValueError("missing case configuration: " + key)
    if not isinstance(value["context"], int) or isinstance(value["context"], bool) or value["context"] <= 0:
        raise ValueError("context must be positive")
    artifact = value["model_artifact"]
    if artifact.get("max_context") != value["context"]:
        raise ValueError("benchmark context must equal this model artifact's full supported context")
    if len(artifact.get("sha256", "")) != 64 or not artifact.get("path"):
        raise ValueError("fixed model artifact path and SHA-256 are required")
    if any(key in value["sampler"] for key in CAP_KEYS):
        raise ValueError("sampler output caps belong only in explicit dev_max_output_tokens")
    if not isinstance(value["sampler"].get("seed"), int):
        raise ValueError("sampler seed must be recorded explicitly in server settings")
    for key in ("temperature", "top_p"):
        if not isinstance(value["sampler"].get(key), (int, float)):
            raise ValueError("sampler must explicitly set " + key)
    probe = value.get("server_probe", {})
    proven = {check.get("proves") for check in probe.get("checks", [])}
    needed = {"context"} | {"sampler." + key for key in value["sampler"] if key not in ("temperature", "top_p")}
    if not needed.issubset(proven):
        raise ValueError("server_probe must verify context and every sampler option omitted by Grok: " + ", ".join(sorted(needed - proven)))
    for check in probe.get("checks", []):
        proof = check.get("proves", "")
        expected = value["context"] if proof == "context" else value["sampler"].get(proof[8:]) if proof.startswith("sampler.") else None
        if proof in needed and ("equals" not in check or check["equals"] != expected):
            raise ValueError("server_probe expected value differs from profile: " + proof)
    for key in ("dev_max_output_tokens", "dev_max_turns", "dev_timeout_seconds", "task_timeout_seconds", "peak_vram_limit_gib"):
        if key in value and (isinstance(value[key], bool) or not isinstance(value[key], (int, float))
                             or not math.isfinite(value[key]) or value[key] <= 0):
            raise ValueError(key + " must be positive when explicitly enabled")
    value["url"] = value["url"].rstrip("/")
    if value["url"].endswith("/v1"):
        value["url"] = value["url"][:-3]
    if not value["url"].startswith(("http://127.0.0.1:", "http://localhost:", "http://[::1]:")):
        raise ValueError("local benchmark target must be a loopback HTTP URL")
    if value["url"].split("://", 1)[1].count("/"):
        raise ValueError("target URL must be an origin without a path")
    for key in ("work", "grok_home", "out"):
        value[key] = str(Path(value[key]).resolve())
    paths = [Path(value[key]) for key in ("work", "grok_home", "out")]
    if any(a == b or a in b.parents or b in a.parents for i, a in enumerate(paths) for b in paths[i + 1:]):
        raise ValueError("work, grok_home and out must be distinct, non-nested fresh directories")
    return value


def grok_config(config, proxy_url, api_key="local-no-secret"):
    # json.dumps quotes strings compatibly with TOML basic strings.
    quote = json.dumps
    alias = "benchmark-model"
    lines = ["[models]", f"default = {quote(alias)}", f"allowed_models = [{quote(alias)}]",
        f"web_search = {quote(alias)}", f"session_summary = {quote(alias)}",
        f"[model.{quote(alias)}]", f"model = {quote(config['model'])}", f"base_url = {quote(proxy_url + '/v1')}",
        f"name = {quote(config['label'])}", f"api_key = {quote(api_key)}", 'api_backend = "chat_completions"',
        f"context_window = {config['context']}", "max_retries = 0", f"temperature = {config['sampler']['temperature']}",
        f"top_p = {config['sampler']['top_p']}", "supports_backend_search = false"]
    if config.get("dev_max_output_tokens"):
        lines.append(f"max_completion_tokens = {config['dev_max_output_tokens']}")
    lines.extend(["[endpoints]", f"models_base_url = {quote(proxy_url + '/v1')}",
        f"models_list_url = {quote(proxy_url + '/v1/models')}", f"xai_api_base_url = {quote(proxy_url + '/v1')}",
        'cli_chat_proxy_base_url = "http://127.0.0.1:1/v1"', 'feedback_base_url = "http://127.0.0.1:1"',
        'trace_upload_url = "http://127.0.0.1:1"', 'managed_config_url = "http://127.0.0.1:1/deployment/config"',
        "[cli]", "auto_update = false", "[memory]", "enabled = true", "[memory_v2]", "enabled = true",
        "[features]", "telemetry = false", "remote_fetch = false", "turn_summary = true",
        "[compat.cursor]", "skills = false", "rules = false", "agents = false", "mcps = false", "hooks = false", "sessions = false",
        "[compat.claude]", "skills = false", "rules = false", "agents = false", "mcps = false", "hooks = false", "sessions = false",
        "[compat.codex]", "sessions = false", "[marketplace]", "default_skills_installs_purged = true",
        "[ui]", 'permission_mode = "always-approve"'])
    return "\n".join(lines) + "\n"


def grok_environment(config, home, proxy_url):
    environment = {key: value for key, value in os.environ.items()
        if not key.startswith(("GROK_", "XAI_", "OTEL_", "OPENAI_", "ANTHROPIC_"))
        and key.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
        and key not in ("LD_PRELOAD", config.get("api_key_env"))}
    environment.update({"GROK_HOME": str(home), "XAI_API_KEY": "local-no-secret",
        "GROK_MODELS_BASE_URL": proxy_url + "/v1", "GROK_MODELS_LIST_URL": proxy_url + "/v1/models",
        "GROK_TELEMETRY_ENABLED": "false", "GROK_TELEMETRY_MIXPANEL_ENABLED": "false",
        "GROK_TELEMETRY_TRACE_UPLOAD": "false", "GROK_TELEMETRY_EVENTS_URL": "http://127.0.0.1:1/events",
        "GROK_FEEDBACK_ENABLED": "false", "GROK_TRACE_UPLOAD": "false", "GROK_INSTRUMENTATION": "disabled",
        "OTEL_SDK_DISABLED": "true", "OTEL_TRACES_EXPORTER": "none", "DISABLE_TELEMETRY": "1",
        "DISABLE_FEEDBACK_COMMAND": "1", "GROK_DISABLE_AUTOUPDATER": "1", "GROK_MEMORY": "1",
        "GROK_PROMPT_SUGGESTIONS": "false", "GROK_TURN_SUMMARY": "1", "GROK_DEFAULT_PERMISSION_MODE": "always-approve",
        "NO_PROXY": "127.0.0.1,localhost,::1", "no_proxy": "127.0.0.1,localhost,::1"})
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        environment[key] = "http://127.0.0.1:1"
    if config.get("toolchain_path"):
        environment["PATH"] = str(Path(config["toolchain_path"]).resolve()) + os.pathsep + environment.get("PATH", "")
    return environment


def completed_turn(home):
    """Wait for every recorded root/subagent turn; never stop mid-tool loop."""
    histories = sorted(Path(home).glob("sessions/*/*/chat_history.jsonl"))
    if not histories:
        return None
    ends = []
    for history in histories:
        try:
            history_bytes = history.read_bytes()
            events = [json.loads(line) for line in history_bytes.splitlines() if line.strip()]
            dialogue = [event for event in events if event.get("type") in ("assistant", "user", "tool_result")]
            if not dialogue or dialogue[-1].get("type") != "assistant" or dialogue[-1].get("tool_calls"):
                return None
            turns = json.loads(history.with_name("usage.json").read_text()).get("turns", [])
            if not turns or not turns[-1].get("endedAt"):
                return None
            ends.append(datetime.datetime.fromisoformat(turns[-1]["endedAt"]).timestamp())
        except (OSError, ValueError, TypeError):
            return None
    return max(ends)


def completion_snapshot(home):
    digest = hashlib.sha256()
    for path in sorted(Path(home).glob("sessions/*/*/*")):
        if path.name in ("usage.json", "chat_history.jsonl"):
            digest.update(str(path).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def pid_identity(pid):
    path = Path("/proc") / str(int(pid))
    # starttime is after the command's final ')' and is stable across execve.
    fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": int(pid), "starttime_ticks": int(fields[19]), "executable": str((path / "exe").resolve())}


def api(origin, path, api_key, body=None, timeout=3600):
    request = urllib.request.Request(origin + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_probe(origin, api_key, specification):
    response = api(origin, specification["path"], api_key, specification.get("body"))
    for check in specification.get("checks", []):
        value = response
        for part in check["pointer"].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            value = value[int(part)] if isinstance(value, list) else value[part]
        if "extract_regex" in check:
            match = re.search(check["extract_regex"], value)
            if match is None:
                raise ValueError("server setting extraction failed at " + check["pointer"])
            value = match.group(1)
            if check.get("parse") == "int": value = int(value)
            elif check.get("parse") == "float": value = float(value)
        matches = value == check["equals"] if "equals" in check else isinstance(value, str) and check.get("contains") in value
        if not matches:
            raise ValueError("server setting mismatch at " + check["pointer"])
    return response


def audit_requests(directory, model, expected_tools, sampler, development=False):
    """Inspect exact captures; report every request and all auxiliary workload."""
    records = [json.loads(line) for line in (Path(directory) / "requests.jsonl").read_text().splitlines()]
    errors, main, auxiliary = [], [], []
    total_usage = {"input_tokens": 0, "output_tokens": 0}
    histories = {}
    for record in sorted(records, key=lambda row: row["id"]):
        usage = record.get("usage", {})
        total_usage["input_tokens"] += usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        total_usage["output_tokens"] += usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        path = Path(directory) / f"{record['id']:04d}-request.json"
        if not path.exists():
            auxiliary.append(record); continue
        request = json.loads(path.read_bytes())
        if record.get("path") == "/v1/chat/completions" and request.get("tools") and request.get("model") != model:
            errors.append(f"request {record['id']}: tools-enabled request routed to a different model")
        tools = request.get("tools") or []
        title_request = len(tools) == 1 and tools[0].get("function", tools[0]).get("name") == "session_title"
        if title_request or record.get("path") != "/v1/chat/completions" or request.get("model") != model or not tools:
            auxiliary.append(record); continue
        main.append(record)
        if request.get("tools") != expected_tools:
            errors.append(f"request {record['id']}: all24 original tool declarations must stay unchanged")
        if not development and any(request.get(key) is not None and request.get(key) != -1 for key in CAP_KEYS if key in request):
            errors.append(f"request {record['id']}: finite output cap")
        for key in ("temperature", "top_p"):
            if request.get(key) != sampler[key]:
                errors.append(f"request {record['id']}: {key} differs from selected common sampler profile")
        if "seed" in request and request["seed"] != sampler["seed"]:
            errors.append(f"request {record['id']}: seed differs from common server profile")
        names = {tool["function"]["name"] for tool in expected_tools}
        history_errors, replies = inspect_history(request.get("messages"), names, None)
        errors.extend(f"request {record['id']}: {error}" for error in history_errors)
        messages = request.get("messages", [])
        # Root and subagents have distinct initial user messages. Preserve each
        # conversation independently instead of mixing concurrent agent histories.
        first_user = next((message for message in messages if message.get("role") == "user"), None)
        conversation = json.dumps(first_user, sort_keys=True)
        previous = histories.get(conversation)
        if previous is not None and messages[:len(previous)] != previous:
            errors.append(f"request {record['id']}: earlier messages/tool replies were changed or discarded")
        histories[conversation] = messages
        record["completed_tool_replies_in_history"] = replies
        if record.get("status") != 200 or not record.get("complete") or not record.get("stream_completed"):
            errors.append(f"request {record['id']}: incomplete or failed primary stream")
        if record.get("finish_reason") not in ("stop", "tool_calls"):
            errors.append(f"request {record['id']}: unexpected finish reason {record.get('finish_reason')}")
    if not main:
        errors.append("no tools-enabled Grok model requests were captured")
    elif not any(record.get("completed_tool_replies_in_history", 0) for record in main):
        errors.append("no completed tool call/reply history was retained")
    return {"passed": not errors, "errors": errors, "all_requests": records,
        "primary_requests": len(main), "auxiliary_requests": len(auxiliary),
        "total_usage_including_auxiliary": total_usage,
        "primary_wall_seconds_sum": sum(row.get("wall_seconds", 0) for row in main),
        "auxiliary_wall_seconds_sum": sum(row.get("wall_seconds", 0) for row in auxiliary),
        "note": "Auxiliary title/summary requests remain in captures and session wall time. Seed must be configured in every provider's server defaults; Grok does not expose a seed option. No requests were rewritten."}


def prepare(config):
    out, work, home = (Path(config[key]) for key in ("out", "work", "grok_home"))
    out.mkdir(parents=True, exist_ok=False)
    if work.exists() or home.exists():
        raise FileExistsError("shared cohort work and Grok home must be fresh before each case")
    artifact = config["model_artifact"]
    observed = file_sha256(artifact["path"])
    if observed != artifact["sha256"]:
        raise ValueError("model artifact SHA-256 differs from fixed cohort model")
    gate = json.loads(Path(config["correctness_gate"]).read_text())
    if gate.get("model_sha256") != observed or gate.get("context") != config["context"]:
        raise ValueError("correctness gate must identify this exact model artifact and full context")
    if gate.get("passed") is True:
        required = {"numerical-parity", "tool-roundtrip", "context-and-output-policy"}
        checks = {check.get("name"): check for check in gate.get("checks", [])}
        if not required.issubset(checks):
            raise ValueError("correctness gate needs numerical, tool/reply and context/output evidence")
        for name in sorted(required):
            check = checks[name]
            if check.get("passed") is not True or not check.get("evidence") or file_sha256(check["evidence"]) != check.get("sha256"):
                raise ValueError("correctness evidence missing, failed or changed: " + name)
    prompt_template = ROOT / "tests/fixtures/fizzbuzz-rust-prompt.txt"
    prompt = prompt_template.read_text().replace("{work}", str(work))
    (out / "prompt.txt").write_text(prompt)
    manifest = {key: value for key, value in config.items() if key not in ("api_key",)}
    manifest.update(model_sha256_observed=observed, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        fixture_sha256=file_sha256(prompt_template), correctness_gate_sha256=file_sha256(config["correctness_gate"]),
        correctness_gate_passed=gate.get("passed") is True,
        output_policy="capped-development" if config.get("dev_max_output_tokens") else "unlimited",
        turn_policy="capped-development" if config.get("dev_max_turns") else "unlimited",
        development=any(config.get(key) for key in ("dev_max_output_tokens", "dev_max_turns", "dev_timeout_seconds")),
        sampling_transport="Grok emits temperature/top_p; seed and other sampler options must match recorded provider server defaults; proxy is byte-preserving",
        prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(out / "manifest.json", manifest)
    return out, work, home, manifest


def run(config, *, execute=False):
    out, work, home, manifest = prepare(config)
    if not execute:
        return {"prepared": True, "executed": False, "out": str(out), "development": manifest["development"]}
    if not manifest["correctness_gate_passed"]:
        raise ValueError("correctness gate has not passed; comparative benchmarks remain on hold")
    key = os.environ[config["api_key_env"]] if config.get("api_key_env") else "local-no-secret"
    if config.get("api_key_env") and not key:
        raise ValueError("api_key_env must contain a credential")
    identity = pid_identity(config["target_pid"])
    sampler = MemorySampler(lambda: identity["pid"] if pid_identity(identity["pid"]) == identity else None,
        interval=config.get("memory_interval_seconds", .02), window=config.get("moving_average_seconds", 1.0)).start()
    server = process = None
    result = {"label": config["label"], "executed": True, "development": manifest["development"], "passed": False, "target_process": identity}
    try:
        if config.get("server_probe"):
            write_json(out / "server-before.json", check_probe(config["url"], key, config["server_probe"]))
        sampler.phase("warmup")
        warmup = {"model": config["model"], "messages": [{"role": "user", "content":
            "Print the FizzBuzz sequence from 1 through 100, one entry per line. Return only the sequence, with no explanation or code fences."}],
            "stream": False, "temperature": 0, "top_p": 1, "seed": 1234}
        began = time.monotonic()
        response = api(config["url"], "/v1/chat/completions", key, warmup,
                       timeout=config.get("request_timeout_seconds", 3600))
        choice = response.get("choices", [{}])[0]
        warmup_ok = choice.get("finish_reason") == "stop" and not choice.get("message", {}).get("tool_calls") and choice.get("message", {}).get("content", "").strip() == reference_output().decode().strip()
        write_json(out / "warmup.json", {"request": warmup, "response": response,
            "wall_seconds": time.monotonic() - began, "completed_before_measurement": warmup_ok})
        if not warmup_ok:
            raise ValueError("warmup must finish successfully with all100 correct FizzBuzz lines")
        if config.get("server_probe"):
            write_json(out / "server-warmed.json", check_probe(config["url"], key, config["server_probe"]))
        write_json(out / "process-warmed.json", pid_identity(config["target_pid"]))
        if pid_identity(config["target_pid"]) != identity:
            raise ValueError("inference process changed during warmup")
        work.mkdir(parents=True, exist_ok=False); home.mkdir(parents=True, exist_ok=False)
        server, active, lock = start_proxy(config["url"], out / "proxy", port=0,
            timeout=config.get("request_timeout_seconds", 3600))
        proxy_url = "http://127.0.0.1:" + str(server.server_port)
        conf_path = home / "config.toml"
        conf_path.write_text(grok_config(config, proxy_url, key)); conf_path.chmod(0o600)
        binary = str(Path(config.get("grok_binary", HARNESS / "runtime/grok")).resolve())
        command = [binary, "--no-auto-update", "--leader-socket", str(home / "leader.sock"),
            "-m", "benchmark-model", "--cwd", str(work), "--prompt-file", str(out / "prompt.txt"),
            "--verbatim", "--always-approve", "--disable-web-search", "--output-format", "plain"]
        if config.get("dev_max_turns"):
            command.extend(["--max-turns", str(config["dev_max_turns"])])
        write_json(out / "grok-command.json", {"command": command, "binary_sha256": file_sha256(binary)})
        environment = grok_environment(config, home, proxy_url)
        # Keep the packaged Rust compiler available to the agent itself as well
        # as the independent validator, without changing its generated source.
        if not config.get("toolchain_path") and not shutil.which("rustc", path=environment.get("PATH")):
            bundled = ROOT.parent / "moeserve/deps/rust/usr"
            compiler = bundled / "bin/rustc-1.93"
            if not compiler.is_file():
                raise ValueError("rustc is unavailable; supply toolchain_path")
            toolchain = out / "toolchain"; toolchain.mkdir()
            wrapper = toolchain / "rustc"
            wrapper.write_text("#!/usr/bin/env python3\nimport os,sys\n"
                + f"compiler={str(compiler)!r}\nenv=os.environ.copy()\n"
                + f"env['LD_LIBRARY_PATH']={str(bundled / 'lib/x86_64-linux-gnu')!r}+':'+env.get('LD_LIBRARY_PATH','')\n"
                + f"os.execve(compiler,[compiler,'--sysroot',{str(bundled / 'lib/rust-1.93')!r},*sys.argv[1:]],env)\n")
            wrapper.chmod(0o755)
            environment["PATH"] = str(toolchain) + os.pathsep + environment.get("PATH", "")
        sampler.phase("task")
        started, started_wall = time.monotonic(), time.time()
        with (out / "grok.stdout").open("xb") as stdout, (out / "grok.stderr").open("xb") as stderr:
            process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True)
            candidate, quiet_since = None, None
            while process.poll() is None:
                ended = completed_turn(home)
                with lock:
                    idle = not active
                if ended is not None and idle and started_wall <= ended <= time.time() + 1:
                    snapshot = completion_snapshot(home)
                    if candidate != (ended, snapshot):
                        candidate, quiet_since = (ended, snapshot), time.monotonic()
                else:
                    candidate, quiet_since = None, None
                if quiet_since is not None and time.monotonic() - quiet_since >= 1.0:
                    result.update(agent_turn_completed=True, agent_turn_seconds=ended - started_wall,
                        completion_detection="all root/subagent usage turns ended, histories finish with non-tool assistant, no active proxy requests and unchanged completion snapshot for1s; terminate only housekeeping")
                    process.terminate(); break
                if config.get("dev_timeout_seconds") and time.monotonic() - started >= config["dev_timeout_seconds"]:
                    result["development_timeout"] = True
                    process.terminate(); break
                if config.get("task_timeout_seconds") and time.monotonic() - started >= config["task_timeout_seconds"]:
                    result["task_timeout"] = True
                    process.terminate(); break
                time.sleep(.05)
            try:
                result["grok_returncode"] = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); result["grok_returncode"] = process.wait()
            result["grok_process_wall_seconds"] = time.monotonic() - started
            if not result.get("agent_turn_completed"):
                ended = completed_turn(home)
                if ended is not None and started_wall <= ended <= time.time() + 1:
                    result.update(agent_turn_completed=True, agent_turn_seconds=ended - started_wall)
            for stream in (stdout, stderr):
                stream.flush(); os.fsync(stream.fileno())
        sampler.phase("post_task")
        # Allow already completed response handlers to flush metadata. Outstanding
        # requests are an explicit failure instead of silently omitted workload.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with lock:
                if not active: break
            time.sleep(.01)
        with lock:
            result["outstanding_requests_after_task"] = len(active)
        server.shutdown(); server.server_close(); server = None
        result["memory"] = sampler.stop(out / "memory")
        expected_tools = json.loads((ROOT / "tests/fixtures/grok-24-tool-definitions.json").read_text())
        audit = audit_requests(out / "proxy", config["model"], expected_tools, config["sampler"], manifest["development"])
        write_json(out / "request-audit.json", audit)
        conf_path.write_text(grok_config(config, proxy_url, "REDACTED_LOCAL_CREDENTIAL"))
        archive_directory(work, out / "files")
        archive_directory(home, out / "grok-home")
        validation = validate(out, compiler=config.get("rustc"), sysroot=config.get("rust_sysroot"), library_path=config.get("rust_library_path"))
        result.update(request_audit_passed=audit["passed"], validation_passed=validation["passed"],
            structural_obfuscation=validation["structural_obfuscation"],
            passed=bool(result.get("agent_turn_completed") and not result.get("outstanding_requests_after_task") and audit["passed"] and validation["passed"]))
    except Exception as error:
        result["error"] = str(error)
    finally:
        if process is not None:
            try: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        if server is not None:
            server.shutdown(); server.server_close()
        if sampler.finished is None:
            result["memory"] = sampler.stop(out / "memory")
        if home.exists() and (home / "config.toml").exists():
            (home / "config.toml").write_text(grok_config(config, "http://127.0.0.1:0", "REDACTED_LOCAL_CREDENTIAL"))
        # Preserve failed cases too, and release the shared cohort paths for the
        # next provider without deleting any generated evidence.
        for source, destination in ((work, out / "files"), (home, out / "grok-home")):
            try:
                archive_directory(source, destination)
            except OSError as error:
                result.setdefault("archive_errors", []).append(str(error))
                result["passed"] = False
        score_budget(result, config)
        write_json(out / "case-result.json", result)
    return result


def score_budget(result, config):
    """Score a verified task using warmed peak VRAM and elapsed agent time."""
    memory = result.get("memory", {})
    peak = memory.get("session", {}).get("global_vram_bytes", {}).get("sampled_peak")
    peak_gib = peak / (1 << 30) if peak is not None else None
    wall = result.get("agent_turn_seconds")
    cap = config.get("peak_vram_limit_gib")
    deadline = config.get("task_timeout_seconds")
    fits = cap is None or (peak_gib is not None and peak_gib <= cap)
    timely = not result.get("task_timeout") and (deadline is None or (wall is not None and wall <= deadline))
    passed = result["passed"] and fits and timely
    result.update(peak_vram_gib=peak_gib, peak_vram_limit_gib=cap, task_timeout_seconds=deadline,
                  fits_vram_limit=fits, within_task_deadline=timely, passed_budget=passed,
                  peak_gib_seconds=peak_gib * wall if passed and peak_gib is not None and wall is not None else None)
    result["comparable_baseline"] = passed and not result["development"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="run only after numerical/API correctness gates pass")
    args = parser.parse_args()
    result = run(load_config(args.config), execute=args.execute)
    print(json.dumps({key: value for key, value in result.items() if key != "memory"}, indent=2))
    return 0 if result.get("prepared") or result.get("passed_budget") else 1


if __name__ == "__main__":
    raise SystemExit(main())
