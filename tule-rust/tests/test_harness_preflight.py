import copy
import importlib.util
import json
import pathlib
import tempfile
import unittest
from unittest import mock
import io


SOURCE = pathlib.Path(__file__).resolve().parents[1] / "tools" / "harness_preflight.py"
SPEC = importlib.util.spec_from_file_location("harness_preflight", SOURCE)
H = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(H)


def fixture():
    profile = {"model": "llama3.2:1b", "context_window": 131072,
        "output_policy": "unlimited", "api_backend": "chat_completions"}
    capabilities = {"model": profile["model"],
        "context": {"configured_tokens": 131072, "model_max_tokens": 131072},
        "features": {"tools": "single function call", "streaming": True, "parallel_tool_calls": False},
        "limits": {"max_tools": 32, "max_tool_calls_per_turn": 1, "tool_schema_depth": 64},
        "tool_schema_subset": ["type", "properties", "required", "additionalProperties (boolean)",
            "items", "enum", "description", "title"]}
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string", "enum": ["Paris"]}},
        "required": ["city"], "additionalProperties": False}}}
    initial = {"model": profile["model"], "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [tool], "messages": [{"role": "user", "content": "Weather in Paris?"}]}
    followup = copy.deepcopy(initial)
    followup["messages"].extend([
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"forecast":"sunny"}'},
    ])
    return profile, capabilities, [initial, followup]


class HarnessPreflightTests(unittest.TestCase):
    def run_fixture(self, transform=None, reserve=8192, allow_lower=False, render_transform=None):
        profile, capabilities, requests = fixture()
        if transform:
            transform(profile, capabilities, requests)
        rendered = [{"prompt_tokens": 1000 + index * 100,
            "context_length": capabilities["context"]["configured_tokens"],
            "max_output_tokens": None, "output_policy": "unlimited",
            "available_output_tokens": capabilities["context"]["configured_tokens"] - (1000 + index * 100),
            "tools_declared": len(request.get("tools", [])), "tools_enabled": True,
            "prompt": json.dumps(request, ensure_ascii=False)} for index, request in enumerate(requests)]
        if render_transform:
            render_transform(rendered)
        before = copy.deepcopy((profile, capabilities, requests))
        try:
            return H.preflight(profile, capabilities, requests, reserve, allow_lower, rendered)
        finally:
            self.assertEqual((profile, capabilities, requests), before, "preflight mutated benchmark inputs")

    def test_full_context_and_unchanged_tool_roundtrip_produce_manifest(self):
        result = self.run_fixture()
        self.assertTrue(result["valid"])
        self.assertTrue(result["full_model_context"])
        self.assertIsNone(result["max_completion_tokens"])
        self.assertEqual(result["output_policy"], "unlimited")
        self.assertEqual(result["available_output_tokens"], [130072, 129972])
        self.assertEqual(result["completed_tool_replies_in_history"], 1)
        self.assertEqual(result["tools"], ["get_weather"])
        self.assertEqual(len(result["request_sha256"]), 2)
        self.assertEqual(result["rendered_prompt_tokens"], [1000, 1100])

    def test_smaller_or_overstated_context_fails_without_explicit_diagnostic_exception(self):
        def lower(p, c, _):
            p["context_window"] = c["context"]["configured_tokens"] = 65536
        with self.assertRaisesRegex(H.PreflightError, "full-context"):
            self.run_fixture(lower)
        self.assertFalse(self.run_fixture(lower, allow_lower=True)["full_model_context"])
        def inflated(p, c, _):
            p["context_window"] = c["context"]["configured_tokens"] = 262144
        with self.assertRaisesRegex(H.PreflightError, "model maximum"):
            self.run_fixture(inflated)
        with self.assertRaisesRegex(H.PreflightError, "reserve exceeds context"):
            self.run_fixture(reserve=131072)

    def test_baselines_require_unlimited_output_in_profile_and_every_request(self):
        for cap in [1, 256, 16384, 131072, 0, -2, True]:
            with self.subTest(cap=cap):
                with self.assertRaisesRegex(H.PreflightError, "unlimited"):
                    self.run_fixture(lambda p, c, r: p.update(max_completion_tokens=cap))
                with self.assertRaisesRegex(H.PreflightError, "generation cap"):
                    self.run_fixture(lambda p, c, r: r[0].update(max_completion_tokens=cap))
        for cap in [None, -1]:
            self.assertTrue(self.run_fixture(lambda p, c, r: r[0].update(max_tokens=cap))["valid"])
        self.assertTrue(self.run_fixture()["valid"])

    def test_tool_calls_replies_and_original_history_cannot_be_dropped(self):
        changes = [
            lambda p, c, r: r[0].update(tools=[]),
            lambda p, c, r: r[1].update(tool_choice="none"),
            lambda p, c, r: r[1]["messages"].pop(),
            lambda p, c, r: r[1]["messages"].pop(0),
            lambda p, c, r: r[1]["messages"][-1].update(tool_call_id="wrong"),
            lambda p, c, r: r.pop(),
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(H.PreflightError):
                self.run_fixture(change)

    def test_schema_features_are_checked_without_stripping_them(self):
        def minimum(p, c, requests):
            for request in requests:
                request["tools"][0]["function"]["parameters"]["properties"]["city"]["minLength"] = 1
        with self.assertRaisesRegex(H.PreflightError, "unsupported schema keywords: minLength"):
            self.run_fixture(minimum)
        def supported(p, c, requests):
            minimum(p, c, requests)
            c["tool_schema_subset"].append("minLength")
        self.assertTrue(self.run_fixture(supported)["valid"])
        # A property literally named an assertion is data, not a schema keyword.
        self.assertEqual(H.schema_issues({"type": "object", "properties": {
            "imaginaryKeyword": {"type": "string"}}}, {"type", "properties"}, 64), [])

    def test_unsupported_parallel_and_inconsistent_streaming_fail(self):
        with self.assertRaisesRegex(H.PreflightError, "parallel tool calls"):
            self.run_fixture(lambda p, c, r: r[0].update(parallel_tool_calls=True))
        def parallel_history(p, c, r):
            call = copy.deepcopy(r[1]["messages"][1]["tool_calls"][0])
            call["id"] = "call_2"
            r[1]["messages"][1]["tool_calls"].append(call)
            r[1]["messages"].append({"role": "tool", "tool_call_id": "call_2", "content": "sunny"})
        with self.assertRaisesRegex(H.PreflightError, "calls per turn"):
            self.run_fixture(parallel_history)
        def supported(p, c, r):
            parallel_history(p, c, r)
            c["features"]["parallel_tool_calls"] = True
            c["limits"]["max_tool_calls_per_turn"] = None
            r[0]["parallel_tool_calls"] = True
        self.assertEqual(self.run_fixture(supported)["completed_tool_replies_in_history"], 2)
        with self.assertRaisesRegex(H.PreflightError, "limits"):
            self.run_fixture(lambda p, c, r: c["limits"].pop("max_tool_calls_per_turn"))
        with self.assertRaisesRegex(H.PreflightError, "streaming differs"):
            self.run_fixture(lambda p, c, r: r[1].update(stream=False))
        with self.assertRaisesRegex(H.PreflightError, "usage counters"):
            self.run_fixture(lambda p, c, r: r[0].pop("stream_options"))

    def test_actual_template_tokens_and_retained_tool_replies_are_required(self):
        changes = [
            lambda renders: renders.pop(),
            lambda renders: renders[0].update(prompt_tokens=131072),
            lambda renders: renders[0].update(prompt_tokens=9000),
            lambda renders: renders[0].update(tools_enabled=False),
            lambda renders: renders[1].update(tools_declared=0),
            lambda renders: renders[1].update(prompt="get_weather declaration, but no tool result"),
            lambda renders: renders[0].update(max_output_tokens=256),
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(H.PreflightError):
                self.run_fixture(render_transform=change)

    def test_template_fetch_posts_unchanged_requests_only_to_explicit_endpoint(self):
        _, _, requests = fixture()
        endpoint = "http://127.0.0.1:18088/apply-template"
        calls = []
        def response(request, timeout):
            calls.append(request)
            self.assertEqual(request.full_url, endpoint)
            self.assertEqual(request.method, "POST")
            self.assertEqual(timeout, 60)
            return io.BytesIO(b'{"prompt_tokens":1000}')
        with mock.patch.object(H.urllib.request, "urlopen", side_effect=response):
            self.assertEqual(len(H.fetch_templates(endpoint, requests, "local-secret")), 2)
        self.assertEqual([json.loads(call.data) for call in calls], requests)
        self.assertTrue(all(call.get_header("Authorization") == "Bearer local-secret" for call in calls))

    def test_grok_inventory_preserves_262k_198k_128k_limits_and_excludes_secrets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "config.toml"
            path.write_text('''[model."wide"]
model="qwen"
context_window=262144
max_completion_tokens=16384
api_key="must-not-appear"
[model."glm"]
model="glm"
context_window=202752
max_completion_tokens=16384
[model."llama"]
model="llama"
context_window=131072
max_completion_tokens=16384
''')
            result = H.grok_inventory(path)
            self.assertEqual([result[k]["context_window"] for k in ("wide", "glm", "llama")], [262144, 202752, 131072])
            self.assertNotIn("must-not-appear", json.dumps(result))
            self.assertNotIn("api_key", result["wide"])

    def test_cli_saves_failed_preflight_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            profile, capabilities, requests = fixture()
            for name, value in [("profile", profile), ("capabilities", capabilities), ("initial", requests[0])]:
                (root / (name + ".json")).write_text(json.dumps(value))
            out = root / "report.json"
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                code = H.main(["--profile-file", str(root / "profile.json"), "--capabilities-file", str(root / "capabilities.json"),
                    "--request", str(root / "initial.json"), "--prompt-reserve-tokens", "8192", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(json.loads(out.read_text())["valid"])


if __name__ == "__main__":
    unittest.main()
