"""Shared local client checks: never accept an accidentally reduced window."""
import json
import urllib.request


def max_window(url, model):
    origin = url.rstrip("/")
    if origin.endswith("/v1"):
        origin = origin[:-3]
    request = urllib.request.Request(origin + "/capabilities", headers={"Authorization": "Bearer local-test-key"})
    with urllib.request.urlopen(request, timeout=30) as response:
        caps = json.load(response)
    assert caps["model"] == model
    context = caps["context"]
    assert context["configured_tokens"] == context["model_max_tokens"], context
    assert context["configured_tokens"] >= 16384 + 1024, context
    assert caps["features"]["streaming"] and caps["features"]["tools"]
    return context
