"""Switching models behind `formic serve` (formic/host.py ModelHost) with fake engines: which requests switch, which ones wait,
what a client gets for a model that is not installed, and the HTTP routes of the server with that host."""
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic import host, store
from formic.server import HostError


class FakeApi:
    def __init__(self, name): self.name = name; self.closed = False; self.be = argparse.Namespace(kind="fake", structured_text=False)
    def plan(self): return dict(ctx=4096, model=self.name)
    def stats(self): return dict(requests=0)
    def close(self): self.closed = True


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMIC_HOME", str(tmp_path / "home")); monkeypatch.delenv("FORMIC_MODEL", raising=False)
    ready = {"formic-v2-flash", "formic-v1"}                               # formic-v1.5 is not installed
    monkeypatch.setattr(store.Model, "ready", lambda self: self.name in ready)
    loads = []

    def fake_load(model, s, con, log):
        if model.name == "formic-v1" and getattr(s, "fail", False): raise RuntimeError("out of memory")
        time.sleep(0.05); loads.append(model.name)
        return host.Loaded(model, FakeApi(model.name), dict(ctx=4096, device="fake GPU", load_seconds=0.1))
    monkeypatch.setattr(host, "load_model", fake_load)
    con = store.Console(quiet=True); s = argparse.Namespace()
    first = host.Loaded(store.resolve("formic-v2-flash"), FakeApi("formic-v2-flash"), dict(ctx=4096, device="fake GPU", load_seconds=0.1))
    return s, con, first, loads


def test_names_and_switch(env):
    s, con, first, loads = env; h = host.ModelHost(s, con, lambda *x: None, first)
    for name in (None, "", "gpt-4o", "default", "formic-v2-flash", "v2", "FLASH"):
        api, mid = h.acquire(name); assert mid == "formic-v2-flash" and api is first.api; h.release(api)
    assert loads == []
    with pytest.raises(HostError) as e: h.acquire("formic-v1.5")
    assert e.value.status == 404 and "formic pull formic-v1.5" in str(e.value)
    api, mid = h.acquire("v1"); assert mid == "formic-v1" and first.api.closed and loads == ["formic-v1"]; h.release(api)
    assert [c["id"] for c in h.cards()] == ["formic-v1", "formic-v2-flash"] and h.cards()[0]["loaded"] and not h.cards()[1]["loaded"]
    assert h.health()["model"] == "formic-v1"


def test_switch_waits_for_requests_in_progress(env):
    s, con, first, loads = env; h = host.ModelHost(s, con, lambda *x: None, first)
    api, _ = h.acquire("formic-v2-flash"); got = {}

    def other(): got["v1"] = h.acquire("formic-v1")
    t = threading.Thread(target=other); t.start(); time.sleep(0.3)
    assert "v1" not in got and not first.api.closed                        # the request in progress keeps its model
    blocked = {}
    t2 = threading.Thread(target=lambda: blocked.setdefault("v2", h.acquire("formic-v2-flash"))); t2.start(); time.sleep(0.2)
    assert "v2" not in blocked                                               # new work on the old model waits for the switch
    h.release(api); t.join(5); assert got["v1"][1] == "formic-v1" and first.api.closed
    h.release(got["v1"][0]); t2.join(5); assert blocked["v2"][1] == "formic-v2-flash" and loads == ["formic-v1", "formic-v2-flash"]


def test_failed_switch_goes_back(env):
    s, con, first, loads = env; s.fail = True; h = host.ModelHost(s, con, lambda *x: None, first)
    with pytest.raises(HostError) as e: h.acquire("formic-v1")
    assert e.value.status == 500 and "out of memory" in str(e.value)
    api, mid = h.acquire(None); assert mid == "formic-v2-flash" and loads == ["formic-v2-flash"]; h.release(api)


def test_no_switch(env):
    s, con, first, loads = env; h = host.ModelHost(s, con, lambda *x: None, first, switch=False)
    with pytest.raises(HostError) as e: h.acquire("formic-v1")
    assert e.value.status == 400 and "--no-switch" in str(e.value) and [c["id"] for c in h.cards()] == ["formic-v2-flash"]


def test_http_routes_with_the_host(env):
    """/v1/models lists the installed models; a request for a model that is not installed gets an OpenAI-shaped 404"""
    from formic.server import serve
    s, con, first, loads = env; h = host.ModelHost(s, con, lambda *x: None, first)
    port = 18761; a = argparse.Namespace(host="127.0.0.1", port=port, api_key=None, stats_file=None, keepalive=10, request_log=False, access_log=False,
                                         on_ready=lambda: None)
    threading.Thread(target=serve, args=(a,), kwargs=dict(host=h), daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try: urllib.request.urlopen(base + "/health", timeout=1); break
        except Exception: time.sleep(0.1)
    models = json.load(urllib.request.urlopen(base + "/v1/models"))["data"]
    assert [m["id"] for m in models] == ["formic-v2-flash", "formic-v1"] and models[0]["context_length"] == 4096
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({"model": "formic-v1.5", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e: urllib.request.urlopen(req)
    body = json.load(e.value); assert e.value.code == 404 and body["error"]["code"] == "model_not_found" and "formic pull formic-v1.5" in body["error"]["message"]
    assert json.load(urllib.request.urlopen(base + "/health"))["model"] == "formic-v2-flash"
