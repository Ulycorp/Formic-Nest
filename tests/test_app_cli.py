"""The `formic` command (formic/app.py, formic/host.py) without a model: its arguments, the context option, the store commands,
the default model and the messages a user gets for the usual mistakes."""
import argparse, os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic import app, host, store


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMIC_HOME", str(tmp_path / "home")); monkeypatch.delenv("FORMIC_MODEL", raising=False)


def test_commands_parse():
    ap = app.build_parser()
    a = ap.parse_args(["serve"]); assert a.fn is app.cmd_serve and a.host == "127.0.0.1" and a.port == 8000 and a.ctx == "auto" and not a.exact_read and not a.no_switch
    a = ap.parse_args(["serve", "formic-v1", "--host", "0.0.0.0", "--api-key", "k", "--ctx", "65536", "--gpu", "1", "--no-switch"])
    assert app._spec(a) == "formic-v1" and a.gpu == 1 and a.no_switch
    a = ap.parse_args(["run", "hello there", "-m", "v1.5", "--effort", "medium", "--max-tokens", "64"]); assert a.fn is app.cmd_run and a.prompt == "hello there" and app._spec(a) == "v1.5"
    for c, fn in (("chat", app.cmd_chat), ("list", app.cmd_list), ("ls", app.cmd_list), ("doctor", app.cmd_doctor), ("tune", app.cmd_tune), ("bench", app.cmd_bench), ("show", app.cmd_show)):
        assert ap.parse_args([c]).fn is fn
    a = ap.parse_args(["pull", "formic-v1", "formic-v1.5"]); assert a.fn is app.cmd_pull and a.names == ["formic-v1", "formic-v1.5"]
    assert ap.parse_args(["pull", "--all"]).all and ap.parse_args(["use", "v1"]).name == "v1"
    assert ap.parse_args(["rm", "formic-v2-flash", "--cache-only", "-y"]).cache_only


def _model(family):
    return store.resolve(store.FAMILY_MODEL[family])


def test_context_option(monkeypatch):
    ns = lambda v: argparse.Namespace(ctx=v, gpu=None)
    monkeypatch.setattr(host, "gpus", lambda: [dict(name="big", vram_total_mib=24576)])
    assert host.ctx_for(ns("auto"), _model("q4"), True) == ("fit", host.MIN_CTX) and host.ctx_for(ns("auto"), _model("q4"), False) == (host.CPU_CTX, 0)
    assert host.ctx_for(ns("auto"), _model("f1"), True) == (16384, 0) and host.ctx_for(ns("auto"), _model("inkling"), True) == (16384, 0)
    assert host.ctx_for(ns("65536"), _model("f1"), True) == (65536, 0) and host.ctx_for(ns("128k"), _model("q4"), True) == (128000, 0)
    assert host.ctx_for(ns("65,536"), _model("q4"), True) == (65536, 0)
    monkeypatch.setattr(host, "gpus", lambda: [dict(name="small", vram_total_mib=4096)])
    assert host.ctx_for(ns("auto"), _model("q4"), True) == ("fit", host.SMALL_CTX)
    for bad in ("big", "12"):
        with pytest.raises(store.StoreError): host.ctx_for(ns(bad), _model("q4"), True)


def test_list_use_show_and_errors(capsys):
    assert app.main(["list"]) == 0
    out = capsys.readouterr().out
    for n in ("formic-v2-flash", "formic-v1", "formic-v1.5"): assert n in out
    assert "not installed" in out and "* default model" in out
    assert app.main(["use", "V1.5"]) == 0 and store.default_model() == "formic-v1.5"
    out = capsys.readouterr().out; assert "default model: formic-v1.5" in out and "formic pull formic-v1.5" in out
    assert app.main(["list"]) == 0 and " *  formic-v1.5" in capsys.readouterr().out
    assert app.main(["show"]) == 0 and "Inkling 2 Mini" in capsys.readouterr().out          # the default model now
    assert app.main(["rm", "nothing-like-this"]) == 2 and "unknown model" in capsys.readouterr().err
    assert app.main(["rm"]) == 2 and "name the model" in capsys.readouterr().err
    assert app.main(["prepare", "formic-v1"]) == 2 and "not downloaded yet" in capsys.readouterr().err
    assert app.main(["serve", "formic-v1", "--offline", "--port", "18999"]) == 2 and "formic pull formic-v1" in capsys.readouterr().err
    os.environ["FORMIC_MODEL"] = "formic-v1"
    try: assert store.default_model() == "formic-v1"                                         # the environment wins over `formic use`
    finally: del os.environ["FORMIC_MODEL"]


def test_placement_and_reading_texts():
    assert host.placement_text(dict(placement=dict(plan="fx"))) == "every expert on the GPU"
    t = host.placement_text(dict(placement=dict(plan="tiers", share_of_uses={"F1XV in VRAM": 0.88, "FV2 in host memory": 0.12})))
    assert t.startswith("88 % of expert calls served from the GPU, 12 % from host memory")
    assert host.reading_text(dict(reading=dict(tensor_cores=False))) == "exact" and "Tensor Cores" in host.reading_text(dict(reading=dict(tensor_cores=True)))


def test_gpu_list_without_nvidia_smi(monkeypatch):
    """a service or a container without nvidia-smi on its PATH: the cards come from the CUDA driver (or none: no crash)"""
    from formic import planner
    monkeypatch.setattr(planner, "gpu_info", lambda: []); monkeypatch.setattr(host, "_GPUS", None)
    monkeypatch.setattr(host.os.path, "exists", lambda p: False)
    g = host.gpus(); assert isinstance(g, list)
    for x in g: assert x["name"] and x["vram_total_mib"] > 0


def test_host_memory_allowance(monkeypatch):
    """experts kept in host memory never crowd out the engine itself on a small machine"""
    from formic.q4 import placement as pl
    G = 1e9; monkeypatch.setattr(pl, "_windows_ram", lambda: 0.0); host_allowance = pl.host_allowance
    assert host_allowance(12 * G) == pytest.approx(4.5 * G) and host_allowance(26 * G) == pytest.approx(16 * G) and host_allowance(64 * G) == pytest.approx(38.4 * G)
    assert host_allowance(6 * G) == 0.0 and host_allowance(0) == 0.0
    # what stays free: a quarter of the memory and the engine, or HOST_KEEP
    for f in (8, 12, 16, 24, 26, 28, 32, 128): assert host_allowance(f * G) <= max(0.75 * f * G - pl.HOST_BASE, f * G - pl.HOST_KEEP) + 1
    # Windows: the driver page-locks at most half of the machine's memory
    monkeypatch.setattr(pl, "_windows_ram", lambda: 34 * G); assert host_allowance(28 * G) == pytest.approx(17 * G - pl.HOST_LOCK_MARGIN) and host_allowance(12 * G) == pytest.approx(4.5 * G)
    # what the driver was measured to lock comes first, never more than the memory allows
    assert host_allowance(28 * G, limit=16.2 * G) == pytest.approx(16.2 * G - pl.HOST_LOCK_KEEP) and host_allowance(12 * G, limit=16.2 * G) == pytest.approx(4.5 * G)


def test_cached_plan_keeps_the_fast_reading():
    """a large context: the pool first holds the buffers of the prompt reading; a host a little short gives fixed experts, not experts on demand"""
    import numpy as np
    from formic.q4 import placement as pl
    from formic.q4.engine import Q4Engine
    n, E = 40, 256; sizes = np.empty((n, E, 3)); sizes[:, :, 0] = 2.2e6; sizes[:, :, 1] = 1.2e6; sizes[:, :, 2] = 1.6e6
    uses = np.random.default_rng(0).pareto(1.2, (n, E)) + 1e-3; costs = (1.0, 4.0, 7.0, 1.0); fast = Q4Engine._reads_fast
    room = lambda left, allow: pl.plan_cached(sizes, uses, left, n, costs, allow)
    for left in (2.0e9, 2.6e9, 3.4e9, 6e9):
        t, s = room(left, 17e9); assert fast(s) and s["xc_slots"] >= pl.XC_READ_MIN and not (t == 3).any()
    t, s = room(2.6e9, 15.7e9); assert fast(s) and s["host_pinned_bytes"] <= 15.7e9 and not (t == 3).any()
    assert not fast(room(1.4e9, 17e9)[1]) and not fast(room(2.6e9, 8e9)[1])                    # no room on the card; no room in the host
    assert fast(dict(plan="fx")) and not fast(dict(experts={pl.TIERS[5]: 9000}, xc_slots=500))


def test_memory_respects_a_cgroup_limit(monkeypatch):
    from formic import planner
    if sys.platform != "linux": pytest.skip("cgroups: Linux only")
    tot, av = planner.memory(); monkeypatch.setattr(planner, "cgroup_memory", lambda: (4 * 10 ** 9, 3 * 10 ** 9))
    t2, a2 = planner.memory(); assert t2 == min(tot, 4 * 10 ** 9) and a2 == min(av, 3 * 10 ** 9)


def test_bench_reports_every_subject_and_the_levels(monkeypatch, capsys, tmp_path):
    import json, types
    from formic import app
    asked = []

    class Api:
        def reset(self, name): asked.append("reset")
        def generate(self, req):
            n = len(req.messages[0]["content"]) // 3; asked.append((n, req.max_tokens))
            return types.SimpleNamespace(data=dict(stats=dict(prompt_tokens=n, prefill_tokens=n, prefill_s=n / 800.0, decode_tok_s=40.0 + len(asked) % 5)))
    ld = types.SimpleNamespace(api=Api(), served_as="m", summary=dict(device="GPU 0", ctx=65536, reading=None), close=lambda: None)
    monkeypatch.setattr(app, "_load", lambda *a: ld); out = tmp_path / "b.json"
    a = app.build_parser().parse_args(["bench", "--long", "--json", str(out)]); assert app.cmd_bench(a) == 0
    r = json.load(open(out)); assert set(r["writing_by_subject"]) == {n for n, _ in app.BENCH_SUBJECTS} and r["answers"] == 10
    assert r["writing_min"] <= r["writing_tok_s"] <= r["writing_max"] and 7000 < r["prompt_tokens"] < 9500 and r["reading_tok_s"] == pytest.approx(800, abs=1)
    assert [x["tokens"] for x in r["fill"]] == sorted(x["tokens"] for x in r["fill"]) and 60000 < r["fill"][-1]["tokens"] < 65536 and len(r["fill"][0]["writing_tok_s"]) == 2
    assert "tokens in the context" in capsys.readouterr().out


def test_profile_of_another_version_is_said():
    import formic
    from formic.q4 import tune
    assert tune.profile_note(None) is None and tune.profile_note(dict(engine=formic.__version__)) is None
    assert "older version" in tune.profile_note(dict(depth=1)) and "0.1.2" in tune.profile_note(dict(engine="0.1.2")) and "formic tune --force" in tune.profile_note(dict(depth=1))


def test_tune_explores_the_writing_on_varied_texts():
    """the search on a machine simulated: a text per round, the same for every candidate, a slower or inexact value never kept"""
    import types
    from formic.q4 import tune
    speed = {1: 50.0, 2: 52.0, 4: 55.0, 8: 60.0}; cur = {"FORMIC_Q4_FW_MULT": 1, "FORMIC_Q4_GDN_BATCH": 16}; seen = []
    m = types.SimpleNamespace(mtp_on=True, gpu_graph_info=lambda: {}, gpu_switches=lambda: dict(cur), read_mode=lambda: dict(tensor_cores=True),
                              gpu_option=lambda k, v, compile=False: cur.__setitem__(k, v))
    e = types.SimpleNamespace(m=m, gpu=True)

    def fake(e_, ids, n, depth, seed=0, min_prob=0.0):
        seen.append(tuple(ids)); return speed[cur["FORMIC_Q4_FW_MULT"]] + 9 * ids[0], f"{ids[0]}" + ("x" if cur["FORMIC_Q4_FW_MULT"] == 8 else ""), {}
    old = tune.measure_decode; tune.measure_decode = fake
    try: r = tune.tune_switches(e, texts=[[1], [2], [3]], long_ids=[0], rounds=3, log=lambda s: None, space=[("FORMIC_Q4_FW_MULT", (1, 2, 4, 8), "decode")])
    finally: tune.measure_decode = old
    assert r["switches"]["FORMIC_Q4_FW_MULT"] == 4 and [x["value"] for x in r["rejected"]] == [8] and set(seen) == {(1,), (2,), (3,)}


def test_host_memory_second_try(monkeypatch):
    """Windows, little memory free at the load: the experts keep the fast reading when it can be had (a program that closes, or less
    memory left free), and the least slow plan is used when it cannot."""
    from formic.q4 import engine as en, placement as pl
    G = 1e9
    assert pl.host_allowance(20.45 * G, limit=16.24 * G) == pytest.approx(12.45 * G)
    assert pl.host_allowance(20.45 * G, limit=16.24 * G, keep=pl.HOST_KEEP_MIN) == pytest.approx(14.95 * G)
    assert pl.host_allowance(40 * G, limit=16.24 * G, keep=pl.HOST_KEEP_MIN) == pytest.approx(15.99 * G)      # never past what the driver locks

    def run(free, need, fv2_from):
        e = en.Q4Engine.__new__(en.Q4Engine); e.host_limit = 16.24 * G; e._host_keep = None; now = [0]; logs = []
        e._host_limit = lambda plan, vram_gb=0.0: 16.24 * G
        monkeypatch.setattr(pl, "free_ram", lambda: free(now[0]) * G); monkeypatch.setattr(pl, "release_file_pages", lambda: 0)

        def place():
            allow = pl.host_allowance(pl.free_ram(), limit=e.host_limit, keep=e._host_keep) / G
            kind = pl.TIERS[5] if allow >= need else pl.TIERS[2] if allow >= fv2_from else pl.TIERS[3]
            return kind, dict(experts={kind: 9}, share_of_uses={kind: 0.05}, xc_slots=1000)
        arr, s = place(); assert not e._reads_fast(s)
        arr, s = e._more_host(place, "auto", 0.0, arr, s, logs.append, sleep=lambda x: now.__setitem__(0, now[0] + x))
        return arr, e._host_keep, now[0], logs[-1]
    arr, keep, t, log = run(lambda t: min(18 + 2 * t, 27), 15, 14); assert arr == pl.TIERS[5] and keep is None and t < 12 and "every expert" in log
    arr, keep, t, log = run(lambda t: 20.6, 15, 14); assert arr == pl.TIERS[5] and keep == pl.HOST_KEEP_MIN and t <= 6
    arr, keep, t, log = run(lambda t: 20.0, 15, 14); assert arr == pl.TIERS[2] and keep == pl.HOST_KEEP_MIN and "slowly" in log
    arr, keep, t, log = run(lambda t: 15.0, 15, 14); assert arr == pl.TIERS[3] and keep is None
