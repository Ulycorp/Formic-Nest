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


def test_host_memory_allowance():
    """experts kept in host memory never crowd out the engine itself on a small machine"""
    from formic.q4.placement import host_allowance
    G = 1e9
    assert host_allowance(12 * G) == pytest.approx(4.5 * G) and host_allowance(28 * G) == pytest.approx(16.5 * G) and host_allowance(64 * G) == pytest.approx(38.4 * G)
    assert host_allowance(6 * G) == 0.0 and host_allowance(0) == 0.0
    for f in (8, 12, 16, 24, 32, 128): assert host_allowance(f * G) + 4.5 * G <= 0.75 * f * G + 1


def test_memory_respects_a_cgroup_limit(monkeypatch):
    from formic import planner
    if sys.platform != "linux": pytest.skip("cgroups: Linux only")
    tot, av = planner.memory(); monkeypatch.setattr(planner, "cgroup_memory", lambda: (4 * 10 ** 9, 3 * 10 ** 9))
    t2, a2 = planner.memory(); assert t2 == min(tot, 4 * 10 ** 9) and a2 == min(av, 3 * 10 ** 9)


def test_macos_is_not_available_yet(monkeypatch, capsys):
    """beta: on macOS the command line and the native library stop with the message, unless FORMIC_ALLOW_MACOS=1"""
    import formic
    from formic import native
    monkeypatch.setattr(sys, "platform", "darwin"); monkeypatch.delenv("FORMIC_ALLOW_MACOS", raising=False)
    assert formic.macos_blocked()
    assert app.main(["list"]) == 1
    err = capsys.readouterr().err
    assert "The Mac version is coming very soon" in err and "NVIDIA GPUs only" in err
    with pytest.raises(RuntimeError, match="coming very soon"):
        native.lib()
    monkeypatch.setenv("FORMIC_ALLOW_MACOS", "1")
    assert not formic.macos_blocked()
    monkeypatch.setattr(sys, "platform", "linux"); monkeypatch.delenv("FORMIC_ALLOW_MACOS", raising=False)
    assert not formic.macos_blocked()
