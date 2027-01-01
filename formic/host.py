"""Loading a Formic model for the `formic` command, and switching between models while a server runs.

    load_model(model, settings, con, log)  -> Loaded: the model's formic.api.Engine and a summary for the console
    ModelHost(settings, con, log)          -> what `formic serve` puts behind its HTTP routes: one model loaded at a time, and
                                              a request naming another installed model swaps it in (as Ollama does)

The three families load through the same API engine: Formic V2 Flash (q4: formic/api/backend_q4.py), Formic V1 (f1:
formic/api/backend_f1.py) and Formic V1.5 (inkling: formic/api/backend_ink.py). `settings` carries the options of the command
line: cpu, gpu (index), ctx, threads, exact_read, no_mtp, vram_gb, plan, test_layers, side_ctx, slots, slot_ctx, park_gb, park_dir,
tune.
"""
import os, sys, threading, time

from . import store
from .store import StoreError, fmt_time

MIN_CTX = 32768           # V2 Flash, `--ctx auto` on a card that cannot hold every expert: usable, a few more experts in host memory
SMALL_CTX = 8192          # the same on a card under 11 GB, where every gigabyte of VRAM is an expert kept on the card
CPU_CTX = 8192


# ------------------------------------------------------------------------------------------------ machine
_GPUS = None


def gpus():
    """NVIDIA cards of the machine: nvidia-smi when it is there (name, memory, driver), else the CUDA driver itself -- a service
    or a container often has the driver without nvidia-smi on its PATH (WSL keeps it in /usr/lib/wsl/lib)."""
    global _GPUS
    if _GPUS is not None: return _GPUS
    if sys.platform == "darwin":                              # Apple Silicon: the GPU of the Metal backend, its memory = the working set Metal recommends
        try:
            from . import metal
            i = metal.info()
            _GPUS = [dict(name=f"{i['device']} (Metal)", vram_total_mib=int(i["recommended_working_set"] // (1 << 20)), vram_used_mib=int(i["allocated"] // (1 << 20)),
                          driver="Metal 4" if i.get("metal4") else "Metal", compute_cap="metal", gpu_cores=i.get("gpu_cores"))] if i and "error" not in i else []
        except Exception:
            _GPUS = []
        return _GPUS
    from .planner import gpu_info
    g = gpu_info()
    if not g:
        for extra in ("/usr/lib/wsl/lib", "/usr/bin", "/usr/local/nvidia/bin", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")):
            if os.path.exists(os.path.join(extra, "nvidia-smi" + (".exe" if sys.platform == "win32" else ""))):
                old_path = os.environ.get("PATH", ""); os.environ["PATH"] = old_path + os.pathsep + extra
                g = gpu_info()
                if g: break
                os.environ["PATH"] = old_path
    if not g: g = gpus_from_driver()
    _GPUS = g
    return g


def gpus_from_driver():
    """the cards as the CUDA driver lists them (no context is created): [{name, vram_total_mib, driver}]"""
    import ctypes
    try:
        cu = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        if cu.cuInit(0) != 0: return []
        n = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(n)) != 0: return []
        out = []
        for i in range(n.value):
            dev = ctypes.c_int(0); name = ctypes.create_string_buffer(128); mem = ctypes.c_size_t(0)
            if cu.cuDeviceGet(ctypes.byref(dev), i) != 0: continue
            cu.cuDeviceGetName(name, 128, dev); cu.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)
            out.append(dict(name=name.value.decode("utf-8", "replace"), vram_total_mib=int(mem.value // (1 << 20)), vram_used_mib=0, driver="?", compute_cap="?"))
        return out
    except (OSError, AttributeError):
        return []


def check_cpu():
    from .planner import cpu_info
    c = cpu_info()
    if not c.get("avx2") and not c.get("arm64"):
        raise StoreError("this processor has no AVX2: the Formic engine needs an x86-64 CPU with AVX2 and FMA (2013 or later)")


def card(s):
    g = gpus()
    if not g: return None
    i = s.gpu if getattr(s, "gpu", None) is not None and s.gpu < len(g) else 0
    return g[i]


def use_gpu(s, con, model=None):
    """True when the model runs on an NVIDIA GPU; says why not, or what to expect from a small card"""
    if getattr(s, "cpu", False): return False
    if getattr(s, "gpu", None) is not None: os.environ["CUDA_VISIBLE_DEVICES"] = str(s.gpu)
    c = card(s)
    if c is None:
        if sys.platform == "darwin": con.say("No Metal GPU found (the engine core was built without its Metal backend?): running on the CPU, which is very slow.")
        else: con.say("No NVIDIA GPU found (the CUDA driver is missing or reports no card): running on the CPU, which is very slow.\n"
                      "  With an NVIDIA card: install its driver, then check with `formic doctor`.")
        return False
    need = {"q4": 24, "f1": 16, "inkling": 12, "muse": 12}.get(model.family if model else "q4", 24)
    if sys.platform == "darwin" and (model is None or model.family == "q4"):
        if c["vram_total_mib"] < 22 * 1024:                    # Formic V2 Flash on a Mac whose GPU share is under ~22 GB (Macs of 16 to 24 GB)
            con.say(f"Note: macOS gives the GPU {c['vram_total_mib'] * 2 ** 20 / 1e9:.1f} GB of this Mac's memory; Formic V2 Flash needs about 22 GB to keep every "
                    f"expert on it. The most used experts stay on the GPU and the others are copied there when a text needs them: the answers are "
                    f"the same, the writing slower (and slower still when macOS keeps the model's files on the SSD instead of in memory).")
        return True
    if c["vram_total_mib"] < need * 1024 - 1600:
        con.say(f"Note: {c['name']} has {c['vram_total_mib'] / 1024:.0f} GB of memory; {model.title if model else 'this model'} is comfortable "
                f"from {need} GB. Part of the model may stay in host memory, and answers will then be slower.")
    return True


def ctx_for(s, model, gpu):
    """(ctx, floor) for the engine: V2 Flash takes 'fit' with a floor; V1 / V1.5 a number of positions"""
    v = str(getattr(s, "ctx", "auto")).lower().replace(",", "").replace("_", "")
    if v in ("auto", "fit", "0"):
        if not gpu: return CPU_CTX, 0
        if model.family == "q4":
            c = card(s)
            return "fit", (SMALL_CTX if c and c["vram_total_mib"] < 11000 else MIN_CTX)
        return int(model.info.get("default_ctx", 16384)), 0
    try: n = int(float(v[:-1]) * 1000) if v.endswith("k") else int(v)
    except ValueError: raise StoreError(f"--ctx {s.ctx!r}: give a number of tokens (65536, 64k), or auto") from None
    if n < 1024: raise StoreError("--ctx: at least 1024 tokens")
    return n, 0


# ------------------------------------------------------------------------------------------------ loading
class Loaded:
    """A model loaded in this process: its API engine, and what the console says about it."""

    def __init__(self, model, api, summary):
        self.model = model; self.api = api; self.summary = summary

    @property
    def name(self): return self.model.name

    @property
    def served_as(self): return self.model.served_as

    def close(self):
        try: self.api.close()
        except Exception: pass


def placement_text(plan):
    p = plan.get("placement") or {}
    if not p: return "CPU"
    share = p.get("share_of_uses") or {}
    off = sum(v for k, v in share.items() if "host" in k or "demand" in k)
    cached = sum(v for k, v in share.items() if "cached" in k)
    if "demand" in str(p.get("plan", "")) and not share: return "experts loaded on demand (small card: slow)"
    if cached:
        return (f"{100 * (1 - off - cached):.0f} % of expert calls served by experts kept on the GPU, {100 * cached:.0f} % by a cache on the GPU "
                f"filled from host memory as the text needs them" + (f", {100 * off:.0f} % from host memory or disk (slower)" if off else ""))
    if not off: return "every expert on the GPU"
    if sys.platform == "darwin" and "on demand" in (p.get("experts") or {}):     # a Mac whose GPU share cannot hold every expert (16 to 24 GB)
        ex = p.get("experts") or {}; n_od = int(ex.get("on demand", 0)); n_gpu = sum(int(v) for k, v in ex.items() if k != "on demand")
        return (f"{n_gpu} experts kept on the GPU serve {100 * (1 - off):.0f} % of the expert calls; the other {n_od} are copied to the GPU when the text "
                f"selects them (from memory, or from the SSD when macOS has evicted them): {100 * off:.0f} % of the calls, slower. 8 experts per token; "
                f"prompts are read pass by pass (no block reading with experts on demand)")
    return f"{100 * (1 - off):.0f} % of expert calls served from the GPU, {100 * off:.0f} % from host memory (slower; a 24 GB card holds them all)"


def reading_text(plan):
    r = plan.get("reading") or {}
    if not r: return None
    if r.get("tensor_cores"): return "fast (Tensor Cores; not bit-identical to the reference)"
    if r.get("metal_products"): return "fast (GPU matrix units; not bit-identical to the reference)"      # Apple GPUs
    return "exact"


def load_model(model, s, con, log):
    """Load a downloaded and prepared model with the settings of the command line. Raises on failure (the engine's own lines are
    in `log`)."""
    check_cpu()
    gpu = use_gpu(s, con, model); ctx, floor = ctx_for(s, model, gpu)
    if getattr(s, "exact_read", False) and model.family != "q4":
        con.say("Note: --exact-read only applies to Formic V2 Flash; ignored.")
    con.say(f"Loading {model.name}" + (" on the GPU" if gpu else " on the CPU") + " (about a minute)...")
    t0 = time.time()
    loader = {"q4": _load_q4, "f1": _load_f1, "inkling": _load_ink, "muse": _load_muse}.get(model.family)
    if loader is None: raise StoreError(f"{model.name}: unknown model family {model.family!r}")
    api, summary = loader(model, s, gpu, ctx, floor, log)
    summary.setdefault("load_seconds", round(time.time() - t0, 1))
    return Loaded(model, api, summary)


def _load_q4(model, s, gpu, ctx, floor, log):
    from .api.engine import Engine
    from .api.backend_q4 import Q4Backend
    os.environ.setdefault("FORMIC_FX_CACHE", "0" if sys.platform == "win32" else "1")     # (Windows: 21 000 small files, 284 s instead of 67 to place the experts)
    # prompts read on the Tensor Cores unless --exact-read (bit-identical to the reference, slower); the writing is exact either way
    os.environ["FORMIC_Q4_READ_TC"] = "0" if getattr(s, "exact_read", False) else "1"
    side = str(getattr(s, "side_ctx", "auto") or "auto")
    drafter = getattr(s, "drafter", None)
    if drafter == "auto":                                 # --drafter alone: the one downloaded with the model
        if not model.has_drafter(): raise StoreError(f"{model.name} has no drafter on this machine: formic pull {model.name} --drafter")
        drafter = model.drafter_dir
    if drafter and not gpu: log("[the drafter needs the GPU: ignored]"); drafter = None
    be = Q4Backend(model.package, model.cache, backend="auto" if gpu else "cpu", ctx_size=ctx, threads=getattr(s, "threads", 0),
                   options=dict(plan=getattr(s, "plan", "auto"), vram_gb=getattr(s, "vram_gb", 0.0), mtp=not getattr(s, "no_mtp", False),
                                layers=getattr(s, "test_layers", None), model_id=model.served_as, profile="auto", auto_tune=bool(getattr(s, "tune", False)),
                                min_ctx=floor, side_ctx=None if side == "auto" else int(side), drafter=drafter,
                                slots=getattr(s, "slots", None), slot_ctx=getattr(s, "slot_ctx", None), park_gb=getattr(s, "park_gb", None), experts=getattr(s, "experts", None),
                                parallel=getattr(s, "parallel", None), group=bool(getattr(s, "group", False)), min_speed=getattr(s, "min_speed", None),
                                think_guard=getattr(s, "think_guard", None), think_budget=getattr(s, "think_budget", None),
                                park_dir=getattr(s, "park_dir", None)), log=log)
    try:
        api = Engine.from_backend(be, log=log, options=dict(profile="off"))
    except Exception as ex:
        raise RuntimeError(be.load_error or ex) from None
    from .q4.tune import profile_note
    pl = be.plan()
    return api, dict(device=pl["device"], ctx=pl["ctx"], load_seconds=pl["load_seconds"], experts=placement_text(pl), reading=reading_text(pl), note=pl.get("note"),
                     tuned=be.eng.profile is not None if gpu else True, profile_note=profile_note(be.eng.profile) if gpu else None, mtp=bool(pl.get("mtp")))


def _has_mtp(pkg):
    try: return any(f.startswith("mtp.") and f.endswith(".fe8") for f in os.listdir(pkg))
    except OSError: return False


def _load_f1(model, s, gpu, ctx, floor, log):
    from .api.engine import Engine
    opts = dict(profile="auto")
    if gpu: opts["f1x4"] = "auto"                         # the same F1 codes at fixed width in the spare VRAM: bit-identical, faster
    mtp = _has_mtp(model.package) and not getattr(s, "no_mtp", False)
    if mtp:                                               # exact speculation (the output does not change): MTP chain, adaptive depth, draft tree
        opts.update(speculate="mtp", mtp_depth=7, mtp_min_prob=0.5, mtp_tree=3, mtp_sample_drafts=True)
    if getattr(s, "vram_gb", 0.0): opts["vram_budget_gb"] = float(s.vram_gb)
    api = Engine(model.package, model="f1", backend="auto" if gpu else "cpu", cache_dir=model.cache, ctx_size=ctx,
                 threads=getattr(s, "threads", 0), options=opts, log=log)
    api.be.model_id = model.served_as
    pl = api.plan(); mode = pl.get("mode_active", "cpu"); g = pl.get("gpu") or {}
    device = g.get("name") if mode != "cpu" and g.get("name") else "CPU"
    where = {"gpu": "every matrix on the GPU", "stream": "weights streamed to the GPU from host memory (slower)",
             "hybrid": "part of each matrix on the GPU, the rest on the CPU (slower)", "cpu": "CPU"}.get(mode, mode)
    return api, dict(device=device, ctx=int(pl.get("ctx", ctx)), experts=None, weights=where, reading=None, tuned=True, mtp=mtp)


def _load_ink(model, s, gpu, ctx, floor, log):
    from .api.engine import Engine
    # (a card was asked for: when the model cannot be placed on it, that is said -- never a silent answer at the speed of the processor)
    api = Engine(model.package, model="inkling", backend=("metal" if sys.platform == "darwin" else "cuda") if gpu else "cpu", cache_dir=model.cache, ctx_size=ctx,
                 threads=getattr(s, "threads", 0), log=log,
                 options=dict(profile="auto", speculation="ngram", vram_gb=getattr(s, "vram_gb", 0.0), grow_ctx=model.info.get("grow_ctx", 0) if str(getattr(s, "ctx", "auto")).lower() in ("auto", "fit", "0") else 0))
    api.be.model_id = model.served_as
    pl = api.plan(); where = pl.get("placement") or "cpu"; d = pl.get("placement_detail") or {}
    c = card(s) if gpu else None
    device = c["name"] if (c and where != "cpu") else "CPU"; off = int(d.get("host_experts", 0))
    weights = {"f1x4": "every matrix on the GPU", "f3": "every matrix on the GPU", "cpu": "CPU"}.get(where, f"{where} placement")
    if where == "f3" and off:
        weights = (f"{100 * d.get('score_share_in_f3', 1):.1f} % of expert calls served from the GPU; the {off} least used experts ({d.get('host_bytes', 0) / 1e9:.1f} GB) "
                   f"in host memory, with a cache on the GPU")
    note = "the context takes room on the GPU as the conversation grows (its keys and values are kept in 8 bits)" if d.get("context_grows") else None
    return api, dict(device=device, ctx=int(pl.get("ctx", ctx)), experts=None, weights=weights, note=note,
                     reading="fast (by blocks; not bit-identical to the reference)" if d.get("read_rows") else None, tuned=True, mtp=False)


def _load_muse(model, s, gpu, ctx, floor, log):
    from .api.engine import Engine
    from .api.backend_muse import MuseBackend
    if not gpu or sys.platform == "darwin": raise StoreError(f"{model.title} needs an NVIDIA card (RTX 30 or later) in this version of the engine")
    be = MuseBackend(model.package, ctx, options=dict(park_gb=getattr(s, "park_gb", None), no_drafter=bool(getattr(s, "no_mtp", False)), vram_gb=getattr(s, "vram_gb", 0.0)), log=log, model_id=model.served_as)
    api = Engine.from_backend(be, log=log, options=dict(profile="off")); pl = be.plan(); w = be.e.placement
    return api, dict(device=pl["gpu"], ctx=pl["ctx"], experts=None, weights=w, reading="fast (by blocks; not bit-identical to the reference)" if pl["block"] else "exact", tuned=True, mtp=pl["drafter"],
                     note=(f"the card has no room for the {pl['ctx'] + pl['ctx_short']:,} tokens of context asked for" if pl["ctx_short"] else None))


def summary_lines(ld):
    s = ld.summary
    lines = [f"  device    {s['device']}", f"  context   {s['ctx']:,} tokens"]
    if s.get("experts"): lines.append(f"  experts   {s['experts']}")
    if s.get("weights"): lines.append(f"  weights   {s['weights']}")
    if s.get("reading"): lines.append(f"  reading   {s['reading']}")
    if s.get("note"): lines.append(f"  note      {s['note']}")
    return lines


# ------------------------------------------------------------------------------------------------ several models behind one server
class ModelHost:
    """One model loaded at a time behind `formic serve`. A request whose "model" names another installed and prepared model waits
    for the requests in progress, then the server unloads the current model and loads that one (about a minute); requests for the
    current model that arrive meanwhile wait for the switch. Names the store does not know ("gpt-4o", "default") go to the
    loaded model. switch=False: a request naming another model is refused."""

    def __init__(self, s, con, log, first, switch=True):
        from .server import HostError
        self.HostError = HostError
        self.s = s; self.con = con; self.log = log; self.switch = switch
        self.cv = threading.Condition(); self.active = 0; self.pending = 0; self.loading = None
        self.t_start = int(time.time()); self.current = first
        self.locals = {first.name: first.model} if first.model.local else {}         # a package given by path: found again by name

    # -- requests
    def wanted(self, name):
        """the model a request names (its store name), or None: no name, or a name the store does not know (the loaded model)"""
        if not name: return None
        n = str(name).strip(); cur = self.current
        if cur is not None and n.lower() in (cur.name.lower(), cur.served_as.lower()): return cur.name     # the loaded one (also its --model-id)
        c = store.canonical(n)
        if c is None: return None
        if cur is not None and c in (cur.name, store.canonical(cur.served_as)): return cur.name
        if c in self.locals: return c
        if not self.switch:
            raise self.HostError(400, f"this server serves {cur.served_as if cur else 'one model'} only (it was started with --no-switch)",
                                 "invalid_request_error", "model_not_available")
        if not store.resolve(c).ready():
            raise self.HostError(404, f"model {c} is not installed on this machine: run `formic pull {c}`, then send the request again",
                                 "invalid_request_error", "model_not_found")
        return c

    def acquire(self, name):
        """(api, model id) for one request, served by the model it names; release(api) when it is done. A request that needs
        another model than the loaded one waits for the requests in progress, then switches; while such a switch waits, new
        requests for the loaded model wait too (the switch is not starved)."""
        target = self.wanted(name); waiting = False
        with self.cv:
            try:
                while True:
                    cur = self.current
                    if self.loading is None and cur is not None and (target is None or target == cur.name):
                        if self.pending - (1 if waiting else 0) > 0:
                            self.cv.wait(1.0); continue
                        self.active += 1; return cur.api, cur.served_as
                    if target is None and cur is None and self.loading is None:
                        raise self.HostError(503, "no model is loaded (the last switch failed): name a model in the request", "server_error", "no_model")
                    if not waiting: self.pending += 1; waiting = True
                    if target is not None and self.loading is None and self.active == 0:
                        self.loading = target; break
                    self.cv.wait(1.0)
            finally:
                if waiting: self.pending -= 1
        return self._switch(target)

    def release(self, api):
        with self.cv:
            self.active = max(0, self.active - 1); self.cv.notify_all()

    def _switch(self, target):
        old = self.current; err = None; t0 = time.time()
        self.con.say(f"[model] switching from {old.name if old else 'none'} to {target} (requested by a client)...")
        try:
            if old is not None:
                self.current = None; old.close()
            new = load_model(self.locals.get(target) or store.resolve(target), self.s, self.con, self.log)
        except Exception as ex:
            err = ex; new = None
            if old is not None:
                try: new = load_model(old.model, self.s, self.con, self.log)
                except Exception as ex2: self.con.say(f"[model] {old.name} could not be loaded again: {ex2}")
        with self.cv:
            self.current = new; self.loading = None
            if err is None: self.active += 1
            self.cv.notify_all()
        if err is not None:
            self.con.say(f"[model] {target} could not be loaded: {err}" + (f"; back to {new.name}" if new else ""))
            raise self.HostError(500, f"model {target} could not be loaded: {err}", "server_error", "model_load_failed")
        self.con.say(f"[model] {target} ready in {fmt_time(time.time() - t0)}: " + "; ".join(" ".join(l.split()) for l in summary_lines(new)))
        return new.api, new.served_as

    # -- information routes
    def cards(self):
        """/v1/models: the loaded model first (with its context size where harnesses look for it), then the other models ready on
        this machine"""
        out = []; cur = self.current
        if cur is not None:
            ctx = cur.summary.get("ctx")
            try: ctx = int((cur.api.plan() or {}).get("ctx") or ctx)
            except Exception: pass
            d = dict(id=cur.served_as, object="model", owned_by="formic", created=self.t_start, loaded=True, title=cur.model.title)
            if ctx: d.update(context_length=int(ctx), max_model_len=int(ctx), meta=dict(n_ctx=int(ctx)))
            out.append(d)
        if self.switch:
            for m in store.ready_models():
                if cur is not None and (m.name == cur.name or m.served_as == cur.served_as): continue
                out.append(dict(id=m.served_as, object="model", owned_by="formic", created=self.t_start, loaded=False, title=m.title))
        return out

    def health(self):
        cur = self.current
        d = dict(status="loading" if self.loading else ("ok" if cur else "no_model"), model=cur.served_as if cur else None, loading=self.loading,
                 requests_in_progress=self.active)
        if cur is not None:
            try: d.update(plan=cur.api.plan(), stats=cur.api.stats())
            except Exception as ex: d["error"] = str(ex)
        return d

    def close(self):
        if self.current is not None: self.current.close()
