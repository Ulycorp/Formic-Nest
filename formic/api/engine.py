"""formic.api.Engine: the single, frozen entry point of Formic Nest for both models (docs/API_MOTEUR.md).

    from formic.api import Engine, Request, Sampling
    eng = Engine("path/to/package")                 # model detected from the package (F1 or Inkling), backend auto (cuda / metal, else cpu)
    for ev in eng.submit(Request(messages=[{"role": "user", "content": "Bonjour"}], sampling=Sampling(temperature=0.7, top_p=0.9))):
        if ev.kind == "text": print(ev.text, end="", flush=True)

Every request runs on the engine's worker thread (it owns the CUDA context); submit() returns at once with a Stream of events.
Requests are served in order (W0); continuous batching (W4) replaces the worker's loop without changing this interface."""
import itertools
import json
import sys
import os
import queue
import threading
import time
import traceback

from .types import API_VERSION, Event, EngineError, Request, Sampling

MODELS = ("f1", "inkling")
BACKENDS = ("auto", "cuda", "metal", "cpu")          # metal (phase B, macOS): the GPU path served by the Metal backend


def detect_model(pkg):
    """'f1' (Qwen3.5 / Qwen3.8 package) or 'inkling' (Inkling 2 package), from aux.config.json."""
    p = os.path.join(pkg, "aux.config.json")
    if not os.path.exists(p):
        raise EngineError(f"not a Formic package (no aux.config.json): {pkg}")
    c = json.load(open(p, encoding="utf-8"))
    mt = str(c.get("model_type", ""))
    if mt.startswith("inkling"):
        return "inkling"
    if mt.startswith("qwen3"):
        return "f1"
    raise EngineError(f"unknown model_type {mt!r} in {p}")


def default_cache_dir(pkg, model=None):
    from ..engine import default_cache_dir as f1_cache
    return f1_cache(pkg)


class Stream:
    """Events of one request, in order. Iterate it, or call result() for the final 'done' event (raises EngineError if the
    request failed). cancel() stops the generation at the next pass (the state stays consistent)."""

    def __init__(self, engine, rid):
        self.engine, self.request_id = engine, rid; self.q = queue.Queue(); self.final = None

    def _put(self, ev):
        self.q.put(ev)

    def __iter__(self):
        while self.final is None:
            ev = self.q.get()
            if ev.kind in ("done", "error"):
                self.final = ev
            yield ev

    def result(self):
        for _ in self:
            pass
        if self.final.kind == "error":
            raise EngineError(self.final.data.get("message", "error"), self.final.data.get("type", "server_error"),
                              self.final.data.get("code"))
        return self.final

    def cancel(self):
        self.engine.cancel(self.request_id)


class Engine:
    def __init__(self, pkg=None, model="auto", backend="auto", cache_dir=None, ctx_size=4096, threads=0, options=None, log=None,
                 load=True, _backend_obj=None):
        self.pkg, self.cache_dir, self.ctx_size, self.threads = pkg, cache_dir, int(ctx_size), int(threads)
        self.options = dict(options or {}); self.log = log or (lambda *a: None)
        if backend not in BACKENDS:
            raise EngineError(f"backend {backend!r}: choose among {BACKENDS}")
        if backend == "metal" and sys.platform != "darwin":
            raise EngineError("backend metal: macOS (Apple Silicon) only")
        if backend == "cuda" and sys.platform == "darwin":
            raise EngineError("backend cuda: not available on macOS (use metal)")
        self.backend_name = backend
        if _backend_obj is not None:
            self.model = _backend_obj.kind; self.be = _backend_obj
        else:
            self.model = detect_model(pkg) if model == "auto" else model
            if self.model not in MODELS:
                raise EngineError(f"model {model!r}: choose among {MODELS}")
            self.be = None
        self._ids = itertools.count(1); self._streams = {}; self._cancelled = set(); self._lock = threading.Lock()
        self._q = queue.Queue(); self._worker = None; self._extra = []; self.sessions = {}
        self.batcher = None; self._deferred = []
        self.counters = dict(requests=0, completed=0, cancelled=0, errors=0, prompt_tokens=0, generated_tokens=0)
        self.load_seconds = 0.0
        if load:
            self.load()

    @classmethod
    def from_backend(cls, backend, log=None, options=None):
        """Wrap an already-built backend (the CLIs build formic.engine.Engine with their historical arguments)."""
        return cls(log=log, options=options, _backend_obj=backend)

    # ------------------------------------------------------------------ lifecycle
    def ensure_cache(self, threads=0):
        """Build and verify the execution cache if it is missing (F1: page index + FV2 views; Inkling: FV2 + padded head). Call it
        before load() (Engine(..., load=False)). Returns the cache directory."""
        cache = self._cache()
        if self.model == "f1":
            if not os.path.exists(os.path.join(cache, "fv1", "fv1_report.json")):
                from ..prepare import prepare
                prepare(self.pkg, cache, threads=threads)
        else:
            if not os.path.exists(os.path.join(cache, "fv1", "fv1_report.json")):
                from ..ink.prepare import prepare
                prepare(self.pkg, cache, threads)
        return cache

    def _cache(self):
        if self.cache_dir:
            return self.cache_dir
        return default_cache_dir(self.pkg, self.model)

    def load(self):
        if self.be is None:
            t = time.time()
            if self.model == "f1":
                from .backend_f1 import F1Backend
                self.be = F1Backend.create(self.pkg, self.backend_name, self.ctx_size, self.cache_dir, self.threads, self.options, self.log)
            else:
                from .backend_ink import InkBackend
                self.be = InkBackend(self.pkg, self._cache(), self.backend_name, self.ctx_size, self.threads, self.options, self.log)
            self.load_seconds = time.time() - t
        mb = int(self.options.get("max_batch", 1) or 1)
        if mb > 1 and self.batcher is None:                     # W4: continuous batching (opt-in until measured: max_batch)
            from .scheduler import InkBatcher, F1Batcher
            if self.model == "inkling" and getattr(self.be, "placement", None) is not None:
                self.batcher = InkBatcher(self, self.be, max_seqs=mb, tg=int(self.options.get("batch_rows", 64)))
            elif self.model == "f1" and self.be.eng.plan.get("mode_active") in ("gpu", "stream") and self.be.eng.model.graph_active:
                self.batcher = F1Batcher(self, self.be, max_seqs=mb, rows=int(self.options.get("batch_rows", 64)))
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, name="formic-engine", daemon=True); self._worker.start()
        self.session("default")
        # Formic V2 on a card that does not hold every expert: one thread writes and reads for every request (formic/api/q4_multi.py)
        mk = getattr(self.be, "group_server", None)
        if mk is not None and self.batcher is None:
            bt = mk(self)
            if bt is not None and self._call(bt.open): self.batcher = bt
        # parallel agents (Formic V2): more workers, each request in its own decoding state on its own CUDA stream
        npar = int(getattr(self.be, "parallel", 1) or 1)
        while len(self._extra) < npar - 1:
            t = threading.Thread(target=self._run_extra, name=f"formic-engine-{len(self._extra) + 2}", daemon=True); t.start(); self._extra.append(t)
        self.profile = None
        if self.options.get("profile", "auto") != "off":          # W6: the machine profile measured by tune(), if any
            from .tune import load_profile, apply_profile
            prof = load_profile(self.model)
            if prof:
                try:
                    self._call(lambda: apply_profile(self, prof))
                except Exception as ex:
                    self.log(f"[machine profile ignored: {ex}]")
        return self

    def close(self):
        # one stop per worker, all of them read the same queue: the main worker could take the stop meant for an extra one, which
        # then waited for ever (formic bench hung at its end on a Mac serving two conversations at once)
        n = len(self._extra) + (1 if self._worker is not None else 0)
        for _ in range(n): self._q.put(None)
        for t in self._extra: t.join()
        self._extra = []
        if self._worker is not None:
            self._worker.join(); self._worker = None
        if self.be is not None:
            if self.batcher is not None:
                self.batcher.close(); self.batcher = None
            for name in list(self.sessions):
                self.release(name)
            self.be.close(); self.be = None

    # ------------------------------------------------------------------ sessions
    def session(self, name=None):
        """Create (or return) a conversation slot. Each slot keeps its own prefix (reuse across turns) and its sampling generator."""
        name = name or f"s{next(self._ids)}"
        if name not in self.sessions:
            self.sessions[name] = self._call(lambda: self.be.new_session(name))
        return name

    def release(self, name):
        s = self.sessions.pop(name, None)
        if s is not None:
            self._call(lambda: self.be.release_session(s))

    def reset(self, name="default"):
        s = self.sessions.get(name)
        self._call(lambda: self.be.reset(s))

    # W3: state operations (exact: logits after a load = logits of a full recompute, criterion ST1)
    def save_state(self, name="default"):
        """-> opaque handle: a host copy of the slot's state (tokens, KV, recurrent / convolution states, MTP queue, DSpark context)"""
        s = self.sessions[name]
        if self.model == "f1":
            return self._call(lambda: self.be.save_state(s, batch=self.batcher is not None))
        return self._call(lambda: self.be.save_state(s))

    def load_state(self, handle, name="default"):
        """put a saved state back into a slot (rollback, or branch from a common point)"""
        s = self.sessions[name]
        self._call(lambda: self.be.load_state(s, handle))

    def fork_session(self, src="default", dst=None):
        """new slot `dst` holding an exact copy of slot `src`; returns its name"""
        h = self.save_state(src); name = self.session(dst); self.load_state(h, name)
        return name

    def prefix_cache_info(self):
        pc = getattr(self.be, "pcache", None)
        return pc.info() if pc is not None else None

    # ------------------------------------------------------------------ requests
    def submit(self, req):
        if not isinstance(req, Request):
            raise EngineError("submit() takes a formic.api.Request")
        if (req.messages is None) == (req.prompt_ids is None):
            raise EngineError("give exactly one of messages / prompt_ids")
        if req.max_tokens < 1:
            raise EngineError("max_tokens must be >= 1")
        rid = req.request_id or f"req-{next(self._ids)}"; req.request_id = rid
        st = Stream(self, rid)
        with self._lock:
            self._streams[rid] = st
        self.counters["requests"] += 1
        if hasattr(self.batcher, "prepare"): self.batcher.prepare(req)     # (tokenised here, on the thread of the caller: the card goes on)
        self._q.put(("req", req, st))
        return st

    def generate(self, req):
        """submit() + result(): the final 'done' event"""
        return self.submit(req).result()

    def cancel(self, request_id):
        with self._lock:
            self._cancelled.add(request_id)
        if self.be is not None:
            self.be.cancel(request_id)

    # ------------------------------------------------------------------ information
    def plan(self):
        p = dict(self.be.plan())
        p.setdefault("backend", self.backend_name)
        if sys.platform == "darwin" and self.backend_name in ("metal", "auto"):
            from .. import metal
            mi = metal.info()
            if mi and "error" not in mi:
                p["metal"] = {k: mi[k] for k in ("device", "apple_family", "gpu_cores", "recommended_working_set", "allocated", "contract", "msl_hash")}
        return p

    def stats(self):
        return dict(self.counters, model=self.model, api_version=API_VERSION, native_api=native_api_versions(),
                    backend=self.be.info() if self.be else None, load_seconds=self.load_seconds)

    def doctor(self):
        return doctor(self.pkg)

    def tune(self, **kw):
        """W6: measure the exact speed switches on this machine, write and apply the machine profile"""
        from .tune import tune
        return tune(self, **kw)

    @property
    def model_id(self):
        return self.be.model_id

    def decode(self, ids, skip_special=False):
        return self.be.decode(ids, skip_special)

    # ------------------------------------------------------------------ worker
    def _call(self, fn):
        """run fn on the worker thread (it owns the CUDA context) and return its result"""
        if self._worker is None or threading.current_thread() is self._worker or threading.current_thread() in self._extra:
            return fn()
        box = {}; ev = threading.Event()
        self._q.put(("call", fn, (box, ev))); ev.wait()
        if "err" in box:
            raise box["err"]
        return box["r"]

    def _run(self):
        bound = False; deferred = self._deferred
        while True:
            bt = self.batcher
            active = bt is not None and bool(bt.jobs)
            if active:
                try:
                    k = next((i for i, x in enumerate(deferred) if x is None or x[0] == "call"), None)     # (calls and the stop do not wait for the batch)
                    job = deferred.pop(k) if k is not None else self._q.get_nowait()
                except queue.Empty:
                    job = None
                if job is None:                       # no new request: one batch pass
                    try:
                        bt.step()
                    except Exception as ex:
                        for jb in list(bt.jobs):
                            bt._fail(jb, ex)
                    continue
            elif deferred:
                job = deferred.pop(0)
            else:
                job = self._q.get()
            if job is None:
                return
            bt = self.batcher                         # (it may have been made while this thread was waiting)
            if not bound and self.be is not None:
                try:
                    self.be.bind(); bound = True
                except Exception as ex:
                    self.log(f"[bind: {ex}]")
            kind, a, b = job
            if kind == "call":
                box, ev = b
                try:
                    box["r"] = a()
                except BaseException as ex:
                    box["err"] = ex
                ev.set(); continue
            req, st = a, b
            if bt is not None and bt.batchable(req):
                if bt.can_admit(req):
                    try:
                        bt.admit(req, st)
                    except EngineError as ex:
                        self._error(req, st, ex)
                    except Exception as ex:
                        self._error(req, st, EngineError(f"{type(ex).__name__}: {ex}", "server_error"))
                else:
                    deferred.append(job)              # its slot is busy or the batch is full: after the next passes
                continue
            if active:
                deferred.append(job)                  # a request the batch path does not take: alone, after the batch
                continue
            self._serve(req, st)

    def _run_extra(self):
        """an extra worker (parallel agents): requests and calls from the same queue, the CUDA context made current first"""
        if hasattr(self.be, "thread_init"):
            try: self.be.thread_init()
            except Exception as ex: self.log(f"[worker: {ex}]")
        while True:
            job = self._q.get()
            if job is None:
                return
            kind, a, b = job
            if kind == "call":
                box, ev = b
                try:
                    box["r"] = a()
                except BaseException as ex:
                    box["err"] = ex
                ev.set(); continue
            self._serve(a, b)

    # ---- event helpers shared by the single path (_serve) and the batch path (formic/api/scheduler.py)
    def _emit(self, st, evs):
        for e in evs:
            st._put(Event(e["kind"], text=e.get("text", ""), channel=e.get("channel", "content"),
                          token_ids=[t for t in e.get("token_ids", []) if t >= 0], data=e.get("data", {}),
                          logprobs=[e["logprobs"]] if e.get("logprobs") is not None else None))

    def _complete(self, req, st, out, stats, finish, parser, lps=None):
        ids = stats.pop("prompt_ids", [])
        kept = out[:parser.n_kept] if parser.stopped else out
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(out), total_tokens=len(ids) + len(out))
        if stats.get("prefix_reused") is not None:               # OpenAI: tokens of the prompt taken from the cache (not read again)
            usage["prompt_tokens_details"] = dict(cached_tokens=int(stats["prefix_reused"]))
        self.counters["completed"] += 1; self.counters["prompt_tokens"] += len(ids); self.counters["generated_tokens"] += len(out)
        if finish == "cancelled":
            self.counters["cancelled"] += 1
        lp_out = None
        if req.sampling.logprobs and lps is not None:
            lp_out = [x if isinstance(x, dict) else self.be._lp_entry(t, x) for t, x in zip(kept, lps)][:len(kept)]
        st._put(Event("done", data=dict(finish=finish, text=parser.text["content"], reasoning=parser.text["reasoning"],
                                        tool_calls=[dict(c) for c in parser.calls], token_ids=list(kept), prompt_ids=list(ids),
                                        usage=usage, stats=stats, logprobs=lp_out)))
        with self._lock:
            self._streams.pop(req.request_id, None); self._cancelled.discard(req.request_id)

    def _error(self, req, st, ex):
        self.counters["errors"] += 1
        st._put(Event("error", data=dict(message=str(ex), type=getattr(ex, "typ", "server_error"), code=getattr(ex, "code", None))))
        with self._lock:
            self._streams.pop(req.request_id, None); self._cancelled.discard(req.request_id)

    def _serve(self, req, st):
        rid = req.request_id
        cancelled = lambda: rid in self._cancelled
        try:
            if cancelled():
                st._put(Event("done", data=dict(finish="cancelled", text="", reasoning="", tool_calls=[], token_ids=[], prompt_ids=[],
                                                usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0), stats={})))
                with self._lock:
                    self._streams.pop(rid, None); self._cancelled.discard(rid)
                return
            sess = self.sessions.get(req.session or "default")
            if sess is None:
                raise EngineError(f"unknown session {req.session!r}")
            lps = []

            def on_events(evs):
                for e in evs:
                    if e.get("logprobs") is not None:
                        lps.append(e["logprobs"])
                self._emit(st, evs)
            out, stats, finish, parser = self.be.generate(req, sess, on_events, cancelled)
            self._complete(req, st, out, stats, finish, parser, lps)
        except EngineError as ex:
            self._error(req, st, ex)
        except Exception as ex:
            self.counters["errors"] += 1
            st._put(Event("error", data=dict(message=f"{type(ex).__name__}: {ex}", type="server_error", code=None,
                                             trace=traceback.format_exc(limit=6))))
            with self._lock:
                self._streams.pop(rid, None); self._cancelled.discard(rid)


# ---------------------------------------------------------------------- module helpers
def native_api_versions():
    try:
        from .. import native
        L = native.lib()
        out = {}
        for name in ("fm_api_version", "fm_ink_api_version"):
            f = getattr(L, name, None)
            out[name] = int(f()) if f is not None else 0
        out["core"] = L.fm_version().decode() if hasattr(L, "fm_version") else "?"
        return out
    except Exception as ex:
        return dict(error=str(ex))


def doctor(pkg=None):
    """Machine and package diagnosis as a dict (formic doctor prints the same facts)."""
    from .. import planner
    o = planner.os_info(); c = planner.cpu_info(); tot, av = planner.memory(); g = planner.gpu_info()
    d = dict(api_version=API_VERSION, native=native_api_versions(), os=o, cpu=c, ram_total=tot, ram_available=av, gpus=g)
    if sys.platform == "darwin":
        from .. import metal
        d["metal"] = metal.info()
    if pkg and os.path.isdir(pkg):
        try:
            d["package"] = dict(path=pkg, model=detect_model(pkg))
        except EngineError as ex:
            d["package"] = dict(path=pkg, error=str(ex))
    return d
