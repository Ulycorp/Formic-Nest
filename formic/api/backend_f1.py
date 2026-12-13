"""F1 (Formic V1, Qwen3.8-27B) backend of formic.api.Engine: wraps formic.engine.Engine (unchanged generation loops: plain,
lookup, MTP chain / tree), so that every old command keeps its outputs (criterion API1, addendum I)."""
import os
import numpy as np
from .types import EngineError
from .output import QwenOutput


def reasoning_kwargs(mode):
    """API reasoning mode -> F1 template variables. None = template default; off; low / medium / xhigh ("high" = xhigh, the
    template's highest effort)."""
    if mode is None:
        return {}
    m = {"off": None, "none": None, "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}
    if mode not in m:
        raise EngineError(f"unknown reasoning mode {mode!r} for F1 (off, low, medium, high/xhigh)")
    return dict(enable_thinking=False) if m[mode] is None else dict(enable_thinking=True, reasoning_effort=m[mode])


class F1Session:
    def __init__(self, name):
        self.name = name; self.rng = None
        self.bst = None; self.bfed = []          # W4: the slot's own state for batch passes (formic/api/scheduler.py F1Batcher)


class F1Backend:
    kind = "f1"
    model_id = "formic-f1"

    def __init__(self, eng):
        self.eng = eng                    # formic.engine.Engine (already loaded and placed)
        self.fmt = eng.fmt
        self.loaded_spec = eng.speculate
        self._rid = {}
        from .prefix import PrefixCache
        self.pcache = PrefixCache(0)          # W3: enabled by the load option prefix_cache_mb (F1Backend.create) or set_prefix_cache

    def set_prefix_cache(self, mb, min_tokens=32):
        from .prefix import PrefixCache
        self.pcache.clear(); self.pcache = PrefixCache(float(mb) * 1e6, min_tokens=min_tokens)

    # -- construction from API options (the CLI builds formic.engine.Engine itself, with its historical arguments)
    @classmethod
    def create(cls, pkg, backend="auto", ctx_size=4096, cache_dir=None, threads=0, options=None, log=None):
        from ..engine import Engine as F1Engine
        o = dict(options or {})
        pmb = float(o.pop("prefix_cache_mb", 0) or 0); pmin = int(o.pop("prefix_min_tokens", 32))
        kv_paged = bool(o.pop("kv_paged", False)); kv_pages = int(o.pop("kv_pages", 0) or 0)     # R1 (OFF by default)
        slots = max(1, int(o.get("max_batch", 1) or 1))
        o.pop("max_batch", None); o.pop("batch_rows", None); o.pop("profile", None)     # engine-level options (W4 scheduler)
        mode = o.pop("mode", None) or ("cpu" if backend == "cpu" else "auto")
        if backend in ("cuda", "metal") and mode == "cpu":
            raise EngineError("backend cuda with mode cpu")
        for k, env in (("fk", "FORMIC_FK"), ("tc", "FORMIC_TC")):
            if o.pop(k, False):
                os.environ[env] = "1"
        e = F1Engine(pkg, ctx_size=ctx_size, threads=threads, mode=mode, cache_dir=cache_dir, log=log, **o)
        if backend in ("cuda", "metal") and e.plan.get("mode_active") == "cpu":
            raise EngineError(f"backend {backend} requested but the engine fell back to the CPU: " + "; ".join(e.plan.get("reasons", [])))
        b = cls(e)
        if pmb > 0:
            b.set_prefix_cache(pmb, pmin)
        if kv_paged:
            b.enable_paged(slots, kv_pages)
        return b

    # ---- R1: paged KV (pool of 256-row pages; the conversation state and the batch slots take their KV rows from it)
    kv_paged = False
    capacity = None

    def enable_paged(self, slots=1, pages=0):
        from . import capacity as cap
        e = self.eng; m = e.model
        if e.plan.get("mode_active") not in ("gpu", "stream"):
            raise EngineError("kv_paged needs the GPU graph (mode gpu or stream)", "invalid_request")
        inf = m.kv_pool_info(e.ctx)
        free = m.gpu_info().get("free", 0)
        n = pages or cap.plan_pool(free, 0.4e9, inf["state_fixed_bytes"], inf["page_bytes"], slots, e.ctx)
        m.kv_pool(n)
        old = e.state; e.state = self.new_state(); e.state.copy_from(old) if old.pos else None; old.free()
        self.kv_paged = True
        self.capacity = cap.describe(n, inf["page_bytes"], inf["state_fixed_bytes"], slots, e.ctx)

    def new_state(self):
        return self.eng.model.new_state(self.eng.ctx, paged=self.kv_paged)

    # ---- W3: state operations. F1 has one conversation state (its slots share it through prefix reuse): a saved handle is a host
    # copy of that state (KV, GDN, conv, MTP position) with the token history and the MTP queue.
    def save_state(self, sess, batch=False):
        if batch:                                   # W4: with continuous batching the slot runs on its own state
            if sess.bst is None:
                sess.bst = self.new_state(); sess.bfed = []
            return dict(model="f1", batch=True, tokens=list(sess.bfed), state=sess.bst.clone())
        e = self.eng
        q = None if e.mtp_q is None else (list(e.mtp_q[0]), list(e.mtp_q[1]), e.mtp_q[2])
        return dict(model="f1", tokens=list(e.tokens), state=e.state.clone(), mtp_q=q, last_logits=e.last_logits)

    def load_state(self, sess, h):
        if h.get("model") != "f1":
            raise EngineError("load_state: handle of another model")
        if h.get("batch"):
            if sess.bst is None:
                sess.bst = self.new_state()
            sess.bst.copy_from(h["state"]); sess.bfed = list(h["tokens"]); return
        e = self.eng
        e.state.copy_from(h["state"]); e.tokens = list(h["tokens"]); e.last_logits = h["last_logits"]
        e.mtp_q = None if h["mtp_q"] is None else (list(h["mtp_q"][0]), list(h["mtp_q"][1]), h["mtp_q"][2])

    # ---- W3: prefix cache (host copies of the state + MTP queue)
    def _restore_prefix(self, ids, mm):
        """before a request: restore the longest cached prefix of ids if it beats the live state; snapshot a prefix shared with a
        recent prompt on the way (not for multimodal prompts). Returns the number of tokens restored from the cache (0: none)."""
        from .prefix import lcp
        e, pc = self.eng, self.pcache
        if not pc.enabled():
            return 0
        live = lcp(e.tokens, ids)
        floor = len(e.tokens) if (live == len(e.tokens) and live < len(ids)) else 0
        ent = pc.best(ids, floor)
        restored = 0
        if ent is not None:
            e.state.copy_from(ent.snap); e.tokens = list(ent.tokens); e.last_logits = None
            e.mtp_q = None if ent.aux is None else (list(ent.aux[0]), list(ent.aux[1]), ent.aux[2])
            restored = len(ent.tokens)
        if mm is None:
            b = pc.boundary(ids); pc.note_prompt(ids)
            usable = lcp(e.tokens, ids) == len(e.tokens) and e.speculate != "mtp"     # MTP: the queue is built by its own prefill
            if usable and b is not None and b > len(e.tokens):
                if len(e.tokens) == 0:
                    e.state.reset()
                e.feed(ids[len(e.tokens):b]); e.last_logits = None
                pc.put(ids[:b], e.state.clone(), e.state.nbytes())
            e_ = len(ids) - 1                     # before the last prompt token: extensions and identical prompts find it
            if usable and e_ > len(e.tokens) and e_ >= pc.min_tokens and not pc.has(ids[:e_]):
                if len(e.tokens) == 0:
                    e.state.reset()
                e.feed(ids[len(e.tokens):e_]); e.last_logits = None
                pc.put(ids[:e_], e.state.clone(), e.state.nbytes())
        return restored

    def _snap_prompt(self, ids, aux):
        pc, e = self.pcache, self.eng
        if pc.enabled() and not pc.has(ids) and len(ids) >= pc.min_tokens:
            snap = e.state.clone()
            nb = snap.nbytes() if hasattr(snap, "nbytes") else 0
            if aux is not None:
                nb += sum(h.nbytes for h in aux[0]) + aux[2].nbytes
            pc.put(ids, snap, nb, aux)

    # -- interface
    def bind(self):
        self.eng.model.gpu_bind()

    def plan(self):
        if not self.kv_paged:
            return self.eng.plan
        p = dict(self.eng.plan, kv_paged=True)
        if self.capacity:
            p["capacity"] = dict(self.capacity, pool_free_pages=self.eng.model.kv_pool_info(self.eng.ctx)["free"])
        return p

    def new_session(self, name):
        return F1Session(name)

    def release_session(self, sess):
        pass                              # one shared conversation state (prefix reuse); W3 adds state slots

    def ctx(self):
        return self.eng.ctx

    def decode(self, ids, skip_special=False):
        return self.fmt.decode(ids, skip_special)

    def sampler(self, s, sess=None):
        from ..chat import Sampler
        g = self.fmt.gen_cfg
        smp = Sampler.from_generation_config(g, temperature=s.temperature, top_k=s.top_k, top_p=s.top_p, seed=s.seed,
                                             greedy=True if (s.greedy or s.temperature == 0) else None, min_p=s.min_p)
        if sess is not None:
            if s.seed is None and sess.rng is not None:
                smp.rng = sess.rng       # the session's generator continues (the old `formic chat` keeps one sampler)
            sess.rng = smp.rng
        return smp

    def render(self, req):
        """-> (prompt ids, multimodal dict or None, thinking opened by the prompt)"""
        if req.prompt_ids is not None:
            ids = [int(x) for x in req.prompt_ids]; mm = None
        else:
            kw = reasoning_kwargs(req.reasoning)
            if req.tools and req.tool_choice != "none":
                kw["tools"] = req.tools
            kw.update(req.template_kwargs or {})
            try:
                ids, mm = self.eng.prepare(req.messages, image_max_pixels=req.image_max_pixels, **kw)
            except EngineError:
                raise
            except Exception as ex:
                raise EngineError(f"prompt: {ex}")
        t_open, t_close = self.fmt.tok.token_to_id("<think>"), self.fmt.tok.token_to_id("</think>")
        tail = list(ids[-4:]); thinking = False
        if t_open in tail:
            j = len(tail) - 1 - tail[::-1].index(t_open)
            thinking = t_close not in tail[j:]
        return ids, mm, thinking

    def output_parser(self, req, thinking):
        return QwenOutput(self.fmt.decode, self.fmt.tok.token_to_id, req.stop, req.tools, thinking=thinking)

    def processor(self, req, ids, thinking):
        """formic.api.logits.LogitsProcessor of this request, or None (nothing active)"""
        from .logits import LogitsProcessor
        from .constrain import QwenConstraint
        s = req.sampling; con = None
        rf = req.response_format or {}
        schema = None; json_mode = False
        if rf.get("type") == "json_schema":
            js = rf.get("json_schema") or {}; schema = js.get("schema", js) or {}; json_mode = True
        elif rf.get("type") == "json_object":
            json_mode = True
        elif rf and rf.get("type") not in (None, "text"):
            raise EngineError(f"response_format type {rf.get('type')!r} not supported (text, json_object, json_schema)")
        if json_mode or (req.tools and req.constrain_tools):
            con = QwenConstraint(self.fmt.decode, self.fmt.tok.token_to_id, self.eng.model.vocab,
                                 tools=req.tools if req.constrain_tools else None, response_schema=schema, json_mode=json_mode,
                                 thinking=thinking, vocab_key=("f1", self.eng.pkg))
        if not (s.processor_active() or con is not None):
            return None
        try:
            return LogitsProcessor(s, self.eng.model.vocab, [t for t in ids if t >= 0], constraint=con)
        except ValueError as ex:
            raise EngineError(str(ex))

    def check(self, req):
        if req.speculation not in ("auto", "off", "lookup", "mtp", "test"):     # "test": TEST ONLY drafter of the batcher (BS1)
            raise EngineError(f"speculation {req.speculation!r}: F1 offers off, lookup, mtp")
        if req.speculation == "test" and self.loaded_spec != "mtp":
            raise EngineError("speculation test: batch TEST ONLY mode (MTP engine)")
        if req.speculation == "mtp" and self.loaded_spec != "mtp":
            raise EngineError("speculation mtp: the engine was loaded without the MTP block (load option speculate='mtp')")

    def generate(self, req, sess, on_events, cancelled):
        """Run one request. on_events(list of event dicts) is called as tokens arrive. Returns (out ids, stats, finish)."""
        e = self.eng
        self.check(req)
        ids, mm, thinking = self.render(req)
        parser = self.output_parser(req, thinking)
        smp = self.sampler(req.sampling, sess)
        stop_ids = set(e.fmt.eos_ids) | set(req.stop_token_ids or [])
        spec = self.loaded_spec if req.speculation == "auto" else req.speculation
        if spec == "lookup" and self.loaded_spec == "mtp":
            raise EngineError("speculation lookup: the engine was loaded with MTP (use auto / mtp / off)")
        prev_spec = e.speculate; e.speculate = spec
        ss = req.sampling.sampling_spec or "reject"
        if ss not in ("reject", "compare"):
            raise EngineError(f"sampling_spec {ss!r}: reject or compare")
        e.sampling_spec = ss
        rid = e.begin_request(); self._rid[req.request_id] = rid
        state = {"soft": False, "n": 0}
        e.lp = self.processor(req, ids, thinking)
        if req.sampling.logprobs:
            from .logits import LogprobList
            e.lp_rec = LogprobList(k=int(req.sampling.top_logprobs or 0))

        def on_token(t):
            ev = dict(kind="token", token_ids=[int(t)])
            if e.lp_rec is not None and state["n"] < len(e.lp_rec):
                lpv, top = e.lp_rec[state["n"]]
                ev["logprobs"] = dict(token_id=int(t), token=self.fmt.decode([t]), logprob=lpv,
                                      top_logprobs=[dict(token_id=i, token=self.fmt.decode([i]), logprob=v) for i, v in top])
            state["n"] += 1
            on_events([ev] + parser.feed(t))
            if parser.stopped and not state["soft"]:
                state["soft"] = True; e.cancel_requested = True       # stop string: end at the next pass boundary
            if cancelled():
                e.cancel(rid)
        e.on_token = on_token
        restored = self._restore_prefix(ids, mm)
        # MTP: snapshot after its own prefill (with the MTP queue); other paths were snapshotted before the last prompt token
        e.on_prefill = (lambda aux: self._snap_prompt(ids[:-1] if aux is None else ids, aux)) if (self.pcache.enabled() and e.speculate == "mtp") else None
        try:
            out, st = e.generate_ids(ids, req.max_tokens, smp, stop_ids=stop_ids, req_id=rid, mm=mm)
        except ValueError as ex:
            raise EngineError(str(ex), code="context_length_exceeded" if "ctx" in str(ex) or "context" in str(ex) else None)
        finally:
            e.on_token = None; e.speculate = prev_spec; self._rid.pop(req.request_id, None); e.lp = None; e.lp_rec = None
            e.sampling_spec = "reject"
            e.on_prefill = None
        ev = parser.finish()
        if ev:
            on_events(ev)
        if mm:
            st["vision"] = dict(images=mm["images"], visual_tokens=mm["visual_tokens"], vision_s=mm["vision_s"], grids=mm["grids"])
        finish = st["finish"]
        if state["soft"]:
            finish = "stop"
        if finish == "stop" and parser.calls and not state["soft"]:
            finish = "tool_calls"
        st["prompt_ids"] = ids
        if restored and st.get("prefix_reused", 0) >= restored:        # the restored cache entry was really used (as Inkling reports it)
            st["prefix_mode"] = "cache"
        return out, st, finish, parser

    def cancel(self, request_id):
        rid = self._rid.get(request_id)
        if rid is not None:
            self.eng.cancel(rid)

    def reset(self, sess=None):
        self.eng.reset()
        if sess is not None and getattr(sess, "bst", None) is not None:
            sess.bst.reset(); sess.bfed = []

    def info(self):
        return dict(model="f1", plan_mode=self.eng.plan.get("mode_active"), ctx=self.eng.ctx, speculation=self.loaded_spec,
                    tokens_in_state=len(self.eng.tokens), prefix_cache=self.pcache.info())

    def close(self):
        try:
            self.eng.model.close()
        except Exception:
            pass
