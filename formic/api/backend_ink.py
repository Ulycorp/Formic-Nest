"""Inkling (Formic V1.5, Inkling 2 Mini) backend of formic.api.Engine: InkModel + the shared decoding loop of formic/ink/spec.py
(plain, n-gram or DSpark speculation, exact), as the old `python -m formic.ink.cli` used them (criterion API1, addendum E)."""
import json
import os
import sys
import time
import numpy as np
from .types import EngineError
from .output import InklingOutput, RawOutput

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def reasoning_effort(mode):
    """API reasoning mode -> the template's reasoning_effort (None = template default, 0.9). off = none."""
    if mode is None:
        return None
    if mode == "off":
        return "none"
    if mode not in EFFORTS:
        raise EngineError(f"unknown reasoning mode {mode!r} for Inkling ({', '.join(('off',) + EFFORTS)})")
    return mode


def image_sources(messages):
    """image parts of the messages, in template order: {"type": "image_url", "image_url": {"url": ...}}, {"type": "image",
    "image": path / bytes / array}, {"type": "input_image", ...}"""
    out = []
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, list):
            for it in c:
                if isinstance(it, dict) and it.get("type") in ("image", "image_url", "input_image"):
                    src = next((it[k] for k in ("image", "image_url", "input_image") if it.get(k) is not None), None)
                    if isinstance(src, dict):
                        src = src.get("url")
                    out.append(src)
    return out


class InkSession:
    def __init__(self, name, state):
        self.name = name; self.st = state; self.fed = []; self.rng = None; self.policy = None


class InkBackend:
    kind = "inkling"
    model_id = "formic-v1.5"

    def __init__(self, pkg, cache, backend="auto", ctx_size=4096, threads=0, options=None, log=None):
        from ..ink.native import InkModel
        o = dict(options or {})
        self.pkg, self.cache, self.max_ctx = pkg, cache, int(ctx_size)
        self.log = log or (lambda *a: None)
        self.chat = None
        if os.path.exists(os.path.join(pkg, "aux.tokenizer.json")):
            from ..ink.chat import InkChat
            self.chat = InkChat(pkg)
        # chunk: rows of the sliding rings beyond their window (256: the block reading of the prompts stores 256 tokens at a time)
        self.m = InkModel(pkg, cache, threads=threads, fastview=True, fk=bool(o.pop("fk", False)),
                          chunk=256 if backend in ("cuda", "auto") and sys.platform != "darwin" else 64)
        self.placement = None; self.dspark = None; self.m.vram_limit = float(o.pop("vram_gb", 0.0) or 0.0) * 1e9
        budget_gb = float(o.pop("budget_gb", 0.0) or 0.0); long_ctx = int(o.pop("grow_ctx", 0) or 0)      # context to take when it costs nothing until it is used
        if backend in ("cuda", "metal", "auto"):
            try:
                if budget_gb <= 0:
                    # W4: room for the conversation slots of a batch (max_batch states + the pass owner), not only one state
                    nb = max(1, int(o.get("max_batch", 1) or 1))
                    if long_ctx > self.max_ctx and nb == 1:
                        self.m.gpu_init(0)
                        if self.m.context_grows(): self.max_ctx = long_ctx
                    self.placement = self.m.gpu_auto(self.max_ctx, margin=0.5e9, states=nb + 2 if nb > 1 else 1)
                else:
                    self.m.gpu_setup(budget_gb * 1e9, o.pop("f1x4", "all")); self.placement = dict(placement="f1x4", budget=budget_gb * 1e9)
            except Exception as ex:
                if backend in ("cuda", "metal"):
                    raise EngineError(f"backend {backend}: GPU placement failed ({ex})", "server_error")
                self.placement = None; self.log(f"[GPU not available ({ex}) -> CPU]")
        # R1 paged KV (option kv_paged, OFF by default until measured on the target machine): pool of 256-row pages for the
        # global-attention KV of every session state, sized from the free VRAM (formic/api/capacity.py)
        self.kv_paged = bool(o.pop("kv_paged", False)); kv_pages = int(o.pop("kv_pages", 0) or 0); self.capacity = None
        if self.kv_paged:
            if self.placement is None:
                raise EngineError("kv_paged needs the GPU graph", "invalid_request")
            from . import capacity as cap
            slots = max(1, int(o.get("max_batch", 1) or 1))
            self.m.kv_pool(1); probe = self.m.new_state(self.max_ctx, paged=True); fixed = probe.dev_bytes()[0]; probe.free()
            page_b = self.m.kv_pool_info()["page_bytes"]; self.m.kv_pool(0)
            free = self.m.gpu_info().get("free", 0)
            n = kv_pages or cap.plan_pool(free, 0.4e9, fixed, page_b, slots, self.max_ctx)
            self.m.kv_pool(n)
            self.capacity = cap.describe(n, page_b, fixed, slots, self.max_ctx)
        ds = o.pop("dspark", None)
        if ds and self.placement is not None:          # DSpark drafter: attached before the first pass of any state
            self.m.dspark_setup(ds); self.dspark = ds
        self.spec_default = o.pop("speculation", "off")
        self.spec_max = o.pop("spec_max", None)
        batch = int(o.pop("max_batch", 1) or 1); o.pop("batch_rows", None); o.pop("profile", None)     # engine-level options (W4 scheduler)
        # W3 prefix cache (host snapshots of states): budget in MB, 0 = off (default until measured on the target machine)
        from .prefix import PrefixCache
        self.pcache = PrefixCache(float(o.pop("prefix_cache_mb", 0) or 0) * 1e6, min_tokens=int(o.pop("prefix_min_tokens", 32)))
        # one conversation on the card at a time: resume points, the others wait in host memory (formic/api/ink_conv.py); 0: off
        self.conv = None; pk = o.pop("park_gb", None); resume = bool(o.pop("resume", True))
        if self.placement is not None and resume and not self.pcache.enabled() and not self.kv_paged and batch <= 1 and sys.platform != "darwin":
            from .ink_conv import InkConversations
            if pk is None:
                from .. import planner
                pk = min(8.0, 0.25 * (planner.memory()[1] or 0) / 1e9)
            self.conv = InkConversations(self.m, float(pk) * 1e9)
        if o:
            raise EngineError(f"unknown Inkling load options: {sorted(o)}")
        self.eos = set(self.chat.eos) if self.chat else {InklingOutput.END_TURN}
        self.sessions = []
        self._cancel = {}

    # -- interface
    def bind(self):
        self.m.gpu_bind()

    def new_state(self, tg=0):
        """a session (or batch owner) state: paged when the engine runs with kv_paged"""
        return self.m.new_state(self.max_ctx, tg=tg, paged=self.kv_paged)

    def plan(self):
        p = dict(model="inkling", placement=(self.placement or {}).get("placement", "cpu"), ctx=self.max_ctx,
                 dspark=bool(self.dspark), speculation_default=self.spec_default, kv_paged=self.kv_paged)
        if self.capacity:
            p["capacity"] = dict(self.capacity, pool_free_pages=self.m.kv_pool_info()["free"])
        if self.placement:
            p["placement_detail"] = {k: v for k, v in self.placement.items() if isinstance(v, (int, float, str, bool))}
        return p

    def new_session(self, name):
        s = InkSession(name, self.new_state()); self.sessions.append(s)
        return s

    def release_session(self, sess):
        if sess in self.sessions:
            self.sessions.remove(sess)
        if self.conv: self.conv.forget(sess)
        sess.st.free()

    def ctx(self):
        return self.max_ctx

    def decode(self, ids, skip_special=False):
        if self.chat is None:
            return "".join(f"<{i}>" for i in ids)
        return self.chat.decode(ids, skip_special_tokens=skip_special)

    def render(self, req):
        self._mm = None
        if req.prompt_ids is not None:
            return [int(x) for x in req.prompt_ids]
        if self.chat is None:
            raise EngineError("this package has no tokenizer / chat template: send prompt_ids")
        kw = {}
        eff = reasoning_effort(req.reasoning)
        if eff is not None:
            kw["reasoning_effort"] = eff
        if req.tools and req.tool_choice != "none":
            kw["tools"] = req.tools
        kw.update(req.template_kwargs or {})
        try:
            ids = self.chat.prompt_ids(req.messages, **kw)
        except Exception as ex:
            raise EngineError(f"prompt: {ex}")
        srcs = image_sources(req.messages)
        if not srcs:
            self._mm = None
            return ids
        return self._images(ids, srcs)

    # ---- W5: images (vision tower on the device when the GPU graph runs, else on the CPU; vectors cached per image)
    def _vision(self):
        if getattr(self, "_vis_ready", False):
            return
        from ..ink import vision
        if not os.path.exists(os.path.join(self.pkg, "aux.config.json")) or "vision_config" not in json.load(open(os.path.join(self.pkg, "aux.config.json"))):
            raise EngineError("this package has no vision tower")
        W = vision.load_weights(self.pkg, self.cache)
        try:
            self.m.vision_setup(W, gpu=self.placement is not None)
            self.vis_on_gpu = self.placement is not None
        except RuntimeError:                         # not enough VRAM for the tower: CPU tower (same vectors, VI1)
            self.m.vision_setup(W, gpu=False); self.vis_on_gpu = False
        self._vis_cache = {}; self._vis_ready = True

    def _images(self, ids, srcs):
        """expand the template's placeholders, run / reuse the tower: -> history ids (image tokens as negative per-image markers,
        so that prefix reuse never mixes two images); the real ids, vectors and row map are kept in self._mm for the forward"""
        import hashlib, time
        from ..ink import vision
        from ..ink.pkg import bf16_round
        self._vision()
        t0 = time.time(); feats, grids, keys = [], [], []
        for src in srcs:
            k = vision.image_key(src)
            if k not in self._vis_cache:
                pv, grid = vision.preprocess(src)
                v = self.m.vision_forward([(pv, grid)], gpu=self.vis_on_gpu)[0]
                v = bf16_round(v) if self.m.cfg.bf16_flow else v       # inputs_embeds of the BF16 flow are BF16 values
                if len(self._vis_cache) > 64:
                    self._vis_cache.pop(next(iter(self._vis_cache)))
                self._vis_cache[k] = (v, grid)
            v, grid = self._vis_cache[k]; feats.append(v); grids.append(grid); keys.append(k)
        real, rows = vision.expand_image_tokens(ids, grids)
        hist = []; base = {}; per = [0] * len(srcs); img = 0; off = [0]
        for g in grids:
            off.append(off[-1] + g[0] * g[1])
        for t, r in zip(real, rows):
            if r < 0:
                hist.append(t)
            else:
                while r >= off[img + 1]:
                    img += 1
                b = int(hashlib.sha256(keys[img].encode()).hexdigest()[:8], 16)
                hist.append(-(1 + (b * 4099 + (r - off[img])) % (2 ** 31 - 2)))
        self._mm = dict(real=real, rows=np.concatenate(feats, 0), map=rows, images=len(srcs), visual_tokens=len([r for r in rows if r >= 0]),
                        vision_s=time.time() - t0, grids=grids)
        return hist

    def output_parser(self, req):
        if self.chat is None:
            return RawOutput(None, req.stop)
        special = {i for i in range(199998, 200064)}
        return InklingOutput(self.decode, req.stop, req.tools, special_ids=special)

    def check(self, req):
        s = req.sampling
        if req.speculation not in ("auto", "off", "ngram", "dspark", "test"):        # "test": TEST ONLY drafter of the batcher (BS1)
            raise EngineError(f"speculation {req.speculation!r}: Inkling offers off, ngram, dspark")

    def prepare_state(self, req, sess, ids, snapshots=True):
        """bring the slot's state to the longest usable prefix of ids (live state, prefix cache) and snapshot on the way (W3);
        -> (tokens still to feed, how, tokens reused)"""
        # reuse the state when the new prompt extends what was fed (multi-turn); otherwise the longest cached prefix (W3), else
        # start over
        live = ids[:len(sess.fed)] == sess.fed and len(ids) > len(sess.fed)
        how = "reuse" if live else "reset"
        pc = self.pcache if self.pcache.enabled() else None
        if pc is not None:
            ent = pc.best(ids, floor=len(sess.fed) if live else 0)
            if ent is not None:
                self.m.restore(sess.st, ent.snap); sess.fed = list(ent.tokens); live = True; how = "cache"
        if not live:
            sess.st.reset(); sess.fed = []
        if not sess.fed:
            how = "fresh"
        reused = len(sess.fed)                          # tokens not recomputed for this request
        if pc is not None and snapshots:
            b = pc.boundary(ids); pc.note_prompt(ids)
            if b is not None and b > len(sess.fed):      # a prefix shared with a recent prompt: snapshot it on the way
                self.m.forward(sess.st, ids[len(sess.fed):b]); sess.fed = list(ids[:b])
                z = self.m.snapshot(sess.st); pc.put(ids[:b], z, z.nbytes)
            # snapshot before the last prompt token: later prompts that extend this one AND the same prompt again (regenerate)
            # find it (an entry must leave at least one token to feed, whose logits start the generation)
            e_ = len(ids) - 1
            if e_ > len(sess.fed) and e_ >= pc.min_tokens and not pc.has(ids[:e_]):
                self.m.forward(sess.st, ids[len(sess.fed):e_]); sess.fed = list(ids[:e_])
                z = self.m.snapshot(sess.st); pc.put(ids[:e_], z, z.nbytes)
        return ids[len(sess.fed):], how, reused

    def generate(self, req, sess, on_events, cancelled):
        from ..ink.spec import generate, NgramDrafter, SpecPolicy
        self.check(req)
        ids = self.render(req)
        mm = self._mm
        parser = self.output_parser(req)
        t_read = 0.0; room = self.max_ctx - len(ids)      # the answer goes up to the end of the context
        if room < 1:
            raise EngineError(f"prompt ({len(ids)} tokens) longer than the context ({self.max_ctx} tokens): refusing to truncate", code="context_length_exceeded")
        max_new = min(req.max_tokens, room)
        if self.conv is not None:
            t0 = time.time(); reused, common, how = self.conv.place(sess, ids)
            if mm is None:                              # read all but the last token here (the images go through the loop below)
                last = [t0]

                def progress(done):
                    if time.time() - last[0] >= 1.0:
                        last[0] = time.time(); on_events([dict(kind="progress", data=dict(total=len(ids), cache=reused, processed=done, time_ms=int(1e3 * (last[0] - t0))))])
                try:
                    self.conv.read(sess, ids, len(ids) - 1, common, cancelled, progress)
                except RuntimeError as ex:
                    self.conv.drop(sess); raise EngineError(str(ex), "server_error")
            new = ids[len(sess.fed):]; t_read = time.time() - t0
        else:
            new, how, reused = self.prepare_state(req, sess, ids, snapshots=mm is None)
        n_read = len(ids) - reused
        real_new = mm["real"][len(ids) - len(new):] if mm else new
        if cancelled() and len(new) > 1:                # stopped while its prompt was read
            parser = self.output_parser(req); parser.finish()
            return [], dict(prompt_tokens=len(ids), prefix_reused=reused, prefix_mode=how, prefill_tokens=len(sess.fed) - reused, prefill_s=t_read, ttft_s=t_read,
                            generated=0, gen_s=0.0, decode_tok_s=0.0, speculation=None, prompt_ids=ids), "cancelled", parser
        s = req.sampling
        temp = 0.0 if (s.greedy or s.temperature == 0) else (1.0 if s.temperature is None else float(s.temperature))
        top_p = 1.0 if s.top_p is None else float(s.top_p)
        if s.seed is not None or sess.rng is None:
            sess.rng = np.random.default_rng(s.seed)
        spec = self.spec_default if req.speculation == "auto" else req.speculation
        drafter = None; gpu = self.placement is not None
        if spec in ("ngram", "dspark") and gpu:
            if sess.policy is None:
                mx = self.spec_max or int(os.environ.get("FORMIC_INK_SPEC_MAX", "7" if spec == "dspark" else "5"))
                sess.policy = SpecPolicy(max_draft=mx)
            if spec == "dspark":
                if not self.dspark:
                    raise EngineError("speculation dspark: the engine was loaded without the DSpark drafter (load option dspark=<dir>)")
                from ..ink.dspark import DSparkDrafter
                drafter = DSparkDrafter(self.m, sess.st)
            else:
                if getattr(sess, "ngram", None) is None: sess.ngram = NgramDrafter()
                drafter = sess.ngram
        eos = set(self.eos) | set(req.stop_token_ids or [])
        lp, lps = self.processor(req, ids), None
        if s.logprobs:
            from .logits import LogprobList
            lps = LogprobList(k=int(s.top_logprobs or 0))

        def stream(t):
            ev = dict(kind="token", token_ids=[int(t)])
            if lps is not None and lps:
                ev["logprobs"] = self._lp_entry(t, lps[-1])
            on_events([ev] + parser.feed(t))
        try:
            if mm:                                      # image vectors for the tokens of the prefill pass
                self.m.mm_arm(mm["rows"], mm["map"][len(ids) - len(new):])
            out, stt = generate(self.m, sess.st, real_new, mm["real"] if mm else ids, max_new, temp, top_p, sess.rng, eos, gpu, stream=stream,
                                drafter=drafter, policy=sess.policy if drafter else None,
                                should_stop=lambda: parser.stopped or cancelled(), lp=lp, logprobs=lps,
                                top_k=int(s.top_k or 0), min_p=float(s.min_p or 0.0),
                                on_prefill=(lambda: self.m.mm_disarm()) if mm else None)
        except RuntimeError as ex:
            self.conv.drop(sess) if self.conv else sess.st.reset(); sess.fed = []
            raise EngineError(str(ex), "server_error")
        finally:
            if mm:
                self.m.mm_disarm()
        sess.fed = list(ids) + out[:-1]                 # the last token is drawn but not fed
        ev = parser.finish()
        if ev:
            on_events(ev)
        if parser.stopped:
            finish = "stop"
        elif cancelled():
            finish = "cancelled"
        elif out and out[-1] in eos:
            finish = "tool_calls" if parser.calls else "stop"
        else:
            finish = "length"
        st = dict(prompt_tokens=len(ids), prefix_reused=reused, prefix_mode=how, prefill_tokens=n_read, prefill_s=stt["prefill_s"] + t_read,
                  ttft_s=stt["prefill_s"] + t_read, generated=len(out), gen_s=stt["decode_s"], decode_tok_s=stt["decode_tok_s"],
                  speculation=dict(mode=spec, passes=stt["passes"], verify_passes=stt["verify_passes"], drafted=stt["drafted"],
                                   accepted=stt["accepted"]) if drafter is not None else None,
                  prompt_ids=ids)
        if mm:
            st["vision"] = dict(images=mm["images"], visual_tokens=mm["visual_tokens"], vision_s=mm["vision_s"], grids=mm["grids"],
                                tower=("metal" if sys.platform == "darwin" else "cuda") if self.vis_on_gpu else "cpu")
        return out, st, finish, parser

    def processor(self, req, ids):
        """formic.api.logits.LogitsProcessor of this request (None if nothing is active): bias / penalties / masks of the
        sampling parameters, plus the constrained-JSON automaton (response_format; tool calls with Request.constrain_tools)"""
        from .logits import LogitsProcessor
        from .constrain import InklingConstraint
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
            if self.chat is None:
                raise EngineError("constrained decoding needs the package tokenizer")
            con = InklingConstraint(self.chat.decode, self.m.vocab, tools=req.tools if req.constrain_tools else None,
                                    response_schema=schema, json_mode=json_mode, vocab_key=("inkling", self.pkg))
        if not (s.processor_active() or con is not None):
            return None
        try:
            return LogitsProcessor(s, self.m.vocab, ids, constraint=con)
        except ValueError as ex:
            raise EngineError(str(ex))

    def _lp_entry(self, t, e):
        lpv, top = e
        return dict(token_id=int(t), token=self.decode([t]), logprob=lpv,
                    top_logprobs=[dict(token_id=i, token=self.decode([i]), logprob=v) for i, v in top])

    def save_state(self, sess):
        return dict(model="inkling", fed=list(sess.fed), snap=self.m.snapshot(sess.st))

    def load_state(self, sess, h):
        if h.get("model") != "inkling":
            raise EngineError("load_state: handle of another model")
        if self.conv: self.conv.forget(sess)             # its resume points belong to the text it held before
        self.m.restore(sess.st, h["snap"]); sess.fed = list(h["fed"])

    def _snap_prompt(self, pc, sess, ids):
        if not pc.has(ids) and len(ids) >= pc.min_tokens:
            z = self.m.snapshot(sess.st); pc.put(ids, z, z.nbytes)

    def cancel(self, request_id):
        pass                                             # checked between passes through cancelled()

    def reset(self, sess=None):
        for s in ([sess] if sess else self.sessions):
            if self.conv: self.conv.drop(s)
            s.st.reset(); s.fed = []

    def info(self):
        return dict(model="inkling", placement=(self.placement or {}).get("placement", "cpu"), ctx=self.max_ctx,
                    sessions=len(self.sessions), dspark=bool(self.dspark), prefix_cache=self.pcache.info())

    def close(self):
        if self.conv: self.conv.close()
        try:
            self.m.close()
        except Exception:
            pass
