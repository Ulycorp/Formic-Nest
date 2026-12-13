"""Formic V2 (Qwen4-35B-A3B) backend of the engine API (formic.api.Engine): chat template with tools and reasoning, streaming
events, stop strings, prefix reuse between the requests of a conversation. Wraps formic.q4.engine.Q4Engine.

The model is loaded by bind(), which the API engine calls on its worker thread: the CUDA context then lives on the thread
that runs every pass.

Prefix reuse (what llama.cpp calls prompt cache + context checkpoints). The layers of this model are recurrent: a state cannot
be cut at an arbitrary position, it can only go back to a position where a checkpoint was taken (the recurrent states, 67 MB in
host memory; the KV caches stay on the device, they are append-only). So:
  * while a prompt is read, a checkpoint is taken every `checkpoint_step` tokens (2 048), and one at the end of the prompt;
  * a request starts from the live state when its prompt extends everything that was fed (prompt + generated tokens); else
    from the nearest checkpoint before the first token that differs -- clients send the assistant turn back without its
    reasoning, harnesses drop or edit an old message in the middle of the history: only what follows the change is read
    again, never the whole conversation; else from an empty state;
  * at most `checkpoints` are kept per server (default: from the free memory, 8 to 48), thinned so that they stay spread
    over the conversation, the most recent ones first.
Two conversations (llama.cpp: slots). A session has a main state (the context of the server) and a smaller side state
(`side_ctx` positions, default a quarter of the context up to 32 768). A request that would throw away more than `fork_min`
tokens of the conversation held by the main state -- a title, a sub-agent sharing the system prompt, another chat -- is served
in the side state instead: the caches of the shared prefix are copied there (fm_q4_state_fork), nothing is read twice and the
main conversation is untouched. A conversation that outgrows the side state moves to the main one the same way.
Only the history counts as thrown away, not the last answer: a harness sends it back rewritten (without its reasoning), the
conversation goes on in the main state however long that answer was (an agent that thinks 10 000 tokens per turn used to be
copied to the side state and back). And the side state takes a request only when its answer fits there as asked (max_tokens,
or half of the side state when the request sets no limit): it never cuts an answer that the main state would have let through.

Images and documents (formic/q4/multimodal.py): image parts (OpenAI image_url with a data: URL), file parts (PDF: text of each
page, pages without text read as images; Word .docx; text files). The prefix of a conversation is compared on keys in which
every image token carries the identity of its image, so a new image never reuses the state of another one.

Not served yet for this model (the request is refused with a clear message): logprobs, repetition / presence / frequency
penalties, logit_bias, allowed / banned token lists, response_format json_object / json_schema, constrain_tools, video, audio."""
import os, time
from .types import EngineError
from .output import Q4Output

EFFORTS = {"off": "off", "none": "off", "disabled": "off", "false": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
           "default": "high", "auto": "high", "on": "high", "true": "high", "xhigh": "xhigh", "max": "xhigh"}


def _lcp(a, b):
    """length of the common prefix of two lists (compared by blocks first: the lists hold up to a million tokens)"""
    n = min(len(a), len(b)); i = 0
    while i < n:
        j = min(n, i + 8192)
        if a[i:j] != b[i:j]: break
        i = j
    while i < n and a[i] == b[i]: i += 1
    return i


class Q4Slot:
    """One conversation in a decoding state: the tokens the state holds (keys) and the checkpoints taken along them."""

    def __init__(self, name, state, ctx, owned):
        self.name = name; self.S = state; self.ctx = int(ctx); self.owned = owned
        self.fed = []                # keys of the tokens the state holds
        self.gen = 0                 # how many of them, at the end of `fed`, the model wrote (the answer of the last request)
        self.cks = []                # [(position, checkpoint)] by increasing position; each is a prefix of `fed`
        self.hot = set()             # positions of the checkpoints a request restarted from: they are thinned last
        self.used = 0.0

    def clear(self):
        self.S.reset(); self.fed = []; self.gen = 0; self.cks = []; self.hot = set()

    def rollback(self, i):
        # checkpoints are taken while prompts are read: what remains is prompt
        pos, blob = self.cks[i]; self.S.load(blob); del self.fed[pos:]; self.gen = 0; del self.cks[i + 1:]; self.hot = {p for p in self.hot if p <= pos} | {pos}

    def plan(self, keys, images=()):
        """Where a prompt would start in this slot: (position, how, checkpoint index, common prefix). how: reuse (the live
        state), checkpoint, fresh. A checkpoint inside an image of the prompt is not used (its features are fed whole)."""
        n = len(keys); l = _lcp(keys, self.fed)
        if self.fed and l == len(self.fed) and n > l and not any(a < l < b for a, b in images): return l, "reuse", None, l
        lim = min(l, n - 1); best = None
        for i, (pos, _) in enumerate(self.cks):
            if pos > lim: break
            if not any(a < pos < b for a, b in images): best = i
        return (self.cks[best][0], "checkpoint", best, l) if best is not None else (0, "fresh", None, l)


class Q4Session:
    def __init__(self, name, state, owned, ctx=0):
        self.name = name; self.owned = owned; self.slots = [Q4Slot("main", state, ctx, owned)]; self.side_failed = False

    @property
    def S(self): return self.slots[0].S

    @property
    def fed(self): return self.slots[0].fed


class Q4Backend:
    kind = "q4"
    structured_text = True           # the server returns the parsed answer (content / reasoning_content), not the raw markup

    def __init__(self, pkg, cache, backend="auto", ctx_size="auto", threads=0, options=None, log=None):
        self.pkg, self.cache, self.backend, self.ctx_size, self.threads = pkg, cache, backend, ctx_size, int(threads)
        self.options = dict(options or {}); self.log = log or (lambda *a: None)
        self.model_id = self.options.get("model_id") or "formic-v2"
        self.eng = None; self.tok = None; self.eos = (); self.load_error = None; self.sessions = 0
        o = self.options
        self.ck_step = max(64, int(o.get("checkpoint_step") or 2048)); self.ck_max = int(o["checkpoints"]) if o.get("checkpoints") is not None else None
        self.fork_min = max(1, int(o.get("fork_min") or 2048)); self.side_ctx = o.get("side_ctx"); self.ck_bytes = 0
        self.current = None          # the request being served (for /health): phase, tokens read, tokens written
        self.counters = dict(reuse=0, checkpoint=0, fresh=0, forks=0, checkpoints_taken=0, tokens_reused=0, tokens_read=0)

    # ------------------------------------------------------------------ lifecycle
    def bind(self):
        if self.eng is not None or self.load_error is not None:
            return
        from ..q4.engine import Q4Engine
        o = self.options
        try:
            self.eng = Q4Engine(self.pkg, self.cache, gpu=self.backend != "cpu", plan=o.get("plan", "auto"), threads=self.threads, ctx=self.ctx_size,
                                mtp=o.get("mtp", True), layers=o.get("layers"), vram_gb=float(o.get("vram_gb", 0.0)), od_gb=float(o.get("od_gb", 0.0)),
                                log=self.log, vision=o.get("vision", True), image_max_pixels=o.get("image_max_pixels"), profile=o.get("profile", "auto"),
                                side_ctx="auto" if self.side_ctx is None else self.side_ctx, min_ctx=int(o.get("min_ctx") or 0), drafter=o.get("drafter"))
        except Exception as ex:
            self.load_error = f"{type(ex).__name__}: {ex}"
            raise
        self.tok = self.eng.tok; self.eos = set(self.tok.stop_ids); self.m = self.eng.m; self.side_ctx = self.eng.side_ctx
        if o.get("auto_tune") and self.eng.gpu and self.eng.profile is None and o.get("profile", "auto") != "off":
            self.log("[no profile for this machine: automatic tuning]"); self.eng.auto_tune(log=self.log)
        self.depth = (int(o["depth"]) if o.get("depth") is not None else self.eng.depth_default) if (self.m.mtp_on or self.eng.drafter is not None) else 0
        # adaptive depth (drafts chained while their joint probability stays above): the profile's, unless a depth is imposed
        self.min_prob = float(o["min_prob"]) if o.get("min_prob") is not None else (self.eng.min_prob_default if o.get("depth") is None else 0.0)

    def _ready(self):
        if self.eng is None:
            raise EngineError(f"Formic V2 did not load: {self.load_error or 'bind() was not called'}", "server_error")

    def close(self):
        if self.eng is not None:
            self.eng.close(); self.eng = None

    # ------------------------------------------------------------------ information
    def ctx(self):
        self._ready(); return self.eng.ctx

    def plan(self):
        if self.eng is None:
            return dict(model="Formic V2 Flash (Qwen4-35B-A3B)", loaded=False, error=self.load_error)
        e = self.eng
        return dict(model="Formic V2 Flash (Qwen4-35B-A3B)", loaded=True, device=getattr(e, "device", "cpu"), placement=e.placement, ctx=e.ctx,
                    max_positions=e.max_positions, ctx_fit=getattr(e, "ctx_fit", None), fit_all=getattr(e, "fit_all", True), reading=(self.m.read_mode() if e.gpu else None), side_ctx=e.side_ctx, vram_per_position_bytes=e.bytes_per_position(), mtp=bool(self.m.mtp_on), depth=self.depth,
                    vision=e.mm is not None, image_max_pixels=e.mm.proc.max_pixels if e.mm else None,
                    load_seconds=round(e.load_s, 1))

    def info(self):
        return dict(kind=self.kind, model_id=self.model_id, sessions=self.sessions, ctx=self.eng.ctx if self.eng else None, side_ctx=self.side_ctx,
                    checkpoint_step=self.ck_step, checkpoints_max=self.ck_max, checkpoint_bytes=self.ck_bytes, prefix_reuse=dict(self.counters), current=self.current)

    def decode(self, ids, skip_special=False):
        return self.tok.decode([int(t) for t in ids], skip_special) if self.tok else ""

    def cancel(self, request_id):
        pass                         # the loops check the request's `cancelled` between passes and between prompt slices

    # ------------------------------------------------------------------ sessions
    def new_session(self, name):
        self._ready()
        owned = self.sessions > 0    # the first session uses the engine's state; each other one has its own (VRAM: ctx positions)
        try:
            st = self.m.new_state(self.eng.ctx) if owned else self.eng.S
        except RuntimeError as ex:
            raise EngineError(f"session {name!r}: no memory for another state of {self.eng.ctx} positions ({ex})", "server_error")
        self.sessions += 1
        sess = Q4Session(name, st, owned, self.eng.ctx); self._sessions = getattr(self, "_sessions", []) + [sess]
        return sess

    def release_session(self, sess):
        for sl in sess.slots:
            if sl.owned:
                sl.S.close()
        if sess in getattr(self, "_sessions", []): self._sessions.remove(sess)
        self.sessions = max(0, self.sessions - 1)

    def reset(self, sess=None):
        if sess is not None:
            for sl in sess.slots:
                sl.clear()

    # ------------------------------------------------------------------ checkpoints and slots
    def _side(self, sess):
        """the side slot of a session (created at its first use; None when the server has none or the device has no room)"""
        if len(sess.slots) > 1: return sess.slots[1]
        if not self.side_ctx or sess.side_failed: return None
        try:
            st = self.m.new_state(int(self.side_ctx)); st.set_read_block(64)       # half the block buffers of the main state
            sess.slots.append(Q4Slot("side", st, self.side_ctx, True))
        except RuntimeError as ex:
            sess.side_failed = True; self.log(f"[prefix] no second slot: {ex}"); return None
        return sess.slots[1]

    def _checkpoint(self, slot):
        """checkpoint of a slot at its current position (kept sorted; the same position is not taken twice)"""
        pos = len(slot.fed)
        if pos < 16 or (slot.cks and slot.cks[-1][0] >= pos): return
        blob = slot.S.checkpoint(); slot.cks.append((pos, blob)); self.ck_bytes = int(blob.nbytes); self.counters["checkpoints_taken"] += 1
        if self.ck_max is None:                                   # a quarter of the free memory, 8 to 48 checkpoints
            self.ck_max = int(max(8, min(48, 0.25 * self.eng.free_ram() / max(1, self.ck_bytes))))
        self._thin()

    def _thin(self, keep_recent=6):
        """Over the budget: drop, in the slot that has the most, the checkpoint whose neighbours are the closest (the coverage
        stays even); the last `keep_recent` of a slot are kept while older ones remain (edits come near the end), and those a
        request already restarted from go last (the end of a system prompt shared by every conversation is one of them)."""
        slots = [sl for se in getattr(self, "_sessions", []) for sl in se.slots]
        while sum(len({id(b) for _, b in sl.cks}) for sl in slots) > max(2, self.ck_max or 2):
            sl = max(slots, key=lambda x: len(x.cks)); n = len(sl.cks)
            if n <= 1: break
            hi = max(1, n - keep_recent); cand = [i for i in range(0, hi) if sl.cks[i][0] not in sl.hot] or list(range(0, hi))
            gap = lambda i: (sl.cks[i + 1][0] if i + 1 < n else sl.cks[i][0]) - (sl.cks[i - 1][0] if i > 0 else 0)
            del sl.cks[min(cand, key=gap)]

    def _place(self, sess, keys, images, need=None):
        """Choose the slot of a request and bring its state to the point the prompt is read from. Returns (slot, how, common
        prefix with what the slot held). See the module docstring. need: the tokens the request asks to write (max_tokens),
        None when it sets no limit."""
        n = len(keys); main = sess.slots[0]; head = lambda sl: 0 if sl is main else min(4096, sl.ctx // 4)
        # the side slot only when the answer fits in it as asked: an explicit max_tokens, else half of the slot (a request
        # without a limit expects the context: it would otherwise be cut without notice at the end of the smaller slot)
        room = lambda sl: 0 if sl is main else max(head(sl), need if need is not None else sl.ctx // 2)
        fits = lambda sl: n + 2 + room(sl) <= sl.ctx
        plans = {sl.name: (sl, sl.plan(keys, images)) for sl in sess.slots}
        src, (pos, how, ck, l) = max(plans.values(), key=lambda v: (v[1][0], v[1][1] == "reuse", v[0] is main))
        dst = src
        if src is main:
            # tokens of the main conversation this request would discard -- its history only: the last answer, which the
            # harness sends back rewritten (without the reasoning), is the same conversation going on, not another one
            lost = (len(main.fed) - main.gen) - pos
            if lost >= self.fork_min and how != "reuse":
                side = self._side(sess)
                if side is not None and fits(side): dst = side
        elif not fits(src):
            dst = main                                            # the side conversation outgrew its slot: it moves to the main one
        if dst is src:
            if how == "checkpoint": src.rollback(ck)
            elif how == "fresh": src.clear()
            return dst, how, l
        # fork: the shared prefix goes from src to dst without being read (needs a checkpoint of src at that position)
        if how == "reuse":                                        # the live state has no checkpoint: fall back on the last one before it
            pos, how, ck, l = self._ck_plan(src, keys, images)
        if how == "checkpoint":
            try:
                dst.S.fork_from(src.S, pos, src.cks[ck][1])
            except RuntimeError as ex:
                self.log(f"[prefix] copy to the {dst.name} slot failed ({ex}): request served in the {src.name} slot")
                if dst is not main: sess.side_failed = True; sess.slots.remove(dst); dst.S.close()
                if not (n + 2 <= src.ctx): raise
                src.rollback(ck); return src, "checkpoint", l
            dst.fed = list(src.fed[:pos]); dst.gen = 0; dst.cks = [c for c in src.cks if c[0] <= pos]; dst.hot = {pos}; src.hot.add(pos); self.counters["forks"] += 1
            return dst, "fork", l
        dst.clear()
        return dst, "fresh", l

    @staticmethod
    def _ck_plan(slot, keys, images):
        n = len(keys); l = _lcp(keys, slot.fed); lim = min(l, n - 1); best = None
        for i, (pos, _) in enumerate(slot.cks):
            if pos > lim: break
            if not any(a < pos < b for a, b in images): best = i
        return (slot.cks[best][0], "checkpoint", best, l) if best is not None else (0, "fresh", None, l)

    def save_state(self, sess, batch=False):
        raise EngineError("state handles are not available for Formic V2 (the conversation prefix is reused automatically)")

    def load_state(self, sess, h):
        raise EngineError("state handles are not available for Formic V2")

    # ------------------------------------------------------------------ request -> prompt
    def effort(self, req):
        kw = {}
        r = req.reasoning
        if isinstance(r, dict):
            r = r.get("effort")
        if r is not None:
            e = EFFORTS.get(str(r).lower())
            if e is None:
                raise EngineError(f"reasoning {r!r}: Formic V2 offers off, low, high, xhigh")
            kw["reasoning_effort"] = e
        for k, v in (req.template_kwargs or {}).items():
            if k == "reasoning_effort" and v is not None:
                e = EFFORTS.get(str(v).lower())
                if e is None:
                    raise EngineError(f"reasoning_effort {v!r}: Formic V2 offers off, low, high, xhigh")
                kw["reasoning_effort"] = e; kw.pop("enable_thinking", None)
            elif k == "enable_thinking" and v is not None:
                if not v:
                    kw.pop("reasoning_effort", None)
                kw["enable_thinking"] = bool(v)
            elif k == "preserve_thinking":
                kw["preserve_thinking"] = bool(v)
        return kw

    def render(self, req):
        """-> formic.q4.multimodal.Prompt (ids, keys, positions and images)"""
        from ..q4.multimodal import Prompt, InputError
        if req.prompt_ids is not None:
            ids = [int(t) for t in req.prompt_ids]; return Prompt(ids, list(ids))
        tools = None if req.tool_choice == "none" else req.tools
        try:
            pr = self.eng.prompt(req.messages, tools=tools, **self.effort(req))
        except EngineError:
            raise
        except InputError as ex:
            raise EngineError(str(ex))
        except NotImplementedError as ex:
            raise EngineError(f"messages: {ex}")
        except (ValueError, KeyError, TypeError) as ex:
            raise EngineError(f"messages: {ex}")
        if pr.multimodal and self.eng.mm is None:
            raise EngineError("images: the vision tower is not loaded on this server")
        return pr

    def check(self, req):
        s = req.sampling
        if s.processor_active():
            raise EngineError("repetition / presence / frequency penalties, logit_bias and token lists are not available for Formic V2 yet")
        if s.logprobs:
            raise EngineError("logprobs are not available for Formic V2 yet")
        rf = req.response_format
        if rf and (rf.get("type") if isinstance(rf, dict) else rf) not in (None, "text"):
            raise EngineError("response_format json_object / json_schema is not available for Formic V2 yet")
        if req.constrain_tools:
            raise EngineError("constrain_tools is not available for Formic V2 yet")
        if req.speculation not in ("auto", "off", "mtp"):
            raise EngineError(f"speculation {req.speculation!r}: Formic V2 offers off and mtp")
        ok = ("text", "image_url", "input_image", "image", "file", "input_file", "document")
        for m in req.messages or []:
            c = m.get("content") if isinstance(m, dict) else None
            for p in (c if isinstance(c, list) else []):
                if isinstance(p, dict) and p.get("type") not in ok:
                    raise EngineError(f"content part {p.get('type')!r}: Formic V2 reads text, images and documents (PDF, .docx, text files)")

    def sampling(self, req):
        s = req.sampling; g = self.eng.gen_cfg
        temp = float(g.get("temperature", 1.0)) if s.temperature is None else float(s.temperature)
        if s.greedy or temp <= 0:
            return dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0)
        return dict(temperature=temp, top_p=float(g.get("top_p", 1.0)) if s.top_p is None else float(s.top_p),
                    top_k=int(g.get("top_k", 0)) if s.top_k is None else int(s.top_k), min_p=float(s.min_p or 0.0))

    # ------------------------------------------------------------------ generation
    def generate(self, req, sess, on_events, cancelled):
        from ..q4.engine import run_generation, feed_prompt
        self._ready(); self.check(req)
        pr = self.render(req); ids = pr.ids; keys = pr.keys; n = len(ids)
        if n < 1:
            raise EngineError("empty prompt")
        if n + 2 > self.eng.ctx:
            raise EngineError(f"the prompt has {n} tokens and the context {self.eng.ctx}: start the server with a larger --ctx (the model "
                              f"goes up to {self.eng.max_positions})", code="context_length_exceeded")
        t0 = time.perf_counter(); images = [(im["start"], im["start"] + im["n"]) for im in (pr.images or [])] if pr.multimodal else []
        req_max = int(req.max_tokens); need = req_max if req_max < self.eng.ctx else None    # None: no limit (up to the context)
        try:
            slot, how, common = self._place(sess, keys, images, need)
        except RuntimeError as ex:
            self.reset(sess); raise EngineError(str(ex), "server_error")
        slot.gen = 0                                       # what the slot holds is now the prompt of this request
        S = slot.S; ctx = slot.ctx; slot.used = time.time(); reused = len(slot.fed)
        max_new = max(1, min(int(req.max_tokens), ctx - n - 2))
        parser = Q4Output(self.tok, ids, req.stop, None if req.tool_choice == "none" else req.tools)
        self.counters[how if how in self.counters else "checkpoint"] += 1; self.counters["tokens_reused"] += reused; self.counters["tokens_read"] += n - reused
        stop_ids = set(self.tok.stop_ids) | {int(t) for t in (req.stop_token_ids or [])}
        samp = self.sampling(req); depth = 0 if req.speculation == "off" else self.depth
        seed = req.sampling.seed if req.sampling.seed is not None else int.from_bytes(os.urandom(4), "little")
        vis0 = self.eng.mm.vision_s if self.eng.mm else 0.0; nvis = 0
        cur = self.current = dict(request=getattr(req, "request_id", None), phase="reading", prompt_tokens=n, cache=reused, processed=0, generated=0, slot=slot.name,
                                  mode=how, started=time.time())

        def progress(force=False):
            cur["processed"] = len(slot.fed) - reused; now = time.perf_counter()
            if force or now - progress.t >= 1.0:
                progress.t = now
                on_events([dict(kind="progress", data=dict(total=n, cache=reused, processed=cur["processed"], time_ms=int(1e3 * (now - t0))))])
        progress.t = t0
        try:
            if pr.multimodal:                              # 3D positions and visual features of the part about to be read
                from ..q4.multimodal import InputError
                try:
                    cur["phase"] = "images"; nvis = self.eng.mm.arm(S, pr, len(slot.fed)); cur["phase"] = "reading"
                except InputError as ex:
                    raise EngineError(str(ex))
            # ---- the prompt but its last token, by slices (a long prompt can be cancelled on the way), a checkpoint at every
            # multiple of the step (never inside an image), then one at the end of the prompt
            end = n - 1; step = self.ck_step; mtp = self.m.mtp_on
            try: sl = max(512, int(self.m.read_mode().get("block") or 0))       # slices of whole reading blocks
            except Exception: sl = 512
            if end - reused > 256: progress(True)
            while len(slot.fed) < end and not cancelled():
                p0 = len(slot.fed); p1 = min(end, p0 + sl, (p0 // step + 1) * step)
                S.feed(ids[p0:p1], ids[p1] if mtp else -1); slot.fed += keys[p0:p1]
                if p1 % step == 0 and p1 < end and not any(a < p1 < b for a, b in images): self._checkpoint(slot)
                progress()
            if len(slot.fed) < end:                        # cancelled while reading the prompt: the state holds what was fed
                self._checkpoint(slot)
                st = dict(prompt_tokens=n, prefix_reused=reused, prefix_mode=how, prefix_common=common, slot=slot.name, prefill_tokens=len(slot.fed) - reused,
                          prefill_s=time.perf_counter() - t0, generated=0, gen_s=0.0, decode_tok_s=0.0, prompt_ids=ids)
                self.current = None
                return [], st, "cancelled", parser
            self._checkpoint(slot)
            if end - reused > 256: progress(True)
            cur["phase"] = "writing"
            # ---- generation from the last prompt token

            def on_token(t):
                cur["generated"] += 1
                on_events([dict(kind="token", token_ids=[int(t)])] + parser.feed(t))
            self.m.set_spec(min_prob=self.min_prob if depth else 0.0)
            out, stt, fed = run_generation(self.m, S, [ids[-1]], max_new, samp["temperature"], samp["top_p"], samp["top_k"], samp["min_p"], seed, depth,
                                           stop_ids, on_token, cancel=lambda: parser.stopped or cancelled(), draft_min_prob=self.min_prob if depth else 0.0,
                                           drafter=self.eng.drafter)
            slot.fed = list(keys) + fed                  # the prompt (keys), then the generated tokens fed during the generation
            slot.gen = len(fed)
        except RuntimeError as ex:
            if slot is not sess.slots[0]:
                # the side slot failed (on a card the experts fill, its buffers may not fit: "q4 alloc (VRAM)"): it is given up
                # for the session, so the next requests are served in the main slot instead of failing the same way every time
                sess.side_failed = True; sess.slots.remove(slot); self.log(f"[prefix] second slot given up: {ex}")
                try:
                    slot.S.close()
                except Exception:
                    pass
            else:
                try:
                    slot.clear()
                except Exception:
                    slot.fed = []; slot.cks = []; slot.hot = set()
            self.current = None
            raise EngineError(str(ex), "server_error")
        except BaseException:
            self.current = None
            raise
        self.current = None
        ev = parser.finish()
        if ev:
            on_events(ev)
        if parser.stopped:
            finish = "stop"
        elif cancelled():
            finish = "cancelled"
        elif out and out[-1] in stop_ids:
            finish = "tool_calls" if parser.calls else "stop"
        else:
            finish = "length"
        prefill_s = time.perf_counter() - t0 - stt["decode_s"]
        st = dict(prompt_tokens=len(ids), prefix_reused=reused, prefix_mode=how, prefix_common=common, slot=slot.name, checkpoints=len(slot.cks),
                  prefill_tokens=len(ids) - reused, prefill_s=prefill_s, ttft_s=prefill_s,
                  generated=len(out), gen_s=stt["decode_s"], decode_tok_s=stt["decode_tok_s"],
                  speculation=dict(mode="mtp" if depth else "off", depth=depth, passes=stt["passes"], drafted=stt["drafted"], accepted=stt["accepted"],
                                   tokens_per_pass=round(stt["tokens_per_pass"], 3)),
                  sampling=dict(samp, seed=seed), prompt_ids=ids)
        if pr.multimodal:
            st["images"] = dict(count=len(pr.images), visual_tokens=sum(im["n"] for im in pr.images), read_now=nvis,
                                vision_s=round((self.eng.mm.vision_s - vis0), 3))
        return out, st, finish, parser
