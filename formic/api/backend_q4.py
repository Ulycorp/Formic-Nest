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
More conversations than states (option `slots`: N states, the main one and N - 1 side states of `slot_ctx` positions; default:
the main state and one side state as above). A conversation that has to give its state to another one is PARKED: its whole
state (fm_q4_state_park: recurrent states and the caches of every position, about 27 KB per position + 67 MB) goes to host
memory, with its tokens and checkpoints, instead of being thrown away. A later request that continues it further than any
state does is served after putting it back into a state (fm_q4_state_unpark: a fraction of a second for 32 768 positions,
where reading them again took minutes); the answer is the one the conversation would have had in its own state, bit for bit.
Parked conversations are kept within `park_gb` of host memory (default: a quarter of the free memory at load, at most 32 GB;
0 = no parking), the least recently used first out -- to the directory `park_dir` when one is given (within `park_disk_gb`),
else forgotten (they are then read again from the start, as before).

Images and documents (formic/q4/multimodal.py): image parts (OpenAI image_url with a data: URL), file parts (PDF: text of each
page, pages without text read as images; Word .docx; text files). The prefix of a conversation is compared on keys in which
every image token carries the identity of its image, so a new image never reuses the state of another one.

Reasoning (formic/q4/think.py): the reasoning of an answer is closed when it goes in circles, and before the limit of the request
while there is room left to answer; a healthy one is not changed. The reasoning of an earlier turn that did loop goes back in the
prompt without its repetitions.

Not served yet for this model (the request is refused with a clear message): logprobs, repetition / presence / frequency
penalties, logit_bias, allowed / banned token lists, response_format json_object / json_schema, constrain_tools, video, audio."""
import os, sys, time, tempfile, threading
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
        self.busy = False            # a request is being served in it (parallel agents: never chosen by another request then)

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


class Q4Parked:
    """A conversation that gave its decoding state to another one: its whole state (fm_q4_state_park) in host memory, or in a
    file of the parking directory, with what its slot knew (tokens, checkpoints). Q4Slot.plan works on it unchanged."""

    def __init__(self, slot, blob):
        self.name = slot.name; self.fed = list(slot.fed); self.gen = slot.gen; self.cks = list(slot.cks); self.hot = set(slot.hot)
        self.used = slot.used or time.time(); self.blob = blob; self.path = None; self.nbytes = int(blob.nbytes); self.pos = len(self.fed); self.dtype = blob.dtype

    plan = Q4Slot.plan

    def data(self):
        if self.blob is not None: return self.blob
        if self.path is None: raise RuntimeError("it is no longer kept")
        import numpy as np
        return np.fromfile(self.path, self.dtype)

    def spill(self, d):
        """to the parking directory (the host copy is freed)"""
        os.makedirs(d, exist_ok=True); fd, path = tempfile.mkstemp(prefix="formic_park_", suffix=".bin", dir=d); os.close(fd)
        self.blob.tofile(path); self.path = path; self.blob = None

    def forget(self):
        if self.path:
            try: os.remove(self.path)
            except OSError: pass
        self.blob = None; self.path = None


class Q4Session:
    def __init__(self, name, state, owned, ctx=0):
        self.name = name; self.owned = owned; self.slots = [Q4Slot("main", state, ctx, owned)]; self.side_failed = False
        self.parked = []             # Q4Parked: conversations waiting in host memory (or on disk) for a state

    @property
    def S(self): return self.slots[0].S

    @property
    def fed(self): return self.slots[0].fed


class _NoSlot(Exception):
    """every decoding state that could take the request serves another one (parallel agents): the request waits"""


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
        sl = o.get("slots"); self.slots_max = None if sl in (None, "", "auto") else max(1, int(sl))    # None: the main state + one side state
        self.slot_ctx = o.get("slot_ctx")                                                        # positions of each side state (None: side_ctx)
        pg = o.get("park_gb"); self.park_budget = None if pg in (None, "", "auto") else max(0.0, float(pg)) * 1e9   # None: from the free memory at load
        self.park_dir = o.get("park_dir") or None; self.park_disk = max(0.0, float(o.get("park_disk_gb") if o.get("park_disk_gb") is not None else 64)) * 1e9
        self.park_min = max(1, int(o.get("park_min") or 512))                                    # shorter conversations are cheaper to read again
        self.parked_bytes = 0; self.parked_disk_bytes = 0
        self._coming = None          # the parked conversation about to come back into a state (see _park_budget)
        self.park_pool = []          # host buffers of conversations put back into a state, reused by the next parkings (pages already touched)
        # parallel agents: requests served at once, each in its own decoding state on its own CUDA stream (one copy of the weights).
        # parallel "auto" (default): as many as the states (--slots) when every expert is on the card and no drafter is used; "off": 1.
        self.parallel_opt = str(o.get("parallel", "auto") or "auto").lower(); self.parallel = 1
        g = o.get("think_guard"); g = os.environ.get("FORMIC_THINK_GUARD", "on") if g in (None, "") else g
        self.think_guard = str(g).strip().lower() not in ("off", "0", "no", "false"); self._closing = None
        self.think_budget = None if o.get("think_budget") is None else max(0, int(o["think_budget"]))       # None: AGENT_BUDGET with tools, else none
        self._mu = threading.Condition(threading.RLock())     # slots, parking, checkpoints and counters: taken briefly by each request
        self._vmu = threading.Lock()                          # the vision tower (images): one request at a time
        self.group = None            # several requests answered by group passes (group_server)
        self.currents = {}           # requests being served (for /health)
        self.current = None          # the request being served (for /health): phase, tokens read, tokens written
        self.counters = dict(reuse=0, checkpoint=0, fresh=0, forks=0, checkpoints_taken=0, tokens_reused=0, tokens_read=0, unpark=0,
                             parks=0, unparks=0, reasonings_closed=0, reasonings_cleaned=0, park_failures=0, parked_forgotten=0, parked_spilled=0, tokens_unparked=0)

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
                                side_ctx=self._side_ctx_opt(), min_ctx=int(o.get("min_ctx") or 0), drafter=o.get("drafter"), experts=o.get("experts"),
                                side_n=max(1, (self.slots_max or 2) - 1), side_keep=(self.slots_max or 0) > 1)
        except Exception as ex:
            self.load_error = str(ex) if isinstance(ex, RuntimeError) and str(ex) else f"{type(ex).__name__}: {ex}"
            raise
        self.tok = self.eng.tok; self.eos = set(self.tok.stop_ids); self.m = self.eng.m; self.side_ctx = self.eng.side_ctx
        from ..q4.native import Q4State
        if (self.slots_max or 0) > 1 and not self.side_ctx:
            self.log(f"[{self.slots_max} decoding states asked, but the context leaves no positions for the side states: one state "
                     f"(give --slot-ctx, or a smaller --ctx)]")
        if not Q4State.can_park(): self.park_budget = 0.0
        elif self.park_budget is None: self.park_budget = min(32e9, 0.25 * self.eng.free_ram())
        if self.park_budget: self.log(f"[parking: up to {self.park_budget / 1e9:.1f} GB of host memory for the conversations waiting for a state"
                                      + (f", then {self.park_dir}" if self.park_dir else "") + "]")
        if o.get("auto_tune") and self.eng.gpu and self.eng.profile is None and o.get("profile", "auto") != "off":
            self.log("[no profile for this machine: automatic tuning]"); self.eng.auto_tune(log=self.log)
        self.depth = (int(o["depth"]) if o.get("depth") is not None else self.eng.depth_default) if (self.m.mtp_on or self.eng.drafter is not None) else 0
        # adaptive depth (drafts chained while their joint probability stays above): the profile's, unless a depth is imposed
        self.min_prob = float(o["min_prob"]) if o.get("min_prob") is not None else (self.eng.min_prob_default if o.get("depth") is None else 0.0)
        self.m.set_spec(min_prob=self.min_prob if self.depth else 0.0)
        self.parallel = 1
        if self.parallel_opt not in ("off", "0", "1", "false", "no") and self.eng.gpu and self.eng.drafter is None and self.max_slots() > 1 and hasattr(self.eng.S, "bind_thread"):
            try:
                self.eng.S.bind_thread(True); self.eng.S.bind_thread(False)
                want = self.max_slots() if self.parallel_opt in ("auto", "on", "true", "yes") else max(1, int(self.parallel_opt))
                self.parallel = max(1, min(want, self.max_slots()))
            except (RuntimeError, ValueError) as ex:
                self.log(f"[parallel agents off: {ex}]")
        if self.parallel > 1: self.log(f"[parallel agents: up to {self.parallel} requests decoded at once, one per decoding state]")

    def group_server(self, engine):
        """Several requests answered by one thread, in group passes (formic/api/q4_multi.py): on a card that does not hold every
        expert, unless --parallel off. None when it does not apply (every expert on the card: one stream per request, above)."""
        if self.parallel_opt in ("off", "0", "1", "false", "no") or self.eng is None or not self.eng.gpu or self.parallel > 1 or not self.options.get("group"): return None
        from .q4_multi import Q4Batcher
        n = int(self.parallel_opt) if self.parallel_opt.isdigit() else None; o = self.options
        self.group = Q4Batcher(engine, self, max_writers=n, min_speed=float(o.get("min_speed") or 25.0), patience=float(o.get("patience") or 8.0), share=float(o.get("write_share") or 0.5))
        return self.group

    def thread_init(self):
        """a new worker thread of the engine: make the CUDA context current on it (parallel agents)"""
        if self.eng is not None and self.eng.gpu and hasattr(self.eng.S, "bind_thread"):
            try: self.eng.S.bind_thread(False)
            except RuntimeError: pass

    def _side_ctx_opt(self):
        """side_ctx for the engine: slots=1 has no side state; slot_ctx (or side_ctx) sizes the side states; else auto"""
        if self.slots_max == 1: return 0
        v = self.slot_ctx if self.slot_ctx not in (None, "", "auto") else self.side_ctx
        return "auto" if v in (None, "", "auto") else int(v)

    def max_slots(self):
        return self.slots_max if self.slots_max is not None else (2 if self.side_ctx else 1)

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
                    max_positions=e.max_positions, ctx_fit=getattr(e, "ctx_fit", None), note=getattr(e, "note", None), fit_all=getattr(e, "fit_all", True), reading=(self.m.read_mode() if e.gpu else None), side_ctx=e.side_ctx, vram_per_position_bytes=e.bytes_per_position(), mtp=bool(self.m.mtp_on), depth=self.depth,
                    vision=e.mm is not None, image_max_pixels=e.mm.proc.max_pixels if e.mm else None,
                    load_seconds=round(e.load_s, 1))

    def info(self):
        parked = [p for se in getattr(self, "_sessions", []) for p in se.parked]
        return dict(kind=self.kind, model_id=self.model_id, sessions=self.sessions, ctx=self.eng.ctx if self.eng else None, side_ctx=self.side_ctx,
                    slots=self.max_slots() if self.eng else self.slots_max,
                    checkpoint_step=self.ck_step, checkpoints_max=self.ck_max, checkpoint_bytes=self.ck_bytes, prefix_reuse=dict(self.counters), current=self.current,
                    group=self.group.info() if self.group is not None and self.group.G is not None else None,
                    parallel=self.parallel, requests_now=[dict(v) for v in list(self.currents.values())],
                    parking=dict(budget_bytes=self.park_budget, host_bytes=self.parked_bytes, disk_bytes=self.parked_disk_bytes, directory=self.park_dir,
                                 conversations=len(parked), on_disk=sum(1 for p in parked if p.path)))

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
        for p in list(sess.parked): self._forget(sess, p)
        for sl in sess.slots:
            if sl.owned:
                sl.S.close()
        if sess in getattr(self, "_sessions", []): self._sessions.remove(sess)
        self.sessions = max(0, self.sessions - 1)

    def reset(self, sess=None):
        if sess is not None:
            for p in list(sess.parked): self._forget(sess, p)
            for sl in sess.slots:
                sl.clear()

    # ------------------------------------------------------------------ checkpoints and slots
    def _new_slot(self, sess):
        """one more side state for the session (up to max_slots; None when the server has none or the device has no room)"""
        if len(sess.slots) >= self.max_slots() or not self.side_ctx or sess.side_failed: return None
        try:
            st = self.m.new_state(int(self.side_ctx)); st.set_read_block(self._side_read_block())
            sl = Q4Slot("side" if len(sess.slots) == 1 else f"side{len(sess.slots)}", st, self.side_ctx, True); sess.slots.append(sl)
        except RuntimeError as ex:
            sess.side_failed = True; self.log(f"[prefix] no more decoding states ({len(sess.slots)}): {ex}"); return None
        return sl

    def _side_read_block(self):
        """Rows per prompt-reading block of a side state: 64 (half the block buffers of the main state on CUDA). On an Apple GPU
        blocks of 64 rows leave the matrix units of the fast reading: a second conversation was read at 28 tokens/s on an M5 Max
        (main state: 3 100). There, 2 048 rows (3 070 tokens/s, 5.0 GB of block buffers) or 1 024 (2 780 tokens/s, 4.5 GB) when the
        GPU has the room for them and 2 GB more, else 64 as before. FORMIC_SIDE_READ_BLOCK sets the rows."""
        env = os.environ.get("FORMIC_SIDE_READ_BLOCK")
        if env: return max(0, int(env))
        if sys.platform != "darwin" or not self.eng.gpu: return 64
        try:
            rm = self.m.read_mode(); free = float(self.m.gpu_card()[3])
            if not rm.get("metal_products"): return 64
            for rows, need in ((2048, 5.0e9), (1024, 4.5e9)):
                if free >= need + 2.0e9: return min(rows, int(rm.get("block") or rows))
        except Exception: pass
        return 64

    def _side(self, sess):
        """the side slot of a session (created at its first use; None when the server has none or the device has no room)"""
        return sess.slots[1] if len(sess.slots) > 1 else self._new_slot(sess)

    # ------------------------------------------------------------------ parking (more conversations than states)
    def _park(self, sess, slot):
        """Keep the conversation a slot holds, whole, in host memory before the slot is given to another one. False when it is
        not kept (parking off, too short to be worth it, no memory): the slot is then overwritten as before."""
        if not self.park_budget or len(slot.fed) < self.park_min: return False
        try:
            if slot.S.pos != len(slot.fed): return False           # what the slot says it holds is not what the state holds
            if slot.S.park_bytes() > max(self.park_budget, self.park_disk if self.park_dir else 0.0): return False
            blob = slot.S.park(self._pool_take(slot.S.park_bytes()))
        except (RuntimeError, MemoryError) as ex:
            self.counters["park_failures"] += 1; self.log(f"[parking] the {slot.name} conversation was not kept: {ex}"); return False
        for q in list(sess.parked):                                # an older copy of the same conversation (a prefix of it) goes
            if q is not self._coming and q.pos <= len(slot.fed) and _lcp(q.fed, slot.fed) == q.pos: self._forget(sess, q)
        p = Q4Parked(slot, blob); sess.parked.append(p); self.parked_bytes += p.nbytes; self.counters["parks"] += 1
        self._park_budget(keep=p)
        return True

    def _pool_take(self, n):
        """the smallest reusable parking buffer of at least n bytes (taken out of the pool), else None"""
        pool = getattr(self, "park_pool", None)
        if not pool: return None
        fit = [b for b in pool if b.size >= n]
        if not fit: return None
        b = min(fit, key=lambda x: x.size)
        pool[:] = [x for x in pool if x is not b]                 # by identity: list.remove compares numpy arrays element by element
        return b

    def _pool_put(self, blob):
        """keep the buffer of a conversation put back into a state for the next parking (at most 3, the largest kept)"""
        pool = getattr(self, "park_pool", None)
        if pool is None or blob is None: return
        b = blob.base if getattr(blob, "base", None) is not None and getattr(blob.base, "size", 0) >= blob.size else blob
        if not hasattr(b, "size"): return
        pool.append(b); pool.sort(key=lambda x: -x.size); del pool[3:]

    def _forget(self, sess, p):
        if p in sess.parked: sess.parked.remove(p)
        if p.path: self.parked_disk_bytes -= p.nbytes
        elif p.blob is not None: self.parked_bytes -= p.nbytes
        p.forget()

    def _park_budget(self, keep=None):
        """The least recently used parked conversations leave the host memory: to the parking directory, else forgotten. The one
        about to come back into a state (_coming) is neither counted nor touched: its memory is free a moment later. (0.5.8 could
        forget it here, to make room for the conversation it replaces: "'Q4Parked' object has no attribute 'dtype'".)"""
        co = self._coming; held = lambda: co.nbytes if co is not None and co.blob is not None else 0
        allp = lambda: [(se, q) for se in getattr(self, "_sessions", []) for q in se.parked]
        while self.parked_bytes - held() > self.park_budget:
            ram = [(se, q) for se, q in allp() if q.blob is not None and q is not keep and q is not co] or [(se, q) for se, q in allp() if q.blob is not None and q is not co]
            if not ram: break
            se, q = min(ram, key=lambda v: v[1].used)
            if self.park_dir and q.nbytes <= self.park_disk:
                while self.parked_disk_bytes + q.nbytes > self.park_disk:
                    disk = [(s2, q2) for s2, q2 in allp() if q2.path and q2 is not co]
                    if not disk: break
                    s2, q2 = min(disk, key=lambda v: v[1].used); self._forget(s2, q2); self.counters["parked_forgotten"] += 1
                try:
                    q.spill(self.park_dir); self.parked_bytes -= q.nbytes; self.parked_disk_bytes += q.nbytes; self.counters["parked_spilled"] += 1; continue
                except OSError as ex:
                    self.log(f"[parking] cannot write to {self.park_dir}: {ex}")
            self._forget(se, q); self.counters["parked_forgotten"] += 1

    def _take(self, sess, slot):
        """the slot is about to be given to another conversation: the one it holds is parked (or lost, as before)"""
        if slot.fed: self._park(sess, slot)

    def _unpark(self, sess, p, dst):
        """put a parked conversation back into the slot dst (whose own conversation was taken care of)"""
        dst.S.unpark(p.data())
        dst.fed = p.fed; dst.gen = p.gen; dst.cks = p.cks; dst.hot = p.hot; dst.used = time.time()
        if p.blob is not None: self._pool_put(p.blob)
        self._forget(sess, p); self.counters["unparks"] += 1; self.counters["tokens_unparked"] += len(dst.fed)

    def _best_parked(self, sess, keys, images, pos, how):
        """the parked conversation that the prompt continues further than the states do (by more than a few hundred tokens)"""
        best = None; bp = (pos + 256, False)
        for q in sess.parked:
            qp, qh, _, _ = q.plan(keys, images)
            if (qp, qh == "reuse") > bp: best, bp = q, (qp, qh == "reuse")
        return best

    def _spare(self, sess, fits, hold=0, exclude=None, main_ok=False):
        """A slot for a conversation that leaves its state, or comes back from parking: an empty side slot, a new one, the least
        recently used side slot (its conversation parked), and with main_ok the main one last. fits(slot): the request fits;
        hold: positions the conversation already has."""
        main = sess.slots[0]; ok = lambda sl: sl is not exclude and not sl.busy and fits(sl) and hold + 2 <= sl.ctx
        side = [sl for sl in sess.slots[1:] if ok(sl)]
        for sl in side:
            if not sl.fed: return sl
        new = self._new_slot(sess)
        if new is not None and ok(new): return new
        if side: sl = min(side, key=lambda x: x.used); self._take(sess, sl); return sl
        if main_ok and ok(main): self._take(sess, main); return main
        return None

    def _far_slice(self, block):
        """Experts cached from host memory: tokens given to the core at once while a long prompt is read (0: a block at a time).
        The core reads such a slice layer by layer, so an expert crosses the bus once per slice instead of once per block.
        Measured on an RTX 3060 (PCIe 3.0, context of 131 072, 16 384 tokens of code, 2026-12-24): slices of 1 024 tokens 476
        tokens/s, 2 048 822, 4 096 884, 8 192 902."""
        try:
            if not self.eng.gpu or not self.m.xc_stats().get("slots"): return 0
            return max(block, min(4096, int(self.m.read_mode().get("layers") or 0)))
        except Exception: return 0

    def _no_checkpoint(self, ex, what="restart point not kept, the answer goes on"):
        """The host has no memory left for a restart point: it only spares reading again later, so the request goes on without it
        (0.5.8 failed the request, and every new conversation after it, until memory came back)."""
        self.counters["checkpoints_refused"] = self.counters.get("checkpoints_refused", 0) + 1
        if time.time() - getattr(self, "_no_ck_t", 0.0) > 60:
            self._no_ck_t = time.time(); self.log(f"[host memory is full: {what} ({ex})]")

    def _checkpoint(self, slot):
        """checkpoint of a slot at its current position (kept sorted; the same position is not taken twice)"""
        pos = len(slot.fed)
        if pos < 16 or (slot.cks and slot.cks[-1][0] >= pos): return
        try: blob = slot.S.checkpoint()                           # the slot's own state (its stream): outside the lock
        except MemoryError as ex: self._no_checkpoint(ex); return   # the answer does not depend on it
        with self._mu:
            slot.cks.append((pos, blob)); self.ck_bytes = int(blob.nbytes); self.counters["checkpoints_taken"] += 1
            if self.ck_max is None:                               # a quarter of the free memory, 8 to 48 checkpoints
                self.ck_max = int(max(8, min(48, 0.25 * self.eng.free_ram() / max(1, self.ck_bytes))))
            self._thin()

    def _thin(self, keep_recent=6):
        """Over the budget: drop, in the slot that has the most, the checkpoint whose neighbours are the closest (the coverage
        stays even); the last `keep_recent` of a slot are kept while older ones remain (edits come near the end), and those a
        request already restarted from go last (the end of a system prompt shared by every conversation is one of them)."""
        slots = [sl for se in getattr(self, "_sessions", []) for sl in list(se.slots) + list(se.parked)]       # parked conversations keep theirs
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
        # a side slot only when the answer fits in it as asked: an explicit max_tokens, else half of the slot (a request
        # without a limit expects the context: it would otherwise be cut without notice at the end of the smaller slot)
        room = lambda sl: 0 if sl is main else max(head(sl), need if need is not None else sl.ctx // 2)
        fits = lambda sl: n + 2 + room(sl) <= sl.ctx
        free = lambda: [sl for sl in sess.slots if not sl.busy]
        if not free() and self._new_slot(sess) is None: raise _NoSlot()
        best = lambda: max(((sl, sl.plan(keys, images)) for sl in free()), key=lambda v: (v[1][0], v[1][1] == "reuse", v[0] is main))
        src, (pos, how, ck, l) = best()
        # a parked conversation that the prompt continues further than any state: back into a state (an empty or the least
        # recently used side slot, the main one when it only fits there), then served there as if it had never left
        pk = self._best_parked(sess, keys, images, pos, how) if sess.parked else None
        if pk is not None:
            self._coming = pk                                     # making room must not throw away the conversation it is made for
            try: dst = self._spare(sess, fits, hold=pk.pos, main_ok=True)
            finally: self._coming = None
            if dst is not None:
                try:
                    self._unpark(sess, pk, dst)
                except (RuntimeError, OSError, MemoryError) as ex:
                    self.log(f"[parking] the parked conversation could not come back ({ex}): it is read again"); self._forget(sess, pk); dst.clear()
                else:
                    pos, how, ck, l = dst.plan(keys, images)
                    if how == "checkpoint": dst.rollback(ck)
                    elif how == "fresh": dst.clear()
                    self.counters["unpark"] += 1
                    return dst, how, l
                src, (pos, how, ck, l) = best()
        dst = src
        if how != "reuse" and (src is main or fits(src)):
            # tokens of the conversation held by src that this request would discard -- its history only: the last answer,
            # which the harness sends back rewritten (without the reasoning), is the same conversation going on, not another one
            # (with parking, another conversation costs little to keep: its history after the common prefix l -- not after the
            # checkpoint the request restarts from, which can be up to a checkpoint step before an edit -- decides, from park_min)
            lost = (len(src.fed) - src.gen) - (l if self.park_budget else pos)
            if lost >= (self.park_min if self.park_budget else self.fork_min):
                sp = self._spare(sess, fits, exclude=src)          # an empty side slot, a new one, or the least recently used one
                if sp is not None: dst = sp
                else: self._take(sess, src)                        # served in src: the conversation it held is parked
        elif src is not main and not fits(src):
            if main.busy: raise _NoSlot()                          # (parallel agents) the main state serves another request: wait for it
            dst = main; self._take(sess, main)                     # the side conversation outgrew its slot: it moves to the main one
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
                else: dst.clear()                                 # partly overwritten: what it held was parked (or is lost, as before)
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
            pr = self.eng.prompt(self._cleaned(req.messages), tools=tools, **self.effort(req))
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

    def _cleaned(self, messages):
        """the messages, the reasoning of the earlier turns that went in circles without its repetitions (formic.q4.think)"""
        if not self.think_guard or not isinstance(messages, list): return messages
        from ..q4.think import clean_reasoning
        out = messages; n = 0
        for i, m in enumerate(messages):
            if not isinstance(m, dict) or m.get("role") != "assistant": continue
            for k in ("reasoning_content", "reasoning"):
                r = m.get(k)
                if not isinstance(r, str): continue
                c = clean_reasoning(r)
                if c != r:
                    if out is messages: out = list(messages)
                    out[i] = dict(out[i], **{k: c}); n += 1
        self.counters["reasonings_cleaned"] = max(self.counters.get("reasonings_cleaned", 0), n)       # in one prompt, at most
        return out

    def guard(self, req, ids, max_new, samp):
        """the guard of the reasoning this request opens (None: no reasoning, or turned off)"""
        from ..q4.think import ThinkGuard, Rules, AGENT_BUDGET, CLOSING, THINK_O
        tools = bool(req.tools) and req.tool_choice != "none"; b = self.think_budget if req.thinking_budget is None else int(req.thinking_budget)
        if b is None: b = AGENT_BUDGET if tools and self.think_guard else 0
        if not ids or ids[-1] != THINK_O or not (self.think_guard or b > 0): return None
        r = Rules(budget=max(0, b), tools=tools) if self.think_guard else Rules(memory=False, stop=False, reserve=0, budget=b)
        if self._closing is None: self._closing = list(self.tok.encode(CLOSING, allow_special=False))
        return ThinkGuard(self.tok, max_new, samp["temperature"], r, ids, () if tools else self._closing)      # (see think.CLOSING)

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
        with self._vmu: pr = self.render(req)                  # images go through the vision tower one request at a time
        ids = pr.ids; keys = pr.keys; n = len(ids)
        if n < 1:
            raise EngineError("empty prompt")
        if n + 2 > self.eng.ctx:
            raise EngineError(f"the prompt has {n} tokens and the context {self.eng.ctx}: start the server with a larger --ctx (the model "
                              f"goes up to {self.eng.max_positions})", code="context_length_exceeded")
        t0 = time.perf_counter(); images = [(im["start"], im["start"] + im["n"]) for im in (pr.images or [])] if pr.multimodal else []
        req_max = int(req.max_tokens); need = req_max if req_max < self.eng.ctx else None    # None: no limit (up to the context)
        with self._mu:                                     # the slot: chosen, brought to the prompt and taken under the lock
            while True:
                try:
                    slot, how, common = self._place(sess, keys, images, need); break
                except _NoSlot:                            # (parallel agents) every state that could serve it is busy: wait
                    if cancelled(): raise EngineError("cancelled while waiting for a decoding state", "server_error")
                    self._mu.wait(timeout=1.0)
                except RuntimeError as ex:
                    for sl in sess.slots:                  # the parked conversations stay: they do not depend on the states
                        if not sl.busy: sl.clear()
                    raise EngineError(str(ex), "server_error")
            slot.busy = True; slot.gen = 0                 # what the slot holds is now the prompt of this request
            S = slot.S; ctx = slot.ctx; slot.used = time.time(); reused = len(slot.fed)
            self.counters[how if how in self.counters else "checkpoint"] += 1; self.counters["tokens_reused"] += reused; self.counters["tokens_read"] += n - reused
        par = self.parallel > 1
        if par:
            try: S.bind_thread(True)                       # this request's launches on the slot's own stream
            except RuntimeError as ex:
                with self._mu: slot.busy = False; self._mu.notify_all()
                raise EngineError(str(ex), "server_error")
        try:
            return self._serve_slot(req, sess, slot, how, common, pr, ids, keys, n, images, S, ctx, reused, t0, on_events, cancelled)
        finally:
            if par:
                try: S.bind_thread(False)
                except RuntimeError: pass
            with self._mu:
                slot.busy = False; self.currents.pop(id(slot), None); self._mu.notify_all()
            self._give_back_pages()

    PAGES_FREE_MIN = 8e9

    def _give_back_pages(self):
        """Windows: the pages of the PLE table a request read (20 GB of file) count as memory in use of this process: 10.5 GB free
        after the load, 2.7 after seven conversations (RTX 3060 PC, 2026-12-24). Under PAGES_FREE_MIN they are handed back once the
        request is answered, beside the next one (2 s for 20 GB; they stay in the standby list, no disk read to use them again)."""
        if sys.platform != "win32" or getattr(self, "_giving", False): return
        from ..q4 import placement as pl
        if pl.free_ram() >= self.PAGES_FREE_MIN: return
        self._giving = True

        def run():
            try: n = pl.release_file_pages(); self.log(f"[host memory: {n / 1e9:.1f} GB of file pages handed back to the system]")
            finally: self._giving = False
        threading.Thread(target=run, daemon=True, name="formic-pages").start()

    def _serve_slot(self, req, sess, slot, how, common, pr, ids, keys, n, images, S, ctx, reused, t0, on_events, cancelled):
        from ..q4.engine import run_generation
        max_new = max(1, min(int(req.max_tokens), ctx - n - 2))
        parser = Q4Output(self.tok, ids, req.stop, None if req.tool_choice == "none" else req.tools)
        stop_ids = set(self.tok.stop_ids) | {int(t) for t in (req.stop_token_ids or [])}
        samp = self.sampling(req); depth = 0 if req.speculation == "off" else self.depth
        seed = req.sampling.seed if req.sampling.seed is not None else int.from_bytes(os.urandom(4), "little")
        vis0 = self.eng.mm.vision_s if self.eng.mm else 0.0; nvis = 0; guard = self.guard(req, ids, max_new, samp)
        cur = self.current = dict(request=getattr(req, "request_id", None), phase="reading", prompt_tokens=n, cache=reused, processed=0, generated=0, slot=slot.name,
                                  mode=how, started=time.time())
        self.currents[id(slot)] = cur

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
                    cur["phase"] = "images"
                    with self._vmu: nvis = self.eng.mm.arm(S, pr, len(slot.fed))
                    cur["phase"] = "reading"
                except InputError as ex:
                    raise EngineError(str(ex))
            # ---- the prompt but its last token, by slices (a long prompt can be cancelled on the way), a checkpoint at every
            # multiple of the step (never inside an image), then one at the end of the prompt
            end = n - 1; step = self.ck_step; mtp = self.m.mtp_on
            try: sl = max(512, int(self.m.read_mode().get("block") or 0))       # slices of whole reading blocks
            except Exception: sl = 512
            far = self._far_slice(sl) if not pr.multimodal else 0
            if far: sl = max(sl, min(far, step))
            if end - reused > 256: progress(True)
            while len(slot.fed) < end and not cancelled():
                p0 = len(slot.fed); p1 = min(end, p0 + sl, (p0 // step + 1) * step)
                if far > step and end - p0 > 2 * far: p1 = (p0 // step + far // step) * step     # far from the end: longer slices, fewer checkpoints
                if p1 < end and hasattr(S, "ple_prefetch"): S.ple_prefetch(ids[p0:min(end, p1 + p1 - p0)], p1 - p0)     # the next slice's rows come from the disk meanwhile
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
            if self.parallel == 1: self.m.set_spec(min_prob=self.min_prob if depth else 0.0)   # parallel: set once at load (shared by the requests)
            out, stt, fed = run_generation(self.m, S, [ids[-1]], max_new, samp["temperature"], samp["top_p"], samp["top_k"], samp["min_p"], seed, depth,
                                           stop_ids, on_token, cancel=lambda: parser.stopped or cancelled(), draft_min_prob=self.min_prob if depth else 0.0,
                                           drafter=self.eng.drafter, context=ids, guard=guard)
            slot.fed = list(keys) + fed                  # the prompt (keys), then the generated tokens fed during the generation
            slot.gen = len(fed)
        except RuntimeError as ex:
            if slot is not sess.slots[0]:
                # the side slot failed (on a card the experts fill, its buffers may not fit: "q4 alloc (VRAM)"): it is given up
                # for the session, so the next requests are served in the main slot instead of failing the same way every time
                with self._mu:
                    sess.side_failed = True
                    if slot in sess.slots: sess.slots.remove(slot)
                self.log(f"[prefix] second slot given up: {ex}")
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
        if guard is not None:
            st["reasoning"] = guard.stats()
            if guard.why: self.counters["reasonings_closed"] += 1
        if pr.multimodal:
            st["images"] = dict(count=len(pr.images), visual_tokens=sum(im["n"] for im in pr.images), read_now=nvis,
                                vision_s=round((self.eng.mm.vision_s - vis0), 3))
        return out, st, finish, parser
