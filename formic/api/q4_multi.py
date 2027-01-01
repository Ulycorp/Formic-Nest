"""Formic V2: several agents and chats served at the same time on a card that does not hold every expert (native/q4_multi.inc,
q4_vm.inc, q4_xh.inc). One thread owns the GPU; it alternates two kinds of work:

  * a GROUP PASS writes the next tokens of every conversation being answered (up to 16 rows: the last token and the draft of
    each), the experts missing from the card being computed once for all of them. The short ends of prompts ride in the same passes;
  * a GROUP READING reads the prompts of several conversations layer by layer: the experts of a layer cross the bus once for
    all of them. Between two layers the group passes of the others go on: a long prompt does not silence the running answers.

The queue decides who gets the card:
  1. memory. The conversations and the expert cache share one reserve of video memory, by blocks of 2 MB, given to a conversation
     as it grows. When a request needs room, the conversations nobody is using leave first, whole, to host memory (then to files
     on a disk, --park-dir, q4_park.py), the least recently used first; they come back without being read again. Running ones are
     only moved, in turns, when they do not fit together: whoever has waited the longest gets the room, a new request or an answer
     that was moved. A request is never refused because others hold the memory.
     A conversation that waits for its next question leaves after a few seconds too (at once when the experts are short of room).
  2. speed. An answer starts being written only while the answers already running keep at least `min_speed` tokens/s each (the
     speeds are measured as the server runs); the others wait. An answer of ordinary length is written without a pause; after TURN
     tokens it lends its place for a turn to one that has waited `patience` seconds, so nobody waits behind a very long one.
  3. order. Short questions are read before long prompts, and an old request gains priority as it waits. All the short prompts
     waiting are read at once.
  4. common beginnings. Two prompts that start the same way (a system prompt, a document) are read once: the state at the end of the
     common part is kept, and later requests start from it. Requests arriving together wait for the first one to read it.

With --read-exact each conversation gets the tokens it would get alone (same seed, same text): what the others do changes the speed, not
the answer. With the default fast reading, a prompt of about a hundred new tokens may be read by passes or by blocks depending on what the
others do: the two round differently, as the fast and the exact readings do.

Images are computed by the card too (native/q4_vision.inc), one at a time between two passes, only those the conversation has not
read yet; by the processor when the card cannot."""
import collections, os, re, shutil, threading, time
import numpy as np
from .types import EngineError
from .output import Q4Output
from .backend_q4 import _lcp, Q4Slot
from .q4_park import DiskCopy, cut, dims

TAIL = 48                 # the end of a prompt after which its checkpoint is made
FRESH = 10.0              # seconds after which a speed measured with k answers is tried again (it may have been taken at a bad moment)
TURN = 640                # tokens an answer writes before it lends its place to one that waits: most chat answers end before (a pause makes everybody later)
PASS = (96, 160)          # tokens of a prompt that go through group passes rather than through a reading (about 1.1 s on an RTX 3060 for 1 token as for 1 000): card free, answers being written
SHORT = 1536              # a prompt with less than this left to read is a short one
SNAP_MIN, SNAP_MAX = 512, 32768      # common beginnings kept (positions)
VERBOSE = os.environ.get("FORMIC_Q4_MULTI_LOG", "0") == "1"      # one line per reading in the log
FULL = "the memory of the conversations is full"
NO_HOST = "the computer has no memory left to make this answer wait: close a program, or serve fewer answers at once (--parallel)"


def _alive(pid):
    """whether a process of this machine is running"""
    if os.name != "nt":
        try: os.kill(pid, 0); return True
        except ProcessLookupError: return False
        except OSError: return True
    import ctypes                                             # (os.kill(pid, 0) would send Ctrl+C there)
    k = ctypes.WinDLL("kernel32", use_last_error=True); k.OpenProcess.restype = ctypes.c_void_p; k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]; h = k.OpenProcess(0x00100000, 0, pid)     # SYNCHRONIZE
    if not h: return ctypes.get_last_error() == 5             # access denied: it exists
    try: return k.WaitForSingleObject(h, 0) == 0x102          # still running
    finally: k.CloseHandle(h)


def sweep_park_dir(d):
    """removes the conversations left in --park-dir by a server that was killed (only the files this module makes, of a process that is gone). Returns the bytes freed"""
    n = 0
    try: names = os.listdir(d)
    except OSError: return 0
    for f in names:
        m = re.fullmatch(r"formic_park_(\d+)_\w+\.bin", f)
        if not m or int(m.group(1)) == os.getpid() or _alive(int(m.group(1))): continue
        p = os.path.join(d, f)
        try: k = os.path.getsize(p); os.remove(p); n += k
        except OSError: pass
    return n


class Conv:
    """A conversation: the tokens it holds, its checkpoints, and its state on the card (S), or put aside in host memory (blob) or in a file
    (disk; on_disk: the file is the conversation as it is, else an older one: only what changed will be written)."""
    plan = Q4Slot.plan
    n_made = 0

    def __init__(self, S=None, snap=False):
        Conv.n_made += 1; self.name = f"c{Conv.n_made}"
        self.S = S; self.fed = []; self.gen = 0; self.cks = []; self.hot = set(); self.used = time.time(); self.job = None; self.snap = snap
        self.blob = None; self.disk = None; self.on_disk = False; self.saving = None; self.nbytes = 0; self.think = False

    def ram(self): return (self.nbytes if self.blob is not None and self.saving is None else 0) + sum(int(b.nbytes) for _, b in self.cks)


class Job:
    def left(self): return self.n - len(self.conv.fed)
    few = PASS[0]
    def tail(self): return self.left() <= self.few or len(self.conv.fed) < self.pass_until


class Q4Batcher:
    ROWS = 16; EACH = 8

    def __init__(self, engine, be, max_writers=None, min_speed=25.0, patience=8.0, share=0.5):
        self.eng, self.be, self.m = engine, be, be.m
        self.max_writers = max(1, min(int(max_writers or 8), 16)); self.min_speed = float(min_speed); self.patience = float(patience); self.share = float(share)
        self.wait = []; self.run = []; self.convs = []; self.seen = collections.deque(maxlen=96); self.G = None; self.fixed = 0; self.need_cache = {}
        self.rate = {}                # writers -> [tokens of each per pass, seconds of the last passes, time of the measure]
        self.stats = dict(passes=0, rows=0, tokens=0, readings=0, read_tokens=0, read_seconds=0.0, max_writers=0, parks=0, unparks=0, forks=0, snapshots=0, from_snapshot=0,
                          swaps=0, turns=0, forgotten=0, spilled=0, disk_reads=0, disk_written=0, shared_waits=0, images=0, image_seconds=0.0)
        self.reading = False; self.vis = None; self.saver = None; self.late = []; self.dims = None; self.lim = 0; self.ver = 1; self.hold = None; self.t_house = self.t_read = 0.0; self.lost = False

    # ------------------------------------------------------------------ lifecycle (all on the thread of the engine)
    def open(self):
        """makes the reserve and the pass buffers; False when this machine cannot serve this way"""
        from ..q4.native import Q4Group
        m = self.m
        if not (self.be.eng.gpu and Q4Group.available() and m.xc_stats().get("slots") and self.be.eng.drafter is None): return False
        ctx = self.be.eng.ctx
        try: self.G = Q4Group(m, ctx)
        except RuntimeError as ex: self.be.log(f"[several answers at once: not here: {ex}]"); return False
        keep = float(os.environ.get("FORMIC_Q4_VM_KEEP_GB", "0.8")) * 1e9
        n = m.vm_open(keep, float(os.environ.get("FORMIC_Q4_VM_MAX_GB", "0")) * 1e9)
        if n <= 0: self.G.close(); self.G = None; self.be.log("[several answers at once: no shared reserve of video memory on this machine]"); return False
        S = self.G.new_state(ctx); self.fixed = S.blocks(); S.close(); self.blocks = m.vm_info()["blocks"]; self.stride = max(1, self._need(8192) - self._need(6144))     # blocks a conversation takes at once when it grows
        try: self.lim = int(m.read_mode().get("layers") or 0)
        except Exception: self.lim = 0
        self.lim = max(256, min(self.lim or 2048, int(os.environ.get("FORMIC_Q4_GROUP_READ", "2048"))))
        from ..q4 import placement as pl
        o = self.be.options
        self.dims = dims(m); auto = not self.be.park_dir and self._park_auto()
        if self.be.park_dir:
            left = sweep_park_dir(self.be.park_dir)
            if left: self.be.log(f"[parking: {left / 1e9:.1f} GB left in {self.be.park_dir} by a server that was stopped, removed]")
        if o.get("park_gb") in (None, "", "auto"): self.budget = min(32e9, (0.15 if self.be.park_dir and not auto else 0.3) * pl.free_ram())       # (the page cache of the n-gram table needs the rest)
        else: self.budget = max(0.0, float(o["park_gb"])) * 1e9
        self.be.log(f"[several answers at once: {n} blocks of {m.vm_info()['block_bytes'] / 1e6:.0f} MB shared with the expert cache, {self.fixed} per conversation, about "
                    f"{self.capacity():,} tokens of context for all of them; at least {self.min_speed:g} tokens/s each; host memory for the waiting ones {self.budget / 1e9:.1f} GB"
                    + (f", then up to {self.be.park_disk / 1e9:.0f} GB in {self.be.park_dir}" if self.be.park_dir else "") + "]")
        return True

    def _park_auto(self):
        """without --park-dir: the folder of FORMIC_PARK_DIR, else one beside the n-gram table when it was put on a fast disk on purpose
        (FORMIC_Q4_PLE_TABLE). At most half of what is free there. True when there is one"""
        d = os.environ.get("FORMIC_PARK_DIR") or ""; t = os.environ.get("FORMIC_Q4_PLE_TABLE") or ""
        if d.lower() in ("off", "0", "none") or not (d or (t and os.path.isfile(t))): return False
        d = d or os.path.join(os.path.dirname(os.path.abspath(t)), "parked")
        try: os.makedirs(d, exist_ok=True); free = shutil.disk_usage(d).free
        except OSError as ex: self.be.log(f"[parking: {d} cannot be used: {ex}]"); return False
        if free < 8e9: self.be.log(f"[parking: {free / 1e9:.0f} GB free in {d}, not used]"); return False
        self.be.park_dir = d; self.be.park_disk = min(self.be.park_disk, 0.5 * free); return True

    def capacity(self, convs=2):
        """tokens of context `convs` conversations can hold together on the card"""
        lo, hi = 0, self.be.eng.ctx * 16
        while hi - lo > 512:
            mid = (lo + hi) // 2
            if convs * (self.fixed + self._need(mid // convs)) <= self.blocks: lo = mid
            else: hi = mid
        return lo

    def close(self):
        for j in list(self.wait) + list(self.run): self._fail(j, "the server stops")
        for c in list(self.convs): self._forget(c)
        if self.saver is not None: self.saver.shutdown(); self.saver = None
        if self.G is not None: self.G.close(); self.G = None

    @property
    def jobs(self): return self.wait + self.run

    def batchable(self, req): return True
    def can_admit(self, req): return True

    # ------------------------------------------------------------------ a request comes in
    def prepare(self, req):
        """on the thread of the caller: the prompt is checked, rendered and tokenised without holding the GPU"""
        be = self.be
        try:
            be._ready(); be.check(req)
            with be._vmu: pr = be.render(req)
            if pr.multimodal and be.eng.mm is not None:
                if self.vis is None: self.vis = bool(self.eng._call(lambda: self.m.vision_gpu_bytes(4096)))
                if not self.vis:                                   # (computed by the processor: here, the card goes on)
                    with be._vmu:
                        for im in pr.images: be.eng.mm.features(im, gpu=False)
            req._prep = pr
        except Exception as ex: req._prep = ex

    def admit(self, req, st):
        be = self.be; pr = getattr(req, "_prep", None)
        if pr is None: self.prepare(req); pr = req._prep
        req._prep = None
        if isinstance(pr, Exception): raise pr
        n = len(pr.ids); ctx = be.eng.ctx
        if n < 1: raise EngineError("empty prompt")
        if n + 2 > ctx:
            raise EngineError(f"the prompt has {n} tokens and the context {ctx}: start the server with a larger --ctx (the model goes up to {be.eng.max_positions})", code="context_length_exceeded")
        if self.fixed + self._need(n + 64) > self.blocks:
            raise EngineError(f"the prompt has {n} tokens: more than the video memory left for the conversations holds (about {self.capacity(1):,})", code="context_length_exceeded")
        from ..q4.engine import TOPK_DEVICE
        j = Job(); j.req, j.st, j.pr, j.ids, j.keys, j.n = req, st, pr, pr.ids, pr.keys, n
        j.images = [(im["start"], im["start"] + im["n"]) for im in (pr.images or [])] if pr.multimodal else []
        j.max_new = max(1, min(int(req.max_tokens), ctx - n - 2)); j.samp = be.sampling(req); j.greedy = j.samp["temperature"] <= 0
        k = int(j.samp["top_k"]); j.K = 1 if j.greedy else (min(k, TOPK_DEVICE) if k > 0 else TOPK_DEVICE)
        j.seed = req.sampling.seed if req.sampling.seed is not None else int.from_bytes(os.urandom(4), "little")
        # the tokens are drawn as for a request served alone, the guard of the reasoning included (engine.Drawing, think.ThinkGuard)
        from ..q4.engine import Drawing
        g = be.guard(req, pr.ids, j.max_new, j.samp); j.guard = g if g is not None and g.open else None
        if j.greedy and j.guard is not None: j.K = min(20, TOPK_DEVICE)          # (the guard reads the best logits of the row)
        D = Drawing(j.samp["temperature"], j.samp["top_p"], j.samp["min_p"], np.random.default_rng(j.seed), j.guard)
        j.draw = lambda v, ix, i: D.token(v[:j.K], ix[:j.K], i)                  # a token of the answer: once per position, in order
        j.draft = lambda v, ix, i: D.draft(v[:j.K], ix[:j.K], i)[0]
        j.depth = 0 if (req.speculation == "off" or not self.m.mtp_on) else min(1, be.depth)
        j.stop = set(be.tok.stop_ids) | {int(x) for x in (req.stop_token_ids or [])}
        j.parser = Q4Output(be.tok, pr.ids, req.stop, None if req.tool_choice == "none" else req.tools)
        j.conv = None; j.phase = "wait"; j.t_in = j.t_wait = time.time(); j.t_place = j.t_first = None; j.out = []; j.dr = []; j.last = None; j.reused = 0; j.how = "fresh"; j.common = 0
        j.passes = j.drafted = j.accepted = 0; j.pass_until = 0; j.snaps = set(); j.on = False; j.off_since = 0.0; j.turn = 0; j.swapped = False; j.t_prog = 0.0; j.t_run = 0.0
        j.cost_at = 0; j.cost = n; j.tried = {}; j.miss = []; j.t_img = 0.0
        self.wait.append(j)

    # ------------------------------------------------------------------ memory
    def _need(self, positions):
        """blocks of the caches of `positions` positions"""
        k = (int(positions) + 255) // 256
        if k not in self.need_cache: self.need_cache[k] = self.m.vm_info(max(1, k * 256))["need"]
        return self.need_cache[k]

    def _free(self): return self.m.vm_info()["free"]

    def _room(self, blocks, keep=()):
        """at least `blocks` free blocks: the conversations nobody uses leave the card, the least recently used first"""
        free = self._free()
        if free >= blocks: return True
        idle = [c for c in self.convs if c.S is not None and c.job is None and c not in keep]
        if free + sum(c.S.blocks() for c in idle) < blocks: return False
        while self._free() < blocks:
            if not idle: return False
            c = min(idle, key=lambda c: c.used); idle.remove(c); self._park(c)
        return True

    def _state(self, c=None, pos=None, ck=None):
        """a new state on the card, from the copy of the conversation c when there is one (up to its position pos, whose checkpoint is ck)"""
        S = self.G.new_state(self.be.eng.ctx)
        if c is not None:
            try: S.unpark(self._data(c, pos, ck))
            except Exception: S.close(); raise
        return S

    def _park(self, c, whole=False):
        """a conversation leaves the card: its state goes to host memory (whole: exactly as it is), or is forgotten when it is not worth it"""
        S = c.S
        try:
            if not whole and c.think and c.cks and c.cks[-1][0] >= 16:
                # its answer comes back without its reasoning: the next request restarts from the end of its prompt, only that is kept
                pos, blob = c.cks[-1]; S.load(blob); del c.fed[pos:]; c.gen = 0; c.cks.pop(); c.think = False
            elif not whole and len(c.fed) < 8192: c.cks = []
            else: c.cks = c.cks[-1:]
            if len(c.fed) >= 256 or whole:
                b = S.park(self.be._pool_take(S.park_bytes())); c.blob = b; c.nbytes = int(b.nbytes); self.stats["parks"] += 1
        except (RuntimeError, MemoryError) as ex: self.be.log(f"[parking] {c.name} was not kept: {ex}"); c.blob = None
        S.close(); c.S = None; self.ver += 1
        if c.blob is None: self._forget(c)
        else: self._budget(keep=c)

    @property
    def disk_bytes(self): return sum(c.disk.size for c in self.convs if c.disk is not None)

    def _budget(self, keep=None):
        """host memory of the waiting conversations and of the checkpoints: over the budget, the least recently used go to the files of the parking directory, else are forgotten"""
        self._saved(); age = lambda c: c.used + (900 if c.snap else 0)
        while sum(c.ram() for c in self.convs) > self.budget:
            cand = [c for c in self.convs if c.blob is not None and c.saving is None and c is not keep and c is not self.hold and c.job is None]
            if not cand:
                old = [c for c in self.convs if len(c.cks) > 1]
                if old: del max(old, key=lambda c: len(c.cks)).cks[0]; continue
                far = [c for c in self.convs if c.on_disk and c.cks and c is not keep and c is not self.hold and c.job is None]      # (only their checkpoints are left in host memory)
                if len(far) < 8: break
                self._forget(min(far, key=age)); self.stats["forgotten"] += 1; continue
            c = min(cand, key=age)
            if self._spill(c): continue
            self._forget(c); self.stats["forgotten"] += 1

    def _spill(self, c):
        """the host copy of a conversation goes to its file, while the card works. False: there is no disk for it"""
        be = self.be
        if not be.park_dir: return False
        more = c.nbytes - (c.disk.size if c.disk is not None else 0)
        while self.disk_bytes + more > be.park_disk:              # the older ones leave the disk, first the files of conversations that are somewhere else
            old = [x for x in self.convs if x.disk is not None and x is not c and x is not self.hold and x.saving is None and (x.job is None or not x.on_disk)]
            if not old: return False
            x = min(old, key=lambda x: (x.on_disk, x.used))
            if x.on_disk: self._forget(x); self.stats["forgotten"] += 1
            else: x.disk.remove(); x.disk = None
        going = [x for x in self.convs if x.saving is not None]
        if going and sum(x.nbytes for x in going) + c.nbytes > self.budget: self._saved(wait=going[0])      # (they still use host memory)
        try:
            if c.disk is None: c.disk = DiskCopy(be.park_dir, self.dims)
        except OSError as ex: be.log(f"[parking] cannot write to {be.park_dir}: {ex}"); be.park_dir = None; return False
        if self.saver is None:
            from concurrent.futures import ThreadPoolExecutor
            self.saver = ThreadPoolExecutor(1, thread_name_prefix="formic-park-write")
        c.t_save = time.time(); c.saving = self.saver.submit(c.disk.write, c.blob); self.stats["spilled"] += 1; return True

    def _saved(self, wait=None):
        """the conversations whose file is complete give their host memory back (wait: this one is waited for)"""
        for x in [x for x in self.late if x[0].done()]: self.late.remove(x); self.be._pool_put(x[1])
        for c in self.convs:
            if c.saving is None or not (c is wait or c.saving.done()): continue
            try: w = c.saving.result()
            except Exception as ex:                                # the copy in host memory is still there; the disk is not used any more
                self.be.log(f"[parking] cannot write to {self.be.park_dir}: {ex}"); self.be.park_dir = None; c.saving = None; c.disk.remove(); c.disk = None; continue
            self.stats["disk_written"] += w; self._say(f"[parking] {c.name}: {len(c.fed):,} tokens put aside on the disk, {w / 1e6:,.0f} MB written in {time.time() - c.t_save:.1f} s")
            c.saving = None; c.on_disk = True; self.be._pool_put(c.blob); c.blob = None

    def _data(self, c, pos=None, ck=None):
        """what was put aside of c; with pos and its checkpoint ck, only the conversation up to there"""
        if c.blob is not None: return c.blob if ck is None else cut(c.blob, pos, ck, self.dims)
        t = time.time(); b = c.disk.read(pos, ck); self.stats["disk_reads"] += 1
        self._say(f"[parking] {c.name}: {len(c.fed) if ck is None else pos:,} tokens read back from the disk in {time.time() - t:.1f} s"); return b

    def _drop_copy(self, c, gone=False):
        """the host copy of a conversation goes: it is back on the card (its file stays, for the next time), or it is forgotten (gone)"""
        if c.saving is not None: self.late.append((c.saving, c.blob))        # (its file is being written: the memory is free after that)
        elif c.blob is not None: self.be._pool_put(c.blob)
        if gone and c.disk is not None: self.saver.submit(c.disk.remove) if c.saving is not None else c.disk.remove(); c.disk = None
        c.blob = None; c.saving = None; c.nbytes = 0; c.on_disk = False

    def _say(self, s):
        if self.be.log is not None: self.be.log(s)

    def _forget(self, c):
        if c.S is not None: c.S.close(); c.S = None
        self._drop_copy(c, gone=True); c.cks = []
        if c in self.convs: self.convs.remove(c)
        self.ver += 1

    def _checkpoint(self, c):
        pos = len(c.fed)
        if pos < 64 or (c.cks and c.cks[-1][0] >= pos - 63): return
        try: blob = c.S.checkpoint()
        except MemoryError as ex: self.be._no_checkpoint(ex); return
        c.cks.append((pos, blob)); self.be.ck_bytes = int(c.cks[-1][1].nbytes); self.be.counters["checkpoints_taken"] += 1
        while len(c.cks) > 4:                                      # the last two, and the older ones spread over the conversation
            i = min(range(1, len(c.cks) - 2), key=lambda i: c.cks[i + 1][0] - c.cks[i - 1][0]); del c.cks[i]

    def _snapshot(self, c):
        """the state at the end of a beginning shared by several prompts is kept: the next ones start from it"""
        if any(s.snap and len(s.fed) == len(c.fed) and s.fed == c.fed for s in self.convs): return
        try: b = c.S.park(self.be._pool_take(c.S.park_bytes()))
        except MemoryError as ex: self.be._no_checkpoint(ex); return
        s = Conv(snap=True); s.fed = list(c.fed); s.blob = b; s.nbytes = int(b.nbytes); self.convs.append(s); self.stats["snapshots"] += 1; self.ver += 1
        for q in [x for x in self.convs if x.snap][:-16]: self._forget(q)
        self._budget(keep=s)

    # ------------------------------------------------------------------ images
    def _images(self):
        """one image of a waiting request goes through the vision tower, on the card. True when there was one"""
        j = next((j for j in self.wait if j.miss), None)
        if j is None: return False
        im = j.miss.pop(0); mm = self.be.eng.mm; n = len(im["patches"]); t = time.time(); why = ""
        if mm.cached(im): return True
        k = -(-self.m.vision_gpu_bytes(n) // max(1, int(self.m.vm_info()["block_bytes"]))) + 2; src = self._start(j)[0][3]
        while not (self._room(k, keep=(src,)) or self._room(k)):       # every conversation on the card is being answered: the last one arrived lends its place
            v = [o for o in self.run if o.phase in ("write", "read") and o.conv.S is not None and not (self.reading and o in self.reading)]
            if not v or not self._swap(max(v, key=lambda o: o.t_in)): break
        try: mm.features(im, gpu=True)
        except RuntimeError as ex: why = str(ex)
        dt = time.time() - t; j.tried.clear()
        if not why: j.t_img += dt; self.stats["images"] += 1; self.stats["image_seconds"] += dt; self._say(f"[image] {n // 4} tokens computed by the card in {dt:.2f} s"); return True
        self._say(f"[image] {n // 4} tokens: not on the card ({why}), computed by the processor"); im["busy"] = True
        def slow():
            try: mm.features(im, gpu=False); self._say(f"[image] {n // 4} tokens computed by the processor in {time.time() - t:.0f} s")
            except Exception as ex: im["error"] = str(ex)
            finally: im["busy"] = False; j.tried.clear()
        threading.Thread(target=slow, daemon=True, name="formic-image").start(); return True

    def _seen(self, j, pos):
        """whether the images the request must read, from the position pos on, are computed; they are asked for otherwise"""
        if not j.images or not self.vis: return True
        mm = self.be.eng.mm; miss = [im for im in j.pr.images if im["start"] + im["n"] > pos and not mm.cached(im)]
        for im in miss:
            if im.get("error"): raise EngineError("the image could not be computed: " + im["error"], "server_error")
        j.miss = [im for im in miss if not im.get("busy")]; return not miss

    # ------------------------------------------------------------------ the queue: who starts, from where
    def _start(self, j):
        """where the prompt starts: (position, kind, conversation, checkpoint index). continue: the conversation goes on in its state;
        copy: a new state from a kept beginning or from a conversation that must stay as it is; fresh."""
        best = (0, 0, "fresh", None, None); com = 0
        for c in self.convs:
            pos, how, ck, l = c.plan(j.keys, j.images); com = max(com, l)
            if pos < 64: continue
            if c.snap: k = (pos, 1, "copy", c, None) if how == "reuse" else None
            elif c.job is not None: k = (pos, 0, "copy", c, ck) if how == "checkpoint" and c.S is not None else None
            else:
                lost = len(c.fed) - c.gen - pos
                k = (pos, 3 if c.S is not None else 2, "continue", c, ck) if how == "reuse" or lost <= 512 else (pos, 0, "copy", c, ck)
            if k is not None and k[:2] > best[:2]: best = k
        return best, com

    def _place(self, j, inside=False):
        """gives the request its conversation. True: placed; False: it waits (memory, or a common beginning being read)"""
        (pos, _, kind, c, ck), com = self._start(j)
        seen = self._seen(j, pos)
        if inside and not (kind == "continue" and c.S is not None and j.n - pos <= Job.few): return False
        # a prompt being read begins the same way: wait until that part is read, and start from there
        for o in self.run:
            if o.phase == "read" and len(o.conv.fed) < o.n:
                l = min(_lcp(j.keys, o.keys), j.n - 1, o.n - 1) // 16 * 16
                if l >= pos + SNAP_MIN and l <= SNAP_MAX and l > len(o.conv.fed) and not any(a < l < b for a, b in j.images):
                    if l not in o.snaps: o.snaps.add(l); self.stats["shared_waits"] += 1
                    return False
        if not seen: return False
        self.hold = c                                              # (making room must not throw away the conversation it starts from)
        busy = any(o.phase != "swap" for o in self.run); margin = self.stride * sum(1 for o in self.run if o.conv is not None and o.conv.S is not None and o.phase != "swap")
        full, least = (self.fixed + self._need(j.n + x) for x in (min(j.max_new, 512), 64))
        def fits(have=0, keep=()): return self._room(full - have + margin, keep) or (not busy and self._room(least - have, keep))
        p, b = c.cks[ck] if ck is not None else (pos, None)
        if kind == "copy" and c.S is not None and c.job is None and not fits(keep=(c,)):
            # the request shares only the beginning of this conversation, and there is no room for both
            if 2 * p >= len(c.fed): kind = "continue"              # most of it: the request takes it as it is, its old end is given up
            else:                                                  # it leaves the card first, and its beginning comes from the copy
                if self._free() + sum(x.S.blocks() for x in self.convs if x.S is not None and x.job is None) < (full + margin if busy else least): return False
                self._park(c)
                if c not in self.convs: return False               # (it could not be kept: looked at again, without it)
        if not fits(c.S.blocks() if kind == "continue" and c.S is not None else 0, keep=(c,)): return False
        if kind == "continue":
            if c.S is None:
                c.S = self._state(c, p, b); self._drop_copy(c); self.stats["unparks"] += 1; self.be.counters["unparks"] += 1; self.be.counters["tokens_unparked"] += p if b is not None else len(c.fed)
            elif ck is not None: c.S.load(b); c.S.trim(j.n + 512)
            if ck is not None: del c.fed[p:]; del c.cks[ck + 1:]
        elif kind == "copy":
            d = Conv(self._state(None if c.S is not None else c, p, b)); d.job = j; self.convs.append(d); j.conv = d
            if c.S is not None: d.S.fork_from(c.S, p, b); self.stats["forks"] += 1
            else: c.used = time.time() if c.snap else c.used; self.stats["from_snapshot" if c.snap else "forks"] += 1
            d.fed = list(c.fed[:p])
            if ck is not None: d.cks = [(p, b)]
            c = d
        else: c = Conv(self._state()); self.convs.append(c)
        c.job = j; c.gen = 0; c.think = False; c.used = time.time(); j.conv = c; j.reused = len(c.fed); j.common = com; j.t_place = j.t_run = time.time()
        j.how = {"continue": "reuse" if ck is None else "checkpoint", "copy": "shared", "fresh": "fresh"}[kind]
        cn = self.be.counters; cn[{"reuse": "reuse", "checkpoint": "checkpoint", "shared": "forks", "fresh": "fresh"}[j.how]] += 1; cn["tokens_reused"] += j.reused; cn["tokens_read"] += j.n - j.reused
        if j.pr.multimodal:
            from ..q4.multimodal import InputError
            try: self.be.eng.mm.arm(c.S, j.pr, len(c.fed))
            except InputError as ex: raise EngineError(str(ex))
        # a beginning already seen in another prompt: its end is kept this time
        if not j.images:
            l = max([min(_lcp(j.keys, k), j.n - 1) // 16 * 16 for k in self.seen] or [0])
            if SNAP_MIN + j.reused <= l <= SNAP_MAX: j.snaps.add(l)
            self.seen.append(list(j.keys[:SNAP_MAX]))
        j.phase = "read"; self.run.append(j); self.wait.remove(j); self.ver += 1
        if j.left() <= TAIL: self._checkpoint(c)
        c.S.ple_prefetch(j.ids[len(c.fed):len(c.fed) + 4096])
        return True

    def _back(self, j):
        """a running answer that had left the card comes back"""
        c = j.conv; want = self.fixed + self._need(len(c.fed) + 512) + self.stride * sum(1 for o in self.run if o.phase != "swap")
        if not self._room(want, keep=(c,)) and (any(o.phase != "swap" for o in self.run) or self._free() < self.fixed + self._need(len(c.fed) + 64)): return False
        S = c.S = self._state(c); self._drop_copy(c); self.stats["unparks"] += 1; self.ver += 1; j.phase = j.back; j.t_run = time.time(); j.on = False; j.off_since = 0.0
        if j.pr.multimodal and len(c.fed) < j.n: self.be.eng.mm.arm(S, j.pr, len(c.fed))
        return True

    def _swap(self, j):
        """a running answer leaves the card, exactly as it is; it goes on later from the same token. False when the host has no memory for it: nothing has changed"""
        c = j.conv
        try: b = c.S.park(self.be._pool_take(c.S.park_bytes()))
        except MemoryError as ex: self.be._no_checkpoint(ex, f"{c.name} stays on the card"); return False
        j.back = j.phase; j.phase = "swap"; j.t_wait = time.time(); j.on = False; self.stats["swaps"] += 1
        c.blob = b; c.nbytes = int(b.nbytes); c.S.close(); c.S = None; c.cks = c.cks[-1:]; self.ver += 1
        self._budget(keep=c)
        if sum(x.ram() for x in self.convs) > self.budget: self._spill(c)
        return True

    def _queue(self, inside=False):
        now = time.time(); can = self.eng._cancelled
        for j in list(self.wait):
            if j.req.request_id in can: self.wait.remove(j); self._done(j, "cancelled")
        if inside:
            for j in list(self.wait):
                if len(self.run) < 16: self._try(j, True)
            return
        for j in list(self.run):
            if j.req.request_id in can and j.phase != "swap": self._finish(j, "cancelled")
            elif j.req.request_id in can: self._drop(j); self._done(j, "cancelled")
        self._admit(now)
        # somebody waits for memory for a long time: the one that has run the longest lends its place
        w = [j for j in self.run if j.phase == "swap"] + self.wait
        if w and min(j.t_wait for j in w) < now - 2.5 * self.patience and not any(o.phase == "read" and not o.tail() for o in self.run):
            live = [o for o in self.run if o.phase == "write" and o.t_run < now - 2.5 * self.patience]
            if live:
                o = min(live, key=lambda o: o.t_run)
                if not self._swap(o): o.t_run = now                 # it stays: asked again later
                else: self._admit(now)

    def _admit(self, now):
        """who gets the free memory. Those that have waited for long first, new requests and moved answers alike, in the order they came:
        nobody passes before one that finds no room. Then short prompts, then the older ones: a second of waiting is worth 300 tokens"""
        long = lambda j: now - j.t_wait > 2.5 * self.patience
        for j in sorted([j for j in self.wait if long(j) and not (j.miss or any(im.get("busy") for im in (j.pr.images if j.images else ())))] + [j for j in self.run if j.phase == "swap"], key=lambda j: j.t_wait):
            if j.phase == "swap":
                if not self._back(j): return
            elif len(self.run) < 16: j.tried.clear(); self._try(j)
        for j in sorted([j for j in self.wait if not long(j)], key=lambda j: self._cost(j) - 300.0 * (now - j.t_in)):
            if len(self.run) >= 16: break
            self._try(j)

    def _cost(self, j):
        if j.cost_at != self.ver: j.cost = j.n - self._start(j)[0][0]; j.cost_at = self.ver
        return j.cost

    def _try(self, j, inside=False):
        a = j.tried.get(inside)                                    # nothing changed since it found no place: not looked at again (but every half second)
        if a and a[0] == self.ver and time.time() - a[1] < 0.5: return False
        j.tried[inside] = (self.ver, time.time())
        try: return self._place(j, inside)
        except EngineError as ex: self._drop(j); self.eng._error(j.req, j.st, ex)
        except (RuntimeError, MemoryError) as ex: self._fail(j, ex)
        finally: self.hold = None
        return False

    def _pull(self):
        """requests that arrived while the card works"""
        import queue
        while True:
            try: job = self.eng._q.get_nowait()
            except queue.Empty: return
            if job is None or job[0] != "req": self.eng._deferred.append(job); continue
            try: self.admit(job[1], job[2])
            except EngineError as ex: self.eng._error(job[1], job[2], ex)
            except Exception as ex: self.eng._error(job[1], job[2], EngineError(f"{type(ex).__name__}: {ex}", "server_error"))

    # ------------------------------------------------------------------ one step of the server
    IDLE = 6.0                   # seconds after which a conversation nobody uses leaves the card, when others are served

    def _leave(self):
        """the memory of a conversation that waits for its next question serves the experts of the others: it goes to the host after a few
        seconds (a copy of 26 KB per token), at once when the experts are short of room"""
        now = time.time()
        if now < self.t_house or not self.run: return
        self.t_house = now + 0.5; tight = self.m.vm_info()["free"] < 0.42 * self.blocks
        idle = [c for c in self.convs if c.S is not None and c.job is None and c is not self.hold and now - c.used > (1.0 if tight else self.IDLE)]
        if not idle: return
        c = min(idle, key=lambda c: c.used); n = c.S.park_bytes(); be = self.be; ram = sum(x.ram() for x in self.convs)
        # only when it can be kept: a conversation is not forgotten just to go faster
        if ram + n <= self.budget or be.park_dir: self._park(c); self.ver += 1

    def step(self):
        Job.few = PASS[any(j.phase == "write" for j in self.run)]; self._saved(); self._images(); self._queue(); self._leave()
        rd = [j for j in self.run if j.phase == "read" and not j.tail()]
        if rd: self._read(rd)
        elif any(j.phase in ("read", "write") for j in self.run): self._pass()
        elif self.jobs:
            stuck = [j for j in self.jobs if j.t_wait < time.time() - 5 and not (j.phase == "wait" and any(im.get("busy") for im in (j.pr.images if j.images else ())))]
            if stuck:                                              # nothing runs and nothing starts: the card is emptied
                for c in [c for c in self.convs if c.S is not None and c.job is None]: self._park(c)
                for j in self.wait: j.tried.clear()
                if stuck[0].t_wait < time.time() - 60 and not any(c.S is not None for c in self.convs): self._fail(stuck[0], "no room for this conversation")
            time.sleep(0.005)

    def _speed(self, k):
        """tokens/s of each of k answers written at once, None when nothing is known. The quarter of the passes that went best: a slow
        disk or a graph being made says nothing about the number of answers the card can carry"""
        def own(i): r = self.rate.get(i); return r[0] / sorted(r[1])[len(r[1]) // 4] if r is not None and len(r[1]) >= 8 else None
        v = own(k)
        if v is not None and self.rate[k][2] > time.time() - FRESH: return v
        near = [i for i in self.rate if i != k and own(i) is not None]
        if not near: return v
        i = max(near, key=lambda i: (i < k, -abs(i - k))); w = own(i) * (1 + 0.42 * (i - 1)) / (1 + 0.42 * (k - 1))     # (a pass: about 21 ms, and 15 ms for each answer: RTX 3060)
        return w if v is None else max(v, w)

    def _cap(self, n):
        """how many answers can be written at once with about min_speed tokens/s each (never fewer than one)"""
        best = 1
        for k in range(2, min(n, self.max_writers) + 1):
            v = self._speed(k)
            if v is not None and v < 0.88 * self.min_speed: break
            best = k
        return best

    def _writers(self):
        now = time.time(); ready = [j for j in self.run if j.phase == "write"]; cap = self._cap(len(ready))
        on = [j for j in ready if j.on]; off = sorted([j for j in ready if not j.on], key=lambda j: (j.off_since or now, j.t_in))
        while len(on) > cap:                                       # an answer begun goes on, unless they have all become much too slow
            v = self._speed(len(on))
            if len(on) <= self.max_writers and (v is None or v >= 0.65 * self.min_speed): break
            j = max(on, key=lambda j: j.turn); on.remove(j); j.on = False; j.off_since = now; off.append(j)
        while len(on) < cap and off: j = off.pop(0); j.on = True; j.turn = 0; on.append(j)
        for j in off: j.off_since = j.off_since or now
        if off and now - off[0].off_since > self.patience:         # a turn: the answer that has written the most since its own turn waits
            v = max(on, key=lambda j: j.turn)
            if v.turn >= TURN: on.remove(v); v.on = False; v.off_since = now; j = off.pop(0); j.on = True; j.turn = 0; on.append(j); self.stats["turns"] += 1
        return on

    def _grow(self, js, extra):
        """the conversations of js go forward by at most `extra` positions (a number, or one each): the blocks they need, or somebody leaves"""
        ex = extra if isinstance(extra, dict) else {id(j): extra for j in js}
        while True:
            miss = sum(max(0, self.fixed + self._need(len(j.conv.fed) + ex[id(j)]) - j.conv.S.blocks()) for j in js if j.conv is not None and j.conv.S is not None)
            if self._room(miss): return True
            v = [o for o in self.run if o.phase in ("write", "read") and o.conv.S is not None and (o not in js or len(js) > 1) and not (self.reading and o in self.reading)]
            if not v: return False
            o = max(v, key=lambda o: o.t_in)
            if not self._swap(o): self._fail(o, NO_HOST)               # this one only: the others go on
            if o in js: js.remove(o)

    def _pass(self):
        """one group pass: the next tokens of the answers being written, and the ends of the prompts just read"""
        rd = self.reading or (); W = [j for j in self._writers()]; tails = sorted([j for j in self.run if j.phase == "read" and j not in rd and j.tail()], key=lambda j: j.t_in)
        js = W + tails
        if not js: return False
        if not self._grow(js, 16):
            if not rd: raise RuntimeError(FULL)
            # a prompt is being read and takes the room: the answers wait in host memory until it is done (0.5.8+: the reading was refused, "the memory of the conversations is full")
            for j in list(js):
                if not self._swap(j): self._fail(j, NO_HOST)
            return False
        W = [j for j in W if j in js]; tails = [j for j in tails if j in js]; items = []; rows = 0
        for j in W[:16]:
            d = j.dr[:max(0, min(self.EACH - 1, j.max_new - len(j.out), self.be.eng.ctx - len(j.conv.fed) - 2))]
            if len(W) + sum(len(x.dr) for x in W) > self.ROWS: d = []
            items.append((j, [j.last] + d)); rows += 1 + len(d)
        for j in tails:
            k = min(self.EACH, j.left(), self.ROWS - rows)
            if k <= 0 or len(items) >= 16: break
            p = len(j.conv.fed); items.append((j, j.ids[p:p + k])); rows += k
        if not items: return False
        t0 = time.perf_counter(); K = max(20, max(j.K for j, _ in items)); S = [j.conv.S for j, _ in items]
        lap = [t0]; mark = lambda: lap.append(time.perf_counter())
        try: V = self.G.verify(S, [t for _, t in items], K); mark()
        except RuntimeError as ex:
            for j, _ in items: self._fail(j, ex)
            return True
        keep, nxt, want, news = [], [], [], []
        for (j, tk), (v, ix) in zip(items, V):
            p = len(j.conv.fed)
            if j.phase == "read":
                keep.append(len(tk)); f = j.ids[p + 1:p + 1 + len(tk)]; new = []
                if p + len(tk) == j.n: new = [j.draw(v[-1], ix[-1], 0)]; f = list(f) + new
                nxt.append(f); news.append((new, 0)); want.append(bool(new) and j.depth > 0 and new[0] not in j.stop and j.max_new > 1)
            else:
                b = len(j.out); new = []; a = 0; d = tk[1:]
                for i in range(len(d) + 1):
                    t = j.draw(v[i], ix[i], b + i); new.append(t)
                    if i < len(d) and t == d[i]: a += 1
                    else: break
                keep.append(a + 1); nxt.append(new); news.append((new, a)); j.passes += 1; j.drafted += len(d); j.accepted += a
                want.append(j.depth > 0 and not any(t in j.stop for t in new) and b + len(new) < j.max_new)
        try:
            mark(); self.G.commit(S, keep); mark()
            for x, (new, a) in zip(S, news):                       # the table rows of the next tokens are asked from the disk while the drafts are made
                if new: x.ple_prefetch([new[-1]])
            mark()
            F = self.G.feed(S, [0] * len(S), nxt, K, want=want) if self.m.mtp_on else None; mark()
        except RuntimeError as ex:
            for j, _ in items: self._fail(j, ex)
            return True
        dt = time.perf_counter() - t0; wrote = 0; now = time.time()
        for i, (j, tk) in enumerate(items):
            c = j.conv; new, a = news[i]; reading = j.phase == "read"
            if reading:
                p = len(c.fed); c.fed += j.keys[p:p + len(tk)]
                if 0 < j.left() <= TAIL: self._checkpoint(c)
            else: c.fed += tk[:a + 1]; c.gen += a + 1
            if not new: continue
            if reading: j.phase = "write"; j.t_first = now; self._progress(j, True); j.on = False; j.off_since = 0.0
            else: wrote += len(new)
            j.dr = [j.draft(F[i][0], F[i][1], len(j.out) + len(new))] if F is not None and F[i] is not None and want[i] else []
            if j.dr: c.S.ple_prefetch([new[-1]] + j.dr, 1)
            fin = None
            for t in new:
                j.out.append(t); j.turn += 1
                self.eng._emit(j.st, [dict(kind="token", token_ids=[t])] + j.parser.feed(t))
                if t in j.stop: fin = "tool_calls" if j.parser.calls else "stop"
                elif j.parser.stopped: fin = "stop"
                elif len(j.out) >= j.max_new or len(c.fed) + 2 >= self.be.eng.ctx: fin = "length"
                if fin: break
            j.last = new[-1]
            if fin: self._finish(j, fin)
        if VERBOSE:
            q = self.__dict__.setdefault("_lap", [[0.0, 0.0] for _ in range(5)])
            for i in range(5): d = lap[i + 1] - lap[i]; q[i][0] += d; q[i][1] = max(q[i][1], d)
            self._watch(dt, len(items), rows)
        self.stats["passes"] += 1; self.stats["rows"] += rows; self.stats["tokens"] += wrote; nw = sum(1 for j, _ in items if j in W); self.stats["max_writers"] = max(self.stats["max_writers"], nw)
        if self.reading: self.t_read = now
        if nw and len(items) == nw and now - self.t_read > 1.0:            # the speed of nw answers at once (not the first passes of a shape: its graph is being made)
            r = self.rate.setdefault(nw, [wrote / nw, collections.deque(maxlen=48), 0.0])
            if now - r[2] > FRESH: r[1].clear()
            r[0] += 0.03 * (wrote / nw - r[0]); r[1].append(dt); r[2] = now
        return True

    def _watch(self, dt, n, rows):
        """a log line every 5 s of writing: where the time of the passes goes"""
        w = self.__dict__.setdefault("_w", [time.time(), 0, 0, 0, 0.0, 0.0]); w[1] += 1; w[2] += n; w[3] += rows; w[4] += dt; w[5] = max(w[5], dt)
        if time.time() - w[0] < 5.0: return
        from ..q4 import placement as pl
        t = self.m.gpu_times(True); x = self.m.xc_stats(True); h = self.m.xh_stats(True); k = 1e3 / w[1]; cg = int(self.m.gpu_graph_info()["graph_captures"]); w.append(cg - self.__dict__.get("_cg", 0)); self._cg = cg
        self.be.log(f"[writing] {w[1]} passes, {w[2] / w[1]:.1f} answers {w[3] / w[1]:.1f} rows each: {k * w[4]:.0f} ms (worst {1e3 * w[5]:.0f}, {w[6]} shapes captured); table {k * t['pass_ple_rows']:.0f}, card {k * (t['pass_launch'] + t['pass_wait']):.0f}, drafts {k * (t['mtp_launch'] + t['mtp_wait']):.0f} ms; "
                    f"experts per pass: {x['copied'] / w[1]:.0f} copied, {h['experts'] / w[1]:.0f} by the processor ({k * h['seconds']:.0f} ms); memory free {pl.free_ram() / 1e9:.1f} GB, kept {sum(c.ram() for c in self.convs) / 1e9:.1f} GB")
        self.be.log("[laps] " + ", ".join(f"{n} {k * a:.0f} (worst {1e3 * b:.0f})" for n, (a, b) in zip(("verify", "draw", "commit", "prefetch", "feed"), self._lap)) + f" ms; inputs {k * t['pass_inputs']:.1f}, commit {k * t['commit']:.1f}, draft inputs {k * t['mtp_inputs']:.1f}"); self._lap = [[0.0, 0.0] for _ in range(5)]
        self._w = [time.time(), 0, 0, 0, 0.0, 0.0]

    def _share(self, js):
        """the part of the time the answers being written get while js are read. Few tokens to read: half, it is over in two or three
        seconds. A long prompt: what keeps the answers near min_speed, three quarters at most"""
        if sum(j.left() for j in js) <= 4096: return self.share
        v = self._speed(max(1, min(self.max_writers, sum(1 for j in self.run if j.phase == "write"))))
        return self.share if not v else min(0.75, max(self.share, 1.1 * self.min_speed / v))

    def _read(self, rd):
        """one group reading; the answers being written go on between its layers"""
        now = time.time(); rd = sorted(rd, key=lambda j: j.left() - 300.0 * (now - j.t_in)); busy = any(j.phase == "write" for j in self.run)
        def part(j):
            """what is left to read of j by groups, up to the end of a common beginning (the state is kept there)"""
            p = len(j.conv.fed); k = (j.n - 1 - p) // 16 * 16
            for l in j.snaps:
                if l - p >= 16: k = min(k, (l - p) // 16 * 16)
            return k
        rd = [(j, part(j)) for j in rd[:16]]; short = any(16 <= k <= SHORT for _, k in rd); pick = []
        room = min(self.lim, 2048) if busy or short or self.wait else self.lim        # (2 048 tokens at once cost as little each as 4 096, and the others wait half as long)
        for j, k in rd:
            k = min(k, room) // 16 * 16
            if k > SHORT and short: k = min(k, max(0, room - sum(min(x, SHORT) for o, x in rd if o is not j and 16 <= x <= SHORT)) // 1024 * 1024)      # a long prompt fills what the short ones leave
            if k >= 16: pick.append((j, k)); room -= k
        if not pick: return
        js = [j for j, _ in pick]; self.reading = js
        try:
            while not self._grow(list(js), {id(j): k + 16 for j, k in pick}):
                if len(pick) == 1: raise RuntimeError(FULL)
                pick.pop(); js.pop()                               # (that one goes in the next reading)
            t0 = time.time(); wrote = [0.0]; n0 = self.stats["passes"]
            for j, k in pick:
                p = len(j.conv.fed); a = j.ids[p + k:p + 2 * k + 64]
                if a: j.conv.S.ple_prefetch(a)
            def between(li):
                self._pull(); self._images()
                if all(j.req.request_id in self.eng._cancelled for j in js): return 1
                if self.wait: self._queue(inside=True)
                share = self._share(js)
                while wrote[0] <= share * (time.time() - t0) and any(o.phase == "write" or (o.phase == "read" and o not in js and o.tail()) for o in self.run):
                    t = time.time()
                    if not self._pass(): break
                    wrote[0] += time.time() - t
                return 0
            from ..q4.native import Q4Stopped
            toks = [j.ids[len(j.conv.fed):len(j.conv.fed) + k] for j, k in pick]; nx = [j.ids[len(j.conv.fed) + k] for j, k in pick]
            try: got = self.G.sweep([j.conv.S for j in js], toks, nx, between)
            except Q4Stopped:
                for j in js: self._void(j.conv)
                return
            if got is None:                                          # this reader cannot read several prompts at once: one after the other
                got = []
                for j, k, t, x in zip(js, [k for _, k in pick], toks, nx): self.G.read(j.conv.S, t, x); got.append(k)
        except RuntimeError as ex:
            for j in js: self._fail(j, ex)
            return
        finally: self.reading = False
        if not any(got):                                             # more than the buffers of the reading take on this card: smaller readings from now on
            r = self.G.rows()
            if 0 < r < min(self.lim, sum(k for _, k in pick)): self.lim = r; return
        dt = time.time() - t0; self.stats["readings"] += 1; self.stats["read_tokens"] += sum(got); self.stats["read_seconds"] += dt - wrote[0]
        if VERBOSE: self.be.log(f"[reading] asked {[k for _, k in pick]} read {got} at {[len(j.conv.fed) for j in js]} in {dt:.2f} s, writing {wrote[0]:.2f} s meanwhile ({self.stats['passes'] - n0} passes); slots {self.m.vm_info()['slots']}")
        for j, g in zip(js, got):
            c = j.conv; p = len(c.fed); c.fed += j.keys[p:p + g]
            if not g: j.pass_until = p + 16
            if len(c.fed) in j.snaps: self._snapshot(c)
            j.snaps = {l for l in j.snaps if l > len(c.fed)}
            if j.left() <= TAIL or not c.cks or len(c.fed) - c.cks[-1][0] >= 8192:
                if not any(a < len(c.fed) < b for a, b in j.images): self._checkpoint(c)
            self._progress(j)

    def _void(self, c):
        """a reading was stopped in the middle: the conversation goes back to its last checkpoint"""
        if c.cks: pos, b = c.cks[-1]; c.S.load(b); del c.fed[pos:]
        else: c.S.reset(); c.fed = []

    def _progress(self, j, force=False):
        now = time.time(); p = min(len(j.conv.fed), j.n)
        if j.n - j.reused > 256 and (force or now - j.t_prog >= 1.0):
            j.t_prog = now; self.eng._emit(j.st, [dict(kind="progress", data=dict(total=j.n, cache=j.reused, processed=p - j.reused, time_ms=int(1e3 * (now - j.t_in))))])

    # ------------------------------------------------------------------ the end of a request
    def _finish(self, j, finish):
        ev = j.parser.finish()
        if ev: self.eng._emit(j.st, ev)
        c = j.conv; c.think = finish != "tool_calls" and bool(j.parser.text.get("reasoning")); c.used = time.time(); c.job = None; self.ver += 1
        if j in self.run: self.run.remove(j)
        if len(c.fed) < 64: self._forget(c)
        self._done(j, finish)

    def _done(self, j, finish):
        now = time.time(); tf = j.t_first or now; gen = now - tf if j.out else 0.0
        st = dict(prompt_tokens=j.n, prefix_reused=j.reused, prefix_mode=j.how, prefix_common=j.common, slot=j.conv.name if j.conv else "-", prefill_tokens=j.n - j.reused,
                  prefill_s=tf - (j.t_place or j.t_in), queue_s=(j.t_place or now) - j.t_in, images_s=round(j.t_img, 2), ttft_s=tf - j.t_in, generated=len(j.out), gen_s=gen, decode_tok_s=(len(j.out) - 1) / gen if gen > 0 and len(j.out) > 1 else 0.0,
                  finish=finish, batched=True, speculation=dict(mode="mtp" if j.depth else "off", depth=j.depth, passes=j.passes, drafted=j.drafted, accepted=j.accepted, tokens_per_pass=round((len(j.out) - 1) / max(1, j.passes), 3)),
                  sampling=dict(j.samp, seed=j.seed), prompt_ids=j.ids)
        if j.guard is not None:
            st["reasoning"] = j.guard.stats()
            if j.guard.why: self.be.counters["reasonings_closed"] += 1
        self.eng._complete(j.req, j.st, j.out, st, finish, j.parser)

    def _drop(self, j):
        """the request goes, and its conversation with it (its state may be broken)"""
        if j in self.run: self.run.remove(j)
        if j in self.wait: self.wait.remove(j)
        c = j.conv
        if c is not None: c.job = None; self._forget(c)

    def _fail(self, j, ex):
        if re.search(r"CUDA error (700|702|719|999)\b", str(ex)):    # the driver has closed this program's access to the card: nothing works any more until it is started again
            if not self.lost: self.lost = True; print("\nThe graphics card stopped answering this program: restart `formic serve`. (" + str(ex) + ")", flush=True)
            ex = "the graphics card stopped answering: restart the server (" + str(ex) + ")"
        self._drop(j); self.eng._error(j.req, j.st, EngineError(str(ex), "server_error"))

    def info(self):
        v = self.m.vm_info(); live = [c for c in list(self.convs) if c.S is not None]
        return dict(waiting=len(self.wait), reading=sum(1 for j in list(self.run) if j.phase == "read"), writing=sum(1 for j in list(self.run) if j.phase == "write"), moved=sum(1 for j in list(self.run) if j.phase == "swap"),
                    conversations=dict(on_card=len(live), in_host_memory=sum(1 for c in list(self.convs) if c.blob is not None and not c.snap), on_disk=sum(1 for c in list(self.convs) if c.on_disk), beginnings=sum(1 for c in list(self.convs) if c.snap),
                                       tokens_on_card=sum(len(c.fed) for c in live), host_bytes=sum(c.ram() for c in list(self.convs)), disk_bytes=self.disk_bytes),
                    memory=dict(blocks=v["blocks"], free=v["free"], expert_slots=v["slots"]), min_speed=self.min_speed,
                    speed_each={k: round(self._speed(k), 1) for k, r in sorted(self.rate.items()) if len(r[1]) >= 8}, **{k: (round(x, 1) if isinstance(x, float) else x) for k, x in self.stats.items()})
