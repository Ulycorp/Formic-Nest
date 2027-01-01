"""Formic Muse 1.5: loading of a version (3bits, 4bits), passes of up to 16 tokens on the card, keys and values of the conversations.

    m = MuseModel(directory); st = m.new_state(32768); ids, vals = m.forward(st, tokens)      # best logits after the last token
The matrices are read in the FG format (kernels.py); the embedding table stays in host memory, only the rows of the tokens go to the card."""
import ctypes as C, json, math, os, struct as _st, sys, threading, time
import numpy as np
from .cuda import PAGE, CudaError, Device, Region, struct, u64
from . import kernels as K
from ..q4.placement import free_ram

H, I, QD, NL, V = 6656, 19968, 4096, 52, 202048
WINDOW = 2048; TOP = 64; TOPM = 512
i32, f32 = C.c_int, C.c_float
Lin = struct("Lin", Y=u64, cnt=u64, ep=u64, ec=u64, ev=u64, X=u64, R=i32, ng=i32, T8=i32, b=f32 * 4)
FgP = struct("FgP", D=u64, LUT=u64, X=u64, Y=u64, tiles=i32, ng=i32, R=i32)
XhP = struct("XhP", a=u64, b=u64, n=i32)
HcP = struct("HcP", h=u64, Y=u64, n=i32, R=i32, T=i32)
SumP = struct("SumP", L=Lin, out=u64)
SmsP = struct("SmsP", L=Lin, out=u64, h=u64, w1=u64, st=u64, big=u64)
NrsP = struct("NrsP", y=u64, h=u64, X=u64, w1=u64, w2=u64, st=u64, big=u64, c=u64, e1=f32, e2=f32)
EmbP = struct("EmbP", rows=u64, tab=u64, xp=u64, xe=u64, h=u64, base=f32, words=i32, L=i32, nrm=i32, T=i32)
NrmP = struct("NrmP", L=Lin, h=u64, X=u64, w1=u64, w2=u64, c=u64, e1=f32, e2=f32)
QkvP = struct("QkvP", L=Lin, Q=u64, K=u64, V=u64, sc=u64, c=u64, R=i32, rope=i32, qs=f32, theta=f32)
AttP = struct("AttP", Q=u64, K=u64, V=u64, sc=u64, N=u64, c=u64, R=i32, win=i32, S=i32, T8=i32)
AtoP = struct("AtoP", L=Lin, N=u64, X=u64, c=u64, S=i32)
ActP = struct("ActP", L=Lin, X=u64, c=u64)
LgtP = struct("LgtP", L=Lin, out=u64, c=u64, V=i32, mult=f32, cap=f32)
TopP = struct("TopP", l=u64, id=u64, val=u64, n=u64, z=u64, c=u64, V=i32, K=i32, M=i32, cap=f32)
MovP = struct("MovP", y=u64, f=u64, nl=i32, fR=i32, pos=i32, n=i32, s=C.c_uint8 * 64)
Lay = np.dtype([("K", "<u8"), ("V", "<u8"), ("sc", "<u8"), ("R", "<i4"), ("b8", "<i4")])
CapP = struct("CapP", h=u64, f=u64, c=u64, R=i32, taps=i32, tap=i32)


def find(path, name):
    """a file of the model that is not a matrix (config.json, tokenizer.json...): in the package, or next to it"""
    r = os.path.realpath(path)
    for d in (path, os.path.join(path, "model"), os.path.join(os.path.dirname(r), "muse_fichiers")):
        if os.path.isfile(os.path.join(d, name)): return os.path.join(d, name)
    raise FileNotFoundError(f"{name} not found in {path}")


def find_drafter(path):
    for d in (os.path.join(path, "drafter"), os.path.join(os.path.dirname(os.path.realpath(path)), "brouillon")):
        if os.path.isfile(os.path.join(d, "index.json")): return d
    return None


class Tensors:
    """a safetensors file, mapped"""
    def __init__(self, path):
        with open(path, "rb") as f: n = _st.unpack("<Q", f.read(8))[0]; self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None); self.mm = np.memmap(path, np.uint8, "r"); self.base = 8 + n

    def __call__(self, name, dt):
        h = self.head[name]; a, b = h["data_offsets"]; return np.frombuffer(self.mm, dt, (b - a) // np.dtype(dt).itemsize, self.base + a).reshape(h["shape"])

    def bf16(self, name): return (self(name, "<u2").astype(np.uint32) << 16).view(np.float32)


class Package:
    def __init__(self, path):
        self.path = path; self.ix = json.load(open(os.path.join(path, "index.json"), encoding="utf-8")); self.files = {}
        if self.ix.get("format") != "FG1": raise ValueError(f"{path}: format {self.ix.get('format')!r} (FG1 expected)")
        self.wait = {}

    def ahead(self, room):
        """reads the files from the disk one after the other, in the order they are used, as far as `room` bytes of memory go: page by page, as the
        matrices are looked at, a disk that gives 1.4 GB/s gives ten times less"""
        n = [x for x in os.listdir(self.path) if x.endswith(".safetensors")]; z = lambda x: os.path.getsize(os.path.join(self.path, x)); n.sort(key=lambda x: (x.startswith("vision"), not x.startswith("tables"), not x.startswith("couche"), x)); n = [x for x, t in zip(n, np.cumsum([z(x) for x in n])) if t < room]
        self.wait = {x: threading.Event() for x in n}

        def run():
            b = memoryview(bytearray(8 << 20))
            for x in n:
                try:
                    with open(os.path.join(self.path, x), "rb", buffering=0) as f:
                        while f.readinto(b): pass
                except OSError: pass
                self.wait[x].set()
        threading.Thread(target=run, daemon=True).start()

    def file(self, name):
        if name in self.wait: self.wait[name].wait(60)
        if name not in self.files: self.files[name] = Tensors(os.path.join(self.path, name))
        return self.files[name]

    def matrix(self, name):
        """-> version, base, words [tiles, groups, W, 32], extremes, first extreme of each tile"""
        m = self.ix["matrices"][name]; f = self.file(m["fichier"]); return m["version"], float(m["base"]), f(name + "|mots", "<u4"), f(name + "|ext", "<u4"), f(name + "|tuiles", "<i4")

    def raw(self, name): return self.file(self.ix["bruts"][name]).bf16(name)
    def table(self, version): return self.file("tables.safetensors")(version, "<u2")


def extremes(words, ext, first):
    """list of a matrix -> row pointers, columns, values (without the scale of the matrix), sorted by row"""
    tiles = words.shape[0]; t = np.repeat(np.arange(tiles), np.diff(first)); col = (ext >> 16).astype(np.int64); r = ((ext >> 11) & 31).astype(np.int64); d = (ext & 0x7ff).astype(np.int64); d = np.where(d >= 1024, d - 2048, d)
    b = (words[t, col >> 8, 0, r] >> 24).astype(np.float64); v = (np.exp2((b - 128) / 16) * d / 32).astype(np.float32); row = t * 32 + r; o = np.lexsort((col, row))
    return np.bincount(row, minlength=tiles * 32), col[o].astype(np.uint16), v[o]


class Fused:
    """matrices with the same input and the same format, read by one launch"""
    def __init__(self, m, names):
        d = m.dev; q = [m.pkg.matrix(n) for n in names]; assert len({x[0] for x in q}) == 1, names
        self.version = q[0][0]; self.ng = q[0][2].shape[1]; self.tiles = sum(x[2].shape[0] for x in q); self.rows = 32 * self.tiles; self.bases = [x[1] for x in q]
        self.words = q[0][2].shape[2]; self.nbytes = self.tiles * self.ng * self.words * 128; self.parts = [x[2] for x in q]
        e = [extremes(x[2], x[3], x[4]) for x in q]; self.ep = d.buf(np.concatenate([[0], np.cumsum(np.concatenate([x[0] for x in e]))]).astype(np.uint32))
        self.ec = d.buf(np.concatenate([x[1] for x in e])); self.ev = d.buf(np.concatenate([x[2] for x in e])); self.D = self.host = 0; self.far = False                                  # far: left in host memory
        self.split(m, self.tiles)

    def split(self, m, cut):
        """the tiles before `cut` are computed by the card, the others by the processor (one partial sum)"""
        d = m.dev; k = self.tiles, self.ng, cut; self.cut = cut
        if k in m.cnts: self.cnt, self.segs, self.blocks = m.cnts[k]; return
        N = cut * self.ng; self.blocks = max(1, min(m.warps, N) // 16); W = self.blocks * 16               # no more warps than groups: every partial sum counted is written
        w = lambda u: ((u + 1) * W - 1) // N; t = np.arange(cut, dtype=np.int64); cnt = np.concatenate([w((t + 1) * self.ng - 1) - w(t * self.ng) + 1, np.ones(self.tiles - cut, np.int64)])
        self.segs = int(cnt.max()); assert self.segs < 256; self.cnt = d.buf(cnt.astype(np.uint8)); m.cnts[k] = self.cnt, self.segs, self.blocks

    def fg(self, m, pkg, T8, D, X, Y):
        """the launch of its product: partial sums in Y"""
        f, lut = m.kernel_of(pkg, self.version, T8 // 8); m.dev.launch(f, self.blocks, 512, FgP(D, lut, X, Y, self.cut, self.ng, self.rows))

    @staticmethod
    def upload_all(m, items):
        if not items: return
        for x, p in zip(items, m.dev.arena([x.nbytes for x in items])): x.D = p; x.upload(m)
        m.dev.stage_free()

    def upload(self, m):
        o = 0
        for p in self.parts: m.dev.put_big(self.D + o, p); o += p.nbytes

    def park(self, m):
        """its words stay in page-locked host memory: they cross to the card at each pass (Feed)"""
        self.far = True; o = 0
        if self.host: return
        self.host, a = m.dev.host(self.nbytes)
        for p in self.parts: a[o:o + p.nbytes] = np.ascontiguousarray(p).reshape(-1).view(np.uint8); o += p.nbytes


class Feed:
    """the matrices left in host memory, in the order of a pass: a second stream copies them ahead into `n` places on the card, while the layers before them
    are computed, and the first ones of the next pass while the drafter works. In a pass of a few tokens the processor computes the last rows of each
    matrix itself: they do not cross. A block of a prompt has them all cross, in two pieces"""
    def __init__(self, m, size, n=2):
        d = self.d = m.dev; self.n = n; self.up = d.new_stream(); self.size = size; self.slot = [d.alloc(size) for _ in range(n)]; self.ready, self.free = [d.event() for _ in range(n)], [d.event() for _ in range(n)]; self.sent = self.used = self.base = 0

    def set(self, items):
        """the matrices that cross from now on"""
        self.d.sync(self.up); self.items = items; self.mode = None; z = lambda F, t: t * F.ng * F.words * 128
        self.lists = dict(pas=[(F.host, z(F, F.cut)) for F in items], block=[p for F in items for p in ((F.host, z(F, F.cut)), (F.host + z(F, F.cut), z(F, F.tiles - F.cut))) if p[1]])
        assert max(b for x in self.lists.values() for _, b in x) <= self.size; self.nbytes = sum(F.nbytes for F in items); self.crossing = sum(b for _, b in self.lists["pas"])

    def begin(self, mode="pas"):
        if mode != self.mode: self.mode = mode; self.list = self.lists[mode]; self.base = self.used = self.sent
        while self.sent < self.used + self.n: self._send()

    def _send(self):
        d = self.d; s = self.sent % self.n; a, b = self.list[(self.sent - self.base) % len(self.list)]
        if self.sent >= self.n: d.wait(self.free[s], self.up)
        d.put_async(self.slot[s], a, b, self.up); d.record(self.ready[s], self.up); d.flush(self.up); self.sent += 1

    def take(self): s = self.used % self.n; self.d.wait(self.ready[s], self.d.stream); return self.slot[s]
    def done(self): self.d.record(self.free[self.used % self.n]); self.d.flush(self.d.stream); self.used += 1; self._send()


class Helper:
    """the processor of the computer: products of the last rows of the matrices that stay in its memory (native/muse_cpu.inc)"""
    def __init__(self, m, threads=0):
        from .. import native as qn
        l = self.l = qn.lib(); l.fm_muse_open.restype = C.c_void_p; self.m = m; d = m.dev; self.threads = threads or max(1, (os.cpu_count() or 2) // 2); self.h = C.c_void_p(l.fm_muse_open(self.threads, 5000)); self.lut = {}
        self.x, _ = d.host(m.T8 * I * 2); self.y, _ = d.host(m.T8 * I * 2 * 4); self.ev = d.event()

    def table(self, v):
        if v not in self.lut: t = (self.m.pkg.table(v).reshape(-1).astype(np.uint32) << 16).view(np.float32); s = float(np.abs(t).max()) / 2047; self.lut[v] = np.rint(t / s).astype(np.int16).view(np.int32).copy(), s
        return self.lut[v]

    def product(self, F, T, X=None):
        q, s = self.table(F.version); off = F.cut * F.ng * F.words * 128
        if self.l.fm_muse_product(self.h, C.c_void_p(F.host + off), F.tiles - F.cut, F.ng, F.words, q.ctypes.data_as(C.c_void_p), f32(s), C.c_void_p(self.x), T, C.c_void_p(self.y), (F.tiles - F.cut) * 32): raise RuntimeError("product on the processor")

    def close(self): self.l.fm_muse_close(self.h)

    def share(self, F):
        """measures both sides: the part of the processor must end with the crossing of the others, after the ~1.15 ms the card takes for the layer"""
        import time as t_; d = self.m.dev; p = d.alloc(F.nbytes); T = min(16, self.m.T8); C.memset(self.x, 0, T * I * 2); F.cut = 0
        def ms(f):
            """best of the last runs: the link of an idle card and the cores of an idle processor need some 50 ms to reach their speed"""
            z = []; best = 1e9; a = e = t_.perf_counter()
            while len(z) < 12 or (t_.perf_counter() < e + 0.15 and e < a + 2):
                t = t_.perf_counter(); f(); x = t_.perf_counter(); z.append(x - t)
                if z[-1] < 0.97 * best: best = z[-1]; e = x                   # still getting faster
            z = z[len(z) // 2:]; return sorted(z)[len(z) // 4] * 1e3
        self.up, self.ms = ms(lambda: (d.put_async(p, F.host, F.nbytes), d.sync())), ms(lambda: self.product(F, T)); d.free(p); F.cut = F.tiles; self.size = F.nbytes; self.log = f"matrix of {F.nbytes / 1e6:.0f} MB: {self.up:.1f} ms to cross, {self.ms:.1f} ms on {self.threads} threads"

    def part(self, F, more=0):
        """tiles of F for the processor; more: bytes of other matrices that cross for each one like F"""
        a = min(0.5, max(0.0, (self.up * (1 + more / self.size) - 1.15) / (self.up + self.ms))); return 0 if a < 0.08 else int(round(F.tiles * a / 4)) * 4


class State:
    """keys and values of one conversation, in 8 bits (or bf16): the last 2048 positions for the sliding layers, all of them for the others"""
    STEP = 16384                                                         # positions of a page of 2 MB of keys (or values) of a kv head
    def __init__(self, m, ctx, block=64, kv8=True):
        self.m = m; self.ctx = (int(ctx) + 31) // 32 * 32; self.ring = min(self.ctx, (WINDOW + block + 31) // 32 * 32); self.pos = 0; d = m.dev; sl = [l for l in range(m.nl) if not m.full[l]]; self.eb = 128 if kv8 else 256; r = self.ring * 2 * self.eb; z = self.ring * 16 if kv8 else 0
        self.slide_bytes = len(sl) * (2 * r + z); self.slide = d.alloc(self.slide_bytes, True); self.k, self.v, self.sc = [0] * m.nl, [0] * m.nl, [0] * m.nl; self.grow = []; self.epoch = m.epoch       # grow: (address, bytes per position) of what follows the context
        for i, l in enumerate(sl): self.k[l] = self.slide + i * (2 * r + z); self.v[l] = self.k[l] + r; self.sc[l] = self.v[l] + r if kv8 else 0
        self.cap = self.R = self.ctx; self.regions = []
        if m.order and kv8: self.R = -(-self.ctx // self.STEP) * self.STEP; self.cap = 0
        for l in range(m.nl):
            if not m.full[l]: continue
            n = self.R * self.eb; g = [Region(d, n, 2) for _ in range(2)] if not self.cap else []; self.regions += g
            if g: self.k[l], self.v[l] = (x.base for x in g)
            else: self.k[l], self.v[l] = d.alloc(2 * n, True), d.alloc(2 * n, True)
            self.sc[l] = d.alloc(self.R * 16, True) if kv8 else 0                  # (zeros: what is read before it is written must be a number, 0 x NaN is not 0)
            self.grow += [(p + h * n, self.eb) for p in (self.k[l], self.v[l]) for h in (0, 1)] + ([(self.sc[l] + h * self.R * 4, 4) for h in range(4)] if kv8 else [])
        self.graphs = {}; self.draft = None; self.lay = d.buf(np.array([(self.k[l], self.v[l], self.sc[l], self.rows(l), int(self.sc[l] != 0)) for l in range(m.nl)], Lay))
        if self.regions: self.fit(1)

    def fit(self, n):
        """memory for n positions: what a longer conversation takes, matrices leave (they cross at each pass); they come back when it is much shorter"""
        if not self.regions: return
        c = min(self.R, -(-max(1, n) // self.STEP) * self.STEP)
        if self.cap - self.STEP <= c <= self.cap and self.cap and (c == self.cap or c > self.STEP): return
        x = lambda c: (c // self.STEP - 1) * PAGE * 2 * len(self.regions); self.m.dev.sync()
        if c > self.cap: self.m.level(x(c), x(c) - x(self.cap))
        for g in self.regions: g.to(c * self.eb)
        if c < self.cap: self.m.level(x(c))
        self.cap = c

    @staticmethod
    def need(ctx, block, nl=NL, full=13): return (nl - full) * 528 * min(ctx, WINDOW + block) + full * 528 * ctx

    @staticmethod
    def scales(m, ctx): return 16 * ctx * sum(m.full)                        # they do not follow the length of the conversation

    @staticmethod
    def bytes(m, ctx, block): return State.need(ctx, block, m.nl, sum(m.full))

    def rows(self, l): return self.R if self.m.full[l] else self.ring
    def reset(self):
        self.pos = 0
        if self.draft: self.draft.done = self.draft.start = 0

    def free(self):
        d = self.m.dev
        for g in self.graphs.values(): d.drop(g)
        for p in [self.slide, self.lay] + [x for l in range(self.m.nl) if self.m.full[l] for x in (self.k[l], self.v[l], self.sc[l]) if x]: d.free(p)              # (nothing for the addresses of a region)
        for g in self.regions: g.free()
        self.regions = []
        if self.draft: self.draft.free(d)
        self.graphs = {}; self.grow = []; self.draft = None


class MuseModel:
    FLOOR = 0.215e9 if sys.platform == "win32" else 0.08e9                    # bytes to keep free on the card (measured on Windows: at 0.19 GB the blocks of a prompt are 3 times slower)

    def __init__(self, path, layers=NL, device=0, config=None, log=lambda *a: None, room=None, tmax=None, cpu=None, place=True, limit=0):
        """room: bytes to leave free on the card once the matrices are there (drafter, conversations...); what does not fit stays in host memory and
        crosses at each pass. place=False: `place` is called later, once the rest is on the card"""
        t0 = time.time(); self.pkg = Package(path); self.pkg.ahead(free_ram() - 3e9); self.dev = d = Device(device, limit); self.warps = d.sms * 16; self.nl = layers
        if not d.tensor_cores: raise CudaError(f"{d.name}: Formic Muse needs the Tensor Cores of an RTX card (RTX 20 or later); Formic V2 Flash and Formic V1.5 run without them")
        cfg = json.load(open(config or find(path, "config.json"), encoding="utf-8"))["text_config"]; self.cfg = cfg
        self.full = [t == "full_attention" for t in cfg["layer_types"]]; self.rope = [bool(t) for t in cfg["layer_rope_theta"]]
        self.fg = {}; self.lut = {}; self.cnts = {}; self.epoch = 0
        self.text = d.module(K.TEXT); self.ctl = d.alloc(784, True); self.hctl, self.actl = d.host(1 << 20)
        P = "model.language_model."; w = lambda n, c=True: d.buf((self.pkg.raw(P + n + ".weight") + (1.0 if c else 0.0)).astype(np.float32)); self.layers = []
        for l in range(layers):
            a = f"{P}layers.{l}."; s, f = a + "self_attn.", a + "mlp."
            self.layers.append(dict(qkvg=Fused(self, [s + x + "_proj.weight" for x in ("q", "k", "v", "gate")]), o=Fused(self, [s + "o_proj.weight"]), gu=Fused(self, [f + "gate_proj.weight", f + "up_proj.weight"]),
                                    d=Fused(self, [f + "down_proj.weight"]), n1=w(f"layers.{l}.input_layernorm"), n2=w(f"layers.{l}.post_attention_layernorm"), n3=w(f"layers.{l}.pre_feedforward_layernorm"), n4=w(f"layers.{l}.post_feedforward_layernorm")))
        self.norm = w("norm", False); head = next(n for n in self.pkg.ix["matrices"] if "lm_head" in n); self.head = Fused(self, [head]); self.nf = [x for L in self.layers for x in (L["qkvg"], L["o"], L["gu"], L["d"])] + [self.head]
        # the table of the tokens: compressed, in host memory
        v, b, words, ext, first = self.pkg.matrix(P + "embed_tokens.weight"); self.emb = (words, b); self.emb_tab = d.buf(self.pkg.table(v).reshape(-1)); self.emb_v = self.pkg.ix["versions"][v]
        t = np.repeat(np.arange(words.shape[0]), np.diff(first)); row = t * 32 + ((ext >> 11) & 31).astype(np.int64); o = np.argsort(row, kind="stable"); self.emb_x = ext[o].copy(); self.emb_p = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=V))])
        # buffers of a pass: 16 tokens, 32 when a good part of the matrices crosses at each pass (a pass then costs nearly the same for 32)
        total = sum(x.nbytes for x in self.nf); free = d.memory()[0] - (room or 0) - (60 << 20); T8 = self.T8 = tmax or (32 if room is not None and total - free > 1.2e9 and (cpu is False or (os.cpu_count() or 2) < 12) else 16)            # 32 tokens cost the processor twice the time of 16 for ~9 % more accepted
        self.h = d.alloc(T8 * H * 4, True); self.x_h = d.alloc(T8 * H * 2, True); self.x_o = d.alloc(T8 * QD * 2, True); self.x_d = d.alloc(T8 * I * 2, True); self.q = d.alloc(T8 * QD * 2, True)
        self.y = d.alloc(max(x.segs * x.rows for x in self.nf) * T8 * 4); self.y1_bytes = 2 * I * T8 * 4; self.y1 = d.alloc(self.y1_bytes); self.st = d.alloc(T8 * H // 256 * 16); self.big = d.alloc(T8 * H // 32 * 8); self.AT = 128; self.sms = d.sms; self.n = d.alloc(T8 * 28 * 2 * 16 * 132 * 4)
        self.logits = d.alloc(T8 * V * 4); self.top = [d.alloc(T8 * TOPM * 4), d.alloc(T8 * TOPM * 4), d.alloc(T8 * 4), d.alloc(T8 * 4)]; self.erow = d.alloc(T8 * 26 * self.emb_v["MOTS"] * 4); self.exp = d.alloc((T8 + 1) * 4); self.exe = d.alloc(1 << 16)
        self.feed = self.cpu = self.taps = None; self.images = {}                # images: number -> their vectors (formic/muse/vision.py)
        if place: self.place(room, cpu, log)
        self.load_seconds = time.time() - t0

    def shape(self, sms):
        """the work cut for a card of `sms` multiprocessors: only for the tests (its own number is taken at load)"""
        self.warps = sms * 16; self.cnts = {}; [x.split(self, x.cut) for x in self.nf]; self.sms = sms; self.epoch += 1

    def place(self, room=None, cpu=None, log=lambda *a: None, grow=0):
        """the matrices: on the card, but for the ones there is no room for. room: bytes to leave free now; grow: how many more a conversation can take
        later (see `level`)"""
        d = self.dev; total = sum(x.nbytes for x in self.nf); free = d.memory()[0] - (room or 0) - (12 << 20); self.order = []; self.moves = 0; self.at = 0
        if room is None or total + grow <= free: Fused.upload_all(self, self.nf); return
        ls = sorted(range(self.nl), key=lambda l: int(f"{l:010b}"[::-1], 2)); D = self.layers[0]["d"]                             # a layer here, a layer there
        self.order = [self.layers[l][k] for k in ("d", "qkvg", "o", "gu") for l in ls]; self.free0 = free - total; self.slots = 0
        for _ in range(2): K0 = self.count(grow); self.slots = 2 * max(x.nbytes for x in self.order[:K0])
        z = {id(x) for x in self.order[:K0]}; Fused.upload_all(self, [x for x in self.nf if id(x) not in z])                     # first: a link that sleeps takes up to a second to reach its speed
        if cpu is not False and total + grow - free > 0.8e9 and self.pkg.ix["versions"][D.version]["V"] == 2:                    # (less than that crosses behind the computation of the other layers)
            try: self.cpu = Helper(self, cpu or 0); D.park(self); self.cpu.share(D); D.far = False; log(f"[{self.cpu.log}: {self.cpu.part(D) / D.tiles:.0%} for the processor]")
            except (OSError, AttributeError, RuntimeError) as ex: log(f"[processor: {ex}]"); self.cpu = None
        for _ in range(2): K = self.count(grow); big = max(x.nbytes if x.tiles != D.tiles or not self.cpu else x.nbytes * (D.tiles - self.cpu.part(D)) // D.tiles for x in self.order[:K]); self.slots = 2 * big
        self.moves = K = min(K, K0); z = {id(x) for x in self.order[K:K0]}; Fused.upload_all(self, [x for x in self.nf if id(x) in z]); self.feed_ = Feed(self, big); self.level(0)

    def count(self, extra):
        """matrices to leave in host memory when a conversation takes `extra` bytes more than the least"""
        r = self.free0 - extra; k = 0
        while r - (self.slots if k else 0) < 0:
            if k == len(self.order): raise RuntimeError("the card has no room for a conversation of this length")
            r += self.order[k].nbytes; k += 1
        return k

    def level(self, extra, coming=0):
        """makes room on the card for a conversation that takes `extra` bytes more than the least (or takes back what it left); coming: the part of them
        that is not allocated yet. The memory that is really free is looked at each time: below a floor, Windows moves what is on the card elsewhere"""
        d = self.dev
        while self.order:
            k = min(self.moves, self.count(extra))
            if k != self.at or (k and not self.feed): self._move(k)
            f = d.memory()[0] - coming
            if f >= self.FLOOR or k == self.moves: return
            self.free0 -= self.FLOOR - f

    def _move(self, k):
        """the first k matrices of the order in host memory, the others on the card"""
        d = self.dev; d.sync(); d.sync(self.feed_.up); out, D = self.order[:k], self.layers[0]["d"]
        for x in out:
            if not x.far:
                x.park(self)
                if x.D: d.free(x.D); x.D = 0
        for x in self.order[k:self.moves]:
            if x.far or not x.D: x.D = d.alloc(x.nbytes); x.upload(self); x.far = False; x.split(self, x.tiles)
        n = sum(x.tiles == D.tiles and x.ng == D.ng for x in out); t = self.cpu.part(D, sum(x.nbytes for x in out[n:]) / n) if self.cpu and n else 0
        for x in out: x.split(self, x.tiles - (t if x.tiles == D.tiles and x.ng == D.ng else 0))
        z = {id(x) for x in out}; self.at = k; self.epoch += 1; self.feed = self.feed_ if k else None
        if k: self.feed.set([x for x in self.nf if id(x) in z])

    # -- launches
    def kernel_of(self, pkg, version, n8):
        """the reading kernel of a version, and its table on the card"""
        if (version, n8) not in self.fg:
            v = pkg.ix["versions"][version]; m = self.dev.module(K.fg_source(v["MOTS"], v["V"], v["L"], n8, 512, 2 if n8 == 1 else 1)); self.fg[version, n8] = m["fg"]
        if (pkg.path, version) not in self.lut: t = (pkg.table(version).reshape(-1).astype(np.uint32) << 16).view(np.float32); self.lut[pkg.path, version] = self.dev.buf(t.astype(np.float16))
        return self.fg[version, n8], self.lut[pkg.path, version]

    def product(self, F, X, T8, whole=True):
        d = self.dev; half = F.cut < F.tiles
        if half: w = T8 * F.ng * 32; d.launch(self.text["xhp"], (w + 255) // 256, 256, XhP(X, self.cpu.x, w)); d.record(self.cpu.ev); d.flush(d.stream)
        F.fg(self, self.pkg, T8, self.feed.take() if F.far else F.D, X, self.y)
        if F.far: self.feed.done()
        if half: n = (F.tiles - F.cut) * 32; d.join(self.cpu.ev); self.cpu.product(F, self.T); d.launch(self.text["hcp"], self.T, 256, HcP(self.cpu.y, self.y + 4 * 32 * F.cut, n, F.rows, self.T))
        L = Lin(self.y, F.cnt, F.ep, F.ec, F.ev, X, F.rows, F.ng, T8, (f32 * 4)(*(F.bases + [0.0] * 4)[:4])); return self.total(F, L) if whole else L

    def total(self, F, L):
        """partial sums and extreme weights added up (not for the head: each token of it is read once)"""
        if F.rows * L.T8 * 4 > self.y1_bytes: return L
        self.dev.launch(self.text["sum"], (F.rows + 255) // 256 * (L.T8 // 8), 256, SumP(L, self.y1)); return Lin(self.y1, 0, 0, 0, 0, 0, F.rows, F.ng, L.T8, L.b)

    def close(self, F, X, T8, w1, w2, e1, e2):
        """the product that ends a sub-layer, added to h, and the input of the next one"""
        L = self.product(F, X, T8, False); n = H // 256 * (T8 // 8); self.dev.launch(self.text["sms"], n, 256, SmsP(L, self.y1, self.h, w1, self.st, self.big)); self.dev.launch(self.text["nrs"], n, 256, NrsP(self.y1, self.h, self.x_h, w1, w2, self.st, self.big, self.ctl, e1, e2))

    def body(self, st, T8, head=True):
        """the launches of a pass of up to T8 tokens whose rows are in h"""
        d, t, c = self.dev, self.text, self.ctl; self.feed and self.feed.begin(); e, p = self.cfg["rms_norm_eps"], self.cfg["post_norm_eps"]; none = Lin(); L = self.layers; Z = self.segments(T8, st.pos)
        d.launch(t["nrm"], T8, 512, NrmP(none, self.h, self.x_h, 0, L[0]["n1"], c, 0, e))
        for l, q in enumerate(L):
            R = st.rows(l); y = self.product(q["qkvg"], self.x_h, T8)
            d.launch(t["qkv"], T8, 512, QkvP(y, self.q, st.k[l], st.v[l], st.sc[l], c, R, int(self.rope[l]), self.cfg["qk_scale_factor"] / math.sqrt(128.0), math.log2(500000.0)))
            S = Z if self.full[l] else min(Z, 6); d.launch(t["att8" if st.sc[l] else "att"], T8 * 2 * S * 32 // (self.AT if st.sc[l] else 256), self.AT if st.sc[l] else 256, AttP(self.q, st.k[l], st.v[l], st.sc[l], self.n, c, R, 0 if self.full[l] else WINDOW, S, T8))
            d.launch(t["ato"], T8, 512, AtoP(y, self.n, self.x_o, c, S))
            self.close(q["o"], self.x_o, T8, q["n2"], q["n3"], p, e); y = self.product(q["gu"], self.x_h, T8, False)
            d.launch(t["act"], I // 256 * (T8 // 8), 256, ActP(y, self.x_d, c)); self.close(q["d"], self.x_d, T8, q["n4"], self.norm if l == len(L) - 1 else L[l + 1]["n1"], p, e)
            if self.taps and st.draft and l in self.taps["layers"]: d.launch(t["cap"], T8, 512, CapP(self.h, st.draft.f, c, self.taps["R"], len(self.taps["layers"]), self.taps["layers"].index(l)))
            if getattr(self, "on_layer", None): self.on_layer(l)
        if head:
            y = self.product(self.head, self.x_h, T8); d.launch(t["lgt"], T8 * 8, 512, LgtP(y, self.logits, c, V, self.cfg["output_multiplier"], self.cfg["final_logit_softcapping"]))
            d.launch(t["topk"], T8, 512, TopP(self.logits, *self.top, c, V, TOP, TOPM, self.cfg["final_logit_softcapping"]))

    def embed(self, ids, out=None, nrm=1):
        """rows of the table -> card, decoded there"""
        full = ids = np.asarray(ids, np.int64); n = len(ids); w, b = self.emb
        if (full < 0).any(): ids = np.where(full < 0, 0, full)               # rows of images: -(1 + 8192 * image + row)
        W = self.emb_v["MOTS"]; rows = np.ascontiguousarray(w[ids >> 5, :, :, ids & 31]); a, z = self.emb_p[ids], self.emb_p[ids + 1]
        xp = np.concatenate([[0], np.cumsum(z - a)]).astype(np.uint32); xe = np.concatenate([self.emb_x[i:j] for i, j in zip(a, z)] + [np.zeros(1, np.uint32)]).astype(np.uint32)
        d = self.dev; d.put(self.erow, rows); d.put(self.exp, xp); d.put(self.exe, xe); d.launch(self.text["emb"], n, 512, EmbP(self.erow, self.emb_tab, self.exp, self.exe, out or self.h, b, W, self.emb_v["L"], nrm, n))
        if ids is not full:
            i = 0
            while i < n:
                if full[i] >= 0: i += 1; continue
                k, r = divmod(int(-full[i] - 1), 8192); j = i + 1
                while j < n and full[j] == full[i] - (j - i) and r + j - i < 8192: j += 1
                d.put_big((out or self.h) + i * H * 4, self.images[k][r:r + j - i].astype(np.float32)); i = j

    def control(self, T, pos, tree=None):
        a = np.array([T, pos, 0, 0], np.int32); n = 16
        if tree is not None:
            par = tree; dep, anc = np.zeros(64, np.int32), np.zeros(64, np.uint64); a[2] = 1; n = 784
            for i in range(T): p = par[i]; dep[i] = dep[p] + 1 if i else 0; anc[i] = (anc[p] if i else np.uint64(0)) | np.uint64(1 << i)
            self.actl[16:272] = dep.view(np.uint8); self.actl[272:784] = anc.view(np.uint8)
        self.actl[:16] = a.view(np.uint8); self.dev.put_async(self.ctl, self.hctl, n)

    def keep(self, st, path):
        """after a pass on a tree at st.pos: path = its nodes kept, in order (without the first token, always kept)"""
        n = len(path); f = st.draft.f if self.taps and st.draft else 0
        if any(x != j + 1 for j, x in enumerate(path)):
            q = MovP(st.lay, f, self.nl, self.taps["R"] if f else 1, st.pos, n); q.s[:n + 1] = bytes([0] + list(path)); self.dev.launch(self.text["mov"], self.nl + (65 if f else 0), 512, q)
        st.pos += n + 1

    def new_state(self, ctx, block=64, kv8=True): return State(self, ctx, block, kv8)

    def step(self, st, ids, head=True, graph=True, tree=None):
        """one pass: ids (1 to 16 tokens, or 32) at st.pos; the logits of every token stay on the card. tree: the parent of each token (a node of the pass; the
        first one is the root); keep() must follow"""
        T = len(ids); T8 = 8 if T <= 8 else 16 if T <= 16 else 32; assert 1 <= T <= self.T8 and st.pos + T <= st.ctx; d = self.dev
        if st.pos + T > st.cap: st.fit(st.pos + T)
        self.T = T; self.control(T, st.pos, tree); self.embed(ids)
        if graph and not self.feed:
            k = T8, head, self.segments(T8, st.pos)
            if st.epoch != self.epoch: [d.drop(g) for g in st.graphs.values()]; st.graphs = {}; st.epoch = self.epoch
            if k not in st.graphs: self.kernels_ready(T8); st.graphs[k] = d.graph(lambda: self.body(st, T8, head))
            d.run(st.graphs[k])
        else: self.body(st, T8, head)
        if tree is None: st.pos += T

    def segments(self, T8, pos):
        """in how many parts the attention over the whole context is cut. A part is read by one warp, chunk after chunk: more of them wait less for the memory, but
        each one has to be added up (measured on 28 multiprocessors, simulated on 82 and 170; the layers with a window: 6 at most)"""
        return 4 if pos < 1500 else 6 if pos < 8000 else 14 if pos < 40000 or self.sms < 100 else 28

    def kernels_ready(self, T8):
        for x in self.nf: self.kernel_of(self.pkg, x.version, T8 // 8)

    def best(self, T):
        """[(ids, logits)] sorted, for the T tokens of the last pass"""
        d = self.dev; n = d.get(self.top[2], T, np.int32); a, b = d.get(self.top[0], (T, TOPM), np.int32), d.get(self.top[1], (T, TOPM)); out = []
        for t in range(T): k = min(int(n[t]), TOPM); o = np.lexsort((a[t, :k], -b[t, :k])); out.append((a[t, o], b[t, o]))
        return out

    def rows(self, T): return self.dev.get(self.logits, (T, V))              # all the logits of the T tokens of the last pass

    def forward(self, st, ids):
        for a in range(0, len(ids), self.T8): z = ids[a:a + self.T8]; self.step(st, z, head=a + self.T8 >= len(ids))
        return self.best(len(z))[-1]
