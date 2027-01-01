"""Reading of the long prompts by blocks of 256 tokens: products in 8 bits on the Tensor Cores (the weights are decoded once for the 256 tokens). Several times
as fast as the passes of 16 tokens; very close to them, not bit-identical."""
import math
import numpy as np
from . import kernels as K
from .cuda import struct, u64
from .model import ActP, AtoP, AttP, CapP, H, I, Lin, NrmP, QD, QkvP, SumP, WINDOW, f32, i32

Q8P = struct("Q8P", X=u64, O=u64, sx=u64, c=u64, ng=i32, TC=i32)
B8P = struct("B8P", D=u64, LUT=u64, X=u64, sx=u64, Y=u64, t0=i32, t1=i32, nb=i32, ng=i32, TC=i32, R=i32, ts=f32)
B = 256
SL = 4                                                                   # segments of the layers that see everything


class Reader:
    def __init__(self, m, ns=1):
        self.m = m; self.B = B; self.SL = SL; self.AT = 128; self.ns = ns; d = m.dev; self.NW = 2 * d.sms; self.f = {}; self.cnt = {}; self.segs = 0; segs = self.segs = max(self.count(F)[1] * F.rows for F in m.nf[:-1])
        self.bufs = [d.alloc(n) for n in (B * H * 4, B * H * 2, B * I * 2, B * I, 78 * B * 8, segs * B * 4, B * 8704 * 4, B * QD * 2, B * 2 * self.SL * 16 * 132 * 4, B * 26 * m.emb_v["MOTS"] * 4, (B + 1) * 4, 1 << 18)]
        self.h, self.xh, self.x, self.o, self.sx, self.y, self.y1, self.q, self.n, self.er, self.ep, self.ex = self.bufs; self.c = d.alloc(16, True); self.bufs.append(self.c); self.nbytes = sum((segs * B * 4, B * 8704 * 4, B * I * 3, B * H * 6))

    def close(self):
        for p in self.bufs + [x[0] for x in self.cnt.values()] + [x[2] for x in self.f.values()]: self.m.dev.free(p)
        self.bufs = []; self.cnt = {}; self.f = {}

    def pieces(self, F):
        """(first tile, tiles) of what is launched: the whole matrix, or its two parts when it stays in host memory"""
        return [(0, F.tiles)] if F.cut == F.tiles else [(0, F.cut), (F.cut, F.tiles - F.cut)]

    def count(self, F):
        """partial sums of every tile for this grid, their largest number, blocks of each piece"""
        k = F.tiles, F.ng, F.cut
        if k not in self.cnt:
            C, B_ = [], []
            for _, n in self.pieces(F):
                nb = n // 4; assert nb * 4 == n; N = nb * F.ng; W = min(self.NW, N); w = lambda u: ((u + 1) * W - 1) // N; t = np.arange(nb, dtype=np.int64); C.append(np.repeat(w((t + 1) * F.ng - 1) - w(t * F.ng) + 1, 4)); B_.append(W)
            c = np.concatenate(C); assert not self.segs or int(c.max()) * F.rows <= self.segs; self.cnt[k] = self.m.dev.buf(c.astype(np.uint8)), int(c.max()), B_
        return self.cnt[k]

    def kernel(self, v):
        if v not in self.f:
            z = self.m.pkg.ix["versions"][v]; k = self.m.dev.module(K.fgb_source(z["MOTS"], z["V"], z["L"], self.ns)); t = (self.m.pkg.table(v).reshape(-1).astype(np.uint32) << 16).view(np.float32); s = float(np.abs(t).max()) / 127
            self.m.dev.ck(self.m.dev.cu.cuFuncSetAttribute(k["fgb"], 8, 512), "shared memory")                       # a little over the default 48 KB
            self.f[v] = k["q8"], k["fgb"], self.m.dev.buf(np.rint(t / s).astype(np.int8)), s
        return self.f[v]

    def ready(self):
        for F in self.m.nf[:-1]: self.kernel(F.version)

    def product(self, F, X, T, whole=True):
        m = self.m; d = m.dev; q8, fgb, lut, s = self.kernel(F.version); cnt, _, W = self.count(F)
        d.launch(q8, 4 * d.sms, 512, Q8P(X, self.o, self.sx, self.c, F.ng, B))
        for (t, n), w in zip(self.pieces(F), W):
            d.launch(fgb, w, 512, B8P(m.feed.take() if F.far else F.D, lut, self.o, self.sx, self.y + 4 * 32 * t, 0, n // 8 * 4, n // 4, F.ng, B, F.rows, s), shared=512)
            if F.far: m.feed.done()
        L = Lin(self.y, cnt, F.ep, F.ec, F.ev, X, F.rows, F.ng, B, (f32 * 4)(*(F.bases + [0.0] * 4)[:4]))
        if not whole: return L
        d.launch(self.m.text["sum"], (F.rows + 255) // 256 * ((T + 7) // 8), 256, SumP(L, self.y1)); return Lin(self.y1, 0, 0, 0, 0, 0, F.rows, F.ng, B, L.b)

    def block(self, st, ids):
        """one block of up to 256 tokens at st.pos; no logits"""
        m = self.m; d, t, T = m.dev, m.text, len(ids); st.fit(st.pos + T) if st.pos + T > st.cap else None; m.feed and m.feed.begin("block"); assert T <= B and st.pos + T <= st.ctx and all(m.full[l] or st.rows(l) >= min(st.ctx, WINDOW + T) for l in range(m.nl)); c = self.c; d.put(c, np.array([T, st.pos, 0, 0], np.int32))
        old = m.erow, m.exp, m.exe; m.erow, m.exp, m.exe = self.er, self.ep, self.ex; m.embed(ids, self.h); m.erow, m.exp, m.exe = old
        e, p = m.cfg["rms_norm_eps"], m.cfg["post_norm_eps"]; L = m.layers; d.launch(t["nrm"], T, 512, NrmP(Lin(), self.h, self.xh, 0, L[0]["n1"], c, 0, e)); U = (T + 7) // 8
        for l, q in enumerate(L):
            R = st.rows(l); y = self.product(q["qkvg"], self.xh, T); d.launch(t["qkv"], T, 512, QkvP(y, self.q, st.k[l], st.v[l], st.sc[l], c, R, int(m.rope[l]), m.cfg["qk_scale_factor"] / math.sqrt(128.0), math.log2(500000.0)))
            S = self.SL if d.sms > 60 or m.full[l] and st.pos > 6000 else 2; d.launch(t["att8" if st.sc[l] else "att"], B * 2 * S * 32 // (self.AT if st.sc[l] else 256), self.AT if st.sc[l] else 256, AttP(self.q, st.k[l], st.v[l], st.sc[l], self.n, c, R, 0 if m.full[l] else WINDOW, S, B)); d.launch(t["ato"], T, 512, AtoP(y, self.n, self.x, c, S))
            d.launch(t["nrm"], T, 512, NrmP(self.product(q["o"], self.x, T), self.h, self.xh, q["n2"], q["n3"], c, p, e)); d.launch(t["act"], I // 256 * U, 256, ActP(self.product(q["gu"], self.xh, T, False), self.x, c))
            last = l == len(L) - 1; d.launch(t["nrm"], T, 512, NrmP(self.product(q["d"], self.x, T), self.h, self.xh, q["n4"], m.norm if last else L[l + 1]["n1"], c, p, e))
            if m.taps and st.draft and l in m.taps["layers"]: d.launch(t["cap"], T, 512, CapP(self.h, st.draft.f, c, m.taps["R"], len(m.taps["layers"]), m.taps["layers"].index(l)))
        st.pos += T
