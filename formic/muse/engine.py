"""The model, its drafter and the block reading of the prompts together; resume points and parked conversations (formic/api/ink_conv.py uses these)."""
import os
import numpy as np
from .cuda import CudaError
from .model import MuseModel, State, find_drafter

DRAFT_STATE = 336 * 5 * 6656 * 2 + 2112 * 5 * 4096                       # features, keys and values of the drafter for a conversation


class Snap:
    """a copy in host memory of what a conversation holds on the card; full: with the keys and values that follow the context, else only what moves
    (sliding layers, drafter)"""
    def __init__(self, e, st, full):
        d = e.m.dev; self.e = e; self.pos = st.pos; self.start = st.draft.start if st.draft else 0; self.parts = [(st.slide, st.slide_bytes)] + ([(st.draft.k, e.dr.R * 5 * 2048), (st.draft.v, e.dr.R * 5 * 2048)] if st.draft else [])
        if full: self.parts += [(p, b * min(st.ctx, (st.pos + 31) // 32 * 32)) for p, b in st.grow if st.pos]                # (whole groups of 32 positions: their bytes are interleaved)
        self.full = full; self.nbytes = sum(n for _, n in self.parts); self.p, _ = self.buf = e.host(self.nbytes); o = 0
        for a, n in self.parts: d.get_async(self.p + o, a, n); o += n
        d.sync()

    def back(self, st):
        d = self.e.m.dev; o = 0; st.fit(self.pos)
        for a, n in self.parts: d.put_async(a, self.p + o, n); o += n
        d.sync(); st.pos = self.pos
        if st.draft: st.draft.done = self.pos; st.draft.start = self.start

    def free(self):
        if self.buf: self.e.pool.append(self.buf); self.buf = None


class MuseEngine:
    PASS = 96                                                            # from this many tokens on, a block is faster than passes of 16 (the first 16 tokens, with the largest values: always by a pass)

    def __init__(self, path, ctx=131072, device=0, drafter="auto", block=True, margin=0.35e9, log=lambda *a: None, limit=0, threads=None):
        dd = find_drafter(path) if drafter == "auto" else drafter; dr = (lambda n: os.path.getsize(os.path.join(dd, n))) if dd else None; self.log = log; self.pool = []; self.dr = self.rd = None
        need = lambda c: State.need(c, 256) + (sum(dr(n) for n in os.listdir(dd) if n.endswith(".safetensors")) + 75e6 + DRAFT_STATE if dd else 0) + 125e6 * bool(block) + margin
        self.m = m = MuseModel(path, device=device, log=log, room=need(ctx), place=False, limit=limit); d = m.dev
        if dd:
            from .draft import Drafter
            self.dr = Drafter(m, dd)
        for t in (8, 16, 32): m.kernels_ready(t) if t <= m.T8 else None
        if block:
            try:
                from .read import Reader
                self.rd = Reader(m); self.rd.ready()
            except (CudaError, RuntimeError) as ex: log(f"[block reading: {ex}]"); self.rd = None
        self.block = self.rd.B if self.rd else 64; want = ctx = min(int(ctx), m.cfg.get("max_position_embeddings", 1 << 20)); st = self.dr.state_bytes() if self.dr else 0
        least = min(ctx, State.STEP); base = self.fits(least, self.block) + State.scales(m, ctx) + st + margin
        while True:                                                          # the matrices make room for a conversation as it grows; there is a limit to what can cross at each pass
            try: m.place(base, cpu=threads, log=log, grow=self.fits(ctx, self.block) - self.fits(least, self.block)); break
            except RuntimeError as ex:
                if ctx <= 8192 or isinstance(ex, CudaError): raise
                ctx = ctx * 3 // 4 // 4096 * 4096; least = min(ctx, State.STEP); base = self.fits(least, self.block) + State.scales(m, ctx) + st + margin
        f = m.feed; tot = sum(x.nbytes for x in m.nf); self.ctx = ctx; self.short = want - ctx
        self.placement = "every matrix on the GPU" if not f else f"{(tot - f.nbytes) / 1e9:.1f} of {tot / 1e9:.1f} GB on the GPU; at each pass {f.crossing / 1e9:.1f} GB cross from the memory of the computer" + (f" and its processor computes {(f.nbytes - f.crossing) / 1e9:.1f} GB" if f.nbytes > f.crossing else "")

    def fits(self, ctx, block): return State.bytes(self.m, ctx, block)
    def bind(self): self.m.dev.bind()

    def host(self, n):
        """page-locked memory, kept from one copy to the next"""
        k = min((i for i, (p, a) in enumerate(self.pool) if a.nbytes >= n), key=lambda i: self.pool[i][1].nbytes, default=None)
        if k is not None and self.pool[k][1].nbytes <= 2 * n + (64 << 20): return self.pool.pop(k)
        while sum(a.nbytes for _, a in self.pool) > 1 << 30: self.m.dev.free_host(self.pool.pop(0)[0])
        return self.m.dev.host((n + (16 << 20) - 1) >> 24 << 24)

    # -- interface of ink_conv.InkConversations
    def new_state(self):
        st = self.m.new_state(self.ctx, self.block)
        if self.dr: self.dr.attach(st)
        return st

    def hcache_info(self): return dict(context_grows=True)
    def mark(self, st):
        if self.dr: self.dr.context(st)
        return Snap(self, st, False)

    def snapshot(self, st):
        if self.dr: self.dr.context(st)
        return Snap(self, st, True)

    def restore(self, st, snap): snap.back(st)

    def forward(self, st, ids):
        """reads tokens without giving logits"""
        a = 0; n = len(ids)
        while a < n:
            if self.dr and n - a <= 2048 and st.pos - st.draft.done > 16: self.dr.context(st)           # the drafter only looks at the last 2048 tokens
            if self.rd and st.pos >= 16 and n - a >= self.PASS: k = min(self.rd.B, n - a); self.rd.block(st, ids[a:a + k]); self.m.dev.sync()
            else: k = min(self.m.T8, n - a); self.m.step(st, ids[a:a + k], head=False)
            a += k
        self.m.dev.sync()

    def close(self):
        if self.m.cpu: self.m.cpu.close(); self.m.cpu = None
        self.pool = []; self.m.dev.close()
