"""The official DFlash2 drafter of Muse Glimmer 1.5 (Meta, Apache-2.0), in the FG format: from the features of 5 layers of the model it proposes the
15 tokens that follow, all at once. The model keeps the ones it agrees with: the drafter changes the speed, not the answers.

    dr = Drafter(m, directory); dr.attach(st); ids = dr.propose(st, last_token)"""
import heapq, json, math, os, time
import numpy as np
from . import kernels as K
from .cuda import struct, u64
from .spec import gumbel
from .model import EmbP, FgP, Fused, H, I, Lin, Package, QD, TOP, TOPM, V, ActP, LgtP, TopP, f32, i32

GatP = struct("GatP", f=u64, X=u64, c=u64, R=i32)
CtxP = struct("CtxP", L=Lin, X=u64, w=u64, c=u64)
KvP = struct("KvP", L=Lin, b=f32 * 10, K=u64, V=u64, kn=u64, c=u64, R=i32, theta=f32)
CnvP = struct("CnvP", L=Lin, x1=u64, base=u64, dyn=u64, X=u64, c=u64)
FinP = struct("FinP", L=Lin, base=u64, dyn=u64, h=u64, x1=u64, X=u64, w=u64, c=u64)
DqkP = struct("DqkP", L=Lin, Q=u64, K=u64, V=u64, qn=u64, kn=u64, c=u64, R=i32, theta=f32)
DatP = struct("DatP", Q=u64, K=u64, V=u64, N=u64, c=u64, R=i32, win=i32, S=i32)
DaoP = struct("DaoP", N=u64, X=u64, c=u64, S=i32)
RowP = struct("RowP", L=Lin, out=u64, c=u64, R=i32)
BLOCK = 16


class DraftState:
    """what the drafter keeps for a conversation: the features of the last positions, the keys and values of its 5 layers"""
    def __init__(self, dr):
        d = dr.m.dev; self.f = d.alloc(dr.fR * 5 * H * 2, True); self.k, self.v = d.alloc(5 * dr.R * 2048, True), d.alloc(5 * dr.R * 2048, True); self.done = 0; self.start = 0; self.graphs = {}; self.epoch = dr.epoch
    def free(self, d):
        for g in self.graphs.values(): d.drop(g)
        for p in (self.f, self.k, self.v): d.free(p)


class Drafter:
    def __init__(self, m, path):
        t0 = time.time(); self.m = m; self.path = path; self.epoch = 0; d = m.dev; self.pkg = Package(path); cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8")); dc = cfg["dflash_config"]
        self.mask = dc["mask_token_id"]; self.taps = list(dc["target_layer_ids"]); self.win = cfg["sliding_window"]; self.R = (self.win + 64 + 15) // 16 * 16; self.fR = 336;              # features: only what waits for its keys and values (a block of a prompt)
        self.top = dc["selector_top_k"]; assert dc["block_size"] == BLOCK
        self.k = d.module(K.DRAFT); sub = _Sub(m, self.pkg); F = lambda *n: Fused(sub, [x + ".weight" for x in n]); w = lambda n: d.buf(self.pkg.raw(n)); self.sub = sub
        self.fc = F("fc"); self.hn = w("hidden_norm.weight"); self.norm = w("norm.weight"); self.sel = F("candidate_selector.hidden_projection"); self.L = []
        self.ckv = F(*[f"layers.{l}.self_attn.{x}_proj" for l in range(5) for x in "kv"]); self.kn5 = d.buf(np.concatenate([self.pkg.raw(f"layers.{l}.self_attn.k_norm.weight") for l in range(5)]))
        for l in range(5):
            a = f"layers.{l}."; s = a + "self_attn."
            self.L.append(dict(ap=F(a + "attention_conv.kernel_projection"), mp=F(a + "mlp_conv.kernel_projection"), qkv=F(s + "q_proj", s + "k_proj", s + "v_proj"), o=F(s + "o_proj"), gu=F(a + "mlp.gate_proj", a + "mlp.up_proj"), d=F(a + "mlp.down_proj"),
                               ab=w(a + "attention_conv.base_kernel"), mb=w(a + "mlp_conv.base_kernel"), n1=w(a + "input_layernorm.weight"), n2=w(a + "post_attention_layernorm.weight"), qn=w(s + "q_norm.weight"), kn=w(s + "k_norm.weight")))
        self.nf = [self.fc, self.ckv, self.sel] + [x[k] for x in self.L for k in ("ap", "qkv", "o", "mp", "gu", "d")]
        Fused.upload_all(sub, self.nf)
        T = BLOCK; al = lambda n: d.alloc(n, True); self.xf = al(T * 5 * H * 2); self.xc = al(T * H * 2); self.x1 = al(T * H * 4); self.X1 = al(T * H * 2); self.X2 = al(T * H * 2); self.xo = al(T * QD * 2); self.xd = al(T * I * 2); self.h = al(T * H * 4)
        self.dyn = al(T * 1664 * 4); self.q = al(T * QD * 2); self.S = 4; self.n = al(T // 4 * 8 * self.S * 16 * 132 * 4); self.hp = al(T * 256 * 4); self.c1, self.c2 = al(16), al(16); need = max(x.segs * x.rows for x in self.nf) * T * 4
        self.y = max((need, 0), (m.dev.live[m.y], m.y))[1] or al(need)
        f = self.pkg.file(self.pkg.ix["bruts"]["candidate_selector.predecessor_codebook"]); self.pred, self.succ = f("candidate_selector.predecessor_codebook", "<u2"), f("candidate_selector.successor_codebook", "<u2")
        self.host, self.ahost = d.host(1 << 20); self.emb = self._noise(); m.taps = dict(layers=self.taps, f=0, R=self.fR); self.scale, self.causal, self.tau = 1.0, 0, 0.6; self.load_seconds = time.time() - t0

    def _noise(self):
        """the embedding of the mask token, not normalised, in every row of the block; the row 0 is the last token of the model"""
        d = self.m.dev; self.erow = d.alloc(26 * self.m.emb_v["MOTS"] * 4); self.exp, self.exe = d.alloc(8), d.alloc(1 << 15); p = d.alloc(BLOCK * H * 4); q = d.alloc(H * 4)
        self.m.embed([self.mask], q, 0); d.sync(); d.put(p, np.tile(d.get(q, H), (BLOCK, 1))); d.free(q); return p

    def product(self, F, X, whole=True):
        F.fg(self.m, self.pkg, BLOCK, F.D, X, self.y)
        L = Lin(self.y, F.cnt, F.ep, F.ec, F.ev, X, F.rows, F.ng, BLOCK, (f32 * 4)(*(F.bases + [0.0] * 4)[:4])); return self.m.total(F, L) if whole else L

    def attach(self, st):
        st.draft = DraftState(self); return st.draft

    def _context(self, s):
        d, k, c = self.m.dev, self.k, self.c1
        d.launch(k["dgat"], BLOCK, 512, GatP(s.f, self.xf, c, self.fR)); y = self.product(self.fc, self.xf); d.launch(k["dctx"], BLOCK, 512, CtxP(y, self.xc, self.hn, c)); y = self.product(self.ckv, self.xc)
        d.launch(k["dkv"], BLOCK * 5, 512, KvP(y, (f32 * 10)(*self.ckv.bases), s.k, s.v, self.kn5, c, self.R, math.log2(500000.0)))

    def _block(self, s):
        m = self.m; d, k, c, T = m.dev, self.k, self.c2, BLOCK; none = Lin(); z = lambda y, base, w: d.launch(k["dfin"], T, 512, FinP(y, base, self.dyn, self.h, self.x1, self.X1, w, c)); z(none, 0, self.L[0]["n1"]); O = self.R * 2048
        for l, q in enumerate(self.L):
            y = self.product(q["ap"], self.X1); d.launch(k["dcnv"], T, 512, CnvP(y, self.x1, q["ab"], self.dyn, self.X2, c)); y = self.product(q["qkv"], self.X2)
            d.launch(k["dqkv"], T, 512, DqkP(y, self.q, s.k + l * O, s.v + l * O, q["qn"], q["kn"], c, self.R, math.log2(500000.0)))
            d.launch(k["datt"], T // 4 * self.S, 256, DatP(self.q, s.k + l * O, s.v + l * O, self.n, c, self.R, self.win, self.S)); d.launch(k["dato"], T, 512, DaoP(self.n, self.xo, c, self.S))
            z(self.product(q["o"], self.xo), q["ab"], q["n2"]); y = self.product(q["mp"], self.X1); d.launch(k["dcnv"], T, 512, CnvP(y, self.x1, q["mb"], self.dyn, self.X2, c))
            y = self.product(q["gu"], self.X2, False); d.launch(k["act"], I // 256 * 2, 256, ActP(y, self.xd, c)); z(self.product(q["d"], self.xd), q["mb"], self.L[l + 1]["n1"] if l < 4 else self.norm)
        d.launch(k["drow"], T, 256, RowP(self.product(self.sel, self.X1), self.hp, c, 256)); y = m.product(m.head, self.X1, 16)
        d.launch(k["lgt"], T * 8, 512, LgtP(y, m.logits, c, V, m.cfg["output_multiplier"], m.cfg["final_logit_softcapping"])); d.launch(k["topk"], T, 512, TopP(m.logits, *m.top, c, V, self.top, TOPM, m.cfg["final_logit_softcapping"]))

    def _run(self, s, name, fill):
        if s.epoch != self.epoch: [self.m.dev.drop(g) for g in s.graphs.values()]; s.graphs = {}; s.epoch = self.epoch
        if name not in s.graphs: self.m.kernels_ready(16); [self.m.kernel_of(self.pkg, x.version, 2) for x in self.nf]; s.graphs[name] = self.m.dev.graph(lambda: fill(s))
        self.m.dev.run(s.graphs[name])

    def shape(self, sms): self.sub.warps = sms * 16; self.sub.cnts = {}; [x.split(self.sub, x.cut) for x in self.nf]; self.epoch += 1                 # (tests: see MuseModel.shape)

    def lend(self):
        """frees the ~0.9 GB of its matrices for a while -> what puts them back"""
        d = self.m.dev; d.sync(); self.epoch += 1
        for x in self.nf: d.free(x.D)                                        # (only the first one of each group is an allocation)
        return lambda: Fused.upload_all(self.sub, self.nf)

    def state_bytes(self): return self.fR * 5 * H * 2 + self.R * 5 * 4096

    def context(self, st):
        """keys and values of the positions read or written since the last call; of more than fR of them, only the last ones: the drafter then sees from there on"""
        s, d = st.draft, self.m.dev; p = st.pos; lo = min(s.done, p)
        if p - lo > self.fR: lo = s.start = p - self.fR
        while lo < p: n = min(BLOCK, p - lo); d.sync(); d.put(self.c1, np.array([n, lo, 0, 0], np.int32)); self._run(s, "context", self._context); lo += n
        s.done = p; return s

    def propose(self, st, last):
        """logits (as the model gives them) and ids of the best tokens of the 15 positions after `last`, and the projections of the selector"""
        s, d = self.context(st), self.m.dev; p = st.pos; d.ck(d.cu.cuMemcpyDtoDAsync_v2(u64(self.h), u64(self.emb), BLOCK * H * 4, d.stream)); self.m.embed([last], self.h, 0); d.put(self.c2, np.array([BLOCK, p, s.start, self.causal], np.int32)); self._run(s, "block", self._block); d.sync()
        return self.m.best(BLOCK)[1:], d.get(self.hp, (BLOCK, 256))[1:]

    def walk(self, st, last, draw):
        """the selector: from token to token, score(b) = logit(b) + sum(pred[a] * h * succ[b]); draw(ids, scores, i) -> token, or None to stop"""
        best, hp = self.propose(st, last); out = []; a = int(last); cap, mu = self.m.cfg["final_logit_softcapping"], self.m.cfg["output_multiplier"]; ff = lambda x: (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32)
        for i, (ids, val) in enumerate(best):
            ids, val = ids[:self.top], val[:self.top]; raw = np.arctanh(np.clip(val / cap, -0.9999999, 0.9999999)) * cap / mu; sc = raw * self.scale + ff(self.succ[ids]) @ (ff(self.pred[a]) * hp[i]); t = draw(ids, sc, i)
            if t is None: break
            out.append(int(t)); a = int(t)
        return out

    def tree(self, st, last, n, law, first):
        """the n likeliest continuations after `last`, as a tree -> tokens, parents (0: `last`). A path is worth the product of the probabilities of its tokens
        in the drafter's law, noise of the draws included (first: index of the first draw)"""
        best, hp = self.propose(st, last); k = self.top; ids = np.stack([a[:k] for a, _ in best]); val = np.stack([b[:k] for _, b in best]); cap, mu = self.m.cfg["final_logit_softcapping"], self.m.cfg["output_multiplier"]
        ff = lambda x: (x.astype(np.uint32) << 16).view(np.float32); raw = np.arctanh(np.clip(val / cap, -0.9999999, 0.9999999)) * cap / mu; D = len(ids)
        prev = np.concatenate([np.full((1, k), int(last)), ids[:-1]]); S = raw[:, None, :] + (ff(self.pred[prev]) * hp[:, None, :]) @ ff(self.succ[ids]).transpose(0, 2, 1)                     # [depth][token before][token]
        if law.T > 0: S = S / law.T + np.stack([gumbel(law.key, first + i, ids[i]) for i in range(D)])[:, None, :]
        P = np.exp((S - S.max(2, keepdims=True)) * self.tau); P /= P.sum(2, keepdims=True); O = np.argsort(-P, 2, kind="stable"); P = np.take_along_axis(P, O, 2).tolist(); O = O.tolist(); ids = ids.tolist()
        toks, par, heap, c = [], [], [(-P[0][0][0], 0, 0, 0, 0, 0)], 1                       # (-probability, order, depth, row before, rank among its brothers, parent)
        while heap and len(toks) < n:
            q, _, i, a, z, p = heapq.heappop(heap); w = P[i][a]; b = O[i][a][z]; toks.append(ids[i][b]); par.append(p)
            if z + 1 < k: heapq.heappush(heap, (q * w[z + 1] / max(w[z], 1e-30), c, i, a, z + 1, p)); c += 1
            if i + 1 < D: heapq.heappush(heap, (q * P[i + 1][b][0], c, i + 1, b, 0, len(toks))); c += 1
        return toks, par


class _Sub:
    """what Fused needs, for the package of the drafter"""
    def __init__(self, m, pkg): self.dev, self.warps, self.pkg, self.cnts = m.dev, m.warps, pkg, {}
