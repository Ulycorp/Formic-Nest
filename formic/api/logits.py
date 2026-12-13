"""Logits processor of one sequence (W2; definition registered in addendum E of docs/CRITERES_INKLING.md, = addendum I of
docs/CRITERES_NUMERIQUES_R0V3.md):
  1. bias            l[v] = l[v] + b[v]
  2. repetition r    tokens of prompt + output: l = l / r if l > 0 else l * r          (transformers convention)
  3. presence p,     tokens of the output: s = float32(c_gen) * f ; s = s + p ; l = l - s   (OpenAI convention)
     frequency f
  4. mask            forbidden tokens: l = -inf
float32 IEEE operations, in this order. The core applies it on the device (native/lp.inc) on every row it returns or samples
from; `apply_np` is the NumPy reference of the same arithmetic (criterion LP2: bit-identical).

Rows of a verification pass: row i comes after the drafts d_1..d_i of the pass, so its history counts them too (`extra`). A
constrained-decoding mask (formic/api/constrain.py) may differ per row as well."""
import numpy as np

F32 = np.float32


class LogprobList(list):
    """per emitted token: (logprob, [(id, logprob)] of the k best), filled by the decoding loops; k = top_logprobs"""

    def __init__(self, k=0):
        super().__init__(); self.k = int(k)


class LogitsProcessor:
    def __init__(self, sampling, V, prompt_ids=(), constraint=None):
        s = sampling
        self.V = int(V)
        self.bias = {int(k): F32(v) for k, v in (s.logit_bias or {}).items()}
        for k in self.bias:
            if not 0 <= k < self.V:
                raise ValueError(f"logit_bias: token id {k} out of range")
        self.rep = F32(1.0 if s.repetition_penalty is None else s.repetition_penalty)
        if not self.rep > 0:
            raise ValueError("repetition_penalty must be > 0")
        self.pres = F32(s.presence_penalty or 0.0); self.freq = F32(s.frequency_penalty or 0.0)
        self.use_rep = bool(self.rep != F32(1.0)); self.use_pf = bool(self.pres != 0 or self.freq != 0)
        self.static_mask = None
        if s.allowed_token_ids is not None:
            m = np.zeros(self.V, bool); ids = np.asarray(list(s.allowed_token_ids), np.int64)
            m[ids[(ids >= 0) & (ids < self.V)]] = True; self.static_mask = m
        if s.banned_token_ids:
            m = np.ones(self.V, bool) if self.static_mask is None else self.static_mask.copy()
            ids = np.asarray(list(s.banned_token_ids), np.int64); m[ids[(ids >= 0) & (ids < self.V)]] = False; self.static_mask = m
        if self.static_mask is not None and not self.static_mask.any():
            raise ValueError("the token mask forbids every token")
        self.constraint = constraint
        self.c_all = np.zeros(self.V, np.int32); self.c_gen = np.zeros(self.V, np.int32)
        p = np.asarray([int(t) for t in prompt_ids], np.int64)
        p = p[(p >= 0) & (p < self.V)]
        np.add.at(self.c_all, p, 1)
        self.bias_ids = np.array(sorted(self.bias), np.int64)
        self.bias_vals = np.array([self.bias[k] for k in sorted(self.bias)], np.float32)
        self.n_pushed = 0

    def active(self):
        return bool(self.bias or self.use_rep or self.use_pf or self.static_mask is not None or self.constraint is not None)

    def needs_counts(self):
        return self.use_rep or self.use_pf

    def push(self, t):
        t = int(t)
        if 0 <= t < self.V:
            self.c_all[t] += 1; self.c_gen[t] += 1
        self.n_pushed += 1
        if self.constraint is not None:
            self.constraint.advance(t)

    # ---- per-row data
    def row_entries(self, extra=()):
        """(ids, flags, bias, c_gen) of one row whose history is the current one + extra tokens"""
        ex = np.asarray([int(t) for t in extra if 0 <= int(t) < self.V], np.int64)
        keys = [self.bias_ids]
        if self.use_rep:
            keys.append(np.flatnonzero(self.c_all)); keys.append(ex)
        elif self.use_pf:
            keys.append(np.flatnonzero(self.c_gen)); keys.append(ex)
        ids = np.unique(np.concatenate(keys)) if len(keys) > 1 else self.bias_ids
        ca = self.c_all[ids].astype(np.int64); cg = self.c_gen[ids].astype(np.int64)
        if ex.size and (self.use_rep or self.use_pf):
            u, n = np.unique(ex, return_counts=True)
            pos = np.searchsorted(ids, u); ca[pos] += n; cg[pos] += n
        flags = np.zeros(ids.size, np.int32); bias = np.zeros(ids.size, np.float32)
        if self.bias_ids.size:
            pb = np.searchsorted(ids, self.bias_ids); flags[pb] |= 1; bias[pb] = self.bias_vals
        if self.use_rep:
            flags[ca > 0] |= 2
        if self.use_pf:
            flags[cg > 0] |= 4
        cgen = np.where(flags & 4, cg, 0).astype(np.int32)
        keep = flags != 0
        return ids[keep].astype(np.int32), flags[keep], bias[keep], cgen[keep]

    def row_mask(self, extra=()):
        """allowed-token mask (bool [V]) of one row, or None (no mask)"""
        m = self.static_mask
        if self.constraint is not None:
            cm = self.constraint.mask_after(extra)
            if cm is not None:
                m = cm if m is None else (m & cm)
        if m is not None and not m.any():
            raise ValueError("constrained decoding: no token is allowed at this position")
        return m

    def tables(self, rows_extra=((),)):
        """fm_lp_arm tables for len(rows_extra) output rows; rows_extra[i] = tokens after the current history before row i"""
        ent = [self.row_entries(e) for e in rows_extra]
        masks = [self.row_mask(e) for e in rows_extra]
        off = np.zeros(len(ent) + 1, np.int32)
        for i, e in enumerate(ent):
            off[i + 1] = off[i] + e[0].size
        cat = lambda k, dt: np.ascontiguousarray(np.concatenate([e[k] for e in ent]).astype(dt)) if off[-1] else np.zeros(1, dt)
        t = dict(rows=len(ent), off=off, ids=cat(0, np.int32), flags=cat(1, np.int32), bias=cat(2, np.float32), cgen=cat(3, np.int32),
                 rep=float(self.rep), pres=float(self.pres), freq=float(self.freq), mwords=0, mask=None)
        if any(m is not None for m in masks):
            mw = (self.V + 31) // 32
            words = np.zeros((len(masks), mw), np.uint32)
            for i, m in enumerate(masks):
                mm = np.ones(self.V, bool) if m is None else m
                b = np.packbits(mm, bitorder="little")
                b = np.concatenate([b, np.zeros(mw * 4 - b.size, np.uint8)])
                words[i] = b.view("<u4")
            t["mwords"] = mw; t["mask"] = np.ascontiguousarray(words.reshape(-1))
        return t

    # ---- NumPy reference (same arithmetic as the core)
    def apply_np(self, row, extra=()):
        x = np.array(row, dtype=np.float32, copy=True).reshape(-1)
        ids, flags, bias, cgen = self.row_entries(extra)
        for v, f, b, c in zip(ids.tolist(), flags.tolist(), bias, cgen.tolist()):
            l = x[v]
            if f & 1:
                l = F32(l + b)
            if f & 2:
                l = F32(l / self.rep) if l > 0 else F32(l * self.rep)
            if f & 4:
                s = F32(F32(c) * self.freq); s = F32(s + self.pres); l = F32(l - s)
            x[v] = l
        m = self.row_mask(extra)
        if m is not None:
            x[~m] = -np.inf
        return x


def row_tables(t):
    """R1: split the tables of several rows (LogitsProcessor.tables([...])) into one single-row table per row (combine_tables input)"""
    out = []; mw = int(t.get("mwords") or 0)
    for r in range(int(t["rows"])):
        a, b = int(t["off"][r]), int(t["off"][r + 1])
        out.append(dict(rows=1, off=np.array([0, b - a], np.int32), ids=t["ids"][a:b], flags=t["flags"][a:b], bias=t["bias"][a:b],
                        cgen=t["cgen"][a:b], rep=t["rep"], pres=t["pres"], freq=t["freq"], mwords=mw,
                        mask=(t["mask"][r * mw:(r + 1) * mw] if mw else None)))
    return out


def combine_tables(V, parts):
    """fm_lp_arm tables of a batch pass: parts[k] = tables of row k's request (formic.api.logits.LogitsProcessor.tables([extra]))
    or None (no processing for that row). Rows keep their own entries, masks and penalty parameters."""
    rows = len(parts)
    off = np.zeros(rows + 1, np.int32); ids, flags, bias, cgen = [], [], [], []
    prm = np.zeros((rows, 3), np.float32); prm[:, 0] = 1.0
    mw = (V + 31) // 32; need_mask = any(p is not None and p["mwords"] for p in parts)
    masks = np.full((rows, mw), 0xFFFFFFFF, np.uint32) if need_mask else None
    for k, p in enumerate(parts):
        n = 0
        if p is not None:
            n = int(p["off"][1])
            ids.append(p["ids"][:n]); flags.append(p["flags"][:n]); bias.append(p["bias"][:n]); cgen.append(p["cgen"][:n])
            prm[k] = (p["rep"], p["pres"], p["freq"])
            if p["mwords"]:
                masks[k] = p["mask"][:mw]
        off[k + 1] = off[k] + n
    cat = lambda xs, dt: np.ascontiguousarray(np.concatenate(xs).astype(dt)) if off[-1] else np.zeros(1, dt)
    return dict(rows=rows, off=off, ids=cat(ids, np.int32), flags=cat(flags, np.int32), bias=cat(bias, np.float32), cgen=cat(cgen, np.int32),
                rep=1.0, pres=0.0, freq=0.0, mwords=mw if need_mask else 0, mask=np.ascontiguousarray(masks.reshape(-1)) if need_mask else None,
                prm=np.ascontiguousarray(prm.reshape(-1)))


def logprobs_from_row(row, token, k=0, temperature=1.0):
    """log-probabilities under softmax(row / T) (float64): (logprob of token, [(id, logprob)] of the k best)"""
    T = temperature if temperature and temperature > 0 else 1.0
    z = np.asarray(row, np.float64).reshape(-1) / T
    mx = z.max(); lse = mx + np.log(np.exp(z - mx).sum())
    out = float(z[token] - lse)
    top = []
    if k > 0:
        idx = np.argsort(-z, kind="stable")[:k]
        top = [(int(i), float(z[i] - lse)) for i in idx]
    return out, top


def logprobs_from_candidates(ci, cv, mx, tail, token, k=0, temperature=1.0):
    """the same from device candidates (ids ci, logits cv, max mx, tail = sum over the other tokens of exp((x - mx) / T)): exact
    when the token is a candidate (a non-candidate gets an upper bound: its logit is below mx - cut * T)."""
    T = temperature if temperature and temperature > 0 else 1.0
    z = np.asarray(cv, np.float64) / T; m = float(mx) / T
    lse = m + np.log(np.exp(z - m).sum() + float(tail))
    pos = np.flatnonzero(np.asarray(ci) == token)
    out = float(z[pos[0]] - lse) if pos.size else None
    top = []
    if k > 0:
        order = np.lexsort((np.asarray(ci), -z))[:k]
        top = [(int(ci[i]), float(z[i] - lse)) for i in order]
    return out, top
