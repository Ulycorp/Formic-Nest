"""Formic V2 (Qwen4-35B-A3B, package F14) on the Formic engine: one object that opens the package and its cache, places the
model (CPU, or GPU with a placement of the experts fitted to the machine) and generates text -- greedy or sampled, with the
exact MTP speculation (the output is that of the plain decode, token for token; sampled: same seed, same text).

    from formic.q4.engine import Q4Engine
    e = Q4Engine(paquet, cache, gpu=True)                      # placement chosen from the VRAM / RAM of the machine
    ids, stats = e.generate(e.tok.apply_chat_template([{"role": "user", "content": "Bonjour"}]), max_new=256)
"""
import json, os, sys, time
import numpy as np
from . import native as q4n
from . import placement as pl
from .chat import Q4Tokenizer
from .ple_table import PleTable


def sample_logits(lg, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, rng=None, shortlist=1024):
    """One token from softmax(lg / temperature) restricted by top-k, then the top-p nucleus, then min-p (tokens below min_p x
    the best one dropped): the law of formic.ink.cli.sample. Fast path: the candidates are the `shortlist` best logits and
    the normaliser is the exact sum over the vocabulary; it is used only when the kept set provably lies inside the shortlist
    (else the full sort)."""
    if temperature <= 0: return int(np.argmax(lg))
    z = lg.astype(np.float64) / temperature; V = z.shape[0]; rng = rng or np.random.default_rng()
    full = shortlist >= V
    if not full:
        cand = np.argpartition(-z, shortlist)[:shortlist]; zc = z[cand]
        order = np.lexsort((cand, -zc)); idx = cand[order]; zz = zc[order]
        w = np.exp(zz - zz[0]); total = float(np.exp(z - zz[0]).sum()); p = w / total
        k = min(top_k, len(p)) if top_k > 0 else len(p)
        if top_k > 0: p_k = p[:k] / p[:k].sum()
        else: p_k = p
        # the nucleus must end inside the shortlist: with top_k it does (k <= shortlist); without, the mass of the list must reach top_p
        if (top_k > 0 and top_k <= shortlist) or (top_p < 1.0 and float(p.sum()) >= top_p + 1e-12): idx, p = idx[:k], p_k
        else: full = True
    if full:
        order = np.lexsort((np.arange(V), -z)); idx = order; zz = z[order]; p = np.exp(zz - zz[0]); p /= p.sum()
        if top_k > 0: idx, p = idx[:top_k], p[:top_k] / p[:top_k].sum()
    if top_p < 1.0:
        c = np.cumsum(p); keep = min(int(np.searchsorted(c, top_p) + 1), len(p)); idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    if min_p > 0:
        keep = p >= min_p * p[0]; idx, p = idx[keep], p[keep] / p[keep].sum()
    return int(idx[rng.choice(len(idx), p=p)])


TOPK_DEVICE = 64                 # largest top_k served by the device selection (native/q4_gpu.inc: Q4_TOPK_MAX)


def sample_topk(v, ix, temperature, top_p, min_p, u):
    """One token from the K best logits (v decreasing, ix their ids) with the uniform u in [0, 1): the law of sample_logits
    with top_k = len(v) -- softmax over the top-k, then the top-p nucleus, then min-p -- the token being read on the
    cumulative probabilities at u. Two close distributions read at the same u give the same token most of the time: that
    is what lets a draft drawn from the MTP block be accepted when the model is then sampled, not only when it is greedy."""
    return sample_topk_p(v, ix, temperature, top_p, min_p, u)[0]


def topk_law(v, ix, temperature, top_p, min_p):
    """(probabilities, tokens) a position is drawn from: softmax over the top-k, then the top-p nucleus, then min-p."""
    z = v.astype(np.float64) / temperature; p = np.exp(z - z[0]); p /= p.sum(); idx = ix
    if top_p < 1.0:
        c = np.cumsum(p); keep = min(int(np.searchsorted(c, top_p) + 1), len(p)); idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    if min_p > 0:
        keep = p >= min_p * p[0]; idx, p = idx[keep], p[keep] / p[keep].sum()
    return p, idx


def read_law(p, idx, u):
    """the token read at the uniform u on the cumulative probabilities, and its probability"""
    c = np.cumsum(p); c /= c[-1]; k = min(int(np.searchsorted(c, u, side="right")), len(idx) - 1)
    return int(idx[k]), float(p[k])


def sample_topk_p(v, ix, temperature, top_p, min_p, u):
    """sample_topk, and the probability of the token read (under the law it was read from)."""
    return read_law(*topk_law(v, ix, temperature, top_p, min_p), u)


# ---- Gumbel coupling of the drafts (FORMIC_SAMPLER=gumbel). A token is drawn as the argmax of log p + G over the candidates,
# G a Gumbel noise fixed per (generation, position, token id): exactly the law p (the Gumbel-max trick), whatever the drafts. A
# draft is the same argmax over the MTP block's law q, with the same noise: the two agree as often as the laws allow, where
# reading them at the same uniform on their cumulative probabilities (the "rank" coupling, sample_topk) loses whenever the two
# laws order or weigh their candidates a little differently. Measured on an Apple M5 Max, Formic V2 Flash, sampled writing, 724
# first drafts on 6 texts: accepted 72.3 % (rank) -> 77.1 % (Gumbel); the best any coupling can reach is 78.1 % (sum of min(p, q)).
# The tokens stay those of the decoding without drafts; a seed gives another text than with the rank coupling (the same law).
_GM1, _GM2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD1B54A32D192ED03)


def _uniform(key, i, toks):
    """uniform noise in (0, 1) of the tokens `toks` at position i of the generation `key` (splitmix64 of the three: no state, no order)"""
    with np.errstate(over="ignore"):
        x = np.uint64(key) + np.uint64(i) * _GM1 + np.asarray(toks, dtype=np.uint64) * _GM2
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); x ^= x >> np.uint64(31)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / 9007199254740992.0


def _gumbel(key, i, toks):
    """Gumbel noise of the tokens `toks` at position i of the generation `key`"""
    return -np.log(-np.log(_uniform(key, i, toks)))


def read_law_g(p, idx, key, i):
    """the token of position i under the law (p, idx) by the Gumbel-max trick, and its probability"""
    with np.errstate(divide="ignore"):
        k = int(np.argmax(np.log(p) + _gumbel(key, i, idx)))
    return int(idx[k]), float(p[k])


def sample_topk_g(v, ix, temperature, top_p, min_p, key, i):
    """The token of position i drawn from the law of sample_topk by the Gumbel-max trick (noise _gumbel(key, i, token)), and its
    probability under that law."""
    return read_law_g(*topk_law(v, ix, temperature, top_p, min_p), key, i)


class Drawing:
    """How the tokens of one answer are drawn from the best logits of their rows (v decreasing, ix their tokens). Token i is always
    read with the noise of its position: the output does not depend on the drafts. temperature <= 0: the best token of the row.
    guard (formic.q4.think.ThinkGuard): what it says of a position: nothing most of the time; a token to write; or the probability
    of closing the reasoning there -- the token is drawn as usual, then replaced by </think> with the probability that is missing.
    The answer is therefore the one drawn without the guard, up to the point where its reasoning is closed."""

    def __init__(self, temperature, top_p, min_p, rng, guard=None):
        self.T, self.top_p, self.min_p, self.rng, self.guard = float(temperature), top_p, min_p, rng, guard; self.U = []
        self.key2 = int(rng.bit_generator.state["state"]["state"]) & (2 ** 63 - 1) if guard is not None else 0      # the noise of the closings: from the seed, without a draw
        self.key = int(rng.integers(0, 2 ** 63 - 1)) if self.T > 0 and sampler_kind() == "gumbel" else None      # (the Gumbel coupling: see sample_topk_g)

    def plain(self, v, ix, i, said=None):
        """the token of position i and its probability; said: what the guard answered for this row (None: nothing)"""
        if isinstance(said, int): return said, 1.0
        p, idx = topk_law(v, ix, self.T, self.top_p, self.min_p) if self.T > 0 else topk_law(v, ix, 1.0, 1.0, 0.0)
        if self.T <= 0: k = int(np.argmax(p)); t, q = int(idx[k]), float(p[k])
        elif self.key is not None: t, q = read_law_g(p, idx, self.key, i)
        else:
            while len(self.U) <= i: self.U.append(float(self.rng.random()))
            t, q = read_law(p, idx, self.U[i])
        if said is None or t == self.guard.CLOSE: return t, q
        w = np.flatnonzero(idx == self.guard.CLOSE); have = float(p[w[0]]) if len(w) else 0.0
        if have < said and _uniform(self.key2, i, 0) < (said - have) / (1.0 - have): return self.guard.CLOSE, said
        return t, q * (1.0 - max(said, have)) / max(1e-9, 1.0 - have)

    def token(self, v, ix, i):
        """a token of the answer (once per position, in order)"""
        g = self.guard
        if g is None or not g.open: return self.plain(v, ix, i)[0]
        t = self.plain(v, ix, i, g.row(v, ix))[0]; g.push(t); return t

    def draft(self, v, ix, i):
        """the first draft of position i, and its probability: the law of the token itself, nothing remembered"""
        g = self.guard; return self.plain(v, ix, i, g.row(v, ix, real=False) if g is not None and g.open else None)


class ContextLookup:
    """Drafts taken from the context (prompt lookup): the tokens that followed the last occurrence of the last N tokens of the
    context (prompt + what was written). A draft is checked like any other: the output does not depend on it."""
    def __init__(self, context, n=3):
        self.n = n; self.t = []; self.idx = {}
        self.extend(context)

    def extend(self, toks):
        n, t, idx = self.n, self.t, self.idx
        for x in toks:
            if len(t) >= n: idx[tuple(t[-n:])] = len(t)     # the n-gram ending here is followed by x (at len(t))
            t.append(int(x))

    def propose(self, k):
        if k <= 0 or len(self.t) < self.n: return []
        j = self.idx.get(tuple(self.t[-self.n:]))
        return self.t[j:j + k] if j is not None else []


def lookup_on():
    """FORMIC_Q4_LOOKUP=1 / 0: drafts taken from the context when they agree with the MTP block's first draft. Default: on on macOS
    (measured there), off elsewhere."""
    v = os.environ.get("FORMIC_Q4_LOOKUP", "").strip()
    return v == "1" if v in ("0", "1") else sys.platform == "darwin"


def sampler_kind():
    """'gumbel' or 'rank' (FORMIC_SAMPLER). Default: gumbel on macOS (measured there), rank elsewhere (the texts of a seed unchanged)."""
    v = os.environ.get("FORMIC_SAMPLER", "").strip().lower()
    return v if v in ("gumbel", "rank") else ("gumbel" if sys.platform == "darwin" else "rank")


def _generation_topk(m, S, new_in, max_new, temperature, top_p, top_k, min_p, rng, depth, stop, on_token, draft_fn, cut, room, cancel=None, draft_min_prob=0.0, drafter=None, context=None, guard=None):
    """Sampled decoding with 0 < top_k <= TOPK_DEVICE: the engine returns the top_k best logits of each row (selected on the
    device), the tokens are drawn here. Token i of the output is always sample_topk(its row, U[i]) with U[i] the i-th uniform
    of the generator: the output does not depend on the drafts. The drafts are drawn from the MTP block's top-k with the
    uniform of their position. draft_min_prob > 0 (adaptive depth): a further draft is chained only while the product of
    the probabilities the MTP block gave to the drafts drawn so far stays above it -- a doubtful draft is not built on.
    drafter (formic.q4.dflash.Drafter): the drafts come from it instead (up to `depth`, at most 7), each drawn from its selector
    with the uniform of its position -- the same coupling, the same exactness.
    guard (formic.q4.think.ThinkGuard): see Drawing. temperature <= 0 (the greedy decoding of a guarded reasoning): the best token."""
    D = Drawing(temperature, top_p, min_p, rng, guard); draw_p, draw, draft = D.plain, D.token, D.draft
    def drafts(row0, toks, base):
        """MTP entries of the rows whose next tokens are toks; then up to `depth` drafts of the tokens base, base + 1, ..."""
        if drafter is not None:
            if depth <= 0 or toks[-1] in stop or S.pos + 8 > S.max_ctx: return []
            return drafter.drafts(S, toks[-1], lambda sc, ids, i: draw_p(sc, ids, base + i), n=depth, min_prob=draft_min_prob)
        if not m.mtp_on: return []
        if lk is not None: lk.extend(toks)
        S.ple_prefetch([toks[-1]])                       # the rows of the next pass come from the disk while the drafts are computed
        if depth <= 0: S.spec_feed(row0, toks, 0); return []
        t, joint = draft(*S.topk_feed(row0, toks, top_k), base); d = [t]; S.ple_prefetch([toks[-1], t], 1)
        if lk is not None:
            # the context continues the same way as the MTP block's first draft: its next tokens are taken as the drafts (up to 7,
            # what a pass holds), instead of chaining the block on itself
            c = lk.propose(7)
            if len(c) > 1 and c[0] == t: lstat[0] += 1; return c
        while len(d) < depth and S.mtp_n + 1 <= S.max_ctx and d[-1] not in stop and joint >= draft_min_prob:
            t, p = draw_p(*S.topk_feed(-1, [d[-1]], top_k), base + len(d)); joint *= p; d.append(t); S.ple_prefetch([toks[-1]] + d, len(d))
        if len(d) > 1: S.topk_unchain(len(d) - 1)
        return d
    out = []; fed = []; passes = drafted = accepted = 0
    # (context: the whole prompt, its last token included; the tokens written are added as they come)
    lk = ContextLookup(list(context) if context else list(new_in)) if (drafter is None and depth > 0 and lookup_on()) else None; lstat = [0]
    t0 = time.perf_counter()
    v, ix, rows = S.topk_prefill(new_in, top_k); nxt = draw(v, ix, 0)
    dr = drafts(rows - 1, [nxt], 1)
    t_pre = time.perf_counter() - t0; out.append(nxt)
    if on_token: on_token(nxt)
    t1 = time.perf_counter()
    while len(out) < max_new and out[-1] not in stop and room() > 0 and not (cancel and cancel()):
        if draft_fn is not None: dr = list(draft_fn(out))
        dr = cut(dr)[:min(room(), max(0, max_new - len(out)))]
        base = len(out); V, IX = S.topk_verify([out[-1]] + dr, top_k); new = []; n_acc = 0
        for i in range(len(dr) + 1):
            t = draw(V[i], IX[i], base + i); new.append(t)
            if i < len(dr) and t == dr[i]: n_acc += 1
            else: break
        S.commit(n_acc + 1); dr2 = drafts(0, new, base + len(new))
        fed += [out[-1]] + dr[:n_acc]; passes += 1; drafted += len(dr); accepted += n_acc; dr = dr2
        for t in new:
            out.append(t)
            if on_token: on_token(t)
            if len(out) >= max_new or t in stop: break
    dt = time.perf_counter() - t1
    st = dict(prefill_tokens=len(new_in), prefill_s=t_pre, new_tokens=len(out), decode_s=dt, decode_tok_s=(len(out) - 1) / dt if dt > 0 and len(out) > 1 else 0.0,
              passes=passes, drafted=drafted, accepted=accepted, tokens_per_pass=(len(out) - 1) / max(1, passes), lookup_passes=lstat[0],
              finish="stop" if out[-1] in stop else "cancelled" if (cancel and cancel()) else "length", sampler="top-k on the device")
    return out, st, fed


def run_generation(m, S, new_in, max_new, *args, **kw):
    """_run_generation, a long prompt being read first by blocks: everything but its last token goes through feed_prompt (on
    the GPU graph: native q4_gblock), then the generation starts from the last token. Same state, same tokens."""
    n_feed = 0; t_feed = 0.0; new_in = list(new_in)
    if len(new_in) > 24 and S.pos + len(new_in) + 2 <= S.max_ctx:
        try: rm = m.read_mode(); chunk = max(256, int(rm.get("block") or 0), int(rm.get("layers") or 0))   # slices at least as large as a block (or a group read layer by layer)
        except Exception: chunk = 256
        t0 = time.perf_counter(); n_feed = feed_prompt(m, S, new_in[:-1], new_in[-1], cancel=kw.get("cancel"), chunk=chunk); t_feed = time.perf_counter() - t0
        if n_feed < len(new_in) - 1:                           # cancelled while reading
            return [], dict(prefill_tokens=n_feed, prefill_s=t_feed, new_tokens=0, decode_s=0.0, decode_tok_s=0.0, passes=0, drafted=0, accepted=0, tokens_per_pass=0.0, finish="cancelled"), []
        new_in = new_in[-1:]
    out, st, fed = _run_generation(m, S, new_in, max_new, *args, **kw)
    st["prefill_tokens"] += n_feed; st["prefill_s"] += t_feed
    return out, st, fed


def _run_generation(m, S, new_in, max_new, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, depth=1, stop=(), on_token=None, draft_fn=None, cancel=None, draft_min_prob=0.0, drafter=None, context=None, guard=None):
    """The decoding loop on a model and a state (formic.q4.native): feed new_in, then generate up to max_new tokens.
    Greedy (temperature <= 0) or sampled; with the MTP block, `depth` drafts are verified per pass: a pass on [next token]
    + drafts gives the logits of every position, the tokens are chosen row after row (argmax, or one draw of the generator
    per row) and a draft is kept only if it is the token chosen for its position -- so the tokens, and the draws, are those
    of the decode without drafts. draft_fn (tests): replaces the drafts, called with the tokens generated so far.
    guard (formic.q4.think.ThinkGuard): keeps the reasoning from going on for ever; it changes nothing as long as it does not.
    Returns (tokens, stats, the generated tokens that were fed to the state)."""
    stop = set(stop or ()); depth = depth if (m.mtp_on or drafter is not None) else 0; greedy = temperature <= 0; rng = np.random.default_rng(seed)
    out = []; fed = []; passes = drafted = accepted = 0
    cut = lambda d: d[:next((i + 1 for i, t in enumerate(d) if t in stop), len(d))]        # nothing is fed after a stop token
    room = lambda: max(0, S.max_ctx - S.pos - 2)
    if guard is not None and not guard.open: guard = None
    if not greedy and 0 < top_k <= TOPK_DEVICE and top_k <= m.vocab:
        return _generation_topk(m, S, new_in, max_new, temperature, top_p, top_k, min_p, rng, depth, stop, on_token, draft_fn, cut, room, cancel, draft_min_prob, drafter, context, guard)
    if greedy and guard is not None and m.vocab >= 20:          # the rows are needed: the 20 best logits, the best of them drawn
        return _generation_topk(m, S, new_in, max_new, 0.0, 1.0, 20, 0.0, rng, depth, stop, on_token, draft_fn, cut, room, cancel, draft_min_prob, drafter, context, guard)
    t0 = time.perf_counter()
    mdepth = 0 if drafter is not None else depth                      # MTP drafts only without the drafter
    argmax_draw = lambda sc, ids, i: (int(ids[0]), 1.0)
    def ddrafts(anchor):
        if drafter is None or depth <= 0 or anchor in stop or S.pos + 8 > S.max_ctx: return None
        return drafter.drafts(S, anchor, argmax_draw if greedy else (lambda sc, ids, i: (int(ids[0]), 1.0)), n=depth)
    def full(lg):
        """a token from the logits of the whole vocabulary (top_k 0, or above TOPK_DEVICE)"""
        if guard is not None and guard.open:
            ix = np.argpartition(-lg, 64)[:64]; ix = ix[np.argsort(-lg[ix], kind="stable")]; said = guard.row(lg[ix], ix)
            t = said if isinstance(said, int) else sample_logits(lg, temperature, top_p, top_k, min_p, rng)
            if isinstance(said, float) and t != guard.CLOSE:    # (what is missing to reach the probability, from that of the row before the nucleus)
                have = guard.pc
                if have < said and float(rng.random()) < (said - have) / (1.0 - have): t = guard.CLOSE
            guard.push(t); return t
        return sample_logits(lg, temperature, top_p, top_k, min_p, rng)
    if greedy:
        nxt, dr = S.spec_prefill(new_in, mdepth)
    else:
        lg, rows = S.spec_prefill_logits(new_in); nxt = full(lg)
        dr = S.spec_feed(rows - 1, [nxt], mdepth) if m.mtp_on else []
    if drafter is not None: dr = ddrafts(nxt) or []
    t_pre = time.perf_counter() - t0; out.append(nxt)
    if on_token: on_token(nxt)
    t1 = time.perf_counter()
    while len(out) < max_new and out[-1] not in stop and room() > 0 and not (cancel and cancel()):
        if draft_fn is not None: dr = list(draft_fn(out))
        dr = cut(dr)[:min(room(), max(0, max_new - len(out)))]
        if greedy:
            new, dr2 = S.spec_step(out[-1], dr, mdepth); n_acc = len(new) - 1
        else:
            lg = S.verify([out[-1]] + dr); new = []; n_acc = 0
            for i in range(len(dr) + 1):
                t = full(lg[i]); new.append(t)
                if i < len(dr) and t == dr[i]: n_acc += 1
                else: break
            S.commit(n_acc + 1); dr2 = S.spec_feed(0, new, mdepth) if m.mtp_on else []
        if drafter is not None: dr2 = ddrafts(new[-1]) or []
        fed += [out[-1]] + dr[:n_acc]; passes += 1; drafted += len(dr); accepted += n_acc; dr = dr2
        for t in new:
            out.append(t)
            if on_token: on_token(t)
            if len(out) >= max_new or t in stop: break
    dt = time.perf_counter() - t1
    st = dict(prefill_tokens=len(new_in), prefill_s=t_pre, new_tokens=len(out), decode_s=dt, decode_tok_s=(len(out) - 1) / dt if dt > 0 and len(out) > 1 else 0.0,
              passes=passes, drafted=drafted, accepted=accepted, tokens_per_pass=(len(out) - 1) / max(1, passes),
              finish="stop" if out[-1] in stop else "cancelled" if (cancel and cancel()) else "length")
    return out, st, fed


def feed_prompt(m, S, toks, next_tok, cancel=None, chunk=256, on_progress=None):
    """Feed the tokens of a prompt whose continuation is known (next_tok follows toks[-1]) by slices, so that a long prompt can
    be cancelled and reported on the way. Returns the number of tokens fed (all of them unless cancelled). On the GPU graph a
    slice is read by blocks (native q4_gblock: layer by layer, the experts of a block decoded once for the tokens that share
    them): keep the slices at least as large as the block (256 rows)."""
    done = 0
    while done < len(toks) and not (cancel and cancel()):
        sl = toks[done:done + chunk]; nxt = toks[done + len(sl)] if done + len(sl) < len(toks) else next_tok
        ah = toks[done + len(sl):done + len(sl) + chunk]
        if ah: S.ple_prefetch(list(sl) + list(ah), len(sl))     # the rows of the next slice come from the disk while this one is read
        S.feed(sl, nxt if m.mtp_on else -1); done += len(sl)
        if on_progress: on_progress(done, len(toks))
    return done


class Q4Engine:
    def _read_embed(self, log=None):
        """The rows of the token embedding (1 GB of file) go to the page cache once the model is loaded, beside the first request: each
        word seen for the first time was a read from the disk in the middle of a pass, up to 0.4 s for every answer being written
        (SATA disk just after a load, 2026-12-25)."""
        if self.free_ram() < 3e9: return
        import threading

        def run():
            t = time.time(); n = 0; b = bytearray(8 << 20)
            try:
                with open(self._embed_path, "rb", buffering=0) as f:
                    while True:
                        k = f.readinto(b)
                        if not k: break
                        n += k
                if log: log(f"[token rows: {n / 1e9:.1f} GB read in {time.time() - t:.0f} s]")
            except OSError: pass
        threading.Thread(target=run, daemon=True, name="formic-embed").start()

    def __init__(self, pkg, cache, gpu=False, plan="auto", threads=0, ctx=4096, mtp=True, layers=None, counts=None, vram_gb=0.0, od_gb=0.0,
                 fixed_share=0.0, costs=None, device=0, ple_warm=None, log=None, vision=True, image_max_pixels=None, profile="auto", side_ctx=0, min_ctx=0,
                 drafter=None, side_n=1, experts=None, side_keep=False):
        """pkg: the package directory (coeur/, table_ple_4bits/, annexes/); cache: the directory written by
        `python -m formic.q4.cli prepare`. plan: placement of the experts on the GPU -- auto (from the free VRAM and RAM), fx,
        fv2, host, demand, auto-demand (formic.q4.placement). profile: "auto" applies the machine profile written by
        `python -m formic.q4.cli tune` when there is one (kernel switches, MTP depth, costs of the planner; formic.q4.tune),
        "off" ignores it, or the path of a profile file. costs: None = the profile's, else the defaults. side_ctx: positions
        of a second, smaller decoding state the server keeps for a second conversation (formic.api.backend_q4): its VRAM is
        set aside when the experts are placed; "auto" = a quarter of the context, at most 32 768 (none under 16 384). side_n:
        how many such side states the server may keep (--slots N: N - 1), each of side_ctx positions, all set aside. side_keep:
        they were asked for (--slots N): 'auto' keeps them even when the context sends experts to host memory.
        min_ctx: with ctx "fit", the context is never smaller than this (a card too small for every expert gets a usable
        context anyway: a few more experts go to host memory). drafter: directory of a DFlash2 drafter (formic.q4.dflash; GPU
        only; or $FORMIC_Q4_DRAFTER): it proposes up to 7 drafts per pass instead of the MTP block.
        experts: experts per token (top-k of the router), or "auto" (default; or $FORMIC_Q4_EXPERTS): 12 when every expert is on
        the card -- measured on SuperGPQA questions answered directly, +3.3 points (on 600 questions never used to choose it) and
        -3 % of perplexity on maths solutions, for 1 to 3 % of writing speed on an RTX 5090 -- and the model's 8 when experts stay
        in host memory or on the CPU (each token would then bring more experts over the bus)."""
        log = log or (lambda *a: None); t0 = time.perf_counter()
        self.side_auto = side_ctx == "auto"; self.side_ctx = 0 if self.side_auto else int(side_ctx or 0); self.side_n = max(1, int(side_n or 1))
        self.pkg = pkg; self.cache = cache; self.layers = layers; auto_ctx = ctx in (None, 0, "0", "auto"); fit_ctx = ctx == "fit"
        self.ctx = 4096 if (auto_ctx or fit_ctx) else int(ctx); self.ctx_fit = None
        core = os.path.join(pkg, "coeur"); mdl = os.path.join(pkg, "annexes", "modele"); cfg = os.path.join(mdl, "config.json")
        mdir = os.path.join(pkg, "annexes", "mtp") if (mtp and os.path.isdir(os.path.join(pkg, "annexes", "mtp"))) else None
        ex = str(experts if experts not in (None, "") else os.environ.get("FORMIC_Q4_EXPERTS", "auto")).strip().lower()
        self.experts_auto = ex == "auto" and bool(gpu)
        k0 = 12 if self.experts_auto else (int(ex) if ex.isdigit() and int(ex) > 0 else None)
        self.m = q4n.Q4Model(core, cache, cfg, threads=threads, mtp_dir=mdir, layers=layers, top_k=k0)
        try: self.m.open_cache()
        except RuntimeError as ex:
            if mdir and "mtp." in str(ex):                        # the views of the cache are those of another MTP block
                raise RuntimeError(f"the cache {cache} was built for another MTP block than the package's: run `formic prepare --rebuild` "
                                   f"(only the views of the MTP block are rebuilt, about a minute) [{ex}]") from None
            raise
        if mdir: self._check_mtp_cache(mdir, cache)
        tp = os.environ.get("FORMIC_Q4_PLE_TABLE") or os.path.join(cache, "ple_codes_i8.bin")      # (a copy of that file, and of its .json, on a faster disk)
        T = PleTable(os.path.join(pkg, "table_ple_4bits"), cache_path=tp); T.open(); self.m.ple_open(T)
        self._embed_path = self.m.embed_cache()
        self.tok = Q4Tokenizer(mdl); self.gen_cfg = {}; self.mm = None
        vdir = os.path.join(pkg, "annexes", "vision")
        if vision and os.path.isdir(vdir):                        # images and scanned PDF pages: the vision tower of the package (CPU)
            from .multimodal import Multimodal
            vc = (json.load(open(cfg, encoding="utf-8")).get("vision_config") or {})
            nb = self.m.vision_open(vdir, int(vc.get("num_heads", 16)))
            self.mm = Multimodal(self.m, self.tok, mdl, max_pixels=image_max_pixels, log=log)
            log(f"vision tower: {nb} blocks")
        try: self.gen_cfg = json.load(open(os.path.join(mdl, "generation_config.json")))
        except Exception: pass
        try: tc = json.load(open(cfg, encoding="utf-8")); self.max_positions = int((tc.get("text_config") or tc).get("max_position_embeddings", 1 << 20))
        except Exception: self.max_positions = 1 << 20
        if self.side_auto and not (auto_ctx or fit_ctx): self.side_ctx = min(32768, self.ctx // 4) if self.ctx >= 16384 else 0
        self.placement = None; self.note = None; self.host_limit = None; self.gpu = bool(gpu); self.profile = None; self.depth_default = 1; self.min_prob_default = 0.0; self.fingerprint = None; self.fit_all = True
        self.drafter = None; self._df_path = None; self._df_bytes = 0.0
        if gpu:
            from . import dflash
            self._df_path = dflash.find(drafter)
            if drafter and not self._df_path: raise ValueError(f"no DFlash2 drafter in {drafter} (config.json and model.safetensors expected)")
            if self._df_path: self._df_bytes = dflash.vram_bytes(self._df_path)      # set aside before the experts are placed
        if self.ctx > self.max_positions: raise ValueError(f"context of {self.ctx} positions: the model has {self.max_positions}")
        if gpu:
            from . import tune as tn
            from .. import native as qn
            if vram_gb and vram_gb > 0 and sys.platform == "darwin":   # a smaller Mac simulated: the Metal backend's own budgets follow it too
                os.environ.setdefault("FORMIC_METAL_SIM_GB", str(float(vram_gb)))
            name = self.m.gpu_init(device); mode = os.environ.get("FORMIC_Q4_PROFILE") or profile or "off"
            try: self.fingerprint = tn.fingerprint(self.m, name)
            except Exception: self.fingerprint = None
            if mode != "off" and self.fingerprint is not None and not (mode == "auto" and layers is not None):   # a truncated graph (tests) takes a profile only when one is named
                self.profile = tn.load_profile(self.fingerprint, None if mode == "auto" else mode)
            for k in tn.SWITCH_ORDER: self.m.gpu_option(k, None)   # the switches are per process: nothing left of an engine loaded before
            # Metal, no machine profile: up to 3 MTP drafts per pass while their joint probability stays above 0.5. A pass of 3 tokens
            # costs 1.4 times a pass of one on an Apple M5 Max (sampled writing, 5 texts: 66.9 tokens/s with 1 draft, 75.9 with 2,
            # 78.7 with this setting; same tokens). `formic tune` measures it per machine; FORMIC_Q4_DEPTH_MAC=depth[:min_prob].
            if sys.platform == "darwin":
                try:
                    dm = os.environ.get("FORMIC_Q4_DEPTH_MAC", "3:0.5").split(":")
                    self.depth_default = max(0, int(dm[0])); self.min_prob_default = float(dm[1]) if len(dm) > 1 else 0.0
                except Exception: pass
            if self.profile:
                # Mac: the path of the fast reading formic tune kept (formic.q4.tune_read; read by the Metal backend at its first
                # product, after this): the operator's own setting of a variable wins
                for k, v in (self.profile.get("reading_env") or {}).items(): os.environ.setdefault(str(k), str(v))
                done = tn.apply_switches(self.m, self.profile.get("switches")); self.depth_default = int(self.profile.get("depth", 1))
                self.min_prob_default = float(self.profile.get("min_prob", 0.0))
                if costs is None and self.profile.get("costs"): costs = tuple(self.profile["costs"])
                log(f"machine profile {self.profile.get('id')} ({self.profile.get('date')}): {len(done)} settings, MTP depth {tn.depth_label(self.depth_default, self.min_prob_default)}"
                    + (f", costs {list(costs)}" if self.profile.get("costs") else "") + (f" -- {tn.profile_note(self.profile)}" if tn.profile_note(self.profile) else ""))
            # Mac, --vram-gb: a smaller Mac simulated -- the budgets of the reading (copies, blocks, context) are taken from that memory,
            # not from the free memory of this one (unified memory: what the engine takes, the system does not have)
            self._vram_sim = vram_gb * 1e9 if (vram_gb and vram_gb > 0 and sys.platform == "darwin") else 0.0
            try: self._blk_auto = "FORMIC_Q4_READ_BLOCK" not in os.environ and self._gpu_total() >= 10e9   # blocks of 1 024 rows: decided
            except Exception: self._blk_auto = False                                                            # once the experts are placed
            costs = tuple(costs) if costs is not None else tn.COSTS_DEFAULT; self.costs = costs
            # ctx "fit": the largest context that keeps every expert in VRAM (F1X4, or F1XV -- 11 % smaller, read as directly --
            # where needed): about twice the context of "auto" for a few percent of speed, and none of the slowdown of experts
            # read from host memory. Computed for every load: the log tells what the context asked for costs.
            try:
                self.ctx_fit, side_fit = self._fit_positions(vram_gb)
                if sys.platform == "darwin" and os.environ.get("FORMIC_Q4_FIT_MAC", "1") != "0":
                    # Mac (unified memory): the speed first. Every expert in F1X4 with the model's whole context when it fits (128 GB);
                    # else in F1X4 with 262 144 positions, what is left going to the copies of the fast reading (48 to 64 GB); else in
                    # F1X4 with the largest context of at least 32 768; else the rule above (F1XV, then the experts on demand). Measured
                    # on the M5 Max with 48 GB for the GPU (a 64 GB Mac simulated): the rule above gave 934 912 positions with the
                    # experts in F1XV and no copies -- reading 622 to 652 tokens/s, writing 66 to 70 (journal, part C).
                    x4, side4 = self._fit_positions(vram_gb, x4=True)
                    if x4 >= self.max_positions: self.ctx_fit, side_fit = x4, side4
                    elif x4 >= 262144: self.ctx_fit, side_fit = 262144, min(side4, 32768)
                    elif x4 >= 32768: self.ctx_fit, side_fit = x4, side4
                if fit_ctx:
                    self.ctx = self.ctx_fit
                    if self.side_auto: self.side_ctx = side_fit
                    floor = min(int(min_ctx or 0), self.max_positions)
                    if self.ctx < floor:                      # a usable context on a small card, paid with experts in host memory
                        self.ctx = floor
                        if self.side_auto: self.side_ctx = 0
                    log(f"context 'fit': {self.ctx} positions, " + ("every expert on the card" if self.fit_all and self.ctx == self.ctx_fit
                                                                       else "the card cannot hold every expert with this context: part of them go to host memory")
                        + (f"; second slot {self.side_ctx}" if self.side_ctx else ""))
            except Exception as ex:
                if fit_ctx: raise
                self.ctx_fit = None
            # a context asked for that sends experts to host memory: no second slot unless one is asked for, as for 'fit' above (its
            # 0.9 GB hold 540 experts: RTX 3060, 131 072 positions, 2026-12-24: writing 33 -> 38.5 tokens/s, reading 300 -> 589 without it)
            if self.side_auto and self.side_ctx and not side_keep and not fit_ctx and self.ctx_fit is not None and self.ctx_fit < self.ctx: self.side_ctx = 0
            pl.release_file_pages()                            # Windows: the files just read and checked do not count as memory in use
            self.host_limit = self._host_limit(plan, vram_gb)
            if self.host_limit: log(f"host memory: the driver page-locks up to {self.host_limit / 1e9:.1f} GB on this machine")
            self._host_keep = None
            place = lambda: pl.make_plan(self.m, plan, counts=counts, vram_bytes=(vram_gb * 1e9 - self.state_bytes() if vram_gb > 0 else None), fixed_share=fixed_share,
                                         costs=costs, reserve_bytes=self.state_bytes(), host_limit=self.host_limit, host_keep=self._host_keep)
            try:
                plan_arr, summary = place()
                if self.host_limit and not self._reads_fast(summary): plan_arr, summary = self._more_host(place, plan, vram_gb, plan_arr, summary, log)
            except ValueError as ex:
                # a very small Mac (8 GB): the buffers of the block reading (~2.4 GB) are what does not fit -- the prompts are then read
                # pass by pass (slower) rather than the model not loading at all
                if not (sys.platform == "darwin" and "does not fit" in str(ex) and self.block_bytes() > 0.5e9):
                    best = 0 if (auto_ctx or fit_ctx) else self._largest_ctx(place)
                    if not best: raise
                    raise RuntimeError(f"a context of {self.ctx:,} tokens does not fit on this machine; the largest one is about {best:,}: use --ctx {best}") from None
                self._no_blocks = True; self.m.gpu_option("FORMIC_Q4_READ_BLOCK", 0)
                log("this Mac's GPU share cannot also hold the buffers of the block reading: prompts are read pass by pass (slower)")
                plan_arr, summary = place()
            # a context asked for that leaves the experts too little room: said at once, with the largest one that keeps the fast reading
            self.note = None
            if not auto_ctx and not fit_ctx and sys.platform != "darwin" and plan == "auto" and not self._reads_fast(summary):
                best = self._largest_ctx(place)
                if best and best < self.ctx: self.note = f"prompts are read more slowly with a context of {self.ctx:,} tokens on this machine; up to {best:,} they are read at full speed (--ctx {best})"
                if self.note: log(self.note)
            # what the caches of experts leave free once the rest is placed: the decoding states, and with experts kept in host
            # memory (tier 5) also the buffers of the block reading and a margin for what grows with the reading (measured on an
            # RTX 3060: 0.88 GB of state with its block buffers for 16 384 positions, +0.09 GB over a prompt of 4 096 tokens; with
            # 0.35 GB of margin 83 MB stayed free after that prompt)
            # Blocks of 1 024 rows (an expert's weights decoded once for 4 times more tokens): the default on cards of 10 GB and
            # more, never with experts loaded on demand (no block reading there). Decided before the reserve below, which then
            # holds their buffers (block_bytes reads self._rb_plan): with experts in host memory they come out of the expert
            # cache (the experts of a group read layer by layer are copied once per group: the cache matters for the writing);
            # else out of the free VRAM, checked once the weights are placed. FORMIC_Q4_READ_BLOCK_AUTO=0: blocks of 256.
            tiers = summary.get("experts") or {}
            blk1024 = os.environ.get("FORMIC_Q4_READ_BLOCK_AUTO", "1") != "0" and bool(getattr(self, "_blk_auto", False)) and not (tiers.get(pl.TIERS[3]) or od_gb > 0 or float(summary.get("od_bytes", 0.0)) > 0)
            self._rb_plan = 1024 if blk1024 else None
            reserve = 0.2e9 + self.kv_bytes() + self._df_bytes
            # (+0.3 GB since the cuBLAS reading, the layer-by-layer groups and the block MTP: 41 graphs per block size and cuBLAS's
            # own allocations ran out of memory at a graph launch on an RTX 3060 with 0.5 GB)
            # (the buffers of the prompt reading are carved out of the expert pool while a prompt is read, q4_xc_carve, unless
            # FORMIC_Q4_XC_SHARE=0: then they are set aside here, for good)
            share = os.environ.get("FORMIC_Q4_XC_SHARE", "1") != "0"
            if float(summary.get("xc_bytes", 0.0)) > 0: reserve = float(os.environ.get("FORMIC_Q4_XC_MARGIN_GB", "0.8")) * 1e9 + 1.08 * self.kv_bytes() + self.side_bytes() + (0.3e9 if share else self.block_bytes()) + self._df_bytes
            self.m.set_ondemand(od_gb * 1e9 if od_gb > 0 else float(summary.get("od_bytes", 0.0)), reserve)
            # prompts read by blocks of 1 024 rows instead of 256 on cards of 10 GB and more (measured on an RTX 5090, 2026-12-15: +13 to
            # +16 % of reading with every expert on the card, x1.8 to x2 with a 12 GB card simulated: each expert of host memory is
            # copied once per block, 4 times less often). Their buffers (+0.5 GB) never move experts to a slower tier: with experts in
            # host memory they come out of the expert cache; with every expert on the card only if the card has room left; never with
            # experts computed in host memory or loaded on demand (no block reading there).
            xcb = float(os.environ.get("FORMIC_Q4_XC_GB", 0)) * 1e9 or float(summary.get("xc_bytes", 0.0))
            extra = 0.0                                        # (the reserve above holds the buffers of the blocks of 1 024)
            self.m.set_xcache(xcb)
            if xcb > 0: self.m.set_ahead(os.path.join(os.path.dirname(os.path.abspath(__file__)), "expert_ahead_F14.npz"))
            try: self.device = self.m.gpu_graph(device=device, plan=plan_arr)
            except Exception as ex:
                if self.note is None or "memory" not in str(ex): raise
                raise RuntimeError(f"a context of {self.ctx:,} tokens does not fit on this machine ({ex}): use --ctx {best}") from None
            self.placement = dict(summary, rapport=self.m.placement)
            pl.release_file_pages()                            # (the weights are on the card or page-locked now: the room goes to the PLE table)
            log(f"GPU: {self.device} | placement: {json.dumps(self.placement, default=float)}")
            if sys.platform == "darwin":                       # the Mac as the Metal backend sees it, and the self-tests of its matrix units
                try:
                    from .. import metal as _mt
                    mc, stt = _mt.machine(), _mt.selftest()
                    if mc: log(f"Mac: {mc['chip']}, {mc['gpu_cores']} GPU cores, {mc['memory_gb']:.0f} GB of memory ({mc['gpu_working_set_gb']:.1f} GB usable by the GPU), "
                               f"Apple GPU family {mc['apple_family']}{', Metal 4' if mc['metal4'] else ''}, macOS {mc['macos']}")
                    if stt and "error" not in stt:
                        log(f"matrix units (self-tests against the CPU): simdgroup matrices {stt['simdgroup_matrices']}, Metal 4 matmul2d {stt['matmul2d']}"
                            + (f" ({stt['matmul2d_tflops']:.0f} TFLOP/s bf16)" if stt["matmul2d"] == "passed" else "") + f", 8-bit products {'passed' if stt['int8_products'] else 'off'}")
                except Exception as ex:
                    log(f"Mac facts unavailable: {ex}")
            if blk1024 and xcb <= 0 and not auto_ctx:          # every expert on the card: the room left must hold the context asked for too
                try: blk1024 = self._gpu_free() - 1.08 * self.kv_bytes() - self.side_bytes() - self.block_bytes() > 1.0e9
                except Exception: blk1024 = False
                if not blk1024: self._rb_plan = None
            # Metal, every expert on the card and room to spare: blocks of 2 048 rows (the routed experts on the matrix units read
            # each expert's weights once per block: measured on an Apple M5 Max, 1 283 -> 1 417 tokens/s on 8 192 tokens; 4 096
            # rows: +3 % more on long prompts, -8 % on 2 000 tokens). FORMIC_Q4_READ_BLOCK_MAC sets the rows (1024: as elsewhere).
            blk_rows = 1024
            if blk1024 and sys.platform == "darwin" and xcb <= 0:
                try:
                    want = max(1024, min(4096, int(os.environ.get("FORMIC_Q4_READ_BLOCK_MAC", "4096")) // 1024 * 1024))
                    if want > 1024 and self.m.read_mode().get("matrix_experts") and self._gpu_free() - 1.08 * self.kv_bytes() - self.side_bytes() - self.block_bytes() - 0.65e6 * (want - 1024) > 4.0e9:
                        blk_rows = want; self._rb_plan = want
                except Exception: pass
            if blk1024: self.m.gpu_option("FORMIC_Q4_READ_BLOCK", blk_rows)
            self.blk1024 = blk1024
            # cuBLAS prompt reading: bf16 copies of the dense matrices kept on the card (about 3.2 GB) when it has the room for them
            # beyond the context asked for (and a margin); FORMIC_Q4_BLAS_KEEP_GB caps them (0: none, every block writes them out)
            self.blas_kept = 0.0
            try:
                if self.m.read_mode().get("cublas") and xcb <= 0:
                    cap = float(os.environ.get("FORMIC_Q4_BLAS_KEEP_GB", "8")) * 1e9
                    room = self._gpu_free() - (0.0 if auto_ctx else 1.08 * self.kv_bytes() + self.side_bytes()) - self.block_bytes() - float(os.environ.get("FORMIC_Q4_BLAS_KEEP_MARGIN_GB", "1.5")) * 1e9
                    if min(cap, room) > 0.1e9: self.blas_kept = self.m.blas_keep(min(cap, room))
                    if self.blas_kept: log(f"prompt reading: {self.blas_kept / 1e9:.1f} GB of bf16 dense weights kept on the card")
            except Exception as ex:
                log(f"bf16 dense weights not kept: {ex}")
            ex_ = summary.get("experts") or {}; out = {k: v for k, v in ex_.items() if k in (pl.TIERS[2], pl.TIERS[3], pl.TIERS[5])}
            if self.experts_auto:                             # 12 experts per token only when the card holds every expert
                off = sum((summary.get("share_of_uses") or {}).get(k, 0.0) for k in out) if out else 0.0
                if off >= 0.005: self.m.set_top_k(self.m.top_k_model)
                log(f"experts per token: {self.m.c['top_k']} " + ("(every expert on the card: 12 instead of the model's 8)" if off < 0.005 else
                    f"(the model's {self.m.top_k_model}: {100 * off:.1f} % of the expert uses are off the card, 12 would bring more of them over the bus)"))
            # MTP drafts per pass without a machine profile: a further draft pays on a large card that holds every expert (formic.q4.tune)
            if sys.platform != "darwin" and self.profile is None and layers is None:
                self.depth_default, self.min_prob_default = tn.depth_for(int((self.fingerprint or {}).get("sms", 0)), sum((summary.get("share_of_uses") or {}).get(k, 0.0) for k in out) if out else 0.0)
                if self.depth_default > 1: log(f"MTP drafts: {tn.depth_label(self.depth_default, self.min_prob_default)} (every expert on a card of {self.fingerprint['sms']} multiprocessors)")
            # Metal, fast reading: FORMIC_Q4_READ_EXPERTS=8 reads the prompts with the model's own experts per token while the answers
            # are written with 12 (a third less expert work when a prompt is read; measured on an Apple M5 Max with the 8-bit
            # products: 2 482 -> 3 124 tokens/s on 8 192 tokens, mean KL against the exact reading 0.006 -> 0.016). Default: as the
            # writing (the user chose the 8-bit products with 12 experts, 2026-12-18). The exact reading always uses the writing's.
            self.read_experts = 0
            try:
                if sys.platform == "darwin" and self.m.read_mode().get("matrix_experts"):
                    rk = int(os.environ.get("FORMIC_Q4_READ_EXPERTS", "0"))
                    if 0 < rk < int(self.m.c["top_k"]):
                        self.m.gpu_option("FORMIC_Q4_READ_EXPERTS", rk); self.read_experts = rk
                        log(f"experts per token while a prompt is read: {rk} (fast reading; {self.m.c['top_k']} when writing)")
            except Exception as ex:
                log(f"experts of the reading not set: {ex}")
            if pl.TIERS[5] in ex_:
                xs = self.m.xc_stats()
                log(f"expert cache: {ex_[pl.TIERS[5]]} experts kept in host memory ({xs['host_bytes'] / 1e9:.1f} GB), {int(xs['slots'])} slots on the card "
                    f"({xs['slots'] * xs['slot_bytes'] / 1e9:.1f} GB): the experts the text uses are brought to the card as it goes")
            if out and not auto_ctx:                          # the price of the context asked for, said at once
                share = sum((summary.get("share_of_uses") or {}).get(k, 0.0) for k in out)
                log(f"context of {self.ctx} positions: {sum(out.values())} experts off the card ({100 * share:.1f} % of the uses), writing and reading are slower"
                    + (f"; a context of {self.ctx_fit} positions keeps them all on the card" if self.ctx_fit and self.ctx_fit < self.ctx and self.ctx_fit > 4096 else ""))
            if auto_ctx:
                # automatic context: the positions that fit in the VRAM left once the weights are placed (measured, not
                # estimated), the plan having been made for the minimum context -- no speed is traded for context. A larger
                # context is a choice: --ctx N, and the plan then moves experts out of their fastest format to make room.
                fixed = 0.30e9 + 0.30e9 + (0.65e6 * (1024 - 256) if blk1024 else 0.0)   # the rest of a state, its snapshot, the buffers (blocks of 1 024 rows); a margin
                total = int(max(4096, min(self.max_positions, (self._gpu_free() - fixed) // self.bytes_per_position())))
                if self.side_auto and total >= 24576:     # the side state takes a fifth of the positions (at most 32 768) and its own buffers
                    self.side_ctx = min(32768, total // (4 + self.side_n)); total -= self.side_n * (self.side_ctx + int(0.25e9 // self.bytes_per_position()))
                self.ctx = total
                log(f"automatic context: {self.ctx} positions ({self.bytes_per_position() / 1024:.1f} KB of VRAM per position)")
        if gpu:
            # Metal (unified memory): bf16 copies of the routed experts kept for the prompt reading on the matrix units, layer by
            # layer from the first, in the memory left once the context asked for has its room (a block then reads them in place
            # instead of writing 256 experts out per layer: measured on an Apple M5 Max). Automatic budget: the device keeps a
            # quarter of its working set free; FORMIC_Q4_MX_KEEP_GB sets it (0: none). The decoding never reads these copies.
            self.mx_kept = 0.0
            try:
                if self.m.read_mode().get("matrix_experts") and xcb <= 0 and layers is None:
                    env = os.environ.get("FORMIC_Q4_MX_KEEP_GB", "auto").strip().lower(); gi = {"free": self._gpu_free()}; tot = self._gpu_total()
                    states = 1.08 * self.kv_bytes() + self.side_bytes() + self.block_bytes()
                    room = gi["free"] - states - 6e9
                    cap = min(room, 0.75 * tot - (tot - gi["free"]) - states) if env in ("", "auto") else min(room, float(env) * 1e9)
                    if cap > 1e9: self.mx_kept = self.m.mx_keep(cap)
                    if self.mx_kept: log(f"prompt reading: {self.mx_kept / 1e9:.1f} GB of {'8-bit' if self.m.read_mode().get('int8_products') else 'bf16'} routed experts kept on the card")
            except Exception as ex:
                log(f"bf16 routed experts not kept: {ex}")
            # Metal: the drafts' own lm_head (FORMIC_Q4_DRAFT_HEAD: q4 | first:N | top:N; see Q4Model.draft_head): MTP drafts only
            # Default on macOS: top:65536 (4-bit codes of the 65 536 most frequent tokens, 71 MB). Apple M5 Max, sampled writing, 8
            # texts x 4 seeds, alternated, same tokens: 93.4 -> 98.6 tokens/s (the whole vocabulary in 4 bits: +3.2 %; 32 768 tokens:
            # +4.4 %; 131 072: as 65 536). FORMIC_Q4_DRAFT_HEAD=off: the drafts read the exact lm_head, as on other systems.
            self.draft_head = ""
            dh = os.environ.get("FORMIC_Q4_DRAFT_HEAD", "top:65536" if sys.platform == "darwin" else "").strip()
            if dh.lower() in ("off", "0", "none", "exact"): dh = ""
            if dh and sys.platform == "darwin" and self.m.mtp_on:
                try: b = self.m.draft_head(dh); self.draft_head = dh; log(f"drafts: their own lm_head {dh} ({b / 1e6:.0f} MB; the verification reads the exact one)")
                except Exception as ex: log(f"draft lm_head not built: {ex}")
        if gpu and self._df_path:
            from . import dflash
            self.drafter = dflash.Drafter.open(self.m, self._df_path); self.depth_default = dflash.BLOCK - 1; self.min_prob_default = dflash.MIN_PROB
            log(f"drafter: {os.path.basename(self._df_path.rstrip('/'))} ({self.drafter.bytes / 1e9:.2f} GB on the card), up to {dflash.BLOCK - 1} drafts per pass")
        self._read_embed(log)
        if ple_warm or (ple_warm is None and self.free_ram() > 2.2 * T.rows_total * T.dim): self.m.ple_warm(True)
        self.S = self.m.new_state(self.ctx); self.fed = []; self.load_s = time.perf_counter() - t0
        if gpu: log(self.read_mode_text())

    def read_mode_text(self):
        """One line on how the prompts are read (the writing is exact in every mode)."""
        r = self.m.read_mode()
        if not r["block"]:
            return "prompt reading: by passes of 8 tokens" + (" (experts are loaded on demand: no reading by blocks)" if r["on_demand"] else " (--read-block 0)")
        if r["tensor_cores"]:
            return (f"prompt reading: by blocks of {r['block']} tokens on the Tensor Cores (fast; very close to the exact reading, "
                    f"not bit-identical; --exact-read reads them with the exact products)")
        if r.get("cublas") and sys.platform == "darwin":
            return (f"prompt reading: by blocks of {r['block']} tokens on the GPU matrix units (Metal; fast; very close to the exact "
                    f"reading, not bit-identical; --exact-read reads them with the exact products)")
        return f"prompt reading: by blocks of {r['block']} tokens, exact"

    # ---- helpers
    def _check_mtp_cache(self, mdir, cache):
        """The cache must have been built for the MTP block of the package (formic.q4.prepare stamps it). A cache without stamp
        (built before the stamp existed) is checked on one matrix, bit for bit, and stamped when it matches."""
        from .prepare import mtp_identity, mtp_stamp, MTP_STAMP
        mid = mtp_identity(mdir); st = mtp_stamp(cache)
        if mid is None or st == mid: return
        msg = (f"the cache {cache} was built for another MTP block than the package's: run `formic prepare --rebuild` "
               f"(only the views of the MTP block are rebuilt, about a minute)")
        if st is not None: raise RuntimeError(msg)
        names = [n for n in self.m.matrix_names() if n.startswith("mtp.")][:3]
        if any(self.m.fv_verify(self.m.matrix_id(n)) != 0 for n in names): raise RuntimeError(msg)
        try: json.dump(dict(id=mid, mtp_dir=os.path.abspath(mdir)), open(os.path.join(cache, MTP_STAMP), "w"))
        except OSError: pass

    def bytes_per_position(self):
        """VRAM of one context position: keys and values of the QSA layers (bf16), index key, group key (one per idx_group
        positions), for each QSA layer and for the MTP block."""
        c = self.m.c; g = self.m.cfg; grp = max(1, int(getattr(g, "idx_group", 4)))
        return (g.n_kv * g.head_dim * 4 + g.idx_hd * 2 + g.idx_hd * 4 / grp) * (sum(1 for x in c["layer_types"] if x == "full_attention") + (1 if self.m.mtp_on else 0))

    def kv_bytes(self):
        return self.bytes_per_position() * self.ctx

    def state_bytes(self):
        """VRAM kept for the small tensors, a decoding state of this context and the buffers (estimate)."""
        # 0.85 GB for the CUDA context, the module, the small tensors and the pass buffers (measured on the RTX 2050 and the
        # RTX 3090), plus the context with an 8 % margin for what grows with it (indexer scores, snapshot): measured on the RTX
        # 3090 with 400 000 positions, 10.4 GB of state + 0.3 GB. A fixed 1.5 GB left nothing for the experts on a 4 GB card.
        return 0.85e9 + 1.08 * self.kv_bytes() + self.side_bytes() + self.block_bytes() + getattr(self, "_df_bytes", 0.0)

    def block_bytes(self):
        """VRAM set aside for the buffers of the prompt-reading blocks: 0.26 GB for the main state (256 rows; measured on the
        RTX 2050), 0.13 GB for the side state (64 rows). Only on cards of 6 GB and more: a 4 GB card places its experts to the
        megabyte and loads some on demand, which turns the block reading off (and a state reads pass by pass when the buffers
        do not fit)."""
        # + 0.65 MB per row above 256 (measured on an RTX 5090: +0.16 GB at 512 rows, +0.50 GB at 1 024)
        # + 0.25 GB with the cuBLAS products (handle and workspace, 160 MB of bf16 weights, the bf16 inputs): without it a 12 GB
        # card gave that room to the experts and read every product with the engine kernels (RTX 3060, 15 Dec.: 0 cuBLAS products)
        try:
            # (the block size: the model's once its kernels exist, else what FORMIC_Q4_READ_BLOCK will make it)
            rm = self.m.read_mode(); card = self.m.gpu_card()
            rb = int(getattr(self, "_rb_plan", None) or rm.get("block") or min(4096, max(256, int(os.environ.get("FORMIC_Q4_READ_BLOCK", "256") or 256))))
            # cuBLAS is decided when the kernels are compiled, after this estimate: what it will be (Tensor Cores, sm_80 and later)
            # (Metal: the same products on the simdgroup matrices of the backend, any Apple GPU)
            blas_on = rm.get("cublas") or ((card[1] >= 80 or sys.platform == "darwin") and os.environ.get("FORMIC_Q4_READ_BLAS", "1") != "0" and os.environ.get("FORMIC_Q4_READ_TC", "1") != "0")
            blas = 0.25e9 + 0.016e6 * max(0, rb - 256) if blas_on else 0.0
            # + the streams of a group read layer by layer (8 192 rows, 32 KB each): on with experts in host memory, so on the
            # cards under 20 GB (the tiers are not known yet when the plan asks)
            lay_rows = rm.get("layers", 0) or (8192 if (self._gpu_total() < 20e9 and os.environ.get("FORMIC_Q4_READ_LAYERS", "-1") != "0") else 0)
            lay = lay_rows * (self.m.c["hc_count"] * self.m.c["hidden"] * 4 + 600)
            # the stage buffers (rows of FORMIC_Q4_READ_SUB, 256 with cuBLAS, else 64): about 0.6 MB per row; 0.28 GB above holds 64
            sub = int(os.environ.get("FORMIC_Q4_READ_SUB", "256" if blas_on else "64"))
            lay += 0.6e6 * max(0, min(sub, rb) - 64)
            if getattr(self, "_no_blocks", False) or os.environ.get("FORMIC_Q4_READ_BLOCK", "").strip() == "0":   # prompts read pass by pass: no block buffers
                return (0.15e9 * self.side_n if self.side_ctx else 0.0) if self.gpu else 0.0
            if sys.platform == "darwin" and self.gpu and self._gpu_total() < 64e9:
                # a Mac under 64 GB, where the budget is tight: what the first block actually allocates (Apple M5 Max simulating 16 and 24 GB
                # Macs, blocks of 256 rows: +1.37 GB without the matrix products of the reading, +2.40 GB with them -- the estimate below
                # said 0.92 and the GPU share was overrun by 1 GB at the first prompt)
                return 1.40e9 + 0.65e6 * max(0, rb - 256) + (1.05e9 if blas_on else 0.0) + (0.15e9 * self.side_n if self.side_ctx else 0.0)
            return (0.28e9 + 0.65e6 * max(0, rb - 256) + blas + lay + (0.15e9 * self.side_n if self.side_ctx else 0.0)) if (self.gpu and self._gpu_total() >= 6e9) else 0.0
        except Exception: return 0.0

    def _gpu_total(self):
        """memory of the device: that of the smaller Mac simulated by --vram-gb (macOS), else the device's"""
        return getattr(self, "_vram_sim", 0.0) or self.m.gpu_card()[2]

    def _gpu_free(self):
        """free memory of the device; with --vram-gb on macOS, what is left of the simulated memory once this engine's allocations are made"""
        sim = getattr(self, "_vram_sim", 0.0)
        if not sim: return self.m.gpu_info()["free"]
        _, _, tot, free = self.m.gpu_card(); return max(0.0, sim - (tot - free))

    def _fit_positions(self, vram_gb=0.0, x4=False):
        """(context, side context) of ctx "fit": what is left of the VRAM once every expert is there in its smallest direct
        format (x4: in F1X4), the other matrices, the fixed buffers; 2 % kept as a margin, rounded down to 1 024 positions."""
        sizes, other = self.m.expert_bytes(); free = (vram_gb * 1e9 if vram_gb > 0 else self.m.gpu_info()["free"]) if not getattr(self, "_vram_sim", 0.0) else self._gpu_free()
        ex = float(np.where(sizes[:, :, 2] > 0, sizes[:, :, 2], sizes[:, :, 0]).sum()) if (sizes.shape[2] > 2 and not x4) else float(sizes[:, :, 0].sum())
        side_on = self.side_auto or self.side_ctx > 0
        pos = int(0.98 * (free - other - ex - 0.85e9 - (0.25e9 * self.side_n if side_on else 0.0)) / (1.08 * self.bytes_per_position()))
        self.fit_all = pos >= 8192                                # False: the card cannot hold every expert, whatever the context
        if pos < 8192: return 4096, (0 if self.side_auto else self.side_ctx)
        side = (min(32768, pos // (4 + self.side_n)) if pos >= 24576 else 0) if self.side_auto else self.side_ctx
        return max(4096, min(self.max_positions, ((pos - side * self.side_n) // 1024) * 1024)), side

    def _host_limit(self, plan, vram_gb=0.0):
        """Bytes of host memory the driver can page-lock, measured on Windows when experts will be kept there (about 2 s); None
        elsewhere, and when every expert fits on the card. FORMIC_Q4_HOST_LIMIT_GB gives it (0: not measured)."""
        env = os.environ.get("FORMIC_Q4_HOST_LIMIT_GB", "").strip()
        if env: return float(env) * 1e9 or None
        if sys.platform != "win32" or plan not in ("auto", "cached"): return None
        try:
            sizes, other = self.m.expert_bytes()
            if sizes.shape[2] < 3: return None
            left = (vram_gb * 1e9 if vram_gb > 0 else self.m.gpu_info()["free"]) - self.state_bytes() - other
            if left >= float(sizes[:, :, 0].sum()) + pl.FX_MARGIN: return None
            want = min(float(sizes[:, :, 2].sum()) + pl.HOST_LOCK_KEEP, pl.free_ram() - 4e9)
            return self.m.host_lockable(want) if want > 1e9 else None
        except Exception: return None

    def _more_host(self, place, plan, vram_gb, arr, summary, log, wait=20.0, sleep=time.sleep):
        """Windows: the experts do not all fit in the host memory free at this instant, and the fast reading is lost for the whole life
        of the server. What is free is looked at again while it grows (a program that closes, a server that stops: up to `wait`
        seconds), then the engine leaves less of it free (placement.HOST_KEEP_MIN). Returns the plan to use."""
        free = pl.free_ram(); log(f"host memory: {free / 1e9:.1f} GB free, too little for every expert: looking again"); t = still = 0.0
        while t < wait and still < 5.0:
            sleep(1.0); t += 1.0; pl.release_file_pages(); now = pl.free_ram()
            if now > free + 0.2e9: free = now; still = 0.0
            else: still += 1.0
        self.host_limit = self._host_limit(plan, vram_gb) or self.host_limit
        rank = lambda s: 2 if self._reads_fast(s) else 0 if (s.get("experts") or {}).get(pl.TIERS[3]) else 1      # an expert on demand: the slowest reading
        best = -1
        for keep in (None, pl.HOST_KEEP_MIN):
            self._host_keep = keep
            try: a, s = place()
            except ValueError: continue
            if rank(s) > best: best, arr, summary, kept = rank(s), a, s, keep
            if best == 2: break
        self._host_keep = kept if best >= 0 else None
        log(f"host memory: {free / 1e9:.1f} GB free, up to {self.host_limit / 1e9:.1f} GB page-locked: " + ("every expert has its copy" if self._reads_fast(summary) else
            "still too little for every expert, prompts will be read slowly; close other programs and start again, or use a smaller --ctx"))
        return arr, summary

    @staticmethod
    def _reads_fast(summary):
        """the plan keeps the fast reading of the prompts: no expert loaded on demand, few read over the bus at each use, and an
        expert cache that holds the buffers of the reading"""
        ex = summary.get("experts") or {}
        if ex.get(pl.TIERS[3]) or float(summary.get("od_bytes", 0.0)) > 0: return False
        if (summary.get("share_of_uses") or {}).get(pl.TIERS[2], 0.0) > 0.01: return False
        return not ex.get(pl.TIERS[5]) or int(summary.get("xc_slots", 0)) >= pl.XC_READ_MIN

    def _largest_ctx(self, place):
        """The largest context (a multiple of 4 096, below self.ctx) whose plan keeps the fast reading; 0 when none does."""
        asked = self.ctx; lo, hi = 0, (asked - 1) // 4096
        def ok(k):
            self.ctx = 4096 * k
            try: return self._reads_fast(place()[1])
            except ValueError: return False
        try:
            while lo < hi:
                k = (lo + hi + 1) // 2
                if ok(k): lo = k
                else: hi = k - 1
            return 4096 * lo
        finally: self.ctx = asked

    def side_bytes(self):
        """VRAM set aside for the side states (their context, their recurrent states and pass buffers)."""
        return (1.08 * self.bytes_per_position() * self.side_ctx + 0.25e9) * self.side_n if self.side_ctx else 0.0

    @staticmethod
    def free_ram(): return pl.free_ram()

    def auto_tune(self, quick=True, log=print, force=False):
        """Tune this machine now if it has no profile (formic.q4.tune): the switches found stay applied to this engine and the
        profile is written for the next loads. Returns the profile (the existing one when there is one and not force)."""
        from . import tune as tn
        if not self.gpu or (self.profile and not force): return self.profile
        d0 = (self.depth_default, self.min_prob_default)
        try:
            self.profile = tn.tune(self, quick=quick, log=log); self.depth_default = int(self.profile.get("depth", 1)); self.min_prob_default = float(self.profile.get("min_prob", 0.0))
        except Exception as ex:                                   # a tuning that fails never prevents the engine from running: back to the defaults
            log(f"automatic tuning interrupted ({type(ex).__name__}: {ex}): default settings")
            for k in tn.SWITCH_ORDER: self.m.gpu_option(k, None)
            self.m.gpu_option(tn.COMPILED[0], None, compile=True); self.profile = None; self.depth_default, self.min_prob_default = d0
        self.reset()
        return self.profile

    def reset(self):
        self.S.reset(); self.fed = []

    def prompt(self, messages, tools=None, **kw):
        """messages (text, images, documents) -> formic.q4.multimodal.Prompt"""
        if self.mm is not None and self.mm.has_media(messages):
            return self.mm.render(messages, tools, **kw)
        from .multimodal import Prompt, expand_documents
        msgs, _ = expand_documents(messages)
        ids = self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, **kw)
        return Prompt(ids, list(ids))

    def generate_prompt(self, prompt, **kw):
        """generate() for a Prompt: the state restarts when the prompt has images (their features are armed for it)"""
        if not prompt.multimodal:
            return self.generate(prompt.ids, **kw)
        self.reset(); self.mm.arm(self.S, prompt, 0)
        out, st = self.generate(prompt.ids, _armed=True, **kw)
        self.fed = []                                             # a multimodal prompt is not reused by the next call (keys differ from ids)
        st["images"] = len(prompt.images); st["visual_tokens"] = sum(im["n"] for im in prompt.images); st["vision_s"] = round(self.mm.vision_s, 2)
        return out, st

    # ---- generation
    def generate(self, ids, max_new=256, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, depth=None, min_prob=None, stop=None, on_token=None, reuse=True, _armed=False):
        """Continue the token ids. temperature <= 0: greedy. depth: MTP drafts per pass (0 = no speculation; needs the MTP
        block); min_prob: chain the drafts only while their joint probability stays above. The state is kept: a call whose
        ids start with everything fed so far only feeds the rest (conversation turns). Returns (new ids, stats)."""
        ids = [int(x) for x in ids]; stop = self.tok.stop_ids if stop is None else stop
        if depth is None and min_prob is None: min_prob = self.min_prob_default
        depth = self.depth_default if depth is None else depth            # None: the depth of the machine profile (1 without profile)
        min_prob = 0.0 if min_prob is None else min_prob
        if not _armed and not (reuse and self.fed and len(ids) > len(self.fed) and ids[:len(self.fed)] == self.fed): self.reset()
        new_in = ids[len(self.fed):]; reused = len(self.fed)
        if len(ids) + 2 > self.ctx: raise ValueError(f"prompt of {len(ids)} tokens for a context of {self.ctx}")
        self.m.set_spec(min_prob=min_prob)
        out, st, fed = run_generation(self.m, self.S, new_in, max_new, temperature, top_p, top_k, min_p, seed, depth, stop, on_token, draft_min_prob=min_prob, drafter=self.drafter, context=ids)
        self.fed = ids + fed; st.update(prompt_tokens=len(ids), prefix_reused=reused)
        return out, st

    def close(self):
        self.m.close()
