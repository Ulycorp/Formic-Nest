"""Writing with drafts for Formic Muse. At each cycle the drafter (or a passage of the context that repeats) proposes up to 15 tokens, one pass of the
model gives the logits of all of them, and the tokens are drawn from the model's logits in order: a draft is kept when it is the token drawn there. The
law of the text is the one of the model alone, whatever the drafts. The draws use the Gumbel-max trick with a noise fixed per position and token, the
same for the drafts and for the model: two close laws then nearly always give the same token."""
import itertools
import time
import numpy as np

_M1, _M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD1B54A32D192ED03)


def gumbel(key, i, ids):
    with np.errstate(over="ignore"):
        x = np.uint64(key) + np.uint64(i) * _M1 + np.asarray(ids, np.uint64) * _M2
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); x ^= x >> np.uint64(31)
    return -np.log(-np.log(((x >> np.uint64(11)).astype(np.float64) + 0.5) / 9007199254740992.0))


class Law:
    """how a token is drawn from the logits of a row, sorted in decreasing order"""
    def __init__(self, temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, key=0):
        self.T, self.top_p, self.top_k, self.min_p, self.key = float(temperature), float(top_p), int(top_k or 0), float(min_p or 0.0), int(key) & (2 ** 64 - 1)

    def full(self): return self.T > 0 and not 0 < self.top_k <= 64          # the 64 best logits are not enough: the whole rows are needed

    def cut(self, ids, lg, total=None):
        """total: sum of exp((l - max) / T) over the whole row, when ids holds only its best tokens and no top_k is asked for"""
        if self.top_k: ids, lg = ids[:self.top_k], lg[:self.top_k]
        z = np.asarray(lg, np.float64) / self.T; p = np.exp(z - z[0]); p /= total or p.sum()
        if self.top_p < 1.0: n = int(np.searchsorted(np.cumsum(p), self.top_p, "left")) + 1; ids, z, p = ids[:n], z[:n], p[:n]
        if self.min_p > 0.0: k = p >= self.min_p * p[0]; ids, z = ids[k], z[k]
        return ids, z

    def draw(self, ids, lg, i, total=None):
        if self.T <= 0: return int(ids[0])
        ids, z = self.cut(ids, lg, total); return int(ids[int(np.argmax(z + gumbel(self.key, i, ids)))])


def generate(m, st, new, context, max_new, law, eos, drafter=None, ngram=None, stream=lambda t: None, should_stop=lambda: False, lp=None, logprobs=None):
    """feeds `new` (the end of `context` that the state has not read), then writes. Returns the tokens and the counts."""
    block = m.T8; out = []; ctx = list(context); t0 = time.time(); x = dict(passes=0, drafted=0, accepted=0, ngram_passes=0, draft_s=0.0, pass_s=0.0, draw_s=0.0)
    new = list(new)
    while len(new) > 1:
        n = min(m.T8, len(new) - 1); m.step(st, new[:n], head=False); new = new[n:]
        if drafter is not None and st.pos - st.draft.done > 256: drafter.context(st)
    last = new[0]; tf = None; done = False; full = law.full() or lp is not None or logprobs is not None
    while not done:
        room = min(block - 1, max_new - len(out) - 1, st.ctx - st.pos - 1); d = []; par = None; n0 = len(out); t1 = time.time()
        if room > 0 and ngram is not None:
            g, n = ngram.propose(ctx, room)
            if n >= 8: d = [int(t) for t in itertools.takewhile(lambda t: t != 200092, g)]; x["ngram_passes"] += 1
        if room > 0 and not d and drafter is not None: d, par = drafter.tree(st, last, min(block - 1, st.ctx - st.pos - 1), law, n0)
        t2 = time.time(); p0 = st.pos; m.step(st, [last] + d, tree=[0] + par if par else None); rows = m.rows(len(d) + 1) if full else m.best(len(d) + 1); t3 = time.time(); x["passes"] += 1; x["drafted"] += len(d)
        kids = {(p, t): j + 1 for j, (p, t) in enumerate(zip(par, d))} if par else {(j, t): j + 1 for j, t in enumerate(d)}; i = 0; path = []
        while True:
            r = rows[i]
            if full:
                lg = r.copy()
                if lp is not None: lg = lp.apply_np(lg)
                if logprobs is not None: logprobs(lg)
                r = _law_rows(lg, law)
            t = law.draw(*r[:2], len(out), r[2] if len(r) > 2 else None); out.append(t); ctx.append(t)
            if lp is not None: lp.push(t)
            if tf is None: tf = time.time() - t0
            stream(t); done = t in eos or len(out) >= max_new or should_stop() or p0 + len(path) + 1 >= st.ctx; i = kids.get((i, t))
            if done or i is None: break
            path.append(i)
        if par: m.keep(st, path)
        else: st.pos = p0 + len(path) + 1
        x["accepted"] += len(path); last = out[-1]; t4 = time.time(); x["draft_s"] += t2 - t1; x["pass_s"] += t3 - t2; x["draw_s"] += t4 - t3
    dt = time.time() - t0; return out, dict(x, first_s=tf, gen_s=dt, tok_s=(len(out) - 1) / max(1e-9, dt - tf) if len(out) > 1 else 0.0)


def _sorted(ids, lg): o = np.argsort(-lg, kind="stable"); return ids[o], lg[o]
def _best(lg, k):
    o = np.argpartition(-lg, k - 1)[:k] if k < len(lg) else np.arange(len(lg)); o = o[np.lexsort((o, -lg[o]))]; return o, lg[o]
def _law_rows(lg, law):
    """the best tokens of a row that the law can draw, sorted; with the whole mass of the row when there is no top_k"""
    if law.T <= 0: return _best(lg, 1)
    if law.top_k: return _best(lg, min(law.top_k, len(lg)))
    e = np.exp((lg.astype(np.float64) - lg.max()) / law.T); tot = float(e.sum()); r = _best(lg, 4096 if law.top_p < 1 else len(lg))
    if len(r[0]) < len(lg) and e[r[0]].sum() < law.top_p * tot: r = _best(lg, len(lg))
    return r[0], r[1], tot
