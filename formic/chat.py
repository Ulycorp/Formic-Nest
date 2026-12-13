"""Tokenizer, chat template and sampler for the F1 package (files copied verbatim from the checkpoint: aux.*).

* Tokenizer: aux.tokenizer.json with the HF `tokenizers` library (the reference implementation of that file).
* Template: aux.chat_template.jinja rendered like transformers.apply_chat_template (sandboxed Jinja2, trim_blocks,
  lstrip_blocks, loopcontrols, `tojson` with ensure_ascii=False, `raise_exception`, the `{% generation %}` tag as a
  pass-through). The template is not modified; its defaults (thinking on, reasoning effort xhigh) are kept unless the
  caller passes `enable_thinking` / `reasoning_effort`.
* Sampler: temperature -> top-k -> top-p (transformers order), greedy = argmax (ties -> lowest id, deterministic).
"""
import json, os
import numpy as np


class _GenerationTag:
    pass


def _make_env():
    import jinja2
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class AssistantTracker(Extension):          # same tag set as transformers' AssistantTracker; no masks collected
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

        def _render(self, caller):
            return caller()

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[AssistantTracker, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


class ChatFormat:
    def __init__(self, pkg_dir):
        from tokenizers import Tokenizer
        self.pkg = pkg_dir
        self.tok = Tokenizer.from_file(os.path.join(pkg_dir, "aux.tokenizer.json"))
        self.tok_cfg = json.load(open(os.path.join(pkg_dir, "aux.tokenizer_config.json"), encoding="utf-8"))
        self.gen_cfg = json.load(open(os.path.join(pkg_dir, "aux.generation_config.json"), encoding="utf-8"))
        src = open(os.path.join(pkg_dir, "aux.chat_template.jinja"), encoding="utf-8").read()
        self.template = _make_env().from_string(src)
        eos = self.gen_cfg.get("eos_token_id", [])
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        im_end = self.tok.token_to_id("<|im_end|>")
        if im_end is not None:
            self.eos_ids.add(im_end)

    # -- text <-> ids
    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special=False):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special)

    def render(self, messages, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None, tools=None):
        kw = dict(messages=messages, add_generation_prompt=add_generation_prompt, bos_token="", eos_token=self.tok_cfg.get("eos_token", ""))
        if enable_thinking is not None:
            kw["enable_thinking"] = bool(enable_thinking)
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        if tools:
            kw["tools"] = tools
        return self.template.render(**kw)

    def prompt_ids(self, messages, **kw):
        return self.encode(self.render(messages, **kw))


class StreamDecoder:
    """Incremental detokenizer: emits only complete text (never a dangling partial UTF-8 sequence)."""

    def __init__(self, fmt, skip_special=False):
        self.fmt = fmt; self.ids = []; self.emitted = ""; self.skip = skip_special

    def push(self, tid):
        self.ids.append(int(tid))
        text = self.fmt.decode(self.ids, self.skip)
        if text.endswith("�"):
            return ""
        new = text[len(self.emitted):] if text.startswith(self.emitted) else ""
        self.emitted = text
        return new


def _pw_sparse(pos, vals, lo, n, i0, i1):
    """numpy's pairwise_sum (loops_utils.h: n < 8 sequential; n <= 128 eight accumulators r[i % 8], then
    ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), remainder sequential; else split at n2 = n / 2 rounded down to a
    multiple of 8) of a float64 array that is ZERO except vals[i0:i1] at the sorted positions pos[i0:i1], all inside
    [lo, lo + n). Adding an exact zero never changes a sum of non-negative values, so only the blocks holding values are
    visited: same additions, same order, same bits as the dense sum (tests/test_select_rows.py checks it)."""
    if i0 == i1:
        return 0.0
    if n < 8:
        res = 0.0
        for k in range(i0, i1):
            res += vals[k]
        return res
    if n <= 128:
        full = n - n % 8
        r = [0.0] * 8; res_tail = []
        for k in range(i0, i1):
            o = int(pos[k]) - lo
            if o < full:
                r[o % 8] += vals[k]
            else:
                res_tail.append(vals[k])
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for v in res_tail:
            res += v
        return res
    n2 = n // 2; n2 -= n2 % 8
    mid = i0
    while mid < i1 and pos[mid] < lo + n2:
        mid += 1
    return _pw_sparse(pos, vals, lo, n2, i0, mid) + _pw_sparse(pos, vals, lo + n2, n - n2, mid, i1)


def sparse_sum(n, pos, vals):
    """== np.zeros(n, float64) with vals (>= 0) at the sorted positions pos, then .sum() (numpy 2.3 add.reduce of a
    contiguous float64 array = pairwise_sum over the whole array, model checked empirically), bit for bit, in
    O(len(pos) log n). tests/test_select_rows.py compares it with the dense sum on 3000 random cases."""
    pos = np.asarray(pos); vals = [float(v) for v in np.asarray(vals, np.float64)]
    if len(vals) == 0:
        return 0.0
    return _pw_sparse(pos, vals, 0, n, 0, len(vals))


_SPARSE_SUM_OK = None


def sparse_sum_ok():
    """once per process: sparse_sum reproduces this numpy's dense sums (else the sampler keeps the dense sums)"""
    global _SPARSE_SUM_OK
    if _SPARSE_SUM_OK is None:
        rng = np.random.default_rng(12345); ok = True
        for n in (248320, 151936, 4097, 129, 128, 9, 7):
            for _ in range(6):
                pos = np.unique(np.sort(rng.choice(n, int(rng.integers(1, min(n, 48) + 1)), replace=False)))
                vals = np.exp(rng.standard_normal(pos.size) * 4)
                d = np.zeros(n, np.float64); d[pos] = vals
                ok &= sparse_sum(n, pos, vals) == d.sum()
        _SPARSE_SUM_OK = bool(ok)
    return _SPARSE_SUM_OK


class Sampler:
    def __init__(self, temperature=1.0, top_k=20, top_p=0.95, seed=None, greedy=False, min_p=0.0):
        self.temperature = float(temperature); self.top_k = int(top_k or 0); self.top_p = float(top_p if top_p is not None else 1.0)
        self.min_p = float(min_p or 0.0)          # W2: after top-k / top-p, drop tokens below min_p x the most probable (0 = off)
        self.greedy = greedy or self.temperature <= 0.0
        self.rng = np.random.default_rng(seed)
        self.fast = True             # False: reference path over the whole vocabulary (probs + Generator.choice)

    @classmethod
    def from_generation_config(cls, gen_cfg, **over):
        kw = dict(temperature=gen_cfg.get("temperature", 1.0), top_k=gen_cfg.get("top_k", 0), top_p=gen_cfg.get("top_p", 1.0),
                  greedy=not gen_cfg.get("do_sample", False))
        kw.update({k: v for k, v in over.items() if v is not None})
        return cls(**kw)

    def describe(self):
        return "greedy" if self.greedy else f"sampling T={self.temperature} top_k={self.top_k} top_p={self.top_p}"

    # R0 v3 / 3090 (A1, A3): `logits` may also be a formic.native.TopRow (row selected on the device: every logit >= the
    # K-th largest, argmax, max). Every method gives the same result as with the full row: greedy reads the argmax (lowest
    # id among the maxima, as np.argmax); the top-k path reads exactly the ids / values it would extract from the full row
    # when K == top_k and nothing overflowed; anything else downloads the full row (TopRow.full()).
    @staticmethod
    def _full(logits):
        return logits.full() if hasattr(logits, "kth") else logits

    @staticmethod
    def _argmax(logits):
        if hasattr(logits, "kth"):
            return logits.argmax
        return int(np.argmax(np.asarray(logits).reshape(-1)))

    def probs(self, logits):
        """Final sampling distribution (float64) after temperature -> top-k -> top-p."""
        x = np.asarray(self._full(logits), np.float64).reshape(-1) / self.temperature
        if 0 < self.top_k < x.size:
            kth = np.partition(x, -self.top_k)[-self.top_k]
            x = np.where(x < kth, -np.inf, x)
        if self.top_p < 1.0:
            order = np.argsort(-x, kind="stable")
            p = np.exp(x[order] - x[order[0]]); p /= p.sum()
            # transformers TopP: drop tokens whose cumulative prob (ascending order) <= 1 - top_p; keep at least one
            asc_cum = np.cumsum(p[::-1])[::-1]          # mass of this token and all less probable ones
            keep = asc_cum > (1.0 - self.top_p)
            keep[0] = True
            x[order[~keep]] = -np.inf
        p = np.exp(x - x.max()); p /= p.sum()
        if self.min_p > 0:
            x[p < self.min_p * p.max()] = -np.inf
            p = np.exp(x - x.max()); p /= p.sum()
        return p

    # ---- fast path (top_k active): the same arithmetic as probs() + Generator.choice restricted to the kept tokens.
    # BIT-IDENTICAL draws to the reference path below (tests/test_sampler_fast.py): float32 -> float64 is exact and the
    # division by the temperature is monotonic, so the top-k set can be found on the raw logits; sums that numpy does
    # pairwise over the whole vocabulary are redone over a zero-filled buffer of the same length (same blocks, same bits);
    # cumulative sums are sequential, so zeros do not change them.
    def _fsum(self, n, pos, vals):
        # R0 v3 / 3090: same bits without touching the n - k zeros (sparse_sum, checked against this numpy at first use)
        if sparse_sum_ok():
            if isinstance(pos, slice):
                pos = np.arange(pos.start or 0, pos.stop)
            return sparse_sum(n, pos, vals)
        b = getattr(self, "_zbuf", None)
        if b is None or b.size != n:
            b = self._zbuf = np.zeros(n, np.float64)
        b[pos] = vals; s = b.sum(); b[pos] = 0.0
        return s

    def _sparse(self, logits):
        """(ascending token ids kept, their probabilities, vocabulary size) of the final sampling distribution; None if
        the fast path does not apply (no top-k, or non-finite logits among the kept ones)."""
        if hasattr(logits, "kth") and logits.K == self.top_k and not logits.overflow and 0 < self.top_k < logits.n:
            # device selection: ids ascending = np.flatnonzero(l >= kth) of the full row, values = l[idx] (float32)
            n = logits.n; idx = logits.ids
            x = logits.vals.astype(np.float64) / self.temperature
        else:
            l = np.asarray(self._full(logits)).reshape(-1); n = l.size
            if not (0 < self.top_k < n) or l.dtype != np.float32:
                return None
            kth = np.partition(l, n - self.top_k)[n - self.top_k]
            idx = np.flatnonzero(l >= kth)                  # ascending ids; ties at the k-th value are all kept (as probs())
            x = l[idx].astype(np.float64) / self.temperature
        if idx.size == 0 or not np.all(np.isfinite(x)):
            return None
        if self.top_p < 1.0:
            order = np.argsort(-x, kind="stable")           # ids ascending -> same tie order as the full stable sort
            p = np.exp(x[order] - x[order[0]]); p /= self._fsum(n, slice(0, p.size), p)
            asc_cum = np.cumsum(p[::-1])[::-1]
            keep = asc_cum > (1.0 - self.top_p); keep[0] = True
            sel = np.sort(order[keep]); idx = idx[sel]; x = x[sel]
        p = np.exp(x - x.max()); p /= self._fsum(n, idx, p)
        if self.min_p > 0:
            keep = p >= self.min_p * p.max(); idx = idx[keep]; x = x[keep]
            p = np.exp(x - x.max()); p /= self._fsum(n, idx, p)
        return idx, p, n

    def _choice(self, idx, p):
        """Generator.choice(n, p=full p) on the kept tokens: sequential cdf, one uniform draw, searchsorted right"""
        cdf = np.cumsum(p); cdf /= cdf[-1]
        return int(idx[min(int(np.searchsorted(cdf, self.rng.random(), side="right")), idx.size - 1)])

    # ---- R0 v3: draft distributions and exact multi-candidate verification (random drafts, draft trees)
    def dist(self, logits, ids=None):
        """final sampling distribution of logits as (ascending token ids, float64 probabilities), support only.
        ids: token id of each logit row (draft lm_head over a subset), None = identity."""
        sp = self._sparse(logits) if self.fast else None
        if sp is not None:
            idx, p = sp[0], sp[1]
        else:
            full = self.probs(logits); idx = np.flatnonzero(full > 0); p = full[idx]
        if ids is not None:
            tok = np.asarray(ids)[idx]; o = np.argsort(tok, kind="stable"); idx, p = tok[o], p[o]
        return idx.astype(np.int64), p

    def draw(self, idx, p):
        """one token from a (sorted ids, probabilities) distribution (sequential cdf, one uniform draw)"""
        return self._choice(idx, p)

    def verify_children(self, logits, children):
        """Exact sequential verification of the draft children of one node. children: [(token, q)] in order, q = None for
        a deterministic draft (point mass) or (ids, probs) for a draft drawn from q. Candidate x is accepted with
        probability min(1, r(x) / q(x)) where r is the current residual target distribution (initially p); on rejection
        r <- normalise(max(r - q, 0)). If every candidate is rejected, the token is drawn from r. The emitted token is
        distributed exactly as p (SpecInfer-style recursive rejection). Greedy: the child equal to argmax, if any.
        -> (index of the accepted child or -1, token)"""
        if self.greedy:
            t = self._argmax(logits)
            for k, (x, _) in enumerate(children):
                if x == t:
                    return k, t
            return -1, t
        idx, r = self.dist(logits)
        r = r.copy()
        for k, (x, q) in enumerate(children):
            j = int(np.searchsorted(idx, x)); rx = r[j] if j < idx.size and idx[j] == x else 0.0
            if q is None:
                qx = 1.0; qon = np.zeros_like(r)
                if rx > 0.0:
                    qon[j] = 1.0
            else:
                qi, qp = q; jj = int(np.searchsorted(qi, x)); qx = qp[jj] if jj < qi.size and qi[jj] == x else 0.0
                pos = np.searchsorted(qi, idx); pos = np.minimum(pos, qi.size - 1)
                qon = np.where(qi[pos] == idx, qp[pos], 0.0)
            if qx > 0.0 and self.rng.random() < min(1.0, rx / qx):
                return k, int(x)
            nr = np.maximum(r - qon, 0.0); s = float(nr.sum())
            if s <= 0.0:                     # r <= q everywhere (r == q): unreachable for an exact q; keep r
                continue
            r = nr / s
        return -1, self._choice(idx, r / r.sum())

    def __call__(self, logits):
        if self.greedy:
            return self._argmax(logits)
        sp = self._sparse(logits) if self.fast else None
        if sp is not None:
            return self._choice(sp[0], sp[1])
        p = self.probs(logits)
        return int(self.rng.choice(p.size, p=p))

    def accept_point(self, logits, d):
        """Exact speculative acceptance of a deterministic draft token d (draft distribution = point mass at d).
        Greedy: accept iff d == argmax. Sampling: accept with probability p(d); otherwise sample from p restricted to
        tokens != d (= normalised max(p - q, 0)). The emitted token is distributed exactly as p. -> (accepted, token)"""
        if self.greedy:
            t = self._argmax(logits)
            return t == d, t
        sp = self._sparse(logits) if self.fast else None
        if sp is not None:
            idx, p, n = sp
            j = int(np.searchsorted(idx, d)); has = j < idx.size and idx[j] == d
            if self.rng.random() < (p[j] if has else 0.0):
                return True, int(d)
            q = p.copy()
            if has:
                q[j] = 0.0
            s = self._fsum(n, idx, q)
            if s <= 0:
                return True, int(d)
            return False, self._choice(idx, q / s)
        p = self.probs(logits)
        if self.rng.random() < p[d]:
            return True, int(d)
        q = p.copy(); q[d] = 0.0; s = q.sum()
        if s <= 0:
            return True, int(d)
        return False, int(self.rng.choice(q.size, p=q / s))


def lookup_draft(history, k=4, ngram_max=4, ngram_min=2, window=4096, with_n=False):
    """Prompt-lookup drafting: find the most recent earlier occurrence of the last n tokens (n = ngram_max..ngram_min)
    in the context and propose the k tokens that followed it. No weights, no model. Returns [] if nothing matches.
    with_n: returns (tokens, n) where n is the length of the matched n-gram (0 if none)."""
    h = history[-window:] if len(history) > window else history
    L = len(h)
    for n in range(ngram_max, ngram_min - 1, -1):
        if L <= n:
            continue
        tail = h[-n:]
        for s in range(L - n - 1, -1, -1):
            if h[s:s + n] == tail:
                cont = h[s + n:s + n + k]
                if cont:
                    return (list(cont), n) if with_n else list(cont)
    return ([], 0) if with_n else []
