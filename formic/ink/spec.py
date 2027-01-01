"""Exact speculative decoding for the Inkling engine (Formic V1.5): n-gram drafts from the context, verification passes on
the GPU graph (fm_ink_verify / fm_ink_spec_commit), adaptive draft length.

Exactness (docs/CRITERES_INKLING.md, addendum C):
* the logits of row i of a verification pass are bit-identical to token-by-token decoding (same kernels, same orders);
* greedy: a draft is accepted when it equals the argmax of its row -> the output is the greedy output, token for token;
* sampled ("draw then compare"): the drafts are deterministic, so row i is sampled exactly as the non-speculative loop
  would (same candidates, same rng call) and the draft is accepted when the drawn token equals it. At equal seed the
  output is the non-speculative output token for token; the acceptance probability of a draft d is p(d) (the optimum for a
  deterministic proposal).
The verification pass also counts the expert selections of rejected drafts (statistics only, fm_ink_expert_counts).
"""
import os, time
import numpy as np


class NgramDrafter:
    """Prompt-lookup drafts: the longest suffix (at least min_n tokens, counted up to max_n) of the context that occurred before; the
    drafts are the tokens that followed its most recent occurrence. One table: 3 tokens -> their last position, chained to the
    earlier ones, so that a step costs the same whatever the length of the context. Kept from one turn to the next: only the
    new part of the context is indexed."""
    CHAIN = 24                                       # earlier occurrences looked at
    PRIOR = {3: 0.35, 4: 0.45, 5: 0.5, 6: 0.55, 7: 0.6, 8: 0.75, 16: 0.88, 32: 0.95}      # acceptance expected before any measurement

    def __init__(self, max_n=32, min_n=3):
        self.max_n, self.min_n = int(max_n), max(3, int(min_n)); self.reset()

    def reset(self):
        self.last = {}; self.prev = []; self.toks = []; self.src = None

    def _extend(self, new):
        t = self.toks; last = self.last; prev = self.prev; a = len(t); t.extend(new)
        for e in range(a, len(t)):                   # prev[e] = the earlier end position of the same 3 tokens
            if e < 2:
                prev.append(-1); continue
            k = (t[e - 2], t[e - 1], t[e]); prev.append(last.get(k, -1)); last[k] = e

    def propose(self, context, k):
        """context: every token so far (prompt + generated). Returns (drafts, n of the matched suffix)."""
        n = len(self.toks)
        if context is not self.src or len(context) < n:       # another turn: keep what agrees with it
            if len(context) < n or context[:n] != self.toks: self.reset(); n = 0
            self.src = context
        if len(context) > n: self._extend(context[n:])
        t = self.toks; L = len(t)
        if k <= 0 or L < self.min_n + 1: return [], 0
        e = self.prev[L - 1]; be, bn, c = -1, 0, 0
        while e >= 0 and c < self.CHAIN:
            m = 3
            while m < self.max_n and e - m >= 0 and t[e - m] == t[L - 1 - m]: m += 1
            if m > bn: be, bn = e, m
            if m >= self.max_n: break
            e = self.prev[e]; c += 1
        if bn >= 8: bn = 8 if bn < 16 else 16 if bn < 32 else 32      # classes of the policy: a long match is nearly always a copy
        return (t[be + 1:be + 1 + k], bn) if bn >= self.min_n else ([], 0)


class SpecPolicy:
    """Draft length B maximising E(B) / c(B+1), E(B) = 1 + a + ... + a^B (a = per-draft acceptance, estimated online per
    match length), c(T) = cost of a T-token verification pass relative to a one-token step (measured online; prior from
    FORMIC_INK_SPEC_COST="c1,c2,...,c16" or 1 + 0.5 (T - 1), measured on an RTX 3060: 1.48 for T = 2, 2.6 for T = 4)."""

    def __init__(self, max_draft=8, prior_a=0.6, decay=0.98):
        self.max_draft = int(max_draft)
        env = os.environ.get("FORMIC_INK_SPEC_COST")
        prior = [float(x) for x in env.split(",")] if env else [1.0 + 0.5 * (T - 1) for T in range(1, 17)]
        self.prior = (prior + [prior[-1]] * 16)[:16]
        self.t = {}                                  # T -> [ewma seconds, samples]
        self.acc = {}                                # match n -> [accepted, rejected] (decayed)
        self.prior_a, self.decay = prior_a, decay; self.prior_n = {}
        self.idle = 0
        # drafters with a cost of their own (DSpark: a model pass per window): its time relative to a one-token step,
        # measured online (prior FORMIC_INK_SPEC_DRAFT_COST, default 0.15 = a projection for the RTX 3090)
        self.td = None; self.prior_d = float(os.environ.get("FORMIC_INK_SPEC_DRAFT_COST", "0.15")); self.charge_draft = False

    def cost(self, T):
        if 1 in self.t and T in self.t and self.t[1][1] >= 3 and self.t[T][1] >= 2:
            return self.t[T][0] / self.t[1][0]
        return self.prior[T - 1] / self.prior[0]

    def a(self, n):
        ac, rj = self.acc.get(n, (0.0, 0.0))
        return (ac + 4 * self.prior_n.get(n, self.prior_a)) / (ac + rj + 4)

    def dcost(self):
        if not self.charge_draft:
            return 0.0
        if self.td is not None and 1 in self.t and self.t[1][1] >= 3:
            return self.td[0] / self.t[1][0]
        return self.prior_d

    def best(self, bmax, match_n):
        a = self.a(match_n); best, bb, e = 1.0, 0, 1.0; d = self.dcost()
        for B in range(1, bmax + 1):
            e += a ** B; v = e / (self.cost(B + 1) + d)
            if v > best:
                best, bb = v, B
        return bb

    def worth_drafting(self, match_n, room):
        """For a drafter with a cost of its own: draft only when a window can pay off (plus a probe every 32 steps)."""
        if self.best(min(self.max_draft, room), match_n) > 0:
            return True
        self.idle += 1
        if self.idle >= 32:
            self.idle = 0; return True
        return False

    def observe_draft(self, dt):
        if self.td is None:
            self.td = [dt, 1]
        else:
            self.td[0] = 0.9 * self.td[0] + 0.1 * dt; self.td[1] += 1

    def choose(self, n_drafts, match_n, room):
        bmax = min(n_drafts, self.max_draft, room)
        if bmax <= 0:
            return 0
        bb = self.best(bmax, match_n)
        if bb == 0:
            self.idle += 1
            if self.idle >= 32:                      # keep the estimate alive: an occasional one-draft pass
                self.idle = 0; return 1
        else:
            self.idle = 0
        return bb

    def observe_time(self, T, dt):
        e = self.t.setdefault(T, [dt, 0])
        e[0] = dt if e[1] == 0 else 0.9 * e[0] + 0.1 * dt; e[1] += 1

    def observe(self, match_n, B, accepted):
        ac, rj = self.acc.get(match_n, (0.0, 0.0))
        self.acc[match_n] = (ac * self.decay + accepted, rj * self.decay + (1 if accepted < B else 0))


def generate(m, st, new_ids, context, max_new, temperature, top_p, rng, eos, gpu, stream=None, drafter=None, policy=None, cut=30.0,
             should_stop=None, lp=None, logprobs=None, top_k=0, min_p=0.0, on_prefill=None):
    """Decoding loop shared by the chat and the tests. new_ids: tokens to feed first (prompt part not yet in the state);
    context: every token of the conversation so far including new_ids (for the drafter). drafter None: the plain loop
    (one token per step). should_stop: optional callable checked before each pass (formic.api: stop strings, cancellation);
    the state then holds context + tokens[:-1], as after an end token.
    W2: lp = formic.api.logits.LogitsProcessor of the sequence (its history = context): its tables are armed in the core before
    every pass that outputs sampled rows (row i of a verification pass also counts the drafts before it) and every drawn token is
    pushed into it. logprobs = None or a list that receives, per emitted token, (logprob, top-k list) under softmax(row / T)
    (T = 1 in greedy mode); k = logprobs_k. top_k / min_p: extra truncations of the sampled distribution (0 = off).
    Everything disabled (lp None or inactive, logprobs None, top_k = 0, min_p = 0): the historical loop, unchanged.
    Returns (tokens, stats)."""
    from .cli import sample, sample_candidates
    want_lp = logprobs is not None
    k_lp = getattr(logprobs, "k", 0) if want_lp else 0
    T_lp = temperature if temperature > 0 else 1.0
    lp_on = lp is not None and lp.active()
    full_rows = []                                   # whole rows of the pending draw (top-k logprobs)
    dev = gpu and (temperature > 0 or want_lp) and os.environ.get("FORMIC_HOST_SAMPLER") != "1"
    if not gpu:
        drafter = None                               # verification passes need the GPU graph
    if drafter is not None and policy is None:
        policy = SpecPolicy()
    if drafter is not None: policy.prior_n = getattr(drafter, "PRIOR", {})

    def armed(rows_extra, fn):
        if not lp_on:
            return fn()
        m.lp_arm(m.vocab, lp.tables(rows_extra))
        try:
            return fn()
        finally:
            m.lp_disarm()

    def step(toks):
        if temperature <= 0 and gpu and not want_lp:
            return ("id", armed([()], lambda: m.forward_greedy(st, toks)))
        if not dev:
            return ("row", armed([()], lambda: m.forward(st, toks)))
        Tq = T_lp if temperature <= 0 else temperature
        if k_lp > 0:                                 # exact top-k logprobs: the whole row too (the draw still uses the candidates)
            (ci, cv, mx, tail), row = armed([()], lambda: m.forward_sample_full(st, toks, Tq, cut))
            full_rows.append(row)
        else:
            ci, cv, mx, tail = armed([()], lambda: m.forward_sample(st, toks, Tq, cut))
        return ("row", cv) if ci is None else ("cand", (ci, cv, mx, tail))

    def draw(r):
        if r[0] == "id":
            x = r[1]
        elif temperature <= 0:                       # greedy from a row / candidates (logprobs requested): numpy argmax
            if r[0] == "row":
                x = int(np.argmax(r[1]))
            else:
                ci, cv = r[1][0], r[1][1]; mv = cv.max(); x = int(ci[cv == mv].min())
        elif r[0] == "row":
            x = sample(r[1], temperature, top_p, top_k=top_k, rng=rng, min_p=min_p)
        else:
            x = sample_candidates(*r[1], temperature, top_p, top_k=top_k, rng=rng, min_p=min_p)
        if want_lp:
            from ..api.logits import logprobs_from_row, logprobs_from_candidates
            if full_rows:                                # top-k requested: from the whole processed row of this draw
                logprobs.append(logprobs_from_row(full_rows.pop(0), x, k_lp, T_lp))
            else:
                logprobs.append(logprobs_from_row(r[1], x, k_lp, T_lp) if r[0] == "row" else
                                logprobs_from_candidates(*r[1], x, k_lp, T_lp) if r[0] == "cand" else (None, []))
        if lp_on:
            lp.push(x)
        return x

    def vrow(x):                                     # one row of a verification pass, as step() would return it
        if temperature <= 0 and not want_lp:
            return ("id", x)
        return ("row", x[1]) if x[0] is None else ("cand", x)

    stats = dict(passes=0, verify_passes=0, drafted=0, accepted=0, tokens=0, from_drafts=0, prefill_s=0.0, decode_s=0.0)
    ctx = list(context)
    t0 = time.time(); r = step(new_ids); t1 = time.time(); stats["prefill_s"] = t1 - t0
    if on_prefill is not None:                       # W3: the state holds exactly the context (prefix-cache snapshot)
        on_prefill()
    out = []
    nx = draw(r); out.append(nx); ctx.append(nx)
    if stream: stream(nx)
    while len(out) < max_new and nx not in eos and not (should_stop is not None and should_stop()):
        B, mn, drafts = 0, 0, []
        if drafter is not None:
            room = min(15, st.max_ctx - st.pos - 1)
            if getattr(drafter, "fixed_cost", False):        # DSpark: the drafter costs a model pass, count it and skip it
                policy.charge_draft = True                   # when no window can pay off
                if policy.worth_drafting(drafter.match_n, room):
                    tp = time.perf_counter(); drafts, mn = drafter.propose(ctx, policy.max_draft); policy.observe_draft(time.perf_counter() - tp)
                    B = policy.choose(len(drafts), mn, room)
            else:
                drafts, mn = drafter.propose(ctx, policy.max_draft)
                B = policy.choose(len(drafts), mn, room)
        if B == 0:
            ts = time.perf_counter(); r = step([nx]); dt = time.perf_counter() - ts
            if policy is not None: policy.observe_time(1, dt)
            stats["passes"] += 1
            nx = draw(r); out.append(nx); ctx.append(nx)
            if stream: stream(nx)
            continue
        inp = [nx] + drafts[:B]
        vT = temperature if (temperature > 0 or not want_lp) else T_lp
        ts = time.perf_counter()
        if k_lp > 0:                                 # exact top-k logprobs: the processed rows of the pass too
            rows, vlg = armed([drafts[:q] for q in range(B + 1)], lambda: m.verify(st, inp, vT, cut, want_logits=True))
        else:
            rows = armed([drafts[:q] for q in range(B + 1)], lambda: m.verify(st, inp, vT, cut))
        stats["passes"] += 1; stats["verify_passes"] += 1; stats["drafted"] += B
        acc, stop = 0, False
        for i in range(B + 1):
            if k_lp > 0:
                full_rows[:] = [vlg[i]]
            x = draw(vrow(rows[i])); out.append(x); ctx.append(x)
            if stream: stream(x)
            if x in eos or len(out) >= max_new:
                stop = True
            if i < B and x == drafts[i]:
                acc += 1
                if stop: break
                continue
            break
        m.spec_commit(st, i + 1); dt = time.perf_counter() - ts
        policy.observe_time(B + 1, dt); policy.observe(mn, B, acc)
        stats["accepted"] += acc; stats["from_drafts"] += acc
        nx = out[-1]
        if stop:
            break
    t2 = time.time()
    stats["tokens"] = len(out); stats["decode_s"] = t2 - t1
    stats["decode_tok_s"] = len(out) / max(t2 - t1, 1e-9)          # same measure as the chat (first token included)
    return out, stats


def simulate_acceptance(tokens, prompt_len, max_draft=8, max_n=6, min_n=2):
    """Acceptance of the n-gram drafts on a recorded generation (greedy, or sampled with the draw-then-compare scheme: the
    speculative output is the recorded one, so the drafts accepted at each step are the drafted tokens that match it).
    Fixed draft length max_draft (no cost model): returns accepted drafts per verification pass and the share of the
    generated tokens that came from accepted drafts, plus a histogram of accepted lengths."""
    d = NgramDrafter(max_n, min_n)
    pos = prompt_len                                  # tokens[:pos] are known; tokens[pos] is the next one to emit
    ctx = list(tokens[:prompt_len + 1]); pos = prompt_len + 1
    passes = vpass = drafted = accepted = 0; hist = {}
    while pos < len(tokens):
        drafts, _ = d.propose(ctx, max_draft)
        drafts = drafts[:max_draft]
        k = 0
        while k < len(drafts) and pos + k < len(tokens) and drafts[k] == tokens[pos + k]:
            k += 1
        passes += 1
        if drafts:
            vpass += 1; drafted += len(drafts); accepted += k; hist[k] = hist.get(k, 0) + 1
        n_emit = min(k + 1, len(tokens) - pos)
        ctx.extend(tokens[pos:pos + n_emit]); pos += n_emit
    gen = len(tokens) - prompt_len - 1
    return dict(generated=gen, passes=passes, verify_passes=vpass, drafted=drafted, accepted=accepted,
                accepted_per_verify=accepted / max(vpass, 1), tokens_per_pass=(gen) / max(passes, 1),
                share_from_drafts=accepted / max(gen, 1), accept_hist=dict(sorted(hist.items())))
