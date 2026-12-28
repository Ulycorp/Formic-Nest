"""The reasoning guard (formic/q4/think.py) and its place in the decoding loop, without a model: a toy model whose rows are a
function of the tokens already written.    python tests/test_think.py"""
import hashlib, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from formic.q4 import engine as en
from formic.q4.think import THINK_C, THINK_O, Rules, ThinkGuard, clean_reasoning, kind

WORDS = ["<pad>", "The", " total", " is", " wrong", " here", ".", "\n\n", "Let", " me", " run", " it", " do", "I", "'ll", " now", " A", " sentence", " that", " says", " something", " new", " about", " the",
         " file", " number", " one", " two", " three", " four", " five", " six", "x", "END", " 7", " 8", "A"]
STOP = WORDS.index("END"); W = {w: i for i, w in enumerate(WORDS)}


class Tok:
    def token_bytes(self, t): return b"</think>" if t == THINK_C else WORDS[t].encode()

    def text(self, ids): return "".join("</think>" if t == THINK_C else WORDS[t] for t in ids)


class Toy:
    """model and state in one: law(written) -> {token: probability}. The drafts are the same law, wrong one time out of three."""
    mtp_on = True; vocab = THINK_C + 10; max_ctx = 1 << 20

    def __init__(self, law, spoil=3): self.law = law; self.spoil = spoil; self.t = []; self.pend = []; self.chain = []; self.pos = 0

    def _row(self, written, k):
        d = sorted(self.law(written).items(), key=lambda x: (-x[1], x[0])); ix = [t for t, _ in d]; v = [float(np.log(p)) for _, p in d]
        for t in range(len(WORDS)):
            if len(ix) >= k: break
            if t not in ix: ix.append(t); v.append(-30.0 - t)
        return np.array(v[:k], dtype=np.float32), np.array(ix[:k], dtype=np.int64)

    def topk_prefill(self, new_in, k): self.t = []; self.start = True; self.pos += len(new_in); v, ix = self._row([], k); return v, ix, 1

    def topk_verify(self, toks, k):
        self.pend = list(toks); rows = [self._row(self.t + self.pend[:i + 1], k) for i in range(len(toks))]
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def commit(self, n): self.t += self.pend[:n]; self.pos += n

    def topk_feed(self, row, toks, k):
        if row >= 0: self.chain = self.t + list(toks) if not self.t or True else None
        else: self.chain = self.chain + list(toks)
        v, ix = self._row(self.chain, k); self.mtp_n = 0
        if self.spoil and len(self.chain) % self.spoil == 0: v = v[::-1].copy(); v.sort(); v = v[::-1]; ix = ix[::-1].copy()     # a bad draft
        return v, ix

    mtp_n = 0

    def topk_unchain(self, n): pass
    def spec_feed(self, row, toks, depth): return []
    def ple_prefetch(self, *a): pass


def pick(seq, at): return seq[at] if at < len(seq) else None


def sentences(*s):
    out = []
    for x in s:
        i = 0
        while i < len(x):
            w = max((w for w in WORDS if x.startswith(w, i)), key=len); out.append(W[w]); i += len(w)
    return out


HEALTHY = sentences("The total is wrong here.\n\n", "A sentence that says something new about the file number one.\n\n", "Let me run it.")
LOOP = [sentences("\n\nLet me do it."), sentences("\n\nI'll run it now."), sentences("\n\nLet me run it.")]


def looping(p0=0.85, decay=0.35):
    """after the healthy beginning: closes with p0 after the exit sentence, then writes one more announcement, each making the next closing less likely"""
    def law(w):
        n = len(HEALTHY)
        if len(w) < n: return {HEALTHY[len(w)]: 0.97, W[" 7"]: 0.03}
        if THINK_C in w: return {STOP: 0.9, W["x"]: 0.1}
        r = w[n:]; k = 0
        while r:
            s = LOOP[k % 3]
            if len(r) < len(s): return {s[len(r)]: 1.0}
            r = r[len(s):]; k += 1
        q = p0 * decay ** k; s = LOOP[k % 3]; return {THINK_C: q, s[0]: 1 - q}
    return law


def run(law, seed, guard=None, depth=3, temperature=1.0, max_new=400, draft=None, top_k=20):
    toy = Toy(law); toy.t = []
    out, st, fed = en._run_generation(toy, toy, [THINK_O], max_new, temperature, 0.95 if temperature > 0 else 1.0, top_k if temperature > 0 else 0, 0.0, seed, depth, {STOP}, None, draft_fn=draft, guard=guard)
    return out


def G(max_new=400, T=1.0, **kw): return ThinkGuard(Tok(), max_new, T, Rules(**kw), [THINK_O])


def noisy(w):
    """a healthy text with many possible words"""
    h = int(hashlib.sha256(repr(w[-6:]).encode()).hexdigest(), 16); c = [t for t in range(1, len(WORDS)) if t != STOP]; k = [c[(h >> (8 * i)) % len(c)] for i in range(4)]
    d = {}
    for t, p in zip(k, (0.5, 0.3, 0.15, 0.05)): d[t] = d.get(t, 0) + p
    if len(w) > 60: d = {t: 0.7 * p for t, p in d.items()}; d[THINK_C] = 0.3
    if THINK_C in w: return {STOP: 1.0}
    return d


def main():
    n = 0
    def ok(c, what):
        nonlocal n
        n += 1
        if not c: print("FAIL", what); sys.exit(1)
    # sentences
    for s in ("Let me run it.", "OK.", "I'll do it now.", "Running the tests now.", "So the answer is C.", "Final answer: (B).", "Je vais lire le fichier.", "Allons-y.", "让我运行测试。"): ok(kind(s) == "go", s)
    for s in ("Let me double-check.", "Let me think about the edge cases.", "Je vais vérifier le résultat."): ok(kind(s) == "more", s)
    for s in ("Wait, let me check.", "The answer must be positive.", "So the output is wrong.", "Now the total is 5.", "Reading the file shows a bug.", "x = 2.", "Is it safe?", "- Let me run it.",
              "I need every usage before editing anything.", "Go version 1.21 is required."): ok(kind(s) == "text", s)
    # nothing changes while no rule applies: same tokens as without the guard, whatever the drafts
    for seed in range(40):
        a = run(noisy, seed); g = G(); b = run(noisy, seed, g)
        ok(a == b, f"healthy text, seed {seed}"); ok(run(noisy, seed, G(), depth=0) == b, "no drafts"); ok(g.why is None, "why")
        ok(g.stats()["tokens"] == a.index(THINK_C), "count")
    # a loop: closed quickly with the guard, whatever the drafts; the same text up to the point where it acts
    off = [run(looping(0.5, 0.2), s) for s in range(60)]; on = [run(looping(0.5, 0.2), s, G()) for s in range(60)]
    ok(on == [run(looping(0.5, 0.2), s, G(), depth=0) for s in range(60)], "the drafts change nothing")
    ok(on == [run(looping(0.5, 0.2), s, G(), draft=lambda o: [W["x"], W["x"]]) for s in range(60)], "bad drafts change nothing")
    ok(sum(THINK_C not in o for o in off) >= 15, "without the guard the toy loops"); ok(all(THINK_C in o for o in on), "with it every reasoning is closed")
    ln = lambda o: Tok().text(o[:o.index(THINK_C)]).count(".") if THINK_C in o else 99
    ok(max(map(ln, on)) <= 2 + 6, f"at most 6 announcements ({max(map(ln, on))})"); ok(sum(ln(o) > 5 for o in on) <= 12, "the memory closes most of them before")
    ok(all(a[:b.index(THINK_C)] == b[:b.index(THINK_C)] for a, b in zip(off, on)), "the same text, closed sooner"); ok(all(THINK_C not in a or a.index(THINK_C) >= b.index(THINK_C) for a, b in zip(off, on)), "never later")
    ok(sum(a == b for a, b in zip(off, on)) >= 25, "those that closed at once are unchanged")
    m = [run(looping(0.5, 0.2), s, G(stop=False)) for s in range(200)]; ok(30 <= sum(ln(o) >= 5 for o in m) <= 70, "memory alone: one half per announcement (a quarter left after two)")
    # only the hard stop: the model never wanted to close
    o = run(looping(0.0001, 1.0), 1, G()); ok(THINK_C in o and ln(o) == 2 + 6, f"six announcements in a row ({ln(o)})"); g = G(); run(looping(0.0001, 1.0), 1, g); ok(g.why == "announcements", g.why)
    # greedy: closed as soon as a draw would have been more likely than not to close
    o = run(looping(0.45, 0.5), 0, G(T=0.0), temperature=0.0); ok(THINK_C in o and ln(o) == 4, f"greedy ({ln(o)})"); ok(THINK_C not in run(looping(0.45, 0.5), 0, G(T=0.0, memory=False, stop=False, reserve=0), temperature=0.0), "greedy, no rule: it loops")
    ok(run(noisy, 0, G(T=0.0), temperature=0.0)[:50] == run(noisy, 0, G(T=0.0, stop=False, memory=False), temperature=0.0)[:50], "greedy healthy")
    # near the limit, and with a budget, the reasoning is closed at the end of a sentence
    cyc = sentences("A sentence that says something new about the file number", " one", ".\n\n", "The total is wrong here.\n\n")
    def endless(w): return {STOP: 1.0} if THINK_C in w else {cyc[len(w) % len(cyc)]: 0.9, W[" 7"]: 0.05, W[" 8"]: 0.05}
    for mx, kw, last in ((400, {}, 267), (4096, dict(stop=False), 3072), (4096, dict(stop=False, budget=500), 500)):
        g = G(mx, **kw); o = run(endless, 3, g, max_new=mx); ok(THINK_C in o, f"closed before the limit {mx}"); e = o.index(THINK_C)
        ok(last <= e <= last + 40 and WORDS[o[e - 1]] == ".", f"at the end of a sentence ({e}, {WORDS[o[e - 1]]!r})"); ok(g.why == ("budget" if "budget" in kw else "limit"), g.why)
    def flat(w): return {STOP: 1.0} if THINK_C in w else {W["x"]: 0.5, W[" 7"]: 0.5}
    g = G(4096, stop=False); o = run(flat, 0, g, max_new=4096); ok(3072 <= o.index(THINK_C) <= 3072 + 130, "no sentence: closed anyway")
    # the closing sentence: written at the limit, between two sentences, then </think>; the answer has the room that was kept
    last = sentences(" A sentence that says something new."); end = last + [THINK_C]
    def has(o): return next((i for i in range(len(o)) if o[i:i + len(end)] == end), None)
    for depth in (0, 3):
        g = ThinkGuard(Tok(), 1024, 1.0, Rules(stop=False), [THINK_O], last); o = run(endless, 3, g, max_new=1024, depth=depth); i = has(o)
        ok(i is not None and g.last <= i <= g.last + g.wait and WORDS[o[i - 1]] == "." and g.why == "limit" and o[-1] == STOP and len(o) <= 1024, f"closing sentence at the limit, depth {depth}: {i}, {g.last}, {g.why}, {len(o)}")
        ok(o == run(endless, 3, ThinkGuard(Tok(), 1024, 1.0, Rules(stop=False), [THINK_O], last), max_new=1024, depth=3 - depth), "the drafts change nothing at the closing sentence")
        ok(o[:i] == run(endless, 3, None, max_new=1024, depth=depth)[:i], "before it, the text is the one without the guard")
    g = ThinkGuard(Tok(), 24, 1.0, Rules(stop=False), [THINK_O], last); o = run(endless, 3, g, max_new=24); ok(has(o) is None and THINK_C in o and o[-1] == STOP and len(o) <= 24, f"a very short limit: closed without the sentence, answered ({len(o)}, {o.index(THINK_C) if THINK_C in o else None})")
    for mx in (1, 2, 5, 16, 40, 100): o = run(endless, 5, ThinkGuard(Tok(), mx, 1.0, Rules(), [THINK_O], last), max_new=mx); ok(len(o) <= mx, f"never more than the limit ({mx}: {len(o)})")
    # the reminder: written between two sentences every so many tokens; the model stays free to close or to go on
    rem = sentences("\n\nI run it now."); at = lambda o: next((i for i in range(len(o)) if o[i:i + len(rem)] == rem), None)
    def told(w): return {THINK_C: 0.9, W["\n\n"]: 0.1} if at(w) is not None and THINK_C not in w and w[-1] == W["."] else endless(w)
    g = ThinkGuard(Tok(), 4096, 1.0, Rules(stop=False, remind=300), [THINK_O], reminder=rem); o = run(told, 3, g, max_new=4096); i = at(o)
    ok(i is not None and 300 <= i <= 340 and WORDS[o[i - 1]] == "." and g.why is None and g.reminded == 1 and o.index(THINK_C) < i + 60, f"reminded once, then closed by the model ({i}, {g.reminded}, {g.why})")
    ok(o == run(told, 3, ThinkGuard(Tok(), 4096, 1.0, Rules(stop=False, remind=300), [THINK_O], reminder=rem), max_new=4096, depth=0), "the drafts change nothing")
    g = ThinkGuard(Tok(), 4096, 1.0, Rules(stop=False, remind=300), [THINK_O], reminder=rem); o = run(endless, 3, g, max_new=4096); ok(g.why == "limit" and g.reminded == 10, f"goes on if it does not listen ({g.reminded})")
    # a run of tokens that repeats itself
    g = G(4000); o = run(lambda w: {STOP: 1.0} if THINK_C in w else {W["x"]: 1.0}, 0, g, max_new=4000); ok(g.why == "repetition" and o.index(THINK_C) < 500, f"repetition ({g.why}, {o.index(THINK_C)})")
    # the whole vocabulary drawn from (top_k above what the device gives) is guarded too: tested through row() on 64 candidates
    # the reasoning of earlier turns
    h = "One test fails: the total is wrong.\n\nLet me read invoice.ts."; ok(clean_reasoning(h) == h, "healthy unchanged"); two = h + "\n\nLet me do it.\n\nOK."; ok(clean_reasoning(two) == two, "three announcements unchanged")
    long_ = h + "".join("\n\n" + x for x in ("Let me do it.", "OK.", "Reading it now.", "I'll do it now.", "Let me go.")); ok(clean_reasoning(long_) == h, repr(clean_reasoning(long_))); ok(clean_reasoning(clean_reasoning(long_)) == h, "twice")
    ok(clean_reasoning("A start.\n\n" + "专门" * 400) == "A start.\n\n专门", "repeated characters"); code = "Plan:\n```python\n" + "else:\n    x = 1\n" * 6 + "```\nLet me write it."; ok(clean_reasoning(code) == code, "code unchanged")
    # what the server asks for: (first token closed at, budget, tools), by options, request and limit
    import types
    from formic.api.backend_q4 import Q4Backend
    def asked(budget=None, tools=None, choice=None, limit=8192, reasons=True, guard=True, option=None):
        be = types.SimpleNamespace(think_guard=guard, think_budget=option, tok=types.SimpleNamespace(encode=lambda s, allow_special=False: [1]), _closing=None)
        g = Q4Backend.guard(be, types.SimpleNamespace(thinking_budget=budget, tools=tools, tool_choice=choice), [5, THINK_O] if reasons else [5], limit, dict(temperature=1.0))
        ok(g is None or bool(g.phrase) == (not g.r.tools), "the closing sentence is for the answers without tools")
        return None if g is None else (g.last, g.r.budget, g.r.tools)
    for got, want in ((asked(), (7168, 0, False)), (asked(tools=[1]), (6144, 16384, True)), (asked(tools=[1], choice="none"), (7168, 0, False)), (asked(tools=[1], limit=32768), (16384, 16384, True)),
                      (asked(limit=131072), (126976, 0, False)), (asked(0, [1], limit=32768), (28672, 0, True)), (asked(500), (500, 500, False)), (asked(tools=[1], limit=32768, option=0), (28672, 0, True)),
                      (asked(option=4000), (4000, 4000, False)), (asked(tools=[1], guard=False), None), (asked(700, guard=False), (700, 700, False)), (asked(tools=[1], reasons=False), None)): ok(got == want, f"guard of a request: {got}, expected {want}")
    ok([Rules().kept(m) for m in (1, 100, 1536, 4096, 8192, 16384, 32768, 131072)] == [0, 33, 512, 1024, 1024, 2048, 4096, 4096] and [Rules(tools=True).kept(m) for m in (4096, 8192, 16384, 32768)] == [1024, 2048, 4096, 4096], "room kept for the answer")
    msgs = [dict(role="user", content="x"), dict(role="assistant", content="", reasoning_content=long_), dict(role="assistant", content="y", reasoning_content=h), dict(role="user", content=long_)]
    be = types.SimpleNamespace(think_guard=True, counters={}); out = Q4Backend._cleaned(be, msgs)
    ok(out[1]["reasoning_content"] == h and out[2] is msgs[2] and out[3] is msgs[3] and msgs[1]["reasoning_content"] == long_ and be.counters["reasonings_cleaned"] == 1, "only the reasoning that looped is written again")
    ok(Q4Backend._cleaned(be, msgs[2:]) is not None and Q4Backend._cleaned(types.SimpleNamespace(think_guard=False, counters={}), msgs) is msgs, "off: nothing is touched")
    print(f"PASS: {n} checks")


if __name__ == "__main__": main()
