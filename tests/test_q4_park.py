"""Conversations put aside (formic/api/q4_park.py): the file made of pages, and the beginning cut out of a conversation.  python tests/test_q4_park.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from formic.api.q4_park import DiskCopy, HEAD, _sizes, cut

D, NQ, CK, N = (1024, 256, 512, 4), 11, 300_000, 5000; r = np.random.default_rng(0); checks = 0
full = [[r.integers(0, 256, x, np.uint8) for x in _sizes(N, D)] for _ in range(NQ)]
def ck(): return r.integers(0, 256, CK, np.uint8)
def mp(n): return np.arange(3 * n, dtype=np.int32).view(np.uint8)
def blob(n, c, m):
    s = _sizes(n, D); h = HEAD.pack(0x4b525051, 1, n, NQ, len(m) // 4, 0, len(c), sum(s))
    return np.concatenate([np.frombuffer(h, np.uint8), c] + [b[:x] for k in range(NQ) for b, x in zip(full[k], s)] + [m])
def same(a, b):
    global checks; assert np.array_equal(a, b); checks += 1

with tempfile.TemporaryDirectory() as t:
    f = DiskCopy(t, D); size = 0
    for n in (1, 1023, 1024, 3000, 3003, 4999):
        b = blob(n, ck(), mp(n)); w = f.write(b); same(f.read(), b); assert w <= b.size - size + CK + 1024 * 27000, "what did not change was written again"; size = b.size; checks += 1
    for p in (64, 1000, 1024, 4990):                          # as if it had been put aside there
        c = ck(); want = blob(min(4999, p + 16), c, mp(p)); same(cut(b, p, c, D), want); same(f.read(p, c), want)
    full[3][0][2000 * 1024:] ^= 1; b = blob(2500, ck(), mp(0)); f.write(b); same(f.read(), b)      # back to an earlier point, then another end
    f.remove(); assert not os.listdir(t); checks += 1
print(f"PASS: {checks} checks")
