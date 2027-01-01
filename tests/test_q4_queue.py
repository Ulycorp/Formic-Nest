"""The queue of formic/api/q4_multi.py with an imaginary card and clock (the memory rules of native/q4_vm.inc, the speeds of an
RTX 3060): nobody is refused for lack of room, what was read is not read again.    python tests/test_q4_queue.py"""
import collections, os, random, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from formic.api import q4_multi as Q

NB, FIX, CH = 1811, 69, 2 << 20
class Clock:
    t = 1000.0
    def time(self): return self.t
    perf_counter = monotonic = time
    def sleep(self, s): self.t += max(s, 0.001)
C = Clock(); Q.time = types.SimpleNamespace(time=C.time, perf_counter=C.time, sleep=C.sleep, monotonic=C.time)
def need(p): n = p + 256; return sum((b + CH - 1) // CH for b in (n * 1024, n * 1024, n * 256, (n // 4 + 1) * 512)) * 11
class Model:
    mtp_on = True
    def __init__(s): s.free = NB
    def vm_info(s, p=0): return dict(blocks=NB, free=s.free, block_bytes=CH, slots=0, need=need(p) if p > 0 else 0)
class Blob:
    def __init__(s, pos): s.nbytes = int(67e6 + 26752 * pos); s.pos = pos
class State:
    def __init__(s, m): s.m = m; s.b = s.pos = 0; s.take(FIX)
    def take(s, k):
        if k > s.m.free: raise RuntimeError("the memory of the conversations is full")
        s.m.free -= k; s.b += k
    def grow(s, p): s.take(max(0, need(min(p, 131072)) + FIX - s.b))
    def trim(s, p): k = max(0, s.b - FIX - need(p)); s.m.free += k; s.b -= k; return k
    def blocks(s): return s.b
    def close(s): s.m.free += s.b; s.b = 0
    def checkpoint(s): return Blob(0) if not s.pos else types.SimpleNamespace(nbytes=67_000_000, pos=s.pos)
    def load(s, b): s.pos = b.pos
    def reset(s): s.pos = 0
    def park_bytes(s): return Blob(s.pos).nbytes
    def park(s, out=None): C.t += s.park_bytes() / 9e9; return Blob(s.pos)
    def unpark(s, b): s.grow(b.pos); s.pos = b.pos; C.t += b.nbytes / 9e9
    def fork_from(s, src, n, ck): assert ck.pos == n; s.grow(n); s.pos = n
    def ple_prefetch(s, *a): pass
class Group:
    def __init__(s, m): s.m = m
    def new_state(s, ctx): return State(s.m)
    def rows(s): return 2048
    def close(s): pass
    def verify(s, S, T, K):
        for x, t in zip(S, T): x.grow(x.pos + len(t))
        C.t += 0.02 + 0.02 * len(S); return [(np.zeros((len(t), 1)), np.zeros((len(t), 1))) for t in T]
    def commit(s, S, keep):
        for x, k in zip(S, keep): x.pos += k
    def feed(s, S, r0, nx, K, want=None): return [(0, 0) if w else None for w in want]
    def sweep(s, S, T, nx, between):
        for x, t in zip(S, T): x.grow(x.pos + len(t))
        for li in range(40): C.t += max(1.1, 0.35 + sum(map(len, T)) / 1050) / 40; between(li)
        for x, t in zip(S, T): x.pos += len(t)
        return [len(t) for t in T]
class Disk:
    def __init__(s, folder, dims): s.size = 0; s.path = "-"
    def write(s, b): s.size = max(s.size, b.nbytes); s.b = b; return b.nbytes
    def read(s, pos=None, ck=None): C.t += 0.3; return s.b if ck is None else Blob(pos)
    def remove(s): s.size = 0
Q.DiskCopy = Disk; Q.cut = lambda b, pos, ck, d: Blob(pos)

class Server:
    def __init__(s, budget=3.2e9, disk=True):
        s.answers = []; s._cancelled = set(); s._deferred = []; s.agents = []; s._q = s; m = Model(); be = types.SimpleNamespace(m=m, log=lambda x: None, park_dir="-" if disk else None, park_disk=64e9,
            counters=collections.Counter(), ck_bytes=0, _pool_take=lambda n: None, _pool_put=lambda b: None, _no_checkpoint=lambda *a: None, eng=types.SimpleNamespace(ctx=131072, mm=None))
        s.B = B = Q.Q4Batcher(s, be); B.G = Group(m); B.fixed = FIX; B.blocks = NB; B.stride = 22; B.lim = 2048; B.budget = budget
    def get_nowait(s):
        import queue
        s.tick(); raise queue.Empty
    def tick(s):
        for a in s.agents: a.tick()
    def _emit(s, *a): pass
    def _error(s, req, st, ex): st(None, str(ex))
    def _complete(s, req, st, out, stats, fin, p): st(stats, None)
    def ask(s, ids, answer, done):
        j = Q.Job(); n = len(ids); j.req = types.SimpleNamespace(request_id=object()); j.st = done; j.pr = types.SimpleNamespace(multimodal=False); j.ids = j.keys = ids; j.n = n; j.images = []; j.max_new = 32768 if n < 98000 else 131070 - n
        j.samp = {}; j.greedy = True; j.K = 1; j.seed = 0; j.guard = None; j.depth = 1; j.stop = {7}; j.draw = j.draft = lambda v, ix, i: answer[min(i, len(answer) - 1)]
        j.parser = types.SimpleNamespace(calls=[1], text={}, stopped=False, feed=lambda t: [], finish=lambda: []); j.conv = None; j.phase = "wait"; j.t_in = j.t_wait = C.t; j.t_place = j.t_first = None; j.out = []; j.dr = []; j.last = None
        j.reused = j.common = j.passes = j.drafted = j.accepted = j.pass_until = j.turn = j.cost_at = 0; j.how = "fresh"; j.snaps = set(); j.on = j.swapped = False; j.off_since = j.t_prog = j.t_run = j.t_img = 0.0; j.cost = n; j.tried = {}; j.miss = []
        s.B.wait.append(j)
    def one(s, ids, n=300, limit=600):
        got = []; s.ask(ids, list(range(9_000_000, 9_000_000 + n)) + [7], lambda st, err: got.append((st, err))); t = C.t
        while not got and C.t < t + limit: s.B.step(); C.t += 0.0005
        assert got, "no answer"; C.t += 2; return got[0]

class Agent:
    """asks, uses a tool, asks again; the client shortens the conversation when it is long"""
    def __init__(s, srv, k, seed): s.srv = srv; s.r = random.Random(f"{seed}{k}"); s.k = k; s.n = 0; s.h = list(range(10, 12010)) + s.new(12000); s.at = C.t + 4 * k; s.busy = False; s.seen = 0; s.done = 0; s.again = 0; s.read = 0; s.err = []; s.slow = 0
    def new(s, n): s.n += n; return [10_000_000 * (s.k + 1) + s.n - n + i for i in range(n)]
    def tick(s):
        if s.busy or C.t < s.at: return
        if len(s.h) > 90000: s.h = s.h[:14500] + s.new(3000) + s.h[-13800:]; s.seen = 0
        s.busy = True; s.a = s.new(s.r.randrange(80, 1500)); s.t = C.t; s.srv.ask(s.h, s.a + [7], s.got)
    def got(s, st, err):
        s.busy = False; s.at = C.t + s.r.choice((0.3, 1, 2, 6, 15))
        if err: s.err.append(err); return
        s.done += 1; s.read += st["prompt_tokens"] - st["prefix_reused"]; s.again += max(0, s.seen - st["prefix_reused"]); s.slow = max(s.slow, st["ttft_s"]); s.seen = len(s.h); s.h = s.h + s.a + s.new(s.r.randrange(200, 5000))

n = 0; k = [10_000_000]
def fresh(m): k[0] += m; return list(range(k[0] - m, k[0]))
for old, new, common in ((64700, 67100, 14500), (120000, 121000, 14500), (90000, 80000, 60000), (100000, 30000, 14500)):
    for disk in (True, False):                                # the client comes back with the same beginning and another end: both do not fit on the card
        s = Server(disk=disk); h = fresh(common); st, err = s.one(h + fresh(old - common)); assert not err, err
        st, err = s.one(h + fresh(new - common)); assert not err, f"{old} -> {new}: {err}"; assert st["prefix_reused"] >= 2048 and st["queue_s"] < 5, (st["prefix_reused"], st["queue_s"]); n += 1
for agents, seed in ((3, 0), (3, 1), (5, 2)):
    s = Server(); s.agents = A = [Agent(s, i, seed) for i in range(agents)]; end = C.t + 1200
    while C.t < end: s.tick(); s.B.step() if s.B.jobs else None; C.t += 0.0005
    assert not any(a.err for a in A), A[0].err; again, read = sum(a.again for a in A), sum(a.read for a in A); assert again < 0.25 * read, (again, read); assert all(a.done > 5 for a in A) and max(a.slow for a in A) < 200; n += 3
print(f"PASS: {n} checks")
