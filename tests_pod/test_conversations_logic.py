"""Routing of many conversations over few decoding states (formic/api/backend_q4.py: N slots + parking), without a model.

The decoding states are fakes that hold the list of tokens they were fed (park / unpark / fork / checkpoints included), so the
checks are exact: before every request, the state of the slot chosen must hold exactly the tokens the slot claims (its `fed`),
and those must be a prefix of the prompt. What is measured: the tokens each request has to read again.

  python -B tests_pod/test_conversations_logic.py
"""
import os, sys, tempfile, time, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.api.backend_q4 import Q4Backend, Q4Session


class FakeState:
    def __init__(self, ctx): self.max_ctx = int(ctx); self.toks = []; self.closed = False; self.block = 0
    @property
    def pos(self): return len(self.toks)
    def reset(self): self.toks = []
    def close(self): self.closed = True
    def set_read_block(self, r): self.block = r
    def feed(self, toks):
        if self.pos + len(toks) > self.max_ctx: raise RuntimeError("context full")
        self.toks += list(toks)
    def checkpoint(self): return np.array([len(self.toks)] + self.toks, np.int64)
    def load(self, buf):
        n = int(buf[0]); pre = [int(x) for x in buf[1:1 + n]]
        assert self.toks[:n] == pre, "checkpoint loaded on a state that does not hold its prefix"
        self.toks = self.toks[:n]; return n
    def fork_from(self, src, n, ck): self.toks = list(src.toks[:n]); return self.load(ck)
    def park_bytes(self): return 8 * (len(self.toks) + 2) + 4096
    def park(self, out=None): return np.array([7777, len(self.toks)] + self.toks + [0] * 512, np.int64)
    def unpark(self, buf):
        assert int(buf[0]) == 7777; n = int(buf[1])
        if n > self.max_ctx: raise RuntimeError("park: the state is too small")
        self.toks = [int(x) for x in buf[2:2 + n]]; return n


class FakeModel:
    mtp_on = False
    def new_state(self, ctx): return FakeState(ctx)


class FakeEng:
    def __init__(self, ctx): self.ctx = ctx
    @staticmethod
    def free_ram(): return 64e9


def make(slots=None, park_gb="auto", ctx=65536, side_ctx=16384, park_dir=None, park_disk_gb=None):
    be = Q4Backend("pkg", "cache", options=dict(slots=slots, park_gb=park_gb, park_dir=park_dir, park_disk_gb=park_disk_gb, park_min=256))
    be.eng = FakeEng(ctx); be.m = FakeModel(); be.side_ctx = 0 if slots == 1 else side_ctx
    if be.park_budget is None: be.park_budget = 8e9
    sess = Q4Session("default", FakeState(ctx), False, ctx); be._sessions = [sess]
    return be, sess


def serve(be, sess, keys, gen=200, rng=None):
    """the state handling of Q4Backend.generate (feeding by slices with checkpoints, then the answer), on the fakes"""
    slot, how, common = be._place(sess, keys, [], None)
    S = slot.S
    assert S.toks == slot.fed, f"slot {slot.name}: the state holds {len(S.toks)} tokens, the slot claims {len(slot.fed)} ({how})"
    assert keys[:len(slot.fed)] == slot.fed, f"slot {slot.name}: what it holds is not a prefix of the prompt ({how})"
    slot.gen = 0; slot.used = time.time(); reused = len(slot.fed); end = len(keys) - 1; step = be.ck_step
    while len(slot.fed) < end:
        p0 = len(slot.fed); p1 = min(end, p0 + 512, (p0 // step + 1) * step)
        S.feed(keys[p0:p1]); slot.fed += keys[p0:p1]
        if p1 % step == 0 and p1 < end: be._checkpoint(slot)
    be._checkpoint(slot)
    out = [rng.randrange(1000, 2000) for _ in range(gen)]
    S.feed([keys[-1]] + out[:-1]); slot.fed = list(keys) + out[:-1]; slot.gen = len(out) - 1
    return out, len(keys) - reused, how, slot.name


def scenario(name, slots, park_gb, n_conv, turns, park_dir=None, park_disk_gb=None, side_ctx=16384, ctx=65536, expect_no_reread=True):
    rng = random.Random(3); be, sess = make(slots, park_gb, ctx, side_ctx, park_dir, park_disk_gb)
    system = [rng.randrange(0, 999) for _ in range(3000)]                   # the system prompt and tools every agent shares
    hist = {c: list(system) for c in range(n_conv)}; reread = []; ok = True
    for t in range(turns):
        for c in range(n_conv):
            hist[c] += [rng.randrange(0, 999) for _ in range(300 + 50 * c)]    # the new user / tool message of this agent
            if len(hist[c]) + 600 > (ctx if c == 0 else side_ctx) - 4200: continue
            out, read, how, sl = serve(be, sess, hist[c], rng=rng)
            hist[c] += out                                                     # the answer comes back in the next prompt
            if t >= 1: reread.append(read - (300 + 50 * c) - 1)               # beyond the new message and the last token of the answer (never fed)
    extra = sum(reread); mx = max(reread) if reread else 0
    good = (extra == 0) if expect_no_reread else True
    print(("PASS " if good else "FAIL ") + f"{name}: {len(reread)} requests after the first round, tokens read again beyond the new messages: "
          f"total {extra}, worst {mx} | {dict((k, v) for k, v in be.counters.items() if v)} | parked now {len(sess.parked)} "
          f"({be.parked_bytes / 1e6:.1f} MB in memory, {be.parked_disk_bytes / 1e6:.1f} MB on disk) | slots {[s.name for s in sess.slots]}", flush=True)
    return good and ok, be, sess


def compat_with_base(base="2e0a904"):
    """With parking off and the default 2 states, the routing must be the base commit's, request for request (git needed)."""
    import subprocess, types
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try: src = subprocess.run(["git", "-C", root, "show", f"{base}:formic/api/backend_q4.py"], capture_output=True, text=True, check=True).stdout
    except Exception as ex: print(f"SKIP compatibility with {base}: {ex}"); return True
    old = types.ModuleType("formic.api.backend_q4_base"); old.__package__ = "formic.api"; exec(compile(src, "base", "exec"), old.__dict__)
    import formic.api.backend_q4 as new
    good = True
    for seed in (3, 4, 5):
        logs = []
        for B in (old, new):
            rng = random.Random(seed); be = B.Q4Backend("pkg", "cache", options=dict(park_gb=0))
            be.eng = FakeEng(65536); be.m = FakeModel(); be.side_ctx = 16384
            if hasattr(be, "park_budget"): be.park_budget = 0.0
            sess = B.Q4Session("default", FakeState(65536), False, 65536); be._sessions = [sess]
            system = [rng.randrange(0, 999) for _ in range(3000)]; hist = {c: list(system) for c in range(4)}; log = []
            for t in range(6):
                for c in range(4):
                    hist[c] += [rng.randrange(0, 999) for _ in range(300 + 50 * c)]
                    if rng.random() < 0.15 and len(hist[c]) > 5000: hist[c] = hist[c][:len(hist[c]) - 1500] + hist[c][-300:]   # edits
                    if len(hist[c]) + 600 > (65536 if c == 0 else 16384) - 4200: continue
                    out, read, how, sl = serve(be, sess, hist[c], rng=rng); hist[c] += out; log.append((read, how, sl))
            logs.append(log)
        same = logs[0] == logs[1]; good &= same
        print(("PASS " if same else "FAIL ") + f"parking off, 2 states: same routing as {base}, request for request (seed {seed}, {len(logs[0])} requests)", flush=True)
    return good


def main():
    ok = True
    r, _, _ = scenario("2 states (default), 3 agents, parking", None, "auto", 3, 5); ok &= r
    r, _, _ = scenario("2 states, 3 agents, no parking (as before: they are read again)", None, 0, 3, 5, expect_no_reread=False); ok &= r
    r, _, _ = scenario("4 states, 8 agents, parking", 4, "auto", 8, 4); ok &= r
    r, _, _ = scenario("8 states, 8 agents, parking (nothing parked needed)", 8, "auto", 8, 3); ok &= r
    with tempfile.TemporaryDirectory() as d:
        r, be, sess = scenario("2 states, 5 agents, 0.00005 GB of memory then disk", None, 0.00005, 5, 4, park_dir=d, park_disk_gb=1); ok &= r
        files = [f for f in os.listdir(d)]
        print(("PASS " if len(files) == sum(1 for p in sess.parked if p.path) else "FAIL ") + f"parking directory: {len(files)} files for "
              f"{sum(1 for p in sess.parked if p.path)} parked conversations on disk", flush=True)
        ok &= len(files) == sum(1 for p in sess.parked if p.path)
        be.release_session(sess); left = os.listdir(d)
        print(("PASS " if not left else "FAIL ") + f"release of the session removes the files ({len(left)} left)", flush=True); ok &= not left
    r, _, _ = scenario("1 state, 3 agents, parking", 1, "auto", 3, 4); ok &= r
    # edits of one conversation (a harness drops an old tool result): far from the end -> served from the checkpoint before the
    # edit (in the side state, the old version staying in the main one, as before); near the end -> rolled back in place
    rng = random.Random(5); be, sess = make(None, "auto")
    h = [rng.randrange(0, 999) for _ in range(6000)]; out, _, _, _ = serve(be, sess, h, rng=rng); h += out + [rng.randrange(0, 999) for _ in range(200)]
    out, _, _, _ = serve(be, sess, h, rng=rng); h += out + [rng.randrange(0, 999) for _ in range(100)]
    h2 = h[:4100] + h[4300:]
    _, read, how, sl = serve(be, sess, h2, rng=rng)
    good = how in ("fork", "checkpoint") and read <= len(h2) - 4096
    print(("PASS " if good else "FAIL ") + f"edit far from the end: {how} in {sl}, {read} tokens read (from the checkpoint at 4096)", flush=True); ok &= good
    be, sess = make(None, "auto"); rng = random.Random(6)
    h = [rng.randrange(0, 999) for _ in range(5000)]; out, _, _, _ = serve(be, sess, h, rng=rng); h += out + [rng.randrange(0, 999) for _ in range(100)]
    h3 = h[:4900] + h[4950:]                                                   # 50 tokens dropped near the end
    _, read, how, sl = serve(be, sess, h3, rng=rng)
    good = how == "checkpoint" and sl == "main" and be.counters["parks"] == 0
    print(("PASS " if good else "FAIL ") + f"edit near the end: {how} in {sl}, {read} tokens read, parks {be.counters['parks']}", flush=True); ok &= good
    ok &= compat_with_base()
    print("RESULT:", "all pass" if ok else "FAILURES", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
