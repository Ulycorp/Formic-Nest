"""Conversations of Formic V1.5 on the GPU: what of a new prompt does not have to be read again.

The state of the model cannot be cut at any position (sliding windows, convolution histories). Two means:
  * resume points of the conversation on the card (InkModel.mark): only what does not merely grow is copied to host memory (~0.2 GB),
    the global KV rows stay where they are. Taken at the end of every prompt, and where a prompt left the previous one;
    the next turn starts from the last point its text still agrees with (a client that re-renders or shortens the last answer
    only makes the engine read what follows it);
  * parked conversations: when a prompt belongs to another conversation, the one on the card is copied to host memory with its resume points, and
    comes back when its next prompt arrives. Oldest first out beyond the budget."""
import time
import numpy as np


def lcp(a, b):
    n = min(len(a), len(b))
    if n == 0: return 0
    d = np.nonzero(a[:n] != b[:n])[0]
    return int(d[0]) if len(d) else n


def _arr(x): return np.asarray(x, dtype=np.int64)


class Marks:
    """resume points of one conversation, oldest first; at most `keep`, spread so that the recent part is the finest"""

    def __init__(self, keep=6): self.keep = keep; self.m = []            # [(position, snapshot)]

    def best(self, upto): return next(((p, z) for p, z in reversed(self.m) if p <= upto), (0, None))

    def cut(self, pos):                                                  # points beyond a position the state was taken back to
        for p, z in self.m:
            if p > pos: z.free()
        self.m = [e for e in self.m if e[0] <= pos]

    def add(self, pos, snap):
        self.cut(pos - 1); self.m.append((pos, snap))
        while len(self.m) > self.keep:                                   # drop the point whose loss costs the least, relative to its age
            i = min(range(len(self.m) - 1), key=lambda k: (self.m[k + 1][0] - (self.m[k - 1][0] if k else 0)) / (pos - self.m[k][0] + 1.0))
            self.m.pop(i)[1].free()

    def bytes(self): return sum(z.nbytes for _, z in self.m)

    def free(self):
        for _, z in self.m: z.free()
        self.m = []


class Parked:
    def __init__(self, fed, snap, marks): self.fed, self.snap, self.marks, self.t = fed, snap, marks, time.time()

    def bytes(self): return self.snap.nbytes + self.marks.bytes()

    def free(self): self.snap.free(); self.marks.free()


class InkConversations:
    BLOCK = 4096                                                         # tokens read between two looks at the cancellation
    MIN_MARK = 48                                                        # a point closer than this to the last one is not worth its copy

    def __init__(self, model, park_bytes=4e9, keep=6):
        self.m, self.park_bytes, self.keep = model, float(park_bytes), keep; self.parked = []
        self.row_bytes = 17.5e3 if model.hcache_info().get("context_grows") else 33e3        # 8 bits or BF16
        self.stats = dict(marks=0, mark_s=0.0, resumed=0, parked=0, unparked=0, park_s=0.0)

    # -- one session = one state on the card
    def marks(self, sess):
        if getattr(sess, "marks", None) is None: sess.marks = Marks(self.keep)
        return sess.marks

    def mark(self, sess, pos):
        k = self.marks(sess)
        if pos <= 0 or (k.m and 0 <= pos - k.m[-1][0] < self.MIN_MARK): return
        t = time.time(); k.add(pos, self.m.mark(sess.st)); self.stats["marks"] += 1; self.stats["mark_s"] += time.time() - t

    def forget(self, sess): self.marks(sess).free()                      # the state is about to hold another text

    def drop(self, sess): self.forget(sess); sess.st.reset(); sess.fed = []

    def park(self, sess, protect=None):
        if self.park_bytes <= 0 or len(sess.fed) < 512: return
        need = 1.3e8 + len(sess.fed) * self.row_bytes                    # rings and histories, then the global keys and values
        if need > self.park_bytes: return
        t = time.time()
        while sum(p.bytes() for p in self.parked) + need > self.park_bytes:
            old = next((p for p in self.parked if p is not protect), None)
            if old is None: break
            self.parked.remove(old); old.free()
        self.parked.append(Parked(_arr(sess.fed), self.m.snapshot(sess.st), self.marks(sess))); sess.marks = None      # (the points go with it)
        self.stats["parked"] += 1; self.stats["park_s"] += time.time() - t

    def place(self, sess, ids):
        """bring the state to the longest usable part of ids (at least one token is left to read) -> (position, how)"""
        x = _arr(ids); top = len(x) - 1

        def usable(fed, marks):                                          # (position, needs a resume point, common part)
            c = lcp(fed, x)
            if c == len(fed) and c <= top: return c, None, c
            p, z = marks.best(min(c, top)); return p, z, c
        fed = _arr(sess.fed); mk = self.marks(sess); p, z, c = usable(fed, mk) if len(fed) else (0, None, 0)
        best = None
        for k in self.parked:
            q = usable(k.fed, k.marks)
            if q[0] > p + 256 and (best is None or q[0] > best[1][0]): best = (k, q)
        last = mk.m[-1][0] if mk.m else 0
        if len(fed) and p < len(fed) and (best is not None or c < last) and len(fed) - p >= 1024: self.park(sess, best and best[0])     # another conversation: this one will be back
        if best is not None:
            t = time.time(); k, (p, z, c) = best; self.parked.remove(k)
            if getattr(sess, "marks", None) is not None: sess.marks.free()
            self.m.restore(sess.st, k.snap); k.snap.free(); sess.marks = k.marks; sess.fed = k.fed.tolist(); fed = k.fed; self.stats["unparked"] += 1; self.stats["park_s"] += time.time() - t
        elif getattr(sess, "marks", None) is None and p and z is not None:      # its points left with the parked copy: this one is used again right now
            self.m.restore(sess.st, z); self.stats["resumed"] += 1; sess.marks = Marks(self.keep); sess.fed = list(ids[:p]); self.mark(sess, p); return p, c, "resumed"
        if p <= 0:
            self.drop(sess); return 0, c, "fresh"
        if z is not None:
            self.m.restore(sess.st, z); self.marks(sess).cut(p); sess.fed = list(ids[:p]); self.stats["resumed"] += 1; return p, c, "resumed" if best is None else "unparked"
        return p, c, "reuse" if best is None else "unparked"

    def read(self, sess, ids, upto, common, cancelled=lambda: False, progress=None):
        """read ids[len(fed) : upto], with a resume point where the text left the previous one and at the end -> False when cancelled"""
        n0 = len(sess.fed); stops = sorted({upto} | ({common} if n0 + 256 <= common <= upto - 256 else set()))
        for s in stops:
            while len(sess.fed) < s:
                if cancelled(): return False
                a = len(sess.fed); b = min(s, a + self.BLOCK); self.m.forward(sess.st, ids[a:b]); sess.fed = list(ids[:b])
                if progress: progress(b - n0)
            self.mark(sess, s)
        return True

    def close(self):
        for k in self.parked: k.free()
        self.parked = []
