"""A conversation put aside (Q4State.park, native/q4.inc): cut to its beginning, or kept in a file that is only written where it changed.

What park() gives: a header, a checkpoint (the recurrent states at the end), then for each attention slot the keys, the values, the
index keys and the keys of the groups of all the positions, then the 3D positions of a conversation with images. A conversation grows
at its end, so what a file already holds of it is still right most of the time: the file is made of pages of PAGE positions, each with
a digest, and only the pages that differ are written again. A solid-state drive wears with what is written, not with what is read."""
import hashlib, os, struct, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HEAD = struct.Struct("<IIiiiiQQ")            # magic, gpu, positions, slots, ints of the 3D positions, -, bytes of the checkpoint, bytes of a slot
PAGE = 1024                                  # positions
_pool = None


def _threads():
    global _pool
    if _pool is None: _pool = ThreadPoolExecutor(max(2, min(8, (os.cpu_count() or 4) - 2)), thread_name_prefix="formic-park")
    return _pool


def dims(m):
    """(bytes of the keys of a position, of its index key, of the key of a group, positions of a group) of a model"""
    c = m.cfg; return int(c.n_kv * c.head_dim * 2), int(c.idx_hd * 2), int(c.idx_hd * 4), int(c.idx_group)


def _sizes(n, d): return (n * d[0], n * d[0], n * d[1], (n // d[3] + 1) * d[2]) if n > 0 else (0, 0, 0, 0)


def cut(blob, pos, ck, d, out=None):
    """the same conversation at its position `pos`, whose checkpoint is `ck`: what park() would have given there"""
    h = list(HEAD.unpack(bytes(blob[:HEAD.size]))); n, nq, nmp, ckb, per = h[2], h[3], h[4], h[6], h[7]
    if pos >= n and ck is None: return blob
    k = min(n, pos + 16); ck = np.asarray(ck).view(np.uint8).reshape(-1); a, b = _sizes(n, d), _sizes(k, d); mp = min(nmp, 3 * pos)     # (a few more: the entries of the drafts)
    size = HEAD.size + ck.size + nq * sum(b) + 4 * mp; r = out[:size] if out is not None and out.size >= size else np.empty(size, np.uint8)
    h[2], h[4], h[6], h[7] = k, mp, ck.size, sum(b); r[:HEAD.size] = np.frombuffer(HEAD.pack(*h), np.uint8); r[HEAD.size:HEAD.size + ck.size] = ck
    src, dst = HEAD.size + ckb, HEAD.size + ck.size; jobs = []
    for _ in range(nq):
        s = src
        for x, y in zip(a, b): jobs.append((dst, s, y)); s += x; dst += y
        src += per
    list(_threads().map(lambda j: np.copyto(r[j[0]:j[0] + j[2]], blob[j[1]:j[1] + j[2]]), jobs))
    if mp: r[dst:dst + 4 * mp] = blob[src:src + 4 * mp]
    return r


class DiskCopy:
    """the file of a conversation. write(blob) brings it up to date; read(pos, ck) gives the conversation back, or its beginning"""

    def __init__(self, folder, d):
        os.makedirs(folder, exist_ok=True); fd, self.path = tempfile.mkstemp(prefix=f"formic_park_{os.getpid()}_", suffix=".bin", dir=folder); os.close(fd)
        self.d = d; self.size = 0; self.digest = {}; self.h = None; self.written = 0; self.lock = threading.Lock()

    def _page(self, nq): return nq * (2 * PAGE * self.d[0] + PAGE * self.d[1] + PAGE // self.d[3] * self.d[2])

    def _parts(self, n, nq, per, base):
        """(page, offset in the file, offset in the blob, bytes) of every piece, in the order of the file"""
        full = (PAGE * self.d[0], PAGE * self.d[0], PAGE * self.d[1], PAGE // self.d[3] * self.d[2]); size = _sizes(n, self.d); o = self.top
        for p in range(n // PAGE + 1 if n else 0):
            for k in range(nq):
                b = base + k * per
                for f, s in zip(full, size):
                    x = min(f, s - p * f)
                    if x > 0: yield p, o, b + p * f, x
                    b += s; o += f

    def write(self, blob):
        """returns the bytes written"""
        with self.lock:
            h = HEAD.unpack(bytes(blob[:HEAD.size])); n, nq, nmp, ckb, per = h[2], h[3], h[4], h[6], h[7]; base = HEAD.size + ckb
            if self.h is None: self.top = (ckb + (1 << 20) - 1) >> 20 << 20
            elif self.h[6] != ckb or self.h[3] != nq: raise OSError("another kind of conversation in this file")
            parts = list(self._parts(n, nq, per, base)); dig = lambda a, x: hashlib.blake2b(memoryview(blob[a:a + x]), digest_size=12).digest()
            new = list(_threads().map(lambda q: dig(q[2], q[3]), parts, chunksize=4)); w = 0; self.h = None          # (a write that fails leaves a file that is not used)
            with open(self.path, "r+b", buffering=0) as f:
                def put(o, a, x):
                    f.seek(o); v = memoryview(blob[a:a + x])
                    while len(v): v = v[f.write(v):]
                    return x
                w += put(0, HEAD.size, ckb)
                for (p, o, a, x), g in zip(parts, new):
                    if self.digest.get(o) != (x, g): self.digest.pop(o, None); w += put(o, a, x); self.digest[o] = (x, g)
            self.h = h; self.mp = np.array(blob[base + nq * per:base + nq * per + 4 * nmp]); self.size = max(self.size, self.top + (n // PAGE + 1) * self._page(nq)); self.written += w
            return w

    def read(self, pos=None, ck=None, out=None):
        """the conversation as park() gave it; with pos and its checkpoint ck: as cut() makes it (only that part is read)"""
        with self.lock:
            if self.h is None: raise RuntimeError("the file of this conversation is not complete")
            h = list(self.h); n, nq, ckb = h[2], h[3], h[6]; mp = self.mp; whole = ck is None
            if not whole: ck = np.asarray(ck).view(np.uint8).reshape(-1); n = min(n, pos + 16); mp = mp[:12 * pos]; ckb = ck.size
            per = sum(_sizes(n, self.d)); size = HEAD.size + ckb + nq * per + mp.size; r = out[:size] if out is not None and out.size >= size else np.empty(size, np.uint8)
            h[2], h[4], h[6], h[7] = n, mp.size // 4, ckb, per; r[:HEAD.size] = np.frombuffer(HEAD.pack(*h), np.uint8); base = HEAD.size + ckb
            jobs = list(self._parts(n, nq, per, base)); jobs = [jobs[i:i + 4 * nq] for i in range(0, len(jobs), 4 * nq)]
            if whole: jobs.append([(0, 0, HEAD.size, ckb)])
            else: r[HEAD.size:base] = ck
            def get(js):
                with open(self.path, "rb", buffering=0) as f:
                    for _, o, a, x in js:
                        f.seek(o); v = memoryview(r)[a:a + x]
                        while len(v):
                            k = f.readinto(v)
                            if not k: raise OSError("the file of this conversation is too short")
                            v = v[k:]
            list(_threads().map(get, jobs)); r[base + nq * per:] = mp
            return r

    def remove(self):
        with self.lock:
            try: os.remove(self.path)
            except OSError: pass
            self.h = None; self.size = 0
