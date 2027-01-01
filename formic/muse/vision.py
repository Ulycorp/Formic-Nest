"""Images for Formic Muse 1.5: preparation of the pixels, the vision tower (50 layers) and its projection, on the card.

The weights (1.2 GB, 4.875 bits) stay in the file: for an image they cross one matrix at a time, are decoded to fp16 there, and nothing stays on the card
afterwards. The vectors of the last images are kept in the memory of the computer."""
import itertools, json, math, os, time
import numpy as np
from .cuda import struct, u64
from .kernels import plan
from .kernels_vision import source
from .model import Tensors, extremes, find, i32, f32

S, MID, OUT, HEADS, WIN, SIDE = 1536, 8960, 6656, 16, 32, 32             # sizes of the tower; windows of 32 x 32 patches; table of positions 32 x 32
IMAGE_TOKEN = 200092
DENSE = max(2 * S * MID, OUT * 4096) * 2                                  # both matrices of the large layer of a block, or the projection, in fp16
DecP = struct("DecP", D=u64, LUT=u64, W=u64, ep=u64, ec=u64, ev=u64, tiles=i32, ng=i32, base=f32)
GemP = struct("GemP", X=u64, W=u64, bias=u64, Y=u64, n=i32, ni=i32, no=i32, mode=i32, ldn=i32)
LnP = struct("LnP", H=u64, X=u64, w=u64, b=u64, n=i32, back=i32)
RopP = struct("RopP", X=u64, cs=u64, n=i32)
VatP = struct("VatP", Q=u64, K=u64, V=u64, O=u64, seg=u64, ldn=i32)
ShfP = struct("ShfP", X=u64, Y=u64, map=u64, n=i32)


def grid_of(height, width, cell=28, cap=4096):
    """cells (rows, columns) closest to the shape of the image, at most `cap` of them (the rule of the model)"""
    a, b = height / cell, width / cell; r = b / a
    if a * b > cap: a = math.sqrt(cap / r); b = a * r
    z = [(x, y) for x, y in set(itertools.product((math.floor(a), math.ceil(a)), (math.floor(b), math.ceil(b)))) if x >= 1 and y >= 1 and x * y <= cap]
    return min(sorted(z), key=lambda g: abs(g[0] / g[1] - height / width)) if z else (max(1, round(a)), max(1, round(b)))


def pixels(src, cap=4096):
    """-> patches [rows * columns, 2 * 3 * 14 * 14] in reading order, rows, columns (of patches)"""
    from PIL import Image
    from ..vision import load_image
    im = load_image(src); a, b = grid_of(im.height, im.width, cap=cap); size = (28 * b, 28 * a); im = im if im.size == size else im.resize(size, Image.LANCZOS)
    x = np.asarray(im, np.float32) * (1 / 127.5) - 1.0; h, w = 2 * a, 2 * b
    x = x.reshape(h, 14, w, 14, 3).transpose(0, 2, 4, 1, 3).reshape(h * w, 588); return np.concatenate([x, x], 1), h, w


def places(h, w):
    """order of the patches (window by window), windows [(first, patches)], positions in the table with their weights, cos and sin, order of the merged patches"""
    r, c = np.divmod(np.arange(h * w), w); key = (r // WIN) * (w // WIN + 1) + c // WIN; order = np.lexsort((np.arange(h * w), key)); k = key[order]; first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]); segs = list(zip(first.tolist(), np.diff(np.r_[first, h * w]).tolist()))
    def taps(i, n): s = (i + 0.5) * SIDE / n - 0.5; f = np.floor(s); t = [(f + o, 1 - np.abs(s - f - o)) for o in (0, 1)]; return [(np.clip(z, 0, SIDE - 1).astype(np.int64), v * ((z >= 0) & (z < SIDE))) for z, v in t]
    r, c = r[order], c[order]; i, j = np.divmod(order, h); pos = [(a * SIDE + b, (u * v).astype(np.float32)) for a, u in taps(i, w) for b, v in taps(j, h)]       # (the model numbers them as if the image were turned)
    f = 1.0 / (10000.0 ** (np.arange(0, 48, 2) / 48)); an = np.concatenate([(c + 1)[:, None] * f, (r + 1)[:, None] * f], 1); cs = np.stack([np.cos(an), np.sin(an)], -1).astype(np.float32)
    inv = np.empty(h * w, np.int32); inv[order] = np.arange(h * w); m = np.arange(h * w).reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(-1); return order, segs, pos, cs, inv[m]


class Vision:
    CHUNK = 2048                                                         # patches of a step of the large layer

    def __init__(self, m, path, log=lambda *a: None):
        self.m = m; self.d = d = m.dev; self.log = log; self.pkg = m.pkg; self.eps = m.cfg["rms_norm_eps"]; v = {x["version"] for n, x in self.pkg.ix["matrices"].items() if "vision" in n}
        if not v: raise ValueError("this package has no vision tower")
        assert len(v) == 1; self.version = v.pop(); z = self.pkg.ix["versions"][self.version]; assert z["V"] == 1; self.words = z["MOTS"]; self.k = d.module(source(self.words, z["L"], plan(self.words, 1))); self.info = {}
        self.table = self.pkg.table(self.version).reshape(-1); self.cache = {}

    def need(self, n): n = (n + 511) // 512 * 512; return n * S * 12 + min(n, self.CHUNK) * MID * 2 + DENSE + (32 << 20)

    def tower(self, x, h, w):
        """patches -> vectors [h * w / 4, 6656]"""
        d, t = self.d, self.k; n = h * w; N = (n + 511) // 512 * 512; order, segs, pos, cs, merged = places(h, w); live = []; P = "model.vision_tower."
        def al(b): live.append(d.alloc(b)); return live[-1]
        def buf(a): a = np.ascontiguousarray(a); p = al(a.nbytes); d.put_big(p, a); return p
        raw = lambda k: self.pkg.raw(k).astype(np.float32); f16 = lambda a: a.astype(np.float16)
        try:
            lut = buf(self.table); nh = max(N * S * 4, 1024 * OUT * 4); H_, X, Q, K_, V_ = al(nh), al(N * S * 2), al(N * S * 2), al(N * S * 2), al(N * S * 2); W1 = al(DENSE); W2 = W1 + S * MID * 2; tmp = al(min(N, self.CHUNK) * MID * 2); D = al(OUT // 32 * 16 * self.words * 128); E = al(6 << 20)

            def weights(name, dst):
                _, base, words, ext, first = self.pkg.matrix(name + ".weight"); r, c, v = extremes(words, ext, first); ep = np.concatenate([[0], np.cumsum(r)]).astype(np.uint32); q = ep.nbytes + 255 & ~255, c.nbytes + 255 & ~255
                assert words.nbytes <= d.live[D] and sum(q) + v.nbytes <= d.live[E], name
                d.put_big(D, words); d.put_big(E, ep)
                if len(c): d.put_big(E + q[0], c); d.put_big(E + sum(q), v)
                g = DecP(D, lut, dst, E, E + q[0], E + sum(q), words.shape[0], words.shape[1], base); d.launch(t["dec"], words.shape[0] * words.shape[1], 256, g); d.launch(t["dex"], (words.shape[0] * 32 + 255) // 256, 256, g); return words.shape[1] * 256, words.shape[0] * 32

            def gem(X, W, bias, Y, n, ni, no, mode, ldn=0): d.launch(t["gem"], (n + 127) // 128 * (no // 128), 256, GemP(X, W, bias, Y, n, ni, no, mode, ldn))
            T = raw(P + "patch_embedder.position_embedding_table.weight"); d.put_big(H_, sum(T[i] * u[:, None] for i, u in pos)); pe = np.zeros((S, 1184), np.float16); pe[:, :1176] = self.pkg.raw(P + "patch_embedder.patch_embedding.weight"); d.put_big(W1, pe); xx = np.zeros((n, 1184), np.float16); xx[:, :1176] = x[order]; d.put_big(X, xx)
            gem(X, W1, 0, H_, n, 1184, S, 2); ln = lambda k: (buf(raw(k + ".weight")), buf(raw(k + ".bias"))); c_ = buf(cs); mp = buf(merged.astype(np.int32)); a, b = ln(P + "ln_pre"); d.launch(t["vln"], n, 256, LnP(H_, H_, a, b, n, 1)); d.sync()
            tiles = lambda z: np.array([(a, a + l, q) for a, l in z for q in range(a, a + l, 128)], np.int32); s1, s2 = tiles(segs), tiles([(0, n)]); g1, g2 = buf(s1), buf(s2); full = [x == "full_attention" for x in self.types()]
            for l in range(len(full)):
                p = f"{P}layers.{l}."; mark = len(live); a, b = ln(p + "norm1"); d.launch(t["vln"], n, 256, LnP(H_, X, a, b, n, 0))
                for k, Y, mode in (("q", Q, 0), ("k", K_, 0), ("v", V_, 3)): s = f"{p}attn.{k}_proj"; weights(s, W1); gem(X, W1, buf(raw(s + ".bias")), Y, n, S, S, mode, N)
                for Y in (Q, K_): d.launch(t["rop"], n, 256, RopP(Y, c_, n))
                d.launch(t["vat"], HEADS * len(s2 if full[l] else s1), 256, VatP(Q, K_, V_, X, g2 if full[l] else g1, N)); s = p + "attn.proj"; weights(s, W1); gem(X, W1, buf(raw(s + ".bias")), H_, n, S, S, 2)
                a, b = ln(p + "norm2"); d.launch(t["vln"], n, 256, LnP(H_, X, a, b, n, 0)); weights(p + "mlp.fc1", W1); weights(p + "mlp.fc2", W2); b1, b2 = buf(raw(p + "mlp.fc1.bias")), buf(raw(p + "mlp.fc2.bias"))
                for o in range(0, n, self.CHUNK): z = min(self.CHUNK, n - o); gem(X + o * S * 2, W1, b1, tmp, z, S, MID, 1); gem(tmp, W2, b2, H_ + o * S * 4, z, MID, S, 2)
                d.sync()
                for q in live[mark:]: d.free(q)
                del live[mark:]
            a, b = ln(P + "ln_post"); d.launch(t["vln"], n, 256, LnP(H_, X, a, b, n, 0)); M = n // 4; d.launch(t["shf"], M, 256, ShfP(X, Q, mp, M)); A = "model.vision_adapter."                 # Q, K_, V_: 6144 fp16 per merged patch at most
            weights(A + "fc1", W1); gem(Q, W1, 0, K_, M, 6144, 4096, 1); weights(A + "fc2", W1); gem(K_, W1, 0, Q, M, 4096, 4096, 1); weights("model.vision_projection", W1); out = np.empty((M, OUT), np.float32); C_ = nh // (OUT * 4) // 128 * 128
            for o in range(0, M, C_): z = min(C_, M - o); gem(Q + o * 8192, W1, 0, H_, z, 4096, OUT, 4); d.sync(); out[o:o + z] = d.get(H_, (z, OUT))
            return out / np.sqrt((out ** 2).mean(1, keepdims=True) + self.eps)
        finally:
            d.sync()
            for q in live: d.free(q)
            d.stage_free()

    def types(self): return json.load(open(find(self.pkg.path, "config.json"), encoding="utf-8"))["vision_config"]["layer_types"]

    def vectors(self, src, key, lend=None):
        """-> vectors of an image; lend: frees some room on the card for the time of the tower, and returns what puts it back"""
        if key not in self.cache:
            t0 = time.time(); x, h, w = pixels(src); back = None; free = self.d.memory()[0] - (150 << 20)
            if self.need(h * w) > free and lend: back = lend()
            try: v = self.tower(x, h, w)
            finally: back and back()
            self.info = dict(tokens=h * w // 4, seconds=time.time() - t0)
            while len(self.cache) >= 32 or sum(z.nbytes for z in self.cache.values()) > 1.2e9: self.cache.pop(next(iter(self.cache)))
            self.cache[key] = v.astype(np.float16)
        v = self.cache[key] = self.cache.pop(key); return v
