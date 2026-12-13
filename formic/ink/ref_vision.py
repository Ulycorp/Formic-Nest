"""NumPy oracle of the Inkling 2 vision tower (transformers 5.24: Inkling2ImageProcessor, Inkling2VisionModel, Inkling2VisionMerger)
and of the image-token expansion of the chat template. Float32 flow (criterion VI2a of addendum E / E.2: against transformers run in
float32 with the same decoded weights; the engine's vision tower runs the same float32 flow, VI2b).

Preprocessor: RGBA composited on an 8-px checkerboard (204 / 153), no resize, padded to a multiple of 40 px with -1 (0-255 scale),
(x - 127.5) / 127.5 (the fused rescale + normalisation), one 40 x 40 x 3 patch per language-model image token, raster order.
Tower: 20-px native patches (2 x 2 per token, merge-block order) -> linear embedding + bilinearly interpolated 32 x 32 position
table, a class token per image, pre-LayerNorm, 23 encoder layers (LayerNorm with bias, axial 2D RoPE on interleaved pairs,
bidirectional attention within each image, layer scales, exact GELU MLP), then the 2 x 2 patch merger (linear, GELU, linear)."""
import math
import numpy as np

F32 = np.float32
IMAGE_TOKEN = 200054
CONTENT_IMAGE = 200005


# ------------------------------------------------------------------------------------------------ preprocessor
def load_rgb_u8(src):
    """image (path, bytes, data: URL, PIL image or uint8 array H x W x 3/4) -> uint8 H x W x 3 after the checkerboard composite"""
    import io, base64
    if isinstance(src, np.ndarray):
        a = src
    else:
        from PIL import Image
        if isinstance(src, (bytes, bytearray)):
            im = Image.open(io.BytesIO(src))
        elif isinstance(src, str) and src.startswith("data:"):
            im = Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1])))
        elif isinstance(src, str):
            im = Image.open(src)
        else:
            im = src
        im = im.convert("RGBA" if im.has_transparency_data else "RGB")
        a = np.asarray(im)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] == 4:
        h, w = a.shape[:2]
        rows = np.arange(h)[:, None] // 8; cols = np.arange(w)[None, :] // 8
        bg = np.where((rows + cols) % 2 == 0, 204, 153).astype(np.int32)
        rgba = a.astype(np.int32); al = rgba[:, :, 3]
        a = ((rgba[:, :, :3] * al[:, :, None] + bg[:, :, None] * (255 - al[:, :, None]) + 127) // 255).astype(np.uint8)
    return np.ascontiguousarray(a[:, :, :3], np.uint8)


def preprocess(src, size=40):
    """-> (pixel_values [rows * cols, 40, 40, 3] float32, (rows, cols))"""
    a = load_rgb_u8(src)
    h, w = a.shape[:2]
    rows, cols = math.ceil(h / size), math.ceil(w / size)
    x = np.full((rows * size, cols * size, 3), -1.0, F32)
    x[:h, :w] = a.astype(F32)
    x = (x - F32(127.5)) / F32(127.5)
    x = x.reshape(rows, size, cols, size, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, size, size, 3)
    return np.ascontiguousarray(x, F32), (rows, cols)


# ------------------------------------------------------------------------------------------------ tower
def gelu_exact(x):
    x = np.asarray(x, F32)
    try:
        from scipy.special import erf
        e = erf(x.astype(np.float64) / math.sqrt(2.0))
    except ImportError:
        v = np.vectorize(math.erf, otypes=[np.float64])
        e = v(x.astype(np.float64) / math.sqrt(2.0))
    return (0.5 * x.astype(np.float64) * (1.0 + e)).astype(F32)


def layernorm(x, w, b, eps):
    x = np.asarray(x, F32)
    m = x.mean(-1, keepdims=True, dtype=np.float64).astype(F32)
    d = x - m
    v = (d.astype(np.float64) ** 2).mean(-1, keepdims=True).astype(F32)
    return (d / np.sqrt(v + F32(eps)) * w + b).astype(F32)


def interp_taps(index, size, side):
    src = (index.astype(F32) + F32(0.5)) * F32(side) / size.astype(F32) - F32(0.5)
    fl = np.floor(src)
    taps = np.stack([fl, fl + 1], 1).astype(np.int64).clip(0, side - 1)
    dist = np.abs(src[:, None] - fl[:, None] - np.array([0, 1], F32)[None, :])
    wts = np.clip(F32(1) - dist, 0, None).astype(F32)
    return taps, wts


class VisionOracle:
    def __init__(self, pkg):
        from .pkg import InkPackage
        self.p = pkg if not isinstance(pkg, str) else InkPackage(pkg)
        vc = self.p.config["vision_config"]
        self.H = vc["hidden_size"]; self.L = vc["num_hidden_layers"]; self.nh = vc["num_attention_heads"]; self.hd = self.H // self.nh
        self.patch = vc.get("native_patch_size", vc.get("patch_size", 20)); self.merge = vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2))
        self.grid = vc.get("posemb_grid_size", 32); self.eps = vc.get("layer_norm_eps", 1e-5)
        self.theta = (vc.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        self._w = {}

    def W(self, name):
        if name not in self._w:
            self._w[name] = self.p.mat("visual." + name) if self.p.has("visual." + name) else self.p.raw("visual." + name)
        return self._w[name]

    def weights(self):
        """every tensor of the tower by its transformers name (float32) -- for the transformers comparison and the engine setup"""
        names = ["embeddings.patch_embedding.weight", "embeddings.position_embedding.weight", "embeddings.class_embedding",
                 "embeddings.cls_position_embedding", "pre_layernorm.weight", "pre_layernorm.bias", "merger.linear_1.weight", "merger.linear_2.weight"]
        for i in range(self.L):
            for s in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
                names += [f"layers.{i}.{s}.weight", f"layers.{i}.{s}.bias"]
            names += [f"layers.{i}.{s}" for s in ("layernorm_before.weight", "layernorm_before.bias", "layernorm_after.weight",
                                                     "layernorm_after.bias", "lambda_1", "lambda_2")]
        return {n: self.W(n) for n in names}

    def positions(self, rows, cols):
        """(interpolation taps [P, 4], weights [P, 4], rope positions (h, w) [P, 2]) of the native patches in merge-block order"""
        m = self.merge; h, w = rows * m, cols * m; P = h * w
        within = np.arange(P)
        in_col = within % m; in_row = (within // m) % m; bw = w // m
        block_col = (within // (m * m)) % bw; block_row = within // (m * m * bw)
        row = block_row * m + in_row; col = block_col * m + in_col
        ht, hw_ = interp_taps(row, np.full(P, h), self.grid); wt, ww = interp_taps(col, np.full(P, w), self.grid)
        idx = (ht[:, :, None] * self.grid + wt[:, None, :]).reshape(P, 4)
        wts = (hw_[:, :, None] * ww[:, None, :]).reshape(P, 4).astype(F32)
        return idx, wts, np.stack([row, col], 1)

    def rope(self, pos):
        sd = self.hd // 2
        inv = (1.0 / (self.theta ** (np.arange(0, sd, 2, dtype=F32) / F32(sd)))).astype(F32)
        fr = pos[:, :, None].astype(F32) * inv[None, None, :]                       # [N, 2, sd/2]
        cos, sin = np.cos(fr).astype(F32), np.sin(fr).astype(F32)
        rec = lambda f: np.repeat(np.concatenate([f[:, 1], f[:, 0]], -1), 2, axis=-1)
        return rec(cos), rec(sin)

    def forward(self, images):
        """images: list of pixel_values arrays [rows * cols, 40, 40, 3] with their (rows, cols) -> list of [rows * cols, text_hidden]"""
        H, m, pz = self.H, self.merge, self.patch
        xs, cls_pos, segs, ropes = [], [], [], []
        cls = (self.W("embeddings.class_embedding") + self.W("embeddings.cls_position_embedding")).astype(F32)
        Wp = self.W("embeddings.patch_embedding.weight"); E = self.W("embeddings.position_embedding.weight")
        for pv, (rows, cols) in images:
            nt = pv.shape[0]
            pat = pv.reshape(nt, m, pz, m, pz, 3).transpose(0, 1, 3, 2, 4, 5).reshape(nt * m * m, pz * pz * 3)
            pe = (pat.astype(F32) @ Wp.T).astype(F32)
            idx, wts, rp = self.positions(rows, cols)
            pos = (E[idx] * wts[:, :, None]).sum(1).astype(F32)
            x = np.concatenate([cls[None, :], pe + pos], 0).astype(F32)
            xs.append(x); ropes.append(np.concatenate([np.zeros((1, 2), np.int64), rp + 1], 0)); segs.append(x.shape[0])
        x = np.concatenate(xs, 0)
        x = layernorm(x, self.W("pre_layernorm.weight"), self.W("pre_layernorm.bias"), self.eps)
        cos, sin = self.rope(np.concatenate(ropes, 0))
        bounds = np.cumsum([0] + segs)
        for i in range(self.L):
            p = f"layers.{i}."
            hN = layernorm(x, self.W(p + "layernorm_before.weight"), self.W(p + "layernorm_before.bias"), self.eps)
            lin = lambda t, s: (t @ self.W(p + s + ".weight").T + self.W(p + s + ".bias")).astype(F32)
            q = lin(hN, "self_attn.q_proj").reshape(-1, self.nh, self.hd); k = lin(hN, "self_attn.k_proj").reshape(-1, self.nh, self.hd)
            v = lin(hN, "self_attn.v_proj").reshape(-1, self.nh, self.hd)
            def rot(t):
                t2 = t.reshape(*t.shape[:-1], -1, 2)
                return np.stack([-t2[..., 1], t2[..., 0]], -1).reshape(t.shape)
            q = (q * cos[:, None, :] + rot(q) * sin[:, None, :]).astype(F32); k = (k * cos[:, None, :] + rot(k) * sin[:, None, :]).astype(F32)
            o = np.empty_like(q)
            for a, b in zip(bounds[:-1], bounds[1:]):
                qs, ks, vs = q[a:b].transpose(1, 0, 2), k[a:b].transpose(1, 0, 2), v[a:b].transpose(1, 0, 2)
                s = (qs @ ks.transpose(0, 2, 1) * F32(self.hd ** -0.5)).astype(F32)
                s = s - s.max(-1, keepdims=True); e = np.exp(s); pr = (e / e.sum(-1, keepdims=True)).astype(F32)
                o[a:b] = (pr @ vs).transpose(1, 0, 2)
            att = lin(o.reshape(-1, H), "self_attn.out_proj")
            x = (x + self.W(p + "lambda_1") * att).astype(F32)
            h2 = layernorm(x, self.W(p + "layernorm_after.weight"), self.W(p + "layernorm_after.bias"), self.eps)
            mm = lin(gelu_exact(lin(h2, "mlp.fc1")), "mlp.fc2")
            x = (x + self.W(p + "lambda_2") * mm).astype(F32)
        outs = []
        for (a, b) in zip(bounds[:-1], bounds[1:]):
            ps = x[a + 1:b].reshape(-1, m * m * H)
            hh = gelu_exact((ps @ self.W("merger.linear_1.weight").T).astype(F32))
            outs.append((hh @ self.W("merger.linear_2.weight").T).astype(F32))
        return outs


def expand_image_tokens(ids, grids):
    """the template writes one 200054 placeholder per image: -> ids with rows * cols image tokens per image, and the row index
    (into the concatenated image vectors) of every image token (-1 elsewhere)"""
    out, rows = [], []; k = 0; base = 0
    for t in ids:
        if t == IMAGE_TOKEN:
            n = grids[k][0] * grids[k][1]
            out += [IMAGE_TOKEN] * n; rows += list(range(base, base + n)); base += n; k += 1
        else:
            out.append(int(t)); rows.append(-1)
    if k != len(grids):
        raise ValueError(f"{len(grids)} images but {k} image placeholders in the prompt")
    return out, rows
