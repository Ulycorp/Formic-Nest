"""Vision input path of F1 (Qwen3.5 / Qwen3-VL style): image loading, the Qwen2-VL image processor algorithm with the
package's aux.preprocessor_config.json, patch layout, placeholder expansion and multimodal (mRoPE) positions.

Fidelity notes: smart_resize, rescale/normalise and the patch layout follow the processor exactly; the bicubic resize uses
PIL (the transformers *fast* processor uses torchvision's antialiased bicubic): the resized pixels can differ by a few
units on some pixels. Pixel values are rounded to BF16 like `pixel_values.type(visual.dtype)`. The resolution is never
reduced silently: min/max pixels come from the package config unless the caller passes an explicit max_pixels."""
import base64, hashlib, io, json, math, os
import numpy as np


def load_image(src):
    from PIL import Image
    if hasattr(src, "convert"):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(src))
    elif isinstance(src, str) and src.startswith("data:"):
        img = Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1])))
    elif isinstance(src, str) and os.path.exists(src):
        img = Image.open(src)
    else:
        raise ValueError(f"cannot load image {str(src)[:80]!r} (local path, data: URL, bytes or PIL image; no network access)")
    return img.convert("RGB")


def smart_resize(height, width, factor, min_pixels, max_pixels):
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def bf16(x):
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


class ImageProcessor:
    def __init__(self, pkg):
        c = json.load(open(os.path.join(pkg, "aux.preprocessor_config.json"), encoding="utf-8"))
        self.patch = c["patch_size"]; self.tps = c["temporal_patch_size"]; self.merge = c["merge_size"]
        self.mean = np.array(c["image_mean"], np.float32); self.std = np.array(c["image_std"], np.float32)
        self.min_pixels = c["size"]["shortest_edge"]; self.max_pixels = c["size"]["longest_edge"]

    def __call__(self, img, max_pixels=None):
        """-> (patches [N, C*T*P*P] float32 (bf16 values), grid (t, h, w) in patches)."""
        from PIL import Image
        img = load_image(img)
        W, H = img.size
        factor = self.patch * self.merge
        h, w = smart_resize(H, W, factor, self.min_pixels, max_pixels or self.max_pixels)
        if (w, h) != (W, H):
            img = img.resize((w, h), Image.BICUBIC)
        x = np.asarray(img, np.float32) / 255.0                       # (h, w, 3)
        x = (x - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))                                # (C, h, w)
        frames = np.stack([x] * self.tps, 0)                          # an image is repeated to the temporal patch size
        C = 3; gt, gh, gw = 1, h // self.patch, w // self.patch; P, m = self.patch, self.merge
        p = frames.reshape(gt, self.tps, C, gh // m, m, P, gw // m, m, P)
        p = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)                    # (t, h/m, w/m, m, m, C, T, P, P)
        flat = p.reshape(gt * gh * gw, C * self.tps * P * P)
        return bf16(np.ascontiguousarray(flat)), (gt, gh, gw)


def image_key(img):
    """Stable identity of an image (for prefix reuse across turns and the feature cache)."""
    im = load_image(img)
    return hashlib.sha256(im.tobytes() + str(im.size).encode()).hexdigest()[:16]


def mm_positions(token_types, grids, merge):
    """get_rope_index of the Qwen3.5 model for one sequence: token_types 0 = text, 1 = image token; grids = (t, h, w)
    per image in patches. -> pos3 [n, 3] (t, h, w) int32 and rope_delta = max position + 1 - n."""
    n = len(token_types); pos = np.zeros((n, 3), np.int32); cur = 0; i = 0; gi = 0
    while i < n:
        j = i
        while j < n and token_types[j] == token_types[i]:
            j += 1
        if token_types[i] == 0:
            pos[i:j] = (np.arange(j - i) + cur)[:, None]; cur += j - i
        else:
            t, h, w = grids[gi]; gi += 1
            lh, lw = h // merge, w // merge
            T_, H_, W_ = np.meshgrid(np.arange(t), np.arange(lh) + cur, np.arange(lw) + cur, indexing="ij")
            v = np.stack([T_.reshape(-1) + cur, H_.reshape(-1), W_.reshape(-1)], 1)
            if len(v) != j - i:
                raise ValueError("image placeholder count does not match the image grid")
            pos[i:j] = v; cur += max(h, w) // merge
        i = j
    delta = int(pos.max()) + 1 - n if n else 0
    return pos, delta
