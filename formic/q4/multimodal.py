"""Formic V2 (Qwen4) multimodal input: images, PDF documents and text documents in chat messages.

Accepted content parts (OpenAI chat format, plus a few common variants):
  {"type": "text", "text": ...}
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..." | local path, "detail": "low" | "high" | "auto"}}
  {"type": "image", "image": <data URL | path | bytes>} , {"type": "input_image", "image_url": ...}
  {"type": "file", "file": {"file_data": "data:application/pdf;base64,...", "filename": "x.pdf"}}   (OpenAI)
  {"type": "input_file", "file_data": ..., "filename": ...}, {"type": "document", "source": {"type": "base64", "media_type": ..., "data": ...}}
Images go through the vision tower of the package. A PDF gives the text of each page; a page with (almost) no text -- a scan,
a figure -- is rendered and read as an image. Text documents (txt, md, csv, json, xml, html, code...) and Word files (.docx)
give their text. Remote URLs are not fetched: the client sends the data (data: URL / base64).

The image processor is the Qwen2-VL algorithm with the package's preprocessor_config.json (patch 16, merge 2, mean / std 0.5),
as formic/vision.py for F1; the number of pixels is capped (`detail`, or the server's limit), since the package allows 16 M
pixels (16 384 visual tokens) per image.
"""
import base64, binascii, hashlib, io, json, math, os, re, zipfile
from collections import OrderedDict
import numpy as np

from ..vision import smart_resize, bf16

# pixels of an image by `detail` (the visual tokens are pixels / 1024: 32 x 32 pixels per token)
DETAIL_PIXELS = {"low": 256 * 1024, "auto": 1024 * 1024, "high": 4096 * 1024}
PDF_RENDER_DPI = 110             # scanned pages: rendered at this resolution, then resized by the processor
PDF_MIN_CHARS = 40               # a page with less text than this is read as an image
PDF_MAX_IMAGE_PAGES = 16         # at most this many pages of a document read as images (the others: their text only)
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/x-yaml", "application/yaml", "application/javascript",
              "application/x-python", "application/csv", "application/x-sh", "application/sql", "application/toml")
TEXT_EXT = (".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".html", ".htm", ".yaml", ".yml", ".toml", ".ini",
            ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".sh", ".sql", ".log",
            ".css", ".scss", ".tex", ".rst", ".kt", ".swift", ".m", ".r", ".lua", ".pl", ".bat", ".ps1", ".cfg", ".conf", ".env")


class InputError(ValueError):
    """a content part the engine cannot read (reported to the client as a bad request)"""


# ------------------------------------------------------------------------------------------------ sources
def _decode_data(src, what):
    """data: URL / base64 string / bytes / local path -> (bytes, media type or None)"""
    if isinstance(src, (bytes, bytearray)):
        return bytes(src), None
    if not isinstance(src, str) or not src:
        raise InputError(f"{what}: empty or unsupported source")
    if src.startswith("data:"):
        head, _, body = src.partition(",")
        mt = head[5:].split(";")[0] or None
        try:
            return (base64.b64decode(body, validate=False) if ";base64" in head else body.encode("utf-8")), mt
        except (binascii.Error, ValueError):
            raise InputError(f"{what}: invalid base64 data")
    if src.startswith(("http://", "https://")):
        raise InputError(f"{what}: remote URLs are not fetched by the engine; send the content as a data: URL (base64)")
    if os.path.exists(src):
        return open(src, "rb").read(), None
    try:                                                        # a bare base64 string
        return base64.b64decode(src, validate=True), None
    except (binascii.Error, ValueError):
        raise InputError(f"{what}: not a data: URL, base64 data or an existing local path")


def _sniff(data, media_type=None, filename=None):
    """kind of a document: 'pdf' | 'image' | 'docx' | 'text'"""
    fn = (filename or "").lower()
    if data[:5] == b"%PDF-" or (media_type or "").endswith("/pdf") or fn.endswith(".pdf"):
        return "pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff" or data[:6] in (b"GIF87a", b"GIF89a") or data[:4] == b"RIFF" and data[8:12] == b"WEBP" \
            or data[:2] == b"BM" or (media_type or "").startswith("image/"):
        return "image"
    if data[:2] == b"PK" and (fn.endswith(".docx") or "wordprocessingml" in (media_type or "") or _zip_has(data, "word/document.xml")):
        return "docx"
    if (media_type or "").startswith(TEXT_TYPES) or fn.endswith(TEXT_EXT):
        return "text"
    try:
        data[:65536].decode("utf-8"); return "text"
    except UnicodeDecodeError:
        pass
    raise InputError(f"document {filename or ''}: unsupported format ({media_type or 'unknown type'}): PDF, images, text files and .docx are read")


def _zip_has(data, name):
    try:
        return name in zipfile.ZipFile(io.BytesIO(data)).namelist()
    except zipfile.BadZipFile:
        return False


def load_image(data):
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data)); img.load()
    except Exception as ex:
        raise InputError(f"image: cannot decode it ({ex})")
    if img.mode in ("RGBA", "LA", "P"):                          # transparency on white, as a viewer shows it
        img = img.convert("RGBA"); bg = Image.new("RGBA", img.size, (255, 255, 255, 255)); bg.alpha_composite(img); img = bg
    return img.convert("RGB")


# ------------------------------------------------------------------------------------------------ documents -> parts
def docx_text(data):
    try:
        z = zipfile.ZipFile(io.BytesIO(data)); xml = z.read("word/document.xml").decode("utf-8", "replace")
    except (zipfile.BadZipFile, KeyError) as ex:
        raise InputError(f"Word document: cannot read it ({ex})")
    out = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        para = re.sub(r"<w:tab/>", "\t", para); para = re.sub(r"<w:br/>", "\n", para)
        out.append("".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", para, re.S)))
    import html
    return html.unescape("\n".join(out)).strip()


def pdf_parts(data, filename=None, max_image_pages=PDF_MAX_IMAGE_PAGES):
    """-> content parts: per page its text; a page without text is rendered and given as an image"""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise InputError("PDF documents need the pypdfium2 package on the server (pip install pypdfium2)")
    try:
        doc = pdfium.PdfDocument(data)
    except Exception as ex:
        raise InputError(f"PDF {filename or ''}: cannot open it ({ex})")
    name = filename or "document.pdf"; n = len(doc); parts = []; images = 0
    parts.append(dict(type="text", text=f"[Document: {name}, {n} page{'s' if n > 1 else ''}]\n"))
    for i in range(n):
        page = doc[i]
        try:
            tp = page.get_textpage(); txt = tp.get_text_range() or ""; tp.close()
        except Exception:
            txt = ""
        txt = txt.replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(txt) >= PDF_MIN_CHARS:
            parts.append(dict(type="text", text=f"[Page {i + 1}]\n{txt}\n"))
        elif images < max_image_pages:
            bmp = page.render(scale=PDF_RENDER_DPI / 72.0); img = bmp.to_pil().convert("RGB"); images += 1
            buf = io.BytesIO(); img.save(buf, format="PNG")
            parts.append(dict(type="text", text=f"[Page {i + 1} (image)]\n"))
            parts.append(dict(type="image", image=buf.getvalue(), detail="auto"))
            if txt:
                parts.append(dict(type="text", text=txt + "\n"))
        else:
            parts.append(dict(type="text", text=f"[Page {i + 1}: no text, not read (more than {max_image_pages} pages as images)]\n" + (txt + "\n" if txt else "")))
        page.close()
    doc.close()
    parts.append(dict(type="text", text=f"[End of document: {name}]\n"))
    return parts


def _file_source(part):
    """(data source, media type, filename) of a file / document part"""
    t = part.get("type")
    if t == "file":
        f = part.get("file") or {}
        if f.get("file_id"):
            raise InputError("file_id: uploaded files are not kept by the engine; send the content (file_data, base64)")
        return f.get("file_data"), None, f.get("filename")
    if t == "input_file":
        return part.get("file_data") or part.get("file_url"), None, part.get("filename")
    if t == "document":
        s = part.get("source") or {}
        if s.get("type") == "text":
            return (s.get("data") or "").encode("utf-8"), "text/plain", part.get("title")
        if s.get("type") == "url":
            return s.get("url"), s.get("media_type"), part.get("title")
        return s.get("data"), s.get("media_type"), part.get("title")
    return None, None, None


def expand_documents(messages):
    """messages -> the same messages with every file / document part replaced by text and image parts (images stay as they
    are). Returns (messages, number of documents read)."""
    out = []; ndoc = 0
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            out.append(m); continue
        parts = []
        for p in c:
            if not isinstance(p, dict) or p.get("type") not in ("file", "input_file", "document"):
                parts.append(p); continue
            src, mt, fn = _file_source(p)
            data, mt2 = _decode_data(src, f"document {fn or ''}".strip())
            kind = _sniff(data, mt or mt2, fn); ndoc += 1
            if kind == "pdf":
                parts += pdf_parts(data, fn)
            elif kind == "image":
                parts.append(dict(type="image", image=data, detail="auto"))
            elif kind == "docx":
                parts.append(dict(type="text", text=f"[Document: {fn or 'document.docx'}]\n{docx_text(data)}\n[End of document]\n"))
            else:
                parts.append(dict(type="text", text=f"[Document: {fn or 'document'}]\n{data.decode('utf-8', 'replace')}\n[End of document]\n"))
        # consecutive text parts are joined: the template writes them one after the other anyway
        merged = []
        for p in parts:
            if isinstance(p, dict) and p.get("type") == "text" and merged and isinstance(merged[-1], dict) and merged[-1].get("type") == "text":
                merged[-1] = dict(type="text", text=merged[-1]["text"] + p["text"])
            else:
                merged.append(p)
        out.append(dict(m, content=merged))
    return out, ndoc


def _image_source(part):
    t = part.get("type")
    if t == "image_url":
        u = part.get("image_url"); u = u.get("url") if isinstance(u, dict) else u
        d = (part.get("image_url") or {}).get("detail") if isinstance(part.get("image_url"), dict) else None
        return u, d
    if t == "input_image":
        u = part.get("image_url"); u = u.get("url") if isinstance(u, dict) else u
        return u or part.get("file_data"), part.get("detail")
    if t == "image":
        src = part.get("image") or part.get("url") or part.get("path") or part.get("base64")
        if isinstance(part.get("source"), dict):                 # {"type": "image", "source": {"type": "base64", "data": ...}}
            s = part["source"]; src = s.get("data") if s.get("type") == "base64" else s.get("url")
            if s.get("type") == "base64" and s.get("media_type"):
                src = f"data:{s['media_type']};base64,{src}"
        return src, part.get("detail")
    return None, None


# ------------------------------------------------------------------------------------------------ processor
class ImageProcessor:
    """Qwen2-VL image processor with the package's preprocessor_config.json (annexes/modele)"""

    def __init__(self, model_dir, max_pixels=None):
        c = json.load(open(os.path.join(model_dir, "preprocessor_config.json"), encoding="utf-8"))
        self.patch = c["patch_size"]; self.tps = c["temporal_patch_size"]; self.merge = c["merge_size"]
        self.mean = np.array(c["image_mean"], np.float32); self.std = np.array(c["image_std"], np.float32)
        self.min_pixels = c["size"]["shortest_edge"]; self.max_pixels_pkg = c["size"]["longest_edge"]
        self.max_pixels = min(self.max_pixels_pkg, int(max_pixels or DETAIL_PIXELS["auto"]))

    def __call__(self, img, max_pixels=None):
        """PIL image -> (patches [N, 3 * T * P * P] float32 (bf16 values), grid (t, h, w) in patches)"""
        from PIL import Image
        W, H = img.size; factor = self.patch * self.merge
        h, w = smart_resize(H, W, factor, self.min_pixels, min(self.max_pixels_pkg, int(max_pixels or self.max_pixels)))
        if (w, h) != (W, H):
            img = img.resize((w, h), Image.BICUBIC)
        x = (np.asarray(img, np.float32) / 255.0 - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1)); frames = np.stack([x] * self.tps, 0)
        C = 3; gt, gh, gw = 1, h // self.patch, w // self.patch; P, m = self.patch, self.merge
        p = frames.reshape(gt, self.tps, C, gh // m, m, P, gw // m, m, P).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return bf16(np.ascontiguousarray(p.reshape(gt * gh * gw, C * self.tps * P * P))), (gt, gh, gw)


def mm_positions(types, grids, merge):
    """get_rope_index of Qwen4 for one sequence: types 0 = text token, 1 = image token; grids (t, h, w) in patches per image.
    -> pos3 [n, 3] int32 and rope delta (max position + 1 - n)"""
    n = len(types); pos = np.zeros((n, 3), np.int32); cur = 0; i = 0; gi = 0
    while i < n:
        j = i
        while j < n and types[j] == types[i]:
            j += 1
        if types[i] == 0:
            pos[i:j] = (np.arange(j - i) + cur)[:, None]; cur += j - i
        else:
            k = i
            while k < j:                                         # consecutive images (no token between them) split by their sizes
                t, h, w = grids[gi]; gi += 1; lh, lw = h // merge, w // merge; cnt = t * lh * lw
                T_, H_, W_ = np.meshgrid(np.arange(t), np.arange(lh) + cur, np.arange(lw) + cur, indexing="ij")
                if k + cnt > j:
                    raise InputError("image placeholders do not match the image grids")
                pos[k:k + cnt] = np.stack([T_.reshape(-1) + cur, H_.reshape(-1), W_.reshape(-1)], 1); cur += max(h, w) // merge; k += cnt
        i = j
    return pos, (int(pos.max()) + 1 - n if n else 0)


class Prompt:
    """A rendered multimodal prompt: ids (image pads expanded), keys (ids, with every image pad replaced by a negative value
    that identifies the image and the place in it: two prompts with the same keys see the same images), pos3 / rdelta (None
    for a text-only prompt), and the images (key, processed patches, grid, pad range)."""

    def __init__(self, ids, keys, pos3=None, rdelta=0, images=()):
        self.ids, self.keys, self.pos3, self.rdelta, self.images = ids, keys, pos3, rdelta, list(images)

    @property
    def multimodal(self): return bool(self.images)


class Multimodal:
    """Turns chat messages with images / documents into a Prompt, and arms a state with the visual features of the positions
    it is about to read (the vision tower runs only for the images in that part; an LRU keeps recent features)."""

    def __init__(self, model, tok, model_dir, max_pixels=None, cache_images=32, log=None):
        self.m, self.tok = model, tok; self.proc = ImageProcessor(model_dir, max_pixels); self.log = log or (lambda *a: None)
        self.cache = OrderedDict(); self.cache_images = int(cache_images); self.vision_s = 0.0; self.vision_tokens = 0
        import threading
        self.lock = threading.Lock()

    def has_media(self, messages):
        for m in messages or []:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") not in (None, "text") for p in c):
                return True
        return False

    def render(self, messages, tools=None, **kw):
        """messages -> Prompt (documents expanded, images processed, placeholders expanded, 3D positions)"""
        messages, _ = expand_documents(messages)
        imgs = []; msgs = []
        for m in messages:
            c = m.get("content") if isinstance(m, dict) else None
            if not isinstance(c, list):
                msgs.append(m); continue
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image"):
                    src, detail = _image_source(p)
                    data, _ = _decode_data(src, "image")
                    img = load_image(data); key = hashlib.sha256(img.tobytes() + str(img.size).encode()).hexdigest()[:16]
                    mp = DETAIL_PIXELS.get(str(detail or "auto").lower(), self.proc.max_pixels) if detail else None
                    mp = min(mp, self.proc.max_pixels_pkg) if mp else self.proc.max_pixels
                    imgs.append((img, key, mp)); parts.append(dict(type="image"))
                elif isinstance(p, dict) and p.get("type") in ("video", "video_url", "input_audio", "audio", "audio_url"):
                    raise InputError(f"{p.get('type')}: only images, PDF and text documents are read")
                else:
                    parts.append(p)
            msgs.append(dict(m, content=parts))
        enc = self.tok.chat; old = enc.media_placeholders; enc.media_placeholders = True
        try:
            ids = self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, **kw)
        finally:
            enc.media_placeholders = old
        if not imgs:
            return Prompt(ids, list(ids))
        pad = self.tok.image_pad; merge = self.proc.merge
        out, keys, types, images = [], [], [], []; it = iter(imgs)
        for t in ids:
            if t != pad:
                out.append(t); keys.append(t); types.append(0); continue
            img, key, mp = next(it)
            patches, grid = self.proc(img, mp); n = grid[0] * (grid[1] // merge) * (grid[2] // merge)
            h = int(key[:8], 16)
            images.append(dict(key=f"{key}:{mp}", patches=patches, grid=grid, start=len(out), n=n))
            out += [pad] * n; keys += [-(1 + (h * 131071 + q) % (2 ** 31 - 2)) for q in range(n)]; types += [1] * n
        if next(it, None) is not None:
            raise InputError("image placeholders and images do not match")
        pos3, rdelta = mm_positions(types, [im["grid"] for im in images], merge)
        return Prompt(out, keys, pos3, rdelta, images)

    def cached(self, im):
        """whether the features of an image are at hand"""
        if "f" in im: return True
        with self.lock:
            f = self.cache.get(im["key"])
            if f is None: return False
            self.cache.move_to_end(im["key"]); im["f"] = f; return True

    def features(self, im, gpu=None):
        """the visual tokens of an image (kept for the next requests). gpu: Q4Model.vision_forward"""
        if self.cached(im): return im["f"]
        import time
        t0 = time.perf_counter(); f = self.m.vision_forward(im["patches"], [im["grid"]], gpu); im["f"] = f
        with self.lock:
            self.vision_s += time.perf_counter() - t0; self.vision_tokens += f.shape[0]; self.cache[im["key"]] = f
            while len(self.cache) > self.cache_images: self.cache.popitem(last=False)
        return f

    def arm(self, S, prompt, p0):
        """the state will read prompt.ids[p0:]: its 3D positions and the features of the images in that part"""
        if not prompt.multimodal:
            return 0
        n = len(prompt.ids) - p0; fidx = np.full(n, -1, np.int32); rows = []; nrow = 0
        for im in prompt.images:
            a, b = im["start"], im["start"] + im["n"]
            if b <= p0:
                continue                                          # already in the state
            if a < p0:
                raise InputError("internal: the reused prefix ends inside an image")
            f = self.features(im); rows.append(f); fidx[a - p0:b - p0] = np.arange(nrow, nrow + im["n"]); nrow += im["n"]
        feats = np.concatenate(rows, 0) if rows else None
        S.mm_arm(p0, prompt.pos3[p0:], fidx, feats, prompt.rdelta)
        return nrow
