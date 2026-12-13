"""Oracle V7: imports the UNMODIFIED V7 codec `formic_v7/codec/fcodec.py`.

fcodec.py compiles fe8c.c with gcc into `_fe8c_<sha1[:12]>.so` next to itself. On Windows we instead build the same,
unmodified fe8c.c with MSVC (native/build.bat -> build/fe8c_v7_<tag>.dll) and, only while fcodec is being imported,
redirect its ctypes.CDLL("<...>/_fe8c_<tag>.so") call to that DLL. The tag is checked: if fe8c.c changed, nothing loads.
Nothing is written into the V7 directory.
"""
import ctypes, hashlib, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
def _codec_dir():
    """$FORMIC_V7_CODEC, else the copy shipped with the engine (formic/_codec), else the development tree."""
    env = os.environ.get("FORMIC_V7_CODEC")
    if env: return env
    own = os.path.join(HERE, "_codec")
    if os.path.exists(os.path.join(own, "fcodec.py")): return own
    return os.path.join(os.path.dirname(ROOT), "LUMEN_Q1_V3.1", "formic_v7", "codec")


V7_CODEC = _codec_dir()
# Reference sha256 of the V7 sources this oracle was validated against (journal, session 1).
EXPECTED = {
    "fcodec.py": None,   # filled by tools/pin_oracle.py; None = report only
    "fe8c.c": None,
}
_mod = None


def source_digests():
    out = {}
    for f in ("fcodec.py", "fe8c.c"):
        out[f] = hashlib.sha256(open(os.path.join(V7_CODEC, f), "rb").read()).hexdigest()
    return out


def load():
    global _mod
    if _mod is not None:
        return _mod
    if sys.platform != "win32":       # Linux/WSL: fcodec.py compiles fe8c.c with gcc itself (untested path here)
        spec = importlib.util.spec_from_file_location("fcodec_v7", os.path.join(V7_CODEC, "fcodec.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); _mod = mod
        return mod
    src = open(os.path.join(V7_CODEC, "fe8c.c"), "rb").read()
    tag = hashlib.sha1(src).hexdigest()[:12]
    dll = os.path.join(ROOT, "build", f"fe8c_v7_{tag}.dll")
    if not os.path.exists(dll): dll = os.path.join(V7_CODEC, f"fe8c_v7_{tag}.dll")      # the one shipped with the engine
    if not os.path.exists(dll):
        raise FileNotFoundError(f"oracle DLL {dll} missing: run native\\build.bat (it compiles the unmodified V7 fe8c.c)")
    real_cdll = ctypes.CDLL
    so_name = f"_fe8c_{tag}.so"

    def cdll(path, *a, **k):
        if os.path.basename(str(path)) == so_name:
            return real_cdll(dll, *a, **k)
        return real_cdll(path, *a, **k)

    import os.path as osp
    real_exists = osp.exists

    def exists(p):
        if os.path.basename(str(p)) == so_name:
            return True          # never let fcodec try to run gcc / write into the V7 directory
        return real_exists(p)

    spec = importlib.util.spec_from_file_location("fcodec_v7", os.path.join(V7_CODEC, "fcodec.py"))
    mod = importlib.util.module_from_spec(spec)
    ctypes.CDLL = cdll; osp.exists = exists
    try:
        spec.loader.exec_module(mod)
    finally:
        ctypes.CDLL = real_cdll; osp.exists = real_exists
    _mod = mod
    return mod


def canonical_bf16_bits(blob):
    """V7 reference weights for one .fe8 blob, as uint16 BF16 bit patterns (numpy), exactly as load_package produced them:
    float32(U) * (float32(step)/2) [/ float32(col_scale)] then round-to-nearest-even to BF16 (torch .to(bfloat16))."""
    import numpy as np
    fc = load()
    U, steps, extra = fc.decode_matrix(blob)
    W = U.astype(np.float32) * (steps.astype(np.float32)[:, None] / 2.0)
    if extra and "col_scale" in extra:
        W = W / extra["col_scale"].astype(np.float32)[None, :]
    return f32_to_bf16_bits(W), U, steps, extra


def f32_to_bf16_bits(W):
    """Round-to-nearest-even float32 -> bfloat16 bit patterns (same rule as torch for finite values; NaN kept quiet)."""
    import numpy as np
    b = np.ascontiguousarray(W, dtype=np.float32).view(np.uint32)
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    if nan.any():
        r[nan] = ((b[nan] >> 16) | 0x40).astype(np.uint16)
    return r
