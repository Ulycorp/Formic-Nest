"""Metal backend facts for doctor, Engine.plan() and /health (phase B, Apple Silicon).

The Metal backend serves the CUDA host code's CudaApi table (native/metal_backend.mm): `backend="metal"` = the GPU path on
macOS. Numeric contract A (docs/CRITERES_NUMERIQUES_R0V3.md addendum K, docs/CRITERES_INKLING.md addendum G): Metal logits =
CPU logits bit for bit; the GPU flushes subnormals, which neither graph produces (probe J2.0, H3 for F1, GM1 for Inkling).
"""
import ctypes, os, sys

CONTRACT = "A"
CONTRACT_EVIDENCE = ("results/J20_metal_conformance_M3.json (GPU = CPU FTZ on every op; normal domain identical), "
                     "results/H3_denorm_probe.json (F1: no subnormal), results/ink/GM1_ftz_M3.json (Inkling: FTZ = IEEE bit for bit)")
VARIANTS = dict(FMM_FW="F1X4 unit with divergence-free escapes (default 1)", FMM_SMALL="small-kernel load batching / parallel top-k (default 1)",
                FMM_DEC="FMA decode (default 0, slower on M3)")


def available():
    if sys.platform != "darwin":
        return False
    try:
        from . import native
        return bool(native.lib().fm_metal_available())
    except Exception:
        return False


def info():
    """{} off macOS / without the Metal backend; else device facts, contract, kernel variants and Metal-specific defaults"""
    try:
        return _info()
    except Exception as ex:                     # an older library without fm_metal_device_info, ...
        return dict(error=f"Metal info unavailable ({ex})") if available() else {}


def _info():
    if not available():
        return {}
    from . import native
    L = native.lib()
    f = L.fm_metal_device_info; f.argtypes = [ctypes.c_void_p, ctypes.c_int]; f.restype = ctypes.c_int
    b = (ctypes.c_double * 8)()
    if f(b, 8) < 0:
        return dict(error="no Metal device")
    nm = L.fm_metal_device; nm.restype = ctypes.c_char_p
    hs = L.fm_metal_msl_hash; hs.restype = ctypes.c_char_p
    env = {k: os.environ.get(k) for k in ("FORMIC_METAL_FW", "FORMIC_METAL_SMALL", "FORMIC_METAL_DEC", "FORMIC_METAL_STREAMS",
                                          "FORMIC_METAL_CB_SPLIT", "FORMIC_METAL_OCC_THREADS", "FORMIC_FW", "FORMIC_INK_MSG3") if os.environ.get(k)}
    return dict(device=(nm() or b"").decode(), apple_family=int(b[3]), metal4=bool(b[7]), gpu_cores=int(b[2]),
                recommended_working_set=b[0], allocated=b[1], max_threadgroup_memory=int(b[4]), max_buffer=b[5],
                unified_memory=bool(b[6]), contract=CONTRACT, contract_evidence=CONTRACT_EVIDENCE,
                msl_hash=(hs() or b"").decode(), variants=VARIANTS, env_overrides=env)


def selftest():
    """The matrix-unit paths of the reading compiled and checked against the CPU now (a few seconds): simdgroup matrices, grouped
    products on gathered rows, Metal 4 matmul2d (with its measured bf16 TFLOP/s), 8-bit products. {} off macOS."""
    if not available():
        return {}
    from . import native
    L = native.lib()
    try:
        f = L.fm_metal_selftest
    except AttributeError:
        return dict(error="engine core without fm_metal_selftest")
    f.argtypes = [ctypes.c_void_p, ctypes.c_int]; f.restype = ctypes.c_int
    b = (ctypes.c_int * 9)()
    if f(b, 9) < 0:
        return dict(error="no Metal device")
    st = lambda v: "passed" if v > 0 else ("failed or switched off" if v < 0 else "not tried")
    return dict(simdgroup_matrices=st(b[0]), grouped=st(b[1]), matmul2d="passed" if b[2] > 0 else "unavailable (needs macOS 26 and an Apple GPU that has it)",
                matmul2d_tflops=b[6] / 10.0, int8_products=bool(b[8]), dense_attention=bool(b[7]))


def machine():
    """What tells one Mac from another for formic tune and the load log: chip, GPU cores, memory, the GPU's share of it
    (recommendedMaxWorkingSetSize), Apple GPU family, Metal 4, macOS version. {} off macOS."""
    i = info()
    if not i or "error" in i:
        return {}
    import platform, subprocess
    try:
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout.strip() or 0)
    except Exception:
        mem = 0
    return dict(chip=i["device"], gpu_cores=i["gpu_cores"], memory_gb=round(mem / 1e9, 1), gpu_working_set_gb=round(i["recommended_working_set"] / 1e9, 1),
                apple_family=i["apple_family"], metal4=i["metal4"], macos=platform.mac_ver()[0])


def describe(i=None):
    i = info() if i is None else i
    if not i:
        return "Metal : indisponible"
    if "error" in i:
        return "Metal : " + i["error"]
    return (f"{i['device']} (Apple family {i['apple_family']}{', Metal 4' if i['metal4'] else ''}), {i['gpu_cores']} GPU cores, "
            f"recommended working set {i['recommended_working_set'] / 1e9:.2f} GB, threadgroup memory {i['max_threadgroup_memory'] // 1024} KB; "
            f"numeric contract {i['contract']} (Metal = CPU bit for bit); MSL kernels {i['msl_hash']}")
