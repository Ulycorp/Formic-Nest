"""ctypes binding to build/formic_core.dll (Windows) or build/libformic_core.so (Linux/WSL).

Python drives loading, tokenization and sampling; every projection, the GDN recurrence and attention run in the native
core (no Python inside a forward pass)."""
import ctypes, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class FmConfig(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in ("hidden", "inter", "n_layers", "vocab", "n_heads", "n_kv", "head_dim",
                                              "lin_nk", "lin_nv", "lin_dk", "lin_dv", "conv_k", "rot_dim")] + \
               [("eps", ctypes.c_float), ("rope_theta", ctypes.c_float), ("layer_is_attn", ctypes.c_int32 * 128)]


def text_config(pkg_dir):
    """Read aux.config.json; refuse anything that is not the expected Qwen3.5 text graph (no guessing)."""
    cfg = json.load(open(os.path.join(pkg_dir, "aux.config.json"), encoding="utf-8"))
    if cfg.get("model_type") != "qwen3_5":
        raise ValueError("unsupported model_type %r (this runtime implements qwen3_5 only)" % cfg.get("model_type"))
    t = cfg["text_config"]
    rp = t.get("rope_parameters", {})
    checks = {"hidden_act": "silu", "attn_output_gate": True, "attention_bias": False, "tie_word_embeddings": False,
              "mamba_ssm_dtype": "float32", "output_gate_type": "swish", "dtype": "bfloat16"}
    for k, v in checks.items():
        if t.get(k) != v:
            raise ValueError(f"text_config.{k} = {t.get(k)!r}, expected {v!r}: graph not supported by this runtime")
    if rp.get("rope_type", "default") != "default":
        raise ValueError("unsupported rope_type %r" % rp.get("rope_type"))
    head_dim = t["head_dim"]; prf = rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
    c = FmConfig()
    c.hidden = t["hidden_size"]; c.inter = t["intermediate_size"]; c.n_layers = t["num_hidden_layers"]; c.vocab = t["vocab_size"]
    c.n_heads = t["num_attention_heads"]; c.n_kv = t["num_key_value_heads"]; c.head_dim = head_dim
    c.lin_nk = t["linear_num_key_heads"]; c.lin_nv = t["linear_num_value_heads"]; c.lin_dk = t["linear_key_head_dim"]
    c.lin_dv = t["linear_value_head_dim"]; c.conv_k = t["linear_conv_kernel_dim"]; c.rot_dim = int(head_dim * prf)
    c.eps = t["rms_norm_eps"]; c.rope_theta = rp["rope_theta"]
    lt = t["layer_types"]
    if len(lt) != c.n_layers or any(x not in ("linear_attention", "full_attention") for x in lt):
        raise ValueError("unsupported layer_types")
    for i, x in enumerate(lt):
        c.layer_is_attn[i] = 1 if x == "full_attention" else 0
    return c, cfg


def lib_name():
    if sys.platform == "win32":
        return "formic_core.dll"
    return "libformic_core.dylib" if sys.platform == "darwin" else "libformic_core.so"


def _lib_path():
    exact = os.environ.get("FORMIC_NATIVE_LIB", "")      # full path (e.g. the scalar-emulation library of a test)
    if exact:
        if not os.path.exists(exact):
            raise FileNotFoundError(f"FORMIC_NATIVE_LIB={exact} not found")
        return exact
    name = lib_name()
    for d in (os.environ.get("FORMIC_NATIVE_DIR", ""), os.path.join(ROOT, "build"), HERE):
        p = os.path.join(d, name)
        if d and os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found: build it with native\\build.bat (Windows), native/build.sh (Linux) "
                            "or native/build_mac.sh (macOS)")


def simd_name():
    """SIMD layer of the loaded core: 'avx2', 'emul8-arm64' or 'emul8-scalar' ('avx2 (old core)' before addendum H1)."""
    L = lib()
    if not hasattr(L, "fm_simd"):
        return "avx2 (old core)"
    f = L.fm_simd
    f.restype = ctypes.c_char_p
    return f().decode()


_lib = None


def lib():
    global _lib
    from . import macos_blocked, MACOS_MESSAGE
    if macos_blocked():
        raise RuntimeError(MACOS_MESSAGE)
    if _lib is not None:
        return _lib
    L = ctypes.CDLL(_lib_path())
    vp, i32, i64, f32p = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)
    sig = {
        "fm_version": ([], ctypes.c_char_p), "fm_last_error": ([], ctypes.c_char_p),
        "fm_load": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(FmConfig), i32, i32, i32], vp),
        "fm_free": ([vp], None), "fm_cancel": ([vp, i32], None),
        "fm_info": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32), "fm_reset_stats": ([vp], None),
        "fm_matrix_count": ([vp], i32), "fm_matrix_name": ([vp, i32], ctypes.c_char_p), "fm_matrix_find": ([vp, ctypes.c_char_p], i32),
        "fm_matrix_info": ([vp, i32, ctypes.POINTER(ctypes.c_int64)], i32),
        "fm_matrix_decode": ([vp, i32, i32, i32, vp, vp, vp], i32),
        "fm_matrix_gemv": ([vp, i32, vp, i32, vp], i32),
        "fm_matrix_seqcheck": ([vp, i32, ctypes.POINTER(ctypes.c_uint64)], i32),
        "fm_matrix_crc": ([vp, i32], i32), "fm_bench_decode": ([vp, i32, i32], ctypes.c_double),
        "fm_state_new": ([vp, i32], vp), "fm_state_free": ([vp], None), "fm_state_reset": ([vp], None),
        "fm_state_pos": ([vp], i32), "fm_state_copy": ([vp, vp], i32), "fm_state_bytes": ([vp], ctypes.c_double),
        "fm_state_read": ([vp, i32, i32, vp, i64], i32),
        "fm_forward": ([vp, vp, vp, i32, vp, i32, vp, i32], i32),
        "fm_forward_spec": ([vp, vp, vp, i32, vp], i32), "fm_spec_commit": ([vp, vp, i32], i32),
        "fm_forward2": ([vp, vp, vp, i32, vp, i32, vp, i32, vp], i32), "fm_forward_spec2": ([vp, vp, vp, i32, vp, vp], i32),
        "fm_mtp_forward": ([vp, vp, vp, vp, i32, vp], i32), "fm_has_mtp": ([vp], i32),
        "fm_mtp_forward2": ([vp, vp, vp, vp, i32, vp, vp], i32),
        "fm_state_mtp_pos": ([vp], i32), "fm_state_set_mtp_pos": ([vp, i32], None),
        "fm_vision_forward": ([vp, vp, i32, vp, i32, i32, vp], i32), "fm_has_vision": ([vp], i32),
        "fm_forward_mm": ([vp, vp, vp, i32, vp, vp, vp, vp, i32, i32, vp], i32),
        "fm_state_set_rope_delta": ([vp, i32], None), "fm_state_rope_delta": ([vp], i32),
        "fm_set_decoder": ([i32, i32], None), "fm_set_fv_prefetch": ([i32], None), "fm_set_fv_kernel": ([i32], None), "fm_set_fv_diag": ([i32], None),
        "fm_fv_build": ([vp, i32, ctypes.c_char_p], i64), "fm_fv_attach": ([vp, ctypes.c_char_p, i32], i32),
        "fm_fv_detach": ([vp], None), "fm_fv_error": ([vp, i32], i32), "fm_fv_verify": ([vp, i32], i64),
        "fm_gpu_init": ([vp, ctypes.c_char_p, i32], i32),
        "fm_gpu_setup": ([vp, i32, ctypes.c_double, ctypes.c_double, ctypes.c_double], i32),
        "fm_gpu_enable": ([vp, i32], None), "fm_gpu_name": ([vp], ctypes.c_char_p),
        "fm_gpu_info": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32), "fm_gpu_error": ([vp, i32], i32),
        "fm_prof_level": ([vp, i32], None), "fm_prof_reset": ([vp], None),
        "fm_prof_get": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32),
        "fm_gpu_bench_matrix": ([vp, i32, i32, i32, ctypes.POINTER(ctypes.c_double)], i32),
        "fm_fk_build": ([vp, i32, i32, ctypes.c_char_p], i32), "fm_fk_attach": ([vp, ctypes.c_char_p], i32),
        "fm_fk_info": ([vp, i32, ctypes.POINTER(ctypes.c_int64)], i32),
        "fm_gpu_reserve": ([vp, ctypes.c_double], None), "fm_gpu_state_bytes": ([vp, i32], ctypes.c_double),
        "fm_graph_enable": ([vp, i32], None), "fm_graph_active": ([vp], i32),
        "fm_gpu_mem": ([vp, ctypes.POINTER(ctypes.c_double)], i32), "fm_gpu_place_mtp": ([vp, i32], None),
        "fm_fv3_build": ([vp, i32, ctypes.c_char_p], i64), "fm_fv3_attach": ([vp, ctypes.c_char_p], i32),
        "fm_fv3_verify": ([vp, i32], i64), "fm_fv3_info": ([vp, i32, ctypes.POINTER(ctypes.c_int64)], i64),
        "fm_draft_head_build": ([vp, vp, i32], i64), "fm_draft_head_rows": ([vp], i32), "fm_draft_head_ids": ([vp, vp], i32),
        "fm_draft_head_bytes": ([vp], i64), "fm_draft_head_free": ([vp], None),
        "fm_mtp_forward_draft": ([vp, vp, vp, vp, i32, vp, vp], i32),
        "fm_forward_tree": ([vp, vp, vp, vp, i32, vp, vp], i32), "fm_spec_commit_path": ([vp, vp, vp, i32], i32),
        "fm_gpu_set_f1x4": ([vp, ctypes.c_char_p], None),
        "fm_set_threads": ([vp, i32], i32),
        "fm_sel_words": ([], i32), "fm_sel_cap": ([], i32),
        "fm_forward_spec_sel": ([vp, vp, vp, i32, i32, vp, vp], i32),
        "fm_forward_tree_sel": ([vp, vp, vp, vp, i32, i32, vp, vp], i32),
        "fm_mtp_forward_sel": ([vp, vp, vp, vp, i32, i32, vp, vp, i32], i32),
        "fm_logits_fetch": ([vp, ctypes.c_uint64, i32, vp], i32), "fm_head_gen": ([vp], ctypes.c_uint64),
        "fm_embed_cache_stats": ([vp, ctypes.POINTER(ctypes.c_double)], None),
        "fm_gpu_set_exec": ([vp, i32, i32], i32),
        "fm_gpu_set_s7": ([vp, i32, i32, i32], i32),
        "fm_gpu_set_s8": ([vp, i32, i32, i32, i32, i32], i32),
        "fm_gpu_matrix_view": ([vp, i32], i32),
        "fm_gpu_bind": ([vp], i32),
        "fm_gpu_precapture": ([vp, vp, i32, i32, i32], i32),
        "fm_gpu_s8_stats": ([vp, vp], None),
        "fm_gpu_func_attr": ([vp, ctypes.c_char_p, vp], i32),
        # W0 / W2 (moteur final): API versions, logits processor (native/lp.inc)
        "fm_api_version": ([], i32), "fm_ink_api_version": ([], i32),
        "fm_lp_arm": ([vp, i32, i32, vp, vp, vp, vp, vp, ctypes.c_float, ctypes.c_float, ctypes.c_float, i32, vp], i32),
        "fm_lp_disarm": ([vp], None), "fm_lp_stats": ([vp, ctypes.POINTER(ctypes.c_double)], i32),
        "fm_lp_set_params": ([vp, vp], i32),
        "fm_batch": ([vp, i32, vp, vp, vp, vp, vp, vp], i32),
        # R1 paged KV
        "fm_batch2": ([vp, i32, vp, vp, vp, vp, vp, vp, vp, i32], i32),
        "fm_kv_pool": ([vp, i32], i32), "fm_kv_pool_info": ([vp, i32, ctypes.POINTER(ctypes.c_double)], i32),
        "fm_state_set_paged": ([vp, i32], i32), "fm_state_dev_bytes": ([vp, ctypes.POINTER(ctypes.c_int)], ctypes.c_double),
        "fm_fx_cache_stats": ([ctypes.POINTER(ctypes.c_double)], i32),          # W8: persisted F1X4 / FX8 views
        "fm_batch3": ([vp, i32, vp, vp, vp, vp, vp, vp, vp, i32, vp, vp, vp, vp], i32),     # R1 BM1: image rows in a batch
        "fm_batch_graph_set": ([vp, i32], i32), "fm_batch_graph_stats": ([vp, ctypes.POINTER(ctypes.c_int64)], None),   # R1 CG1
    }
    optional = {"fm_gpu_bind", "fm_api_version", "fm_ink_api_version", "fm_lp_arm", "fm_lp_disarm", "fm_lp_stats", "fm_lp_set_params", "fm_batch",
                "fm_kv_pool", "fm_kv_pool_info", "fm_state_set_paged", "fm_state_dev_bytes", "fm_batch2",
                "fm_fx_cache_stats", "fm_batch_graph_set", "fm_batch_graph_stats", "fm_batch3"}   # an older core still loads
    for name, (args, res) in sig.items():
        fn = getattr(L, name, None) if name in optional else getattr(L, name)
        if fn is None:
            continue
        fn.argtypes = args; fn.restype = res
    if L.fm_sel_cap() != SEL_CAP or L.fm_sel_words() != 2 * SEL_CAP + 8:
        raise RuntimeError("native selection layout differs from formic/native.py: rebuild the native core")
    _lib = L
    return L


def fx_cache_stats():
    """W8: F1X4 / FX8 views read from <cache>/fx1 (hits), built (builds), checked against a rebuild and found different"""
    a = (ctypes.c_double * 4)(); lib().fm_fx_cache_stats(a)
    return dict(hits=int(a[0]), builds=int(a[1]), checked=int(a[2]), differed=int(a[3]))


def _err():
    return lib().fm_last_error().decode("utf-8", "replace")


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p) if a is not None else None


INFO_KEYS = ["matrices", "fe8_bytes", "weights", "index_bytes", "index_seconds", "index_built", "index_loaded", "threads",
             "page_bytes", "t_linear", "t_other", "t_total", "weights_decoded", "n_forward", "n_tokens", "pages",
             "fv_attached", "fv_bytes"]


PROF_PHASES = ["forward", "embed", "norm_residual", "gdn_recurrence", "attention_core", "mlp_act", "state_backup",
               "spec_trace", "linears", "lin_enqueue", "lin_cpu", "lin_gpu_wait", "lm_head", "mtp", "spec_commit",
               "gpu_sync_wait", "select", "launch_host"]
PROF_KINDS = ["gdn_in", "gdn_out", "attn_qkv", "attn_o", "mlp_gate_up", "mlp_down", "lm_head", "mtp", "other"]
PROF_COUNTERS = ["run_linears", "launches", "syncs", "h2d_bytes", "d2h_bytes", "streamed_bytes", "n_forward", "n_tokens",
                 "graph_launches", "graph_captures"]


def metal_settle():
    """macOS / Metal: commit the residency set and request residency at the end of a placement (wiring the weights is part
    of the load, not of the first token). No-op elsewhere or with a library built without Metal."""
    if sys.platform != "darwin":
        return
    try:
        f = lib().fm_metal_settle
    except AttributeError:
        return
    f.restype = ctypes.c_int; f()


def cublas_path():
    """cuBLAS shared library (prompt reading by blocks): $FORMIC_CUBLAS, else the nvidia-cublas-cu12 wheel of this environment,
    else the system name. Without it the engine reads prompts with its own kernels (slower)."""
    if os.environ.get("FORMIC_CUBLAS"):
        return os.environ["FORMIC_CUBLAS"]
    import glob, site
    roots = list(site.getsitepackages()) + [os.path.join(sys.prefix, "Lib", "site-packages")]
    pats = (["nvidia/cublas/bin/cublas64_*.dll"] if sys.platform == "win32" else ["nvidia/cublas/lib/libcublas.so.*"])
    for r in roots:
        for p in pats:
            hits = sorted(h for h in glob.glob(os.path.join(r, p)) if "Lt" not in os.path.basename(h))
            if hits:
                return hits[0]
    return "cublas64_12.dll" if sys.platform == "win32" else "libcublas.so.12"


def nvrtc_path():
    """NVRTC shared library: $FORMIC_NVRTC, else the nvidia-cuda-nvrtc-cu12 wheel of this environment, else the system name."""
    if os.environ.get("FORMIC_NVRTC"):
        return os.environ["FORMIC_NVRTC"]
    import glob, site
    roots = list(site.getsitepackages()) + [os.path.join(sys.prefix, "Lib", "site-packages")]
    pats = (["nvidia/cuda_nvrtc/bin/nvrtc64_*_0.dll"] if sys.platform == "win32" else ["nvidia/cuda_nvrtc/lib/libnvrtc.so.*"])
    for r in roots:
        for p in pats:
            hits = sorted(h for h in glob.glob(os.path.join(r, p)) if ".alt." not in h)
            if hits:
                return hits[0]
    return "nvrtc64_120_0.dll" if sys.platform == "win32" else "libnvrtc.so.12"


class Model:
    def __init__(self, pkg_dir, cache_dir, threads=0, page_bytes=65536, check_crc=False, fastview=False, n_layers=None):
        self.pkg = pkg_dir
        self.cfg, self.config_json = text_config(pkg_dir)
        if n_layers:        # TESTS ONLY: truncated text graph (first n_layers layers; never a model to run for answers)
            self.cfg.n_layers = int(n_layers)
        os.makedirs(cache_dir, exist_ok=True)
        self.h = lib().fm_load(pkg_dir.encode("utf-8"), cache_dir.encode("utf-8"), ctypes.byref(self.cfg), int(threads),
                               int(page_bytes), 1 if check_crc else 0)
        if not self.h:
            raise RuntimeError("fm_load failed: " + _err())
        self.vocab = self.cfg.vocab; self.hidden = self.cfg.hidden; self.n_layers = self.cfg.n_layers
        self.fastview = 0
        if fastview:
            fvdir = os.path.join(cache_dir, "fv1"); rep = os.path.join(fvdir, "fv1_report.json")
            if os.path.exists(rep):
                verified = {k for k, v in json.load(open(rep)).items() if isinstance(v, dict) and v.get("verified") and v.get("format") == "FV2"}
                if not verified:
                    raise RuntimeError("the fast-view cache is from an older format or unverified: run `formic prepare` "
                                       "(or use --no-fastview)")
                # only attach files that passed the exhaustive verification
                self.fastview = self.fv_attach(fvdir)
                if self.fastview and len(verified) < self.fastview:
                    self.fv_detach(); self.fastview = 0
                    raise RuntimeError("fast-view files present that were not verified: run `formic prepare`")
                # FV2-K resume index (R0 v3): EXPERIMENTAL, opt-in with FORMIC_FK=1 (criteria Q2/Q3 failed on the registered
                # set with the segmented order; docs/CRITERES_NUMERIQUES_R0V3.md, addendum A). Default: unsegmented order.
                self.fk_attached = 0
                fkdir = os.path.join(cache_dir, "fk1")
                if (self.fastview and os.path.isdir(fkdir) and os.environ.get("FORMIC_FK") == "1"
                        and os.environ.get("FORMIC_NO_FK") != "1" and os.environ.get("FORMIC_GPU_KERNEL") != "v2"):
                    self.fk_attached = self.fk_attach(fkdir)
                # FV3 view (private tANS streams, kernel f3): EXPERIMENTAL, opt-in with FORMIC_FV3=1; only verified files
                self.fv3_attached = 0
                d3 = os.path.join(cache_dir, "fv3"); r3 = os.path.join(d3, "fv3_report.json")
                if self.fastview and os.environ.get("FORMIC_FV3") == "1" and os.path.exists(r3):
                    rep3 = json.load(open(r3))
                    if all(v.get("verified") for k, v in rep3.items() if not k.startswith("_")):
                        self.fv3_attached = self.fv3_attach(d3)

    def close(self):
        if getattr(self, "h", None):
            lib().fm_free(self.h); self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def info(self):
        buf = (ctypes.c_double * 18)(); lib().fm_info(self.h, buf, 18)
        return dict(zip(INFO_KEYS, list(buf)))

    def reset_stats(self):
        lib().fm_reset_stats(self.h)

    def set_threads(self, n):
        """resize the CPU worker pool (A4); never during a forward. -> new pool size"""
        return lib().fm_set_threads(self.h, int(n))

    def cancel(self, v=1):
        lib().fm_cancel(self.h, int(v))

    # -- lossless fast view (FV2 format; files keep the .fv1 extension and the fv1/ directory name)
    def fv_build(self, i, path):
        r = lib().fm_fv_build(self.h, i, path.encode("utf-8"))
        if r < 0:
            raise RuntimeError("fast-view build failed: " + _err())
        return r

    def fv_attach(self, directory, check_crc=False):
        r = lib().fm_fv_attach(self.h, directory.encode("utf-8"), 1 if check_crc else 0)
        if r < 0:
            raise RuntimeError("fast-view attach failed: " + _err())
        return r

    def fv_detach(self):
        lib().fm_fv_detach(self.h)

    def fv_verify(self, i):
        r = lib().fm_fv_verify(self.h, i)
        if r < 0:
            raise RuntimeError(_err())
        return r

    def fv_error(self, reset=True):
        return lib().fm_fv_error(self.h, 1 if reset else 0)

    # -- CUDA backend
    def gpu_init(self, device=0):
        if lib().fm_gpu_init(self.h, nvrtc_path().encode("utf-8"), int(device)) != 0:
            raise RuntimeError("CUDA backend unavailable: " + _err())
        return lib().fm_gpu_name(self.h).decode()

    def gpu_setup(self, mode, budget_bytes, fraction=1.0, stage_bytes=64 << 20):
        codes = {"off": 0, "gpu": 1, "hybrid": 2, "stream": 3}
        if lib().fm_gpu_setup(self.h, codes[mode], float(budget_bytes), float(fraction), float(stage_bytes)) != 0:
            raise RuntimeError("GPU placement failed: " + _err())
        metal_settle()

    def gpu_enable(self, on=True):
        lib().fm_gpu_enable(self.h, 1 if on else 0)

    def gpu_reserve(self, nbytes):
        """VRAM kept out of the weight placement (device states + graph arena); call before gpu_setup."""
        lib().fm_gpu_reserve(self.h, float(nbytes))

    def gpu_state_bytes(self, max_ctx):
        return lib().fm_gpu_state_bytes(self.h, int(max_ctx))

    def graph_enable(self, on=True):
        lib().fm_graph_enable(self.h, 1 if on else 0)

    @property
    def graph_active(self):
        return bool(lib().fm_graph_active(self.h))

    def gpu_mem(self):
        b = (ctypes.c_double * 7)()
        if lib().fm_gpu_mem(self.h, b) != 0:
            return None
        return dict(zip(["resident_weights_tables_index", "resume_index", "graph_arena", "attention_scratch", "split_k_partials",
                         "io_buffers", "stream_staging"], list(b)))

    def gpu_info(self):
        b = (ctypes.c_double * 18)(); lib().fm_gpu_info(self.h, b, 18)
        k = ["ready", "cc", "sms", "total", "free", "resident_bytes", "mode", "resident_full", "matrices", "t_gpu", "streamed_bytes", "resident_fraction",
             "tc", "tc_matrices", "f1x4_matrices", "f1x4_bytes",     # tc: 0 off, 1 FORMIC_TC=1 (all but lm_head / MTP), 2 FORMIC_TC=all
             "fx8_matrices", "fx8_bytes"]                            # A8: MTP block in FX8 (included in f1x4_*)
        d = dict(zip(k, list(b))); d["name"] = lib().fm_gpu_name(self.h).decode(); return d

    def gpu_set_f1x4(self, mode):
        """F1X4 selection for the next gpu_setup: None (back to FORMIC_F1X4), "" (off), "auto", "all", "only:sub1,sub2" """
        lib().fm_gpu_set_f1x4(self.h, None if mode is None else mode.encode())

    def gpu_error(self, reset=True):
        return lib().fm_gpu_error(self.h, 1 if reset else 0)

    # -- FV3 view (private tANS streams per row; GPU decode)
    def fv3_build(self, i, path):
        r = lib().fm_fv3_build(self.h, int(i), path.encode("utf-8"))
        if r < 0:
            raise RuntimeError("FV3 build failed: " + _err())
        return r

    def fv3_attach(self, directory):
        r = lib().fm_fv3_attach(self.h, directory.encode("utf-8"))
        if r < 0:
            raise RuntimeError("FV3 attach failed: " + _err())
        return r

    def fv3_verify(self, i):
        r = lib().fm_fv3_verify(self.h, int(i))
        if r < 0:
            raise RuntimeError(_err())
        return r

    def fv3_info(self, i):
        a = (ctypes.c_int64 * 3)()
        if lib().fm_fv3_info(self.h, int(i), a) != 0:
            return None
        return dict(data_bytes=a[0], file_bytes=a[1], has_esc=bool(a[2]))

    # -- FV2-K resume index (K segments; R0 v3)
    def fk_build(self, i, seg_cols, path=None):
        r = lib().fm_fk_build(self.h, int(i), int(seg_cols), (path or "").encode("utf-8"))
        if r < 0:
            raise RuntimeError("resume index build failed: " + _err())
        return r

    def fk_attach(self, directory):
        r = lib().fm_fk_attach(self.h, directory.encode("utf-8"))
        if r < 0:
            raise RuntimeError("resume index attach failed: " + _err())
        return r

    def fk_info(self, i):
        a = (ctypes.c_int64 * 5)()
        if lib().fm_fk_info(self.h, int(i), a) != 0:
            return None
        return dict(zip(["nseg", "seg_cols", "stride", "has_esc", "index_bytes"], list(a)))

    # -- profiling
    def prof_level(self, level):
        lib().fm_prof_level(self.h, int(level))

    def prof_reset(self):
        lib().fm_prof_reset(self.h)

    def prof_get(self):
        """-> dict: phases {name: s}, linears {class: {wall_s, gpu_s, calls, weights, bytes}}, counters."""
        buf = (ctypes.c_double * 256)(); n = lib().fm_prof_get(self.h, buf, 256); v = list(buf)[:n]
        out = dict(phases=dict(zip(PROF_PHASES, v[:len(PROF_PHASES)])), linears={})
        o = len(PROF_PHASES)
        for k in PROF_KINDS:
            out["linears"][k] = dict(zip(("wall_s", "gpu_s", "calls", "weights", "bytes"), v[o:o + 5])); o += 5
        out["counters"] = dict(zip(PROF_COUNTERS, v[o:o + len(PROF_COUNTERS)]))
        return out

    def gpu_bench_matrix(self, i, T=1, reps=10):
        b = (ctypes.c_double * 4)()
        if lib().fm_gpu_bench_matrix(self.h, int(i), int(T), int(reps), b) != 0:
            raise RuntimeError("GPU kernel bench failed: " + _err())
        return dict(ms=b[0], weights=b[1], bytes=b[2], temporary_upload=bool(b[3]))

    # -- matrices
    def matrix_names(self):
        return [lib().fm_matrix_name(self.h, i).decode() for i in range(lib().fm_matrix_count(self.h))]

    def matrix_id(self, name):
        i = lib().fm_matrix_find(self.h, name.encode())
        if i < 0:
            raise KeyError(name)
        return i

    def matrix_info(self, i):
        a = (ctypes.c_int64 * 7)(); lib().fm_matrix_info(self.h, i, a)
        return dict(zip(["m", "n", "mode", "rows_per_page", "npages", "stream_len", "file_size"], list(a)))

    def matrix_decode(self, i, r0, r1, codes=True, bf16=True, steps=True):
        inf = self.matrix_info(i); n = inf["n"]
        C = np.empty((r1 - r0, n), np.int32) if codes else None
        B = np.empty((r1 - r0, n), np.uint16) if bf16 else None
        S = np.empty((r1 - r0,), np.uint16) if steps else None
        rc = lib().fm_matrix_decode(self.h, i, r0, r1, _ptr(C), _ptr(B), _ptr(S))
        if rc != 0:
            raise RuntimeError("decode failed: " + _err())
        return C, B, S

    def matrix_gemv(self, i, X):
        X = np.ascontiguousarray(X, np.float32); T = X.shape[0]; inf = self.matrix_info(i)
        Y = np.empty((T, inf["m"]), np.float32)
        lib().fm_matrix_gemv(self.h, i, _ptr(X), T, _ptr(Y))
        return Y

    def matrix_seqcheck(self, i):
        h = ctypes.c_uint64()
        rc = lib().fm_matrix_seqcheck(self.h, i, ctypes.byref(h))
        if rc != 0:
            raise RuntimeError("sequential check failed: " + _err())
        return h.value

    def matrix_crc_ok(self, i):
        return lib().fm_matrix_crc(self.h, i) == 0

    def bench_decode(self, i, pages=64):
        return lib().fm_bench_decode(self.h, i, pages)

    # -- forward
    def new_state(self, max_ctx, paged=False):
        """paged (R1, GPU graph, after kv_pool): the KV rows of the state live in the shared page pool"""
        st = State(self, max_ctx)
        if paged and lib().fm_state_set_paged(st.h, 1) != 0:
            raise RuntimeError("fm_state_set_paged failed: " + _err())
        st.paged = bool(paged)
        return st

    def kv_pool(self, npages):
        """R1: (re)create the pool of 256-row KV pages of the attention slots (npages = 0 frees it)"""
        if lib().fm_kv_pool(self.h, int(npages)) != 0:
            raise RuntimeError("fm_kv_pool failed: " + _err())

    def kv_pool_info(self, max_ctx=0):
        a = (ctypes.c_double * 5)(); lib().fm_kv_pool_info(self.h, int(max_ctx), a)
        return dict(pages=int(a[0]), page_bytes=a[1], free=int(a[2]), bytes=a[3], state_fixed_bytes=a[4], page_rows=256)

    def forward(self, state, tokens, all_logits=False, want_logits=True, hidden_dump=False, chunk=64, final_hidden=False):
        """-> logits [1 or n, vocab]; with hidden_dump also the residual stream per layer; with final_hidden also the
        post-final-norm hidden states [n, hidden] (MTP input). Returns a tuple when extra outputs are requested."""
        tok = np.ascontiguousarray(tokens, np.int32); n = len(tok)
        logits = None
        if want_logits:
            logits = np.empty((n if all_logits else 1, self.vocab), np.float32)
        hd = np.empty((self.n_layers + 1, n, self.hidden), np.float32) if hidden_dump else None
        fh = np.empty((n, self.hidden), np.float32) if final_hidden else None
        rc = lib().fm_forward2(self.h, state.h, _ptr(tok), n, _ptr(logits), 1 if all_logits else 0, _ptr(hd), int(chunk), _ptr(fh))
        if rc == -2:
            raise Cancelled("generation cancelled; state restored to before this call")
        if rc != 0:
            raise RuntimeError("forward failed: " + _err())
        if hidden_dump and final_hidden:
            return logits, hd, fh
        if hidden_dump:
            return logits, hd
        if final_hidden:
            return logits, fh
        return logits

    def forward_spec(self, state, tokens, final_hidden=False):
        """Verification pass over 1..8 tokens: logits [n, vocab], bit-identical to n single-token forwards.
        The state holds the n tokens provisionally until spec_commit(state, r)."""
        tok = np.ascontiguousarray(tokens, np.int32); n = len(tok)
        logits = np.empty((n, self.vocab), np.float32)
        fh = np.empty((n, self.hidden), np.float32) if final_hidden else None
        rc = lib().fm_forward_spec2(self.h, state.h, _ptr(tok), n, _ptr(logits), _ptr(fh))
        if rc == -2:
            raise Cancelled("generation cancelled; state restored to before this call")
        if rc != 0:
            raise RuntimeError("speculative forward failed: " + _err())
        return (logits, fh) if final_hidden else logits

    @property
    def has_mtp(self):
        return bool(lib().fm_has_mtp(self.h))

    @property
    def has_vision(self):
        return bool(lib().fm_has_vision(self.h))

    def vision_forward(self, patches, grids, heads):
        """patches [N, 1536] (bf16 values), grids [(t, h, w)] -> merged visual tokens [N/4, hidden] (bf16 values)."""
        p = np.ascontiguousarray(patches, np.float32); g = np.ascontiguousarray(np.array(grids, np.int32).reshape(-1, 3))
        out = np.empty((p.shape[0] // 4, self.hidden), np.float32)
        rc = lib().fm_vision_forward(self.h, _ptr(p), p.shape[0], _ptr(g), g.shape[0], int(heads), _ptr(out))
        if rc == -2:
            raise Cancelled("vision encoding cancelled")
        if rc != 0:
            raise RuntimeError("vision forward failed: " + _err())
        return out

    def forward_mm(self, state, tokens, embeds, mask, pos3, chunk=64, final_hidden=False):
        """Forward with image embeddings (rows where mask != 0 replace the token embedding) and mRoPE positions pos3 [n, 3]."""
        tok = np.ascontiguousarray(tokens, np.int32); n = len(tok)
        emb = np.ascontiguousarray(embeds, np.float32).reshape(n, self.hidden); mk = np.ascontiguousarray(mask, np.uint8)
        p3 = np.ascontiguousarray(pos3, np.int32).reshape(n, 3)
        logits = np.empty((1, self.vocab), np.float32); fh = np.empty((n, self.hidden), np.float32) if final_hidden else None
        rc = lib().fm_forward_mm(self.h, state.h, _ptr(tok), n, _ptr(emb), _ptr(mk), _ptr(p3), _ptr(logits), 0, int(chunk), _ptr(fh))
        if rc == -2:
            raise Cancelled("generation cancelled; state restored to before this call")
        if rc != 0:
            raise RuntimeError("multimodal forward failed: " + _err())
        return (logits, fh) if final_hidden else logits

    def mtp_forward(self, state, next_tokens, hidden, want_logits=True, want_hidden=False):
        """MTP block over len(next_tokens) positions (target hidden h_p + following token x_{p+1}) -> draft logits of the last.
        want_hidden: also returns the MTP's post-norm hidden state of the last position (input of a chained next draft)."""
        tok = np.ascontiguousarray(next_tokens, np.int32); hid = np.ascontiguousarray(hidden, np.float32).reshape(len(tok), self.hidden)
        lg = np.empty((self.vocab,), np.float32) if want_logits else None
        hl = np.empty((self.hidden,), np.float32) if want_hidden else None
        if lib().fm_mtp_forward2(self.h, state.h, _ptr(tok), _ptr(hid), len(tok), _ptr(lg), _ptr(hl)) != 0:
            raise RuntimeError("MTP forward failed: " + _err())
        return (lg, hl) if want_hidden else lg

    def spec_commit(self, state, r):
        if lib().fm_spec_commit(self.h, state.h, int(r)) != 0:
            raise RuntimeError("spec commit failed: " + _err())

    # -- R0 v3 / 3090 (A1, A3): the same passes with the logit rows selected on the device (TopRow) instead of downloaded
    def _selbuf(self, rows):
        return np.empty((rows, SEL_CAP * 2 + 8), np.int32)

    def forward_spec_sel(self, state, tokens, K, final_hidden=False):
        """as forward_spec, but -> ([TopRow] * n, hidden or None); the logits are bit-identical (same pass, read only)"""
        tok = np.ascontiguousarray(tokens, np.int32); n = len(tok); buf = self._selbuf(n)
        fh = np.empty((n, self.hidden), np.float32) if final_hidden else None
        rc = lib().fm_forward_spec_sel(self.h, state.h, _ptr(tok), n, int(K), _ptr(buf), _ptr(fh))
        if rc == -2:
            raise Cancelled("generation cancelled; state restored to before this call")
        if rc != 0:
            raise RuntimeError("speculative forward (selection) failed: " + _err())
        return _sel_rows(self, buf, K, self.vocab), fh

    def forward_tree_sel(self, state, tokens, parents, K, final_hidden=False):
        tok = np.ascontiguousarray(tokens, np.int32); par = np.ascontiguousarray(parents, np.int32); n = len(tok); buf = self._selbuf(n)
        fh = np.empty((n, self.hidden), np.float32) if final_hidden else None
        rc = lib().fm_forward_tree_sel(self.h, state.h, _ptr(tok), _ptr(par), n, int(K), _ptr(buf), _ptr(fh))
        if rc == -2:
            raise Cancelled("generation cancelled; state restored to before this call")
        if rc != 0:
            raise RuntimeError("tree forward (selection) failed: " + _err())
        return _sel_rows(self, buf, K, self.vocab), fh

    def mtp_forward_sel(self, state, next_tokens, hidden, K, want_hidden=False, draft=False):
        """one MTP draft step with device selection -> (TopRow, hidden or None). hidden None = chained step (one token): the
        hidden input is the device output of the previous MTP step (never transferred). draft: the int4 draft lm_head
        (rows = its rows; map with draft_ids unless draft_identity)."""
        tok = np.ascontiguousarray(next_tokens, np.int32); n = len(tok)
        hid = None if hidden is None else np.ascontiguousarray(hidden, np.float32).reshape(n, self.hidden)
        hl = np.empty((self.hidden,), np.float32) if want_hidden else None
        buf = self._selbuf(1)
        if lib().fm_mtp_forward_sel(self.h, state.h, _ptr(tok), _ptr(hid), n, int(K), _ptr(buf), _ptr(hl), 1 if draft else 0) != 0:
            raise RuntimeError("MTP forward (selection) failed: " + _err())
        rows = len(self.draft_ids) if draft else self.vocab
        return _sel_rows(self, buf, K, rows)[0], hl

    def gpu_set_exec(self, graphs=None, single=None):
        """A2 switches (None = unchanged): CUDA graphs of single-chunk passes (mode gpu), single-chunk path.
        -> dict(graphs, single, graphs_available)"""
        r = lib().fm_gpu_set_exec(self.h, -1 if graphs is None else int(bool(graphs)), -1 if single is None else int(bool(single)))
        return dict(graphs=bool(r & 1), single=bool(r & 2), graphs_available=bool(r & 4))

    def gpu_set_s7(self, fy=None, fuse=None, commit_batch=None):
        """session 7 switches (None = unchanged; all bit-identical): fy = F1X4 kernel without I2F, up to 16 tokens per
        launch (FORMIC_FY); fuse = segment reductions fused into SwiGLU / add + norm (FORMIC_FUSE); commit_batch = GDN
        replay of every layer in one launch (FORMIC_COMMIT_BATCH). -> dict of the active switches (None without GPU)"""
        t = lambda v: -1 if v is None else int(bool(v))
        r = lib().fm_gpu_set_s7(self.h, t(fy), t(fuse), t(commit_batch))
        return None if r < 0 else dict(fy=bool(r & 1), fuse=bool(r & 2), commit_batch=bool(r & 4))

    S8_KEYS = ("fw", "precapture", "commit_async", "mtp_graph", "prune")

    # ---- W4: batch pass over several sequences (native/f1_batch.inc); rows bit-identical to each sequence alone
    def batch(self, states, tokens, Ks):
        """one GPU pass: tokens[k] (>= 1) fed to states[k]; Ks[k] > 0 -> TopRow of the last row (device selection, K = Ks[k]),
        Ks[k] = 0 -> the whole last row (np.float32 [vocab])"""
        ns = len(states)
        off = np.zeros(ns + 1, np.int32)
        for k, t in enumerate(tokens):
            off[k + 1] = off[k] + len(t)
        toks = np.ascontiguousarray(np.concatenate([np.asarray(t, np.int32).reshape(-1) for t in tokens]), np.int32)
        hs = (ctypes.c_void_p * ns)(*[s_.h for s_ in states])
        Kv = np.ascontiguousarray(Ks, np.int32)
        sel = self._selbuf(ns)
        lg = np.empty((ns, self.vocab), np.float32) if (Kv == 0).any() else None
        rc = lib().fm_batch(self.h, ns, hs, _ptr(off), _ptr(toks), _ptr(Kv), _ptr(sel), _ptr(lg))
        if rc != 0:
            raise RuntimeError("fm_batch failed: " + _err())
        out = []; gen = int(lib().fm_head_gen(self.h))
        for k in range(ns):
            if Kv[k] > 0:                           # row k of the head output (TopRow.full() fetches that row)
                out.append(TopRow(self, gen, k, int(Kv[k]), self.vocab, sel[k], SEL_CAP))
            else:
                out.append(lg[k].copy())
        return out

    def batch_graph(self, on=None):
        """R1 (CG1): CUDA graphs of batch passes (opt-in, FORMIC_BATCH_GRAPH=1; bit-identical). on None = unchanged -> active"""
        if not hasattr(lib(), "fm_batch_graph_set"):
            return False
        return bool(lib().fm_batch_graph_set(self.h, -1 if on is None else int(bool(on))))

    def batch_graph_stats(self):
        a = (ctypes.c_int64 * 3)(); lib().fm_batch_graph_stats(self.h, a)
        return dict(captured=int(a[0]), graph_passes=int(a[1]), direct_passes=int(a[2]))

    def batch2(self, states, tokens, Ks, verify=False, want_fh=False, mm=None):
        """R1: as batch(); verify=True: every row of every sequence is output (rows in order, <= 16 in total, <= 16 per sequence) and
        each sequence stays pending until spec_commit(state, r); want_fh: also the final hidden state of every row [T, hidden]
        (MTP input). -> (rows, fh); row q: TopRow (K of its sequence > 0) or the whole row"""
        ns = len(states)
        off = np.zeros(ns + 1, np.int32)
        for k, t in enumerate(tokens):
            off[k + 1] = off[k] + len(t)
        T = int(off[-1]); nout = T if verify else ns
        toks = np.ascontiguousarray(np.concatenate([np.asarray(t, np.int32).reshape(-1) for t in tokens]), np.int32)
        hs = (ctypes.c_void_p * ns)(*[s_.h for s_ in states])
        Kv = np.ascontiguousarray(Ks, np.int32)
        kof = np.concatenate([[k] * len(t) for k, t in enumerate(tokens)]) if verify else np.arange(ns)
        sel = self._selbuf(nout)
        lg = np.empty((nout, self.vocab), np.float32) if (Kv == 0).any() else None
        fh = np.empty((T, self.hidden), np.float32) if want_fh else None
        if mm is not None and any(x is not None for x in mm):
            # BM1: mm[k] = None or (embeds [n_k, hidden], mask [n_k], pos3 [n_k, 3] or None) of sequence k's rows
            emb = np.zeros((T, self.hidden), np.float32); mk = np.zeros(T, np.uint8); p3 = np.zeros((T, 3), np.int32); hp = np.zeros(ns, np.uint8)
            for k, x in enumerate(mm):
                if x is None:
                    continue
                r0, r1 = int(off[k]), int(off[k + 1])
                e_, m_, q_ = x
                if e_ is not None:
                    emb[r0:r1] = np.asarray(e_, np.float32).reshape(r1 - r0, self.hidden); mk[r0:r1] = np.asarray(m_, np.uint8)
                if q_ is not None:
                    p3[r0:r1] = np.asarray(q_, np.int32).reshape(r1 - r0, 3); hp[k] = 1
            rc = lib().fm_batch3(self.h, ns, hs, _ptr(off), _ptr(toks), _ptr(Kv), _ptr(sel), _ptr(lg), _ptr(fh), 1 if verify else 0,
                                 _ptr(emb), _ptr(mk), _ptr(p3), _ptr(hp))
        else:
            rc = lib().fm_batch2(self.h, ns, hs, _ptr(off), _ptr(toks), _ptr(Kv), _ptr(sel), _ptr(lg), _ptr(fh), 1 if verify else 0)
        if rc != 0:
            raise RuntimeError("fm_batch2 failed: " + _err())
        out = []; gen = int(lib().fm_head_gen(self.h))
        for q in range(nout):
            K = int(Kv[int(kof[q])])
            out.append(TopRow(self, gen, q, K, self.vocab, sel[q], SEL_CAP) if K > 0 else lg[q].copy())
        return out, fh

    # ---- W2 logits processor (native/lp.inc; tables built by formic/api/logits.py)
    def lp_arm(self, V, t):
        """arm the processor tables t (dict from formic.api.logits.LogitsProcessor.tables) for the next call(s)"""
        if not hasattr(lib(), "fm_lp_arm"):
            raise RuntimeError("this native core has no logits processor (rebuild it)")
        self._lp_keep = t                       # the arrays must outlive the call
        if lib().fm_lp_arm(self.h, int(V), int(t["rows"]), _ptr(t["off"]), _ptr(t["ids"]), _ptr(t["flags"]), _ptr(t["bias"]),
                           _ptr(t["cgen"]), float(t["rep"]), float(t["pres"]), float(t["freq"]), int(t["mwords"]),
                           _ptr(t["mask"]) if t["mwords"] else None) != 0:
            raise RuntimeError("fm_lp_arm failed: " + _err())
        if t.get("prm") is not None:            # W4: per-row penalty parameters (rows of several requests)
            if lib().fm_lp_set_params(self.h, _ptr(t["prm"])) != 0:
                raise RuntimeError("fm_lp_set_params failed: " + _err())

    def lp_disarm(self):
        if hasattr(lib(), "fm_lp_disarm"):
            lib().fm_lp_disarm(self.h)
        self._lp_keep = None

    def lp_stats(self):
        a = (ctypes.c_double * 3)(); lib().fm_lp_stats(self.h, a)
        return dict(uploads=int(a[0]), cpu=int(a[1]), gpu=int(a[2]))

    def gpu_bind(self):
        """make the CUDA context current in the CALLING thread (contexts are per thread; the HTTP server handles each request
        in its own thread). No-op without a GPU (or with a native core built before this function existed)."""
        if not hasattr(lib(), "fm_gpu_bind"):
            return
        if lib().fm_gpu_bind(self.h) != 0:
            raise RuntimeError("cannot bind the CUDA context to this thread: " + _err())

    def gpu_matrix_views(self):
        """session 8: {matrix name: "FV2" | "F1X4" | "FX8"} of the placed matrices (after gpu_setup)"""
        names = self.matrix_names(); out = {}
        for i, n in enumerate(names):
            v = lib().fm_gpu_matrix_view(self.h, i)
            if v >= 0: out[n] = ("FV2", "F1X4", "FX8")[v]
        return out

    def gpu_set_s8(self, fw=None, precapture=None, commit_async=None, mtp_graph=None, prune=None):
        """session 8 switches (None = unchanged; all bit-identical, opt-in until measured on the target card):
        fw = F1X4 / FX8 kernels with whole-pair reads and read-ahead (FORMIC_FW); precapture = graphs captured ahead with a
        fixed attention grid (FORMIC_PRECAPTURE; see gpu_precapture); commit_async = commit on a second stream
        (FORMIC_COMMIT_ASYNC); mtp_graph = CUDA graph of an MTP step (FORMIC_MTP_GRAPH); prune = exact pruned verification
        lm_head (FORMIC_PRUNE). -> dict of the active switches (None without GPU)"""
        t = lambda v: -1 if v is None else int(bool(v))
        r = lib().fm_gpu_set_s8(self.h, t(fw), t(precapture), t(commit_async), t(mtp_graph), t(prune))
        return None if r < 0 else {k: bool(r & (1 << i)) for i, k in enumerate(self.S8_KEYS)}

    def gpu_precapture(self, state, K, nmax=16, tree=True):
        """session 8 (option 1): capture the verification graphs of `state` (selection K, 1..nmax tokens, linear and tree,
        both GDN buffer parities) without running them -> number of graphs newly captured"""
        r = lib().fm_gpu_precapture(self.h, state.h, int(K), int(nmax), 1 if tree else 0)
        if r < 0:
            raise RuntimeError("graph pre-capture failed: " + _err())
        return r

    def gpu_s8_stats(self):
        b = (ctypes.c_double * 4)(); lib().fm_gpu_s8_stats(self.h, b)
        return dict(pruned=int(b[0]), prune_fallbacks=int(b[1]), graph_captures=int(b[2]), graph_launches=int(b[3]))

    def embed_cache_stats(self):
        b = (ctypes.c_double * 3)(); lib().fm_embed_cache_stats(self.h, b)
        return dict(hits=int(b[0]), misses=int(b[1]), rows=int(b[2]))

    # -- R0 v3 draft tree (GPU graph): verify up to 8 nodes in one pass, commit the accepted root path
    def forward_tree(self, state, tokens, parents, final_hidden=False):
        """tokens[i] with parents[i] (parents[0] = -1, parents[i] < i) -> logits [n, vocab] (+ hidden [n, hidden]); node i is
        bit-identical to the last token of forward_spec(path of i). Pending until spec_commit_path."""
        tok = np.ascontiguousarray(tokens, np.int32); par = np.ascontiguousarray(parents, np.int32); n = len(tok)
        logits = np.empty((n, self.vocab), np.float32)
        fh = np.empty((n, self.hidden), np.float32) if final_hidden else None
        rc = lib().fm_forward_tree(self.h, state.h, _ptr(tok), _ptr(par), n, _ptr(logits), _ptr(fh))
        if rc == -2:
            raise Cancelled("generation cancelled; state restored to before this call")
        if rc != 0:
            raise RuntimeError("tree forward failed: " + _err())
        return (logits, fh) if final_hidden else logits

    def spec_commit_path(self, state, path):
        p = np.ascontiguousarray(path, np.int32)
        if lib().fm_spec_commit_path(self.h, state.h, _ptr(p), len(p)) != 0:
            raise RuntimeError("tree commit failed: " + _err())

    # -- R0 v3 draft lm_head (MTP drafts only; the verification always uses the exact lm_head)
    def draft_head_build(self, ids=None):
        """int4 copy of lm_head rows (ids None = full vocabulary) in VRAM, decoded from the verified FV2 view -> bytes"""
        a = None if ids is None else np.ascontiguousarray(ids, np.int32)
        nb = lib().fm_draft_head_build(self.h, _ptr(a), 0 if a is None else len(a))
        if nb < 0:
            raise RuntimeError("draft head build failed: " + _err())
        n = lib().fm_draft_head_rows(self.h)
        self.draft_ids = np.empty(n, np.int32); lib().fm_draft_head_ids(self.h, _ptr(self.draft_ids))
        self.draft_identity = ids is None
        return int(nb)

    def draft_head_free(self):
        lib().fm_draft_head_free(self.h); self.draft_ids = None

    def mtp_forward_draft(self, state, next_tokens, hidden):
        """as mtp_forward(want_hidden=True) but the draft logits come from the draft lm_head: (logits over draft rows, hidden);
        row r is token self.draft_ids[r]"""
        tok = np.ascontiguousarray(next_tokens, np.int32); hid = np.ascontiguousarray(hidden, np.float32).reshape(len(tok), self.hidden)
        lg = np.empty((len(self.draft_ids),), np.float32); hl = np.empty((self.hidden,), np.float32)
        if lib().fm_mtp_forward_draft(self.h, state.h, _ptr(tok), _ptr(hid), len(tok), _ptr(lg), _ptr(hl)) != 0:
            raise RuntimeError("MTP draft forward failed: " + _err())
        return lg, hl


class Cancelled(Exception):
    pass


class TopRow:
    """One logit row selected on the device (A1 / A3) instead of being downloaded: every logit >= kth (the K-th largest
    value counting duplicates) as ascending ids + float32 values, the argmax (lowest id among the maxima), the maximum and
    sum(exp(l - max)) over the whole row. Exactly the data the sampler's top-k path reads from a full row
    (formic/chat.py). full() downloads the complete row while it is still in the device buffer (until the next head)."""
    __slots__ = ("model", "gen", "row", "K", "n", "overflow", "argmax", "maxv", "kth", "sumexp", "count_ge", "ids", "vals", "_full")

    def __init__(self, model, gen, row, K, n, w, cap):
        self.model = model; self.gen = gen; self.row = row; self.K = K; self.n = n
        c = int(w[0]); self.overflow = bool(w[1]); self.argmax = int(w[2])
        self.maxv = float(w[3:4].view(np.float32)[0]); self.kth = float(w[4:5].view(np.float32)[0])
        self.sumexp = float(w[5:7].view(np.float64)[0]); self.count_ge = int(w[7])
        ids = w[8:8 + c].astype(np.int64); vals = w[8 + cap:8 + cap + c].view(np.float32)
        o = np.argsort(ids, kind="stable")
        self.ids = ids[o]; self.vals = vals[o].copy(); self._full = None

    def full(self):
        if self._full is None:
            out = np.empty(self.n, np.float32)
            if lib().fm_logits_fetch(self.model.h, ctypes.c_uint64(self.gen), int(self.row), _ptr(out)) < 0:
                raise RuntimeError("full logit row requested after the device buffer was reused: " + _err())
            self._full = out
        return self._full

    def top1_prob(self):
        """softmax probability of the argmax (draft confidence; float exps summed in double on the device)"""
        return 1.0 / self.sumexp if self.sumexp > 0 else 1.0


def _sel_rows(model, buf, K, n):
    gen = int(lib().fm_head_gen(model.h)); cap = SEL_CAP
    return [TopRow(model, gen, i, K, n, buf[i], cap) for i in range(buf.shape[0])]


SEL_CAP = 64


class State:
    def dev_bytes(self):
        """R1: (device bytes of the state's own buffers, KV pages it holds)"""
        n = ctypes.c_int(0); v = lib().fm_state_dev_bytes(self.h, ctypes.byref(n))
        return v, n.value

    def __init__(self, model, max_ctx):
        self.model = model; self.max_ctx = int(max_ctx); self.paged = False
        self.h = lib().fm_state_new(model.h, self.max_ctx)
        if not self.h:
            raise MemoryError("cannot allocate the state: " + _err())

    def __del__(self):
        try:
            if self.h:
                lib().fm_state_free(self.h); self.h = None
        except Exception:
            pass

    @property
    def pos(self):
        return lib().fm_state_pos(self.h)

    @property
    def mtp_pos(self):
        return lib().fm_state_mtp_pos(self.h)

    @mtp_pos.setter
    def mtp_pos(self, p):
        lib().fm_state_set_mtp_pos(self.h, int(p))

    @property
    def rope_delta(self):
        return lib().fm_state_rope_delta(self.h)

    @rope_delta.setter
    def rope_delta(self, d):
        lib().fm_state_set_rope_delta(self.h, int(d))

    def reset(self):
        lib().fm_state_reset(self.h)

    def copy_from(self, other):
        if lib().fm_state_copy(self.h, other.h) != 0:
            raise RuntimeError(_err())

    def clone(self):
        s = State(self.model, self.max_ctx); s.copy_from(self); return s

    def free(self):
        """release the state now (host and device buffers; a paged state gives its KV pages back)"""
        if getattr(self, "h", None):
            lib().fm_state_free(self.h); self.h = None

    def nbytes(self):
        return lib().fm_state_bytes(self.h)

    def read(self, kind, slot, n):
        out = np.empty(n, np.float32)
        if lib().fm_state_read(self.h, kind, slot, _ptr(out), n) != 0:
            raise RuntimeError("bad state read")
        return out
