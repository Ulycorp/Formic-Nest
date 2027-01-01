"""ctypes binding of the Inkling engine (fm_ink_* of the core library). The model handle is a Model of the core, so the
generic methods of formic.native.Model (FV2 build/attach/verify, GPU init/placement, matrix access) apply unchanged."""
import ctypes, json, os, sys, weakref
import numpy as np
from .. import native as qn
from .pkg import text_config

i32 = ctypes.c_int32; f32 = ctypes.c_float


class FmInkConfig(ctypes.Structure):
    _fields_ = [(n, i32) for n in ("hidden", "n_layers", "vocab", "vocab_out", "n_heads", "n_kv", "head_dim", "swa_heads", "swa_kv",
                                    "swa_head_dim", "window", "d_rel", "conv_k", "block", "n_exp", "top_k", "inter", "loop_start",
                                    "loop_end", "passes", "gate_rank", "bf16_flow", "chunk", "pad")] + \
              [(n, f32) for n in ("eps", "qk_clip", "rel_clip", "log_floor", "log_alpha", "gate_cap", "up_cap", "route_scale", "logit_cap")] + \
              [("fpad", f32 * 7), ("sliding", i32 * 128)]


_sig_done = False


def lib():
    global _sig_done
    L = qn.lib()
    if not _sig_done:
        vp, i64, dp = ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)
        for name, (args, res) in {
            "fm_ink_load": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(FmInkConfig), i32, i32, i32], vp),
            "fm_ink_free": ([vp], None), "fm_ink_set_flow": ([vp, i32], None), "fm_ink_napps": ([vp], i32),
            "fm_ink_state_new": ([vp, i32], vp), "fm_ink_state_free": ([vp], None), "fm_ink_state_reset": ([vp], None),
            "fm_ink_state_pos": ([vp], i32), "fm_ink_state_bytes": ([vp], ctypes.c_double), "fm_ink_state_copy": ([vp, vp], i32),
            "fm_ink_forward": ([vp, vp, vp, i32, vp, i32, vp], i32), "fm_ink_forward_greedy": ([vp, vp, vp, i32, vp], i32),
            "fm_ink_group_stats": ([vp, vp, vp, i32], i32), "fm_ink_set_fwp": ([vp, i32], None), "fm_ink_taps": ([vp, vp, i32, vp, i32, vp], i32),
            "fm_ink_dspark_setup": ([vp, vp, vp, vp, vp, vp, i32, vp, vp, i32], i32), "fm_ink_dspark_draft": ([vp, vp, i32, vp], i32),
            "fm_ink_bench_experts": ([vp, vp, i32, i32, i32, vp], i32), "fm_fx3_stats": ([vp, i32, vp], i32), "fm_ink_dup": ([vp, ctypes.c_char_p], None), "fm_ink_set_table": ([vp, i32], None), "fm_ink_set_vec": ([vp, i32], i32), "fm_ink_set_read": ([vp, i32], None), "fm_ink_set_kv8": ([vp, i32], None), "fm_ink_hcache_info": ([vp, ctypes.POINTER(ctypes.c_double)], i32), "fm_ink_read_info": ([vp, ctypes.POINTER(ctypes.c_double)], i32),
            "fm_ink_gpu_setup_f3": ([vp, ctypes.c_char_p, i32, ctypes.c_double, vp, i32, i32, ctypes.c_double, vp], i32),
            "fm_ink_forward_sample": ([vp, vp, vp, i32, ctypes.c_float, ctypes.c_float, vp, vp, vp, vp], i32),
            "fm_ink_times": ([vp, dp, i32], i32), "fm_ink_reset_times": ([vp], None),
            "fm_ink_gpu_setup": ([vp, ctypes.c_char_p, i32, ctypes.c_double, ctypes.c_char_p], i32),
            "fm_ink_prof": ([i32], None), "fm_ink_prof_get": ([ctypes.c_char_p, i32], i32),
            "fm_ink_gpu_setup_hybrid": ([vp, ctypes.c_char_p, i32, ctypes.c_double, ctypes.c_double, ctypes.c_double, vp, ctypes.POINTER(ctypes.c_double)], i32),
            "fm_ink_set_kv32": ([vp, i32], None), "fm_ink_set_hybrid_mixed": ([vp, i32], None), "fm_ink_expert_counts": ([vp, vp], i32), "fm_ink_expert_counts_reset": ([vp], None),
            "fm_ink_gpu_use": ([vp, i32], None), "fm_ink_gpu_graphs": ([vp, i32], None), "fm_ink_gpu_stats": ([vp, dp, i32], i32),
            "fm_ink_verify": ([vp, vp, vp, i32, i32, ctypes.c_float, ctypes.c_float, vp, vp, vp, vp, vp, vp], i32),
            "fm_ink_spec_commit": ([vp, vp, i32], i32),
            "fm_ink_set_fast": ([vp, i32, i32], None), "fm_ink_get_fast": ([], i32),
            # W3 (moteur final): state snapshots / fork (native/ink_state_ops.inc); optional for older cores
            "fm_ink_forward_sample_full": ([vp, vp, vp, i32, ctypes.c_float, ctypes.c_float, vp, vp, vp, vp], i32),
            "fm_ink_state_new_tg": ([vp, i32, i32], vp), "fm_ink_state_tg": ([vp], i32),
            "fm_ink_batch_commit": ([vp, vp, i32, vp, vp], i32),
            "fm_ink_kv_pool": ([vp, i32], i32), "fm_ink_kv_pool_info": ([vp, ctypes.POINTER(ctypes.c_double)], i32),
            "fm_ink_state_new_paged": ([vp, i32, i32], vp), "fm_ink_state_dev_bytes": ([vp, ctypes.POINTER(ctypes.c_int)], ctypes.c_double),
            "fm_ink_batch": ([vp, vp, i32, vp, vp, vp, i32, ctypes.c_float, ctypes.c_float, vp, vp, vp, vp, vp, vp], i32),
            "fm_ink_batch2": ([vp, vp, i32, vp, vp, vp, i32, vp, ctypes.c_float, vp, vp, vp, vp, vp, vp], i32),
            "fm_ink_vision_setup": ([vp, vp, vp, vp, vp, i32], i32), "fm_ink_vision_forward": ([vp, i32, vp, vp, vp, i32], i32),
            "fm_vis_erf": ([ctypes.c_float], ctypes.c_float),
            "fm_ink_mm_arm": ([vp, vp, i32, vp, i32], i32), "fm_ink_mm_disarm": ([vp], None),
            "fm_ink_mark_save": ([vp, vp], vp), "fm_ink_snap_save": ([vp, vp], vp), "fm_ink_snap_restore": ([vp, vp, vp], i32), "fm_ink_snap_free": ([vp], None),
            "fm_ink_snap_bytes": ([vp], ctypes.c_double), "fm_ink_snap_pos": ([vp], i32), "fm_ink_state_fork": ([vp, vp, vp], i32),
        }.items():
            fn = getattr(L, name, None)
            if fn is None:
                continue
            fn.argtypes = args; fn.restype = res
        _sig_done = True
    return L


def make_config(pkg_dir, bf16_flow=True, chunk=64):
    c = text_config(json.load(open(os.path.join(pkg_dir, "aux.config.json"))))
    cfg = FmInkConfig()
    for k in ("hidden", "n_layers", "vocab", "vocab_out", "n_heads", "n_kv", "head_dim", "swa_heads", "swa_kv", "swa_head_dim",
              "window", "d_rel", "conv_k", "block", "n_exp", "top_k", "inter", "loop_start", "loop_end", "passes", "gate_rank"):
        setattr(cfg, k, int(c[k]))
    for k in ("eps", "qk_clip", "rel_clip", "log_floor", "log_alpha", "gate_cap", "up_cap", "route_scale", "logit_cap"):
        setattr(cfg, k, float(c[k]))
    cfg.bf16_flow = 1 if bf16_flow else 0; cfg.chunk = int(chunk)
    for i, s in enumerate(c["sliding"]):
        cfg.sliding[i] = 1 if s else 0
    return cfg, c


def _fkdir(cache):
    """Resume index of the K segments: fk2 (segments of whole 64-column pairs, F3 view) when it was prepared, else fk1."""
    d = os.path.join(cache, "fk2"); return d if os.path.exists(os.path.join(d, "fk1_report.json")) else os.path.join(cache, "fk1")


class InkModel(qn.Model):
    """Inkling engine. Same cache layout as the Qwen runtime: <cache>/fe8_index_v1.bin, <cache>/fv1/ (verified FV2 views)."""

    def __init__(self, pkg_dir, cache_dir, threads=0, page_bytes=65536, check_crc=False, fastview=True, bf16_flow=True, chunk=64, fk=False):
        self.pkg = pkg_dir; self.cache = cache_dir; self.vram_limit = 0.0             # bytes of the card to stay under (0: all of it)
        self.cfg, self.c = make_config(pkg_dir, bf16_flow, chunk)
        os.makedirs(cache_dir, exist_ok=True)
        self.h = lib().fm_ink_load(pkg_dir.encode("utf-8"), cache_dir.encode("utf-8"), ctypes.byref(self.cfg), int(threads),
                                   int(page_bytes), 1 if check_crc else 0)
        if not self.h:
            raise RuntimeError("fm_ink_load failed: " + qn._err())
        self.vocab = self.c["vocab_out"]; self.hidden = self.c["hidden"]; self.n_layers = self.c["n_layers"]
        self.fastview = 0; self.chunk = chunk
        if fastview:
            fvdir = os.path.join(cache_dir, "fv1"); rep = os.path.join(fvdir, "fv1_report.json")
            if os.path.exists(rep):
                verified = {k for k, v in json.load(open(rep)).items() if isinstance(v, dict) and v.get("verified") and v.get("format") == "FV2"}
                self.fastview = self.fv_attach(fvdir)
                if self.fastview and len(verified) < self.fastview:
                    self.fv_detach(); self.fastview = 0
                    raise RuntimeError("fast-view files present that were not verified: run `python -m formic.ink.prepare`")
                self.fk_attached = 0
                if fk and self.fastview and os.path.isdir(_fkdir(cache_dir)):
                    self.fk_attached = self.fk_attach(_fkdir(cache_dir))

    def close(self):
        if getattr(self, "h", None):
            for st in list(getattr(self, "_states", ())):      # the states hold device memory of this model: free them first
                st.free()
            lib().fm_ink_free(self.h); self.h = None

    def set_flow(self, bf16_flow):
        lib().fm_ink_set_flow(self.h, 1 if bf16_flow else 0)

    def new_state(self, max_ctx, tg=0, paged=False):
        """tg > 0 (GPU): the state's passes hold up to tg rows (16..64): the owner (scratch) of batch passes.
        paged (R1, GPU, after kv_pool): the global-attention KV of the state lives in the shared page pool"""
        st = InkState(self, max_ctx, tg, paged)
        if not hasattr(self, "_states"):
            self._states = weakref.WeakSet()
        self._states.add(st)
        return st

    def kv_pool(self, npages):
        """R1: (re)create the pool of KV pages of the global-attention applications (npages = 0 frees it)"""
        if lib().fm_ink_kv_pool(self.h, int(npages)) != 0:
            raise RuntimeError("fm_ink_kv_pool failed: " + qn._err())

    def kv_pool_info(self):
        a = (ctypes.c_double * 4)(); lib().fm_ink_kv_pool_info(self.h, a)
        return dict(pages=int(a[0]), page_bytes=a[1], free=int(a[2]), bytes=a[3], page_rows=256)

    def forward(self, state, tokens, all_logits=False, want_hidden=False):
        toks = np.ascontiguousarray(tokens, dtype=np.int32); n = len(toks)
        rows = n if all_logits else 1
        logits = np.empty((rows, self.vocab), np.float32)
        hid = np.empty((rows, self.hidden), np.float32) if want_hidden else None
        r = lib().fm_ink_forward(self.h, state.h, toks.ctypes.data, n, logits.ctypes.data, 1 if all_logits else 0,
                                 hid.ctypes.data if want_hidden else None)
        if r:
            raise RuntimeError("fm_ink_forward failed: " + qn._err())
        out = logits if all_logits else logits[0]
        return (out, hid) if want_hidden else out

    def gpu_setup(self, budget_bytes, f1x4="all", device=0):
        """Whole Inkling graph on the GPU (every matrix resident, experts in F1X4); then forward() runs there."""
        r = lib().fm_ink_gpu_setup(self.h, qn.nvrtc_path().encode("utf-8"), int(device), float(budget_bytes), f1x4.encode("utf-8") if f1x4 else None)
        if r:
            raise RuntimeError("fm_ink_gpu_setup failed: " + qn._err())
        qn.metal_settle()
        lib().fm_ink_gpu_use(self.h, 1)
        self._gpu_on = True

    def gpu_setup_f3(self, budget_bytes, scores=None, max_f3=-1, device=0, host=False, kv_full=0.0, kv8=False):
        """Everything in VRAM: attention and head in F1X4, experts in F3 (3 bits per weight) by decreasing score, the ones that do not
        fit in FV2, or (host=True) in F3 in page-locked host memory, read over PCIe. scores: [n_layers, n_exp]."""
        sc = None
        if scores is not None:
            sc = np.ascontiguousarray(scores, dtype=np.float32).reshape(-1); assert sc.size == self.c["n_layers"] * self.c["n_exp"]
        rep = (ctypes.c_double * 13)()
        if lib().fm_ink_gpu_setup_f3(self.h, qn.nvrtc_path().encode("utf-8"), int(device), float(budget_bytes), sc.ctypes.data if sc is not None else None, int(max_f3), (1 if host else 0) | (2 if kv8 else 0), float(kv_full), rep):
            raise RuntimeError("fm_ink_gpu_setup_f3 failed: " + qn._err())
        lib().fm_ink_gpu_use(self.h, 1); self._gpu_on = True
        return dict(zip(("f3_experts", "fv2_experts", "f3_bytes", "fv2_bytes", "score_share_in_f3", "seconds", "host_experts", "host_bytes", "small_bytes", "cache_slots", "expert_min", "expert_max", "expert_place"), list(rep)))

    def gpu_setup_hybrid(self, budget_bytes, reserve_bytes=1.5e9, scores=None, device=0, expert_cap_bytes=0.0, mixed=False):
        """GPUs that cannot hold every expert: FV2 everywhere, the most used experts in VRAM, the others in page-locked host
        memory read over PCIe by the kernels (bit-identical results). scores: [n_layers, n_exp] (e.g. expert_counts())."""
        sc = None
        if scores is not None:
            sc = np.ascontiguousarray(scores, dtype=np.float32).reshape(-1)
            assert sc.size == self.c["n_layers"] * self.c["n_exp"]
        lib().fm_ink_set_hybrid_mixed(self.h, 1 if mixed else 0)
        rep = (ctypes.c_double * 6)()
        r = lib().fm_ink_gpu_setup_hybrid(self.h, qn.nvrtc_path().encode("utf-8"), int(device), float(budget_bytes), float(reserve_bytes), float(expert_cap_bytes),
                                         sc.ctypes.data if sc is not None else None, rep)
        if r:
            raise RuntimeError("fm_ink_gpu_setup_hybrid failed: " + qn._err())
        self._scores_ref = sc
        self._gpu_on = True
        return dict(zip(("resident_experts", "streamed_experts", "resident_expert_bytes", "streamed_bytes", "score_share_in_vram", "vram_free"), list(rep)))

    def state_vram_bytes(self, max_ctx, grouped=False, kv8=False):
        """VRAM of one GPU state of max_ctx positions (bf16 KV caches, histories, attention scratch, pass buffers).
        grouped: attention by groups of heads (F3 placement), without scratch per key. kv8: keys and values in 8 bits, without those
        of the global layers (global_kv_bytes)."""
        c = self.c; KD = c["n_kv"] * c["head_dim"]; nh = max(c["n_heads"], c["swa_heads"]); hd = c["head_dim"]
        napps = c["loop_start"] + c["passes"] * (c["loop_end"] - c["loop_start"]) + c["n_layers"] - c["loop_end"]
        loop_full = sum(1 for i in range(c["loop_start"], c["loop_end"]) if not c["sliding"][i])
        full = sum(1 for i in range(c["n_layers"]) if not c["sliding"][i]) + (c["passes"] - 1) * loop_full
        kv = (napps - full) * min(max_ctx, c["window"] + self.chunk) * KD * 2 * 2 + full * max_ctx * KD * 2 * 2
        if kv8:
            kv = (napps - full) * ((min(max_ctx, c["window"] + self.chunk) + 31) // 32) * 33792 * 2
        keys = 128 if grouped else max_ctx
        scratch = 16 * nh * keys * 4 + 16 * nh * (keys // 128 + 1) * hd * 4 + 2 * 16 * (c["vocab_out"] + 8) * 4
        return kv + scratch + napps * 16 * c["hidden"] * 4 + (160e6 if grouped else 64e6)

    def global_kv_bytes(self, max_ctx):
        """keys and values of max_ctx positions in the global layers, in 8 bits (pages of 2976 rows, native/ink_flex.inc)"""
        c = self.c; full = sum(1 for i in range(c["n_layers"]) if not c["sliding"][i]) + (c["passes"] - 1) * sum(1 for i in range(c["loop_start"], c["loop_end"]) if not c["sliding"][i])
        return full * 2 * ((max_ctx + 2975) // 2976) * 93 * 33792

    def gpu_info(self):
        g = super().gpu_info()
        if self.vram_limit and g.get("total"): g["free"] = max(0.0, min(g["free"], self.vram_limit - (g["total"] - g["free"]))); g["total"] = min(g["total"], self.vram_limit)
        return g

    def read_info(self):
        a = (ctypes.c_double * 4)(); lib().fm_ink_read_info(self.h, a)
        return dict(rows=int(a[0]), bytes=a[1], blocks=int(a[2]), tokens=int(a[3]))

    def hcache_info(self):
        a = (ctypes.c_double * 12)(); lib().fm_ink_hcache_info(self.h, a)
        return dict(slots=int(a[0]), slot_bytes=a[1], host_experts=int(a[2]), copies=int(a[3]), hits=int(a[4]), rounds=int(a[5]), exchanges=int(a[6]), exchange_ms=a[7],
                    evicted=int(a[8]), filled=int(a[9]), free_places=int(a[10]), context_grows=bool(a[11]))

    def expert_scores(self):
        """How often each expert is chosen [n_layers, n_exp]: <cache>/expert_counts.npy (measured on this machine), else the counts
        shipped with the engine (Formic V1.5: code, prose and conversations), else None."""
        shape = (self.c["n_layers"], self.c["n_exp"])
        for p in (os.path.join(self.cache, "expert_counts.npy"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "expert_use_v15.npy")):
            if os.path.exists(p):
                a = np.load(p)
                if a.shape == shape:
                    return a
        return None

    def context_grows(self):
        """True when gpu_auto will let the context grow in the places of the experts (native/ink_flex.inc): a long context then costs nothing
        until it is used. CUDA, a cache prepared by this version."""
        if sys.platform == "darwin" or not self.fastview or os.environ.get("FORMIC_INK_PLACE", "f3") == "exact" or os.environ.get("FORMIC_NO_FK") == "1":
            return False
        off = any(os.environ.get(k, "1")[:1] == "0" for k in ("FORMIC_INK_KV8", "FORMIC_INK_AG", "FORMIC_INK_TABLE"))
        return not off and os.path.exists(os.path.join(self.cache, "fk2", "fk1_report.json"))

    def _auto_f3(self, max_ctx, margin, scores, states):
        """CUDA: attention and head in F4S (4 bits), experts in F3 (3 bits), read directly by kernels on tables of sums; prompts read by blocks. The
        experts the card cannot hold beside the context stay in host memory with a cache in VRAM. None: not possible here."""
        fk2 = os.path.join(self.cache, "fk2")
        if not self.fastview or not os.path.exists(os.path.join(fk2, "fk1_report.json")) or os.environ.get("FORMIC_NO_FK") == "1":
            return None
        if not getattr(self, "fk_attached", 0):
            self.fk_attached = self.fk_attach(fk2)
        os.environ.setdefault("FORMIC_CUBLAS", qn.cublas_path())       # block reading of the prompts: the core loads cuBLAS from there
        kv8 = states == 1 and self.context_grows()
        if kv8: os.environ.setdefault("FORMIC_INK_READ_ROWS", "1024")          # blocks of 1,024 tokens (+17 % over 512 on an RTX 3060): the experts give the room
        rows = int(os.environ.get("FORMIC_INK_READ_ROWS", "512") or 512)
        reserve = states * self.state_vram_bytes(max_ctx, grouped=True, kv8=kv8) + margin + (0.08e9 + 0.37e6 * rows if self.gpu_info()["cc"] >= 75 else 0.0)      # the blocks of the reading: RTX 20 and later
        budget = self.gpu_info()["free"] - reserve
        rep = self.gpu_setup_f3(budget, self.expert_scores() if scores is None else scores, host=True, kv8=kv8, kv_full=self.global_kv_bytes(max_ctx) if kv8 else 0.0)
        if not any(k in os.environ for k in ("FORMIC_INK_FAST", "FORMIC_INK_MSG3", "FORMIC_INK_MBAR")): self.set_fast(3)      # merged launches, same bits (-7 % per token on an RTX 3060)
        rep.update(placement="f3", budget=budget, reserve=reserve, read_rows=self.read_info()["rows"], context_grows=self.hcache_info()["context_grows"])
        return rep

    def gpu_auto(self, max_ctx=8192, device=0, margin=0.5e9, scores=None, states=1):
        """Best placement for the free VRAM. CUDA: F3 experts (_auto_f3), the fastest, not bit-identical to the reference. FORMIC_INK_PLACE=exact
        (or a cache prepared by an older version): the bit-identical kernels -- F1X4 everywhere, else FV2 everywhere, else hybrid
        (most used experts in VRAM, the rest over PCIe). states: conversations held at the same time."""
        self.gpu_init(device)
        if sys.platform != "darwin" and os.environ.get("FORMIC_INK_PLACE", "f3") != "exact":
            rep = self._auto_f3(max_ctx, margin, scores, states)
            if rep is not None:
                return rep
        reserve = states * self.state_vram_bytes(max_ctx) + margin
        budget = self.gpu_info()["free"] - reserve
        fkdir = _fkdir(self.cache)
        # F1X4 everywhere with the FV2-K segments (rows split in K segments: many more parallel units on a big GPU)
        if self.fastview and os.path.isdir(fkdir) and os.environ.get("FORMIC_NO_FK") != "1":
            self.fk_attached = self.fk_attach(fkdir)
            try:
                self.gpu_setup(budget, "all")
                return dict(placement="f1x4", segmented=True, budget=budget, reserve=reserve)
            except RuntimeError:
                self.fv_detach(); self.fastview = self.fv_attach(os.path.join(self.cache, "fv1")); self.fk_attached = 0
        for mode, name in (("all", "f1x4"), ("", "fv2")):
            try:
                self.gpu_setup(budget, mode)
                return dict(placement=name, budget=budget, reserve=reserve)
            except RuntimeError:
                pass
        if sys.platform == "darwin":
            raise RuntimeError(f"weights do not fit the unified-memory budget ({budget / 1e9:.1f} GB after reserving {reserve / 1e9:.1f} GB "
                               "for the states): neither F1X4 nor FV2 fits; the PCIe hybrid placement does not exist on Apple Silicon")
        if scores is None:
            scores = self.expert_scores()
        rep = self.gpu_setup_hybrid(64e9, reserve_bytes=reserve, scores=scores)
        rep.update(placement="hybrid", reserve=reserve, scores="measured" if scores is not None else "uniform")
        return rep

    def set_kv32(self, on=True):
        """KV caches in fp32 for the states created afterwards (default: bf16 bits, lossless in the bf16 flow)."""
        lib().fm_ink_set_kv32(self.h, 1 if on else 0)

    def expert_counts(self):
        out = np.zeros((self.c["n_layers"], self.c["n_exp"]), np.int64)
        if lib().fm_ink_expert_counts(self.h, out.ctypes.data) < 0:
            raise RuntimeError("fm_ink_expert_counts failed: " + qn._err())
        return out

    def expert_counts_reset(self):
        lib().fm_ink_expert_counts_reset(self.h)

    def gpu_use(self, on=True):
        lib().fm_ink_gpu_use(self.h, 1 if on else 0)
        self._gpu_on = bool(on)

    def gpu_graphs(self, on=True):
        lib().fm_ink_gpu_graphs(self.h, 1 if on else 0)

    @staticmethod
    def prof(on=True):
        """Per-kernel GPU timing (CUDA events, one synchronisation per launch): use with gpu_graphs(False)."""
        lib().fm_ink_prof(int(on))

    @staticmethod
    def prof_get():
        buf = ctypes.create_string_buffer(1 << 16); lib().fm_ink_prof_get(buf, 1 << 16)
        out = {}
        for line in buf.value.decode().splitlines():
            k, ms, n = line.rsplit(" ", 2); out[k] = dict(ms=float(ms), calls=int(n))
        return out

    def gpu_stats(self):
        a = (ctypes.c_double * 4)(); lib().fm_ink_gpu_stats(self.h, a, 4)
        return dict(zip(("launches", "graph_launches", "graph_captures", "resident_bytes"), list(a)))

    def forward_greedy(self, state, tokens):
        """Forward + argmax of the last logits (on the GPU only the token id is downloaded)."""
        toks = np.ascontiguousarray(tokens, dtype=np.int32); nx = ctypes.c_int32(0)
        if lib().fm_ink_forward_greedy(self.h, state.h, toks.ctypes.data, len(toks), ctypes.byref(nx)):
            raise RuntimeError("fm_ink_forward_greedy failed: " + qn._err())
        return int(nx.value)

    def forward_sample(self, state, tokens, temperature, cut=30.0):
        """GPU graph forward + sampling candidates of the last token, computed on the device: the tokens whose logit is within
        cut * temperature of the max (ids, logits), the max, and the mass of all the others, sum exp((x - max) / T). Returns
        (ids, logits, max, tail) or, when there are too many candidates, (None, full logit row, None, None)."""
        if not hasattr(self, "_sbuf"):
            self._sbuf = (np.empty(32768, np.int32), np.empty(32768, np.float32), np.empty(self.vocab, np.float32), np.empty(4, np.float64))
        ci, cv, full, info = self._sbuf
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if lib().fm_ink_forward_sample(self.h, state.h, toks.ctypes.data, len(toks), float(temperature), float(cut),
                                       ci.ctypes.data, cv.ctypes.data, full.ctypes.data, info.ctypes.data):
            raise RuntimeError("fm_ink_forward_sample failed: " + qn._err())
        n = int(info[0])
        if n > int(info[3]):
            return None, full.copy(), None, None
        return ci[:n].copy(), cv[:n].copy(), float(info[1]), float(info[2])

    def forward_sample_full(self, state, tokens, temperature, cut=30.0):
        """forward_sample + the whole logit row (W2 logprobs: exact top-k): -> ((ids, logits, max, tail) as forward_sample, row)"""
        if not hasattr(self, "_sbuf"):
            self._sbuf = (np.empty(32768, np.int32), np.empty(32768, np.float32), np.empty(self.vocab, np.float32), np.empty(4, np.float64))
        ci, cv, full, info = self._sbuf
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if lib().fm_ink_forward_sample_full(self.h, state.h, toks.ctypes.data, len(toks), float(temperature), float(cut),
                                            ci.ctypes.data, cv.ctypes.data, full.ctypes.data, info.ctypes.data):
            raise RuntimeError("fm_ink_forward_sample_full failed: " + qn._err())
        n = int(info[0]); row = full.copy()
        if n > int(info[3]):
            return (None, row, None, None), row
        return (ci[:n].copy(), cv[:n].copy(), float(info[1]), float(info[2])), row

    def verify(self, state, tokens, temperature=0.0, cut=30.0, want_logits=False):
        """Speculative verification pass (GPU graph): tokens = [last emitted token, drafts...] (1..16), every row computed
        (bit-identical to token-by-token decoding). temperature <= 0: returns the argmax ids of the T rows; else a list of
        T sampling candidates (ids, logits, max, tail) or (None, full row, None, None), as forward_sample. The pass stays
        pending until spec_commit(state, n). want_logits: also returns the [T, V] logits (tests)."""
        toks = np.ascontiguousarray(tokens, dtype=np.int32); T = len(toks)
        lg = np.empty((T, self.vocab), np.float32) if want_logits else None
        if temperature <= 0:
            ids = np.empty(T, np.int32)
            r = lib().fm_ink_verify(self.h, state.h, toks.ctypes.data, T, 0, 0.0, float(cut), ids.ctypes.data, None, None, None, None,
                                    lg.ctypes.data if want_logits else None)
            if r:
                raise RuntimeError("fm_ink_verify failed: " + qn._err())
            out = [int(x) for x in ids]
        else:
            if getattr(self, "_vbuf_T", 0) < T:
                self._vbuf = (np.empty((16, 32768), np.int32), np.empty((16, 32768), np.float32), np.empty((16, self.vocab), np.float32), np.empty((16, 4), np.float64))
                self._vbuf_T = 16
            ci, cv, full, info = self._vbuf
            r = lib().fm_ink_verify(self.h, state.h, toks.ctypes.data, T, 1, float(temperature), float(cut), None, ci.ctypes.data, cv.ctypes.data,
                                    full.ctypes.data, info.ctypes.data, lg.ctypes.data if want_logits else None)
            if r:
                raise RuntimeError("fm_ink_verify failed: " + qn._err())
            out = []
            for k in range(T):
                n = int(info[k, 0])
                out.append((None, full[k].copy(), None, None) if n > int(info[k, 3]) else (ci[k, :n].copy(), cv[k, :n].copy(), float(info[k, 1]), float(info[k, 2])))
        return (out, lg) if want_logits else out

    def set_fast(self, bits=-1, split=0):
        """Switches of native/ink_fast.inc (bit-identical variants): 1 MSG3, 2 MBAR, 4 ROUTE, 8 BARN, 16 PCF, 32 ATTN; -1 = from
        the environment (FORMIC_INK_FAST, FORMIC_INK_MSG3, ...). split: keys above which the attention is split (0 = keep)."""
        lib().fm_ink_set_fast(self.h, int(bits), int(split))

    @staticmethod
    def get_fast():
        return int(lib().fm_ink_get_fast())

    def spec_commit(self, state, n):
        """Keep the first n tokens of the pending verification pass (convolution histories restored, position += n)."""
        if lib().fm_ink_spec_commit(self.h, state.h, int(n)):
            raise RuntimeError("fm_ink_spec_commit failed: " + qn._err())

    def group_stats(self, state, reset=False):
        """Grouped experts (FORMIC_INK_GROUP): counters since the last reset: jobs (expert matrices read per product), pairs,
        distinct experts, grouped MoE visits."""
        out = (ctypes.c_int * 4)()
        if lib().fm_ink_group_stats(self.h, state.h, out, 1 if reset else 0):
            raise RuntimeError("fm_ink_group_stats failed: " + qn._err())
        return dict(zip(("jobs", "pairs", "distinct", "visits"), list(out)))

    def taps(self, state, T, ids=(5, 23, 41, 48)):
        """DSpark taps of the last GPU pass (rows 0..T-1): [T, len(ids), hidden]; id v = the block-residual partial at the entry
        of visit v (0-based), id = number of visits = the final-norm output."""
        a = np.ascontiguousarray(ids, dtype=np.int32); out = np.empty((len(ids), T, self.hidden), np.float32)
        if lib().fm_ink_taps(self.h, state.h, int(T), a.ctypes.data, len(a), out.ctypes.data):
            raise RuntimeError("fm_ink_taps failed: " + qn._err())
        return np.ascontiguousarray(out.transpose(1, 0, 2))

    def dspark_setup(self, ds_dir, pkg_dir=None):
        """Attach the DSpark drafter (the mtp.* matrices of the package + tables from formic/ink/dspark.py, cached in ds_dir).
        Call it after the GPU setup and before the first pass of any state (the drafter context is written from position 0)."""
        from .dspark import build_tables
        t = build_tables(pkg_dir or self.pkg, ds_dir, int(self.matrix_info(self.matrix_id("llm.unembed"))["m"]))
        self._ds = {k: np.ascontiguousarray(v) for k, v in t.items()}
        d = self._ds
        if lib().fm_ink_dspark_setup(self.h, d["cfg"].ctypes.data, d["fcfg"].ctypes.data, d["alpha"].ctypes.data, d["invf"].ctypes.data,
                                     d["w1"].ctypes.data, d["w1"].shape[0], d["fw"].ctypes.data, d["fb"].ctypes.data, d["fw"].shape[0]):
            raise RuntimeError("fm_ink_dspark_setup failed: " + qn._err())
        return dict(layers=int(d["cfg"][0]), block=int(d["cfg"][7]), taps=d["cfg"][9:13].tolist())

    def dspark_draft(self, state, anchor):
        """Greedy DSpark drafts (block - 1 tokens) after `anchor`, the token at the state's position (not yet processed)."""
        out = np.zeros(16, np.int32)
        n = lib().fm_ink_dspark_draft(self.h, state.h, int(anchor), out.ctypes.data)
        if n < 0:
            raise RuntimeError("fm_ink_dspark_draft failed: " + qn._err())
        return [int(x) for x in out[:n]]

    def set_fwp(self, stages):
        """Phase 1b: stages of the cp.async expert kernel at T = 1 (0 = off, 2 / 3 / 4); the CUDA graphs are re-captured.
        CUDA only: there is no cp.async in Metal (the Metal module carries empty entry points), so macOS refuses stages > 0."""
        if sys.platform == "darwin" and int(stages) > 0:
            raise RuntimeError("set_fwp: the cp.async expert kernels are not ported to Metal (CUDA only)")
        lib().fm_ink_set_fwp(self.h, int(stages))

    def bench_experts(self, ids, variant=0, reps=50):
        """Micro-benchmark of one MoE product over the experts `ids` (matrix ids): variant 0 fw, 2/3/4 cp.async stages,
        9 copy. Returns ms, bytes, GB/s, max difference vs variant 0 (0 = same bits)."""
        ids = np.ascontiguousarray(ids, dtype=np.int32); out = (ctypes.c_double * 4)()
        if lib().fm_ink_bench_experts(self.h, ids.ctypes.data, len(ids), int(variant), int(reps), out):
            raise RuntimeError("fm_ink_bench_experts failed: " + qn._err())
        return dict(ms=out[0], bytes=out[1], gbs=out[2], diff=out[3])

    # ---- W5: vision tower (native/ink_vision*.inc); CPU and GPU bit-identical (criterion VI1)
    def vision_setup(self, weights, gpu=True):
        """weights: {transformers name: float32} (formic.ink.vision.load_weights). Call it after the GPU placement to get the device
        copy (CPU only otherwise)."""
        from .vision import tensor_list
        vc = json.load(open(os.path.join(self.pkg, "aux.config.json")))["vision_config"]
        L = vc["num_hidden_layers"]
        ts = [np.ascontiguousarray(t, np.float32).reshape(-1) for t in tensor_list(weights, L)]
        self._vis_keep = ts
        H = vc["hidden_size"]; I = weights["layers.0.mlp.fc1.weight"].shape[0]; TH = weights["merger.linear_2.weight"].shape[0]
        cfg = np.array([H, L, vc["num_attention_heads"], I, vc.get("native_patch_size", 20), vc.get("adapter_merge_size", 2),
                        vc.get("posemb_grid_size", 32), TH], np.int32)
        fcfg = np.array([vc.get("layer_norm_eps", 1e-5), 1.0 if gpu else 0.0], np.float32)
        ptrs = (ctypes.c_void_p * len(ts))(*[t.ctypes.data for t in ts]); sizes = np.array([t.size for t in ts], np.int64)
        if lib().fm_ink_vision_setup(self.h, cfg.ctypes.data, fcfg.ctypes.data, ptrs, sizes.ctypes.data, len(ts)) != 0:
            raise RuntimeError("fm_ink_vision_setup failed: " + qn._err())
        self.vision_hidden = int(TH)

    def mm_arm(self, rows, row_map):
        """image vectors for the next forward call: token t of the call takes rows[row_map[t]] (row_map[t] = -1: its embedding)"""
        r = np.ascontiguousarray(rows, np.float32).reshape(-1, self.hidden) if len(rows) else np.zeros((1, self.hidden), np.float32)
        mp = np.ascontiguousarray(row_map, np.int32)
        self._mm_keep = (r, mp)
        if lib().fm_ink_mm_arm(self.h, r.ctypes.data, r.shape[0], mp.ctypes.data, mp.size) != 0:
            raise RuntimeError("fm_ink_mm_arm failed: " + qn._err())

    def mm_disarm(self):
        lib().fm_ink_mm_disarm(self.h); self._mm_keep = None

    def vision_forward(self, images, gpu=None):
        """images: [(pixel_values [n, 40, 40, 3], (rows, cols))] -> list of float32 [rows * cols, text hidden]"""
        if gpu is None:
            gpu = bool(getattr(self, "_gpu_on", False))
        grids = np.array([[g[0], g[1]] for _, g in images], np.int32).reshape(-1)
        pix = np.ascontiguousarray(np.concatenate([pv.reshape(-1) for pv, _ in images]), np.float32)
        n = int(sum(g[0] * g[1] for _, g in images))
        out = np.empty((n, self.vision_hidden), np.float32)
        if lib().fm_ink_vision_forward(self.h, len(images), grids.ctypes.data, pix.ctypes.data, out.ctypes.data, 1 if gpu else 0) != 0:
            raise RuntimeError("fm_ink_vision_forward failed: " + qn._err())
        res = []; o = 0
        for _, g in images:
            k = g[0] * g[1]; res.append(out[o:o + k].copy()); o += k
        return res

    # ---- W3: state operations (snapshot to host memory, restore, fork); exact (criterion ST1)
    def snapshot(self, state):
        """-> InkSnapshot: host copy of the state (KV rows in use, convolution histories, DSpark context)"""
        z = lib().fm_ink_snap_save(self.h, state.h)
        if not z:
            raise RuntimeError("fm_ink_snap_save failed: " + qn._err())
        return InkSnapshot(z)

    def mark(self, state):
        """-> InkSnapshot: a resume point of this state (sliding windows and convolution histories; the global KV rows stay on the card)"""
        z = lib().fm_ink_mark_save(self.h, state.h)
        if not z:
            raise RuntimeError("fm_ink_mark_save failed: " + qn._err())
        return InkSnapshot(z)

    def restore(self, state, snap):
        if lib().fm_ink_snap_restore(self.h, state.h, snap.h) != 0:
            raise RuntimeError("fm_ink_snap_restore failed: " + qn._err())

    def fork(self, dst, src):
        """dst := exact copy of src (GPU states: device-to-device)"""
        if lib().fm_ink_state_fork(self.h, dst.h, src.h) != 0:
            raise RuntimeError("fm_ink_state_fork failed: " + qn._err())

    # ---- W4: batch pass over several sequences (native/ink_batch.inc); per-sequence rows bit-identical to running alone
    def batch(self, owner, states, tokens, mode="logits", temperature=1.0, cut=30.0):
        """one GPU pass: tokens[k] (>= 1 token) fed to states[k]. mode "logits" -> [ns, V] last-row logits; "argmax" -> ids;
        "sample" -> per sequence (ids, logits, max, tail) or (None, full row, None, None), as verify()"""
        ns = len(states)
        off = np.zeros(ns + 1, np.int32)
        for k, t in enumerate(tokens):
            off[k + 1] = off[k] + len(t)
        toks = np.ascontiguousarray(np.concatenate([np.asarray(t, np.int32).reshape(-1) for t in tokens]), np.int32)
        hs = (ctypes.c_void_p * ns)(*[s_.h for s_ in states])
        md = {"logits": 0, "argmax": 1, "sample": 2, "verify": 3}[mode]
        nrows = int(off[-1]) if md == 3 else ns          # R1 verify: every row of every sequence (pending until batch_commit)
        lg = np.empty((ns, self.vocab), np.float32) if md == 0 else None
        ids = np.empty(ns, np.int32) if md == 1 else None
        if md in (2, 3):
            if getattr(self, "_bbuf_n", 0) < nrows:
                self._bbuf = (np.empty((nrows, 32768), np.int32), np.empty((nrows, 32768), np.float32), np.empty((nrows, self.vocab), np.float32), np.empty((nrows, 4), np.float64))
                self._bbuf_n = nrows
            ci, cv, full, info = self._bbuf
        else:
            ci = cv = full = info = None
        temps = np.ascontiguousarray(np.broadcast_to(np.asarray(temperature, np.float32), (ns,)), np.float32)   # one per row
        r = lib().fm_ink_batch2(self.h, owner.h, ns, hs, off.ctypes.data, toks.ctypes.data, md, temps.ctypes.data, float(cut),
                               lg.ctypes.data if lg is not None else None, ids.ctypes.data if ids is not None else None,
                               ci.ctypes.data if ci is not None else None, cv.ctypes.data if cv is not None else None,
                               full.ctypes.data if full is not None else None, info.ctypes.data if info is not None else None)
        if r:
            raise RuntimeError("fm_ink_batch failed: " + qn._err())
        if md == 0:
            return lg
        if md == 1:
            return [int(x) for x in ids]
        out = []
        for k in range(nrows):
            n = int(info[k, 0])
            out.append((None, full[k].copy(), None, None) if n > int(info[k, 3]) else (ci[k, :n].copy(), cv[k, :n].copy(), float(info[k, 1]), float(info[k, 2])))
        return out

    def batch_graph(self, on=None):
        """R1 (CG1): CUDA graphs of batch passes (opt-in, FORMIC_BATCH_GRAPH=1; bit-identical). on None = unchanged -> active"""
        if not hasattr(lib(), "fm_batch_graph_set"):
            return False
        lib().fm_batch_graph_set.argtypes = [ctypes.c_void_p, ctypes.c_int]; lib().fm_batch_graph_set.restype = ctypes.c_int
        return bool(lib().fm_batch_graph_set(self.h, -1 if on is None else int(bool(on))))

    def batch_graph_stats(self):
        f = lib().fm_batch_graph_stats; f.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]; f.restype = None
        x = (ctypes.c_int64 * 3)(); f(self.h, x)
        return dict(captured=int(x[0]), graph_passes=int(x[1]), direct_passes=int(x[2]))

    def batch_commit(self, owner, states, keep):
        """R1: after batch(..., mode="verify"): keep the first keep[k] rows of sequence k (histories, DSpark context, position)"""
        ns = len(states); hs = (ctypes.c_void_p * ns)(*[s_.h for s_ in states]); kp = np.ascontiguousarray(keep, np.int32)
        if lib().fm_ink_batch_commit(self.h, owner.h, ns, hs, kp.ctypes.data):
            raise RuntimeError("fm_ink_batch_commit failed: " + qn._err())

    def times(self):
        a = (ctypes.c_double * 8)(); lib().fm_ink_times(self.h, a, 8)
        return dict(zip(("total", "linear", "attn", "moe", "small", "tokens", "weights", "forwards"), list(a)))

    def reset_times(self):
        lib().fm_ink_reset_times(self.h)


class InkSnapshot:
    def __init__(self, h):
        self.h = h

    @property
    def nbytes(self):
        return lib().fm_ink_snap_bytes(self.h)

    @property
    def pos(self):
        return lib().fm_ink_snap_pos(self.h)

    def free(self):
        if getattr(self, "h", None):
            lib().fm_ink_snap_free(self.h); self.h = None

    def __del__(self):
        self.free()


class InkState:
    def __init__(self, model, max_ctx, tg=0, paged=False):
        self.paged = bool(paged)
        if paged:
            self.h = lib().fm_ink_state_new_paged(model.h, int(max_ctx), int(tg))
            if not self.h:
                raise RuntimeError("fm_ink_state_new_paged failed: " + qn._err())
        elif tg:
            self.h = lib().fm_ink_state_new_tg(model.h, int(max_ctx), int(tg))
            if not self.h:
                raise RuntimeError("fm_ink_state_new_tg failed: " + qn._err())
        else:
            self.h = lib().fm_ink_state_new(model.h, int(max_ctx))
        self.max_ctx = max_ctx

    @property
    def tg(self):
        return lib().fm_ink_state_tg(self.h)

    @property
    def pos(self):
        return lib().fm_ink_state_pos(self.h)

    def reset(self):
        lib().fm_ink_state_reset(self.h)

    def nbytes(self):
        return lib().fm_ink_state_bytes(self.h)

    def free(self):
        if getattr(self, "h", None):
            lib().fm_ink_state_free(self.h); self.h = None

    def __del__(self):
        self.free()

    def dev_bytes(self):
        """R1: (device bytes of the state's own buffers, KV pages it holds)"""
        n = ctypes.c_int(0); b = lib().fm_ink_state_dev_bytes(self.h, ctypes.byref(n))
        return b, n.value
