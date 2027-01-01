"""ctypes binding of the Qwen4 (Formic V2) model of the core library (fm_q4_* of native/q4.inc). The model handle is a Model of
the core, so the generic methods of formic.native.Model (FV2 build / attach / verify, GPU init / placement, matrix access, fused
decode + GEMV) apply unchanged.

State of the port (5 Dec 2026): the native side loads the package (20 894 E8 matrices, index of decoder states) and computes
every E8 linear; the text graph itself still runs in Python (`Q4Engine`, the graph of formic/q4/ref.py with its E8 linears routed to
the core). It is exact with respect to the package (weights are never densified: decoded during the products) but slow: it is
the test rig of the native graph to come (native/q4.inc, then q4_gpu.inc), not the final engine. See docs/PLAN_PORTAGE_QWEN4.md.
"""
import ctypes, os
import numpy as np
from .. import native as qn
from .pkg import Q4Package, text_config
from .ref import Q4Ref, F32

i32 = ctypes.c_int32; f32 = ctypes.c_float; SWEEP_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)


class FmQ4Config(ctypes.Structure):
    _fields_ = [(n, i32) for n in ("hidden", "n_layers", "vocab", "n_heads", "n_kv", "head_dim", "lin_nk", "lin_nv", "lin_dk", "lin_dv", "conv_k",
                                    "n_exp", "top_k", "inter", "shared_inter", "hc_count", "hc_lowrank", "rot_dim", "idx_heads", "idx_kv", "idx_hd",
                                    "idx_budget", "idx_group", "ple_layer", "ple_embed", "ple_conv_k", "ple_dil", "gate_sigmoid", "bf16_flow")] + \
              [("pad", i32 * 3), ("eps", f32), ("rope_theta", f32), ("fpad", f32 * 6), ("layer_is_attn", i32 * 128)]


_sig_done = False


def lib():
    global _sig_done
    L = qn.lib()
    if not _sig_done:
        vp = ctypes.c_void_p
        for name, (args, res) in {
            "fm_q4_load": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(FmQ4Config), i32, i32, i32], vp), "fm_q4_free": ([vp], None),
            "fm_q4_info": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32), "fm_q4_api_version": ([], i32),
            # native blocks of the text graph (optional: a core built before they were written does not have them)
            "fm_q4_hc": ([vp, i32, i32, vp, i32, vp, vp], i32), "fm_q4_inject": ([vp, vp, vp, vp, i32, vp], i32),
            "fm_q4_moe": ([vp, i32, vp, i32, vp, vp, vp], i32), "fm_q4_expert_counts": ([vp, vp, i32], i32),
            "fm_q4_gdn": ([vp, i32, vp, i32, vp, vp, vp], i32),
            # native graph (7 Dec 2026): package + MTP block, PLE table, states, forward, verification, MTP drafter
            "fm_q4_load2": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(FmQ4Config), i32, i32, i32, ctypes.c_char_p], vp),
            "fm_q4_has_mtp": ([vp], i32),
            "fm_q4_ple_open": ([vp, ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, i32, f32, i32, i32, i32, vp, vp, vp], i32),
            "fm_q4_ple_indices": ([vp, vp, i32, vp, vp], i32),
            "fm_q4_state_new": ([vp, i32], vp), "fm_q4_state_free": ([vp], None), "fm_q4_state_reset": ([vp, vp], None),
            "fm_q4_state_pos": ([vp], i32), "fm_q4_state_mtp_n": ([vp], i32), "fm_q4_state_set_mtp_n": ([vp, i32], i32),
            "fm_q4_forward": ([vp, vp, vp, i32, vp, vp, i32, i32], i32), "fm_q4_verify": ([vp, vp, vp, i32, vp, vp], i32),
            "fm_q4_spec_commit": ([vp, vp, i32], i32), "fm_q4_mtp": ([vp, vp, vp, i32, vp, vp, vp], i32),
            "fm_q4_streams": ([vp, vp, i32, i32, vp], i32), "fm_q4_set_chunk": ([vp, i32], None),
            "fm_q4_forward_ids": ([vp, vp, vp, i32, vp, vp, i32, i32], i32),
            "fm_q4_embed_cache": ([vp, ctypes.c_char_p, i32], i32),
            "fm_q4_ple_warm": ([vp, i32], i32), "fm_q4_ple_prefetch": ([vp, vp, vp, i32, i32], None), "fm_q4_set_spec": ([vp, f32, i32], None), "fm_q4_set_ondemand": ([vp, ctypes.c_double, ctypes.c_double], None),
            "fm_q4_set_top_k": ([vp, i32], i32), "fm_q4_blas_keep": ([vp, ctypes.c_double], ctypes.c_double), "fm_q4_mx_keep": ([vp, ctypes.c_double], ctypes.c_double), "fm_q4_set_xcache": ([vp, ctypes.c_double], None), "fm_q4_set_ahead": ([vp, vp, vp, i32, i32], i32), "fm_q4_host_lockable": ([vp, ctypes.c_double], ctypes.c_double), "fm_q4_xc_stats": ([vp, ctypes.POINTER(ctypes.c_double), i32, i32], i32),
            "fm_q4_spec_prefill": ([vp, vp, vp, i32, i32, vp, vp], i32), "fm_q4_spec_step": ([vp, vp, vp, i32, i32, vp, vp, vp], i32),
            "fm_q4_spec_prefill_logits": ([vp, vp, vp, i32, vp], i32),
            "fm_q4_feed": ([vp, vp, vp, i32, i32], i32), "fm_q4_state_read_info": ([vp, vp], i32), "fm_q4_vision_open": ([vp, ctypes.c_char_p, i32], i32), "fm_q4_has_vision": ([vp], i32),
            "fm_q4_vision_forward": ([vp, vp, i32, vp, i32, vp], i32), "fm_q4_vision_forward_gpu": ([vp, vp, i32, vp, i32, vp], i32), "fm_q4_vision_gpu_bytes": ([vp, i32], ctypes.c_double), "fm_q4_vision_times": ([vp, vp], i32), "fm_q4_set_mrope": ([vp, i32, i32], None),
            "fm_q4_mm_arm": ([vp, vp, i32, i32, vp, vp, vp, i32, i32], i32), "fm_q4_state_snapshot": ([vp, vp], i32), "fm_q4_state_restore": ([vp, vp], i32),
            "fm_q4_state_ckpt_bytes": ([vp, vp], ctypes.c_int64), "fm_q4_state_save": ([vp, vp, vp, ctypes.c_int64], ctypes.c_int64), "fm_q4_state_load": ([vp, vp, vp, ctypes.c_int64], i32), "fm_q4_state_fork": ([vp, vp, vp, i32], i32), "fm_q4_state_read_block": ([vp, vp, i32], None), "fm_q4_read_mode": ([vp, ctypes.POINTER(ctypes.c_int)], i32),
            "fm_q4_state_snapshot_pos": ([vp], i32),
            "fm_q4_state_thread": ([vp, vp, i32], i32), "fm_q4_state_park_bytes": ([vp, vp], ctypes.c_int64), "fm_q4_state_park": ([vp, vp, vp, ctypes.c_int64], ctypes.c_int64),
            "fm_q4_state_unpark": ([vp, vp, vp, ctypes.c_int64], i32),
            "fm_q4_topk_prefill": ([vp, vp, vp, i32, i32, vp, vp], i32), "fm_q4_topk_verify": ([vp, vp, vp, i32, i32, vp, vp], i32),
            "fm_q4_topk_feed": ([vp, vp, i32, vp, i32, i32, vp, vp], i32), "fm_q4_topk_unchain": ([vp, vp, i32], i32), "fm_q4_spec_feed": ([vp, vp, i32, vp, i32, i32, vp], i32),
            "fm_q4_times": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32),
            "fm_q4_group_sweep": ([vp, vp, i32, vp, vp, vp, vp, vp, SWEEP_CB, vp], i32),
            "fm_q4_vm_open": ([vp, ctypes.c_double, ctypes.c_double], i32), "fm_q4_vm_info": ([vp, i32, ctypes.POINTER(ctypes.c_double)], i32), "fm_q4_state_trim": ([vp, vp, i32], i32), "fm_q4_state_blocks": ([vp], i32),
            "fm_q4_xh_stats": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32),
            # several conversations in one pass (native/q4_multi.inc)
            "fm_q4_group_new": ([vp, i32], vp), "fm_q4_group_free": ([vp], None), "fm_q4_group_bytes": ([vp], ctypes.c_double), "fm_q4_group_rows": ([vp], i32), "fm_q4_state_new_light": ([vp, i32], vp),
            "fm_q4_group_read": ([vp, vp, vp, vp, i32, i32], i32), "fm_q4_group_verify": ([vp, vp, i32, vp, vp, vp, i32, vp, vp], i32),
            "fm_q4_group_commit": ([vp, vp, i32, vp, vp], i32), "fm_q4_group_feed": ([vp, vp, i32, vp, vp, vp, vp, vp, i32, vp, vp], i32),
            "fm_q4_set_segments": ([vp], i32), "fm_q4_seg_cols": ([vp, i32], i32),
            # GPU graph (native/q4_gpu.inc)
            "fm_q4_gpu_setup": ([vp, ctypes.c_char_p, i32, ctypes.c_double], i32), "fm_q4_gpu_enable": ([vp, i32], None),
            "fm_q4_gpu_info": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32), "fm_q4_gstate_bytes": ([vp], ctypes.c_double),
            "fm_q4_gpu_times": ([vp, ctypes.POINTER(ctypes.c_double), i32, i32], i32), "fm_q4_gpu_nop": ([vp, i32, i32, i32, i32], ctypes.c_double),
            "fm_q4_gpu_option": ([vp, ctypes.c_char_p, i32, i32, i32], i32), "fm_q4_gpu_switches": ([vp, ctypes.POINTER(i32), i32], i32), "fm_q4_gpu_id": ([vp, ctypes.POINTER(ctypes.c_double)], i32), "fm_q4_gpu_prof": ([vp, i32], None), "fm_q4_gpu_prof_text": ([vp, ctypes.c_char_p, i32], i32),
            "fm_q4_gpu_setup2": ([vp, ctypes.c_char_p, i32, ctypes.c_double, vp, i32, ctypes.POINTER(ctypes.c_double)], i32),
            "fm_q4_expert_bytes": ([vp, vp, vp], i32),
        }.items():
            fn = getattr(L, name, None)
            if fn is None:
                continue
            fn.argtypes = args; fn.restype = res
        _sig_done = True
    return L


def make_config(config_json, layers=None):
    """layers: keep only the first `layers` decoder layers (TEST ONLY: a truncated graph of the real package for small GPUs;
    the final mixer and lm_head still apply)."""
    c = text_config(config_json); raw = c["raw"]; cfg = FmQ4Config()
    if layers:
        c = dict(c); c["n_layers"] = int(layers); c["layer_types"] = c["layer_types"][:int(layers)]
    for k in ("hidden", "n_layers", "vocab", "n_heads", "n_kv", "head_dim", "lin_nk", "lin_nv", "lin_dk", "lin_dv", "conv_k", "n_exp", "top_k", "inter",
              "shared_inter", "hc_count", "hc_lowrank"):
        setattr(cfg, k, int(c[k]))
    cfg.rot_dim = int(c["head_dim"] * c["partial_rotary"]); cfg.idx_heads = raw["indexer_n_heads"]; cfg.idx_kv = raw["indexer_kv_heads"]
    cfg.idx_hd = raw["indexer_head_dim"]; cfg.idx_budget = raw["indexer_budget"]; cfg.idx_group = raw["indexer_compress_ratio"]
    ids = c["ple_layer_ids"]
    if len(ids) > 1: raise ValueError("more than one PLE layer: not supported")
    cfg.ple_layer = int(ids[0]) if ids else 0; cfg.ple_embed = raw.get("ple_embed_dim", c["hidden"]); cfg.ple_conv_k = raw.get("ple_conv_kernel_size", 4)
    cfg.ple_dil = raw.get("ngram_size", 3); cfg.gate_sigmoid = 1 if c["output_gate"] == "sigmoid" else 0; cfg.bf16_flow = 1
    cfg.eps = c["eps"]; cfg.rope_theta = c["rope_theta"]
    if len(c["layer_types"]) != c["n_layers"] or any(x not in ("linear_attention", "full_attention") for x in c["layer_types"]):
        raise ValueError("unsupported layer_types")
    for i, x in enumerate(c["layer_types"]): cfg.layer_is_attn[i] = 1 if x == "full_attention" else 0
    return c, cfg


class Q4Model(qn.Model):
    """Formic V2 package opened by the core. Same cache layout as the other models: <cache>/fe8_index_v1.bin, <cache>/fv1/."""

    def __init__(self, core_dir, cache_dir, config, threads=0, page_bytes=65536, check_crc=False, mtp_dir=None, layers=None, top_k=None):
        self.pkg = core_dir; self.cache = cache_dir; self.package = Q4Package(core_dir, config=config)
        self.c, self.cfg = make_config(self.package.config, layers); self.top_k_model = int(self.c["top_k"])
        if top_k:                                                   # experts per token other than the model's (formic.q4.engine: experts)
            self.cfg.top_k = int(top_k); self.c = dict(self.c); self.c["top_k"] = int(top_k)
        os.makedirs(cache_dir, exist_ok=True); self.mtp_dir = mtp_dir; self._states = []; self.ple = None
        L = lib()
        if int(threads) <= 0:
            # the CPUs this process may really use (affinity, container quota), not the cores the machine shows: a pod that
            # shows 256 cores for a quota of 7 ran 256 threads and crawled (vision tower, CPU parts; 2026-12-11)
            from ..planner import usable_cpus
            threads = usable_cpus()
        self.threads = int(threads)
        if hasattr(L, "fm_q4_load2"):
            self.h = L.fm_q4_load2(core_dir.encode("utf-8"), cache_dir.encode("utf-8"), ctypes.byref(self.cfg), int(threads), int(page_bytes), 1 if check_crc else 0,
                                   (mtp_dir or "").encode("utf-8"))
        else: self.h = L.fm_q4_load(core_dir.encode("utf-8"), cache_dir.encode("utf-8"), ctypes.byref(self.cfg), int(threads), int(page_bytes), 1 if check_crc else 0)
        if not self.h:
            raise RuntimeError("fm_q4_load failed: " + qn._err())
        self.vocab = self.c["vocab"]; self.hidden = self.c["hidden"]; self.n_layers = self.c["n_layers"]; self._ids = {}
        self.hc = self.c["hc_count"]; self.mtp_on = bool(mtp_dir) and bool(L.fm_q4_has_mtp(self.h))

    # ---- multimodal input
    def vision_open(self, vision_dir, heads):
        """Load the vision tower of the package (annexes/vision); returns its number of blocks."""
        r = lib().fm_q4_vision_open(self.h, vision_dir.encode("utf-8"), int(heads))
        if r < 0: raise RuntimeError("vision tower: " + qn._err())
        mr = (self.c["raw"].get("rope_parameters") or {}).get("mrope_section") or [11, 11, 10]
        lib().fm_q4_set_mrope(self.h, int(mr[1]), int(mr[2]))
        return r

    @property
    def has_vision(self): return bool(getattr(self, "h", None)) and bool(lib().fm_q4_has_vision(self.h))

    def vision_gpu_bytes(self, n):
        """video memory an image of n patches needs for a moment (native/q4_vision.inc); 0: this machine computes images on the processor"""
        f = getattr(lib(), "fm_q4_vision_gpu_bytes", None)
        return int(f(self.h, int(n))) if f is not None and self.has_vision else 0

    def vision_forward(self, patches, grids, gpu=None):
        """patches [N, 3*T*P*P] (normalised pixels, bf16 values), grids [(t, h, w)] in patches -> [N/4, hidden] visual tokens.
        On the graphics card when there is room for it (from the thread that owns it), else on the processor; gpu: True or False to insist."""
        p = np.ascontiguousarray(patches, F32); g = np.ascontiguousarray(grids, np.int32).reshape(-1, 3)
        out = np.empty((p.shape[0] // 4, self.hidden), F32); self.vision_note = None
        if gpu is not False and self.vision_gpu_bytes(p.shape[0]):
            r = lib().fm_q4_vision_forward_gpu(self.h, _p(p), p.shape[0], _p(g), g.shape[0], _p(out))
            if r == 0: return out
            self.vision_note = qn._err()
            if r < 0 or gpu: raise RuntimeError("vision tower: " + self.vision_note)
        if lib().fm_q4_vision_forward(self.h, _p(p), p.shape[0], _p(g), g.shape[0], _p(out)) != 0: raise RuntimeError("vision tower: " + qn._err())
        return out

    def close(self):
        for st in list(getattr(self, "_states", [])): st.close()
        if getattr(self, "h", None):
            lib().fm_q4_free(self.h); self.h = None

    # ---- native graph
    def open_cache(self, check_crc=False):
        """Attach the FV2 views of the cache (formic.q4.prepare) and fix the segmentation of every product: the numeric
        contract of the native graph. Every matrix needs its view (the embedding excepted)."""
        fvdir = os.path.join(self.cache, "fv1")
        if not os.path.isdir(fvdir): raise RuntimeError(f"no FV2 cache in {self.cache}: run `python -m formic.q4.prepare` first")
        self.fv_attach(fvdir, check_crc=check_crc)
        missing = lib().fm_q4_set_segments(self.h)
        if missing < 0: raise RuntimeError(qn._err())
        if missing: raise RuntimeError(f"{missing} matrices have no FV2 view in {fvdir}: run `python -m formic.q4.prepare`")
        return self

    def embed_cache(self, path=None, build=None):
        """Dense embedding rows (<cache>/embed_bf16.bin): built once, then a token embedding is one page read."""
        path = path or os.path.join(self.cache, "embed_bf16.bin")
        if build is None: build = not os.path.exists(path)
        if lib().fm_q4_embed_cache(self.h, path.encode("utf-8"), 1 if build else 0) != 0: raise RuntimeError(qn._err())
        return path

    def ple_open(self, table):
        """Attach the PLE table (formic.q4.ple_table.PleTable, cache built): the core then reads the n-gram rows itself."""
        from .ref import _nth_prime_after, _layer_multipliers
        raw = self.c["raw"]; n = raw["ngram_size"]; hp = raw["heads_per_ngram"]; heads = (n - 1) * hp
        if table._mm is None: table.open()
        sizes = []; offs = []; tot = 0
        for h in range(heads):
            sz = _nth_prime_after(raw["ngram_vocab_size_base"] - 1, h + 1); sizes.append(sz); offs.append(tot); tot += sz
        mult = _layer_multipliers(raw["vocab_size"], n, 0, raw.get("seed", 1234))
        eos = raw["eos_token_id"]; eos = eos[0] if isinstance(eos, list) else eos
        a_s = np.array(sizes, np.int64); a_o = np.array(offs, np.int64); a_m = np.array(mult, np.uint64)
        if lib().fm_q4_ple_open(self.h, table.cache_path.encode("utf-8"), int(table._mm.offset), int(table.rows_total), int(table.dim), float(table.half_step),
                                heads, n, int(eos), _p(a_s), _p(a_o), _p(a_m)) != 0:
            raise RuntimeError(qn._err())
        self.ple = table

    def ple_warm(self, on=True):
        """Read the whole PLE table into the page cache in the background (machines with the memory for it)."""
        lib().fm_q4_ple_warm(self.h, 1 if on else 0)

    def set_spec(self, min_prob=0.0, ple_par=-1):
        """min_prob: the drafts of a pass are chained while the product of their probabilities stays above it (0 = fixed
        depth). ple_par: PLE rows read in parallel (1), one after the other (0), or decided from the measured time (-1)."""
        lib().fm_q4_set_spec(self.h, float(min_prob), int(ple_par))

    def ple_indices(self, toks, ctx=None):
        raw = self.c["raw"]; heads = (raw["ngram_size"] - 1) * raw["heads_per_ngram"]
        t = np.ascontiguousarray(toks, np.int32); out = np.empty((len(t), heads), np.int64)
        c = np.ascontiguousarray(ctx, np.int32) if ctx is not None else None
        if lib().fm_q4_ple_indices(self.h, _p(t), len(t), _p(c), _p(out)) != 0: raise RuntimeError(qn._err())
        return out

    # ---- GPU graph
    def set_ondemand(self, vram_bytes=0, reserve_bytes=0):
        """VRAM of the cache of the experts loaded on demand (tier 3 of a plan); 0 = what is free once the rest is placed,
        minus reserve_bytes for the decoding states and buffers (default 0.35 GB)."""
        lib().fm_q4_set_ondemand(self.h, float(vram_bytes), float(reserve_bytes))

    def set_xcache(self, vram_bytes=0):
        """VRAM of the cache of the tier-5 experts (F1XV copies in host memory, brought to the card when the routing asks for
        them, by the card itself); 0 = what is free once the rest is placed, minus the reserve of a state."""
        lib().fm_q4_set_xcache(self.h, float(vram_bytes))

    def host_lockable(self, want):
        """Bytes of host memory the driver accepts to page-lock now, up to `want` (taken, then given back: about 2 s for 16 GB)."""
        return float(lib().fm_q4_host_lockable(self.h, float(want)))

    def set_ahead(self, path):
        """The fitted correction of the estimate of the next layer's experts (expert_ahead_F14.npz: int8 rows and their scales),
        given to the core before gpu_graph. It only decides what is copied ahead of time to the card, never a result. False when
        the file is missing or of another model (the estimate is then the router of the next layer alone)."""
        try:
            z = np.load(path); AB = (z["ab"].astype(np.float32) * z["scale"][:, :, None]).astype(np.float32); c = np.ascontiguousarray(z["c"], np.float32)
            L, E = int(self.c["n_layers"]), int(self.c["n_exp"])
            if AB.shape != (L - 1, E, 2 * E) or c.shape != (L - 1, E): return False
            AB = np.ascontiguousarray(AB); return lib().fm_q4_set_ahead(self.h, _p(AB), _p(c), L, E) == 0
        except (OSError, KeyError, ValueError): return False

    def xc_stats(self, reset=False):
        """Expert cache (tier 5): slots, slot_bytes, experts, host_bytes, then since the last reset: resident (selections that
        found their expert in VRAM), copied (experts brought over the bus), from_host (experts read in host memory because
        the pool was full), bytes_copied, ahead (experts copied before the layer selected them, not counted in copied), bytes_ahead."""
        a = (ctypes.c_double * 10)()
        if lib().fm_q4_xc_stats(self.h, a, 10, 1 if reset else 0) < 0: raise RuntimeError(qn._err())
        return dict(zip(["slots", "slot_bytes", "experts", "host_bytes", "resident", "copied", "from_host", "bytes_copied", "ahead", "bytes_ahead"], list(a)))

    def vm_open(self, keep, most=0.0):
        """The reserve of video memory shared by the conversations of a group and the experts (native/q4_vm.inc): the free memory but
        `keep` bytes, at most `most` bytes. Returns its blocks (0: not on this machine, each conversation has its own memory)."""
        n = lib().fm_q4_vm_open(self.h, float(keep), float(most))
        if n < 0: raise RuntimeError(qn._err())
        return n

    def vm_info(self, positions=0):
        """blocks, free (still used by the experts), block_bytes, slots, slots_min, need (blocks of the caches of `positions` positions)."""
        a = (ctypes.c_double * 6)(); lib().fm_q4_vm_info(self.h, int(positions), a)
        return dict(zip(["blocks", "free", "block_bytes", "slots", "slots_min", "need"], [int(x) for x in a]))

    def xh_stats(self, reset=False):
        """Experts missing from the card computed by the processor (native/q4_xh.inc) since the last reset: experts, layers it
        worked for, threads (0: off), seconds from the call of the card to the answer."""
        f = getattr(lib(), "fm_q4_xh_stats", None); a = (ctypes.c_double * 4)()
        if f is not None: f(self.h, a, 1 if reset else 0)
        return dict(experts=int(a[0]), layers=int(a[1]), threads=int(a[2]), seconds=float(a[3]))

    def gpu_graph(self, device=0, budget_bytes=0, plan=None):
        """Place the model in VRAM and switch the forward to the GPU graph (bit-identical to the CPU graph). plan: tier of each
        expert [layers (+ MTP), n_exp] (formic.q4.placement: 0 F1X4, 1 FV2 in VRAM, 2 FV2 on the host, 3 on demand, 4 F1XV, 5 F1XV cached in VRAM;
        None = every expert in F1X4). The cache must be open
        (open_cache). Returns the device name; self.placement holds the report."""
        if plan is None:
            os.environ.setdefault("FORMIC_CUBLAS", qn.cublas_path())          # the native core loads cuBLAS from there (prompt reading)
            if lib().fm_q4_gpu_setup(self.h, qn.nvrtc_path().encode("utf-8"), int(device), float(budget_bytes)) != 0:
                raise RuntimeError("Qwen4 GPU graph: " + qn._err())
            self.placement = None
        else:
            t = np.ascontiguousarray(plan, np.uint8); rep = (ctypes.c_double * 9)()
            os.environ.setdefault("FORMIC_CUBLAS", qn.cublas_path())
            if lib().fm_q4_gpu_setup2(self.h, qn.nvrtc_path().encode("utf-8"), int(device), float(budget_bytes), _p(t), int(t.size), rep) != 0:
                raise RuntimeError("Qwen4 GPU graph: " + qn._err())
            self.placement = dict(experts=[int(rep[0]), int(rep[1]), int(rep[2])], bytes_fixed=rep[3], bytes_fv2_vram=rep[4], bytes_fv2_host=rep[5], vram_free=rep[6],
                                  experts_f1xv=int(rep[7]), bytes_f1xv=rep[8])
        self.gpu_on = True
        return qn.lib().fm_gpu_name(self.h).decode()

    def expert_bytes(self):
        """(sizes [rows, n_exp, 3] = bytes of each expert at fixed width / as FV2 / in F1XV (0: not offered), bytes of the other
        matrices at fixed width); rows = layers (+ 1 for the MTP block)."""
        rows = self.n_layers + (1 if self.mtp_on else 0); out = np.zeros((rows, self.c["n_exp"], 3), np.float64); o = np.zeros(1, np.float64)
        if lib().fm_q4_expert_bytes(self.h, _p(out), _p(o)) < 0: raise RuntimeError(qn._err())
        return out, float(o[0])

    def gpu_enable(self, on=True):
        lib().fm_q4_gpu_enable(self.h, 1 if on else 0); self.gpu_on = bool(on)

    def gpu_graph_info(self):
        a = (ctypes.c_double * 17)(); lib().fm_q4_gpu_info(self.h, a, 17)
        return dict(zip(["weight_bytes", "small_bytes", "f1x4", "fx8", "launches", "graph_launches", "graph_captures", "syncs", "fx6",
                         "od_slots", "od_hits", "od_misses", "od_upload_bytes", "od_build_s", "od_wait_s", "od_enqueue_s", "f1xv"], list(a)))

    def gpu_times(self, reset=True):
        """Wall clock of the host side of the GPU passes since the last reset (seconds; calls)."""
        a = (ctypes.c_double * 12)(); lib().fm_q4_gpu_times(self.h, a, 12, 1 if reset else 0)
        k = ["pass_inputs", "pass_ple_rows", "pass_launch", "pass_wait", "mtp_inputs", "mtp_launch", "mtp_wait", "commit", "passes", "mtp_calls", "commits"]
        return dict(zip(k, list(a)[:11]))

    def gpu_nop(self, n=700, blocks=1, graph=True, reps=50):
        """Microseconds per launch of an empty kernel (n launches in a CUDA graph, or direct): the floor of a launch."""
        return float(lib().fm_q4_gpu_nop(self.h, int(n), int(blocks), 1 if graph else 0, int(reps)))

    def blas_keep(self, max_bytes):
        """bf16 copies of the dense matrices kept on the card for the cuBLAS prompt reading (up to max_bytes); bytes kept"""
        f = getattr(lib(), "fm_q4_blas_keep", None)
        if f is None: return 0.0
        r = float(f(self.h, float(max_bytes)))
        if r < 0: raise RuntimeError(qn._err())
        return r

    def mx_keep(self, max_bytes):
        """bf16 copies of the routed experts of whole layers kept on the card for the prompt reading on the matrix units (Metal;
        up to max_bytes, from the first layer); bytes kept"""
        f = getattr(lib(), "fm_q4_mx_keep", None)
        if f is None: return 0.0
        r = float(f(self.h, float(max_bytes)))
        if r < 0: raise RuntimeError(qn._err())
        return r

    def set_top_k(self, k):
        """experts per token for every later pass (before the decoding states are first used)"""
        if lib().fm_q4_set_top_k(self.h, int(k)) != 0: raise RuntimeError(qn._err())
        self.c = dict(self.c); self.c["top_k"] = int(k)

    def gpu_option(self, name, value=None, compile=False):
        """Set one switch of the GPU graph live (value None: back to the environment / default). Same tokens whatever the value."""
        if lib().fm_q4_gpu_option(self.h, name.encode(), 0 if value is None else int(value), 1 if compile else 0, 1 if value is None else 0) != 0:
            raise RuntimeError(qn._err())

    def draft_head(self, spec):
        """The drafts' own lm_head on the GPU (Metal; MTP drafts only, the verification keeps the exact one): spec "" / None = none,
        "q4" = the whole vocabulary in 4-bit codes, "first:N" = the N first token ids (the vocabulary is roughly ordered by frequency),
        "top:N" = the N most frequent tokens of formic/draft_vocab.json. Returns the bytes it takes."""
        L = qn.lib(); L.fm_draft_head_free(self.h)
        if spec:
            ids = None
            if spec.startswith("first:"): ids = np.arange(min(int(spec[6:]), self.vocab), dtype=np.int32)
            elif spec.startswith("top:"):
                import json, os
                r = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "draft_vocab.json")))["ranked_ids"]
                ids = np.array(sorted(x for x in r[:int(spec[4:])] if 0 <= x < self.vocab), dtype=np.int32)
            elif spec != "q4": raise ValueError("draft head: '', 'q4', 'first:N' or 'top:N'")
            nb = L.fm_draft_head_build(self.h, None if ids is None else ids.ctypes.data_as(ctypes.c_void_p), 0 if ids is None else len(ids))
            if nb < 0: raise RuntimeError(qn._err())
        else: nb = 0
        self.gpu_option("FORMIC_Q4_DRAFT_HEAD_EPOCH", None)      # (the graphs recorded with the other head are not launched again)
        return float(nb)

    def gpu_switches(self):
        """The switches in force, by environment-variable name (formic.q4.tune)."""
        from .tune import SWITCH_ORDER
        a = (ctypes.c_int * 64)(); n = lib().fm_q4_gpu_switches(self.h, a, 64)
        return {SWITCH_ORDER[i]: int(a[i]) for i in range(min(n, len(SWITCH_ORDER)))}

    def read_mode(self):
        """How the prompts are read: dict(block= rows per block, 0 = by passes of 8; wide= rows per dense launch; tensor_cores=
        the reading is not bit-identical to the reference; on_demand= the experts on demand turn the blocks off)."""
        a = (ctypes.c_int * 12)()
        if lib().fm_q4_read_mode(self.h, a) != 0: return dict(block=0, wide=0, tensor_cores=False, on_demand=False)
        return dict(block=int(a[0]), wide=int(a[1]), tensor_cores=bool(a[2]), on_demand=bool(a[3]), cublas=bool(a[4] & 2),
                    cublas_loaded=bool(a[4] & 1), matrix_experts=bool(a[4] & 4), metal_products=bool(a[4] & 8), int8_products=bool(a[4] & 16), cublas_products=int(a[5]), engine_products=int(a[6]), layers=int(a[7]),
                    merged_layers=int(a[8]), tiled_layers=int(a[9]), fx68_experts=int(a[10]), fv2_experts=int(a[11]))

    def gpu_card(self):
        """(multiprocessors, compute capability, total bytes, free bytes) of the device."""
        a = (ctypes.c_double * 4)()
        if lib().fm_q4_gpu_id(self.h, a) != 0: raise RuntimeError("no GPU backend")
        return int(a[0]), int(a[1]), a[2], a[3]

    def gpu_prof(self, on=True): lib().fm_q4_gpu_prof(self.h, 1 if on else 0)

    def gpu_prof_rows(self):
        """Per-kernel profile gathered since gpu_prof(True): {label: (ms, launches)}."""
        n = lib().fm_q4_gpu_prof_text(self.h, None, 0); buf = ctypes.create_string_buffer(n + 1); lib().fm_q4_gpu_prof_text(self.h, buf, n + 1)
        out = {}
        for ln in buf.value.decode().splitlines():
            k, ms, cnt = ln.rsplit(" ", 2); out[k] = (float(ms), int(cnt))
        return out

    def new_state(self, max_ctx=4096):
        st = Q4State(self, max_ctx); self._states.append(st); return st

    def set_chunk(self, n): lib().fm_q4_set_chunk(self.h, int(n))

    def q4_times(self, reset=False):
        a = (ctypes.c_double * 6)(); lib().fm_q4_times(self.h, a, 1 if reset else 0)
        return dict(zip(["hc", "gdn", "attn", "moe", "ple", "head"], list(a)))

    def __del__(self):
        try: self.close()
        except Exception: pass

    def q4_info(self):
        a = (ctypes.c_double * 7)(); lib().fm_q4_info(self.h, a, 7)
        return dict(zip(["matrices", "index_built", "index_loaded", "index_bytes", "index_build_s", "e8_weights", "matrix_bytes"], list(a)))

    def gemv(self, name, X):
        """Y [T, m] = bf16(W X[t]) for the E8 matrix `name`, by the fused decode + GEMV kernel of the core."""
        i = self._ids.get(name)
        if i is None: i = self._ids[name] = self.matrix_id(name)
        return self.matrix_gemv(i, X)


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p) if a is not None else None


def _host_buffer(n):
    """n bytes of host memory for a parked state: anonymous memory with transparent huge pages where the system allows them
    (Linux, madvise mode). Touching fresh 4 KB pages costs seconds per GB on some hosts (vast.ai pod, 2026-12-15: 2.9 s for
    0.87 GB, 0.72 s with 2 MB pages, 0.07 s for pages already touched: the server reuses its parking buffers)."""
    try:
        import mmap
        mm = mmap.mmap(-1, max(1, int(n)))
        if hasattr(mm, "madvise") and hasattr(mmap, "MADV_HUGEPAGE"): mm.madvise(mmap.MADV_HUGEPAGE)
        return np.frombuffer(mm, np.uint8)[:n]
    except Exception:
        return np.empty(n, np.uint8)


class Q4State:
    """Decoding state of the native graph (per-layer recurrent states, KV caches, PLE context); CPU or device copy."""

    def __init__(self, model, max_ctx, light=False):
        """light: a conversation decoded by a Q4Group (its state only, no buffers of its own to run a pass)."""
        self.m = model; self.max_ctx = int(max_ctx); self.light = bool(light)
        self.h = (lib().fm_q4_state_new_light if light else lib().fm_q4_state_new)(model.h, int(max_ctx))
        if not self.h: raise RuntimeError(qn._err())

    def close(self):
        if getattr(self, "h", None):
            lib().fm_q4_state_free(self.h); self.h = None
            if self in self.m._states: self.m._states.remove(self)

    def reset(self): lib().fm_q4_state_reset(self.m.h, self.h)

    def trim(self, upto):
        """The entries from position upto on are void: their blocks go back to the reserve (Q4Model.vm_open). Returns their number."""
        return lib().fm_q4_state_trim(self.m.h, self.h, int(upto))

    def blocks(self): return lib().fm_q4_state_blocks(self.h)

    def device_bytes(self): return float(lib().fm_q4_gstate_bytes(self.h))

    @property
    def pos(self): return lib().fm_q4_state_pos(self.h)

    @property
    def mtp_n(self): return lib().fm_q4_state_mtp_n(self.h)

    def set_mtp_n(self, n):
        if lib().fm_q4_state_set_mtp_n(self.h, int(n)) != 0: raise RuntimeError(qn._err())

    def forward(self, toks, all_logits=False, rows=None, chunk=0, logits=True):
        """Feed tokens. Returns the logits of the last token [vocab], of every token [n, vocab] (all_logits), or None."""
        t = np.ascontiguousarray(toks, np.int32); n = len(t); V = self.m.vocab
        out = np.empty((n, V) if all_logits else (V,), F32) if logits else None
        r = np.ascontiguousarray(rows, F32) if rows is not None else None
        if lib().fm_q4_forward(self.m.h, self.h, _p(t), n, _p(r), _p(out), 1 if all_logits else 0, int(chunk)) != n: raise RuntimeError(qn._err())
        return out

    def forward_ids(self, toks, all_ids=False, rows=None, chunk=0):
        """Feed tokens; returns the greedy next token of the last one (int) or of every one (array): only ids leave the device."""
        t = np.ascontiguousarray(toks, np.int32); n = len(t); out = np.empty(n if all_ids else 1, np.int32)
        r = np.ascontiguousarray(rows, F32) if rows is not None else None
        if lib().fm_q4_forward_ids(self.m.h, self.h, _p(t), n, _p(r), _p(out), 1 if all_ids else 0, int(chunk)) != n: raise RuntimeError(qn._err())
        return out if all_ids else int(out[0])

    # ---- speculative greedy decoding (exact): see fm_q4_spec_prefill / fm_q4_spec_step
    def spec_prefill(self, toks, depth=1):
        t = np.ascontiguousarray(toks, np.int32); nxt = np.zeros(1, np.int32); dr = np.zeros(16, np.int32)
        nd = lib().fm_q4_spec_prefill(self.m.h, self.h, _p(t), len(t), int(depth), _p(nxt), _p(dr))
        if nd < 0: raise RuntimeError(qn._err())
        return int(nxt[0]), [int(x) for x in dr[:nd]]

    def spec_step(self, nxt, drafts, depth=1):
        """One pass on [nxt] + drafts. Returns (new tokens: those that follow the accepted prefix, new drafts)."""
        t = np.ascontiguousarray([nxt] + list(drafts), np.int32); out = np.zeros(16, np.int32); dr = np.zeros(16, np.int32); nd = np.zeros(1, np.int32)
        n = lib().fm_q4_spec_step(self.m.h, self.h, _p(t), len(t), int(depth), _p(out), _p(dr), _p(nd))
        if n < 0: raise RuntimeError(qn._err())
        return [int(x) for x in out[:n]], [int(x) for x in dr[:int(nd[0])]]

    def spec_prefill_logits(self, toks):
        """Sampled decoding: feed the prompt (with the MTP entries of all its positions but the last). Returns (logits of the
        last position, number of rows of the last pass)."""
        t = np.ascontiguousarray(toks, np.int32); lg = np.empty(self.m.vocab, F32)
        r = lib().fm_q4_spec_prefill_logits(self.m.h, self.h, _p(t), len(t), _p(lg))
        if r < 0: raise RuntimeError(qn._err())
        return lg, r

    def spec_feed(self, row0, next_toks, depth=1):
        """MTP entries of rows row0 .. of the last pass, whose next tokens are next_toks; returns the drafts."""
        t = np.ascontiguousarray(next_toks, np.int32); dr = np.zeros(16, np.int32)
        nd = lib().fm_q4_spec_feed(self.m.h, self.h, int(row0), _p(t), len(t), int(depth), _p(dr))
        if nd < 0: raise RuntimeError(qn._err())
        return [int(x) for x in dr[:nd]]

    def generate(self, prompt, n_new, depth=1, stop=None, on_token=None):
        """Greedy generation with MTP drafts when the block is loaded (depth = drafts per pass, 0 = none). Returns
        (tokens, stats): the tokens are those of the plain greedy decode."""
        nxt, dr = self.spec_prefill(prompt, depth); out = [nxt]; passes = 0; drafted = 0; accepted = 0
        if on_token: on_token(nxt)
        stop = set(stop or ())
        while len(out) < n_new and out[-1] not in stop:
            room = self.max_ctx - self.pos - 1; dr = dr[:max(0, min(len(dr), room))]
            new, dr2 = self.spec_step(out[-1], dr, depth); passes += 1; drafted += len(dr); accepted += len(new) - 1; dr = dr2
            for t in new:
                out.append(t)
                if on_token: on_token(t)
                if len(out) >= n_new or t in stop: break
        return out, dict(passes=passes, drafted=drafted, accepted=accepted, tokens_per_pass=(len(out) - 1) / max(1, passes))

    def read_info(self):
        """How this state reads its prompts (fm_q4_state_read_info): stage buffers, cuBLAS, rows of its blocks and groups."""
        a = (ctypes.c_int * 8)()
        try:
            if lib().fm_q4_state_read_info(self.h, a) != 0: return {}
        except AttributeError: return {}
        return dict(stages=bool(a[0]), cublas=bool(a[1]), block_rows=int(a[2]), mb=int(a[3]), group_rows=int(a[4]), block_fail=bool(a[5]), group_fail=bool(a[6]), pool_slots=int(a[7]))

    def ple_prefetch(self, toks, start=0):
        """The tokens toks will follow what the state was fed: the PLE rows of toks[start:] are asked from the disk now, in the
        background (Windows; no effect elsewhere unless FORMIC_Q4_PLE_AHEAD=1). Changes no result."""
        f = getattr(lib(), "fm_q4_ple_prefetch", None)
        if f is None or not len(toks): return
        t = np.ascontiguousarray(toks, np.int32); f(self.m.h, self.h, _p(t), len(t), int(start))

    def feed(self, toks, next_tok=-1):
        """Feed tokens with nothing computed after the last layer; with the MTP block, its cache entries for these positions
        (next_tok: the token that follows the last one -- required then)."""
        t = np.ascontiguousarray(toks, np.int32)
        if len(t) and lib().fm_q4_feed(self.m.h, self.h, _p(t), len(t), int(next_tok)) != len(t): raise RuntimeError(qn._err())

    def mm_arm(self, p0, pos3, fidx, feats, rdelta):
        """Positions [p0, p0 + n) about to be fed: their 3D rope positions pos3 [n, 3], fidx [n] (row of feats [nf, hidden]
        replacing the token embedding, or -1), rdelta: rope delta of the text positions after them."""
        p3 = np.ascontiguousarray(pos3, np.int32).reshape(-1, 3); fi = np.ascontiguousarray(fidx, np.int32); n = p3.shape[0]
        f = np.ascontiguousarray(feats if feats is not None and len(feats) else np.zeros((1, self.m.hidden)), F32); nf = f.shape[0] if feats is not None and len(feats) else 0
        if lib().fm_q4_mm_arm(self.m.h, self.h, int(p0), n, _p(p3), _p(fi), _p(f), nf, int(rdelta)) != 0: raise RuntimeError(qn._err())

    def snapshot(self):
        """Keep the state as it is at the current position (one snapshot per state); returns the position."""
        r = lib().fm_q4_state_snapshot(self.m.h, self.h)
        if r < 0: raise RuntimeError(qn._err())
        return r

    def restore(self):
        """Back to the snapshot (the tokens fed after it are forgotten); returns its position."""
        r = lib().fm_q4_state_restore(self.m.h, self.h)
        if r < 0: raise RuntimeError(qn._err())
        return r

    @property
    def snapshot_pos(self): return lib().fm_q4_state_snapshot_pos(self.h)

    # ---- checkpoints kept by the caller (any number): the recurrent states at the current position, in host memory
    def checkpoint(self):
        """The state at the current position as bytes (numpy uint8; about 67 MB for Qwen4-35B-A3B). The KV caches are not in
        it: load() is valid as long as the tokens before the checkpoint are still those the state holds."""
        n = int(lib().fm_q4_state_ckpt_bytes(self.m.h, self.h)); buf = np.empty(n, np.uint8)
        if lib().fm_q4_state_save(self.m.h, self.h, _p(buf), n) != n: raise RuntimeError(qn._err())
        return buf

    def set_read_block(self, rows):
        """Rows per prompt-reading block for this state (0: the model's setting, 8 or less: pass by pass). The block buffers
        are sized by it at the first block: 256 rows take about 0.26 GB of VRAM, 64 rows 0.13 GB."""
        lib().fm_q4_state_read_block(self.m.h, self.h, int(rows))

    def fork_from(self, src, n, ckpt):
        """Start this state from the first n tokens of another one: its caches of positions [0, n) are copied, and `ckpt` (a
        checkpoint of `src` taken at position n) gives the recurrent states. `src` is untouched. Returns n."""
        if lib().fm_q4_state_fork(self.m.h, src.h, self.h, int(n)) != int(n): raise RuntimeError(qn._err())
        return self.load(ckpt)

    def load(self, buf):
        """Back to the position of a checkpoint (the tokens fed after it are forgotten); returns that position."""
        b = np.ascontiguousarray(buf, np.uint8); r = lib().fm_q4_state_load(self.m.h, self.h, _p(b), int(b.size))
        if r < 0: raise RuntimeError(qn._err())
        return r

    # ---- parking (servers with more conversations than states): the COMPLETE state -- checkpoint + caches of every position
    @staticmethod
    def can_park(): return getattr(lib(), "fm_q4_state_park", None) is not None

    def bind_thread(self, on=True):
        """The calling thread decodes this state on its own CUDA stream (on=False: back to the shared stream). Several threads,
        each bound to its own state, then decode at once on the card with one copy of the weights (agents in parallel)."""
        if lib().fm_q4_state_thread(self.m.h, self.h, 1 if on else 0) != 0: raise RuntimeError(qn._err())

    def park_bytes(self): return int(lib().fm_q4_state_park_bytes(self.m.h, self.h))

    def park(self, out=None):
        """The whole state at its current position as bytes (numpy uint8): the checkpoint (67 MB) and the caches of every
        position (about 27 KB each for Qwen4-35B-A3B). unpark() puts it into any state of this model whose context holds it.
        out: a buffer to reuse (a view of its first bytes is returned when it is large enough): host pages already touched,
        which a new buffer is not (measured on a vast.ai pod: 11 s to park 0.87 GB into new 4 KB pages, 0.1 s to restore it)."""
        n = self.park_bytes(); buf = out if (out is not None and out.size >= n) else _host_buffer(n)
        if lib().fm_q4_state_park(self.m.h, self.h, _p(buf), int(buf.size)) != n: raise RuntimeError(qn._err())
        return buf[:n]

    def unpark(self, buf):
        """This state becomes the parked one (the conversation it held is forgotten); returns its position."""
        b = np.ascontiguousarray(buf, np.uint8); r = lib().fm_q4_state_unpark(self.m.h, self.h, _p(b), int(b.size))
        if r < 0: raise RuntimeError(qn._err())
        return r

    # ---- sampled decoding with a top-k sampler: the K best logits of a row (decreasing, ties lowest index) instead of the row
    def topk_prefill(self, toks, K):
        """Feed the prompt (MTP entries of every position but the last). Returns (values [K], ids [K] of the last position,
        rows of the last pass)."""
        t = np.ascontiguousarray(toks, np.int32); v = np.empty(K, F32); ix = np.empty(K, np.int32)
        r = lib().fm_q4_topk_prefill(self.m.h, self.h, _p(t), len(t), int(K), _p(v), _p(ix))
        if r < 0: raise RuntimeError(qn._err())
        return v, ix, r

    def topk_verify(self, toks, K):
        """Verification pass: (values [T, K], ids [T, K]); the position moves at commit(n) only."""
        t = np.ascontiguousarray(toks, np.int32); T = len(t); v = np.empty((T, K), F32); ix = np.empty((T, K), np.int32)
        if lib().fm_q4_topk_verify(self.m.h, self.h, _p(t), T, int(K), _p(v), _p(ix)) != T: raise RuntimeError(qn._err())
        return v, ix

    def topk_feed(self, row0, next_toks, K):
        """MTP entries of rows row0 .. of the last pass (next tokens next_toks), then the top-k of the block for the token
        after them: (values [K], ids [K]), or None without an MTP block. row0 < 0: chained draft (one token)."""
        t = np.ascontiguousarray(next_toks, np.int32); v = np.empty(K, F32); ix = np.empty(K, np.int32)
        r = lib().fm_q4_topk_feed(self.m.h, self.h, int(row0), _p(t), len(t), int(K), _p(v), _p(ix))
        if r < 0: raise RuntimeError(qn._err())
        return (v, ix) if r else None

    def topk_unchain(self, k):
        if lib().fm_q4_topk_unchain(self.m.h, self.h, int(k)) != 0: raise RuntimeError(qn._err())

    def verify(self, toks, rows=None):
        """Speculative verification pass: logits of every token [T, vocab]; the position moves at commit(n) only."""
        t = np.ascontiguousarray(toks, np.int32); T = len(t); out = np.empty((T, self.m.vocab), F32)
        r = np.ascontiguousarray(rows, F32) if rows is not None else None
        if lib().fm_q4_verify(self.m.h, self.h, _p(t), T, _p(r), _p(out)) != T: raise RuntimeError(qn._err())
        return out

    def commit(self, n):
        if lib().fm_q4_spec_commit(self.m.h, self.h, int(n)) != int(n): raise RuntimeError(qn._err())

    def streams(self, r0=0, n=1):
        out = np.empty((n, self.m.hc * self.m.hidden), F32)
        if lib().fm_q4_streams(self.m.h, self.h, int(r0), int(n), _p(out)) != n: raise RuntimeError(qn._err())
        return out

    def mtp(self, next_toks, streams=None, logits=True, mixed=False):
        """MTP block on len(next_toks) positions (see fm_q4_mtp). Returns the logits of the last position (and its mixed state)."""
        t = np.ascontiguousarray(next_toks, np.int32); n = len(t)
        s = np.ascontiguousarray(streams, F32) if streams is not None else None
        lg = np.empty(self.m.vocab, F32) if logits else None; mx = np.empty(self.m.hidden, F32) if mixed else None
        if lib().fm_q4_mtp(self.m.h, self.h, _p(t), n, _p(s), _p(lg), _p(mx)) != n: raise RuntimeError(qn._err())
        return (lg, mx) if mixed else lg


class Q4Stopped(RuntimeError): pass


class Q4Group:
    """Several conversations decoded in one pass (native/q4_multi.inc): at most 16 conversations and 16 rows per pass, 8 rows per
    conversation. Each of them gets the bits it would get alone. One thread at a time calls a group."""
    ROWS = 16; ROWS_EACH = 8

    @staticmethod
    def available(): return getattr(lib(), "fm_q4_group_new", None) is not None

    def __init__(self, model, max_ctx):
        self.m = model; self.max_ctx = int(max_ctx); self.h = lib().fm_q4_group_new(model.h, int(max_ctx))
        if not self.h: raise RuntimeError(qn._err())

    def close(self):
        if getattr(self, "h", None): lib().fm_q4_group_free(self.h); self.h = None

    def device_bytes(self): return float(lib().fm_q4_group_bytes(self.h))

    def rows(self):
        """the tokens one reading (sweep) can take, once its buffers are made (0 before)"""
        return int(lib().fm_q4_group_rows(self.h))

    def new_state(self, max_ctx=None):
        st = Q4State(self.m, int(max_ctx or self.max_ctx), light=True); self.m._states.append(st); return st

    def read(self, st, toks, next_tok=-1):
        """Q4State.feed for a conversation of the group."""
        t = np.ascontiguousarray(toks, np.int32)
        if len(t) and lib().fm_q4_group_read(self.m.h, self.h, st.h, _p(t), len(t), int(next_tok)) != len(t): raise RuntimeError(qn._err())

    def sweep(self, states, toks, next_tok, between=None):
        """One reading of several conversations, layer by layer: toks[i] (a multiple of 16 tokens) for states[i], next_tok[i] the token
        after them. between(layer) is called after each layer: it may run passes of the group for other conversations; a true value
        stops the reading (the conversations read are then void: raises Q4Stopped). Returns the tokens read of each conversation (a
        block does not cross some positions: what is left goes in the next call, or by a pass when nothing was read), or None when
        this reader cannot do it (use read())."""
        c = np.array([len(t) for t in toks], np.int32); t = np.concatenate([np.asarray(x, np.int32) for x in toks]); nx = np.asarray(next_tok, np.int32); got = np.zeros(len(states), np.int32); err = []
        def f(_, li):
            try: return 1 if between(li) else 0
            except BaseException as e: err.append(e); return 1
        cb = SWEEP_CB(f) if between is not None else SWEEP_CB()
        r = lib().fm_q4_group_sweep(self.m.h, self.h, len(states), self._hs(states), _p(t), _p(c), _p(nx), _p(got), cb, None)
        if err: raise err[0]
        if r == -2: raise Q4Stopped("reading stopped")
        if r < 0: raise RuntimeError(qn._err())
        return [int(x) for x in got] if r or not got.any() and int(c.sum()) <= self.m.read_mode()['layers'] else None

    @staticmethod
    def _hs(states): return (ctypes.c_void_p * len(states))(*[s.h for s in states])

    def verify(self, states, toks, K):
        """One verification pass: toks[i] = the tokens of states[i]. [(values [Ti, K], ids [Ti, K])]; then commit()."""
        c = np.array([len(t) for t in toks], np.int32); R = int(c.sum()); t = np.concatenate([np.asarray(x, np.int32) for x in toks]); v = np.empty((R, K), F32); ix = np.empty((R, K), np.int32)
        if lib().fm_q4_group_verify(self.m.h, self.h, len(states), self._hs(states), _p(t), _p(c), int(K), _p(v), _p(ix)) != R: raise RuntimeError(qn._err())
        o = np.concatenate([[0], np.cumsum(c)]); return [(v[o[i]:o[i + 1]], ix[o[i]:o[i + 1]]) for i in range(len(states))]

    def commit(self, states, keep):
        k = np.asarray(keep, np.int32)
        if lib().fm_q4_group_commit(self.m.h, self.h, len(states), self._hs(states), _p(k)) != len(states): raise RuntimeError(qn._err())

    def feed(self, states, row0, toks, K, want=None):
        """Q4State.topk_feed for several conversations: [(values [K], ids [K]) or None where want[i] is false], or None without an
        MTP block. row0[i] < 0 for all of them: chained drafts."""
        c = np.array([len(t) for t in toks], np.int32); t = np.concatenate([np.asarray(x, np.int32) for x in toks]); r0 = np.asarray(row0, np.int32); n = len(states)
        w = np.ones(n, np.int32) if want is None else np.asarray(want, np.int32); v = np.empty((n, K), F32); ix = np.empty((n, K), np.int32)
        r = lib().fm_q4_group_feed(self.m.h, self.h, n, self._hs(states), _p(r0), _p(t), _p(c), _p(w), int(K), _p(v), _p(ix))
        if r < 0: raise RuntimeError(qn._err())
        return [(v[i], ix[i]) if w[i] else None for i in range(n)] if r else None


class _Lazy:
    """Stands for an E8 matrix of the package in the oracle graph: `lin` sends the product to the core instead of using a
    decoded array."""
    def __init__(self, model, name): self.model = model; self.name = name


class Q4Engine(Q4Ref):
    """The text graph of the oracle with every E8 linear computed by the core (weights stay compressed). Small bf16 tensors
    (norms, routers, in_proj_a / b, convolutions, PLE projections) are read by the Python package reader as in the oracle."""

    def __init__(self, model, native_blocks=True):
        super().__init__(model.package); self.model = model
        self.native_blocks = native_blocks and all(hasattr(lib(), f) for f in ("fm_q4_hc", "fm_q4_inject", "fm_q4_moe", "fm_q4_gdn"))

    # ---- blocks computed entirely by the core (native/q4.inc): hyper-connections, injection, MoE
    def gated_residual(self, prefix, x, combine=True):
        if not self.native_blocks: return super().gated_residual(prefix, x, combine)
        c = self.c; x = np.ascontiguousarray(x, F32); T = x.shape[0]; mixed = np.empty((T, c["hidden"]), F32)
        if prefix == "hyper_connection_mixer": layer, which = 0, 2
        else: layer = int(prefix.split(".")[1]); which = 0 if ".attn_hyper_connection" in prefix else 1
        inj = np.empty((T, c["hc_count"]), F32) if (combine and which != 2) else None
        if lib().fm_q4_hc(self.model.h, layer, which, _p(x), T, _p(mixed), _p(inj)) != 0: raise RuntimeError(qn._err())
        return (mixed, x, inj) if combine else mixed

    def inject(self, hyper_input, block_out, inj):
        if not self.native_blocks: return Q4Ref.inject(hyper_input, block_out, inj)
        h = np.ascontiguousarray(hyper_input, F32); b = np.ascontiguousarray(block_out, F32); w = np.ascontiguousarray(inj, F32); out = np.empty_like(h)
        lib().fm_q4_inject(self.model.h, _p(h), _p(b), _p(w), h.shape[0], _p(out)); return out

    def moe(self, i, x):
        if not self.native_blocks: return super().moe(i, x)
        c = self.c; x = np.ascontiguousarray(x, F32); T = x.shape[0]; y = np.empty((T, c["hidden"]), F32)
        idx = np.empty((T, c["top_k"]), np.int32); w = np.empty((T, c["top_k"]), F32)
        if lib().fm_q4_moe(self.model.h, int(i), _p(x), T, _p(y), _p(idx), _p(w)) != 0: raise RuntimeError(qn._err())
        return y, dict(logits=None, weights=w, indices=idx.astype(np.int64))

    def delta_net(self, i, x, state=None):
        if not self.native_blocks: return super().delta_net(i, x, state)
        c = self.c; x = np.ascontiguousarray(x, F32); T = x.shape[0]; C = 2 * c["lin_nk"] * c["lin_dk"] + c["lin_nv"] * c["lin_dv"]
        if state is None: state = dict(conv=np.zeros((c["conv_k"] - 1, C), F32), S=np.zeros((c["lin_nv"], c["lin_dk"], c["lin_dv"]), F32))
        state["conv"] = np.ascontiguousarray(state["conv"], F32); state["S"] = np.ascontiguousarray(state["S"], F32); y = np.empty((T, c["hidden"]), F32)
        if lib().fm_q4_gdn(self.model.h, int(i), _p(x), T, _p(state["conv"]), _p(state["S"]), _p(y)) != 0: raise RuntimeError(qn._err())
        return y, state

    def expert_counts(self, reset=False):
        c = self.c; out = np.zeros((c["n_layers"], c["n_exp"]), np.int64); lib().fm_q4_expert_counts(self.model.h, _p(out), 1 if reset else 0); return out

    def W(self, name):
        return _Lazy(self.model, name)

    def drop(self, prefix):
        pass

    def embed(self, toks):
        i = self.model.matrix_id("embed_tokens"); rows = []
        for t in np.asarray(toks, np.int64):
            _, B, _ = self.model.matrix_decode(i, int(t), int(t) + 1, codes=False, bf16=True, steps=False)
            rows.append((B[0].astype(np.uint32) << 16).view(np.float32))
        return np.tile(np.stack(rows), (1, self.c["hc_count"]))

    def moe_expert_mats(self, i, used):
        return {e: (_Lazy(self.model, f"layers.{i}.mlp.experts.gate_up_proj.{e}"), _Lazy(self.model, f"layers.{i}.mlp.experts.down_proj.{e}")) for e in used}
