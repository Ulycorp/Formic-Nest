"""Formic V2: the DFlash2 drafter (block-diffusion draft model for Qwen4-35B-A3B, e.g. RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0).

It proposes 7 tokens per verification instead of 1 for the MTP block. The model, on the GPU, reads the attention input of
5 of its layers for every position (captured during the passes: native/q4_dflash.inc), runs its 5 layers on the block
[last token, mask x 7], and gives for each of the 7 drafted positions the top-16 of the model's own head and a projection of
its hidden state. Here, the candidate selector (two codebooks of 248 320 x 256, kept in host memory) walks from the last token
to choose the 7 drafts, each drawn with the uniform of its position: the model then keeps a draft only when it is the token it
draws itself (formic/q4/engine.py), so the output does not depend on the drafter. Reference: dflash/model.py of z-lab/dflash
(MIT, CandidateSelector.select).

    from formic.q4.dflash import Drafter
    dr = Drafter.open(engine.m, "/path/to/drafter")       # directory with config.json and model.safetensors
"""
import ctypes, json, os, struct
import numpy as np
from .. import native as qn
from . import native as q4n

GLOBAL = ("fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight")
LAYER = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
         "self_attn.q_norm.weight", "self_attn.k_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
         "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "attention_conv.base_kernel",
         "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel", "mlp_conv.kernel_projection.weight")
BLOCK = 8
# drafts of a pass are chained while their joint probability (the drafter's own) stays above MIN_PROB. Measured on the full
# model (RTX 3090, 2026-12-12): 0.6 keeps the accepted tokens per pass of 7 fixed drafts and verifies far fewer rows (code:
# 82 -> 115 tokens/s). The MTP block stays faster on every card measured: the drafter is an option.
MIN_PROB = 0.6


def _bf16_rows(a):
    """uint16 bf16 values -> float32"""
    return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)


class SafeTensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; self.head = json.loads(f.read(n))
        self.base = 8 + n; self.mm = np.memmap(path, np.uint8, "r")

    def bf16(self, name):
        h = self.head[name]
        if h["dtype"] != "BF16": raise ValueError(f"{name}: {h['dtype']} (BF16 expected)")
        a, b = h["data_offsets"]
        return np.ndarray(tuple(h["shape"]), np.uint16, self.mm, self.base + a)


class Drafter:
    """A DFlash2 drafter attached to a Q4Model placed on the GPU."""

    def __init__(self, m, path):
        self.m = m; self.path = path
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8")); dc = cfg.get("dflash_config") or {}
        self.cfg = cfg; self.taps = [int(x) for x in dc["target_layer_ids"]]; self.mask = int(dc["mask_token_id"]); self.k = int(dc.get("selector_top_k", 16))
        if os.environ.get("FORMIC_Q4_DF_TAPS"): self.taps = [int(x) for x in os.environ["FORMIC_Q4_DF_TAPS"].split(",")]   # tests on a truncated graph only
        self.block = int(dc.get("block_size", cfg.get("block_size", BLOCK)))
        if self.block != BLOCK: raise ValueError(f"drafter block of {self.block} tokens: only {BLOCK} is supported")
        L = int(cfg["num_hidden_layers"]); H = int(cfg["hidden_size"])
        st = SafeTensors(os.path.join(path, "model.safetensors"))
        names = list(GLOBAL) + [f"layers.{l}.{n}" for l in range(L) for n in LAYER]
        arrs = [np.ascontiguousarray(st.bf16(n)) for n in names]
        self.pred = st.bf16("candidate_selector.predecessor_codebook"); self.succ = st.bf16("candidate_selector.successor_codebook")
        self.rank = int(self.pred.shape[1])
        geo = [H, L, int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg.get("head_dim", H // cfg["num_attention_heads"])),
               int(cfg["intermediate_size"]), self.rank, int(dc.get("conv_group_size", 16)), len(self.taps), int(cfg.get("sliding_window", 2048)), self.mask] + self.taps
        if int(dc.get("conv_kernel_size", 2)) != 2: raise ValueError("drafter: only two-tap convolutions are supported")
        theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 1e6)))
        c = np.array(geo, np.int32); fe = np.array([float(cfg.get("rms_norm_eps", 1e-6)), theta], np.float32)
        ptrs = (ctypes.c_void_p * len(arrs))(*[a.ctypes.data for a in arrs]); cnt = np.array([a.size for a in arrs], np.int64)
        q4n.lib().fm_q4_df_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        q4n.lib().fm_q4_df_load.restype = ctypes.c_int
        if q4n.lib().fm_q4_df_load(m.h, qn.nvrtc_path().encode("utf-8"), c.ctypes.data, len(c), fe.ctypes.data, len(arrs), ptrs, cnt.ctypes.data) != 0:
            raise RuntimeError("DFlash2 drafter: " + qn._err())
        self.bytes = int(sum(a.nbytes for a in arrs))
        f = q4n.lib().fm_q4_df_draft; f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; f.restype = ctypes.c_int
        self._vals = np.empty((BLOCK - 1, self.k), np.float32); self._idx = np.empty((BLOCK - 1, self.k), np.int32); self._hp = np.empty((BLOCK - 1, self.rank), np.float32)

    @classmethod
    def open(cls, m, path):
        return cls(m, path)

    def propose(self, S, anchor):
        """The top-k of the model's head and the selector projections for the 7 positions after `anchor` (the next token of
        state S, at its position S.pos). Returns (vals [7, k], idx [7, k], hp [7, rank])."""
        if q4n.lib().fm_q4_df_draft(self.m.h, S.h, int(anchor), self.k, self._vals.ctypes.data, self._idx.ctypes.data, self._hp.ctypes.data) != 0:
            raise RuntimeError("DFlash2 drafter: " + qn._err())
        return self._vals, self._idx, self._hp

    def drafts(self, S, anchor, draw, n=BLOCK - 1, min_prob=0.0):
        """Up to n drafts after `anchor`. draw(scores sorted decreasingly, ids, i) -> (token, prob) draws the i-th draft (the
        caller couples it with the uniform of its position); the walk stops early when the product of the draft
        probabilities falls under min_prob."""
        vals, idx, hp = self.propose(S, anchor)
        out = []; pred = int(anchor); joint = 1.0
        for t in range(min(n, BLOCK - 1)):
            ph = _bf16_rows(self.pred[pred]) * hp[t]                                  # P[pred] * H(h_t)
            sc = vals[t] + _bf16_rows(self.succ[idx[t]]) @ ph                        # U_t(b) + sum_r P[pred]_r H_r S[b]_r
            o = np.argsort(-sc, kind="stable"); tok, p = draw(sc[o], idx[t][o], t)
            out.append(int(tok)); pred = int(tok); joint *= p
            if joint < min_prob: break
        return out


def vram_bytes(path):
    """VRAM a drafter takes: its weights but the two codebooks (kept in host memory), its scratch, and the rings of two
    decoding states (features of the tapped layers, keys / values of its layers)."""
    st = SafeTensors(os.path.join(path, "model.safetensors")); tot = 0
    for k, h in st.head.items():
        if k == "__metadata__" or "codebook" in k: continue
        a, b = h["data_offsets"]; tot += b - a
    cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8")); H = int(cfg["hidden_size"]); R = 2048 + 512
    taps = len((cfg.get("dflash_config") or {}).get("target_layer_ids", [0] * 5))
    ring = R * taps * H * 2 + 2 * int(cfg["num_hidden_layers"]) * R * int(cfg["num_key_value_heads"]) * int(cfg.get("head_dim", 128)) * 2
    return float(tot + 2 * ring + 40e6)


def find(spec=None):
    """Directory of a drafter: spec (a path), else $FORMIC_Q4_DRAFTER, else None."""
    p = spec or os.environ.get("FORMIC_Q4_DRAFTER")
    if p and os.path.isfile(os.path.join(p, "model.safetensors")) and os.path.isfile(os.path.join(p, "config.json")): return p
    return None
