"""NumPy oracle of the DSpark drafter of Inkling 2 Mini (docs/DSPARK_ARCHITECTURE.md), written from the vLLM implementation
(vllm/models/inkling2/nvidia/dspark.py and ops/dspark.py at commit ab18334, Apache-2.0) -- a reimplementation, not a copy.

The drafter reads 4 "taps" of the target per committed position (ids 5, 23, 41: the block-residual partial at the entry of
those visits; id 48: the final-norm output = the lm_head input), keeps its own K/V cache of the committed positions, and drafts
a block of 7 tokens after an anchor (the newest committed token, whose taps do not exist yet):
  * mix: alpha_l = bf16(softmax(fuse_weight[l])); ctx_l = bf16(RMSNorm(sum_t alpha_l,t tap_t) * w_l)
  * context K/V of position p, layer l: k = bf16(rope(bf16(rmsnorm_head(bf16(ctx_l W_kctx)) * w_kctx), p)), v = bf16(ctx_l W_vctx)
  * block of 8 rows at positions P0 .. P0+7: row 0 = embed_norm(embed(anchor)), rows 1..7 = mask_embed; 3 pre-norm layers (local
    layers 0 and 2 see the 1 024 positions before the block, layer 1 all of them; the block is bidirectional), final norm
  * base logits of rows 1..7 = h @ lm_head^T (the target's); Markov tail (rank 256 gated recurrence), bias = folded lm_head @
    hidden_out applied to the latent; logits = softcap_30(base + bias); draft = argmax (greedy).
Weights: either the LUMEN package (E8 matrices decoded to their canonical bf16 values + raw bf16 tensors), or the original bf16
file mtp.safetensors (reference). Float32 arithmetic with bf16 rounding at the points of the vLLM kernels.
"""
import json, os, struct
import numpy as np
from .pkg import InkPackage, bf16_round

EPS = 1e-6


def bf16(x):
    return bf16_round(np.asarray(x, np.float32))


def rmsnorm(x, w, eps=EPS):
    x = np.asarray(x, np.float32)
    r = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return bf16(x * r * w)


def load_safetensors_bf16(path):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
    out = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "BF16", (k, v["dtype"])
        a, b = v["data_offsets"]; f.seek(base + a)
        u = np.frombuffer(f.read(b - a), np.uint16).reshape(v["shape"])
        out[k] = (u.astype(np.uint32) << 16).view(np.float32)
    return out


class DSparkOracle:
    def __init__(self, pkg_dir, weights="pkg", mtp_file=None, cache_dir=None, log=print):
        self.p = p = InkPackage(pkg_dir); cfg = p.config
        mc = cfg.get("mtp_config") or json.load(open(os.path.join(os.path.dirname(mtp_file), "config.json")))["mtp_config"]
        self.cfg = mc; self.H = mc["hidden_size"]; self.nh = mc["num_attention_heads"]; self.nkv = mc["num_key_value_heads"]
        self.hd = mc["head_dim"]; self.I = mc["intermediate_size"]; self.L = mc["num_hidden_layers"]; self.r = mc["markov_rank"]
        self.local = set(mc["local_layer_ids"]); self.win = mc["sliding_window_size"]; self.B = mc["block_size"]
        self.theta = float(mc["rope_theta"]); self.taps_ids = mc["target_layer_ids"]
        tc = cfg.get("text_config", cfg); self.cap = float(tc.get("final_logit_softcapping", 30.0))
        if weights == "bf16":
            W = load_safetensors_bf16(mtp_file); get = lambda n: W[n]
        else:
            def get(n):
                if p.has("mtp." + n):
                    return p.mat("mtp." + n)
                return p.raw("mtp." + n)
        g = get
        self.alpha = bf16(_softmax(g("fuse_weight").astype(np.float32)))          # [L+1, taps], rounded like the bf16 buffer
        self.mask = g("mask_embed").astype(np.float32); self.norm = g("norm.weight").astype(np.float32)
        self.layers = []
        for i in range(self.L):
            q = f"layers.{i}."
            self.layers.append({k: g(q + k).astype(np.float32) for k in (
                "dflare_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
                "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
                "self_attn.k_norm.weight", "self_attn.k_norm_ctx.weight", "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")})
        mh = "markov_head."
        self.m_norm = g(mh + "dflare_norm.weight").astype(np.float32)
        self.m_w1 = g(mh + "markov_w1.weight").astype(np.float32)
        self.m_rnn = g(mh + "rnn_proj.weight").astype(np.float32); self.m_rnn_b = g(mh + "rnn_proj.bias").astype(np.float32)
        hid_w = g(mh + "hidden_out.weight").astype(np.float64); hid_b = g(mh + "hidden_out.bias").astype(np.float64)
        # target pieces: embedding (rows on demand), embed_norm, lm_head, folded Markov output (cached on disk)
        log("DSpark oracle: decoding the target lm_head and embedding ...")
        self.lm = p.mat("llm.unembed").astype(np.float32)                                      # [V, H] canonical bf16 values
        self.emb = p.mat("llm.embed").astype(np.float32)
        self.embed_norm = p.raw("model.language_model.embed_tokens.embed_norm.weight").astype(np.float32)
        fold = os.path.join(cache_dir, f"dspark_fold_{weights}.npz") if cache_dir else None
        if fold and os.path.exists(fold):
            z = np.load(fold); self.fw, self.fb = z["fw"], z["fb"]
        else:
            V = self.lm.shape[0]; self.fw = np.empty((V, hid_w.shape[1]), np.float32); self.fb = np.empty(V, np.float32)
            for a in range(0, V, 8192):                                                    # float64 by blocks of rows
                lm64 = self.lm[a:a + 8192].astype(np.float64)
                self.fw[a:a + 8192] = bf16((lm64 @ hid_w).astype(np.float32)); self.fb[a:a + 8192] = bf16((lm64 @ hid_b).astype(np.float32))
            if fold:
                np.savez(fold, fw=self.fw, fb=self.fb)
        inv = 1.0 / (np.float32(self.theta) ** (np.arange(0, self.hd, 2, dtype=np.float32) / np.float32(self.hd)))
        self.inv_freq = inv.astype(np.float32)
        self.reset()

    # ---- state
    def reset(self):
        self.ck = [[] for _ in range(self.L)]; self.cv = [[] for _ in range(self.L)]; self.taps = []

    def _rope(self, x, pos):
        """neox rotation of [..., heads, hd] at integer positions pos (broadcast on the leading axis)."""
        ang = np.asarray(pos, np.float32)[:, None] * self.inv_freq[None, :]
        c = np.cos(ang).astype(np.float32)[:, None, :]; s = np.sin(ang).astype(np.float32)[:, None, :]
        h = self.hd // 2; x1, x2 = x[..., :h], x[..., h:]
        return bf16(np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1))

    def _mix(self, taps, row, w):
        m = np.zeros(taps.shape[:-2] + (self.H,), np.float32)
        for t in range(taps.shape[-2]):
            m = m + self.alpha[row, t] * taps[..., t, :]
        return rmsnorm(m, w)

    def push(self, taps):
        """Commit positions: taps [n, 4, H] in position order; writes their context K/V in every layer."""
        taps = np.asarray(taps, np.float32)
        p0 = len(self.taps)
        for i, L in enumerate(self.layers):
            ctx = self._mix(taps, i, L["dflare_norm.weight"])
            k = bf16(ctx @ L["self_attn.k_proj_ctx.weight"].T).reshape(-1, self.nkv, self.hd)
            k = rmsnorm(k, L["self_attn.k_norm_ctx.weight"])
            k = self._rope(k, np.arange(p0, p0 + len(taps)))
            v = bf16(ctx @ L["self_attn.v_proj_ctx.weight"].T).reshape(-1, self.nkv, self.hd)
            self.ck[i].extend(list(k)); self.cv[i].extend(list(v))
        self.taps.extend(list(taps))

    # ---- one window
    def draft(self, anchor, ndraft=None, return_logits=False):
        """7 greedy drafts after `anchor` (the token at position P0 = number of committed positions)."""
        P0 = len(self.taps); B = self.B; nd = ndraft or B - 1
        x = np.empty((B, self.H), np.float32)
        x[0] = rmsnorm(self.emb[anchor], self.embed_norm); x[1:] = self.mask
        pos = np.arange(P0, P0 + B)
        R = x.copy(); M = None
        for i, L in enumerate(self.layers):
            if i == 0:
                X = rmsnorm(R, L["input_layernorm.weight"])
            else:
                s = R + M; X = rmsnorm(s, L["input_layernorm.weight"]); R = bf16(s)
            q = bf16(X @ L["self_attn.q_proj.weight"].T).reshape(B, self.nh, self.hd)
            k = bf16(X @ L["self_attn.k_proj.weight"].T).reshape(B, self.nkv, self.hd)
            v = bf16(X @ L["self_attn.v_proj.weight"].T).reshape(B, self.nkv, self.hd)
            q = self._rope(rmsnorm(q, L["self_attn.q_norm.weight"]), pos)
            k = self._rope(rmsnorm(k, L["self_attn.k_norm.weight"]), pos)
            lo = max(0, P0 - self.win) if i in self.local else 0
            K = np.concatenate([np.asarray(self.ck[i][lo:P0], np.float32).reshape(-1, self.nkv, self.hd), k], 0)
            V = np.concatenate([np.asarray(self.cv[i][lo:P0], np.float32).reshape(-1, self.nkv, self.hd), v], 0)
            g = self.nh // self.nkv
            Kh = np.repeat(K, g, axis=1); Vh = np.repeat(V, g, axis=1)                  # [keys, nh, hd]
            sc = np.einsum("bhd,khd->hbk", q, Kh) * np.float32(self.hd ** -0.5)
            sc = sc - sc.max(-1, keepdims=True); e = np.exp(sc); pr = bf16(e / e.sum(-1, keepdims=True))
            att = bf16(np.einsum("hbk,khd->bhd", pr, Vh)).reshape(B, self.nh * self.hd)
            o = bf16(att @ L["self_attn.o_proj.weight"].T)
            s = R + o; X2 = rmsnorm(s, L["post_attention_layernorm.weight"]); R = bf16(s)
            gt = bf16(X2 @ L["mlp.gate_proj.weight"].T); up = bf16(X2 @ L["mlp.up_proj.weight"].T)
            h = bf16(gt / (1.0 + np.exp(-gt)) * up)
            M = bf16(h @ L["mlp.down_proj.weight"].T)
        hout = rmsnorm(R + M, self.norm)                                                   # [B, H]
        base = bf16(hout[1:1 + nd] @ self.lm.T)                                            # [nd, V]
        f = self._mix(np.asarray(self.taps[P0 - 1], np.float32)[None], self.L, self.m_norm)[0]
        rk = self.r; Wl = self.m_rnn[:, :2 * rk]; Wh = self.m_rnn[:, 2 * rk:]
        st = np.zeros(rk, np.float32); prev = anchor; out = []; logits_all = []
        for i in range(nd):
            Ci = self.m_rnn_b + Wh @ np.concatenate([hout[1 + i], f])
            raw = Ci + Wl @ np.concatenate([st, self.m_w1[prev]])
            gg, cc, oo = bf16(raw[:rk]), bf16(raw[rk:2 * rk]), bf16(raw[2 * rk:3 * rk])
            gate = bf16(1.0 / (1.0 + np.exp(-gg))); cand = bf16(np.tanh(cc))
            keep = bf16(gate * st); upd = bf16(bf16(1.0 - gate) * cand); st = bf16(keep + upd)
            lat = bf16(np.tanh(oo))
            bias = bf16(self.fw @ lat + self.fb)
            lg = bf16(np.float32(self.cap) * np.tanh(bf16(base[i] + bias) / np.float32(self.cap)))
            d = int(np.argmax(lg)); out.append(d); prev = d
            if return_logits:
                logits_all.append(lg)
        return (out, np.stack(logits_all)) if return_logits else out


def _softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)
