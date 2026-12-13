"""NumPy oracle of the Inkling 2 Mini text graph (transformers 5.24 `Inkling2LoopForCausalLM`, no cache, full sequence).

A line-by-line port of modeling_inkling2_loop.py (layer classes, loop passes, message gates, block attention residuals,
dynamic short convolutions, relative position bias, attention sinks, softcapped SwiGLU experts, sigmoid router).

Two numeric flows:
  bf16=True  : the dtype flow of the model run with dtype=bfloat16 (the graph used by the pod campaign): every tensor that
               is bfloat16 in transformers is rounded to bfloat16 (RNE) at the same point; fp32 islands stay fp32.
  bf16=False : everything in float32 (to compare with transformers run in float32; validates the semantics).
Matrix products accumulate in float32 (numpy sgemm); a bf16 result is the rounded float32 sum, as on GPU / torch CPU.
"""
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .pkg import InkPackage, bf16_round, text_config

F32 = np.float32


def _ident(x):
    return x


class InkOracle:
    def __init__(self, pkg, bf16=True, threads=8, expert_cache=64, cache_mats=True):
        self.cache_mats = cache_mats            # False: decode every matrix at each use (real model in little RAM)
        self.p = pkg if isinstance(pkg, InkPackage) else InkPackage(pkg)
        self.c = text_config(self.p.config)
        self.R = bf16_round if bf16 else _ident
        self.bf16 = bf16
        self.pool = ThreadPoolExecutor(max(1, threads))
        self._mats = {}
        self._raws = {}
        self._exp = {}            # (layer, expert) -> (w13, w2), small LRU
        self._exp_order = []
        self.expert_cache = expert_cache

    # ------------------------------------------------------------------------------------------------ weights
    def W(self, name):
        if not self.cache_mats:
            return self.p.mat(name)
        if name not in self._mats:
            self._mats[name] = self.p.mat(name)
        return self._mats[name]

    def P(self, param):
        if param not in self._raws:
            self._raws[param] = self.p.raw("model.language_model." + param)
        return self._raws[param]

    def experts(self, layer, ids):
        """Decoded (w13, w2) of the given experts of a layer (decoded in parallel, small LRU cache)."""
        need = [e for e in ids if (layer, e) not in self._exp]
        def dec(e):
            return e, self.p.mat(f"llm.layers.{layer}.mlp.experts.w13_weight.{e}"), self.p.mat(f"llm.layers.{layer}.mlp.experts.w2_weight.{e}")
        for e, a, b in self.pool.map(dec, need):
            self._exp[(layer, e)] = (a, b); self._exp_order.append((layer, e))
        out = {e: self._exp[(layer, e)] for e in ids}
        keep = {(layer, e) for e in ids}
        drop = [k for k in self._exp_order if k not in keep][:max(0, len(self._exp_order) - max(self.expert_cache, len(ids)))]
        for k in drop:
            self._exp.pop(k, None); self._exp_order.remove(k)
        return out

    # ------------------------------------------------------------------------------------------------ ops
    def lin(self, x, W):
        return self.R(np.asarray(x, F32) @ W.T)

    def rms_w(self, x, w):
        x = np.asarray(x, F32)
        r = (F32(1.0) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=F32) + F32(self.c["eps"]))).astype(F32)
        return (w * (x * r)).astype(F32)

    @staticmethod
    def unw_rms(x, eps=1e-6):
        x = np.asarray(x, F32)
        r = (F32(1.0) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=F32) + F32(eps))).astype(F32)
        return (x * r).astype(F32)

    @staticmethod
    def l2clip(x, thr):
        n = np.sqrt(np.sum(x * x, axis=-1, keepdims=True, dtype=F32)).astype(F32)
        return (x * np.minimum(F32(thr) / (n + F32(1e-6)), F32(1.0))).astype(F32)

    @staticmethod
    def softcap(x, c):
        return (np.tanh(x / F32(c)) * F32(c)).astype(F32)

    @staticmethod
    def softmax(z, axis=-1):
        m = np.max(z, axis=axis, keepdims=True)
        e = np.exp(z - m).astype(F32)
        return (e / np.sum(e, axis=axis, keepdims=True, dtype=F32)).astype(F32)

    def tau(self, pos):
        c = self.c
        v = np.maximum((pos + 1).astype(F32) / F32(c["log_floor"]), F32(1.0))
        return (F32(1.0) + F32(c["log_alpha"]) * np.log(v).astype(F32)).astype(F32)

    def bar(self, states, partial, Q):
        """Block attention residual: one attention over [states..., partial] per query, keys = values = normed states."""
        S = np.stack(list(states) + [partial], axis=1).astype(F32)          # [T, n, H]
        S = self.unw_rms(S)
        Q = np.asarray(Q, F32).reshape(-1, S.shape[-1])                    # [q, H]
        sc = (np.einsum("qh,tnh->tqn", Q, S).astype(F32) * F32(S.shape[-1] ** -0.5)).astype(F32)
        pr = self.softmax(sc, -1)
        return [np.einsum("tn,tnh->th", pr[:, i], S).astype(F32) for i in range(Q.shape[0])]

    def msg_gate(self, pre, h, m):
        hf, mf = np.asarray(h, F32), np.asarray(m, F32)
        g = np.concatenate([self.unw_rms(hf, self.c["eps"]), self.unw_rms(mf, self.c["eps"])], axis=-1)
        g = self.lin(self.R(g), self.P(pre + "down_proj.weight"))          # bf16 linear on bf16-cast input, then .float()
        f = np.tanh(g @ self.P(pre + "forget_gate_proj.weight").T).astype(F32)   # fp32 linears
        mg = np.tanh(g @ self.P(pre + "message_gate_proj.weight").T).astype(F32)
        return ((F32(1.0) - f) * hf + mg * mf).astype(F32)

    def short_conv(self, x, w):
        """Inkling2LoopShortConvolution: out = (causal depthwise conv(x) + x) / sqrt(K + 1); w: [C, 1, K] (w[..., K-1] = now)."""
        x = np.asarray(x, F32); T, C = x.shape; w = w.reshape(C, -1).astype(F32); K = w.shape[1]
        xp = np.concatenate([np.zeros((K - 1, C), F32), x], axis=0)
        out = np.zeros((T, C), F32)
        for j in range(K):
            out = (out + w[:, j] * xp[j:j + T]).astype(F32)
        return self.R((out + x) / F32(math.sqrt(K + 1)))

    def dyn_conv(self, x, dyn_in, static, wproj, nheads):
        """Inkling2LoopDynamicShortConvolution: taps = static[lag, c] + proj(dyn_in)[t, head(c), lag]."""
        x = np.asarray(x, F32); T, C = x.shape; K = static.shape[0]; hd = C // nheads
        dw = self.lin(dyn_in, wproj).reshape(T, nheads, 1, K)               # bf16 linear, then .float()
        wts = (static.T.reshape(nheads, hd, K)[None] + dw).astype(F32)      # [T, nh, hd, K]
        xp = np.concatenate([np.zeros((K - 1, C), F32), x], axis=0)
        out = np.zeros((T, nheads, hd), F32)
        for lag in range(K):
            win = xp[K - 1 - lag:K - 1 - lag + T].reshape(T, nheads, hd)     # token `lag` steps back
            out = (out + win * wts[..., lag]).astype(F32)
        return self.R((out.reshape(T, C) + x) / F32(math.sqrt(2 * K + 1)))

    # ------------------------------------------------------------------------------------------------ attention
    def attention(self, i, q_in, k_in, v_in, pos):
        c, R = self.c, self.R
        sl = c["sliding"][i]
        nh = c["swa_heads"] if sl else c["n_heads"]; nkv = c["swa_kv"] if sl else c["n_kv"]; hd = c["swa_head_dim"] if sl else c["head_dim"]
        pre = f"llm.layers.{i}.self_attn."; pp = f"layers.{i}.self_attn."
        T = q_in.shape[0]
        # queries
        q = self.lin(q_in, self.W(pre + "q_proj.linear")).reshape(T, nh, hd)
        q = self.l2clip(q * self.P(pp + "q_proj.norm.scale"), c["qk_clip"])
        q = R(q)
        if not sl:
            q = R(q * self.tau(pos)[:, None, None])
        # keys / values
        k = self.lin(k_in, self.W(pre + "k_proj.linear")); v = self.lin(v_in, self.W(pre + "v_proj.linear"))
        if sl:
            k = self.short_conv(k, self.P(pp + "k_proj.sconv.conv1d.weight"))
            v = self.short_conv(v, self.P(pp + "v_proj.sconv.conv1d.weight"))
        else:
            k = self.dyn_conv(k, k_in, self.P(pp + "k_proj.sconv.static_weight"), self.P(pp + "k_proj.sconv.weight_proj.weight"), nkv)
            v = self.dyn_conv(v, v_in, self.P(pp + "v_proj.sconv.static_weight"), self.P(pp + "v_proj.sconv.weight_proj.weight"), nkv)
        k = R(self.l2clip(k.reshape(T, nkv, hd), c["qk_clip"]))
        v = R(self.unw_rms(v.reshape(T, nkv, hd), c["eps"]))
        # relative position bias
        proj = self.P(pp + "relative_position_bias.proj"); E = proj.shape[1]
        rs = self.lin(q_in, self.W(pre + "relative_position_bias.linear")).reshape(T, nh, c["d_rel"])
        rs = R(self.l2clip(rs * self.P(pp + "relative_position_bias.norm.scale"), c["rel_clip"]))
        if not sl:
            rs = R(rs * self.tau(pos)[:, None, None])
        rel = R(rs @ proj)                                                   # [T, nh, E]
        d = pos[:, None] - pos[None, :]                                      # [T, T] query - key
        inb = (d >= 0) & (d < E)
        bias = np.where(inb[None], np.take_along_axis(rel.transpose(1, 0, 2), np.clip(d, 0, E - 1)[None].repeat(nh, 0), axis=2), F32(0.0)).astype(F32)
        allowed = (d >= 0) & ((d < c["window"]) if sl else True)
        sinks = self.lin(q_in, self.P(pp + "sink_proj.weight"))              # [T, nh]
        rep = nh // nkv
        kk = np.repeat(k, rep, axis=1); vv = np.repeat(v, rep, axis=1)       # [T, nh, hd]
        s = R(np.einsum("qhd,khd->hqk", q, kk).astype(F32))
        s = R(s * F32(hd ** -0.5))
        s = R(s + bias)
        s = np.where(allowed[None], s, F32(-np.inf)).astype(F32)
        z = np.concatenate([s, sinks.T[:, :, None]], axis=-1)
        p = R(self.softmax(z, -1)[..., :-1])
        o = R(np.einsum("hqk,khd->qhd", p, vv).astype(F32)).reshape(T, nh * hd)
        gate = (F32(1.0) / (F32(1.0) + np.exp(-self.lin(q_in, self.P(pp + "o_proj.gate_proj.weight"))))).astype(F32)
        o = R(o * gate)
        return self.lin(o, self.W(pre + "o_proj.linear"))

    # ------------------------------------------------------------------------------------------------ MoE
    def moe(self, i, x):
        c, R = self.c, self.R
        T = x.shape[0]
        logits = (np.asarray(x, F32) @ self.P(f"layers.{i}.mlp.gate.weight").T).astype(F32)
        sc = (F32(1.0) / (F32(1.0) + np.exp(-logits))).astype(F32)
        sel = sc + self.P(f"layers.{i}.mlp.gate.e_score_correction_bias")
        idx = np.argsort(-sel, axis=-1, kind="stable")[:, :c["top_k"]]
        w = np.take_along_axis(sc, idx, -1)
        w = (w / (np.sum(w, -1, keepdims=True, dtype=F32) + F32(1e-20)) * F32(c["route_scale"])).astype(F32)
        ids = sorted(set(int(e) for e in idx.ravel()))
        ex = self.experts(i, ids)
        acc = np.zeros(x.shape, F32)
        I = c["inter"]
        for e in ids:                                                        # ascending expert order (eager loop)
            t_idx, k_idx = np.nonzero(idx == e)
            xs = x[t_idx]
            gu = self.lin(xs, ex[e][0])
            g, u = gu[:, :I], gu[:, I:]
            a = R(self.softcap(g, c["gate_cap"]) * (F32(1.0) / (F32(1.0) + np.exp(-g))).astype(F32) * self.softcap(u, c["up_cap"]))
            dn = self.lin(a, ex[e][1])
            np.add.at(acc, t_idx, (dn * w[t_idx, k_idx][:, None]).astype(F32))
        return R(acc)

    # ------------------------------------------------------------------------------------------------ layers
    def layer(self, i, h, block_states, pos, messages=None):
        c, R = self.c, self.R
        sl = c["sliding"][i]; boundary = i % c["block"] == 0
        block_residual = h
        if sl:
            x = self.bar(block_states, h, self.P(f"layers.{i}.attention_input.query"))[0] if i > 0 else h
            if messages is None:
                q_in = k_in = v_in = R(self.rms_w(x, self.P(f"layers.{i}.input_layernorm.weight")))
            else:
                qm, km, vm, _ = messages
                q_in = R(self.rms_w(self.msg_gate(f"layers.{i}.q_message_gate.", x, qm), self.P(f"layers.{i}.input_layernorm.weight")))
                k_in = R(self.rms_w(self.msg_gate(f"layers.{i}.k_message_gate.", x, km), self.P(f"layers.{i}.input_layernorm.weight")))
                v_in = R(self.rms_w(self.msg_gate(f"layers.{i}.v_message_gate.", x, vm), self.P(f"layers.{i}.input_layernorm.weight")))
        else:
            if i > 0:
                qx, kx, vx = self.bar(block_states, h, self.P(f"layers.{i}.attention_input.query"))
            else:
                qx = kx = vx = h
            if messages is not None:
                qm, km, vm, _ = messages
                qx = self.msg_gate(f"layers.{i}.q_message_gate.", qx, qm)
                kx = self.msg_gate(f"layers.{i}.k_message_gate.", kx, km)
                vx = self.msg_gate(f"layers.{i}.v_message_gate.", vx, vm)
            q_in = R(self.rms_w(qx, self.P(f"layers.{i}.q_input_layernorm.weight")))
            k_in = R(self.rms_w(kx, self.P(f"layers.{i}.k_input_layernorm.weight")))
            v_in = R(self.rms_w(vx, self.P(f"layers.{i}.v_input_layernorm.weight")))
        a = self.attention(i, q_in, k_in, v_in, pos)
        a = self.short_conv(a, self.P(f"layers.{i}.post_attention_convolution.conv1d.weight"))
        if boundary:
            bs = list(block_states) + [block_residual]; residual = a
        else:
            bs = block_states; residual = (np.asarray(block_residual, F32) + a).astype(F32)
        m = self.bar(bs, residual, self.P(f"layers.{i}.mlp_input.query"))[0]
        if messages is not None:
            m = self.msg_gate(f"layers.{i}.mlp_message_gate.", m, messages[3])
        m = self.moe(i, R(self.rms_w(m, self.P(f"layers.{i}.post_attention_layernorm.weight"))))
        m = self.short_conv(m, self.P(f"layers.{i}.post_mlp_convolution.conv1d.weight"))
        return R(residual + m)

    def messages(self, prev_states, prev_h, l):
        Q = self.P("message_input.query")[l]
        return self.bar(prev_states, prev_h, Q)

    def embed(self, tokens):
        E = self.W("llm.embed")
        return self.R(self.rms_w(E[np.asarray(tokens)], self.P("embed_tokens.embed_norm.weight")))

    def forward(self, tokens, return_hidden=False, mm=None):
        """mm = (rows [n, H], row_map [T]: row of each token or -1): image vectors replace the normalised embeddings of their
        tokens (transformers: inputs_embeds.masked_scatter after the embedding norm)"""
        c = self.c
        tokens = np.asarray(tokens, np.int64); T = len(tokens); pos = np.arange(T)
        h = self.embed(tokens)
        if mm is not None:
            rows, rmap = mm; rmap = np.asarray(rmap); sel = rmap >= 0
            h = np.array(h, copy=True); h[sel] = self.R(np.asarray(rows, F32)[rmap[sel]])
        bs = []
        ls, le = c["loop_start"], c["loop_end"]
        for i in range(ls):
            nh = self.layer(i, h, bs, pos)
            if i % c["block"] == 0: bs = bs + [h]
            h = nh
        pre_h, pre_bs = h, list(bs); npre = len(pre_bs)
        for i in range(ls, le):
            nh = self.layer(i, h, bs, pos)
            if i % c["block"] == 0: bs = bs + [h]
            h = nh
        for _ in range(1, c["passes"]):
            prev_states, prev_h = bs[npre + 1:], h
            h, bs = pre_h, list(pre_bs)
            for l, i in enumerate(range(ls, le)):
                msg = self.messages(prev_states, prev_h, l)
                nh = self.layer(i, h, bs, pos, msg)
                if i % c["block"] == 0: bs = bs + [h]
                h = nh
        for i in range(le, c["n_layers"]):
            nh = self.layer(i, h, bs, pos)
            if i % c["block"] == 0: bs = bs + [h]
            h = nh
        x = self.bar(bs, h, self.P("final_input.query"))[0]
        x = self.R(self.rms_w(x, self.P("norm.weight")))
        logits = self.softcap(self.lin(x, self.W("llm.unembed")), c["logit_cap"])
        return (logits, x) if return_hidden else logits
