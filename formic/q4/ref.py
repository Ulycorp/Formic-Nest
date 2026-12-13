"""NumPy oracle of the Qwen4-35B-A3B text graph (transformers 5.26.0, `models/qwen4_moe/modeling_qwen4_moe.py`), for the
Formic V2 package. It is the executable specification of the native graph: same operations, same dtype flow.

Dtype flow ("bf16 flow", the flow of transformers run with dtype=bfloat16): every tensor that is bfloat16 there is rounded
to bfloat16 (round to nearest even) at the same point, `r()` below; the fp32 islands stay fp32 (inside the RMS norms, the
router softmax, the gated delta rule and its decay, the attention softmax). Linear outputs are bf16(fp32 sum).

Scope of this file (5 Dec 2026): hyper-connections (4 residual streams), Gated DeltaNet in its recurrent form (the form of
a token-by-token engine; transformers uses a chunked form for prefills, equal up to fp32 rounding), QSA attention while the
window holds at most `indexer_budget` tokens (the indexer then keeps every token: plain causal attention), MoE (router,
top-8 of 256, shared expert), PLE layer (n-gram hashing, gate, dilated convolution), final mixer and lm_head.
Not written yet: QSA indexer selection beyond `indexer_budget` tokens, MTP block, vision.

Checked against the PyTorch graph outputs of the real package (results/moteur_refs, job 150 of formic_v2) by
tools/q4_test_oracle.py. The comparison with PyTorch is in relative error / KL, never bit for bit: the GPU bf16 matmul of
PyTorch does not accumulate in the same order.
"""
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ..ink.pkg import bf16_round
from .pkg import text_config

F32 = np.float32
BF16_FLOW = True            # False: no bf16 rounding (the float32 flow of transformers run with dtype=float32; set_flow)


def set_flow(bf16):
    """bf16 = True: the bf16 flow (default, the flow of the engine). False: float32 everywhere; the oracle then matches
    transformers run in float32 to ~1e-5, which checks the LOGIC of the graph without the bf16 noise (synthetic packages)."""
    global BF16_FLOW
    BF16_FLOW = bool(bf16)


def r(x):
    return bf16_round(x) if BF16_FLOW else np.ascontiguousarray(x, dtype=F32)


def sigmoid(x):
    x = np.asarray(x, F32)
    with np.errstate(over="ignore"):                # exp(-x) = inf for very negative x: 1 / (1 + inf) = 0, as torch.sigmoid
        return (F32(1) / (F32(1) + np.exp(-x))).astype(F32)


def silu(x):
    x = np.asarray(x, F32)
    return (x * sigmoid(x)).astype(F32)


def softplus(x):                                   # torch.nn.functional.softplus (beta = 1, threshold = 20)
    x = np.asarray(x, F32)
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, F32(20))))).astype(F32)


def lin(x, W):
    """nn.Linear without bias in bf16: bf16(fp32 sum). x [T, n], W [m, n] -> [T, m]. W is a decoded array (oracle) or a handle
    of an E8 matrix held by the native core (formic/q4/native.py: the product is then computed by the core)."""
    if not isinstance(W, np.ndarray): return W.model.gemv(W.name, x)
    return r(x.astype(F32) @ W.T)


def rms_norm(x, w, eps, group=None):
    """Qwen4MoeTextRMSNorm: fp32 inside, weight (1 + w), result cast back to bf16. `group`: normalise per group of that size."""
    x = x.astype(F32); sh = x.shape
    g = x.reshape(*sh[:-1], -1, group) if group else x
    out = g * (F32(1) / np.sqrt((g * g).mean(-1, keepdims=True, dtype=F32) + F32(eps)))
    out = out.reshape(sh) * (F32(1) + w.astype(F32))
    return r(out)


def rms_norm_gated(h, gate, w, eps, act):
    """Qwen4MoeTextRMSNormGated: norm in fp32, cast to bf16, times weight (bf16), times act(gate) in fp32, cast to bf16."""
    h = h.astype(F32)
    h = h * (F32(1) / np.sqrt((h * h).mean(-1, keepdims=True, dtype=F32) + F32(eps)))
    h = r(w.astype(F32) * r(h))
    a = sigmoid(gate) if act == "sigmoid" else silu(gate)
    return r(h * a)


class Q4Ref:
    def __init__(self, pkg, threads=32):
        self.P = pkg; self.c = text_config(pkg.config); self.threads = threads
        self._cache = {}

    # ---------------------------------------------------------------------------------------------- weights
    def W(self, name):
        if name not in self._cache: self._cache[name] = self.P.mat(name)
        return self._cache[name]

    def raw(self, name):
        return self.P.raw(name)

    def drop(self, prefix):
        for k in [k for k in self._cache if k.startswith(prefix)]: del self._cache[k]

    # ---------------------------------------------------------------------------------------------- hyper-connections
    def gated_residual(self, prefix, x, combine=True):
        """Qwen4MoeTextGatedResidual. x [T, hc * H] (bf16 values). Returns mixed [T, H], (x, injection weights [T, hc])."""
        c = self.c; H, hc = c["hidden"], c["hc_count"]; T = x.shape[0]
        hn = rms_norm(x, self.raw(prefix + ".hc_norm.weight"), c["eps"], group=H)
        d = r(lin(hn, self.W(prefix + ".input_mix_weight_down")) / F32(hc))
        w = r(sigmoid(lin(r(silu(d)), self.W(prefix + ".input_mix_weight_up"))))
        mixed = r(r(w.reshape(T, hc, H) * hn.reshape(T, hc, H)).mean(1, dtype=F32))
        if not combine: return mixed
        inj = r(F32(2) * r(sigmoid(r(lin(hn, self.raw(prefix + ".block_inject_weight.weight")) / F32(hc)))))
        return mixed, x, inj

    @staticmethod
    def inject(hyper_input, block_out, inj):
        """hidden = hyper_input + (block_out[:, None, :] * inj[:, :, None]).flatten(-2), both steps in bf16."""
        T = block_out.shape[0]
        return r(hyper_input.astype(F32) + r(block_out[:, None, :].astype(F32) * inj[:, :, None].astype(F32)).reshape(T, -1))

    # ---------------------------------------------------------------------------------------------- Gated DeltaNet
    def delta_net(self, i, x, state=None):
        """Qwen4MoeTextGatedDeltaNet, recurrent form. x [T, H]. state: dict(conv [K-1, C], S [nv, dk, dv]) or None (start)."""
        c = self.c; p = f"layers.{i}.linear_attn"; T = x.shape[0]
        nk, nv, dk, dv, K = c["lin_nk"], c["lin_nv"], c["lin_dk"], c["lin_dv"], c["conv_k"]
        kd, vd = nk * dk, nv * dv; C = 2 * kd + vd
        qkv = lin(x, self.W(p + ".in_proj_qkv")); z = lin(x, self.W(p + ".in_proj_z")).reshape(T, nv, dv)
        b = lin(x, self.raw(p + ".in_proj_b.weight")); a = lin(x, self.raw(p + ".in_proj_a.weight"))
        cw = self.raw(p + ".conv1d.weight").reshape(C, K)
        if state is None: state = dict(conv=np.zeros((K - 1, C), F32), S=np.zeros((nv, dk, dv), F32))
        hist = np.concatenate([state["conv"], qkv], 0)                          # [K - 1 + T, C]
        conv = np.zeros((T, C), F32)
        for j in range(K): conv += hist[j:j + T] * cw[None, :, j]                # out[t] = sum_j w[j] * x[t - (K-1) + j]
        conv = r(silu(r(conv))); state["conv"] = hist[-(K - 1):].copy()
        q = conv[:, :kd].reshape(T, nk, dk); k = conv[:, kd:2 * kd].reshape(T, nk, dk); v = conv[:, 2 * kd:].reshape(T, nv, dv)
        beta = r(sigmoid(b))                                                     # [T, nv]
        g = -np.exp(self.raw(p + ".A_log").astype(F32)) * softplus(a.astype(F32) + self.raw(p + ".dt_bias").astype(F32))
        rep = nv // nk
        q = np.repeat(q, rep, axis=1).astype(F32); k = np.repeat(k, rep, axis=1).astype(F32)
        q = q * (F32(1) / np.sqrt((q * q).sum(-1, keepdims=True, dtype=F32) + F32(1e-6)))
        k = k * (F32(1) / np.sqrt((k * k).sum(-1, keepdims=True, dtype=F32) + F32(1e-6)))
        q = q / F32(dk ** 0.5)
        S = state["S"]; out = np.zeros((T, nv, dv), F32)
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            kv_mem = (S * k[t][:, :, None]).sum(1, dtype=F32)                    # [nv, dv]
            delta = (v[t].astype(F32) - kv_mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = (S * q[t][:, :, None]).sum(1, dtype=F32)
        state["S"] = S
        core = rms_norm_gated(r(out).reshape(T * nv, dv), z.reshape(T * nv, dv), self.raw(p + ".norm.weight"), c["eps"], c["output_gate"])
        return lin(core.reshape(T, vd), self.W(p + ".out_proj")), state

    # ---------------------------------------------------------------------------------------------- QSA attention
    def rope(self, pos):
        c = self.c; dim = int(c["head_dim"] * c["partial_rotary"])
        inv = (1.0 / (c["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float32) / F32(dim)))).astype(F32)
        fr = np.asarray(pos, F32)[:, None] * inv[None, :]
        return r(np.concatenate([np.cos(fr), np.cos(fr)], -1)), r(np.concatenate([np.sin(fr), np.sin(fr)], -1))

    @staticmethod
    def _rot(x, cos, sin):
        d = cos.shape[-1]; xr = x[..., :d]; h = d // 2
        rh = np.concatenate([-xr[..., h:], xr[..., :h]], -1)
        return np.concatenate([r(r(xr * cos[:, None, :]) + r(rh * sin[:, None, :])), x[..., d:]], -1)

    def attention(self, i, x, pos0=0, kv=None):
        """Qwen4MoeTextAttention while every token is kept by the indexer (T_total <= indexer_budget): causal attention with
        16 query heads over 2 key-value heads, output gate carried by q_proj. kv: dict(k [n, nkv, hd], v) of the past."""
        c = self.c; p = f"layers.{i}.self_attn"; T = x.shape[0]; nh, nkv, hd = c["n_heads"], c["n_kv"], c["head_dim"]
        qg = lin(x, self.W(p + ".q_proj")).reshape(T, nh, 2 * hd)
        gate = qg[..., hd:].reshape(T, nh * hd)
        q = rms_norm(qg[..., :hd], self.raw(p + ".q_norm.weight"), c["eps"])
        k = rms_norm(lin(x, self.W(p + ".k_proj")).reshape(T, nkv, hd), self.raw(p + ".k_norm.weight"), c["eps"])
        v = lin(x, self.W(p + ".v_proj")).reshape(T, nkv, hd)
        cos, sin = self.rope(np.arange(pos0, pos0 + T))
        q = self._rot(q, cos, sin); k = self._rot(k, cos, sin)
        ik = self.indexer_keys(i, x)                                                   # per-token indexer keys (before grouping)
        if kv is not None: k = np.concatenate([kv["k"], k], 0); v = np.concatenate([kv["v"], v], 0); ik = np.concatenate([kv["ik"], ik], 0)
        n = k.shape[0]
        rep = nh // nkv; out = np.zeros((T, nh, hd), F32); scale = F32(hd ** -0.5)
        mask = ~self.indexer_visible(i, x, ik, n - T)                                   # [T, n], True = key hidden from the query
        for h in range(nh):
            s = (q[:, h, :].astype(F32) @ k[:, h // rep, :].astype(F32).T) * scale
            s = np.where(mask, -np.inf, s); s = s - s.max(-1, keepdims=True)
            e = np.exp(s, dtype=F32); a = r(e / e.sum(-1, keepdims=True, dtype=F32))
            out[:, h, :] = r(a @ v[:, h // rep, :].astype(F32))
        o = r(out.reshape(T, nh * hd) * r(sigmoid(gate)))
        return lin(o, self.W(p + ".o_proj")), dict(k=k, v=v, ik=ik)

    def indexer_keys(self, i, x):
        """Per-token key of the QSA indexer (bf16), before the mean over groups: the last index_kv_heads * index_head_dim outputs."""
        raw = self.c["raw"]; nq = raw["indexer_n_heads"] * raw["indexer_head_dim"]
        return lin(x, self.raw(f"layers.{i}.self_attn.indexer.index_qk_proj.weight"))[:, nq:]

    def indexer_visible(self, i, x, ik_all, past):
        """Qwen4MoeTextQSAIndexer + select_compression_indices for one sequence without padding. x [T, H]: the queries of this
        pass, at absolute positions past .. past + T - 1; ik_all [past + T, hd]: indexer keys of the whole window. Returns the
        boolean matrix [T, past + T]: True where the query may read the key. A query at position t sees the `indexer_budget //
        group` best COMPLETE groups among those that end at or before t (score = sum over the 4 query heads of relu(q . k_group)
        / sqrt(hd)), plus the tokens after its last complete group (at most group - 1, itself included). Ties: lowest group
        index first (transformers' topk leaves ties unspecified; its `deterministic` variant uses this order)."""
        c = self.c; raw = c["raw"]; p = f"layers.{i}.self_attn.indexer"; T = x.shape[0]; n = ik_all.shape[0]
        nh, hd, G, budget = raw["indexer_n_heads"], raw["indexer_head_dim"], raw["indexer_compress_ratio"], raw["indexer_budget"]
        t_abs = np.arange(past, past + T); cg = (t_abs + 1) // G                      # complete groups available to each query
        vis = np.arange(n)[None, :] <= t_abs[:, None]                                # causal
        kmax = budget // G
        if int(cg.max()) <= kmax: return vis                                         # every complete group is kept: plain causal attention
        q = rms_norm(lin(x, self.raw(p + ".index_qk_proj.weight"))[:, :nh * hd].reshape(T, nh, hd), self.raw(p + ".q_layernorm.weight"), c["eps"])
        cos, sin = self.rope(np.arange(n))
        q = self._rot(q, cos[past:], sin[past:])
        ng = n // G
        kg = r(ik_all[:ng * G].astype(F32).reshape(ng, G, hd).mean(1, dtype=F32))
        kg = rms_norm(kg, self.raw(p + ".k_layernorm.weight"), c["eps"])
        kg = self._rot(kg[:, None, :], cos[0:ng * G:G], sin[0:ng * G:G])[:, 0, :]     # rotation of the first token of each group
        sc = np.maximum(np.einsum("thd,gd->thg", q.astype(F32), kg.astype(F32)), 0).sum(1, dtype=F32) / F32(math.sqrt(hd))   # [T, ng]
        vis = np.zeros((T, n), bool)
        for t in range(T):
            g_ok = int(cg[t])
            if g_ok <= kmax: sel = np.arange(g_ok)
            else: sel = np.argsort(-sc[t, :g_ok], kind="stable")[:kmax]
            vis[t, (sel[:, None] * G + np.arange(G)[None, :]).reshape(-1)] = True
            vis[t, g_ok * G:t_abs[t] + 1] = True                                     # tail: tokens after the last complete group
        return vis

    # ---------------------------------------------------------------------------------------------- MoE
    def router(self, i, x):
        c = self.c; logits = lin(x, self.raw(f"layers.{i}.mlp.gate.weight"))
        z = logits.astype(F32); z = z - z.max(-1, keepdims=True); p = np.exp(z, dtype=F32); p = p / p.sum(-1, keepdims=True, dtype=F32)
        idx = np.argsort(-p, axis=-1, kind="stable")[:, :c["top_k"]]
        w = np.take_along_axis(p, idx, -1)
        if c["norm_topk"]: w = w / w.sum(-1, keepdims=True, dtype=F32)
        return logits, r(w), idx

    def moe(self, i, x):
        """Qwen4MoeTextSparseMoeBlock. Experts are applied in increasing expert index, each contribution added in bf16."""
        c = self.c; p = f"layers.{i}.mlp"; T = x.shape[0]; inter = c["inter"]
        shared = lin(r(r(silu(lin(x, self.W(p + ".shared_expert.gate_proj")))) * lin(x, self.W(p + ".shared_expert.up_proj"))), self.W(p + ".shared_expert.down_proj"))
        logits, w, idx = self.router(i, x)
        used = sorted(set(int(e) for e in idx.reshape(-1)))
        mats = self.moe_expert_mats(i, used)
        out = np.zeros((T, c["hidden"]), F32)
        for e in used:
            tok, pos = np.nonzero(idx == e)
            gu = lin(x[tok], mats[e][0]); h = r(r(silu(gu[:, :inter])) * gu[:, inter:])
            y = r(lin(h, mats[e][1]) * w[tok, pos][:, None])
            out[tok] = r(out[tok] + y)
        sg = r(sigmoid(lin(x, self.raw(p + ".shared_expert_gate.weight"))))
        return r(out + r(sg * shared)), dict(logits=logits, weights=w, indices=idx)

    def moe_expert_mats(self, i, used):
        """{expert: (gate_up [2 * inter, H], down [H, inter])} for the routed experts of this pass (decoded in parallel)."""
        with ThreadPoolExecutor(self.threads) as ex:
            return dict(zip(used, ex.map(lambda e: (self.P.expert(i, "gate_up_proj", e), self.P.expert(i, "down_proj", e)), used)))

    # ---------------------------------------------------------------------------------------------- PLE
    def ple_indices(self, ids, context=None, ple_layer_index=0):
        """Qwen4MoeTextNGramEmbedding: rows of the n-gram table read for each token, [T, heads]. context: the previous
        (ngram_size - 1) token ids (EOS at the start). int64 products wrap exactly like torch.long."""
        raw = self.c["raw"]; n = raw["ngram_size"]; hp = raw["heads_per_ngram"]; eos = raw["eos_token_id"]
        eos = eos[0] if isinstance(eos, list) else eos
        heads = (n - 1) * hp; sizes = []; offs = []; tot = 0
        for h in range(heads):
            s = _nth_prime_after(raw["ngram_vocab_size_base"] - 1, ple_layer_index * heads + h + 1); sizes.append(s); offs.append(tot); tot += s
        mult = _layer_multipliers(raw["vocab_size"], n, ple_layer_index, raw.get("seed", 1234))
        ctx = [eos] * (n - 1) if context is None else list(context)
        hist = np.array(ctx + [int(t) for t in ids], np.int64); L = len(hist)
        pos = np.arange(L); eos_pos = np.where(hist == eos, pos, -1); prev_inc = np.maximum.accumulate(eos_pos)
        seg_start = np.concatenate([[-1], prev_inc[:-1]]) + 1; in_seg = pos - seg_start
        shifted = []
        for sft in range(n):
            if sft == 0: shifted.append(hist); continue
            src = pos - sft; val = (in_seg >= sft) & (src >= 0)
            shifted.append(np.where(val, hist[np.maximum(src, 0)], eos))
        blocks = []
        with np.errstate(over="ignore"):
            for ng in range(2, n + 1):
                mixed = shifted[0] * np.int64(mult[0])
                for k in range(1, ng): mixed = np.bitwise_xor(mixed, shifted[k] * np.int64(mult[k]))
                sz = np.array(sizes[(ng - 2) * hp:(ng - 1) * hp], np.int64); of = np.array(offs[(ng - 2) * hp:(ng - 1) * hp], np.int64)
                blocks.append(np.mod(mixed[:, None], sz[None, :]) + of[None, :])       # np.mod of int64: sign of the divisor, as torch.remainder
        return np.concatenate(blocks, -1)[-len(ids):]

    def ple(self, i, hidden, emb, state=None):
        """Qwen4MoeTextPLELayer. hidden [T, hc * H]; emb [T, ple_embed_dim] = the concatenated n-gram rows of each token.
        state: the previous (kernel - 1) * dilation normalised gated values [9, hc * H] (zeros at the start)."""
        c = self.c; p = f"layers.{i}.ple"; H, hc = c["hidden"], c["hc_count"]; T = hidden.shape[0]
        Kc = c["raw"]["ple_conv_kernel_size"]; dil = c["raw"]["ngram_size"]; sl = (Kc - 1) * dil
        key = rms_norm(lin(emb, self.raw(p + ".key_proj.weight")), self.raw(p + ".norm_key.weight"), c["eps"], group=H).reshape(T, hc, H)
        value = lin(emb, self.raw(p + ".value_proj.weight"))
        qn = rms_norm(hidden, self.raw(p + ".norm_query.weight"), c["eps"], group=H).reshape(T, hc, H)
        gate = r(r(r(key * qn).sum(-1, keepdims=True, dtype=F32)) / F32(math.sqrt(H)))
        gate = r(r(np.sqrt(np.maximum(np.abs(gate), F32(1e-6)))) * np.sign(gate))
        gv = r(r(sigmoid(gate)) * value[:, None, :]).reshape(T, hc * H)
        gvn = rms_norm(gv, self.raw(p + ".norm_conv.weight"), c["eps"], group=H)
        cw = self.raw(p + ".conv1d.weight").reshape(hc * H, Kc)
        if state is None: state = np.zeros((sl, hc * H), F32)
        hist = np.concatenate([state, gvn], 0); conv = np.zeros((T, hc * H), F32)
        for j in range(Kc): conv += hist[j * dil:j * dil + T] * cw[None, :, j]          # x[t - 9], x[t - 6], x[t - 3], x[t]
        return r(gv + r(silu(r(conv)))), hist[-sl:].copy()

    # ---------------------------------------------------------------------------------------------- layer / model
    def layer(self, i, hidden, pos0=0, state=None, ple_emb=None, taps=None):
        """Qwen4MoeTextDecoderLayer on [T, hc * H]. state: per-layer dict (DeltaNet / KV / PLE conv), created when None."""
        c = self.c; p = f"layers.{i}"; state = state if state is not None else {}
        if (i + 1) in c["ple_layer_ids"]:
            if ple_emb is None: raise ValueError(f"layer {i} is a PLE layer: pass the n-gram rows of the tokens (ple_emb)")
            add, state["ple"] = self.ple(i, hidden, ple_emb, state.get("ple")); hidden = r(hidden.astype(F32) + add)
        mixed, hyper, inj = self.gated_residual(p + ".attn_hyper_connection", hidden)
        if taps is not None: taps["attn_mixed"] = mixed; taps["attn_inj"] = inj
        if c["layer_types"][i] == "linear_attention": blk, state["gdn"] = self.delta_net(i, mixed, state.get("gdn"))
        else: blk, state["kv"] = self.attention(i, mixed, pos0, state.get("kv"))
        if taps is not None: taps["block"] = blk
        hidden = self.inject(hyper, blk, inj)
        mixed, hyper, inj = self.gated_residual(p + ".mlp_hyper_connection", hidden)
        out, route = self.moe(i, mixed)
        if taps is not None: taps["mlp_mixed"] = mixed; taps["mlp"] = out; taps["route"] = route
        return self.inject(hyper, out, inj), state

    def embed(self, toks):
        """Canonical bf16 rows of embed_tokens, repeated on the hc_count residual streams: [T, hc * H]."""
        return np.tile(self.W("embed_tokens")[np.asarray(toks, np.int64)], (1, self.c["hc_count"]))

    # ---------------------------------------------------------------------------------------------- sessions (token by token)
    def start(self):
        """New decoding session: per-layer states, position, and the n-gram context of the PLE table (EOS at the start)."""
        raw = self.c["raw"]; eos = raw["eos_token_id"]; eos = eos[0] if isinstance(eos, list) else eos
        return dict(states=[None] * self.c["n_layers"], pos=0, ctx=[eos] * (raw["ngram_size"] - 1))

    def step(self, sess, toks, ple_table, last_only=True):
        """Feed `toks` (a prefill block or one token) to the session. ple_table: object with rows(idx) (formic.q4.ple_table).
        Returns the logits of the last position [1, vocab] (or of every position)."""
        toks = [int(t) for t in toks]; rows = ple_table.rows(self.ple_indices(toks, context=sess["ctx"]))
        L = self.c["n_layers"]; hidden = self.embed(toks)
        for i in range(L):
            hidden, sess["states"][i] = self.layer(i, hidden, sess["pos"], sess["states"][i], ple_emb=rows if (i + 1) in self.c["ple_layer_ids"] else None)
            self.drop(f"layers.{i}.")
        sess["pos"] += len(toks); sess["ctx"] = (sess["ctx"] + toks)[-len(sess["ctx"]):]
        return self.final(hidden[-1:] if last_only else hidden)[1]

    def generate(self, prompt, max_new, ple_table, stop=(), on_token=None):
        """Greedy decoding with per-layer states (the token-by-token path of an engine). Returns the generated ids."""
        sess = self.start(); lg = self.step(sess, prompt, ple_table); out = []
        for _ in range(max_new):
            t = int(np.argmax(lg[-1])); out.append(t)
            if on_token is not None: on_token(t)
            if t in stop: break
            lg = self.step(sess, [t], ple_table)
        return out

    def forward(self, toks, ple_rows, states=None, pos0=0, keep_weights=False, on_layer=None):
        """Whole text graph on the tokens `toks` (positions pos0 ..). ple_rows [T, ple_embed_dim]: the n-gram rows of the PLE
        table read for these tokens (rows `ple_indices(...)` of the 4-bit table, concatenated). states: list of per-layer
        states from a previous call (token-by-token decoding) or None. Returns (final [T, H] state, logits [T, vocab], states)."""
        L = self.c["n_layers"]; states = states if states is not None else [None] * L
        hidden = self.embed(toks)
        for i in range(L):
            hidden, states[i] = self.layer(i, hidden, pos0, states[i], ple_emb=ple_rows if (i + 1) in self.c["ple_layer_ids"] else None)
            if on_layer is not None: on_layer(i, hidden)
            if not keep_weights: self.drop(f"layers.{i}.")
        h, logits = self.final(hidden)
        return h, logits, states

    def final(self, hidden):
        """hyper_connection_mixer (no injection weights) then lm_head. Returns the [T, H] state and the logits."""
        h = self.gated_residual("hyper_connection_mixer", hidden, combine=False)
        return h, lin(h, self.W("lm_head"))


# ------------------------------------------------------------------------------------------------ n-gram hashing constants
_MASK64 = (1 << 64) - 1
_GAMMA, _M1, _M2, _PRIME_1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


def _splitmix64(v):
    v = (v + _GAMMA) & _MASK64; v = ((v ^ (v >> 30)) * _M1) & _MASK64; v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _layer_multipliers(vocab, ngram_size, ple_layer_index, seed):
    half = max(1, (((1 << 63) - 1) // max(vocab, 1)) // 2); base = seed + _PRIME_1 * ple_layer_index
    return [2 * (_splitmix64((base + _GAMMA * (k + 1)) & _MASK64) % half) + 1 for k in range(ngram_size)]


def _is_prime(v):
    if v < 2: return False
    if v % 2 == 0: return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p): p += 1
    return p


# ------------------------------------------------------------------------------------------------ MTP block
class Q4MtpRef(Q4Ref):
    """MTP block of Qwen4 (transformers 5.26 `MtpModel` with one `MtpLayerHC`): a draft of token p + 2 from the embedding of
    token p + 1 and the hidden streams of the main model at position p (output of its last layer, BEFORE the final mixer).

        e      = fc_embedding(norm_e(embed(x_{p+1})))                           [H]
        h_s    = fc_hidden(norm_h(streams_p)[s]) + e      for each stream s     [hc * H]
        h      = decoder layer (QSA attention with its own KV cache + MoE, hyper-connections; no PLE)
        logits = lm_head(mtp.hyper_connection_mixer(h))

    Package directory `annexes/mtp` (checkpoint names): E8 `mtp.<name>.weight` (experts `mtp.layers.0.mlp.experts.<which>.<e>`),
    small tensors `raw.mtp.<name>`. The indexer projection of the MTP attention is an E8 matrix here (raw bf16 in the core).
    Positions: the block at hidden position p works at position p + 1 (the position of the token it reads): rotary angle
    p + 1, KV entry number p (the MTP cache has no entry for position 0)."""

    def __init__(self, main, mtp_pkg, threads=32):
        self.main = main; self.P = mtp_pkg; self.threads = threads; self._cache = {}
        self.c = dict(main.c); self.c["n_layers"] = 1; self.c["layer_types"] = ["full_attention"]; self.c["ple_layer_ids"] = []

    def _e8(self, name):
        for k in (f"mtp.{name}.weight", f"mtp.{name}"):
            if k in self.P.manifest: return k
        return None

    def W(self, name):
        if name in ("lm_head", "embed_tokens"): return self.main.W(name)
        if name not in self._cache: self._cache[name] = self.P.mat(self._e8(name))
        return self._cache[name]

    def raw(self, name):
        k = "raw.mtp." + name
        if k in self.P.manifest:
            from ..ink.pkg import parse_raw, bf16_bits_to_f32
            a = parse_raw(open(self.P.path(k), "rb").read()); return bf16_bits_to_f32(a.view(np.uint16)).reshape(a.shape)
        e = self._e8(name[:-len(".weight")] if name.endswith(".weight") else name)
        if e is None: raise KeyError(name)
        return self.W(name[:-len(".weight")] if name.endswith(".weight") else name)

    def drop(self, prefix):
        pass

    def moe_expert_mats(self, i, used):
        with ThreadPoolExecutor(self.threads) as ex:
            return dict(zip(used, ex.map(lambda e: (self.P.mat(f"mtp.layers.0.mlp.experts.gate_up_proj.{e}"), self.P.mat(f"mtp.layers.0.mlp.experts.down_proj.{e}")), used)))

    def start(self):
        return dict(state=None, n=0)

    def step(self, sess, next_toks, streams, pos0=None, logits=True):
        """next_toks [T]: tokens at positions pos0 .. pos0 + T - 1; streams [T, hc * H]: last-layer output of the main model at
        positions pos0 - 1 .. pos0 + T - 2. pos0 defaults to (entries already in the MTP cache) + 1. Returns (mixed [T, H], logits)."""
        c = self.c; H, hc = c["hidden"], c["hc_count"]; T = len(next_toks)
        if pos0 is None: pos0 = sess["n"] + 1
        emb = self.main.W("embed_tokens")[np.asarray(next_toks, np.int64)] if isinstance(self.main.W("embed_tokens"), np.ndarray) else self.main.embed(next_toks)[:, :H]
        e = lin(rms_norm(emb, self.raw("pre_fc_norm_embedding.weight"), c["eps"]), self.W("fc_embedding"))
        hn = rms_norm(np.asarray(streams, F32), self.raw("pre_fc_norm_hidden.weight"), c["eps"], group=H)
        hp = lin(hn.reshape(T * hc, H), self.W("fc_hidden")).reshape(T, hc, H)
        hidden = r(hp.astype(F32) + e[:, None, :].astype(F32)).reshape(T, hc * H)
        hidden, sess["state"] = self.layer(0, hidden, pos0, sess["state"])
        sess["n"] += T
        mixed = self.gated_residual("hyper_connection_mixer", hidden, combine=False)
        return mixed, (lin(mixed, self.main.W("lm_head")) if logits else None)
