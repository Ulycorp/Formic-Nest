"""ReferenceComparator: independent NumPy port of the transformers Qwen3.5 text forward (modeling_qwen3_5.py, 5.22.2),
on weights decoded by the V7 ORACLE (unmodified fcodec.py + fe8c.c), BF16 rounding emulated at the same tensor
boundaries as the BF16 model. Prefill only (no cache): the GDN layers use the CHUNKED algorithm of the HF code
(torch_chunk_gated_delta_rule, forward-substitution branch), the native runtime uses the recurrent form; both are equal
in real arithmetic, so this cross-checks the runtime's state handling. Slow (decodes every matrix with the oracle).

Attention: fp32 scores / softmax / weighted sum, output rounded to BF16 (same documented choice as the runtime; the
reference kernel used on the pod (sdpa) is not recorded)."""
import json, os, struct, tempfile, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import oracle_v7
from .native import text_config


def bf(x):
    """float32 -> bfloat16 (round to nearest even) -> float32"""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class RefModel:
    acc64 = False      # True: linear layers accumulate in float64 (noise-floor experiment), output still rounded to bf16

    def __init__(self, pkg, tmpdir=None, threads=6):
        self.pkg = pkg; self.fc = oracle_v7.load()
        self.man = json.load(open(os.path.join(pkg, "manifest.json")))
        self.c, _ = text_config(pkg)
        self.tmp = tmpdir or tempfile.gettempdir(); self.threads = threads

    # ---------------------------------------------------------------- weights
    def _blob(self, name):
        return open(os.path.join(self.pkg, self.man[name]["file"]), "rb").read()

    def W(self, name):
        bits, U, steps, extra = oracle_v7.canonical_bf16_bits(self._blob(name))
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def Ws(self, names):
        with ThreadPoolExecutor(self.threads) as ex:
            return dict(zip(names, ex.map(self.W, names)))

    def raw(self, name):
        data = self._blob("raw." + name); body = data[12:]
        assert data[:8] == b"FE8RAW01" and zlib.crc32(body) == struct.unpack_from("<I", data, 8)[0]
        ld = body[0]; dt = np.dtype(body[1:1 + ld].decode()); p = 1 + ld; nd = body[p]; p += 1
        shape = struct.unpack_from(f"<{nd}Q", body, p); p += 8 * nd
        return np.frombuffer(body[p:], dtype=dt).reshape(shape).astype(np.float32)

    def big_codes(self, name):
        """Oracle decode of a huge matrix into a temporary memmap: returns (U memmap, half steps)."""
        fc = self.fc; blob = self._blob(name); mv = memoryview(blob)
        magic, ver, mode, p, m, n, plen, crc = fc.HDR.unpack_from(mv, 0)
        payload = mv[fc.HDR.size:fc.HDR.size + plen]
        assert zlib.crc32(payload) == crc
        steps = np.frombuffer(payload, dtype=np.float16, count=m).copy(); pos = 2 * m
        extra, pos = fc._unpack_extra(payload, pos); assert not extra
        tabs, pos = fc._unpack_tables(payload, pos)
        (ln,) = struct.unpack_from("<Q", payload, pos); pos += 8
        stream = np.frombuffer(payload, dtype=np.uint8, count=ln, offset=pos)
        desc, cums = fc._tab_arrays(tabs)
        fd, path = tempfile.mkstemp(suffix=".i32", dir=self.tmp); os.close(fd)
        U = np.memmap(path, dtype=np.int32, mode="w+", shape=(m, n))
        rc = fc._lib.fe8_decode(mode, fc._ptr(stream), ln, m * n // 8, len(tabs), fc._ptr(desc), fc._ptr(cums), fc.P,
                                U.ctypes.data_as(fc.ctypes.c_void_p))
        assert rc == 0
        return U, steps.astype(np.float32) / 2.0, path

    # ---------------------------------------------------------------- ops (literal ports)
    def linear(self, x, W):
        if self.acc64:
            return bf((x.astype(np.float64) @ W.T.astype(np.float64)).astype(np.float32))
        return bf(x.astype(np.float32) @ W.T)

    def rmsnorm1p(self, x, w):
        x32 = x.astype(np.float32)
        var = (x32 * x32).mean(-1, keepdims=True)
        return bf((x32 / np.sqrt(var + self.c.eps)) * (1.0 + w))

    def gdn(self, i, h, W):
        c = self.c; T = h.shape[0]; p = f"layers.{i}.linear_attn."
        kdim = c.lin_nk * c.lin_dk; vdim = c.lin_nv * c.lin_dv
        qkv = self.linear(h, W[p + "in_proj_qkv"])               # [T, 10240] bf16
        z = self.linear(h, W[p + "in_proj_z"]).reshape(T, c.lin_nv, c.lin_dv)
        b = self.linear(h, W[p + "in_proj_b"]); a = self.linear(h, W[p + "in_proj_a"])
        cw = self.raw(p + "conv1d.weight")[:, 0, :]               # [C, K]
        K = cw.shape[1]
        xp = np.concatenate([np.zeros((K - 1, qkv.shape[1]), np.float32), qkv], 0)
        conv = np.zeros_like(qkv)
        for j in range(K):
            conv += cw[:, j][None, :] * xp[j:j + T]
        act = bf(silu(bf(conv)))
        q = act[:, :kdim].reshape(T, c.lin_nk, c.lin_dk); k = act[:, kdim:2 * kdim].reshape(T, c.lin_nk, c.lin_dk)
        v = act[:, 2 * kdim:].reshape(T, c.lin_nv, c.lin_dv)
        beta = bf(sigmoid(b))
        sp_in = a + self.raw(p + "dt_bias")
        g = -np.exp(self.raw(p + "A_log")) * np.where(sp_in > 20, sp_in, np.log1p(np.exp(np.minimum(sp_in, 20))))   # torch softplus
        rep = c.lin_nv // c.lin_nk
        q = np.repeat(q, rep, axis=1); k = np.repeat(k, rep, axis=1)
        core, state = self.chunk_gdr(q, k, v, g, beta)
        core = bf(core)                                           # [T, nv, dv]
        # RMSNormGated
        var = (core * core).mean(-1, keepdims=True)
        hn = bf(core / np.sqrt(var + c.eps))
        hn = bf(self.raw(p + "norm.weight")[None, None, :] * hn)
        out = bf(hn * silu(z)).reshape(T, vdim)
        return self.linear(out, W[p + "out_proj"]), dict(ssm=state, conv=qkv[-(K - 1):].copy())

    @staticmethod
    def chunk_gdr(q, k, v, g, beta, chunk=64):
        """torch_chunk_gated_delta_rule, batch 1, use_qk_l2norm_in_kernel=True; inputs [T, H, D]."""
        def l2n(x):
            return x * (1.0 / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6))
        q, k, v = [np.transpose(x, (1, 0, 2)).astype(np.float32) for x in (q, k, v)]       # [H, T, D]
        beta = np.transpose(beta).astype(np.float32); g = np.transpose(g).astype(np.float32)  # [H, T]
        q = l2n(q); k = l2n(k)
        q = q * (q.shape[-1] ** -0.5)
        H, T, Dk = k.shape; Dv = v.shape[-1]
        pad = (chunk - T % chunk) % chunk
        q, k, v = [np.pad(x, ((0, 0), (0, pad), (0, 0))) for x in (q, k, v)]
        beta, g = [np.pad(x, ((0, 0), (0, pad))) for x in (beta, g)]
        Tp = T + pad; nc = Tp // chunk
        vb = v * beta[..., None]; kb = k * beta[..., None]
        q, k, kb, vb = [x.reshape(H, nc, chunk, x.shape[-1]) for x in (q, k, kb, vb)]
        g = g.reshape(H, nc, chunk)
        upper = np.triu(np.ones((chunk, chunk), bool), 1)
        cg = np.cumsum(g, axis=-1)
        pd = cg[..., :, None] - cg[..., None, :]
        pd = np.where(upper, -np.inf, pd); pd = np.exp(pd).astype(np.float32)
        ut = (kb @ np.swapaxes(k, -1, -2)) * pd
        intra = (q @ np.swapaxes(k, -1, -2)) * pd
        dkb = kb * np.exp(cg)[..., None]
        ut = -np.tril(ut, -1)
        for i in range(1, chunk):
            row = ut[..., i, :i].copy(); sub = ut[..., :i, :i].copy()
            ut[..., i, :i] = row + (row[..., :, None] * sub).sum(-2)
        ut = ut + np.eye(chunk, dtype=np.float32)
        newv = ut @ vb; kcd = ut @ dkb
        S = np.zeros((H, Dk, Dv), np.float32)
        out = np.zeros_like(newv)
        qd = q * np.exp(cg)[..., None]
        kd = k * np.exp(cg[..., -1:] - cg)[..., None]
        cdec = np.exp(cg[..., -1])[..., None, None]
        for i in range(nc):
            vn = newv[:, i] - kcd[:, i] @ S
            out[:, i] = qd[:, i] @ S + intra[:, i] @ vn
            S = S * cdec[:, i] + np.swapaxes(kd[:, i], -1, -2) @ vn
        out = out.reshape(H, Tp, Dv)[:, :T]
        return np.transpose(out, (1, 0, 2)), S

    def attn(self, i, h, W, pos0=0):
        c = self.c; T = h.shape[0]; p = f"layers.{i}.self_attn."; hd = c.head_dim; rd = c.rot_dim; half = rd // 2
        q2 = self.linear(h, W[p + "q_proj"]).reshape(T, c.n_heads, 2 * hd)
        q, gate = q2[..., :hd], q2[..., hd:].reshape(T, -1)
        q = self.rmsnorm1p(q, self.raw(p + "q_norm.weight"))
        k = self.rmsnorm1p(self.linear(h, W[p + "k_proj"]).reshape(T, c.n_kv, hd), self.raw(p + "k_norm.weight"))
        v = self.linear(h, W[p + "v_proj"]).reshape(T, c.n_kv, hd)
        inv = (1.0 / (np.float32(c.rope_theta) ** (np.arange(0, rd, 2, dtype=np.float32) / np.float32(rd)))).astype(np.float32)
        pos = np.arange(pos0, pos0 + T, dtype=np.float32)
        fr = pos[:, None] * inv[None, :]
        cos = bf(np.cos(np.concatenate([fr, fr], -1)))[:, None, :]; sin = bf(np.sin(np.concatenate([fr, fr], -1)))[:, None, :]

        def rope(x):
            xr = x[..., :rd]; rot = np.concatenate([-xr[..., half:], xr[..., :half]], -1)
            return np.concatenate([bf(bf(xr * cos) + bf(rot * sin)), x[..., rd:]], -1)
        q = rope(q); k = rope(k)
        grp = c.n_heads // c.n_kv
        kk = np.repeat(k, grp, axis=1); vv = np.repeat(v, grp, axis=1)          # [T, nh, hd]
        sc = np.einsum("thd,shd->hts", q, kk) * np.float32(hd ** -0.5)
        sc = np.where(np.triu(np.ones((T, T), bool), 1)[None], -np.inf, sc)
        sc = sc - sc.max(-1, keepdims=True); pr = np.exp(sc); pr = pr / pr.sum(-1, keepdims=True)
        o = bf(np.einsum("hts,shd->thd", pr.astype(np.float32), vv)).reshape(T, -1)
        o = bf(o * bf(sigmoid(gate)))
        return self.linear(o, W[p + "o_proj"]), dict(k=k, v=v)

    def mlp(self, i, h, W):
        p = f"layers.{i}.mlp."
        g = self.linear(h, W[p + "gate_proj"]); u = self.linear(h, W[p + "up_proj"])
        return self.linear(bf(bf(silu(g)) * u), W[p + "down_proj"])

    # ---------------------------------------------------------------- forward
    def forward(self, tokens, layers=None, logits=True, log=print):
        c = self.c; tokens = np.asarray(tokens); T = len(tokens)
        U, hs, path = self.big_codes("embed_tokens")
        h = bf(oracle_v7_rows(U, hs, tokens)); _drop_memmap(U, path); del U
        hidden = [h.copy()]; states = {}
        nl = c.n_layers if layers is None else layers
        for i in range(nl):
            pre = f"layers.{i}."
            attn = c.layer_is_attn[i] == 1
            names = [pre + n for n in (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"] if attn else
                     ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj"])
                     + ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]]
            W = self.Ws(names)
            x = self.rmsnorm1p(h, self.raw(pre + "input_layernorm.weight"))
            o, st = (self.attn(i, x, W) if attn else self.gdn(i, x, W))
            states[i] = st
            h = bf(h + o)
            x = self.rmsnorm1p(h, self.raw(pre + "post_attention_layernorm.weight"))
            h = bf(h + self.mlp(i, x, W))
            hidden.append(h.copy()); del W
            if log: log(f"ref layer {i} done")
        out = None
        if logits and nl == c.n_layers:
            x = self.rmsnorm1p(h, self.raw("norm.weight"))
            U, hs, path = self.big_codes("lm_head")
            out = np.empty((T, c.vocab), np.float32)
            for r0 in range(0, c.vocab, 16384):
                r1 = min(c.vocab, r0 + 16384)
                Wc = (oracle_v7.f32_to_bf16_bits(np.asarray(U[r0:r1]).astype(np.float32) * hs[r0:r1, None]).astype(np.uint32) << 16).view(np.float32)
                out[:, r0:r1] = self.linear(x, Wc)
            _drop_memmap(U, path); del U
        return out, hidden, states


def _drop_memmap(U, path):
    try:
        U._mmap.close()
    except Exception:
        pass
    try:
        os.remove(path)
    except OSError:
        pass


def oracle_v7_rows(U, hs, rows):
    r = np.asarray(U[np.asarray(rows)]).astype(np.float32) * hs[np.asarray(rows), None]
    return (oracle_v7.f32_to_bf16_bits(r).astype(np.uint32) << 16).view(np.float32)
