"""Reader of FORMIC-Ink packages (format "FORMIC-Ink E8 package v1", written by formic_inkling/lab/ink_package.py).

* `<name>.fe8`: one E8 matrix (V7 FE8 codec). Canonical weight W = bf16_rne(f32(U) * (f32(step) / 2)).
* `raw.bf16.<param>.raw` (numpy "<u2", bfloat16 bits) and `raw.f32.<param>.raw` ("<f4"): small tensors, bit-exact.
* `manifest.json` maps every tensor name to its file (long names are hashed by the writer).

The E8 decoder used here is the UNMODIFIED V7 codec (formic/oracle_v7.py), independent of the native core: the oracle
and the engine share no decoding code.
"""
import json, os, struct, zlib
import numpy as np

RAW_MAGIC = b"FE8RAW01"


def bf16_round(x):
    """Round float32 values to the nearest bfloat16 (ties to even), returned as float32 (finite inputs)."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    b = a.view(np.uint32)
    # finite values: b + 0x7FFF + lsb never overflows 32 bits (largest finite magnitude 0x7F7FFFFF / 0xFF7FFFFF)
    out = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return out.view(np.float32).reshape(a.shape)


def bf16_bits_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def parse_raw(data):
    if data[:8] != RAW_MAGIC:
        raise ValueError("not a raw tensor file")
    (crc,) = struct.unpack_from("<I", data, 8)
    body = data[12:]
    if zlib.crc32(body) != crc:
        raise ValueError("raw tensor checksum mismatch")
    ld = body[0]; dt = np.dtype(body[1:1 + ld].decode()); p = 1 + ld
    nd = body[p]; p += 1
    shape = struct.unpack_from(f"<{nd}Q", body, p); p += 8 * nd
    return np.frombuffer(body[p:], dtype=dt).reshape(shape).copy()


class InkPackage:
    def __init__(self, pkg_dir, codec=None):
        self.dir = pkg_dir
        self.manifest = json.load(open(os.path.join(pkg_dir, "manifest.json")))
        self.config = json.load(open(os.path.join(pkg_dir, "aux.config.json")))
        self._codec = codec

    @property
    def codec(self):
        if self._codec is None:
            from .. import oracle_v7
            self._codec = oracle_v7.load()
        return self._codec

    def has(self, name):
        return name in self.manifest

    def path(self, name):
        return os.path.join(self.dir, self.manifest[name]["file"])

    def shape(self, name):
        return tuple(self.manifest[name]["shape"])

    def raw(self, param):
        """Small tensor of the text model by its parameter name (without the raw.<dtype>. prefix), as float32."""
        for dt in ("bf16", "f32"):
            k = f"raw.{dt}.{param}"
            if k in self.manifest:
                a = parse_raw(open(self.path(k), "rb").read())
                return bf16_bits_to_f32(a.view(np.uint16)).reshape(a.shape) if dt == "bf16" else a.astype(np.float32)
        raise KeyError(param)

    def mat(self, name):
        """Decoded E8 matrix: canonical BF16 weights as float32 [m, n]."""
        U, steps, _ = self.codec.decode_matrix(open(self.path(name), "rb").read())
        hs = steps.astype(np.float16).astype(np.float32) / np.float32(2.0)
        W = np.empty(U.shape, np.float32)
        for r0 in range(0, U.shape[0], 8192):           # by blocks of rows: bounded temporaries (embedding: 201 024 rows)
            r1 = min(U.shape[0], r0 + 8192)
            W[r0:r1] = bf16_round(U[r0:r1].astype(np.float32) * hs[r0:r1, None])
        return W


def text_config(pkg_cfg):
    """Flatten aux.config.json (ConditionalGeneration or text-only) into the fields the engine and the oracle use."""
    c = pkg_cfg.get("text_config", pkg_cfg)
    lc = c.get("loop_config", {})
    L = c["num_hidden_layers"]
    if c.get("layer_types"):
        sliding = [t == "hybrid_sliding" for t in c["layer_types"]]
    elif c.get("local_layer_ids") is not None:
        loc = set(c["local_layer_ids"]); sliding = [i in loc for i in range(L)]
    else:
        sliding = [(i + 1) % 6 != 0 for i in range(L)]
    # transformers' default formula (layer_types absent): "hybrid" if (i + 1) % 6 == 0 -> must agree with local_layer_ids
    if not c.get("layer_types") and c.get("local_layer_ids") is not None and L % 6 == 0:
        assert sliding == [(i + 1) % 6 != 0 for i in range(L)], "local_layer_ids disagree with the transformers default"
    return dict(
        hidden=c["hidden_size"], n_layers=L, vocab=c["vocab_size"], vocab_out=c.get("unpadded_vocab_size", c["vocab_size"]),
        n_heads=c["num_attention_heads"], n_kv=c["num_key_value_heads"], head_dim=c["head_dim"],
        swa_heads=c.get("swa_num_attention_heads", c["num_attention_heads"]),
        swa_kv=c.get("swa_num_key_value_heads", c["num_key_value_heads"]), swa_head_dim=c.get("swa_head_dim", c["head_dim"]),
        window=c.get("sliding_window_size", 1024), d_rel=c["d_rel"], rel_extent=c["rel_extent"],
        log_floor=float(c.get("log_scaling_n_floor", 8192)), log_alpha=float(c.get("log_scaling_alpha", 0.1)),
        eps=float(c.get("rms_norm_eps", 1e-6)), qk_clip=float(c["qk_l2_clip_threshold"]), rel_clip=float(c["rel_l2_clip_threshold"]),
        conv_k=c.get("sconv_kernel_size", c.get("conv_kernel_size", 4)), block=c.get("n_layers_per_attn_res_block", 6),
        n_exp=c.get("n_routed_experts", 128), top_k=c.get("num_experts_per_tok", 8),
        inter=c.get("intermediate_size", c.get("moe_intermediate_size", 1152)),
        gate_cap=float(c.get("mlp_gate_softcap", 4.0)), up_cap=float(c.get("mlp_up_softcap", 25.0)),
        route_scale=float(c.get("route_scale", 8.0)), logit_cap=float(c.get("final_logit_softcapping", 30.0)),
        loop_start=lc.get("core_start", c.get("loop_layer_index_start", 6)), loop_end=lc.get("core_end", c.get("loop_layer_index_end", 18)),
        passes=lc.get("num_passes", c.get("loop_num_passes", 3)), gate_rank=lc.get("gate_rank", c.get("loop_gate_rank", 64)),
        sliding=sliding, eos=pkg_cfg.get("eos_token_id", c.get("eos_token_id")),
    )
