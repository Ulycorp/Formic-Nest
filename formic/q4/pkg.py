"""Reader of Formic V2 packages (LUMEN package of Qwen4-35B-A3B written by LUMEN_Q1_V3.1/formic_v2, lab layout).

Layout of the core directory (`coeur/` of the delivered archive `coeur.tar`):
* `<name>.fe8`: one E8 matrix (V7 FE8 codec, unchanged). Canonical weight W = bf16_rne(f32(U) * (f32(step) / 2)).
  Names are the Hugging Face parameter names without the `model.language_model.` prefix and without `.weight`
  (`layers.0.linear_attn.in_proj_qkv`, `lm_head`, `embed_tokens`, ...). Routed experts: one file per expert,
  `layers.<i>.mlp.experts.gate_up_proj.<e>` [2 * inter, hidden] (rows [0, inter) = gate, [inter, 2 * inter) = up) and
  `layers.<i>.mlp.experts.down_proj.<e>` [hidden, inter].
* `raw.bf16.<full parameter name>.raw`: small tensors, bfloat16 bits, bit-exact (norms, routers, QSA indexer, PLE
  projections, in_proj_a / in_proj_b, block_inject_weight, shared_expert_gate, conv1d, A_log, dt_bias).
* `manifest.json`: name -> {file, kind ("e8" | "raw"), shape, bytes, sha256}.
The PLE table (`table_ple_4bits/`, shards `ple_table.shard_<s>` read as [1, rows * 128] with ONE step for the whole table),
the MTP block (`annexes/mtp/`) and the vision tower (`annexes/vision/`) are separate directories with the same file formats.

The E8 decoder used here is the UNMODIFIED V7 codec (formic/oracle_v7.py), independent of the native core, as in
formic/ink/pkg.py: the oracle and the engine share no decoding code.
"""
import json, os
import numpy as np
from ..ink.pkg import bf16_round, bf16_bits_to_f32, parse_raw

PREFIX = "model.language_model."


class Q4Package:
    def __init__(self, core_dir, config=None, codec=None):
        self.dir = core_dir
        self.manifest = json.load(open(os.path.join(core_dir, "manifest.json")))
        cfg = config
        if cfg is None:                                   # config.json of the original repository (annexes/modele/config.json)
            for cand in (os.path.join(core_dir, "aux.config.json"), os.path.join(core_dir, "config.json"),
                         os.path.join(os.path.dirname(core_dir), "annexes", "modele", "config.json")):
                if os.path.exists(cand):
                    cfg = cand; break
        self.config = json.load(open(cfg)) if isinstance(cfg, str) else (cfg or {})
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
        """Small tensor by its parameter name relative to the text model (`layers.0.mlp.gate.weight`) or full name, as float32."""
        for k in (f"raw.bf16.{PREFIX}{param}", f"raw.bf16.{param}"):
            if k in self.manifest:
                a = parse_raw(open(self.path(k), "rb").read())
                return bf16_bits_to_f32(a.view(np.uint16)).reshape(a.shape)
        raise KeyError(param)

    def codes(self, name):
        """E8 doubled codes U [m, n] (integers) and the FP16 steps [m] of one matrix."""
        U, steps, _ = self.codec.decode_matrix(open(self.path(name), "rb").read())
        return U, steps

    def mat(self, name):
        """Decoded E8 matrix: canonical BF16 weights as float32 [m, n]."""
        U, steps = self.codes(name)
        hs = steps.astype(np.float16).astype(np.float32) / np.float32(2.0)
        W = np.empty(U.shape, np.float32)
        for r0 in range(0, U.shape[0], 8192):           # by blocks of rows: bounded temporaries (lm_head: 248 320 rows)
            r1 = min(U.shape[0], r0 + 8192)
            W[r0:r1] = bf16_round(U[r0:r1].astype(np.float32) * hs[r0:r1, None])
        return W

    def expert(self, layer, which, e):
        """One routed expert matrix: which = "gate_up_proj" [2 * inter, hidden] or "down_proj" [hidden, inter]."""
        return self.mat(f"layers.{layer}.mlp.experts.{which}.{e}")


def text_config(cfg):
    """Flatten config.json (ConditionalGeneration or text-only) into the fields the engine and the oracle use."""
    c = cfg.get("text_config", cfg)
    rp = c.get("rope_parameters", {}) or {}
    return dict(
        hidden=c["hidden_size"], n_layers=c["num_hidden_layers"], vocab=c["vocab_size"], eps=float(c.get("rms_norm_eps", 1e-6)),
        layer_types=list(c["layer_types"]), hc_count=c["hc_count"], hc_lowrank=c["hc_lowrank"],
        n_heads=c["num_attention_heads"], n_kv=c["num_key_value_heads"], head_dim=c["head_dim"],
        lin_nk=c["linear_num_key_heads"], lin_nv=c["linear_num_value_heads"], lin_dk=c["linear_key_head_dim"], lin_dv=c["linear_value_head_dim"],
        conv_k=c["linear_conv_kernel_dim"], n_exp=c["num_experts"], top_k=c["num_experts_per_tok"], inter=c["moe_intermediate_size"],
        shared_inter=c["shared_expert_intermediate_size"], norm_topk=bool(c.get("norm_topk_prob", True)),
        rope_theta=float(rp.get("rope_theta", 10000.0)), partial_rotary=float(rp.get("partial_rotary_factor", 1.0)),
        mrope_section=list(rp.get("mrope_section", [11, 11, 10])), ple_layer_ids=list(c.get("ple_layer_ids", [])),
        output_gate=c.get("output_gate_type") or c.get("hidden_act", "silu"), raw=c)
