"""Inkling vision in the engine (W5): decoded weights (cached), the native tower (native/ink_vision*.inc, CPU and CUDA,
bit-identical), image cache, and the expansion of the chat template's image placeholders.

The FE8 vision matrices are decoded once with the V7 reference codec (formic.ink.pkg.InkPackage, the decoder the engine's own is
proven identical to) and cached as BF16 bits in <cache>/vision_bf16.npz (0.18 GiB); the small tensors are BF16 already."""
import hashlib, os
import numpy as np
from .ref_vision import VisionOracle, preprocess, expand_image_tokens, IMAGE_TOKEN  # noqa: F401

LAYER_KEYS = ["self_attn.q_proj.weight", "self_attn.q_proj.bias", "self_attn.k_proj.weight", "self_attn.k_proj.bias",
              "self_attn.v_proj.weight", "self_attn.v_proj.bias", "self_attn.out_proj.weight", "self_attn.out_proj.bias",
              "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias", "layernorm_before.weight", "layernorm_before.bias",
              "layernorm_after.weight", "layernorm_after.bias", "lambda_1", "lambda_2"]
HEAD_KEYS = ["embeddings.patch_embedding.weight", "embeddings.position_embedding.weight", "embeddings.class_embedding",
             "embeddings.cls_position_embedding", "pre_layernorm.weight", "pre_layernorm.bias", "merger.linear_1.weight", "merger.linear_2.weight"]


def _bf16_bits(a):
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _from_bits(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def load_weights(pkg, cache_dir):
    """{transformers name: float32 array} of the tower, from the cache (or decoded then cached)"""
    path = os.path.join(cache_dir, "vision_bf16.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: _from_bits(z[k]) for k in z.files}
    W = VisionOracle(pkg).weights()
    for k, v in W.items():                          # every tensor must be BF16-exact (canonical weights / raw BF16)
        if not np.array_equal(_from_bits(_bf16_bits(v)), v):
            raise ValueError(f"vision tensor {k} is not BF16-exact")
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **{k: _bf16_bits(v) for k, v in W.items()})
    os.replace(tmp, path)
    return W


def tensor_list(W, n_layers):
    out = [W[k] for k in HEAD_KEYS]
    for i in range(n_layers):
        out += [W[f"layers.{i}.{k}"] for k in LAYER_KEYS]
    return out


def image_key(src):
    if isinstance(src, np.ndarray):
        return "arr:" + hashlib.sha256(src.tobytes() + str(src.shape).encode()).hexdigest()
    if isinstance(src, (bytes, bytearray)):
        return "bytes:" + hashlib.sha256(src).hexdigest()
    if isinstance(src, str) and not src.startswith("data:") and os.path.exists(src):
        st = os.stat(src)
        return "file:" + hashlib.sha256(open(src, "rb").read()).hexdigest() + f":{st.st_size}"
    return "str:" + hashlib.sha256(str(src).encode()).hexdigest()
