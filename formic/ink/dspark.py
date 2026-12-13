"""DSpark drafter of Formic V1.5 on the GPU graph (native/ink_dspark.inc): the Python side builds the small tables the kernels
need and caches them next to the drafter files:
  * alpha [L + 1, 4]: bf16(softmax(fuse_weight)) (rows: draft layers, then the Markov head);
  * invf [hd / 2]: RoPE inverse frequencies theta^(-2i / hd) in float32;
  * w1 [201 024, 256]: the Markov token table (E8 matrix of the package, decoded to its canonical bf16 values);
  * fw [Vpad, 256], fb [Vpad]: the Markov output folded into the target lm_head, bf16(lm_head @ hidden_out) in float64
    (rows past the real vocabulary are zero).
Same values as the NumPy oracle (formic/ink/ref_dspark.py), which validated the port (acceptance, docs/DSPARK_ARCHITECTURE.md).
"""
import json, os
import numpy as np
from .pkg import InkPackage, bf16_round

TABLES = "dspark_tables_pkg.npz"


def _bits(a):
    return (np.ascontiguousarray(bf16_round(np.asarray(a, np.float32))).view(np.uint32) >> 16).astype(np.uint16)


def build_tables(pkg_dir, ds_dir, vpad, log=print):
    path = os.path.join(ds_dir, TABLES)
    if os.path.exists(path):
        z = np.load(path)
        if int(z["vpad"]) == vpad:
            return {k: z[k] for k in z.files}
    p = InkPackage(pkg_dir)
    mc = p.config.get("mtp_config") or json.load(open(os.path.join(ds_dir, "config.json")))["mtp_config"]
    fwt = p.raw("mtp.fuse_weight").astype(np.float32)
    e = np.exp(fwt - fwt.max(-1, keepdims=True)); alpha = bf16_round((e / e.sum(-1, keepdims=True)).astype(np.float32))
    hd = mc["head_dim"]
    invf = (1.0 / (np.float32(mc["rope_theta"]) ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))).astype(np.float32)
    log("DSpark: decoding the Markov token table ...")
    w1 = _bits(p.mat("mtp.markov_head.markov_w1.weight"))
    fold = os.path.join(ds_dir, "dspark_fold_pkg.npz")
    if os.path.exists(fold):
        z = np.load(fold); fw, fb = z["fw"], z["fb"]
    else:
        log("DSpark: folding the Markov output into the lm_head (float64, a few minutes) ...")
        lm = p.mat("llm.unembed"); hw = p.mat("mtp.markov_head.hidden_out.weight").astype(np.float64)
        hb = p.raw("mtp.markov_head.hidden_out.bias").astype(np.float64)
        fw = np.empty((lm.shape[0], hw.shape[1]), np.float32); fb = np.empty(lm.shape[0], np.float32)
        for a in range(0, lm.shape[0], 8192):
            l64 = lm[a:a + 8192].astype(np.float64)
            fw[a:a + 8192] = bf16_round((l64 @ hw).astype(np.float32)); fb[a:a + 8192] = bf16_round((l64 @ hb).astype(np.float32))
        np.savez(fold, fw=fw, fb=fb)
    fwp = np.zeros((vpad, fw.shape[1]), np.uint16); fwp[:fw.shape[0]] = _bits(fw)
    fbp = np.zeros(vpad, np.float32); fbp[:fb.shape[0]] = fb
    cfg = np.array([mc["num_hidden_layers"], mc["num_attention_heads"], mc["num_key_value_heads"], hd, mc["intermediate_size"],
                    mc["markov_rank"], mc["sliding_window_size"], mc["block_size"], sum(1 << i for i in mc["local_layer_ids"])]
                   + list(mc["target_layer_ids"]), np.int32)
    tc = p.config.get("text_config", p.config)
    fcfg = np.array([mc.get("rms_norm_eps", 1e-6), tc.get("final_logit_softcapping", 30.0)], np.float32)
    t = dict(alpha=alpha.astype(np.float32), invf=invf, w1=w1, fw=fwp, fb=fbp, cfg=cfg, fcfg=fcfg, vpad=np.int64(vpad))
    np.savez(path, **t)
    return t


class DSparkDrafter:
    """Drafter for formic/ink/spec.py: propose(context, k) -> (drafts, match_len); the anchor is context[-1] (the last emitted
    token, not yet processed), its position is the state's position."""
    fixed_cost = True                                 # a model pass per window: the policy counts it (formic/ink/spec.py)
    match_n = 8                                       # one acceptance bucket for every DSpark window

    def __init__(self, m, st):
        self.m, self.st = m, st

    def propose(self, context, k):
        d = self.m.dspark_draft(self.st, int(context[-1]))
        return d[:max(0, k)], self.match_n
