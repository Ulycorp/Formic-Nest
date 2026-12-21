"""formic tune on a Mac: the fast prompt reading (Formic V2 Flash, Apple GPUs).

The fast reading of a Mac runs its matrix products on the GPU's matrix units: the Metal 4 matmul2d tiles where the GPU has them,
else the simdgroup matrices, with 8-bit or bf16 products. The Metal backend picks its path once per process (its self-tests at the
first product), so every candidate here is one process of its own: it loads the engine with the machine profile just written,
measures the reading of a long prompt, and keeps the next-token distributions of 64 positions that follow a prompt of real text
(the sources of this package). The exact reading (FORMIC_Q4_READ_TC=0) gives the reference. A candidate is acceptable when its
mean KL(exact || fast) is at most 0.01 and the most likely token is the same at 97 % of the positions or more -- the published
level of the fast reading; the fastest acceptable one is kept only when it beats the default by 2 % in a second, alternated run.
What is kept goes to the profile as `reading_env` (applied at load unless the operator set the variable) with its measurements.

    python -m formic.q4.tune_read <package> <cache> <out.npz> <env json> [<ids.npz>]     (one candidate: what tune_reading runs)
"""
import json, os, subprocess, sys, tempfile, time
import numpy as np

KL_MAX, TOP1_MIN, GAIN_MIN = 0.01, 0.97, 0.02
PROMPT, POSITIONS, READ_TOKENS = 2000, 64, 8192
# (env, label): the default first; the others are the paths a Mac may have (the self-tests turn off what it lacks)
CANDIDATES = [({}, "default (matrix units as the self-tests found them)"),
              ({"FORMIC_METAL_I8": "0"}, "bf16 products (no 8-bit products)"),
              ({"FORMIC_METAL_MPP": "0"}, "simdgroup matrices (no Metal 4 matmul2d)"),
              ({"FORMIC_Q4_READ_BLOCK_MAC": "2048"}, "blocks of 2048 rows")]


def _text_ids(tok, n):
    """n tokens of real text: the Python sources and documents of this package, in a fixed order"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ids = []
    for dp, dn, fn in sorted(os.walk(root)):
        dn.sort()
        for f in sorted(fn):
            if not f.endswith((".py", ".md", ".txt")): continue
            try: ids += list(tok.encode(open(os.path.join(dp, f), encoding="utf-8").read()))
            except (OSError, UnicodeDecodeError): continue
            if len(ids) >= n: return ids[:n]
    return (ids * (n // max(1, len(ids)) + 1))[:n]


def worker(pkg, cache, out, env, ids_from=None):
    os.environ.update(env); os.environ.setdefault("FORMIC_FX_CACHE", "1")
    from .engine import Q4Engine
    from .tune import long_tokens, measure_prefill
    e = Q4Engine(pkg, cache, gpu=True, ctx=READ_TOKENS + 4096, profile=os.environ.get("FORMIC_Q4_PROFILE") or "auto", log=lambda s: None)
    try:
        S = e.S; res = {}
        ids = [int(x) for x in np.load(ids_from)["ids"]] if ids_from else _text_ids(e.tok, PROMPT + POSITIONS)
        e.reset(); S.feed(ids[:PROMPT - 1], ids[PROMPT - 1] if e.m.mtp_on else -1)
        lg = np.empty((POSITIONS, e.m.vocab), np.float32)
        for i in range(POSITIONS): lg[i] = S.forward([ids[PROMPT - 1 + i]])
        # the reading speed: a long prompt by slices of the engine's block, once to warm up, then three times (median)
        lt = long_tokens(e, READ_TOKENS); rm = e.m.read_mode(); chunk = max(256, int(rm.get("block") or 0)); sp = []
        for r in range(4):
            v = measure_prefill(e, lt, chunk)[0]
            if r: sp.append(v)
        np.savez(out, ids=np.asarray(ids, np.int32), logits=lg, tok_s=float(np.median(sp)), mode=json.dumps(e.m.read_mode()))
    finally:
        e.close()


def _log_softmax(x):
    x = x.astype(np.float64); m = x.max(axis=-1, keepdims=True); z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def fidelity(ref, fast):
    """mean KL(ref || fast) of the next-token distributions, and the share of positions with the same most likely token"""
    a, b = _log_softmax(ref), _log_softmax(fast)
    kl = (np.exp(a) * (a - b)).sum(axis=-1)
    return float(kl.mean()), float((ref.argmax(-1) == fast.argmax(-1)).mean())


def _run(pkg, cache, env, tmp, tag, ids_from=None, log=print):
    out = os.path.join(tmp, f"{tag}.npz")
    cmd = [sys.executable, "-m", "formic.q4.tune_read", pkg, cache, out, json.dumps(env)] + ([ids_from] if ids_from else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ))
    if r.returncode != 0 or not os.path.exists(out):
        log(f"    {tag}: failed ({(r.stderr or '').strip().splitlines()[-1:] or '?'})"); return None
    return dict(np.load(out))


def tune_reading(pkg, cache, log=print, quick=False):
    """The reading paths of this Mac in turn (one process each). Returns dict(env, table, reference) for the profile."""
    tmp = tempfile.mkdtemp(prefix="formic_tune_read_"); t0 = time.time()
    log("  exact reading (the reference of the fidelity check)")
    ref = _run(pkg, cache, {"FORMIC_Q4_READ_TC": "0"}, tmp, "exact", log=log)
    if ref is None: return dict(env={}, table=[], error="the exact reading failed")
    ids = os.path.join(tmp, "exact.npz"); table = []
    log(f"    exact: {float(ref['tok_s']):.0f} tokens/s")
    for env, lab in (CANDIDATES[:1] if quick else CANDIDATES):
        r = _run(pkg, cache, env, tmp, "c%d" % len(table), ids, log=log)
        if r is None: table.append(dict(env=env, label=lab, ok=False, error="failed")); continue
        kl, top1 = fidelity(ref["logits"], r["logits"]); ok = kl <= KL_MAX and top1 >= TOP1_MIN
        mode = json.loads(str(r["mode"]))
        table.append(dict(env=env, label=lab, tok_s=round(float(r["tok_s"]), 1), kl=round(kl, 5), top1=round(top1, 4), ok=ok,
                          metal_products=mode.get("metal_products"), int8_products=mode.get("int8_products"), block=mode.get("block")))
        log(f"    {lab}: {float(r['tok_s']):.0f} tokens/s, mean KL {kl:.4f}, same top token {100 * top1:.1f} %" + ("" if ok else "  -- outside the limits, not kept"))
    keep = {}; d = table[0] if table and table[0].get("ok") else None
    good = [t for t in table[1:] if t.get("ok") and d and t["tok_s"] >= d["tok_s"] * (1 + GAIN_MIN)]
    if good:
        best = max(good, key=lambda t: t["tok_s"]); log(f"  confirmation: {best['label']} against the default, in turn")
        runs = {"d": [d["tok_s"]], "b": [best["tok_s"]]}
        for k, env in (("b", best["env"]), ("d", {}), ("d", {}), ("b", best["env"])):
            r = _run(pkg, cache, env, tmp, f"conf{len(runs['d']) + len(runs['b'])}", ids, log=log)
            if r is not None: runs[k].append(float(r["tok_s"]))
        md, mb = float(np.median(runs["d"])), float(np.median(runs["b"]))
        if mb >= md * (1 + GAIN_MIN): keep = best["env"]; log(f"  -> {best['label']}: {mb:.0f} against {md:.0f} tokens/s (kept)")
        else: log(f"  -> the default: {best['label']} {mb:.0f} against {md:.0f} tokens/s (gain not confirmed)")
    elif d is None: log("  !! the default fast reading is outside the limits of the fidelity check on this Mac: `formic serve --exact-read` reads exactly")
    else: log("  -> the default (nothing faster within the limits)")
    return dict(env=keep, table=table, exact_tok_s=round(float(ref["tok_s"]), 1), limits=dict(kl_max=KL_MAX, top1_min=TOP1_MIN), seconds=round(time.time() - t0, 1),
                prompt=PROMPT, positions=POSITIONS, read_tokens=READ_TOKENS)


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
