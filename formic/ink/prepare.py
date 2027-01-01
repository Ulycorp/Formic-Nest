"""Cache of an Inkling package: decoder-state index + FV2 fast views, every row verified bit for bit against the canonical
decoder (same files and report format as formic/prepare.py, so the generic GPU placement reads them unchanged).

  python -m formic.ink.prepare <pkg> <cache> [--threads N] [--rebuild]
"""
import argparse, json, os, sys, time
from . import native as inkn
from .. import native as qn

FORMAT = "FV2"


def ensure_unembed_pad(pkg, cache, log=print):
    """llm.unembed has 200 058 rows (not a multiple of 8, needed by FV2 and the GPU kernels): write
    <cache>/llm.unembed.pad8.fe8 = the same codes and FP16 steps plus zero rows (zero codes, zero step) up to a multiple
    of 8, re-encoded with the V7 codec, and check by decoding that every real row is identical and the extra rows are 0."""
    import hashlib
    import numpy as np
    from .pkg import InkPackage
    p = InkPackage(pkg); m, n = p.shape("llm.unembed")
    if m % 8 == 0:
        return None
    os.makedirs(cache, exist_ok=True)
    out = os.path.join(cache, "llm.unembed.pad8.fe8"); rep = os.path.join(cache, "llm.unembed.pad8.json")
    src = open(p.path("llm.unembed"), "rb").read(); src_sha = hashlib.sha256(src).hexdigest()
    if os.path.exists(out) and os.path.exists(rep):
        r = json.load(open(rep))
        if r.get("verified") and r.get("source_sha256") == src_sha and r.get("bytes") == os.path.getsize(out):
            return r
    fc = p.codec
    U, steps, extra = fc.decode_matrix(src); del src
    U = U.astype(np.int16) if np.abs(U).max() < 32768 else U
    M = (m + 7) // 8 * 8
    U2 = np.zeros((M, n), U.dtype); U2[:m] = U
    s2 = np.zeros(M, np.float16); s2[:m] = steps
    blob = fc.encode_matrix(U2, s2, extra); del U2
    U3, s3, _ = fc.decode_matrix(blob)
    ok = bool(np.array_equal(U3[:m], U) and not U3[m:].any() and np.array_equal(s3[:m].view(np.uint16), steps.astype(np.float16).view(np.uint16)) and not s3[m:].any())
    del U3
    if not ok:
        raise RuntimeError("padded unembed does not decode to the original rows")
    tmp = out + ".tmp"; open(tmp, "wb").write(blob); os.replace(tmp, out)
    r = dict(rows=int(m), padded_rows=int(M), bytes=len(blob), source_sha256=src_sha, sha256=hashlib.sha256(blob).hexdigest(), verified=True)
    json.dump(r, open(rep, "w"), indent=1)
    log(f"unembed padded: {m} -> {M} rows (zero rows added), {len(blob)/1e6:.1f} MB, verified")
    return r


def prepare(pkg, cache, threads=0, rebuild=False, log=print):
    t0 = time.time()
    ensure_unembed_pad(pkg, cache, log)
    m = inkn.InkModel(pkg, cache, threads=threads, fastview=False)
    inf = m.info()
    log(f"index: {int(inf['pages'])} pages, {inf['index_bytes']/1e6:.1f} MB ({int(inf['index_built'])} built, {int(inf['index_loaded'])} loaded)")
    fvdir = os.path.join(cache, "fv1"); os.makedirs(fvdir, exist_ok=True)
    rep_path = os.path.join(fvdir, "fv1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    names = [n for n in m.matrix_names() if n != "llm.embed"]       # the embedding is read by rows (decoder index)
    tot_src = tot_fv = 0
    for k, name in enumerate(names):
        i = m.matrix_id(name); path = os.path.join(fvdir, name + ".fv1"); inf_m = m.matrix_info(i)
        r = report.get(name)
        # a file already built (verified or not) is kept; the verification below decides (a failure deletes it)
        if (r and r.get("format") == FORMAT and os.path.exists(path) and os.path.getsize(path) == r["fv_bytes"] and not rebuild):
            tot_src += inf_m["file_size"]; tot_fv += r["fv_bytes"]; continue
        nb = m.fv_build(i, path)
        report[name] = dict(format=FORMAT, src_bytes=inf_m["file_size"], fv_bytes=nb, verified=False)
        tot_src += inf_m["file_size"]; tot_fv += nb
        if (k + 1) % 500 == 0 or k == len(names) - 1:
            json.dump(report, open(rep_path, "w"), indent=1); log(f"  {FORMAT} {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    m.fv_attach(fvdir)
    bad = []
    for k, name in enumerate(names):
        r = report[name]
        if r.get("verified"):
            continue
        nbad = m.fv_verify(m.matrix_id(name))
        r.update(mismatching_rows=int(nbad), verified=(nbad == 0))
        if nbad:
            bad.append(name)
        if (k + 1) % 1000 == 0:
            json.dump(report, open(rep_path, "w"), indent=1); log(f"  verified {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    m.close()
    for name in bad:
        try:
            os.remove(os.path.join(fvdir, name + ".fv1"))
        except OSError:
            pass
    summary = dict(matrices=len(names), verified=sum(1 for n in names if report[n].get("verified")), failures=bad, src_bytes=tot_src,
                   fv_bytes=tot_fv, overhead_pct=100.0 * (tot_fv / max(tot_src, 1) - 1), seconds=round(time.time() - t0, 1),
                   runtime=qn.lib().fm_version().decode())
    report["_summary"] = summary
    json.dump(report, open(rep_path, "w"), indent=1)
    log(f"{FORMAT}: {summary['verified']}/{summary['matrices']} matrices verified identical, {tot_fv/1e9:.3f} GB "
        f"(source {tot_src/1e9:.3f} GB, {summary['overhead_pct']:+.2f} %), failures: {bad or 'none'}")
    return summary


def prepare_fk(pkg, cache, threads=0, rebuild=False, min_cols=256, log=print):
    """FV2-K resume index of every matrix (exact decoder states at K-segment boundaries; FV2 payload unchanged): the GPU then
    splits each row in K segments computed in parallel and reduced in a fixed order (+ the CPU folds them in the same order).
    -> <cache>/fk2/<name>.fk1. Small matrices (few 32-row tiles) get the most segments."""
    from ..prepare import seg_cols_for
    t0 = time.time()
    m = inkn.InkModel(pkg, cache, threads=threads, fastview=True, fk=False)
    fkdir = os.path.join(cache, "fk2"); os.makedirs(fkdir, exist_ok=True)
    rep_path = os.path.join(fkdir, "fk1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    tot = 0; hist = {}
    for name in m.matrix_names():
        if name == "llm.embed":
            continue
        i = m.matrix_id(name); inf = m.matrix_info(i); ex = "experts" in name
        # measured on the RTX 3090: experts 2048 units / 256 columns, other matrices 4096 units / 128 columns (+5 %)
        sc = seg_cols_for(inf["m"], inf["n"], target_units=2048 if ex else 4096, min_cols=min_cols if ex else min_cols // 2)
        if ex and sc < inf["n"] and sc % 64:          # F3 view: segments of whole 64-column pairs, all of the same width
            sc = max(d for d in range(64, inf["n"], 64) if inf["n"] % d == 0 and d <= sc)
        path = os.path.join(fkdir, name + ".fk1"); r = report.get(name)
        if r and r.get("seg_cols") == sc and (sc >= inf["n"] or os.path.exists(path)) and not rebuild:
            tot += r.get("bytes", 0); continue
        if sc >= inf["n"]:
            report[name] = dict(seg_cols=sc, nseg=1, bytes=0); continue
        nseg = m.fk_build(i, sc, path); b = os.path.getsize(path); tot += b
        report[name] = dict(seg_cols=sc, nseg=nseg, bytes=b); hist[nseg] = hist.get(nseg, 0) + 1
    report["_summary"] = dict(index_bytes=tot, min_cols=min_cols, seconds=round(time.time() - t0, 1), nseg_hist=hist)
    json.dump(report, open(rep_path, "w"), indent=1); m.close()
    log(f"FV2-K: resume index {tot/1e6:.1f} MB, segments {hist} ({time.time() - t0:.0f}s)")
    return report["_summary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pkg"); ap.add_argument("cache")
    ap.add_argument("--threads", type=int, default=0); ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    s = prepare(a.pkg, a.cache, a.threads, a.rebuild)
    if not s["failures"] and os.environ.get("FORMIC_NO_FK") != "1":
        prepare_fk(a.pkg, a.cache, a.threads, a.rebuild)
    sys.exit(0 if not s["failures"] else 1)
