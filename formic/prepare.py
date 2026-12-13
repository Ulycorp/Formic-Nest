"""formic prepare: one-time preparation of the execution cache (separate from the canonical package, deletable).

1. page index of the canonical FE8 streams (compatibility view)            -> <cache>/fe8_index_v1.bin
2. lossless fast view FV2 of every text matrix except embed_tokens          -> <cache>/fv1/<name>.fv1
3. exhaustive verification of each FV2 file against the canonical decoder (every row: codes, and BF16 weights of the
   AVX2 path); a matrix that fails is deleted and left on the canonical path. Report -> <cache>/fv1/fv1_report.json
"""
import json, os, sys, time
from . import native

FORMAT = "FV2"          # group-interleaved word streams (8 rows per AVX2 group); FV1 files are rebuilt

# FV2-K segmentation rule (R0 v3): enough independent GPU work units (tile of 32 rows x K segment) per matrix to fill a
# large GPU, segments of at least MIN_COLS columns, nothing below the threshold. Tunable from measurements
# (tools/bench_gpu_kernels.py --seg ...); the index costs 36 bytes (no escapes) per 8 rows per extra segment.
SEG_TARGET_UNITS = int(os.environ.get("FORMIC_SEG_TARGET_UNITS", "2048"))
SEG_MIN_COLS = int(os.environ.get("FORMIC_SEG_MIN_COLS", "512"))


def seg_cols_for(m, n, target_units=None, min_cols=None):
    """Segment width (columns) for an m x n matrix; >= n means no segmentation."""
    target_units = target_units or SEG_TARGET_UNITS; min_cols = min_cols or SEG_MIN_COLS
    tiles = (m + 31) // 32
    nseg = max(1, min(-(-target_units // tiles), n // min_cols))
    if nseg <= 1:
        return n
    return ((-(-n // nseg)) + 7) // 8 * 8


def prepare(pkg, cache, threads=0, rebuild=False, log=print):
    t0 = time.time()
    m = native.Model(pkg, cache, threads=threads)
    inf = m.info()
    log(f"index: {int(inf['pages'])} pages, {inf['index_bytes']/1e6:.1f} MB ({int(inf['index_built'])} built, {int(inf['index_loaded'])} loaded)")
    fvdir = os.path.join(cache, "fv1"); os.makedirs(fvdir, exist_ok=True)
    rep_path = os.path.join(fvdir, "fv1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    names = [n for n in m.matrix_names() if n != "embed_tokens"]
    tot_src = tot_fv = 0
    for k, name in enumerate(names):
        i = m.matrix_id(name); path = os.path.join(fvdir, name + ".fv1"); inf_m = m.matrix_info(i)
        r = report.get(name)
        if (r and r.get("verified") and r.get("format") == FORMAT and os.path.exists(path)
                and os.path.getsize(path) == r["fv_bytes"] and not rebuild):
            tot_src += inf_m["file_size"]; tot_fv += r["fv_bytes"]; continue
        t = time.time(); nb = m.fv_build(i, path); tb = time.time() - t
        report[name] = dict(format=FORMAT, src_bytes=inf_m["file_size"], fv_bytes=nb, build_s=round(tb, 2), verified=False)
        json.dump(report, open(rep_path, "w"), indent=1)
        tot_src += inf_m["file_size"]; tot_fv += nb
        if (k + 1) % 25 == 0 or k == len(names) - 1:
            log(f"  {FORMAT} {k + 1}/{len(names)} {name} ({time.time() - t0:.0f}s)")
    # verify everything that is not yet verified
    m.fv_attach(fvdir)
    bad = []
    for k, name in enumerate(names):
        r = report[name]
        if r.get("verified"):
            continue
        t = time.time(); nbad = m.fv_verify(m.matrix_id(name))
        r.update(mismatching_rows=int(nbad), verify_s=round(time.time() - t, 2), verified=(nbad == 0))
        if nbad:
            bad.append(name)
        if (k + 1) % 50 == 0:
            json.dump(report, open(rep_path, "w"), indent=1); log(f"  verified {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    m.close()
    for name in bad:
        try:
            os.remove(os.path.join(fvdir, name + ".fv1"))
        except OSError:
            pass
        report[name]["deleted_after_failure"] = True
    summary = dict(matrices=len(names), verified=sum(1 for n in names if report[n].get("verified")), failures=bad,
                   src_bytes=tot_src, fv_bytes=tot_fv, overhead_pct=100.0 * (tot_fv / max(tot_src, 1) - 1), seconds=round(time.time() - t0, 1),
                   runtime=native.lib().fm_version().decode())
    report["_summary"] = summary
    json.dump(report, open(rep_path, "w"), indent=1)
    log(f"{FORMAT}: {summary['verified']}/{summary['matrices']} matrices verified identical, {tot_fv/1e9:.3f} GB "
        f"(canonical source {tot_src/1e9:.3f} GB, {summary['overhead_pct']:+.2f} %), failures: {bad or 'none'}")
    if not bad and os.environ.get("FORMIC_NO_FK") != "1":
        summary["fk"] = prepare_fk(pkg, cache, threads=threads, rebuild=rebuild, log=log)
    return summary


def prepare_fv3(pkg, cache, threads=0, rebuild=False, log=print):
    """FV3 view (EXPERIMENTAL, opt-in FORMIC_FV3=1): the FV2 symbols re-encoded as private tANS streams per row; every
    row verified against the FV2 view (itself verified against the canonical decoder). -> <cache>/fv3/, fv3_report.json"""
    t0 = time.time()
    m = native.Model(pkg, cache, threads=threads, fastview=True)
    d3 = os.path.join(cache, "fv3"); os.makedirs(d3, exist_ok=True)
    rep_path = os.path.join(d3, "fv3_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    names = [n for n in m.matrix_names() if n != "embed_tokens" and not n.startswith("visual.")]
    for k, name in enumerate(names):
        p = os.path.join(d3, name + ".fv3"); r = report.get(name)
        if r and r.get("verified") and os.path.exists(p) and os.path.getsize(p) == r["bytes"] and not rebuild:
            continue
        nb = m.fv3_build(m.matrix_id(name), p); report[name] = dict(bytes=nb, verified=False)
        if (k + 1) % 50 == 0:
            log(f"  FV3 {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    json.dump(report, open(rep_path, "w"), indent=1)
    m.fv3_attach(d3); bad = []
    for name in names:
        if report[name].get("verified"):
            continue
        nbad = m.fv3_verify(m.matrix_id(name)); report[name].update(mismatching_rows=int(nbad), verified=nbad == 0)
        if nbad:
            bad.append(name)
    m.close()
    for name in bad:
        try:
            os.remove(os.path.join(d3, name + ".fv3"))
        except OSError:
            pass
    tot = sum(v["bytes"] for k, v in report.items() if not k.startswith("_") and v.get("verified"))
    report["_summary"] = dict(matrices=len(names), verified=sum(1 for n in names if report[n].get("verified")), failures=bad, bytes=tot,
                              seconds=round(time.time() - t0, 1))
    json.dump(report, open(rep_path, "w"), indent=1)
    log(f"FV3: {report['_summary']['verified']}/{len(names)} matrices verified identical, {tot/1e9:.3f} GB, failures: {bad or 'none'}")
    return report["_summary"]


def prepare_fk(pkg, cache, threads=0, rebuild=False, log=print):
    """FV2-K resume index (R0 v3): exact decoder states at K-segment boundaries, snapshotted from the verified sequential
    decode (the FV2 payload is unchanged). -> <cache>/fk1/<name>.fk1, report fk1_report.json."""
    t0 = time.time()
    m = native.Model(pkg, cache, threads=threads, fastview=True)
    fkdir = os.path.join(cache, "fk1"); os.makedirs(fkdir, exist_ok=True)
    rep_path = os.path.join(fkdir, "fk1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    names = [n for n in m.matrix_names() if n != "embed_tokens" and not n.startswith("visual.")]
    tot = 0; nseg_hist = {}
    for name in names:
        i = m.matrix_id(name); inf = m.matrix_info(i); sc = seg_cols_for(inf["m"], inf["n"])
        path = os.path.join(fkdir, name + ".fk1"); r = report.get(name)
        if r and r.get("seg_cols") == sc and (sc >= inf["n"] or os.path.exists(path)) and not rebuild:
            tot += r.get("bytes", 0); continue
        if sc >= inf["n"]:
            if os.path.exists(path):
                os.remove(path)
            report[name] = dict(seg_cols=sc, nseg=1, bytes=0); continue
        nseg = m.fk_build(i, sc, path)
        b = os.path.getsize(path); tot += b
        report[name] = dict(seg_cols=sc, nseg=nseg, bytes=b)
        nseg_hist[nseg] = nseg_hist.get(nseg, 0) + 1
    report["_summary"] = dict(matrices=len(names), index_bytes=tot, rule=dict(target_units=SEG_TARGET_UNITS, min_cols=SEG_MIN_COLS),
                              seconds=round(time.time() - t0, 1))
    json.dump(report, open(rep_path, "w"), indent=1)
    m.close()
    log(f"FV2-K: resume index {tot/1e6:.1f} MB for {len(names)} matrices ({time.time() - t0:.0f}s)")
    return report["_summary"]


if __name__ == "__main__":
    from . import DEFAULT_PKG
    from .engine import default_cache_dir
    args = sys.argv[1:]
    if args and args[0] == "fv3":            # python -m formic.prepare fv3 [PKG]   (experimental FV3 view)
        pkg = args[1] if len(args) > 1 else DEFAULT_PKG
        prepare_fv3(pkg, default_cache_dir(pkg))
    else:
        pkg = args[0] if args else DEFAULT_PKG
        prepare(pkg, default_cache_dir(pkg))
