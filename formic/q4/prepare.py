"""Cache of a Formic V2 (Qwen4) package: decoder-state index + FV2 fast views, every row verified bit for bit against the
canonical decoder (same files and report format as formic/prepare.py and formic/ink/prepare.py, so the generic GPU placement
reads them unchanged). The PLE table has its own fixed-width cache (formic/q4/ple_table.py).

  python -m formic.q4.prepare <coeur dir> <cache> --config <config.json> [--threads N] [--rebuild] [--ple <table_ple_4bits dir>]

lm_head has 248 320 rows (a multiple of 8): no padded copy is needed, unlike Inkling's unembed.
"""
import argparse, json, os, sys, time
from . import native as q4n
from .. import native as qn

FORMAT = "FV2"
MTP_STAMP = "mtp_id.json"


def mtp_identity(mtp_dir):
    """What identifies an MTP block: the hash of its manifest (sha256 of every file)."""
    import hashlib
    try: return hashlib.sha256(open(os.path.join(mtp_dir, "manifest.json"), "rb").read()).hexdigest()[:24]
    except OSError: return None


def mtp_stamp(cache):
    try: return json.load(open(os.path.join(cache, MTP_STAMP))).get("id")
    except (OSError, ValueError): return None


def mtp_purge(cache, log=print):
    """Remove from the cache everything derived from the MTP block (FV2 views, fixed-width views, resume index): the block of
    the package is another one (Qwen published new MTP weights on 2026-12-07; the rest of the model did not change)."""
    n = 0
    for sub in ("fv1", "fx1", "fk1"):
        d = os.path.join(cache, sub)
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.startswith("mtp."):
                try: os.remove(os.path.join(d, f)); n += 1
                except OSError: pass
        for rep in ("fv1_report.json", "fk1_report.json"):
            p = os.path.join(d, rep)
            if os.path.exists(p):
                try:
                    r = json.load(open(p)); r2 = {k: v for k, v in r.items() if not k.startswith("mtp.")}
                    if len(r2) != len(r): json.dump(r2, open(p, "w"), indent=0)
                except ValueError: pass
    try: os.remove(os.path.join(cache, MTP_STAMP))
    except OSError: pass
    log(f"MTP block changed: {n} files of the cache removed, they are rebuilt")
    return n


def prepare(pkg, cache, config, threads=0, rebuild=False, log=print, limit=None, mtp_dir=None, layers=None):
    t0 = time.time()
    mid = mtp_identity(mtp_dir) if mtp_dir else None
    if mid and mtp_stamp(cache) != mid and os.path.isdir(os.path.join(cache, "fv1")) and any(f.startswith("mtp.") for f in os.listdir(os.path.join(cache, "fv1"))):
        mtp_purge(cache, log)                                     # another block, or a cache older than the stamp: its MTP views are rebuilt (about a minute)
    m = q4n.Q4Model(pkg, cache, config, threads=threads, mtp_dir=mtp_dir, layers=layers)
    inf = m.q4_info()
    log(f"index: {int(inf['matrices'])} matrices, {inf['index_bytes'] / 1e6:.1f} MB ({int(inf['index_built'])} built, {int(inf['index_loaded'])} loaded)")
    fvdir = os.path.join(cache, "fv1"); os.makedirs(fvdir, exist_ok=True)
    rep_path = os.path.join(fvdir, "fv1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    report.pop("_summary", None)
    names = [n for n in m.matrix_names() if n != "embed_tokens"]       # the embedding is read by rows (decoder index)
    if limit: names = names[:limit]
    tot_src = tot_fv = 0
    for k, name in enumerate(names):
        i = m.matrix_id(name); path = os.path.join(fvdir, name + ".fv1"); inf_m = m.matrix_info(i)
        r = report.get(name)
        if (r and r.get("format") == FORMAT and os.path.exists(path) and os.path.getsize(path) == r["fv_bytes"] and not rebuild):
            tot_src += inf_m["file_size"]; tot_fv += r["fv_bytes"]; continue
        nb = m.fv_build(i, path)
        report[name] = dict(format=FORMAT, src_bytes=inf_m["file_size"], fv_bytes=nb, verified=False)
        tot_src += inf_m["file_size"]; tot_fv += nb
        if (k + 1) % 1000 == 0 or k == len(names) - 1:
            json.dump(report, open(rep_path, "w"), indent=0); log(f"  {FORMAT} {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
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
        if (k + 1) % 2000 == 0:
            json.dump(report, open(rep_path, "w"), indent=0); log(f"  verified {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    m.close()
    for name in bad:
        try:
            os.remove(os.path.join(fvdir, name + ".fv1"))
        except OSError:
            pass
    fam = {}
    for n in names:
        f = ("mtp" if n.startswith("mtp.") else "experts" if ".mlp.experts." in n else "partage" if "shared_expert" in n else "deltanet" if "linear_attn" in n
             else "qsa" if "self_attn" in n else "connexions_hyper" if "hyper_connection" in n else n)
        d = fam.setdefault(f, [0, 0, 0]); d[0] += 1; d[1] += report[n]["src_bytes"]; d[2] += report[n]["fv_bytes"]
    summary = dict(matrices=len(names), verified=sum(1 for n in names if report[n].get("verified")), failures=bad, src_bytes=tot_src,
                   fv_bytes=tot_fv, overhead_pct=100.0 * (tot_fv / max(tot_src, 1) - 1), seconds=round(time.time() - t0, 1),
                   par_famille={k: dict(matrices=v[0], src_bytes=v[1], fv_bytes=v[2]) for k, v in fam.items()}, runtime=qn.lib().fm_version().decode())
    report["_summary"] = summary
    json.dump(report, open(rep_path, "w"), indent=0)
    if mid and not bad and not limit: json.dump(dict(id=mid, mtp_dir=os.path.abspath(mtp_dir)), open(os.path.join(cache, MTP_STAMP), "w"))
    log(f"{FORMAT}: {summary['verified']}/{summary['matrices']} matrices verified identical, {tot_fv / 1e9:.3f} GB "
        f"(source {tot_src / 1e9:.3f} GB, {summary['overhead_pct']:+.2f} %), failures: {bad or 'none'}")
    return summary


def prepare_fk(pkg, cache, config, threads=0, rebuild=False, min_cols=256, log=print, dense_only=False):
    """FV2-K resume index (exact decoder states at K-segment boundaries; FV2 payload unchanged): the GPU then splits each row in
    K segments computed in parallel and reduced in a fixed order. -> <cache>/fk1/<name>.fk1. Same policy as formic/ink/prepare.py.
    dense_only: skip the routed experts (20 480 small matrices, meant for F1X4 in VRAM)."""
    from ..prepare import seg_cols_for
    t0 = time.time(); m = q4n.Q4Model(pkg, cache, config, threads=threads); m.fv_attach(os.path.join(cache, "fv1"))
    fkdir = os.path.join(cache, "fk1"); os.makedirs(fkdir, exist_ok=True); rep_path = os.path.join(fkdir, "fk1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    report.pop("_summary", None); tot = 0; hist = {}
    for name in m.matrix_names():
        ex = ".mlp.experts." in name
        if name == "embed_tokens" or (dense_only and ex): continue
        i = m.matrix_id(name); inf = m.matrix_info(i)
        sc = seg_cols_for(inf["m"], inf["n"], target_units=2048 if ex else 4096, min_cols=min_cols if ex else min_cols // 2)
        path = os.path.join(fkdir, name + ".fk1"); r = report.get(name)
        if r and r.get("seg_cols") == sc and (sc >= inf["n"] or os.path.exists(path)) and not rebuild:
            tot += r.get("bytes", 0); continue
        if sc >= inf["n"]:
            report[name] = dict(seg_cols=sc, nseg=1, bytes=0); continue
        nseg = m.fk_build(i, sc, path); b = os.path.getsize(path); tot += b
        report[name] = dict(seg_cols=sc, nseg=nseg, bytes=b); hist[nseg] = hist.get(nseg, 0) + 1
    report["_summary"] = dict(index_bytes=tot, min_cols=min_cols, seconds=round(time.time() - t0, 1), nseg_hist=hist, dense_only=dense_only)
    json.dump(report, open(rep_path, "w"), indent=0); m.close()
    log(f"FV2-K: resume index {tot / 1e6:.1f} MB, segments {hist} ({time.time() - t0:.0f}s)")
    return report["_summary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pkg"); ap.add_argument("cache"); ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, default=0); ap.add_argument("--rebuild", action="store_true"); ap.add_argument("--ple", default=None)
    ap.add_argument("--summary", default=None); ap.add_argument("--mtp", default=None, help="directory of the MTP block (annexes/mtp)")
    ap.add_argument("--layers", type=int, default=None, help="TEST ONLY: first N decoder layers")
    ap.add_argument("--ple-threads", type=int, default=4, help="shards of the PLE table decoded at once (each needs ~0.7 GB of RAM)")
    a = ap.parse_args()
    s = prepare(a.pkg, a.cache, a.config, a.threads, a.rebuild, mtp_dir=a.mtp, layers=a.layers)
    if a.ple:
        from .ple_table import PleTable
        t = PleTable(a.ple, cache_path=os.path.join(a.cache, "ple_codes_i8.bin"))
        if not os.path.exists(t.cache_path + ".json"): s["ple"] = t.build_cache(threads=a.ple_threads)
    if a.summary: json.dump(s, open(a.summary, "w"), indent=1)
    sys.exit(0 if not s["failures"] else 1)
