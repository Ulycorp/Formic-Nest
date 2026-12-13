"""Automatic adaptation (W6, decision D3 bis): machine detection, measured choice among EXACT options only, machine profile.

    formic tune --model <F1 pkg>            /  python -m formic.ink.cli tune <pkg> <cache> --gpu
    Engine(...).tune()                      -> writes profiles/<model>_<machine>.json and applies it
    Engine(...)                             -> applies the matching profile at load (options["profile"] = "off" to skip)

Search space (criterion AD1 of addendum E): only switches proven bit-identical to the default path -- Inkling: the kernels of
ink_fast.inc (MSG3, MBAR, ROUTE, BARN, PCF, ATTN), grouped experts, parallel branches, the cp.async expert kernel; F1: sessions 7
and 8 (fy, fuse, commit_batch, fw, precapture, commit_async, mtp_graph). Never Tensor Cores, FV2-K, quantised KV or any option
that changes the logits (rule 3 of the mandate). Procedure: baseline, each switch alone, kept if >= 1 % faster (rule of
addendum D), the kept ones combined; then an independent repeat of every measured configuration (the "manual sweep") checks that
the choice is within 3 % of the best one (criterion of W6).

R3 (addendum F of docs/CRITERES_INKLING.md: the method may change, the criterion may not):
  * more rounds by default (5), each run >= min_s seconds of decoding (3 s), order alternated between rounds;
  * outliers dropped (outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] when >= 4 runs), score = median, 90 % confidence interval by
    bootstrap (fixed seed);
  * a switch is kept only if its median is >= 1 % above the baseline AND its interval lies above the baseline's median;
  * verdict: "réussi" (choice within 3 % of the best of the independent sweep), "dans le bruit" (not within 3 % but the two
    intervals overlap: reported as such, NOT counted as a success), "échec" otherwise;
  * safety: refuses to start (EngineError) below FORMIC_TUNE_MIN_RAM_GB of available memory (default 2) or when another process
    keeps the GPU busy (> FORMIC_TUNE_MAX_GPU_UTIL %, default 15, measured before loading work), and stops cleanly if the
    available memory falls below the floor during the run -- the operator closes other applications (games included) first."""
import hashlib, json, os, platform, random, statistics, subprocess, shutil, sys, time
from .types import EngineError, Request, Sampling

PROMPT = "Write a short paragraph about the history of public libraries."
INK_BITS = [("msg3", 1), ("mbar", 2), ("route", 4), ("barn", 8), ("pcf", 16), ("attn", 32), ("group", 64), ("par", 128)]
F1_S7 = ["fy", "fuse", "commit_batch"]
F1_S8 = ["fw", "precapture", "commit_async"]


def fingerprint():
    from .. import planner
    c = planner.cpu_info(); tot, _ = planner.memory(); g = planner.gpu_info()
    return dict(os=platform.system(), cpu=c.get("name"), logical=c.get("logical"), ram_gb=round(tot / 1e9),
                gpus=[dict(name=x.get("name"), vram_mib=x.get("vram_total_mib"), cc=x.get("compute_cap")) for x in g])


def _fp_id(fp):
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:12]


def profile_dir():
    from .. import native
    env = os.environ.get("FORMIC_PROFILES")
    if env: return env
    dev = os.path.join(native.ROOT, "profiles")               # a source tree (development, pods)
    if os.path.isdir(dev) and os.path.isdir(os.path.join(native.ROOT, "native")) and os.access(dev, os.W_OK): return dev
    from .. import store                                       # an installed engine: the Formic home of the user
    return store.profiles_dir()


def profile_path(model, fp=None):
    fp = fp or fingerprint()
    return os.path.join(profile_dir(), f"{model}_{_fp_id(fp)}.json")


def load_profile(model):
    p = profile_path(model)
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except ValueError:
            return None
    return None


def apply_profile(engine, prof):
    """runtime switches of a profile (all exact); load-time options are read by the caller before the backend is built"""
    sw = (prof or {}).get("switches") or {}
    be = engine.be
    if engine.model == "inkling":
        if be.placement is not None and "ink_fast_bits" in sw:
            be.m.set_fast(int(sw["ink_fast_bits"]), int(sw.get("ink_attn_split", 0)))
        if be.placement is not None and sw.get("ink_fwp"):
            be.m.set_fwp(int(sw["ink_fwp"]))
    else:
        m = be.eng.model
        if be.eng.plan.get("mode_active") in ("gpu", "stream"):
            if any(k in sw for k in F1_S7):
                m.gpu_set_s7(**{k: bool(sw.get(k, False)) for k in F1_S7})
            if any(k in sw for k in F1_S8):
                m.gpu_set_s8(**{k: bool(sw.get(k, False)) for k in F1_S8})
    engine.profile = prof


def _robust(runs, seed=1234):
    """-> (median, (ci_lo, ci_hi), kept runs): IQR outlier rejection (>= 4 runs), bootstrap 90 % interval of the median"""
    xs = sorted(runs)
    if len(xs) >= 4:
        q1, q3 = xs[len(xs) // 4], xs[(3 * len(xs)) // 4]
        iqr = q3 - q1
        xs = [x for x in xs if q1 - 1.5 * iqr <= x <= q3 + 1.5 * iqr] or xs
    med = statistics.median(xs)
    if len(xs) < 2:
        return med, (med, med), xs
    rng = random.Random(seed); bs = sorted(statistics.median([rng.choice(xs) for _ in xs]) for _ in range(2000))
    return med, (bs[int(0.05 * len(bs))], bs[int(0.95 * len(bs)) - 1]), xs


def _avail_gb():
    from .. import planner
    try:
        return planner.memory()[1] / 1e9
    except Exception:
        return None


def _gpu_util():
    if sys.platform == "darwin":                  # phase B: the AGX accelerator's own statistic (IOKit registry, no sudo)
        try:
            out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"], capture_output=True, text=True, timeout=10).stdout
            import re
            v = [int(x) for x in re.findall(r'"Device Utilization %"=(\d+)', out)]
            return max(v) if v else None
        except Exception:
            return None
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10).stdout.split()
        return max(int(x) for x in out) if out else None
    except Exception:
        return None


def preflight(engine, log=print):
    """memory and GPU checks before a tuning run (R3): refuses rather than saturating the machine or measuring noise"""
    floor = float(os.environ.get("FORMIC_TUNE_MIN_RAM_GB", "2"))
    av = _avail_gb()
    if av is not None and av < floor:
        raise EngineError(f"tune: {av:.1f} GB of memory available < {floor:g} GB: close other applications first "
                          "(FORMIC_TUNE_MIN_RAM_GB to change the floor)")
    lim = float(os.environ.get("FORMIC_TUNE_MAX_GPU_UTIL", "15"))
    u = [x for x in (_gpu_util() for _ in range(3)) if x is not None]
    if u and min(u) > lim:
        raise EngineError(f"tune: the GPU is busy ({min(u)} % used by other work) > {lim:g} %: a measurement now would be noise "
                          "(close games / other GPU programs; FORMIC_TUNE_MAX_GPU_UTIL to change)")
    log(f"  check: memory available {av if av is None else round(av, 1)} GB, GPU busy {u or 'n/a'} %")
    return dict(avail_gb=av, gpu_util=u)


def _measure(engine, n_tokens, min_s):
    """decode speed (tokens / decode seconds) over generations of n_tokens, repeated until min_s seconds of decoding"""
    tk = dict(reasoning_effort="none") if engine.model == "inkling" else dict(enable_thinking=False)
    toks = 0; secs = 0.0
    while secs < min_s or toks == 0:
        engine.reset()
        if engine.model == "inkling" and engine.be.chat is None:      # synthetic package without tokenizer
            req = Request(prompt_ids=list(range(5, 45)), sampling=Sampling(greedy=True), max_tokens=n_tokens, speculation="off")
        else:
            req = Request(messages=[{"role": "user", "content": PROMPT}], sampling=Sampling(greedy=True),
                          max_tokens=n_tokens, template_kwargs=tk, speculation="off")
        st = engine.generate(req).data["stats"]
        toks += max(0, (st.get("generated") or 0) - 1); secs += st.get("gen_s") or 0.0
    return toks / secs if secs > 0 else 0.0


def tune(engine, n_tokens=24, repeats=5, verify=True, min_s=3.0, log=print):
    """repeats = interleaved rounds (every configuration measured once per round, in turn); score = robust median over the rounds
    (outliers dropped) with a bootstrap 90 % interval (R3)"""
    be = engine.be
    pre = preflight(engine, log)
    floor = float(os.environ.get("FORMIC_TUNE_MIN_RAM_GB", "2"))
    gpu = (be.placement is not None) if engine.model == "inkling" else be.eng.plan.get("mode_active") in ("gpu", "stream")
    t0 = time.time()

    def setcfg(cfg):
        def f():
            if engine.model == "inkling":
                be.m.set_fast(cfg.get("ink_fast_bits", 0), 0); be.m.set_fwp(cfg.get("ink_fwp", 0))
            else:
                m = be.eng.model
                m.gpu_set_s7(**{k: bool(cfg.get(k, False)) for k in F1_S7}); m.gpu_set_s8(**{k: bool(cfg.get(k, False)) for k in F1_S8})
        engine._call(f)

    def rounds(cfgs, label):
        res = {n: [] for n, _ in cfgs}
        setcfg(cfgs[0][1]); _measure(engine, n_tokens, 0.0)          # warm-up (graphs captured)
        for r in range(repeats):
            av = _avail_gb()
            if av is not None and av < floor:
                raise EngineError(f"tune stopped: available memory fell to {av:.1f} GB (< {floor:g} GB); nothing written")
            for n, c in (cfgs if r % 2 == 0 else cfgs[::-1]):       # alternate the order: drift cancels
                setcfg(c); res[n].append(_measure(engine, n_tokens, min_s))
        out = []
        for n, c in cfgs:
            med, ci, kept_runs = _robust(res[n])
            out.append(dict(name=n, cfg=dict(c), tok_s=round(med, 3), ci90=[round(ci[0], 3), round(ci[1], 3)],
                            runs=[round(x, 3) for x in res[n]], outliers=len(res[n]) - len(kept_runs)))
        for o in out:
            log(f"  [{label}] {o['name']:<26} {o['tok_s']:8.3f} tok/s  CI90 {o['ci90']}  {o['runs']}")
        return out

    if not gpu:
        prof = dict(model=engine.model, fingerprint=fingerprint(), date=time.strftime("%Y-%m-%d %H:%M"), switches={},
                    note="CPU only: no exact GPU switch to choose; threads = usable CPUs (default)", measured=[], verdict="n/a")
        return _write(engine, prof)
    if engine.model == "inkling":
        singles = [("baseline", dict(ink_fast_bits=0))] + [(n, dict(ink_fast_bits=b)) for n, b in INK_BITS]
    else:
        singles = [("baseline", {})] + [(k, {k: True}) for k in F1_S7 + F1_S8 if not (k == "precapture" and be.eng.speculate != "mtp")]
    t1 = rounds(singles, "single")
    b0 = t1[0]["tok_s"]
    kept = [r for r in t1[1:] if r["tok_s"] >= 1.01 * b0 and r["ci90"][0] > b0]       # R3: gain above the noise only
    if engine.model == "inkling":
        bits = 0
        for r in kept:
            bits |= r["cfg"]["ink_fast_bits"]
        combo = [("baseline", dict(ink_fast_bits=0))]
        if kept:
            best1 = max(kept, key=lambda r: r["tok_s"])
            combo.append((best1["name"], best1["cfg"]))
            if len(kept) > 1:
                combo.append((f"bits {bits}", dict(ink_fast_bits=bits)))
        if sys.platform != "darwin":                    # cp.async expert kernels: CUDA only (not ported to Metal)
            for st_ in (2, 3, 4):
                combo.append((f"fwp {st_} + bits {bits}", dict(ink_fast_bits=bits, ink_fwp=st_)))
    else:
        cfg = {r["name"]: True for r in kept}
        combo = [("baseline", {})] + ([(max(kept, key=lambda r: r["tok_s"])["name"], max(kept, key=lambda r: r["tok_s"])["cfg"])] if kept else [])
        if len(kept) > 1:
            combo.append(("combined " + "+".join(cfg), cfg))
    t2 = rounds(combo, "combined")
    best = max(t2, key=lambda r: r["tok_s"])
    verdict = None; rep = []
    if verify:                                           # independent repeat of every configuration ("manual sweep")
        seen = {}
        for r in t1 + t2:
            seen.setdefault(r["name"], r["cfg"])
        rep = rounds(list(seen.items()), "repeat")
        rb = max(r["tok_s"] for r in rep); rc = next(r["tok_s"] for r in rep if r["name"] == best["name"])
        bst = max(rep, key=lambda r: r["tok_s"]); ch = next(r for r in rep if r["name"] == best["name"])
        overlap = ch["ci90"][1] >= bst["ci90"][0]
        within = bool(rb and rc >= 0.97 * rb)
        verdict = dict(chosen=best["name"], chosen_repeat_tok_s=rc, best_repeat_tok_s=rb, best_repeat=bst["name"],
                       chosen_ci90=ch["ci90"], best_ci90=bst["ci90"], ci_overlap=overlap,
                       ratio=round(rc / rb, 4) if rb else None, within_3pct=within,
                       status="passed" if within else ("within the noise" if overlap else "failed"))
    setcfg(best["cfg"])
    prof = dict(model=engine.model, fingerprint=fingerprint(), date=time.strftime("%Y-%m-%d %H:%M"), switches=best["cfg"],
                placement=getattr(be, "placement", None) if engine.model == "inkling" else be.eng.plan.get("mode_active"),
                singles=t1, combined=t2, repeat=rep, verdict=verdict, tokens=n_tokens, rounds=repeats, min_s=min_s, preflight=pre,
                seconds=round(time.time() - t0, 1), note="measured on this machine; exact options only (AD1)")
    return _write(engine, prof)


def _write(engine, prof):
    os.makedirs(profile_dir(), exist_ok=True)
    p = profile_path(engine.model, prof["fingerprint"])
    json.dump(prof, open(p, "w", encoding="utf-8"), indent=1, default=str)
    engine.profile = prof; prof["path"] = p
    return prof
