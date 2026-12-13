"""formic — command line of Formic Nest (formerly Formic Runtime R0 v2).

  formic doctor                      hardware / toolchain / dependencies diagnosis
  formic verify  --model PKG         manifest, SHA-256 of every file, FE8 headers + CRC32, page index  [--full: decode vs V7 oracle]
  formic generate --model PKG --prompt "..." [--max-new-tokens N]
  formic chat    --model PKG [--mode auto] [--ctx-size 4096]
  formic bench   --model PKG          prefill / TTFT / decode / peak memory on several text types -> JSON
  formic serve   --model PKG [--port 8080]   local HTTP server (OpenAI-style /v1/chat/completions, SSE streaming)
"""
import argparse, hashlib, json, os, sys, threading, time
from . import DEFAULT_PKG, __version__


def _add_common(p, gen=True):
    p.add_argument("--model", default=os.environ.get("FORMIC_MODEL", DEFAULT_PKG), help="F1 package directory")
    p.add_argument("--mode", default="auto", choices=["auto", "cpu", "gpu", "hybrid", "stream"])
    p.add_argument("--ctx-size", type=int, default=4096, help="total context (prompt + output), never truncated silently")
    p.add_argument("--threads", type=int, default=0, help="CPU worker threads (0 = all logical cores)")
    p.add_argument("--cache-dir", default=None, help="execution cache (page index); default <runtime>/cache or $FORMIC_CACHE")
    p.add_argument("--page-kib", type=int, default=64, help="index page size (KiB of compressed payload)")
    p.add_argument("--no-fastview", action="store_true", help="decode the canonical FE8 streams only (slower; no fast-view cache)")
    p.add_argument("--vram-budget-gb", type=float, default=None, help="VRAM allowed for weights + buffers (default: free VRAM - 0.5 GiB)")
    p.add_argument("--gpu-fraction", type=float, default=None, help="hybrid: share of each matrix's rows resident on the GPU (default 0.5, capped by the budget)")
    p.add_argument("--gpu-device", type=int, default=0)
    p.add_argument("--test-layers", type=int, default=None, help=argparse.SUPPRESS)   # TESTS ONLY: truncated graph (own --cache-dir)
    p.add_argument("--fk", action="store_true", help="EXPERIMENTAL: FV2-K resume index (K-segmented projections, faster on large GPUs; "
                   "segmented accumulation order, see docs/CRITERES_NUMERIQUES_R0V3.md addendum A)")
    p.add_argument("--no-gpu-graph", action="store_true", help="keep the R0 v2 CPU graph in modes gpu/stream (projections only on the GPU)")
    p.add_argument("--f1x4", default=None, help="F1X4: the same F1 codes at fixed width (~4.5 bits/weight) in VRAM, much faster decoding, "
                   "bit-identical results; auto = convert what fits in the spare VRAM (mode gpu), all, or only:<sub1>,<sub2>")
    p.add_argument("--tc", action="store_true", help="Tensor-Core products for the text projections except lm_head / MTP (sm_80+; "
                   "qualified against FP64, addendum B; GPU no longer bit-identical to CPU; useful with --speculate mtp only)")
    p.add_argument("--fv3", action="store_true", help="EXPERIMENTAL: FV3 view (private tANS streams per row, kernel f3; same weights and order, "
                   "build the cache first: python -m formic.prepare fv3 PKG)")
    if gen:
        p.add_argument("--max-new-tokens", type=int, default=512)
        p.add_argument("--temperature", type=float, default=None, help="default: aux.generation_config.json (1.0)")
        p.add_argument("--top-k", type=int, default=None)
        p.add_argument("--top-p", type=float, default=None)
        p.add_argument("--greedy", action="store_true", help="argmax decoding (deterministic)")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--reasoning", choices=["off", "low", "medium", "xhigh"], default=None,
                       help="reasoning mode: off (no <think> phase) or the template's effort low / medium / xhigh (template default: xhigh)")
        p.add_argument("--think", choices=["default", "on", "off"], default="default", help=argparse.SUPPRESS)        # legacy alias
        p.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"], default=None, help=argparse.SUPPRESS)  # legacy alias
        p.add_argument("--system", default=None, help="system message")
        p.add_argument("--stats", action="store_true", help="print timing / memory after each answer")
        p.add_argument("--speculate", choices=["off", "lookup", "mtp"], default="off",
                       help="exact speculative decoding: lookup (prompt n-gram drafts, no extra weights) or mtp (F1's MTP block)")
        p.add_argument("--draft-k", type=int, default=4, help="max draft tokens per verification pass (1..7)")
        p.add_argument("--mtp-depth", type=int, default=None, help="--speculate mtp: chained MTP drafts per pass (1..15, at most "
                       "--mtp-max-nodes - 1; exact verification; default 1, 7 with --rapide)")
        p.add_argument("--mtp-max-nodes", type=int, default=8, help="--speculate mtp: tokens verified per pass, 2..16 (beyond 8 the "
                       "projections run as two launches; drafts beyond the 7th only while the chain stays confident)")
        p.add_argument("--mtp-ext-min-prob", type=float, default=0.8, help="minimum estimated acceptance of the whole chain to draft "
                       "beyond the 7th token (with --mtp-max-nodes > 8)")
        p.add_argument("--mtp-min-prob", type=float, default=None, help="--speculate mtp: adaptive depth, stop drafting when the estimated "
                       "probability that all drafts are accepted falls below this value (0 = fixed depth; default 0, 0.5 with --rapide)")
        p.add_argument("--mtp-tree", type=int, default=None, help="--speculate mtp: up to N alternative draft tokens verified in the same pass "
                       "(draft tree, GPU graph; exact; default 0, 3 with --rapide)")
        p.add_argument("--mtp-tree-min", type=float, default=0.1, help="minimum estimated value of a tree alternative")
        p.add_argument("--mtp-sample-drafts", action="store_true", help="sampling mode: draw the MTP drafts from their distribution "
                       "(acceptance min(1, p/q), exact output law)")
        p.add_argument("--mtp-ngram", action="store_true", help="--speculate mtp: add context n-gram continuations (prompt lookup) "
                       "to the draft tree next to the MTP drafts (exact verification; helps on code and repetitive text)")
        p.add_argument("--draft-head", default=None, help="draft lm_head for MTP drafts only: q4 (int4 copy of the full vocabulary, "
                       "~0.68 GB VRAM) or top:N (N most frequent ids); the verification always uses the exact lm_head")
        p.add_argument("--rapide", action="store_true", help="preset (FV2-K and F1X4 accepted): --fk --tc --f1x4 auto --speculate mtp "
                       "--mtp-depth 7 --mtp-min-prob 0.5 --mtp-tree 3 --mtp-sample-drafts")
        p.add_argument("--image", action="append", default=[], help="image file to attach to the prompt (repeatable)")
        p.add_argument("--image-max-pixels", type=int, default=None, help="explicit cap on image pixels (default: the package processor's limits)")


def _engine(a, snapshot=True):
    from .engine import Engine
    from . import planner
    rapide = getattr(a, "rapide", False)
    if rapide:                             # preset: FV2-K order accepted by the user (addendum C) + every exact MTP accelerator
        a.fk = True; a.tc = True; a.speculate = "mtp"
        a.mtp_sample_drafts = True; a.f1x4 = a.f1x4 or "auto"
    # MTP settings given explicitly win over the preset (session 6: tuning runs such as --rapide --mtp-depth 15)
    for k, v_plain, v_rapide in (("mtp_depth", 1, 7), ("mtp_min_prob", 0.0, 0.5), ("mtp_tree", 0, 3)):
        if hasattr(a, k) and getattr(a, k) is None:
            setattr(a, k, v_rapide if rapide else v_plain)
    if getattr(a, "fk", False):
        os.environ["FORMIC_FK"] = "1"
    if getattr(a, "no_gpu_graph", False):
        os.environ["FORMIC_GPU_GRAPH"] = "0"
    if getattr(a, "fv3", False):
        os.environ["FORMIC_FV3"] = "1"
    if getattr(a, "tc", False):
        os.environ["FORMIC_TC"] = "1"
    e = Engine(a.model, ctx_size=a.ctx_size, threads=a.threads, mode=a.mode, cache_dir=a.cache_dir,
               page_bytes=a.page_kib * 1024, snapshot=snapshot, fastview=not a.no_fastview,
               speculate=getattr(a, "speculate", "off"), draft_k=getattr(a, "draft_k", 4), mtp_depth=getattr(a, "mtp_depth", 1),
               mtp_min_prob=getattr(a, "mtp_min_prob", 0.0), mtp_tree=getattr(a, "mtp_tree", 0), mtp_tree_min=getattr(a, "mtp_tree_min", 0.1),
               mtp_sample_drafts=getattr(a, "mtp_sample_drafts", False), draft_head=getattr(a, "draft_head", None),
               mtp_ngram=getattr(a, "mtp_ngram", False), mtp_max_nodes=getattr(a, "mtp_max_nodes", 8),
               mtp_ext_min_prob=getattr(a, "mtp_ext_min_prob", 0.8),
               f1x4=getattr(a, "f1x4", None),
               vram_budget_gb=a.vram_budget_gb, gpu_fraction=a.gpu_fraction, gpu_device=a.gpu_device,
               n_layers=getattr(a, "test_layers", None))
    print(planner.format_plan(e.plan), file=sys.stderr)
    inf = e.model.info()
    print(f"  chargé en {e.load_seconds:.1f}s : {int(inf['matrices'])} matrices FE8, {inf['weights']/1e9:.2f} G poids, "
          f"index {inf['index_bytes']/1e6:.1f} Mo ({int(inf['pages'])} pages ; {int(inf['index_loaded'])} chargées, {int(inf['index_built'])} construites)",
          file=sys.stderr)
    return e


def _sampler(a, e):
    from .chat import Sampler
    return Sampler.from_generation_config(e.fmt.gen_cfg, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                                          seed=a.seed, greedy=True if a.greedy else None)


def reasoning_kwargs(mode):
    """Reasoning mode -> template variables (the template itself is unchanged).
    off -> enable_thinking=False ; low/medium/xhigh -> enable_thinking=True, reasoning_effort=<mode> ; None -> template defaults."""
    if mode is None:
        return {}
    if mode == "off":
        return dict(enable_thinking=False)
    if mode in ("low", "medium", "xhigh"):
        return dict(enable_thinking=True, reasoning_effort=mode)
    raise ValueError(f"unknown reasoning mode {mode!r} (off, low, medium, xhigh)")


def _reasoning(a):
    if a.reasoning:
        return reasoning_kwargs(a.reasoning)
    kw = {}
    if a.think != "default":
        kw["enable_thinking"] = a.think == "on"
    if a.reasoning_effort:
        kw["reasoning_effort"] = a.reasoning_effort
    return kw


def _think(a):
    return _reasoning(a).get("enable_thinking")


def _fmt_stats(st):
    d = st.get("decode_tok_s")
    return (f"[prompt {st['prompt_tokens']} tok (réutilisés {st['prefix_reused']}, {st['prefix_mode']}), préfill {st['prefill_tokens']} tok "
            f"en {st['prefill_s']:.1f}s, TTFT {st['ttft_s']:.1f}s ; généré {st['generated']} tok en {st['gen_s']:.1f}s"
            + (f", décodage {d:.3f} tok/s (médiane {st['inter_token_median_s']:.2f}s, P95 {st['inter_token_p95_s']:.2f}s)" if d else "")
            + f" ; fin={st['finish']} ; pic RAM processus {st['peak']['peak_working_set']/1e9:.2f} Go]")


# ------------------------------------------------------------------------------------------------ doctor
def cmd_doctor(a):
    from . import planner
    import shutil, subprocess
    o = planner.os_info(); c = planner.cpu_info(); tot, av = planner.memory(); g = planner.gpu_info()
    print(f"Formic Nest {__version__}")
    print(f"OS          : {o['platform']} ({o['kind']}) ; Python {o['python']}")
    if o["kind"] == "windows":
        print("              Windows natif (MSVC) : testé. Linux : compilé et testé sous WSL Ubuntu 24.04 (g++, CUDA) ; pod : à mesurer.")
    elif o["kind"] == "wsl":
        print("              WSL / Linux : build g++ (native/build.sh) testé sous WSL Ubuntu 24.04 (unitaires, CUDA bit à bit) ; pod natif : à valider.")
    if o["kind"] == "darwin":
        ch = planner.apple_chip()
        print("              macOS : noyau CPU ARM64 (couche 8 voies portable, addendum H1 : identique à x86) + backend Metal (phase B,"
              " journal « Phase B — Mac »).")
        print(f"Puce        : {ch.get('chip', '?')} ; cœurs P {ch.get('p_cores', '?')}, cœurs E {ch.get('e_cores', '?')}, "
              f"cœurs GPU {ch.get('gpu_cores') or '?'} ; mémoire unifiée {ch.get('unified_memory', 0)/1e9:.1f} Go")
    print(f"CPU         : {c['name']} ; {c['logical']} threads logiques ; AVX2={c['avx2']} AVX-512F={c['avx512f']}"
          + (" ; ARM64" if c.get("arm64") else ""))
    if not c["avx2"] and not c.get("arm64"):
        print("              ERREUR : le noyau natif x86-64 est compilé pour AVX2 ; ce CPU ne le supporte pas.")
    print(f"RAM         : {tot/1e9:.1f} Go au total, {av/1e9:.1f} Go disponibles")
    if o["kind"] == "darwin":
        from . import metal as _metal
        print("Backend Metal: " + _metal.describe())
    elif not g:
        print("GPU         : aucun GPU NVIDIA détecté (nvidia-smi absent)")
    for x in g:
        print(f"GPU         : {x['name']} {x['vram_total_mib']} MiB ({x['vram_used_mib']} MiB occupés), pilote {x['driver']}, compute {x['compute_cap']}, PCIe gen {x['pcie_gen']} x{x['pcie_width']}")
    import ctypes.util
    from . import native as _nat
    drv = "nvcuda.dll" if sys.platform == "win32" else (ctypes.util.find_library("cuda") or "libcuda.so.1")
    try:
        ctypes.CDLL(drv); drv_ok = True
    except OSError:
        drv_ok = False
    rtc = _nat.nvrtc_path(); rtc_ok = os.path.exists(rtc)
    if o["kind"] != "darwin":
        print(f"Backend CUDA: compilé (Driver API + NVRTC chargés à l'exécution) ; pilote {drv}: {'OK' if drv_ok else 'ABSENT'} ; "
              f"NVRTC: {rtc if rtc_ok else 'ABSENT (pip install nvidia-cuda-nvrtc-cu12)'}")
        print(f"              modes gpu/hybrid/stream : {'disponibles' if drv_ok and rtc_ok else 'INDISPONIBLES -> cpu'} (aucun CUDA Toolkit requis)")
    else:
        print("Backend GPU : Metal (la table CudaApi est servie par Metal ; shaders compilés à l'exécution, aucun Xcode requis) ;"
              " modes gpu / stream ; pas d'hybride PCIe en mémoire unifiée")
    if sys.platform == "win32":
        vc = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        print(f"MSVC        : {'présent (' + vc + ')' if os.path.exists(vc) else 'non trouvé (chemin VS 2022 Community)'}")
    elif sys.platform == "darwin":
        cx = shutil.which("clang++")
        ver = subprocess.run([cx, "--version"], capture_output=True, text=True).stdout.splitlines()[0] if cx else "absent (xcode-select --install)"
        print(f"clang++     : {ver}")
    else:
        gxx = shutil.which("g++")
        ver = subprocess.run([gxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0] if gxx else "absent (apt-get install build-essential)"
        print(f"g++         : {ver}")
    try:
        from . import native
        print(f"Noyau natif : {native.lib().fm_version().decode()} ; SIMD {native.simd_name()} ({native._lib_path()})")
    except Exception as ex:
        print(f"Noyau natif : ABSENT ({ex})")
    for mod in ("numpy", "tokenizers", "jinja2"):
        try:
            m = __import__(mod); print(f"{mod:<12}: {getattr(m, '__version__', '?')}")
        except Exception as ex:
            print(f"{mod:<12}: ABSENT ({ex})")
    pkg = a.model
    if os.path.isdir(pkg):
        files = os.listdir(pkg); sz = sum(os.path.getsize(os.path.join(pkg, f)) for f in files)
        du = shutil.disk_usage(pkg)
        print(f"Paquet      : {pkg} : {len(files)} fichiers, {sz} octets ; disque libre {du.free/1e9:.1f} Go")
    else:
        print(f"Paquet      : introuvable ({pkg}) ; utiliser --model")
    return 0


# ------------------------------------------------------------------------------------------------ verify
def cmd_verify(a):
    from . import native
    from .engine import default_cache_dir
    pkg = a.model; t0 = time.time()
    man = json.load(open(os.path.join(pkg, "manifest.json")))
    files = sorted(os.listdir(pkg)); listed = {v["file"]: k for k, v in man.items()}
    missing = [f for f in listed if f not in files]
    extra = [f for f in files if f not in listed and f != "manifest.json"]
    print(f"manifest : {len(man)} entrées ; fichiers : {len(files)} ; manquants : {len(missing)} ; hors manifeste : {len(extra)}")
    bad = []; nbytes = 0
    for i, (name, e) in enumerate(sorted(man.items())):
        p = os.path.join(pkg, e["file"]); h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk); nbytes += len(blk)
        if h.hexdigest() != e["sha256"] or os.path.getsize(p) != e["bytes"]:
            bad.append(name)
        if (i + 1) % 200 == 0:
            print(f"  sha256 {i + 1}/{len(man)} ({nbytes/1e9:.1f} Go, {time.time() - t0:.0f}s)", flush=True)
    print(f"sha256 : {len(man) - len(bad)}/{len(man)} conformes au manifeste" + (f" ; ÉCHECS : {bad[:10]}" if bad else ""))
    ref = os.path.join(native.ROOT, "..", "LUMEN_Q1_V3.1", "formic_v7", "results", "package_manifest_F1.json")
    arch = None
    if os.path.exists(ref):
        r = json.load(open(ref)); r = r.get("tensors", r) if isinstance(r, dict) else r
        same = sum(1 for k, v in man.items() if isinstance(r.get(k), dict) and r[k].get("sha256") == v["sha256"])
        arch = dict(archived_entries=len(r), matching_sha256=same)
        print(f"manifeste archivé V7 (formic_v7/results/package_manifest_F1.json) : {len(r)} entrées, {same} empreintes identiques au manifeste local")
    aux = {f: hashlib.sha256(open(os.path.join(pkg, f), "rb").read()).hexdigest() for f in extra}
    for f, d in aux.items():
        print(f"  hors manifeste (pas d'empreinte de référence) : {f} sha256={d[:16]}…")
    total = sum(os.path.getsize(os.path.join(pkg, f)) for f in files)
    print(f"taille totale : {total} octets ({len(files)} fichiers)")
    ok = not bad and not missing
    # FE8 headers + CRC32 + page index (native)
    m = native.Model(pkg, a.cache_dir or default_cache_dir(pkg), threads=a.threads, page_bytes=a.page_kib * 1024, check_crc=True)
    inf = m.info()
    print(f"FE8 (texte, MTP, Vision) : {int(inf['matrices'])} en-têtes analysés, CRC32 des charges vérifiés, {inf['weights']/1e9:.3f} G poids ; "
          f"index {int(inf['pages'])} pages ({inf['index_bytes']/1e6:.1f} Mo)")
    m.close()
    res = dict(package=pkg, entries=len(man), files=len(files), total_bytes=total, sha256_failures=bad, missing=missing,
               outside_manifest=aux, archived_manifest=arch, fe8_text=int(inf["matrices"]), crc_ok=True, seconds=time.time() - t0)
    if a.full:
        import subprocess
        tool = os.path.join(native.ROOT, "tools", "verify_decode_exhaustive.py")
        print("décodage exhaustif contre l'oracle V7 :", tool)
        rc = subprocess.call([sys.executable, tool, "--pkg", pkg])
        ok = ok and rc == 0
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("VERDICT :", "OK" if ok else "ÉCHEC")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ generate / chat
# W0: these commands are clients of formic.api.Engine (docs/API_MOTEUR.md); the F1 backend wraps the same formic.engine.Engine,
# so the outputs are unchanged (tools/api_w0_nonreg.py, criterion API1 of addendum I).
def _api(a, snapshot=True):
    from .api import Engine as ApiEngine
    from .api.backend_f1 import F1Backend
    e = _engine(a, snapshot=snapshot)
    mb = int(getattr(a, "max_batch", 1) or 1)                 # serve: continuous batching of simultaneous requests (opt-in)
    return ApiEngine.from_backend(F1Backend(e), options=dict(max_batch=mb) if mb > 1 else None), e


def _sampling(a, seed=True):
    from .api import Sampling
    return Sampling(temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, seed=a.seed if seed else None,
                    greedy=True if a.greedy else None)


def _stream_raw(stream, fmt):
    """print the raw decoded text of every emitted token (as before W0) and return the final event"""
    from .chat import StreamDecoder
    dec = StreamDecoder(fmt)
    for ev in stream:
        if ev.kind == "token":
            for t in ev.token_ids:
                s_ = dec.push(t)
                if s_:
                    sys.stdout.write(s_); sys.stdout.flush()
    return stream.final


def cmd_generate(a):
    from .api import Request
    api, e = _api(a, snapshot=False)
    smp = api.be.sampler(_sampling(a))
    content = ([{"type": "image", "image": p} for p in a.image] + [{"type": "text", "text": a.prompt}]) if a.image else a.prompt
    msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": content}]
    req = Request(prompt_ids=e.fmt.encode(a.prompt)) if a.raw else Request(messages=msgs, template_kwargs=_reasoning(a), image_max_pixels=a.image_max_pixels)
    req.sampling = _sampling(a); req.max_tokens = a.max_new_tokens
    print(f"[{smp.describe()} ; max {a.max_new_tokens} nouveaux tokens]", file=sys.stderr)
    fin = _stream_raw(api.submit(req), e.fmt)
    print()
    if fin.kind == "error":
        raise RuntimeError(fin.data.get("message"))
    st = fin.data["stats"]; out = fin.data["token_ids"]
    if st.get("vision"):
        v = st["vision"]; print(f"[images : {v['images']}, {v['visual_tokens']} tokens visuels, encodeur {v['vision_s']:.1f}s]", file=sys.stderr)
    print(_fmt_stats(st), file=sys.stderr)
    if a.json:
        ids = fin.data["prompt_ids"]
        json.dump(dict(prompt=a.prompt, prompt_ids=ids, output_ids=out, text=e.fmt.decode([t for t in out if t not in e.fmt.eos_ids]), stats=st,
                       plan=e.plan), open(a.json, "w"), indent=1, default=str)
    api.close()
    return 0


def cmd_chat(a):
    from .engine import split_reasoning
    from .api import Request
    api, e = _api(a, snapshot=True)
    smp = api.be.sampler(_sampling(a))
    think = _think(a)
    msgs = [{"role": "system", "content": a.system}] if a.system else []
    print(f"Chat Formic F1 ({smp.describe()}, raisonnement {a.reasoning or 'défaut du gabarit'}). Commandes : /image <fichier>, /reset, /stats, /quit. Ctrl+C interrompt une réponse.", file=sys.stderr)
    show = a.stats
    pending_images = list(a.image)
    first = True
    while True:
        try:
            u = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not u.strip():
            continue
        if u.strip() == "/quit":
            break
        if u.strip() == "/reset":
            msgs = msgs[:1] if (msgs and msgs[0]["role"] == "system") else []; api.reset(); print("[conversation réinitialisée]"); continue
        if u.strip().startswith("/image "):
            pending_images.append(u.strip()[7:].strip().strip('"')); print(f"[image jointe au prochain message : {pending_images[-1]}]"); continue
        if u.strip() == "/stats":
            show = not show; print(f"[stats {'on' if show else 'off'}]"); continue
        msgs.append({"role": "user", "content": ([{"type": "image", "image": p} for p in pending_images] + [{"type": "text", "text": u}]) if pending_images else u})
        pending_images = []
        # the generator of the session continues from turn to turn (one sampler for the whole chat, as before W0)
        req = Request(messages=list(msgs), template_kwargs=_reasoning(a), image_max_pixels=a.image_max_pixels,
                      sampling=_sampling(a, seed=first), max_tokens=a.max_new_tokens)
        stream = api.submit(req)
        # the generation runs on the engine's worker thread: Ctrl+C reaches this thread at once and cancels the native pass in
        # progress (the core restores its state), so the token history and the native state can never diverge
        try:
            fin = _stream_raw(stream, e.fmt)
        except KeyboardInterrupt:
            stream.cancel(); fin = stream.result() if stream.final is None else stream.final
        if fin.kind == "error":
            msg_ = fin.data.get("message", "")
            print(f"\n[{'erreur de gabarit' if msg_.startswith('prompt:') else 'erreur'} : {msg_}]"); msgs.pop(); continue
        first = False
        out, st = fin.data["token_ids"], fin.data["stats"]
        if fin.data["finish"] == "cancelled":
            print("\n[interrompu]")
            if not out:
                msgs.pop(); continue
        text = e.fmt.decode([t for t in out if t not in e.fmt.eos_ids])
        thinking_prompted = think is not False
        r, c = split_reasoning(text, thinking_prompted)
        msg = {"role": "assistant", "content": c}
        if r:
            msg["reasoning_content"] = r
        msgs.append(msg)
        print()
        if show:
            print(_fmt_stats(st), file=sys.stderr)
    api.close()
    return 0


# ------------------------------------------------------------------------------------------------ bench
def cmd_bench(a):
    from .bench import run_bench
    return run_bench(a)


def cmd_serve(a):
    from .server import serve
    return serve(a)


def cmd_tune(a):
    """W6: measure the exact speed switches on this machine and write the machine profile (applied at every later load)"""
    api, e = _api(a, snapshot=False)
    print("formic tune — mesure des options exactes (sessions 7 / 8) sur cette machine", file=sys.stderr)
    prof = api.tune(n_tokens=a.tokens, repeats=a.repeats)
    print(json.dumps(dict(path=prof.get("path"), switches=prof.get("switches"), verdict=prof.get("verdict")), ensure_ascii=False, indent=1))
    api.close()
    return 0


def cmd_prepare(a):
    from .prepare import prepare
    from .engine import default_cache_dir
    s = prepare(a.model, a.cache_dir or default_cache_dir(a.model), threads=a.threads, rebuild=a.rebuild)
    return 0 if not s["failures"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="formic", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"formic {__version__}")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("doctor"); p.add_argument("--model", default=os.environ.get("FORMIC_MODEL", DEFAULT_PKG)); p.set_defaults(fn=cmd_doctor)
    p = sp.add_parser("verify"); _add_common(p, gen=False); p.add_argument("--full", action="store_true"); p.add_argument("--json", default=None); p.set_defaults(fn=cmd_verify)
    p = sp.add_parser("generate"); _add_common(p); p.add_argument("--prompt", required=True); p.add_argument("--raw", action="store_true", help="no chat template")
    p.add_argument("--json", default=None); p.set_defaults(fn=cmd_generate)
    p = sp.add_parser("chat"); _add_common(p); p.set_defaults(fn=cmd_chat)
    p = sp.add_parser("bench", help="interactive speed test: prompt -> streamed answer -> tokens/s")
    _add_common(p); p.add_argument("--prompt", default=None, help="single prompt (non-interactive)")
    p.add_argument("--keep-context", action="store_true", help="keep the conversation between prompts (default: fresh state)")
    p.add_argument("--json", default=None, help="append each measurement to this JSON-lines file")
    p.add_argument("--profile-passes", action="store_true", help="per-pass time breakdown (drafts, verification, acceptance, "
                   "commit, GPU wait, launches, transfers); one extra line after the speed line, rows in --json")
    p.add_argument("--suite", default=None, help="fixed suite instead, e.g. text,code,math,tools")
    p.add_argument("--out", default=None); p.add_argument("--gen-tokens", type=int, default=16); p.set_defaults(fn=cmd_bench)
    p = sp.add_parser("serve"); _add_common(p); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-batch", type=int, default=1, help="serve up to N simultaneous requests in one batched pass "
                   "(continuous batching, bit-identical per request; GPU graph only; default 1 = one request at a time)")
    p.set_defaults(fn=cmd_serve)
    p = sp.add_parser("tune", help="W6: measure the exact speed options on this machine, write the machine profile")
    _add_common(p, gen=False); p.add_argument("--tokens", type=int, default=24); p.add_argument("--repeats", type=int, default=5)
    p.set_defaults(fn=cmd_tune)
    p = sp.add_parser("prepare", help="build + verify the execution cache (page index, lossless FV2 fast view)")
    _add_common(p, gen=False); p.add_argument("--rebuild", action="store_true"); p.set_defaults(fn=cmd_prepare)
    a = ap.parse_args(argv)
    if getattr(a, "model", None) == "" and a.fn is not cmd_doctor:
        print("give the F1 package directory: --model <directory> (or set FORMIC_MODEL / FORMIC_PKG)", file=sys.stderr); return 2
    try:
        return a.fn(a)
    except (RuntimeError, ValueError, FileNotFoundError) as ex:
        print(f"erreur : {ex}", file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())
