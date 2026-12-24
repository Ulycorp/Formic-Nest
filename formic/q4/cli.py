"""Formic V2 (Qwen4-35B-A3B, package F14 of 14 GB) on the Formic engine.

  python -m formic.q4.cli prepare <paquet> <cache> [--threads N]
  python -m formic.q4.cli run     <paquet> <cache> "question" [--gpu] [--max-new 512] [--greedy | --temperature 0.7 --top-p 0.8]
  python -m formic.q4.cli chat    <paquet> <cache> [--gpu] [...]
  python -m formic.q4.cli bench   <paquet> <cache> [--gpu] [--out mesures.json]
  python -m formic.q4.cli serve   <paquet> <cache> --gpu [--host 127.0.0.1] [--port 8000] [--ctx auto|N]     OpenAI chat-completions API

<paquet> holds coeur/, table_ple_4bits/ and annexes/ (modele, mtp). `prepare` writes the execution cache once (index, verified
FV2 views, fixed-width PLE table, dense embedding rows: about 36 GB). The CPU engine works everywhere (slow). --gpu puts the
whole graph on an NVIDIA GPU; the experts are placed from the free VRAM and RAM (--plan): every expert at fixed width on a
24 GB card, mixed FV2 / host memory or on-demand loading on smaller cards. Every placement gives the same tokens.
"""
import argparse, json, os, sys, time


def _ctx(v):
    return "auto" if str(v).lower() in ("auto", "0") else "fit" if str(v).lower() == "fit" else int(v)


def _common(p):
    p.add_argument("pkg"); p.add_argument("cache")
    p.add_argument("--gpu", action="store_true"); p.add_argument("--plan", default="auto", choices=["auto", "fx", "xv", "fv2", "host", "demand", "tiers", "auto-demand", "cache", "cached"],
                   help="placement of the experts on the GPU (auto: from the free VRAM and RAM)")
    p.add_argument("--vram-gb", type=float, default=0.0, help="VRAM for the weights (default: what is free)"); p.add_argument("--od-gb", type=float, default=0.0, help="VRAM of the on-demand expert cache")
    p.add_argument("--fixed-share", type=float, default=0.0, help="auto-demand: share of the expert VRAM given to fixed-width experts")
    p.add_argument("--costs", default=None, help="relative cost of a use of an expert in F1X4 / FV2 in VRAM / FV2 on the host / F1XV (default: the machine profile's, else 1,4,7,1)")
    p.add_argument("--profile", default="auto", help="machine profile written by `tune`: auto (applied when there is one), off, or a file")
    p.add_argument("--read-block", type=int, default=None, help="tokens of a prompt read together, layer by layer (default 256, or the machine profile's; 0: by passes of 8 "
                   "tokens as before, exact)")
    p.add_argument("--read-exact", action="store_true", help="read the prompts with the exact products (bit-identical to the reference, about 20 %% slower to read). By default the "
                   "blocks are read on the Tensor Cores of the card when it has them: very close to the exact reading, not bit-identical. The writing is exact either way")
    p.add_argument("--auto-tune", action="store_true", help="when this machine has no profile yet, tune it first (a few minutes, once), then go on")
    p.add_argument("--threads", type=int, default=0); p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--ctx", type=_ctx, default=4096, help="context positions of the decoding state, up to the model's 1 048 576 (27 KB of VRAM each); "
                   "'auto': as many as the card holds with every expert in its fastest format; 'fit': as many as it holds with every expert still "
                   "in VRAM (about twice 'auto', a few percent slower). A larger value moves experts to host memory: much slower")
    p.add_argument("--test-layers", type=int, default=None, help=argparse.SUPPRESS)       # tests only: truncated graph
    p.add_argument("--no-fx-cache", action="store_true", help="do not keep the fixed-width views on disk (they are rebuilt at each start)")


def _gen(p):
    p.add_argument("--max-new", type=int, default=1024); p.add_argument("--greedy", action="store_true")
    p.add_argument("--temperature", type=float, default=None, help="default: generation_config.json of the model"); p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None); p.add_argument("--seed", type=int, default=None)
    p.add_argument("--effort", default=None, choices=["off", "low", "high", "xhigh"], help="reasoning effort of the chat template (default: high; off = no reasoning phase)")
    p.add_argument("--system", default=None)
    p.add_argument("--depth", type=int, default=None, help="MTP drafts verified per pass (0: no speculation; default: the machine profile's, else 1); the output does not depend on it")
    p.add_argument("--min-prob", type=float, default=None, help="chain the drafts of a pass only while their joint probability stays above (default: the machine profile's, else 0 = fixed depth)")
    p.add_argument("--hide-thinking", action="store_true")
    p.add_argument("--image", action="append", default=[], help="image file joined to the (first) question; can be repeated")
    p.add_argument("--file", action="append", default=[], help="document joined to the (first) question: PDF, .docx, text; can be repeated")


def _engine(a, log=None):
    from .engine import Q4Engine
    if not a.no_fx_cache: os.environ.setdefault("FORMIC_FX_CACHE", "0" if sys.platform == "win32" else "1")
    if getattr(a, "read_block", None) is not None: os.environ["FORMIC_Q4_READ_BLOCK"] = str(int(a.read_block))
    if getattr(a, "read_exact", False): os.environ["FORMIC_Q4_READ_TC"] = "0"
    e = Q4Engine(a.pkg, a.cache, gpu=a.gpu, plan=a.plan, threads=a.threads, ctx=a.ctx, mtp=not a.no_mtp, layers=a.test_layers, vram_gb=a.vram_gb, od_gb=a.od_gb,
                 fixed_share=a.fixed_share, costs=tuple(float(x) for x in a.costs.split(",")) if a.costs else None, profile=a.profile, log=log or (lambda s: print(s, file=sys.stderr)))
    print(f"[Formic V2 chargé en {e.load_s:.1f} s ; {'GPU ' + e.device if a.gpu else 'CPU'} ; MTP {'oui' if e.m.mtp_on else 'non'}]", file=sys.stderr)
    if a.gpu and getattr(a, "auto_tune", False) and e.profile is None and a.profile != "off" and a.cmd != "tune":
        print("[aucun profil pour cette machine : réglage automatique]", file=sys.stderr); e.auto_tune(log=lambda s: print(s, file=sys.stderr, flush=True))
    elif a.gpu and e.profile is None and a.profile != "off" and a.cmd != "tune" and a.test_layers is None:
        print("[aucun profil pour cette machine : `python -m formic.q4.cli tune <paquet> <cache> --gpu` mesure ses meilleurs réglages (une fois), ou --auto-tune]", file=sys.stderr)
    return e


def _sampling(a, e):
    g = e.gen_cfg
    if a.greedy: return dict(temperature=0.0, top_p=1.0, top_k=0)
    return dict(temperature=a.temperature if a.temperature is not None else float(g.get("temperature", 1.0)), top_p=a.top_p if a.top_p is not None else float(g.get("top_p", 1.0)),
                top_k=a.top_k if a.top_k is not None else int(g.get("top_k", 0)))


def _reply(e, a, messages, show=True):
    tok = e.tok; kw = {}
    if a.effort: kw["reasoning_effort"] = a.effort
    pr = e.prompt(messages, **kw); ids = pr.ids; rs = tok.response_stream(prompt=ids); st_ = {"kind": None}

    def on(t):
        for kind, val in rs.push(t):
            if not show or kind == "stop": continue
            if kind in ("reasoning", "content"):
                if kind != st_["kind"]:
                    if kind == "reasoning" and not a.hide_thinking: sys.stdout.write("\n[réflexion] ")
                    if kind == "content": sys.stdout.write("\n[réponse] ")
                    st_["kind"] = kind
                if kind == "content" or not a.hide_thinking: sys.stdout.write(val)
            elif kind == "tool_call": sys.stdout.write("\n[appel d'outil] " + json.dumps(val, ensure_ascii=False))
            sys.stdout.flush()
    out, st = e.generate_prompt(pr, max_new=a.max_new, seed=a.seed, depth=a.depth, min_prob=a.min_prob, on_token=on, **_sampling(a, e))
    for kind, val in rs.close():
        if show and kind in ("reasoning", "content"): sys.stdout.write(val)
    r = rs.result()
    return out, st, r


def _content(a, text):
    """the user's text, with the --image / --file attachments (local files) as content parts"""
    if not (a.image or a.file): return text
    parts = [{"type": "image_url", "image_url": {"url": os.path.abspath(p)}} for p in a.image]
    parts += [{"type": "file", "file": {"file_data": os.path.abspath(p), "filename": os.path.basename(p)}} for p in a.file]
    return parts + [{"type": "text", "text": text}]


def _tail(st):
    x = f"[{st['new_tokens']} jetons, {st['decode_tok_s']:.2f} jetons/s ; invite {st['prompt_tokens']} jetons ({st['prefix_reused']} réutilisés), préremplissage {st['prefill_s']:.2f} s"
    if st["drafted"]: x += f" ; spéculation : {st['accepted']} brouillons acceptés sur {st['drafted']}, {st['tokens_per_pass']:.2f} jetons par passe"
    if st.get("images"): x += f" ; {st['images']} image(s), {st['visual_tokens']} jetons visuels, tour de vision {st['vision_s']:.1f} s"
    return x + f" ; fin : {st['finish']}]"


BENCH_PROMPTS = {
    "prose": "Écris un court récit (environ 200 mots) sur un phare abandonné au bord de l'Atlantique.",
    "code": "Écris en Python une fonction `dijkstra(graph, source)` avec un tas binaire, puis un test unitaire.",
    "raisonnement": "Un train part à 8 h 15 et roule à 96 km/h ; un second part à 9 h 05 du même point à 132 km/h. À quelle heure le second rattrape-t-il le premier ? Détaille le calcul.",
    "liste": "Donne la liste des 20 plus grandes villes de France avec leur région, sous forme de tableau Markdown.",
    "english": "Explain in about 200 words how a hash table handles collisions, with one short example.",
}


def cmd_bench(a):
    """Speed on this machine: for each text type, after one untimed generation of the same text (graph captures, caches), greedy
    decoding without speculation, then with MTP drafts (same tokens, checked); decoding from a random context (the protocol of
    tools/ink_bench.py); per-kernel profile; expert placement report."""
    import numpy as np
    e = _engine(a); res = dict(machine=dict(gpu=getattr(e, "device", None), placement=e.placement, chargement_s=round(e.load_s, 1)), textes={}, hasard=[])
    for name, q in BENCH_PROMPTS.items():
        ids = e.tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, **({"reasoning_effort": a.effort} if a.effort else {}))
        row = {}; ref = None
        smp = _sampling(a, e)
        if not a.no_warmup:                                   # untimed: graph captures, page cache, on-demand expert cache of this text
            e.reset(); e.generate(ids, max_new=a.gen, depth=1 if e.m.mtp_on else 0, reuse=False)
            if smp["temperature"] > 0: e.reset(); e.generate(ids, max_new=min(a.gen, 32), depth=2 if e.m.mtp_on else 0, reuse=False, seed=1, **smp)
        # greedy, then sampled with the settings of everyday use (generation_config.json of the model, or --temperature /
        # --top-p / --top-k): in each family the tokens must not depend on the drafts (same seed for the sampled runs)
        refs = {}
        modes = [("glouton", "sans_speculation", 0, 0.0), ("glouton", "mtp_1", 1, 0.0), ("glouton", "mtp_adaptatif_3", 3, a.bench_min_prob)]
        if smp["temperature"] > 0: modes += [("echantillonne", "echantillonne", 0, 0.0), ("echantillonne", "echantillonne_mtp_1", 1, 0.0), ("echantillonne", "echantillonne_mtp_2", 2, 0.0)]
        for fam, label, depth, mp in modes:
            if depth and not e.m.mtp_on: continue
            kw = dict(seed=a.seed if a.seed is not None else 1, **smp) if fam == "echantillonne" else {}
            e.reset(); out, st = e.generate(ids, max_new=a.gen, depth=depth, min_prob=mp, reuse=False, **kw)
            ref = refs.setdefault(fam, out)
            row[label] = dict(jetons_s=round(st["decode_tok_s"], 2), jetons=st["new_tokens"], passes=st["passes"], jetons_par_passe=round(st["tokens_per_pass"], 3),
                              acceptes=st["accepted"], proposes=st["drafted"], prefill_s=round(st["prefill_s"], 3), identique=out == ref)
            print(f"{name:13s} {label:20s} {st['decode_tok_s']:8.2f} jetons/s  {st['tokens_per_pass']:.2f} jetons/passe  identique={out == ref}", flush=True)
        if smp["temperature"] > 0: row["echantillonnage"] = smp
        res["textes"][name] = row
    rng = np.random.default_rng(0)
    for ctx in [int(x) for x in a.ctx_list.split(",") if int(x) + a.gen + 8 <= e.ctx]:
        e.reset(); toks = rng.integers(1000, 150000, ctx).astype(np.int32); S = e.S
        t0 = time.time(); nx = S.forward_ids(toks); tp = time.time() - t0
        nx = S.forward_ids([nx]); t0 = time.time()
        for _ in range(a.gen): nx = S.forward_ids([nx])
        td = time.time() - t0; r = dict(contexte=ctx, prefill_jetons_s=round(ctx / tp, 1), decodage_jetons_s=round(a.gen / td, 2), ms_par_jeton=round(1e3 * td / a.gen, 3))
        res["hasard"].append(r); print("contexte aléatoire :", json.dumps(r), flush=True); e.fed = []
    if a.gpu:
        e.m.gpu_prof(True)
        for _ in range(8): nx = e.S.forward_ids([nx])
        pr = e.m.gpu_prof_rows(); e.m.gpu_prof(False)
        res["profil_ms_par_jeton"] = {k: round(v[0] / 8, 4) for k, v in sorted(pr.items(), key=lambda kv: -kv[1][0])}
        fam = {}
        for k, v in pr.items(): fam[k.split(":")[0]] = fam.get(k.split(":")[0], 0.0) + v[0] / 8
        res["profil_familles_ms"] = {k: round(v, 3) for k, v in fam.items()}; res["gpu"] = e.m.gpu_graph_info()
        print("profil (ms par jeton, synchronisé) :", json.dumps(res["profil_familles_ms"]), flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1, default=float)
    e.close(); return 0


def cmd_tune(a):
    """Machine tuning (formic.q4.tune): the exact switches of the GPU kernels, the MTP depth and, with --placement, the costs
    of the expert planner are measured on this machine; the profile is written and applied at every later load."""
    from . import tune as tn
    log = lambda s: print(s, flush=True)
    if not a.gpu: print("tune : ajouter --gpu (le réglage concerne le graphe GPU)", file=sys.stderr); return 2
    a.profile = "off"; costs = None; table = None                     # measured from the defaults, never from an older profile
    e = _engine(a, log=lambda s: print(s, file=sys.stderr))
    try:
        prof = tn.tune(e, quick=a.quick, log=log, write=False, only=a.only.split(",") if a.only else None, depth=not a.no_depth); fp = e.fingerprint
    finally:
        e.close()
    if a.placement:
        log("4. placement des experts : coûts du planificateur (un chargement par candidat)")
        def make(c):
            a.costs = ",".join(str(x) for x in c); e2 = _engine(a, log=lambda s: None); tn.apply_switches(e2.m, prof["switches"], compiled=False)
            e2.m.gpu_option(tn.COMPILED[0], prof["switches"][tn.COMPILED[0]], compile=True); return e2
        costs, table = tn.tune_placement(make, log=log, quick=a.quick)
        if costs is not None and tuple(costs) != tn.COSTS_DEFAULT: prof["costs"] = list(costs)
        prof["costs_table"] = table
    if a.test_layers is not None and not os.environ.get("FORMIC_PROFILES"): a.no_write = True; log("graphe tronqué (essai) : profil non écrit")
    if not a.no_write: log("profil écrit : " + tn.write_profile(prof, fp))
    print(json.dumps({k: prof[k] for k in ("id", "verdict", "changed", "depth", "min_prob", "costs", "gain", "exact", "seconds")}, ensure_ascii=False, indent=1))
    return 0 if prof["exact"] else 1


def cmd_serve(a):
    """OpenAI-compatible server (formic.server) on Formic V2: POST /v1/chat/completions (stream or not, tools, reasoning),
    GET /v1/models, GET /health. One generation at a time; the requests wait in a queue."""
    from ..api.engine import Engine
    from ..api.backend_q4 import Q4Backend
    from ..server import serve
    if not a.no_fx_cache: os.environ.setdefault("FORMIC_FX_CACHE", "0" if sys.platform == "win32" else "1")
    if getattr(a, "read_block", None) is not None: os.environ["FORMIC_Q4_READ_BLOCK"] = str(int(a.read_block))
    if getattr(a, "read_exact", False): os.environ["FORMIC_Q4_READ_TC"] = "0"
    log = lambda s: print(s, file=sys.stderr, flush=True)
    be = Q4Backend(a.pkg, a.cache, backend="auto" if a.gpu else "cpu", ctx_size=a.ctx, threads=a.threads,
                   options=dict(plan=a.plan, vram_gb=a.vram_gb, od_gb=a.od_gb, mtp=not a.no_mtp, layers=a.test_layers, depth=a.depth, model_id=a.model_id, profile=a.profile, auto_tune=a.auto_tune, checkpoints=a.checkpoints, checkpoint_step=a.checkpoint_step,
                                side_ctx=None if a.side_ctx == "auto" else int(a.side_ctx), slots=a.slots, slot_ctx=a.slot_ctx, park_gb=a.park_gb,
                                park_dir=a.park_dir, park_disk_gb=a.park_disk_gb), log=log)
    try:
        api = Engine.from_backend(be, log=log, options=dict(profile="off"))
    except Exception as ex:
        print(f"Formic V2 n'a pas pu être chargé : {be.load_error or ex}", file=sys.stderr); return 1
    pl_ = be.plan()
    log(f"[Formic V2 chargé en {pl_['load_seconds']} s ; {pl_['device']} ; contexte {pl_['ctx']} positions ; MTP {'oui' if pl_['mtp'] else 'non'}]")
    return serve(a, api=api, model_id=be.model_id)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="formic.q4.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("pkg"); p.add_argument("cache"); p.add_argument("--threads", type=int, default=0); p.add_argument("--ple-threads", type=int, default=4)
    p.add_argument("--rebuild", action="store_true")
    for name in ("run", "chat", "bench"):
        p = sub.add_parser(name); _common(p); _gen(p)
        if name == "run": p.add_argument("text"); p.add_argument("--raw", action="store_true", help="no chat template: continue the text")
        if name == "bench":
            p.add_argument("--out", default=None); p.add_argument("--gen", type=int, default=128); p.add_argument("--ctx-list", default="128,2048")
            p.add_argument("--bench-min-prob", type=float, default=0.5); p.add_argument("--no-warmup", action="store_true", help="measure the first run of each text (cold caches)")
    p = sub.add_parser("serve", help="HTTP server with the OpenAI chat-completions API"); _common(p)
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (no authentication: keep 127.0.0.1 unless the network is trusted)")
    p.add_argument("--port", type=int, default=8000); p.add_argument("--model-id", default="formic-v2", help="name returned by /v1/models")
    p.add_argument("--api-key", default=None, help="require 'Authorization: Bearer <key>' (default: the FORMIC_API_KEY environment variable; none: no authentication)")
    p.add_argument("--stats-file", default=None, help="append one JSON line per request: tokens, prefill and decode times, tokens per second")
    p.add_argument("--keepalive", type=float, default=10.0, help="seconds of silence after which the stream gets a data chunk with an empty delta (and the reading progress)")
    p.add_argument("--checkpoints", type=int, default=None, help="checkpoints kept along the conversations (67 MB of host memory each; default: from the free memory, 8 to 48)")
    p.add_argument("--checkpoint-step", type=int, default=2048, help="a checkpoint every that many tokens while a prompt is read")
    p.add_argument("--side-ctx", default="auto", help="positions of the second decoding state (titles, sub-agents, another chat): auto, 0 (none) or a number")
    p.add_argument("--slots", type=int, default=None, help="decoding states: the main one and N - 1 side states (default: 2 = main + side)")
    p.add_argument("--slot-ctx", type=int, default=None, help="positions of each side state (default: --side-ctx)")
    p.add_argument("--park-gb", type=float, default=None, help="host memory for parked conversations, kept whole (default: a quarter of the free memory, at most 32; 0: off)")
    p.add_argument("--park-dir", default=None, help="directory for parked conversations once --park-gb is full (default: none: forgotten)")
    p.add_argument("--park-disk-gb", type=float, default=None, help="disk budget of --park-dir (default: 64)")
    p.add_argument("--depth", type=int, default=None, help="MTP drafts verified per pass (0: no speculation; default: the machine profile's, else 1); the output does not depend on it")
    p.set_defaults(ctx="auto")
    p = sub.add_parser("tune", help="measure the fastest exact settings on this machine and write its profile"); _common(p)
    p.add_argument("--quick", action="store_true", help="fewer rounds and tokens (about half the time)")
    p.add_argument("--placement", action="store_true", help="also search the costs of the expert planner (one load of the model per candidate)")
    p.add_argument("--only", default=None, help="comma-separated switches to search (default: all)"); p.add_argument("--no-write", action="store_true")
    p.add_argument("--no-depth", action="store_true", help="keep the MTP depth as it is (tests on a truncated graph: its drafts mean nothing)")
    a = ap.parse_args(argv)
    if a.cmd == "serve": return cmd_serve(a)
    if a.cmd == "tune": return cmd_tune(a)
    if a.cmd == "prepare":
        from .prepare import prepare
        from .ple_table import PleTable
        from . import native as q4n
        core = os.path.join(a.pkg, "coeur"); cfg = os.path.join(a.pkg, "annexes", "modele", "config.json"); mdir = os.path.join(a.pkg, "annexes", "mtp")
        s = prepare(core, a.cache, cfg, a.threads, a.rebuild, mtp_dir=mdir if os.path.isdir(mdir) else None)
        t = PleTable(os.path.join(a.pkg, "table_ple_4bits"), cache_path=os.path.join(a.cache, "ple_codes_i8.bin"))
        if a.rebuild or not os.path.exists(t.cache_path + ".json"): t.build_cache(threads=a.ple_threads)
        m = q4n.Q4Model(core, a.cache, cfg, threads=a.threads); p_ = m.embed_cache(build=a.rebuild or None); m.close()
        print("cache prêt :", a.cache, "| plongements :", p_)
        return 0 if not s["failures"] else 1
    if a.cmd == "bench": return cmd_bench(a)
    e = _engine(a)
    if a.cmd == "run":
        if a.raw:
            dec = e.tok.stream_decoder(); out, st = e.generate(e.tok.encode(a.text), max_new=a.max_new, seed=a.seed, depth=a.depth, min_prob=a.min_prob,
                                                              on_token=lambda t: (sys.stdout.write(dec.push(t)), sys.stdout.flush()), **_sampling(a, e))
        else:
            msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": _content(a, a.text)}]
            out, st, _ = _reply(e, a, msgs)
        print("\n" + _tail(st)); e.close(); return 0
    print("Formic V2 (Qwen4-35B-A3B). Ligne vide pour quitter.")
    msgs = [{"role": "system", "content": a.system}] if a.system else []
    while True:
        try: q = input("\n> ")
        except EOFError: break
        if not q.strip(): break
        msgs.append({"role": "user", "content": _content(a, q) if len(msgs) <= (1 if a.system else 0) else q}); out, st, r = _reply(e, a, msgs)
        m_ = {"role": "assistant", "content": r.get("content") or ""}
        if r.get("reasoning_content"): m_["reasoning_content"] = r["reasoning_content"]
        if r.get("tool_calls"): m_["tool_calls"] = r["tool_calls"]
        msgs.append(m_); print("\n" + _tail(st))
    e.close(); return 0


if __name__ == "__main__":
    sys.exit(main())
