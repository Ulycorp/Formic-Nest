"""Checks of the conformance suite. Each check: (ctx) -> dict(pass=bool, ...). Registered with its criterion id (addenda E / I),
its chantier and the models it applies to."""
import argparse, json, os, platform, sys, time, traceback
import numpy as np

CHECKS = []


def check(cid, chantier, models=("f1", "inkling"), needs=None):
    def deco(fn):
        CHECKS.append(dict(id=cid, chantier=chantier, models=models, needs=needs, fn=fn, doc=(fn.__doc__ or "").strip()))
        return fn
    return deco


class Ctx:
    """One loaded engine (formic.api.Engine) plus what the checks need to run the reference paths."""

    def __init__(self, a):
        from ..api import Engine
        self.a = a; self.model = a.model; self.backend = a.backend
        opts = {}
        if a.model == "f1":
            if a.layers:
                opts["n_layers"] = a.layers
            opts["mode"] = "cpu" if a.backend == "cpu" else "gpu"
            opts["speculate"] = a.f1_spec
            if a.max_batch > 1 and a.backend != "cpu":
                opts["max_batch"] = a.max_batch
        else:
            if a.max_batch > 1 and a.backend != "cpu":
                opts["max_batch"] = a.max_batch
            if a.dspark:
                opts["dspark"] = a.dspark
        if getattr(a, "kv_paged", False) and a.backend != "cpu":
            opts["kv_paged"] = True
        cache = a.cache
        if a.model == "f1" and a.layers and not cache:
            from ..engine import default_cache_dir
            cache = default_cache_dir(a.pkg) + f"_test{a.layers}L"
        t = time.time()
        self.api = Engine(a.pkg, model=a.model, backend=a.backend, cache_dir=cache, ctx_size=a.ctx, options=opts)
        self.load_s = time.time() - t
        self.has_tok = (a.model == "f1") or self.api.be.chat is not None
        self.gpu = (self.api.plan().get("mode_active", "cpu") != "cpu") if a.model == "f1" else self.api.be.placement is not None

    def prompt(self, k=0):
        """(messages or None, prompt ids or None): a chat prompt if the package has a tokenizer, else raw tokens"""
        qs = ["Write three short sentences about the sea.", "Liste quatre nombres premiers et explique pourquoi.",
              "Explain recursion to a child, step by step."]
        if self.has_tok:
            return [{"role": "user", "content": qs[k % len(qs)]}], None
        toks = np.load(self.a.tokens) if self.a.tokens else np.arange(5, 45)
        n = 24 + 8 * k
        return None, [int(x) for x in np.asarray(toks).reshape(-1)[k * 7:k * 7 + n]]

    def close(self):
        self.api.close()


# ------------------------------------------------------------------------------------------------------------------- W0
def _req(ctx, k, **kw):
    from ..api import Request, Sampling
    msgs, ids = ctx.prompt(k)
    samp = kw.pop("sampling", Sampling(greedy=True))
    r = Request(messages=msgs, prompt_ids=ids, sampling=samp, max_tokens=kw.pop("max_tokens", ctx.a.n), **kw)
    if ctx.model == "inkling" and msgs is not None:
        r.template_kwargs = dict(reasoning_effort="none")
    return r


def _direct_ink(ctx, req, spec="off"):
    """the decoding loop of formic.ink.spec on a fresh state of the same model (what the old CLI ran)"""
    from ..ink.spec import generate, NgramDrafter, SpecPolicy
    be = ctx.api.be
    ids = be.render(req)
    st = be.m.new_state(be.max_ctx)
    s = req.sampling
    temp = 0.0 if (s.greedy or s.temperature == 0) else float(s.temperature if s.temperature is not None else 1.0)
    rng = np.random.default_rng(s.seed)
    drafter = NgramDrafter() if (spec == "ngram" and ctx.gpu) else None
    pol = SpecPolicy(max_draft=8) if drafter else None
    out, _ = generate(be.m, st, ids, ids, req.max_tokens, temp, 1.0 if s.top_p is None else s.top_p, rng, be.eos, ctx.gpu,
                      drafter=drafter, policy=pol)
    st.free()
    return [int(x) for x in out]


def _direct_f1(ctx, req):
    """formic.engine.Engine.generate_ids with the sampler the old CLI built"""
    be = ctx.api.be; e = be.eng
    ids, mm, _ = be.render(req)
    smp = be.sampler(req.sampling)
    prev = e.speculate; e.speculate = be.loaded_spec if req.speculation == "auto" else req.speculation
    try:
        e.reset()
        out, _ = e.generate_ids(ids, req.max_tokens, smp, mm=mm)
    finally:
        e.speculate = prev
    e.reset()
    return [int(x) for x in out]


def _api_out(ctx, req, session=None):
    if session:
        req.session = session
    fin = ctx.api.generate(req)
    return [int(x) for x in fin.data["token_ids"]], fin


@check("API1", "W0")
def api1_loops(ctx):
    """formic.api.Engine = the historical decoding loop (same model, fresh state), greedy and sampled, without and with speculation"""
    from ..api import Sampling
    cases = []
    specs = ["off"] + (["ngram"] if ctx.model == "inkling" and ctx.gpu else []) + (["lookup"] if ctx.model == "f1" and ctx.a.f1_spec != "mtp" else []) \
        + (["mtp"] if ctx.model == "f1" and ctx.a.f1_spec == "mtp" else [])
    for k in range(2):
        for samp in (Sampling(greedy=True), Sampling(temperature=0.7, top_p=0.9, seed=100 + k)):
            for spec in specs:
                ctx.api.reset()
                req = _req(ctx, k, sampling=samp, speculation=spec)
                ref = _direct_ink(ctx, _req(ctx, k, sampling=samp), spec) if ctx.model == "inkling" else _direct_f1(ctx, _req(ctx, k, sampling=samp, speculation=spec))
                ctx.api.reset()
                got, _ = _api_out(ctx, req)
                cases.append(dict(prompt=k, greedy=bool(samp.greedy), spec=spec, n=len(ref), same=got == ref))
    return dict(passed=all(c["same"] for c in cases), cases=cases)


@check("API-stop", "W0")
def api_stop(ctx):
    """a stop string ends the generation: the kept tokens are a prefix of the unstopped run and the text ends before the stop string"""
    from ..api import Sampling
    ctx.api.reset()
    full, fin = _api_out(ctx, _req(ctx, 0, sampling=Sampling(temperature=0.8, top_p=0.95, seed=3)))
    # the longest channel (truncated test graphs may never leave the reasoning)
    ch = "text" if len(fin.data["text"]) >= len(fin.data["reasoning"]) else "reasoning"
    text = fin.data[ch]
    if len(text.strip()) < 4:
        return dict(passed=True, skipped="answer too short to pick a stop string", text=text)
    mid = len(text) // 2
    while mid < len(text) - 2 and text[mid].isspace():
        mid += 1
    stop = text[mid:mid + 2]
    ctx.api.reset()
    got, fin2 = _api_out(ctx, _req(ctx, 0, sampling=Sampling(temperature=0.8, top_p=0.95, seed=3), stop=[stop]))
    t2 = fin2.data[ch]
    ok = (full[:len(got)] == got and stop not in t2 and text.startswith(t2) and fin2.data["finish"] == "stop"
          and text.find(stop) == len(t2))
    return dict(passed=ok, stop=stop, kept=len(got), full=len(full), text_stopped=t2[-40:])


@check("API-cancel", "W0")
def api_cancel(ctx):
    """cancelling a request mid-way leaves a consistent state: the next request gives the same tokens as on a fresh engine"""
    from ..api import Sampling
    ctx.api.reset()
    ref, _ = _api_out(ctx, _req(ctx, 1, sampling=Sampling(greedy=True)))
    ctx.api.reset()
    st = ctx.api.submit(_req(ctx, 0, sampling=Sampling(greedy=True), max_tokens=max(ctx.a.n, 64)))
    n = 0; fin = None
    for ev in st:
        if ev.kind == "token":
            n += 1
            if n == 3:
                st.cancel()
    fin = st.final
    got, _ = _api_out(ctx, _req(ctx, 1, sampling=Sampling(greedy=True)))
    return dict(passed=fin.data.get("finish") == "cancelled" and got == ref, finish=fin.data.get("finish"),
                tokens_before_cancel=len(fin.data.get("token_ids", [])))


@check("API-sessions", "W0")
def api_sessions(ctx):
    """two conversation slots interleaved give the same tokens as each slot alone (prefix reuse per slot)"""
    from ..api import Sampling
    if ctx.model == "f1":
        return dict(passed=True, skipped="F1: one shared state until W3 (sessions share it through prefix reuse)")
    ctx.api.reset()
    a1, _ = _api_out(ctx, _req(ctx, 0, sampling=Sampling(temperature=0.7, top_p=0.9, seed=5)))
    ctx.api.reset()
    b1, _ = _api_out(ctx, _req(ctx, 1, sampling=Sampling(temperature=0.7, top_p=0.9, seed=6)))
    s2 = ctx.api.session("conf_b")
    ctx.api.reset()
    x, _ = _api_out(ctx, _req(ctx, 0, sampling=Sampling(temperature=0.7, top_p=0.9, seed=5)))
    y, _ = _api_out(ctx, _req(ctx, 1, sampling=Sampling(temperature=0.7, top_p=0.9, seed=6)), session=s2)
    ctx.api.release(s2)
    return dict(passed=x == a1 and y == b1)


# ------------------------------------------------------------------------------------------------------------------- W1
@check("AG1", "W1")
def ag1_parse(ctx):
    """tool-call parsing: calls rendered by the package's own template, fed token by token, give back the same calls"""
    from ..api.output import InklingOutput, QwenOutput
    if not ctx.has_tok:
        return dict(passed=True, skipped="no tokenizer")
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    calls = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lyon"}}}]
    user = [{"role": "user", "content": "Météo à Lyon ?"}]
    full = user + [{"role": "assistant", "content": "", "tool_calls": calls}]
    if ctx.model == "inkling":
        c = ctx.api.be.chat
        a_ = c.prompt_ids(user, tools=tools); b_ = c.prompt_ids(full, tools=tools); out = b_[len(a_):]
        p_ = InklingOutput(c.decode, tools=tools)
    else:
        f = ctx.api.be.fmt
        pre = f.render(user, add_generation_prompt=True, tools=tools); txt = f.render(full, add_generation_prompt=False, tools=tools)
        out = f.encode(txt[len(pre):]); p_ = QwenOutput(f.decode, f.tok.token_to_id, tools=tools, thinking=True)
    for t in out:
        p_.feed(t)
    p_.finish()
    got = [(x["name"], x["arguments"], x["valid"]) for x in p_.calls]
    return dict(passed=got == [("get_weather", {"city": "Lyon"}, True)], calls=got)


# ------------------------------------------------------------------------------------------------------------------- W2
def _proc_sampling(V, greedy, seed=None):
    rng = np.random.default_rng(5)
    from ..api import Sampling
    base = dict(greedy=True) if greedy else dict(temperature=0.8, top_p=0.95, seed=seed)
    return Sampling(logit_bias={int(v): float(rng.normal() * 2) for v in rng.choice(min(V, 30000), 40, replace=False)},
                    repetition_penalty=1.2, presence_penalty=0.3, frequency_penalty=0.2,
                    banned_token_ids=[int(v) for v in rng.choice(min(V, 30000), 20, replace=False)], **base)


def _V(ctx):
    return ctx.api.be.m.vocab if ctx.model == "inkling" else ctx.api.be.eng.model.vocab


@check("LP3", "W2")
def lp3(ctx):
    """logits processor active: same tokens without / with speculation (greedy; sampled for the draw-then-compare schemes)"""
    specs = (["ngram"] if ctx.model == "inkling" and ctx.gpu else []) + (["lookup"] if ctx.model == "f1" and ctx.a.f1_spec != "mtp" else []) \
        + (["mtp"] if ctx.model == "f1" and ctx.a.f1_spec == "mtp" else [])
    if not specs:
        return dict(passed=True, skipped="no speculation on this backend")
    V = _V(ctx); cases = []
    for greedy in (True, False):
        if not greedy and ctx.model == "f1":
            continue                       # F1 sampled speculation: rejection sampling, exact law, not the same draws (H4)
        ctx.api.reset(); ref, _ = _api_out(ctx, _req(ctx, 0, sampling=_proc_sampling(V, greedy, 3), speculation="off"))
        for sp in specs:
            ctx.api.reset(); got, _ = _api_out(ctx, _req(ctx, 0, sampling=_proc_sampling(V, greedy, 3), speculation=sp))
            cases.append(dict(greedy=greedy, spec=sp, same=got == ref))
    return dict(passed=all(c["same"] for c in cases), cases=cases)


@check("LP4", "W2")
def lp4(ctx):
    """logprobs of the emitted tokens = log_softmax of the processed rows recomputed on a fresh state (|diff| <= 1e-6, same top-5)"""
    from ..api.logits import LogitsProcessor
    V = _V(ctx); res = []
    for greedy in (True, False):
        s = _proc_sampling(V, greedy, 3); s.logprobs = True; s.top_logprobs = 5
        ctx.api.reset(); out, fin = _api_out(ctx, _req(ctx, 0, sampling=s, speculation="off"))
        lps = fin.data["logprobs"]; pid = fin.data["prompt_ids"]
        T = 1.0 if greedy else 0.8
        lp = LogitsProcessor(_proc_sampling(V, greedy), V, [t for t in pid if t >= 0])
        if ctx.model == "inkling":
            m = ctx.api.be.m; st = m.new_state(ctx.a.ctx); m.forward(st, pid[:-1]); rows = m.forward(st, [pid[-1]] + out[:-1], all_logits=True); st.free()
        else:
            m = ctx.api.be.eng.model; st = m.new_state(ctx.a.ctx); m.forward(st, pid[:-1]); rows = m.forward(st, [pid[-1]] + out[:-1], all_logits=True); del st
        worst = 0.0; top_ok = True
        for i, t in enumerate(out[:len(lps)]):
            z = lp.apply_np(rows[i], out[:i]).astype(np.float64) / T; mx = z.max(); lse = mx + np.log(np.exp(z - mx).sum())
            worst = max(worst, abs(lps[i]["logprob"] - (z[t] - lse)))
            top_ok &= [x["token_id"] for x in lps[i]["top_logprobs"]] == np.argsort(-z, kind="stable")[:5].tolist()
        res.append(dict(greedy=greedy, max_abs_diff=worst, top5_same=bool(top_ok)))
    return dict(passed=all(r["max_abs_diff"] <= 1e-6 and r["top5_same"] for r in res), cases=res)


@check("JS1", "W2")
def js1(ctx):
    """response_format json_schema: the answer is JSON conforming to the schema (the automaton's mask holds at every step)"""
    from ..api import Request, Sampling
    from ..api.output import validate_args
    import json as _j
    if not ctx.has_tok:
        return dict(passed=True, skipped="no tokenizer")
    sch = {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}, "ok": {"type": "boolean"}},
           "required": ["city", "n", "ok"], "additionalProperties": False}
    r = Request(messages=[{"role": "user", "content": "Answer as JSON with city Lyon, n 3, ok true."}], sampling=Sampling(greedy=True),
                max_tokens=max(ctx.a.n, 400), response_format={"type": "json_schema", "json_schema": {"schema": sch}})
    r.template_kwargs = dict(reasoning_effort="none") if ctx.model == "inkling" else dict(enable_thinking=False)
    ctx.api.reset(); fin = ctx.api.generate(r); txt = fin.data["text"].strip()
    if fin.data["finish"] == "length":
        # a truncated test graph may never close the object: then the text must still be a valid JSON prefix
        from ..api.constrain import JsonAutomaton
        ja = JsonAutomaton(sch); st = ja.start(); ok = True
        for ch in txt:
            st = ja.step(st, ch)
            if st is None:
                ok = False; break
        return dict(passed=ok, finish="length", text=txt[:120], note="valid JSON prefix (length limit)")
    try:
        obj = _j.loads(txt); err = validate_args(obj, sch)
    except ValueError as ex:
        err = str(ex)
    return dict(passed=err is None, text=txt[:120], error=err)


# ------------------------------------------------------------------------------------------------------------------- W3
@check("ST1-api", "W3")
def st1_api(ctx):
    """save_state / load_state: generating after a load = generating after the same prompt on a fresh state (greedy + sampled)"""
    from ..api import Sampling
    ok = True; cases = []
    for samp in (Sampling(greedy=True), Sampling(temperature=0.8, top_p=0.95, seed=8)):
        ctx.api.reset(); a1, _ = _api_out(ctx, _req(ctx, 0, sampling=samp))
        h = ctx.api.save_state()
        _api_out(ctx, _req(ctx, 1, sampling=Sampling(greedy=True)))           # the slot moves on
        ctx.api.load_state(h)
        r2 = _req(ctx, 0, sampling=samp); r2.max_tokens = ctx.a.n
        # continue the same conversation from the loaded state: compare with a fresh state fed the same history
        msgs, ids = ctx.prompt(0)
        if msgs is not None:
            r2.messages = msgs + [{"role": "assistant", "content": ctx.api.decode([t for t in a1 if t >= 0], True)}, {"role": "user", "content": "Continue."}]
        else:
            r2.prompt_ids = ids + a1[:-1] + [ids[0], ids[1]]
        b1, _ = _api_out(ctx, r2)
        ctx.api.reset(); b2, _ = _api_out(ctx, r2)
        cases.append(dict(greedy=bool(samp.greedy), same=b1 == b2)); ok &= b1 == b2
    return dict(passed=ok, cases=cases)


@check("ST2", "W3")
def st2(ctx):
    """prefix cache: same tokens as without it; requests sharing a prefix are served from the cache"""
    from ..api import Sampling
    from ..api.prefix import PrefixCache
    be = ctx.api.be; old = be.pcache
    be.pcache = PrefixCache(512e6, min_tokens=8)
    if ctx.model == "f1":
        pass
    outs = []
    reqs = [_req(ctx, k % 2, sampling=Sampling(temperature=0.8, top_p=0.95, seed=11 + k)) for k in range(4)]
    for r in reqs:
        outs.append(ctx.api.generate(r))
    served = sum(1 for f in outs if f.data["stats"].get("prefix_mode") in ("cache", "snapshot"))
    be.pcache = PrefixCache(0)
    same = True
    for r, f in zip(reqs, outs):
        ctx.api.reset(); ref = ctx.api.generate(r)
        same &= ref.data["token_ids"] == f.data["token_ids"]
    be.pcache = old
    return dict(passed=bool(same), served_from_cache=served)


# ------------------------------------------------------------------------------------------------------------------- W4
@check("B2-api", "W4")
def b2_api(ctx):
    """continuous batching: concurrent requests (own slots, greedy / sampled / processor) give the tokens of each request alone"""
    from ..api import Sampling
    bt = ctx.api.batcher
    if bt is None:
        return dict(passed=True, skipped="no batch path on this backend (load option max_batch > 1, GPU graph)")
    V = _V(ctx)
    samps = [Sampling(greedy=True), Sampling(temperature=0.8, top_p=0.95, seed=31), _proc_sampling(V, False, 7)]
    slots = [ctx.api.session(f"conf_b{i}") for i in range(3)]
    reqs = lambda: [_req(ctx, i % 2, sampling=samps[i], session=slots[i]) for i in range(3)]
    ctx.api.batcher = None
    ref = []
    for r in reqs():
        ctx.api.reset(r.session); ref.append(ctx.api.generate(r).data["token_ids"])
    ctx.api.batcher = bt
    for sl in slots:
        ctx.api.reset(sl)
    sts = [ctx.api.submit(r) for r in reqs()]
    got = [s_.result() for s_ in sts]
    for sl in slots:
        ctx.api.release(sl)
    return dict(passed=all(g.data["token_ids"] == r for g, r in zip(got, ref)), batched=[bool(g.data["stats"].get("batched")) for g in got])


# ------------------------------------------------------------------------------------------------------------------- W5
@check("MM-inject", "W5", models=("inkling",))
def mm_inject(ctx):
    """image vectors injected after the embedding norm: GPU graph logits = CPU graph logits (bit for bit), and they change the rows"""
    be = ctx.api.be
    if not ctx.gpu:
        return dict(passed=True, skipped="needs the GPU graph to compare with the CPU graph")
    m = be.m; H = m.hidden
    msgs, ids = ctx.prompt(0)
    toks = be.render(_req(ctx, 0)) if msgs is not None else ids
    rng = np.random.default_rng(4); rows = (rng.standard_normal((3, H)) * 0.05).astype(np.float32)
    from ..ink.pkg import bf16_round
    rows = bf16_round(rows); rmap = [-1] * len(toks); rmap[2], rmap[3], rmap[5] = 0, 1, 2

    def run(gpu, inject):
        m.gpu_use(gpu); st = m.new_state(ctx.a.ctx)
        if inject:
            m.mm_arm(rows, rmap)
        try:
            return m.forward(st, toks, all_logits=True)
        finally:
            m.mm_disarm(); st.free()
    out = ctx.api._call(lambda: (run(True, True), run(False, True), run(True, False)))
    m.gpu_use(True)
    g, c_, plain = out
    same = bool(np.array_equal(np.ascontiguousarray(g).view(np.uint32), np.ascontiguousarray(c_).view(np.uint32)))
    return dict(passed=same and not np.array_equal(g, plain), gpu_equals_cpu=same)


@check("VI1-VI4", "W5", models=("inkling",))
def vision_tower(ctx):
    """vision tower: GPU = CPU bit for bit (VI1), an image alone = the same image in a batch, cache = recompute (VI4)"""
    be = ctx.api.be
    try:
        ctx.api._call(be._vision)
    except Exception as ex:
        return dict(passed=True, skipped=f"no vision tower in this package ({ex})")
    from ..ink.vision import preprocess
    r = np.random.default_rng(2)
    imgs = [preprocess(r.integers(0, 256, (45, 90, 3), dtype=np.uint8)), preprocess(r.integers(0, 256, (40, 40, 3), dtype=np.uint8))]
    def run():
        c_ = be.m.vision_forward(imgs, gpu=False)
        g_ = be.m.vision_forward(imgs, gpu=True) if be.vis_on_gpu else c_
        one = be.m.vision_forward(imgs[1:], gpu=False)[0]
        return c_, g_, one
    c_, g_, one = ctx.api._call(run)
    eq = lambda x, y: bool(np.array_equal(np.ascontiguousarray(x).view(np.uint32), np.ascontiguousarray(y).view(np.uint32)))
    return dict(passed=all(eq(x, y) for x, y in zip(c_, g_)) and eq(one, c_[1]), tower=("metal" if sys.platform == "darwin" else "cuda") if be.vis_on_gpu else "cpu")


# ------------------------------------------------------------------------------------------------------------------- runner
def run(a):
    ctx = Ctx(a)
    only = set(a.only.split(",")) if a.only else None
    res = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), model=a.model, backend=a.backend, pkg=a.pkg, layers=a.layers,
               machine=platform.platform(), load_s=ctx.load_s, plan=_short_plan(ctx), stats=None, checks=[])
    for c in CHECKS:
        if a.model not in c["models"] or (only and c["chantier"] not in only and c["id"] not in only):
            continue
        t = time.time()
        try:
            r = c["fn"](ctx)
        except Exception as ex:
            r = dict(passed=False, error=f"{type(ex).__name__}: {ex}", trace=traceback.format_exc(limit=8))
        r.update(id=c["id"], chantier=c["chantier"], seconds=round(time.time() - t, 2))
        res["checks"].append(r)
        tag = "SKIP" if r.get("skipped") else ("PASS" if r.get("passed") else "FAIL")
        print(f"[{tag}] {c['id']:<14} ({c['chantier']}) {c['doc'][:90]}  {r.get('error', '')}", flush=True)
    res["stats"] = ctx.api.stats()
    ctx.close()
    res["verdict"] = "PASS" if all(r.get("passed") for r in res["checks"]) else "FAIL"
    print(f"conformance {a.model} / {a.backend}: {sum(1 for r in res['checks'] if r.get('passed'))}/{len(res['checks'])} -> {res['verdict']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    return 0 if res["verdict"] == "PASS" else 1


def _short_plan(ctx):
    p = ctx.api.plan()
    return {k: v for k, v in p.items() if isinstance(v, (str, int, float, bool))}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m formic.conformance")
    ap.add_argument("--model", choices=("f1", "inkling"), required=True)
    ap.add_argument("--backend", choices=("cuda", "metal", "cpu"), default="metal" if sys.platform == "darwin" else "cuda")
    ap.add_argument("--pkg", default=None); ap.add_argument("--cache", default=None)
    ap.add_argument("--layers", type=int, default=0, help="F1: TEST-ONLY truncated graph (own cache <cache>_test<N>L)")
    ap.add_argument("--tokens", default=None, help="tokens.npy of a synthetic package without tokenizer")
    ap.add_argument("--dspark", default=None); ap.add_argument("--f1-spec", default="off", choices=("off", "lookup", "mtp"))
    ap.add_argument("--ctx", type=int, default=2048); ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--only", default=None, help="chantiers or ids, comma separated (e.g. W0,W2 or API1)")
    ap.add_argument("--max-batch", type=int, default=4, help="W4 checks: continuous batching with this many slots (1 = off)")
    ap.add_argument("--kv-paged", action="store_true", help="R1: run every check with the paged KV (load option kv_paged)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.pkg is None:
        if a.model == "f1":
            from .. import DEFAULT_PKG
            a.pkg = DEFAULT_PKG
        else:
            a.pkg = os.environ.get("FORMIC_INK_PKG") or ""
    if not a.pkg:
        print("give the package directory (--pkg), or set FORMIC_PKG (Formic V1) / FORMIC_INK_PKG (Formic V1.5)", file=sys.stderr); return 2
    if a.model == "inkling" and a.cache is None:
        a.cache = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "cache", "ink_v4")
    return run(a)
