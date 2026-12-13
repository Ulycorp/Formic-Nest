"""formic bench — speed measurement.

Default (interactive): type a prompt in the terminal, the answer is streamed, then one line gives the speed:
tokens generated, generation tok/s, prompt size, prefill time and tok/s, time to first token, total, mode.
`--prompt "..."` runs a single prompt (scripts, pod); `--json FILE` appends each measurement to FILE (JSON lines).
`--suite text,code,math,tools` runs the fixed multi-type suite of R0 v2 (raw results in results/bench_*.json)."""
import json, os, sys, time
from . import planner

SUITE = {
    "text": "Écris un court paragraphe sur l'histoire des bibliothèques publiques en France.",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "math": "Résous : un train parcourt 180 km en 2 h 15 min. Quelle est sa vitesse moyenne en km/h ? Montre le calcul.",
    "tools": "Quel temps fera-t-il demain à Lyon ?",
}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Météo d'une ville pour une date",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
                                                          "required": ["city"]}}}]


def speed_line(st, mode, spec=None):
    gen = st["generated"]; gs = st["gen_s"] or 0.0
    gtok = gen / gs if gs > 0 else 0.0
    pf = st["prefill_tokens"]; ps = st["prefill_s"] or 0.0
    pc = st.get("precapture_s") or 0.0                    # session 8: graphs captured before the first token (counted in TTFT / total)
    s = (f"── {gen} tokens en {gs:.2f} s → {gtok:.2f} tok/s (génération) │ prompt {st['prompt_tokens']} tok, préfill {pf} tok en {ps:.2f} s"
         + (f" ({pf / ps:.1f} tok/s)" if ps > 0 and pf else "")
         + (f" │ pré-capture des graphes {pc:.2f} s ({st.get('precapture_graphs', 0)} graphes)" if pc else "")
         + f" │ 1er token {st['ttft_s'] or 0:.2f} s │ total {ps + pc + gs:.2f} s │ mode {mode}")
    sp = st.get("speculation")
    if sp and sp.get("drafted"):
        s += f" │ spéculation {sp['accepted']}/{sp['drafted']} acceptés"
    return s


def run_bench(a):
    """W0: client of formic.api.Engine (F1 backend wraps the same formic.engine.Engine: measurements unchanged)."""
    from .cli import _api, _sampling, _reasoning, _stream_raw
    from .api import Request
    if a.suite:
        return run_suite(a)
    api, e = _api(a, snapshot=False)
    smp = api.be.sampler(_sampling(a))
    mode = e.plan["mode_active"]
    rkw = _reasoning(a)
    print(f"Formic bench — {smp.describe()}, raisonnement {a.reasoning or 'défaut du gabarit'}, max {a.max_new_tokens} tokens. "
          "Entrée vide ou /quit pour sortir.", file=sys.stderr)
    first = [True]

    def one(prompt):
        if not a.keep_context:
            api.reset()
        content = ([{"type": "image", "image": p} for p in a.image] + [{"type": "text", "text": prompt}]) if a.image else prompt
        if getattr(a, "profile_passes", False):      # A0: per-pass breakdown (host clocks + native counters)
            from .passprof import PassProfiler
            e.pass_prof = PassProfiler(e.model)
        req = Request(messages=[{"role": "user", "content": content}], template_kwargs=rkw, image_max_pixels=a.image_max_pixels,
                      sampling=_sampling(a, seed=first[0]), max_tokens=a.max_new_tokens)
        first[0] = False
        fin = _stream_raw(api.submit(req), e.fmt)
        print()
        if fin.kind == "error":
            raise ValueError(fin.data.get("message"))
        out, st = fin.data["token_ids"], fin.data["stats"]
        print(speed_line(st, mode), flush=True)
        if e.pass_prof is not None:
            print(e.pass_prof.line(), flush=True)
            st["pass_rows"] = e.pass_prof.rows
            e.pass_prof = None
        if st.get("vision"):
            v = st["vision"]
            print(f"── image(s) : {v['images']}, {v['visual_tokens']} tokens visuels, encodeur vision {v['vision_s']:.2f} s", flush=True)
        if a.json:
            rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), prompt=prompt, mode=mode, plan_gpu=e.plan.get("gpu"),
                       text=e.fmt.decode([t for t in out if t not in e.fmt.eos_ids]), stats=st,
                       generation_tok_s=st["generated"] / st["gen_s"] if st["gen_s"] else None)
            with open(a.json, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    if a.prompt:
        one(a.prompt); api.close(); return 0
    while True:
        try:
            p = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not p.strip() or p.strip() == "/quit":
            break
        try:
            one(p)
        except ValueError as ex:
            print(f"[erreur : {ex}]")
    api.close()
    return 0


def run_suite(a):
    from .cli import _api
    from .api import Request, Sampling
    api, e = _api(a, snapshot=False)
    cases = [c for c in a.suite.split(",") if c in SUITE]
    res = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), plan=e.plan, cpu=planner.cpu_info(), os=planner.os_info(),
               load_seconds=e.load_seconds, index=e.model.info(), cases=[])
    for name in cases:
        api.reset()
        req = Request(messages=[{"role": "user", "content": SUITE[name]}], template_kwargs=dict(enable_thinking=False),
                      tools=TOOLS if name == "tools" else None, sampling=Sampling(greedy=True), max_tokens=a.gen_tokens)
        fin = api.generate(req)
        out, st = fin.data["token_ids"], fin.data["stats"]
        txt = e.fmt.decode([t for t in out if t not in e.fmt.eos_ids])
        st.update(case=name, text=txt, output_ids=out)
        res["cases"].append(st)
        print(f"[{name}] {speed_line(st, e.plan['mode_active'])} -> {txt[:70]!r}", flush=True)
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", time.strftime("bench_%Y%m%d_%H%M%S.json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print("résultats bruts :", out)
    api.close()
    return 0
