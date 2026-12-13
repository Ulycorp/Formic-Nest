"""Chat with the Inkling package (Formic V1.5) on the Formic engine.

  python -m formic.ink.cli prepare <pkg> <cache>
  python -m formic.ink.cli chat <pkg> <cache> [--gpu] [--budget-gb 22] [--temperature 1.0] [--top-p 0.95] [--effort none|low|medium|high]
  python -m formic.ink.cli run <pkg> <cache> "question" [--gpu] [--max-new 512] [--greedy]

The CPU engine works everywhere (slow: the whole MoE is decoded on the fly); --gpu puts the whole graph on an NVIDIA GPU
(every matrix resident, experts in F1X4: about 14 GB of VRAM for the weights).
"""
import argparse, os, sys, time
import numpy as np


def sample(logits, temperature=1.0, top_p=1.0, top_k=0, rng=None, min_p=0.0):
    if temperature <= 0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / temperature
    idx = np.argsort(-z)
    if top_k > 0:
        idx = idx[:top_k]
    zz = z[idx]; p = np.exp(zz - zz.max()); p /= p.sum()
    if top_p < 1.0:
        c = np.cumsum(p); keep = int(np.searchsorted(c, top_p) + 1); idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    if min_p > 0:                                   # W2: tokens below min_p x the most probable one are dropped
        keep = p >= min_p * p[0]; idx, p = idx[keep], p[keep] / p[keep].sum()
    rng = rng or np.random.default_rng()
    return int(idx[rng.choice(len(idx), p=p)])


def sample_candidates(ci, cv, mx, tail, temperature=1.0, top_p=1.0, top_k=0, rng=None, min_p=0.0):
    """sample() on the device candidates (fm_ink_forward_sample): same steps (float64 softmax, sort by decreasing
    probability, top-k, top-p nucleus, rng.choice); the normaliser adds the mass of the tokens left on the device (each one
    < e^-cut times the max). With top_p = 1 those tokens (total < V e^-cut of the mass) are not drawn."""
    z = cv.astype(np.float64) / temperature
    order = np.lexsort((ci, -z)); idx = ci[order]; zz = z[order]
    w = np.exp(zz - zz[0]); p = w / (w.sum() + tail)
    if top_k > 0:
        idx, p = idx[:top_k], p[:top_k]
    if top_p < 1.0:
        c = np.cumsum(p); keep = min(int(np.searchsorted(c, top_p) + 1), len(p)); idx, p = idx[:keep], p[:keep]
    if min_p > 0:                                   # W2 (same rule as sample())
        keep = p >= min_p * p[0]; idx, p = idx[keep], p[keep]
    p = p / p.sum()
    rng = rng or np.random.default_rng()
    return int(idx[rng.choice(len(idx), p=p)])


class Session:
    """The chat / run commands. W0: a client of formic.api.Engine (Inkling backend = the same InkModel placement and the same
    decoding loop formic.ink.spec.generate), so the outputs are unchanged (tools/api_w0_nonreg.py, criterion API1)."""

    def __init__(self, pkg, cache, gpu=False, budget_gb=0.0, threads=0, max_ctx=16384, dspark=None):
        from ..api import Engine
        self.api = Engine(pkg, model="inkling", backend=("metal" if sys.platform == "darwin" else "cuda") if gpu else "cpu", cache_dir=cache, ctx_size=max_ctx, threads=threads,
                          options=dict(budget_gb=budget_gb, dspark=dspark))
        be = self.api.be
        self.chat, self.m, self.placement, self.dspark = be.chat, be.m, be.placement, be.dspark
        if self.placement is not None:
            print(f"[GPU : placement {self.placement['placement']}]", file=sys.stderr)
        if self.dspark:
            print("[DSpark : brouillon attaché]", file=sys.stderr)
        self.max_ctx = max_ctx; self.messages = []

    @property
    def _sess(self):
        return self.api.sessions["default"]

    @property
    def st(self):
        return self._sess.st

    @property
    def fed(self):
        return self._sess.fed

    @fed.setter
    def fed(self, v):
        self._sess.fed = list(v)

    def reset_policy(self):
        self._sess.policy = None

    def reply(self, text, effort="none", temperature=1.0, top_p=1.0, max_new=1024, stream=None, seed=None, spec=None):
        from ..api import Request, Sampling
        self.messages.append({"role": "user", "content": text})
        req = Request(messages=list(self.messages), template_kwargs=dict(reasoning_effort=effort), max_tokens=max_new,
                      sampling=Sampling(temperature=temperature, top_p=top_p, seed=seed), speculation=spec or "off")
        st_ = self.api.submit(req)
        for ev in st_:
            if ev.kind == "token" and stream:
                for t in ev.token_ids:
                    stream(self.chat.decode([t]))
        fin = st_.final
        if fin.kind == "error":
            self.messages.pop()
            raise RuntimeError(fin.data.get("message"))
        out = fin.data["token_ids"]; stt = fin.data["stats"]
        self.last = dict(prompt_ids=list(fin.data["prompt_ids"]), out_ids=[int(x) for x in out])
        txt = self.chat.decode(out)
        self.messages.append({"role": "assistant", "content": self.chat.decode(out, skip_special_tokens=True)})
        st = dict(prompt_tokens=stt["prefill_tokens"], prefill_s=stt["prefill_s"], new_tokens=len(out), decode_tok_s=stt["decode_tok_s"])
        sp = stt.get("speculation")
        if sp:
            st.update(verify_passes=sp["verify_passes"], drafted=sp["drafted"], accepted=sp["accepted"], passes=sp["passes"])
        return txt, st


def main(argv=None):
    ap = argparse.ArgumentParser(prog="formic.ink.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("prepare"); p0.add_argument("pkg"); p0.add_argument("cache"); p0.add_argument("--threads", type=int, default=0)
    for name in ("chat", "run", "serve", "tune"):
        p = sub.add_parser(name); p.add_argument("pkg"); p.add_argument("cache")
        if name == "run": p.add_argument("text")
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8081)
            p.add_argument("--max-batch", type=int, default=1, help="serve up to N simultaneous requests in one batched pass "
                           "(continuous batching, bit-identical per request; GPU only; default 1 = one request at a time)")
        p.add_argument("--gpu", action="store_true"); p.add_argument("--budget-gb", type=float, default=0.0); p.add_argument("--threads", type=int, default=0)
        p.add_argument("--temperature", type=float, default=1.0); p.add_argument("--top-p", type=float, default=1.0)
        p.add_argument("--greedy", action="store_true"); p.add_argument("--effort", default="none"); p.add_argument("--max-new", type=int, default=1024)
        p.add_argument("--ctx", type=int, default=4096); p.add_argument("--seed", type=int, default=None)
        p.add_argument("--hide-thinking", action="store_true", help="do not print the reasoning, only the answer")
        p.add_argument("--spec", default=os.environ.get("FORMIC_INK_SPEC", "off"), choices=("off", "ngram", "dspark"),
                       help="exact speculative decoding (GPU; same output as off): n-gram drafts, or the DSpark drafter")
        p.add_argument("--dspark-dir", default=os.environ.get("FORMIC_INK_DSPARK_DIR", ""),
                       help="folder of the DSpark files (default: DSpark next to the package)")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        from .prepare import prepare
        prepare(a.pkg, a.cache, a.threads); return
    dsd = None
    if getattr(a, "spec", "off") == "dspark":
        dsd = a.dspark_dir or os.path.join(os.path.dirname(os.path.abspath(a.pkg)), "DSpark")
    if a.cmd == "tune":                            # W6: machine profile (exact switches only)
        from ..api import Engine
        api = Engine(a.pkg, model="inkling", backend=("metal" if sys.platform == "darwin" else "cuda") if a.gpu else "cpu", cache_dir=a.cache, ctx_size=a.ctx, threads=a.threads,
                     options=dict(budget_gb=a.budget_gb, profile="off"))
        prof = api.tune()
        import json
        print(json.dumps(dict(path=prof.get("path"), switches=prof.get("switches"), verdict=prof.get("verdict")), ensure_ascii=False, indent=1))
        api.close(); return
    if a.cmd == "serve":                           # OpenAI-style server (formic/server.py) on formic.api.Engine
        from ..api import Engine
        from ..server import serve
        api = Engine(a.pkg, model="inkling", backend=("metal" if sys.platform == "darwin" else "cuda") if a.gpu else "cpu", cache_dir=a.cache, ctx_size=a.ctx, threads=a.threads,
                     options=dict(budget_gb=a.budget_gb, dspark=dsd, speculation=a.spec, max_batch=a.max_batch))
        return serve(a, api)
    s = Session(a.pkg, a.cache, gpu=a.gpu, budget_gb=a.budget_gb, threads=a.threads, max_ctx=a.ctx, dspark=dsd)
    temp = 0.0 if a.greedy else a.temperature
    st_ = {"think": False}

    def w(t):                                      # readable stream: reasoning and answer labelled, control tokens hidden
        if t == "<|content_thinking|>":
            st_["think"] = True
            if not a.hide_thinking: sys.stdout.write("\n[réflexion] ")
        elif t in ("<|content_text|>", "<|content_xml|>", "<|content_invoke_tool_json|>"):
            st_["think"] = False; sys.stdout.write("\n[réponse] ")
        elif t.startswith("<|") and t.endswith("|>"):
            pass
        elif not (st_["think"] and a.hide_thinking):
            sys.stdout.write(t)
        sys.stdout.flush()
    def tail(st):
        x = f"[{st['new_tokens']} jetons, {st['decode_tok_s']:.2f} jetons/s"
        if "verify_passes" in st:
            x += f" ; spéculation : {st['accepted']} brouillons acceptés sur {st['drafted']}, {st['passes']} passes"
        return x + "]"
    if a.cmd == "run":
        _, st = s.reply(a.text, a.effort, temp, a.top_p, a.max_new, stream=w, seed=a.seed, spec=a.spec)
        print("\n" + tail(st)); return
    print("Formic V1.5 (Inkling 2 Mini). Ligne vide pour quitter.")
    while True:
        try:
            q = input("\n> ")
        except EOFError:
            break
        if not q.strip():
            break
        _, st = s.reply(q, a.effort, temp, a.top_p, a.max_new, stream=w, seed=a.seed, spec=a.spec)
        print("\n" + tail(st))


if __name__ == "__main__":
    main()
