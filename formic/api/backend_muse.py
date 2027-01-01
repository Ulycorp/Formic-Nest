"""Formic Muse 1.5 (Muse Glimmer 1.5 30B, 3 or 4 bits) behind formic.api.Engine: formic.muse, one conversation on the card at a time, the others in host
memory (formic/api/ink_conv.py)."""
import json
import os
import time
import numpy as np
from .types import EngineError
from .output import MuseOutput
from .backend_ink import image_sources

EFFORTS = {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh", "minimal": "low", "none": "low", "off": "low"}


class MuseChat:
    def __init__(self, path):
        from tokenizers import Tokenizer
        from ..ink.chat import InkChat
        from ..muse.model import find
        self.tok = Tokenizer.from_file(find(path, "tokenizer.json")); self.src = open(find(path, "chat_template.jinja"), encoding="utf-8").read(); g = json.load(open(find(path, "generation_config.json"), encoding="utf-8"))
        e = g["eos_token_id"]; self.eos = set(e if isinstance(e, list) else [e]); self.defaults = dict(temperature=g.get("temperature", 1.0), top_p=g.get("top_p", 1.0), top_k=g.get("top_k", 0))
        z = InkChat.__new__(InkChat); z.template_src = self.src; z._tmpl = None; self.t = z.template(); self.t.globals["strftime_now"] = lambda f: time.strftime(f); self.bos = self.tok.id_to_token(200000)

    def encode(self, text): return self.tok.encode(text, add_special_tokens=False).ids
    def decode(self, ids, skip_special_tokens=False): return self.tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)
    def prompt_ids(self, messages, **kw): return self.encode(self.t.render(messages=messages, add_generation_prompt=True, bos_token=self.bos, **kw))


class MuseSession:
    def __init__(self, name, st): self.name = name; self.st = st; self.fed = []; self.ngram = None; self.seed = np.random.default_rng()


class MuseBackend:
    kind = "muse"
    structured_text = True

    def __init__(self, path, ctx_size=131072, options=None, log=None, model_id="formic-muse-1.5"):
        from ..muse.engine import MuseEngine
        from .ink_conv import InkConversations
        o = dict(options or {}); self.log = log or (lambda *a: None); self.model_id = model_id; self.pkg = path; self.chat = MuseChat(path); self.eos = self.chat.eos
        self.e = MuseEngine(path, ctx_size, drafter=None if o.get("no_drafter") else "auto", log=self.log, limit=float(o.get("vram_gb") or 0) * 1e9); self.max_ctx = self.e.ctx; self.m = self.e.m; self.sessions = []; self.vis = None; self.img = {}; pk = o.get("park_gb")
        if pk is None:
            from .. import planner
            pk = min(8.0, 0.25 * (planner.memory()[1] or 0) / 1e9)
        self.conv = InkConversations(self.e, float(pk) * 1e9, keep=4)

    # -- interface of the engine
    def bind(self): self.e.bind()
    def ctx(self): return self.max_ctx
    def decode(self, ids, skip_special=False): return self.chat.decode(ids, skip_special)
    def cancel(self, request_id): pass
    def plan(self): return dict(model="muse", ctx=self.max_ctx, ctx_short=self.e.short, drafter=self.e.dr is not None, block=self.e.block if self.e.rd else 0, gpu=self.m.dev.name)
    def info(self): return dict(model="muse", ctx=self.max_ctx, sessions=len(self.sessions), conversations=dict(self.conv.stats))

    def new_session(self, name): s = MuseSession(name, self.e.new_state()); self.sessions.append(s); return s

    def release_session(self, sess):
        if sess in self.sessions: self.sessions.remove(sess)
        self.conv.forget(sess); sess.st.free()

    def reset(self, sess=None):
        for s in ([sess] if sess else self.sessions): self.conv.drop(s)

    def close(self):
        try: self.conv.close(); self.e.close()
        except Exception as ex: self.log(f"[close: {ex}]")

    # -- requests
    def render(self, req):
        if req.prompt_ids is not None: return [int(x) for x in req.prompt_ids], None
        srcs = image_sources(req.messages)
        for m in req.messages:
            if isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") in ("video", "video_url", "input_video") for p in m["content"]): raise EngineError("Formic Muse 1.5: this version of the engine does not read images yet")
        if req.reasoning is not None and req.reasoning not in EFFORTS: raise EngineError(f"unknown reasoning mode {req.reasoning!r} ({', '.join(EFFORTS)})")
        kw = dict(reasoning_effort=EFFORTS[req.reasoning]) if req.reasoning else {}; tools = req.tools if req.tool_choice != "none" else None
        if tools: kw["tools"] = tools
        if req.response_format: kw["response_format"] = req.response_format
        kw.update(req.template_kwargs or {}); off = req.reasoning in ("off", "none") and not tools
        try: ids = self.chat.prompt_ids(req.messages, **kw)
        except Exception as ex: raise EngineError(f"prompt: {ex}")
        if srcs: ids = self._images(ids, srcs)
        return ids + (self.chat.encode(" to=user<|message|>") if off else []), "user" if off else None

    def _images(self, ids, srcs):
        """the placeholder of an image -> its start, a number per row of its vectors (negative: the prefix of a conversation never mixes two images), its end"""
        from ..muse.vision import IMAGE_TOKEN, Vision
        from ..ink.vision import image_key
        if sum(t == IMAGE_TOKEN for t in ids) != len(srcs): raise EngineError(f"{len(srcs)} images but {sum(t == IMAGE_TOKEN for t in ids)} places for them in the prompt")
        try:
            if self.vis is None: self.vis = Vision(self.m, self.pkg, self.log)
            V = [self.vis.vectors(s, image_key(s), self.e.dr.lend if self.e.dr else None) for s in srcs]
        except (ValueError, OSError) as ex: raise EngineError(f"image: {ex}")
        out, k = [], iter(zip(srcs, V)); a, b = (self.chat.tok.token_to_id(x) for x in ("<|image_start|>", "<|image_end|>")); self.m.images = {}
        for t in ids:
            if t != IMAGE_TOKEN: out.append(t); continue
            s, v = next(k); n = self.img.setdefault(image_key(s), len(self.img)); self.m.images[n] = v; out += [a, *range(-1 - 8192 * n, -1 - 8192 * n - len(v), -1), b]
        return out

    def generate(self, req, sess, on_events, cancelled):
        from ..muse.spec import Law, generate
        from ..ink.spec import NgramDrafter
        t0 = time.time(); ids, to = self.render(req); parser = MuseOutput(self.decode, req.stop, req.tools, to); room = self.max_ctx - len(ids); s = req.sampling
        if room < 1: raise EngineError(f"prompt ({len(ids)} tokens) longer than the context ({self.max_ctx} tokens): refusing to truncate", code="context_length_exceeded")
        reused, common, how = self.conv.place(sess, ids); last = [t0]

        def progress(done):
            if time.time() - last[0] >= 1.0: last[0] = time.time(); on_events([dict(kind="progress", data=dict(total=len(ids), cache=reused, processed=done, time_ms=int(1e3 * (last[0] - t0))))])
        try:
            whole = self.conv.read(sess, ids, len(ids) - 1, common, cancelled, progress); t_read = time.time() - t0
            if not whole or cancelled():
                parser.finish(); return [], dict(prompt_tokens=len(ids), prefix_reused=reused, prefix_mode=how, prefill_tokens=len(sess.fed) - reused, prefill_s=t_read, ttft_s=t_read, generated=0, gen_s=0.0, decode_tok_s=0.0, speculation=None, prompt_ids=ids), "cancelled", parser
            plain = [t if t >= 0 else 200092 for t in ids]; law, d = self.law(s, sess), self.e.dr if req.speculation in ("auto", "dflash") else None; ng = None
            if req.speculation in ("auto", "ngram"): ng = sess.ngram = sess.ngram or NgramDrafter()
            lps = [] if s.logprobs else None; lp = self.processor(s, plain)

            def stream(t):
                ev = dict(kind="token", token_ids=[int(t)])
                if lps: ev["logprobs"] = self._lp_entry(t, lps.pop())
                on_events([ev] + parser.feed(t))
            out, x = generate(self.m, sess.st, ids[len(sess.fed):], plain, min(req.max_tokens, room), law, self.eos | set(req.stop_token_ids or []), d, ng, stream, lambda: parser.stopped or cancelled(), lp, None if lps is None else lambda lg: lps.append((lg, int(s.top_logprobs or 0))))
        except RuntimeError as ex: self.conv.drop(sess); raise EngineError(str(ex), "server_error")
        sess.fed = list(ids) + out[:-1]; ev = parser.finish()
        if ev: on_events(ev)
        finish = "stop" if parser.stopped else "cancelled" if cancelled() else ("tool_calls" if parser.calls else "stop") if out and out[-1] in self.eos else "length"
        return out, dict(prompt_tokens=len(ids), prefix_reused=reused, prefix_mode=how, prefill_tokens=len(ids) - reused, prefill_s=t_read + (x["first_s"] or 0), ttft_s=t_read + (x["first_s"] or 0), generated=len(out), gen_s=x["gen_s"], decode_tok_s=x["tok_s"],
                         speculation=dict(mode="dflash+ngram" if d else "ngram", passes=x["passes"], verify_passes=x["passes"], drafted=x["drafted"], accepted=x["accepted"], ngram_passes=x["ngram_passes"], draft_s=round(x["draft_s"], 3), pass_s=round(x["pass_s"], 3)), prompt_ids=ids), finish, parser

    def law(self, s, sess):
        from ..muse.spec import Law
        g = self.chat.defaults; v = lambda x, k: g[k] if x is None else x; T = 0.0 if s.greedy else float(v(s.temperature, "temperature")); r = np.random.default_rng(s.seed) if s.seed is not None else sess.seed
        return Law(T, float(v(s.top_p, "top_p")), int(v(s.top_k, "top_k")), float(s.min_p or 0.0), int(r.integers(0, 2 ** 63 - 1)))

    def processor(self, s, ids):
        if not s.processor_active(): return None
        from .logits import LogitsProcessor
        try: return LogitsProcessor(s, 202048, ids, constraint=None)
        except ValueError as ex: raise EngineError(str(ex))

    def _lp_entry(self, t, e):
        lg, k = e; z = lg.astype(np.float64); z -= z.max(); z -= np.log(np.exp(z).sum()); top = np.argsort(-z, kind="stable")[:k]
        return dict(token_id=int(t), token=self.decode([t]), logprob=float(z[int(t)]), top_logprobs=[dict(token_id=int(i), token=self.decode([i]), logprob=float(z[i])) for i in top])

    def save_state(self, sess): return dict(model="muse", fed=list(sess.fed), snap=self.e.snapshot(sess.st))

    def load_state(self, sess, h):
        if h.get("model") != "muse": raise EngineError("load_state: handle of another model")
        self.conv.forget(sess); self.e.restore(sess.st, h["snap"]); sess.fed = list(h["fed"])
