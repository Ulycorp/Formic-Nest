"""Local HTTP server (stdlib only), OpenAI-style, for both models (client of formic.api.Engine since W0):
  GET  /health                 plan + state
  GET  /v1/models
  POST /v1/chat/completions    {messages, max_tokens, temperature, top_p, top_k, seed, stream, stop, tools, tool_choice,
                                chat_template_kwargs:{enable_thinking, reasoning_effort}, reasoning}
Requests are queued on the engine's worker (W0: one generation at a time; W4: continuous batching). A client disconnect during
streaming cancels the generation (state restored to a consistent point). Binds to 127.0.0.1 by default. With an API key
(a.api_key, or the FORMIC_API_KEY environment variable) every route needs "Authorization: Bearer <key>"; without one there is
no authentication: do not expose it. While a stream waits for its first token (a long prompt being read) an SSE comment is
sent every 10 s, so that proxies (tunnels) keep the connection. a.stats_file: one JSON line per request (tokens, times, speed).
Answer: `content` is the raw decoded text (as before W0) unless the model called tools; then `content` is the answer text without
the tool-call markup, `tool_calls` lists the parsed calls (OpenAI shape, arguments as a JSON string) and finish_reason is
"tool_calls". `reasoning_content` carries the reasoning when the template separates it."""
import hmac, json, os, select, socket, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class HostError(Exception):
    """A request the model host refuses (formic/host.py): HTTP status, OpenAI error type and code."""

    def __init__(self, status, message, typ="invalid_request_error", code=None):
        super().__init__(message); self.status = status; self.typ = typ; self.code = code


class SingleHost:
    """One engine, given by the caller (the historical serve(a, api)): every request goes to it, whatever its "model"."""

    def __init__(self, api, model_id):
        self.api = api; self.model_id = model_id; self.t_start = int(time.time())

    def acquire(self, name):
        return self.api, self.model_id

    def release(self, api):
        pass

    def cards(self):
        d = dict(id=self.model_id, object="model", owned_by="local", created=self.t_start)
        try:
            ctx = (self.api.plan() or {}).get("ctx")
            if ctx: d.update(context_length=int(ctx), max_model_len=int(ctx), meta=dict(n_ctx=int(ctx)))
        except Exception:
            pass
        return [d]

    def health(self):
        return dict(status="ok", plan=self.api.plan(), stats=self.api.stats())

    def close(self):
        self.api.close()


def _oerr(message, typ="invalid_request_error", code=None):
    """OpenAI-style error body: {"error": {"message", "type", "param", "code"}} (some clients validate this shape;
    a bare string under "error" is rejected by them and hides the real message)."""
    return dict(error=dict(message=str(message), type=typ, param=None, code=code))


def _tool_calls_openai(calls):
    out = []
    for i, c in enumerate(calls):
        if c.get("name") is None:
            continue
        args = c.get("arguments")
        out.append(dict(index=i, id=c["id"], type="function",
                        function=dict(name=c["name"], arguments=json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args)))
    return out


def build_request(req, api=None):
    """OpenAI chat request (dict) -> formic.api.Request (raises on bad input)"""
    from .api import Request, Sampling
    msgs = req["messages"]
    for m in msgs:                      # OpenAI clients send tool-call arguments as JSON strings; both templates need objects
        for tc in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                except ValueError:
                    raise ValueError(f"tool call {fn.get('name')!r}: arguments are not valid JSON")
    kw = dict(req.get("chat_template_kwargs") or {})
    temp = req.get("temperature")
    stop = req.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    s = Sampling(temperature=temp, top_k=req.get("top_k"), top_p=req.get("top_p"), seed=req.get("seed"),
                 greedy=True if temp == 0 else None, min_p=req.get("min_p"),
                 repetition_penalty=req.get("repetition_penalty"), presence_penalty=req.get("presence_penalty") or None,
                 frequency_penalty=req.get("frequency_penalty") or None,
                 logit_bias={int(k): float(v) for k, v in (req.get("logit_bias") or {}).items()} or None,
                 logprobs=bool(req.get("logprobs")), top_logprobs=int(req.get("top_logprobs") or 0))
    return Request(messages=msgs, tools=req.get("tools"), tool_choice=req.get("tool_choice"), sampling=s,
                   # no max_tokens: Formic V2 goes up to the end of the context (OpenAI's behaviour: a short default would cut agents'
                   # answers); so does Formic V1.5. Formic V1 keeps 512 (its backend refuses prompt + max_tokens beyond the context)
                   max_tokens=int(req.get("max_tokens") or req.get("max_completion_tokens") or ((1 << 30) if getattr(getattr(api, "be", None), "kind", "") in ("q4", "inkling", "muse") else 512)), stop=stop,
                   reasoning=_effort(req), thinking_budget=_budget(req), response_format=req.get("response_format"),
                   template_kwargs=kw or None, speculation=req.get("speculation", "auto"),
                   constrain_tools=bool(req.get("constrain_tools", False)))


def _effort(req):
    """reasoning of the request: "reasoning" (a name, or the OpenAI object {"effort": ...}) or "reasoning_effort" """
    r = req.get("reasoning")
    if isinstance(r, dict):
        r = r.get("effort")
    return r if r is not None else req.get("reasoning_effort")


def _budget(req):
    """longest reasoning asked by the request, in tokens (None: not said): "thinking_budget", or the names other servers give it"""
    kw = req.get("chat_template_kwargs") or {}
    for k in ("thinking_budget", "thinking_token_budget", "thinking_budget_tokens", "reasoning_budget"):
        v = req.get(k, kw.get(k))
        if v is not None: return max(0, int(v))
    for k, f in (("thinking", "budget_tokens"), ("reasoning", "max_tokens")):
        v = req[k].get(f) if isinstance(req.get(k), dict) else None
        if v is not None: return max(0, int(v))
    return None


def _oa_logprobs(entries):
    """API logprob entries -> OpenAI chat `logprobs.content` items"""
    out = []
    for e in entries or []:
        if not e:
            continue
        out.append(dict(token=e["token"], logprob=e["logprob"], bytes=list(e["token"].encode("utf-8")),
                        top_logprobs=[dict(token=t["token"], logprob=t["logprob"], bytes=list(t["token"].encode("utf-8")))
                                      for t in e.get("top_logprobs", [])]))
    return out


class _RawText:
    """raw decoded text of the emitted tokens (end tokens excluded, special tokens kept), streamed without partial UTF-8.
    Incremental (IncrementalDetok): each token decodes only the few ids since the last released text. It used to decode the
    whole output at every token: quadratic, ≈ 25 min of CPU for 150 000 tokens on the 3090 pod (2026-12-10), run by the HTTP
    thread beside the generation, which it slowed down through the GIL (cards 45–60 % busy in long reasonings)."""

    def __init__(self, api):
        from .api.output import IncrementalDetok
        self.api = api; self.ids = []; self.dt = IncrementalDetok(api.decode)
        be = api.be
        self.eos = set(getattr(getattr(be, "fmt", None), "eos_ids", None) or getattr(be, "eos", ()) or ())

    def push(self, ids):
        out = []
        for t in ids:
            if t not in self.eos:
                self.ids.append(t); out.append(self.dt.push(t))
        return "".join(out)

    def text(self):
        return self.api.decode(self.ids)


def _speed_line(stt, usage, finish, lang="en"):
    """one line of speed for the console and the stats file"""
    gen = stt.get("generated") or usage.get("completion_tokens") or 0; gs = stt.get("gen_s") or 0.0; ps = stt.get("prefill_s") or 0.0
    pf = stt.get("prefill_tokens", usage.get("prompt_tokens", 0))
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), prompt_tokens=usage.get("prompt_tokens"), prefix_reused=stt.get("prefix_reused"), prefill_tokens=pf,
               prefill_s=round(ps, 3), prefill_tok_s=round(pf / ps, 1) if ps > 0 else None, completion_tokens=gen, decode_s=round(gs, 3),
               decode_tok_s=round(stt.get("decode_tok_s") or 0.0, 2), total_s=round(ps + gs, 3), finish=finish,
               speculation=(stt.get("speculation") or {}).get("tokens_per_pass"))
    rs = stt.get("reasoning") or {}
    if rs.get("tokens"): rec.update(reasoning_tokens=rs["tokens"], reasoning_closed=rs.get("closed"))
    why = {"limit": "closed to leave room for the answer", "budget": "closed at its budget", "announcements": "closed: it was going in circles",
           "repetition": "closed: it was repeating itself", "repeated sentences": "closed: it was repeating itself"}.get(rs.get("closed"))
    txt = (f"[request] prompt {rec['prompt_tokens']} tokens ({rec['prefix_reused'] or 0} reused, {pf} read in {ps:.2f} s"
           + (f", {rec['prefill_tok_s']} tok/s" if rec["prefill_tok_s"] else "") + f") | output {gen} tokens in {gs:.2f} s = "
           f"{rec['decode_tok_s']} tok/s" + (f" ({rec['speculation']} tokens per pass)" if rec["speculation"] else "")
           + (f" | reasoning {rs['tokens']} tokens, {why}" if why else "") + (f" | waited {stt['queue_s']:.1f} s" if (stt.get("queue_s") or 0) >= 1 else "")
           + (f", images {stt['images_s']:.1f} s" if stt.get("images_s") else "") + f" | finish: {finish}")
    return rec, txt


def serve(a, api=None, model_id=None, host=None):
    """host: what answers the routes (formic.host.ModelHost: several models, one loaded at a time); without it, one engine (api)."""
    if host is None:
        if api is None:
            from .cli import _api
            api, _ = _api(a, snapshot=True)
        host = SingleHost(api, model_id or api.model_id)
    api_key = getattr(a, "api_key", None) or os.environ.get("FORMIC_API_KEY") or None
    stats_file = getattr(a, "stats_file", None); stats_lock = threading.Lock()
    keepalive_s = float(getattr(a, "keepalive", None) or os.environ.get("FORMIC_KEEPALIVE_S") or 10.0)
    # console of the `formic` command: English lines, one per request (a.request_log), HTTP access lines on demand (a.access_log)
    lang = getattr(a, "lang", "fr"); request_log = bool(getattr(a, "request_log", True)); access_log = bool(getattr(a, "access_log", True))

    # /v1/models entries carry the OpenAI fields, plus the context size where harnesses look for it (vLLM: max_model_len;
    # OpenRouter: context_length; llama.cpp: meta.n_ctx): host.cards()

    note = getattr(a, "note", None) or (lambda s: None)            # the log file of `formic serve` (app._Log)

    def refused(message):
        note(f"[error] {str(message)[:300]}")
        if request_log: print(f"[error] {str(message)[:300]}", file=sys.stderr, flush=True)

    def log_speed(fin):
        try:
            rec, txt = _speed_line(fin.data.get("stats") or {}, fin.data.get("usage") or {}, fin.data.get("finish"), lang)
            if request_log: print(txt, file=sys.stderr, flush=True)
            note(txt)
            if stats_file:
                with stats_lock, open(stats_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as ex:
            print(f"[request] statistics not recorded: {ex}", file=sys.stderr)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if access_log: sys.stderr.write("[serve] " + fmt % args + "\n")

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _authorized(self):
            if not api_key:
                return True
            h = self.headers.get("Authorization", "") or ""
            given = h[7:].strip() if h[:7].lower() == "bearer " else (self.headers.get("x-api-key") or "").strip()
            if given and hmac.compare_digest(given.encode(), api_key.encode()):
                return True
            self._json(401, _oerr("invalid or missing API key (Authorization: Bearer <key>)", "authentication_error", "invalid_api_key"))
            return False

        def do_GET(self):
            if not self._authorized():
                return
            if self.path.split("?")[0].rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, dict(object="list", data=host.cards()))
            if self.path == "/health":
                return self._json(200, host.health())
            self._json(404, _oerr("not found", "not_found_error"))

        def do_POST(self):
            if not self._authorized():
                return
            if self.path.split("?")[0].rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, _oerr("not found", "not_found_error"))
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("the body must be a JSON object")
            except Exception as ex:
                return self._json(400, _oerr(f"bad request: {ex}"))
            try:
                api, model_id = host.acquire(body.get("model"))
            except HostError as ex:
                return self._json(ex.status, _oerr(str(ex), ex.typ, ex.code))
            try:
                # backends that separate the answer from its markup themselves (Formic V2): content / reasoning_content always come
                # from the parser; the others keep the raw decoded text unless tools are in play (as before)
                return self._chat(body, api, model_id, bool(getattr(api.be, "structured_text", False)))
            finally:
                host.release(api)

        def _chat(self, body, api, model_id, structured):
            try:
                req = build_request(body, api)
                st = api.submit(req)
            except Exception as ex:
                return self._json(400, _oerr(f"bad request: {ex}"))
            stream = bool(body.get("stream"))
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]; created = int(time.time())
            raw = _RawText(api)
            parsed = bool(req.tools or structured) or getattr(api.be, "kind", "") in ("inkling", "muse")       # Formic V1.5: its channels are special tokens, never sent raw
            if not stream:
                for ev in st:
                    if ev.kind == "token":
                        raw.push(ev.token_ids)
                fin = st.final
                if fin.kind != "error":
                    log_speed(fin)
                if fin.kind == "error":
                    refused(fin.data.get("message")); code = 400 if fin.data.get("type") == "invalid_request_error" else 500
                    return self._json(code, _oerr(fin.data.get("message"), fin.data.get("type", "server_error"), fin.data.get("code")))
                d = fin.data; calls = _tool_calls_openai(d["tool_calls"])
                msg = dict(role="assistant", content=d["text"] if (calls or structured or parsed and not req.tools) else raw.text())
                if calls:
                    msg["tool_calls"] = calls
                if d.get("reasoning"):
                    msg["reasoning_content"] = d["reasoning"]
                ch0 = dict(index=0, message=msg, finish_reason=d["finish"])
                if d.get("logprobs") is not None:
                    ch0["logprobs"] = dict(content=_oa_logprobs(d["logprobs"]))
                return self._json(200, dict(id=cid, object="chat.completion", created=created, model=model_id,
                                            choices=[ch0], usage=d["usage"], formic_stats=d["stats"]))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True

            wlock = threading.Lock(); last_w = [time.time()]

            def send(obj):
                with wlock:
                    self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8") + b"\n\n"); self.wfile.flush()
                    last_w[0] = time.time()

            def chunk(delta, finish=None, logprobs=None, **extra):
                c0 = dict(index=0, delta=delta, finish_reason=finish)
                if logprobs is not None:
                    c0["logprobs"] = dict(content=_oa_logprobs(logprobs))
                send(dict(id=cid, object="chat.completion.chunk", created=created, model=model_id, choices=[c0], **extra))
            # watchdog: a closed client socket cancels the generation at once (also inside a running forward pass;
            # the native core then restores the state to its value before that pass)
            stop_evt = threading.Event()

            def watchdog(sock=self.connection):
                while not stop_evt.is_set():
                    try:
                        r, _, _ = select.select([sock], [], [], 0.5)
                        if stop_evt.is_set():
                            return
                        if r and not sock.recv(1, socket.MSG_PEEK):
                            st.cancel(); return
                    except (OSError, ValueError):
                        if not stop_evt.is_set():
                            st.cancel()
                        return
            threading.Thread(target=watchdog, daemon=True).start()

            # Sign of life while nothing is sent (a request waiting for its turn, a long prompt being read, images being encoded): a
            # real data chunk with an empty delta every `keepalive_s` seconds -- harnesses count data events, not SSE comments
            # (measured: a client gave up after 120 s of comments) -- carrying the progress of the reading when there is one, in
            # llama.cpp's field `prompt_progress` (total, cache, processed, time_ms). "return_progress": true sends every step.
            prog = [None]; want_prog = bool(body.get("return_progress"))

            def keepalive():
                while not stop_evt.wait(1.0):
                    if time.time() - last_w[0] >= keepalive_s:
                        try:
                            chunk({}, **({"prompt_progress": prog[0]} if prog[0] else {}))
                        except (OSError, ValueError):
                            return
            threading.Thread(target=keepalive, daemon=True).start()
            try:
                chunk(dict(role="assistant", content=""))
                ncall = 0; sent_calls = {}
                pend_lp = []
                for ev in st:
                    if ev.kind == "progress":
                        prog[0] = ev.data
                        if want_prog:
                            chunk({}, prompt_progress=ev.data)
                    elif ev.kind == "tool_call_begin":             # the call as it is written: name first, then its arguments by pieces
                        prog[0] = None; d = ev.data; sent_calls[d["id"]] = ncall
                        chunk(dict(tool_calls=[dict(index=ncall, id=d["id"], type="function", function=dict(name=d["name"], arguments=""))])); ncall += 1
                    elif ev.kind == "tool_call_delta":
                        d = ev.data
                        if d["id"] in sent_calls:
                            chunk(dict(tool_calls=[dict(index=sent_calls[d["id"]], function=dict(arguments=d["arguments"]))]))
                    elif ev.kind == "token":
                        prog[0] = None
                        s_ = raw.push(ev.token_ids)
                        if ev.logprobs:
                            pend_lp += ev.logprobs
                        if s_ and not parsed:
                            chunk(dict(content=s_), logprobs=pend_lp if req.sampling.logprobs else None)   # no tools: raw text
                            pend_lp = []
                    elif ev.kind == "text" and parsed:
                        chunk({"reasoning_content" if ev.channel == "reasoning" else "content": ev.text})
                    elif ev.kind == "tool_call":
                        if ev.data.get("id") in sent_calls:        # already sent while it was written
                            continue
                        for c in _tool_calls_openai([ev.data]):
                            c["index"] = ncall; ncall += 1
                            chunk(dict(tool_calls=[c]))
                fin = st.final
                if fin.kind == "error":
                    refused(fin.data.get("message")); send(_oerr(fin.data.get("message"), fin.data.get("type", "server_error")))
                else:
                    log_speed(fin)
                    stt = fin.data["stats"]
                    chunk({}, fin.data["finish"], formic_stats={k: stt.get(k) for k in ("prompt_tokens", "prefill_s", "generated", "gen_s", "decode_tok_s", "finish",
                                                                                      "prefix_reused", "prefix_mode", "prefix_common", "slot", "prefill_tokens", "reasoning")})
                    if (body.get("stream_options") or {}).get("include_usage"):      # OpenAI: a last chunk without choices carrying the usage
                        send(dict(id=cid, object="chat.completion.chunk", created=created, model=model_id, choices=[], usage=fin.data["usage"]))
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                st.cancel()
            except Exception as ex:
                refused(f"{type(ex).__name__}: {ex}")
                try:
                    send(_oerr(ex, "server_error"))
                except Exception:
                    pass
            finally:
                stop_evt.set()

    srv = ThreadingHTTPServer((a.host, a.port), H)
    ready = getattr(a, "on_ready", None)                       # the `formic` command prints its own summary once the port is bound
    if ready: ready()
    else: print(f"formic serve: http://{a.host}:{a.port}/v1/chat/completions (Ctrl+C to stop)", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    host.close()
    return 0
