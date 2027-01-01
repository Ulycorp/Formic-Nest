"""formic -- run Formic models on your own machine.

Models: formic-v2-flash (Qwen4-35B-A3B in a 14 GB core), formic-v1 (Qwen3.8-27B in 9.97 GB) and formic-v1.5 (Inkling 2 Mini
in 8.86 GB, experimental). Commands take a model name (or -m NAME); without one they use the default model.

  formic list                   the models, which ones are on this machine, which one is the default
  formic pull formic-v1         download, verify and prepare a model (several names, or --all)
  formic use formic-v1          make it the default model
  formic serve                  OpenAI-compatible API on port 8000; a request naming another installed model switches to it
  formic chat                   talk to a model in the terminal (/model NAME switches model)
  formic run "your question"    one answer, then exit
  formic show formic-v1         details of a model: repository, sizes, paths, state
  formic rm formic-v1           delete a model (or only its cache: --cache-only)
  formic tune                   measure the fastest settings for this machine, once (5 to 20 minutes)
  formic bench                  writing and reading speed on this machine
  formic doctor                 check the machine: GPU, driver, disk, what to expect

Everything is stored under $FORMIC_HOME (default ~/.cache/formic; %LOCALAPPDATA%\\formic on Windows).
"""
import argparse, json, os, re, socket, sys, time

from . import __version__, store
from .host import Loaded, ModelHost, load_model, summary_lines, gpus, use_gpu, check_cpu, ctx_for, placement_text, reading_text
from .store import Console, StoreError, fmt_time

EFFORTS = ["off", "low", "medium", "high", "xhigh"]


# ------------------------------------------------------------------------------------------------ arguments
def _model_args(p, positional=False):
    if positional: p.add_argument("name", nargs="?", default=None, metavar="MODEL", help="model name (formic-v2-flash, formic-v1, formic-v1.5), "
                                  "Hugging Face repository or package directory (default: the default model, see `formic use`)")
    p.add_argument("-m", "--model", default=None, help="model name, Hugging Face repository (org/name) or package directory (default: the default model)")
    p.add_argument("--cache-dir", default=None, help="where the execution cache of the model is kept (default: beside the model, under $FORMIC_HOME)")
    p.add_argument("--offline", action="store_true", help="never download: fail if the model is not on this machine")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (default: the CPUs this process may use)")


def _engine_args(p):
    p.add_argument("--ctx", default="auto", help="context size in tokens (65536 or 64k). auto (default): Formic V2 Flash takes the largest context that "
                   "keeps every expert on the GPU, at least 32,768 (8,192 on a card under 11 GB); Formic V1.5 takes 131,072 on an RTX 30 or later (the room is only used as the conversation grows), else 16,384, like Formic V1")
    p.add_argument("--cpu", action="store_true", help="run on the CPU (works everywhere, very slow)")
    p.add_argument("--gpu", type=int, default=None, metavar="N", help="index of the NVIDIA GPU to use (default: the first one)")
    p.add_argument("--exact-read", action="store_true", help="Formic V2 Flash: read prompts with the exact products, bit-identical to the reference "
                   "(slower). By default prompts are read on the Tensor Cores, as every inference engine does: very close, not bit-identical")
    p.add_argument("--fast-read", action="store_true", help=argparse.SUPPRESS)   # the default since 0.5: kept so that old command lines still work
    p.add_argument("--no-mtp", action="store_true", help="turn off the draft tokens of the MTP block (slower; same output)")
    p.add_argument("--drafter", nargs="?", const="auto", default=None, metavar="DIR", help="Formic V2 Flash: draft with a DFlash2 drafter (up to 7 "
                   "tokens per pass instead of the MTP block; same answers; experimental, slower than the MTP block on the cards measured so far). Alone: the "
                   "one `formic pull --drafter` downloaded; or its directory")
    p.add_argument("--vram-gb", type=float, default=0.0, help="VRAM the weights may use (default: what is free)")
    p.add_argument("--plan", default="auto", help=argparse.SUPPRESS)
    p.add_argument("--side-ctx", default="auto", help=argparse.SUPPRESS)
    p.add_argument("--experts", default=None, metavar="N|auto", help="Formic V2 Flash: experts per token. auto (default): 12 when the card holds every expert "
                   "(better answers for 1 to 3 %% of speed), else the model's 8")
    p.add_argument("--parallel", default=None, metavar="N|auto|off", help="Formic V2 Flash (serve): requests answered at the same time, each in "
                   "its own conversation. auto (default): as many as --slots when every expert fits on the card, else as many as keep --min-speed each; "
                   "N: at most N; off: one at a time")
    p.add_argument("--min-speed", type=float, default=None, metavar="TOK/S", help="Formic V2 Flash (serve), on a card that does not hold every expert: "
                   "another answer starts being written only while the others keep at least this speed each; it waits its turn otherwise (default: 25)")
    p.add_argument("--slots", type=int, default=None, metavar="N", help="Formic V2 Flash (serve): conversations kept on the GPU at once: "
                   "the main one and N - 1 smaller ones (default: 2). Others wait in host memory, see --park-gb")
    p.add_argument("--slot-ctx", type=int, default=None, metavar="TOKENS", help="Formic V2 Flash (serve): context of each extra conversation "
                   "on the GPU (default: a fraction of the free VRAM, at most 32,768)")
    p.add_argument("--park-gb", type=float, default=None, help="Formic V2 Flash (serve): host memory for the conversations waiting for "
                   "a place on the GPU, kept whole so that they are not read again (default: part of the free memory; 0: off)")
    p.add_argument("--park-dir", default=None, metavar="DIR", help="Formic V2 Flash (serve): directory where waiting conversations go "
                   "when --park-gb is full (default: beside the n-gram table when FORMIC_Q4_PLE_TABLE puts it on a fast disk, else none: "
                   "they are forgotten and read again when they come back)")
    p.add_argument("--think-guard", default=None, choices=["on", "off"], help="Formic V2 Flash: keep a reasoning from going in circles or up to the limit "
                   "without an answer; a healthy reasoning is not changed (default: on)")
    p.add_argument("--think-budget", type=int, default=None, metavar="TOKENS", help="Formic V2 Flash: longest reasoning, then the answer is written "
                   "(0: no limit; default: 16384 for a request with tools, else none; a request can set its own with thinking_budget)")
    p.add_argument("--test-layers", type=int, default=None, help=argparse.SUPPRESS)          # tests only: truncated graph (V2 Flash)
    p.add_argument("-v", "--verbose", action="store_true", help="show the engine's own log (placement, kernels, context)")


def _gen_args(p):
    p.add_argument("--max-tokens", type=int, default=None, help="longest answer, reasoning included (default: up to the end of the context)")
    p.add_argument("--effort", default=None, choices=EFFORTS, help="reasoning effort (default: the model's; off: no reasoning phase)")
    p.add_argument("--temperature", type=float, default=None, help="default: the model's"); p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None); p.add_argument("--seed", type=int, default=None)
    p.add_argument("--greedy", action="store_true", help="always the most likely token (deterministic)")
    p.add_argument("--system", default=None, help="system message")
    p.add_argument("--image", action="append", default=[], help="image file sent with the (first) message; can be repeated")
    p.add_argument("--file", action="append", default=[], help="document sent with the (first) message: PDF, .docx, text; can be repeated")
    p.add_argument("--hide-thinking", action="store_true", help="do not print the reasoning")


def _spec(a):
    return getattr(a, "name", None) or getattr(a, "model", None)


class _Log:
    """The engine's own lines: printed with --verbose, kept otherwise (shown if the load fails). file: also written there, with
    the time (formic serve): five files of 4 MB at most, the oldest is dropped. Never what was asked nor answered."""
    def __init__(self, verbose, file=None):
        self.verbose = verbose; self.lines = []; self.file = None; self.path = None
        if not file: return
        import logging, logging.handlers
        class Quiet(logging.handlers.RotatingFileHandler):
            def handleError(self, record): pass                   # (a full disk, a file held by another program: the server goes on)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True); h = Quiet(file, maxBytes=4_000_000, backupCount=4, encoding="utf-8")
        except OSError as ex: print(f"[log] {file} cannot be written: {ex}", file=sys.stderr); return
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s")); self.file = logging.Logger("formic.serve"); self.file.addHandler(h); self.path = file
    def note(self, s):
        """to the file only"""
        if self.file is not None: self.file.info("%s", str(s).strip()[:2000])
    def __call__(self, s):
        self.lines.append(str(s)); del self.lines[:-2000]
        if self.verbose: print(s, file=sys.stderr, flush=True)
        self.note(s)
    def dump(self):
        if not self.verbose:
            for l in self.lines[-25:]: print("  | " + l[:300], file=sys.stderr)


def _load_failed(ex, log, what="The model could not be loaded"):
    print(f"\n{what}: {ex}", file=sys.stderr); log.dump()
    print("Run `formic doctor` to check the machine, or the same command with --verbose for the full log.", file=sys.stderr)
    return 1


def _load(a, con, log, spec=None):
    """ensure (download + prepare when needed) and load the model of the command line"""
    model = store.ensure(spec if spec is not None else _spec(a), con, cache_dir=getattr(a, "cache_dir", None), threads=a.threads, offline=getattr(a, "offline", False))
    return load_model(model, a, con, log)


# ------------------------------------------------------------------------------------------------ serve
def cmd_serve(a):
    con = Console(); a.group = True                        # (several requests answered at once, formic/api/q4_multi.py: --parallel off for one at a time)
    try:                                                   # the port first: nobody wants to learn it is taken after the load
        s = socket.socket(socket.AF_INET6 if ":" in a.host else socket.AF_INET); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((a.host, a.port)); s.close()
    except OSError as ex:
        raise StoreError(f"cannot listen on {a.host}:{a.port} ({ex.strerror or ex}): another program uses this port? Try --port {a.port + 1}") from None
    key = a.api_key or os.environ.get("FORMIC_API_KEY") or None
    where = a.log_file or os.path.join(store.home(), "logs", f"serve-{a.port}.log"); log = _Log(a.verbose, None if where.lower() == "off" else where)
    from . import __version__
    log.note(f"[start] formic {__version__}, port {a.port}, " + " ".join(f"{k}={getattr(a, k)}" for k in ("ctx", "slots", "parallel", "min_speed", "park_gb", "park_dir", "experts", "think_guard") if getattr(a, k, None) not in (None, "")))
    if a.host not in ("127.0.0.1", "localhost", "::1") and not key:
        con.say(f"Warning: listening on {a.host} without an API key: anyone who reaches this port can use the model. Add --api-key <key>.")
    if a.tune: con.say("This machine is tuned before serving if it has no profile yet (Formic V2 Flash; 5 to 20 minutes, once).")
    try: first = _load(a, con, log)
    except StoreError: raise
    except Exception as ex: return _load_failed(ex, log)
    if a.model_id: first.model.info["served_as"] = a.model_id
    from .server import serve
    host = ModelHost(a, con, log, first, switch=not a.no_switch)
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}/v1"

    def ready():
        cur = host.current
        lines = [f"\n{cur.model.title} is ready (loaded in {fmt_time(cur.summary['load_seconds'])})"] + summary_lines(cur)
        lines += [f"  API       {url}   (OpenAI-compatible; model name: {cur.served_as})",
                  f"  API key   {'required (Authorization: Bearer <key>)' if key else 'none'}"]
        others = [m.served_as for m in store.ready_models() if m.name != cur.name and m.served_as != cur.served_as]
        if a.no_switch: lines.append("  models    this one only (--no-switch)")
        elif others: lines.append(f"  models    also ready: {', '.join(others)} (a request naming one switches to it, about a minute)")
        lines += ["", "Try it from another terminal:",
                  f"  curl {url}/chat/completions -H \"Content-Type: application/json\" " + ("-H \"Authorization: Bearer $FORMIC_API_KEY\" " if key else "")
                  + "-d '{\"model\": \"" + cur.served_as + "\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello!\"}]}'", ""]
        if not cur.summary.get("tuned", True) and a.test_layers is None:
            lines.append("Tip: `formic tune` measures the fastest settings for this machine once (5 to 20 minutes, a few percent faster).")
        elif cur.summary.get("profile_note"): lines.append("Tip: " + cur.summary["profile_note"] + ".")
        if log.path: lines.append(f"Speeds and errors are kept in {log.path} (--log-file off: no file).")
        lines.append("Press Ctrl+C to stop."); log.note(f"[ready] {cur.model.title}, loaded in {fmt_time(cur.summary['load_seconds'])}")
        con.say("\n".join(lines))
    srv = argparse.Namespace(host=a.host, port=a.port, api_key=key, stats_file=a.stats_file, keepalive=a.keepalive, lang="en",
                             request_log=not a.quiet, access_log=a.verbose, on_ready=ready, note=log.note)
    return serve(srv, host=host)


# ------------------------------------------------------------------------------------------------ chat / run
def _style():
    on = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    if on and sys.platform == "win32": os.system("")       # turns on ANSI sequences in the Windows console
    return ("\x1b[2m", "\x1b[0m") if on else ("", "")


def _content(a, text):
    if not (a.image or a.file): return text
    for p in list(a.image) + list(a.file):
        if not os.path.isfile(p): raise StoreError(f"file not found: {p}")
    parts = [{"type": "image_url", "image_url": {"url": os.path.abspath(p)}} for p in a.image]
    parts += [{"type": "file", "file": {"file_data": os.path.abspath(p), "filename": os.path.basename(p)}} for p in a.file]
    return parts + [{"type": "text", "text": text}]


def _request(a, ld, messages, max_tokens=None):
    from .api import Request, Sampling
    smp = Sampling(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, seed=a.seed, greedy=True if a.greedy else None)
    if max_tokens is None:                                 # V2 Flash writes up to the end of the context; V1 / V1.5 need a number
        max_tokens = a.max_tokens or ((1 << 30) if ld.model.family == "q4" else min(8192, max(256, ld.summary["ctx"] // 2)))
    return Request(messages=messages, max_tokens=int(max_tokens), sampling=smp, reasoning=a.effort)


def _answer(a, ld, messages):
    """Stream one assistant turn to the terminal. Returns (final event data). Ctrl+C stops the answer."""
    dim, off = _style(); cur = {"kind": None}

    def show(kind, val):
        if kind == "reasoning" and a.hide_thinking: return
        if kind != cur["kind"]:
            if cur["kind"] == "reasoning": sys.stdout.write(off + "\n\n")
            if kind == "reasoning": sys.stdout.write(dim + "[thinking] ")
            cur["kind"] = kind
        sys.stdout.write(val); sys.stdout.flush()
    req = _request(a, ld, messages)
    for attempt in range(2):
        st = ld.api.submit(req)
        try:
            for ev in st:
                if ev.kind == "text": show(ev.channel, ev.text)
                elif ev.kind == "tool_call": show("content", "\n[tool call] " + json.dumps({k: ev.data.get(k) for k in ("name", "arguments")}, ensure_ascii=False))
        except KeyboardInterrupt:
            st.cancel()
            for _ in st: pass
            sys.stdout.write(off + "\n(answer stopped)\n"); sys.stdout.flush()
            return st.final.data if st.final is not None and st.final.kind == "done" else None
        fin = st.final
        if fin.kind == "error":
            msg = fin.data.get("message", "error"); m = re.search(r"prompt \((\d+) tokens\)", msg)
            if attempt == 0 and m and not a.max_tokens:            # V1 / V1.5 refuse prompt + max_tokens beyond the context: ask for what is left
                room = ld.summary["ctx"] - int(m.group(1)) - 2
                if room >= 32: req = _request(a, ld, messages, max_tokens=room); continue
                raise StoreError(f"the conversation ({m.group(1)} tokens) fills the context ({ld.summary['ctx']:,} tokens): start again with /reset, or use a larger --ctx")
            raise StoreError(msg)
        break
    if cur["kind"] == "reasoning": sys.stdout.write(off)
    sys.stdout.write(off + "\n"); sys.stdout.flush()
    return fin.data


def _tail(d):
    st = d.get("stats") or {}; u = d.get("usage") or {}
    x = f"[{u.get('completion_tokens', 0):,} tokens at {st.get('decode_tok_s') or 0:.1f} tok/s; prompt {u.get('prompt_tokens', 0):,} tokens read in {st.get('prefill_s') or 0:.1f} s"
    return x + f"; finish: {d.get('finish')}]"


def cmd_run(a):
    con = Console(); log = _Log(a.verbose)
    text = a.prompt if a.prompt is not None else (sys.stdin.read() if not sys.stdin.isatty() else None)
    if not text or not text.strip(): raise StoreError('give a prompt: formic run "your question"  (or pipe it on standard input)')
    try: ld = _load(a, con, log)
    except StoreError: raise
    except Exception as ex: return _load_failed(ex, log)
    try:
        msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": _content(a, text)}]
        d = _answer(a, ld, msgs)
        if d and not a.quiet: print(_tail(d), file=sys.stderr)
    finally:
        ld.close()
    return 0


CHAT_HELP = """Commands: /model NAME (switch model), /models (the models on this machine), /reset (new conversation), /help, /quit.
Ctrl+C stops an answer."""


def cmd_chat(a):
    con = Console(); log = _Log(a.verbose)
    try: ld = _load(a, con, log)
    except StoreError: raise
    except Exception as ex: return _load_failed(ex, log)
    con.say(f"{ld.model.title} ({ld.served_as}) -- context {ld.summary['ctx']:,} tokens.\n{CHAT_HELP}")
    base = [{"role": "system", "content": a.system}] if a.system else []; msgs = list(base); first = True
    try:
        while True:
            try: q = input("\n> ")
            except (EOFError, KeyboardInterrupt): print(); break
            q = q.strip()
            if not q: continue
            if q in ("/quit", "/exit", "/q", "/bye"): break
            if q in ("/help", "/?"): print(CHAT_HELP); continue
            if q == "/reset": msgs = list(base); first = True; ld.api.reset("default"); print("(new conversation)"); continue
            if q == "/models": _print_models(con, current=ld.name); continue
            if q.startswith("/model"):
                name = q[len("/model"):].strip()
                if not name: print(f"current model: {ld.served_as}. Switch with /model NAME (see /models)."); continue
                try:
                    target = store.resolve(name)
                    if target.name == ld.name: print(f"{ld.served_as} is already loaded"); continue
                    if not target.ready():
                        size = target.info.get("download_gb", 0)
                        if input(f"{target.name} is not on this machine. Download and prepare it now ({size:.1f} GB)? [y/N] ").strip().lower() not in ("y", "yes"):
                            continue
                    ld.close()
                    ld = _load(a, con, log, spec=name)
                    msgs = list(base); first = True
                    con.say(f"{ld.model.title} ({ld.served_as}) -- context {ld.summary['ctx']:,} tokens. New conversation.")
                except StoreError as ex:
                    print(f"formic: {ex}", file=sys.stderr)
                except Exception as ex:
                    _load_failed(ex, log); print("The previous model was unloaded: /model NAME to load one, /quit to leave.", file=sys.stderr)
                continue
            if q.startswith("/"): print(f"unknown command {q.split()[0]}. {CHAT_HELP}"); continue
            msgs.append({"role": "user", "content": _content(a, q) if first else q}); first = False
            try:
                d = _answer(a, ld, msgs)
            except StoreError as ex:
                print(f"formic: {ex}", file=sys.stderr); msgs.pop(); continue
            if d is None: msgs.pop(); ld.api.reset("default"); continue
            m = {"role": "assistant", "content": d.get("text") or ""}
            if d.get("reasoning"): m["reasoning_content"] = d["reasoning"]
            if d.get("tool_calls"): m["tool_calls"] = [{"id": c.get("id"), "type": "function", "function": {"name": c.get("name"), "arguments": json.dumps(c.get("arguments"))}} for c in d["tool_calls"]]
            msgs.append(m); print(_tail(d), file=sys.stderr)
    finally:
        ld.close()
    return 0


# ------------------------------------------------------------------------------------------------ store commands
def _status(m):
    if m.ready(): return "ready"
    if m.downloaded() and (m.local or m.state().get("package_ready")): return "not prepared"
    if os.path.isdir(os.path.dirname(m.package)) and not m.local: return "incomplete"
    return "not installed"


def _size(m):
    st = m.state()
    if st.get("package_bytes"): return (st.get("package_bytes", 0) + st.get("cache_bytes", 0)) / 1e9
    return m.info.get("download_gb", 0)


def _print_models(con, current=None):
    default = store.canonical(store.default_model()) or store.default_model()
    rows = [(n, store.resolve(n)) for n in store.REGISTRY]
    rows += [(n, m) for n, m in store.installed() if n not in store.REGISTRY]
    print(f"    {'MODEL':<18}{'STATUS':<15}{'SIZE':>9}   DESCRIPTION")
    for n, m in rows:
        mark = "*" if n == default else " "
        if current and n == current: mark = ">" if n != default else "*>"
        print(f" {mark:<2} {n:<18}{_status(m):<15}{_size(m):>6.1f} GB   {m.info.get('summary', m.title)}")
    print(f"\n* default model (change it with `formic use <model>`)" + ("; > loaded" if current else "")
          + "\nSIZE: on disk when installed (package + cache), else the download.")


def cmd_list(a):
    print(f"Formic home: {store.home()}  ({store.free_bytes(store.home()) / 1e9:.0f} GB free)\n")
    _print_models(Console())
    if not any(m.ready() for _, m in store.installed()):
        print("\nNo model is ready yet: `formic pull <model>` downloads one (or `formic serve` downloads the default model).")
    return 0


def cmd_use(a):
    model = store.resolve(a.name)
    if model.local: raise StoreError("the default model is a model name (see `formic list`), not a directory: use -m <directory> on each command")
    store.save_config(default_model=model.name)
    print(f"default model: {model.name} ({model.title})")
    if not model.ready():
        print(f"It is not on this machine yet: `formic pull {model.name}` downloads it ({model.info.get('download_gb', 0):.1f} GB), "
              f"or the next `formic serve` / `formic chat` will.")
    return 0


def cmd_show(a):
    m = store.resolve(_spec(a), a.cache_dir); st = m.state(); i = m.info
    print(f"{m.title}  ({m.name})" + ("  [experimental]" if i.get("experimental") else ""))
    print(f"  {i.get('summary', '')}")
    rows = [("status", _status(m)), ("base model", i.get("base", "?")), ("served as", m.served_as),
            ("repository", "local directory" if m.local else f"https://huggingface.co/{i.get('repo')}"),
            ("download", f"{i.get('download_gb', 0):.1f} GB"), ("package", m.package), ("cache", m.cache)]
    if st.get("package_bytes"): rows.append(("on disk", f"{st['package_bytes'] / 1e9:.1f} GB package + {st.get('cache_bytes', 0) / 1e9:.1f} GB cache"))
    if st.get("downloaded"): rows.append(("downloaded", st["downloaded"]))
    if st.get("prepared"): rows.append(("prepared", f"{st['prepared']} ({fmt_time(st.get('prepare_seconds', 0))})"))
    if i.get("drafter"): rows.append(("drafter", f"downloaded ({m.drafter_dir})" if m.has_drafter() else f"not downloaded (formic pull {m.name} --drafter)"))
    rows.append(("default", "yes" if m.name == (store.canonical(store.default_model()) or "") else "no"))
    for k, v in rows: print(f"  {k:<11} {v}")
    return 0


def cmd_pull(a):
    con = Console()
    names = list(store.REGISTRY) if a.all else (a.names or [a.model or store.default_model()])
    for n in names:
        model = store.resolve(n, a.cache_dir)
        if model.local: con.say(f"{model.package} is a local package: nothing to download"); continue
        store.pull(model, con, force=a.force)
        if getattr(a, "drafter", False):
            if model.info.get("drafter"): store.pull_drafter(model, con, force=a.force)
            else: con.say(f"  {model.name} has no drafter: --drafter ignored")
        if not a.no_prepare: store.prepare(model, con, threads=a.threads)
        con.say(f"{model.name} is ready: formic serve" + ("" if model.name == (store.canonical(store.default_model()) or "") else f" {model.name}  (or `formic use {model.name}`)"))
    return 0


def cmd_prepare(a):
    con = Console(); model = store.resolve(_spec(a), a.cache_dir)
    if not model.downloaded(): raise StoreError(f"{model.name} is not downloaded yet: formic pull {model.name}")
    store.prepare(model, con, threads=a.threads, rebuild=a.rebuild); return 0


def cmd_rm(a):
    if not _spec(a): raise StoreError("name the model to remove: formic rm <model> (see `formic list`)")
    model = store.resolve(_spec(a), a.cache_dir)
    target = model.cache if a.cache_only else os.path.dirname(model.package)
    if not os.path.isdir(target): print(f"nothing to remove: {target} does not exist"); return 0
    if not a.yes:
        if not sys.stdin.isatty(): raise StoreError("add --yes to confirm the removal")
        if input(f"Delete {target} ({store.dir_bytes(target) / 1e9:.1f} GB)? [y/N] ").strip().lower() not in ("y", "yes"): print("kept"); return 0
    print(f"removed {target}: {store.remove(model, a.cache_only) / 1e9:.1f} GB freed")
    if not a.cache_only and model.name == (store.canonical(store.default_model()) or ""):
        print(f"{model.name} was the default model: `formic use <model>` chooses another one (otherwise the next `formic serve` downloads it again).")
    return 0


# ------------------------------------------------------------------------------------------------ tune / bench
def cmd_tune(a):
    con = Console(); log = _Log(a.verbose)
    model = store.ensure(_spec(a), con, cache_dir=a.cache_dir, threads=a.threads, offline=a.offline)
    if a.cpu or not gpus(): raise StoreError("tuning concerns the GPU engine: " + ("no Metal GPU found (engine core built without its Metal backend?)" if sys.platform == "darwin"
                                                                                 else "no NVIDIA GPU found") + " (or --cpu given)")
    if model.family == "q4": return _tune_q4(a, model, con, log)
    try: ld = load_model(model, a, con, log)
    except Exception as ex: return _load_failed(ex, log)
    try:
        con.say(f"Tuning {ld.summary['device']} for {model.name}: each option is measured and kept only if it is faster and gives the same tokens "
                f"(a few minutes)...")
        prof = ld.api.tune(log=lambda s: print(s, flush=True)) or {}
        v = prof.get("verdict") or {}; best = v.get("chosen") or "the defaults"
        con.say(f"Done: kept {best!r}" + (f" ({v['status']}, {v.get('chosen_repeat_tok_s', 0):.1f} tok/s)" if v.get("status") else "")
                + ". The profile is applied automatically from now on.")
    finally:
        ld.close()
    return 0


def _tune_q4(a, model, con, log):
    from .q4.engine import Q4Engine
    check_cpu(); use_gpu(a, con, model); os.environ.setdefault("FORMIC_FX_CACHE", "0" if sys.platform == "win32" else "1"); os.environ["FORMIC_Q4_READ_TC"] = "0" if getattr(a, "exact_read", False) else "1"
    ctx, floor = ctx_for(a, model, True)

    def engine(profile):
        con.say(f"Loading {model.name} on the GPU (about a minute)...")
        return Q4Engine(model.package, model.cache, gpu=True, plan=a.plan, threads=a.threads, ctx=ctx, min_ctx=floor, mtp=not a.no_mtp,
                        layers=a.test_layers, vram_gb=a.vram_gb, profile=profile, log=log)
    try: e = engine("off" if a.force else "auto")              # measured from the defaults, never from an older profile
    except Exception as ex: return _load_failed(ex, log)
    prof = None
    try:
        if e.profile:
            from .q4.tune import profile_note
            note = profile_note(e.profile)
            con.say(f"This machine already has a profile ({e.profile.get('date')}): MTP depth {e.profile.get('depth')}. " + (note[0].upper() + note[1:] + "." if note else "Use --force to measure again.")); return 0
        con.say(f"Tuning {e.device}: every candidate setting is measured and checked to give the same tokens ({'5 to 10' if a.quick else '10 to 25'} minutes)...")
        prof = e.auto_tune(quick=a.quick, log=lambda s: print(s, flush=True), force=True)
    finally:
        e.close()
    if prof and sys.platform == "darwin" and not getattr(a, "exact_read", False) and not a.test_layers and prof.get("space") == "metal":
        # Mac: the paths of the fast reading, one process each (the Metal backend picks its path once per process), each checked
        # against the exact reading; what is kept goes to the profile just written (reading_env, applied at load)
        from .q4 import tune as qt, tune_read as tr
        print(f"5. fast prompt reading: {'the default checked' if a.quick else 'the paths of this Mac in turn'} against the exact reading (one load each)", flush=True)
        rd = tr.tune_reading(model.package, model.cache, log=lambda s: print(s, flush=True), quick=a.quick)
        prof["reading_env"] = rd.get("env") or {}; prof["reading_check"] = {k: v for k, v in rd.items() if k != "env"}
        try: qt.write_profile(prof, prof["machine"])
        except Exception as ex: print(f"  profile not updated: {ex}", flush=True)
    if prof: con.say("Done. The profile is applied automatically from now on (`formic serve`, `chat`, `run`).")
    return 0


# what `formic bench` writes: five subjects, because the speed depends on the text (the drafts of the MTP block are accepted more
# often in code than in a story, and experts cached from host memory follow the subject)
BENCH_SUBJECTS = (("explanation", "Explain in about 300 words how a hash table handles collisions, with one short example."),
                  ("code", "Write a Python function `dijkstra(graph, source)` with a binary heap, then a unit test."),
                  ("reasoning", "A train leaves at 8:15 at 96 km/h; a second one leaves the same place at 9:05 at 132 km/h. When does the second one catch up with the first? Show the calculation."),
                  ("story", "Write a short story (about 200 words) about an abandoned lighthouse on the Atlantic coast."),
                  ("table", "List the 20 largest cities of France with their region, as a Markdown table."))
BENCH_QUESTIONS = ("Say in about 200 words what the text above is for.", "Choose one function of the text above and explain step by step what it does.")
BENCH_LEVELS = (8192, 32768, 65536, 98304, 131072, 196608, 262144)


def _bench_text(chars, skip=0):
    """`chars` characters of real, varied text: the Python sources of this package, from the character `skip`"""
    root = os.path.dirname(os.path.abspath(__file__)); parts = []; n = 0
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            if not f.endswith(".py"): continue
            try: t = open(os.path.join(dp, f), encoding="utf-8").read()
            except (OSError, UnicodeDecodeError): continue
            parts.append(t); n += len(t)
    s = "\n".join(parts) or "text "; k = skip % len(s)
    while len(s) - k < chars: s += s
    return s[k:k + chars]


def cmd_bench(a):
    """Speeds as `formic serve` gives them, through the same API engine: answers on five subjects, a long prompt of real text, and
    with --long the speeds as one conversation fills the context."""
    import statistics
    from .api import Request, Sampling
    con = Console(); log = _Log(a.verbose)
    try: ld = _load(a, con, log)
    except StoreError: raise
    except Exception as ex: return _load_failed(ex, log)
    try:
        ctx = ld.summary["ctx"]; api = ld.api; cpu = str(ld.summary["device"]).lower() == "cpu"
        tokens = min(a.tokens or (96 if cpu else 256), ctx // 2); rounds = a.rounds or (1 if cpu else 2)

        def ask(text, max_tokens, seed, fresh=True):
            if fresh: api.reset("default")
            return api.generate(Request(messages=[{"role": "user", "content": text}], max_tokens=max_tokens, sampling=Sampling(seed=seed))).data["stats"]
        speed = lambda st: float(st.get("decode_tok_s") or 0.0)
        reading = lambda st: st["prefill_tokens"] / st["prefill_s"] if st.get("prefill_s") else 0.0
        con.say(f"Measuring {ld.served_as} on {ld.summary['device']} (context {ctx:,} tokens)...")
        ask(BENCH_SUBJECTS[0][1], 24, 1)                                            # warm-up: kernels, caches
        by = {name: [] for name, _ in BENCH_SUBJECTS}
        for r in range(rounds):
            for name, q in BENCH_SUBJECTS: by[name].append(speed(ask(q, tokens, 10 + r)))
        runs = [v for vs in by.values() for v in vs]; w = statistics.median(runs)
        # the reading: about 8 000 tokens of code (1 000 on a CPU). The first long prompt after the load also makes the buffers and
        # kernels of the reading (an Apple M5 Max read 12 000 tokens at 1 800 tokens/s the first time, 3 100 the next): a first
        # one with another text, so nothing is reused
        want = min(1000 if cpu else 8192, ctx // 2); per_tok = 3.0
        st = ask(_bench_text(int((want if not cpu else 200) * per_tok), skip=400000), 1, 2); per_tok *= (want if not cpu else 200) / max(1, st["prompt_tokens"])
        st = ask(_bench_text(int(want * per_tok)), 1, 1); n = int(st["prefill_tokens"]); rd = reading(st)
        res = dict(model=ld.served_as, engine=__version__, device=ld.summary["device"], context=ctx, writing_tok_s=round(w, 1), writing_min=round(min(runs), 1), writing_max=round(max(runs), 1),
                   writing_by_subject={k: round(statistics.median(v), 1) for k, v in by.items()}, answers=len(runs), answer_tokens=tokens,
                   reading_tok_s=round(rd, 1), prompt_tokens=n, reading=ld.summary.get("reading") or "exact")
        print(f"\n  writing   {res['writing_tok_s']:.1f} tokens/s   (median of {len(runs)} answers of up to {tokens} tokens, from {res['writing_min']:.1f} to {res['writing_max']:.1f})")
        print("            " + ", ".join(f"{k} {v:.1f}" for k, v in res["writing_by_subject"].items()))
        print(f"  reading   {res['reading_tok_s']:.1f} tokens/s   (prompt of {n:,} tokens of code)", flush=True)
        if a.long:                                                                  # one conversation that grows: each level reads what it adds, then answers twice
            top = int(0.95 * ctx) - tokens - 128; levels = [v for v in BENCH_LEVELS if v < 0.9 * top] + [top]; res["fill"] = []
            per_tok *= want / max(1, n); api.reset("default")
            print("\n  tokens in the context   reading   writing   (tokens/s)")
            for v in levels:
                doc = _bench_text(int(v * per_tok)); sts = [ask(doc + "\n\n" + q, tokens, 20 + i, fresh=False) for i, q in enumerate(BENCH_QUESTIONS)]
                row = dict(tokens=int(sts[0]["prompt_tokens"]), read=int(sts[0]["prefill_tokens"]), reading_tok_s=round(reading(sts[0]), 1), writing_tok_s=[round(speed(x), 1) for x in sts]); res["fill"].append(row)
                per_tok *= v / max(1, row["tokens"])
                print(f"  {row['tokens']:>21,}   {row['reading_tok_s']:>7.0f}   {' and '.join(f'{x:.1f}' for x in row['writing_tok_s'])}", flush=True)
        elif not cpu: print("  (`formic bench --long` gives the speeds as the context fills up)")
        if a.json: json.dump(res, open(a.json, "w", encoding="utf-8"), indent=1); print(f"  written to {a.json}")
    finally:
        ld.close()
    return 0


# ------------------------------------------------------------------------------------------------ doctor
def tensor_cores(name):
    """An NVIDIA card that has them: the RTX ones and the T4 (sm_75), every later one. The GTX 16 and T400 to T1200 are of the same generation without them."""
    import re
    return not re.search(r"GTX|GT \d|MX\d|\bT\d{3,4}\b|\bP\d{3,4}\b", name)


def cmd_doctor(a):
    import ctypes, ctypes.util, platform
    from . import planner
    ok = True

    def line(name, good, text, hint=None):
        nonlocal ok
        mark = "ok  " if good else ("warn" if good is None else "FAIL")
        if good is False: ok = False
        print(f"  [{mark}] {name:<12} {text}")
        if hint and not good: print(f"         {'':<12} -> {hint}")
    print(f"formic {__version__}  (Python {sys.version.split()[0]}, {platform.platform()})\n")
    c = planner.cpu_info(); tot, av = planner.memory(); cpus = planner.usable_cpus()
    if sys.platform.startswith("linux"):                       # the model name, not the architecture platform.processor() gives
        try: c["name"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        except (OSError, StopIteration): pass
    pe = ""
    if sys.platform == "darwin":                               # Apple Silicon: performance and efficiency cores (the CPU share of a plan uses the first)
        try:
            import subprocess
            sv = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip()
            lv = [(int(sv(f"hw.perflevel{i}.physicalcpu") or 0), sv(f"hw.perflevel{i}.name") or f"level {i}") for i in range(int(sv("hw.nperflevels") or 0))]
            if lv: pe = " (" + " + ".join(f"{n} {nm}" for n, nm in lv) + " cores)"    # (names as macOS gives them: Super / Performance / Efficiency)
        except Exception:
            pass
    line("CPU", bool(c.get("avx2") or c.get("arm64")), f"{c.get('name') or '?'} -- {cpus} usable threads{pe}" + ("" if c.get("avx2") or c.get("arm64") else " -- no AVX2"),
         "the engine needs an x86-64 CPU with AVX2 and FMA")
    line("Memory", True if tot >= 30e9 else None, f"{tot / 1e9:.0f} GB ({av / 1e9:.0f} GB available)",
         "32 GB or more is recommended: with less, part of the model is read from disk while it runs")
    g = gpus()
    if g:
        for i, x in enumerate(g):
            v = x["vram_total_mib"] / 1024
            fits = [n for n, need in (("formic-v2-flash", 23), ("formic-muse-1.5", 19), ("formic-v1", 15), ("formic-muse-1.5-mini", 11), ("formic-v1.5", 11)) if v >= need]
            text = f"{x['name']}, {v:.0f} GB, driver {x['driver']} -- " + (f"full speed for {', '.join(fits)}" if fits else "part of the model stays in the memory of the computer: slower")
            if x.get("gpu_cores"): text = f"{x['name']}, {x['gpu_cores']} GPU cores, {x['vram_total_mib'] * 2 ** 20 / 1e9:.0f} GB of unified memory for the GPU, {x['driver']} -- " + (f"every expert on the GPU for {', '.join(fits)}" if fits else "part of the experts in a more compact format or off the GPU")
            if sys.platform != "darwin" and not tensor_cores(x["name"]): text += "; no Tensor Cores: prompts are read slowly, and Formic Muse does not run"
            line(f"GPU {i}", True if v >= 23 else None, text)
    else:
        line("GPU", None, "no Metal GPU found (engine core built without its Metal backend?)" if sys.platform == "darwin" else "no NVIDIA GPU found (no CUDA driver, or no card)",
             "the engine then runs on the CPU, very slowly")
    if sys.platform == "darwin" and g:                       # Apple Silicon: what the Metal backend sees, and its self-tests
        try:
            from . import metal
            mc = metal.machine(); stt = metal.selftest()
            if mc:
                line("Metal", True, f"Apple GPU family {mc['apple_family']}{', Metal 4' if mc['metal4'] else ''}; {mc['gpu_working_set_gb']:.1f} GB of the "
                     f"{mc['memory_gb']:.1f} GB of memory usable by the GPU (recommendedMaxWorkingSetSize); macOS {mc['macos']}")
            if stt and "error" not in stt:
                mm = f"Metal 4 matmul2d {stt['matmul2d']}" + (f" ({stt['matmul2d_tflops']:.0f} TFLOP/s bf16)" if stt["matmul2d"] == "passed" else "")
                line("Matrix units", True if stt["simdgroup_matrices"] == "passed" else None,
                     f"self-tests against the CPU: simdgroup matrices {stt['simdgroup_matrices']}; {mm}; 8-bit products {'passed' if stt['int8_products'] else 'off'}",
                     "the prompts are then read by the engine's own kernels (slower); the writing does not use them")
            elif stt: line("Matrix units", None, stt["error"])
        except Exception as ex:
            line("Metal", None, f"Metal facts unavailable ({type(ex).__name__}: {ex})")
    drv = "nvcuda.dll" if sys.platform == "win32" else (ctypes.util.find_library("cuda") or "libcuda.so.1")
    try: ctypes.CDLL(drv); drv_ok = True
    except OSError: drv_ok = False
    if sys.platform != "darwin" and (g or drv_ok): line("CUDA driver", drv_ok, drv if drv_ok else f"{drv} cannot be loaded", "install or repair the NVIDIA driver")
    try:
        from . import native
        L = native.lib(); line("Engine core", True, f"{native._lib_path()} ({native.simd_name()}, {L.fm_version().decode()})")
        rtc = native.nvrtc_path(); rtc_ok = os.path.exists(rtc)
        if sys.platform != "darwin" and (g or drv_ok): line("NVRTC", rtc_ok, rtc if rtc_ok else "not found", "pip install nvidia-cuda-nvrtc-cu12")
    except Exception as ex:
        line("Engine core", False, str(ex), "reinstall formic-nest, or build the core from the sources (native/build.sh)")
    try:
        from . import oracle_v7
        oracle_v7.load(); line("Codec", True, oracle_v7.V7_CODEC)
    except Exception as ex:
        line("Codec", False, f"{type(ex).__name__}: {ex}", "needed once, to prepare a model; on Linux, installing gcc lets it build itself")
    try:
        import huggingface_hub; line("Download", True, f"huggingface_hub {huggingface_hub.__version__}" + (" (HF_TOKEN set)" if os.environ.get("HF_TOKEN") else ""))
    except ImportError:
        line("Download", False, "huggingface_hub is not installed", "pip install huggingface_hub")
    free = store.free_bytes(store.home()); dm = store.resolve(store.default_model())
    print(f"\nFormic home: {store.home()}  ({free / 1e9:.0f} GB free); default model: {dm.name}")
    rows = store.installed()
    for name, m in rows: print(f"  {m.name}: {_status(m)}")
    if not dm.ready():
        i = dm.info; need = i.get("package_gb", 25) + i.get("cache_gb", 52) + i.get("largest_archive_gb", i.get("package_gb", 25))
        line("Disk", free / 1e9 >= need, f"{dm.name} needs about {need:.0f} GB here ({i.get('package_gb', 0):.0f} GB package, up to {i.get('cache_gb', 0):.0f} GB cache, room to unpack)",
             "set FORMIC_HOME to a directory on a larger disk")
    print("\n" + ("Everything needed is in place: formic serve" if ok else "Fix the FAIL lines above, then run `formic doctor` again."))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ entry point
def build_parser():
    ap = argparse.ArgumentParser(prog="formic", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"formic {__version__}")
    sub = ap.add_subparsers(dest="cmd", metavar="command")
    p = sub.add_parser("serve", help="serve a model with an OpenAI-compatible API"); _model_args(p, True); _engine_args(p)
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this machine only; 0.0.0.0: the network, use --api-key)")
    p.add_argument("--port", type=int, default=8000); p.add_argument("--api-key", default=None, help="require 'Authorization: Bearer <key>' (default: $FORMIC_API_KEY; none: no authentication)")
    p.add_argument("--no-switch", action="store_true", help="serve this model only: refuse requests that name another model")
    p.add_argument("--model-id", default=None, help="name the loaded model is served as (default: its name, e.g. formic-v2-flash)")
    p.add_argument("--tune", action="store_true", help="Formic V2 Flash: tune this machine before serving if it has no profile yet (5 to 20 minutes, once)")
    p.add_argument("--stats-file", default=None, help="append one JSON line per request (tokens, times, speed)")
    p.add_argument("--log-file", default=None, metavar="FILE|off", help="speeds, waiting times and errors of the server, without what was asked or answered "
                   "(default: logs/serve-<port>.log in the Formic folder, 20 MB at most)")
    p.add_argument("--keepalive", type=float, default=10.0, help=argparse.SUPPRESS)
    p.add_argument("-q", "--quiet", action="store_true", help="no line per request"); p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("chat", help="talk to a model in the terminal"); _model_args(p, True); _engine_args(p); _gen_args(p); p.set_defaults(fn=cmd_chat)
    p = sub.add_parser("run", help="answer one prompt and exit"); p.add_argument("prompt", nargs="?", default=None); _model_args(p); _engine_args(p); _gen_args(p)
    p.add_argument("-q", "--quiet", action="store_true", help="only the answer (no speed line)"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("pull", help="download, verify and prepare models"); p.add_argument("names", nargs="*", metavar="MODEL", help="models to download (default: the default model)")
    p.add_argument("-m", "--model", default=None, help=argparse.SUPPRESS); p.add_argument("--all", action="store_true", help="every model of the catalog")
    p.add_argument("--cache-dir", default=None, help=argparse.SUPPRESS); p.add_argument("--threads", type=int, default=0, help="CPU threads for the preparation")
    p.add_argument("--force", action="store_true", help="download again"); p.add_argument("--no-prepare", action="store_true", help="download and verify only")
    p.add_argument("--drafter", action="store_true", help="Formic V2 Flash: also download its DFlash2 drafter (0.8 GB, Apache-2.0), used with --drafter")
    p.set_defaults(fn=cmd_pull)
    p = sub.add_parser("prepare", help="build the execution cache of a downloaded model"); _model_args(p, True); p.add_argument("--rebuild", action="store_true"); p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("list", aliases=["ls"], help="the models, installed or not, and the default one"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("use", help="choose the default model"); p.add_argument("name", metavar="MODEL"); p.set_defaults(fn=cmd_use)
    p = sub.add_parser("show", help="details of a model"); _model_args(p, True); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("rm", help="delete a model, or only its cache"); _model_args(p, True); p.add_argument("--cache-only", action="store_true")
    p.add_argument("-y", "--yes", action="store_true"); p.set_defaults(fn=cmd_rm)
    p = sub.add_parser("tune", help="measure the fastest settings for this machine"); _model_args(p, True); _engine_args(p)
    p.add_argument("--quick", action="store_true", help="fewer rounds (about half the time)"); p.add_argument("--force", action="store_true", help="measure again"); p.set_defaults(fn=cmd_tune)
    p = sub.add_parser("bench", help="writing and reading speed on this machine"); _model_args(p, True); _engine_args(p)
    p.add_argument("--tokens", type=int, default=0, help="longest answer (default: 256, 96 on a CPU)")
    p.add_argument("--rounds", type=int, default=0, help="answers per subject (default: 2, 1 on a CPU)")
    p.add_argument("--long", action="store_true", help="also measure as the context fills up (a few minutes with a large --ctx)"); p.add_argument("--json", default=None, help="write the result to this file")
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("doctor", help="check the machine"); p.set_defaults(fn=cmd_doctor)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for s in (sys.stdout, sys.stderr):                           # answers are UTF-8 whatever the console's code page
        try: s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError): pass
    ap = build_parser(); a = ap.parse_args(argv)
    if not getattr(a, "fn", None): ap.print_help(); return 0
    try:
        return a.fn(a) or 0
    except StoreError as ex:
        print(f"formic: {ex}", file=sys.stderr); return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr); return 130


if __name__ == "__main__":
    sys.exit(main())
