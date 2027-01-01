"""Machine tuning of Formic V2 (Qwen4): the engine measures, on the machine it runs on, the exact settings that make it the
fastest there, writes them in a profile, and applies the profile at every later load.

    python -m formic.q4.cli tune <paquet> <cache> [--quick] [--placement]
    Q4Engine(paquet, cache, gpu=True)                  -> applies profiles/q4_<machine>.json when it exists (profile="off" to skip)

What is searched (every value gives the same tokens, bit for bit; each candidate is checked against the reference signature
before it may be kept, and a candidate that changes one bit is rejected and reported):
  1. launch geometry of the GPU kernels (SPACE below): warps per block of the dense / grouped products and of the routed
     experts, grid caps, the fx8 / fw8 kernel of a single token, the hyper-connection kernel, CUDA graphs, the batch of
     loads of the DeltaNet kernel and the read-ahead of the F1XV kernel (these two are macros: the module is compiled again);
     the passes that read a prompt (Q4_PF_T tokens and more) have their own values;
  2. the MTP drafts verified per pass: fixed depths 0 .. 3 and adaptive ones (a further draft only while the joint
     probability of the drafts stays above a threshold), on several kinds of text, in sampled decoding (everyday use);
  3. with `placement`: the relative costs given to the planner of the experts (formic.q4.placement) when the experts do not
     all fit at fixed width -- each candidate is a new placement, so the model is loaded again for each of them.

Method (that of formic/api/tune.py, R3): interleaved rounds, score = median. A value that looks at least `min_gain` faster
than the current one is measured again against it (confirmation rounds, the two in turn); it replaces the current value only
if, over all the runs, its median is `min_gain` above AND its lower quartile is above the median of the current value -- a
difference inside the noise of the machine changes nothing. At the end the tuned settings are raced against the defaults,
separately for decoding and for prompt reading: a family of switches whose gain is not confirmed (< `confirm_gain`) goes back
to its defaults. A profile therefore never holds an unconfirmed change.

Environment variables keep the last word: a FORMIC_Q4_* variable set by the user is not overridden by the profile."""
import hashlib, json, os, platform, statistics, sys, time
import numpy as np

FORMAT = 2
SWITCH_ORDER = ["FORMIC_Q4_LIN_WARPS", "FORMIC_Q4_EXP_WARPS", "FORMIC_Q4_PF_LIN_WARPS", "FORMIC_Q4_PF_EXP_WARPS", "FORMIC_Q4_FW_MULT", "FORMIC_Q4_PF_FW_MULT",
                "FORMIC_Q4_DENSE_MULT", "FORMIC_Q4_LIN_TARGET", "FORMIC_Q4_FW8", "FORMIC_Q4_HCU_WARPS", "FORMIC_Q4_FUSE_HCU", "FORMIC_Q4_GRAPH",
                "FORMIC_Q4_GDN_BATCH", "FORMIC_Q4_FWV_RA", "FORMIC_Q4_READ_BLOCK", "FORMIC_Q4_READ_GROUP", "FORMIC_Q4_READ_WIDE", "FORMIC_Q4_READ_TC",
                "FORMIC_Q4_HCU_SPLIT", "FORMIC_Q4_READ_WX", "FORMIC_Q4_READ_ROWS",
                # Metal only (fm_q4_gpu_switches gives them on Apple GPUs): the decoding switches written for them, then the kernel variants
                "FORMIC_Q4_DEC_GROUP", "FORMIC_Q4_GDN_DEC_SPLIT", "FORMIC_Q4_T2AS3",
                "FORMIC_METAL_XB", "FORMIC_METAL_VK", "FORMIC_METAL_FW", "FORMIC_METAL_FWG", "FORMIC_METAL_FW6", "FORMIC_METAL_NOPF", "FORMIC_METAL_SEGX", "FORMIC_METAL_ROUTE"]
COMPILED = ("FORMIC_Q4_GDN_BATCH", "FORMIC_Q4_FWV_RA")             # macros of the kernel source


def depth_for(sms, off):
    """MTP drafts per pass, and the joint probability that keeps them going, for a card without a profile. sms: its multiprocessors; off: share of the
    expert uses that are off the card. Sampled writing measured by `formic tune` on six cards (tokens/s with 1 draft -> with the setting kept here):
    RTX 5090 (170) 195 -> 227, RTX 3090 (82) 124 -> 129 and 124 -> 137; no gain on RTX 3060 (28); RTX 3080 10 GB (68) and 3060 Ti 8 GB (38), experts
    partly in host memory: 45 -> 42 and 44 -> 44, 1 draft kept"""
    return (1, 0.0) if off >= 0.005 or sms < 60 else (3, 0.5) if sms >= 120 else (3, 0.75)


def compiled(name):
    """a switch that is a macro of the kernel source: one compilation of the module per value (the Metal kernel variants too)"""
    return name in COMPILED or name.startswith("FORMIC_METAL_")
# A numerical mode, not a setting: the reading of the prompts on the Tensor Cores (not bit-identical) or with the exact
# products is the operator's choice (--read-exact). Never explored, never written in a profile, never applied from one.
MODES = ("FORMIC_Q4_READ_TC",)
# Under the Tensor-Core reading, the settings explored are those that keep its bits (blocks of 64 rows and more, dense launches
# of 16 rows and more); the others belong to the exact reading.
SPACE_TC = {"FORMIC_Q4_READ_BLOCK": (64, 128, 256, 512, 1024), "FORMIC_Q4_READ_WIDE": (16, 32, 64)}
# (switch, candidates, workload that judges it)
SPACE = [
    ("FORMIC_Q4_LIN_WARPS", (1, 2, 4, 8), "decode"),
    ("FORMIC_Q4_EXP_WARPS", (1, 2, 4, 8), "decode"),
    ("FORMIC_Q4_FW8", (-1, 0, 1), "decode"),
    ("FORMIC_Q4_FW_MULT", (1, 2, 4), "decode"),
    ("FORMIC_Q4_DENSE_MULT", (8, 16, 32), "decode"),
    ("FORMIC_Q4_LIN_TARGET", (2, 4, 8), "decode"),
    ("FORMIC_Q4_HCU_WARPS", (1, 2, 4, 8), "decode"),
    ("FORMIC_Q4_FUSE_HCU", (0, 1), "decode"),
    ("FORMIC_Q4_GRAPH", (0, 1), "decode"),
    ("FORMIC_Q4_GDN_BATCH", (8, 16, 32), "decode"),
    ("FORMIC_Q4_FWV_RA", (1, 2, 4), "decode"),
    ("FORMIC_Q4_HCU_SPLIT", (0, 1, 2), "decode"),                     # passes of at least this many rows: the `down` outputs of a hyper-connection reduced once (0: never)
    ("FORMIC_Q4_PF_LIN_WARPS", (1, 2, 4, 8), "prefill"),
    ("FORMIC_Q4_PF_EXP_WARPS", (1, 2, 4, 8), "prefill"),
    ("FORMIC_Q4_PF_FW_MULT", (1, 2, 4), "prefill"),
    ("FORMIC_Q4_READ_BLOCK", (0, 64, 128, 256), "prefill"),          # rows of a prompt-reading block (0: by passes of 8); exact like the others
    ("FORMIC_Q4_READ_WIDE", (0, 8, 16, 32, 64), "prefill"),          # rows per dense launch of a block read stage by stage (0: chunk by chunk)
    ("FORMIC_Q4_READ_WX", (0, 1), "prefill"),                         # exact dense launches of 32 / 64 rows by the kernels that share the inputs (S5)
    ("FORMIC_Q4_READ_ROWS", (0, 1), "prefill"),                       # row kernels of a block by groups of W rows (1) or per chunk of 8 (0)
]


# Apple GPUs (Metal). The prompts are read on the matrix units (fast reading) whose products and tilings are chosen and checked
# when the engine loads, and whose size of blocks follows the memory: none of the switches of the reading above acts on them
# but READ_WIDE, which makes them slower (an Apple M5 Max, 8 000 tokens: 2 500 -> 1 650 tokens/s; the reading of the tuning
# was exact then, its switches read back turned the fast reading off). Explored here: the switches of the decoding that act on
# Apple GPUs, and the Metal variants of the kernels (bit-identical, chosen on an M5 Max; another Mac may prefer others), each
# judged on the writing of the user -- sampled, with the MTP drafts of the engine's default depth. The reading is measured on
# a prompt of METAL_PREFILL tokens read as `formic serve` reads it, to check that nothing slows it and to report its speed.
SPACE_METAL = [
    ("FORMIC_Q4_DEC_GROUP", (0, 2, 3, 4), "decode"),                  # passes of at least this many rows: an expert shared by them decoded once
    ("FORMIC_Q4_GDN_DEC_SPLIT", (0, 2, 3), "decode"),                 # passes of at least this many rows: Gated DeltaNet by three kernels
    ("FORMIC_Q4_T2AS3", (0, 1), "decode"),                            # FX6 / FX8 products of a pass of 2 rows by the kernels of 3
    ("FORMIC_METAL_XB", (0, 2, 4, 8), "decode"),                      # inputs of XB rows requested before their products
    ("FORMIC_METAL_VK", (0, 3), "decode"),                            # BF16 rounding of the decoded weights in 3 float operations
    ("FORMIC_METAL_FW", (0, 1), "decode"),                            # the F1X4 unit written for Apple GPUs
    ("FORMIC_METAL_FWG", (0, 1), "decode"),                           # the grouped F1X4 unit written for Apple GPUs
    ("FORMIC_METAL_FW6", (0, 1), "decode"),                           # the FX6 unit written for Apple GPUs
    ("FORMIC_METAL_NOPF", (0, 32), "decode"),                         # F1X4 units of at most this many pairs read without read-ahead
    ("FORMIC_METAL_SEGX", (0, 1), "decode"),                          # the FX8 product of the hyper-connections: inputs first
    ("FORMIC_METAL_ROUTE", (0, 2), "decode"),                         # the routing: expert ranks counted by two threads
    ("FORMIC_Q4_HCU_SPLIT", (0, 1, 5), "decode"),                     # passes of at least this many rows: q4_hcs reduces `down` once
    ("FORMIC_Q4_FUSE_HCU", (0, 1), "decode"),
    ("FORMIC_Q4_LIN_WARPS", (1, 2, 4, 8), "decode"),
    ("FORMIC_Q4_EXP_WARPS", (1, 2, 4, 8), "decode"),
    ("FORMIC_Q4_DENSE_MULT", (8, 16, 32), "decode"),
    ("FORMIC_Q4_FW_MULT", (1, 2, 4), "decode"),
]
METAL_PREFILL = 8192
METAL_DEPTHS = ((2, 0.5), (3, 0.5), (4, 0.6))                         # beside DEPTH_CONFIGS, the depths around the default of a Mac


def on_metal(e):
    """the engine runs on an Apple GPU (Metal backend)"""
    return bool(e.gpu) and sys.platform == "darwin"


def family(name):
    """the workload that judges a switch: its SPACE entry, else prompt reading for the _PF_ / _READ_ ones. (The final race used
    to look for "_PF_" in the name only: READ_BLOCK / READ_WIDE were judged on decoding and reset -- RTX 3090, 2026-12-10:
    "défauts conservés" with +10.9 % of prompt reading measured.)"""
    for n, _, w in SPACE + SPACE_METAL:
        if n == name: return w
    return "prefill" if ("_PF_" in name or "_READ_" in name) else "decode"
COSTS_DEFAULT = (1.0, 4.0, 7.0, 1.0)
COST_CANDIDATES = [(1.0, 4.0, 7.0, 1.0), (1.0, 2.5, 7.0, 1.0), (1.0, 6.0, 7.0, 1.0), (1.0, 4.0, 4.5, 1.0), (1.0, 4.0, 12.0, 1.0)]
READ_TOKENS = 8192                                                    # the prompt that measures the reading (CUDA): real text, read as `formic serve` reads it


def bench_texts(e):
    """[(label, prompt tokens)]: the five texts of the writing benchmark (formic.q4.cli), as the user's chat template gives them
    -- with the reasoning of the model, which is most of what it writes in everyday use."""
    from .cli import BENCH_PROMPTS
    return [(lab, list(e.tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True))) for lab, q in BENCH_PROMPTS.items()]


def real_tokens(tok, n):
    """n tokens of real text: the Python sources and documents of this package, in a fixed order"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ids = []
    for dp, dn, fn in sorted(os.walk(root)):
        dn.sort()
        for f in sorted(fn):
            if not f.endswith((".py", ".md", ".txt")): continue
            try: ids += list(tok.encode(open(os.path.join(dp, f), encoding="utf-8").read()))
            except (OSError, UnicodeDecodeError): continue
            if len(ids) >= n: return ids[:n]
    return (ids * (n // max(1, len(ids)) + 1))[:n]


def server_chunk(e):
    """tokens per slice of a long prompt in the server (backend_q4: a block, or 4 096 when experts are cached from host memory)"""
    rm = e.m.read_mode(); rb = max(256, int(rm.get("block") or 0))
    try: return max(rb, min(4096, int(rm.get("layers") or 0))) if e.m.xc_stats().get("slots") else rb
    except Exception: return rb
LONG_TEXT = ("The public library is one of the oldest shared institutions of a town. It keeps books, maps, newspapers and records, lends them to "
             "anyone who asks, and offers a quiet room to read, study or simply wait for the rain to stop. Over the centuries its role has grown: "
             "reading rooms, lectures, lessons for children, access to computers and to the network, help with forms and letters. ")


# ------------------------------------------------------------------------------------------------ machine and profile
def profile_dir():
    """$FORMIC_PROFILES; else the profiles/ directory of a source tree (development, pods); else the Formic home of the user
    (an installed engine: its own directory may be read-only)."""
    from .. import native
    env = os.environ.get("FORMIC_PROFILES")
    if env: return env
    dev = os.path.join(native.ROOT, "profiles")
    if os.path.isdir(dev) and os.path.isdir(os.path.join(native.ROOT, "native")) and os.access(dev, os.W_OK): return dev
    from .. import store
    return store.profiles_dir()


def fingerprint(m, device_name):
    """What a profile is valid for: the card (name, multiprocessors, compute capability, memory), the processor and the memory
    of the host (they weigh on the placement), the operating system. On a Mac also what tells two Macs apart beyond the chip
    name: GPU cores, Apple GPU family, Metal 4, the GPU's share of the memory, the macOS major version (a new Metal compiler can
    change which kernel variant is the fastest) -- an M3 MacBook Air of 16 GB and an M5 Max of 128 GB never share a profile."""
    sms, cc, tot, _ = m.gpu_card()
    try:
        from .. import planner
        c = planner.cpu_info(); ram = planner.memory()[0]
    except Exception:
        c = {}; ram = 0
    fp = dict(os=platform.system(), gpu=str(device_name), sms=int(sms), cc=int(cc), vram_gb=round(tot / 2 ** 30), cpu=c.get("name"), logical=c.get("logical"), ram_gb=round(ram / 1e9))
    if sys.platform == "darwin":
        try:
            from .. import metal
            mc = metal.machine()
            if mc: fp.update(gpu_cores=mc["gpu_cores"], apple_family=mc["apple_family"], metal4=mc["metal4"], gpu_working_set_gb=round(mc["gpu_working_set_gb"]),
                             macos=(mc["macos"] or "?").split(".")[0])
        except Exception:
            pass
    return fp


def fp_id(fp):
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:12]


def profile_path(fp):
    return os.path.join(profile_dir(), f"q4_{fp_id(fp)}.json")


def load_profile(fp, path=None):
    p = path or profile_path(fp)
    try:
        d = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not (d.get("format") == FORMAT and d.get("model") == "q4"): return None
    # a Mac profile made before the tuning knew Apple GPUs measured the exact reading and turned the fast one off: it slowed the
    # reading by a third (READ_WIDE); such a profile is not applied (formic tune makes a new one)
    if (d.get("machine") or {}).get("os") == "Darwin" and d.get("space") != "metal": return None
    return d


def apply_switches(m, switches, log=None, respect_env=True, compiled=True):
    """Set the switches of a profile on a model (before or after the GPU graph is built). Returns those applied."""
    done = {}
    for k, v in (switches or {}).items():
        if k not in SWITCH_ORDER or k in MODES or (respect_env and os.environ.get(k)): continue
        if globals()["compiled"](k) and not compiled: continue
        m.gpu_option(k, int(v)); done[k] = int(v)
    return done


# ------------------------------------------------------------------------------------------------ measurements
def _sampling(e):
    g = e.gen_cfg or {}
    return dict(temperature=float(g.get("temperature", 1.0)) or 1.0, top_k=int(g.get("top_k", 20)) or 20, top_p=float(g.get("top_p", 0.95)))


def _sig(e, tail_tok):
    """Bit signature of the state: the logits of one more pass (not committed)."""
    lg = e.S.verify([int(tail_tok)])
    return hashlib.sha256(np.ascontiguousarray(lg).tobytes()).hexdigest()[:16]


def measure_decode(e, ids, n_tokens, depth, seed=1234, min_prob=0.0):
    """Sampled decoding (the sampler of the model's generation_config), `depth` MTP drafts per pass (chained while their joint
    probability stays above min_prob). -> (tokens / s, signature)"""
    e.reset(); out, st = e.generate(ids, max_new=n_tokens, seed=seed, depth=depth, min_prob=min_prob, reuse=False, stop=(), **_sampling(e))
    sig = hashlib.sha256((json.dumps([out, st["passes"], st["drafted"], st["accepted"]]) + _sig(e, out[-1])).encode()).hexdigest()[:16]
    return st["decode_tok_s"], sig, st


def measure_prefill(e, toks, chunk=1024):
    """Reading of a prompt of len(toks) tokens, by slices of `chunk` tokens. -> (tokens / s, signature)"""
    from .engine import feed_prompt
    e.reset(); t0 = time.perf_counter(); feed_prompt(e.m, e.S, toks[:-1], toks[-1], chunk=chunk); s = _sig(e, toks[-1]); dt = time.perf_counter() - t0
    e.fed = []
    return len(toks) / dt, s, dict(seconds=dt)


def _med(xs):
    from ..api.tune import _robust
    med, ci, kept = _robust(list(xs)); return med, ci


class _Guard:
    """stops the run cleanly when the machine runs out of memory (the operator's other programs come first). On a Mac it also
    watches the heat: an Apple GPU that stays busy slows down by 15 to 20 % (M5 Max, measured) and recovers after 2 to 3 minutes
    of rest; a series measured in that state would favour whatever ran first. Its FMA gauge (GPU clock) is read at the start and
    before each series: more than 5 % below the start, the tuning waits (up to FORMIC_TUNE_HEAT_WAIT seconds, 180 by default) and
    says so; a series that still runs hot is flagged, and its runs are not counted (hot_skip)."""
    def __init__(self, log=None):
        self.floor = float(os.environ.get("FORMIC_TUNE_MIN_RAM_GB", "1.0")); self.log = log
        self.gauge0 = None; self.waited = 0.0; self.hot_series = 0
        self.max_wait = float(os.environ.get("FORMIC_TUNE_HEAT_WAIT", "180"))
    def check(self):
        from ..api.tune import _avail_gb
        av = _avail_gb()
        if av is not None and av < self.floor: raise RuntimeError(f"tune: {av:.1f} GB of memory available < {self.floor:g} GB (FORMIC_TUNE_MIN_RAM_GB): stopped")
    @staticmethod
    def gauge():
        """TFLOP/s of independent FMA chains on the Apple GPU (falls with its clock), None elsewhere"""
        if sys.platform != "darwin": return None
        try:
            import ctypes
            from .. import native
            f = native.lib().fm_metal_bench_alu; f.restype = ctypes.c_double; f.argtypes = [ctypes.c_int]
            f(10); return sorted(f(100) for _ in range(3))[1] / 1e3
        except Exception:
            return None
    def start(self):
        self.gauge0 = self.gauge()
        if self.gauge0 and self.log: self.log(f"  heat guard: FMA gauge {self.gauge0:.2f} TFLOP/s at the start")
    def cool(self):
        """before a series: True when the GPU runs within 5 % of its starting clock (after waiting if needed)"""
        if not self.gauge0: return True
        g = self.gauge(); t = 0.0
        while g and g < 0.95 * self.gauge0 and t < self.max_wait:
            if t == 0.0 and self.log: self.log(f"  heat guard: FMA gauge {g:.2f} TFLOP/s, {100 * (1 - g / self.gauge0):.0f} % below the start: waiting for the GPU to cool")
            time.sleep(15); t += 15; g = self.gauge()
        self.waited += t
        if g and g < 0.95 * self.gauge0:
            self.hot_series += 1
            if self.log: self.log(f"  heat guard: still {100 * (1 - g / self.gauge0):.0f} % below the start after {t:.0f} s: this series is measured hot (not counted)")
            return False
        return True


# ------------------------------------------------------------------------------------------------ the search
def _beats(new, old, min_gain):
    """new runs beat old runs: median min_gain above, and the lower quartile of new above the median of old"""
    if not new or not old: return False
    mo = statistics.median(old); mn = statistics.median(new); q = sorted(new)[(len(new) - 1) // 4]
    return mn >= mo * (1 + min_gain) and q > mo


def long_tokens(e, n):
    """n tokens of LONG_TEXT repeated (the prompt of the reading measurements)"""
    one = list(e.tok.encode(LONG_TEXT)); return (one * (n // max(1, len(one)) + 1))[:n]


def tune_switches(e, n_tokens=48, prefill_tokens=192, rounds=3, min_gain=0.02, depth=None, log=print, only=None, guard=None, confirm=3,
                  min_prob=0.0, space=None, chunk=1024, texts=None, long_ids=None):
    """Coordinate search over `space` (SPACE) on a loaded engine. Returns dict(switches, start, trace, reference signatures).
    The decoding is measured with `depth` MTP drafts chained while their joint probability stays above min_prob; the reading by
    slices of `chunk` tokens. texts: prompts of the decoding, one per round in turn (all the candidates of a round write the same
    one): one text repeated finds its experts already in the cache of the card, which no conversation does. long_ids: the prompt
    of the reading."""
    m = e.m; guard = guard or _Guard(); depth = (1 if m.mtp_on else 0) if depth is None else depth; space = SPACE if space is None else space
    texts = [ids for _, ids in bench_texts(e)] if texts is None else texts; ids = lambda r: texts[r % len(texts)]
    long_ids = long_tokens(e, prefill_tokens) if long_ids is None else long_ids
    info = m.gpu_graph_info(); has_xv = info.get("f1xv", 0) > 0
    start = m.gpu_switches(); cur = dict(start)
    for k, v in cur.items(): m.gpu_option(k, v, compile=False)           # every switch explicit: they no longer follow one another
    m.gpu_option(COMPILED[0], cur[COMPILED[0]], compile=True)
    work = dict(decode=lambda r=0: measure_decode(e, ids(r), n_tokens, depth, min_prob=min_prob), prefill=lambda r=0: measure_prefill(e, long_ids, chunk))
    warm = dict(decode=lambda r=0: measure_decode(e, ids(r + 1), 8, depth, min_prob=min_prob), prefill=lambda r=0: measure_prefill(e, long_ids, chunk))   # the whole prompt: the graph of each block size
    ref = {}; ref_tok_s = {}; level = {}; nt = dict(decode=len(texts), prefill=1); used = {w for n, _, w in space if n in cur}
    for w in work:
        if w not in used and not on_metal(e): continue
        warm[w](); sc = []
        for k in range(min(nt[w], max(rounds, confirm))): v, sg, _ = work[w](k); ref[w, k] = sg; sc.append(v)
        ref_tok_s[w] = statistics.median(sc); level[w] = sc; log(f"  reference {w}: {ref_tok_s[w]:.2f} tok/s")
    # the texts do not write at the same speed (code and prose: 65 and 49 tokens/s): each run is counted against the reference of its text
    even = lambda w, r, v: v * ref_tok_s[w] / level[w][r % nt[w]] if r % nt[w] < len(level[w]) else v
    same = lambda w, r, sg: ref.setdefault((w, r % nt[w]), sg) == sg
    trace = []; rejected = []
    def setv(name, v):
        m.gpu_option(name, v, compile=compiled(name))
    for name, cands, w in space:
        if name not in cur: continue                                       # (a switch this engine does not give: not on this GPU)
        if only and name not in only: continue
        if name == "FORMIC_Q4_FWV_RA" and not has_xv: continue
        if w == "prefill" and len(long_ids) < 16: continue
        guard.check()
        if name in SPACE_TC and m.read_mode()["tensor_cores"]: cands = SPACE_TC[name]
        cands = list(dict.fromkeys([cur[name]] + [c for c in cands]))
        runs = {c: [] for c in cands}; bad = set()
        blocked = name in COMPILED                                         # a compiled switch: one compilation per candidate, not per run
        # (the Metal variants compile in about 2 s and free the old module: their candidates take turns as the others do)
        plan = [[(c, r) for r in range(rounds)] for c in cands] if blocked else [[(c, r) for c in (cands if r % 2 == 0 else cands[::-1])] for r in range(rounds)]
        hot = 0
        for seq in plan:
            last = None; cool = guard.cool()                               # (Mac: a series measured hot is not counted)
            if not cool: hot += 1
            for c, r in seq:
                if c in bad: continue
                if c != last:
                    setv(name, c); warm[w](r); last = c
                sc, sg, _ = work[w](r)
                if not same(w, r, sg): bad.add(c); rejected.append(dict(switch=name, value=c, workload=w)); log(f"  !! {name}={c}: result differs from the reference, value rejected"); continue
                if cool: runs[c].append(even(w, r, sc))
        med = {c: statistics.median(runs[c]) for c in cands if runs[c] and c not in bad}
        best = max(med, key=med.get) if med else cur[name]; keep = cur[name]; confirmed = None
        if cur[name] not in med and med: keep = best                       # the current value itself was rejected
        elif best != cur[name] and med[best] >= med[cur[name]] * (1 + min_gain):
            # confirmation: the candidate against the current value, in turn, before anything changes
            for r in range(confirm):
                cool = guard.cool()
                for c in ((cur[name], best) if r % 2 == 0 else (best, cur[name])):
                    setv(name, c); warm[w](r)
                    sc, sg, _ = work[w](r)
                    if same(w, r, sg) and cool: runs[c].append(even(w, r, sc))
            med[best] = statistics.median(runs[best]); med[cur[name]] = statistics.median(runs[cur[name]])
            confirmed = _beats(runs[best], runs[cur[name]], min_gain); keep = best if confirmed else cur[name]
        trace.append(dict(switch=name, workload=w, tok_s={str(c): round(med[c], 3) for c in med}, kept=keep, was=cur[name], confirmed=confirmed, hot_rounds=hot))
        log(f"  {name:<24} {w:<8} " + "  ".join(f"{c}:{med[c]:.2f}" for c in med) + f"   -> {keep}"
            + ("" if keep == cur[name] else f"  (was {cur[name]}, confirmed)") + ("  (difference not confirmed: within the noise)" if confirmed is False else ""))
        cur[name] = keep; setv(name, keep)
    return dict(switches=cur, start=start, trace=trace, rejected=rejected, ref_tok_s=ref_tok_s, texts=texts, long_ids=long_ids, depth=depth, min_prob=min_prob, chunk=chunk)


def race(e, configs, workloads, rounds=4, log=print, guard=None):
    """Interleaved race of whole configurations {label: switches}. -> {label: {workload: (median, ci)}}"""
    m = e.m; guard = guard or _Guard(); labels = list(configs); runs = {l: {w: [] for w in workloads} for l in labels}
    comp = {k for a in labels for b in labels for k in configs[a] if compiled(k) and configs[a].get(k) != configs[b].get(k)}
    cur = {}
    def use(l):
        for k, v in configs[l].items():
            if cur.get(k) != v: m.gpu_option(k, v, compile=k in comp); cur[k] = v
    for r in range(rounds):
        guard.check(); cool = guard.cool()
        for l in (labels if r % 2 == 0 else labels[::-1]):
            use(l)
            for w, (fn, wfn) in workloads.items():
                wfn(r); v = fn(r)[0]
                if cool or not runs[l][w]: runs[l][w].append(v)
    for w in workloads:                                                # (a round writes one text with every configuration: its speed taken out)
        cols = list(zip(*(runs[l][w] for l in labels)))
        if len({len(runs[l][w]) for l in labels}) == 1 and cols:
            lv = [statistics.mean(c) for c in cols]; mid = statistics.median(lv)
            for i, l in enumerate(labels): runs[l][w] = [c[i] * mid / v for c, v in zip(cols, lv)]
    return {l: {w: _med(runs[l][w]) for w in workloads} for l in labels}


DEPTH_CONFIGS = ((0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (3, 0.5), (3, 0.75), (5, 0.75))     # (drafts per pass, joint probability under which no further draft is chained)


def depth_label(d, mp): return str(d) if not mp else f"{d}@{mp:g}"


def tune_depth(e, n_tokens=64, rounds=2, configs=DEPTH_CONFIGS, min_gain=0.02, log=print, guard=None, done=None, on_run=None, base=None, texts=None, interleave=False):
    """Sampled decoding of several kinds of text for each (depth, min_prob): the output is the same for all of them (checked);
    the one kept is the fastest on the mean of the texts (depth 1 unless another one is at least min_gain faster). A fixed
    depth d verifies d drafts per pass; with min_prob a further draft is chained only while the product of the probabilities
    of the drafts stays above it. done / on_run: runs already made / called after each run (resumable measurement).
    interleave: each configuration writes the texts one after the other, as conversations follow one another in a server. With
    experts cached from host memory, a text written again at once finds them on the card and hides what the deeper drafts cost."""
    m = e.m; guard = guard or _Guard()
    if not m.mtp_on: return dict(depth=0, min_prob=0.0, table={})
    sets = list(texts) if texts else bench_texts(e); runs = list(done or []); ref = {}; same = True
    have = {(r["config"], r["text"], r["round"]) for r in runs}
    for r in runs: ref.setdefault(r["text"], r["tokens"])
    # Text by text: one untimed generation of the whole text first, then the configurations in turn, the order rotating at each
    # round. On a machine that loads experts on demand, a text gets faster each time it is generated (measured on the RTX 2050:
    # depth 1 at 5.7 tokens/s as the first run of a text, 9.6 as the last): without the warm-up and the rotation the last
    # configuration measured would win, whatever it is.
    def one(lab, ids, d, mp, r):
        if (depth_label(d, mp), lab, r) in have: return
        guard.check()
        e.reset(); out, st = e.generate(ids, max_new=n_tokens, seed=4321, depth=d, min_prob=mp, reuse=False, stop=(), **_sampling(e))
        run = dict(config=depth_label(d, mp), text=lab, round=r, tok_s=st["decode_tok_s"], tokens_per_pass=st["tokens_per_pass"], passes=st["passes"],
                   drafted=st["drafted"], accepted=st["accepted"], tokens=out)
        runs.append(run)
        if on_run: on_run(run)
    if interleave:
        for d, mp in configs: e.reset(); e.generate(sets[0][1], max_new=6, seed=4321, depth=d, min_prob=mp, reuse=False, stop=(), **_sampling(e))      # graphs of every pass width
        for r in range(rounds):
            k = (r * (len(configs) // 2 + 1)) % len(configs)
            for d, mp in tuple(configs[k:]) + tuple(configs[:k]):
                for lab, ids in sets: one(lab, ids, d, mp, r)
    for lab, ids in (() if interleave else sets):
        if all((depth_label(d, mp), lab, r) in have for r in range(rounds) for d, mp in configs): continue
        guard.check(); e.reset(); e.generate(ids, max_new=n_tokens, seed=4321, depth=min(2, max(d for d, _ in configs)), reuse=False, stop=(), **_sampling(e))
        for d, mp in configs: e.reset(); e.generate(ids, max_new=6, seed=4321, depth=d, min_prob=mp, reuse=False, stop=(), **_sampling(e))      # graphs of every pass width
        for r in range(rounds):
            k = r % len(configs); guard.cool()                             # (Mac: waits for the GPU to cool; the configurations of a round run in turn)
            for d, mp in tuple(configs[k:]) + tuple(configs[:k]): one(lab, ids, d, mp, r)
    for r in runs:
        if ref.setdefault(r["text"], r["tokens"]) != r["tokens"]: same = False
    table = {}; mean = {}
    for d, mp in configs:
        L = depth_label(d, mp); rs = [r for r in runs if r["config"] == L]
        if not rs: continue
        per = {lab: statistics.median([r["tok_s"] for r in rs if r["text"] == lab]) for lab, _ in sets if any(r["text"] == lab for r in rs)}
        mean[(d, mp)] = float(np.mean(list(per.values()))); dr = sum(r["drafted"] for r in rs); ps = sum(r["passes"] for r in rs)
        table[L] = dict(tok_s=round(mean[(d, mp)], 3), tokens_per_pass=round(float(np.mean([r["tokens_per_pass"] for r in rs])), 3),
                        drafts_per_pass=round(dr / max(1, ps), 3), acceptance=round(sum(r["accepted"] for r in rs) / max(1, dr), 4),
                        par_texte={k: round(v, 3) for k, v in per.items()})
        log(f"  depth {L:<7}: {mean[(d, mp)]:.2f} tok/s; {table[L]['tokens_per_pass']:.2f} tokens per pass; {table[L]['drafts_per_pass']:.2f} drafts per pass, {100 * table[L]['acceptance']:.0f} % accepted")
    # (base: the engine's own default -- depth 1 without profile, 3 drafts at 0.5 on a Mac --, kept unless another one is min_gain faster)
    base = base if base in mean else ((1, 0.0) if (1, 0.0) in mean else next(iter(mean))); best = max(mean, key=mean.get); keep = best if mean[best] >= mean[base] * (1 + min_gain) else base
    if not same: keep = base
    log(f"  -> depth {depth_label(*keep)}" + ("" if same else "  !! outputs differ with the depth"))
    return dict(depth=keep[0], min_prob=keep[1], table=table, same_output=same, runs=[{k: v for k, v in r.items() if k != "tokens"} for r in runs])


def tune(e, quick=False, log=print, rounds=None, n_tokens=None, write=True, only=None, extra=None, confirm_gain=None, depth=True):
    """Full tuning of a loaded GPU engine: switches, final race against the defaults, depth. Writes and returns the profile."""
    from ..api.tune import _gpu_util, _avail_gb
    from .. import native as qn
    if not e.gpu: raise ValueError("tune: the engine must run on the GPU")
    m = e.m; t0 = time.time(); guard = _Guard(log=log); guard.check()
    rounds = rounds or (2 if quick else 3); n_tokens = n_tokens or (32 if quick else 48)
    fp = fingerprint(m, e.device); util = _gpu_util()
    log(f"automatic tuning: {fp['gpu']} ({fp['sms']} SMs, {fp['vram_gb']} GB), memory available {_avail_gb() and round(_avail_gb(), 1)} GB, GPU busy {util} %")
    defaults = dict(m.gpu_switches()); metal = on_metal(e); confirm_gain = (0.01 if metal else 0.02) if confirm_gain is None else confirm_gain; d0 = (e.depth_default, e.min_prob_default)
    if metal: guard.start()
    log("1. GPU kernels (each value is checked bit for bit)")
    if metal:                                                          # Apple GPU: SPACE_METAL, judged on the writing and reading of the user
        rm = m.read_mode(); chunk = max(256, int(rm.get("block") or 0)); n_tokens = n_tokens if n_tokens > 48 or quick else 64
        log(f"  Apple GPU: decoding sampled with {depth_label(*d0)} MTP drafts, {n_tokens} tokens; reading of {4096 if quick else METAL_PREFILL} tokens "
            f"({'matrix units, fast' if rm.get('metal_products') else 'exact'}, blocks of {rm.get('block')} rows)")
        r = tune_switches(e, n_tokens=n_tokens, prefill_tokens=4096 if quick else METAL_PREFILL, rounds=rounds, log=log, only=only, guard=guard,
                          depth=d0[0] if m.mtp_on else 0, min_prob=d0[1], space=SPACE_METAL, chunk=chunk)
    else:
        # The reading on the Tensor Cores with the cuBLAS products chooses its own blocks and tilings: the switches of the reading do
        # nothing there (RTX 3060, 2026-12-24: 612 to 614 tokens/s for every value of six of them), so the search is about the
        # writing. They are explored for the exact reading and for the cards without cuBLAS, whose kernels follow them.
        rm = m.read_mode(); fast = bool(rm.get("tensor_cores") and rm.get("cublas")); chunk = server_chunk(e); n_tokens = n_tokens if n_tokens > 48 or quick else 96
        nr = min(4096 if quick or not fast else READ_TOKENS, max(1024, e.ctx - 1024)); long_ids = real_tokens(e.tok, nr)
        log(f"  writing: sampled, {n_tokens} tokens of five texts in turn, context of {e.ctx} positions; reading: {nr} tokens of real text by slices of {chunk}"
            + (" (measured at the end: the fast reading sets itself)" if fast else ""))
        r = tune_switches(e, n_tokens=n_tokens, rounds=rounds, log=log, only=only, guard=guard, chunk=chunk, long_ids=long_ids,
                          space=[s for s in SPACE if s[2] == "decode" or (not fast and not (s[0] == "FORMIC_Q4_READ_BLOCK" and getattr(e, "blk1024", False)))])
    tuned = r["switches"]; changed = {k: v for k, v in tuned.items() if v != defaults.get(k)}
    tx = r["texts"]
    work = dict(decode=(lambda k: measure_decode(e, tx[k % len(tx)], n_tokens, r["depth"], min_prob=r["min_prob"]), lambda k: measure_decode(e, tx[(k + 1) % len(tx)], 8, r["depth"], min_prob=r["min_prob"])),
                prefill=(lambda k: measure_prefill(e, r["long_ids"], r["chunk"]), lambda k: measure_prefill(e, r["long_ids"], r["chunk"])))
    verdict = "defaults kept (nothing faster found)"; gain = {}
    if changed:
        log("2. final race: tuned settings against the defaults")
        res = race(e, {"default": defaults, "tuned": tuned}, work, rounds=rounds + 1, log=log, guard=guard)
        gain = {w: dict(default=round(res["default"][w][0], 3), tuned=round(res["tuned"][w][0], 3), gain_pct=round(100 * (res["tuned"][w][0] / res["default"][w][0] - 1), 2)) for w in work}
        for w in work: log(f"  {w:<8} default {gain[w]['default']:.2f}  tuned {gain[w]['tuned']:.2f} tok/s  ({gain[w]['gain_pct']:+.1f} %)")
        dec_ok = gain["decode"]["gain_pct"] >= 100 * confirm_gain; pf_ok = gain["prefill"]["gain_pct"] >= 100 * confirm_gain
        if (metal or fast) and dec_ok and gain["prefill"]["gain_pct"] < -2.0:     # (no switch of the reading is explored; one of the writing that slows it is not kept)
            log(f"  the settings of the writing slow the reading down ({gain['prefill']['gain_pct']:+.1f} %): not kept"); dec_ok = False
        # each family of switches is judged on its own workload (family(): decoding, or prompt reading)
        if not dec_ok or not pf_ok:
            # keep only the family that is confirmed; the other one goes back to its defaults
            for k in list(tuned):
                pf = family(k) == "prefill"
                if (pf and not pf_ok) or (not pf and not dec_ok): tuned[k] = defaults[k]
            changed = {k: v for k, v in tuned.items() if v != defaults.get(k)}
        verdict = ("tuned settings kept" + ("" if dec_ok and pf_ok else " for " + ("writing" if dec_ok else "prompt reading") + " only")) if changed \
            else "defaults kept (gain not confirmed by the final race)"
    for k, v in tuned.items(): m.gpu_option(k, v, compile=False)
    m.gpu_option(COMPILED[0], tuned[COMPILED[0]], compile=True)
    if depth:
        log("3. depth of the MTP drafts (sampled decoding, the five texts of the writing benchmark)")
        cfgs = tuple(dict.fromkeys(DEPTH_CONFIGS + (METAL_DEPTHS if metal else ()) + ((d0,) if m.mtp_on and d0[0] > 0 else ())))
        if metal:
            # Apple GPU: the five texts of the writing benchmark (formic.q4.cli, as the user's chat template gives them), 128 tokens each,
            # 3 % to beat the default. Measured on an M5 Max: on three short texts (64 tokens) depth 5@0.75 came out 4.5 %
            # ahead of 3@0.5, and was 1 % behind on these five texts of 160 tokens (84.4 against 85.5 tokens/s, same tokens).
            d = tune_depth(e, n_tokens=64 if quick else 128, rounds=1 if quick else 2, log=log, guard=guard, configs=cfgs, base=d0, min_gain=0.03)
        else:
            d = tune_depth(e, n_tokens=64 if quick else 128, rounds=1 if quick else 2, log=log, guard=guard, configs=cfgs, base=d0, min_gain=0.03, interleave=True)
    else: d = dict(depth=d0[0] if m.mtp_on else 0, min_prob=d0[1], table=None)
    measured = None
    if metal:                                                          # what the user will see with this profile (reading measured now, writing from the depth table)
        log("4. check: reading and writing with the settings kept")
        measure_prefill(e, r["long_ids"], r["chunk"]); rd = sorted(measure_prefill(e, r["long_ids"], r["chunk"])[0] for _ in range(3))[1]
        wr = ((d.get("table") or {}).get(depth_label(d["depth"], d.get("min_prob", 0.0))) or {}).get("tok_s")
        r0 = (r.get("ref_tok_s") or {}).get("prefill") if not changed else None          # (the same settings at the start, GPU still cool)
        measured = dict(reading_tok_s=round(rd, 1), reading_tok_s_start=round(r0, 1) if r0 else None, reading_tokens=len(r["long_ids"]), minutes=round((time.time() - t0) / 60, 1),
                        writing_tok_s=wr, writing="sampled, the five texts of the writing benchmark, MTP " + depth_label(d["depth"], d.get("min_prob", 0.0)))
        log(f"  reading {rd:.0f} tokens/s (prompt of {len(r['long_ids'])} tokens, after {measured['minutes']:.0f} minutes of load)"
            + (f", {r0:.0f} at the start of the tuning (the GPU slows down when it stays hot)" if r0 else "")
            + (f"; writing {wr:.1f} tokens/s ({measured['writing']})" if wr else ""))
    else:                                                              # texts and draws of their own: nothing here was written during the search
        log("4. check: reading and writing with the settings kept, as in `formic serve`")
        rd = [measure_prefill(e, r["long_ids"], r["chunk"])[0] for _ in range(3)][1:]; wr = []
        for k in range(1 if quick else 2):
            for lab, ids in bench_texts(e):
                e.reset(); _, st = e.generate(ids, max_new=192, seed=77 + k, depth=d["depth"], min_prob=d.get("min_prob", 0.0), reuse=False, **_sampling(e))
                if st["decode_tok_s"]: wr.append(st["decode_tok_s"])
        measured = dict(reading_tok_s=round(statistics.median(rd), 1), reading_tokens=len(r["long_ids"]), writing_tok_s=round(statistics.median(wr), 1), writing_min=round(min(wr), 1),
                        writing_max=round(max(wr), 1), answers=len(wr), context=e.ctx, minutes=round((time.time() - t0) / 60, 1),
                        writing="sampled, five texts, MTP " + depth_label(d["depth"], d.get("min_prob", 0.0)))
        log(f"  reading {measured['reading_tok_s']:.0f} tokens/s (prompt of {measured['reading_tokens']} tokens); writing {measured['writing_tok_s']:.1f} tokens/s "
            f"(median of {len(wr)} answers, from {measured['writing_min']:.1f} to {measured['writing_max']:.1f})")
    prof = dict(format=FORMAT, model="q4", id=fp_id(fp), machine=fp, date=time.strftime("%Y-%m-%d %H:%M:%S"), runtime=qn.lib().fm_version().decode(), engine=_version(),
                switches={k: v for k, v in tuned.items() if k not in MODES}, changed=changed, depth=d["depth"], min_prob=d.get("min_prob", 0.0), costs=None, verdict=verdict, gain=gain, depth_table=d.get("table"),
                trace=r["trace"], rejected=r["rejected"], exact=(not r["rejected"]) and d.get("same_output", True), space="metal" if metal else "cuda", measured=measured,
                reading=m.read_mode(), context=dict(ctx=e.ctx, placement=(e.placement or {}).get("plan"), experts=(e.placement or {}).get("experts"), mtp=bool(m.mtp_on), quick=bool(quick)),
                seconds=round(time.time() - t0, 1), heat=dict(gauge_start_tflops=guard.gauge0, waited_s=guard.waited, hot_series=guard.hot_series) if guard.gauge0 else None)
    if extra: prof.update(extra)
    # a truncated graph (tests) never writes the profile of the machine, unless the profiles go to a directory of their own
    write = write and (getattr(e, "layers", None) is None or bool(os.environ.get("FORMIC_PROFILES")))
    if write: write_profile(prof, fp)
    log(f"profile: {verdict}; MTP depth {depth_label(prof['depth'], prof['min_prob'])}; {prof['seconds']:.0f} s" + (f"; written to {profile_path(fp)}" if write else ""))
    return prof


def _version():
    from .. import __version__
    return __version__


def profile_note(prof):
    """what to say of a profile measured by another version of the engine (its settings still apply: they never change an answer), or None"""
    v = (prof or {}).get("engine")
    if not prof or v == _version(): return None
    return f"the settings of this machine were measured by {'formic ' + str(v) if v else 'an older version'}: `formic tune --force` measures them again"


def write_profile(prof, fp):
    p = profile_path(fp); os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(prof, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return p


def tune_placement(make_engine, log=print, n_tokens=48, rounds=3, candidates=None, quick=False):
    """Relative costs of the planner, by measurement: one load per candidate (make_engine(costs) -> Q4Engine with the profile's
    switches applied), sampled decoding. Returns (best costs, table). Only meaningful when the planner has a choice to make."""
    cands = candidates or COST_CANDIDATES; table = []; best = None
    for c in cands:
        e = make_engine(c)
        try:
            pl_ = e.placement or {}
            if pl_.get("plan") in (None, "fx"):
                log("  every expert fits in F1X4: no placement to tune"); return None, []
            tx = [ids for _, ids in bench_texts(e)]; d = 1 if e.m.mtp_on else 0; measure_decode(e, tx[-1], 8, d)
            sc = [measure_decode(e, tx[k % len(tx)], 32 if quick else n_tokens, d)[0] for k in range(2 if quick else max(rounds, len(tx)))]; med = statistics.median(sc)
            table.append(dict(costs=list(c), tok_s=round(med, 3), experts=pl_.get("experts"), share_of_uses=pl_.get("share_of_uses")))
            log(f"  costs {c}: {med:.2f} tok/s   {pl_.get('experts')}")
            if best is None or med > best[1] * 1.01: best = (c, med)
        finally:
            e.close()
    return (best[0] if best else None), table
