"""Engine: one model, one active conversation state, exact prefix reuse, generation loop and measurements."""
import hashlib, os, time
import numpy as np
from . import native, planner
from .chat import ChatFormat, Sampler, StreamDecoder, lookup_draft


def default_cache_dir(pkg):
    """Execution cache (page index), separate from the canonical package: $FORMIC_CACHE, else <runtime>/cache."""
    base = os.environ.get("FORMIC_CACHE") or os.path.join(native.ROOT, "cache")
    return os.path.join(base, os.path.basename(os.path.normpath(pkg)))


def _lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _top1_prob(logits):
    """softmax probability of the argmax, the MTP's confidence in its draft. Only a stop heuristic for the draft chain
    (never used for acceptance): float32 exponentials (vectorised), float64 sum."""
    l = np.asarray(logits, np.float32).reshape(-1)
    return 1.0 / float(np.exp(l - l.max()).sum(dtype=np.float64))


class Engine:
    def __init__(self, pkg, ctx_size=4096, threads=0, mode="auto", cache_dir=None, page_bytes=65536, snapshot=True, log=None,
                 fastview=True, speculate="off", draft_k=4, vram_budget_gb=None, gpu_fraction=None, gpu_device=0, mtp_depth=1,
                 mtp_min_prob=0.0, mtp_tree=0, mtp_tree_min=0.1, mtp_sample_drafts=False, draft_head=None, f1x4=None, mtp_ngram=False,
                 mtp_max_nodes=8, mtp_ext_min_prob=0.8, n_layers=None):
        self.log = log or (lambda *a: None)
        self.pkg = pkg
        cfg, _ = native.text_config(pkg)
        threads_explicit = bool(threads)
        threads = threads or planner.usable_cpus()          # A4: affinity / cgroup quota, not the host's logical CPUs
        fe8 = sum(os.path.getsize(os.path.join(pkg, f)) for f in os.listdir(pkg)
                  if f.endswith(".fe8") and not f.startswith(("visual.", "mtp.")))
        if mode not in planner.MODES:
            raise ValueError(f"unknown mode {mode!r}; choose among {planner.MODES}")
        self.cache_dir = cache_dir or default_cache_dir(pkg)
        t = time.time()
        # n_layers: TESTS ONLY (truncated text graph with its own cache, e.g. <cache>_test4L on a 4 GB GPU; never for answers)
        self.model = native.Model(pkg, self.cache_dir, threads=threads, page_bytes=page_bytes, fastview=fastview, n_layers=n_layers)
        native.lib().fm_gpu_place_mtp(self.model.h, 1 if speculate == "mtp" else 0)     # MTP matrices in VRAM only if used
        # R0 v3 draft lm_head (MTP drafts only): None | "q4" (int4 copy of the full vocabulary) | "top:N" (N most frequent ids)
        self.draft_head = draft_head if speculate == "mtp" else None
        self.draft_head_bytes = 0
        # R0 v3 F1X4 (same F1 codes at fixed width, GPU only): None = FORMIC_F1X4 env, "auto" = use the spare VRAM in mode gpu,
        # "all", "only:sub1,sub2"; bit-identical to FV2 (tools/test_f1x4.py)
        self.f1x4 = f1x4
        active, gpu, reasons = self._place(mode, fastview, vram_budget_gb, gpu_fraction, gpu_device, ctx_size)
        self.plan = planner.make_plan(cfg, mode, ctx_size, fe8, threads, snapshot, active=active, gpu=gpu, reasons=reasons,
                                      graph=self.model.graph_active if active in ("gpu", "stream") else False,
                                      gpu_mem=self.model.gpu_mem() if active != "cpu" else None,
                                      gpu_state_bytes=self.model.gpu_state_bytes(ctx_size) if active in ("gpu", "stream") else 0,
                                      fk=getattr(self.model, "fk_attached", 0))
        self.load_seconds = time.time() - t
        # A4: once the GPU graph does the work, the CPU pool only decodes embedding rows (cache misses) and small host jobs;
        # a pool sized for the whole machine (256 threads on the pod) only costs wake-ups. Explicit --threads wins.
        if not threads_explicit and active in ("gpu", "stream") and self.model.graph_active:
            want = min(threads, int(os.environ.get("FORMIC_GPU_THREADS", planner.GPU_GRAPH_THREADS)))
            if want != threads:
                threads = self.model.set_threads(want)
                self.plan["threads_note"] = f"CPU pool reduced to {threads} threads after placement (GPU graph; --threads to force)"
                self.plan["threads"] = threads
        self.threads = threads
        if active != "cpu":
            gi = self.model.gpu_info()
            if gi.get("f1x4_matrices"):
                self.plan["f1x4"] = (f"{int(gi['f1x4_matrices'])} matrices at fixed width F1X4 ({gi['f1x4_bytes'] / 1e9:.2f} GB, same F1 codes, "
                                     "built from FV2 and verified row by row; bit-identical results)")
            if gi.get("tc"):
                self.plan["tensor_cores"] = (f"{int(gi['tc_matrices'])} matrices with Tensor-Core products (FORMIC_TC; lm_head / MTP in FFMA): "
                                             "qualified against FP64 (addendum B), GPU results no longer bit-identical to the CPU path")
        inf = self.model.info()
        self.plan["fast_view"] = dict(attached=int(inf["fv_attached"]), bytes=inf["fv_bytes"],
                                      note="lossless FV2 re-encoding, verified row by row against the canonical decoder" if inf["fv_attached"]
                                      else "not prepared (run `formic prepare`): canonical FE8 streams decoded through the page index")
        if inf["fv_attached"] and self.plan["mode_active"] == "cpu":
            self.plan["placement"]["text_fe8"] = f"host RAM, FV2 fast view for {int(inf['fv_attached'])} matrices (mapped, compressed); embed_tokens via the canonical row index"
        self.fmt = ChatFormat(pkg)
        self.ctx = int(ctx_size)
        self.state = self.model.new_state(self.ctx)
        self.tokens = []                 # tokens whose effect is in self.state
        self.last_logits = None
        self.use_snapshot = snapshot
        self.snap = None; self.snap_tokens = None; self.snap_logits = None
        self.cancel_requested = False; self.req_id = 0; self.running = False
        if speculate not in ("off", "lookup", "mtp"):
            raise ValueError("speculate must be 'off', 'lookup' or 'mtp'")
        if speculate == "mtp" and not self.model.has_mtp:
            raise ValueError("--speculate mtp: this package has no MTP block")
        self.speculate = speculate; self.draft_k = max(1, min(7, int(draft_k)))
        # A5: a pass verifies up to mtp_max_nodes tokens (8, or up to 16: projections of 9..16 tokens run as two launches);
        # drafts beyond the 7th are only made while the estimated acceptance of the whole chain stays >= mtp_ext_min_prob
        self.mtp_max_nodes = max(2, min(16, int(mtp_max_nodes))); self.mtp_ext_min_prob = float(mtp_ext_min_prob)
        self.mtp_depth = max(1, min(self.mtp_max_nodes - 1, int(mtp_depth)))     # chained MTP drafts per verification pass
        # R0 v3 n°3, adaptive depth: the chain stops as soon as the product of the MTP's top-1 probabilities of the drafts
        # (an estimate of "all drafts accepted") falls below mtp_min_prob (0 = fixed depth). Only the NUMBER of drafted
        # tokens changes; acceptance stays exact, so greedy output is unchanged.
        self.mtp_min_prob = float(mtp_min_prob)
        self.mtp_trace = None        # list -> per pass (top-1 probabilities of the drafts, accepted count), for tools/mtp_adaptive.py
        # R0 v3: draft tree (alternatives verified in the same pass, GPU graph) and random drafts (sampling mode)
        self.mtp_tree = max(0, min(7, int(mtp_tree))); self.mtp_tree_min = float(mtp_tree_min)
        self.mtp_sample_drafts = bool(mtp_sample_drafts)
        # A7: context n-gram continuations (prompt lookup) added to the draft tree next to the MTP drafts (no extra model)
        self.mtp_ngram = bool(mtp_ngram)
        adapt =f", adaptive: stop below {self.mtp_min_prob:g} estimated acceptance" if self.mtp_min_prob > 0 else ""
        extra = []
        if self.mtp_tree:
            extra.append(f"tree: up to {self.mtp_tree} alternative(s) of value >= {self.mtp_tree_min:g}" + ("" if self.tree_ready() else " [inactive: needs the GPU graph]"))
        if self.mtp_sample_drafts:
            extra.append("random drafts when sampling")
        if self.mtp_ngram:
            extra.append("context n-gram continuations in the tree")
        if self.draft_head:
            extra.append(f"draft lm_head {self.draft_head} ({self.draft_head_bytes / 1e6:.0f} MB)" if self.model_draft_head_ready() else f"draft lm_head {self.draft_head} [inactive]")
        self.plan["speculation"] = {"lookup": f"lookup (prompt n-gram drafts, k<={self.draft_k}, exact acceptance, GDN replay)",
                                    "mtp": f"MTP block of F1 (up to {self.mtp_depth} chained draft token(s) per pass{adapt}"
                                           + "".join("; " + e for e in extra) + ", exact acceptance, GDN replay)",
                                    "off": "none"}[speculate]
        if speculate == "mtp":
            self.plan["placement"]["mtp"] = "loaded (8 FE8 matrices, own KV slot; lm_head shared with the target)"
        self.mtp_q = None            # MTP queue: (hiddens, next tokens) of positions not yet processed by the MTP layer + pending last hidden
        self.pass_prof = None        # A0: formic.passprof.PassProfiler -> one row per pass (bench --profile-passes, tools/mtp_cumul.py)
        self.on_token = None         # formic.api (W0): called with each emitted token id (stop tokens are never emitted)
        self.sampling_spec = "reject"  # R5: "compare" = draw then compare in the MTP acceptance walk (sampled mode; OFF by default)
        # formic.api (W2): logits processor of the running request (formic.api.logits.LogitsProcessor, history = prompt) and
        # log-probability record (formic.api.logits.LogprobList, one entry per token of `out`); None = off (historical paths)
        self.lp = None; self.lp_rec = None
        self.on_prefill = None       # formic.api (W3): called after the prompt prefill (state = prompt), with the MTP queue or None

    def _place(self, mode, fastview, vram_budget_gb, gpu_fraction, gpu_device, ctx_size=4096):
        """Resolve the execution mode and place the weights. auto: gpu if every FV2 matrix fits in the VRAM budget,
        else stream; cpu if CUDA is unavailable (announced). Forced gpu/hybrid/stream fail loudly if impossible.
        R0 v3: the device state of the conversation (KV for ctx_size, two GDN buffers, conv, speculative trace) and the
        graph arena are reserved INSIDE the budget before the weights are placed."""
        reasons = []
        if mode == "cpu":
            return "cpu", None, reasons
        if not self.model.fastview:
            if mode != "auto":
                raise RuntimeError(f"mode '{mode}' needs the verified FV2 fast view: run `formic prepare` (or use --mode cpu)")
            reasons.append("GPU modes need the FV2 fast view (not prepared) -> cpu")
            return "cpu", None, reasons
        try:
            self.model.gpu_init(gpu_device)
        except RuntimeError as ex:
            if mode != "auto":
                raise
            reasons.append(f"CUDA unavailable ({ex}) -> cpu")
            return "cpu", None, reasons
        if self.draft_head and mode != "hybrid":
            # allocated BEFORE the weights are placed, so that it is inside the VRAM budget
            ids = None
            if self.draft_head.startswith("top:"):
                import json
                ids = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_vocab.json")))["ranked_ids"][:int(self.draft_head[4:])]
            elif self.draft_head != "q4":
                raise ValueError("draft_head must be None, 'q4' or 'top:N'")
            self.draft_head_bytes = self.model.draft_head_build(ids)
            reasons.append(f"draft lm_head {self.draft_head} (MTP drafts only): {self.draft_head_bytes / 1e9:.2f} GB of VRAM")
        self.model.gpu_set_f1x4(self.f1x4)
        gi = self.model.gpu_info()
        budget = vram_budget_gb * 1e9 - self.draft_head_bytes if vram_budget_gb else gi["free"] - (512 << 20)
        if mode != "hybrid":
            st = self.model.gpu_state_bytes(ctx_size)
            self.model.gpu_reserve(st)
            reasons.append(f"device state + graph arena reserved: {st/1e9:.2f} GB (ctx {ctx_size})")
        reasons.append(f"VRAM budget {budget/1e9:.2f} GB (free {gi['free']/1e9:.2f} GB - 0.5 GiB reserve)" if not vram_budget_gb
                       else f"VRAM budget {budget/1e9:.2f} GB (--vram-budget-gb)")
        if mode == "auto":
            try:
                self.model.gpu_setup("gpu", budget); active = "gpu"
            except RuntimeError as ex:
                reasons.append(f"all text weights do not fit ({str(ex).split(':', 1)[-1].strip()[:90]}) -> stream")
                self.model.gpu_setup("stream", budget); active = "stream"
        else:
            self.model.gpu_setup(mode, budget, gpu_fraction if gpu_fraction is not None else 0.5); active = mode
        s7 = self.model.gpu_set_s7()
        if s7 and any(s7.values()):
            reasons.append("session 7 (bit-identical, opt-in): " + ", ".join(k for k, v in (("fy (FORMIC_FY)", s7["fy"]), ("fused reductions (FORMIC_FUSE)", s7["fuse"]),
                                                                                         ("batched GDN replay (FORMIC_COMMIT_BATCH)", s7["commit_batch"])) if v))
        s8 = self.model.gpu_set_s8()
        if s8 and any(s8.values()):
            names = dict(fw="fw / fw8 kernels (FORMIC_FW)", precapture="graphs pre-captured (FORMIC_PRECAPTURE)", commit_async="asynchronous commit (FORMIC_COMMIT_ASYNC)",
                         mtp_graph="MTP step graph (FORMIC_MTP_GRAPH)", prune="exact pruned verification head (FORMIC_PRUNE)")
            reasons.append("session 8 (bit-identical, opt-in): " + ", ".join(names[k] for k, v in s8.items() if v))
        return active, self.model.gpu_info(), reasons

    # -- W2: logits processor / logprobs
    def _lp_on(self):
        return self.lp is not None and self.lp.active()

    def _armed(self, rows_extra, fn):
        """run fn with the processor tables of rows_extra armed in the core (row i: history + rows_extra[i])"""
        if not self._lp_on():
            return fn()
        self.model.lp_arm(self.model.vocab, self.lp.tables(rows_extra))
        try:
            return fn()
        finally:
            self.model.lp_disarm()

    def _note(self, row, tok, sampler):
        """a token was decided from `row`: processor history + log-probabilities"""
        if self.lp_rec is not None:
            from .api.logits import logprobs_from_row
            full = row.full() if hasattr(row, "kth") else row
            self.lp_rec.append(logprobs_from_row(full, tok, self.lp_rec.k, 1.0 if sampler.greedy else sampler.temperature))
        if self._lp_on():
            self.lp.push(tok)

    def tree_ready(self):
        """draft trees need the GPU graph (modes gpu / stream)"""
        return bool(self.plan.get("mode_active") in ("gpu", "stream") and self.model.graph_active)

    def model_draft_head_ready(self):
        return bool(self.draft_head_bytes and self.tree_ready())

    # -- state management
    def reset(self):
        self.state.reset(); self.tokens = []; self.last_logits = None; self.snap = None; self.snap_tokens = None; self.snap_logits = None
        self.mtp_q = None

    def _bring_to_prefix(self, ids):
        """Make self.state contain a prefix of ids; return the index of the first token still to process."""
        c = _lcp(self.tokens, ids)
        if c == len(self.tokens) and c < len(ids):
            return c, "reuse"
        if c == len(self.tokens) == len(ids) and self.last_logits is not None:
            return c, "identical"
        if self.snap is not None and _lcp(self.snap_tokens, ids) == len(self.snap_tokens) and len(self.snap_tokens) < len(ids):
            self.state.copy_from(self.snap); self.tokens = list(self.snap_tokens)
            return len(self.tokens), "snapshot"
        if self.snap is not None and self.snap_tokens == list(ids) and self.snap_logits is not None:
            self.state.copy_from(self.snap); self.tokens = list(self.snap_tokens); self.last_logits = self.snap_logits
            return len(self.tokens), "snapshot-identical"
        self.state.reset(); self.tokens = []
        return 0, "reset"

    # -- multimodal (images)
    def prepare(self, messages, image_max_pixels=None, **rkw):
        """Render the conversation; with images: run the vision tower (features cached per image), expand each
        <|image_pad|> into the image's visual tokens, compute mRoPE positions. -> (history ids, mm dict or None).
        History ids use negative per-image markers for the image tokens so that prefix reuse never mixes two images."""
        from . import vision
        imgs = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for it in c:
                    if not isinstance(it, dict):
                        continue
                    if it.get("type") == "video" or "video" in it:
                        raise ValueError("video input is not supported by this runtime (images only)")
                    if it.get("type") == "image" or "image" in it or "image_url" in it:
                        src = it.get("image") or it.get("image_url")
                        if isinstance(src, dict):
                            src = src.get("url")
                        imgs.append(src)
        ids = self.fmt.prompt_ids(messages, **rkw)
        if not imgs:
            return ids, None
        if not self.model.has_vision:
            raise ValueError("this package has no vision tower")
        if not hasattr(self, "_vproc"):
            self._vproc = vision.ImageProcessor(self.pkg); self._vcache = {}
            vc = self.model.config_json["vision_config"]; self._vheads = vc["num_heads"]
        tok_img = self.model.config_json["image_token_id"]
        if ids.count(tok_img) != len(imgs):
            raise ValueError("image placeholders and images do not match")
        feats, grids, keys = [], [], []
        t0 = time.time()
        for src in imgs:
            key = vision.image_key(src) + f"/{image_max_pixels or 0}"
            if key not in self._vcache:
                patches, grid = self._vproc(src, max_pixels=image_max_pixels)
                self._vcache[key] = (self.model.vision_forward(patches, [grid], self._vheads), grid)
            f, g = self._vcache[key]; feats.append(f); grids.append(g); keys.append(key)
        real, hist, types, rows = [], [], [], []
        k = 0
        for t in ids:
            if t == tok_img:
                n = feats[k].shape[0]; base = int(hashlib.sha256(keys[k].encode()).hexdigest()[:8], 16)
                real += [t] * n; types += [1] * n; rows += [(k, j) for j in range(n)]
                hist += [-(1 + (base * 4099 + j) % (2 ** 31 - 2)) for j in range(n)]
                k += 1
            else:
                real.append(t); hist.append(t); types.append(0); rows.append(None)
        emb = np.zeros((len(real), self.model.hidden), np.float32); mask = np.zeros(len(real), np.uint8)
        for i, r in enumerate(rows):
            if r is not None:
                emb[i] = feats[r[0]][r[1]]; mask[i] = 1
        pos3, delta = vision.mm_positions(types, grids, self._vproc.merge)
        return hist, dict(real=real, embeds=emb, mask=mask, pos3=pos3, delta=delta, images=len(imgs),
                          visual_tokens=int(mask.sum()), vision_s=time.time() - t0, grids=grids)

    def feed(self, ids, chunk=64):
        """Process ids after the current state; returns logits of the last token."""
        if len(self.tokens) + len(ids) > self.ctx:
            raise ValueError(f"context exceeded: {len(self.tokens)} + {len(ids)} > ctx-size {self.ctx} (no truncation; "
                             "start a new conversation or raise --ctx-size)")
        lg = self.model.forward(self.state, ids, chunk=chunk)[0]
        self.tokens.extend(int(x) for x in ids); self.last_logits = lg
        return lg

    def cancel(self, req_id=None):
        """Cancel the running generation. With req_id, only if that request is still the running one (a late
        cancellation from a finished request must never hit the next one)."""
        if req_id is not None and (req_id != self.req_id or not self.running):
            return
        self.cancel_requested = True; self.model.cancel(1)

    # -- generation
    def begin_request(self):
        """Allocate the id of the next generation (to scope cancellations)."""
        self.req_id += 1
        return self.req_id

    def feed_mm(self, hist, mm, start, chunk=64):
        lg = self.model.forward_mm(self.state, mm["real"][start:], mm["embeds"][start:], mm["mask"][start:], mm["pos3"][start:], chunk=chunk)[0]
        self.state.rope_delta = mm["delta"]
        self.tokens.extend(int(x) for x in hist[start:]); self.last_logits = lg
        return lg

    def generate_ids(self, prompt_ids, max_new_tokens, sampler, on_text=None, stop_ids=None, chunk=64, req_id=None, mm=None):
        stop_ids = set(self.fmt.eos_ids if stop_ids is None else stop_ids)
        if req_id is None:
            req_id = self.begin_request()
        if len(prompt_ids) + max_new_tokens > self.ctx:
            raise ValueError(f"prompt ({len(prompt_ids)} tokens) + max_new_tokens ({max_new_tokens}) > ctx-size {self.ctx}: "
                             "refusing to truncate silently")
        self.cancel_requested = False; self.model.cancel(0)     # a stale cancel must not abort this request
        self.running = True
        try:
            return self._generate(prompt_ids, max_new_tokens, sampler, on_text, stop_ids, chunk, mm)
        finally:
            self.running = False

    def _generate(self, prompt_ids, max_new_tokens, sampler, on_text, stop_ids, chunk, mm=None):
        if self.speculate == "mtp" and mm is None:
            return self._generate_mtp(prompt_ids, max_new_tokens, sampler, on_text, stop_ids, chunk)
        t0 = time.time()
        start, how = self._bring_to_prefix(prompt_ids)
        todo = prompt_ids[start:]
        self.model.reset_stats()
        try:
            if todo:
                logits = self._armed([()], lambda: self.feed_mm(prompt_ids, mm, start, chunk) if mm else self.feed(todo, chunk))
            else:
                logits = self.last_logits
                if self._lp_on():                    # cached logits of the whole prompt: the same processing on the host (bit-identical)
                    logits = self.lp.apply_np(logits)
        except native.Cancelled:
            return [], dict(prompt_tokens=len(prompt_ids), prefix_reused=start, prefix_mode=how, prefill_tokens=len(todo),
                            prefill_s=time.time() - t0, ttft_s=None, generated=0, gen_s=0.0, decode_tok_s=None,
                            inter_token_median_s=None, inter_token_p95_s=None, finish="cancelled", speculation=None,
                            peak=planner.process_peak_rss())
        t_prefill = time.time() - t0
        if self.on_prefill is not None:
            self.on_prefill(None)
        if self.use_snapshot:
            if self.snap is None:
                self.snap = self.state.clone()
            else:
                self.snap.copy_from(self.state)
            self.snap_tokens = list(self.tokens); self.snap_logits = logits
        dec = StreamDecoder(self.fmt)
        out = []; times = []; finish = "length"
        spec = dict(passes=0, drafted=0, accepted=0, verify_s=0.0, skipped_low_acceptance=0)
        pending = None
        # adaptive drafting on the OBSERVED acceptance: k shrinks when drafts are rejected; drafting pauses when the
        # exponential mean of the acceptance ratio falls below 0.25 (each verified extra token costs ~2 % of a pass)
        acc_ema = 0.5; cooldown = 0
        t1 = time.time()

        def emit(tok):
            if self.on_token is not None:              # formic.api: per-token hook (ids), called before the text callback
                self.on_token(tok)
            if on_text:
                s = dec.push(tok)
                if s:
                    on_text(s)

        PP = self.pass_prof; pc = time.perf_counter
        pending_row = None
        while len(out) < max_new_tokens:
            if self.cancel_requested:
                finish = "cancelled"; break
            if PP:
                PP.begin(); tq = pc()
            tok = pending if pending is not None else sampler(logits)
            if PP:
                PP.add("sample_py", pc() - tq)
            self._note(pending_row if pending is not None else logits, tok, sampler)
            pending = None
            out.append(tok)
            if tok in stop_ids:
                finish = "stop"; break
            emit(tok)
            if len(out) >= max_new_tokens:
                break
            drafts = []
            if self.speculate == "lookup":
                k_ad = max(1, min(self.draft_k, int(round(1 + acc_ema * (self.draft_k - 1)))))
                room = min(max_new_tokens - len(out), self.ctx - len(self.tokens) - 1, k_ad)
                if cooldown > 0:
                    cooldown -= 1; spec["skipped_low_acceptance"] += 1
                elif room > 0:
                    drafts = lookup_draft(prompt_ids + out, k=room)
                    for q, d in enumerate(drafts):          # never propose an image marker
                        if d < 0:
                            drafts = drafts[:q]; break
            ts = time.time()
            try:
                if not drafts:
                    tq = pc()
                    logits = self._armed([()], lambda: self.feed([tok])); times.append(time.time() - ts)
                    if PP:
                        PP.add("verify_native", pc() - tq); PP.end(1)
                    continue
                tq = pc()
                L = self._armed([drafts[:q] for q in range(len(drafts) + 1)], lambda: self.model.forward_spec(self.state, [tok] + drafts))
                if PP:
                    PP.add("verify_native", pc() - tq)
            except native.Cancelled:
                finish = "cancelled"; break
            spec["passes"] += 1; spec["drafted"] += len(drafts)
            r = 0; stopped = False
            for i, d in enumerate(drafts):
                ok, t = sampler.accept_point(L[i], d)
                if not ok:
                    pending = t; pending_row = L[i]; break
                self._note(L[i], d, sampler)
                r += 1; out.append(d)
                if d in stop_ids:
                    stopped = True; break
                emit(d)
                if len(out) >= max_new_tokens:
                    break
            keep = 1 + (r - 1 if stopped else r)          # the stop token itself is never kept in the state
            tq = pc()
            self.model.spec_commit(self.state, keep)
            if PP:
                PP.add("commit_native", pc() - tq)
            self.tokens.extend(int(x) for x in ([tok] + drafts)[:keep])
            if pending is None and not stopped and r == len(drafts):
                logits = L[len(drafts)]
            self.last_logits = None
            spec["accepted"] += r
            acc_ema = 0.7 * acc_ema + 0.3 * (r / len(drafts))
            if acc_ema < 0.25:
                cooldown = 4; acc_ema = 0.3            # retry later with a short draft
            dt = time.time() - ts; spec["verify_s"] += dt
            times.extend([dt / (1 + r)] * (1 + r))
            if PP:
                PP.end(1 + r, 1 + len(drafts))
            if stopped:
                finish = "stop"; break
        t_gen = time.time() - t1
        info = self.model.info()
        stats = dict(prompt_tokens=len(prompt_ids), prefix_reused=start, prefix_mode=how, prefill_tokens=len(todo),
                     prefill_s=t_prefill, ttft_s=t_prefill, generated=len(out), gen_s=t_gen,
                     decode_tok_s=(len(times) / sum(times)) if times else None,
                     inter_token_median_s=float(np.median(times)) if times else None,
                     inter_token_p95_s=float(np.percentile(times, 95)) if times else None,
                     finish=finish, t_linear=info["t_linear"], t_other=info["t_other"], weights_decoded=info["weights_decoded"],
                     speculation=dict(spec, mode=self.speculate) if self.speculate != "off" else None,
                     peak=planner.process_peak_rss())
        if PP:
            stats["pass_profile"] = PP.summary()
        return out, stats

    def _precapture(self, sampler):
        """session 8 (option 1, FORMIC_PRECAPTURE=1): capture every verification graph of this state (selection K of the
        sampler, 1..mtp_max_nodes tokens, linear and tree) before the first generated token. Only missing or stale graphs
        are captured, so later generations pay nothing. -> dict(graphs, s) or None"""
        if self.plan.get("mode_active") != "gpu" or not self.tree_ready() or os.environ.get("FORMIC_SELECT", "1") == "0":
            return None
        s8 = self.model.gpu_set_s8()
        if not s8 or not s8["precapture"]:
            return None
        k_samp = sampler.top_k if 0 < sampler.top_k <= native.SEL_CAP // 2 else 0
        K = 1 if sampler.greedy else k_samp
        if not K:
            return None
        t = time.time()
        n = self.model.gpu_precapture(self.state, K, self.mtp_max_nodes, tree=bool(self.mtp_tree or self.mtp_ngram))
        return dict(graphs=n, s=time.time() - t)

    def _generate_mtp(self, prompt_ids, max_new_tokens, sampler, on_text, stop_ids, chunk):
        """Exact speculative decoding with the MTP block. Per pass, the MTP block drafts k = mtp_depth tokens IN CHAIN: the
        first from (h_p, x_{p+1}) with the target's hidden state, each next one from (MTP output hidden of the previous
        draft, previous draft); the target verifies [t, d_1..d_k] in ONE pass (k <= 7) and keeps the longest accepted
        prefix with the sampler's exact acceptance rule (greedy: output identical to plain decoding; sampling: the
        emitted tokens follow F1's distribution exactly). MTP KV entries written with draft hidden states are recomputed
        with the target's hidden states at the next pass (draft-only positions are dropped)."""
        t0 = time.time()
        n_before = len(self.tokens)
        start, how = self._bring_to_prefix(prompt_ids)
        # the MTP queue is only valid for an untouched continuation of the same state
        if how != "reuse" or self.mtp_q is None or self.state.mtp_pos != len(self.tokens) - 1 - len(self.mtp_q[1]):
            if how != "reuse" or len(self.tokens) == 0:
                self.state.reset(); self.tokens = []; start = 0; how = "reset" if how != "reuse" else "reset-mtp"
            else:
                self.state.reset(); self.tokens = []; start = 0; how = "reset-mtp"
            self.mtp_q = None
        todo = prompt_ids[start:]
        self.model.reset_stats()
        try:
            lg, H = self._armed([()], lambda: self.model.forward(self.state, todo, chunk=chunk, final_hidden=True))
        except native.Cancelled:
            return [], dict(prompt_tokens=len(prompt_ids), prefix_reused=start, prefix_mode=how, prefill_tokens=len(todo), prefill_s=time.time() - t0,
                            ttft_s=None, generated=0, gen_s=0.0, decode_tok_s=None, inter_token_median_s=None, inter_token_p95_s=None,
                            finish="cancelled", speculation=None, peak=planner.process_peak_rss())
        self.tokens.extend(int(x) for x in todo); logits = lg[0]
        if self.mtp_q is None:
            qh, qn = list(H[:-1]), list(todo[1:])
        else:
            qh = list(self.mtp_q[0]) + [self.mtp_q[2]] + list(H[:-1]); qn = list(self.mtp_q[1]) + list(todo)
        pend_h = H[-1]
        if self.on_prefill is not None:              # W3: prefix-cache snapshot with the MTP queue of this state
            self.on_prefill((list(qh), list(qn), pend_h.copy()))
        t_prefill = time.time() - t0
        pre = self._precapture(sampler)                      # session 8 (option 1): counted in TTFT, not in generation
        dec = StreamDecoder(self.fmt); out = []; times = []; finish = "length"; pending = None
        depth = self.mtp_depth
        min_prob = self.mtp_min_prob; adaptive = min_prob > 0; trace = self.mtp_trace
        use_dh = self.model_draft_head_ready()
        sample_drafts = self.mtp_sample_drafts and not sampler.greedy
        tree_max = self.mtp_tree if self.tree_ready() else 0
        spec = dict(passes=0, drafted=0, accepted=0, verify_s=0.0, mtp_s=0.0, depth=depth, min_prob=min_prob,
                    accepted_hist=[0] * (depth + 1),            # passes by number of accepted drafts
                    reached=[0] * depth, accepted_at=[0] * depth,   # per draft depth: verified / accepted
                    draft_head=self.draft_head if use_dh else None, sample_drafts=sample_drafts,
                    tree_max=tree_max, tree_nodes=0, tree_hits=0, ngram=bool(self.mtp_ngram), ngram_nodes=0, ngram_hits=0)
        t1 = time.time()

        def emit(tok):
            if self.on_token is not None:              # formic.api: per-token hook (ids), called before the text callback
                self.on_token(tok)
            if on_text:
                s = dec.push(tok)
                if s:
                    on_text(s)

        # R0 v3 / 3090 (A1, A3): device selection. The verification rows come back as TopRow (argmax in greedy mode, the
        # sampler's top-k otherwise: same ids / values as the full rows, tests/test_select_rows.py, tools/test_select.py);
        # each draft step returns only its selection and keeps its hidden state on the device for the next draft.
        # FORMIC_SELECT=0: previous path (full rows downloaded, hidden states through the host).
        sel = self.tree_ready() and os.environ.get("FORMIC_SELECT", "1") != "0" and self.lp_rec is None   # logprobs: full rows
        k_samp = sampler.top_k if 0 < sampler.top_k <= native.SEL_CAP // 2 else 0
        k_verify = (1 if sampler.greedy else k_samp) if sel else 0
        k_draft = (k_samp if sample_drafts else 2) if sel else 0
        rid_map = None if (not use_dh or self.model.draft_identity) else self.model.draft_ids

        def mtp_step(toks, hids):
            """one MTP draft step -> (draft logits over rows or TopRow, token id of each row or None, hidden or None).
            hids None: chained step on the device (selection path)."""
            if k_draft:
                row, _ = self.model.mtp_forward_sel(self.state, toks, hids, k_draft, draft=use_dh)
                return row, rid_map, None
            if use_dh:
                dl, g = self.model.mtp_forward_draft(self.state, toks, hids)
                return dl, (None if self.model.draft_identity else self.model.draft_ids), g
            dl, g = self.model.mtp_forward(self.state, toks, hids, want_hidden=True)
            return dl, None, g

        PP = self.pass_prof; pc = time.perf_counter
        pending_row = None
        while len(out) < max_new_tokens:
            if self.cancel_requested:
                finish = "cancelled"; break
            if PP:
                PP.begin(); tq = pc()
            tok = pending if pending is not None else sampler(logits)
            if PP:
                PP.add("sample_py", pc() - tq)
            self._note(pending_row if pending is not None else logits, tok, sampler)
            pending = None; out.append(tok)
            if tok in stop_ids:
                finish = "stop"; break
            emit(tok)
            room = min(depth, max_new_tokens - len(out), self.ctx - len(self.tokens) - 2)
            if room <= 0:
                break
            ts = time.time()
            try:
                true_mtp_pos = self.state.mtp_pos + len(qn) + 1
                # --- chain of drafts (adaptive depth); per step: token, its draft distribution (None = point mass),
                #     top-1 probability, and the best alternative token with its probability (tree candidates)
                chain = []; probs = []; alts = []; cum = 1.0
                toks, hids = qn + [tok], qh + [pend_h]
                tc0 = pc(); tnat = 0.0
                while (len(chain) < room and not (adaptive and chain and cum < min_prob)
                       and not (len(chain) >= 7 and cum < self.mtp_ext_min_prob)):     # A5: beyond 8 nodes only if confident
                    tq = pc()
                    dl, rid, g = mtp_step(toks, hids)
                    tnat += pc() - tq
                    if PP:
                        PP.step()
                    if sample_drafts:
                        qi, qp = sampler.dist(dl, rid)
                        x = sampler.draw(qi, qp); q = (qi, qp)
                        o = np.argsort(-qp, kind="stable"); p1 = float(qp[o[0]])
                        alt = next(((int(qi[k]), float(qp[k])) for k in o[:2] if int(qi[k]) != x), None)
                    elif k_draft:                               # TopRow: argmax + best other candidate, p1 from the device
                        tid = (lambda r: int(r) if rid is None else int(rid[r]))
                        x = tid(dl.argmax); q = None; p1 = dl.top1_prob()
                        oth = [(float(v), int(i)) for i, v in zip(dl.ids, dl.vals) if int(i) != dl.argmax]
                        alt = None
                        if oth:
                            v2, i2 = max(oth, key=lambda z: (z[0], -z[1]))
                            alt = (tid(i2), p1 * float(np.exp(v2 - dl.maxv)))
                    else:
                        top2 = np.argpartition(dl, -2)[-2:]; top2 = top2[np.argsort(-dl[top2])]
                        tid = (lambda r: int(r) if rid is None else int(rid[r]))
                        x = tid(top2[0]); q = None
                        p1 = _top1_prob(dl) if (adaptive or trace is not None or tree_max) else 1.0
                        alt = (tid(top2[1]), p1 * float(np.exp(float(dl[top2[1]]) - float(dl[top2[0]]))))
                    chain.append((x, q)); probs.append(p1); alts.append((alt, cum)); cum *= p1
                    toks, hids = [x], (None if k_draft else [g])
                spec["mtp_s"] += time.time() - ts
                if PP:
                    PP.add("draft_native", tnat); PP.add("draft_py", pc() - tc0 - tnat); tq = pc()
                # --- tree: node 0 = tok, nodes 1..k = chain; alternatives at depth i (child of node i - 1) by value
                nodes = [tok] + [x for x, _ in chain]; parents = [-1] + list(range(len(chain)))
                children = {i: [(i + 1, chain[i][1])] for i in range(len(chain))}
                origin = ["r"] + ["m"] * len(chain)          # root, MTP chain, a = MTP alternative, g = n-gram (A7)
                n_alt = 0
                cap_nodes = min(self.mtp_max_nodes, 1 + max(0, min(self.mtp_max_nodes - 1, max_new_tokens - len(out), self.ctx - len(self.tokens) - 2)))
                # alternatives / branches: within the first 8 nodes, bounded by the context only (as before session 6)
                cap_alt = min(8, 1 + max(0, min(7, self.ctx - len(self.tokens) - 2)))

                def add_node(tokx, par, org, cap):
                    if len(nodes) >= cap or any(nodes[c] == tokx for c, _ in children.get(par, [])):
                        return None
                    nodes.append(int(tokx)); parents.append(par); origin.append(org)
                    children.setdefault(par, []).append((len(nodes) - 1, None))
                    return len(nodes) - 1

                def add_alts():
                    nonlocal n_alt
                    if not tree_max:
                        return
                    cand = sorted(((cprev * a[1], i, a[0]) for i, (a, cprev) in enumerate(alts) if a is not None), reverse=True)
                    budget = min(tree_max, cap_alt - len(nodes))
                    for v, i, a in cand:
                        if n_alt >= budget or v < self.mtp_tree_min:
                            break
                        if add_node(a, i, "a", cap_alt) is not None:
                            n_alt += 1

                def add_ngram(ng):
                    """A7: context continuation (prompt lookup) after tok: follows the MTP chain while it agrees, then
                    extends it (linear) or branches off (tree). Deterministic drafts, verified exactly like the others."""
                    d = 0
                    while d < len(ng) and d < len(chain) and ng[d] == chain[d][0]:
                        d += 1
                    par = d
                    if d < len(chain) and not tree_max_ok:
                        return
                    cap = cap_nodes if d == len(chain) else cap_alt   # a linear extension may use up to mtp_max_nodes
                    for x in ng[d:]:
                        nid = add_node(x, par, "g", cap)
                        if nid is None:
                            break
                        par = nid

                ng, nlen = ([], 0)
                if self.mtp_ngram:
                    ng, nlen = lookup_draft(prompt_ids + out, k=cap_nodes - 1, with_n=True)
                    for qx, x in enumerate(ng):                 # never propose an image marker
                        if x < 0:
                            ng = ng[:qx]; break
                tree_max_ok = bool(self.tree_ready())
                if ng and nlen >= 3:                             # long match: the continuation first
                    add_ngram(ng); add_alts()
                else:
                    add_alts()
                    if ng:
                        add_ngram(ng)
                linear = parents == list(range(-1, len(nodes) - 1))
                n_extra = len(nodes) - 1 - len(chain)
                if PP:
                    PP.add("tree_py", pc() - tq); tq = pc()
                if self._lp_on():                       # W2: row of node v comes after the path root -> v
                    def _path(v):
                        p_ = []
                        while v > 0:
                            p_.append(nodes[v]); v = parents[v]
                        return p_[::-1]
                    self.model.lp_arm(self.model.vocab, self.lp.tables([_path(v) for v in range(len(nodes))]))
                try:
                  if k_verify:
                    L, Hv = (self.model.forward_tree_sel(self.state, nodes, parents, k_verify, final_hidden=True) if not linear
                             else self.model.forward_spec_sel(self.state, nodes, k_verify, final_hidden=True))
                  elif not linear:
                    L, Hv = self.model.forward_tree(self.state, nodes, parents, final_hidden=True)
                  else:
                    L, Hv = self.model.forward_spec(self.state, nodes, final_hidden=True)
                finally:
                    if self._lp_on():
                        self.model.lp_disarm()
                if PP:
                    PP.add("verify_native", pc() - tq)
            except native.Cancelled:
                finish = "cancelled"; break
            spec["passes"] += 1; spec["drafted"] += len(nodes) - 1; spec["tree_nodes"] += n_alt
            spec["ngram_nodes"] += sum(1 for o in origin if o == "g")
            # --- exact acceptance walk from the root
            tq = pc()
            v = 0; path = [0]; r = 0; stopped = False; depth_i = 0
            while v in children and len(out) < max_new_tokens:
                ch = children[v]
                spec["reached"][min(depth_i, depth - 1)] += 1
                if self.sampling_spec == "compare" and not sampler.greedy:
                    # R5: the token the loop without speculation would draw from this row (one draw per emitted token, same
                    # generator), accepted if a child carries it: the output is the non-speculative one at equal seed
                    t = int(sampler(L[v])); k = next((i for i, (c_, _) in enumerate(ch) if nodes[c_] == t), -1)
                else:
                    k, t = sampler.verify_children(L[v], [(nodes[c], q) for c, q in ch])
                if k < 0:
                    pending = t; pending_row = L[v]; break
                self._note(L[v], nodes[ch[k][0]], sampler)
                v = ch[k][0]; path.append(v); r += 1; depth_i += 1
                spec["accepted_at"][min(depth_i - 1, depth - 1)] += 1
                if origin[v] == "a":
                    spec["tree_hits"] += 1
                elif origin[v] == "g":
                    spec["ngram_hits"] += 1
                d = nodes[v]; out.append(d)
                if d in stop_ids:
                    stopped = True; break
                emit(d)
            keep = 1 + (r - 1 if stopped else r)               # the stop token itself is never kept in the state
            kp = path[:keep]
            if PP:
                PP.add("accept_py", pc() - tq); tq = pc()
            if not linear:
                self.model.spec_commit_path(self.state, kp)
            else:
                self.model.spec_commit(self.state, keep)
            if PP:
                PP.add("commit_native", pc() - tq)
            self.tokens.extend(int(nodes[i]) for i in kp)
            self.state.mtp_pos = true_mtp_pos                  # drop the draft-only MTP positions
            qh = [Hv[i] for i in kp[:-1]]; qn = [int(nodes[i]) for i in kp[1:]]; pend_h = Hv[kp[-1]]
            if pending is None and not stopped and v not in children and len(out) < max_new_tokens:
                logits = L[v]                                  # walk reached a leaf: next token from its logits
            spec["accepted"] += r; spec["accepted_hist"][min(r, depth)] += 1
            if trace is not None:
                # accepted MTP-chain drafts of this pass (the chain is a prefix of the accepted path or not at all)
                trace.append(([round(float(p), 6) for p in probs], sum(1 for i in path[1:] if origin[i] == "m"), len(chain)))
            dt = time.time() - ts; spec["verify_s"] += dt
            times.extend([dt / (1 + r)] * (1 + r))
            if PP:
                PP.end(1 + r, len(nodes))
            if stopped:
                finish = "stop"; break
        self.mtp_q = (qh, qn, pend_h)
        self.last_logits = None
        t_gen = time.time() - t1
        info = self.model.info()
        stats = dict(prompt_tokens=len(prompt_ids), prefix_reused=start, prefix_mode=how, prefill_tokens=len(todo),
                     prefill_s=t_prefill, ttft_s=t_prefill + (pre["s"] if pre else 0.0), generated=len(out), gen_s=t_gen,
                     precapture_s=pre["s"] if pre else 0.0, precapture_graphs=pre["graphs"] if pre else 0,
                     decode_tok_s=(len(times) / sum(times)) if times else None,
                     inter_token_median_s=float(np.median(times)) if times else None,
                     inter_token_p95_s=float(np.percentile(times, 95)) if times else None,
                     finish=finish, t_linear=info["t_linear"], t_other=info["t_other"], weights_decoded=info["weights_decoded"],
                     speculation=dict(spec, mode="mtp"), peak=planner.process_peak_rss())
        s8 = self.model.gpu_s8_stats() if self.plan.get("mode_active") in ("gpu", "stream") else None
        if s8 and s8["pruned"]:
            stats["pruned_heads"] = s8["pruned"]; stats["prune_fallbacks"] = s8["prune_fallbacks"]
        if PP:
            stats["pass_profile"] = PP.summary()
        return out, stats

    def chat(self, messages, max_new_tokens, sampler, on_text=None, enable_thinking=None, reasoning_effort=None, tools=None, image_max_pixels=None):
        kw = {k: v for k, v in dict(enable_thinking=enable_thinking, reasoning_effort=reasoning_effort, tools=tools).items() if v is not None}
        ids, mm = self.prepare(messages, image_max_pixels=image_max_pixels, **kw)
        out, st = self.generate_ids(ids, max_new_tokens, sampler, on_text=on_text, mm=mm)
        if mm:
            st["vision"] = dict(images=mm["images"], visual_tokens=mm["visual_tokens"], vision_s=mm["vision_s"], grids=mm["grids"])
        text = self.fmt.decode([t for t in out if t not in self.fmt.eos_ids])
        return text, out, st


def split_reasoning(text, thinking_prompted=True):
    """Generated text after '<think>\\n' -> (reasoning_content, content), as the template re-renders it."""
    if "</think>" in text:
        r, c = text.split("</think>", 1)
        return r.strip(), c.strip()
    return (text.strip(), "") if thinking_prompted else ("", text.strip())
