"""Continuous batching (W4, decision D4): several requests share every GPU pass.

Inkling: one pass = fm_ink_batch over the active sequences (formic/ink/native.py InkModel.batch): every decoding sequence feeds its
last token, the sequences still in their prompt feed a chunk of it (prefill interleaved with decoding, within the rows of a pass).
Each row is bit-identical to the sequence running alone (criterion B1, tools/batch_test.py); each sequence draws its tokens with
its own generator from candidates computed by the single-pass kernel with its own temperature, so a request gives the same tokens
in a batch as alone at equal seed (B2 for the non-speculative path, tools/batch_api_test.py).

R1 (speculation in a batch): a sequence with speculation (n-grams or DSpark) proposes its drafts, the decoding rows of every
sequence and their drafts go through ONE verification pass (InkModel.batch mode "verify": every row computed, convolution logs per
sequence), each sequence draws its rows in order with its own generator and keeps its accepted prefix ("draw then compare", the
tokens of the loop without speculation at equal seed), then InkModel.batch_commit keeps each sequence's rows. The draft length of a
sequence is bounded by the rows left in the pass: the more sequences, the shorter the drafts (criterion BS1, tools/batch_spec_test.py).

F1 (R1): the drafts come from the MTP block, chained per sequence exactly as the engine alone (formic/engine.py _generate_mtp,
linear chain: no tree, no n-gram branch, no int4 draft head), the verification is Model.batch2(verify=True) (at most 16 rows in a
pass), each sequence keeps its accepted prefix with the acceptance rule of the request (greedy; sampled: exact rejection sampling,
the engine's default, or "draw then compare" with Sampling.sampling_spec = "compare"), then spec_commit per sequence; its MTP
queue (target hiddens of the positions the MTP block has not seen) is carried over as alone.

Requests the batch path does not take (exact top-k logprobs, images, CPU backend) run alone, between batches. The engine's worker
thread runs `step()` while sequences are active and admits new requests between passes."""
import time
import numpy as np
from .types import Event, EngineError


class _Job:
    __slots__ = ("req", "st", "sess", "ids", "todo", "out", "parser", "lp", "lps", "rng", "temp", "top_p", "top_k", "min_p", "eos",
                 "nx", "how", "reused", "t0", "t_first", "times", "lps_list", "done",
                 "drafter", "policy", "ctx", "spec", "sstats",
                 "mtp", "qh", "qn", "pend", "true_pos", "scheme", "oracle", "mm")


# TEST ONLY (tools/batch_spec_test.py, criterion BS1): speculation "test" = a drafter that proposes the reference continuation of the
# session (TEST_ORACLE[session name] = token list), with every 5th position corrupted (rejections), and a policy that always uses the
# room it is given. It exercises accepted runs, rejections and partial commits of every length; it is never chosen by the engine.
TEST_ORACLE = {}


class _OracleDrafter:
    fixed_cost = False

    def __init__(self, ref, prompt_len):
        self.ref, self.p0 = list(ref), int(prompt_len)

    def propose(self, context, k):
        o = len(context) - self.p0
        d = [t if (o + i) % 5 != 3 else (t + 1) for i, t in enumerate(self.ref[o:o + max(0, k)])]
        return d, 6


class _FullPolicy:
    max_draft = 15

    def choose(self, n, match_n, room):
        return max(0, min(n, room, self.max_draft))

    def observe_time(self, T, dt):
        pass

    def observe(self, match_n, B, acc):
        pass


class InkBatcher:
    def __init__(self, engine, be, max_seqs=8, tg=64):
        self.eng, self.be = engine, be
        self.max_seqs = int(max_seqs); self.tg = int(tg)
        self.owner = None; self.jobs = []
        self.stats = dict(passes=0, rows=0, max_active=0, admitted=0)

    # ---- admission
    def batchable(self, req):
        from .backend_ink import image_sources
        be = self.be; s = req.sampling
        spec = be.spec_default if req.speculation == "auto" else req.speculation
        if spec == "dspark" and not be.dspark:
            return False                            # served alone: it raises the explicit error there
        return (be.placement is not None and spec in ("off", "ngram", "dspark", "test") and not (s.logprobs and s.top_logprobs)
                and not image_sources(req.messages))

    def busy(self, sess):
        return any(j.sess is sess for j in self.jobs)

    def can_admit(self, req):
        sess = self.eng.sessions.get(req.session or "default")
        return sess is not None and not self.busy(sess) and len(self.jobs) < self.max_seqs

    def admit(self, req, st):
        be = self.be
        if self.owner is None:
            self.owner = be.new_state(tg=self.tg)          # paged with kv_paged: the owner holds no KV (only the pass scratch)
        sess = self.eng.sessions.get(req.session or "default")
        if sess is None:
            raise EngineError(f"unknown session {req.session!r}")
        be.check(req)
        j = _Job(); j.req, j.st, j.sess = req, st, sess
        j.ids = be.render(req); j.parser = be.output_parser(req)
        new, j.how, j.reused = be.prepare_state(req, sess, j.ids)
        j.todo = list(new); j.out = []; j.t0 = time.time(); j.t_first = None; j.times = []; j.done = False
        s = req.sampling
        j.temp = 0.0 if (s.greedy or s.temperature == 0) else (1.0 if s.temperature is None else float(s.temperature))
        j.top_p = 1.0 if s.top_p is None else float(s.top_p); j.top_k = int(s.top_k or 0); j.min_p = float(s.min_p or 0.0)
        if s.seed is not None or sess.rng is None:
            sess.rng = np.random.default_rng(s.seed)
        j.rng = sess.rng
        j.eos = set(be.eos) | set(req.stop_token_ids or [])
        j.lp = be.processor(req, j.ids)
        j.lps_list = [] if s.logprobs else None
        j.nx = None
        # R1: speculation of this sequence (its own drafter and policy; context = the whole conversation for the n-gram index)
        j.spec = be.spec_default if req.speculation == "auto" else req.speculation
        j.drafter = None; j.policy = None; j.ctx = list(j.ids); j.sstats = dict(passes=0, verify_passes=0, drafted=0, accepted=0)
        if j.spec == "test":                        # TEST ONLY (see TEST_ORACLE)
            j.drafter = _OracleDrafter(TEST_ORACLE.get(req.session or "default", []), len(j.ids)); j.policy = _FullPolicy()
        if j.spec in ("ngram", "dspark"):
            import os
            from ..ink.spec import NgramDrafter, SpecPolicy
            if sess.policy is None:
                mx = be.spec_max or int(os.environ.get("FORMIC_INK_SPEC_MAX", "7" if j.spec == "dspark" else "8"))
                sess.policy = SpecPolicy(max_draft=mx)
            j.policy = sess.policy
            if j.spec == "dspark":
                from ..ink.dspark import DSparkDrafter
                j.drafter = DSparkDrafter(m=be.m, st=sess.st)
            else:
                j.drafter = NgramDrafter()
        self.jobs.append(j); self.stats["admitted"] += 1
        self.stats["max_active"] = max(self.stats["max_active"], len(self.jobs))

    # ---- one pass
    def _drafts(self, j, room):
        """drafts of a decoding sequence (R1): its drafter and policy, at most `room` tokens"""
        if j.drafter is None or room <= 0:
            return [], 0, 0
        pol = j.policy
        if getattr(j.drafter, "fixed_cost", False):
            pol.charge_draft = True
            if not pol.worth_drafting(j.drafter.match_n, room):
                return [], 0, 0
            tp = time.perf_counter(); d, mn = j.drafter.propose(j.ctx, pol.max_draft); pol.observe_draft(time.perf_counter() - tp)
        else:
            d, mn = j.drafter.propose(j.ctx, pol.max_draft)
        B = pol.choose(len(d), mn, room)
        return list(d[:B]), mn, B

    def step(self):
        from .logits import combine_tables, logprobs_from_candidates, logprobs_from_row, row_tables
        from ..ink.cli import sample, sample_candidates
        be, m = self.be, self.be.m
        cancelled = self.eng._cancelled
        for j in list(self.jobs):                   # cancelled before their next pass
            if j.req.request_id in cancelled:
                self._finish(j, "cancelled")
        if not self.jobs:
            return
        dec = [j for j in self.jobs if j.nx is not None]
        spec_jobs = [j for j in dec if j.drafter is not None]
        # R1 load policy: every decoding sequence gets one row; the rows left (at most 16 per sequence, its verification size) are
        # shared by the speculating sequences -- the more sequences in the batch, the shorter the drafts
        drafts = {}
        if spec_jobs:
            spare = max(0, self.tg - len(dec))
            share = min(15, spare // len(spec_jobs))
            for j in spec_jobs:
                room = min(share, j.sess.st.max_ctx - j.sess.st.pos - 1)
                d, mn, B = self._drafts(j, room)
                if B > 0:
                    drafts[id(j)] = (d, mn)
        ver = bool(drafts)
        items = []; rows = 0
        for j in dec:                               # decoding sequences first: their last token (+ drafts)
            d = drafts.get(id(j), ([], 0))[0]
            items.append((j, [j.nx] + d, True)); rows += 1 + len(d)
        ds_cap = None
        if be.dspark or ver:
            ds_cap = 16                             # the DSpark context / the verification logs of a state hold up to 16 rows
        for j in self.jobs:                         # then prompt chunks in the remaining rows
            if j.nx is None and j.todo:
                budget = self.tg - rows
                if budget <= 0:
                    break
                n = min(len(j.todo), budget, ds_cap or budget)
                items.append((j, j.todo[:n], n == len(j.todo))); rows += n
        if not items:
            return
        if ver:                                     # processor tables: one per ROW (row q of a sequence counts its drafts before it)
            parts = []
            for j, tk, outp in items:
                act = j.lp is not None and j.lp.active()
                if outp and j.nx is not None and act:
                    d = tk[1:]; parts += row_tables(j.lp.tables([d[:q] for q in range(len(d) + 1)]))
                elif outp and act:
                    parts += [None] * (len(tk) - 1) + [j.lp.tables([()])]
                else:
                    parts += [None] * len(tk)
        else:
            parts = [(j.lp.tables([()]) if (j.lp is not None and j.lp.active() and outp) else None) for j, _, outp in items]
        temps = [j.temp if j.temp > 0 else 1.0 for j, _, _ in items]
        armed = any(p is not None for p in parts)
        t = time.time()
        if armed:
            m.lp_arm(m.vocab, combine_tables(m.vocab, parts))
        states = [j.sess.st for j, _, _ in items]
        try:
            res = m.batch(self.owner, states, [tk for _, tk, _ in items], "verify" if ver else "sample", temperature=temps)
        except RuntimeError as ex:
            for j, _, _ in items:
                self._fail(j, ex)
            return
        finally:
            if armed:
                m.lp_disarm()
        dt = time.time() - t
        self.stats["passes"] += 1; self.stats["rows"] += rows
        if ver:
            self.stats["verify_passes"] = self.stats.get("verify_passes", 0) + 1
        keep = []; r0 = 0; done = []
        for k, (j, tk, outp) in enumerate(items):
            nrow = len(tk) if ver else 1
            jrows = res[r0:r0 + nrow] if ver else [res[k]]
            r0 += nrow
            if j.nx is None:
                j.todo = j.todo[len(tk):]
            if not outp:
                keep.append(len(tk)); continue
            d = tk[1:] if (ver and j.nx is not None) else []
            if j.nx is None and ver:                # last chunk of a prompt in a verification pass: its last row only
                jrows = jrows[-1:]
            n_keep = len(tk) if j.nx is None else 0
            stop = False
            for i, r in enumerate(jrows):
                ci, cv, mx, tail = r
                if j.temp <= 0:                    # greedy: numpy argmax (lowest id among the maxima), as the device argmax
                    x = int(np.argmax(cv)) if ci is None else int(ci[cv == cv.max()].min())
                elif ci is None:
                    x = sample(cv, j.temp, j.top_p, top_k=j.top_k, rng=j.rng, min_p=j.min_p)
                else:
                    x = sample_candidates(ci, cv, mx, tail, j.temp, j.top_p, top_k=j.top_k, rng=j.rng, min_p=j.min_p)
                if j.lps_list is not None:
                    T_lp = j.temp if j.temp > 0 else 1.0
                    j.lps_list.append(logprobs_from_row(cv, x, 0, T_lp) if ci is None else logprobs_from_candidates(ci, cv, mx, tail, x, 0, T_lp))
                if j.lp is not None and j.lp.active():
                    j.lp.push(x)
                if j.t_first is None:
                    j.t_first = time.time()
                else:
                    j.times.append(dt)
                j.out.append(x); j.ctx.append(x)
                if j.nx is not None:
                    n_keep = i + 1
                ev = dict(kind="token", token_ids=[x])
                if j.lps_list is not None:
                    ev["logprobs"] = be._lp_entry(x, j.lps_list[-1])
                self.eng._emit(j.st, [ev] + j.parser.feed(x))
                if x in j.eos or len(j.out) >= j.req.max_tokens or j.parser.stopped or j.req.request_id in cancelled:
                    stop = True
                if i < len(d) and x == d[i] and not stop:
                    continue
                break
            if d:
                acc = n_keep - 1
                j.sstats["verify_passes"] += 1; j.sstats["drafted"] += len(d); j.sstats["accepted"] += acc
                j.policy.observe_time(len(d) + 1, dt); j.policy.observe(drafts[id(j)][1], len(d), acc)
            j.sstats["passes"] += 1
            keep.append(n_keep)
            if stop:
                done.append(j)
            else:
                j.nx = j.out[-1]
        if ver:
            try:
                m.batch_commit(self.owner, states, keep)
            except RuntimeError as ex:
                for j, _, _ in items:
                    self._fail(j, ex)
                return
        for j in done:
            x = j.out[-1]
            fin = ("stop" if j.parser.stopped else ("cancelled" if j.req.request_id in cancelled else
                   (("tool_calls" if j.parser.calls else "stop") if x in j.eos else "length")))
            self._finish(j, fin)

    def _finish(self, j, finish):
        if j in self.jobs:
            self.jobs.remove(j)
        j.sess.fed = list(j.ids) + j.out[:-1] if j.out else (list(j.ids[:len(j.ids) - len(j.todo)]))
        if not j.out and j.todo:                   # cancelled during its prompt: the state holds the fed part only
            j.sess.fed = list(j.ids[:len(j.ids) - len(j.todo)])
        ev = j.parser.finish()
        if ev:
            self.eng._emit(j.st, ev)
        gen_s = (time.time() - j.t_first) if j.t_first else 0.0
        st = dict(prompt_tokens=len(j.ids), prefix_reused=j.reused, prefix_mode=j.how, prefill_tokens=len(j.ids) - j.reused,
                  prefill_s=(j.t_first - j.t0) if j.t_first else None, ttft_s=(j.t_first - j.t0) if j.t_first else None,
                  generated=len(j.out), gen_s=gen_s, decode_tok_s=(len(j.times) / sum(j.times)) if j.times else None,
                  batched=True, prompt_ids=list(j.ids))
        if getattr(j, "drafter", None) is not None:
            st["speculation"] = dict(mode=j.spec, **j.sstats)
        self.eng._complete(j.req, j.st, j.out, st, finish, j.parser, j.lps_list)

    def _fail(self, j, ex):
        if j in self.jobs:
            self.jobs.remove(j)
        j.sess.st.reset(); j.sess.fed = []
        self.eng._error(j.req, j.st, EngineError(str(ex), "server_error"))

    def close(self):
        if self.owner is not None:
            self.owner.free(); self.owner = None


class F1Batcher:
    """F1: one pass = fm_batch over the active sequences (formic/native.py Model.batch). Each conversation slot gets its own state
    (the single path keeps the engine's state); each request draws with its own sampler from the device selection of its row
    (K = its top-k; 1 in greedy mode) -- the same draws as the full row (tests/test_select_rows.py)."""

    def __init__(self, engine, be, max_seqs=8, rows=64):
        self.eng, self.be = engine, be
        self.max_seqs = min(int(max_seqs), 16); self.rows = min(int(rows), 64)
        self.jobs = []; self.stats = dict(passes=0, rows=0, max_active=0, admitted=0)

    def batchable(self, req):
        e = self.be.eng; s = req.sampling
        spec = self.be.loaded_spec if req.speculation == "auto" else req.speculation
        # R1: MTP in a batch = the engine's linear chain only (a tree, n-gram branches, the int4 draft head or sampled drafts run alone)
        mtp_ok = (spec in ("mtp", "test") and self.be.loaded_spec == "mtp" and not e.mtp_tree and not e.mtp_ngram and e.draft_head is None
                  and not e.mtp_sample_drafts)
        # R1 (BM1): images are taken (vision tower at admission, image rows and mRoPE positions per sequence in the pass)
        return (e.plan.get("mode_active") in ("gpu", "stream") and e.model.graph_active and (spec == "off" or mtp_ok) and not s.logprobs
                and (s.sampling_spec or "reject") in ("reject", "compare"))

    def busy(self, sess):
        return any(j.sess is sess for j in self.jobs)

    def can_admit(self, req):
        sess = self.eng.sessions.get(req.session or "default")
        return sess is not None and not self.busy(sess) and len(self.jobs) < self.max_seqs

    def admit(self, req, st):
        from ..native import SEL_CAP
        be = self.be; e = be.eng
        sess = self.eng.sessions.get(req.session or "default")
        if sess is None:
            raise EngineError(f"unknown session {req.session!r}")
        be.check(req)
        ids, mm, thinking = be.render(req)
        if len(ids) + req.max_tokens > e.ctx:
            raise EngineError(f"prompt ({len(ids)} tokens) + max_tokens ({req.max_tokens}) > ctx-size {e.ctx}: refusing to truncate",
                              code="context_length_exceeded")
        if getattr(sess, "bst", None) is None:
            sess.bst = self.be.new_state(); sess.bfed = []        # paged with kv_paged (R1)
        j = _Job(); j.req, j.st, j.sess, j.ids = req, st, sess, list(ids)
        spec = be.loaded_spec if req.speculation == "auto" else req.speculation
        j.mm = mm                                                  # BM1: image prompt (as alone: no MTP with images)
        j.mtp = spec in ("mtp", "test") and mm is None; j.scheme = req.sampling.sampling_spec or "reject"
        # TEST ONLY (BS1 on truncated graphs, where the MTP block never guesses right): the real MTP chain runs, then its tokens are
        # replaced by the reference continuation with every 5th draft corrupted (accepted runs, rejections, partial commits)
        j.oracle = list(TEST_ORACLE.get(req.session or "default", [])) if spec == "test" else None
        q = getattr(sess, "bmtp", None)
        if ids[:len(sess.bfed)] == sess.bfed and len(ids) > len(sess.bfed):
            j.how = "reuse" if sess.bfed else "fresh"
            # MTP: the queue is only valid for an untouched continuation of the same state (as the engine alone)
            if j.mtp and sess.bfed and (q is None or sess.bst.mtp_pos != len(sess.bfed) - 1 - len(q[1])):
                sess.bst.reset(); sess.bfed = []; j.how = "reset-mtp"; q = None
        else:
            sess.bst.reset(); sess.bfed = []; j.how = "fresh"; q = None
        sess.bmtp = None                                           # set again when an MTP request ends
        j.qh, j.qn, j.pend = (list(q[0]), list(q[1]), q[2]) if (j.mtp and q is not None) else ([], [], None)
        j.sstats = dict(passes=0, verify_passes=0, drafted=0, accepted=0)
        j.reused = len(sess.bfed); j.todo = list(ids[len(sess.bfed):]); j.out = []
        j.parser = be.output_parser(req, thinking)
        j.rng = be.sampler(req.sampling, sess)                     # the request's Sampler (session generator semantics)
        smp = j.rng
        j.temp = 0.0 if smp.greedy else smp.temperature
        j.top_k = 1 if smp.greedy else (smp.top_k if 0 < smp.top_k <= SEL_CAP // 2 else 0)
        j.eos = set(e.fmt.eos_ids) | set(req.stop_token_ids or [])
        j.lp = be.processor(req, ids, thinking)
        j.nx = None; j.t0 = time.time(); j.t_first = None; j.times = []; j.lps_list = None; j.done = False
        self.jobs.append(j); self.stats["admitted"] += 1
        self.stats["max_active"] = max(self.stats["max_active"], len(self.jobs))

    def _chain(self, j, tok, room):
        """MTP drafts of a decoding sequence: the engine's linear chain (formic/engine.py _generate_mtp), same stopping rules"""
        import os
        from ..engine import _top1_prob
        e = self.be.eng; m = e.model; st = j.sess.bst
        sel = e.tree_ready() and os.environ.get("FORMIC_SELECT", "1") != "0"
        adaptive = e.mtp_min_prob > 0
        j.true_pos = st.mtp_pos + len(j.qn) + 1
        chain = []; cum = 1.0
        toks, hids = j.qn + [tok], j.qh + [j.pend]
        while (len(chain) < room and not (adaptive and chain and cum < e.mtp_min_prob)
               and not (len(chain) >= 7 and cum < e.mtp_ext_min_prob)):
            if sel:
                row, _ = m.mtp_forward_sel(st, toks, hids, 2)
                x = int(row.argmax); p1 = row.top1_prob(); toks, hids = [x], None
            else:
                dl, g = m.mtp_forward(st, toks, hids, want_hidden=True)
                top2 = np.argpartition(dl, -2)[-2:]; top2 = top2[np.argsort(-dl[top2])]
                x = int(top2[0]); p1 = _top1_prob(dl) if adaptive else 1.0; toks, hids = [x], [g]
            chain.append(x); cum *= p1
        if j.oracle is not None:                    # TEST ONLY (see TEST_ORACLE)
            o = len(j.out)
            ref = j.oracle[o:o + len(chain)]
            chain = [t if (o + i) % 5 != 3 else (t + 1) for i, t in enumerate(ref)]
        return chain

    def _accept(self, j, row, d):
        """acceptance of the deterministic draft d at a verified row -> (accepted, token emitted at this row)"""
        smp = j.rng
        if not smp.greedy and j.scheme == "compare":
            t = int(smp(row)); return t == d, t
        k, t = smp.verify_children(row, [(d, None)])
        return k == 0, int(t)

    def step(self):
        from .logits import combine_tables, row_tables
        e = self.be.eng; m = e.model
        cancelled = self.eng._cancelled
        for j in list(self.jobs):
            if j.req.request_id in cancelled:
                self._finish(j, "cancelled")
        if not self.jobs:
            return
        dec = [j for j in self.jobs if j.nx is not None]
        # R1: MTP drafts; a verification pass holds at most 16 rows (Tlog): one per decoding sequence, the rest shared by the
        # speculating ones (the more sequences, the shorter the drafts)
        drafts = {}
        sp = [j for j in dec if j.mtp]
        if sp:
            share = min(15, max(0, 16 - len(dec)) // len(sp))
            for j in sp:
                room = min(e.mtp_depth, share, j.req.max_tokens - len(j.out), e.ctx - len(j.sess.bfed) - 2)
                if room > 0:
                    try:
                        d = self._chain(j, j.nx, room)
                    except RuntimeError as ex:
                        self._fail(j, ex); continue
                    if d:
                        drafts[id(j)] = d
        ver = bool(drafts)
        cap = 16 if ver else self.rows
        items = []; rows = 0
        for j in self.jobs:
            if j.nx is not None:
                d = drafts.get(id(j), [])
                items.append((j, [j.nx] + d, True)); rows += 1 + len(d)
        for j in self.jobs:
            if j.nx is None and j.todo:
                budget = cap - rows
                if budget <= 0 or len(items) >= 16:
                    break
                n = min(len(j.todo), budget)
                items.append((j, j.todo[:n], n == len(j.todo))); rows += n
        if not items:
            return
        if ver:                                     # processor tables: one per ROW (row q of a sequence counts its drafts before it)
            parts = []
            for j, tk, outp in items:
                act = j.lp is not None and j.lp.active()
                if outp and j.nx is not None and act:
                    d = tk[1:]; parts += row_tables(j.lp.tables([d[:q] for q in range(len(d) + 1)]))
                elif outp and act:
                    parts += [None] * (len(tk) - 1) + [j.lp.tables([()])]
                else:
                    parts += [None] * len(tk)
        else:
            parts = [(j.lp.tables([()]) if (j.lp is not None and j.lp.active() and outp) else None) for j, _, outp in items]
        Ks = [j.top_k for j, _, _ in items]
        need_fh = any(j.mtp for j, _, _ in items)
        feeds, mms = [], []                        # BM1: image prompts feed their real ids, image vectors and mRoPE positions
        for j, tk, _ in items:
            if j.mm is not None and j.nx is None:
                p0 = len(j.ids) - len(j.todo); p1 = p0 + len(tk); x = j.mm
                feeds.append(list(x["real"][p0:p1])); mms.append((x["embeds"][p0:p1], x["mask"][p0:p1], x["pos3"][p0:p1]))
            else:
                feeds.append(tk); mms.append(None)
        has_mm = any(x is not None for x in mms)
        armed = any(p is not None for p in parts)
        t = time.time()
        if armed:
            m.lp_arm(m.vocab, combine_tables(m.vocab, parts))
        states = [j.sess.bst for j, _, _ in items]
        try:
            if ver or need_fh or has_mm:
                res, fh = m.batch2(states, feeds, Ks, verify=ver, want_fh=need_fh, mm=mms if has_mm else None)
            else:
                res = m.batch(states, feeds, Ks); fh = None
        except RuntimeError as ex:
            for j, _, _ in items:
                self._fail(j, ex)
            return
        finally:
            if armed:
                m.lp_disarm()
        dt = time.time() - t
        self.stats["passes"] += 1; self.stats["rows"] += rows
        if ver:
            self.stats["verify_passes"] = self.stats.get("verify_passes", 0) + 1
        keep = []; done = []; r0 = 0; f0 = 0
        for k, (j, tk, outp) in enumerate(items):
            nrow = len(tk) if ver else 1
            jrows = res[r0:r0 + nrow]; r0 += nrow
            fhs = fh[f0:f0 + len(tk)] if fh is not None else None; f0 += len(tk)
            if j.nx is None:                        # prompt chunk: all its rows are kept
                j.todo = j.todo[len(tk):]; keep.append(len(tk)); j.sess.bfed = j.sess.bfed + list(tk)
                if j.mm is not None and not j.todo:
                    j.sess.bst.rope_delta = int(j.mm["delta"])      # text after the images (as Engine.feed_mm)
                if j.mtp:
                    if j.pend is None:
                        j.qh = list(fhs[:-1]); j.qn = list(tk[1:])
                    else:
                        j.qh = j.qh + [j.pend] + list(fhs[:-1]); j.qn = j.qn + list(tk)
                    j.pend = fhs[-1]
                if not outp:
                    continue
                fin = self._new_token(j, int(j.rng(jrows[-1])), dt, cancelled)
                if fin:
                    done.append((j, fin))
                continue
            d = tk[1:]
            r = 0; stopped = False; pending = None
            while r < len(d) and len(j.out) < j.req.max_tokens:          # exact acceptance walk from the root (engine order)
                acc, tt = self._accept(j, jrows[r], d[r])
                if not acc:
                    pending = tt; break
                if j.lp is not None and j.lp.active():
                    j.lp.push(d[r])
                r += 1; j.out.append(d[r - 1]); j.times.append(dt / (1 + len(d)))
                if d[r - 1] in j.eos:
                    stopped = True; break
                self.eng._emit(j.st, [dict(kind="token", token_ids=[d[r - 1]])] + j.parser.feed(d[r - 1]))
            n_keep = 1 + (r - 1 if stopped else r)
            keep.append(n_keep); j.sess.bfed = j.sess.bfed + list(tk[:n_keep])
            if d:
                j.sstats["verify_passes"] += 1; j.sstats["drafted"] += len(d); j.sstats["accepted"] += r
            j.sstats["passes"] += 1
            if j.mtp:
                if d:                               # the MTP block saw every queued pair: queue = the accepted path
                    j.qh = list(fhs[:n_keep - 1]); j.qn = list(tk[1:n_keep]); j.pend = fhs[n_keep - 1]
                else:
                    j.qh = j.qh + [j.pend]; j.qn = j.qn + [tk[0]]; j.pend = fhs[0]
            if stopped:
                done.append((j, "tool_calls" if j.parser.calls else "stop")); continue
            if j.parser.stopped:
                done.append((j, "stop")); continue
            if len(j.out) >= j.req.max_tokens:
                done.append((j, "length")); continue
            if j.req.request_id in cancelled:
                done.append((j, "cancelled")); continue
            x = pending if pending is not None else int(j.rng(jrows[len(d)]))
            fin = self._new_token(j, x, dt, cancelled)
            if fin:
                done.append((j, fin))
        if ver:
            try:
                for (j, tk, _), n_keep in zip(items, keep):
                    m.spec_commit(j.sess.bst, n_keep)
                    if j.nx is not None and id(j) in drafts:
                        j.sess.bst.mtp_pos = j.true_pos       # drop the draft-only MTP positions
            except RuntimeError as ex:
                for j, _, _ in items:
                    self._fail(j, ex)
                return
        for j, fin in done:
            self._finish(j, fin)

    def _new_token(self, j, x, dt, cancelled):
        """a token drawn from a row (not a draft): emitted, becomes the next input -> finish reason or None"""
        if j.lp is not None and j.lp.active():
            j.lp.push(x)
        if j.t_first is None:
            j.t_first = time.time()
        else:
            j.times.append(dt)
        j.out.append(x)
        if x in j.eos:
            return "tool_calls" if j.parser.calls else "stop"
        self.eng._emit(j.st, [dict(kind="token", token_ids=[x])] + j.parser.feed(x))
        if len(j.out) >= j.req.max_tokens or j.parser.stopped or j.req.request_id in cancelled:
            return "stop" if j.parser.stopped else ("cancelled" if j.req.request_id in cancelled else "length")
        j.nx = x
        return None

    def _finish(self, j, finish):
        if j in self.jobs:
            self.jobs.remove(j)
        ev = j.parser.finish()
        if ev:
            self.eng._emit(j.st, ev)
        gen_s = (time.time() - j.t_first) if j.t_first else 0.0
        st = dict(prompt_tokens=len(j.ids), prefix_reused=j.reused, prefix_mode=j.how, prefill_tokens=len(j.ids) - j.reused,
                  prefill_s=(j.t_first - j.t0) if j.t_first else None, ttft_s=(j.t_first - j.t0) if j.t_first else None,
                  generated=len(j.out), gen_s=gen_s, decode_tok_s=(len(j.times) / sum(j.times)) if j.times else None,
                  finish=finish, batched=True, prompt_ids=list(j.ids))
        if j.mtp:
            st["speculation"] = dict(mode="mtp", scheme=j.scheme, **j.sstats)
            if j.pend is not None:
                j.sess.bmtp = (list(j.qh), list(j.qn), j.pend)
        self.eng._complete(j.req, j.st, j.out, st, finish, j.parser, None)

    def _fail(self, j, ex):
        if j in self.jobs:
            self.jobs.remove(j)
        j.sess.bst.reset(); j.sess.bfed = []
        self.eng._error(j.req, j.st, EngineError(str(ex), "server_error"))

    def close(self):
        for sname, sess in list(self.eng.sessions.items()):
            if getattr(sess, "bst", None) is not None:
                sess.bst = None
