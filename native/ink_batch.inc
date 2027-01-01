// ------------------------------------------------------------------------------------------------ W4: batch passes (Inkling)
// One GPU pass over the tokens of several sequences (continuous batching). Segments and identity: see InkSeg in ink_gpu_host.inc.
// The owner is an InkState used only as the scratch of the batch passes (its KV is never read): its max_ctx must be >= every
// sequence's (attention scratch sizes) and its rows per pass (fm_ink_state_new_tg) >= the total of the pass.

// DSpark context of segment rows r0 .. r0 + T - 1 of a batch pass (ink_ds_push reads the state's own pass buffers)
static bool ink_ds_push_rows(InkModel& m, InkState& S, int T, int pos0, InkGState& src, int r0) {
    InkDS& D = *m.ig->ds; GpuBackend& G = *m.gpu;
    if (!ink_ds_state(m, S)) return false;
    InkDSState& d = *S.g->ds; const int H = D.H, KD = D.nkv * D.hd, NA = (int)src.hb.size();
    if (pos0 != d.pushed) { set_err("dspark: context positions out of order"); return false; }
    if (T > S.g->tg) { set_err("dspark: batch segment longer than the state's pass"); return false; }
    CUdeviceptr tp[4];
    for (int k = 0; k < 4; k++) tp[k] = (D.taps[k] >= NA ? src.fxn : src.hb[D.taps[k] - 1]) + (CUdeviceptr)((size_t)r0 * H * 4);
    for (int l = 0; l < D.L; l++) {
        DsMixPH mp{ { tp[0], tp[1], tp[2], tp[3] }, H, D.alpha + (CUdeviceptr)(l * 4 * 4), D.dfl[l], d.ctx, H, H, D.eps };
        if (!ink_ds_launch(G, D.f_mix, T, 1, 256, &mp)) return false;
        DJ jobs[2] = { { D.kc[l], d.ctx, H, d.kraw, KD }, { D.vc[l], d.ctx, H, d.vraw, KD } };
        if (!glin(m, jobs, 2, T)) { set_err(G.err); return false; }
        DsNRPH nr{ d.kraw, KD, D.knc[l], d.kn, KD, d.kc[l], KD, pos0, D.hd, 1, D.invf, D.eps };
        if (!ink_ds_launch(G, D.f_nr, T, D.nkv, 64, &nr)) return false;
        CUdeviceptr vr = d.vraw, vcache = d.vc[l]; int ld = KD, p0 = pos0, n = KD; void* args[] = { &vr, &ld, &vcache, &ld, &p0, &n };
        if (!G.check(G.launch(D.f_store, T, 1, 1, 256, 1, 1, 0, G.s_comp, args), "dspark store")) { set_err(G.err); return false; }
    }
    {   CUdeviceptr t[4]; for (int k = 0; k < 4; k++) t[k] = tp[k] + (CUdeviceptr)((size_t)(T - 1) * H * 4);
        DsMixPH mp{ { t[0], t[1], t[2], t[3] }, H, D.alpha + (CUdeviceptr)(D.L * 4 * 4), D.mnorm, d.f, H, H, D.eps };
        if (!ink_ds_launch(G, D.f_mix, 1, 1, 256, &mp)) return false; }
    d.pushed = pos0 + T;
    return true;
}

// a state whose GPU pass holds up to tg rows (owner of batch passes); tg in 16..64
FM_API void* fm_ink_state_new_tg(void* p, int max_ctx, int tg) {
    InkModel& m = INK(p);
    void* s = fm_ink_state_new(p, max_ctx);
    if (!s || !m.use_gpu) return s;
    g_ink_alloc_tg = tg; const bool ok = ink_gstate_alloc(m, *(InkState*)s); g_ink_alloc_tg = 0;
    if (!ok) { fm_ink_state_free(s); return nullptr; }
    return s;
}
FM_API int fm_ink_state_tg(void* s) { InkState& S = *(InkState*)s; return S.g ? S.g->tg : 0; }

// one batch pass. tok_off[ns + 1] / toks: the new tokens of each sequence (>= 1 each). mode 0: logits of the last row of each
// sequence -> logits [ns x V]; 1: argmax -> ids [ns]; 2: sampling candidates as fm_ink_verify mode 1 (ci / cv [ns x INK_SCAP],
// full [ns x V], info [ns x 4]). The armed logits processor (lp.inc) applies to these ns rows (table row k = sequence k).
FM_API int fm_ink_batch2(void* p, void* owner, int ns, void** states, const int32_t* tok_off, const int32_t* toks, int mode, const float* temps,
                         float cut, float* logits, int32_t* ids, int32_t* ci, float* cv, float* full, double* info);
FM_API int fm_ink_batch(void* p, void* owner, int ns, void** states, const int32_t* tok_off, const int32_t* toks, int mode, float temperature,
                        float cut, float* logits, int32_t* ids, int32_t* ci, float* cv, float* full, double* info) {
    std::vector<float> t((size_t)std::max(ns, 1), temperature);
    return fm_ink_batch2(p, owner, ns, states, tok_off, toks, mode, t.data(), cut, logits, ids, ci, cv, full, info);
}
// temps[k]: temperature of row k (mode 2; <= 0 -> 1): the candidates of each row come from the single-pass kernel ink_samp with
// that row's temperature, exactly as fm_ink_forward_sample computes them for the sequence alone
FM_API int fm_ink_batch2(void* p, void* owner, int ns, void** states, const int32_t* tok_off, const int32_t* toks, int mode, const float* temps,
                         float cut, float* logits, int32_t* ids, int32_t* ci, float* cv, float* full, double* info) {
    InkModel& m = INK(p); InkState& O = *(InkState*)owner; const fm_ink_config& c = m.c;
    if (!m.use_gpu) { set_err("fm_ink_batch needs the GPU graph"); return -1; }
    if (ns < 1 || tok_off[0] != 0) { set_err("batch: bad segment table"); return -1; }
    const int T = tok_off[ns];
    const bool ver = mode == 3;                      // R1: batched verification (every row, pass pending until fm_ink_batch_commit)
    if (ver && m.c.conv_k < 2) { set_err("batched verification: convolution kernel < 2 not supported"); return -1; }
    if (!O.g && !ink_gstate_alloc(m, O)) return -1;
    InkGState& g = *O.g;
    if (T > g.tg || ns > g.tg) { set_err("batch: more rows than the owner's pass (" + std::to_string(g.tg) + ")"); return -1; }
    std::vector<InkSeg> segs((size_t)ns); std::vector<int> posv((size_t)ns);
    for (int k = 0; k < ns; k++) {
        InkState& S = *(InkState*)states[k]; const int n = tok_off[k + 1] - tok_off[k];
        if (n < 1) { set_err("batch: every sequence needs >= 1 token"); return -1; }
        if (&S == &O) { set_err("batch: the owner cannot be a sequence of the batch"); return -1; }
        for (int j = 0; j < k; j++) if (segs[j].S == &S) { set_err("batch: a state appears twice"); return -1; }
        if (S.max_ctx > O.max_ctx || S.kv16 != O.kv16) { set_err("batch: a state is larger than the owner or has another KV format"); return -1; }
        if (S.pos + n > S.max_ctx) { set_err("context full"); return -1; }
        if (S.g && S.g->pend) { set_err("batch: a verification pass is pending"); return -1; }
        if (!S.g && !ink_gstate_alloc(m, S)) return -1;
        if (S.g->kv8) { set_err("batch: this placement keeps one conversation (keys and values in 8 bits); FORMIC_INK_KV8=0 for several"); return -1; }
        if (S.g_zero) { if (!ink_gstate_zero(m, S)) return -1; S.g_zero = false; }
        if (m.ig && m.ig->ds && m.ig->ds->ready && n > S.g->tg) { set_err("batch: segment longer than the state's pass (DSpark context)"); return -1; }
        if (ver && (n > 16 || n > S.g->tg)) { set_err("batched verification: 1..16 rows per sequence (and <= its pass)"); return -1; }
        if (!ink_pages_ensure(m, S, S.pos + n)) return -1;                          // R1 (paged state only)
        segs[(size_t)k] = InkSeg{ &S, tok_off[k], n }; posv[(size_t)k] = S.pos;
    }
    for (int t = 0; t < T; t++) if (toks[t] < 0 || toks[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; const double t0 = now_s();
    std::vector<float> E((size_t)T * c.hidden); embed_rows(m, toks, T, E.data());
    if (!G.check(a.cuMemcpyHtoDAsync(g.X0, E.data(), E.size() * 4, G.s_comp), "embed upload")) { set_err(G.err); return -1; }
    for (int k = 0; k < ns; k++)
        if (!G.check(a.cuMemcpyHtoDAsync(segs[(size_t)k].S->g->pos, &posv[(size_t)k], 4, G.s_comp), "pos upload")) { set_err(G.err); return -1; }
    g.cur_end = 0;
    // R1 (CG1): the pass through the CUDA graph of its key (FORMIC_BATCH_GRAPH=1, as F1: f1_batch.inc). Every per-pass value the
    // kernels read is in device memory (embeddings in the owner's X0, base positions in each state's pos, page tables); the key holds
    // the rows, the verification flag, the switches and, per sequence, its state and buffers, rows and attention variant (bucket).
    // Captured at the second sighting of a key; direct launches otherwise. Bit-identical: tools/test_batch_graph.py --model inkling.
    bool ok;
    g_ink_segs = &segs;
    if (batch_graph_on() && G.graphs_on && G.graphs_avail && m.ink_graphs) {
        uint64_t key = 1469598103934665603ULL;
        for (uint64_t v : { (uint64_t)T, (uint64_t)ver, (uint64_t)ns, (uint64_t)ink_fast_bits(), (uint64_t)G.graph_epoch }) fnv_mix(key, v);
        for (const InkSeg& sg : segs) {
            const InkGState& q = *sg.S->g;
            for (uint64_t v : { (uint64_t)(uintptr_t)sg.S, (uint64_t)(uintptr_t)&q, (uint64_t)sg.r0, (uint64_t)sg.n,
                                (uint64_t)ink_attn_bucket(sg.S->pos + sg.n), (uint64_t)(q.kc.empty() ? 0 : q.kc[0]), (uint64_t)(q.pah.empty() ? 0 : q.pah[0]),
                                (uint64_t)q.pos, (uint64_t)q.pt, (uint64_t)q.max_ctx, (uint64_t)(q.lkh.empty() ? 0 : q.lkh[0]) }) fnv_mix(key, v);
        }
        if (g.bgraph.size() > 256) { for (auto& kv : g.bgraph) if (kv.second.ex) a.cuGraphExecDestroy(kv.second.ex); g.bgraph.clear(); }
        auto& e = g.bgraph[key];
        if (e.ex && e.epoch != G.graph_epoch) { a.cuGraphExecDestroy(e.ex); e.ex = nullptr; }
        if (e.seen >= 1 && !e.ex && !e.failed) {
            CUgraph gr = nullptr; const uint64_t ep = G.graph_epoch;
            G.capturing = true;
            const bool began = a.cuStreamBeginCapture(G.s_comp, 2 /* relaxed */) == 0;
            const bool cok = began && ink_gpass(m, g, T, ver, ver);
            const CUresult er = began ? a.cuStreamEndCapture(G.s_comp, &gr) : (CUresult)-1;
            G.capturing = false;
            if (cok && er == 0 && gr && ep == G.graph_epoch && a.cuGraphInstantiateWithFlags(&e.ex, gr, 0) == 0) { e.epoch = ep; G.n_graph_capture++; }
            else { e.ex = nullptr; e.failed = true; G.err.clear(); }
            if (gr) a.cuGraphDestroy(gr);
        }
        e.seen++;
        if (e.ex) { ok = G.check(a.cuGraphLaunch(e.ex, G.s_comp), "batch graph launch"); if (!ok) set_err(G.err); G.n_graph_launch++; g_bg_launch++; }
        else { ok = ink_gpass(m, g, T, ver, ver); g_bg_direct++; }
    } else { ok = ink_gpass(m, g, T, ver, ver); g_bg_direct++; }
    g_ink_segs = nullptr;
    if (!ok) return -1;
    CUdeviceptr in = g.logit_out; int V = c.vocab_out;
    const int nrows = ver ? T : ns;                  // output rows: every row (verification) or the last row of each sequence
    if (m.lp.on && !lp_upload(G, m.lp)) { set_err(G.err); return -1; }
    if (m.lp.on && !lp_launch(G, m.ig->f_lp, m.lp, in, V, nrows, 0)) { set_err(G.err); return -1; }
    std::vector<float> rtemp; if (ver) for (int k = 0; k < ns; k++) for (int t = 0; t < segs[(size_t)k].n; t++) rtemp.push_back(temps[k]);
    const float* tr = ver ? rtemp.data() : temps;
    if (ver) mode = 2;                               // per-row sampling candidates, as a single verification pass
    if (mode == 1) {
        CUdeviceptr o = g.argv; void* args[] = { &in, &V, &V, &o };
        if (!G.check(G.launch(m.ig->f_argmax_rows, (unsigned)ns, 1, 1, 1024, 1, 1, 0, G.s_comp, args), "ink argmax rows")
            || !G.check(a.cuMemcpyDtoHAsync(ids, g.argv, (size_t)ns * 4, G.s_comp), "ids download")) { set_err(G.err); return -1; }
        G.n_launch++;
    } else if (mode == 2) {
        const int ost = 16 + INK_SCAP * 8; int cap = INK_SCAP;
        for (int r = 0; r < nrows; r++) {
            CUdeviceptr x = in + (CUdeviceptr)((size_t)r * V * 4), o = g.sbufv + (CUdeviceptr)((size_t)r * ost);
            float invT = 1.0f / (tr[r] > 0 ? tr[r] : 1.0f), cu = cut; int VV = V;
            void* args[] = { &x, &VV, &invT, &cu, &cap, &o };
            if (!G.check(G.launch(m.ig->f_samp, 1, 1, 1, 1024, 1, 1, 0, G.s_comp, args), "ink samp")) { set_err(G.err); return -1; }
            G.n_launch++;
        }
        std::vector<unsigned char> hdr((size_t)nrows * 16);
        for (int r = 0; r < nrows; r++) if (!G.check(a.cuMemcpyDtoHAsync(hdr.data() + (size_t)r * 16, g.sbufv + (CUdeviceptr)((size_t)r * ost), 16, G.s_comp), "sample download")) { set_err(G.err); return -1; }
        if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
        for (int r = 0; r < nrows; r++) {
            int n_; float mx; double tail; memcpy(&n_, &hdr[(size_t)r * 16], 4); memcpy(&mx, &hdr[(size_t)r * 16 + 4], 4); memcpy(&tail, &hdr[(size_t)r * 16 + 8], 8);
            double* inf = info + (size_t)r * 4; inf[0] = n_; inf[1] = mx; inf[2] = tail; inf[3] = INK_SCAP;
            const CUdeviceptr rb = g.sbufv + (CUdeviceptr)((size_t)r * ost); bool okd;
            if (n_ <= INK_SCAP) okd = G.check(a.cuMemcpyDtoHAsync(ci + (size_t)r * INK_SCAP, rb + 16, (size_t)n_ * 4, G.s_comp), "sample download")
                                   && G.check(a.cuMemcpyDtoHAsync(cv + (size_t)r * INK_SCAP, rb + 16 + (CUdeviceptr)((size_t)INK_SCAP * 4), (size_t)n_ * 4, G.s_comp), "sample download");
            else okd = G.check(a.cuMemcpyDtoHAsync(full + (size_t)r * V, in + (CUdeviceptr)((size_t)r * V * 4), (size_t)V * 4, G.s_comp), "logits download");
            if (!okd) { set_err(G.err); return -1; }
        }
    }
    if (logits && !G.check(a.cuMemcpyDtoHAsync(logits, in, (size_t)nrows * V * 4, G.s_comp), "logits download")) { set_err(G.err); return -1; }
    if (ver) {                                       // R1: pending until fm_ink_batch_commit (DSpark context pushed there)
        if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
        if (fm_gpu_error(&m, 1)) { set_err("GPU decode integrity flag"); return -1; }
        for (int k = 0; k < ns; k++) { InkGState& sg = *segs[(size_t)k].S->g; sg.pend = segs[(size_t)k].n; sg.bv_r0 = segs[(size_t)k].r0; }
        m.t_total += now_s() - t0; m.n_forward++;
        return 0;
    }
    if (m.ig && m.ig->ds && m.ig->ds->ready)
        for (int k = 0; k < ns; k++) if (!ink_ds_push_rows(m, *segs[(size_t)k].S, segs[(size_t)k].n, posv[(size_t)k], g, segs[(size_t)k].r0)) return -1;
    if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
    if (fm_gpu_error(&m, 1)) { set_err("GPU decode integrity flag"); return -1; }
    for (int k = 0; k < ns; k++) segs[(size_t)k].S->pos += segs[(size_t)k].n;
    m.t_total += now_s() - t0; m.n_forward++; m.n_tokens += T;
    return 0;
}

// R1 batched verification: keep the first keep[k] rows of sequence k's pending rows (fm_ink_batch2 mode 3). Per state: convolution
// histories rebuilt from its logs (ink_hcommit, as fm_ink_spec_commit), DSpark context pushed from the owner's rows of that pass
// (taps of the accepted rows), position += keep[k]. Must run before the owner's next pass (its rows hold the taps).
FM_API int fm_ink_batch_commit(void* p, void* owner, int ns, void** states, const int32_t* keep) {
    InkModel& m = INK(p); InkState& O = *(InkState*)owner; GpuBackend& G = *m.gpu;
    if (!O.g) { set_err("batch commit: no owner pass"); return -1; }
    for (int k = 0; k < ns; k++) {
        InkState& S = *(InkState*)states[k];
        if (!S.g || !S.g->pend || S.g->bv_r0 < 0) { set_err("batch commit: no pending batched verification for a sequence"); return -1; }
        InkGState& g = *S.g; const int n = keep[k];
        if (n < 1 || n > g.pend) { set_err("batch commit: 1 <= keep <= rows"); return -1; }
        if (n < g.pend) {
            CUdeviceptr tb = g.ctab; int nn = n, km1 = m.c.conv_k - 1; void* args[] = { &tb, &nn, &km1 };
            if (!G.check(G.launch(m.ig->f_hcommit, 8, (unsigned)g.nct, 1, 256, 1, 1, 0, G.s_comp, args), "ink hcommit")) { set_err(G.err); return -1; }
            G.n_launch++;
        }
        if (m.ig && m.ig->ds && m.ig->ds->ready && !ink_ds_push_rows(m, S, n, S.pos, *O.g, g.bv_r0)) { g.pend = 0; g.bv_r0 = -1; return -1; }
        S.pos += n; m.n_tokens += n; g.pend = 0; g.bv_r0 = -1;
    }
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
    return 0;
}
