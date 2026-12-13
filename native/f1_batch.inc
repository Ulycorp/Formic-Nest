// ------------------------------------------------------------------------------------------------ W4: batch passes (F1)
// One GPU pass over the tokens of several sequences. As for Inkling (ink_batch.inc): the state-free work (projections, norms, MLP,
// head) runs once over all rows of the pass; the kernels that read or write a state -- attention preparation (q/k norm, RoPE, KV
// store), scores, outputs, GDN conv and recurrence -- are the SAME kernels launched once per sequence with its buffers, its base
// position (one device int per sequence) and its GDN buffer parity. Rows are bit-identical to the sequence alone (criterion B1).
// Mode gpu / stream with the GPU graph; no speculation, no tree, no multimodal input in a batch pass.
struct F1Seg { State* S; int r0, n; };
// R1 (CG1): batch passes replayed by CUDA graphs (opt-in FORMIC_BATCH_GRAPH=1 / fm_batch_graph_set, mode gpu). Everything a pass
// reads that changes between passes is in device memory (embeddings, RoPE tables, base positions in dposb, page tables), the
// attention score grid is sized for the state's whole context (extra blocks exit: p >= npos), so the graph of a key -- rows,
// verification flag, and per sequence: its state and buffers, rows, GDN parity -- replays any later pass of the same key. Captured
// at the second sighting of a key (the first one sizes every buffer), dropped when graph_epoch moves. The layers and the final norm
// are captured; uploads, head, processor, selection and downloads stay direct. Bit-identical to direct launches (same kernels,
// same arguments): tools/test_batch_graph.py.
static thread_local bool f1b_fixed_grid = false;
static int g_batch_graph = -1;
static bool batch_graph_on() {
    if (g_batch_graph < 0) { const char* e = getenv("FORMIC_BATCH_GRAPH"); g_batch_graph = (e && atoi(e) > 0) ? 1 : 0; }
    return g_batch_graph > 0;
}
// on < 0: unchanged; -> 1 if active (both with the CUDA graphs of the backend available)
FM_API int fm_batch_graph_set(void* mp, int on) {
    Model& md = *(Model*)mp;
    if (on >= 0) { batch_graph_on(); g_batch_graph = on ? 1 : 0; if (md.gpu) md.gpu->graph_epoch++; }
    return (batch_graph_on() && md.gpu && md.gpu->graphs_avail) ? 1 : 0;
}
static int64_t g_bg_launch = 0, g_bg_direct = 0;
FM_API void fm_batch_graph_stats(void* mp, int64_t* out3) {        // [captured keys, graph launches of batch passes, direct passes]
    Model& md = *(Model*)mp; out3[0] = out3[1] = out3[2] = 0;
    if (md.graph) { for (auto& kv : md.graph->bgraphs) if (kv.second.ex) out3[0]++; }
    out3[1] = g_bg_launch; out3[2] = g_bg_direct;
}
static inline void fnv_mix(uint64_t& h, uint64_t v) { for (int i = 0; i < 8; i++) { h ^= (v >> (8 * i)) & 0xff; h *= 1099511628211ULL; } }

static bool f1b_attn(Model& md, const Layer& L, const GLayerW& W, const std::vector<F1Seg>& segs, int T, CUdeviceptr dposb) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const fm_config& c = md.cfg;
    const int hd = c.head_dim, nh = c.n_heads, nkv = c.n_kv, H = c.hidden, rd = c.rot_dim, slot = L.attn_slot;
    DJ jq[3] = { { L.q, GG.Xn, H, GG.Q2, nh * hd * 2 }, { L.k, GG.Xn, H, GG.KP, nkv * hd }, { L.v, GG.Xn, H, GG.VP, nkv * hd } };
    if (!glin(md, jq, 3, T)) return false;
    {
        GPhase ph(md, P_ATTN);
        for (size_t k = 0; k < segs.size(); k++) {
            const F1Seg& sg = segs[k]; State& S = *sg.S; GState& g = *S.g; const size_t r0 = (size_t)sg.r0;
            const size_t kve = g_kv_slot_elems(md, S);
            CUdeviceptr KC = g.kc + (size_t)slot * kve * 2, VC = g.vc + (size_t)slot * kve * 2;
            CUdeviceptr Q2 = GG.Q2 + r0 * nh * hd * 2 * 4, KP = GG.KP + r0 * nkv * hd * 4, VP = GG.VP + r0 * nkv * hd * 4;
            CUdeviceptr CS = GG.CS + r0 * rd * 4, SN = GG.SN + r0 * rd * 4, QR = GG.QR + r0 * nh * hd * 4, DP = dposb + k * 4;
            int padd = 0, n = sg.n; float eps = c.eps;
            CUdeviceptr PT = g.pt; int psh = g.pool ? g.pool->psh : 0; const bool pg = g.pool != nullptr;     // R1 paged KV
            { void* args[] = { &Q2, &KP, &VP, (void*)&W.q_norm, (void*)&W.k_norm, &CS, &SN, &QR, &KC, &VC, &DP, &padd, (void*)&nh, (void*)&nkv, (void*)&hd, (void*)&rd, &eps, &PT, &psh };
              if (!g_launch(G, pg ? G.g_attn_prep_pg : G.g_attn_prep, n, nh + nkv, 1, 32, args)) return false; }
            if (!g_attn_scratch(md, S)) return false;
            int ldsc = S.max_ctx; float scale = 1.0f / sqrtf((float)hd);
            for (int t0 = 0; t0 < n; t0 += GG.Tatt) {
                const int tt = std::min(GG.Tatt, n - t0); int pa = t0;
                CUdeviceptr QRt = QR + (size_t)t0 * nh * hd * 4, Q2t = Q2 + (size_t)t0 * nh * hd * 2 * 4, CO = GG.CORE + (r0 + t0) * nh * hd * 4;
                const int npos = f1b_fixed_grid ? S.max_ctx : S.pos + t0 + tt;     // CG1: graph-stable grid (extra blocks exit)
                { void* args[] = { &QRt, &KC, &GG.SC, &DP, &pa, (void*)&nh, (void*)&nkv, (void*)&hd, &ldsc, &scale, &GG.DTP0, &PT, &psh };
                  if (!g_launch(G, pg ? G.g_attn_scores_pg : G.g_attn_scores, (unsigned)((npos + 127) / 128), tt, nh, 128, args)) return false; }
                { void* args[] = { &GG.SC, &VC, &Q2t, &CO, &DP, &pa, (void*)&nh, (void*)&nkv, (void*)&hd, &ldsc, &GG.DTP0, &PT, &psh };
                  if (!g_launch(G, pg ? G.g_attn_out_pg : G.g_attn_out, tt, nh, 1, 256, args)) return false; }
            }
        }
    }
    DJ jo{ L.o, GG.CORE, nh * hd, GG.O, H };
    return glin_out(md, jo, T);
}

static bool f1b_gdn(Model& md, const Layer& L, const GLayerW& W, const std::vector<F1Seg>& segs, int T, bool verify = false) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const fm_config& c = md.cfg;
    const int H = c.hidden, C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, nv = c.lin_nv, vdim = nv * c.lin_dv, slot = L.gdn_slot;
    DJ ji[4] = { { L.qkv, GG.Xn, H, GG.QKV, C }, { L.z, GG.Xn, H, GG.Z, vdim }, { L.b, GG.Xn, H, GG.B, nv }, { L.a, GG.Xn, H, GG.A, nv } };
    if (!glin(md, ji, 4, T)) return false;
    {
        GPhase ph(md, P_GDN);
        for (const F1Seg& sg : segs) {
            GState& g = *sg.S->g; const size_t r0 = (size_t)sg.r0;
            const int cur = g.cur[slot], alt = cur ^ 1, K = c.conv_k; int n = sg.n;
            CUdeviceptr X = GG.QKV + r0 * C * 4, ACT = GG.ACT + r0 * C * 4, A = GG.A + r0 * nv * 4, B = GG.B + r0 * nv * 4;
            CUdeviceptr Z = GG.Z + r0 * vdim * 4, CO = GG.CORE + r0 * vdim * 4;
            if (verify) {                              // R1 batched verification: this sequence's inputs -> its GDN traces (commit replay)
                CudaApi& a = G.api;
                if (!G.check(a.cuMemcpyDtoDAsync(g.trx + (size_t)slot * SPEC_MAX * C * 4, X, (size_t)n * C * 4, G.s_comp), "trace")
                    || !G.check(a.cuMemcpyDtoDAsync(g.tra + (size_t)slot * SPEC_MAX * nv * 4, A, (size_t)n * nv * 4, G.s_comp), "trace")
                    || !G.check(a.cuMemcpyDtoDAsync(g.trb + (size_t)slot * SPEC_MAX * nv * 4, B, (size_t)n * nv * 4, G.s_comp), "trace")) return false;
            }
            CUdeviceptr hin = g.conv[cur] + (size_t)slot * g_conv_elems(md) * 4, hout = g.conv[alt] + (size_t)slot * g_conv_elems(md) * 4;
            { void* args[] = { &X, &hin, &hout, (void*)&W.conv_w, &ACT, (void*)&C, (void*)&K, &n, &GG.DTP0 };
              if (!g_launch(G, G.g_gdn_conv, (unsigned)((C + 127) / 128), 1, 1, 128, args)) return false; }
            CUdeviceptr Sin = g.ssm[cur] + (size_t)slot * g_ssm_elems(md) * 4, Sout = g.ssm[alt] + (size_t)slot * g_ssm_elems(md) * 4;
            int act_ld = C, ab_ld = nv, nk = c.lin_nk, kd = c.lin_dk, vd = c.lin_dv; float eps = c.eps; CUdeviceptr TS = 0;
            void* args[] = { &Sin, &Sout, &ACT, &act_ld, &A, &B, &ab_ld, &Z, (void*)&W.A_log, (void*)&W.dt_bias, (void*)&W.gnorm_w, &CO, &n, &nk, (void*)&nv, &kd, &vd, &eps, &GG.DTP0, &TS };
            if (!g_launch(G, G.g_gdn_rec, nv, 1, 1, vd, args)) return false;
        }
    }
    DJ jo{ L.out, GG.CORE, vdim, GG.O, H };
    return glin_out(md, jo, T);
}

// ns sequences, tok_off[ns + 1] / toks (>= 1 token each; total <= 64). Ks[k]: device selection of row k (sel_out rows of
// fm_sel_words() words, as fm_forward_spec_sel), 0 = the whole row goes to logits[k * vocab] (logits may then not be null).
// The armed logits processor applies to the ns output rows (table row k = sequence k).
struct F1BatchMM { const float* emb; const uint8_t* mask; const int32_t* pos3; };
static thread_local const uint8_t* g_f1b_hp = nullptr;          // BM1: has_pos3 of the sequences of the running fm_batch3
static int f1_batch_impl(void* mp, int ns, void** states, const int32_t* tok_off, const int32_t* toks, const int32_t* Ks, int32_t* sel_out, float* logits,
                         float* fh_out, bool verify, const F1BatchMM* mm = nullptr);
FM_API int fm_batch(void* mp, int ns, void** states, const int32_t* tok_off, const int32_t* toks, const int32_t* Ks, int32_t* sel_out, float* logits) {
    return f1_batch_impl(mp, ns, states, tok_off, toks, Ks, sel_out, logits, nullptr, false);
}
// R1: flags bit 0 = verification (every row output, at most SPEC_MAX rows per sequence, GDN traces kept, each sequence pending
// until fm_spec_commit(state, r), which keeps its first r rows); fh_out (optional): final hidden state of every row [T x hidden]
// (input of the MTP block). Output rows: every row (verification) or the last row of each sequence; sel_out / logits row q.
FM_API int fm_batch2(void* mp, int ns, void** states, const int32_t* tok_off, const int32_t* toks, const int32_t* Ks, int32_t* sel_out, float* logits,
                     float* fh_out, int flags) {
    return f1_batch_impl(mp, ns, states, tok_off, toks, Ks, sel_out, logits, fh_out, (flags & 1) != 0);
}
// R1 (BM1): fm_batch2 with image rows. emb [T x hidden] (rows where mask[t] != 0 replace the token embedding), pos3 [T x 3] mRoPE
// positions of every row of the sequences that carry them (has_pos3[k] != 0; the other sequences use pos + rope_delta). Same
// substitutions as fm_forward_mm on the sequence alone: the rows are bit-identical (tools/batch_mm_test.py).
FM_API int fm_batch3(void* mp, int ns, void** states, const int32_t* tok_off, const int32_t* toks, const int32_t* Ks, int32_t* sel_out, float* logits,
                     float* fh_out, int flags, const float* emb, const uint8_t* mask, const int32_t* pos3, const uint8_t* has_pos3) {
    F1BatchMM m{ emb, mask, pos3 };
    g_f1b_hp = has_pos3;
    const int rc = f1_batch_impl(mp, ns, states, tok_off, toks, Ks, sel_out, logits, fh_out, (flags & 1) != 0, (emb || pos3) ? &m : nullptr);
    g_f1b_hp = nullptr;
    return rc;
}
static int f1_batch_impl(void* mp, int ns, void** states, const int32_t* tok_off, const int32_t* toks, const int32_t* Ks, int32_t* sel_out, float* logits,
                         float* fh_out, bool verify, const F1BatchMM* mm) {
    Model& md = *(Model*)mp; const fm_config& c = md.cfg;
    if (!graph_ready(md)) { set_err("fm_batch needs the GPU graph (modes gpu / stream)"); return -1; }
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api;
    if (ns < 1 || tok_off[0] != 0) { set_err("batch: bad segment table"); return -1; }
    const int T = tok_off[ns], H = c.hidden, rd = c.rot_dim, words = SEL_HDR + 2 * SEL_CAP;
    if (T > GG.Tmax || ns > GG.Tlog) { set_err("batch: at most " + std::to_string(GG.Tmax) + " rows and " + std::to_string(GG.Tlog) + " sequences per pass"); return -1; }
    if (verify && T > GG.Tlog) { set_err("batched verification: at most " + std::to_string(GG.Tlog) + " rows per pass"); return -1; }
    side_join(G);
    std::vector<F1Seg> segs((size_t)ns); std::vector<int32_t> posv((size_t)ns);
    for (int k = 0; k < ns; k++) {
        State& S = *(State*)states[k]; const int n = tok_off[k + 1] - tok_off[k];
        if (n < 1) { set_err("batch: every sequence needs >= 1 token"); return -1; }
        if (verify && n > SPEC_MAX) { set_err("batched verification: 1..16 rows per sequence"); return -1; }
        for (int j = 0; j < k; j++) if (segs[j].S == &S) { set_err("batch: a state appears twice"); return -1; }
        if (S.spec_n) { set_err("batch: a speculative verification is pending"); return -1; }
        if (S.pos + n > S.max_ctx) { set_err("context full"); return -1; }
        if (!S.dev && !gstate_upload(md, S)) return -1;
        if (!g_pages_ensure(md, S, S.pos + n)) return -1;                              // R1 (paged state only)
        segs[(size_t)k] = F1Seg{ &S, tok_off[k], n }; posv[(size_t)k] = S.pos;
        if (Ks[k] < 0 || Ks[k] > SEL_CAP / 2) { set_err("batch: bad selection K"); return -1; }
        if (Ks[k] == 0 && !logits) { set_err("batch: full rows need the logits buffer"); return -1; }
    }
    for (int t = 0; t < T; t++) if (toks[t] < 0 || toks[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    PScope ps_fwd(&md.prof.t[P_FWD]); const double t0s = now_s();
    md.fh_chain = false; GG.fh_seq++; GG.grid_npos = 0;
    static thread_local CUdeviceptr dposb = 0; static thread_local GpuBackend* dpos_owner = nullptr;
    if (!dposb || dpos_owner != &G) { if (!G.check(a.cuMemAlloc(&dposb, 64 * 4), "batch positions")) { set_err(G.err); return -1; } dpos_owner = &G; }
    std::vector<float> Hh((size_t)T * H), cs((size_t)T * rd), sn((size_t)T * rd);
    embed_rows(md, toks, T, Hh.data());
    if (mm && mm->emb && mm->mask)                    // BM1: image vectors replace the embeddings of their rows (as fm_forward_mm)
        for (int t = 0; t < T; t++) if (mm->mask[t]) memcpy(Hh.data() + (size_t)t * H, mm->emb + (size_t)t * H, 4 * (size_t)H);
    for (size_t k = 0; k < segs.size(); k++) {
        const F1Seg& sg = segs[k];
        md.cur_pos3 = (mm && mm->pos3 && g_f1b_hp && g_f1b_hp[k]) ? mm->pos3 + (size_t)sg.r0 * 3 : nullptr;     // BM1: mRoPE rows
        rope_tables(md, *sg.S, sg.n, cs.data() + (size_t)sg.r0 * rd, sn.data() + (size_t)sg.r0 * rd);
    }
    md.cur_pos3 = nullptr;
    if (!G.check(a.cuMemcpyHtoDAsync(GG.H, Hh.data(), Hh.size() * 4, G.s_comp), "upload") || !G.check(a.cuMemcpyHtoDAsync(GG.CS, cs.data(), cs.size() * 4, G.s_comp), "upload")
        || !G.check(a.cuMemcpyHtoDAsync(GG.SN, sn.data(), sn.size() * 4, G.s_comp), "upload")
        || !G.check(a.cuMemcpyHtoDAsync(dposb, posv.data(), posv.size() * 4, G.s_comp), "upload")) { set_err(G.err); return -1; }
    // CG1: the layers and the final norm, directly or through the CUDA graph of this pass's key
    for (const F1Seg& sg : segs) if (!g_attn_scratch(md, *sg.S)) { set_err(G.err); return -1; }     // sized outside any capture
    auto body = [&]() -> bool {
        bool ok = true;
        for (int li = 0; ok && li < c.n_layers; li++) {
            const Layer& L = md.layers[li]; const GLayerW& W = GG.L[li];
            { GPhase ph(md, P_NORM); ok = g_add_norm(md, GG.H, li == 0 ? 0 : GG.O, W.in_ln, GG.Xn, T); }
            if (ok) ok = L.attn ? f1b_attn(md, L, W, segs, T, dposb) : f1b_gdn(md, L, W, segs, T, verify);
            if (ok) { GPhase ph(md, P_NORM); ok = g_add_norm(md, GG.H, GG.O, W.post_ln, GG.Xn, T); }
            if (ok) ok = g_mlp(md, L, T);
        }
        if (ok) { GPhase ph(md, P_NORM); ok = g_add_norm(md, GG.H, GG.O, GG.final_norm, GG.FH, T); }
        return ok;
    };
    bool par_ok = true;
    for (const F1Seg& sg : segs) for (int s = 1; s < md.n_gdn; s++) par_ok &= sg.S->g->cur[s] == sg.S->g->cur[0];
    const bool use_graph = batch_graph_on() && G.graphs_on && G.graphs_avail && G.mode == 1 && md.prof.level < 2 && par_ok;
    bool ok;
    if (use_graph) {
        uint64_t key = 1469598103934665603ULL;
        for (uint64_t v : { (uint64_t)T, (uint64_t)verify, (uint64_t)ns, (uint64_t)G.use_fy, (uint64_t)G.fuse, (uint64_t)G.use_fw,
                            (uint64_t)G.graph_epoch, (uint64_t)GG.SC, (uint64_t)GG.sc_cap }) fnv_mix(key, v);
        for (const F1Seg& sg : segs) {
            const GState& g = *sg.S->g;
            for (uint64_t v : { (uint64_t)(uintptr_t)sg.S, (uint64_t)sg.r0, (uint64_t)sg.n, (uint64_t)(md.n_gdn ? g.cur[0] : 0), (uint64_t)g.kc,
                                (uint64_t)g.vc, (uint64_t)g.ssm[0], (uint64_t)g.ssm[1], (uint64_t)g.conv[0], (uint64_t)g.conv[1], (uint64_t)g.trx,
                                (uint64_t)g.pt, (uint64_t)sg.S->max_ctx, (uint64_t)(g.pool ? g.pool->psh : 0) }) fnv_mix(key, v);
        }
        if (GG.bgraphs.size() > 256) {                    // bounded cache: start over
            for (auto& kv : GG.bgraphs) if (kv.second.ex) a.cuGraphExecDestroy(kv.second.ex);
            GG.bgraphs.clear();
        }
        f1b_fixed_grid = true;
        GEntry& e = GG.bgraphs[key];
        if (e.ex && e.epoch != G.graph_epoch) { a.cuGraphExecDestroy(e.ex); e.ex = nullptr; }
        if (e.seen >= 1 && !e.ex && !e.failed) {
            CUgraph gr = nullptr; const uint64_t ep = G.graph_epoch;
            G.capturing = true;
            const bool began = a.cuStreamBeginCapture(G.s_comp, 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */) == 0;
            const bool eok = began && body();
            const CUresult er = began ? a.cuStreamEndCapture(G.s_comp, &gr) : (CUresult)-1;
            G.capturing = false;
            if (eok && er == 0 && gr && ep == G.graph_epoch && a.cuGraphInstantiateWithFlags(&e.ex, gr, 0) == 0) { e.epoch = ep; G.n_graph_capture++; }
            else { e.ex = nullptr; e.failed = true; G.err.clear(); }
            if (gr) a.cuGraphDestroy(gr);
        }
        e.seen++;
        if (e.ex) { G.n_graph_launch++; G.n_launch++; g_bg_launch++; ok = G.check(a.cuGraphLaunch(e.ex, G.s_comp), "batch graph launch"); }
        else { g_bg_direct++; ok = body(); }
        f1b_fixed_grid = false;
    } else { g_bg_direct++; ok = body(); }
    if (ok && fh_out) ok = G.check(a.cuMemcpyDtoHAsync(fh_out, GG.FH, (size_t)T * H * 4, G.s_comp), "hidden download");
    // output rows: the last row of each sequence (rows 0..ns-1 of Xn), or every row (verification: FH directly, T <= Tlog)
    const int nout = verify ? T : ns;
    std::vector<int> kof((size_t)nout);                  // sequence of each output row (its K)
    if (verify) { for (int k = 0; k < ns; k++) for (int t = 0; t < segs[(size_t)k].n; t++) kof[(size_t)(segs[(size_t)k].r0 + t)] = k; }
    else for (int k = 0; k < ns; k++) kof[(size_t)k] = k;
    CUdeviceptr hsrc = GG.FH;
    if (!verify) {
        for (int k = 0; ok && k < ns; k++)
            ok = G.check(a.cuMemcpyDtoDAsync(GG.Xn + (CUdeviceptr)((size_t)k * H * 4), GG.FH + (CUdeviceptr)((size_t)(segs[(size_t)k].r0 + segs[(size_t)k].n - 1) * H * 4), (size_t)H * 4, G.s_comp), "batch gather");
        hsrc = GG.Xn;
    }
    if (ok) { PScope ps(&md.prof.t[P_HEAD]); DJ jh{ md.head, hsrc, H, GG.LOG, c.vocab }; ok = glin(md, &jh, 1, nout); }
    if (ok && md.lp.on) ok = lp_upload(G, md.lp) && lp_launch(G, G.g_lp, md.lp, GG.LOG, c.vocab, nout, 0);
    for (int q = 0; ok && q < nout; q++) {
        const int k = kof[(size_t)q];
        CUdeviceptr row = GG.LOG + (CUdeviceptr)((size_t)q * c.vocab * 4);
        if (Ks[k] > 0) {
            int K = Ks[k], cap = SEL_CAP, ld = c.vocab, nv = c.vocab; CUdeviceptr so = GG.SEL + (CUdeviceptr)((size_t)q * words * 4);
            void* args[] = { &row, &ld, &nv, &K, &cap, &so };
            ok = g_launch(G, G.g_select, 1, 1, 1, 1024, args) && G.check(a.cuMemcpyDtoHAsync(sel_out + (size_t)q * words, so, (size_t)words * 4, G.s_comp), "selection download");
        } else ok = G.check(a.cuMemcpyDtoHAsync(logits + (size_t)q * c.vocab, row, (size_t)c.vocab * 4, G.s_comp), "logits download");
    }
    if (!g_sync(md) || !ok) { set_err(G.err.empty() ? std::string("GPU batch failure") : G.err); return -1; }
    for (const F1Seg& sg : segs) {
        State& S = *sg.S; S.epoch++;
        if (verify) { S.spec_pos0 = S.pos; S.spec_n = sg.n; S.spec_tree = false; S.pos += sg.n; }     // commit decides (fm_spec_commit)
        else { S.pos += sg.n; for (int s = 0; s < md.n_gdn; s++) S.g->cur[s] ^= 1; }
    }
    md.head_gen++; md.log_rows = nout; md.log_n = c.vocab; GG.log_pruned = false;     // TopRow.full() reads LOG rows 0..nout-1
    md.t_total += now_s() - t0s; md.n_forward++; md.n_tokens += T;
    return 0;
}
