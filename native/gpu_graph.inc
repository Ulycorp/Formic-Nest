// gpu_graph.inc -- included by formic_core.cpp after the CPU graph. R0 v3: the whole text graph on the GPU (modes gpu and
// stream; hybrid keeps the CPU graph). Kernels: gpu_graph_kernels.inc. See the header of that file for the contract.

struct GLayerW { CUdeviceptr in_ln = 0, post_ln = 0, A_log = 0, dt_bias = 0, conv_w = 0, gnorm_w = 0, q_norm = 0, k_norm = 0; };
struct TreePDev { int32_t on; int32_t parent[16]; uint32_t mask[16]; int32_t save; };   // must match struct TreeP (kernel source)
static_assert(sizeof(TreePDev) == 136, "TreeP layout");
static TreePDev tree_dev(const Model& md) {
    TreePDev t{}; t.on = md.tree.on; for (int i = 0; i < SPEC_MAX; i++) { t.parent[i] = md.tree.parent[i]; t.mask[i] = md.tree.mask[i]; } t.save = md.tree.save; return t;
}
struct GEntry { CUgraphExec ex = nullptr; uint64_t epoch = 0; int seen = 0; bool failed = false; };
struct GGraph {
    GpuBackend* G = nullptr;
    std::vector<GLayerW> L; GLayerW mtp;
    CUdeviceptr final_norm = 0, mtp_norm = 0, mtp_pre_emb = 0, mtp_pre_hid = 0;
    int Tmax = 64, Tatt = 16, Tlog = 16; size_t sc_cap = 0;    // Tlog = SPEC_MAX: a verification's rows in one head chunk
    CUdeviceptr H = 0, Xn = 0, O = 0, QKV = 0, Z = 0, A = 0, B = 0, ACT = 0, CORE = 0, Gb = 0, U = 0, Q2 = 0, KP = 0, VP = 0, QR = 0,
                SC = 0, CS = 0, SN = 0, LOG = 0, CAT = 0, FH = 0, TS = 0,    // TS: tree scratch states (allocated on first tree)
                SEL = 0;                                                     // selection rows (A1 / A3)
    // A2: per-call parameters read by the kernels from device memory (base position, tree descriptor; DTP0 = no tree)
    CUdeviceptr DPOS = 0, DTP = 0, DTP0 = 0; int pos_base = 0;
    // session 7: fused segment reductions (pending output projection -> next add + norm) and batched GDN replay
    bool fuse_on = false, has_pendO = false; RedInHost pendO{};
    CUdeviceptr ACTB = 0, GBT = 0; std::vector<unsigned long long> gbt;     // per-layer activation scratch, layer table
    int grid_npos = 0;                         // > 0: attention score grid sized for this many positions (graph-stable)
    // pinned host staging of the single-chunk path (uploads captured as memcpy nodes; outputs copied after the sync)
    struct Pinned { float* emb = nullptr; float* cs = nullptr; float* sn = nullptr; int32_t* pos = nullptr; TreePDev* tp = nullptr;
                    float* fh = nullptr; int32_t* sel = nullptr; float* log = nullptr;
                    // session 8: MTP step staging (option 5) and the pruned-head fallback flag (option 3)
                    float* memb = nullptr; float* mhid = nullptr; float* mcs = nullptr; float* msn = nullptr; int32_t* mpos = nullptr;
                    TreePDev* mtp0 = nullptr; float* mfh = nullptr; int32_t* pflag = nullptr; } ph;
    // session 8 (option 3): exact pruned verification head. RN = row norms of the F1X4 lm_head (rounded up), CAND / CCNT =
    // candidate rows per token, PFLAG = fallback flag. log_pruned: LOG holds a mixed row (exact candidates, cheap others);
    // fm_logits_fetch then recomputes the exact row from FH (prune_x0) while FH is unchanged (fh_seq == prune_fh_seq).
    CUdeviceptr RN = 0, CAND = 0, CCNT = 0, PFLAG = 0; int prune_cap = 512;
    bool log_pruned = false; CUdeviceptr prune_x0 = 0; uint64_t fh_seq = 0, prune_fh_seq = 0, prune_gen = 0;
    std::vector<void*> pinned;
    std::vector<CUdeviceptr> allocs; uint64_t bytes = 0, sc_bytes = 0;
    struct F1KVPool* kvpool = nullptr;          // R1 paged KV (fm_kv_pool)
    std::unordered_map<uint64_t, GEntry> bgraphs;   // R1 (CG1): captured batch passes (f1_batch.inc), key = shape + buffers
};
// R1 (paged KV of F1): one pool per K and per V, [slots][npages << psh][n_kv * head_dim] bf16 (every attention slot, MTP slot
// included, uses the same page ids); free page ids LIFO. A paged state's kc / vc point at the pools and its rows go through
// its page table (pt); its slot stride is the pool's (g_kv_slot_elems).
struct F1KVPool { int psh = 8, P = 256, npages = 0, slots = 0; size_t KD = 0; CUdeviceptr k = 0, v = 0; std::vector<int> free; size_t bytes = 0; };
struct GState {
    GpuBackend* G = nullptr; CudaApi api{};        // api copy: the state may outlive the model's backend object
    int max_ctx = 0, slots = 0;
    CUdeviceptr kc = 0, vc = 0;                    // [slots][max_ctx][nkv * hd] bf16 bits
    CUdeviceptr ssm[2] = { 0, 0 }, conv[2] = { 0, 0 };
    std::vector<uint8_t> cur;                      // per GDN slot: index of the current buffer
    CUdeviceptr trx = 0, tra = 0, trb = 0;         // speculative trace [n_gdn][SPEC_MAX][...]
    uint64_t bytes = 0;
    std::unordered_map<uint64_t, GEntry> graphs;   // A2: captured single-chunk passes of this state (its buffers are fixed)
    F1KVPool* pool = nullptr; CUdeviceptr pt = 0; std::vector<int> pages;   // R1: paged state (kc / vc = the pool's buffers)
};
State::~State() {
    if (g) {
        for (auto& kv : g->graphs) if (kv.second.ex && g->api.cuGraphExecDestroy) g->api.cuGraphExecDestroy(kv.second.ex);
        if (g->pool) { for (int pg : g->pages) g->pool->free.push_back(pg); if (g->pt) g->api.cuMemFree(g->pt); g->kc = g->vc = 0; }
        for (CUdeviceptr p : { g->kc, g->vc, g->ssm[0], g->ssm[1], g->conv[0], g->conv[1], g->trx, g->tra, g->trb }) if (p) g->api.cuMemFree(p);
        delete g;
    }
}

// session 8 (option 4): the GDN replay of a commit may still run on the side stream. Any GPU work that touches the target's
// recurrent states / KV / traces (everything except MTP draft steps) first makes the compute stream wait for it (no host
// blocking); host-side reads of the state synchronise the compute stream afterwards.
static void side_join(GpuBackend& G) {
    if (!G.side_pending) return;
    G.api.cuStreamWaitEvent(G.s_comp, G.ev_side, 0); G.side_pending = false;
}
static void side_join_sync(GpuBackend& G) {
    if (!G.side_pending) return;
    side_join(G); G.api.cuStreamSynchronize(G.s_comp);
}
static bool g_alloc(GpuBackend& G, CUdeviceptr& p, size_t bytes, std::vector<CUdeviceptr>* track, uint64_t* acc) {
    if (!G.check(G.api.cuMemAlloc(&p, std::max<size_t>(bytes, 256)), "graph alloc (VRAM)")) return false;
    if (track) track->push_back(p); if (acc) *acc += bytes; return true;
}
static bool g_upf(GpuBackend& G, CUdeviceptr& p, const std::vector<float>& v, GGraph& GG) {
    return g_alloc(G, p, v.size() * 4, &GG.allocs, &GG.bytes) && G.check(G.api.cuMemcpyHtoD(p, v.data(), v.size() * 4), "graph upload");
}
static void graph_free(Model& md) {
    if (!md.graph) return;
    for (CUdeviceptr p : md.graph->allocs) md.gpu->api.cuMemFree(p);
    for (void* p : md.graph->pinned) md.gpu->api.cuMemFreeHost(p);
    if (md.graph->SC) md.gpu->api.cuMemFree(md.graph->SC);
    if (md.graph->TS) md.gpu->api.cuMemFree(md.graph->TS);
    if (md.graph->ACTB) md.gpu->api.cuMemFree(md.graph->ACTB);
    if (md.graph->GBT) md.gpu->api.cuMemFree(md.graph->GBT);
    for (CUdeviceptr p : { md.graph->RN, md.graph->CAND, md.graph->CCNT, md.graph->PFLAG }) if (p) md.gpu->api.cuMemFree(p);
    for (auto& kv : md.graph->bgraphs) if (kv.second.ex && md.gpu->api.cuGraphExecDestroy) md.gpu->api.cuGraphExecDestroy(kv.second.ex);
    delete md.graph; md.graph = nullptr;
    md.gpu->graph_epoch++;
}
// device copies of the small tensors + activation arena for Tmax tokens
static bool graph_init(Model& md) {
    graph_free(md);
    GpuBackend& G = *md.gpu; const fm_config& c = md.cfg;
    auto GG = std::make_unique<GGraph>(); GG->G = &G;
    if (const char* e = getenv("FORMIC_PRUNE_CAP")) GG->prune_cap = std::max(1, std::min(4096, atoi(e)));   // tests: force the fallback
    const int H = c.hidden, C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, vdim = c.lin_nv * c.lin_dv, nv = c.lin_nv;
    const int I = c.inter, q2 = c.n_heads * c.head_dim * 2, kvd = c.n_kv * c.head_dim, ad = c.n_heads * c.head_dim, rd = c.rot_dim;
    GG->L.resize(md.layers.size());
    auto upl = [&](GLayerW& D, const Layer& L) -> bool {
        bool ok = g_upf(G, D.in_ln, L.in_ln, *GG) && g_upf(G, D.post_ln, L.post_ln, *GG);
        if (L.attn) ok = ok && g_upf(G, D.q_norm, L.q_norm, *GG) && g_upf(G, D.k_norm, L.k_norm, *GG);
        else ok = ok && g_upf(G, D.A_log, L.A_log, *GG) && g_upf(G, D.dt_bias, L.dt_bias, *GG) && g_upf(G, D.conv_w, L.conv_w, *GG) && g_upf(G, D.gnorm_w, L.gnorm_w, *GG);
        return ok;
    };
    for (size_t i = 0; i < md.layers.size(); i++) if (!upl(GG->L[i], md.layers[i])) return false;
    if (!g_upf(G, GG->final_norm, md.final_norm, *GG)) return false;
    if (md.has_mtp && !(upl(GG->mtp, md.mtp_layer) && g_upf(G, GG->mtp_norm, md.mtp_norm, *GG) && g_upf(G, GG->mtp_pre_emb, md.mtp_pre_emb, *GG) && g_upf(G, GG->mtp_pre_hid, md.mtp_pre_hid, *GG))) return false;
    const size_t T = GG->Tmax; auto* tr = &GG->allocs; uint64_t* ac = &GG->bytes;
    bool ok = g_alloc(G, GG->H, T * H * 4, tr, ac) && g_alloc(G, GG->Xn, T * H * 4, tr, ac) && g_alloc(G, GG->O, T * H * 4, tr, ac)
           && g_alloc(G, GG->QKV, T * C * 4, tr, ac) && g_alloc(G, GG->Z, T * vdim * 4, tr, ac) && g_alloc(G, GG->A, T * nv * 4, tr, ac)
           && g_alloc(G, GG->B, T * nv * 4, tr, ac) && g_alloc(G, GG->ACT, T * C * 4, tr, ac) && g_alloc(G, GG->CORE, T * std::max(vdim, ad) * 4, tr, ac)
           && g_alloc(G, GG->Gb, T * I * 4, tr, ac) && g_alloc(G, GG->U, T * I * 4, tr, ac) && g_alloc(G, GG->Q2, T * q2 * 4, tr, ac)
           && g_alloc(G, GG->KP, T * kvd * 4, tr, ac) && g_alloc(G, GG->VP, T * kvd * 4, tr, ac) && g_alloc(G, GG->QR, T * ad * 4, tr, ac)
           && g_alloc(G, GG->CS, T * rd * 4, tr, ac) && g_alloc(G, GG->SN, T * rd * 4, tr, ac) && g_alloc(G, GG->LOG, (size_t)GG->Tlog * c.vocab * 4, tr, ac)
           && g_alloc(G, GG->CAT, T * 2 * H * 4, tr, ac) && g_alloc(G, GG->FH, T * H * 4, tr, ac)
           && g_alloc(G, GG->SEL, (size_t)GG->Tlog * (SEL_HDR + 2 * SEL_CAP) * 4, tr, ac)
           && g_alloc(G, GG->DPOS, 16, tr, ac) && g_alloc(G, GG->DTP, sizeof(TreePDev), tr, ac) && g_alloc(G, GG->DTP0, sizeof(TreePDev), tr, ac);
    if (ok) { TreePDev z{}; ok = G.check(G.api.cuMemcpyHtoD(GG->DTP0, &z, sizeof z), "graph upload") && G.check(G.api.cuMemcpyHtoD(GG->DTP, &z, sizeof z), "graph upload"); }
    auto pin = [&](size_t bytes) -> void* {
        void* p = nullptr; if (!ok) return nullptr;
        if (!G.check(G.api.cuMemAllocHost(&p, std::max<size_t>(bytes, 64)), "pinned host buffer")) { ok = false; return nullptr; }
        GG->pinned.push_back(p); return p;
    };
    GG->ph.emb = (float*)pin(T * H * 4); GG->ph.cs = (float*)pin(T * rd * 4); GG->ph.sn = (float*)pin(T * rd * 4);
    GG->ph.pos = (int32_t*)pin(16); GG->ph.tp = (TreePDev*)pin(sizeof(TreePDev)); GG->ph.fh = (float*)pin(T * H * 4);
    GG->ph.sel = (int32_t*)pin((size_t)GG->Tlog * (SEL_HDR + 2 * SEL_CAP) * 4); GG->ph.log = (float*)pin((size_t)GG->Tlog * c.vocab * 4);
    GG->ph.memb = (float*)pin((size_t)GG->Tlog * H * 4); GG->ph.mhid = (float*)pin((size_t)GG->Tlog * H * 4);
    GG->ph.mcs = (float*)pin((size_t)GG->Tlog * rd * 4); GG->ph.msn = (float*)pin((size_t)GG->Tlog * rd * 4); GG->ph.mpos = (int32_t*)pin(16);
    GG->ph.mtp0 = (TreePDev*)pin(sizeof(TreePDev)); GG->ph.mfh = (float*)pin((size_t)H * 4); GG->ph.pflag = (int32_t*)pin(16);
    if (ok) { *GG->ph.mtp0 = TreePDev{}; }
    if (!ok) { md.graph = GG.release(); graph_free(md); set_err(G.err); return false; }
    // session 8: scratch of the batched GDN replay, allocated now (a commit must never need VRAM at run time); a failure only
    // disables FORMIC_COMMIT_BATCH (per-layer replay)
    if (md.n_gdn > 0) {
        constexpr int NP = 11; const int Cc = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
        if (!(G.api.cuMemAlloc(&GG->ACTB, (size_t)md.n_gdn * SPEC_MAX * Cc * 4) == 0 && G.api.cuMemAlloc(&GG->GBT, (size_t)md.n_gdn * NP * 8) == 0)) {
            if (GG->ACTB) { G.api.cuMemFree(GG->ACTB); GG->ACTB = 0; }
            if (GG->GBT) { G.api.cuMemFree(GG->GBT); GG->GBT = 0; }
        }
    }
    md.graph = GG.release();
    G.graph_epoch++;
    return true;
}
static bool graph_ready(Model& md) {
    return md.gpu && md.gpu->ready && md.gpu_enabled && md.graph_enabled && md.graph && (md.gpu->mode == 1 || md.gpu->mode == 3) && md.gpu->use_fk;
}

// ---- device state
static uint64_t gstate_bytes_for(const Model& md, int max_ctx) {
    const fm_config& c = md.cfg; const int C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
    const uint64_t slots = md.n_attn + (md.has_mtp ? 1 : 0);
    return slots * 2 * (uint64_t)max_ctx * c.n_kv * c.head_dim * 2 + 2ull * md.n_gdn * c.lin_nv * c.lin_dk * c.lin_dv * 4
         + 2ull * md.n_gdn * (c.conv_k - 1) * C * 4 + (uint64_t)md.n_gdn * SPEC_MAX * (C + 2 * c.lin_nv) * 4;
}
static bool gstate_alloc(Model& md, State& S) {
    if (S.g) return true;
    GpuBackend& G = *md.gpu; const fm_config& c = md.cfg; const int C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
    auto g = new GState(); g->G = &G; g->api = G.api; g->max_ctx = S.max_ctx; g->slots = md.n_attn + (md.has_mtp ? 1 : 0);
    F1KVPool* pool = (S.want_paged && md.graph) ? md.graph->kvpool : nullptr;
    if (S.want_paged && !pool) { delete g; set_err("paged state: no KV pool (fm_kv_pool first)"); return false; }
    const size_t kvb = pool ? 0 : (size_t)g->slots * S.max_ctx * c.n_kv * c.head_dim * 2, ssb = (size_t)md.n_gdn * c.lin_nv * c.lin_dk * c.lin_dv * 4;
    const size_t cvb = (size_t)md.n_gdn * (c.conv_k - 1) * C * 4;
    bool ok = pool ? (g->pool = pool, g->kc = pool->k, g->vc = pool->v,
                      g_alloc(G, g->pt, (size_t)((S.max_ctx + pool->P - 1) >> pool->psh) * 4, nullptr, &g->bytes))
                   : (g_alloc(G, g->kc, kvb, nullptr, &g->bytes) && g_alloc(G, g->vc, kvb, nullptr, &g->bytes));
    ok = ok && g_alloc(G, g->ssm[0], ssb, nullptr, &g->bytes) && g_alloc(G, g->ssm[1], ssb, nullptr, &g->bytes)
           && g_alloc(G, g->conv[0], cvb, nullptr, &g->bytes) && g_alloc(G, g->conv[1], cvb, nullptr, &g->bytes)
           && g_alloc(G, g->trx, (size_t)md.n_gdn * SPEC_MAX * C * 4, nullptr, &g->bytes) && g_alloc(G, g->tra, (size_t)md.n_gdn * SPEC_MAX * c.lin_nv * 4, nullptr, &g->bytes)
           && g_alloc(G, g->trb, (size_t)md.n_gdn * SPEC_MAX * c.lin_nv * 4, nullptr, &g->bytes);
    g->cur.assign(md.n_gdn, 0);
    S.g = g;
    if (!ok) { set_err(G.err + " (device state)"); return false; }
    return true;
}
static size_t g_kv_slot_elems(const Model& md, const State& S) {
    if (S.g && S.g->pool) return ((size_t)S.g->pool->npages << S.g->pool->psh) * md.cfg.n_kv * md.cfg.head_dim;   // R1: pool slot stride
    return (size_t)S.max_ctx * md.cfg.n_kv * md.cfg.head_dim;
}
// R1: pages of the rows [0, end) of a paged state (taken from the pool before a pass; never during a capture)
static bool g_pages_ensure(Model& md, State& S, int end) {
    if (!S.g || !S.g->pool) return true;
    GState& g = *S.g; F1KVPool& P = *g.pool; end = std::min(end, S.max_ctx);
    const int need = (end + P.P - 1) >> P.psh, have = (int)g.pages.size();
    if (need <= have) return true;
    if (need - have > (int)P.free.size()) { set_err("KV pool full: " + std::to_string(need - have) + " page(s) needed, " + std::to_string(P.free.size()) + " free (" + std::to_string(P.npages) + " in the pool)"); return false; }
    for (int j = have; j < need; j++) { g.pages.push_back(P.free.back()); P.free.pop_back(); }
    if (!g.G->check(g.api.cuMemcpyHtoD(g.pt + (CUdeviceptr)((size_t)have * 4), g.pages.data() + have, (size_t)(need - have) * 4), "page table upload")) { set_err(g.G->err); return false; }
    return true;
}
static void g_pages_trim(State& S, int end) {
    if (!S.g || !S.g->pool) return;
    GState& g = *S.g; const int keep = (end + g.pool->P - 1) >> g.pool->psh;
    while ((int)g.pages.size() > keep) { g.pool->free.push_back(g.pages.back()); g.pages.pop_back(); }
}
// R1: (device pointer, bytes) of rows [r0, r0 + n) of attention slot l, in chunks that never cross a page
template <typename F> static bool g_kv_rows(const Model& md, const State& S, CUdeviceptr base, int l, size_t r0, size_t n, F&& f) {
    const size_t per = (size_t)md.cfg.n_kv * md.cfg.head_dim, kve = g_kv_slot_elems(md, S);
    const GState& g = *S.g; CUdeviceptr sb = base + (CUdeviceptr)((size_t)l * kve * 2);
    if (!g.pool) return f(sb + (CUdeviceptr)(r0 * per * 2), r0, n);
    for (size_t r = r0; r < r0 + n;) {
        const size_t pg = r >> g.pool->psh, in = r & (size_t)(g.pool->P - 1), m = std::min(r0 + n - r, (size_t)g.pool->P - in);
        if (!f(sb + (CUdeviceptr)((((size_t)g.pages[pg] << g.pool->psh) + in) * per * 2), r, m)) return false;
        r += m;
    }
    return true;
}
static size_t g_ssm_elems(const Model& md) { return (size_t)md.cfg.lin_nv * md.cfg.lin_dk * md.cfg.lin_dv; }
static size_t g_conv_elems(const Model& md) { const fm_config& c = md.cfg; return (size_t)(c.conv_k - 1) * (2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv); }
// host -> device (the device copy becomes authoritative)
static bool gstate_upload(Model& md, State& S) {
    if (!gstate_alloc(md, S)) return false;
    side_join_sync(*md.gpu);
    GState& g = *S.g; CudaApi& a = g.G->api; const size_t per = (size_t)md.cfg.n_kv * md.cfg.head_dim;
    const size_t rows = (size_t)std::max(S.pos, S.mtp_pos);
    if (!g_pages_ensure(md, S, (int)rows)) return false;
    for (int l = 0; l < g.slots; l++)
        for (int kv = 0; kv < 2; kv++)
            if (rows && !g_kv_rows(md, S, kv ? g.vc : g.kc, l, 0, rows, [&](CUdeviceptr d, size_t r, size_t n) {
                    return g.G->check(a.cuMemcpyHtoD(d, (kv ? S.vc[l] : S.kc[l]).data() + r * per, n * per * 2), "state upload"); })) return false;
    for (int s = 0; s < md.n_gdn; s++) {
        g.cur[s] = 0;
        if (!g.G->check(a.cuMemcpyHtoD(g.ssm[0] + (size_t)s * g_ssm_elems(md) * 4, S.ssm[s].data(), g_ssm_elems(md) * 4), "state upload") ||
            !g.G->check(a.cuMemcpyHtoD(g.conv[0] + (size_t)s * g_conv_elems(md) * 4, S.conv[s].data(), g_conv_elems(md) * 4), "state upload")) return false;
    }
    S.dev = true; return true;
}
// device -> host (the host copy becomes authoritative)
static bool gstate_download(Model& md, State& S) {
    if (!S.g || !S.dev) return true;
    GState& g = *S.g; CudaApi& a = g.G->api; const size_t per = (size_t)md.cfg.n_kv * md.cfg.head_dim;
    side_join(*g.G);
    a.cuStreamSynchronize(g.G->s_comp);
    const size_t rows = (size_t)std::max(S.pos, S.mtp_pos);
    for (int l = 0; l < g.slots; l++)
        for (int kv = 0; kv < 2; kv++)
            if (rows && !g_kv_rows(md, S, kv ? g.vc : g.kc, l, 0, rows, [&](CUdeviceptr d, size_t r, size_t n) {
                    return g.G->check(a.cuMemcpyDtoH((kv ? S.vc[l] : S.kc[l]).data() + r * per, d, n * per * 2), "state download"); })) return false;
    for (int s = 0; s < md.n_gdn; s++) {
        if (!g.G->check(a.cuMemcpyDtoH(S.ssm[s].data(), g.ssm[g.cur[s]] + (size_t)s * g_ssm_elems(md) * 4, g_ssm_elems(md) * 4), "state download") ||
            !g.G->check(a.cuMemcpyDtoH(S.conv[s].data(), g.conv[g.cur[s]] + (size_t)s * g_conv_elems(md) * 4, g_conv_elems(md) * 4), "state download")) return false;
    }
    S.dev = false; return true;
}

// ---- linears with device inputs / outputs (all groups on the GPU: resident, or streamed in mode stream)
struct DJ { const FE8* M; CUdeviceptr X; int ldx; CUdeviceptr Y; int ldy; };
// session 7 (fusion): with red != null, glin may leave the segment reduction of its jobs to the caller's next kernel:
// *deferred = true and red[j] describes job j (partials or reduced Y). Only when the call is ONE F1X4 launch (every job
// F1X4 with the same product kind, <= 6 jobs, T within one launch), so that no later launch reuses the partial buffer
// before the consumer runs. Otherwise *deferred = false and the outputs are reduced as usual.
static bool glin_impl(Model& md, const DJ* jobs, int nj, int T);
static bool glin(Model& md, const DJ* jobs, int nj, int T, RedInHost* red = nullptr, bool* deferred = nullptr) {
    GpuBackend& G = *md.gpu;
    bool dfr = red && G.mode == 1 && nj <= 6;
    for (int j = 0; dfr && j < nj; j++) { const FVGpu* D = jobs[j].M->fvg; dfr = D && D->fx && !D->fx8 && D->tc == jobs[0].M->fvg->tc; }
    dfr = dfr && T <= fx_chunk(G, jobs[0].M->fvg->tc);                      // one launch only
    if (deferred) *deferred = false;
    if (!dfr) return glin_impl(md, jobs, nj, T);
    std::vector<RedInHost> dv; G.defer = &dv;
    const bool ok = glin_impl(md, jobs, nj, T);
    G.defer = nullptr;
    if (!ok) return false;
    if ((int)dv.size() != nj) { G.err = "deferred reduction: unexpected launch split"; return false; }
    for (int j = 0; j < nj; j++) red[j] = dv[j];
    if (deferred) *deferred = true;
    return true;
}
static bool glin_impl(Model& md, const DJ* jobs, int nj, int T) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api; Prof& P = md.prof;
    const int kind = jobs[0].M->kind; P.n_runlin++; P.kcalls[kind]++;
    const bool timed = P.level >= 2; double t0 = now_s();
    if (timed) { a.cuStreamSynchronize(G.s_comp); t0 = now_s(); a.cuEventRecord(G.ev_k0, G.s_comp); }
    std::vector<FKJobHost> fj[4]; std::vector<F3JobHost> f3j[2]; std::vector<FXJobHost> fxj[2];   // fj[esc + 2 * tc], fxj[tc]
    for (int j = 0; j < nj; j++) {
        const FE8& M = *jobs[j].M; const FVGpu& D = *M.fvg;
        P.kweights[kind] += (uint64_t)M.m * M.n; P.kbytes[kind] += D.fx ? D.fx_bytes : (D.f3 ? M.fv3->h.data_words * 4 : M.fv->h.data_len);
        if (D.fx) { fxj[D.tc ? 1 : 0].push_back(fxjob(D, M, jobs[j].X, jobs[j].ldx, jobs[j].Y, jobs[j].ldy)); continue; }
        if (!D.gpu_groups) continue;
        if (D.f3) f3j[M.fv3->has_esc ? 1 : 0].push_back(f3job(D, M, D.f3data, 0, D.gpu_groups * 8, jobs[j].X, jobs[j].ldx, jobs[j].Y, jobs[j].ldy));
        else fj[(M.fv->has_esc ? 1 : 0) + (D.tc ? 2 : 0)].push_back(fkjob(D, M, D.data, 0, D.gpu_groups, jobs[j].X, jobs[j].ldx, jobs[j].Y, jobs[j].ldy));
    }
    for (int e = 0; e < 4; e++) if (!fj[e].empty() && !gpu_run_fk(G, fj[e], T, (e & 1) == 1, e >= 2)) return false;
    for (int e = 0; e < 2; e++) if (!f3j[e].empty() && !gpu_run_f3(G, f3j[e], T, e == 1)) return false;
    for (int e = 0; e < 2; e++) if (!fxj[e].empty() && !gpu_run_fx(G, fxj[e], T, e == 1)) return false;
    if (G.mode == 3) {
        int b = 0;
        for (int j = 0; j < nj; j++) {
            const FE8& M = *jobs[j].M; const FVGpu& D = *M.fvg; const uint32_t ng = M.m / 8; uint32_t done = D.gpu_groups;
            if (D.fx) continue;                                             // F1X4: fully resident
            if (D.f3) { if (!gpu_f3_stream(G, D, M, jobs[j].X, jobs[j].ldx, jobs[j].Y, jobs[j].ldy, T, b)) return false; continue; }
            while (done < ng) {
                uint32_t g1 = done; const uint64_t base = M.fv->grpoff[done];
                while (g1 < ng && M.fv->grpoff[g1 + 1] - base <= G.capStage - 64) g1++;
                if (g1 == done) { G.err = "staging buffer smaller than one group"; return false; }
                const size_t bytes = M.fv->grpoff[g1] - base;
                a.cuStreamWaitEvent(G.s_copy, G.ev_done[b], 0);
                if (!G.check(a.cuMemcpyHtoDAsync(G.dStage[b], D.stream_src(M.fv->data, base), bytes, G.s_copy), "stream upload")) return false;
                a.cuEventRecord(G.ev_copied[b], G.s_copy);
                a.cuStreamWaitEvent(G.s_comp, G.ev_copied[b], 0);
                std::vector<FKJobHost> one{ fkjob(D, M, G.dStage[b], done, g1 - done, jobs[j].X, jobs[j].ldx, jobs[j].Y, jobs[j].ldy) };
                if (!gpu_run_fk(G, one, T, M.fv->has_esc, D.tc)) return false;
                a.cuEventRecord(G.ev_done[b], G.s_comp);
                G.streamed_bytes += bytes; done = g1; b ^= 1;
            }
        }
    }
    if (timed) {
        a.cuEventRecord(G.ev_k1, G.s_comp); a.cuStreamSynchronize(G.s_comp);
        float ms = 0.f; if (a.cuEventElapsedTime(&ms, G.ev_k0, G.ev_k1) == 0) P.kgpu[kind] += ms * 1e-3;
    }
    const double dt = now_s() - t0; P.kwall[kind] += dt; P.t[P_LIN] += dt;
    return true;
}
// phase timer of the graph: at profiling level >= 2 the stream is synchronised around the phase (GPU time of the phase)
struct GPhase {
    Model& md; int k; double t0;
    GPhase(Model& m, int kk) : md(m), k(kk) { if (md.prof.level >= 2) md.gpu->api.cuStreamSynchronize(md.gpu->s_comp); t0 = now_s(); }
    ~GPhase() { if (md.prof.level >= 2) md.gpu->api.cuStreamSynchronize(md.gpu->s_comp); md.prof.t[k] += now_s() - t0; }
};
// stream synchronisation of the graph; the host time blocked here is accumulated in P_SYNCW (A0 profile)
static bool g_sync(Model& md, const char* what = "synchronize") {
    PScope ps(&md.prof.t[P_SYNCW]); GpuBackend& G = *md.gpu; G.n_sync++;
    return G.check(G.api.cuStreamSynchronize(G.s_comp), what);
}
static bool g_launch(GpuBackend& G, CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void** args) {
    G.n_launch++;
    return G.check(G.launch(f, gx, gy, gz, bx, 1, 1, 0, G.s_comp, args), "graph kernel launch");
}
static bool g_add_norm(Model& md, CUdeviceptr H, CUdeviceptr O, CUdeviceptr w, CUdeviceptr Y, int T, int ldy = 0) {
    GpuBackend& G = *md.gpu; int n = md.cfg.hidden; float eps = md.cfg.eps; if (!ldy) ldy = n;
    void* args[] = { &H, &O, &w, &Y, &n, &eps, &ldy };
    return g_launch(G, G.g_add_norm, T, 1, 1, 32, args);
}
static bool g_add(Model& md, CUdeviceptr H, CUdeviceptr O, int count) {
    GpuBackend& G = *md.gpu; void* args[] = { &H, &O, &count };
    return g_launch(G, G.g_add, (unsigned)std::min(1024, (count + 255) / 256), 1, 1, 256, args);
}
// session 7 (fusion, single-chunk passes): "H = bf16(H + O); Y = norm(H)" where O may be the pending (unreduced) output
// projection of the previous step: the reduction then runs inside g_red_add_norm, in the order of fk_reduce.
static bool g_add_norm_f(Model& md, CUdeviceptr w, CUdeviceptr Y, int T) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    if (!GG.has_pendO) return g_add_norm(md, GG.H, GG.O, w, Y, T);
    GG.has_pendO = false;
    CUdeviceptr H = GG.H; RedInHost o = GG.pendO; int n = md.cfg.hidden, ldy = n; float eps = md.cfg.eps;
    void* args[] = { &H, &o, &w, &Y, &n, &eps, &ldy };
    return g_launch(G, G.g_red_add_norm, (unsigned)T, 1, 1, 256, args);
}
static bool g_add_f(Model& md, int T) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; int n = md.cfg.hidden, count = T * n;
    if (!GG.has_pendO) return g_add(md, GG.H, GG.O, count);
    GG.has_pendO = false;
    CUdeviceptr H = GG.H; RedInHost o = GG.pendO;
    void* args[] = { &H, &o, &n, &count };
    return g_launch(G, G.g_red_add, (unsigned)std::min(1024, (count + 255) / 256), 1, 1, 256, args);
}
// output projection of a mixer / MLP: in a fused single-chunk pass its reduction is left to the next g_add_norm_f
static bool glin_out(Model& md, const DJ& j, int T) {
    GGraph& GG = *md.graph;
    return glin(md, &j, 1, T, GG.fuse_on ? &GG.pendO : nullptr, &GG.has_pendO);
}
// mRoPE cos / sin of T tokens (exactly the CPU attn_layer computation)
static void rope_tables(Model& md, const State& S, int T, float* cs, float* sn) {
    const int rd = md.cfg.rot_dim, half = rd / 2;
    for (int t = 0; t < T; t++) {
        int p3[3];
        if (md.cur_pos3) { p3[0] = md.cur_pos3[3 * t]; p3[1] = md.cur_pos3[3 * t + 1]; p3[2] = md.cur_pos3[3 * t + 2]; }
        else p3[0] = p3[1] = p3[2] = S.pos + (md.tree.on ? md.tree.depth[t] : t) + S.rope_delta;     // tree: node position = depth
        for (int i = 0; i < rd; i++) {
            const int j = i % half, ax = (j % 3 == 1) ? 1 : ((j % 3 == 2 && j < 30) ? 2 : 0);
            float fr = (float)p3[ax] * md.rope_inv[j]; cs[(size_t)t * rd + i] = bf16r(cosf(fr)); sn[(size_t)t * rd + i] = bf16r(sinf(fr));
        }
    }
}
// A2: base position (and tree descriptor) of the current call, read by the attention / GDN kernels from device memory.
// Written once per call into the pinned staging and copied in-stream (a CUDA graph captures the copy, not the value).
// The previous call always ended with a synchronisation, so the pinned fields are free to be rewritten.
static bool g_set_base(Model& md, int base, bool tree) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    GG.ph.pos[0] = base; *GG.ph.tp = tree ? tree_dev(md) : TreePDev{}; GG.pos_base = base;
    return G.check(G.api.cuMemcpyHtoDAsync(GG.DPOS, GG.ph.pos, 16, G.s_comp), "upload") &&
           G.check(G.api.cuMemcpyHtoDAsync(GG.DTP, GG.ph.tp, sizeof(TreePDev), G.s_comp), "upload");
}
// attention scratch for this state's context (allocated outside any graph capture)
static bool g_attn_scratch(Model& md, const State& S) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    const size_t need = (size_t)GG.Tatt * md.cfg.n_heads * S.max_ctx * 4;
    if (GG.sc_cap >= need) return true;
    if (G.capturing) { G.err = "attention scratch growth during a CUDA graph capture"; return false; }
    if (GG.SC) G.api.cuMemFree(GG.SC);
    GG.SC = 0; GG.sc_cap = 0; G.graph_epoch++;
    if (!g_alloc(G, GG.SC, need, nullptr, nullptr)) return false;
    GG.sc_cap = need; GG.sc_bytes = need; return true;
}
// attention layer (slot = KV slot) for T tokens at positions S.pos..; Xn -> O. Positions: base DPOS + (S.pos - pos_base + t0).
static bool g_attn(Model& md, const Layer& L, const GLayerW& W, State& S, int T, int slot) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; GState& g = *S.g; const fm_config& c = md.cfg;
    const int hd = c.head_dim, nh = c.n_heads, nkv = c.n_kv, H = c.hidden, rd = c.rot_dim;
    DJ jq[3] = { { L.q, GG.Xn, H, GG.Q2, nh * hd * 2 }, { L.k, GG.Xn, H, GG.KP, nkv * hd }, { L.v, GG.Xn, H, GG.VP, nkv * hd } };
    if (!glin(md, jq, 3, T)) return false;
    {
        GPhase ph(md, P_ATTN);
        const size_t kve = g_kv_slot_elems(md, S);
        CUdeviceptr KC = g.kc + (size_t)slot * kve * 2, VC = g.vc + (size_t)slot * kve * 2;
        int padd = S.pos - GG.pos_base; float eps = c.eps;
        CUdeviceptr PT = g.pt; int psh = g.pool ? g.pool->psh : 0; const bool pg = g.pool != nullptr;     // R1 paged KV
        { void* args[] = { &GG.Q2, &GG.KP, &GG.VP, (void*)&W.q_norm, (void*)&W.k_norm, &GG.CS, &GG.SN, &GG.QR, &KC, &VC, &GG.DPOS, &padd, (void*)&nh, (void*)&nkv, (void*)&hd, (void*)&rd, &eps, &PT, &psh };
          if (!g_launch(G, pg ? G.g_attn_prep_pg : G.g_attn_prep, T, nh + nkv, 1, 32, args)) return false; }
        if (!g_attn_scratch(md, S)) return false;
        int ldsc = S.max_ctx; float scale = 1.0f / sqrtf((float)hd);
        for (int t0 = 0; t0 < T; t0 += GG.Tatt) {          // tree passes have T <= SPEC_MAX = Tatt: a single chunk
            const int tt = std::min(GG.Tatt, T - t0); int pa = S.pos - GG.pos_base + t0;
            CUdeviceptr QR = GG.QR + (size_t)t0 * nh * hd * 4, Q2 = GG.Q2 + (size_t)t0 * nh * hd * 2 * 4, CO = GG.CORE + (size_t)t0 * nh * hd * 4;
            const int npos = GG.grid_npos > 0 ? GG.grid_npos : S.pos + t0 + tt;     // extra blocks exit (p >= npos)
            { void* args[] = { &QR, &KC, &GG.SC, &GG.DPOS, &pa, (void*)&nh, (void*)&nkv, (void*)&hd, &ldsc, &scale, &GG.DTP, &PT, &psh };
              if (!g_launch(G, pg ? G.g_attn_scores_pg : G.g_attn_scores, (unsigned)((npos + 127) / 128), tt, nh, 128, args)) return false; }
            { void* args[] = { &GG.SC, &VC, &Q2, &CO, &GG.DPOS, &pa, (void*)&nh, (void*)&nkv, (void*)&hd, &ldsc, &GG.DTP, &PT, &psh };
              if (!g_launch(G, pg ? G.g_attn_out_pg : G.g_attn_out, tt, nh, 1, 256, args)) return false; }
        }
    }
    DJ jo{ L.o, GG.CORE, nh * hd, GG.O, H };
    return glin_out(md, jo, T);
}
// GDN layer for T tokens; first = this pass has not written the layer's state yet (read cur, write alt)
static bool g_gdn(Model& md, const Layer& L, const GLayerW& W, State& S, int T, bool first, bool spec, int tok0) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; GState& g = *S.g; const fm_config& c = md.cfg;
    const int H = c.hidden, C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, nv = c.lin_nv, vdim = nv * c.lin_dv, slot = L.gdn_slot;
    CUdeviceptr X = GG.QKV, A = GG.A, B = GG.B;
    if (spec) { X = g.trx + ((size_t)slot * SPEC_MAX + tok0) * C * 4; A = g.tra + ((size_t)slot * SPEC_MAX + tok0) * nv * 4; B = g.trb + ((size_t)slot * SPEC_MAX + tok0) * nv * 4; }
    DJ ji[4] = { { L.qkv, GG.Xn, H, X, C }, { L.z, GG.Xn, H, GG.Z, vdim }, { L.b, GG.Xn, H, B, nv }, { L.a, GG.Xn, H, A, nv } };
    if (!glin(md, ji, 4, T)) return false;
    {
        GPhase ph(md, P_GDN);
        const int cur = g.cur[slot], alt = cur ^ 1, K = c.conv_k;
        CUdeviceptr hin = g.conv[first ? cur : alt] + (size_t)slot * g_conv_elems(md) * 4, hout = g.conv[alt] + (size_t)slot * g_conv_elems(md) * 4;
        { void* args[] = { &X, &hin, &hout, (void*)&W.conv_w, &GG.ACT, (void*)&C, (void*)&K, &T, &GG.DTP };
          if (!g_launch(G, G.g_gdn_conv, (unsigned)((C + 127) / 128), 1, 1, 128, args)) return false; }
        CUdeviceptr Sin = g.ssm[first ? cur : alt] + (size_t)slot * g_ssm_elems(md) * 4, Sout = g.ssm[alt] + (size_t)slot * g_ssm_elems(md) * 4;
        int act_ld = C, ab_ld = nv, nk = c.lin_nk, kd = c.lin_dk, vd = c.lin_dv; float eps = c.eps;
        void* args[] = { &Sin, &Sout, &GG.ACT, &act_ld, &A, &B, &ab_ld, &GG.Z, (void*)&W.A_log, (void*)&W.dt_bias, (void*)&W.gnorm_w, &GG.CORE, &T, &nk, (void*)&nv, &kd, &vd, &eps, &GG.DTP, &GG.TS };
        if (!g_launch(G, G.g_gdn_rec, nv, 1, 1, vd, args)) return false;
    }
    DJ jo{ L.out, GG.CORE, vdim, GG.O, H };
    return glin_out(md, jo, T);
}
static bool g_mlp(Model& md, const Layer& L, int T) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const fm_config& c = md.cfg; const int I = c.inter, H = c.hidden;
    DJ jg[2] = { { L.gate, GG.Xn, H, GG.Gb, I }, { L.up, GG.Xn, H, GG.U, I } };
    RedInHost rg[2]; bool dg = false;
    if (!glin(md, jg, 2, T, GG.fuse_on ? rg : nullptr, &dg)) return false;
    { GPhase ph(md, P_ACT); int cnt = T * I;
      if (dg) {                                   // session 7: both reductions inside the SwiGLU kernel
          CUdeviceptr Gp = GG.Gb; int Iv = I; void* args[] = { &rg[0], &rg[1], &Gp, &Iv, &cnt };
          if (!g_launch(G, G.g_red_swiglu, (unsigned)std::min(1024, (cnt + 255) / 256), 1, 1, 256, args)) return false;
      } else {
          void* args[] = { &GG.Gb, &GG.U, &cnt };
          if (!g_launch(G, G.g_swiglu, (unsigned)std::min(1024, (cnt + 255) / 256), 1, 1, 256, args)) return false;
      } }
    DJ jd{ L.down, GG.Gb, I, GG.O, H };
    return glin_out(md, jd, T);
}
// A1 / A3: device selection of `rows` logit rows at L (stride ld, n values) -> host rows of SEL_HDR + 2 * SEL_CAP words
static bool g_select_rows(Model& md, CUdeviceptr L, int ld, int rows, int n, int32_t* host) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    PScope ps(&md.prof.t[P_SELECT]);
    if (rows > GG.Tlog) { G.err = "selection: too many rows"; return false; }
    int K = md.sel_K, cap = SEL_CAP;
    void* args[] = { &L, &ld, &n, &K, &cap, &GG.SEL };
    if (!g_launch(G, G.g_select, (unsigned)rows, 1, 1, 1024, args)) return false;
    const size_t bytes = (size_t)rows * (SEL_HDR + 2 * SEL_CAP) * 4;
    if (!G.check(G.api.cuMemcpyDtoHAsync(host, GG.SEL, bytes, G.s_comp), "selection download")) return false;
    G.d2h_bytes += bytes;
    return g_sync(md);
}
// LM head of nt tokens whose normalised hidden states are at Xsrc (stride H); logits -> host dst (stride vocab), or with
// md.sel_K > 0 the selection of each row -> md.sel_out rows sel_row0 + t (the logits stay in LOG, fm_logits_fetch)
static bool g_head(Model& md, CUdeviceptr Xsrc, int nt, float* dst, int sel_row0 = 0, bool lp_ok = false) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const fm_config& c = md.cfg;
    PScope ps(&md.prof.t[P_HEAD]);
    for (int t0 = 0; t0 < nt; t0 += GG.Tlog) {
        const int tt = std::min(GG.Tlog, nt - t0);
        DJ jh{ md.head, Xsrc + (size_t)t0 * c.hidden * 4, c.hidden, GG.LOG, c.vocab };
        if (!glin(md, &jh, 1, tt)) return false;
        if (lp_ok && md.lp.on && (!lp_upload(G, md.lp) || !lp_launch(G, G.g_lp, md.lp, GG.LOG, c.vocab, tt, sel_row0 + t0))) return false;   // W2
        md.head_gen++; md.log_rows = tt; md.log_n = c.vocab;
        if (md.sel_K > 0) {
            if (!g_select_rows(md, GG.LOG, c.vocab, tt, c.vocab, md.sel_out + (size_t)(sel_row0 + t0) * (SEL_HDR + 2 * SEL_CAP))) return false;
            continue;
        }
        if (!G.check(G.api.cuMemcpyDtoHAsync(dst + (size_t)t0 * c.vocab, GG.LOG, (size_t)tt * c.vocab * 4, G.s_comp), "logits download")) return false;
        if (!g_sync(md)) return false;
        G.d2h_bytes += (uint64_t)tt * c.vocab * 4;
    }
    return true;
}

// forward of n tokens on the GPU graph by chunks (prefill, hidden dumps, multimodal): uploads from pageable host vectors,
// one synchronisation per head chunk. Same kernels and order as the single-chunk path below.
static int forward_gpu_multi(Model& md, State& S, const int32_t* tokens, int n, float* logits, int all_logits, float* hidden_dump, int chunk, bool spec, float* final_hidden) {
    const fm_config& c = md.cfg; GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api;
    GState& g = *S.g;
    const int H = c.hidden, rd = c.rot_dim, pos_in = S.pos;
    if (spec) S.spec_pos0 = S.pos;
    GG.grid_npos = 0;
    if (!g_set_base(md, pos_in, md.tree.on != 0)) { set_err(G.err); return -1; }
    std::vector<float> Hh, cs, sn;
    std::vector<uint8_t> written(md.n_gdn, 0);
    int rc = 0;
    if (chunk <= 0 || chunk > GG.Tmax) chunk = GG.Tmax;
    for (int c0 = 0; c0 < n && rc == 0; c0 += chunk) {
        const int T = std::min(chunk, n - c0);
        Hh.assign((size_t)T * H, 0.f); cs.assign((size_t)T * rd, 0.f); sn.assign((size_t)T * rd, 0.f);
        { PScope ps(&md.prof.t[P_EMBED]); embed_rows(md, tokens + c0, T, Hh.data()); }
        if (md.mm_embeds) for (int t = 0; t < T; t++) if (md.mm_mask[c0 + t]) memcpy(Hh.data() + (size_t)t * H, md.mm_embeds + (size_t)(c0 + t) * H, 4 * (size_t)H);
        md.cur_pos3 = md.mm_pos3 ? md.mm_pos3 + 3 * (size_t)c0 : nullptr;
        rope_tables(md, S, T, cs.data(), sn.data());
        if (!G.check(a.cuMemcpyHtoDAsync(GG.H, Hh.data(), Hh.size() * 4, G.s_comp), "upload") || !G.check(a.cuMemcpyHtoDAsync(GG.CS, cs.data(), cs.size() * 4, G.s_comp), "upload")
            || !G.check(a.cuMemcpyHtoDAsync(GG.SN, sn.data(), sn.size() * 4, G.s_comp), "upload")) { rc = -1; break; }
        G.h2d_bytes += (Hh.size() + 2 * cs.size()) * 4;
        if (hidden_dump) { a.cuStreamSynchronize(G.s_comp); for (int t = 0; t < T; t++) memcpy(hidden_dump + ((size_t)0 * n + c0 + t) * H, Hh.data() + (size_t)t * H, 4 * H); }
        for (int li = 0; li < c.n_layers; li++) {
            if (md.cancel.load()) { rc = -2; break; }
            const Layer& L = md.layers[li]; const GLayerW& W = GG.L[li];
            bool ok;
            { GPhase ph(md, P_NORM); ok = g_add_norm(md, GG.H, li == 0 ? 0 : GG.O, W.in_ln, GG.Xn, T); }
            if (ok) {
                if (L.attn) ok = g_attn(md, L, W, S, T, L.attn_slot);
                else { ok = g_gdn(md, L, W, S, T, !written[L.gdn_slot], spec, c0); written[L.gdn_slot] = 1; }
            }
            if (ok) { GPhase ph(md, P_NORM); ok = g_add_norm(md, GG.H, GG.O, W.post_ln, GG.Xn, T); }
            if (ok) ok = g_mlp(md, L, T);
            if (ok && hidden_dump) {     // tests: residual stream after the layer (H + O, without modifying the pipeline)
                std::vector<float> hb((size_t)T * H), ob((size_t)T * H);
                a.cuMemcpyDtoH(hb.data(), GG.H, hb.size() * 4); a.cuMemcpyDtoH(ob.data(), GG.O, ob.size() * 4);
                for (size_t i = 0; i < hb.size(); i++) hb[i] = bf16r(hb[i] + ob[i]);
                for (int t = 0; t < T; t++) memcpy(hidden_dump + ((size_t)(li + 1) * n + c0 + t) * H, hb.data() + (size_t)t * H, 4 * H);
            }
            if (!ok) { rc = -1; break; }
        }
        if (rc) break;
        const bool want_head = (logits || md.sel_K > 0) && (all_logits || c0 + T >= n);
        {   // fusion: final residual add + final norm in one launch (same operations: H = bf16(H + O), FH = norm(H))
            GPhase ph(md, P_NORM);
            const bool ok = (final_hidden || want_head) ? g_add_norm(md, GG.H, GG.O, GG.final_norm, GG.FH, T) : g_add(md, GG.H, GG.O, T * H);
            if (!ok) { rc = -1; break; }
        }
        S.pos += T;
        if (final_hidden) {
            if (!G.check(a.cuMemcpyDtoHAsync(final_hidden + (size_t)c0 * H, GG.FH, (size_t)T * H * 4, G.s_comp), "download")) { rc = -1; break; }
            G.d2h_bytes += (uint64_t)T * H * 4;
        }
        if (want_head) {
            const int t_from = all_logits ? 0 : T - 1, cnt = T - t_from;
            if (!g_head(md, GG.FH + (size_t)t_from * H * 4, cnt, logits ? (all_logits ? logits + (size_t)c0 * c.vocab : logits) : nullptr,
                        all_logits ? c0 : 0, true)) { rc = -1; break; }
        }
    }
    md.cur_pos3 = nullptr;
    if (!g_sync(md)) rc = -1;
    if (rc) {
        S.pos = pos_in;                                   // KV beyond pos is scratch; recurrent states untouched (no swap)
        if (rc == -2) { md.cancel.store(0); set_err("cancelled"); }
        else set_err(G.err.empty() ? std::string("GPU graph failure") : G.err);
        return rc;
    }
    if (spec) S.spec_n = n;                               // commit decides (fm_spec_commit)
    else for (int s = 0; s < md.n_gdn; s++) if (written[s]) g.cur[s] ^= 1;
    md.n_forward++; md.n_tokens += n;
    return 0;
}

// ---- single-chunk passes (decoding step, speculative verification, draft tree): R0 v3 / 3090, A2.
// Inputs go through pinned staging (embeddings, rope, base position, tree), outputs come back to pinned staging (final
// hidden states, selection rows or logits) and are copied to the caller after ONE synchronisation. The GPU work of the
// pass (enqueue_single) is the same sequence of kernels as forward_gpu_multi with one chunk; in mode gpu it is captured
// once per shape in a CUDA graph and replayed (FORMIC_CUDA_GRAPH=0: direct launches). Graph key: tokens, spec, tree, GDN
// buffer parity, selection K, outputs, attention grid bucket; a graph is captured at the second pass of a shape (the first
// one sizes every buffer) and re-captured when graph_epoch moves.
// Session 8 (option 1, FORMIC_PRECAPTURE=1): the attention grid is sized for the whole context (fixed_grid: no position
// bucket in the key; extra blocks exit, results unchanged) and gpu_precapture captures every verification shape before
// the generation. Option 3 (FORMIC_PRUNE=1): o.prune = the verification head goes through g_head_pruned.
struct SingleOut { bool want_fh, want_head; int t_from, cnt; bool prune = false; };

// ---- session 8 (option 3): exact pruned verification head (kernels and proof: g_prune_cand in cuda_backend.inc)
static bool prune_init(Model& md) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    if (GG.RN) return true;
    const FE8& M = *md.head;
    if (!G.prune || !G.use_tc || !G.fx[1][1] || !M.fvg || !M.fvg->fx || M.fvg->fx8 || G.capturing) return true;      // not applicable
    const FVGpu& D = *M.fvg; const int V = md.cfg.vocab;
    if (!g_alloc(G, GG.RN, (size_t)V * 4, nullptr, nullptr) || !g_alloc(G, GG.CAND, (size_t)GG.Tlog * GG.prune_cap * 4, nullptr, nullptr)
        || !g_alloc(G, GG.CCNT, (size_t)GG.Tlog * 4, nullptr, nullptr) || !g_alloc(G, GG.PFLAG, 16, nullptr, nullptr)) return false;
    FXJobHost J = fxjob(D, M, 0, (int)M.n, 0, V);
    void* args[] = { &J, &GG.RN };
    if (!g_launch(G, G.g_rownorm, (unsigned)((V + 127) / 128), 1, 1, 128, args) || !G.check(G.api.cuStreamSynchronize(G.s_comp), "row norms")) {
        G.api.cuMemFree(GG.RN); GG.RN = 0; return false;
    }
    GG.ph.pflag[2] = 0;
    return true;
}
static bool prune_usable(Model& md, int cnt) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const FE8& M = *md.head;
    return G.prune && GG.RN && md.sel_K > 0 && cnt >= G.prune_min && cnt <= GG.Tlog && G.use_tc && G.fx[1][1] && M.fvg && M.fvg->fx && !M.fvg->fx8;
}
// cnt rows of hidden states at X (stride H) -> LOG: Tensor-Core logits of the same F1X4 head, candidates, exact FFMA logits
// of the candidates; the fallback flag goes to the pinned staging (read by the host after the synchronisation)
static bool g_head_pruned(Model& md, CUdeviceptr X, int cnt) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api; const FE8& M = *md.head; const FVGpu& D = *M.fvg;
    int H = md.cfg.hidden, V = md.cfg.vocab, K = md.sel_K, cap = GG.prune_cap, nt = cnt;
    std::vector<FXJobHost> jobs{ fxjob(D, M, X, H, GG.LOG, V) };
    if (!gpu_run_fx(G, jobs, cnt, true)) return false;
    if (!G.check(a.cuMemcpyHtoDAsync(GG.PFLAG, GG.ph.pflag + 2, 4, G.s_comp), "upload")) return false;
    { void* args[] = { &GG.LOG, &V, &V, &X, &H, &GG.RN, &K, &cap, &GG.CAND, &GG.CCNT, &GG.PFLAG };
      if (!g_launch(G, G.g_prune_cand, (unsigned)cnt, 1, 1, 1024, args)) return false; }
    FXJobHost J = fxjob(D, M, 0, H, 0, V);
    { void* args[] = { &J, &X, &H, &GG.LOG, &V, &GG.CAND, &GG.CCNT, &cap, &nt };
      if (!g_launch(G, G.g_exact_rows, (unsigned)((cnt * cap + 127) / 128), 1, 1, 128, args)) return false; }
    return G.check(a.cuMemcpyDtoHAsync(GG.ph.pflag, GG.PFLAG, 4, G.s_comp), "download");
}

static bool enqueue_single(Model& md, State& S, int n, bool spec, const SingleOut& o) {
    const fm_config& c = md.cfg; GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api;
    const int H = c.hidden, rd = c.rot_dim;
    bool ok = G.check(a.cuMemcpyHtoDAsync(GG.H, GG.ph.emb, (size_t)n * H * 4, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.CS, GG.ph.cs, (size_t)n * rd * 4, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.SN, GG.ph.sn, (size_t)n * rd * 4, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.DPOS, GG.ph.pos, 16, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.DTP, GG.ph.tp, sizeof(TreePDev), G.s_comp), "upload");
    struct FuseScope { GGraph& g; FuseScope(GGraph& x, bool on) : g(x) { g.fuse_on = on; g.has_pendO = false; } ~FuseScope() { g.fuse_on = false; g.has_pendO = false; } }
        fs(GG, G.fuse && G.mode == 1);                    // session 7: fused reductions (mode gpu, F1X4 jobs only, see glin)
    for (int li = 0; ok && li < c.n_layers; li++) {
        const Layer& L = md.layers[li]; const GLayerW& W = GG.L[li];
        { GPhase ph(md, P_NORM); ok = li == 0 ? g_add_norm(md, GG.H, 0, W.in_ln, GG.Xn, n) : g_add_norm_f(md, W.in_ln, GG.Xn, n); }
        if (ok) ok = L.attn ? g_attn(md, L, W, S, n, L.attn_slot) : g_gdn(md, L, W, S, n, true, spec, 0);
        if (ok) { GPhase ph(md, P_NORM); ok = g_add_norm_f(md, W.post_ln, GG.Xn, n); }
        if (ok) ok = g_mlp(md, L, n);
    }
    if (ok) { GPhase ph(md, P_NORM); ok = (o.want_fh || o.want_head) ? g_add_norm_f(md, GG.final_norm, GG.FH, n) : g_add_f(md, n); }
    if (ok && GG.has_pendO) { G.err = "fused reduction left pending"; ok = false; }
    if (ok && o.want_fh) ok = G.check(a.cuMemcpyDtoHAsync(GG.ph.fh, GG.FH, (size_t)n * H * 4, G.s_comp), "download");
    if (ok && o.want_head) {
        PScope ps(&md.prof.t[P_HEAD]);
        DJ jh{ md.head, GG.FH + (size_t)o.t_from * H * 4, H, GG.LOG, c.vocab };
        ok = o.prune ? g_head_pruned(md, jh.X, o.cnt) : glin(md, &jh, 1, o.cnt);
        if (ok && md.lp.on) ok = lp_launch(G, G.g_lp, md.lp, GG.LOG, c.vocab, o.cnt, 0);     // W2 (tables uploaded before the graph)
        if (ok && md.sel_K > 0) {
            int K = md.sel_K, cap = SEL_CAP, ld = c.vocab, nv = c.vocab;
            void* args[] = { &GG.LOG, &ld, &nv, &K, &cap, &GG.SEL };
            ok = g_launch(G, G.g_select, (unsigned)o.cnt, 1, 1, 1024, args)
              && G.check(a.cuMemcpyDtoHAsync(GG.ph.sel, GG.SEL, (size_t)o.cnt * (SEL_HDR + 2 * SEL_CAP) * 4, G.s_comp), "selection download");
        } else if (ok) ok = G.check(a.cuMemcpyDtoHAsync(GG.ph.log, GG.LOG, (size_t)o.cnt * c.vocab * 4, G.s_comp), "logits download");
    }
    return ok;
}
// graph key of a single-chunk pass (bucket = 0 with the fixed grid of session 8; bit 47 is reserved for MTP steps)
static uint64_t single_key(const Model& md, const State& S, int n, bool spec, const SingleOut& o, int bucket) {
    const GpuBackend& G = *md.gpu; const GState& g = *S.g;
    return (uint64_t)n | ((uint64_t)spec << 5) | ((uint64_t)(md.tree.on != 0) << 6) | ((uint64_t)(md.n_gdn ? g.cur[0] : 0) << 7)
         | ((uint64_t)(md.sel_K & 63) << 8) | ((uint64_t)o.want_fh << 14) | ((uint64_t)o.want_head << 15) | ((uint64_t)o.cnt << 16)
         | ((uint64_t)(bucket / 512) << 24) | ((uint64_t)G.use_fy << 44) | ((uint64_t)G.fuse << 45)    // session 7 kernels
         | ((uint64_t)G.use_fw << 46) | ((uint64_t)o.prune << 48) | ((uint64_t)md.lp.on << 49);   // 49: W2 processor                                      // session 8
}
// capture the work of `enq` as the graph of `key` (if absent / stale) without running it; -> true if a graph exists
template <class F> static bool graph_capture(Model& md, State& S, uint64_t key, F&& enq) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api; GState& g = *S.g;
    GEntry& e = g.graphs[key];
    if (!e.failed && e.ex && e.epoch != G.graph_epoch) { a.cuGraphExecDestroy(e.ex); e.ex = nullptr; }
    if (e.failed) return false;
    if (e.ex) return true;
    CUgraph gr = nullptr; const uint64_t ep = G.graph_epoch;
    G.capturing = true;
    const bool began = a.cuStreamBeginCapture(G.s_comp, 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */) == 0;
    const bool eok = began && enq();
    const CUresult er = began ? a.cuStreamEndCapture(G.s_comp, &gr) : (CUresult)-1;   // always ends a begun capture
    G.capturing = false;
    if (eok && er == 0 && gr && ep == G.graph_epoch && a.cuGraphInstantiateWithFlags(&e.ex, gr, 0) == 0) { e.epoch = ep; G.n_graph_capture++; }
    else { e.ex = nullptr; e.failed = true; G.err.clear(); }       // this shape keeps direct launches
    if (gr) a.cuGraphDestroy(gr);
    return e.ex != nullptr;
}
// run `enq` through the graph of `key` (captured at its second sighting) or by direct launches; -> false on error
template <class F> static bool graph_or_direct(Model& md, State& S, uint64_t key, bool use_graph, F&& enq) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api; GState& g = *S.g;
    if (use_graph) {
        GEntry& e = g.graphs[key];
        if (e.seen >= 1) graph_capture(md, S, key, enq);
        e.seen++;
        if (e.ex) { G.n_graph_launch++; G.n_launch++; return G.check(a.cuGraphLaunch(e.ex, G.s_comp), "graph launch"); }
    }
    return enq();
}
static int forward_gpu_single(Model& md, State& S, const int32_t* tokens, int n, float* logits, int all_logits, bool spec, float* final_hidden) {
    const fm_config& c = md.cfg; GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api; GState& g = *S.g;
    const int H = c.hidden, words = SEL_HDR + 2 * SEL_CAP;
    SingleOut o{}; o.want_fh = final_hidden != nullptr; o.want_head = logits || md.sel_K > 0;
    o.t_from = all_logits ? 0 : n - 1; o.cnt = n - o.t_from;
    // host inputs -> pinned staging (the previous call ended with a synchronisation)
    { PScope ps(&md.prof.t[P_EMBED]); embed_rows(md, tokens, n, GG.ph.emb); }
    if (md.mm_embeds) for (int t = 0; t < n; t++) if (md.mm_mask[t]) memcpy(GG.ph.emb + (size_t)t * H, md.mm_embeds + (size_t)t * H, 4 * (size_t)H);
    md.cur_pos3 = md.mm_pos3;
    rope_tables(md, S, n, GG.ph.cs, GG.ph.sn);
    md.cur_pos3 = nullptr;
    GG.ph.pos[0] = S.pos; *GG.ph.tp = md.tree.on ? tree_dev(md) : TreePDev{}; GG.pos_base = S.pos;
    G.h2d_bytes += ((size_t)n * (H + 2 * c.rot_dim)) * 4 + 16 + sizeof(TreePDev);
    if (spec) S.spec_pos0 = S.pos;
    if (!g_attn_scratch(md, S)) { set_err(G.err); return -1; }
    if (md.tree.on && !GG.TS) { set_err("tree scratch not allocated"); return -1; }
    if (G.prune && o.want_head && md.sel_K > 0 && !prune_init(md)) { set_err(G.err); return -1; }
    o.prune = o.want_head && !md.lp.on && prune_usable(md, o.cnt);      // W2: a bias may raise a pruned token: exact head
    if (md.lp.on && o.want_head && !lp_upload(G, md.lp)) { set_err(G.err); return -1; }
    // CUDA graph eligibility: resident weights (mode gpu), no profiling syncs, no multimodal inputs, uniform GDN parity
    bool par_ok = true; for (int s = 1; s < md.n_gdn; s++) par_ok &= g.cur[s] == g.cur[0];
    const bool use_graph = G.graphs_on && G.mode == 1 && md.prof.level < 2 && !md.mm_embeds && !md.mm_pos3 && par_ok;
    const int bucket = G.fixed_grid ? 0 : std::min(S.max_ctx, ((S.pos + n + 511) / 512) * 512);
    GG.grid_npos = G.fixed_grid ? S.max_ctx : bucket;     // same grid in direct and graph passes of this key
    if (md.cancel.load()) { md.cancel.store(0); set_err("cancelled"); return -2; }
    const uint64_t key = single_key(md, S, n, spec, o, bucket);
    bool ok = graph_or_direct(md, S, key, use_graph, [&]() { return enqueue_single(md, S, n, spec, o); });
    GG.grid_npos = 0;
    if (!g_sync(md) || !ok) { set_err(G.err.empty() ? std::string("GPU graph failure") : G.err); return -1; }
    GG.fh_seq++;
    if (o.prune) {                                        // session 8: candidates overflowed / non-finite -> exact head (bit-identical)
        G.n_prune++;
        if (GG.ph.pflag[0] != 0) {
            G.n_prune_fallback++;
            DJ jh{ md.head, GG.FH + (size_t)o.t_from * H * 4, H, GG.LOG, c.vocab };
            int K = md.sel_K, cap = SEL_CAP, ld = c.vocab, nv = c.vocab;
            void* args[] = { &GG.LOG, &ld, &nv, &K, &cap, &GG.SEL };
            const bool fok = glin(md, &jh, 1, o.cnt) && g_launch(G, G.g_select, (unsigned)o.cnt, 1, 1, 1024, args)
                          && G.check(a.cuMemcpyDtoHAsync(GG.ph.sel, GG.SEL, (size_t)o.cnt * words * 4, G.s_comp), "selection download") && g_sync(md);
            if (!fok) { set_err(G.err); return -1; }
            GG.log_pruned = false;
        } else { GG.log_pruned = true; GG.prune_x0 = GG.FH + (size_t)o.t_from * H * 4; GG.prune_fh_seq = GG.fh_seq; }
    }
    // outputs from the pinned staging
    if (o.want_fh) { memcpy(final_hidden, GG.ph.fh, (size_t)n * H * 4); G.d2h_bytes += (uint64_t)n * H * 4; }
    if (o.want_head) {
        md.head_gen++; md.log_rows = o.cnt; md.log_n = c.vocab;
        if (o.prune) GG.prune_gen = md.head_gen;
        if (md.sel_K > 0) { memcpy(md.sel_out, GG.ph.sel, (size_t)o.cnt * words * 4); G.d2h_bytes += (uint64_t)o.cnt * words * 4; }
        else { memcpy(logits, GG.ph.log, (size_t)o.cnt * c.vocab * 4); G.d2h_bytes += (uint64_t)o.cnt * c.vocab * 4; }
    }
    S.pos += n;
    if (spec) S.spec_n = n;
    else for (int s = 0; s < md.n_gdn; s++) g.cur[s] ^= 1;
    md.n_forward++; md.n_tokens += n;
    return 0;
}
// ---- session 8 (option 1): capture every verification shape (n = 1..nmax tokens, linear and tree, both GDN buffer
// parities, selection K) before the generation, so that no verification pays a capture or a direct launch of ~850
// kernels. Captures only (nothing runs: the state is untouched). Buffers that a capture cannot grow are sized first.
static bool presize_partials(Model& md) {
    GpuBackend& G = *md.gpu; const int Tb = std::max(16, G.use_fxp ? 64 : 8);
    auto ns = [&](const FE8* M) -> size_t {
        if (!M || !M->fvg) return 0;
        const FVGpu& D = *M->fvg;
        const size_t nseg = D.fx ? (size_t)D.fx_nseg : ((M->fv && M->fv->nseg > 1 && D.res) ? (size_t)M->fv->nseg : 1);
        return nseg > 1 ? nseg * M->m : 0;
    };
    size_t best = ns(md.head);
    auto layer = [&](const Layer& L) {
        size_t s = 0; for (const FE8* M : { L.qkv, L.z, L.a, L.b, L.out, L.q, L.k, L.v, L.o, L.gate, L.up, L.down }) s += ns(M);
        best = std::max(best, s);
    };
    for (auto& L : md.layers) layer(L);
    if (md.has_mtp) { layer(md.mtp_layer); best = std::max(best, ns(md.mtp_fc)); }
    return best == 0 || gpu_ensure(G, G.dP, G.capP, best * (size_t)Tb * 4);
}
static int gpu_precapture(Model& md, State& S, int K, int nmax, bool tree) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; GState* gp = nullptr;
    if (!graph_ready(md) || !G.graphs_on || G.mode != 1) { set_err("pre-capture needs CUDA graphs in mode gpu"); return -1; }
    if (K < 1 || K > SEL_CAP / 2) { set_err("bad selection K"); return -1; }
    if (S.spec_n) { set_err("a speculative verification is pending"); return -1; }
    if (!S.dev && !gstate_upload(md, S)) return -1;
    side_join_sync(G);
    gp = S.g; GState& g = *gp;
    if (!g_pages_ensure(md, S, S.pos + std::max(1, std::min(nmax, SPEC_MAX)))) return -1;   // R1 (paged state only)
    G.fixed_grid = true;
    if (!presize_partials(md) || !g_attn_scratch(md, S)) { set_err(G.err); return -1; }
    if (tree && !GG.TS) {
        if (!g_alloc(G, GG.TS, (size_t)SPEC_MAX * g_ssm_elems(md) * 4, nullptr, nullptr)) { set_err(G.err); return -1; }
        G.graph_epoch++;
    }
    if (G.prune && !prune_init(md)) { set_err(G.err); return -1; }
    nmax = std::max(1, std::min(nmax, SPEC_MAX));
    const std::vector<uint8_t> cur0 = g.cur; const Model::TreePHost tree0 = md.tree; const int k0 = md.sel_K; int32_t* so0 = md.sel_out;
    const int pos_base0 = GG.pos_base;
    int captured = 0; bool fail = false;
    md.sel_K = K;
    for (int par = 0; par < (md.n_gdn ? 2 : 1) && !fail; par++) {
        std::fill(g.cur.begin(), g.cur.end(), (uint8_t)par);
        for (int tr = 0; tr < (tree ? 2 : 1) && !fail; tr++)
            for (int n = tr ? 2 : 1; n <= nmax && !fail; n++) {
                Model::TreePHost t{};
                if (tr) { t.on = 1; for (int i = 0; i < n; i++) { t.parent[i] = i - 1; t.depth[i] = i; t.mask[i] = (2u << i) - 1u; } }
                md.tree = t;
                SingleOut o{}; o.want_fh = true; o.want_head = true; o.t_from = 0; o.cnt = n; o.prune = prune_usable(md, n);
                GG.pos_base = S.pos; GG.grid_npos = S.max_ctx;
                const uint64_t key = single_key(md, S, n, true, o, 0);
                GEntry& e = g.graphs[key];
                const bool had = e.ex && e.epoch == G.graph_epoch;
                if (graph_capture(md, S, key, [&]() { return enqueue_single(md, S, n, true, o); })) { if (!had) captured++; e.seen = std::max(e.seen, 1); }
                else if (!e.failed) fail = true;
            }
    }
    g.cur = cur0; md.tree = tree0; md.sel_K = k0; md.sel_out = so0; GG.pos_base = pos_base0; GG.grid_npos = 0;
    if (fail) { set_err(G.err.empty() ? std::string("pre-capture failed") : G.err); return -1; }
    return captured;
}
// FORMIC_SINGLE=0: every pass through forward_gpu_multi (previous path, for A/B measurements)
static bool getenv_single_ok() { static const bool v = [] { const char* e = getenv("FORMIC_SINGLE"); return !(e && std::string(e) == "0"); }(); return v; }
// forward of n tokens on the GPU graph (same interface / semantics as forward_impl)
static int forward_gpu(Model& md, State& S, const int32_t* tokens, int n, float* logits, int all_logits, float* hidden_dump, int chunk, bool spec, float* final_hidden) {
    GGraph& GG = *md.graph;
    PScope ps_fwd(&md.prof.t[P_FWD]);
    side_join(*md.gpu);                                   // session 8: after an asynchronous commit (stream order, no host wait)
    if (!S.dev && !gstate_upload(md, S)) return -1;
    if (spec && n > SPEC_MAX) { set_err("speculative verification supports 1..16 tokens"); return -1; }
    if (!g_pages_ensure(md, S, S.pos + n)) return -1;    // R1 (paged state only)
    md.fh_chain = false;                                  // FH is rewritten by this pass
    GG.fh_seq++;
    if (chunk <= 0 || chunk > GG.Tmax) chunk = GG.Tmax;
    const int cnt = all_logits ? n : 1;
    const bool single = n <= chunk && !hidden_dump && (!(logits || md.sel_K > 0) || cnt <= GG.Tlog)
                        && (md.single_mode >= 0 ? md.single_mode != 0 : getenv_single_ok());
    if (single) return forward_gpu_single(md, S, tokens, n, logits, all_logits, spec, final_hidden);
    return forward_gpu_multi(md, S, tokens, n, logits, all_logits, hidden_dump, chunk, spec, final_hidden);
}

// commit of a pending GPU speculative verification: keep the first r tokens. Tree: path[0..r) = accepted nodes from the
// root (path[0] = 0, ascending); their KV rows and GDN trace rows are first moved to rows 0..r-1, then the recurrence is
// always replayed (the tree pass never leaves a usable recurrent state).
static int spec_commit_gpu(Model& md, State& S, int r, const int* path = nullptr) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; GState& g = *S.g; const fm_config& c = md.cfg;
    PScope ps(&md.prof.t[P_COMMIT]);
    const int C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, nv = c.lin_nv, K = c.conv_k;
    const bool tree = S.spec_tree;
    side_join(G);                                         // an earlier asynchronous commit (normally none is pending here)
    // session 8 (option 4, FORMIC_COMMIT_ASYNC=1): the same commit work (row moves, GDN replay: same kernels, same inputs)
    // goes to the side stream after the work already queued, and the host does not wait. The next MTP drafts (own KV
    // slot, buffers H / Xn / O / ..., never ACT / Z / the GDN states / the text KV) overlap with it; side_join() orders it
    // before any later work on the target's state (verification, prefill, state copy / reset / download).
    const bool async = G.commit_async;
    struct StreamSwap {
        GpuBackend& G; CUstream s0; bool on;
        StreamSwap(GpuBackend& g, bool o) : G(g), s0(g.s_comp), on(o) {
            if (on) { G.api.cuEventRecord(G.ev_main, G.s_comp); G.api.cuStreamWaitEvent(G.s_side, G.ev_main, 0); G.s_comp = G.s_side; }
        }
        ~StreamSwap() { if (on) { G.api.cuEventRecord(G.ev_side, G.s_side); G.side_pending = true; G.s_comp = s0; } }
    } sw(G, async);
    if (tree && r > 0) {
        TreePDev pp{}; bool moved = false;
        for (int k = 0; k < r; k++) { pp.parent[k] = path[k]; moved |= path[k] != k; }
        if (moved) {
            int pos0 = S.spec_pos0, nslots = md.n_attn, rb = c.n_kv * c.head_dim * 2, rs = rb;
            unsigned long long sstr = (unsigned long long)g_kv_slot_elems(md, S) * 2;
            // KV of the text attention slots (the MTP slot, last, is not touched by the target pass)
            for (CUdeviceptr base : { g.kc, g.vc }) {
                CUdeviceptr b = base, PT = g.pt; int psh = g.pool ? g.pool->psh : 0;
                void* args[] = { &b, &sstr, &rs, &rb, &nslots, &pos0, &pp, &r, &PT, &psh };
                if (!g_launch(G, g.pool ? G.g_rows_gather_pg : G.g_rows_gather, (unsigned)((rb + 255) / 256), (unsigned)nslots, 1, 256, args)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; }
            }
            // GDN traces: [n_gdn][SPEC_MAX][row], rows contiguous (pos0 = 0)
            int z = 0, ng = md.n_gdn;
            struct { CUdeviceptr p; int rowb; } tr[3] = { { g.trx, C * 4 }, { g.tra, nv * 4 }, { g.trb, nv * 4 } };
            for (auto& e : tr) {
                CUdeviceptr b = e.p; int rowb = e.rowb, rsb = e.rowb; unsigned long long st = (unsigned long long)SPEC_MAX * e.rowb;
                void* args[] = { &b, &st, &rsb, &rowb, &ng, &z, &pp, &r };
                if (!g_launch(G, G.g_rows_gather, (unsigned)((rowb + 255) / 256), (unsigned)ng, 1, 256, args)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; }
            }
        }
    }
    if (r == S.spec_n && !tree) { for (int s = 0; s < md.n_gdn; s++) g.cur[s] ^= 1; }
    else if (r > 0 && G.commit_batch && md.n_gdn > 0 && GG.ACTB && GG.GBT) {
        // session 7 (task 4): the same replay for every GDN layer in two launches (table of per-layer buffers, allocated at
        // graph_init; without them -- no VRAM left -- the per-layer replay below is used: same results)
        constexpr int NP = 11;                           // pointers per entry, struct GdnB of the kernel source
        GG.gbt.assign((size_t)md.n_gdn * NP, 0ull);
        int e = 0;
        for (auto& L : md.layers) {
            if (L.attn) continue;
            const int slot = L.gdn_slot, cur = g.cur[slot], alt = cur ^ 1; const GLayerW& W = GG.L[&L - &md.layers[0]];
            unsigned long long* t = GG.gbt.data() + (size_t)e * NP;
            t[0] = g.trx + (size_t)slot * SPEC_MAX * C * 4; t[1] = g.tra + (size_t)slot * SPEC_MAX * nv * 4; t[2] = g.trb + (size_t)slot * SPEC_MAX * nv * 4;
            t[3] = g.conv[cur] + (size_t)slot * g_conv_elems(md) * 4; t[4] = g.conv[alt] + (size_t)slot * g_conv_elems(md) * 4; t[5] = W.conv_w;
            t[6] = g.ssm[cur] + (size_t)slot * g_ssm_elems(md) * 4; t[7] = g.ssm[alt] + (size_t)slot * g_ssm_elems(md) * 4;
            t[8] = W.A_log; t[9] = W.dt_bias; t[10] = W.gnorm_w;
            g.cur[slot] = (uint8_t)alt; e++;
        }
        if (!G.check(G.api.cuMemcpyHtoDAsync(GG.GBT, GG.gbt.data(), (size_t)e * NP * 8, G.s_comp), "upload")) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; }
        G.h2d_bytes += (uint64_t)e * NP * 8;
        CUdeviceptr tab = GG.GBT, actb = GG.ACTB; unsigned long long ast = (unsigned long long)SPEC_MAX * C;
        int Cv = C, Kv = K, T = r, act_ld = C, ab_ld = nv, nk = c.lin_nk, nvv = nv, kd = c.lin_dk, vd = c.lin_dv; float eps = c.eps;
        { void* args[] = { &tab, &actb, &ast, &Cv, &Kv, &T, &GG.DTP0 };
          if (!g_launch(G, G.g_gdn_conv_b, (unsigned)((C + 127) / 128), (unsigned)e, 1, 128, args)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; } }
        { void* args[] = { &tab, &actb, &ast, &act_ld, &ab_ld, &T, &nk, &nvv, &kd, &vd, &eps, &GG.DTP0 };
          if (!g_launch(G, G.g_gdn_rec_b, (unsigned)nv, (unsigned)e, 1, (unsigned)vd, args)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; } }
        if (!async && !g_sync(md)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; }
    }
    else if (r > 0) {
        for (auto& L : md.layers) {
            if (L.attn) continue;
            const int slot = L.gdn_slot, cur = g.cur[slot], alt = cur ^ 1; const GLayerW& W = GG.L[&L - &md.layers[0]];
            CUdeviceptr X = g.trx + (size_t)slot * SPEC_MAX * C * 4, A = g.tra + (size_t)slot * SPEC_MAX * nv * 4, B = g.trb + (size_t)slot * SPEC_MAX * nv * 4;
            CUdeviceptr hin = g.conv[cur] + (size_t)slot * g_conv_elems(md) * 4, hout = g.conv[alt] + (size_t)slot * g_conv_elems(md) * 4;
            int T = r;
            { void* args[] = { &X, &hin, &hout, (void*)&W.conv_w, &GG.ACT, (void*)&C, (void*)&K, &T, &GG.DTP0 };      // no tree
              if (!g_launch(G, G.g_gdn_conv, (unsigned)((C + 127) / 128), 1, 1, 128, args)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; } }
            CUdeviceptr Sin = g.ssm[cur] + (size_t)slot * g_ssm_elems(md) * 4, Sout = g.ssm[alt] + (size_t)slot * g_ssm_elems(md) * 4, nul = 0;
            int act_ld = C, ab_ld = nv, nk = c.lin_nk, kd = c.lin_dk, vd = c.lin_dv; float eps = c.eps;
            void* args[] = { &Sin, &Sout, &GG.ACT, &act_ld, &A, &B, &ab_ld, &GG.Z, (void*)&W.A_log, (void*)&W.dt_bias, (void*)&W.gnorm_w, &nul, &T, &nk, (void*)&nv, &kd, &vd, &eps, &GG.DTP0, &nul };
            if (!g_launch(G, G.g_gdn_rec, nv, 1, 1, vd, args)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; }
            g.cur[slot] = (uint8_t)alt;
        }
        if (!async && !g_sync(md)) { set_err(G.err.empty() ? std::string("commit: GPU operation failed") : ("commit: " + G.err)); return -1; }
    }
    S.pos = S.spec_pos0 + r; S.spec_n = 0; S.spec_tree = false;
    return 0;
}

// draft tree verification (GPU graph): n <= SPEC_MAX nodes, parent[0] = -1, parent[i] in [0, i). Logits and final hidden states
// of every node; the pass stays pending until spec_commit_path. Node i is bit-identical to the last token of a linear
// verification of its root path (tools/test_tree.py).
static int forward_tree_gpu(Model& md, State& S, const int32_t* tokens, const int32_t* parent, int n, float* logits, float* final_hidden) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const fm_config& c = md.cfg;
    if (n < 1 || n > SPEC_MAX) { set_err("a draft tree has 1..16 nodes"); return -1; }
    if (parent[0] != -1) { set_err("tree node 0 must be the root (parent -1)"); return -1; }
    if (S.g && !g_pages_ensure(md, S, S.pos + n)) return -1;          // R1 (paged state only)
    Model::TreePHost t{}; t.on = 1;
    for (int i = 0; i < n; i++) {
        t.parent[i] = parent[i];
        if (i > 0 && (parent[i] < 0 || parent[i] >= i)) { set_err("tree parents must satisfy 0 <= parent[i] < i"); return -1; }
        t.depth[i] = i ? t.depth[parent[i]] + 1 : 0;
        t.mask[i] = (1u << i) | (i ? t.mask[parent[i]] : 0u);
        if (i > 0 && parent[i] != i - 1) t.save |= 1 << parent[i];
    }
    if (S.pos + n > S.max_ctx) { set_err("context full"); return -1; }
    if (!GG.TS) {
        if (!g_alloc(G, GG.TS, (size_t)SPEC_MAX * g_ssm_elems(md) * 4, nullptr, nullptr)) { set_err(G.err); return -1; }
        G.graph_epoch++;
    }
    md.tree = t;
    const int rc = forward_gpu(md, S, tokens, n, logits, 1, nullptr, n, true, final_hidden);
    md.tree = Model::TreePHost{};
    if (rc == 0) S.spec_tree = true;
    (void)c;
    return rc;
}

// ---- R0 v3 draft lm_head (MTP DRAFTS ONLY). Rows of the canonical lm_head (decoded from the verified FV2 view), stored
// as int4 codes with one bf16 scale per group of 64 columns. It only proposes draft tokens: the target always verifies
// with the exact FV2 lm_head, so greedy output is unchanged and sampling stays exact (the draft distribution is
// whatever these logits give). rows = full vocabulary (ids == null) or a subset (row r <-> token ids[r]).
struct DraftHead { CUdeviceptr q = 0, sc = 0; int rows = 0, group = 64; std::vector<int32_t> ids; uint64_t bytes = 0; bool identity = true; };
static void draft_head_free(Model& md) {
    if (!md.dh) return;
    if (md.gpu) { if (md.dh->q) md.gpu->api.cuMemFree(md.dh->q); if (md.dh->sc) md.gpu->api.cuMemFree(md.dh->sc); }
    delete md.dh; md.dh = nullptr;
}
// quantise one canonical row (H floats) -> H/2 bytes of codes + H/G bf16 scales
static void dh_quant_row(const float* w, int H, int G, uint8_t* q, uint16_t* sc) {
    for (int g0 = 0; g0 < H; g0 += G) {
        float amax = 0.f; for (int k = 0; k < G; k++) amax = std::max(amax, std::fabs(w[g0 + k]));
        const float s = bf16r(amax / 7.0f);
        uint32_t sb; memcpy(&sb, &s, 4); sc[g0 / G] = (uint16_t)(sb >> 16);
        for (int k = 0; k < G; k += 2) {
            int a = s > 0.f ? (int)std::lround(w[g0 + k] / s) : 0, b = s > 0.f ? (int)std::lround(w[g0 + k + 1] / s) : 0;
            a = std::max(-7, std::min(7, a)); b = std::max(-7, std::min(7, b));
            q[(g0 + k) / 2] = (uint8_t)((a + 8) | ((b + 8) << 4));
        }
    }
}
static int64_t draft_head_build(Model& md, const int32_t* ids, int nids) {
    if (!md.gpu || !md.gpu->ready) { set_err("draft head: CUDA backend not initialised"); return -1; }
    const FE8& M = *md.head;
    if (!M.fv) { set_err("draft head: the lm_head has no verified FV2 view (run `formic prepare`)"); return -1; }
    draft_head_free(md);
    GpuBackend& G = *md.gpu; CudaApi& a = G.api; const FV& F = *M.fv;
    const int H = (int)M.n, GS = 64;
    if (H % GS || H % 8) { set_err("draft head: unsupported hidden size"); return -1; }
    auto dh = std::make_unique<DraftHead>(); dh->group = GS;
    dh->identity = !(ids && nids > 0); dh->rows = dh->identity ? (int)M.m : nids;
    if (!dh->identity) { dh->ids.assign(ids, ids + nids); for (int r : dh->ids) if (r < 0 || r >= (int)M.m) { set_err("draft head: token id out of range"); return -1; } }
    const size_t qrow = (size_t)H / 2, srow = (size_t)H / GS;
    if (!G.check(a.cuMemAlloc(&dh->q, (size_t)dh->rows * qrow), "draft head alloc (VRAM)") || !G.check(a.cuMemAlloc(&dh->sc, (size_t)dh->rows * srow * 2), "draft head alloc (VRAM)")) {
        md.dh = dh.release(); draft_head_free(md); set_err(G.err); return -1;
    }
    dh->bytes = (uint64_t)dh->rows * (qrow + srow * 2);
    // destination rows per FV2 group (8 rows): identity -> 8g + l; subset -> the positions r with ids[r] in the group
    std::vector<std::vector<std::pair<int, int>>> dest;                       // per needed group: (lane, dest row)
    std::vector<uint32_t> groups;
    if (dh->identity) { groups.resize(M.m / 8); for (uint32_t g = 0; g < M.m / 8; g++) groups[g] = g; }
    else {
        std::map<uint32_t, std::vector<std::pair<int, int>>> byg;
        for (int r = 0; r < nids; r++) byg[(uint32_t)ids[r] / 8].push_back({ ids[r] % 8, r });
        for (auto& kv : byg) { groups.push_back(kv.first); dest.push_back(kv.second); }
    }
    const size_t chunk = 2048;                                             // groups per upload chunk
    std::vector<uint8_t> qh; std::vector<uint16_t> sh; std::atomic<int> bad{ 0 };
    for (size_t c0 = 0; c0 < groups.size(); c0 += chunk) {
        const size_t c1 = std::min(groups.size(), c0 + chunk);
        // identity: chunk rows contiguous [8 * c0, 8 * c1); subset: chunk rows are scattered -> per-row uploads below
        const size_t nrow = dh->identity ? 8 * (c1 - c0) : 0;
        size_t nsub = 0; if (!dh->identity) for (size_t k = c0; k < c1; k++) nsub += dest[k].size();
        qh.assign((dh->identity ? nrow : nsub) * qrow, 0); sh.assign((dh->identity ? nrow : nsub) * srow, 0);
        std::vector<int> sub_row(dh->identity ? 0 : nsub); std::vector<size_t> sub_off(c1 - c0 + 1, 0);
        if (!dh->identity) { for (size_t k = c0; k < c1; k++) sub_off[k - c0 + 1] = sub_off[k - c0] + dest[k].size(); }
        md.pool->run((int)(c1 - c0), [&](int k, int) {
            const uint32_t g = groups[c0 + k];
            std::vector<float> buf((size_t)8 * H);
            FV8 L; fv8_init(L, F, M, 8 * g);
            auto sink = [&](uint32_t j, const __m256* w, const __m256i*) {
                alignas(32) float t[8];
                for (int i = 0; i < 8; i++) { _mm256_store_ps(t, w[i]); for (int l = 0; l < 8; l++) buf[(size_t)l * H + 8 * j + i] = t[l]; }
            };
            for (uint32_t j = 0; j < M.n / 8; j++) { fv8_prefetch(L); fv8_block(L, F, j, sink); }
            if (!fv8_end_ok(L)) { bad = 1; return; }
            if (dh->identity) {
                for (int l = 0; l < 8; l++) { const size_t r = (size_t)k * 8 + l; dh_quant_row(buf.data() + (size_t)l * H, H, GS, qh.data() + r * qrow, sh.data() + r * srow); }
            } else {
                size_t o = sub_off[k];
                for (auto& lr : dest[c0 + k]) { dh_quant_row(buf.data() + (size_t)lr.first * H, H, GS, qh.data() + o * qrow, sh.data() + o * srow); sub_row[o] = lr.second; o++; }
            }
        });
        if (bad) { md.dh = dh.release(); draft_head_free(md); set_err("draft head: FV2 integrity check failed while decoding the lm_head"); return -1; }
        if (dh->identity) {
            const size_t r0 = 8 * c0;
            if (!G.check(a.cuMemcpyHtoD(dh->q + r0 * qrow, qh.data(), nrow * qrow), "draft head upload") || !G.check(a.cuMemcpyHtoD(dh->sc + r0 * srow * 2, sh.data(), nrow * srow * 2), "draft head upload")) { md.dh = dh.release(); draft_head_free(md); set_err(G.err); return -1; }
        } else {
            for (size_t o = 0; o < nsub; o++) {
                const size_t r = (size_t)sub_row[o];
                if (!G.check(a.cuMemcpyHtoD(dh->q + r * qrow, qh.data() + o * qrow, qrow), "draft head upload") || !G.check(a.cuMemcpyHtoD(dh->sc + r * srow * 2, sh.data() + o * srow, srow * 2), "draft head upload")) { md.dh = dh.release(); draft_head_free(md); set_err(G.err); return -1; }
            }
        }
    }
    md.dh = dh.release();
    return (int64_t)md.dh->bytes;
}
// draft logits of the normalised hidden state at X (1 token) -> host dst [rows]
static bool g_draft_head(Model& md, CUdeviceptr X, float* dst) {
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; const DraftHead& D = *md.dh;
    PScope ps(&md.prof.t[P_HEAD]);
    int rows = D.rows, H = md.cfg.hidden, GS = D.group;
    CUdeviceptr q = D.q, sc = D.sc;
    void* args[] = { &q, &sc, &X, &GG.LOG, &rows, &H, &GS };
    if (!g_launch(G, G.g_dh_gemv, (unsigned)(((size_t)rows * 32 + 255) / 256), 1, 1, 256, args)) return false;
    md.head_gen++; md.log_rows = 1; md.log_n = rows;
    if (md.sel_K > 0) return g_select_rows(md, GG.LOG, rows, 1, rows, md.sel_out);
    if (!G.check(G.api.cuMemcpyDtoHAsync(dst, GG.LOG, (size_t)rows * 4, G.s_comp), "draft logits download")) return false;
    G.d2h_bytes += (uint64_t)rows * 4;
    return true;
}

// ---- session 8 (option 5, FORMIC_MTP_GRAPH=1): one MTP draft step (n <= Tlog positions, device selection) as ONE CUDA
// graph. The kernels are those of the chunk loop of mtp_forward_gpu below, in the same order, for one chunk of n positions
// (inputs through pinned staging, attention grid sized for the context: extra blocks exit). Key: bit 47 + n, host hidden
// or chained, draft head, K, hidden output, kernel families. Bit-identical to the direct path (tools/test_s8.py).
static bool enqueue_mtp(Model& md, State& S, int n, bool has_hidden, bool draft, bool want_hidden) {
    const fm_config& c = md.cfg; GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api;
    const int H = c.hidden, rd = c.rot_dim, T = n, words = SEL_HDR + 2 * SEL_CAP;
    const Layer& L = md.mtp_layer; const GLayerW& W = GG.mtp;
    bool ok = G.check(a.cuMemcpyHtoDAsync(GG.O, GG.ph.memb, (size_t)T * H * 4, G.s_comp), "upload")
           && (!has_hidden || G.check(a.cuMemcpyHtoDAsync(GG.FH, GG.ph.mhid, (size_t)T * H * 4, G.s_comp), "upload"))
           && G.check(a.cuMemcpyHtoDAsync(GG.CS, GG.ph.mcs, (size_t)T * rd * 4, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.SN, GG.ph.msn, (size_t)T * rd * 4, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.DPOS, GG.ph.mpos, 16, G.s_comp), "upload")
           && G.check(a.cuMemcpyHtoDAsync(GG.DTP, GG.ph.mtp0, sizeof(TreePDev), G.s_comp), "upload");
    ok = ok && g_add_norm(md, GG.O, 0, GG.mtp_pre_emb, GG.CAT, T, 2 * H) && g_add_norm(md, GG.FH, 0, GG.mtp_pre_hid, GG.CAT + (size_t)H * 4, T, 2 * H);
    DJ jf{ md.mtp_fc, GG.CAT, 2 * H, GG.H, H };
    ok = ok && glin(md, &jf, 1, T);
    ok = ok && g_add_norm(md, GG.H, 0, W.in_ln, GG.Xn, T) && g_attn(md, L, W, S, T, L.attn_slot)
            && g_add_norm(md, GG.H, GG.O, W.post_ln, GG.Xn, T) && g_mlp(md, L, T) && g_add(md, GG.H, GG.O, T * H);
    ok = ok && g_add_norm(md, GG.H + (size_t)(T - 1) * H * 4, 0, GG.mtp_norm, GG.FH, 1);
    if (ok && want_hidden) ok = G.check(a.cuMemcpyDtoHAsync(GG.ph.mfh, GG.FH, (size_t)H * 4, G.s_comp), "download");
    if (!ok) return false;
    int K = md.sel_K, cap = SEL_CAP, ld, nv;
    if (draft) {                                          // g_draft_head + g_select_rows
        const DraftHead& D = *md.dh; int rows = D.rows, Hh = H, GS = D.group; CUdeviceptr q = D.q, sc = D.sc, X = GG.FH;
        void* args[] = { &q, &sc, &X, &GG.LOG, &rows, &Hh, &GS };
        if (!g_launch(G, G.g_dh_gemv, (unsigned)(((size_t)rows * 32 + 255) / 256), 1, 1, 256, args)) return false;
        ld = rows; nv = rows;
    } else {                                              // g_head(1 row) + g_select_rows
        DJ jh{ md.head, GG.FH, H, GG.LOG, c.vocab };
        if (!glin(md, &jh, 1, 1)) return false;
        ld = c.vocab; nv = c.vocab;
    }
    void* sa[] = { &GG.LOG, &ld, &nv, &K, &cap, &GG.SEL };
    return g_launch(G, G.g_select, 1, 1, 1, 1024, sa) && G.check(a.cuMemcpyDtoHAsync(GG.ph.sel, GG.SEL, (size_t)words * 4, G.s_comp), "selection download");
}
static int mtp_forward_graph(Model& md, State& S, const int32_t* next_tokens, const float* hidden, int n, float* hidden_last, bool draft) {
    const fm_config& c = md.cfg; GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    const int H = c.hidden, words = SEL_HDR + 2 * SEL_CAP;
    { PScope ps(&md.prof.t[P_EMBED]); embed_rows(md, next_tokens, n, GG.ph.memb); }
    if (hidden) memcpy(GG.ph.mhid, hidden, (size_t)n * H * 4);
    const int save = S.pos; S.pos = S.mtp_pos;
    rope_tables(md, S, n, GG.ph.mcs, GG.ph.msn);
    GG.ph.mpos[0] = S.mtp_pos; GG.pos_base = S.mtp_pos;
    G.h2d_bytes += ((size_t)n * (H + 2 * c.rot_dim) + (hidden ? (size_t)n * H : 0)) * 4 + 16 + sizeof(TreePDev);
    md.fh_chain = false; GG.fh_seq++;
    bool ok = g_attn_scratch(md, S);
    if (ok) {
        GG.grid_npos = S.max_ctx;
        const uint64_t key = (1ull << 47) | (uint64_t)n | ((uint64_t)(hidden != nullptr) << 5) | ((uint64_t)draft << 6) | ((uint64_t)(md.sel_K & 63) << 8)
                           | ((uint64_t)(hidden_last != nullptr) << 14) | ((uint64_t)G.use_fy << 44) | ((uint64_t)G.use_fw << 46);
        ok = graph_or_direct(md, S, key, true, [&]() { return enqueue_mtp(md, S, n, hidden != nullptr, draft, hidden_last != nullptr); });
        GG.grid_npos = 0;
    }
    S.pos = save;
    if (!g_sync(md) || !ok) { set_err(G.err.empty() ? std::string("MTP graph failure") : G.err); return -1; }
    S.mtp_pos += n;
    md.fh_state = &S; md.fh_mtp_pos = S.mtp_pos; md.fh_epoch = S.epoch; md.fh_chain = true;
    if (hidden_last) { memcpy(hidden_last, GG.ph.mfh, (size_t)H * 4); G.d2h_bytes += (uint64_t)H * 4; }
    md.head_gen++; md.log_rows = 1; md.log_n = draft ? md.dh->rows : c.vocab;
    memcpy(md.sel_out, GG.ph.sel, (size_t)words * 4); G.d2h_bytes += (uint64_t)words * 4;
    return 0;
}

// MTP block on the GPU graph (same semantics as the CPU fm_mtp_forward); draft = use the draft lm_head for the logits.
// hidden == null (A1, chained drafts): n = 1 and the hidden input is GG.FH row 0, the post-norm output of the previous MTP
// step (md.fh_chain), never downloaded nor uploaded. With md.sel_K > 0 the logits of the last position are selected on the
// device (md.sel_out row 0) instead of being downloaded.
static int mtp_forward_gpu(Model& md, State& S, const int32_t* next_tokens, const float* hidden, int n, float* logits_last, float* hidden_last, bool draft = false) {
    const fm_config& c = md.cfg; GpuBackend& G = *md.gpu; GGraph& GG = *md.graph; CudaApi& a = G.api;
    if (!md.mtp_fc->fvg) { set_err("the MTP block is not placed on the GPU (load the engine with --speculate mtp)"); return -1; }
    if (!hidden && (n != 1 || !md.fh_chain || md.fh_state != (const void*)&S || md.fh_mtp_pos != S.mtp_pos || md.fh_epoch != S.epoch)) {
        set_err("chained MTP step: the device hidden state is not the output of the previous MTP step of this state"); return -1;
    }
    if (!S.dev && !gstate_upload(md, S)) return -1;
    if (!g_pages_ensure(md, S, S.mtp_pos + n)) return -1;     // R1 (paged state only): rows of the MTP slot
    if (G.mtp_graph && G.graphs_on && G.mode == 1 && md.prof.level < 2 && md.sel_K > 0 && !logits_last && n <= GG.Tlog && !md.mm_pos3)
        return mtp_forward_graph(md, S, next_tokens, hidden, n, hidden_last, draft);
    GG.fh_seq++;
    const int H = c.hidden;
    const bool want_last = logits_last || hidden_last || md.sel_K > 0;
    GG.grid_npos = 0;
    if (!g_set_base(md, S.mtp_pos, false)) { set_err(G.err); return -1; }      // MTP slot positions, never a tree
    const Layer& L = md.mtp_layer; const GLayerW& W = GG.mtp;
    std::vector<float> E;
    for (int c0 = 0; c0 < n; c0 += GG.Tmax) {
        const int T = std::min(GG.Tmax, n - c0);
        E.assign((size_t)T * H, 0.f); embed_rows(md, next_tokens + c0, T, E.data());
        std::vector<float> cs((size_t)T * c.rot_dim), sn((size_t)T * c.rot_dim);
        const int save = S.pos; S.pos = S.mtp_pos;
        rope_tables(md, S, T, cs.data(), sn.data());
        bool ok = G.check(a.cuMemcpyHtoDAsync(GG.O, E.data(), E.size() * 4, G.s_comp), "upload")
               && (!hidden || G.check(a.cuMemcpyHtoDAsync(GG.FH, hidden + (size_t)c0 * H, (size_t)T * H * 4, G.s_comp), "upload"))
               && G.check(a.cuMemcpyHtoDAsync(GG.CS, cs.data(), cs.size() * 4, G.s_comp), "upload") && G.check(a.cuMemcpyHtoDAsync(GG.SN, sn.data(), sn.size() * 4, G.s_comp), "upload");
        G.h2d_bytes += (E.size() + (hidden ? (size_t)T * H : 0) + cs.size() + sn.size()) * 4;
        md.fh_chain = false;
        // cat = [norm_e(E) | norm_h(h)] (row stride 2H)
        ok = ok && g_add_norm(md, GG.O, 0, GG.mtp_pre_emb, GG.CAT, T, 2 * H) && g_add_norm(md, GG.FH, 0, GG.mtp_pre_hid, GG.CAT + (size_t)H * 4, T, 2 * H);
        DJ jf{ md.mtp_fc, GG.CAT, 2 * H, GG.H, H };
        ok = ok && glin(md, &jf, 1, T);
        ok = ok && g_add_norm(md, GG.H, 0, W.in_ln, GG.Xn, T) && g_attn(md, L, W, S, T, L.attn_slot)
                && g_add_norm(md, GG.H, GG.O, W.post_ln, GG.Xn, T) && g_mlp(md, L, T) && g_add(md, GG.H, GG.O, T * H);
        S.pos = save;
        if (!ok) { set_err(G.err); return -1; }
        S.mtp_pos += T;
        md.fh_state = &S; md.fh_mtp_pos = S.mtp_pos; md.fh_epoch = S.epoch;
        if (want_last && c0 + T >= n) {
            if (!g_add_norm(md, GG.H + (size_t)(T - 1) * H * 4, 0, GG.mtp_norm, GG.FH, 1)) { set_err(G.err); return -1; }
            md.fh_chain = true;
            if (hidden_last && !G.check(a.cuMemcpyDtoHAsync(hidden_last, GG.FH, (size_t)H * 4, G.s_comp), "download")) { set_err(G.err); return -1; }
            if ((logits_last || md.sel_K > 0) && !(draft ? g_draft_head(md, GG.FH, logits_last) : g_head(md, GG.FH, 1, logits_last))) { set_err(G.err); return -1; }
        }
    }
    if (!g_sync(md)) { set_err(G.err); return -1; }
    return 0;
}
