// ------------------------------------------------------------------------------------------------ W3: Inkling state operations
// Snapshot of a state (CPU graph or GPU graph) into a host blob, restore, fork (state -> state). What a state holds after a
// position p: per application, the KV ring (rows 0 .. min(cap, p) - 1: position q sits in row q % cap), the histories of the four
// convolutions (K-1 rows), and, with the DSpark drafter, its context K / V (positions 0 .. pushed - 1) and last feature. Copying
// those bytes and the position reproduces the state exactly: the logits after a restore are the logits of a full recompute
// (criterion ST1, tools/state_test.py). A pending verification pass is refused (commit it first).
// A light snapshot (a resume point) leaves out what only grows (global KV, context of the drafter): it takes the state it was made from
// back to its position, as long as those rows are still there (the state has not been reset nor taken back further).
struct InkSnap {
    int pos = 0, max_ctx = 0, ds_pushed = -1; bool kv16 = false, gpu = false, light = false;
    std::vector<std::vector<uint8_t>> b;
    size_t bytes() const { size_t n = 0; for (auto& v : b) n += v.size(); return n; }
};

static void ink_snap_put(InkSnap& Z, const void* p, size_t n) { Z.b.emplace_back((const uint8_t*)p, (const uint8_t*)p + n); }

// device buffers of a GPU state in a fixed order: (pointer, bytes to copy) ; KV rings: only the rows that hold positions
static std::vector<std::pair<CUdeviceptr, size_t>> ink_state_dev_bufs(InkModel& m, InkState& S, int pos, int ds_pushed, bool light = false) {
    std::vector<std::pair<CUdeviceptr, size_t>> v; InkGState& g = *S.g; const fm_ink_config& c = m.c; const int Km1 = std::max(1, c.conv_k - 1); int nf = 0;
    for (size_t a = 0; a < m.apps.size(); a++) {
        const InkLayer& Ly = m.L[m.apps[a].layer]; const size_t KD = (size_t)Ly.nkv * Ly.hd; const int cap = ink_cap(m, Ly, S.max_ctx);
        const size_t rows = (size_t)std::min(cap, pos), eb = g.kv16 ? 2 : 4;
        if (!Ly.sl && light) {}
        else if (g.kv8) {                                           // whole blocks of 32 rows, page by page
            if (Ly.sl || !g.flex) { v.push_back({ g.kc[a], k8_bytes((int)rows) }); v.push_back({ g.vc[a], k8_bytes((int)rows) }); }
            else { for (size_t r0 = 0; r0 < rows; r0 += K8_PR) for (int u = 0; u < 2; u++) v.push_back({ (CUdeviceptr)g.ftab_h[(size_t)(2 * nf + u) * g.npt + r0 / K8_PR], k8_bytes((int)std::min<size_t>(K8_PR, rows - r0)) }); nf++; }
        }
        else if (!Ly.sl) {                                          // R1: global KV in chunks of INK_PAGE rows (pages when paged)
            for (size_t r0 = 0; r0 < rows; r0 += INK_PAGE) {
                const size_t n = std::min((size_t)INK_PAGE, rows - r0);
                const size_t row = g.pool ? ((size_t)g.pages[r0 / INK_PAGE] << g.pool->psh) : r0;
                v.push_back({ g.kc[a] + (CUdeviceptr)(row * KD * eb), n * KD * eb }); v.push_back({ g.vc[a] + (CUdeviceptr)(row * KD * eb), n * KD * eb });
            }
        } else { v.push_back({ g.kc[a], rows * KD * eb }); v.push_back({ g.vc[a], rows * KD * eb }); }
        v.push_back({ g.kh[a], (size_t)Km1 * KD * 4 }); v.push_back({ g.vh[a], (size_t)Km1 * KD * 4 });
        v.push_back({ g.pah[a], (size_t)Km1 * c.hidden * 4 }); v.push_back({ g.pmh[a], (size_t)Km1 * c.hidden * 4 });
    }
    if (ds_pushed >= 0 && g.ds && m.ig && m.ig->ds) {
        const InkDS& D = *m.ig->ds; const size_t KD = (size_t)D.nkv * D.hd;
        if (!light) for (int l = 0; l < D.L; l++) { v.push_back({ g.ds->kc[l], (size_t)ds_pushed * KD * 2 }); v.push_back({ g.ds->vc[l], (size_t)ds_pushed * KD * 2 }); }
        v.push_back({ g.ds->f, (size_t)D.H * 4 });
    }
    return v;
}

static void* ink_snap_save(void* p, void* s, bool light) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s;
    if (S.g && S.g->pend) { set_err("snapshot: a verification pass is pending (commit it first)"); return nullptr; }
    auto* Z = new InkSnap(); Z->pos = S.pos; Z->max_ctx = S.max_ctx; Z->kv16 = S.kv16; Z->light = light;
    if (light && (!S.g || S.g_zero)) { set_err("resume point: GPU state in use expected"); delete Z; return nullptr; }
    if (S.g && !S.g_zero) {                                         // GPU state (authoritative)
        Z->gpu = true; GpuBackend& G = *m.gpu; CudaApi& a = G.api;
        Z->ds_pushed = (S.g->ds && m.ig && m.ig->ds && m.ig->ds->ready) ? S.g->ds->pushed : -1;
        if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); delete Z; return nullptr; }
        for (auto& e : ink_state_dev_bufs(m, S, S.pos, Z->ds_pushed, light)) {
            Z->b.emplace_back(e.second);
            if (e.second && !G.check(a.cuMemcpyDtoH(Z->b.back().data(), e.first, e.second), "snapshot download")) { set_err(G.err); delete Z; return nullptr; }
        }
        return Z;
    }
    if (S.g && S.g_zero) { Z->gpu = true; return Z; }              // GPU state never used: empty (position 0)
    ink_host_kv(m, S);
    for (size_t a = 0; a < S.cap.size(); a++) {                     // CPU state: the host vectors
        if (S.kv16) { ink_snap_put(*Z, S.kc16[a].data(), S.kc16[a].size() * 2); ink_snap_put(*Z, S.vc16[a].data(), S.vc16[a].size() * 2); }
        else { ink_snap_put(*Z, S.kc[a].data(), S.kc[a].size() * 4); ink_snap_put(*Z, S.vc[a].data(), S.vc[a].size() * 4); }
        ink_snap_put(*Z, S.kh[a].data(), S.kh[a].size() * 4); ink_snap_put(*Z, S.vh[a].data(), S.vh[a].size() * 4);
        ink_snap_put(*Z, S.pah[a].data(), S.pah[a].size() * 4); ink_snap_put(*Z, S.pmh[a].data(), S.pmh[a].size() * 4);
    }
    return Z;
}

FM_API void* fm_ink_snap_save(void* p, void* s) { return ink_snap_save(p, s, false); }
FM_API void* fm_ink_mark_save(void* p, void* s) { return ink_snap_save(p, s, true); }

FM_API int fm_ink_snap_restore(void* p, void* s, void* z) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s; const InkSnap& Z = *(const InkSnap*)z;
    if (Z.max_ctx != S.max_ctx || Z.kv16 != S.kv16) { set_err("restore: snapshot of a state with another size / KV format"); return -1; }
    if (S.g && S.g->pend) { set_err("restore: a verification pass is pending"); return -1; }
    if (Z.gpu != (m.use_gpu != 0)) { set_err("restore: snapshot and state are not on the same graph (CPU / GPU)"); return -1; }
    if (Z.light && (!S.g || S.g_zero || S.pos < Z.pos)) { set_err("resume point: the state no longer holds these rows"); return -1; }
    if (Z.gpu) {
        if (!Z.light) {
        if (!S.g && !ink_gstate_alloc(m, S)) return -1;
        if (!ink_gstate_zero(m, S)) return -1;                      // histories; KV rows beyond the position are never read
        }
        S.g_zero = false;
        if (Z.ds_pushed >= 0) {
            if (!m.ig || !m.ig->ds || !m.ig->ds->ready || !ink_ds_state(m, S)) { set_err("restore: the snapshot holds a DSpark context but the drafter is not set up"); return -1; }
        } else if (S.g->ds) S.g->ds->pushed = 0;
        GpuBackend& G = *m.gpu; CudaApi& a = G.api;
        if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
        if (Z.b.empty() && Z.pos == 0) { S.pos = 0; ink_pages_trim(S, 0); if (S.g->ds) S.g->ds->pushed = 0; return 0; }
        ink_pages_trim(S, Z.pos); if (!ink_pages_ensure(m, S, Z.pos)) return -1;     // R1 (paged state only)
        const auto bufs = ink_state_dev_bufs(m, S, Z.pos, Z.ds_pushed, Z.light);
        if (bufs.size() != Z.b.size()) { set_err("restore: snapshot layout differs"); return -1; }
        for (size_t i = 0; i < bufs.size(); i++) {
            if (bufs[i].second != Z.b[i].size()) { set_err("restore: snapshot buffer size differs"); return -1; }
            if (bufs[i].second && !G.check(a.cuMemcpyHtoD(bufs[i].first, Z.b[i].data(), bufs[i].second), "snapshot upload")) { set_err(G.err); return -1; }
        }
        if (Z.ds_pushed >= 0) S.g->ds->pushed = Z.ds_pushed;
        S.pos = Z.pos;
        return 0;
    }
    ink_host_kv(m, S); size_t k = 0;
    auto take = [&](void* dst, size_t n) -> bool {
        if (k >= Z.b.size() || Z.b[k].size() != n) return false;
        memcpy(dst, Z.b[k].data(), n); k++; return true;
    };
    for (size_t a = 0; a < S.cap.size(); a++) {
        bool ok = S.kv16 ? (take(S.kc16[a].data(), S.kc16[a].size() * 2) && take(S.vc16[a].data(), S.vc16[a].size() * 2))
                         : (take(S.kc[a].data(), S.kc[a].size() * 4) && take(S.vc[a].data(), S.vc[a].size() * 4));
        ok = ok && take(S.kh[a].data(), S.kh[a].size() * 4) && take(S.vh[a].data(), S.vh[a].size() * 4)
                && take(S.pah[a].data(), S.pah[a].size() * 4) && take(S.pmh[a].data(), S.pmh[a].size() * 4);
        if (!ok) { set_err("restore: snapshot layout differs"); return -1; }
    }
    S.pos = Z.pos;
    return 0;
}
FM_API double fm_ink_snap_bytes(void* z) { return (double)((InkSnap*)z)->bytes(); }
FM_API int fm_ink_snap_pos(void* z) { return ((InkSnap*)z)->pos; }
FM_API void fm_ink_snap_free(void* z) { delete (InkSnap*)z; }

// fork: dst becomes an exact copy of src (same model, same max_ctx). GPU states: device-to-device copies.
FM_API int fm_ink_state_fork(void* p, void* dst, void* src) {
    InkModel& m = INK(p); InkState& D = *(InkState*)dst; InkState& S = *(InkState*)src;
    if (D.max_ctx != S.max_ctx || D.kv16 != S.kv16) { set_err("fork: states of different size / KV format"); return -1; }
    if (S.g && S.g->pend) { set_err("fork: the source has a pending verification pass"); return -1; }
    if (!S.g || S.g_zero) {
        if (S.g || D.g) { if (D.g) { D.pos = 0; D.g_zero = true; ink_pages_trim(D, 0); if (D.g->ds) D.g->ds->pushed = 0; } return 0; }
        return fm_ink_state_copy(dst, src);
    }
    if (!D.g && !ink_gstate_alloc(m, D)) return -1;
    if (D.g->pend) { set_err("fork: the destination has a pending verification pass"); return -1; }
    const int dsp = (S.g->ds && m.ig && m.ig->ds && m.ig->ds->ready) ? S.g->ds->pushed : -1;
    if (dsp >= 0 && !ink_ds_state(m, D)) return -1;
    GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    ink_pages_trim(D, S.pos); if (!ink_pages_ensure(m, D, S.pos)) return -1;             // R1 (paged destination only)
    const auto sb = ink_state_dev_bufs(m, S, S.pos, dsp), db = ink_state_dev_bufs(m, D, S.pos, dsp);
    if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
    for (size_t i = 0; i < sb.size(); i++)
        if (sb[i].second && !G.check(a.cuMemcpyDtoD(db[i].first, sb[i].first, sb[i].second), "fork copy")) { set_err(G.err); return -1; }
    if (dsp >= 0) D.g->ds->pushed = dsp; else if (D.g->ds) D.g->ds->pushed = 0;
    D.pos = S.pos; D.g_zero = false;
    return 0;
}
