// ------------------------------------------------------------------------------------------------ R1: Inkling paged KV (GPU)
// The applications with GLOBAL attention read and write their K / V rows through a page table (pages of INK_PAGE rows, one pool
// per application, the same page id in every application's pool), so a state only holds the pages of the positions it has
// reached; the sliding applications keep their ring (window + chunk rows) per state. Only the row ADDRESS changes in ink_kv /
// ink_attn / ink_attn_v / split attention (kv_row): the order of every computation is unchanged, the logits are bit-identical
// to the contiguous KV (criterion PG1, tools/kv_paged_test.py). Pages are taken on demand before a pass (ink_pages_ensure: an
// empty pool is an explicit error, never a truncation) and given back at reset, restore to an earlier position, and free.
// Capacity (PG2): a paged state costs its fixed device bytes (scratch of its pass, sliding rings, histories, verification logs:
// fm_ink_state_dev_bytes) plus ceil(context / INK_PAGE) pages of fm_ink_kv_pool_info()[1] bytes; formic/api/capacity.py.

FM_API int fm_ink_kv_pool(void* p, int npages) {
    InkModel& m = INK(p);
    if (!m.ig || !m.ig->ready || !m.gpu) { set_err("KV pool: the GPU graph is not set up"); return -1; }
    InkGpu& K = *m.ig; GpuBackend& G = *m.gpu;
    if (K.pool) {
        if ((int)K.pool->free.size() != K.pool->npages) { set_err("KV pool: pages are in use (free the paged states first)"); return -1; }
        for (size_t a = 0; a < K.pool->k.size(); a++) { if (K.pool->k[a]) G.api.cuMemFree(K.pool->k[a]); if (K.pool->v[a]) G.api.cuMemFree(K.pool->v[a]); }
        delete K.pool; K.pool = nullptr;
    }
    if (npages <= 0) return 0;
    auto* P = new InkKVPool(); P->P = INK_PAGE; P->psh = 0; while ((1 << P->psh) < INK_PAGE) P->psh++;
    const bool kv16 = m.c.bf16_flow != 0 && !m.kv32; const size_t eb = kv16 ? 2 : 4;
    for (size_t a = 0; a < m.apps.size(); a++) {
        const InkLayer& Ly = m.L[m.apps[a].layer]; CUdeviceptr k = 0, v = 0;
        if (!Ly.sl) {
            const size_t b = (size_t)npages * INK_PAGE * Ly.nkv * Ly.hd * eb;
            if (!G.check(G.api.cuMemAlloc(&k, b), "KV pool alloc") || !G.check(G.api.cuMemAlloc(&v, b), "KV pool alloc")) {
                if (k) G.api.cuMemFree(k);
                for (size_t q = 0; q < P->k.size(); q++) { if (P->k[q]) G.api.cuMemFree(P->k[q]); if (P->v[q]) G.api.cuMemFree(P->v[q]); }
                delete P; set_err("KV pool: " + G.err); return -1;
            }
            G.api.cuMemsetD32(k, 0, b / 4); G.api.cuMemsetD32(v, 0, b / 4);      // ink_attng.inc reads whole groups of 32 rows
            P->bytes += 2 * b;
        }
        P->k.push_back(k); P->v.push_back(v);
    }
    P->npages = npages; for (int i = npages - 1; i >= 0; i--) P->free.push_back(i);
    K.pool = P; return 0;
}
// out: pages in the pool, bytes per page (all global applications, K + V), free pages, pool bytes
FM_API int fm_ink_kv_pool_info(void* p, double* out) {
    InkModel& m = INK(p); const bool kv16 = m.c.bf16_flow != 0 && !m.kv32; double per = 0;
    for (auto& ap : m.apps) { const InkLayer& Ly = m.L[ap.layer]; if (!Ly.sl) per += 2.0 * INK_PAGE * Ly.nkv * Ly.hd * (kv16 ? 2 : 4); }
    const InkKVPool* P = (m.ig ? m.ig->pool : nullptr);
    out[0] = P ? P->npages : 0; out[1] = per; out[2] = P ? (double)P->free.size() : 0; out[3] = P ? (double)P->bytes : 0;
    return 4;
}
// a state whose global KV lives in the pool (GPU graph only); tg = rows per pass (0: FORMIC_INK_CHUNK / 16)
FM_API void* fm_ink_state_new_paged(void* p, int max_ctx, int tg) {
    InkModel& m = INK(p);
    if (!m.use_gpu || !m.ig || !m.ig->pool) { set_err("paged state: GPU graph and KV pool needed"); return nullptr; }
    void* s = fm_ink_state_new(p, max_ctx); if (!s) return nullptr;
    InkState& S = *(InkState*)s; S.want_paged = true;
    for (size_t a = 0; a < m.apps.size(); a++) if (!m.L[m.apps[a].layer].sl) { S.kc16[a].clear(); S.kc16[a].shrink_to_fit(); S.vc16[a].clear(); S.vc16[a].shrink_to_fit();
                                                                              S.kc[a].clear(); S.kc[a].shrink_to_fit(); S.vc[a].clear(); S.vc[a].shrink_to_fit(); }
    g_ink_alloc_tg = tg; const bool ok = ink_gstate_alloc(m, S); g_ink_alloc_tg = 0;
    if (!ok) { fm_ink_state_free(s); return nullptr; }
    return s;
}
// device bytes held by a GPU state (its own allocations: pages of the pool not counted), pages it holds
FM_API double fm_ink_state_dev_bytes(void* s, int* pages) {
    InkState& S = *(InkState*)s; if (pages) *pages = S.g ? (int)S.g->pages.size() : 0;
    return S.g ? (double)S.g->dev_bytes : 0.0;
}
