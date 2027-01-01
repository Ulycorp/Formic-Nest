// ink_flex.inc -- global KV that grows in the places of the experts (Formic V1.5, 30 Dec 2026). On a card too small for the experts and
// the whole context, reserving the context at the start sends experts to host memory for conversations that will never be that
// long. Here the card starts full of experts; every 2976 tokens the state takes one place per global application for its keys and one
// for its values (8 bits, ink_attng.inc), from the experts the conversation uses the least, which go to host memory; the places come
// back when the state is reset, taken back or freed, and ink_adapt fills them with the hottest experts of the host memory.
static const int K8_BLK = 33792, K8_PR = 2976; static const size_t K8_PAGE = (size_t)93 * 33792;      // as in INK_K8_SRC
static inline size_t k8_bytes(int rows) { return (size_t)((rows + 31) / 32) * K8_BLK; }

// a place in host memory for an expert of at most A.place bytes
static bool ink_host_place(InkModel& m, InkPl& out) {
    InkAdapt& A = *m.ig->ad; GpuBackend& G = *m.gpu;
    if (A.hfree.empty()) {
        const size_t n = std::max<size_t>(1, ((size_t)64 << 20) / A.place); void* h = nullptr;
        if (!G.check(G.api.cuMemAllocHost(&h, n * A.place), "page-locked memory for the experts that leave the card")) { set_err(G.err); return false; }
        m.ig->pinned.push_back(h); for (size_t k = 0; k < n; k++) A.hfree.push_back({ (CUdeviceptr)(uintptr_t)h + (CUdeviceptr)(k * A.place), A.place });
    }
    out = A.hfree.back(); A.hfree.pop_back(); return true;
}
static void ink_move_expert(InkModel& m, int k, const InkPl& to, bool vram) {      // the templates and the views of expert k follow it
    const int NE = m.c.n_exp; XPlace& P = m.ig->ad->x[k]; const unsigned long long d = to.at - P.at;
    for (FXJobHost* j : { &P.j13, &P.j2 }) { j->data += d; j->exc += d; j->excb += d; j->hs += d; }
    for (FE8* M : { m.L[k / NE].w13[k % NE], m.L[k / NE].w2[k % NE] }) { FVGpu& D = *M->fvg; D.fxdata += d; D.fxexc += d; D.fxexcb += d; D.hs += d; }
    P.at = to.at; P.cap = to.cap; P.vram = vram;
}
static bool ink_hc_tables(InkModel& m);
// n free places on the card, the coldest experts leaving it when there are not enough
static bool ink_take_places(InkModel& m, int n) {
    InkAdapt& A = *m.ig->ad; GpuBackend& G = *m.gpu; if ((int)A.vfree.size() >= n) return true;
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "context pages")) { set_err(G.err); return false; }
    const double t0 = now_s(); const size_t need = (size_t)n - A.vfree.size(); std::vector<int> v;
    for (int k = 0; k < (int)A.x.size(); k++) if (A.x[k].vram && A.x[k].cap >= K8_PAGE && A.x[k].bytes <= A.place) v.push_back(k);
    if (v.size() < need) { set_err("context: no room left on the card for its keys and values (" + std::to_string(need) + " places needed)"); return false; }
    std::partial_sort(v.begin(), v.begin() + need, v.end(), [&](int x, int y) { return A.score[x] < A.score[y] || (A.score[x] == A.score[y] && x < y); });
    for (size_t q = 0; q < need; q++) {
        XPlace& X = A.x[v[q]]; InkPl h, was{ X.at, X.cap }; if (!ink_host_place(m, h)) return false;
        if (!G.check(G.api.cuMemcpyDtoHAsync((void*)(uintptr_t)h.at, X.at, X.bytes, G.s_comp), "expert out")) { set_err(G.err); return false; }
        ink_move_expert(m, v[q], h, false); A.vfree.push_back(was);
    }
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "context pages")) { set_err(G.err); return false; }
    A.evicted += need; const bool ok = ink_hc_tables(m); A.ms += (now_s() - t0) * 1e3; return ok;
}
static void ink_flex_trim(InkGState& g, int end) {
    const size_t keep = (size_t)((end + K8_PR - 1) / K8_PR) * 2 * g.nfull;
    while (g.places.size() > keep) { g.ad->vfree.push_back(g.places.back()); g.places.pop_back(); }
}
// places of the rows [0, end)
static bool ink_flex_ensure(InkModel& m, InkGState& g, int end) {
    const size_t per = (size_t)2 * g.nfull, have = g.places.size(), want = (size_t)((end + K8_PR - 1) / K8_PR) * per; if (want <= have) return true;
    if (!ink_take_places(m, (int)(want - have))) return false;
    for (size_t k = have; k < want; k++) {                          // page j, application f, keys or values u: table [2 f + u][j]
        // the smallest free place is enough for a page: the larger ones are kept for the experts
        auto& F = g.ad->vfree; size_t b = 0; for (size_t i = 1; i < F.size(); i++) if (F[i].cap < F[b].cap && F[i].cap >= K8_PAGE) b = i;
        g.places.push_back(F[b]); g.ftab_h[(k % per) * g.npt + k / per] = F[b].at; F[b] = F.back(); F.pop_back();
    }
    GpuBackend& G = *m.gpu; if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "context pages") || !G.check(G.api.cuMemcpyHtoD(g.ftab, g.ftab_h.data(), g.ftab_h.size() * 8), "context pages")) { set_err(G.err); return false; }
    return true;
}
