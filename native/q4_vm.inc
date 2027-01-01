// The memory of the conversations of a group (q4_multi.inc), shared with the experts (CUDA virtual memory).
//
// One reserve of blocks of 2 MiB. A block is either mapped at the top of the expert pool (slots xc_n .. xc_live, after the slots
// the pool always keeps) or in the caches of a conversation, at the place its text has reached: a conversation takes blocks as it
// grows and gives them back when it ends. Its addresses never change (a range as large as its whole context is reserved, which
// costs no memory), so the captured graphs stay valid. Nothing changes in the results: the pool only decides what is copied.
// Blocks move between two passes only, with nothing under way on the card. Without virtual memory (old driver): plain
// allocations of the whole context.
struct Q4Vm {
    Q4Model* m = nullptr; GpuBackend* G = nullptr; size_t ch = 0; int dev = 0;
    CUdeviceptr pool = 0; size_t pool_len = 0; std::vector<unsigned long long> h; int nc = 0;     // h: the blocks in the pool, in the order of their addresses
    bool dead = false;
};
struct Q4VmBuf { CUdeviceptr va = 0; size_t len = 0; std::vector<unsigned long long> h; };
struct Q4VmState { std::shared_ptr<Q4Vm> v; std::vector<Q4VmBuf> b; Q4VmBuf fix; size_t used = 0; int upto = 0; };
struct Q4VmProp { int type, htype, ltype, lid; void* w32; unsigned char comp, rdma; unsigned short usage; unsigned char res[4]; };
struct Q4VmAcc { int ltype, lid; unsigned long long flags; };
static bool q4_vm_api(const CudaApi& a) { return a.cuMemAddressReserve && a.cuMemAddressFree && a.cuMemCreate && a.cuMemRelease && a.cuMemMap && a.cuMemUnmap && a.cuMemSetAccess && a.cuMemGetAllocationGranularity; }
static int q4_vm_slots(const Q4Vm& v, const Q4Gpu& K, size_t blocks) { return (int)std::min<size_t>(blocks * v.ch / K.xc_sb, (size_t)std::max(0, K.xc_cap - K.xc_n)); }
static bool q4_vm_map(Q4Vm& v, CUdeviceptr at, unsigned long long h) {
    CudaApi& a = v.G->api; const Q4VmAcc ac{ 1, v.dev, 3 };
    if (!v.G->check(a.cuMemMap(at, v.ch, 0, h, 0), "map a block of video memory")) { set_err(v.G->err); return false; }
    if (!v.G->check(a.cuMemSetAccess(at, v.ch, &ac, 1), "access to a block of video memory")) { a.cuMemUnmap(at, v.ch); set_err(v.G->err); return false; }
    return true;
}
static void q4_vm_idle(Q4Vm& v) { CudaApi& a = v.G->api; a.cuStreamSynchronize(FM_SCOMP(*v.G)); if (v.G->s_copy) a.cuStreamSynchronize(v.G->s_copy); if (a.cuCtxSynchronize) a.cuCtxSynchronize(); }   // (the last one: the default stream too)
// the slots of the pool follow its blocks
static bool q4_vm_live(Q4Vm& v, size_t blocks) {
    Q4Gpu& K = *v.m->qg; const int old = K.xc_live - K.xc_n, n = q4_vm_slots(v, K, blocks);
    if (n == old) return true;
    if (!q4_xc_mark(*v.m, K.xc_n + std::min(n, old), K.xc_n + std::max(n, old), 0u, K.xc_n + n)) return false;
    K.xc_live = K.xc_n + n; return true;
}
// k blocks out of the pool (nothing is under way when it returns) / back into it
static bool q4_vm_take(Q4Vm& v, size_t k, std::vector<unsigned long long>& out) {
    if (k > v.h.size()) { set_err("the memory of the conversations is full (" + std::to_string(k) + " blocks asked, " + std::to_string(v.h.size()) + " left)"); return false; }
    if (!k) return true;
    if (!q4_vm_live(v, v.h.size() - k)) return false;
    q4_vm_idle(v);
    for (; k; k--) {
        if (!v.G->check(v.G->api.cuMemUnmap(v.pool + (CUdeviceptr)((v.h.size() - 1) * v.ch), v.ch), "unmap a block of video memory")) { set_err(v.G->err); return false; }
        out.push_back(v.h.back()); v.h.pop_back();
    }
    return true;
}
static void q4_vm_give(Q4Vm& v, std::vector<unsigned long long>& hs) {
    for (unsigned long long h : hs) { if (v.dead || !q4_vm_map(v, v.pool + (CUdeviceptr)(v.h.size() * v.ch), h)) v.G->api.cuMemRelease(h); else v.h.push_back(h); }
    hs.clear(); if (!v.dead) q4_vm_live(v, v.h.size());
}
static size_t q4_vm_bytes(const fm_q4_config& c, size_t buf, int upto) {        // bytes of cache buf & 3 (keys, values, indexer keys, group keys) for upto positions
    const size_t n = (size_t)upto, KVD = (size_t)c.n_kv * c.head_dim;
    return (buf & 3) < 2 ? n * KVD * 2 : (buf & 3) == 2 ? n * c.idx_hd * 2 : (n / c.idx_group + 1) * c.idx_hd * 4;
}
static void q4_vm_keys(Q4Model& m, Q4State& S) {             // the group keys the mapped blocks hold (the least over the slots)
    if (!S.g || !S.vm) return; size_t n = (size_t)-1;
    for (size_t i = 3; i < S.vm->b.size(); i += 4) n = std::min(n, S.vm->b[i].h.size() * S.vm->v->ch / ((size_t)m.c.idx_hd * 4));
    S.g->kg_cap = (int)std::min<size_t>(n, 1u << 30);
}
static bool q4_vm_need(Q4Model& m, Q4State& S, int upto) {
    Q4VmState& s = *S.vm; Q4Vm& v = *s.v; upto = std::min(upto + 256, S.max_ctx);    // (256: the drafts of a pass, the MTP entries)
    if (upto <= s.upto) return true;
    std::vector<unsigned long long> got; size_t k = 0;
    for (size_t i = 0; i < s.b.size(); i++) { const size_t w = (q4_vm_bytes(m.c, i, upto) + v.ch - 1) / v.ch; if (w > s.b[i].h.size()) k += w - s.b[i].h.size(); }
    if (!q4_vm_take(v, k, got)) { q4_vm_give(v, got); return false; }
    for (size_t i = 0; i < s.b.size(); i++) {
        Q4VmBuf& b = s.b[i];
        for (const size_t w = (q4_vm_bytes(m.c, i, upto) + v.ch - 1) / v.ch; b.h.size() < w;) {
            if (!q4_vm_map(v, b.va + (CUdeviceptr)(b.h.size() * v.ch), got.back())) { q4_vm_give(v, got); return false; }
            b.h.push_back(got.back()); got.pop_back();
        }
    }
    s.upto = upto; q4_vm_keys(m, S); return true;
}
// the entries from position upto on are void: their blocks go back to the pool. Returns the blocks given back.
static int q4_vm_trim(Q4Model& m, Q4State& S, int upto) {
    Q4VmState& s = *S.vm; Q4Vm& v = *s.v; std::vector<unsigned long long> back; bool idle = false; upto = std::min(std::max(0, upto) + 256, S.max_ctx);
    for (size_t i = 0; i < s.b.size(); i++) {
        Q4VmBuf& b = s.b[i]; const size_t w = upto <= 256 ? 0 : (q4_vm_bytes(m.c, i, upto) + v.ch - 1) / v.ch;
        while (b.h.size() > w) {
            if (!idle && !v.dead) { q4_vm_idle(v); idle = true; }
            v.G->api.cuMemUnmap(b.va + (CUdeviceptr)((b.h.size() - 1) * v.ch), v.ch); back.push_back(b.h.back()); b.h.pop_back();
        }
    }
    s.upto = std::min(s.upto, upto <= 256 ? 0 : upto); q4_vm_keys(m, S); const int n = (int)back.size(); q4_vm_give(v, back); return n;
}
static void q4_vm_free(Q4State& S) {
    Q4VmState* s = S.vm; if (!s) return; Q4Vm& v = *s->v; CudaApi& a = v.G->api;
    if (!v.dead) q4_vm_idle(v);
    std::vector<unsigned long long> back; auto drop = [&](Q4VmBuf& b) {
        for (size_t i = 0; i < b.h.size(); i++) { a.cuMemUnmap(b.va + (CUdeviceptr)(i * v.ch), v.ch); back.push_back(b.h[i]); }
        if (b.va) a.cuMemAddressFree(b.va, b.len);
        b = Q4VmBuf();
    };
    for (auto& b : s->b) drop(b);
    drop(s->fix); q4_vm_give(v, back); delete s; S.vm = nullptr;
}
static bool q4_vm_range(Q4Vm& v, Q4VmBuf& b, size_t bytes) {
    b.len = (bytes + v.ch - 1) / v.ch * v.ch;
    if (!v.G->check(v.G->api.cuMemAddressReserve(&b.va, b.len, 0, 0, 0), "reserve addresses")) { b.va = 0; set_err(v.G->err); return false; }
    return true;
}
// a new conversation: the ranges of its caches, and the blocks of what it always holds (its recurrent states), fixed bytes
static bool q4_vm_begin(Q4Model& m, Q4State& S, size_t fixed) {
    if (S.vm || !m.qg->vm) return true;
    Q4Vm& v = *m.qg->vm; const int nq = m.n_qsa + (m.mtp_on ? 1 : 0); S.vm = new Q4VmState(); S.vm->v = m.qg->vm; S.vm->b.resize((size_t)nq * 4); std::vector<unsigned long long> got;
    bool ok = q4_vm_range(v, S.vm->fix, fixed);
    for (size_t i = 0; i < S.vm->b.size() && ok; i++) ok = q4_vm_range(v, S.vm->b[i], q4_vm_bytes(m.c, i, S.max_ctx));
    ok = ok && q4_vm_take(v, S.vm->fix.len / v.ch, got);
    while (ok && !got.empty()) { ok = q4_vm_map(v, S.vm->fix.va + (CUdeviceptr)(S.vm->fix.h.size() * v.ch), got.back()); if (ok) { S.vm->fix.h.push_back(got.back()); got.pop_back(); } }
    if (!ok) { const std::string e = g_err; q4_vm_give(v, got); q4_vm_free(S); set_err(e); }
    return ok;
}
static CUdeviceptr q4_vm_fixed(Q4State& S, size_t bytes) {
    const size_t b = (std::max<size_t>(bytes, 64) + 255) & ~(size_t)255; Q4VmState& s = *S.vm;
    if (s.used + b > s.fix.len) return 0;
    s.used += b; return s.fix.va + (CUdeviceptr)(s.used - b);
}
static void q4_vm_close(Q4Gpu& K) {                          // the model goes away
    if (!K.vm) return; Q4Vm& v = *K.vm; CudaApi& a = v.G->api; q4_vm_idle(v); v.dead = true;
    for (size_t i = 0; i < v.h.size(); i++) { a.cuMemUnmap(v.pool + (CUdeviceptr)(i * v.ch), v.ch); a.cuMemRelease(v.h[i]); }
    if (v.pool) a.cuMemAddressFree(v.pool, v.pool_len);
    v.h.clear(); v.pool = 0; K.vm.reset();
}
// makes the reserve: the free video memory but keep bytes (or at most bytes). Returns the blocks, 0 when this machine cannot.
FM_API int fm_q4_vm_open(void* p, double keep, double most) {
    Q4Model& m = Q4(p); if (!q4_gpu_on(m)) { set_err("the GPU graph is off"); return -1; }
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg;
    if (K.vm) return K.vm->nc;
    if (Q4_METAL || !q4_vm_api(a) || !K.xc || !K.f_xci || K.xc_lender || q4_env_int("FORMIC_Q4_VM", 1) == 0) return 0;
    if (!G.check(a.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return -1; }
    auto v = std::make_shared<Q4Vm>(); v->m = &m; v->G = &G; int dev = 0; if (a.cuCtxGetDevice && a.cuCtxGetDevice(&dev) != 0) dev = 0; v->dev = dev;
    Q4VmProp pr{}; pr.type = 1; pr.ltype = 1; pr.lid = v->dev; size_t gr = 0, fr = 0, tot = 0;
    if (a.cuMemGetAllocationGranularity(&gr, &pr, 0) != 0 || !gr) return 0;
    v->ch = gr; a.cuMemGetInfo(&fr, &tot); double b = (double)fr - keep; if (most > 0) b = std::min(b, most);
    const int n = b > 0 ? (int)std::min(b / (double)gr, 1e6) : 0; if (n < 1) return 0;
    v->pool_len = (size_t)n * gr; if (a.cuMemAddressReserve(&v->pool, v->pool_len, 0, 0, 0) != 0) return 0;
    K.vm = v; K.xc_live = K.xc_n;
    for (int i = 0; i < n; i++) {
        unsigned long long h = 0; if (a.cuMemCreate(&h, gr, &pr, 0) != 0) break;
        if (!q4_vm_map(*v, v->pool + (CUdeviceptr)((size_t)i * gr), h)) { a.cuMemRelease(h); break; }
        v->h.push_back(h);
    }
    v->nc = (int)v->h.size(); const int ns = q4_vm_slots(*v, K, v->h.size()); std::vector<uint64_t> ad((size_t)ns);
    for (int i = 0; i < ns; i++) ad[(size_t)i] = (uint64_t)v->pool + (uint64_t)i * K.xc_sb;
    if (ns && !G.check(a.cuMemcpyHtoD(K.xc_addr + (CUdeviceptr)((size_t)K.xc_n * 8), ad.data(), ad.size() * 8), "expert cache tables")) { set_err(G.err); return -1; }
    if (!q4_vm_live(*v, v->h.size())) return -1;
    return v->nc;
}
// out: blocks, blocks still in the pool, bytes of a block, slots of the pool now, slots it always keeps, blocks of a conversation of `positions` positions
FM_API int fm_q4_vm_info(void* p, int positions, double* out) {
    Q4Model& m = Q4(p); for (int i = 0; i < 6; i++) out[i] = 0;
    if (!m.qg) return 0;
    Q4Gpu& K = *m.qg; out[3] = K.xc_live; out[4] = K.xc_n; if (!K.vm) return 0;
    const Q4Vm& v = *K.vm; out[0] = v.nc; out[1] = (double)v.h.size(); out[2] = (double)v.ch; const int nq = m.n_qsa + (m.mtp_on ? 1 : 0);
    if (positions > 0) for (int i = 0; i < 4 * nq; i++) out[5] += (double)((q4_vm_bytes(m.c, (size_t)i, positions + 256) + v.ch - 1) / v.ch);
    return 1;
}
FM_API int fm_q4_state_trim(void* p, void* s, int upto) { Q4State& S = *(Q4State*)s; return S.vm ? q4_vm_trim(Q4(p), S, upto) : 0; }
FM_API int fm_q4_state_blocks(void* s) { Q4State& S = *(Q4State*)s; if (!S.vm) return 0; int n = (int)S.vm->fix.h.size(); for (auto& b : S.vm->b) n += (int)b.h.size(); return n; }
