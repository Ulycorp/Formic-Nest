// fx4s.inc -- included by formic_core.cpp after fx3.inc. F4S view (30 Dec 2026, Formic V1.5): the E8 codes U of the attention matrices
// and of the head at 32 bits per block of 8 weights (4 bits per weight, ~4.2 with the exceptions, against 4.6 for F1X4).
// Lossless: built from the FV2 view, every block decoded back and compared.
//   U_i = 2 v_i + c, sum of the v_i even; q_i = v_i + 8 in 0 .. 15 at bits 4i; the low bit of q_7 is the parity of the others, its
//   place holds c. A block with a v_i outside [-8, 7] (or whose word would be 0) is the word 0 + a record of 8 signed bytes U_i
//   (several records when a value does not fit in 8 bits).
// Layout: tiles of 32 rows (lane = row), data[((t * npairs + p) * 8 + b) * 32 + lane] = block b of the 64 columns of pair p.
//   exc[]: 16 bits per record (lane | block of the segment << 5 | rank among the records of its row in the unit << 10), from word
//   `pad1` the records (2 words each); excb[t * nseg + s] = first record of the unit | number of ranks << 24.
struct FX4SHost { std::vector<uint32_t> data, exc, excb; std::vector<float> hs; int npairs = 0, nseg = 1, sbk = 0, rec0 = 0; uint64_t n_rec = 0; };
static bool fx4s_eligible(const FE8& M) { return M.fv && M.n % 64 == 0 && M.n >= 64; }
static bool fx4s_build(Model& md, const FE8& M, FX4SHost& X, int seg_blocks) {
    const FV& F = *M.fv; const uint32_t n = M.n, m = M.m, nb = n / 8, ntiles = (m + 31) / 32, npairs = n / 64;
    X.npairs = (int)npairs; X.sbk = (seg_blocks > 0 && seg_blocks <= 32 && seg_blocks % 8 == 0 && nb % (uint32_t)seg_blocks == 0) ? seg_blocks : 8; X.nseg = (int)nb / X.sbk;
    X.data.assign((size_t)ntiles * npairs * 8 * 32, 0x88888888u); X.hs.assign((size_t)ntiles * 32, 0.f);
    for (uint32_t r = 0; r < m; r++) { X.hs[r] = M.half_step[r]; if (!(M.half_step[r] < 1e25f)) { set_err("F4S: half step out of range in " + M.name); return false; } }
    struct TileOut { std::vector<uint16_t> meta; std::vector<int8_t> rec; std::vector<uint32_t> first; };
    std::vector<TileOut> to(ntiles); std::atomic<int> bad{ 0 };
    md.pool->run((int)ntiles, [&](int t, int) {
        std::vector<int32_t> U((size_t)32 * n, 0); TileOut& O = to[t]; const int nrow = std::min<int>(32, (int)m - 32 * t);
        for (int q = 0; q < 4 && 8 * q < nrow; q++) {
            const uint32_t g = 4 * t + q; FV8 L; fv8_init(L, F, M, 8 * g);
            auto sink = [&](uint32_t j, const __m256*, const __m256i* u) {
                alignas(32) int32_t v[8];
                for (int i = 0; i < 8; i++) { _mm256_store_si256((__m256i*)v, u[i]); for (int l = 0; l < 8; l++) U[(size_t)(8 * q + l) * n + 8 * j + i] = v[l]; }
            };
            for (uint32_t j = 0; j < nb; j++) { fv8_prefetch(L); fv8_block(L, F, j, sink); }
            if (!fv8_end_ok(L)) { bad = 1; return; }
        }
        uint32_t rk[32] = {}, mr = 0;
        for (uint32_t j = 0; j < nb; j++) {
            if (j % (uint32_t)X.sbk == 0) { if (j) O.first.back() |= mr << 24; O.first.push_back((uint32_t)O.meta.size()); memset(rk, 0, sizeof rk); mr = 0; }
            uint32_t* d = X.data.data() + (((size_t)t * npairs + j / 8) * 8 + j % 8) * 32;
            for (int lane = 0; lane < nrow; lane++) {
                const int32_t* u = U.data() + (size_t)lane * n + 8 * j; const int c = u[0] & 1; int s = 0; bool in = true; uint32_t N = 0;
                for (int i = 0; i < 8; i++) {
                    if ((u[i] & 1) != c) { bad = 2; return; }
                    const int v = (u[i] - c) / 2; s += v; in = in && v >= -8 && v <= 7; N |= (uint32_t)((v + 8) & 15) << (4 * i);
                }
                if (s & 1) { bad = 2; return; }
                N = (N & ~(1u << 28)) | ((uint32_t)c << 28);
                if (!in || N == 0) {
                    // a value beyond 8 bits takes several records of the same block: the kernel adds (r_i + 16) x_i over all of them
                    int rem[8]; for (int i = 0; i < 8; i++) rem[i] = u[i] + 16;
                    for (bool more = true; more; ) {
                        if (rk[lane] >= 64) { bad = 3; return; }
                        more = false; for (int i = 0; i < 8; i++) { const int v = std::max(-112, std::min(143, rem[i])); rem[i] -= v; more = more || rem[i]; O.rec.push_back((int8_t)(v - 16)); }
                        O.meta.push_back((uint16_t)((uint32_t)lane | (j % (uint32_t)X.sbk) << 5 | rk[lane] << 10)); mr = std::max(mr, ++rk[lane]);
                    }
                    N = 0;
                } else {                                                  // decoded back
                    const int cc = (N >> 28) & 1; int par = 0; for (int i = 0; i < 7; i++) par ^= (N >> (4 * i)) & 1;
                    const uint32_t q = (N & ~(1u << 28)) | ((uint32_t)par << 28);
                    for (int i = 0; i < 8; i++) if (2 * ((int)((q >> (4 * i)) & 15u) - 8) + cc != u[i]) { bad = 4; return; }
                }
                d[lane] = N;
            }
        }
        O.first.back() |= mr << 24;
    });
    if (bad) { set_err("F4S build failed for " + M.name + " (FORMIC_INK_F4S=0 avoids this view; code " + std::to_string(bad.load()) + ")"); return false; }
    size_t nr = 0; for (auto& O : to) nr += O.meta.size();
    if (nr >= (1u << 24)) { set_err("F4S: too many exceptions in " + M.name); return false; }
    X.n_rec = nr; X.rec0 = (int)(((nr + 1) / 2 + 1) & ~(size_t)1); X.exc.assign((size_t)X.rec0 + 2 * nr + 2, 0u); size_t k = 0;
    for (auto& O : to) {
        for (uint32_t f : O.first) X.excb.push_back((uint32_t)(k + (f & 0xffffffu)) | (f & 0xff000000u));
        memcpy((uint16_t*)X.exc.data() + k, O.meta.data(), O.meta.size() * 2); memcpy(X.exc.data() + X.rec0 + 2 * k, O.rec.data(), O.rec.size()); k += O.meta.size();
    }
    X.excb.push_back((uint32_t)nr);
    return true;
}
static size_t fx4s_bytes(const FX4SHost& X) { return fx3_al(X.data.size() * 4) + fx3_al(X.exc.size() * 4) + fx3_al(X.excb.size() * 4) + fx3_al(X.hs.size() * 4); }
static uint64_t fx4s_est_bytes(const FE8& M) { const uint64_t w = (uint64_t)((M.m + 31) / 32 * 32) * M.n; return w / 2 + (uint64_t)((double)w / 8 * 0.03 * 10.0) + (uint64_t)M.m * 8 + 2048; }
static bool fx4s_upload(Model& md, FVGpu& D, const FE8& M, const FX4SHost& X) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api;
    auto up = [&](CUdeviceptr& p, const void* src, size_t bytes) {
        return G.check(gpu_dalloc(a, &p, std::max<size_t>(bytes, 64)), "F4S alloc (VRAM)") && G.check(a.cuMemcpyHtoD(p, src, bytes), "F4S upload");
    };
    if (!up(D.fxdata, X.data.data(), X.data.size() * 4) || !up(D.fxexc, X.exc.data(), X.exc.size() * 4) || !up(D.fxexcb, X.excb.data(), X.excb.size() * 4)
        || !up(D.hs, X.hs.data(), X.hs.size() * 4)) { set_err(G.err + " while placing " + M.name); return false; }
    D.fx = true; D.fx8 = false; D.fx3 = false; D.fx4s = true; D.fx3_rec0 = X.rec0; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs;
    D.fx_bytes = fx4s_bytes(X); D.resident_bytes += D.fx_bytes; D.gpu_groups = 0;
    return true;
}
