// fx3.inc -- included by formic_core.cpp after fx4.inc. F3 view (30 Dec 2026, Formic V1.5): the SAME E8 codes U of F1 at 24 bits per
// block of 8 weights (3 bits per weight, ~3.12 with the exceptions), for the routed experts. Their codes all have the same spread
// (sigma 1.30, 2.2 % of the blocks outside [-4, 3]), so a fixed width works: the card reads them directly instead of
// decoding the entropy-coded FV2 view, and every expert of V1.5 takes ~9.5 GB instead of ~14 GB in F1X4.
// Lossless: built from the verified FV2 view, every row decoded back and compared before use.
//
// Doubled-E8 block: U_i = 2 v_i + c (c = coset bit of the block), sum of the v_i even.
//   regular block: q_i = v_i + 4 in 0 .. 7; the low bit of q_7 is the parity of the others, its place holds c -> 24 bits
//   escaped block (a v_i outside [-4, 3], or the reserved word): the 24 bits are 0, its record holds r_i = v_i + 8 in 0 .. 15
//   (32 bits, low bit of r_7 = c), or 0xffff0000 | o: 8 signed bytes U_i at word o of the exception buffer.
// Layout (tiles of 32 rows, lane = row of the tile; pairs of 64 columns = 8 blocks):
//   data[((t * npairs + p) * 6 + w) * 32 + lane], word w = 0 .. 5: nibble i, bits 0-2 = q_i of block w; bit 3 of the nibbles i of
//   words 0, 1, 2 (3, 4, 5) = bits 0, 1, 2 of the q_i of block 6 (7). A nibble is then directly a byte selector (prmt).
//   exc[]: 16 bits per record (lane | block of the segment << 5 | rank among the records of its row in the unit << 10), then from
//   word `pad1` the records, then the 8-byte overflow entries. The records of a unit (tile, segment) are contiguous, in (block,
//   lane) order; excb[t * nseg + s] = first record of the unit | number of ranks << 24.
struct FX3Host { std::vector<uint32_t> data, exc, excb; int npairs = 0, nseg = 1, sbk = 0, rec0 = 0; uint64_t n_rec = 0, n_ovf = 0; };

static bool fx3_eligible(const FE8& M) {
    if (!M.fv || M.m % 32 || M.n % 64) return false;
    const FV& F = *M.fv; const uint32_t sbk = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.seg_blocks : M.n / 8;
    return sbk % 8 == 0;                                                  // segments of whole pairs
}
static uint64_t fx3_est_bytes(const FE8& M) {                             // exceptions counted at 2.6 % of the blocks (measured: 2.2-2.5 %)
    const uint64_t blocks = (uint64_t)M.m * M.n / 8; return blocks * 3 + (uint64_t)((double)blocks * 0.026 * 6.0) + (uint64_t)M.m * 5 + 1024;
}
static inline void fx3_block_u(const FX3Host& X, size_t w0, int b, int lane, int32_t* U, bool& esc) {      // mirror of the GPU decoding
    const uint32_t* d = X.data.data() + w0; uint32_t N;
    if (b < 6) N = d[(size_t)b * 32 + lane] & 0x77777777u;
    else { const int k = b == 6 ? 0 : 3; N = ((d[(size_t)k * 32 + lane] >> 3) & 0x11111111u) | ((d[(size_t)(k + 1) * 32 + lane] >> 2) & 0x22222222u) | ((d[(size_t)(k + 2) * 32 + lane] >> 1) & 0x44444444u); }
    esc = N == 0; if (esc) return;
    const int c = (N >> 28) & 1; int par = 0; for (int i = 0; i < 7; i++) par ^= (N >> (4 * i)) & 1;
    N = (N & ~(1u << 28)) | ((uint32_t)par << 28);
    for (int i = 0; i < 8; i++) U[i] = 2 * ((int)((N >> (4 * i)) & 7u) - 4) + c;
}
static bool fx3_build(Model& md, const FE8& M, FX3Host& X) {
    const FV& F = *M.fv; const uint32_t n = M.n, m = M.m, nb = n / 8, ntiles = m / 32, npairs = n / 64;
    X.npairs = (int)npairs; X.nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? (int)F.nseg : 1; X.sbk = X.nseg > 1 ? (int)F.seg_blocks : (int)nb;
    X.data.assign((size_t)ntiles * npairs * 6 * 32, 0u);
    struct TileOut { std::vector<uint16_t> lane; std::vector<uint32_t> rec, first; std::vector<int8_t> ovf; std::vector<uint32_t> ovf_at; };
    std::vector<TileOut> to(ntiles); std::atomic<int> bad{ 0 };
    for (uint32_t r = 0; r < m; r++) if (!(M.half_step[r] > 1e-25f && M.half_step[r] < 1e25f)) { set_err("F3: half step out of range in " + M.name); return false; }
    md.pool->run((int)ntiles, [&](int t, int) {
        std::vector<int32_t> U((size_t)32 * n, 0); TileOut& O = to[t];
        for (int q = 0; q < 4; q++) {
            const uint32_t g = 4 * t + q; FV8 L; fv8_init(L, F, M, 8 * g);
            auto sink = [&](uint32_t j, const __m256*, const __m256i* u) {
                alignas(32) int32_t v[8];
                for (int i = 0; i < 8; i++) { _mm256_store_si256((__m256i*)v, u[i]); for (int l = 0; l < 8; l++) U[(size_t)(8 * q + l) * n + 8 * j + i] = v[l]; }
            };
            for (uint32_t j = 0; j < nb; j++) { fv8_prefetch(L); fv8_block(L, F, j, sink); }
            if (!fv8_end_ok(L)) { bad = 1; return; }
        }
        uint32_t rk[32] = {}, mr = 0; const bool pos = X.sbk <= 32;
        for (uint32_t j = 0; j < nb; j++) {
            if (j % (uint32_t)X.sbk == 0) { if (j) O.first.back() |= mr << 24; O.first.push_back((uint32_t)O.rec.size()); memset(rk, 0, sizeof rk); mr = 0; }
            const uint32_t p = j / 8, b = j % 8; uint32_t* d = X.data.data() + ((size_t)t * npairs + p) * 6 * 32;
            for (int lane = 0; lane < 32; lane++) {
                const int32_t* u = U.data() + (size_t)lane * n + 8 * j; const int c = u[0] & 1; int v[8], s = 0; bool in3 = true, in4 = true;
                for (int i = 0; i < 8; i++) {
                    if ((u[i] & 1) != c) { bad = 2; return; }
                    v[i] = (u[i] - c) / 2; s += v[i]; in3 = in3 && v[i] >= -4 && v[i] <= 3; in4 = in4 && v[i] >= -8 && v[i] <= 7;
                }
                if (s & 1) { bad = 2; return; }                            // not a doubled-E8 point
                uint32_t N = 0;
                if (in3) { for (int i = 0; i < 8; i++) N |= (uint32_t)(v[i] + 4) << (4 * i); N = (N & ~(1u << 28)) | ((uint32_t)c << 28); }
                if (N == 0) {                                              // escape (out of range, or the reserved word)
                    uint32_t r = 0;
                    if (in4) { for (int i = 0; i < 8; i++) r |= (uint32_t)(v[i] + 8) << (4 * i); r = (r & ~(1u << 28)) | ((uint32_t)c << 28); }
                    if (!in4 || (r >> 16) == 0xffffu) {
                        for (int i = 0; i < 8; i++) { if (u[i] < -128 || u[i] > 127) { bad = 3; return; } O.ovf.push_back((int8_t)u[i]); }
                        O.ovf_at.push_back((uint32_t)O.rec.size()); r = 0xffff0000u;
                    }
                    O.rec.push_back(r); O.lane.push_back((uint16_t)(pos ? (uint32_t)lane | (j % (uint32_t)X.sbk) << 5 | rk[lane] << 10 : (uint32_t)lane)); mr = std::max(mr, ++rk[lane]);
                    if (pos && O.rec.size() >= (1u << 24)) { bad = 5; return; }
                } else if (b < 6) d[(size_t)b * 32 + lane] |= N;
                else { const int k = b == 6 ? 0 : 3;
                    d[(size_t)k * 32 + lane] |= (N & 0x11111111u) << 3; d[(size_t)(k + 1) * 32 + lane] |= (N & 0x22222222u) << 2; d[(size_t)(k + 2) * 32 + lane] |= (N & 0x44444444u) << 1; }
            }
        }
        O.first.back() |= (pos ? mr : 0u) << 24;
        // verification: every row decoded back from the F3 layout and compared with FV2
        size_t e = 0, ov = 0;
        for (uint32_t j = 0; j < nb; j++) for (int lane = 0; lane < 32; lane++) {
            int32_t w[8]; bool esc; fx3_block_u(X, ((size_t)t * npairs + j / 8) * 6 * 32, (int)(j % 8), lane, w, esc);
            if (esc) {
                const uint32_t r = O.rec[e];
                if ((O.lane[e] & 31) != lane) { bad = 4; return; }
                if ((r >> 16) == 0xffffu) { for (int i = 0; i < 8; i++) w[i] = O.ovf[8 * ov + i]; ov++; }
                else { const int c = (r >> 28) & 1; int par = 0; for (int i = 0; i < 7; i++) par ^= (r >> (4 * i)) & 1;
                       const uint32_t q = (r & ~(1u << 28)) | ((uint32_t)par << 28); for (int i = 0; i < 8; i++) w[i] = 2 * ((int)((q >> (4 * i)) & 15u) - 8) + c; }
                e++;
            }
            if (memcmp(w, U.data() + (size_t)lane * n + 8 * j, 32)) { bad = 4; return; }
        }
        if (e != O.rec.size()) bad = 4;
    });
    if (bad) { set_err("F3 build failed for " + M.name + " (code " + std::to_string(bad.load()) + ")"); return false; }
    size_t nr = 0, no = 0; for (auto& O : to) { nr += O.rec.size(); no += O.ovf_at.size(); }
    X.n_rec = nr; X.n_ovf = no; X.rec0 = (int)((nr + 1) / 2); const size_t ov0 = (size_t)X.rec0 + nr;
    if (ov0 + 2 * no > 65535 && no) { set_err("F3: too many exceptions in " + M.name); return false; }
    X.exc.assign(ov0 + 2 * no + 1, 0u); X.excb.clear(); size_t k = 0, o = 0;
    for (auto& O : to) {
        for (uint32_t f : O.first) X.excb.push_back((uint32_t)(k + (f & 0xffffffu)) | (f & 0xff000000u));
        for (size_t i = 0; i < O.ovf_at.size(); i++) { O.rec[O.ovf_at[i]] = 0xffff0000u | (uint32_t)(ov0 + 2 * (o + i)); }
        memcpy(X.exc.data() + ov0 + 2 * o, O.ovf.data(), O.ovf.size()); o += O.ovf_at.size();
        memcpy((uint16_t*)X.exc.data() + k, O.lane.data(), O.lane.size() * 2); memcpy(X.exc.data() + X.rec0 + k, O.rec.data(), O.rec.size() * 4); k += O.rec.size();
    }
    X.excb.push_back((uint32_t)nr);
    return true;
}
// upload of the F3 view into D (own allocations, or the arena of the caller)
static size_t fx3_al(size_t x) { return (x + 255) & ~(size_t)255; }
static size_t fx3_bytes(const FX3Host& X, const FE8& M) { return fx3_al(X.data.size() * 4) + fx3_al(X.exc.size() * 4) + fx3_al(X.excb.size() * 4) + fx3_al((size_t)M.m * 4); }
static bool fx3_upload(Model& md, FVGpu& D, const FE8& M, const FX3Host& X) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api;
    auto up = [&](CUdeviceptr& p, const void* src, size_t bytes) {
        return G.check(gpu_dalloc(a, &p, std::max<size_t>(bytes, 64)), "F3 alloc (VRAM)") && G.check(a.cuMemcpyHtoD(p, src, bytes), "F3 upload");
    };
    if (!up(D.fxdata, X.data.data(), X.data.size() * 4) || !up(D.fxexc, X.exc.data(), X.exc.size() * 4) || !up(D.fxexcb, X.excb.data(), X.excb.size() * 4)
        || !up(D.hs, M.half_step.data(), (size_t)M.m * 4)) { set_err(G.err + " while placing " + M.name); return false; }
    D.fx = true; D.fx8 = false; D.fx3 = true; D.fx3_rec0 = X.rec0; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs;
    D.fx_bytes = fx3_bytes(X, M); D.resident_bytes += D.fx_bytes; D.gpu_groups = 0;
    return true;
}
// the same view in page-locked host memory `at` (fx3_bytes(X, M) bytes, 256-byte aligned): the kernels read it over PCIe at the same
// addresses (unified addressing), for the least used experts of a card that cannot hold them all
static void fx3_place_host(FVGpu& D, const FE8& M, const FX3Host& X, uint8_t* at) {
    auto put = [&](CUdeviceptr& p, const void* src, size_t bytes) { memcpy(at, src, bytes); p = (CUdeviceptr)(uintptr_t)at; at += fx3_al(bytes); };
    put(D.fxdata, X.data.data(), X.data.size() * 4); put(D.fxexc, X.exc.data(), X.exc.size() * 4); put(D.fxexcb, X.excb.data(), X.excb.size() * 4); put(D.hs, M.half_step.data(), (size_t)M.m * 4);
    D.fx = true; D.fx8 = false; D.fx3 = true; D.fx3_rec0 = X.rec0; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs; D.fx_bytes = fx3_bytes(X, M); D.gpu_groups = 0;
}
// build + verify the F3 view of matrix i: out = [bytes, weights, records, overflow entries, bits per weight, seconds]; 1 = not eligible
FM_API int fm_fx3_stats(void* mp, int i, double* out) {
    Model& md = *(Model*)mp; if (i < 0 || i >= (int)md.mats.size()) { set_err("bad matrix"); return -1; }
    const FE8& M = *md.mats[i]; if (!fx3_eligible(M)) return 1;
    const double t0 = now_s(); FX3Host X; if (!fx3_build(md, M, X)) return -1;
    const double by = (double)fx3_bytes(X, M), nw = (double)M.m * M.n;
    out[0] = by; out[1] = nw; out[2] = (double)X.n_rec; out[3] = (double)X.n_ovf; out[4] = by * 8 / nw; out[5] = now_s() - t0; return 0;
}
