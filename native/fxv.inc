// fxv.inc -- included by formic_core.cpp after fx4.inc. F1XV view (plan docs/PLAN_PORTAGE_MAC.md, criteria addendum H5):
// the SAME E8 codes U of F1 as FV2 / F1X4, at 3 or 4 bits per value chosen per 32-column half, for bandwidth-bound GPUs
// (Apple Silicon first). Lossless: built from the verified FV2 view, every row decoded back and compared before use.
//
// Layout (same tiles of 32 rows and pairs of 64 columns as F1X4, lane = row of the tile; word index w, lane l):
//   data[((t * npairs + p) * 7 + w) * 32 + l]
//   w = 3h + 0, 3h + 1 : plane A of half h (h = 0, 1): bits 0-1 of value k at word 3h + k / 16, shift 2 * (k % 16)
//   w = 3h + 2         : plane B of half h: bit 2 of value k at bit k
//   w = 6              : meta: bits 0-7 vmin of half 0 (int8), 8-15 vmin of half 1, 16-23 coset bit of the 8 blocks,
//                        24-25 "wide" flag of halves 0 / 1, 26-27 "escape" flag of halves 0 / 1
//   value v = (U - c) / 2 with c the coset bit of its 8-block (U = 2 v + c, doubled-E8 point)
//   normal half : v = vmin + A + 4 B                        (range <= 7, i.e. 3 bits)
//   wide half   : v = vmin + A + 4 B + 8 W, W = bit k of the next word of the row's wide stream   (range <= 15)
//   escape half : v = 32 int8 of the row's escape stream (range > 15); planes A / B unused (zero)
//   wide[] / exc[]: per row, in column order, rows concatenated; wb / eb[row * nseg + s] = index of the first wide /
//   escaped half not before segment s's first block (same segmentation as the fk / fx job of the matrix).
// Size: 7 words per 64 weights = 3.5 bpw + 0.5 bpw on wide halves + 4 bpw on escaped halves + indexes + half steps.
// No GPU kernel reads it yet (Metal kernel: plan J2.1); fm_fxv_stats builds and verifies it and reports its real size.

struct FXVHost { std::vector<uint32_t> data, wide, exc, wb, eb; int npairs = 0, nseg = 1, sbk = 0; uint64_t n_halves = 0, n_wide = 0, n_exc = 0; };

static bool fxv_eligible(const FE8& M) { return M.fv && M.m % 8 == 0 && M.n % 64 == 0; }

static bool fxv_build(Model& md, const FE8& M, FXVHost& X) {
    const FV& F = *M.fv; const uint32_t n = M.n, m = M.m, nb = n / 8, ntiles = (m + 31) / 32, npairs = n / 64;
    X.npairs = (int)npairs;
    X.nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? (int)F.nseg : 1;
    X.sbk = X.nseg > 1 ? (int)F.seg_blocks : (int)nb;
    X.data.assign((size_t)ntiles * npairs * 7 * 32, 0u);
    std::vector<std::vector<uint32_t>> wide_rows(m), wide_half(m), exc_half(m);
    std::vector<std::vector<int8_t>> exc_rows(m);
    std::atomic<int> bad{ 0 };
    auto W = [&](size_t t, size_t p, size_t w, int lane) -> uint32_t& { return X.data[((t * npairs + p) * 7 + w) * 32 + lane]; };
    md.pool->run((int)ntiles, [&](int t, int) {
        std::vector<int32_t> U((size_t)32 * n, 0);
        for (int q = 0; q < 4; q++) {
            const uint32_t g = 4 * t + q; if (8 * g >= m) break;
            FV8 L; fv8_init(L, F, M, 8 * g);
            auto sink = [&](uint32_t j, const __m256*, const __m256i* u) {
                alignas(32) int32_t v[8];
                for (int i = 0; i < 8; i++) { _mm256_store_si256((__m256i*)v, u[i]); for (int l = 0; l < 8; l++) U[(size_t)(8 * q + l) * n + 8 * j + i] = v[l]; }
            };
            for (uint32_t j = 0; j < nb; j++) { fv8_prefetch(L); fv8_block(L, F, j, sink); }
            if (!fv8_end_ok(L)) { bad = 1; return; }
        }
        for (int lane = 0; lane < 32; lane++) {
            const uint32_t row = 32 * t + lane; if (row >= m) break;
            const int32_t* u = U.data() + (size_t)lane * n;
            for (uint32_t p = 0; p < npairs; p++) {
                uint32_t meta = 0;
                for (int h = 0; h < 2; h++) {
                    int v[32]; int vmin = INT32_MAX, vmax = INT32_MIN;
                    for (int b = 0; b < 4; b++) {
                        const uint32_t blk = 8 * p + 4 * h + b; const int32_t* uu = u + 8 * blk; const int c = uu[0] & 1;
                        meta |= (uint32_t)c << (16 + 4 * h + b);
                        for (int i = 0; i < 8; i++) {
                            if ((uu[i] & 1) != c) { bad = 2; return; }          // not a doubled-E8 point
                            const int vi = (uu[i] - c) / 2; v[8 * b + i] = vi; vmin = std::min(vmin, vi); vmax = std::max(vmax, vi);
                        }
                    }
                    const bool fits8 = vmin >= -128 && vmin <= 127;
                    if (fits8 && vmax - vmin <= 15) {
                        meta |= (uint32_t)(uint8_t)(int8_t)vmin << (8 * h);
                        uint32_t a0 = 0, a1 = 0, pb = 0, pw = 0;
                        for (int k = 0; k < 32; k++) {
                            const uint32_t d = (uint32_t)(v[k] - vmin);
                            if (k < 16) a0 |= (d & 3u) << (2 * k); else a1 |= (d & 3u) << (2 * (k - 16));
                            pb |= ((d >> 2) & 1u) << k; pw |= ((d >> 3) & 1u) << k;
                        }
                        W(t, p, 3 * h, lane) = a0; W(t, p, 3 * h + 1, lane) = a1; W(t, p, 3 * h + 2, lane) = pb;
                        if (vmax - vmin > 7) { meta |= 1u << (24 + h); wide_rows[row].push_back(pw); wide_half[row].push_back(2 * p + h); }
                    } else {
                        if (vmin < -128 || vmax > 127) { bad = 3; return; }       // value outside int8: matrix not eligible
                        meta |= 1u << (26 + h);
                        for (int k = 0; k < 32; k++) exc_rows[row].push_back((int8_t)v[k]);
                        exc_half[row].push_back(2 * p + h);
                    }
                }
                W(t, p, 6, lane) = meta;
            }
            // verification: decode the row back from the F1XV layout (mirror of the future GPU decoding), compare with FV2
            size_t e = 0, wi = 0;
            for (uint32_t p = 0; p < npairs; p++) {
                const uint32_t meta = W(t, p, 6, lane);
                for (int h = 0; h < 2; h++) {
                    const bool esc = (meta >> (26 + h)) & 1, wide = (meta >> (24 + h)) & 1;
                    const int vmin = (int)(int8_t)((meta >> (8 * h)) & 255);
                    const uint32_t a0 = W(t, p, 3 * h, lane), a1 = W(t, p, 3 * h + 1, lane), pb = W(t, p, 3 * h + 2, lane);
                    const uint32_t pw = wide ? wide_rows[row][wi] : 0u;
                    for (int k = 0; k < 32; k++) {
                        const int b = k / 8, j = 8 * p + 4 * h + b, c = (meta >> (16 + 4 * h + b)) & 1;
                        int vi;
                        if (esc) vi = exc_rows[row][32 * e + k];
                        else {
                            const uint32_t a = k < 16 ? (a0 >> (2 * k)) & 3u : (a1 >> (2 * (k - 16))) & 3u;
                            vi = vmin + (int)(a | (((pb >> k) & 1u) << 2) | (((pw >> k) & 1u) << 3));
                        }
                        if (2 * vi + c != u[(size_t)8 * j + (k % 8)]) { bad = 4; return; }
                    }
                    if (esc) e++;
                    if (wide) wi++;
                }
            }
        }
    });
    if (bad) { set_err("F1XV build failed for " + M.name + " (code " + std::to_string(bad.load()) + ")"); return false; }
    std::vector<uint64_t> wo(m + 1, 0), eo(m + 1, 0);
    for (uint32_t r = 0; r < m; r++) { wo[r + 1] = wo[r] + wide_half[r].size(); eo[r + 1] = eo[r] + exc_half[r].size(); }
    X.n_wide = wo[m]; X.n_exc = eo[m]; X.n_halves = (uint64_t)m * npairs * 2;
    X.wide.assign((size_t)X.n_wide + 1, 0u);
    for (uint32_t r = 0; r < m; r++) if (!wide_rows[r].empty()) memcpy(X.wide.data() + wo[r], wide_rows[r].data(), wide_rows[r].size() * 4);
    X.exc.assign((size_t)X.n_exc * 8 + 8, 0u);
    for (uint32_t r = 0; r < m; r++) if (!exc_rows[r].empty()) memcpy((uint8_t*)X.exc.data() + eo[r] * 32, exc_rows[r].data(), exc_rows[r].size());
    X.wb.assign((size_t)m * X.nseg, 0u); X.eb.assign((size_t)m * X.nseg, 0u);
    for (uint32_t r = 0; r < m; r++)
        for (int s = 0; s < X.nseg; s++) {
            const uint32_t half0 = (uint32_t)(s * X.sbk) / 4;
            X.wb[(size_t)r * X.nseg + s] = (uint32_t)(wo[r] + (std::lower_bound(wide_half[r].begin(), wide_half[r].end(), half0) - wide_half[r].begin()));
            X.eb[(size_t)r * X.nseg + s] = (uint32_t)(eo[r] + (std::lower_bound(exc_half[r].begin(), exc_half[r].end(), half0) - exc_half[r].begin()));
        }
    if (wo[m] > 0xffffffffull || eo[m] > 0xffffffffull / 8) { set_err("F1XV: too many wide / escaped halves in " + M.name); return false; }
    return true;
}

// build + verify the F1XV view of matrix i (host memory only, freed on return) and report its real size.
// out: [0] data bytes, [1] wide-stream bytes, [2] escape bytes, [3] index bytes (wb + eb), [4] half steps,
//      [5] total bytes, [6] weights, [7] halves, [8] wide halves, [9] escaped halves, [10] bits per weight,
//      [11] F1X4 total bytes of the same matrix (estimate of fx_est_bytes, for comparison), [12] FV2 data bytes
// returns 0 = built and verified, 1 = not eligible (no FV2 view or shape), -1 = error (fm_last_error)
FM_API int fm_fxv_stats(void* mp, int i, double* out) {
    Model& md = *(Model*)mp; if (i < 0 || i >= (int)md.mats.size()) { set_err("bad matrix"); return -1; }
    const FE8& M = *md.mats[i];
    if (!fxv_eligible(M)) return 1;
    FXVHost X; if (!fxv_build(md, M, X)) return -1;
    const double data = (double)X.data.size() * 4, wide = (double)X.n_wide * 4, exc = (double)X.n_exc * 32,
                 idx = (double)(X.wb.size() + X.eb.size()) * 4, hs = (double)M.m * 4;
    const double tot = data + wide + exc + idx + hs, nw = (double)M.m * M.n;
    out[0] = data; out[1] = wide; out[2] = exc; out[3] = idx; out[4] = hs; out[5] = tot; out[6] = nw;
    out[7] = (double)X.n_halves; out[8] = (double)X.n_wide; out[9] = (double)X.n_exc; out[10] = tot * 8.0 / nw;
    out[11] = 0;
    if (fx_eligible(M)) {                         // real F1X4 size of the same matrix (same accounting as fx_upload)
        FXHost Y; if (!fx_build(md, M, Y)) return -1;
        out[11] = (double)(Y.data.size() + Y.exc.size() + Y.excb.size()) * 4 + (double)M.m * 4;
    }
    out[12] = (double)M.fv->h.data_len;
    return 0;
}
