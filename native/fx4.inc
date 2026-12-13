// fx4.inc -- included by formic_core.cpp after gpu_graph.inc. R0 v3 F1X4 view: the SAME E8 codes U of F1 re-laid out at
// fixed width (~4.5 bits per weight) for the GPU kernel fx (cuda_backend.inc), built at placement time from the verified
// FV2 view (lossless: every row decoded back and compared to the FV2 codes before upload). Weights and accumulation order
// are those of the fk kernel, so results are bit-identical to FV2 (and to the CPU graph in the FFMA contract).
// Selection (FORMIC_F1X4): "auto" = convert the matrices that fit in the VRAM left over once everything is resident
// (mode gpu), MLP first; "all" = every eligible matrix (must fit); "only:<substring>" = matching matrices (tests, any mode).

struct FXHost { std::vector<uint32_t> data, exc, excb; int npairs = 0, nseg = 1, sbk = 0; uint64_t n_exc = 0; };

static bool fx_eligible(const FE8& M) {
    return M.fv && M.m % 8 == 0 && M.n % 64 == 0 && M.name.rfind("mtp.", 0) != 0 && M.name.rfind("visual.", 0) != 0 && M.name != "embed_tokens";
}
static uint64_t fx_main_bytes(const FE8& M) { return (uint64_t)((M.m + 31) / 32) * (M.n / 64) * 9 * 32 * 4; }
// estimate used for the placement (exceptions counted at 1 % of the 32-column halves)
static uint64_t fx_est_bytes(const FE8& M) {
    const FV& F = *M.fv; const uint64_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1;
    return fx_main_bytes(M) + (uint64_t)M.m * 4 + (uint64_t)M.m * nseg * 4 + (uint64_t)M.m * (M.n / 32) * 32 / 100;
}

static bool fx_build(Model& md, const FE8& M, FXHost& X) {
    const FV& F = *M.fv; const uint32_t n = M.n, m = M.m, nb = n / 8, ntiles = (m + 31) / 32, npairs = n / 64;
    X.npairs = (int)npairs;
    X.nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? (int)F.nseg : 1;           // same segmentation as the fk job of this matrix
    X.sbk = X.nseg > 1 ? (int)F.seg_blocks : (int)nb;
    X.data.assign((size_t)ntiles * npairs * 9 * 32, 0u);
    std::vector<std::vector<int8_t>> exc_rows(m);                        // per row: escaped halves, 32 int8 each
    std::vector<std::vector<uint32_t>> exc_half(m);                      // per row: index of each escaped half
    std::atomic<int> bad{ 0 };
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
                    if (vmax - vmin <= 15 && vmin >= -128 && vmin <= 127) {
                        meta |= (uint32_t)(uint8_t)(int8_t)vmin << (8 * h);
                        for (int b = 0; b < 4; b++) {
                            uint32_t code = 0; for (int i = 0; i < 8; i++) code |= (uint32_t)(v[8 * b + i] - vmin) << (4 * i);
                            X.data[(((size_t)t * npairs + p) * 9 + 4 * h + b) * 32 + lane] = code;
                        }
                    } else {
                        if (vmin < -128 || vmax > 127) { bad = 3; return; }       // value outside int8: matrix not eligible
                        meta |= 1u << (24 + h);
                        for (int k = 0; k < 32; k++) exc_rows[row].push_back((int8_t)v[k]);
                        exc_half[row].push_back(2 * p + h);
                    }
                }
                X.data[(((size_t)t * npairs + p) * 9 + 8) * 32 + lane] = meta;
            }
            // verification: decode the row back from the F1X4 layout (mirror of the GPU decoding) and compare with FV2
            size_t e = 0;
            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t p = j / 8, w = j % 8, h = w / 4;
                const uint32_t meta = X.data[(((size_t)t * npairs + p) * 9 + 8) * 32 + lane];
                const int c = (meta >> (16 + w)) & 1;
                const bool esc = (meta >> (24 + h)) & 1;
                for (int i = 0; i < 8; i++) {
                    int vi;
                    if (!esc) vi = (int)(int8_t)((meta >> (8 * h)) & 255) + (int)((X.data[(((size_t)t * npairs + p) * 9 + w) * 32 + lane] >> (4 * i)) & 15);
                    else vi = exc_rows[row][32 * e + (w & 3) * 8 + i];
                    if (2 * vi + c != u[8 * j + i]) { bad = 4; return; }
                }
                if (esc && (w & 3) == 3) e++;
            }
        }
    });
    if (bad) { set_err("F1X4 build failed for " + M.name + " (code " + std::to_string(bad.load()) + ")"); return false; }
    // exceptions: rows concatenated; excb[row * nseg + s] = index of the first escaped half not before segment s's start
    std::vector<uint64_t> off(m + 1, 0);
    for (uint32_t r = 0; r < m; r++) off[r + 1] = off[r] + exc_half[r].size();
    X.n_exc = off[m];
    X.exc.assign((size_t)X.n_exc * 8 + 8, 0u);
    for (uint32_t r = 0; r < m; r++) if (!exc_rows[r].empty()) memcpy((uint8_t*)X.exc.data() + off[r] * 32, exc_rows[r].data(), exc_rows[r].size());
    X.excb.assign((size_t)m * X.nseg, 0u);
    for (uint32_t r = 0; r < m; r++)
        for (int s = 0; s < X.nseg; s++) {
            const uint32_t half0 = (uint32_t)(s * X.sbk) / 4;                 // half containing the segment's first block
            const auto& hv = exc_half[r];
            X.excb[(size_t)r * X.nseg + s] = (uint32_t)(off[r] + (std::lower_bound(hv.begin(), hv.end(), half0) - hv.begin()));
        }
    if (off[m] > 0xffffffffull / 8) { set_err("F1X4: too many exceptions in " + M.name); return false; }
    return true;
}

// ---- R0 v3 / 3090 (A8): FX8 view of the MTP block (drafts only). Same tiles / pairs / segments / exception index as
// F1X4, codes at 8 bits with an int16 base per 32-column half (layout: kernel fx8 in cuda_backend.inc); a half whose
// range exceeds 255 is stored as 32 int16 values. Built from the verified FV2 view, every row decoded back and compared.
static bool fx8_eligible(const FE8& M) { return M.fv && M.m % 8 == 0 && M.n % 64 == 0 && M.name.rfind("mtp.", 0) == 0; }
static uint64_t fx8_est_bytes(const FE8& M) {
    const FV& F = *M.fv; const uint64_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1;
    return (uint64_t)((M.m + 31) / 32) * (M.n / 64) * 18 * 32 * 4 + (uint64_t)M.m * 4 + (uint64_t)M.m * nseg * 4 + (uint64_t)M.m * (M.n / 32) * 64 / 100;
}
static bool fx8_build(Model& md, const FE8& M, FXHost& X) {
    const FV& F = *M.fv; const uint32_t n = M.n, m = M.m, nb = n / 8, ntiles = (m + 31) / 32, npairs = n / 64;
    X.npairs = (int)npairs;
    X.nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? (int)F.nseg : 1;
    X.sbk = X.nseg > 1 ? (int)F.seg_blocks : (int)nb;
    X.data.assign((size_t)ntiles * npairs * 18 * 32, 0u);
    std::vector<std::vector<int16_t>> exc_rows(m);
    std::vector<std::vector<uint32_t>> exc_half(m);
    std::atomic<int> bad{ 0 };
    auto W = [&](size_t t, size_t p, size_t word, int lane) -> uint32_t& { return X.data[((t * npairs + p) * 18 + word) * 32 + lane]; };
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
                uint32_t meta0 = 0, meta1 = 0;
                for (int h = 0; h < 2; h++) {
                    int v[32]; int vmin = INT32_MAX, vmax = INT32_MIN;
                    for (int b = 0; b < 4; b++) {
                        const uint32_t blk = 8 * p + 4 * h + b; const int32_t* uu = u + 8 * blk; const int c = uu[0] & 1;
                        meta1 |= (uint32_t)c << (4 * h + b);
                        for (int i = 0; i < 8; i++) {
                            if ((uu[i] & 1) != c) { bad = 2; return; }          // not a doubled-E8 point
                            const int vi = (uu[i] - c) / 2; v[8 * b + i] = vi; vmin = std::min(vmin, vi); vmax = std::max(vmax, vi);
                        }
                    }
                    if (vmin < -32768 || vmax > 32767) { bad = 3; return; }    // outside int16: not representable
                    if (vmax - vmin <= 255) {
                        meta0 |= (uint32_t)(uint16_t)(int16_t)vmin << (16 * h);
                        for (int b = 0; b < 4; b++)
                            for (int half = 0; half < 2; half++) {
                                uint32_t code = 0; for (int i = 0; i < 4; i++) code |= (uint32_t)(v[8 * b + 4 * half + i] - vmin) << (8 * i);
                                W(t, p, 2 * (4 * h + b) + half, lane) = code;
                            }
                    } else {
                        meta1 |= 1u << (8 + h);
                        for (int k = 0; k < 32; k++) exc_rows[row].push_back((int16_t)v[k]);
                        exc_half[row].push_back(2 * p + h);
                    }
                }
                W(t, p, 16, lane) = meta0; W(t, p, 17, lane) = meta1;
            }
            // verification: decode the row back from the FX8 layout (mirror of the GPU decoding) and compare with FV2
            size_t e = 0;
            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t p = j / 8, w = j % 8, h = w / 4;
                const uint32_t meta0 = W(t, p, 16, lane), meta1 = W(t, p, 17, lane);
                const int c = (meta1 >> w) & 1;
                const bool esc = (meta1 >> (8 + h)) & 1;
                for (int i = 0; i < 8; i++) {
                    int vi;
                    if (!esc) vi = (int)(int16_t)((meta0 >> (16 * h)) & 0xffffu) + (int)((W(t, p, 2 * w + i / 4, lane) >> (8 * (i % 4))) & 255);
                    else vi = exc_rows[row][32 * e + (w & 3) * 8 + i];
                    if (2 * vi + c != u[8 * j + i]) { bad = 4; return; }
                }
                if (esc && (w & 3) == 3) e++;
            }
        }
    });
    if (bad) { set_err("FX8 build failed for " + M.name + " (code " + std::to_string(bad.load()) + ")"); return false; }
    std::vector<uint64_t> off(m + 1, 0);
    for (uint32_t r = 0; r < m; r++) off[r + 1] = off[r] + exc_half[r].size();
    X.n_exc = off[m];
    X.exc.assign((size_t)X.n_exc * 16 + 16, 0u);
    for (uint32_t r = 0; r < m; r++) if (!exc_rows[r].empty()) memcpy((uint8_t*)X.exc.data() + off[r] * 64, exc_rows[r].data(), exc_rows[r].size() * 2);
    X.excb.assign((size_t)m * X.nseg, 0u);
    for (uint32_t r = 0; r < m; r++)
        for (int s = 0; s < X.nseg; s++) {
            const uint32_t half0 = (uint32_t)(s * X.sbk) / 4;
            const auto& hv = exc_half[r];
            X.excb[(size_t)r * X.nseg + s] = (uint32_t)(off[r] + (std::lower_bound(hv.begin(), hv.end(), half0) - hv.begin()));
        }
    if (off[m] > 0xffffffffull / 16) { set_err("FX8: too many exceptions in " + M.name); return false; }
    return true;
}

// upload the F1X4 view of M into D (plus the half steps); D.fx = true. w8: FX8 view (MTP block), D.fx8 = true
// ---- W8 (moteur final): F1X4 / FX8 views written once into the execution cache (<cache>/fx1/<matrix>.fx4|.fx8), read back at
// the next launches instead of being rebuilt. A file is used only if its header matches the matrix (shape, segmentation) and the
// CRC32 of the FV2 view it was built from (the whole mapped file), and its payload CRC32 is right; else the view is rebuilt
// (and verified row by row) as before. Opt-in until the start-up gain is measured on the target card: FORMIC_FX_CACHE=1.
// Criterion VU1: the views read back are byte-identical to the built ones (tools/fx_cache_test.py), hence the same logits.
static bool fx_cache_on() { static const bool on = [] { const char* e = getenv("FORMIC_FX_CACHE"); return e && std::string(e) == "1"; }(); return on; }
static std::string fx_cache_file(const Model& md, const FE8& M, bool w8) {
    std::string n = M.name; for (char& ch : n) if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
    return join_path(join_path(md.cache, "fx1"), n + (w8 ? ".fx8" : ".fx4"));
}
struct FXFileHdr { char magic[8]; uint32_t w8, m, n, nseg, sbk, npairs; uint64_t n_data, n_exc, n_excb, n_excs; uint32_t src_crc, pay_crc; };
static uint32_t fx_src_crc(const FE8& M) { return M.fv ? crc32_buf(M.fv->file.data, M.fv->file.size) : 0; }
static bool fx_cache_load(const Model& md, const FE8& M, bool w8, FXHost& X) {
    MappedFile f; if (!f.open(fx_cache_file(md, M, w8)) || f.size < sizeof(FXFileHdr)) return false;
    FXFileHdr h; memcpy(&h, f.data, sizeof h);
    const FV& F = *M.fv; const uint32_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1, sbk = nseg > 1 ? F.seg_blocks : M.n / 8;
    if (memcmp(h.magic, "FMFX0001", 8) || h.w8 != (uint32_t)w8 || h.m != M.m || h.n != M.n || h.nseg != nseg || h.sbk != sbk
        || h.npairs != M.n / 64) return false;                          // segmentation = that of the current fk job of the matrix
    const uint64_t pay = (h.n_data + h.n_exc + h.n_excb) * 4;
    if (sizeof h + pay != f.size || h.src_crc != fx_src_crc(M) || h.pay_crc != crc32_buf(f.data + sizeof h, pay)) return false;
    const uint32_t* q = (const uint32_t*)(f.data + sizeof h);
    X.data.assign(q, q + h.n_data); q += h.n_data; X.exc.assign(q, q + h.n_exc); q += h.n_exc; X.excb.assign(q, q + h.n_excb);
    X.nseg = (int)h.nseg; X.sbk = (int)h.sbk; X.npairs = (int)h.npairs; X.n_exc = h.n_excs;
    return true;
}
static void fx_cache_save(const Model& md, const FE8& M, bool w8, const FXHost& X) {
    FXFileHdr h{}; memcpy(h.magic, "FMFX0001", 8); h.w8 = w8; h.m = M.m; h.n = M.n; h.nseg = (uint32_t)X.nseg; h.sbk = (uint32_t)X.sbk;
    h.npairs = (uint32_t)X.npairs; h.n_data = X.data.size(); h.n_exc = X.exc.size(); h.n_excb = X.excb.size(); h.n_excs = X.n_exc;
    h.src_crc = fx_src_crc(M);
    uint32_t c = crc32_buf((const uint8_t*)X.data.data(), X.data.size() * 4);
    c = crc32_buf((const uint8_t*)X.exc.data(), X.exc.size() * 4, c); h.pay_crc = crc32_buf((const uint8_t*)X.excb.data(), X.excb.size() * 4, c);
    const std::string dir = join_path(md.cache, "fx1"), path = fx_cache_file(md, M, w8), tmp = path + ".tmp";
#ifdef _WIN32
    CreateDirectoryA(dir.c_str(), nullptr);
#else
    mkdir(dir.c_str(), 0755);
#endif
    FILE* fp = fopen(tmp.c_str(), "wb"); if (!fp) return;
    bool ok = fwrite(&h, sizeof h, 1, fp) == 1 && fwrite(X.data.data(), 4, X.data.size(), fp) == X.data.size()
           && fwrite(X.exc.data(), 4, X.exc.size(), fp) == X.exc.size() && fwrite(X.excb.data(), 4, X.excb.size(), fp) == X.excb.size();
    ok = fclose(fp) == 0 && ok;
    if (ok) { std::remove(path.c_str()); ok = std::rename(tmp.c_str(), path.c_str()) == 0; }
    if (!ok) std::remove(tmp.c_str());
}
static uint64_t g_fx_cache_hits = 0, g_fx_cache_builds = 0, g_fx_cache_checked = 0, g_fx_cache_diff = 0;
// out: hits, builds, views checked against a rebuild (FORMIC_FX_CACHE_VERIFY=1, test VU1), views that differed
FM_API int fm_fx_cache_stats(double* out) {
    out[0] = (double)g_fx_cache_hits; out[1] = (double)g_fx_cache_builds; out[2] = (double)g_fx_cache_checked; out[3] = (double)g_fx_cache_diff; return 4;
}

static bool fx_upload(Model& md, FVGpu& D, const FE8& M, bool w8 = false) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api;
    FXHost X;
    if (fx_cache_on() && fx_cache_load(md, M, w8, X)) {
        g_fx_cache_hits++;
        const char* ve = getenv("FORMIC_FX_CACHE_VERIFY");
        if (ve && std::string(ve) == "1") {                              // VU1: the view read back == the view rebuilt from FV2
            FXHost B; if (!(w8 ? fx8_build(md, M, B) : fx_build(md, M, B))) return false;
            g_fx_cache_checked++;
            if (B.data != X.data || B.exc != X.exc || B.excb != X.excb || B.nseg != X.nseg || B.sbk != X.sbk || B.npairs != X.npairs
                || B.n_exc != X.n_exc) { g_fx_cache_diff++; X = std::move(B); }
        }
    } else {
        if (!(w8 ? fx8_build(md, M, X) : fx_build(md, M, X))) return false;
        g_fx_cache_builds++;
        if (fx_cache_on()) fx_cache_save(md, M, w8, X);
    }
    auto up = [&](CUdeviceptr& p, const void* src, size_t bytes) {
        return G.check(a.cuMemAlloc(&p, std::max<size_t>(bytes, 64)), "F1X4 alloc (VRAM)") && G.check(a.cuMemcpyHtoD(p, src, bytes), "F1X4 upload");
    };
    if (!up(D.fxdata, X.data.data(), X.data.size() * 4) || !up(D.fxexc, X.exc.data(), X.exc.size() * 4) || !up(D.fxexcb, X.excb.data(), X.excb.size() * 4)
        || !up(D.hs, M.half_step.data(), (size_t)M.m * 4)) { set_err(G.err + " while placing " + M.name); return false; }
    D.fx = true; D.fx8 = w8; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs;
    D.fx_bytes = (X.data.size() + X.exc.size() + X.excb.size()) * 4 + (uint64_t)M.m * 4;
    D.resident_bytes += D.fx_bytes; D.gpu_groups = 0;
    return true;
}

// class priority for "auto": the MTP block, then the big MLP matrices, GDN / attention projections, lm_head, small ones last.
// Session 8 candidate, OFF until measured: FORMIC_LMHEAD_FIRST=1 puts the lm_head right after the MTP block. On an RTX 3080 Ti
// 12 GB (only ~3.4 GB of F1X4 fit) a pass runs the lm_head once per draft step (~5) plus once for the verification, against once
// for any other matrix, and in FV2 it cost 29 ms of a 156 ms pass: it may be the best use of the first F1X4 bytes (+0.27 GB).
// Placement only: F1X4 and FV2 give identical bits. NOT measured on a card yet.
static int fx_priority(const std::string& n) {
    if (n.rfind("mtp.", 0) == 0) return -1;            // A8: the MTP block runs at every draft step (FX8), first
    static const bool first = [] { const char* e = getenv("FORMIC_LMHEAD_FIRST"); return e && std::string(e) == "1"; }();
    if (first && n.find("lm_head") != std::string::npos) return 0;
    static const char* order_new[] = { "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "in_proj_qkv", "in_proj_z", "linear_attn.out_proj",
                                       "q_proj", "o_proj", "lm_head", "k_proj", "v_proj", "in_proj_a", "in_proj_b" };
    static const char* const* order = order_new;
    for (int i = 0; i < 13; i++) if (n.find(order[i]) != std::string::npos) return i + 1;
    return 99;
}
