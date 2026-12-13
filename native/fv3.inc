// fv3.inc -- included by formic_core.cpp. FV3 lossless execution view (R0 v3, GPU decode-oriented).
//
// The SAME symbols as FV2 (coset c; v_i = (u_i - c) >> 1, i < 7, table 1 + c; k = v_7 >> 1, table 3 + 2c + parity; escape
// symbol + raw int32 for out-of-window values), with the SAME 12-bit normalised frequencies, re-encoded as one PRIVATE tANS
// stream per row (no shared renormalisation stream, no warp vote):
//   * tables 1, 2 (6 of the 8 coordinate symbols): FSE (zstd) state spread -> full 4096-entry decode table
//     entry = sym | nb << 8 | base << 12 ; next state = base + next nb bits
//   * tables 0 (coset) and 3..6 (last coordinate): contiguous spread -> rank = state - cum[sym], y = f + rank,
//     nb = 12 - floor(log2 y), base = (y << nb) - 4096 (compact decoder: symbol byte table + f | cum per symbol)
// Bits are read LSB-first from 32-bit words. Row record (word aligned): u32 header = initial state | nraw << 16,
// int32 raw[nraw], u32 words[]. Every row ends in state 0 (= the encoder's initial state): integrity check.
// Derived, deletable, verified row by row against the FV2 view (itself verified against the canonical FE8 decoder).
static inline bool t3_contig(int t) { return t == 0 || t >= 3; }
static inline uint32_t t3_flog2(uint32_t y) { uint32_t r = 0; while (y >> (r + 1)) r++; return r; }
// build decode tables (and per-symbol state lists for the encoder) from frequencies
static void t3_build(FV3& F, int t, std::vector<std::vector<uint16_t>>* enc) {
    const uint32_t ns = F.nsym[t]; std::vector<uint32_t> spread(T3_L);
    if (t3_contig(t)) { uint32_t p = 0; for (uint32_t s = 0; s < ns; s++) for (uint32_t k = 0; k < F.freq[t][s]; k++) spread[p++] = s; }
    else {
        const uint32_t step = (T3_L >> 1) + (T3_L >> 3) + 3, mask = T3_L - 1; uint32_t pos = 0;
        for (uint32_t s = 0; s < ns; s++) for (uint32_t k = 0; k < F.freq[t][s]; k++) { spread[pos] = s; pos = (pos + step) & mask; }
    }
    F.dec[t].assign(T3_L, 0); F.csym[t].assign(T3_L, 0);
    std::vector<uint32_t> rank(ns, 0);
    if (enc) { enc->assign(ns, {}); }
    for (uint32_t st = 0; st < T3_L; st++) {
        const uint32_t s = spread[st], y = F.freq[t][s] + rank[s]++;
        const uint32_t nb = T3_R - t3_flog2(y), base = (y << nb) - T3_L;
        F.dec[t][st] = s | (nb << 8) | (base << 12); F.csym[t][st] = (uint8_t)s;
        if (enc) (*enc)[s].push_back((uint16_t)st);
    }
}
// frequencies of the 7 tables from an attached FV2 view
static void t3_from_fv2(FV3& F, const FV& V) {
    for (int t = 0; t < 7; t++) {
        F.lo[t] = V.lo[t]; F.esc[t] = V.esc[t]; F.nsym[t] = V.esc[t] + 1;
        F.freq[t].assign(F.nsym[t], 0); F.cum[t].assign(F.nsym[t] + 1, 0);
        for (uint32_t s = 0; s < T3_L; s++) F.freq[t][V.slot[(size_t)t * 4096 + s] & 255]++;
        for (uint32_t s = 0; s < F.nsym[t]; s++) F.cum[t][s + 1] = F.cum[t][s] + F.freq[t][s];
    }
}

// CPU scalar decoder of one FV3 row -> codes u[n]; returns false on an integrity failure
struct T3Bits { const uint32_t* wp; uint64_t buf; uint32_t cnt; };
static inline uint32_t t3_read(T3Bits& B, uint32_t nb) {
    if (B.cnt < 32) { B.buf |= (uint64_t)(*B.wp++) << B.cnt; B.cnt += 32; }
    const uint32_t v = (uint32_t)(B.buf & ((1ull << nb) - 1)); B.buf >>= nb; B.cnt -= nb; return v;
}
static bool fv3_decode_row(const FV3& F, uint32_t row, uint32_t n, int32_t* u) {
    const uint32_t* p = F.data + F.rowoff[row]; const uint32_t hdr = p[0], nraw = hdr >> 16;
    uint32_t st = hdr & 0xFFFF; const int32_t* raw = (const int32_t*)(p + 1); uint32_t ri = 0;
    T3Bits B{ p + 1 + nraw, 0, 0 };
    auto step = [&](int t) -> uint32_t { const uint32_t e = F.dec[t][st]; st = (e >> 12) + t3_read(B, (e >> 8) & 15); return e & 255; };
    auto value = [&](int t, uint32_t s) -> int64_t { if (s < F.esc[t]) return (int64_t)F.lo[t] + s; return ri < nraw ? raw[ri++] : (ri++, 0); };
    for (uint32_t j = 0; j < n / 8; j++) {
        const int c = (int)step(0) & 1; int64_t vs = 0;
        for (int q = 0; q < 7; q++) { const int64_t v = value(1 + c, step(1 + c)); vs += v; u[8 * j + q] = (int32_t)(2 * v + c); }
        const int pp = (int)(vs & 1), tk = 3 + 2 * c + pp; const int64_t k = value(tk, step(tk));
        u[8 * j + 7] = (int32_t)(2 * (2 * k + pp) + c);
    }
    return st == 0 && ri == nraw && (B.wp - p) <= (int64_t)(F.rowoff[row + 1] - F.rowoff[row]) + 1;
}

// build <path> from the attached FV2 view of matrix i (rows decoded by the AVX2 FV2 decoder, encoded in parallel)
FM_API int64_t fm_fv3_build(void* mp, int i, const char* path_c) {
    Model& md = *(Model*)mp; FE8& M = *md.mats[i]; std::string path = path_c;
    if (!M.fv) { set_err("FV3 needs the verified FV2 view of " + M.name); return -1; }
    const FV& V = *M.fv; FV3 F; t3_from_fv2(F, V);
    std::vector<std::vector<uint16_t>> enc[7];
    for (int t = 0; t < 7; t++) t3_build(F, t, &enc[t]);
    const uint32_t ng = M.m / 8, nb = M.n / 8;
    std::vector<std::vector<uint32_t>> rec(M.m);
    std::atomic<int> bad{ 0 };
    md.pool->run((int)((ng + 7) / 8), [&](int k, int) {
        std::vector<int32_t> U((size_t)8 * M.n);
        std::vector<uint32_t> syt, sys; std::vector<int32_t> raws; std::vector<std::pair<uint32_t, uint32_t>> chunks;
        for (uint32_t g = (uint32_t)k * 8; g < std::min(ng, (uint32_t)k * 8 + 8); g++) {
            FV8 A; fv8_init(A, V, M, g * 8);
            auto sink = [&](uint32_t j, const __m256*, const __m256i* uu) {
                alignas(32) int32_t tu[8][8]; for (int q = 0; q < 8; q++) _mm256_store_si256((__m256i*)tu[q], uu[q]);
                for (int l = 0; l < 8; l++) for (int q = 0; q < 8; q++) U[(size_t)l * M.n + 8 * j + q] = tu[q][l];
            };
            for (uint32_t j = 0; j < nb; j++) fv8_block(A, V, j, sink);
            if (!fv8_end_ok(A)) { bad = 1; return; }
            for (int l = 0; l < 8; l++) {
                const int32_t* u = U.data() + (size_t)l * M.n; syt.clear(); sys.clear(); raws.clear(); chunks.clear();
                auto put = [&](int t, int64_t v) {
                    const int64_t s = v - F.lo[t];
                    if (s >= 0 && s < (int64_t)F.esc[t]) { syt.push_back(t); sys.push_back((uint32_t)s); }
                    else { syt.push_back(t); sys.push_back(F.esc[t]); raws.push_back((int32_t)v); }
                };
                for (uint32_t j = 0; j < nb; j++) {
                    const int32_t* q8 = u + 8 * j; const int c = q8[0] & 1; int64_t vs = 0;
                    syt.push_back(0); sys.push_back((uint32_t)c);
                    for (int q = 0; q < 7; q++) { const int64_t v = ((int64_t)q8[q] - c) >> 1; vs += v; put(1 + c, v); }
                    const int64_t v7 = ((int64_t)q8[7] - c) >> 1; const int pp = (int)(vs & 1); put(3 + 2 * c + pp, v7 >> 1);
                }
                // tANS encode in reverse: X in [L, 2L)
                uint32_t X = T3_L;
                for (size_t q = syt.size(); q-- > 0;) {
                    const uint32_t t = syt[q], s = sys[q], f = F.freq[t][s];
                    if (!f) { bad = 2; return; }
                    uint32_t nbits = 0; while ((X >> nbits) >= 2 * f) nbits++;
                    chunks.push_back({ X & ((1u << nbits) - 1), nbits });
                    X = T3_L + enc[t][s][(X >> nbits) - f];
                }
                if (raws.size() > 65535) { bad = 3; return; }
                std::vector<uint32_t>& r = rec[8 * g + l];
                r.push_back((X - T3_L) | ((uint32_t)raws.size() << 16));
                for (int32_t v : raws) r.push_back((uint32_t)v);
                uint64_t acc = 0; uint32_t na = 0;
                for (size_t q = chunks.size(); q-- > 0;) {           // forward symbol order
                    acc |= (uint64_t)chunks[q].first << na; na += chunks[q].second;
                    if (na >= 32) { r.push_back((uint32_t)acc); acc >>= 32; na -= 32; }
                }
                if (na) r.push_back((uint32_t)acc);
            }
        }
    });
    if (bad) { set_err("FV3 encoding failed in " + M.name + " (code " + std::to_string(bad.load()) + ")"); return -1; }
    // file
    FV3Hdr hd{}; memcpy(hd.magic, FV3_MAGIC, 8); hd.version = 1; hd.m = M.m; hd.n = M.n; hd.fv2_data_crc = V.h.data_crc; hd.fv2_data_len = V.h.data_len;
    std::vector<uint8_t> tabs;
    for (int t = 0; t < 7; t++) {
        uint32_t w[2] = { (uint32_t)F.lo[t], F.nsym[t] }; tabs.insert(tabs.end(), (uint8_t*)w, (uint8_t*)w + 8);
        for (uint32_t s = 0; s < F.nsym[t]; s++) { uint16_t v = (uint16_t)F.freq[t][s]; tabs.push_back(v & 255); tabs.push_back(v >> 8); }
        while (tabs.size() % 8) tabs.push_back(0);
    }
    uint64_t words = 0; bool esc = false;
    std::vector<uint32_t> rowoff((size_t)M.m + 1, 0);
    for (uint32_t r = 0; r < M.m; r++) { rowoff[r] = (uint32_t)words; words += rec[r].size(); if (rec[r][0] >> 16) esc = true; }
    rowoff[M.m] = (uint32_t)words;
    if (words >= (1ull << 32)) { set_err("FV3 matrix too large"); return -1; }
    hd.has_esc = esc ? 1 : 0;
    hd.off_tabs = sizeof(FV3Hdr); hd.off_rows = (hd.off_tabs + tabs.size() + 7) & ~7ull; hd.off_data = (hd.off_rows + 4 * rowoff.size() + 63) & ~63ull;
    hd.data_words = words; hd.total = hd.off_data + 4 * words + 64;
    uint32_t crc = 0; for (auto& r : rec) crc = crc32_buf((const uint8_t*)r.data(), r.size() * 4, crc);
    hd.data_crc = crc;
    FILE* fo = fopen_wb(path + ".tmp"); if (!fo) { set_err("cannot write " + path); return -1; }
    setvbuf(fo, nullptr, _IOFBF, 1 << 22);
    std::vector<uint8_t> z(64, 0);
    fwrite(&hd, sizeof(hd), 1, fo); fwrite(tabs.data(), 1, tabs.size(), fo); fwrite(z.data(), 1, hd.off_rows - hd.off_tabs - tabs.size(), fo);
    fwrite(rowoff.data(), 4, rowoff.size(), fo); fwrite(z.data(), 1, hd.off_data - hd.off_rows - 4 * rowoff.size(), fo);
    for (auto& r : rec) fwrite(r.data(), 4, r.size(), fo);
    fwrite(z.data(), 1, 64, fo);                              // padding: decoders may read up to 2 words past a row
    bool ok = fflush(fo) == 0; fclose(fo);
    if (!ok) { set_err("write failed " + path); return -1; }
#ifdef _WIN32
    MoveFileExA((path + ".tmp").c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
    rename((path + ".tmp").c_str(), path.c_str());
#endif
    return (int64_t)hd.total;
}

static bool fv3_open(FV3& F, const std::string& path, const FE8& M) {
    if (!F.file.open(path)) { set_err("missing " + path); return false; }
    const uint8_t* b = F.file.data; if (F.file.size < sizeof(FV3Hdr)) { set_err("truncated " + path); return false; }
    memcpy(&F.h, b, sizeof(FV3Hdr)); const FV3Hdr& h = F.h;
    if (memcmp(h.magic, FV3_MAGIC, 8) || h.version != 1 || h.m != M.m || h.n != M.n || h.total != F.file.size) { set_err("bad or stale FV3 file " + path); return false; }
    if (!M.fv || M.fv->h.data_crc != h.fv2_data_crc || M.fv->h.data_len != h.fv2_data_len) { set_err("FV3 file does not match its FV2 source: " + path); return false; }
    uint64_t p = h.off_tabs;
    for (int t = 0; t < 7; t++) {
        uint32_t w[2]; memcpy(w, b + p, 8); p += 8; F.lo[t] = (int32_t)w[0]; F.nsym[t] = w[1]; F.esc[t] = w[1] - 1;
        if (w[1] < 1 || w[1] > 256) { set_err("bad FV3 table " + path); return false; }
        F.freq[t].assign(w[1], 0); F.cum[t].assign(w[1] + 1, 0); uint32_t sum = 0;
        for (uint32_t s = 0; s < w[1]; s++) { uint16_t v; memcpy(&v, b + p + 2 * s, 2); F.freq[t][s] = v; sum += v; F.cum[t][s + 1] = sum; }
        if (sum != T3_L) { set_err("bad FV3 frequencies " + path); return false; }
        p += 2 * (uint64_t)w[1]; p = (p + 7) & ~7ull;
        t3_build(F, t, nullptr);
    }
    F.rowoff = (const uint32_t*)(b + h.off_rows); F.data = (const uint32_t*)(b + h.off_data); F.has_esc = h.has_esc != 0;
    if (F.rowoff[M.m] != h.data_words) { set_err("bad FV3 row table " + path); return false; }
    return true;
}
FM_API int fm_fv3_attach(void* mp, const char* dir) {
    Model& md = *(Model*)mp; int cnt = 0;
    for (auto& Mp : md.mats) {
        FE8& M = *Mp; if (!M.fv) continue;
        std::string path = join_path(dir, M.name + ".fv3");
        { MappedFile probe; if (!probe.open(path)) continue; }
        auto F = std::make_unique<FV3>();
        if (!fv3_open(*F, path, M)) return -1;
        M.fv3 = F.get(); md.fv3s.push_back(std::move(F)); cnt++;
    }
    return cnt;
}
// every row of the FV3 view decoded (scalar) and compared with the FV2 view (AVX2 decoder, itself verified against the
// canonical decoder): returns the number of mismatching rows (0 = identical)
FM_API int64_t fm_fv3_verify(void* mp, int i) {
    Model& md = *(Model*)mp; FE8& M = *md.mats[i];
    if (!M.fv || !M.fv3) { set_err("FV2 and FV3 views needed for " + M.name); return -1; }
    const FV& V = *M.fv; const FV3& F = *M.fv3; const uint32_t ng = M.m / 8, nb = M.n / 8;
    std::atomic<int64_t> badrows{ 0 };
    md.pool->run((int)((ng + 7) / 8), [&](int k, int) {
        std::vector<int32_t> U((size_t)8 * M.n), u3(M.n);
        for (uint32_t g = (uint32_t)k * 8; g < std::min(ng, (uint32_t)k * 8 + 8); g++) {
            FV8 A; fv8_init(A, V, M, g * 8);
            auto sink = [&](uint32_t j, const __m256*, const __m256i* uu) {
                alignas(32) int32_t tu[8][8]; for (int q = 0; q < 8; q++) _mm256_store_si256((__m256i*)tu[q], uu[q]);
                for (int l = 0; l < 8; l++) for (int q = 0; q < 8; q++) U[(size_t)l * M.n + 8 * j + q] = tu[q][l];
            };
            for (uint32_t j = 0; j < nb; j++) fv8_block(A, V, j, sink);
            const bool okv = fv8_end_ok(A);
            for (int l = 0; l < 8; l++) {
                const bool ok = okv && fv3_decode_row(F, 8 * g + l, M.n, u3.data()) && memcmp(u3.data(), U.data() + (size_t)l * M.n, 4 * (size_t)M.n) == 0;
                if (!ok) badrows++;
            }
        }
    });
    return badrows.load();
}
FM_API int64_t fm_fv3_info(void* mp, int i, int64_t* out) {
    FE8& M = *((Model*)mp)->mats[i]; if (!M.fv3) return -1;
    out[0] = (int64_t)M.fv3->h.data_words * 4; out[1] = (int64_t)M.fv3->file.size; out[2] = M.fv3->has_esc; return 0;
}
