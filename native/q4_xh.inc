// q4_xh.inc -- Formic V2: the experts missing from the card computed by the processor (25 December 2026; included by q4.inc).
//
// On a card that cannot hold the experts, a pass of the writing waits for the bus: an expert is 1.6 MB, 135 us of PCIe 3.0 x16,
// whatever the number of tokens that use it. The processor holds the same bytes: a Ryzen 9 5900X (24 threads, DDR4-3200) decodes
// and multiplies an expert in 62 us, 9 % more for a second token. So, in a pass of the writing, the bus brings the experts
// estimated for the NEXT layer while the card computes (q4_xc_ahead), and the experts a layer turns out to miss go to the
// processor:
//   q4_xcmh  the selection of the layer against the cache (q4_xcm); the missing experts: a share of them over the bus as before,
//            the others in a list, and marked kind 5 in a copy of the kinds of the layer: no kernel of the card computes them
//   q4_xhb   the rows of the layer's input and the list written to page-locked memory, then a sequence number (the bell)
//   (host)   a pool of threads waiting for the number computes the pairs (gate_up, activation, down), then writes its answer number
//   q4_xhw   the last launch of the experts: waits for the answer, puts the values of those pairs where the card would have
// The arithmetic is that of fwv_unit: same decoded weights, same order of the sums, FMA -- the same bits, whoever computes.
// CUDA + AVX2 only. FORMIC_Q4_XH=0 turns it off.
#if defined(__AVX2__) && !(defined(__APPLE__) && defined(FORMIC_METAL))
#define Q4_XH 1
#else
#define Q4_XH 0
#endif

static std::string q4_xh_src() {
    if (Q4_METAL || !Q4_XH) return "";
    return R"KERNEL(
// ---- experts computed by the processor (q4_xh.inc)
#if __CUDA_ARCH__ > 0
struct XhP { XcP x; const int* kind0; int* kind; unsigned* seen; int* list; int cap, cpu, K, recent; float share; int one; unsigned long long* cnt2; };
// x.np selections: cpu 1: the selection of the layer (missing experts: share of them over the bus, all of them up to `one`; the
// others in list = [n, row, np, -, experts ...], kind 5); cpu 0: estimates for the next layer (K per token, best first): at most
// cap copies, the best estimates first, the rest dropped
extern "C" __global__ void __launch_bounds__(256) q4_xcmh(XhP a) {
    XcP& p = a.x;
    __shared__ int miss[512], sc[512], ord[512]; __shared__ int w[1024]; __shared__ int nmiss; __shared__ unsigned ep; __shared__ unsigned long long nhit;
    const int tid = threadIdx.x, base = p.row * p.E;
    if (tid == 0) { ep = p.ctl[0] + 1u; p.ctl[0] = ep; nmiss = 0; nhit = 0ull; }
    for (int e = tid; e < p.E; e += blockDim.x) { w[e] = 0; if (a.cpu) a.kind[e] = a.kind0[e]; }
    __syncthreads();
    for (int k = tid; k < p.np; k += blockDim.x) {
        const int e = p.sel[k], key = base + e;
        if (p.src[key] == 0ull) continue;
        atomicAdd(&w[e], a.K > 0 ? 4 * (a.K - k % a.K) + 1 : 16);
        const int s = atomicCAS(&p.cmap[key], -1, -2);
        if (s == -1) { const int i = atomicAdd(&nmiss, 1); miss[i] = e; }
        else { if (s >= 0) { p.stamp[s] = ep; p.ref[s] = 1; } atomicAdd(&nhit, 1ull); }
    }
    __syncthreads();
    const int nm = nmiss;
    for (int i = tid; i < nm; i += blockDim.x) {
        const int e = miss[i], key = base + e; int v = w[e] * 1024 + (1023 - e);
        if (a.cpu) { const unsigned last = a.seen[key]; if (last && ep - last < (unsigned)a.recent) v += 1 << 20; a.seen[key] = ep; }
        sc[i] = v;
    }
    __syncthreads();
    for (int i = tid; i < nm; i += blockDim.x) { const int v = sc[i]; int r = 0; for (int j = 0; j < nm; j++) r += sc[j] > v ? 1 : 0; ord[r] = miss[i]; }
    __syncthreads();
    int nb = a.cpu ? (nm <= a.one ? nm : (int)(a.share * (float)nm)) : a.cap; if (nb > nm) nb = nm;      // over the bus
    for (int i = tid; i < nm; i += blockDim.x) if (i >= nb) {
        const int e = ord[i]; p.cmap[base + e] = -1;
        if (a.cpu) { a.kind[e] = 5; a.list[4 + i - nb] = e; }
    }
    __syncthreads();
    if (tid >= 32) return;
    const int rs = (int)p.ctl[5], r0 = (int)p.ctl[7], lane = tid, n = (p.nslots > 0 ? p.nslots : (int)p.ctl[3]) - rs;      // (ctl[5]: the slots of a prompt being read)
    unsigned hand = p.ctl[1]; int done = 0; const unsigned fly = p.ctl[4];
    const int max_steps = 2 * (n / 32 + 2) + 2;
    for (int step = 0; done < nb && step < max_steps; step++) {                  // (as q4_xcm)
        const bool valid = lane < n;
        const int i0 = valid ? (int)((hand + (unsigned)lane) % (unsigned)n) : 0, s = i0 < r0 ? i0 : i0 + rs;
        const unsigned st = valid ? p.stamp[s] : ep; const unsigned char rf = valid ? p.ref[s] : (unsigned char)0;
        const bool fr = st != ep && st != XC_HELD && !(fly && st == fly) && !((p.prot & 1) && st + 1u == ep), cand = fr && !rf;
        const unsigned b = __ballot_sync(0xffffffffu, cand);
        const int need = nb - done; int took = __popc(b), endl = n < 32 ? n : 32;
        if (took > need) { unsigned bb = b; for (int i = 1; i < need; i++) bb &= bb - 1u; endl = __ffs(bb); took = need; }
        if (lane < endl && fr && rf) p.ref[s] = 0;
        const int rank = __popc(b & ((1u << lane) - 1u));
        if (cand && rank < need) {
            const int q = done + rank, e = ord[q], key = base + e, old = p.owner[s];
            if (old >= 0) p.cmap[old] = -1;
            p.owner[s] = key; p.stamp[s] = ep; p.ref[s] = 0;
            const unsigned long long sb = p.addr[s];
            p.t13[e] = xc_at(p.rel13[key], sb); p.t2[e] = xc_at(p.rel2[key], sb);
            p.cq[3 * q] = p.src[key]; p.cq[3 * q + 1] = sb; p.cq[3 * q + 2] = p.len[key];
            __threadfence_block();
            p.cmap[key] = s;
        }
        hand = (hand + (unsigned)endl) % (unsigned)n; done += took;
        __syncwarp();
    }
    for (int q = done + lane; q < nb; q += 32) {                                 // no slot left in the pool
        const int e = ord[q]; p.cmap[base + e] = -1;
        if (a.cpu) { a.kind[e] = 5; a.list[4 + nm - nb + q - done] = e; }
    }
    if (lane == 0) {
        unsigned long long bytes = 0ull;
        for (int q = 0; q < done; q++) bytes += p.cq[3 * q + 2];
        p.ctl[1] = hand; p.ctl[2] = (unsigned)done; if (p.nq) p.nq[2] = (unsigned)done;
        p.cnt[0] += nhit; p.cnt[1] += (unsigned long long)done; p.cnt[3] += bytes;
        if (a.cpu) { a.list[0] = nm - done; a.list[1] = p.row; a.list[2] = p.np; a.cnt2[0] += (unsigned long long)(nm - done); a.cnt2[1] += nm > done ? 1ull : 0ull; }
    }
}
struct XhbP { const int* list; const int* sel; const float* X; unsigned long long* hx; int* hl; volatile unsigned* bell; unsigned* ctr; int H, T; };
extern "C" __global__ void q4_xhb(XhbP p) {                  // grid T, 256 threads
    const int n = p.list[0]; if (n <= 0) return;
    const int t = blockIdx.x, tid = threadIdx.x;
    const unsigned* x = (const unsigned*)(p.X + (size_t)t * p.H); unsigned long long* o = p.hx + (size_t)t * (p.H / 4);
    for (int i = tid; i < p.H / 4; i += blockDim.x)
        o[i] = (unsigned long long)(x[4 * i] >> 16) | ((unsigned long long)(x[4 * i + 1] >> 16) << 16) | ((unsigned long long)(x[4 * i + 2] >> 16) << 32) | ((unsigned long long)(x[4 * i + 3] >> 16) << 48);
    if (t == 0) {
        for (int i = tid; i < n; i += blockDim.x) p.hl[16 + i] = p.list[4 + i];
        for (int i = tid; i < p.list[2]; i += blockDim.x) p.hl[16 + 512 + i] = p.sel[i];
        if (tid == 0) { p.hl[0] = n; p.hl[1] = p.list[1]; p.hl[2] = p.list[2]; }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && atomicAdd(&p.ctr[1], 1u) == (unsigned)(p.T - 1)) { p.ctr[1] = 0u; const unsigned s = p.ctr[0] + 1u; p.ctr[0] = s; __threadfence_system(); *p.bell = s; __threadfence_system(); }
}
struct XhwP { const int* list; const int* sel; const int* kind; const volatile unsigned long long* hy; const volatile unsigned* rep; volatile unsigned* herr; unsigned* ctr; float* P; float* Y; int H, nseg, pstride, np; long long tmo; };
extern "C" __global__ void q4_xhw(XhwP p) {                  // grid np, 256 threads
    const int k = blockIdx.x, tid = threadIdx.x;
    if (p.list[0] <= 0 || p.kind[p.sel[k]] != 5) return;
    if (tid == 0) {
        const unsigned s = p.ctr[0]; const long long t0 = clock64(); volatile unsigned* stop = p.ctr + 2;
        while (*p.rep != s && !*stop) { if (clock64() - t0 > p.tmo) { *stop = 1u; *p.herr = s; __threadfence_system(); break; } }
        __threadfence_system();
    }
    __syncthreads();
    const volatile unsigned long long* y = p.hy + (size_t)k * (p.H / 4); const bool part = p.nseg > 1 && p.P;
    float* o = part ? p.P + (size_t)k * p.pstride : p.Y + (size_t)k * p.H;
    for (int i = tid; i < p.H / 4; i += blockDim.x) {
        const unsigned long long v = y[i];
        for (int j = 0; j < 4; j++) {
            const int r = 4 * i + j; o[r] = __uint_as_float((unsigned)((v >> (16 * j)) & 0xffffull) << 16);
            if (part) for (int q = 1; q < p.nseg; q++) o[(size_t)q * p.H + r] = -0.0f;                      // x + -0 = x, whatever x
        }
    }
}
#endif
)KERNEL";
}
struct XhPH { XcPH x; q4p kind0, kind, seen, list; int32_t cap, cpu, K, recent; float share; int32_t one; q4p cnt2; };
struct XhbPH { q4p list, sel, X, hx, hl, bell, ctr; int32_t H, T; };
struct XhwPH { q4p list, sel, kind, hy, rep, herr, ctr, P, Y; int32_t H, nseg, pstride, np; int64_t tmo; };

// ---- the products on the processor
struct XhMat { const uint32_t* data; const uint32_t* wide; const int8_t* esc; const uint32_t* start; const float* hs; int m, n, npairs, spp; };
#if Q4_XH
static inline __m256 xh_rbf(__m256 v) {                      // bf16r (nearest even), as the kernels
    const __m256i x = _mm256_castps_si256(v), r = _mm256_add_epi32(_mm256_add_epi32(x, _mm256_set1_epi32(0x7fff)), _mm256_and_si256(_mm256_srli_epi32(x, 16), _mm256_set1_epi32(1)));
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32((int)0xffff0000)));
}
// 16 rows [r0, r0 + 16) of a matrix for NT inputs. Order of the sums of fwv_unit: per segment, even columns in a0, odd ones in
// a1, FMA in column order; the segments added in order; then the rounding.
//  * weight = bf16r(u * hs) with u an integer of 10 bits at most and hs = f16 / 2 (11 significant bits): the product is exact, and
//    g = u * (65536 hs), w = g + (u * hs - g) is its rounding to 8 bits, ties to even included (checked for every mantissa of hs
//    and every u in [-512, 511]): 3 operations instead of 6
//  * the bit planes become nibbles by byte shuffles, 32 columns at a time
static inline __attribute__((always_inline)) void xh_nibbles(const __m256i A0, const __m256i A1, const __m256i B, const __m256i W, __m256i* N) {
    const __m256i la = _mm256_broadcastsi128_si256(_mm_setr_epi8(0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33));
    const __m256i lb = _mm256_broadcastsi128_si256(_mm_setr_epi8(0x00, 0x04, 0x40, 0x44, 0x08, 0x0c, 0x48, 0x4c, (char)0x80, (char)0x84, (char)0xc0, (char)0xc4, (char)0x88, (char)0x8c, (char)0xc8, (char)0xcc));
    const __m256i m0f = _mm256_set1_epi8(0x0f), m33 = _mm256_set1_epi8(0x33);
    const __m256i T = _mm256_or_si256(_mm256_and_si256(B, m33), _mm256_slli_epi32(_mm256_and_si256(W, m33), 2)), U = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(B, 2), m33), _mm256_andnot_si256(m33, W));
    const __m256i tl = _mm256_shuffle_epi8(lb, _mm256_and_si256(T, m0f)), th = _mm256_shuffle_epi8(lb, _mm256_and_si256(_mm256_srli_epi32(T, 4), m0f)), ul = _mm256_shuffle_epi8(lb, _mm256_and_si256(U, m0f)), uh = _mm256_shuffle_epi8(lb, _mm256_and_si256(_mm256_srli_epi32(U, 4), m0f));
    const __m256 a = _mm256_castsi256_ps(_mm256_unpacklo_epi8(tl, th)), b = _mm256_castsi256_ps(_mm256_unpackhi_epi8(tl, th)), c = _mm256_castsi256_ps(_mm256_unpacklo_epi8(ul, uh)), d = _mm256_castsi256_ps(_mm256_unpackhi_epi8(ul, uh));
    const __m256i L[2] = { _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xdd)) }, H[2] = { _mm256_castps_si256(_mm256_shuffle_ps(c, d, 0x88)), _mm256_castps_si256(_mm256_shuffle_ps(c, d, 0xdd)) };
    const __m256i A[2] = { A0, A1 };
    for (int j = 0; j < 2; j++) {
        const __m256i l = _mm256_or_si256(L[j], _mm256_shuffle_epi8(la, _mm256_and_si256(A[j], m0f))), h = _mm256_or_si256(H[j], _mm256_shuffle_epi8(la, _mm256_and_si256(_mm256_srli_epi32(A[j], 4), m0f)));
        const __m256 x = _mm256_castsi256_ps(_mm256_unpacklo_epi8(l, h)), y = _mm256_castsi256_ps(_mm256_unpackhi_epi8(l, h));
        N[2 * j] = _mm256_castps_si256(_mm256_shuffle_ps(x, y, 0x88)); N[2 * j + 1] = _mm256_castps_si256(_mm256_shuffle_ps(x, y, 0xdd));
    }
}
template <int NT> static void xh_rows16(const XhMat& M, int r0, const float* const* X, float* const* Y) {
    const int tile = r0 / 32, l0 = r0 & 31; const uint32_t* base = M.data + (size_t)tile * M.npairs * 7 * 32 + l0;
    const __m256 hs[2] = { _mm256_loadu_ps(M.hs + r0), _mm256_loadu_ps(M.hs + r0 + 8) }, k16 = _mm256_set1_ps(65536.f), hc[2] = { _mm256_mul_ps(hs[0], k16), _mm256_mul_ps(hs[1], k16) };
    const __m256i one = _mm256_set1_epi32(1), m1e = _mm256_set1_epi32(0x1e); const uint32_t* wp[16]; const int8_t* ep[16];
    for (int l = 0; l < 16; l++) { wp[l] = M.wide + M.start[2 * (r0 + l)]; ep[l] = M.esc + (size_t)M.start[2 * (r0 + l) + 1] * 32; }
    __m256 tot[NT][2]; bool first = true;
    for (int s = 0; s < M.npairs; s += M.spp) {
        __m256 a0[NT][2], a1[NT][2]; for (int t = 0; t < NT; t++) for (int g = 0; g < 2; g++) a0[t][g] = a1[t][g] = _mm256_setzero_ps();
        const int pe = std::min(M.npairs, s + M.spp);
        for (int p = s; p < pe; p++) {
            const uint32_t* w = base + (size_t)p * 7 * 32;
            for (int k = 0; k < 7; k++) _mm_prefetch((const char*)(w + (7 * 4 + k) * 32), _MM_HINT_T0);
            const __m256i meta[2] = { _mm256_loadu_si256((const __m256i*)(w + 6 * 32)), _mm256_loadu_si256((const __m256i*)(w + 6 * 32 + 8)) };
            const bool any = !_mm256_testz_si256(_mm256_or_si256(meta[0], meta[1]), _mm256_set1_epi32(0x0c000000));
            for (int h = 0; h < 2; h++) {
                __m256i nib[2][4], bs[2][4]; alignas(32) int32_t ex[32][16]; __m256i em[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() }; bool esc = false;
                for (int g = 0; g < 2; g++) {
                    const __m256i mw = _mm256_slli_epi32(meta[g], 7 - h); const int fw = _mm256_movemask_ps(_mm256_castsi256_ps(mw)); alignas(32) uint32_t ww[8];
                    const uint32_t** q = wp + 8 * g;
                    for (int l = 0; l < 8; l++) { ww[l] = *q[l]; q[l] += (fw >> l) & 1; }
                    const __m256i W = _mm256_and_si256(_mm256_load_si256((const __m256i*)ww), _mm256_srai_epi32(mw, 31));
                    xh_nibbles(_mm256_loadu_si256((const __m256i*)(w + (3 * h) * 32 + 8 * g)), _mm256_loadu_si256((const __m256i*)(w + (3 * h + 1) * 32 + 8 * g)), _mm256_loadu_si256((const __m256i*)(w + (3 * h + 2) * 32 + 8 * g)), W, nib[g]);
                    const __m256i vmin = _mm256_srai_epi32(_mm256_slli_epi32(meta[g], 24 - 8 * h), 24), v2 = _mm256_add_epi32(vmin, vmin);
                    for (int z = 0; z < 4; z++) bs[g][z] = _mm256_add_epi32(v2, _mm256_and_si256(_mm256_srli_epi32(meta[g], 16 + 4 * h + z), one));
                    if (any) {
                        em[g] = _mm256_srai_epi32(_mm256_slli_epi32(meta[g], 5 - h), 31); const int mk = _mm256_movemask_ps(_mm256_castsi256_ps(em[g]));
                        if (mk) {
                            esc = true;
                            for (int l = 0; l < 8; l++) if (mk >> l & 1) { const int c4 = (int)(w[6 * 32 + 8 * g + l] >> (16 + 4 * h)); for (int i = 0; i < 32; i++) ex[i][8 * g + l] = 2 * (int)ep[8 * g + l][i] + ((c4 >> (i >> 3)) & 1); ep[8 * g + l] += 32; }
                        }
                    }
                }
                const float* xp[NT]; for (int t = 0; t < NT; t++) xp[t] = X[t] + 64 * p + 32 * h;
#define XH_ST(q, i, ESC) { const __m256i sh = i == 0 ? _mm256_slli_epi32(nib[0][q], 1) : _mm256_srli_epi32(nib[0][q], 4 * i - 1), sk = i == 0 ? _mm256_slli_epi32(nib[1][q], 1) : _mm256_srli_epi32(nib[1][q], 4 * i - 1); \
                __m256i u0 = _mm256_add_epi32(bs[0][q], _mm256_and_si256(sh, m1e)), u1 = _mm256_add_epi32(bs[1][q], _mm256_and_si256(sk, m1e)); \
                if (ESC) { u0 = _mm256_blendv_epi8(u0, _mm256_load_si256((const __m256i*)ex[8 * q + i]), em[0]); u1 = _mm256_blendv_epi8(u1, _mm256_load_si256((const __m256i*)(ex[8 * q + i] + 8)), em[1]); } \
                const __m256 f0 = _mm256_cvtepi32_ps(u0), f1 = _mm256_cvtepi32_ps(u1), g0 = _mm256_mul_ps(f0, hc[0]), g1 = _mm256_mul_ps(f1, hc[1]); \
                const __m256 w0 = _mm256_add_ps(g0, _mm256_fmsub_ps(f0, hs[0], g0)), w1 = _mm256_add_ps(g1, _mm256_fmsub_ps(f1, hs[1], g1)); \
                for (int t = 0; t < NT; t++) { const __m256 x = _mm256_broadcast_ss(xp[t] + 8 * q + i); if (i & 1) { a1[t][0] = _mm256_fmadd_ps(w0, x, a1[t][0]); a1[t][1] = _mm256_fmadd_ps(w1, x, a1[t][1]); } else { a0[t][0] = _mm256_fmadd_ps(w0, x, a0[t][0]); a0[t][1] = _mm256_fmadd_ps(w1, x, a0[t][1]); } } }
#define XH_Q(q, ESC) XH_ST(q, 0, ESC) XH_ST(q, 1, ESC) XH_ST(q, 2, ESC) XH_ST(q, 3, ESC) XH_ST(q, 4, ESC) XH_ST(q, 5, ESC) XH_ST(q, 6, ESC) XH_ST(q, 7, ESC)
                if (__builtin_expect(esc, 0)) { XH_Q(0, true) XH_Q(1, true) XH_Q(2, true) XH_Q(3, true) } else { XH_Q(0, false) XH_Q(1, false) XH_Q(2, false) XH_Q(3, false) }
#undef XH_Q
#undef XH_ST
            }
        }
        for (int t = 0; t < NT; t++) for (int g = 0; g < 2; g++) { const __m256 a = _mm256_add_ps(a0[t][g], a1[t][g]); tot[t][g] = first ? a : _mm256_add_ps(tot[t][g], a); }
        first = false;
    }
    for (int t = 0; t < NT; t++) { _mm256_storeu_ps(Y[t] + r0, xh_rbf(tot[t][0])); _mm256_storeu_ps(Y[t] + r0 + 8, xh_rbf(tot[t][1])); }
}
static void xh_rows(const XhMat& M, int r0, int r1, const float* const* X, float* const* Y, int nt) {
    for (int r = r0; r < r1; r += 16)
        for (int t = 0; t < nt;) {
            const int k = nt - t;
            if (k >= 4) { xh_rows16<4>(M, r, X + t, Y + t); t += 4; } else if (k == 3) { xh_rows16<3>(M, r, X + t, Y + t); t += 3; }
            else if (k == 2) { xh_rows16<2>(M, r, X + t, Y + t); t += 2; } else { xh_rows16<1>(M, r, X + t, Y + t); t += 1; }
        }
}
#else
static void xh_rows(const XhMat&, int, int, const float* const*, float* const*, int) {}
#endif
// The threads. A ticket holds (number of the job, tasks, next task): a thread that got a task of a job keeps it alive until it has
// counted it done, so the job is only rewritten when nobody reads it. Thread 0 watches the bell. They spin while a pass is under
// way (and a few milliseconds after it), else they sleep.
struct Q4Xh {
    static const int MAXE = 512, MAXP = Q4_GR * 16;
    int H = 0, I = 0, n_exp = 0, nth = 0; const uint64_t* src = nullptr; const FXJobHost *r13 = nullptr, *r2 = nullptr;
    volatile uint32_t* bell = nullptr; volatile uint32_t* rep = nullptr; volatile uint32_t* herr = nullptr; int32_t* hl = nullptr; uint16_t* hx = nullptr; uint16_t* hy = nullptr;
    std::vector<uint16_t> silu;                              // bf16 x -> bf16(silu(x))
    struct Ex { XhMat gu, dn; int n; int pair[Q4_GR]; const float* x[Q4_GR]; float *g[Q4_GR], *a[Q4_GR], *y[Q4_GR]; std::atomic<int> left, ready; };
    std::unique_ptr<Ex[]> ex; int ne = 0; float *Xf = nullptr, *Gf = nullptr, *Af = nullptr, *Yf = nullptr; std::vector<float> fbuf;
    static const int GT = 32, DT = 32; int gt = 0, dt = 0;    // rows per task, tasks per expert
    alignas(64) std::atomic<uint64_t> ticket{ 0 }; alignas(64) std::atomic<int> done{ 0 }; uint32_t seq = 0, jobno = 0; int total = 0;
    alignas(64) std::atomic<int> active{ 0 }; std::atomic<bool> stop{ false }; std::mutex mu; std::condition_variable cv; std::vector<std::thread> th; double t_busy = 0, t_job = 0; uint64_t n_jobs = 0;    // bell -> answer, summed
    static uint64_t pack(uint32_t job, int tot, int next) { return ((uint64_t)job << 40) | ((uint64_t)tot << 20) | (uint64_t)next; }
    static int t_next(uint64_t t) { return (int)(t & 0xfffff); } static int t_tot(uint64_t t) { return (int)((t >> 20) & 0xfffff); }
    static XhMat mat(const FXJobHost& h, uint64_t b) { return XhMat{ (const uint32_t*)(uintptr_t)(b + h.data), (const uint32_t*)(uintptr_t)(b + h.exc), (const int8_t*)((const uint32_t*)(uintptr_t)(b + h.exc) + h.pad1), (const uint32_t*)(uintptr_t)(b + h.excb), (const float*)(uintptr_t)(b + h.hs), h.m, h.n, h.npairs, h.sbk >> 3 }; }
    void start(int threads) {
        nth = std::max(1, threads); ex.reset(new Ex[MAXE]); gt = 2 * I / GT; dt = H / DT;
        fbuf.assign((size_t)Q4_GR * H + (size_t)MAXP * (3 * (size_t)I + H) + 64, 0.f); float* p = (float*)(((uintptr_t)fbuf.data() + 63) & ~(uintptr_t)63); Xf = p; p += (size_t)Q4_GR * H; Gf = p; p += (size_t)MAXP * 2 * I; Af = p; p += (size_t)MAXP * I; Yf = p;
        silu.resize(65536); for (uint32_t v = 0; v < 65536; v++) { const uint32_t b = v << 16; float x; memcpy(&x, &b, 4); const float y = bf16r(siluf_(x)); uint32_t o; memcpy(&o, &y, 4); silu[v] = (uint16_t)(o >> 16); }
        seq = *bell;
        for (int i = 0; i < nth; i++) th.emplace_back([this, i] { loop(i); });
    }
    ~Q4Xh() { { std::lock_guard<std::mutex> lk(mu); stop = true; } cv.notify_all(); for (auto& t : th) t.join(); }
    void begin() { if (active.fetch_add(1) == 0) { { std::lock_guard<std::mutex> lk(mu); } cv.notify_all(); } }
    void end() { active.fetch_sub(1); }
    void job() {                                              // the bell has rung: the pairs of the experts of the list
        const int n = hl[0], row = hl[1], np = hl[2], KK = np > 0 ? kk : 1; int16_t at[1024];
        ne = std::min(n, (int)MAXE); for (int e = 0; e < n_exp; e++) at[e] = -1;
        for (int i = 0; i < ne; i++) { const int e = hl[16 + i]; at[e] = (int16_t)i; Ex& E = ex[i]; const size_t key = (size_t)row * n_exp + e; E.gu = mat(r13[key], src[key]); E.dn = mat(r2[key], src[key]); E.n = 0; E.left.store(gt, std::memory_order_relaxed); E.ready.store(0, std::memory_order_relaxed); }
        const int32_t* sel = hl + 16 + 512; bool used[Q4_GR] = { false };
        for (int k = 0; k < np; k++) {
            const int i = at[sel[k]]; if (i < 0) continue;
            Ex& E = ex[i]; const int t = k / KK, j = E.n++; used[t] = true;
            E.pair[j] = k; E.x[j] = Xf + (size_t)t * H; E.g[j] = Gf + (size_t)k * 2 * I; E.a[j] = Af + (size_t)k * I; E.y[j] = Yf + (size_t)k * H;
        }
        for (int t = 0; t < Q4_GR && t < np / KK; t++) if (used[t]) widen(hx + (size_t)t * H, Xf + (size_t)t * H, H);
        total = ne * (gt + dt); done.store(0, std::memory_order_relaxed); jobno++; n_jobs++;
        ticket.store(pack(jobno & 0xffffff, total, 0), std::memory_order_release);
    }
    static void widen(const uint16_t* s, float* d, int n) {
#if Q4_XH
        for (int i = 0; i < n; i += 8) _mm256_storeu_si256((__m256i*)(d + i), _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s + i))), 16));
#else
        (void)s; (void)d; (void)n;
#endif
    }
    static void narrow(const float* s, uint16_t* d, int n) { // (n a multiple of 16; the values are bf16)
#if Q4_XH
        for (int i = 0; i < n; i += 16) {
            const __m256i a = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i*)(s + i)), 16), b = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i*)(s + i + 8)), 16);
            _mm256_storeu_si256((__m256i*)(d + i), _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xd8));
        }
#else
        (void)s; (void)d; (void)n;
#endif
    }
    void act(Ex& E) {
        for (int j = 0; j < E.n; j++) {
            const float* g = E.g[j]; float* a = E.a[j]; alignas(32) float s[8];
            for (int i = 0; i < I; i += 8) {
                for (int u = 0; u < 8; u++) { uint32_t b; memcpy(&b, g + i + u, 4); b = (uint32_t)silu[b >> 16] << 16; memcpy(s + u, &b, 4); }
#if Q4_XH
                _mm256_storeu_ps(a + i, xh_rbf(_mm256_mul_ps(_mm256_load_ps(s), _mm256_loadu_ps(g + I + i))));
#endif
            }
        }
    }
    void task(int i) {
        if (i < ne * gt) {
            // (the tiles of an expert follow each other: a thread that goes on reads the next bytes of the same expert)
            const int e = i / gt, q = i - e * gt; Ex& E = ex[e]; xh_rows(E.gu, q * GT, (q + 1) * GT, E.x, E.g, E.n);
            if (E.left.fetch_sub(1, std::memory_order_acq_rel) == 1) { act(E); E.ready.store(1, std::memory_order_release); }
        } else {
            i -= ne * gt; const int e = i / dt, q = i - e * dt; Ex& E = ex[e]; while (!E.ready.load(std::memory_order_acquire)) _mm_pause();
            const float* a[Q4_GR]; for (int j = 0; j < E.n; j++) a[j] = E.a[j];
            xh_rows(E.dn, q * DT, (q + 1) * DT, a, E.y, E.n);
            for (int j = 0; j < E.n; j++) narrow(E.y[j] + q * DT, hy + (size_t)E.pair[j] * H + q * DT, DT);
        }
    }
    int kk = 8, kmax = 8;                                    // experts per token of the pass under way (set between passes); the most the buffers hold
    void loop(int id) {
        fp_mode_apply(); int idle = 0; auto t0 = std::chrono::steady_clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            if (id == 0) { const uint32_t b = *bell; if (b != seq) { std::atomic_thread_fence(std::memory_order_acquire); seq = b; t_job = now_s(); job(); } }
            uint64_t t = ticket.load(std::memory_order_acquire);
            if (t_next(t) < t_tot(t)) {
                t = ticket.fetch_add(1, std::memory_order_acq_rel);
                if (t_next(t) < t_tot(t)) {
                    task(t_next(t));
                    if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
#if Q4_XH
                        _mm_sfence();
#endif
                        t_busy += now_s() - t_job; *rep = seq;
                    }
                }
                idle = 0; continue;
            }
            _mm_pause();
            if (active.load(std::memory_order_relaxed) > 0) { idle = 0; continue; }
            if (idle++ == 0) t0 = std::chrono::steady_clock::now();
            if ((idle & 255) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 0.003) {
                std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [this] { return stop.load() || active.load() > 0; }); idle = 0;
            }
        }
    }
};
// what the model keeps of it on the card
struct Q4XhGpu {
    CUfunction f_xcmh = nullptr, f_xhb = nullptr, f_xhw = nullptr; Q4Xh* h = nullptr; bool on = false;
    CUdeviceptr kind = 0, seen = 0, list = 0, ctr = 0, cnt2 = 0, hy = 0, hx = 0, hl = 0, bell = 0, rep = 0, herr = 0;
    float share = 0.f; int one = 1, ahead_cap = 8, recent = 400; int64_t tmo = 0;
};
static void q4_xh_funcs(GpuBackend& G, Q4Gpu& K) {
    if (!K.xh) K.xh = new Q4XhGpu();
    if (Q4_METAL || !Q4_XH) return;
    struct { CUfunction* f; const char* n; } fs[3] = { { &K.xh->f_xcmh, "q4_xcmh" }, { &K.xh->f_xhb, "q4_xhb" }, { &K.xh->f_xhw, "q4_xhw" } };
    for (auto& f : fs) if (G.api.cuModuleGetFunction(f.f, K.mod, f.n) != 0) *f.f = nullptr;
}
static void q4_xh_free(Q4Gpu& K) { if (K.xh) { delete K.xh->h; delete K.xh; K.xh = nullptr; } }
static void q4_xh_switches(Q4Model& m) {
    Q4Gpu& K = *m.qg; if (!K.xh || !K.xh->h) return; Q4XhGpu& X = *K.xh;
    X.share = 0.01f * (float)q4_env_int("FORMIC_Q4_XH_BUS", 0); X.one = q4_env_int("FORMIC_Q4_XH_ONE", 1); X.ahead_cap = q4_env_int("FORMIC_Q4_XH_AHEAD", 8); X.recent = q4_env_int("FORMIC_Q4_XH_RECENT", 400);
    X.on = q4_env_int("FORMIC_Q4_XH", 1) != 0;
}
// after the expert cache is made: the page-locked buffers of the dialogue and the threads. Without them the copies go on as before.
static bool q4_xh_setup(Q4Model& m) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; const fm_q4_config& c = m.c;
    if (!K.xh || !K.xc || !K.xh->f_xcmh || !K.xh->f_xhb || !K.xh->f_xhw || c.n_exp > 512 || q4_env_int("FORMIC_Q4_XH", 1) == 0) return true;
    for (int e = 0; e < (int)K.xc_r13.size(); e++) if (K.xc_hsrc[e] && ((K.xc_r13[e].m & 31) || (K.xc_r2[e].m & 31) || (K.xc_r13[e].npairs % (K.xc_r13[e].sbk >> 3)) || (K.xc_r2[e].npairs % (K.xc_r2[e].sbk >> 3)))) return true;   // shapes of the model
    Q4XhGpu& X = *K.xh; const size_t H = c.hidden, np = (size_t)Q4_GR * c.top_k, RE = ((size_t)c.n_layers + 1) * c.n_exp;
    const size_t o_l = 4096, o_x = o_l + 8192, o_y = (o_x + Q4_GR * H * 2 + 4095) & ~(size_t)4095, tot = o_y + np * H * 2; void* h = nullptr;
    if (np > 512 || (H & 31) || (c.inter & 15)) return true;
    if (a.cuMemAllocHost(&h, tot) != 0) return true;
    K.pinned.push_back(h); memset(h, 0, tot); uint8_t* b = (uint8_t*)h;
    if (!q4_galloc(G, K.allocs, X.kind, (size_t)c.n_exp * 4) || !q4_galloc(G, K.allocs, X.seen, RE * 4) || !q4_galloc(G, K.allocs, X.list, (size_t)(512 + 16) * 4) || !q4_galloc(G, K.allocs, X.ctr, 64) || !q4_galloc(G, K.allocs, X.cnt2, 64)) return false;
    if (!G.check(a.cuMemsetD32(X.seen, 0, RE), "zero") || !G.check(a.cuMemsetD32(X.list, 0, 528), "zero") || !G.check(a.cuMemsetD32(X.ctr, 0, 16), "zero") || !G.check(a.cuMemsetD32(X.cnt2, 0, 16), "zero")) { set_err(G.err); return false; }
    X.bell = (CUdeviceptr)(uintptr_t)b; X.rep = X.bell + 128; X.herr = X.bell + 256; X.hl = X.bell + o_l; X.hx = X.bell + o_x; X.hy = X.bell + o_y;
    auto* w = new Q4Xh(); X.h = w; w->H = (int)H; w->I = c.inter; w->n_exp = c.n_exp; w->kk = w->kmax = c.top_k; w->src = K.xc_hsrc.data(); w->r13 = K.xc_r13.data(); w->r2 = K.xc_r2.data();
    w->bell = (volatile uint32_t*)b; w->rep = (volatile uint32_t*)(b + 128); w->herr = (volatile uint32_t*)(b + 256); w->hl = (int32_t*)(b + o_l); w->hx = (uint16_t*)(b + o_x); w->hy = (uint16_t*)(b + o_y);
    const int hw = (int)std::max(1u, std::thread::hardware_concurrency()); w->start(q4_env_int("FORMIC_Q4_XH_THREADS", std::max(1, hw - 2)));
    X.tmo = (int64_t)1 << 31;                                // about 1.2 s at 1.8 GHz: under the 2 s Windows gives a launch
    q4_xh_switches(m); return true;
}
// is the processor part of this pass? (a pass of the writing: q4_xca_on)
static bool q4_xh_on(Q4Model& m, int T) { Q4Gpu& K = *m.qg; return K.xh && K.xh->on && K.xh->h && K.xca_hi > 0 && T <= Q4_GR && m.c.top_k <= K.xh->h->kmax && !K.prof; }
static CUdeviceptr q4_xh_kinds(Q4Model& m) { return m.qg->xh->kind; }
static void q4_xh_begin(Q4Model& m) { if (m.qg->xh && m.qg->xh->h) { m.qg->xh->h->kk = m.c.top_k; m.qg->xh->h->begin(); } }
static void q4_xh_end(Q4Model& m) { if (m.qg->xh && m.qg->xh->h) m.qg->xh->h->end(); }
// after a pass: did the processor answer every time?
static bool q4_xh_ok(Q4Model& m) {
    Q4Gpu& K = *m.qg; if (!K.xh || !K.xh->h || !*K.xh->h->herr) return true;
    *K.xh->h->herr = 0; m.gpu->api.cuMemsetD32(K.xh->ctr + 8, 0, 1); K.xh->on = false; m.gpu->graph_epoch++;
    set_err("the processor did not answer in time for the experts it computes (this pass is lost; they come over the bus from now on)"); return false;
}
static bool q4_xh_assign(Q4Model& m, const Q4GLayer& D, CUdeviceptr sel, int np, CUdeviceptr ctl, bool cpu, CUdeviceptr cq, CUdeviceptr cnt, int kpt) {
    Q4Gpu& K = *m.qg; Q4XhGpu& X = *K.xh; XhPH p{};
    p.x = XcPH{ sel, np, D.row, m.c.n_exp, 0, K.xc_cmap, K.xc_owner, K.xc_stamp, K.xc_ref, K.xc_ctl, cnt, K.xc_src, K.xc_len, K.xc_rel13, K.xc_rel2, D.t13, D.t2, K.xc_arena, (q4p)K.xc_sb, cq, 1, 0, ctl, K.xc_addr };
    p.kind0 = D.kind; p.kind = X.kind; p.seen = X.seen; p.list = X.list; p.cap = X.ahead_cap; p.cpu = cpu ? 1 : 0; p.K = kpt; p.recent = X.recent; p.share = X.share; p.one = X.one; p.cnt2 = X.cnt2;
    return q4_launch(m, cpu ? "q4_xcmh" : "q4_xcmh_ahead", X.f_xcmh, 1, 1, 256, &p);
}
static bool q4_xh_ring(Q4Model& m, CUdeviceptr sel, CUdeviceptr MIXED, int T) {
    Q4XhGpu& X = *m.qg->xh; XhbPH p{ X.list, sel, MIXED, X.hx, X.hl, X.bell, X.ctr, m.c.hidden, T };
    return q4_launch(m, "q4_xhb", X.f_xhb, (unsigned)T, 1, 256, &p);
}
static bool q4_xh_wait(Q4Model& m, const Q4MkH& p2) {
    Q4XhGpu& X = *m.qg->xh; XhwPH p{ X.list, p2.sel, X.kind, X.hy, X.rep, X.herr, X.ctr, p2.P, p2.Y, p2.m, p2.nseg, p2.pstride, p2.npair, X.tmo };
    return q4_launch(m, "q4_xhw", X.f_xhw, (unsigned)p2.npair, 1, 256, &p);
}
// experts the processor computed and layers it worked for, since the last reset; its threads
FM_API int fm_q4_xh_stats(void* p, double* out, int reset) {
    Q4Model& m = Q4(p); out[0] = out[1] = out[2] = out[3] = 0; if (!m.qg || !m.qg->xh || !m.qg->xh->h) return 0;
    Q4XhGpu& X = *m.qg->xh; unsigned long long v[2] = { 0, 0 }; m.gpu->api.cuCtxSetCurrent(m.gpu->ctx); m.gpu->api.cuMemcpyDtoH(v, X.cnt2, 16);
    out[0] = (double)v[0]; out[1] = (double)v[1]; out[2] = X.on ? X.h->nth : 0; out[3] = X.h->t_busy; if (reset) { m.gpu->api.cuMemsetD32(X.cnt2, 0, 4); X.h->t_busy = 0; }
    return 1;
}
