// q4_gpu.inc -- Qwen4 text graph on the GPU (included by q4.inc). Every activation, the recurrent states, the KV caches and
// the expert routing stay in VRAM; per pass only the token embeddings, the PLE rows and the rope tables go up (one staging
// copy) and only the requested token ids / logits come down. A pass of T <= Q4_TG tokens is one CUDA graph.
//
// Numeric contract (docs/CRITERES_QWEN4.md, Q-X4): every kernel reproduces the CPU graph of q4.inc operation by operation --
// same bf16 rounding points, same summation orders (dot_f32 = 4 x 8 FMA lanes + hsum8, sumsq32 / q4_sum32 = 32 interleaved
// partials, sequential stream / head / expert sums, attention values by blocks of Q4_KB keys), same portable exp / log --
// and the E8 products use the decode and the a0 / a1 segment order of the fx / fw kernels. So GPU logits == CPU logits.
//
// Launches per layer (design "A", 7 Dec 2026). A hyper-connection is 3 launches: q4_hcn (injection of the previous block +
// stream norms + injection weights), the `down` product, q4_hcu (activation of `down`, `up` product, sigmoid and stream mix
// in the epilogue of the product: no intermediate buffer). The products of a block go in ONE launch (qkv + z; q + k + v;
// shared gate + up; the 8 routed experts' gate_up; their down), their segment reductions are left to the consumer kernel.

static const int Q4_PF_T = 5;                 // a pass of that many tokens or more is a prompt-reading pass (its own launch geometry)
// q4_hcn keeps the hc streams of a token in shared memory (Q4_XS) when they fit beside its other shared arrays: CUDA gives a
// block 48 KB of static shared memory; Apple GPUs 32 KB per threadgroup, which Qwen4's 4 x 2048 floats (32 KB) already fill
#if defined(__APPLE__) && defined(FORMIC_METAL)
static const size_t Q4_XS_CAP = 32768 - 256;
#else
static const size_t Q4_XS_CAP = 36864;
#endif
static const int Q4_TG = 8;                   // most tokens per GPU pass (one decode of the weights per product)
static const int Q4_GR = 16;                  // most rows of a group pass, and most conversations in it (q4_multi.inc)
static thread_local bool q4_tl_exact = false;          // a group pass is being enqueued: every product exact, whatever its rows

static const char* Q4_KERNEL_SRC = R"KERNEL(
#ifndef FMM_PK
#define FMM_DEC 0                 // words written by fw_dec / fw_dec_esc: 4 packed bf16 pairs (the Metal prelude may say 8)
#define FMM_PK 4
#endif
typedef unsigned short u16;
__device__ __forceinline__ float q4_bf(u16 h) { return __uint_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ u16 q4_bits(float f) { return (u16)(__float_as_uint(bf16r(f)) >> 16); }
__device__ __forceinline__ float q4_hsum8(const float* L) {
    const float a0 = __fadd_rn(L[0], L[4]), a1 = __fadd_rn(L[1], L[5]), a2 = __fadd_rn(L[2], L[6]), a3 = __fadd_rn(L[3], L[7]);
    return __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
}
// Every serial sum below asks for its operands in batches before adding them in the same order: on a large card the latency
// of the loads, not the additions, set the pace of these kernels (one load answered per step otherwise).
// reduction of the 32 lane accumulators of a warp dot: 4 x 8 lanes, then hsum8; every lane returns the result
__device__ __forceinline__ float q4_cred(const float s, const int lane) {
    const int l = lane & 7;
    const float v0 = __shfl_sync(0xffffffffu, s, l), v1 = __shfl_sync(0xffffffffu, s, 8 + l), v2 = __shfl_sync(0xffffffffu, s, 16 + l), v3 = __shfl_sync(0xffffffffu, s, 24 + l);
    const float Lv = __fadd_rn(__fadd_rn(v0, v1), __fadd_rn(v2, v3));
    float L[8];
#pragma unroll
    for (int k = 0; k < 8; k++) L[k] = __shfl_sync(0xffffffffu, Lv, k);
    return q4_hsum8(L);
}
// the CPU dot_f32 (n % 8 == 0) by one warp: lane = accumulator lane / 8, element lane % 8; every lane returns the result
__device__ float q4_cdot(const float* a, const float* b, int n, int lane) {
    float s = 0.f; int i = 0;
    for (; i + 512 <= n; i += 512) {
        float av[16], bv[16];
#pragma unroll
        for (int u = 0; u < 16; u++) { av[u] = a[i + 32 * u + lane]; bv[u] = b[i + 32 * u + lane]; }
#pragma unroll
        for (int u = 0; u < 16; u++) s = __fmaf_rn(av[u], bv[u], s);
    }
    for (; i + 32 <= n; i += 32) s = __fmaf_rn(a[i + lane], b[i + lane], s);
    for (; i < n; i += 8) if (lane < 8) s = __fmaf_rn(a[i + lane], b[i + lane], s);
    return q4_cred(s, lane);
}
// integer sums over the lanes of a warp (the shuffles move the bits)
__device__ __forceinline__ int q4_wsumi(int x, const int lane) {                // total: every lane gets it
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __float_as_int(__shfl_sync(0xffffffffu, __int_as_float(x), lane ^ o));
    return x;
}
__device__ __forceinline__ int q4_wscan(int x, const int lane) {                // inclusive prefix sum in lane order
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __float_as_int(__shfl_sync(0xffffffffu, __int_as_float(x), (lane - o) & 31)); if (lane >= o) x += y; }
    return x;
}
// CPU sumsq32 / q4_sum32 by one warp: 32 interleaved partials (element i to partial i % 32), then ascending; all lanes get it
__device__ float q4_wss(const float* x, int n, int lane) {
    float p = 0.f; int i = lane;
    for (; i + 224 < n; i += 256) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = x[i + 32 * u];
#pragma unroll
        for (int u = 0; u < 8; u++) p = __fadd_rn(p, __fmul_rn(v[u], v[u]));
    }
    for (; i < n; i += 32) p = __fadd_rn(p, __fmul_rn(x[i], x[i]));
    float s = 0.f;
    for (int k = 0; k < 32; k++) { const float pk = __shfl_sync(0xffffffffu, p, k); s = k == 0 ? pk : __fadd_rn(s, pk); }
    return s;
}
__device__ float q4_wsum(const float* x, int n, int lane) {
    float p = 0.f; int i = lane;
    for (; i + 224 < n; i += 256) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = x[i + 32 * u];
#pragma unroll
        for (int u = 0; u < 8; u++) p = __fadd_rn(p, v[u]);
    }
    for (; i < n; i += 32) p = __fadd_rn(p, x[i]);
    float s = 0.f;
    for (int k = 0; k < 32; k++) { const float pk = __shfl_sync(0xffffffffu, p, k); s = k == 0 ? pk : __fadd_rn(s, pk); }
    return s;
}
__device__ __forceinline__ float q4_rinv(float ss, int n, float eps) { return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps))); }
// output of a product left to its consumer: segment partials P [seg][T][m] (reduced here in the fk_reduce order,
// y = bf16(((p_0 + p_1) + p_2) + ...)), or the reduced rows Y [t * ldy + row] when nseg <= 1
struct QRed { const float* P; const float* Y; int nseg, m, ldy, T; };
__device__ __forceinline__ float qred(const QRed& r, int t, int row) {
    if (r.nseg <= 1) return r.Y[(size_t)t * r.ldy + row];
    const float* P = r.P + (size_t)t * r.m + row; const size_t st = (size_t)r.T * r.m;      // partial q of the row at P[q * st]
    // requested 32, 16, 8 or 4 at a time, added in order: the usual segment counts (4, 16, 32, 64) wait for memory once or twice
    float s = 0.f; int q = 0; const int nseg = r.nseg;          // (the macro body names locals only: the Metal translation rewrites r)
#define Q4_RED(N) for (; q + N <= nseg; q += N) { float v[N];         for (int u = 0; u < N; u++) v[u] = P[(size_t)(q + u) * st];         for (int u = 0; u < N; u++) s = (q + u) ? __fadd_rn(s, v[u]) : v[u]; }
    Q4_RED(32) Q4_RED(16) Q4_RED(8) Q4_RED(4)
#undef Q4_RED
    for (; q < nseg; q++) s = q ? __fadd_rn(s, P[(size_t)q * st]) : P[0];
    return bf16r(s);
}
// the same reduction in two steps, for a kernel that needs several rows at once: the partials of a row (at most 16 segments)
// are requested first (v), the ordered sum comes later, so the loads of all the rows wait for memory together
__device__ __forceinline__ void qred_ld16(const QRed& r, int t, int row, float* v) {
    if (r.nseg <= 1) { v[0] = r.Y[(size_t)t * r.ldy + row]; return; }
    const float* P = r.P + (size_t)t * r.m + row; const size_t st = (size_t)r.T * r.m;
#pragma unroll
    for (int u = 0; u < 16; u++) v[u] = P[(size_t)(u < r.nseg ? u : 0) * st];
}
__device__ __forceinline__ float qred_sum16(const QRed& r, const float* v) {
    if (r.nseg <= 1) return v[0];
    float s = v[0];
#pragma unroll
    for (int u = 1; u < 16; u++) if (u < r.nseg) s = __fadd_rn(s, v[u]);
    return bf16r(s);
}
// ---- one (32-row tile, segment) of an FX8 matrix for this lane's row and T tokens: acc[t] = a0 + a1 of the segment.
// Decode and products are those of fw8_unit (weight = bf16(i2f(2 v + c) * half_step); a0: even coordinates, a1: odd, FMA,
// blocks in column order; 18 words per 64-column pair). The segment must start and end on a pair (checked on the host).
// X: activations, row t at X + t * ldx (shared memory here).
template <int T>
__device__ __forceinline__ void q4_seg(const FXJob& J, const float* X, const int ldx, const int tile, const int seg, const int lane, float* acc) {
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)tile * J.npairs * 18 * 32 + lane;
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    const float* xp = X + 8 * j0;
    u32 nx[2][18];                                              // the next two pairs are requested before this one is computed
#pragma unroll
    for (int a = 0; a < 2; a++) {
        const u32* pb = base + (size_t)((j0 >> 3) + a) * (18 * 32);
#pragma unroll
        for (int w = 0; w < 18; w++) nx[a][w] = j0 + 8 * a < j1 ? __ldg(pb + w * 32) : 0u;
    }
    for (int j = j0; j < j1; j += 8) {
        u32 cw[18];
#pragma unroll
        for (int w = 0; w < 18; w++) { cw[w] = nx[0][w]; nx[0][w] = nx[1][w]; }
        if (j + 16 < j1) {
            const u32* pb = base + (size_t)((j >> 3) + 2) * (18 * 32);
#pragma unroll
            for (int w = 0; w < 18; w++) nx[1][w] = __ldg(pb + w * 32);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const bool esc = (cw[17] >> (8 + h)) & 1u;
            if (esc) { rec = ei; ei++; }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float uf[8];
                const int w = 4 * h + q, c = (int)((cw[17] >> w) & 1u);
                if (!esc) {
                    const int vmin = (int)(short)((cw[16] >> (16 * h)) & 0xffffu); const u32 c0 = cw[2 * w], c1 = cw[2 * w + 1];
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c0 >> (8 * i)) & 255u)) + c), hs);
                        uf[4 + i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c1 >> (8 * i)) & 255u)) + c), hs);
                    }
                } else {
                    const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
                }
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) wv[i] = bf16r(uf[i]);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const float* xx = xp + (size_t)t * ldx;
                    a0[t] = __fmaf_rn(wv[0], xx[0], a0[t]); a1[t] = __fmaf_rn(wv[1], xx[1], a1[t]);
                    a0[t] = __fmaf_rn(wv[2], xx[2], a0[t]); a1[t] = __fmaf_rn(wv[3], xx[3], a1[t]);
                    a0[t] = __fmaf_rn(wv[4], xx[4], a0[t]); a1[t] = __fmaf_rn(wv[5], xx[5], a1[t]);
                    a0[t] = __fmaf_rn(wv[6], xx[6], a0[t]); a1[t] = __fmaf_rn(wv[7], xx[7], a1[t]);
                }
                xp += 8;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = __fadd_rn(a0[t], a1[t]);
}
)KERNEL" R"KERNEL(
// ---- q4_hci + q4_hcn: injection of the previous block into the streams, then stream norms (+ injection weights).
// mode 1: block output o (a product, reduced here). mode 2: MoE: the routed experts of the token added in bf16 in
// increasing expert index (pairs dn, weights wt, order ord), then the gated shared expert.
struct MkP { const FXJob* tmpl; const int* sel; int npair, KK; const float* X; int ldx, xpair; float* Y; int m, nunits; float* P; int pstride;
             const int* kind; int nseg, pad; };   // kind (may be null): 0 = F1X4 / FX6 / FX8 expert (q4_fwm), 1 = FV2 (q4_fkm), 2 = F1XV (q4_fvm)
__device__ __forceinline__ FXJob mk_job(const MkP& p, int k) {
    FXJob J = p.tmpl[p.sel[k]];
    J.X = p.X + (size_t)(p.xpair ? k : k / p.KK) * p.ldx; J.Y = p.Y + (size_t)k * p.m; J.P = p.P ? p.P + (size_t)k * p.pstride : 0;
    J.ldx = p.ldx; J.ldy = p.m; J.block0 = 0; J.upw = 1; J.nunits = p.nunits;
    return J;
}
// value of row i of pair k (T = 1 per pair): the reduced output, or the ordered reduction of its segment partials
__device__ __forceinline__ float pair_row(const MkP& p, int k, int i) {
    const int nseg = p.nseg;                                // the experts of a layer share their segmentation (checked on the host)
    if (nseg <= 1 || !p.P) return p.Y[(size_t)k * p.m + i];
    const float* P = p.P + (size_t)k * p.pstride; float s = P[i];
    for (int q = 1; q < nseg; q++) s = __fadd_rn(s, P[(size_t)q * p.m + i]);
    return bf16r(s);
}
struct HcnP {
    float* X; const float* injw; int mode; QRed o; MkP dn; const float* wt; const int* ord; QRed sh; const float* sgv;
    const float* nw; float* HN; const float* iw; float* INJ; int H, hc; float eps;
};
#ifndef Q4_HCN
#define Q4_HCN 8192
#endif
#ifndef Q4_XS
#define Q4_XS 0                 // set by the host: 1 when hc * H floats fit the shared memory of a block (CUDA: 48 KB; Metal: 32 KB, so 0 there for Qwen4)
#endif
#if Q4_XS
#define Q4_XV xs
#define Q4_HV xs
#else
#define Q4_XV X
#define Q4_HV HN
#endif
// ---- q4_hci: injection of the previous block into the streams, rows j of token t = blockIdx.x by blocks of blockDim rows
// (blockIdx.y): the partials of the block output are read by the whole card, not by one block per token.
extern "C" __global__ void __launch_bounds__(256) q4_hci(HcnP p) {
    const int t = blockIdx.x, tid = threadIdx.x, H = p.H, hc = p.hc, HC = hc * H;
    float* X = p.X + (size_t)t * HC;
    __shared__ float sj[8], swt[64]; __shared__ int sk[64];
    if (tid < hc) sj[tid] = p.injw[t * hc + tid];
    if (p.mode == 2 && tid < p.dn.KK) { const int k = t * p.dn.KK + p.ord[t * p.dn.KK + tid]; sk[tid] = k; swt[tid] = p.wt[k]; }
    __syncthreads();
    const int j = blockIdx.y * blockDim.x + tid;
    if (j >= H) return;
    float xv[8];
#pragma unroll
    for (int s = 0; s < 8; s++) xv[s] = s < hc ? X[(size_t)s * H + j] : 0.f;
    float blk;
    if (p.mode == 1) blk = qred(p.o, t, j);
    else {
        float y = 0.f; const int KK = p.dn.KK; const bool two = p.dn.nseg == 2 && p.dn.P;
        for (int r0 = 0; r0 < KK; r0 += 4) {                // the rows of four pairs requested together, added in the order ord
            float v[4];
            if (two) {
                float a0[4], a1[4];
#pragma unroll
                for (int a = 0; a < 4; a++) {
                    const float* P = p.dn.P + (size_t)sk[r0 + a < KK ? r0 + a : r0] * p.dn.pstride + j;
                    a0[a] = P[0]; a1[a] = P[p.dn.m];
                }
#pragma unroll
                for (int a = 0; a < 4; a++) v[a] = bf16r(__fadd_rn(a0[a], a1[a]));
            } else {
#pragma unroll
                for (int a = 0; a < 4; a++) v[a] = pair_row(p.dn, sk[r0 + a < KK ? r0 + a : r0], j);
            }
#pragma unroll
            for (int a = 0; a < 4; a++) if (r0 + a < KK) y = bf16r(__fadd_rn(y, bf16r(__fmul_rn(v[a], swt[r0 + a]))));
        }
        const float sg = bf16r(fm_sigmoidf(p.sgv[t]));
        blk = bf16r(__fadd_rn(y, bf16r(__fmul_rn(sg, qred(p.sh, t, j)))));
    }
#pragma unroll
    for (int s = 0; s < 8; s++) if (s < hc) X[(size_t)s * H + j] = bf16r(__fadd_rn(xv[s], bf16r(__fmul_rn(blk, sj[s]))));
}
// ---- q4_hcn: stream norms (+ the injection weights when iw is given: with the fused q4_hcu they are computed there). One
// block per token. The streams are kept in shared memory (Q4_XS: they fit) for the norms, then replaced there by their
// normalised values for the injection-weight dot: those serial sums do not wait for device memory.
extern "C" __global__ void __launch_bounds__(1024) q4_hcn(HcnP p) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, H = p.H, hc = p.hc, HC = hc * H;
    float* X = p.X + (size_t)t * HC; float* HN = p.HN + (size_t)t * HC;
    __shared__ float rs[8];
#if Q4_XS
    __shared__ float xs[Q4_HCN];
    for (int j = tid; j < H; j += blockDim.x) {
        float xv[8];
#pragma unroll
        for (int s = 0; s < 8; s++) xv[s] = s < hc ? X[(size_t)s * H + j] : 0.f;
#pragma unroll
        for (int s = 0; s < 8; s++) if (s < hc) xs[(size_t)s * H + j] = xv[s];
    }
    __syncthreads();
#endif
    if (warp < hc) { const float r = q4_rinv(q4_wss(Q4_XV + (size_t)warp * H, H, lane), H, p.eps); if (lane == 0) rs[warp] = r; }
    __syncthreads();
    for (int j = tid; j < H; j += blockDim.x) {
        float xv[8], nv[8];
#pragma unroll
        for (int s = 0; s < 8; s++) { xv[s] = s < hc ? Q4_XV[(size_t)s * H + j] : 0.f; nv[s] = s < hc ? p.nw[(size_t)s * H + j] : 0.f; }
#pragma unroll
        for (int s = 0; s < 8; s++) if (s < hc) {
            const float v = bf16r(__fmul_rn(__fmul_rn(xv[s], rs[s]), __fadd_rn(1.0f, nv[s])));
            HN[(size_t)s * H + j] = v;
#if Q4_XS
            xs[(size_t)s * H + j] = v;
#endif
        }
    }
    if (!p.iw) return;
    __syncthreads();
    if (warp < hc) {
        const float d = bf16r(q4_cdot(p.iw + (size_t)warp * HC, Q4_HV, HC, lane));
        if (lane == 0) p.INJ[t * hc + warp] = bf16r(__fmul_rn(2.0f, bf16r(fm_sigmoidf(bf16r(__fdiv_rn(d, (float)hc))))));
    }
}
// ---- q4_hcu: second half of a hyper-connection in one launch. One block per quad u (the 32 rows 32 u .. 32 u + 31 of each
// of the hc streams of `up`, FX8), one warp per (stream, segment) -- 8 warps for 4 streams of 2 segments: the 16 pairs of a
// quad are decoded by 8 warps at once instead of one after the other. Each block first activates the `down` outputs of the T
// tokens (s = bf16(silu(bf16(d / hc))), shared memory). Then, in the order of the CPU graph: the segments of a row are
// folded by the stream's first warp, w = bf16(sigmoid(bf16(row))), term = bf16(w * hn); the first warp of the block adds the
// terms in stream order: mixed = bf16((sum over the streams) / hc).
// The hc blocks after the quads (iw given) compute the injection weights of the hyper-connection, one warp per token:
// INJ[t][s] = bf16(2 sigmoid(bf16(bf16(iw_s . hn_t) / hc))) -- a dot of hc * H terms that only needs HN.
// S given: the activated `down` outputs were computed once by q4_hcs (rows t * R + r); otherwise every block reduces the
// segment partials of `down` itself (64 segments on Formic V2 Flash: 64 blocks x T x R x 64 reads, the cost that grew with T)
struct HcuP { FXJob up; QRed d; const float* HN; float* mixed; int H, hc, R; const float* iw; float* INJ; const float* S; };
template <int T>
__device__ __forceinline__ void hcu_body(const HcuP& p) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, H = p.H, hc = p.hc, R = p.R, HC = hc * H;
    const int nseg = p.up.nseg, nq = H / 32, u = blockIdx.x;
    if (u >= nq) {
        const int sd = u - nq;
        for (int t = warp; t < T; t += blockDim.x >> 5) {
            const float d = bf16r(q4_cdot(p.iw + (size_t)sd * HC, p.HN + (size_t)t * HC, HC, lane));
            if (lane == 0) p.INJ[t * hc + sd] = bf16r(__fmul_rn(2.0f, bf16r(fm_sigmoidf(bf16r(__fdiv_rn(d, (float)hc))))));
        }
        return;
    }
    __shared__ float sx[T * 256]; __shared__ float ya[T * 16 * 32];
    if (p.S) {
        for (int r = tid; r < R; r += blockDim.x) {
            float v[T];
#pragma unroll
            for (int t = 0; t < T; t++) v[t] = p.S[(size_t)t * R + r];
#pragma unroll
            for (int t = 0; t < T; t++) sx[t * 256 + r] = v[t];
        }
    } else {
        for (int r = tid; r < R; r += blockDim.x)
#pragma unroll
            for (int t = 0; t < T; t++) sx[t * 256 + r] = bf16r(fm_siluf(bf16r(__fdiv_rn(qred(p.d, t, r), (float)hc))));
    }
    __syncthreads();
    {   const int q = warp / nseg, sg = warp - q * nseg; float a[T];
        q4_seg<T>(p.up, sx, 256, q * nq + u, sg, lane, a);
#pragma unroll
        for (int t = 0; t < T; t++) ya[(t * 16 + warp) * 32 + lane] = a[t];
    }
    __syncthreads();
    if (warp < hc) {                                        // warp = stream here; its slots are [warp * nseg, + nseg)
        float hn[T];                                        // the T stream values requested together
#pragma unroll
        for (int t = 0; t < T; t++) hn[t] = p.HN[(size_t)t * HC + (size_t)warp * H + 32 * u + lane];
#pragma unroll
        for (int t = 0; t < T; t++) {
            float y = ya[(t * 16 + warp * nseg) * 32 + lane];
            for (int g = 1; g < nseg; g++) y = __fadd_rn(y, ya[(t * 16 + warp * nseg + g) * 32 + lane]);
            const float w = bf16r(fm_sigmoidf(bf16r(y)));
            ya[(t * 16 + warp * nseg) * 32 + lane] = bf16r(__fmul_rn(w, hn[t]));
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            float s = 0.f;
            for (int q = 0; q < hc; q++) s = __fadd_rn(s, ya[(t * 16 + q * nseg) * 32 + lane]);
            p.mixed[(size_t)t * H + 32 * u + lane] = bf16r(__fdiv_rn(s, (float)hc));
        }
    }
}
#define KHCU(T) extern "C" __global__ void __launch_bounds__(512) q4_hcu##T(HcuP p) { hcu_body<T>(p); }
KHCU(1) KHCU(2) KHCU(3) KHCU(4) KHCU(5) KHCU(6) KHCU(7) KHCU(8)
// the same result from the reduced outputs of generic products (any placement): grid T, 1024 threads
struct MixP { QRed u; const float* HN; float* mixed; int H, hc; };
extern "C" __global__ void __launch_bounds__(1024) q4_mix(MixP p) {
    const int t = blockIdx.x, H = p.H, hc = p.hc;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float s = 0.f;
        for (int q = 0; q < hc; q++) s = __fadd_rn(s, bf16r(__fmul_rn(bf16r(fm_sigmoidf(qred(p.u, t, q * H + j))), p.HN[(size_t)t * hc * H + (size_t)q * H + j])));
        p.mixed[(size_t)t * H + j] = bf16r(__fdiv_rn(s, (float)hc));
    }
}
// activation of the `down` outputs for the generic path: S[t][r] = bf16(silu(bf16(d / hc)))
struct HcsP { QRed d; float* S; int R, hc; };
extern "C" __global__ void q4_hcs(HcsP p) {                // grid (T, row chunks): blockIdx.y splits the rows of a token
    const int t = blockIdx.x;
    for (int r = blockIdx.y * blockDim.x + threadIdx.x; r < p.R; r += gridDim.y * blockDim.x) p.S[(size_t)t * p.R + r] = bf16r(fm_siluf(bf16r(__fdiv_rn(qred(p.d, t, r), (float)p.hc))));
}
// ---- small dense products: Y[t * ldy + r] = bf16(W_r . X_t), W fp32 (bf16 values); one warp per (row, token)
struct DenseP { const float* W; int rows, n; const float* X; int ldx, T; float* Y; int ldy; };
extern "C" __global__ void __launch_bounds__(256) q4_dense(DenseP p) {
    const int lane = threadIdx.x & 31;
    const int nwb = blockDim.x >> 5;
    for (long long k = (long long)blockIdx.x * nwb + (threadIdx.x >> 5); k < (long long)p.rows * p.T; k += (long long)gridDim.x * nwb) {
        const int r = (int)(k / p.T), t = (int)(k % p.T);
        const float v = q4_cdot(p.W + (size_t)r * p.n, p.X + (size_t)t * p.ldx, p.n, lane);
        if (lane == 0) p.Y[(size_t)t * p.ldy + r] = bf16r(v);
    }
}
)KERNEL" R"KERNEL(
// ---- q4_gdn: Gated DeltaNet of T tokens between the input products (qkv, z) and out_proj. One block per VALUE head h (key
// head kh = h / rep): thread j = column of the kd x vd state of the head, and for j < kd one q and one k channel of its key
// head. Per token: in_proj_a / b (dense), causal conv + SiLU of this block's channels, q / k L2 norms, gates, delta rule,
// RMSNormGated with the z gate -> core. The state (conv history, recurrent state) is updated IN PLACE: every state column is
// owned by one thread; the conv history of the q / k channels is kept once per value head (the rep blocks of a key head
// compute the same q / k from their own copy, so no block reads a history another one has already advanced). A block reads
// and writes one head's state (64 KB) instead of rep of them: half the traffic per multiprocessor. mode 1 (verification
// pass): the state before the pass is saved to (bconv, bssm) and the inputs (qkv, a, b) to the trace; mode 2 (commit of
// n < T tokens): state = replay of the first T traced tokens from the saved state, no output.
struct GdnP {
    const float* X; int ldx; QRed q, z; const float* in_a; const float* in_b; const float* A_log; const float* dt_bias; const float* cw; const float* gw;
    float* conv; float* ssm; float* core; float* bconv; float* bssm; float* trx; float* tra; float* trb;
    int T, H, nk, nv, kd, vd, K, sig, mode; float eps; int h0, pad;      // h0: first value head of this launch (block h is head h0 + h)
};
#ifndef Q4_GB
#define Q4_GB 16                // rows of a state column requested together (FORMIC_Q4_GDN_BATCH)
#endif
// Q4_SREG (compile-time key dim, <= 128 and lin_dv threads <= 128): the column of the state stays in registers for the T tokens
// of the launch -- read once, written once -- instead of being read twice and written once per token in device memory. Same
// operations in the same order: same bits. 0: the column is read from device memory at each token (any geometry).
#ifndef Q4_SREG
#define Q4_SREG 0
#endif
#if Q4_SREG
#define Q4_GDN_LB 128
#else
#define Q4_GDN_LB 512
#endif
extern "C" __global__ void __launch_bounds__(Q4_GDN_LB) q4_gdn(GdnP p) {
    const int h = blockIdx.x + p.h0, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int vd = p.vd, kd = p.kd, nk = p.nk, nv = p.nv, rep = nv / nk, K = p.K, H = p.H;
    const int kh = h / rep, j = tid, KD = nk * kd, C = 2 * KD + nv * vd, CH = 2 * nv * kd + nv * vd;
    const bool qk = j < kd, own = h == kh * rep;            // q / k channels: computed by every value head of the key head, traced by the first
    const int cv = 2 * KD + h * vd + j, cq = kh * kd + j, ck = KD + kh * kd + j;                    // channels: qkv product, conv weights, trace
    const int ov = 2 * nv * kd + h * vd + j, oq = h * kd + j, ok = nv * kd + h * kd + j;            // slots of the conv history [K - 1][CH]
    __shared__ float qs[128], ks[128], tq[512], red[32], sc[2], gt[2], ab[2];
    float hvv[16], hq[16], hk[16];
    const float* cs = p.mode == 2 ? p.bconv : p.conv;
    // the recurrent state is updated in place in device memory: column j of the kd x vd state of head h belongs to this thread
    // (rows read by the threads of the block side by side). mode 1: saved first; mode 2: restarted from the saved copy.
    float* Sg = p.ssm + (size_t)h * kd * vd + j;
    if (p.mode == 1 || p.mode == 2) {
        float* Sb = p.bssm + (size_t)h * kd * vd + j; float* src = p.mode == 1 ? Sg : Sb; float* dst = p.mode == 1 ? Sb : Sg;
        for (int i = 0; i < kd; i += Q4_GB) {
            float v[Q4_GB];
#pragma unroll
            for (int u = 0; u < Q4_GB; u++) v[u] = src[(size_t)(i + u < kd ? i + u : i) * vd];
#pragma unroll
            for (int u = 0; u < Q4_GB; u++) if (i + u < kd) dst[(size_t)(i + u) * vd] = v[u];
        }
    }
#if Q4_SREG
    float Sr[Q4_SREG];
#pragma unroll
    for (int i = 0; i < Q4_SREG; i++) Sr[i] = Sg[(size_t)i * vd];
#endif
    for (int q = 0; q < K - 1; q++) { hvv[q] = cs[(size_t)q * CH + ov]; if (qk) { hq[q] = cs[(size_t)q * CH + oq]; hk[q] = cs[(size_t)q * CH + ok]; } }
    if (p.mode == 1)
        for (int q = 0; q < K - 1; q++) { p.bconv[(size_t)q * CH + ov] = hvv[q]; if (qk) { p.bconv[(size_t)q * CH + oq] = hq[q]; p.bconv[(size_t)q * CH + ok] = hk[q]; } }
    const float qscale = __fdiv_rn(1.0f, __fsqrt_rn((float)kd));
    const float* wv = p.cw + (size_t)cv * K; const float* wq = p.cw + (size_t)cq * K; const float* wk = p.cw + (size_t)ck * K;
    for (int t = 0; t < p.T; t++) {
        // inputs of the token: its channels of the qkv product, a and b of the value head (warps 0 and 1)
        float xv, xq = 0.f, xk = 0.f, zg = 0.f;
        if (p.mode == 2) { xv = p.trx[(size_t)t * C + cv]; if (qk) { xq = p.trx[(size_t)t * C + cq]; xk = p.trx[(size_t)t * C + ck]; } }
        else if (p.q.nseg <= 16 && p.z.nseg <= 16) {        // the partials of the three rows and of the z gate requested together
            float va[16], vb[16], vc[16], vz[16];
            qred_ld16(p.q, t, cv, va); if (qk) { qred_ld16(p.q, t, cq, vb); qred_ld16(p.q, t, ck, vc); }
            qred_ld16(p.z, t, h * vd + j, vz);
            xv = qred_sum16(p.q, va); if (qk) { xq = qred_sum16(p.q, vb); xk = qred_sum16(p.q, vc); }
            zg = qred_sum16(p.z, vz);
        } else { xv = qred(p.q, t, cv); if (qk) { xq = qred(p.q, t, cq); xk = qred(p.q, t, ck); } zg = qred(p.z, t, h * vd + j); }
        if (p.mode == 1) { p.trx[(size_t)t * C + cv] = xv; if (qk && own) { p.trx[(size_t)t * C + cq] = xq; p.trx[(size_t)t * C + ck] = xk; } }
        if (warp < 2) {
            float d;
            if (p.mode == 2) d = (warp ? p.trb : p.tra)[(size_t)t * nv + h];
            else d = bf16r(q4_cdot((warp ? p.in_b : p.in_a) + (size_t)h * H, p.X + (size_t)t * p.ldx, H, lane));
            if (lane == 0) { ab[warp] = d; if (p.mode == 1) (warp ? p.trb : p.tra)[(size_t)t * nv + h] = d; }
        }
        // causal conv + SiLU (history oldest first), then the history shifts
        float sv = 0.f, sq = 0.f, sk = 0.f;
        for (int q = 0; q < K - 1; q++) { sv = __fadd_rn(sv, __fmul_rn(wv[q], hvv[q])); if (qk) { sq = __fadd_rn(sq, __fmul_rn(wq[q], hq[q])); sk = __fadd_rn(sk, __fmul_rn(wk[q], hk[q])); } }
        sv = __fadd_rn(sv, __fmul_rn(wv[K - 1], xv));
        const float av = bf16r(fm_siluf(bf16r(sv)));
        for (int q = 0; q + 1 < K - 1; q++) hvv[q] = hvv[q + 1];
        hvv[K - 2] = xv;
        if (qk) {
            sq = __fadd_rn(sq, __fmul_rn(wq[K - 1], xq)); sk = __fadd_rn(sk, __fmul_rn(wk[K - 1], xk));
            qs[j] = bf16r(fm_siluf(bf16r(sq))); ks[j] = bf16r(fm_siluf(bf16r(sk)));
            for (int q = 0; q + 1 < K - 1; q++) { hq[q] = hq[q + 1]; hk[q] = hk[q + 1]; }
            hq[K - 2] = xq; hk[K - 2] = xk;
        }
        __syncthreads();
        if (warp == 0) {
            const float s0 = q4_wss(qs, kd, lane), s1 = q4_wss(ks, kd, lane);
            if (lane == 0) { sc[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(s0, 1e-6f))); sc[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(s1, 1e-6f))); }
        }
        if (j == 0) {
            const float bt = bf16r(fm_sigmoidf(ab[1]));
            const float g = __fmul_rn(-fm_expf(p.A_log[h]), fm_softplusf(__fadd_rn(ab[0], p.dt_bias[h])));
            gt[0] = fm_expf(g); gt[1] = bt;
        }
        __syncthreads();
        float qn = 0.f, kn = 0.f;
        if (qk) { qn = __fmul_rn(__fmul_rn(qs[j], sc[0]), qscale); kn = __fmul_rn(ks[j], sc[1]); }
        __syncthreads();
        if (qk) { qs[j] = qn; ks[j] = kn; }
        __syncthreads();
        const float dec = gt[0], bt = gt[1];
        // delta rule in two sweeps over the column: the decayed value S * dec is recomputed in the second (same product, same bits)
        // (the column is asked for Q4_GB rows at a time: the sums below keep their order, the loads no longer set the pace)
        float kv = 0.f, oo = 0.f;
#if Q4_SREG
#pragma unroll
        for (int i = 0; i < Q4_SREG; i++) kv = __fadd_rn(kv, __fmul_rn(__fmul_rn(Sr[i], dec), ks[i]));
        const float dl = __fmul_rn(__fsub_rn(av, kv), bt);
#pragma unroll
        for (int i = 0; i < Q4_SREG; i++) { const float sn_ = __fadd_rn(__fmul_rn(Sr[i], dec), __fmul_rn(ks[i], dl)); Sr[i] = sn_; oo = __fadd_rn(oo, __fmul_rn(sn_, qs[i])); }
#else
        for (int i = 0; i < kd; i += Q4_GB) {
            float v[Q4_GB];
#pragma unroll
            for (int u = 0; u < Q4_GB; u++) v[u] = Sg[(size_t)(i + u < kd ? i + u : i) * vd];
#pragma unroll
            for (int u = 0; u < Q4_GB; u++) if (i + u < kd) kv = __fadd_rn(kv, __fmul_rn(__fmul_rn(v[u], dec), ks[i + u]));
        }
        const float dl = __fmul_rn(__fsub_rn(av, kv), bt);
        for (int i = 0; i < kd; i += Q4_GB) {
            float v[Q4_GB];
#pragma unroll
            for (int u = 0; u < Q4_GB; u++) v[u] = Sg[(size_t)(i + u < kd ? i + u : i) * vd];
#pragma unroll
            for (int u = 0; u < Q4_GB; u++) if (i + u < kd) {
                const float sn_ = __fadd_rn(__fmul_rn(v[u], dec), __fmul_rn(ks[i + u], dl)); Sg[(size_t)(i + u) * vd] = sn_; oo = __fadd_rn(oo, __fmul_rn(sn_, qs[i + u]));
            }
        }
#endif
        if (p.mode != 2) {
            const float tmp = bf16r(oo);
            tq[tid] = __fmul_rn(tmp, tmp);
            __syncthreads();
            if (j < 32) { float pp = 0.f; for (int q = j; q < vd; q += 32) pp = __fadd_rn(pp, tq[q]); red[j] = pp; }
            __syncthreads();
            if (j == 0) { float s = red[0]; for (int k = 1; k < 32; k++) s = __fadd_rn(s, red[k]); gt[0] = q4_rinv(s, vd, p.eps); }
            __syncthreads();
            const float hn = bf16r(__fmul_rn(tmp, gt[0]));
            const float whh = bf16r(__fmul_rn(p.gw[j], hn));
            p.core[(size_t)t * nv * vd + (size_t)h * vd + j] = bf16r(__fmul_rn(whh, p.sig ? fm_sigmoidf(zg) : fm_siluf(zg)));
        }
        __syncthreads();
    }
#if Q4_SREG
#pragma unroll
    for (int i = 0; i < Q4_SREG; i++) Sg[(size_t)i * vd] = Sr[i];
#endif
    for (int q = 0; q < K - 1; q++) { p.conv[(size_t)q * CH + ov] = hvv[q]; if (qk) { p.conv[(size_t)q * CH + oq] = hq[q]; p.conv[(size_t)q * CH + ok] = hk[q]; } }
}
// ---- Gated DeltaNet of a block, in three kernels (prompt reading, mode 0): q4_gdn does, token after token, work that does not
// depend on the recurrent state (the partial sums of the qkv / z products, in_proj a / b, the causal conv, the L2 norms, the gates,
// the output norm) with one block per head: on a card of 28 multiprocessors that serial work cost 28 us per token and layer
// (measured, RTX 3060). q4_gdp does it for every (token, head) at once, q4_gdr keeps only the delta rule token after token, q4_gdo
// normalises the outputs for every (token, head) and moves the conv history. Every value is computed by the same operations in the
// same order as in q4_gdn: same bits. CUDA only (the Metal module keeps q4_gdn), and only with the state column in registers.
#if __CUDA_ARCH__ > 0 && Q4_SREG
struct GdpP {
    const float* X; int ldx; QRed q, z; const float* in_a; const float* in_b; const float* A_log; const float* dt_bias; const float* cw; const float* conv;
    float* gv; float* gz; float* gq; float* gk; float* gg; int T, H, nk, nv, kd, vd, K;
    const float* pa; const float* pb;           // in_a / in_b products of the T rows [T][nv] when computed before (cuBLAS), else null
};
// grid (T, value heads), vd threads: thread j = value channel j of the head and, for j < kd, q / k channel j of its key head
extern "C" __global__ void __launch_bounds__(128) q4_gdp(GdpP p) {
    const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x, lane = j & 31, warp = j >> 5;
    const int vd = p.vd, kd = p.kd, nk = p.nk, nv = p.nv, rep = nv / nk, K = p.K, H = p.H;
    const int kh = h / rep, KD = nk * kd, CH = 2 * nv * kd + nv * vd;
    const bool qk = j < kd, own = h == kh * rep;
    const int cv = 2 * KD + h * vd + j, cq = kh * kd + j, ck = KD + kh * kd + j;
    const int ov = 2 * nv * kd + h * vd + j, oq = h * kd + j, ok = nv * kd + h * kd + j;
    __shared__ float qs[128], ks[128], sc[2], ab[2];
    float xv, xq = 0.f, xk = 0.f, zg;
    if (p.q.nseg <= 16 && p.z.nseg <= 16) {
        float va[16], vb[16], vc[16], vz[16];
        qred_ld16(p.q, t, cv, va); if (qk) { qred_ld16(p.q, t, cq, vb); qred_ld16(p.q, t, ck, vc); }
        qred_ld16(p.z, t, h * vd + j, vz);
        xv = qred_sum16(p.q, va); if (qk) { xq = qred_sum16(p.q, vb); xk = qred_sum16(p.q, vc); }
        zg = qred_sum16(p.z, vz);
    } else { xv = qred(p.q, t, cv); if (qk) { xq = qred(p.q, t, cq); xk = qred(p.q, t, ck); } zg = qred(p.z, t, h * vd + j); }
    if (p.pa) { if (j < 2) ab[j] = (j ? p.pb : p.pa)[(size_t)t * p.nv + h]; }           // products made before (bf16 values)
    else if (warp < 2) {
        const float d = bf16r(q4_cdot((warp ? p.in_b : p.in_a) + (size_t)h * H, p.X + (size_t)t * p.ldx, H, lane));
        if (lane == 0) ab[warp] = d;
    }
    // causal conv: the window of token t is entries t .. t + K - 2 of (history oldest first, then the inputs of the launch)
    const float* wv = p.cw + (size_t)cv * K; const float* wq = p.cw + (size_t)cq * K; const float* wk = p.cw + (size_t)ck * K;
    float sv = 0.f, sq = 0.f, sk = 0.f;
    for (int q = 0; q < K - 1; q++) {
        const int i = t + q; float hv, hq = 0.f, hk = 0.f;
        if (i < K - 1) { hv = p.conv[(size_t)i * CH + ov]; if (qk) { hq = p.conv[(size_t)i * CH + oq]; hk = p.conv[(size_t)i * CH + ok]; } }
        else { const int u = i - (K - 1); hv = qred(p.q, u, cv); if (qk) { hq = qred(p.q, u, cq); hk = qred(p.q, u, ck); } }
        sv = __fadd_rn(sv, __fmul_rn(wv[q], hv)); if (qk) { sq = __fadd_rn(sq, __fmul_rn(wq[q], hq)); sk = __fadd_rn(sk, __fmul_rn(wk[q], hk)); }
    }
    sv = __fadd_rn(sv, __fmul_rn(wv[K - 1], xv));
    const float av = bf16r(fm_siluf(bf16r(sv)));
    if (qk) {
        sq = __fadd_rn(sq, __fmul_rn(wq[K - 1], xq)); sk = __fadd_rn(sk, __fmul_rn(wk[K - 1], xk));
        qs[j] = bf16r(fm_siluf(bf16r(sq))); ks[j] = bf16r(fm_siluf(bf16r(sk)));
    }
    __syncthreads();
    if (warp == 0) {
        const float s0 = q4_wss(qs, kd, lane), s1 = q4_wss(ks, kd, lane);
        if (lane == 0) { sc[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(s0, 1e-6f))); sc[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(s1, 1e-6f))); }
    }
    if (j == 0) {
        const float bt = bf16r(fm_sigmoidf(ab[1]));
        const float g = __fmul_rn(-fm_expf(p.A_log[h]), fm_softplusf(__fadd_rn(ab[0], p.dt_bias[h])));
        p.gg[((size_t)t * nv + h) * 2] = fm_expf(g); p.gg[((size_t)t * nv + h) * 2 + 1] = bt;
    }
    __syncthreads();
    const float qscale = __fdiv_rn(1.0f, __fsqrt_rn((float)kd));
    if (qk && own) { p.gq[(size_t)t * KD + kh * kd + j] = __fmul_rn(__fmul_rn(qs[j], sc[0]), qscale); p.gk[(size_t)t * KD + kh * kd + j] = __fmul_rn(ks[j], sc[1]); }
    p.gv[(size_t)t * nv * vd + h * vd + j] = av; p.gz[(size_t)t * nv * vd + h * vd + j] = zg;
}
// the delta rule, token after token: grid value heads, vd threads (thread j = column j of the state, in registers for the launch);
// the normalised q / k of Q4_GDR_TB tokens are staged in shared memory at a time
#define Q4_GDR_TB 16
struct GdrP { const float* gv; const float* gq; const float* gk; const float* gg; float* ssm; float* go; int T, nk, nv, kd, vd; };
extern "C" __global__ void __launch_bounds__(128) q4_gdr(GdrP p) {
    const int h = blockIdx.x, j = threadIdx.x, vd = p.vd, kd = p.kd, nv = p.nv, kh = h / (nv / p.nk), KD = p.nk * kd, NV = nv * vd;
    __shared__ float qs[Q4_GDR_TB * Q4_SREG], ks[Q4_GDR_TB * Q4_SREG];
    float* Sg = p.ssm + (size_t)h * kd * vd + j;
    float Sr[Q4_SREG];
#pragma unroll
    for (int i = 0; i < Q4_SREG; i++) Sr[i] = Sg[(size_t)i * vd];
    for (int t0 = 0; t0 < p.T; t0 += Q4_GDR_TB) {
        const int nt = min(Q4_GDR_TB, p.T - t0);
        __syncthreads();
        for (int i = j; i < nt * Q4_SREG; i += blockDim.x) {
            const int u = i / Q4_SREG, c = i - u * Q4_SREG; const size_t o = (size_t)(t0 + u) * KD + kh * kd + c;
            qs[i] = p.gq[o]; ks[i] = p.gk[o];
        }
        __syncthreads();
        for (int u = 0; u < nt; u++) {
            const int t = t0 + u; const float* kk = ks + u * Q4_SREG; const float* qq = qs + u * Q4_SREG;
            const float dec = p.gg[((size_t)t * nv + h) * 2], bt = p.gg[((size_t)t * nv + h) * 2 + 1], av = p.gv[(size_t)t * NV + h * vd + j];
            float kv = 0.f, oo = 0.f;
#pragma unroll
            for (int i = 0; i < Q4_SREG; i++) kv = __fadd_rn(kv, __fmul_rn(__fmul_rn(Sr[i], dec), kk[i]));
            const float dl = __fmul_rn(__fsub_rn(av, kv), bt);
#pragma unroll
            for (int i = 0; i < Q4_SREG; i++) { const float sn_ = __fadd_rn(__fmul_rn(Sr[i], dec), __fmul_rn(kk[i], dl)); Sr[i] = sn_; oo = __fadd_rn(oo, __fmul_rn(sn_, qq[i])); }
            p.go[(size_t)t * NV + h * vd + j] = oo;
        }
    }
#pragma unroll
    for (int i = 0; i < Q4_SREG; i++) Sg[(size_t)i * vd] = Sr[i];
}
// The same recurrence for the block reading on the Tensor Cores (not bit-identical): the two dot products of a token by four
// accumulators and fma instead of one serial chain of 128 rounded adds each (the latency of a token / 4). Never the decoding.
// The columns of a head's state are independent (each one's dot products and update only read k, q and its own column): a head
// is split over gridDim.x / nv blocks of vd / split columns (more blocks than the 32 value heads: a big card was mostly idle)
extern "C" __global__ void __launch_bounds__(128) q4_gdrf(GdrP p) {
    const int split = gridDim.x / p.nv, h = blockIdx.x / split, part = blockIdx.x - h * split;
    const int j = part * blockDim.x + threadIdx.x, vd = p.vd, kd = p.kd, nv = p.nv, kh = h / (nv / p.nk), KD = p.nk * kd, NV = nv * vd;
    __shared__ float qs[Q4_GDR_TB * Q4_SREG], ks[Q4_GDR_TB * Q4_SREG];
    float* Sg = p.ssm + (size_t)h * kd * vd + j;
    float Sr[Q4_SREG];
#pragma unroll
    for (int i = 0; i < Q4_SREG; i++) Sr[i] = Sg[(size_t)i * vd];
    for (int t0 = 0; t0 < p.T; t0 += Q4_GDR_TB) {
        const int nt = min(Q4_GDR_TB, p.T - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < nt * Q4_SREG; i += blockDim.x) {
            const int u = i / Q4_SREG, c = i - u * Q4_SREG; const size_t o = (size_t)(t0 + u) * KD + kh * kd + c;
            qs[i] = p.gq[o]; ks[i] = p.gk[o];
        }
        __syncthreads();
        for (int u = 0; u < nt; u++) {
            const int t = t0 + u; const float* kk = ks + u * Q4_SREG; const float* qq = qs + u * Q4_SREG;
            const float dec = p.gg[((size_t)t * nv + h) * 2], bt = p.gg[((size_t)t * nv + h) * 2 + 1], av = p.gv[(size_t)t * NV + h * vd + j];
            float k4[4] = { 0.f, 0.f, 0.f, 0.f }, o4[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int i = 0; i < Q4_SREG; i++) { Sr[i] *= dec; k4[i & 3] = fmaf(Sr[i], kk[i], k4[i & 3]); }
            const float dl = (av - ((k4[0] + k4[1]) + (k4[2] + k4[3]))) * bt;
#pragma unroll
            for (int i = 0; i < Q4_SREG; i++) { Sr[i] = fmaf(kk[i], dl, Sr[i]); o4[i & 3] = fmaf(Sr[i], qq[i], o4[i & 3]); }
            p.go[(size_t)t * NV + h * vd + j] = (o4[0] + o4[1]) + (o4[2] + o4[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < Q4_SREG; i++) Sg[(size_t)i * vd] = Sr[i];
}
// output norm (RMSNormGated with the z gate) of every (token, head), grid (T, value heads), vd threads; the blocks of the last
// token also leave the conv history of their head as q4_gdn does (its last K - 1 entries)
struct GdoP { const float* go; const float* gz; const float* gw; float* core; QRed q; float* conv; int T, nk, nv, kd, vd, K, sig; float eps; };
extern "C" __global__ void __launch_bounds__(128) q4_gdo(GdoP p) {
    const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x, vd = p.vd, kd = p.kd, nk = p.nk, nv = p.nv, K = p.K;
    __shared__ float tq[128], red[32], gt[1];
    const float tmp = bf16r(p.go[(size_t)t * nv * vd + h * vd + j]);
    tq[j] = __fmul_rn(tmp, tmp);
    __syncthreads();
    if (j < 32) { float pp = 0.f; for (int q = j; q < vd; q += 32) pp = __fadd_rn(pp, tq[q]); red[j] = pp; }
    __syncthreads();
    if (j == 0) { float s = red[0]; for (int k = 1; k < 32; k++) s = __fadd_rn(s, red[k]); gt[0] = q4_rinv(s, vd, p.eps); }
    __syncthreads();
    const float hn = bf16r(__fmul_rn(tmp, gt[0]));
    const float whh = bf16r(__fmul_rn(p.gw[j], hn));
    const float zg = p.gz[(size_t)t * nv * vd + h * vd + j];
    p.core[(size_t)t * nv * vd + (size_t)h * vd + j] = bf16r(__fmul_rn(whh, p.sig ? fm_sigmoidf(zg) : fm_siluf(zg)));
    if (t == p.T - 1) {
        const int rep = nv / nk, kh = h / rep, KD = nk * kd, CH = 2 * nv * kd + nv * vd; const bool qk = j < kd;
        const int cv = 2 * KD + h * vd + j, cq = kh * kd + j, ck = KD + kh * kd + j, ov = 2 * nv * kd + h * vd + j, oq = h * kd + j, ok = nv * kd + h * kd + j;
        float nvv[16], nq[16], nkk[16];
        for (int q = 0; q < K - 1; q++) {
            const int i = p.T + q;
            if (i < K - 1) { nvv[q] = p.conv[(size_t)i * CH + ov]; if (qk) { nq[q] = p.conv[(size_t)i * CH + oq]; nkk[q] = p.conv[(size_t)i * CH + ok]; } }
            else { const int u = i - (K - 1); nvv[q] = qred(p.q, u, cv); if (qk) { nq[q] = qred(p.q, u, cq); nkk[q] = qred(p.q, u, ck); } }
        }
        for (int q = 0; q < K - 1; q++) { p.conv[(size_t)q * CH + ov] = nvv[q]; if (qk) { p.conv[(size_t)q * CH + oq] = nq[q]; p.conv[(size_t)q * CH + ok] = nkk[q]; } }
    }
}
#if __CUDA_ARCH__ > 0 && Q4_SREG == 128
// ---- q4_gda + q4_gdb: the Gated DeltaNet of a decoding pass of up to 8 tokens in two launches, same bits as q4_gdn (modes 0 and 1; the
// commit of a part of the pass, mode 2, stays q4_gdn: it finds the same trace and the same saved state). q4_gdn does everything token
// after token, one block per head: 38 us for one token and 14 more for each further one on an RTX 3060, as much on a larger card (nothing
// there follows the number of multiprocessors); here 24 and 4. Only the delta rule depends on the token before: q4_gda prepares every (token, head) at
// once, q4_gdb runs the rule with the column of the state in registers, then the output norms of the T tokens together.
struct GdaP { GdnP g; float* gv; float* gz; float* gq; float* gk; float* gg; };
extern "C" __global__ void __launch_bounds__(128) q4_gda(GdaP a) {              // grid (T, value heads), vd threads: as q4_gdp, and the trace of the inputs
    const GdnP& p = a.g; const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x, lane = j & 31, warp = j >> 5;
    const int vd = p.vd, kd = p.kd, nk = p.nk, nv = p.nv, rep = nv / nk, K = p.K, H = p.H;
    const int kh = h / rep, KD = nk * kd, C = 2 * KD + nv * vd, CH = 2 * nv * kd + nv * vd;
    const bool qk = j < kd, own = h == kh * rep;
    const int cv = 2 * KD + h * vd + j, cq = kh * kd + j, ck = KD + kh * kd + j;
    const int ov = 2 * nv * kd + h * vd + j, oq = h * kd + j, ok = nv * kd + h * kd + j;
    __shared__ float qs[128], ks[128], sc[2], ab[2];
    const float* wv = p.cw + (size_t)cv * K; const float* wq = p.cw + (size_t)cq * K; const float* wk = p.cw + (size_t)ck * K;
    float xv, xq = 0.f, xk = 0.f, zg, cwv[8], cwq[8], cwk[8], hv[8], hq[8], hk[8];
    // everything that comes from the device memory is requested before anything waits for it
#pragma unroll
    for (int q = 0; q < 8; q++) if (q < K) { cwv[q] = wv[q]; if (qk) { cwq[q] = wq[q]; cwk[q] = wk[q]; } }
#pragma unroll
    for (int q = 0; q < 7; q++) if (q < K - 1 && t + q < K - 1) { const size_t o = (size_t)(t + q) * CH; hv[q] = p.conv[o + ov]; if (qk) { hq[q] = p.conv[o + oq]; hk[q] = p.conv[o + ok]; } }
    if (p.q.nseg <= 16 && p.z.nseg <= 16) {
        float va[16], vb[16], vc[16], vz[16];
        qred_ld16(p.q, t, cv, va); if (qk) { qred_ld16(p.q, t, cq, vb); qred_ld16(p.q, t, ck, vc); }
        qred_ld16(p.z, t, h * vd + j, vz);
        xv = qred_sum16(p.q, va); if (qk) { xq = qred_sum16(p.q, vb); xk = qred_sum16(p.q, vc); }
        zg = qred_sum16(p.z, vz);
    } else { xv = qred(p.q, t, cv); if (qk) { xq = qred(p.q, t, cq); xk = qred(p.q, t, ck); } zg = qred(p.z, t, h * vd + j); }
    p.trx[(size_t)t * C + cv] = xv; if (qk && own) { p.trx[(size_t)t * C + cq] = xq; p.trx[(size_t)t * C + ck] = xk; }
    if (warp < 2) {
        const float d = bf16r(q4_cdot((warp ? p.in_b : p.in_a) + (size_t)h * H, p.X + (size_t)t * p.ldx, H, lane));
        if (lane == 0) { ab[warp] = d; (warp ? p.trb : p.tra)[(size_t)t * nv + h] = d; }
    }
#pragma unroll
    for (int q = 0; q < 7; q++) if (q < K - 1 && t + q >= K - 1) { const int u = t + q - (K - 1); hv[q] = qred(p.q, u, cv); if (qk) { hq[q] = qred(p.q, u, cq); hk[q] = qred(p.q, u, ck); } }
    float sv = 0.f, sq = 0.f, sk = 0.f;
#pragma unroll
    for (int q = 0; q < 7; q++) if (q < K - 1) { sv = __fadd_rn(sv, __fmul_rn(cwv[q], hv[q])); if (qk) { sq = __fadd_rn(sq, __fmul_rn(cwq[q], hq[q])); sk = __fadd_rn(sk, __fmul_rn(cwk[q], hk[q])); } }
    sv = __fadd_rn(sv, __fmul_rn(cwv[K - 1], xv));
    const float av = bf16r(fm_siluf(bf16r(sv)));
    if (qk) {
        sq = __fadd_rn(sq, __fmul_rn(cwq[K - 1], xq)); sk = __fadd_rn(sk, __fmul_rn(cwk[K - 1], xk));
        qs[j] = bf16r(fm_siluf(bf16r(sq))); ks[j] = bf16r(fm_siluf(bf16r(sk)));
    }
    a.gv[(size_t)t * nv * vd + h * vd + j] = av; a.gz[(size_t)t * nv * vd + h * vd + j] = zg;
    __syncthreads();
    if (warp == 0) {
        const float s0 = q4_wss(qs, kd, lane), s1 = q4_wss(ks, kd, lane);
        if (lane == 0) { sc[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(s0, 1e-6f))); sc[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(s1, 1e-6f))); }
    }
    if (j == 32) {
        const float bt = bf16r(fm_sigmoidf(ab[1]));
        const float g = __fmul_rn(-fm_expf(p.A_log[h]), fm_softplusf(__fadd_rn(ab[0], p.dt_bias[h])));
        a.gg[((size_t)t * nv + h) * 2] = fm_expf(g); a.gg[((size_t)t * nv + h) * 2 + 1] = bt;
    }
    __syncthreads();
    const float qscale = __fdiv_rn(1.0f, __fsqrt_rn((float)kd));
    if (qk && own) { a.gq[(size_t)t * KD + kh * kd + j] = __fmul_rn(__fmul_rn(qs[j], sc[0]), qscale); a.gk[(size_t)t * KD + kh * kd + j] = __fmul_rn(ks[j], sc[1]); }
}
extern "C" __global__ void __launch_bounds__(128) q4_gdb(GdaP a) {              // grid (value heads), vd threads: thread j = column j of the state of the head
    const GdnP& p = a.g; const int h = blockIdx.x, j = threadIdx.x, vd = p.vd, kd = p.kd, nk = p.nk, nv = p.nv, rep = nv / nk, K = p.K, T = p.T;
    const int kh = h / rep, KD = nk * kd, NV = nv * vd, C = 2 * KD + NV, CH = 2 * nv * kd + NV;
    const bool qk = j < kd;
    const int cv = 2 * KD + h * vd + j, cq = kh * kd + j, ck = KD + kh * kd + j, ov = 2 * nv * kd + h * vd + j, oq = h * kd + j, ok = nv * kd + h * kd + j;
    __shared__ float qs[8 * 128], ks[8 * 128], av[8 * 128], gg[16], tq[8 * 128], red[8 * 32], rn[8];
    float* Sg = p.ssm + (size_t)h * kd * vd + j; float Sr[128], hvv[8], hq[8], hk[8];
#pragma unroll
    for (int i = 0; i < 128; i++) Sr[i] = Sg[(size_t)i * vd];
#pragma unroll
    for (int q = 0; q < 7; q++) if (q < K - 1) { hvv[q] = p.conv[(size_t)q * CH + ov]; if (qk) { hq[q] = p.conv[(size_t)q * CH + oq]; hk[q] = p.conv[(size_t)q * CH + ok]; } }
    {   float a0[8], b0[8], c0[8];
#pragma unroll
        for (int t = 0; t < 8; t++) if (t < T) { a0[t] = a.gv[(size_t)t * NV + h * vd + j]; if (qk) { b0[t] = a.gq[(size_t)t * KD + kh * kd + j]; c0[t] = a.gk[(size_t)t * KD + kh * kd + j]; } }
#pragma unroll
        for (int t = 0; t < 8; t++) if (t < T) { av[t * 128 + j] = a0[t]; if (qk) { qs[t * 128 + j] = b0[t]; ks[t * 128 + j] = c0[t]; } }
        if (j < 2 * T) gg[j] = a.gg[((size_t)(j >> 1) * nv + h) * 2 + (j & 1)];
    }
    if (p.mode == 1) {                                      // the state and the history before the pass, for a commit of a part of it
        float* Sb = p.bssm + (size_t)h * kd * vd + j;
#pragma unroll
        for (int i = 0; i < 128; i++) Sb[(size_t)i * vd] = Sr[i];
        for (int q = 0; q < K - 1; q++) { p.bconv[(size_t)q * CH + ov] = hvv[q]; if (qk) { p.bconv[(size_t)q * CH + oq] = hq[q]; p.bconv[(size_t)q * CH + ok] = hk[q]; } }
    }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        const float dec = gg[2 * t], bt = gg[2 * t + 1]; const float* kk = ks + t * 128; const float* qq = qs + t * 128; float kv = 0.f, oo = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) kv = __fadd_rn(kv, __fmul_rn(__fmul_rn(Sr[i], dec), kk[i]));
        const float dl = __fmul_rn(__fsub_rn(av[t * 128 + j], kv), bt);
#pragma unroll
        for (int i = 0; i < 128; i++) { const float sn_ = __fadd_rn(__fmul_rn(Sr[i], dec), __fmul_rn(kk[i], dl)); Sr[i] = sn_; oo = __fadd_rn(oo, __fmul_rn(sn_, qq[i])); }
        av[t * 128 + j] = bf16r(oo);                        // this thread's own cell: read above
    }
#pragma unroll
    for (int i = 0; i < 128; i++) Sg[(size_t)i * vd] = Sr[i];
    // the conv history after the pass: its last K - 1 inputs
    for (int q = 0; q < K - 1; q++) {
        const int i = T + q; float xv, xq = 0.f, xk = 0.f;
        if (i < K - 1) { xv = hvv[i]; if (qk) { xq = hq[i]; xk = hk[i]; } }
        else { const size_t o = (size_t)(i - (K - 1)) * C; xv = p.trx[o + cv]; if (qk) { xq = p.trx[o + cq]; xk = p.trx[o + ck]; } }
        p.conv[(size_t)q * CH + ov] = xv; if (qk) { p.conv[(size_t)q * CH + oq] = xq; p.conv[(size_t)q * CH + ok] = xk; }
    }
    // RMSNormGated of the T outputs
    for (int t = 0; t < T; t++) { const float tmp = av[t * 128 + j]; tq[t * 128 + j] = __fmul_rn(tmp, tmp); }
    __syncthreads();
    if (j < 32) for (int t = 0; t < T; t++) { float pp = 0.f; for (int q = j; q < vd; q += 32) pp = __fadd_rn(pp, tq[t * 128 + q]); red[t * 32 + j] = pp; }
    __syncthreads();
    if (j < T) { const float* rr = red + j * 32; float s = rr[0]; for (int k = 1; k < 32; k++) s = __fadd_rn(s, rr[k]); rn[j] = q4_rinv(s, vd, p.eps); }
    __syncthreads();
    const float gw = p.gw[j];
    for (int t = 0; t < T; t++) {
        const float hn = bf16r(__fmul_rn(av[t * 128 + j], rn[t])), whh = bf16r(__fmul_rn(gw, hn)), zg = a.gz[(size_t)t * NV + h * vd + j];
        p.core[(size_t)t * NV + (size_t)h * vd + j] = bf16r(__fmul_rn(whh, p.sig ? fm_sigmoidf(zg) : fm_siluf(zg)));
    }
}
#endif
#endif
)KERNEL" R"KERNEL(
// ---- QSA: preparation of the tokens of the pass. Grid (T, nh + nkv + ih + 1), one warp per vector:
//   [0, nh)            query head: rmsnorm + rope -> Qr                                   (tokens >= t_out only)
//   [nh, nh + nkv)     key head: rmsnorm + rope -> KV cache; value head -> KV cache
//   [.., + ih)         index query: rmsnorm + rope (first rot_dim values) -> Iqn         (tokens >= t_out only)
//   last               index key -> cache; if the entry completes a group of G entries: group key = rope(norm(mean)) at the
//                      rope position of the group's first entry (tables csg / sng computed on the host)
// The tokens are the entries pos[0] + t of the cache. rope: one record of ldr floats per token, computed on the host:
// [cos | sin] of the token's position, then [cos | sin] of the first position of the group the token completes (rd each).
// The q product holds the rows of the tokens >= t_out only (row t - t_out).
struct QprepP {
    QRed q, k, v; const float* IQ; int ldiq; const float* qn; const float* kn; const float* iqn; const float* ikn;
    const float* rope; int ldr; float* Qr; float* Iqn; u16* kc; u16* vc; u16* ik; float* kg;
    const int* pos; int T, nh, nkv, hd, rd, ih, ihd, G, t_out; float eps;
    int ldc;                                    // > 0: the rows are chunks of 8 rows ldc floats apart (the block reading's pass inputs)
};
__device__ __forceinline__ void q4_nrope(float* tmp, const float* w, int d, int rd, float eps, const float* cs, const float* sn, int lane) {
    // tmp [d] (shared): in place -> rope(rmsnorm_1p(tmp)), bf16 values
    const float r = q4_rinv(q4_wss(tmp, d, lane), d, eps);
    __syncwarp();
    for (int i = lane; i < d; i += 32) tmp[i] = bf16r(__fmul_rn(__fmul_rn(tmp[i], r), __fadd_rn(1.0f, w[i])));
    __syncwarp();
    const int half = rd / 2; float o[8]; int n = 0;
    for (int i = lane; i < rd; i += 32) { const float rot = i < half ? -tmp[i + half] : tmp[i - half]; o[n++] = bf16r(__fadd_rn(bf16r(__fmul_rn(tmp[i], cs[i])), bf16r(__fmul_rn(rot, sn[i])))); }
    __syncwarp();
    n = 0; for (int i = lane; i < rd; i += 32) tmp[i] = o[n++];
    __syncwarp();
}
extern "C" __global__ void __launch_bounds__(32) q4_qprep(QprepP p) {
    const int t = blockIdx.x, b = blockIdx.y, lane = threadIdx.x, hd = p.hd, ihd = p.ihd, rd = p.rd;
    const int e = p.pos[0] + t;
    const float* cs = p.ldc > 0 ? p.rope + (size_t)(t >> 3) * p.ldc + (size_t)(t & 7) * p.ldr : p.rope + (size_t)t * p.ldr; const float* sn = cs + rd;
    __shared__ float tmp[512];
    if (b < p.nh) {
        if (t < p.t_out) return;
        for (int i = lane; i < hd; i += 32) tmp[i] = qred(p.q, t - p.t_out, b * 2 * hd + i);
        __syncwarp();
        q4_nrope(tmp, p.qn, hd, rd, p.eps, cs, sn, lane);
        float* o = p.Qr + ((size_t)(t - p.t_out) * p.nh + b) * hd;
        for (int i = lane; i < hd; i += 32) o[i] = tmp[i];
    } else if (b < p.nh + p.nkv) {
        const int g = b - p.nh;
        for (int i = lane; i < hd; i += 32) tmp[i] = qred(p.k, t, g * hd + i);
        __syncwarp();
        q4_nrope(tmp, p.kn, hd, rd, p.eps, cs, sn, lane);
        const size_t o = ((size_t)e * p.nkv + g) * hd;
        for (int i = lane; i < hd; i += 32) { p.kc[o + i] = q4_bits(tmp[i]); p.vc[o + i] = q4_bits(qred(p.v, t, g * hd + i)); }
    } else if (b < p.nh + p.nkv + p.ih) {
        if (t < p.t_out) return;
        const int h = b - p.nh - p.nkv;
        for (int i = lane; i < ihd; i += 32) tmp[i] = p.IQ[(size_t)t * p.ldiq + (size_t)h * ihd + i];
        __syncwarp();
        q4_nrope(tmp, p.iqn, ihd, rd, p.eps, cs, sn, lane);
        float* o = p.Iqn + ((size_t)(t - p.t_out) * p.ih + h) * ihd;
        for (int i = lane; i < ihd; i += 32) o[i] = tmp[i];
    } else {
        const float* src = p.IQ + (size_t)t * p.ldiq + (size_t)p.ih * ihd;
        for (int i = lane; i < ihd; i += 32) p.ik[(size_t)e * ihd + i] = q4_bits(src[i]);
        if ((e + 1) % p.G) return;
        const int g = e / p.G;
        for (int i = lane; i < ihd; i += 32) {
            float s = 0.f;
            for (int q = 0; q < p.G; q++) {
                const int eq = g * p.G + q, tq = eq - p.pos[0];
                // entries of this pass are read from the projection (the same bf16 values the other blocks are storing)
                const float v = tq >= 0 ? q4_bf(q4_bits(p.IQ[(size_t)tq * p.ldiq + (size_t)p.ih * ihd + i])) : q4_bf(p.ik[(size_t)eq * ihd + i]);
                s = __fadd_rn(s, v);
            }
            tmp[i] = bf16r(__fdiv_rn(s, (float)p.G));
        }
        __syncwarp();
        q4_nrope(tmp, p.ikn, ihd, rd, p.eps, cs + 2 * rd, cs + 3 * rd, lane);
        for (int i = lane; i < ihd; i += 32) p.kg[(size_t)g * ihd + i] = tmp[i];
    }
}
// ---- QSA indexer selection (launched only when a query of the pass has more complete groups than the budget): per query
// token, the score of every complete group (sum over the index heads of relu(q_h . k_group) / sqrt(hd)), the kmax best
// (ties: lowest group first) and the list of the visible entries in ascending order: the selected groups' entries, then
// the entries after the last complete group.
struct QselP { const float* Iqn; const float* kg; const int* pos; int t_out, ih, ihd, G, kmax; float* scg; int ldscg; int* vis; int* nvis; int ldvis; };
// scores: grid (query token, chunk of 32 groups), one warp per group: the ihd values of the group key are read once, 32 per
// load (lane = element % 32: the lanes are the 32 accumulators of the CPU dot, q4_cred folds them), for the ih index heads
extern "C" __global__ void __launch_bounds__(1024) q4_qsc(QselP p) {
    const int to = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5, G = p.G, ihd = p.ihd, nq = p.ih * ihd;
    const int e = p.pos[0] + p.t_out + to, cg = (e + 1) / G, g0 = blockIdx.y * nw, g = g0 + warp, nc = ihd / 32;
    if (cg <= p.kmax || g0 >= cg) return;
    __shared__ float siq[2048];
    float kv[16];
    if (g < cg) {
        const float* key = p.kg + (size_t)g * ihd + lane;
#pragma unroll
        for (int c = 0; c < 16; c++) kv[c] = c < nc ? key[32 * c] : 0.f;
    }
    const float* iq = p.Iqn + (size_t)to * nq;
    for (int i = tid; i < nq; i += blockDim.x) siq[i] = iq[i];
    __syncthreads();
    if (g >= cg) return;
    const float dv = __fsqrt_rn((float)ihd); float sm = 0.f;
    for (int h = 0; h < p.ih; h++) {
        const float* q = siq + (size_t)h * ihd + lane; float a = 0.f;
#pragma unroll
        for (int c = 0; c < 16; c++) if (c < nc) a = __fmaf_rn(q[32 * c], kv[c], a);
        const float d = q4_cred(a, lane);
        sm = __fadd_rn(sm, d > 0.f ? d : 0.f);
    }
    if (lane == 0) p.scg[(size_t)to * p.ldscg + g] = __fdiv_rn(sm, dv);
}
// the indexer scores of a stage from a GEMM (block reading with cuBLAS): C [(row, head)][group of the tile] = the dot products,
// then score = sum over the heads of relu / sqrt(hd), as q4_qsc, for the complete groups of each row. grid (rows, chunks of 256)
struct QsumP { const float* C; int ldc, ih, G, kmax, g0, ng; const int* pos; float* scg; int ldscg; float dv; };
extern "C" __global__ void __launch_bounds__(256) q4_qsum(QsumP p) {
    const int to = blockIdx.x, e = p.pos[0] + to, cg = (e + 1) / p.G;
    if (cg <= p.kmax) return;
    const int g1 = min(cg, p.g0 + p.ng);
    for (int g = p.g0 + blockIdx.y * blockDim.x + threadIdx.x; g < g1; g += gridDim.y * blockDim.x) {
        float sm = 0.f;
        for (int h = 0; h < p.ih; h++) { const float d = p.C[((size_t)to * p.ih + h) * p.ldc + (g - p.g0)]; sm = __fadd_rn(sm, d > 0.f ? d : 0.f); }
        p.scg[(size_t)to * p.ldscg + g] = __fdiv_rn(sm, p.dv);
    }
}
// selection: one block of 1024 threads per query token. The threshold (the kmax-th largest score) is found on the score
// bits (scores are >= +0, so their bit patterns are ordered), 4 bits per round from the top: every thread counts, among the
// groups of its contiguous chunk, those at or above each of the 15 candidate prefixes; the counts are summed over the warp
// by shuffles and over the warps through shared memory (no atomic). Then prefix counts in thread order (= group order).
extern "C" __global__ void __launch_bounds__(1024) q4_qsel(QselP p) {
    const int to = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = p.G, nt = blockDim.x, nw = nt >> 5;
    const int e = p.pos[0] + p.t_out + to, cg = (e + 1) / G;
    int* vis = p.vis + (size_t)to * p.ldvis;
    __shared__ int wc[32 * 16], tot[16], wt[32];
    if (cg <= p.kmax) {                                    // every complete group is kept: all the entries <= e
        for (int i = tid; i <= e; i += nt) vis[i] = i;
        if (tid == 0) p.nvis[to] = e + 1;
        return;
    }
    const float* sc = p.scg + (size_t)to * p.ldscg;
    const int L = (cg + nt - 1) / nt, g0 = min(cg, tid * L), g1 = min(cg, g0 + L);
    unsigned prefix = 0u;
    for (int sft = 28; sft >= 0; sft -= 4) {
        int c[16];
#pragma unroll
        for (int d = 0; d < 16; d++) c[d] = 0;
        for (int g = g0; g < g1; g++) {
            const unsigned b = __float_as_uint(sc[g]);
#pragma unroll
            for (int d = 1; d < 16; d++) c[d] += b >= (prefix | ((unsigned)d << sft));
        }
#pragma unroll
        for (int d = 1; d < 16; d++) { const int x = q4_wsumi(c[d], lane); if (lane == 0) wc[warp * 16 + d] = x; }
        __syncthreads();
        if (tid >= 1 && tid < 16) { int a = 0; for (int w = 0; w < nw; w++) a += wc[w * 16 + tid]; tot[tid] = a; }
        __syncthreads();
        int dsel = 0;                                       // the counts decrease with the digit: the largest one that leaves kmax scores
#pragma unroll
        for (int d = 1; d < 16; d++) if (tot[d] >= p.kmax) dsel = d;
        prefix |= (unsigned)dsel << sft;
    }
    // selected = score above the threshold, or equal to it among the `need` lowest group indices
    const unsigned thr = prefix;
    int cgt = 0, ceq = 0;
    for (int g = g0; g < g1; g++) { const unsigned b = __float_as_uint(sc[g]); cgt += b > thr; ceq += b == thr; }
    const int xe = q4_wscan(ceq, lane), xg = q4_wsumi(cgt, lane);
    __syncthreads();
    if (lane == 31) wt[warp] = xe;
    if (lane == 0) wc[warp] = xg;
    __syncthreads();
    int eqb = xe - ceq, ngt = 0;                            // equal scores in the chunks before this one; scores above the threshold
    for (int w = 0; w < nw; w++) { if (w < warp) eqb += wt[w]; ngt += wc[w]; }
    const int need = p.kmax - ngt;
    int eq = eqb, ns = 0;
    for (int g = g0; g < g1; g++) { const unsigned b = __float_as_uint(sc[g]); if (b > thr || (b == thr && eq < need)) ns++; if (b == thr) eq++; }
    const int xs = q4_wscan(ns, lane);
    __syncthreads();
    if (lane == 31) wt[warp] = xs;
    __syncthreads();
    int o = xs - ns; eq = eqb;                              // selected groups before this chunk
    for (int w = 0; w < warp; w++) o += wt[w];
    for (int g = g0; g < g1; g++) {
        const unsigned b = __float_as_uint(sc[g]);
        if (b > thr || (b == thr && eq < need)) { for (int q = 0; q < G; q++) vis[o * G + q] = g * G + q; o++; }
        if (b == thr) eq++;
    }
    if (tid == 0) { int n = p.kmax * G; for (int i = cg * G; i <= e; i++) vis[n++] = i; p.nvis[to] = n; }
}
// ---- QSA attention of each (query token, head) b: scores over the visible entries, softmax (denominator: 32 interleaved
// partials over the visible rank), values by blocks of 128 entries, then the block sums in block order and the output gate.
// Four launches, so that the keys and the values of a long context are read by the whole card and not by one block per
// head: q4_asc (scores: grid (token x kv head, chunk of 32 entries), one warp per key), q4_asm (softmax: one block per b),
// q4_aval (values: grid (b, block of 128 entries), one thread per dimension), q4_aout (block sums, gate: one block per b).
// A key is read once for the nh / nkv query heads that share it. The grids cover the largest
// visible set (budget + group); the blocks beyond the visible entries of their token leave at once.
struct AttnP { const float* Qr; QRed q; const u16* kc; const u16* vc; const int* vis; const int* nvis; int ldvis; const int* pos;
               int t_out, nh, nkv, hd, maxk, nbmax; float scale; float* sc; float* part; float* core; int ldcore; };
// the key is read 32 elements per load (lane = element % 32: the lanes are the 32 accumulators of the CPU dot, q4_cred folds
// them), once for the nh / nkv query heads that share it; one key per warp, 32 keys per block
extern "C" __global__ void __launch_bounds__(1024) q4_asc(AttnP p) {
    const int rq = p.nh / p.nkv, bx = blockIdx.x, to = bx / p.nkv, g = bx % p.nkv, hd = p.hd, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int t = p.t_out + to, e = p.pos[0] + t; const int* vis = p.vis ? p.vis + (size_t)to * p.ldvis : 0; const int nk = vis ? p.nvis[to] : e + 1;
    const int r0 = blockIdx.y * nw, nc = hd / 32, r = r0 + warp;
    if (r0 >= nk) return;
    __shared__ float qsh[4096];
    float kv[16];                                           // this warp's key: requested before the queries are staged
    if (r < nk) {
        const u16* key = p.kc + ((size_t)(vis ? vis[r] : r) * p.nkv + g) * hd + lane;
#pragma unroll
        for (int c = 0; c < 16; c++) kv[c] = c < nc ? q4_bf(key[32 * c]) : 0.f;
    }
    const float* qq = p.Qr + ((size_t)to * p.nh + (size_t)g * rq) * hd;
    for (int i = tid; i < rq * hd; i += blockDim.x) qsh[i] = qq[i];
    __syncthreads();
    if (r >= nk) return;
    for (int hq = 0; hq < rq; hq++) {
        const float* q = qsh + (size_t)hq * hd + lane; float a = 0.f;
#pragma unroll
        for (int c = 0; c < 16; c++) if (c < nc) a = __fmaf_rn(q[32 * c], kv[c], a);
        const float d = __fmul_rn(q4_cred(a, lane), p.scale);
        if (lane == 0) p.sc[((size_t)to * p.nh + (size_t)g * rq + hq) * p.maxk + r] = d;
    }
}
#ifndef Q4_MAXK
#define Q4_MAXK 2052
#endif
extern "C" __global__ void __launch_bounds__(1024) q4_asm(AttnP p) {
    const int b = blockIdx.x, to = b / p.nh, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5, t = p.t_out + to;
    const int e = p.pos[0] + t; const int nk = p.vis ? p.nvis[to] : e + 1;
    float* S = p.sc + (size_t)b * p.maxk;
    __shared__ float ex[Q4_MAXK]; __shared__ float wmx[32]; __shared__ float sden;
    float mx = -__int_as_float(0x7f800000);
    for (int r = tid; r < nk; r += blockDim.x) { const float v = S[r]; ex[r] = v; mx = fmaxf(mx, v); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_sync(0xffffffffu, mx, lane ^ o));
    if (lane == 0) wmx[warp] = mx;
    __syncthreads();
    mx = wmx[0];
    for (int w = 1; w < nw; w++) mx = fmaxf(mx, wmx[w]);
    for (int r = tid; r < nk; r += blockDim.x) ex[r] = fm_expf(__fsub_rn(ex[r], mx));
    __syncthreads();
    if (warp == 0) { const float d = q4_wsum(ex, nk, lane); if (lane == 0) sden = d; }
    __syncthreads();
    const float den = sden;
    for (int r = tid; r < nk; r += blockDim.x) S[r] = bf16r(__fdiv_rn(ex[r], den));           // probabilities, once
}
extern "C" __global__ void __launch_bounds__(512) q4_aval(AttnP p) {
    const int b = blockIdx.x, kb = blockIdx.y, to = b / p.nh, h = b % p.nh, g = h / (p.nh / p.nkv), hd = p.hd, tid = threadIdx.x, t = p.t_out + to;
    const int e = p.pos[0] + t; const int* vis = p.vis ? p.vis + (size_t)to * p.ldvis : 0; const int nk = vis ? p.nvis[to] : e + 1;
    const int r0 = kb * 128, n = min(nk - r0, 128);
    if (n <= 0) return;
    __shared__ float sp[128]; __shared__ int sr[128];
    const float* S = p.sc + (size_t)b * p.maxk;
    for (int r = tid; r < n; r += blockDim.x) { sp[r] = S[r0 + r]; sr[r] = vis ? vis[r0 + r] : r0 + r; }
    __syncthreads();
    const u16* vb = p.vc + (size_t)g * hd + tid; const size_t st = (size_t)p.nkv * hd;
    float sm = 0.f;
    for (int r = 0; r < n; r += 32) {                       // 32 entries of the block requested together, added in entry order
        u16 v[32];
#pragma unroll
        for (int u = 0; u < 32; u++) v[u] = vb[(size_t)sr[r + u < n ? r + u : r] * st];
#pragma unroll
        for (int u = 0; u < 32; u++) if (r + u < n) sm = __fadd_rn(sm, __fmul_rn(sp[r + u], q4_bf(v[u])));
    }
    p.part[((size_t)b * p.nbmax + kb) * hd + tid] = sm;
}
extern "C" __global__ void __launch_bounds__(512) q4_aout(AttnP p) {
    const int b = blockIdx.x, to = b / p.nh, h = b % p.nh, hd = p.hd, i = threadIdx.x, t = p.t_out + to;
    const int e = p.pos[0] + t; const int nk = p.vis ? p.nvis[to] : e + 1, nb = (nk + 127) / 128;
    const float* P = p.part + (size_t)b * p.nbmax * hd + i;
    float acc = P[0]; int kb = 1;
    for (; kb + 8 <= nb; kb += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = P[(size_t)(kb + u) * hd];
#pragma unroll
        for (int u = 0; u < 8; u++) acc = __fadd_rn(acc, v[u]);
    }
    for (; kb < nb; kb++) acc = __fadd_rn(acc, P[(size_t)kb * hd]);
    const float gate = qred(p.q, to, h * 2 * hd + hd + i);              // the q product holds the query tokens only
    p.core[(size_t)to * p.ldcore + (size_t)h * hd + i] = bf16r(__fmul_rn(bf16r(acc), bf16r(fm_sigmoidf(gate))));
}
// ---- QSA attention of the block reading on the Tensor Cores (FORMIC_Q4_READ_TC; never the decoding): q4_asc + q4_asm + q4_aval
// + q4_aout in one launch, for all the rows of a stage (up to Q4_SUB) at once. One block of 4 warps per (query token, kv head);
// the 8 query heads that share the kv head are the 8 columns of the mma, so nothing is padded: scores transposed S^T = K Q^T
// (16 keys x 8 heads per mma tile, k = head dims), online softmax per head, values as O^T += V^T P^T (16 dims x 8 heads, k =
// keys). The visible keys (vis list, or 0 .. e) go by chunks of 16 to the warps in turn, staged in shared memory (keys, then
// values in the same buffer); the four partial results are merged in shared memory, then the output gate as q4_aout.
// bf16 queries, unnormalised bf16 probabilities, fp32 sums in the order of the instructions: NOT bit-identical to the four
// kernels. Head dim 256 and 8 query heads per kv head only (the host checks; other shapes keep the four kernels). The gate
// rows of a wide q product: p.q is the window of row 0 (T = launch width W), row `to` is in window to / W.
#if __CUDA_ARCH__ >= 750
// operands of the attention: bf16, or fp16 on RTX 20 (tc_h, FV2_KERNEL_SRC), where the probabilities (at most 1) are taken 1024 times larger
#if TC_HALF
#define ATC_PS 1024.f
#define ATC_MMA mma_f16_k8
__device__ __forceinline__ u16 atc_h(const float v) { return (u16)tc_h(v); }
__device__ __forceinline__ uint4 atc_h4(const uint4 v) { return make_uint4(tc_b2h(v.x), tc_b2h(v.y), tc_b2h(v.z), tc_b2h(v.w)); }
#else
#define ATC_PS 1.f
#define ATC_MMA mma_bf16_k8
__device__ __forceinline__ u16 atc_h(const float v) { return (u16)(__float_as_uint(v) >> 16); }
__device__ __forceinline__ uint4 atc_h4(const uint4 v) { return v; }
#endif
extern "C" __global__ void __launch_bounds__(128) q4_atc(AttnP p) {
    constexpr int HD = 256, KS = HD / 8, RQ = 8, CK = 16;
    const int bx = blockIdx.x, to = bx / p.nkv, g = bx % p.nkv, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gi = lane >> 2, ti = lane & 3;
    const int t = p.t_out + to, e = p.pos[0] + t; const int* vis = p.vis ? p.vis + (size_t)to * p.ldvis : 0; const int nk = vis ? p.nvis[to] : e + 1;
    __shared__ __align__(16) u16 sq[RQ * HD];                 // the 8 queries, bf16 [head][dim]
    __shared__ __align__(16) u16 sbuf[4][CK * HD];            // per warp: 16 keys, then 16 values, bf16 [key][dim]; at the end O^T partials (fp32)
    __shared__ __align__(16) u16 sp[4][CK * RQ];              // per warp: P^T of the chunk, bf16 [key][head]
    __shared__ float smx[4][RQ], ssm[4][RQ];
    const float* qq = p.Qr + ((size_t)to * p.nh + (size_t)g * RQ) * HD;
    for (int i = tid; i < RQ * HD; i += blockDim.x) sq[i] = atc_h(bf16r(qq[i]));
    __syncthreads();
    u32 qb[KS];                                               // B fragments of Q^T: dims 8 ks + 2 ti (+1) of head gi
#pragma unroll
    for (int ks = 0; ks < KS; ks++) qb[ks] = *(const u32*)(sq + gi * HD + ks * 8 + 2 * ti);
    const float NEG = -__int_as_float(0x7f800000);
    float mr0 = NEG, mr1 = NEG, lr0 = 0.f, lr1 = 0.f;         // running max / sum of heads 2 ti and 2 ti + 1
    float o[HD / 16][4];
#pragma unroll
    for (int mt = 0; mt < HD / 16; mt++) { o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f; }
    u16* kv = sbuf[warp]; u16* pp = sp[warp];
    const size_t kst = (size_t)p.nkv * HD;
    for (int c0 = warp * CK; c0 < nk; c0 += 4 * CK) {
        // keys of the chunk: 16 rows of 256 bf16 = 512 loads of 16 bytes (zeros past the visible keys); the values are
        // requested at the same time into registers (16 per lane: row u, column lane), so that their wait overlaps the
        // scores instead of following them (a block is waiting on device memory most of the time)
        uint4 vr[CK];
#pragma unroll
        for (int u = 0; u < CK; u++) {
            const int kk = c0 + u; uint4 v = make_uint4(0u, 0u, 0u, 0u), w = make_uint4(0u, 0u, 0u, 0u);
            if (kk < nk) { const size_t o = (size_t)(vis ? vis[kk] : kk) * kst + (size_t)g * HD;
                           v = *((const uint4*)(p.kc + o) + lane); w = *((const uint4*)(p.vc + o) + lane); }
            *((uint4*)kv + u * (HD / 8) + lane) = atc_h4(v); vr[u] = w;
        }
        __syncwarp();
        float s[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            const u32 a0 = *(const u32*)(kv + gi * HD + ks * 8 + 2 * ti), a1 = *(const u32*)(kv + (gi + 8) * HD + ks * 8 + 2 * ti);
            ATC_MMA(s, a0, a1, qb[ks]);
        }
        const bool v0 = c0 + gi < nk, v1 = c0 + gi + 8 < nk;   // s[0], s[1]: key gi, heads 2 ti, 2 ti + 1; s[2], s[3]: key gi + 8
        s[0] = v0 ? s[0] * p.scale : NEG; s[1] = v0 ? s[1] * p.scale : NEG; s[2] = v1 ? s[2] * p.scale : NEG; s[3] = v1 ? s[3] * p.scale : NEG;
        float mx0 = fmaxf(s[0], s[2]), mx1 = fmaxf(s[1], s[3]);
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x)); }
        const float mn0 = fmaxf(mr0, mx0), mn1 = fmaxf(mr1, mx1);             // key c0 is visible: the maxima are finite
        const float al0 = mr0 == NEG ? 0.f : fm_expf(mr0 - mn0), al1 = mr1 == NEG ? 0.f : fm_expf(mr1 - mn1);
        const float p00 = v0 ? fm_expf(s[0] - mn0) : 0.f, p01 = v0 ? fm_expf(s[1] - mn1) : 0.f, p10 = v1 ? fm_expf(s[2] - mn0) : 0.f, p11 = v1 ? fm_expf(s[3] - mn1) : 0.f;
        const float r00 = bf16r(p00), r01 = bf16r(p01), r10 = bf16r(p10), r11 = bf16r(p11); float ps0 = r00 + r10, ps1 = r01 + r11;
        const u16 b00 = atc_h(r00 * ATC_PS), b01 = atc_h(r01 * ATC_PS), b10 = atc_h(r10 * ATC_PS), b11 = atc_h(r11 * ATC_PS);
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) { ps0 += __shfl_xor_sync(0xffffffffu, ps0, x); ps1 += __shfl_xor_sync(0xffffffffu, ps1, x); }
        lr0 = lr0 * al0 + ps0; lr1 = lr1 * al1 + ps1; mr0 = mn0; mr1 = mn1;
#pragma unroll
        for (int mt = 0; mt < HD / 16; mt++) { o[mt][0] *= al0; o[mt][1] *= al1; o[mt][2] *= al0; o[mt][3] *= al1; }
        pp[gi * RQ + 2 * ti] = b00; pp[gi * RQ + 2 * ti + 1] = b01; pp[(gi + 8) * RQ + 2 * ti] = b10; pp[(gi + 8) * RQ + 2 * ti + 1] = b11;
        __syncwarp();                                         // every lane is done with the keys: the values take their place
#pragma unroll
        for (int u = 0; u < CK; u++) *((uint4*)kv + u * (HD / 8) + lane) = atc_h4(vr[u]);
        __syncwarp();
#pragma unroll
        for (int kb = 0; kb < CK / 8; kb++) {                 // keys 8 kb .. 8 kb + 7: B = P^T (keys x heads), A = V^T (dims x keys)
            const int k0 = kb * 8 + 2 * ti;
            const u32 b0 = (u32)pp[k0 * RQ + gi] | ((u32)pp[(k0 + 1) * RQ + gi] << 16);
#pragma unroll
            for (int mt = 0; mt < HD / 16; mt++) {
                const int d0 = mt * 16 + gi;
                const u32 a0 = (u32)kv[k0 * HD + d0] | ((u32)kv[(k0 + 1) * HD + d0] << 16);
                const u32 a1 = (u32)kv[k0 * HD + d0 + 8] | ((u32)kv[(k0 + 1) * HD + d0 + 8] << 16);
                ATC_MMA(o[mt], a0, a1, b0);
            }
        }
        __syncwarp();
    }
    // merge the 4 warps: maxima and sums per head, then the O^T partials (fp32, [warp][dim][head]) in the key / value buffers
    if (gi == 0) { smx[warp][2 * ti] = mr0; smx[warp][2 * ti + 1] = mr1; ssm[warp][2 * ti] = lr0; ssm[warp][2 * ti + 1] = lr1; }
    __syncthreads();
    float* ob = (float*)&sbuf[0][0];                          // 4 x 256 x 8 floats = the 32 KB of the four buffers
#pragma unroll
    for (int mt = 0; mt < HD / 16; mt++) {
        const int d0 = mt * 16 + gi; float* w = ob + (size_t)warp * HD * RQ;
        w[d0 * RQ + 2 * ti] = o[mt][0]; w[d0 * RQ + 2 * ti + 1] = o[mt][1]; w[(d0 + 8) * RQ + 2 * ti] = o[mt][2]; w[(d0 + 8) * RQ + 2 * ti + 1] = o[mt][3];
    }
    __syncthreads();
    QRed gq = p.q; int tl = to;
    if (gq.nseg > 1) { const int j = to / gq.T; tl = to - j * gq.T; gq.P += (size_t)j * gq.nseg * gq.T * gq.m; }
    for (int x = tid; x < RQ * HD; x += blockDim.x) {
        const int n = x / HD, i = x % HD, h = g * RQ + n;
        float M = NEG;
        for (int w = 0; w < 4; w++) M = fmaxf(M, smx[w][n]);
        float num = 0.f, den = 0.f;
        for (int w = 0; w < 4; w++) if (smx[w][n] != NEG) { const float f = fm_expf(smx[w][n] - M); num += f * ob[((size_t)w * HD + i) * RQ + n]; den += f * ssm[w][n]; }
        const float acc = den > 0.f ? num / (den * ATC_PS) : 0.f;
        const float gate = qred(gq, tl, h * 2 * HD + HD + i);
        p.core[(size_t)to * p.ldcore + (size_t)h * HD + i] = bf16r(__fmul_rn(bf16r(acc), bf16r(fm_sigmoidf(gate))));
    }
}
#endif
// ---- Block reading with cuBLAS (FORMIC_Q4_READ_BLAS): a matrix resident at fixed width (F1X4, FX8, FX6) written out ONCE per
// block as bf16 [m][n] (row major), then the products of every stage of the block are cuBLAS GEMMs on the Tensor Cores.
// The values are the bf16 weights the other kernels decode (U = 2 v + c, weight = bf16(f32(U) * half_step)); one warp per
// (tile of 32 rows, segment of columns), lane = row, 8 columns per step. X of a product: fp32 rows -> bf16 (q4_tobf).
// (Metal builds too since 2026-12-16: the products then run on the simdgroup matrices of the backend; q4_unpack2 stays CUDA-only)
#if TC_HALF
#define Q4_PAIR(a, b) (tc_h(bf16r(a)) | (tc_h(bf16r(b)) << 16))          // RTX 20: the products of cuBLAS take fp16
#else
#define Q4_PAIR(a, b) ((__float_as_uint(bf16r(a)) >> 16) | (__float_as_uint(bf16r(b)) & 0xffff0000u))
#endif
__device__ __forceinline__ void q4_unpack_u(const FXJob& J, u16* W, const int u, const int lane) {
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, fmt = J.pad0, tiles = (J.m + 31) / 32;
    if (u >= tiles * nseg) return;
    const int tile = u / nseg, seg = u - tile * nseg, row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk), wpp = fmt == 0 ? 9 : fmt == 1 ? 18 : 13;
    const u32* base = J.data + (size_t)tile * J.npairs * wpp * 32 + lane;
    u16* wr = W + (size_t)row * J.n;
    u32 m0 = 0u, m1 = 0u; int cur = -1; bool esc = false;
    for (int j = j0; j < j1; j++) {
        const int p = j >> 3, w = j & 7, h = w >> 2, q = w & 3;
        float uf[8]; int c;
        if (fmt == 0) {                                     // F1X4: 4-bit codes, 9 words per pair
            if (p != cur) { m0 = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (m0 >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            c = (int)((m0 >> (16 + w)) & 1u);
            if (!esc) {
                const u32 code = __ldg(base + ((size_t)p * 9 + w) * 32); const int vmin = (int)(signed char)((m0 >> (8 * h)) & 255u);
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((code >> (4 * i)) & 15u)) + c), hs);
            } else {
                const signed char* e = (const signed char*)(J.exc + (size_t)rec * 8) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
        } else if (fmt == 1) {                              // FX8: 8-bit codes, 18 words per pair
            if (p != cur) { m0 = __ldg(base + ((size_t)p * 18 + 16) * 32); m1 = __ldg(base + ((size_t)p * 18 + 17) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (m1 >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            c = (int)((m1 >> w) & 1u);
            if (!esc) {
                const u32 c0 = __ldg(base + ((size_t)p * 18 + 2 * w) * 32), c1 = __ldg(base + ((size_t)p * 18 + 2 * w + 1) * 32);
                const int vmin = (int)(short)((m0 >> (16 * h)) & 0xffffu);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c0 >> (8 * i)) & 255u)) + c), hs);
                    uf[4 + i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c1 >> (8 * i)) & 255u)) + c), hs);
                }
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
        } else {                                            // FX6: 6-bit codes, 13 words per pair
            if (p != cur) { m0 = __ldg(base + ((size_t)p * 13 + 12) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (m0 >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            c = (int)((m0 >> w) & 1u);
            if (!esc) {
                const int wi = 6 * h + q + (q >> 1);
                const u32 lo = __ldg(base + ((size_t)p * 13 + wi) * 32), hi = __ldg(base + ((size_t)p * 13 + wi + 1) * 32);
                const int vmin = h ? ((int)m0 >> 21) : ((int)(m0 << 11) >> 21);
                const u64 x = (q & 1) ? ((u64)(lo >> 16) | ((u64)hi << 16)) : ((u64)lo | ((u64)(hi & 0xffffu) << 32));
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((u32)(x >> (6 * i)) & 63u)) + c), hs);
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
        }
        if (active) {
            u32 o[4];
#pragma unroll
            for (int i = 0; i < 4; i++) o[i] = Q4_PAIR(uf[2 * i], uf[2 * i + 1]);
            *(uint4*)(wr + 8 * j) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_unpack(const FXJob J, u16* W) { q4_unpack_u(J, W, blockIdx.x * 8 + (threadIdx.x >> 5), threadIdx.x & 31); }
// the routed experts [e0, e0 + gridDim.y) of a layer (their templates tab[e]) written out in bf16, expert e0 + y at W + y * ws
// (the experts of a block on the matrix units, q4_mx_run)
extern "C" __global__ void __launch_bounds__(256) q4_unpack_tab(const FXJob* tab, int e0, u16* W, unsigned long long ws) {
    const FXJob J = tab[e0 + (int)blockIdx.y];
    q4_unpack_u(J, W + (size_t)blockIdx.y * ws, blockIdx.x * 8 + (threadIdx.x >> 5), threadIdx.x & 31);
}
// grouped products from such bf16 experts by plain FFMA (one thread per row, the pairs of its group one after the other): the
// check of the Metal path on CUDA builds (FORMIC_Q4_READ_MX=1), where it replaces fmm_ggemm. Outputs rounded to bf16.
extern "C" __global__ void __launch_bounds__(256) q4_xbg(const u16* W, int e0, int e1, unsigned long long ws, int M, int K, const float* X, int ldx,
                                                         float* Y, const int* grp, int np, int KK, int xpair) {
    const int g = blockIdx.y;
    if (g >= grp[0]) return;
    const int e = grp[16 + 3 * g], cnt = grp[16 + 3 * g + 1], s0 = grp[16 + 3 * g + 2], row = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < e0 || e >= e1 || row >= M) return;
    const u16* w = W + (size_t)(e - e0) * ws + (size_t)row * K;
    const int* pairs = grp + 16 + 3 * np;
    for (int t = 0; t < cnt; t++) {
        const int k = pairs[s0 + t];
        const float* x = X + (size_t)(xpair ? k : k / KK) * ldx;
        float acc = 0.f;
        for (int j = 0; j < K; j++) acc = __fmaf_rn(__uint_as_float(((unsigned)w[j]) << 16), x[j], acc);
        Y[(size_t)k * M + row] = bf16r(acc);
    }
}
#if __CUDA_ARCH__ > 0
// The same, one warp per (tile of 32 rows, pair of 64 columns) instead of per (tile, segment): thousands of warps instead of
// m / 32, so the card is full. An escaped half finds its record as q4_unpack does: from excb[row][segment], one record per
// escaped half started in the segment (a segment may start inside a half); counted again from the segment start (rare).
extern "C" __global__ void __launch_bounds__(256) q4_unpack2(const FXJob J, u16* W) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, fmt = J.pad0, np = J.npairs;
    const int u = blockIdx.x * 8 + warp, tiles = (J.m + 31) / 32;
    if (u >= tiles * np) return;
    const int tile = u / np, p = u - tile * np, row = 32 * tile + lane; const bool active = row < J.m;
    const int wpp = fmt == 0 ? 9 : fmt == 1 ? 18 : 13;
    const u32* base = J.data + (size_t)tile * np * wpp * 32 + lane;
    auto escs = [&](int q) -> u32 {                          // escape flags of the two halves of pair q (bit 0: half 0, bit 1: half 1)
        if (fmt == 0) return (__ldg(base + ((size_t)q * 9 + 8) * 32) >> 24) & 3u;
        if (fmt == 1) return (__ldg(base + ((size_t)q * 18 + 17) * 32) >> 8) & 3u;
        return (__ldg(base + ((size_t)q * 13 + 12) * 32) >> 8) & 3u;
    };
    u32 m0, m1 = 0u;
    if (fmt == 0) m0 = __ldg(base + ((size_t)p * 9 + 8) * 32);
    else if (fmt == 1) { m0 = __ldg(base + ((size_t)p * 18 + 16) * 32); m1 = __ldg(base + ((size_t)p * 18 + 17) * 32); }
    else m0 = __ldg(base + ((size_t)p * 13 + 12) * 32);
    const u32 ef = fmt == 0 ? (m0 >> 24) & 3u : fmt == 1 ? (m1 >> 8) & 3u : (m0 >> 8) & 3u;
    auto rec_of = [&](int j) -> int {                        // record of column block j (its half escaped)
        const int sg = j / J.sbk, j0 = sg * J.sbk; int cnt = 0;
        for (int k = j0; k <= j; k++) if (k == j0 || (k & 3) == 0) cnt += (int)((escs(k >> 3) >> ((k >> 2) & 1)) & 1u);
        return (int)J.excb[(size_t)row * J.nseg + sg] + cnt - 1;
    };
    const float hs = active ? J.hs[row] : 0.f;
    u16* wr = W + (size_t)row * J.n + 64 * p;
#pragma unroll 1
    for (int w = 0; w < 8; w++) {
        const int h = w >> 2, q = w & 3; const bool esc = (ef >> h) & 1u; const int rec = (esc && active) ? rec_of(8 * p + w) : 0;
        float uf[8]; int c;
        if (fmt == 0) {
            c = (int)((m0 >> (16 + w)) & 1u);
            if (!esc) {
                const u32 code = __ldg(base + ((size_t)p * 9 + w) * 32); const int vmin = (int)(signed char)((m0 >> (8 * h)) & 255u);
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((code >> (4 * i)) & 15u)) + c), hs);
            } else {
                const signed char* e = (const signed char*)(J.exc + (size_t)rec * 8) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
        } else if (fmt == 1) {
            c = (int)((m1 >> w) & 1u);
            if (!esc) {
                const u32 c0 = __ldg(base + ((size_t)p * 18 + 2 * w) * 32), c1 = __ldg(base + ((size_t)p * 18 + 2 * w + 1) * 32);
                const int vmin = (int)(short)((m0 >> (16 * h)) & 0xffffu);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c0 >> (8 * i)) & 255u)) + c), hs);
                    uf[4 + i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c1 >> (8 * i)) & 255u)) + c), hs);
                }
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
        } else {
            c = (int)((m0 >> w) & 1u);
            if (!esc) {
                const int wi = 6 * h + q + (q >> 1);
                const u32 lo = __ldg(base + ((size_t)p * 13 + wi) * 32), hi = __ldg(base + ((size_t)p * 13 + wi + 1) * 32);
                const int vmin = h ? ((int)m0 >> 21) : ((int)(m0 << 11) >> 21);
                const u64 x = (q & 1) ? ((u64)(lo >> 16) | ((u64)hi << 16)) : ((u64)lo | ((u64)(hi & 0xffffu) << 32));
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((u32)(x >> (6 * i)) & 63u)) + c), hs);
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
        }
        if (active) {
            u32 o[4];
#pragma unroll
            for (int i = 0; i < 4; i++) o[i] = Q4_PAIR(uf[2 * i], uf[2 * i + 1]);
            *(uint4*)(wr + 8 * w) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}
#endif
// the outputs of a cuBLAS product rounded to bf16 in place, as every product of the engine leaves them (the consumers read
// one-segment outputs as they are): without it the 8K reading of an RTX 3060 moved from the exact reading 4 times more
extern "C" __global__ void q4_rbf(float* Y, unsigned long long n) {
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (unsigned long long)gridDim.x * blockDim.x) Y[k] = bf16r(Y[k]);
}
// the PLE rows of the chunks of a stage, contiguous: row r = chunk r / 8 (bs1 bytes apart, rows after a 16-byte header, auxrec
// floats apart), its first PE floats
extern "C" __global__ void q4_pleg(const float* aux, unsigned long long bs1f, int auxrec, int PE, int rows, float* dst) {
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < (unsigned long long)rows * PE; k += (unsigned long long)gridDim.x * blockDim.x) {
        const int r = (int)(k / PE), j = (int)(k % PE);
        dst[k] = aux[(unsigned long long)(r >> 3) * bs1f + 4 + (unsigned long long)(r & 7) * auxrec + j];
    }
}
// DIAGNOSTIC anchor: 8-bit weights
// fp32 rows (stride ldx) -> bf16 rows (stride n), the inputs of a cuBLAS product
extern "C" __global__ void __launch_bounds__(256) q4_tobf(const float* X, int ldx, u16* Xb, int n, int rows) {
    const size_t tot = (size_t)rows * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / n, k = i - r * n;
        Xb[i] = (u16)Q4_PAIR(X[r * ldx + k], 0.f);
    }
}
// ---- MoE routing of each token (grid T): router logits (read: q4_dense computed them), softmax in fp32 (denominator: 32 interleaved
// partials), top-k by decreasing probability (rank of each expert in the strict order = its turn; ties: lowest expert),
// weights renormalised over the selection and rounded; ord[r] = slot of the r-th smallest selected expert; selection
// counters. Also: the gate logit of the shared expert and its activation bf16(bf16(silu(gate)) * up).
// rp > 0 (FORMIC_Q4_ROUTE_P, dynamic routing): of the KK best experts, those of rank >= kmin are kept only while the probability
// of the better ranked ones stays under the share rp of the probability of the KK; the others get weight 0 (their products still run: the quality of a dynamic routing
// is measured exactly, its speed is not); the weights are renormalised over the kept ones. rp <= 0: the KK experts, as before.
struct RouteP { const float* lgt; const float* X; int ldx, H, E, KK; int* sel; float* wt; int* ord; int* cnt; const float* sgw; float* sgv; QRed g, u; float* sa; int SI; float rp; int kmin; };
extern "C" __global__ void __launch_bounds__(1024) q4_route(RouteP p) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5, E = p.E, K = p.KK, H = p.H;
    const float* x = p.X + (size_t)t * p.ldx;
    __shared__ float lg[512], pr[512], pk[64], wmx[32]; __shared__ int idx[64]; __shared__ float ssum;
    for (int e = tid; e < E; e += blockDim.x) lg[e] = p.lgt[(size_t)t * E + e];              // router logits: computed by q4_dense (bf16)
    for (int i = tid; i < p.SI; i += blockDim.x) p.sa[(size_t)t * p.SI + i] = bf16r(__fmul_rn(bf16r(fm_siluf(qred(p.g, t, i))), qred(p.u, t, i)));
    __syncthreads();
    // maximum of the logits: inside each warp by shuffles, then across the warps (two barriers instead of a tree of ten)
    float mx = -__int_as_float(0x7f800000);
    for (int e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, lg[e]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_sync(0xffffffffu, mx, lane ^ o));
    if (lane == 0) wmx[warp] = mx;
    __syncthreads();
    mx = wmx[0];
    for (int w = 1; w < nw; w++) mx = fmaxf(mx, wmx[w]);
    for (int e = tid; e < E; e += blockDim.x) pr[e] = fm_expf(__fsub_rn(lg[e], mx));
    __syncthreads();
    if (warp == 0) { const float sm = q4_wsum(pr, E, lane); if (lane == 0) ssum = sm; }
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) pr[e] = __fdiv_rn(pr[e], ssum);
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const float v = pr[e]; int rank = 0;
        for (int f = 0; f < E; f++) { const float w = pr[f]; rank += (w > v) || (w == v && f < e); }
        if (rank < K) { idx[rank] = e; pk[rank] = v; }
    }
    __syncthreads();
    // the gate logit of the shared expert, by the last warp while the first threads write the selection
    if (warp == nw - 1) { const float d = bf16r(q4_cdot(p.sgw, x, H, lane)); if (lane == 0) p.sgv[t] = d; }
    if (tid < K) {                                          // slot k = tid: one thread per selected expert (the counters are not awaited one after the other)
        int nkeep = K;                                      // dynamic routing: ranks [0, nkeep) kept
        if (p.rp > 0.f) {                                   // share rp of the probability of the KK examined experts (the router is flat:
            float tk = 0.f;                                 // on Qwen4 the 16 best hold less than half of the whole probability)
            for (int k = 0; k < K; k++) tk = __fadd_rn(tk, pk[k]);
            const float lim = p.rp * tk; float cum = 0.f; nkeep = 0;
            while (nkeep < K && (nkeep < p.kmin || cum < lim)) { cum = __fadd_rn(cum, pk[nkeep]); nkeep++; }
        }
        float tot = 0.f;
        for (int k = 0; k < nkeep; k++) tot = __fadd_rn(tot, pk[k]);
        const int ek = idx[tid]; int rank = 0;
        for (int q = 0; q < K; q++) rank += idx[q] < ek;
        p.sel[t * K + tid] = ek; p.wt[t * K + tid] = tid < nkeep ? bf16r(__fdiv_rn(pk[tid], tot)) : 0.f; p.ord[t * K + rank] = tid;
        if (p.cnt && tid < nkeep) atomicAdd(p.cnt + ek, 1);  // with a dynamic routing: kept experts only (their mean = experts per token)
    }
}
// ---- FX6: the E8 codes at 6 bits. The dense families of Qwen4 (4.8 to 5.4 bits per weight: Gated DeltaNet, QSA, shared
// expert, lm_head, MTP experts) have a range of v inside a 32-column half <= 63 for 97 to 99.9 % of the halves (measured on
// the package): 6.5 bits per weight against 9 in FX8. Per (tile of 32 rows, pair of 64 columns) 13 words x 32 lanes: words
// 6 h .. 6 h + 5 = the 32 codes v - vmin of half h (value i of the half at bits 6 i .. 6 i + 5 of the 192-bit string, so
// block q holds bits 48 q .. 48 q + 47); word 12 = coset bit of block w at bit w, escape flag of half h at bit 8 + h, vmin of
// half 0 in bits 10 .. 20 and of half 1 in bits 21 .. 31 (11 bits, signed). An escaped half (range > 63 or vmin outside 11
// bits) keeps its 32 values as int16 in the exception array, as FX8. Weight = bf16(i2f(2 v + c) * half_step); units,
// segments, products and epilogue are those of fw8_unit: identical bits.
template <int T, bool TC = false>
__device__ __forceinline__ void fw6_unit(const FXJob& J, const int u, const int lane) {
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const int tile = u / nseg, seg = u - tile * nseg;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)tile * J.npairs * 13 * 32 + lane;
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    constexpr int NG = (T + 7) / 8; float dacc[NG][2][4];           // Tensor-Core accumulators (TC): per group of 8 tokens, 2 mma of 16 rows
#pragma unroll
    for (int g = 0; g < NG; g++)
#pragma unroll
        for (int e = 0; e < 4; e++) { dacc[g][0][e] = 0.f; dacc[g][1][e] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    const float* xp = J.X + 8 * j0;
    u32 meta = 0; int cur = -1; bool esc = false;
    auto blk = [&](const u32 lo, const u32 hi, const int w) {       // block w of the current pair from the two words holding its 48 bits
        const int h = w >> 2, q = w & 3, c = (int)((meta >> w) & 1u);
        float uf[8];
        if (!esc) {
            const int vmin = h ? ((int)meta >> 21) : ((int)(meta << 11) >> 21);
            const u64 x = (q & 1) ? ((u64)(lo >> 16) | ((u64)hi << 16)) : ((u64)lo | ((u64)(hi & 0xffffu) << 32));
#pragma unroll
            for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((u32)(x >> (6 * i)) & 63u)) + c), hs);
        } else {
            const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
            for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
        }
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
        if constexpr (TC) {                                          // the block on the Tensor Cores: one mma per group of 8 tokens (fw_prod)
            u32 pk[4];
#pragma unroll
            for (int i = 0; i < 4; i++) pk[i] = pk2(wv[2 * i], wv[2 * i + 1]);       // wv is bf16-valued: the truncation is exact
            fw_prod<T, true>(pk, xp, ldx, lane, threadIdx.x >> 5, dacc, a0, a1);
        } else {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float4* xx = (const float4*)(xp + (size_t)t * ldx);
            const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
            a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
            a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
            a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
            a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
        }
        }
        xp += 8;
    };
    auto one = [&](const int j) {                                  // a block outside a whole pair (head / tail of an unaligned segment)
        const int p = j >> 3, w = j & 7, h = w >> 2, q = w & 3, wi = 6 * h + q + (q >> 1);
        if (p != cur) { meta = __ldg(base + ((size_t)p * 13 + 12) * 32); cur = p; }
        if (j == j0 || (j & 3) == 0) { esc = (meta >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        u32 lo = 0u, hi = 0u;
        if (!esc) { lo = __ldg(base + ((size_t)p * 13 + wi) * 32); hi = __ldg(base + ((size_t)p * 13 + wi + 1) * 32); }
        blk(lo, hi, w);
    };
    int j = j0;
    for (; j < j1 && (j & 7); j++) one(j);
    const int jp = j + ((j1 - j) & ~7);
    u32 nx[13];
    if (j < jp) {
        const u32* pb = base + (size_t)(j >> 3) * (13 * 32);
#pragma unroll
        for (int k = 0; k < 13; k++) nx[k] = __ldg(pb + k * 32);
    }
    for (; j < jp; j += 8) {
        u32 cw[13];
#pragma unroll
        for (int k = 0; k < 13; k++) cw[k] = nx[k];
        if (j + 8 < jp) {                                           // next pair requested before this one is computed
            const u32* pb = base + (size_t)((j >> 3) + 1) * (13 * 32);
#pragma unroll
            for (int k = 0; k < 13; k++) nx[k] = __ldg(pb + k * 32);
        }
        meta = cw[12]; cur = j >> 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esc = (meta >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; }
#pragma unroll
            for (int q = 0; q < 4; q++) { const int wi = 6 * h + q + (q >> 1); blk(cw[wi], cw[wi + 1], 4 * h + q); }
        }
    }
    for (; j < j1; j++) one(j);
    if constexpr (TC) {                                              // as fw_unit: each lane holds 4 results of each mma (2 rows x 2 tokens)
        const int g8 = lane >> 2, c4 = lane & 3;
#pragma unroll
        for (int g = 0; g < NG; g++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 8 * g + 2 * c4 + (e & 1);
                    const int grow = 32 * tile + lr;
                    if (t >= T || grow >= J.m) continue;
                    if (nseg == 1) J.Y[(size_t)t * J.ldy + grow] = bf16r(dacc[g][hh][e]);
                    else J.P[((size_t)seg * T + t) * J.m + grow] = dacc[g][hh][e];
                }
    } else if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }
}
template <int T, bool TC = false>
__device__ void fw6_kernel_body(const FXLaunch& Ls) {             // grid-stride over the (tile, segment) units of the jobs, as fw8
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tot = 0;
    for (int k = 0; k < Ls.njobs; k++) tot += Ls.job[k].nunits;
    const int nwb = blockDim.x >> 5;                      // warps per block: chosen by the launch
    for (int g = blockIdx.x * nwb + warp; g < tot; g += gridDim.x * nwb) {
        int j = 0, u = g;
        while (u >= Ls.job[j].nunits) { u -= Ls.job[j].nunits; j++; }
        fw6_unit<T, TC>(Ls.job[j], u, lane);
    }
}
#define KFW6(T) extern "C" __global__ void __launch_bounds__(256) q4_fw6_t##T(const FXLaunch L) { fw6_kernel_body<T>(L); }
KFW6(1) KFW6(2) KFW6(3) KFW6(4) KFW6(5) KFW6(6) KFW6(7) KFW6(8)
)KERNEL" R"KERNEL(
// ---- routed experts: the (token, expert) pairs of the pass on a job table built in the kernel from the routing (template
// of expert sel[k]); the fw units of the pair (F1X4) or the fw8 units (FX8 experts: MTP block), decode and order unchanged.
extern "C" __global__ void __launch_bounds__(256) q4_fwm(MkP p) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = p.npair * p.nunits, nwb = blockDim.x >> 5;
    int kc = -1; FXJob J;
    for (int g = blockIdx.x * nwb + warp; g < tot; g += gridDim.x * nwb) {
        const int k = g / p.nunits, u = g - k * p.nunits;
        if (p.kind && p.kind[p.sel[k]]) continue;           // FV2 expert (q4_fkm) or F1XV expert (q4_fvm)
        if (k != kc) { J = mk_job(p, k); kc = k; }
        if (p.pad && J.pad0 == 0) continue;                 // block reading: the F1X4 pairs are computed grouped by expert (q4_fwg)
        if (J.pad0 == 2) fw6_unit<1>(J, u, lane); else if (J.pad0) fw8_unit<1>(J, u, lane); else fw_unit<1, false>(J, u, lane, warp);
    }
}
// ---- F1XV experts: the E8 codes at 3 or 4 bits per value, read directly (no entropy decoding). Layout of fxv.inc: per
// (tile of 32 rows, pair of 64 columns) 7 words x 32 lanes -- words 3 h, 3 h + 1: bits 0-1 of the 32 values of half h (value k
// at word 3 h + k / 16, shift 2 (k % 16)); word 3 h + 2: bit 2 of value k at bit k; word 6: vmin of the halves (int8, bits 0-7
// and 8-15), coset bit of block w at bit 16 + w, "wide" flags at bits 24 / 25, escape flags at bits 26 / 27. A wide half
// (range 8 .. 15) takes bit 3 of its values from the next word of the row's wide stream; an escaped half (range > 15) its
// 32 values as int8 from the row's escape stream. v = vmin + A + 4 B + 8 W, weight = bf16(i2f(2 v + c) * half_step).
// The job is an FXJob: data = the planes, exc = [wide stream | escape stream at word pad1], excb = [row x 2] = first wide
// word and first escaped half of the row, then one u16 per (row, segment) = wide words (low byte) and escaped halves (high
// byte) of the row before the segment. Units, segments, products and epilogue are those of fw_unit (one warp per 32-row tile
// and segment; the segments of the routed experts are whole pairs): same values in the same order as the F1X4 view.
#ifndef FWV_RA
#define FWV_RA 1
#endif
__device__ __forceinline__ void fwv_unit(const FXJob& J, const int u, const int lane) {
    const int nseg = J.nseg, npairs = J.npairs, spp = J.sbk >> 3;
    const int tile = u / nseg, seg = u - tile * nseg;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    u32 wi = 0u, ei = 0u;
    if (active) {
        const u32 pf = ((const unsigned short*)(J.excb + 2 * (size_t)J.m))[(size_t)row * nseg + seg];
        wi = J.excb[2 * (size_t)row] + (pf & 255u); ei = J.excb[2 * (size_t)row + 1] + (pf >> 8);
    }
    const int p0 = seg * spp, np = min(npairs, p0 + spp) - p0;
    const u32* base = J.data + ((size_t)tile * npairs + p0) * (7 * 32) + lane;
    const u32* wide = J.exc; const signed char* escs = (const signed char*)(J.exc + J.pad1);
    const float* xp = J.X + 64 * (size_t)p0;
    float a0 = 0.f, a1 = 0.f;
    // read-ahead of FWV_RA pairs (1 measured best on the RTX 2050: a unit is 4 pairs, and many units are in flight)
    u32 nx[FWV_RA][7];
#pragma unroll
    for (int a = 0; a < FWV_RA; a++)
#pragma unroll
        for (int w = 0; w < 7; w++) nx[a][w] = a < np ? __ldg(base + (size_t)a * (7 * 32) + w * 32) : 0u;
    // the next two words of the row's wide stream are requested one pair ahead (a pair uses 0, 1 or 2 of them; two spare
    // words end the stream, so the read stays inside the array): the decode never waits for them
    u32 pw0 = __ldg(wide + wi), pw1 = __ldg(wide + wi + 1);
    for (int p = 0; p < np; p++) {
        u32 cw[7];
#pragma unroll
        for (int w = 0; w < 7; w++) cw[w] = nx[0][w];
#pragma unroll
        for (int a = 0; a + 1 < FWV_RA; a++)
#pragma unroll
            for (int w = 0; w < 7; w++) nx[a][w] = nx[a + 1][w];
        if (p + FWV_RA < np) {                                  // a later pair requested before this one is computed
            const u32* pb = base + (size_t)(p + FWV_RA) * (7 * 32);
#pragma unroll
            for (int w = 0; w < 7; w++) nx[FWV_RA - 1][w] = __ldg(pb + w * 32);
        }
        const u32 meta = cw[6];
        const u32 f0 = (meta >> 24) & 1u, f1 = (meta >> 25) & 1u;
        const u32 ww0 = f0 ? pw0 : 0u, ww1 = f1 ? (f0 ? pw1 : pw0) : 0u;
        wi += f0 + f1;
        if (p + 1 < np) { pw0 = __ldg(wide + wi); pw1 = __ldg(wide + wi + 1); }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const bool ise = (meta >> (26 + h)) & 1u;
            const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
            const u32 ww = h ? ww1 : ww0;
            const signed char* e = escs + (size_t)ei * 32;
            if (ise) ei++;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int c = (int)((meta >> (16 + 4 * h + q)) & 1u);
                float uf[8];
                if (!ise) {
                    // the three planes of the block spread into 8 nibbles (A | B << 2 | W << 3), then read like F1X4 codes
                    u32 x = (cw[3 * h + (q >> 1)] >> (16 * (q & 1))) & 0xffffu, yb = (cw[3 * h + 2] >> (8 * q)) & 255u, yw = (ww >> (8 * q)) & 255u;
                    x = (x | (x << 8)) & 0x00ff00ffu; x = (x | (x << 4)) & 0x0f0f0f0fu; x = (x | (x << 2)) & 0x33333333u;
                    yb = (yb | (yb << 12)) & 0x000f000fu; yb = (yb | (yb << 6)) & 0x03030303u; yb = (yb | (yb << 3)) & 0x11111111u;
                    yw = (yw | (yw << 12)) & 0x000f000fu; yw = (yw | (yw << 6)) & 0x03030303u; yw = (yw | (yw << 3)) & 0x11111111u;
                    const u32 nib = x | (yb << 2) | (yw << 3);
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((nib >> (4 * i)) & 15u)) + c), hs);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[8 * q + i] + c), hs);
                }
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
                const float4 xa = __ldg((const float4*)xp), xb = __ldg((const float4*)xp + 1);
                a0 = __fmaf_rn(wv[0], xa.x, a0); a1 = __fmaf_rn(wv[1], xa.y, a1);
                a0 = __fmaf_rn(wv[2], xa.z, a0); a1 = __fmaf_rn(wv[3], xa.w, a1);
                a0 = __fmaf_rn(wv[4], xb.x, a0); a1 = __fmaf_rn(wv[5], xb.y, a1);
                a0 = __fmaf_rn(wv[6], xb.z, a0); a1 = __fmaf_rn(wv[7], xb.w, a1);
                xp += 8;
            }
        }
    }
    if (active) {
        const float acc = __fadd_rn(a0, a1);
        if (nseg == 1) J.Y[row] = bf16r(acc); else J.P[(size_t)seg * J.m + row] = acc;
    }
}
// the F1XV pairs of the pass (kind 2): the same units and grid as q4_fwm
extern "C" __global__ void __launch_bounds__(256) q4_fvm(MkP p) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = p.npair * p.nunits, nwb = blockDim.x >> 5;
    int kc = -1; FXJob J;
    for (int g = blockIdx.x * nwb + warp; g < tot; g += gridDim.x * nwb) {
        const int k = g / p.nunits, u = g - k * p.nunits;
        if (p.kind[p.sel[k]] != 2) continue;
        if (k != kc) { J = mk_job(p, k); kc = k; }
        fwv_unit(J, u, lane);
    }
}
// ---- Dense products of a block of rows: the fw (F1X4), fw8 (FX8) and fw6 (FX6) kernels for 16 and 32 tokens per launch. One
// decode of the weights serves 16 or 32 rows instead of 8 (the decode is most of a product); per token the two accumulators,
// their order and the segments are those of the kernels of 1 .. 8 tokens: same bits.
#define Q4_WIDE(T) \
    extern "C" __global__ void __launch_bounds__(256) q4_wf4_t##T(const FXLaunch L) { fw_kernel_body<T, false>(L); } \
    extern "C" __global__ void __launch_bounds__(256) q4_wf8_t##T(const FXLaunch L) { fw8_kernel_body<T>(L); } \
    extern "C" __global__ void __launch_bounds__(256) q4_wf6_t##T(const FXLaunch L) { fw6_kernel_body<T>(L); }
Q4_WIDE(16) Q4_WIDE(32)
// The same products on the Tensor Cores (mma bf16 x bf16 -> fp32, as the Formic V1 kernels): the 32 rows x 8 columns of a
// decoded block against 8 tokens in two instructions, and each lane loads its part of the inputs once instead of every row
// loading every input -- one decode then serves 16 to 64 rows for almost nothing. The products are exact (bf16 weights, bf16
// inputs), their sum is rounded in the order of the instruction, not in the order of the reference: the result may differ
// from the reference in the last bit of an fp32 sum. NOT bit-identical: used by the block reading only (its default on the
// cards that have them, FORMIC_Q4_READ_TC=0 for the exact products), never by the decoding.
#if __CUDA_ARCH__ >= 750
#define Q4_WIDEC(T) \
    extern "C" __global__ void __launch_bounds__(256) q4_wc4_t##T(const FXLaunch L) { fw_kernel_body<T, true>(L); } \
    extern "C" __global__ void __launch_bounds__(256) q4_wc8_t##T(const FXLaunch L) { fw8_kernel_body<T, true>(L); } \
    extern "C" __global__ void __launch_bounds__(256) q4_wc6_t##T(const FXLaunch L) { fw6_kernel_body<T, true>(L); }
Q4_WIDEC(16) Q4_WIDEC(32) Q4_WIDEC(64)
#endif
)KERNEL" R"KERNEL(
// ---- S5: exact dense products of 32 or 64 rows with the inputs shared by a thread block (block reading, FORMIC_Q4_READ_WX).
// The kernels above give each lane one weight row and make it fetch the inputs of every token for every 8 columns: two loads
// per 8 FMA, about 7 % of the FP32 peak of an RTX 3090 (measured on a block reading of 4 096 tokens). Here a thread block =
// 8 tiles of 32 rows (one warp each) of the same segment x T tokens. The inputs of a pair (64 columns x T tokens) go to shared
// memory once for the 8 warps; each warp decodes its 32 rows half a pair at a time (same decode, same bf16 weights) into
// shared memory; each lane then computes 4 rows (r, r + 8, r + 16, r + 24) x T / 4 tokens (q, q + 4, ...): 20 shared loads per
// 256 FMA at T = 64. Per (row, token) the two accumulators, their order (a0: even columns, a1: odd, in column order) and the
// segment partials are those of the narrow kernels: same bits. Segments of whole pairs only (K.wx_all, checked on the host).
// half h (32 columns) of the current pair of this lane's row -> 16 packed bf16 pairs (low half = even column); escape index
// advanced as the narrow kernels do
template <int FMT>
__device__ __forceinline__ void wx_half(const u32* cw, const FXJob& J, const float hs, const int h, int& ei, u32* out) {
    if constexpr (FMT == 0) {                                      // F1X4: fw_unit
        const u32 meta = cw[8];
        const bool esc = (meta >> (24 + h)) & 1u; const int rec = ei; if (esc) ei++;
        const int off0 = 2 * (int)(signed char)((meta >> (8 * h)) & 255u);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int c = (int)((meta >> (16 + 4 * h + q)) & 1u);
            u32 pk[FMM_PK];
            if (!esc) fw_dec(cw[4 * h + q], off0 + c, hs, pk);
            else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + q * 8, c, hs, pk);
#if FMM_DEC
#pragma unroll
            for (int i = 0; i < 4; i++) out[4 * q + i] = pk2(__uint_as_float(pk[2 * i]), __uint_as_float(pk[2 * i + 1]));   // bf16 values: exact
#else
#pragma unroll
            for (int i = 0; i < 4; i++) out[4 * q + i] = pk[i];
#endif
        }
    } else if constexpr (FMT == 1) {                               // FX8: fw8_unit
        const u32 meta0 = cw[16], meta1 = cw[17];
        const bool esc = (meta1 >> (8 + h)) & 1u; const int rec = ei; if (esc) ei++;
        const int vmin = (int)(short)((meta0 >> (16 * h)) & 0xffffu);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int w = 4 * h + q, c = (int)((meta1 >> w) & 1u);
            float uf[8];
            if (!esc) {
                const u32 c0 = cw[2 * w], c1 = cw[2 * w + 1];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c0 >> (8 * i)) & 255u)) + c), hs);
                    uf[4 + i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c1 >> (8 * i)) & 255u)) + c), hs);
                }
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) out[4 * q + i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
        }
    } else {                                                       // FX6: fw6_unit
        const u32 meta = cw[12];
        const bool esc = (meta >> (8 + h)) & 1u; const int rec = ei; if (esc) ei++;
        const int vmin = h ? ((int)meta >> 21) : ((int)(meta << 11) >> 21);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int w = 4 * h + q, c = (int)((meta >> w) & 1u), wi = 6 * h + q + (q >> 1);
            float uf[8];
            if (!esc) {
                const u32 lo = cw[wi], hi = cw[wi + 1];
                const u64 x = (q & 1) ? ((u64)(lo >> 16) | ((u64)hi << 16)) : ((u64)lo | ((u64)(hi & 0xffffu) << 32));
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((u32)(x >> (6 * i)) & 63u)) + c), hs);
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + q * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) out[4 * q + i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
        }
    }
}
#define Q4_WX_XS 68                                                // shared row strides (words): no bank conflict on the loads below
#define Q4_WX_WS 20
template <int FMT, int T>
__device__ __forceinline__ void wx_body(const FXLaunch& Ls) {
    constexpr int NW = FMT == 0 ? 9 : FMT == 1 ? 18 : 13, TL = T / 4, XS = Q4_WX_XS, WS = Q4_WX_WS, XF = T / 16;   // words per pair: F1X4, FX8, FX6
    // vector-typed so that the 16-byte loads and stores below are aligned on every backend (the Metal translation keeps the
    // element type, not __align__); sizes by macros: the translation declares these arrays in the kernels
    __shared__ float4 xs4[T * Q4_WX_XS / 4];
    __shared__ uint4 ws4[8 * 32 * Q4_WX_WS / 4];
    float* xs = (float*)xs4; u32* ws = (u32*)ws4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int b = blockIdx.x, jb = 0;                                   // the job, then (group of 8 tiles, segment) of this block
    while (jb + 1 < Ls.njobs) { const int nbk = ((Ls.job[jb].m + 255) >> 8) * Ls.job[jb].nseg; if (b < nbk) break; b -= nbk; jb++; }
    const FXJob& J = Ls.job[jb];
    const int nseg = J.nseg, g8 = b / nseg, seg = b - g8 * nseg, tile = 8 * g8 + warp;
    const int row = 32 * tile + lane; const bool active = row < J.m, has = 32 * tile < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0;
    const int nb = J.n / 8, j0 = seg * J.sbk, j1 = min(nb, j0 + J.sbk), p0 = j0 >> 3, p1 = j1 >> 3;
    const u32* base = J.data + (size_t)tile * J.npairs * NW * 32 + lane;
    const int rg = lane >> 2, tq = lane & 3;
    float a0[4][TL], a1[4][TL];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int t = 0; t < TL; t++) { a0[r][t] = 0.f; a1[r][t] = 0.f; }
    u32 nx[NW]; float4 xr[XF];
    auto ld_w = [&](const int p) {
#pragma unroll
        for (int w = 0; w < NW; w++) nx[w] = has ? __ldg(base + ((size_t)p * NW + w) * 32) : 0u;
    };
    auto ld_x = [&](const int p) {                                // 64 columns x T tokens: T / 16 float4 per thread
#pragma unroll
        for (int i = 0; i < XF; i++) { const int f = tid + 256 * i, t = f >> 4, c4 = f & 15; xr[i] = __ldg((const float4*)(J.X + (size_t)t * J.ldx + 64 * (size_t)p + 4 * c4)); }
    };
    if (p0 < p1) { ld_w(p0); ld_x(p0); }
    u32* wr = ws + (warp * 32 + lane) * WS; const u32* wb = ws + warp * 32 * WS;
    for (int p = p0; p < p1; p++) {
        __syncthreads();                                          // the previous pair's inputs are no longer read
#pragma unroll
        for (int i = 0; i < XF; i++) { const int f = tid + 256 * i, t = f >> 4, c4 = f & 15; *(float4*)(xs + t * XS + 4 * c4) = xr[i]; }
        u32 cw[NW];
#pragma unroll
        for (int w = 0; w < NW; w++) cw[w] = nx[w];
        if (p + 1 < p1) { ld_w(p + 1); ld_x(p + 1); }             // the next pair requested before this one is computed
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; h++) {
            u32 dq[16]; wx_half<FMT>(cw, J, hs, h, ei, dq);
#pragma unroll
            for (int i = 0; i < 16; i += 4) *(uint4*)(wr + i) = make_uint4(dq[i], dq[i + 1], dq[i + 2], dq[i + 3]);
            __syncwarp();
            const float* xh = xs + 32 * h;
#pragma unroll
            for (int k4 = 0; k4 < 8; k4++) {                      // 4 columns: 2 packed words per row
                float wv[4][4];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const uint2 v = *(const uint2*)(wb + (rg + 8 * r) * WS + 2 * k4);
                    wv[r][0] = __uint_as_float(v.x << 16); wv[r][1] = __uint_as_float(v.x & 0xffff0000u);
                    wv[r][2] = __uint_as_float(v.y << 16); wv[r][3] = __uint_as_float(v.y & 0xffff0000u);
                }
#pragma unroll
                for (int t = 0; t < TL; t++) {
                    const float4 x = *(const float4*)(xh + (tq + 4 * t) * XS + 4 * k4);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        a0[r][t] = __fmaf_rn(wv[r][0], x.x, a0[r][t]); a1[r][t] = __fmaf_rn(wv[r][1], x.y, a1[r][t]);
                        a0[r][t] = __fmaf_rn(wv[r][2], x.z, a0[r][t]); a1[r][t] = __fmaf_rn(wv[r][3], x.w, a1[r][t]);
                    }
                }
            }
            __syncwarp();                                         // the decoded half is read by the whole warp before the next one
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int rr = 32 * tile + rg + 8 * r;
        if (rr >= J.m) continue;
#pragma unroll
        for (int t = 0; t < TL; t++) {
            const int tt = tq + 4 * t; const float acc = __fadd_rn(a0[r][t], a1[r][t]);
            if (nseg == 1) J.Y[(size_t)tt * J.ldy + rr] = bf16r(acc);
            else J.P[((size_t)seg * T + tt) * J.m + rr] = acc;
        }
    }
}
#define Q4_WX(T) \
    extern "C" __global__ void __launch_bounds__(256, 1) q4_wx4_t##T(const FXLaunch L) { wx_body<0, T>(L); } \
    extern "C" __global__ void __launch_bounds__(256, 1) q4_wx8_t##T(const FXLaunch L) { wx_body<1, T>(L); } \
    extern "C" __global__ void __launch_bounds__(256, 1) q4_wx6_t##T(const FXLaunch L) { wx_body<2, T>(L); }
Q4_WX(32)
#if __CUDA_ARCH__ > 0
Q4_WX(64)                       // 37.9 KB of shared memory: CUDA only (Apple GPUs: 32 KB per threadgroup; the 32-row kernels, 29.2 KB, serve there)
#endif
// ---- Routed experts of a block of rows, grouped by expert (prompt reading by blocks, q4_gmoe_blk). In a block of N tokens
// an expert is selected by several tokens (N * top_k pairs for n_exp experts): its weights are decoded ONCE for up to 8 of
// them. Measured: the decode is 13 to 17 times the cost of the products of one token, so this is where a block pays.
// Per token nothing changes -- same weights, same two accumulators, same order, same segments -- so the pair (token,
// expert) gets the bits q4_fwm / q4_fvm give it.
// q4_grp: the group table. grp[0] = number of groups; from grp + 16, one Q4GrpE per group: expert, count (1 .. 8), pair indices
// in increasing order; the groups of an expert follow each other, experts in increasing index. Grouped: F1XV experts (kind 2)
// and F1X4 experts (kind 0 with a plain F1X4 view); the other pairs stay with q4_fwm (FX6 / FX8 views) and q4_fkm (FV2).
struct Q4GrpE { int e, c, s; };                           // expert, tokens of the group, first of its pairs in the sorted pair list
struct Q4GrpP { const int* sel; const int* kind; const FXJob* tmpl; int* grp; int np, E, GS, pad; };
// Table: grp[0] = number of groups; grp + 16: one Q4GrpE per group (at most np); grp + 16 + 3 np: the pair indices sorted by
// expert (increasing pair index inside an expert). A group holds at most GS tokens of one expert: 8 for the products without
// Tensor Cores (8 tokens = 16 accumulators), 64 with them (8 groups of 8 tokens per decode).
extern "C" __global__ void __launch_bounds__(256) q4_grp(Q4GrpP p) {
    __shared__ int cnt[1024]; __shared__ int gb[1024]; __shared__ int pb[1024]; __shared__ unsigned char okx[1024];
    __shared__ int wc[8][256];
    const int tid = threadIdx.x, GS = p.GS, lane = tid & 31, warp = tid >> 5;
    for (int e = tid; e < p.E; e += blockDim.x) { okx[e] = (p.kind ? (p.kind[e] == 2 || (p.kind[e] == 0 && p.tmpl[e].pad0 == 0)) : p.tmpl[e].pad0 == 0) ? 1 : 0; cnt[e] = 0; }
    __syncthreads();
    // counts: shared atomics, one pass over the pairs (before: every expert scanned every pair, twice)
    for (int k = tid; k < p.np; k += blockDim.x) { const int e = p.sel[k]; if (okx[e]) atomicAdd(&cnt[e], 1); }
    __syncthreads();
    if (tid == 0) { int g = 0, q = 0; for (int e = 0; e < p.E; e++) { gb[e] = g; pb[e] = q; g += (cnt[e] + GS - 1) / GS; q += cnt[e]; } p.grp[0] = g; }
    __syncthreads();
    Q4GrpE* G = (Q4GrpE*)(p.grp + 16); int* pairs = p.grp + 16 + 3 * p.np;
    for (int e = tid; e < p.E; e += blockDim.x) {
        const int c = cnt[e];
        for (int gi = 0; gi * GS < c; gi++) { G[gb[e] + gi].e = e; G[gb[e] + gi].c = min(GS, c - GS * gi); G[gb[e] + gi].s = pb[e] + GS * gi; }
    }
    // pairs in increasing pair order inside an expert (as before): 256 pairs at a time, the rank of a pair among the pairs of
    // its expert before it = the running count (pb, advanced per round) + the same-expert pairs of the earlier warps of the
    // round + the same-expert lanes below it in its warp. Experts beyond 256 (or E > 256) take the slow path below.
#if __CUDA_ARCH__ >= 700
    if (p.E <= 256) {
        for (int k0 = 0; k0 < p.np; k0 += blockDim.x) {
            const int k = k0 + tid; const bool in = k < p.np; const int e = in ? p.sel[k] : -1; const bool use = in && okx[e];
            for (int i = lane; i < 256; i += 32) wc[warp][i] = 0;
            __syncwarp();
            const unsigned same = __match_any_sync(0xffffffffu, use ? e : -1 - lane);
            const int below = __popc(same & ((1u << lane) - 1u));
            if (use && below == 0) wc[warp][e] = __popc(same);
            __syncthreads();
            if (use) { int off = pb[e] + below; for (int w = 0; w < warp; w++) off += wc[w][e]; pairs[off] = k; }
            __syncthreads();
            for (int i = tid; i < 256; i += blockDim.x) { int a = 0; for (int w = 0; w < 8; w++) a += wc[w][i]; pb[i] += a; }
            __syncthreads();
        }
    } else
#endif
    {
        for (int e = tid; e < p.E; e += blockDim.x) {
            const int c = cnt[e];
            if (!c) continue;
            int j = 0;
            for (int k = 0; k < p.np && j < c; k++) if (p.sel[k] == e) { pairs[pb[e] + j] = k; j++; }
        }
    }
}
// What a grouped unit does with one decoded block of 8 weights of its row (wv, bf16-valued), for the tokens of its group.
// Without Tensor Cores (TC false): T tokens, two accumulators each, the order of the reference -- the bits of q4_fwm / q4_fvm.
// With them (TC true): NG = T / 8 groups of 8 tokens, one mma per group and per 16 rows; lane l loads the inputs of token
// l >> 2 of each group (columns 2 (l & 3), + 1) and gets 4 results of each mma. Not bit-identical (order of the fp32 sum).
// The state of a group's tokens is plain arrays handed to free functions (not a struct holding pointers: the Metal translation
// gives every pointer an address space, which a struct member cannot take from its use): xo[] = offset of each token's input
// row in p.X (FFMA: one per token; Tensor Cores: one per group of 8), a0 / a1 (FFMA) or dacc (Tensor Cores). Callers declare
// size_t xo[TC ? NG : T]; float a0[TC ? 1 : T], a1[TC ? 1 : T], dacc[TC ? NG : 1][2][4] with NG = (T + 7) / 8.
template <int T, bool TC>
__device__ __forceinline__ void grp_init(const MkP& p, const Q4GrpE& ge, const int* pairs, const int lane, const size_t col0, size_t* xo, float* a0, float* a1, float (*dacc)[2][4]) {
    constexpr int NG = (T + 7) / 8;
    if constexpr (TC) {
        const int g8 = lane >> 2;
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int t = 8 * g + g8; const int k = pairs[ge.s + (t < ge.c ? t : 0)];
            xo[g] = (size_t)(p.xpair ? k : k / p.KK) * p.ldx + col0;
#pragma unroll
            for (int e = 0; e < 4; e++) { dacc[g][0][e] = 0.f; dacc[g][1][e] = 0.f; }
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const int k = pairs[ge.s + (t < ge.c ? t : 0)];
            xo[t] = (size_t)(p.xpair ? k : k / p.KK) * p.ldx + col0; a0[t] = 0.f; a1[t] = 0.f;
        }
    }
}
// one decoded block of 8 weights (wv, bf16-valued) against the inputs of the group's tokens (X = p.X); the offsets advance by 8
template <int T, bool TC>
__device__ __forceinline__ void grp_prod(const float* X, const float* wv, const int lane, const int warp, const int cnt, size_t* xo, float* a0, float* a1, float (*dacc)[2][4]) {
    constexpr int NG = (T + 7) / 8;
    if constexpr (TC) {
        const int g8 = lane >> 2, c4 = lane & 3;
        u32* tl = s_tc[warp];
        *(uint4*)(tl + lane * 4) = make_uint4(pk2(wv[0], wv[1]), pk2(wv[2], wv[3]), pk2(wv[4], wv[5]), pk2(wv[6], wv[7]));
        __syncwarp();
        u32 bq[NG];
#pragma unroll
        for (int g = 0; g < NG; g++) {
            bq[g] = 0u;
            if (8 * g + g8 < cnt) { const float2 x0 = __ldg((const float2*)(X + xo[g] + 2 * c4)); bq[g] = pk2(x0.x, x0.y); }
            xo[g] += 8;
        }
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            u32 f0, f1;
            ldsm_x2(f0, f1, tl + (16 * hh + (lane & 15)) * 4);
#pragma unroll
            for (int g = 0; g < NG; g++) mma_bf16_k8(dacc[g][hh], f0, f1, bq[g]);
        }
        __syncwarp();
    } else {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float4 xa = __ldg((const float4*)(X + xo[t])), xb = __ldg((const float4*)(X + xo[t]) + 1);
            a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
            a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
            a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
            a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
            xo[t] += 8;
        }
    }
}
// the same from the words of fw_dec / fw_dec_esc (FMM_PK of them: 4 packed bf16 pairs, or 8 unpacked weights when the Metal
// build sets FMM_DEC)
template <int T, bool TC>
__device__ __forceinline__ void grp_prod_pk(const float* X, const u32* pk, const int lane, const int warp, const int cnt, size_t* xo, float* a0, float* a1, float (*dacc)[2][4]) {
    float wv[8];
#if FMM_DEC
#pragma unroll
    for (int i = 0; i < 8; i++) wv[i] = __uint_as_float(pk[i]);
#else
#pragma unroll
    for (int i = 0; i < 4; i++) { wv[2 * i] = __uint_as_float(pk[i] << 16); wv[2 * i + 1] = __uint_as_float(pk[i] & 0xffff0000u); }
#endif
    grp_prod<T, TC>(X, wv, lane, warp, cnt, xo, a0, a1, dacc);
}
// the unit's results to the Y row / the partial of each pair (T = 1 layout of a pair: P[seg * m + row])
template <int T, bool TC>
__device__ __forceinline__ void grp_store(const MkP& p, const Q4GrpE& ge, const int* pairs, const int lane, const int tile, const int seg, const int nseg, const int m, const bool active,
                                          const float* a0, const float* a1, float (*dacc)[2][4]) {
    constexpr int NG = (T + 7) / 8;
    if constexpr (TC) {
        const int g8 = lane >> 2, c4 = lane & 3;
#pragma unroll
        for (int g = 0; g < NG; g++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 8 * g + 2 * c4 + (e & 1), grow = 32 * tile + lr;
                    if (t >= ge.c || grow >= m) continue;
                    const int k = pairs[ge.s + t];
                    if (nseg == 1) p.Y[(size_t)k * p.m + grow] = bf16r(dacc[g][hh][e]); else p.P[(size_t)k * p.pstride + (size_t)seg * m + grow] = dacc[g][hh][e];
                }
    } else if (active) {
        const int row = 32 * tile + lane;
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (t >= ge.c) continue;
            const int k = pairs[ge.s + t]; const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) p.Y[(size_t)k * p.m + row] = bf16r(acc); else p.P[(size_t)k * p.pstride + (size_t)seg * m + row] = acc;
        }
    }
}
// fwv_unit (F1XV) for the tokens of one group: same decode of the weights; the products of grp_prod
template <int T, bool TC>
__device__ __forceinline__ void fvg_unit(const FXJob& J, const MkP& p, const Q4GrpE& ge, const int* pairs, const int u, const int lane, const int warp) {
    const int nseg = J.nseg, npairs = J.npairs, spp = J.sbk >> 3;
    // merged (TC, p.pad & 2): every segment of the row tile in this unit, one result per row (no partials to reduce)
    const bool mg = TC && (p.pad & 2);
    const int tile = mg ? u : u / nseg, sg0 = mg ? 0 : u - tile * nseg, sg1 = mg ? nseg : sg0 + 1;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    const u32* wide = J.exc; const signed char* escs = (const signed char*)(J.exc + J.pad1);
    constexpr int NG = (T + 7) / 8;
    size_t xo[TC ? NG : T]; float a0[TC ? 1 : T], a1[TC ? 1 : T], dacc[TC ? NG : 1][2][4];
    grp_init<T, TC>(p, ge, pairs, lane, 64 * (size_t)(sg0 * spp), xo, a0, a1, dacc);
    for (int seg = sg0; seg < sg1; seg++) {
    u32 wi = 0u, ei = 0u;
    if (active) {
        const u32 pf = ((const unsigned short*)(J.excb + 2 * (size_t)J.m))[(size_t)row * nseg + seg];
        wi = J.excb[2 * (size_t)row] + (pf & 255u); ei = J.excb[2 * (size_t)row + 1] + (pf >> 8);
    }
    const int p0 = seg * spp, np = min(npairs, p0 + spp) - p0;
    const u32* base = J.data + ((size_t)tile * npairs + p0) * (7 * 32) + lane;
    u32 nx[7];
#pragma unroll
    for (int w = 0; w < 7; w++) nx[w] = 0 < np ? __ldg(base + w * 32) : 0u;
    u32 pw0 = __ldg(wide + wi), pw1 = __ldg(wide + wi + 1);
    for (int pp = 0; pp < np; pp++) {
        u32 cw[7];
#pragma unroll
        for (int w = 0; w < 7; w++) cw[w] = nx[w];
        if (pp + 1 < np) {
            const u32* pb = base + (size_t)(pp + 1) * (7 * 32);
#pragma unroll
            for (int w = 0; w < 7; w++) nx[w] = __ldg(pb + w * 32);
        }
        const u32 meta = cw[6];
        const u32 f0 = (meta >> 24) & 1u, f1 = (meta >> 25) & 1u;
        const u32 ww0 = f0 ? pw0 : 0u, ww1 = f1 ? (f0 ? pw1 : pw0) : 0u;
        wi += f0 + f1;
        if (pp + 1 < np) { pw0 = __ldg(wide + wi); pw1 = __ldg(wide + wi + 1); }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const bool ise = (meta >> (26 + h)) & 1u;
            const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
            const u32 ww = h ? ww1 : ww0;
            const signed char* e = escs + (size_t)ei * 32;
            if (ise) ei++;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int c = (int)((meta >> (16 + 4 * h + q)) & 1u);
                float uf[8];
                if (!ise) {
                    u32 x = (cw[3 * h + (q >> 1)] >> (16 * (q & 1))) & 0xffffu, yb = (cw[3 * h + 2] >> (8 * q)) & 255u, yw = (ww >> (8 * q)) & 255u;
                    x = (x | (x << 8)) & 0x00ff00ffu; x = (x | (x << 4)) & 0x0f0f0f0fu; x = (x | (x << 2)) & 0x33333333u;
                    yb = (yb | (yb << 12)) & 0x000f000fu; yb = (yb | (yb << 6)) & 0x03030303u; yb = (yb | (yb << 3)) & 0x11111111u;
                    yw = (yw | (yw << 12)) & 0x000f000fu; yw = (yw | (yw << 6)) & 0x03030303u; yw = (yw | (yw << 3)) & 0x11111111u;
                    const u32 nib = x | (yb << 2) | (yw << 3);
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((nib >> (4 * i)) & 15u)) + c), hs);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[8 * q + i] + c), hs);
                }
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
                grp_prod<T, TC>(p.X, wv, lane, warp, ge.c, xo, a0, a1, dacc);
            }
        }
    }
    }
    grp_store<T, TC>(p, ge, pairs, lane, tile, sg0, mg ? 1 : nseg, J.m, active, a0, a1, dacc);
}
// fw_unit (F1X4) for the tokens of one group
template <int T, bool TC>
__device__ __forceinline__ void fwg_unit(const FXJob& J, const MkP& p, const Q4GrpE& ge, const int* pairs, const int u, const int lane, const int warp) {
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk;
    const bool mg = TC && (p.pad & 2);                         // merged: every segment of the row tile here (see fvg_unit)
    const int tile = mg ? u : u / nseg, sg0 = mg ? 0 : u - tile * nseg, sg1 = mg ? nseg : sg0 + 1;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
    constexpr int NG = (T + 7) / 8;
    size_t xo[TC ? NG : T]; float a0[TC ? 1 : T], a1[TC ? 1 : T], dacc[TC ? NG : 1][2][4];
    grp_init<T, TC>(p, ge, pairs, lane, 8 * (size_t)(sg0 * sbk), xo, a0, a1, dacc);
    for (int seg = sg0; seg < sg1; seg++) {
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    u32 meta = 0; int cur = -1; bool esc = false;
    auto one = [&](const int j) {
        const int pq = j >> 3, w = j & 7, h = w >> 2;
        if (pq != cur) { meta = __ldg(base + ((size_t)pq * 9 + 8) * 32); cur = pq; }
        if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        const int c = (int)((meta >> (16 + w)) & 1u);
        u32 pk[FMM_PK];
        if (!esc) fw_dec(__ldg(base + ((size_t)pq * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);
        else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8, c, hs, pk);
        grp_prod_pk<T, TC>(p.X, pk, lane, warp, ge.c, xo, a0, a1, dacc);
    };
    int j = j0;
    for (; j < j1 && (j & 7); j++) one(j);
    const int jp = j + ((j1 - j) & ~7);
    u32 nx[9];
    if (j < jp) {
        const u32* pb = base + (size_t)(j >> 3) * (9 * 32);
#pragma unroll
        for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
    }
    for (; j < jp; j += 8) {
        u32 cw[9];
#pragma unroll
        for (int w = 0; w < 9; w++) cw[w] = nx[w];
        if (j + 8 < jp) {
            const u32* pb = base + (size_t)((j >> 3) + 1) * (9 * 32);
#pragma unroll
            for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
        }
        meta = cw[8]; cur = j >> 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; }
            const int off0 = 2 * (int)(signed char)((meta >> (8 * h)) & 255u);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int c = (int)((meta >> (16 + 4 * h + q)) & 1u);
                u32 pk[FMM_PK];
                if (!esc) fw_dec(cw[4 * h + q], off0 + c, hs, pk);
                else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + q * 8, c, hs, pk);
                grp_prod_pk<T, TC>(p.X, pk, lane, warp, ge.c, xo, a0, a1, dacc);
            }
        }
    }
    for (; j < j1; j++) one(j);
    }
    grp_store<T, TC>(p, ge, pairs, lane, tile, sg0, mg ? 1 : nseg, J.m, active, a0, a1, dacc);
}
struct MkG { MkP p; const int* grp; };
// one grouped unit by the unit function of its kind (WANT 2: F1XV, fvg_unit; 0: F1X4, fwg_unit), sized for the group's tokens:
// FFMA groups of 1, 2, 4 or 8 tokens, Tensor-Core groups of 8, 16, 32 or 64 (plain functions, not macros: the Metal
// translation rewrites the reference arguments of a call, which it cannot do inside a macro body)
template <int WANT, bool TC>
__device__ __forceinline__ void grp_unit(const FXJob& J, const MkP& p, const Q4GrpE& ge, const int* pairs, const int u, const int lane, const int warp) {
    if constexpr (TC) {
        if (WANT == 2) {
            if (ge.c <= 8) fvg_unit<8, true>(J, p, ge, pairs, u, lane, warp); else if (ge.c <= 16) fvg_unit<16, true>(J, p, ge, pairs, u, lane, warp);
            else if (ge.c <= 32) fvg_unit<32, true>(J, p, ge, pairs, u, lane, warp); else fvg_unit<64, true>(J, p, ge, pairs, u, lane, warp);
        } else {
            if (ge.c <= 8) fwg_unit<8, true>(J, p, ge, pairs, u, lane, warp); else if (ge.c <= 16) fwg_unit<16, true>(J, p, ge, pairs, u, lane, warp);
            else if (ge.c <= 32) fwg_unit<32, true>(J, p, ge, pairs, u, lane, warp); else fwg_unit<64, true>(J, p, ge, pairs, u, lane, warp);
        }
    } else {
        if (WANT == 2) {
            if (ge.c == 1) fvg_unit<1, false>(J, p, ge, pairs, u, lane, warp); else if (ge.c == 2) fvg_unit<2, false>(J, p, ge, pairs, u, lane, warp);
            else if (ge.c <= 4) fvg_unit<4, false>(J, p, ge, pairs, u, lane, warp); else fvg_unit<8, false>(J, p, ge, pairs, u, lane, warp);
        } else {
            if (ge.c == 1) fwg_unit<1, false>(J, p, ge, pairs, u, lane, warp); else if (ge.c == 2) fwg_unit<2, false>(J, p, ge, pairs, u, lane, warp);
            else if (ge.c <= 4) fwg_unit<4, false>(J, p, ge, pairs, u, lane, warp); else fwg_unit<8, false>(J, p, ge, pairs, u, lane, warp);
        }
    }
}
// every (group, unit) of the launch whose expert is of kind WANT, grid-stride over the warps of the grid
template <int WANT, bool TC>
__device__ __forceinline__ void grp_body(const MkG& a) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = a.grp[0] * a.p.nunits, nwb = blockDim.x >> 5;
    const Q4GrpE* G = (const Q4GrpE*)(a.grp + 16); const int* pairs = a.grp + 16 + 3 * a.p.npair;
    for (int g = blockIdx.x * nwb + warp; g < tot; g += gridDim.x * nwb) {
        const int gi = g / a.p.nunits, u = g - gi * a.p.nunits; const Q4GrpE ge = G[gi];
        const int kd = a.p.kind ? a.p.kind[ge.e] : 0;
        if (kd != WANT) continue;
        FXJob J = a.p.tmpl[ge.e]; J.ldx = a.p.ldx; J.ldy = a.p.m; J.block0 = 0; J.upw = 1; J.nunits = a.p.nunits;
        grp_unit<WANT, TC>(J, a.p, ge, pairs, u, lane, warp);
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_fvg(MkG a) { grp_body<2, false>(a); }
extern "C" __global__ void __launch_bounds__(256) q4_fwg(MkG a) { grp_body<0, false>(a); }
#if __CUDA_ARCH__ >= 750
// the same groups on the Tensor Cores, up to 64 tokens of an expert per decode (not bit-identical: see Q4_WIDEC)
extern "C" __global__ void __launch_bounds__(256) q4_fvc(MkG a) { grp_body<2, true>(a); }
extern "C" __global__ void __launch_bounds__(256) q4_fwc(MkG a) { grp_body<0, true>(a); }
#endif
// ---- Grouped experts by tiles on the Tensor Cores (block reading, merged units; FORMIC_Q4_READ_XGT=0: the units above).
// One block of 4 warps per (group, tile of 64 rows). Per pair of 64 columns: the 64 rows' weights decoded into shared memory
// (warp w: rows 32 (w >> 1) .. + 31, columns of half w & 1 of the pair; decode, exceptions and order of fwg_unit / fvg_unit),
// the group's inputs (up to 64 tokens) staged as bf16 by all the threads; then warp w multiplies rows 16 w .. 16 w + 15 by the
// tokens with m16n8k16 (ldmatrix x4 / x2). Not bit-identical (order of the fp32 sums), like the units. Before: one warp per
// (group, 32 rows), each 8 columns staged then one m16n8k8 per 8 tokens, the inputs read from device memory every 8 columns.
#if __CUDA_ARCH__ >= 750
#define XGT_LD 72                                              // bf16 per shared row: 64 + 8 (ldmatrix rows on distinct banks)
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
#if TC_HALF
#define XGT_PAIRS(v) atc_h4(v)
__device__ __forceinline__ void mma_bf16_k16(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) { mma_f16_k8(d, a0, a1, b0); mma_f16_k8(d, a2, a3, b1); }   // operands already in fp16
#else
#define XGT_PAIRS(v) (v)
__device__ __forceinline__ void mma_bf16_k16(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
extern "C" __global__ void __launch_bounds__(128) q4_xgt(MkG a) {
    __shared__ __align__(16) u16 Ws[64 * XGT_LD];
    __shared__ __align__(16) u16 Xs[64 * XGT_LD];
    const MkP& p = a.p;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tt = warp >> 1, hh = warp & 1, gi8 = lane >> 2, ti = lane & 3;
    const Q4GrpE* GE = (const Q4GrpE*)(a.grp + 16); const int* pairs = a.grp + 16 + 3 * p.npair;
    const int ngrp = a.grp[0], ntile = (p.m + 63) / 64;
    u32* wrow = (u32*)(Ws + (size_t)(32 * tt + lane) * XGT_LD + 32 * hh);          // this lane's 32 decoded weights (16 words)
    for (int u = blockIdx.x; u < ngrp * ntile; u += gridDim.x) {
        const int g = u / ntile, rt = u - g * ntile;
        const Q4GrpE ge = GE[g];
        const int kd = p.kind ? p.kind[ge.e] : 0;
        const FXJob J = p.tmpl[ge.e];
        if (kd == 1 || (kd == 0 && J.pad0 != 0)) continue;   // FV2 / FX6 / FX8 experts: never launched with them (host)
        const int row = 64 * rt + 32 * tt + lane, dtile = 2 * rt + tt; const bool active = row < J.m;
        const float hs = active ? J.hs[row] : 0.f;
        const int c = ge.c, NT = (c + 7) >> 3, npairs = J.npairs, nseg = J.nseg;
        // staging of the inputs: thread tid -> token tid >> 1, 32 columns (tid & 1) of the pair
        const int st = tid >> 1, sh = tid & 1; const bool sok = st < c;
        const int kp = sok ? pairs[ge.s + st] : 0;
        const float* xr = p.X + (size_t)(p.xpair ? kp : kp / p.KK) * p.ldx + 32 * sh;
        u32* xw = (u32*)(Xs + (size_t)st * XGT_LD + 32 * sh);
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f; }
        // decode state: F1XV wide / escape streams (wi, ei), F1X4 escape records (ei); reset at each segment (whole pairs)
        const int spp = kd == 2 ? (J.sbk >> 3) : (J.sbk >> 3);
        u32 wi = 0u, ei = 0u;
        // the inputs of a pair are requested one pair ahead (before the products of the current one, converted when they are
        // stored): their wait overlaps the products
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = sok ? __ldg((const float4*)xr + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int pp = 0; pp < npairs; pp++) {
            if (spp > 0 && pp % spp == 0 && active) {
                const int seg = pp / spp;
                if (kd == 2) { const u32 pf = ((const unsigned short*)(J.excb + 2 * (size_t)J.m))[(size_t)row * nseg + seg];
                               wi = J.excb[2 * (size_t)row] + (pf & 255u); ei = J.excb[2 * (size_t)row + 1] + (pf >> 8); }
                else ei = J.excb[(size_t)row * nseg + seg];
            }
            u32 o[16];
            if (kd == 2) {                                        // F1XV: words 3 h, 3 h + 1, 3 h + 2 of my half, word 6 = meta
                const u32* base = J.data + ((size_t)dtile * npairs + pp) * (7 * 32) + lane;
                const u32 w0 = __ldg(base + (3 * hh) * 32), w1 = __ldg(base + (3 * hh + 1) * 32), w2 = __ldg(base + (3 * hh + 2) * 32), meta = __ldg(base + 6 * 32);
                const u32 f0 = (meta >> 24) & 1u, f1 = (meta >> 25) & 1u, e0 = (meta >> 26) & 1u, e1 = (meta >> 27) & 1u;
                const bool myw = hh ? f1 : f0; const bool ise = (meta >> (26 + hh)) & 1u;
                const u32 ww = (myw && active) ? __ldg(J.exc + wi + (hh && f0 ? 1u : 0u)) : 0u;
                const signed char* e = (const signed char*)(J.exc + J.pad1) + (size_t)(ei + (hh && e0 ? 1u : 0u)) * 32;
                wi += f0 + f1; ei += e0 + e1;
                const int vmin = (int)(signed char)((meta >> (8 * hh)) & 255u);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int cb = (int)((meta >> (16 + 4 * hh + q)) & 1u);
                    float uf[8];
                    if (!ise) {
                        u32 x = ((q >> 1 ? w1 : w0) >> (16 * (q & 1))) & 0xffffu, yb = (w2 >> (8 * q)) & 255u, yw = (ww >> (8 * q)) & 255u;
                        x = (x | (x << 8)) & 0x00ff00ffu; x = (x | (x << 4)) & 0x0f0f0f0fu; x = (x | (x << 2)) & 0x33333333u;
                        yb = (yb | (yb << 12)) & 0x000f000fu; yb = (yb | (yb << 6)) & 0x03030303u; yb = (yb | (yb << 3)) & 0x11111111u;
                        yw = (yw | (yw << 12)) & 0x000f000fu; yw = (yw | (yw << 6)) & 0x03030303u; yw = (yw | (yw << 3)) & 0x11111111u;
                        const u32 nib = x | (yb << 2) | (yw << 3);
#pragma unroll
                        for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((nib >> (4 * i)) & 15u)) + cb), hs);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[8 * q + i] + cb), hs);
                    }
#pragma unroll
                    for (int i = 0; i < 4; i++) o[4 * q + i] = active ? fy_pk(uf[2 * i], uf[2 * i + 1]) : 0u;
                }
            } else {                                              // F1X4: words 4 h .. 4 h + 3 of my half, word 8 = meta
                const u32* base = J.data + ((size_t)dtile * npairs + pp) * (9 * 32) + lane;
                const u32 meta = __ldg(base + 8 * 32);
                const u32 e0 = (meta >> 24) & 1u, e1 = (meta >> 25) & 1u; const bool esc = (meta >> (24 + hh)) & 1u;
                const u32 rec = ei + (hh && e0 ? 1u : 0u); ei += e0 + e1;
                const int off0 = 2 * (int)(signed char)((meta >> (8 * hh)) & 255u);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int cb = (int)((meta >> (16 + 4 * hh + q)) & 1u);
                    u32 pk[FMM_PK];
                    if (!esc) fw_dec(__ldg(base + (4 * hh + q) * 32), off0 + cb, hs, pk);
                    else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + q * 8, cb, hs, pk);
#pragma unroll
                    for (int i = 0; i < 4; i++) o[4 * q + i] = active ? pk[i] : 0u;
                }
            }
            __syncthreads();                                      // the previous pair's products are done with Ws / Xs
#pragma unroll
            for (int i = 0; i < 4; i++) {
                ((uint4*)wrow)[i] = XGT_PAIRS(make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]));
                ((uint4*)xw)[i] = XGT_PAIRS(make_uint4(fy_pk(xv[2 * i].x, xv[2 * i].y), fy_pk(xv[2 * i].z, xv[2 * i].w), fy_pk(xv[2 * i + 1].x, xv[2 * i + 1].y), fy_pk(xv[2 * i + 1].z, xv[2 * i + 1].w)));
            }
            __syncthreads();
            if (sok && pp + 1 < npairs) {                         // the next pair's inputs, in flight during the products
                const float4* xp = (const float4*)(xr + 64 * (size_t)(pp + 1));
#pragma unroll
                for (int i = 0; i < 8; i++) xv[i] = __ldg(xp + i);
            }
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                u32 a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, Ws + (size_t)(16 * warp + (lane & 15)) * XGT_LD + 16 * ks + 8 * (lane >> 4));
#pragma unroll
                for (int n = 0; n < 8; n++) {
                    if (n >= NT) break;
                    u32 b0, b1;
                    ldsm_x2(b0, b1, Xs + (size_t)(8 * n + (lane & 7)) * XGT_LD + 16 * ks + 8 * ((lane >> 3) & 1));
                    mma_bf16_k16(acc[n], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        // rows 16 warp + gi8 (+ 8), tokens 8 n + 2 ti (+ 1)
#pragma unroll
        for (int n = 0; n < 8; n++) {
            if (n >= NT) break;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = 64 * rt + 16 * warp + gi8 + 8 * (e >> 1), t = 8 * n + 2 * ti + (e & 1);
                if (t < c && r < J.m) p.Y[(size_t)pairs[ge.s + t] * p.m + r] = bf16r(acc[n][e]);
            }
        }
        __syncthreads();                                          // Ws / Xs free for the next unit of this block
    }
}
#endif
// ---- routed experts kept as FV2 (rANS, the 2.9 bits per weight of the package): mixed placements for the machines that
// cannot hold every expert at fixed width. One block of 32 warps per (pair, 32 tiles of 32 rows): the block loads the four
// tables of its matrix into shared memory, then each warp decodes one tile (4 lockstep groups of 8 rows) from the first
// column to the last. The decode is that of fk_body (ESC variant); the products follow the segmentation of the model without
// a resume index: the accumulators restart at each segment boundary and the partial of the segment is written -- the same
// values in the same order as fw_unit on the F1X4 view of the same matrix. The matrix (tables | half steps | group offsets |
// data) lives in VRAM or in page-locked host memory read over the bus (unified addressing).
struct FKV { const u32* tab; const u8* data; const u64* grpoff; const float* hs; u64 base;
             int lo[8]; u32 esc[8]; u32 c_cum1, c_cum2, c_f0, c_f1, c_f2; int n, m, nseg, sbk, pad; };
__shared__ u32 s_kt[4096 + 1024];              // bytes [0, 16384): 4 x 4096 last-coordinate symbols | words [4096, 5120): 4 x 256 f | cum << 16
struct MkK { const FKV* tmpl; const int* kind; const int* sel; int npair, KK; const float* X; int ldx, xpair; float* Y; int m, bpj; float* P; int pstride; int* err; };
extern "C" __global__ void __launch_bounds__(1024) q4_fkm(MkK p) {
    const int k = blockIdx.x / p.bpj, tb = blockIdx.x - k * p.bpj;
    if (k >= p.npair) return;
    const int e = p.sel[k];
    if (p.kind[e] != 1) return;
    const FKV& J = p.tmpl[e];
    {   const u32* src = J.tab;                             // [vsym 8192 B | vfc 512 words | ksym 16384 B | kfc 1024 words]
        for (int i = threadIdx.x; i < 2560; i += blockDim.x) s_vt[i] = src[i];
        for (int i = threadIdx.x; i < 5120; i += blockDim.x) s_kt[i] = src[2560 + i]; }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane & 7, gq = lane >> 3, gbase = lane & ~7;
    const u32 gm = 0xffu << gbase, lt = ((1u << lane) - 1u) & gm;
    const int tile = tb * 32 + warp, ng = J.m / 8, nb = J.n / 8, nseg = J.nseg, sbk = J.sbk;
    if (tile * 4 >= ng) return;                             // warp-uniform
    const int gl = tile * 4 + gq; const bool active = gl < ng; const int g = active ? gl : 0;
    const u8* pg = J.data + (J.grpoff[g] - J.base);
    u32 nr = 0, roff = 0, tot = 0;
#pragma unroll
    for (int l = 0; l < 8; l++) { const u32 v = *(const u32*)(pg + 4 * l); tot += v; if (l < sub) roff += v; if (l == sub) nr = v; }
    const u8* raw = pg + 32 + 4 * roff;
    KLane L; L.x = *(const u32*)(pg + 32 + 4 * tot + 4 * sub); L.wp = pg + 32 + 4 * tot + 32; L.ri = 0;
    const int row = 8 * g + sub; const float hs = J.hs[row];
    const u32 cc1 = J.c_cum1, cc2 = J.c_cum2, cf0 = J.c_f0, cf1 = J.c_f1, cf2 = J.c_f2;
    const int lo1 = J.lo[1], lo2 = J.lo[2], lo3 = J.lo[3], lo4 = J.lo[4], lo5 = J.lo[5], lo6 = J.lo[6];
    const u32 es1 = J.esc[1], es2 = J.esc[2], es3 = J.esc[3], es4 = J.esc[4], es5 = J.esc[5], es6 = J.esc[6];
    const float* xp = p.X + (size_t)(p.xpair ? k : k / p.KK) * p.ldx;
    float* Y = p.Y + (size_t)k * p.m; float* P = p.P ? p.P + (size_t)k * p.pstride : 0;
    float a0 = 0.f, a1 = 0.f; int seg = 0;
    for (int j = 0; j < nb; j++, xp += 8) {
        const u32 slot = L.x & 4095u;                       // coset symbol: table 0 by comparisons
        const bool g1 = slot >= cc1, g2 = slot >= cc2;
        const u32 f = g2 ? cf2 : (g1 ? cf1 : cf0), cm = g2 ? cc2 : (g1 ? cc1 : 0u);
        const u32 c = (g1 && !g2) ? 1u : 0u;
        RN(L, f * (L.x >> 12) + slot - cm);
        const int lov = c ? lo2 : lo1; const u32 esv = c ? es2 : es1;
        float uf[8]; int vs = 0;
#pragma unroll
        for (int i = 0; i < 7; i++) {
            const u32 sy = vstep(L, c, active, gbase, sub, lt, gm);
            int v = lov + (int)sy;
            if (sy == esv) { v = 0; if (L.ri < nr) v = *(const int*)(raw + 4 * L.ri); L.ri++; }
            vs += v; uf[i] = __fmul_rn(__int2float_rn(2 * v + (int)c), hs);
        }
        const u32 pp = (u32)(vs & 1), tki = 2u * c + pp;    // last coordinate: table 3 + tki
        {   const u32 sl = L.x & 4095u;
            const u32 sy = ((const u8*)s_kt)[(tki << 12) + sl];
            const u32 fc = s_kt[4096u + (tki << 8) + sy];
            RN(L, (fc & 0xffffu) * (L.x >> 12) + sl - (fc >> 16));
            const int lok = tki == 0 ? lo3 : (tki == 1 ? lo4 : (tki == 2 ? lo5 : lo6));
            const u32 esk = tki == 0 ? es3 : (tki == 1 ? es4 : (tki == 2 ? es5 : es6));
            int k8 = lok + (int)sy;
            if (sy == esk) { k8 = 0; if (L.ri < nr) k8 = *(const int*)(raw + 4 * L.ri); L.ri++; }
            uf[7] = __fmul_rn(__int2float_rn(2 * (2 * k8 + (int)pp) + (int)c), hs);
        }
        float w[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], w[i], w[i + 1]);
        const float4 xa = __ldg((const float4*)xp), xb = __ldg((const float4*)xp + 1);
        a0 = __fmaf_rn(w[0], xa.x, a0); a1 = __fmaf_rn(w[1], xa.y, a1);
        a0 = __fmaf_rn(w[2], xa.z, a0); a1 = __fmaf_rn(w[3], xa.w, a1);
        a0 = __fmaf_rn(w[4], xb.x, a0); a1 = __fmaf_rn(w[5], xb.y, a1);
        a0 = __fmaf_rn(w[6], xb.z, a0); a1 = __fmaf_rn(w[7], xb.w, a1);
        if (j + 1 == nb || (j + 1) % sbk == 0) {           // end of a segment: its partial (or the row when there is one segment)
            const float acc = __fadd_rn(a0, a1);
            if (active) { if (nseg <= 1) Y[row] = bf16r(acc); else P[(size_t)seg * p.m + row] = acc; }
            seg++; a0 = 0.f; a1 = 0.f;
        }
    }
    if (active && !(L.x == 65536u && L.ri == nr)) atomicExch(p.err, 1);      // integrity of the stream (as fk_body)
}
// expert activation of each pair: act = bf16(bf16(silu(gate)) * up) from the gate_up outputs; grid ((I + 255) / 256, npair)
struct EactP { MkP p; float* act; int I; };
extern "C" __global__ void q4_eact(EactP q) {
    const int k = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= q.I || k >= q.p.npair) return;
    q.act[(size_t)k * q.I + i] = bf16r(__fmul_rn(bf16r(fm_siluf(pair_row(q.p, k, i))), pair_row(q.p, k, q.I + i)));
}
)KERNEL" R"KERNEL(
// ---- PLE layer, part a (grid T, 1024 threads): gate of each stream (sign-root of the dot of the normed key and the normed
// stream), gated value GV, its normed copy GVN. KEY / VAL: the dense projections of the n-gram rows.
struct PleAP { const float* KEY; const float* VAL; const float* X; const float* nk; const float* nq; const float* nc; float* GV; float* GVN; int H, hc; float eps; };
extern "C" __global__ void __launch_bounds__(1024) q4_ple_a(PleAP p) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, H = p.H, hc = p.hc, HC = hc * H;
    const float* K = p.KEY + (size_t)t * HC; const float* X = p.X + (size_t)t * HC; const float* V = p.VAL + (size_t)t * H;
    float* GV = p.GV + (size_t)t * HC; float* GN = p.GVN + (size_t)t * HC;
    __shared__ float rk[8], rq[8], sg[8];
    if (warp < hc) { const float a = q4_rinv(q4_wss(K + (size_t)warp * H, H, lane), H, p.eps), b = q4_rinv(q4_wss(X + (size_t)warp * H, H, lane), H, p.eps); if (lane == 0) { rk[warp] = a; rq[warp] = b; } }
    __syncthreads();
    for (int j = tid; j < H; j += blockDim.x)
        for (int s = 0; s < hc; s++) {
            const size_t o = (size_t)s * H + j;
            GN[o] = bf16r(__fmul_rn(bf16r(__fmul_rn(__fmul_rn(K[o], rk[s]), __fadd_rn(1.0f, p.nk[o]))), bf16r(__fmul_rn(__fmul_rn(X[o], rq[s]), __fadd_rn(1.0f, p.nq[o])))));
        }
    __syncthreads();
    if (warp < hc) {
        float gt = bf16r(__fdiv_rn(bf16r(q4_wsum(GN + (size_t)warp * H, H, lane)), __fsqrt_rn((float)H)));
        gt = bf16r(__fmul_rn(bf16r(__fsqrt_rn(fmaxf(fabsf(gt), 1e-6f))), gt > 0.f ? 1.0f : (gt < 0.f ? -1.0f : 0.0f)));
        if (lane == 0) sg[warp] = bf16r(fm_sigmoidf(gt));
    }
    __syncthreads();
    for (int j = tid; j < H; j += blockDim.x)
        for (int s = 0; s < hc; s++) GV[(size_t)s * H + j] = bf16r(__fmul_rn(sg[s], V[j]));
    __syncthreads();
    if (warp < hc) { const float a = q4_rinv(q4_wss(GV + (size_t)warp * H, H, lane), H, p.eps); if (lane == 0) rk[warp] = a; }
    __syncthreads();
    for (int j = tid; j < H; j += blockDim.x)
        for (int s = 0; s < hc; s++) { const size_t o = (size_t)s * H + j; GN[o] = bf16r(__fmul_rn(__fmul_rn(GV[o], rk[s]), __fadd_rn(1.0f, p.nc[o]))); }
}
// ---- PLE layer, part b (one thread per channel): dilated causal conv over [state rows, GVN rows of the pass] + SiLU, added
// with GV to the streams; the state (the last (Kc - 1) * dil normed values, oldest first) is updated in place. mode 1: the
// state before the pass is saved to bak; mode 2 (commit of T < pass tokens): state = rows T .. of [bak, GVN], no output.
struct PleBP { float* X; const float* GV; const float* GVN; const float* cw; float* st; float* bak; int HC, Kc, dil, T, mode; };
extern "C" __global__ void q4_ple_b(PleBP p) {
    const int SL = (p.Kc - 1) * p.dil;
    for (int ch = blockIdx.x * blockDim.x + threadIdx.x; ch < p.HC; ch += gridDim.x * blockDim.x) {
        float h[64];
        const float* src = p.mode == 2 ? p.bak : p.st;
        for (int q = 0; q < SL; q++) h[q] = src[(size_t)q * p.HC + ch];
        if (p.mode == 1) for (int q = 0; q < SL; q++) p.bak[(size_t)q * p.HC + ch] = h[q];
        const float* w = p.cw + (size_t)ch * p.Kc;
        if (p.mode != 2)
            for (int t = 0; t < p.T; t++) {
                float a = 0.f;
                for (int q = 0; q < p.Kc; q++) { const int r = t + q * p.dil; const float hv = r < SL ? h[r] : p.GVN[(size_t)(r - SL) * p.HC + ch]; a = __fadd_rn(a, __fmul_rn(hv, w[q])); }
                const size_t o = (size_t)t * p.HC + ch;
                p.X[o] = bf16r(__fadd_rn(p.X[o], bf16r(__fadd_rn(p.GV[o], bf16r(fm_siluf(bf16r(a)))))));
            }
        for (int q = 0; q < SL; q++) { const int r = p.T + q; p.st[(size_t)q * p.HC + ch] = r < SL ? h[r] : p.GVN[(size_t)(r - SL) * p.HC + ch]; }
    }
}
// ---- MTP block input (grid (n, hc + 1), 256 threads): block y < hc: stream y of the hidden streams, rmsnorm -> HNM (the
// input of fc_hidden); block y == hc: embedding row, rmsnorm -> EN (the input of fc_embedding)
struct MtpInP { const float* S; const float* E; const float* nh; const float* ne; float* HNM; float* EN; int H, hc; float eps; };
extern "C" __global__ void __launch_bounds__(256) q4_mtp_in(MtpInP p) {
    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, H = p.H;
    const float* x = s < p.hc ? p.S + ((size_t)t * p.hc + s) * H : p.E + (size_t)t * H;
    const float* w = s < p.hc ? p.nh + (size_t)s * H : p.ne;
    float* y = s < p.hc ? p.HNM + ((size_t)t * p.hc + s) * H : p.EN + (size_t)t * H;
    __shared__ float rs;
    if (tid < 32) { const float r = q4_rinv(q4_wss(x, H, tid), H, p.eps); if (tid == 0) rs = r; }
    __syncthreads();
    for (int j = tid; j < H; j += blockDim.x) y[j] = bf16r(__fmul_rn(__fmul_rn(x[j], rs), __fadd_rn(1.0f, w[j])));
}
// X[t][s][j] = bf16(fc_hidden(stream s)[j] + fc_embedding[j]); hp rows are (position, stream)
struct MtpAddP { QRed hp, e; float* X; int H, hc, n; };
extern "C" __global__ void q4_mtp_add(MtpAddP p) {
    const size_t tot = (size_t)p.n * p.hc * p.H;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < tot; k += (size_t)gridDim.x * blockDim.x) {
        const int j = (int)(k % p.H), ts = (int)(k / p.H), t = ts / p.hc;
        p.X[k] = bf16r(__fadd_rn(qred(p.hp, ts, j), qred(p.e, t, j)));
    }
}
// ---- outputs: first index of the largest logit of each row (numpy argmax); block of 1024 threads per row. pmax (may be
// null): the softmax probability of that logit, a confidence used only to choose how many drafts to chain (heuristic).
// ---- argmax of the logit rows (ties: lowest index) and, on request, the probability of the maximum. The megabyte of a row
// goes through the whole card instead of one block: q4_amax_a, grid (row, 128 chunks): the best (value, index) of each chunk
// -> cv / ci [row][128]; q4_amax_b, one block per row: the best candidate -> out[row], its value -> mx[row]. With pmax:
// q4_amax_c, the same grid: partial sums of exp(x - max) per chunk (threads, then lanes, then warps: a fixed order) -> cv;
// q4_amax_d: their sum in a fixed tree -> pmax[row] = 1 / sum (a confidence for the drafts, not a quantity of the contract).
struct AmaxP { const float* x; int ld, n; float* cv; int* ci; int* out; float* mx; float* pmax; };
__device__ __forceinline__ void q4_best(float& bv, int& bi, const float v, const int i) { if (i >= 0 && (bi < 0 || v > bv || (v == bv && i < bi))) { bv = v; bi = i; } }
extern "C" __global__ void __launch_bounds__(256) q4_amax_a(AmaxP p) {
    const int row = blockIdx.x, nb = gridDim.y, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int len = (p.n + nb - 1) / nb, i0 = b * len, i1 = min(p.n, i0 + len);
    const float* r = p.x + (size_t)row * p.ld;
    __shared__ float wv[8]; __shared__ int wi[8];
    float bv = 0.f; int bi = -1;
    for (int i = i0 + tid; i < i1; i += blockDim.x * 8) {   // this thread's elements, eight requested at a time
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * blockDim.x; v[u] = k < i1 ? r[k] : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * blockDim.x; if (k < i1 && (bi < 0 || v[u] > bv)) { bv = v[u]; bi = k; } }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_sync(0xffffffffu, bv, lane ^ o); const int oi = __float_as_int(__shfl_sync(0xffffffffu, __int_as_float(bi), lane ^ o)); q4_best(bv, bi, ov, oi); }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) { for (int w = 1; w < nw; w++) q4_best(bv, bi, wv[w], wi[w]); p.cv[(size_t)row * nb + b] = bv; p.ci[(size_t)row * nb + b] = bi; }
}
extern "C" __global__ void __launch_bounds__(256) q4_amax_b(AmaxP p, int nb) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float wv[8]; __shared__ int wi[8];
    float bv = 0.f; int bi = -1;
    for (int k = tid; k < nb; k += blockDim.x) q4_best(bv, bi, p.cv[(size_t)row * nb + k], p.ci[(size_t)row * nb + k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const float ov = __shfl_sync(0xffffffffu, bv, lane ^ o); const int oi = __float_as_int(__shfl_sync(0xffffffffu, __int_as_float(bi), lane ^ o)); q4_best(bv, bi, ov, oi); }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) { for (int w = 1; w < nw; w++) q4_best(bv, bi, wv[w], wi[w]); p.out[row] = bi; if (p.mx) p.mx[row] = bv; }
}
extern "C" __global__ void __launch_bounds__(256) q4_amax_c(AmaxP p) {
    const int row = blockIdx.x, nb = gridDim.y, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int len = (p.n + nb - 1) / nb, i0 = b * len, i1 = min(p.n, i0 + len);
    const float* r = p.x + (size_t)row * p.ld; const float mx = p.mx[row];
    __shared__ float ws[8];
    float sm = 0.f;
    for (int i = i0 + tid; i < i1; i += blockDim.x * 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * blockDim.x; v[u] = k < i1 ? r[k] : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) if (i + u * (int)blockDim.x < i1) sm = __fadd_rn(sm, fm_expf(__fsub_rn(v[u], mx)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sm = __fadd_rn(sm, __shfl_sync(0xffffffffu, sm, lane ^ o));
    if (lane == 0) ws[warp] = sm;
    __syncthreads();
    if (tid == 0) { float a = ws[0]; for (int w = 1; w < nw; w++) a = __fadd_rn(a, ws[w]); p.cv[(size_t)row * nb + b] = a; }
}
extern "C" __global__ void __launch_bounds__(256) q4_amax_d(AmaxP p, int nb) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float ws[8];
    float sm = 0.f;
    for (int k = tid; k < nb; k += blockDim.x) sm = __fadd_rn(sm, p.cv[(size_t)row * nb + k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sm = __fadd_rn(sm, __shfl_sync(0xffffffffu, sm, lane ^ o));
    if (lane == 0) ws[warp] = sm;
    __syncthreads();
    if (tid == 0) { float a = ws[0]; for (int w = 1; w < nw; w++) a = __fadd_rn(a, ws[w]); p.pmax[row] = __fdiv_rn(1.0f, a); }
}
// ---- the K best logits of each row in decreasing order (ties: lowest index): all a top-k sampler needs, so the megabyte
// of a row stays on the device. q4_topk_a, grid (row, nb chunks of at most 2 048 logits): the K best of each chunk -> cv /
// ci [row][chunk][K] (index -1: none); q4_topk_b, one block per row: the K best of the nb x K candidates -> ov / oi
// [row][K]. A block holds its elements in registers (8 per thread) and takes the best one K times: per round the best
// remaining element of each thread, of each warp (shuffles), then of the block (shared memory); its owner drops it.
struct TopkP { const float* x; int ld, n, K, nb; float* cv; int* ci; float* ov; int* oi; };
__device__ __forceinline__ void q4_take_k(float* ev, int* ei, const int K, float* wv, int* wi, float* ov, int* oi) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    for (int r = 0; r < K; r++) {
        float bv = 0.f; int bi = -1;
#pragma unroll
        for (int u = 0; u < 8; u++) q4_best(bv, bi, ev[u], ei[u]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { const float xv = __shfl_sync(0xffffffffu, bv, lane ^ o); const int xi = __float_as_int(__shfl_sync(0xffffffffu, __int_as_float(bi), lane ^ o)); q4_best(bv, bi, xv, xi); }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        bv = wv[0]; bi = wi[0];
        for (int w = 1; w < nw; w++) q4_best(bv, bi, wv[w], wi[w]);
#pragma unroll
        for (int u = 0; u < 8; u++) if (ei[u] == bi) ei[u] = -1;
        if (tid == 0) { ov[r] = bv; oi[r] = bi; }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_topk_a(TopkP p) {
    const int row = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int len = (p.n + p.nb - 1) / p.nb, i0 = b * len, i1 = min(p.n, i0 + len);
    const float* r = p.x + (size_t)row * p.ld;
    __shared__ float wv[32]; __shared__ int wi[32];
    float ev[8]; int ei[8];
#pragma unroll
    for (int u = 0; u < 8; u++) { const int k = i0 + tid + u * (int)blockDim.x; ei[u] = k < i1 ? k : -1; ev[u] = k < i1 ? r[k] : 0.f; }
    q4_take_k(ev, ei, p.K, wv, wi, p.cv + ((size_t)row * p.nb + b) * p.K, p.ci + ((size_t)row * p.nb + b) * p.K);
}
extern "C" __global__ void __launch_bounds__(1024) q4_topk_b(TopkP p) {
    const int row = blockIdx.x, tid = threadIdx.x, nc = p.nb * p.K;
    __shared__ float wv[32]; __shared__ int wi[32];
    float ev[8]; int ei[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const int k = tid + u * (int)blockDim.x; const bool in = k < nc;
        ei[u] = in ? p.ci[(size_t)row * nc + (in ? k : 0)] : -1; ev[u] = in ? p.cv[(size_t)row * nc + (in ? k : 0)] : 0.f;
    }
    q4_take_k(ev, ei, p.K, wv, wi, p.ov + (size_t)row * p.K, p.oi + (size_t)row * p.K);
}
// ---- Expert cache in VRAM (tier 5). A routed expert of tier 5 keeps an F1XV copy in page-locked host memory -- one blob:
// gate_up then down, each matrix as data | wide and escape stream | row prefixes | half steps, every part 16-byte aligned --
// and the card keeps a bounded pool of slots of the largest blob. Before the experts of a layer run, q4_xcm (one block)
// looks the selected tier-5 experts up: a resident one is marked used; a missing one takes the slot the clock hand finds (a
// slot used by this launch is never taken, a slot used since the hand last went by gets a second chance), its two job
// templates are pointed at the slot and its copy is queued; q4_xcc then copies the queued blobs over the bus, and q4_fvm /
// q4_fvg read the experts from VRAM like any F1XV expert: the bits of every other placement. When the pool cannot take every
// miss of a launch (a pool smaller than the experts of one layer), the experts left over are read from host memory where
// they are, by the same kernels: slower, the same bits. No host step: the pass stays one graph.
// ctl: [0] epoch (one per launch) [1] clock hand [2] blobs queued by the last launch [3] slots in use [4] launch
// whose copies are under way on another stream (0: none): its slots are not taken [5] while a prompt is read layer by layer: the
// ctl[5] slots from ctl[7] on only take the experts it brings, the others only those of the writing (a reading goes through every expert once:
// it would push out all the ones the answers being written use) [6] the clock hand of the former; cnt: [0] selections found resident
// [1] blobs copied [2] experts read from host memory (pool full) [3] bytes copied.
// CUDA only: the cache moves blobs between host and device addresses held as integers, which a unified-memory machine has no
// use for (the planner never gives tier 5 there) and Metal cannot express; the host treats the two kernels as optional.
#if __CUDA_ARCH__ > 0
struct XcP {
    const int* sel; int np, row, E, nslots; int* cmap; int* owner; unsigned* stamp; unsigned char* ref; unsigned* ctl;
    unsigned long long* cnt; const unsigned long long* src; const unsigned* len; const FXJob* rel13; const FXJob* rel2;
    FXJob* t13; FXJob* t2; unsigned long long slots, sbytes; unsigned long long* cq;
    int prot, pad; unsigned* nq;                                // prot 1: the slots of the launch before are not taken either; 2: ctl[4] = this launch; nq: [2] = blobs queued, too
    const unsigned long long* addr;                             // address of each slot (the pool, then the room lent by the context); nslots 0: ctl[3] slots
};
#define XC_HELD 0xffffffffu                                     // stamp of a slot that must not be taken (its room is used by the prompt reading)
__device__ __forceinline__ FXJob xc_at(FXJob J, unsigned long long b) {   // offsets of a blob -> addresses
    J.data = (const u32*)(b + (unsigned long long)J.data); J.exc = (const u32*)(b + (unsigned long long)J.exc);
    J.excb = (const u32*)(b + (unsigned long long)J.excb); J.hs = (const float*)(b + (unsigned long long)J.hs);
    return J;
}
extern "C" __global__ void __launch_bounds__(256) q4_xcm(XcP p) {
    __shared__ int miss[512]; __shared__ int nmiss; __shared__ unsigned ep; __shared__ unsigned long long nhit;
    const int tid = threadIdx.x, base = p.row * p.E;
    if (tid == 0) { ep = p.ctl[0] + 1u; p.ctl[0] = ep; nmiss = 0; nhit = 0ull; }
    __syncthreads();
    for (int k = tid; k < p.np; k += blockDim.x) {
        const int e = p.sel[k], key = base + e;
        if (p.src[key] == 0ull) continue;                       // not a tier-5 expert
        const int s = atomicCAS(&p.cmap[key], -1, -2);          // -2: queued by this launch
        if (s == -1) { const int i = atomicAdd(&nmiss, 1); miss[i] = e; }
        else { if (s >= 0) { p.stamp[s] = ep; if (!(p.prot & 4)) p.ref[s] = 1; } atomicAdd(&nhit, 1ull); }
    }
    __syncthreads();
    if (tid >= 32) return;
    const unsigned rs = p.ctl[5]; const bool inr = rs && (p.prot & 4);      // prot 4: the reading of whole layers
    const int lane = tid, tot = p.nslots > 0 ? p.nslots : (int)p.ctl[3], r0 = (int)p.ctl[7], n = inr ? (int)rs : tot - (int)rs, nm = nmiss;
    unsigned hand = p.ctl[inr ? 6 : 1]; int done = 0; const unsigned fly = p.ctl[4];
    const int max_steps = 2 * (n / 32 + 2) + 2;                 // two sweeps clear every second chance
    for (int step = 0; done < nm && step < max_steps; step++) {
        const bool valid = lane < n;                            // a pool of fewer than 32 slots (tests): no slot twice in a step
        const int i0 = valid ? (int)((hand + (unsigned)lane) % (unsigned)n) : 0, s = inr ? r0 + i0 : i0 < r0 ? i0 : i0 + (int)rs;
        const unsigned st = valid ? p.stamp[s] : ep; const unsigned char rf = valid ? p.ref[s] : (unsigned char)0;
        const bool fr = st != ep && st != XC_HELD && !(fly && st == fly) && !((p.prot & 1) && st + 1u == ep), cand = fr && !rf;
        const unsigned b = __ballot_sync(0xffffffffu, cand);
        const int need = nm - done; int took = __popc(b), endl = n < 32 ? n : 32;
        if (took > need) { unsigned bb = b; for (int i = 1; i < need; i++) bb &= bb - 1u; endl = __ffs(bb); took = need; }
        if (lane < endl && fr && rf) p.ref[s] = 0;              // the hand goes by: second chance used
        const int rank = __popc(b & ((1u << lane) - 1u));
        if (cand && rank < need) {
            const int q = done + rank, e = miss[q], key = base + e, old = p.owner[s];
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
    for (int q = done + lane; q < nm; q += 32) {                // pool full for this launch: read from host memory
        const int e = miss[q], key = base + e; const unsigned long long hb = p.src[key];
        p.t13[e] = xc_at(p.rel13[key], hb); p.t2[e] = xc_at(p.rel2[key], hb); p.cmap[key] = -1;
    }
    if (lane == 0) {
        unsigned long long bytes = 0ull;
        for (int q = 0; q < done; q++) bytes += p.cq[3 * q + 2];
        if (p.prot & 2) p.ctl[4] = ep;
        p.ctl[inr ? 6 : 1] = hand; p.ctl[2] = (unsigned)done; if (p.nq) p.nq[2] = (unsigned)done;
        p.cnt[0] += nhit; p.cnt[1] += (unsigned long long)done; p.cnt[2] += (unsigned long long)(nm - done); p.cnt[3] += bytes;
    }
}
// The experts the next layer will probably select, for T tokens. lp [T][E] (q4_dense): the logits of that layer estimated from
// the input of the experts of the current one (Q4Gpu::xca_w), to which the mean gap seen so far between such an estimate and
// the logits the layer then had is added (bias; bias0 / la0 / lp0: the same of the current layer, whose logits are known now).
// Kept: per token, at most K experts, those above the KK-th estimate (KK: experts per token) by th at least -- an estimate close
// to the limit is wrong half of the time, and a copy made for nothing costs the bus and a slot. Only what is copied ahead of
// time depends on it, never a result.
struct XcaP { const float* lp; float* bias; const float* la0; const float* lp0; float* bias0; int T, E, K, KK; int* sel; float th; int pad; };
extern "C" __global__ void __launch_bounds__(256) q4_xca(XcaP p) {
    __shared__ float v[512]; __shared__ float lim; __shared__ int best; __shared__ int kept[64];
    const int t = blockIdx.x, E = p.E < 512 ? p.E : 512, tid = threadIdx.x;
    if (t == 0 && p.la0) for (int e = tid; e < E; e += blockDim.x) {
        float d = 0.f; for (int r = 0; r < p.T; r++) d += p.la0[(size_t)r * p.E + e] - p.lp0[(size_t)r * p.E + e];
        p.bias0[e] += 0.05f * (d / (float)p.T - p.bias0[e]);
    }
    for (int e = tid; e < E; e += blockDim.x) v[e] = p.lp[(size_t)t * p.E + e] + p.bias[e];
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const float x = v[e]; int rank = 0;
        for (int j = 0; j < E; j++) rank += (v[j] > x || (v[j] == x && j < e)) ? 1 : 0;
        if (rank == p.KK - 1) lim = x;
        if (rank == 0) best = e;
        if (rank < p.K) kept[rank] = e;
    }
    __syncthreads();
    if (tid < p.K) { const int e = kept[tid]; p.sel[t * p.K + tid] = v[e] >= lim + p.th ? e : best; }
}
// slots [s0, n) given up by the cache: their experts are no longer there (the prompt reading of the carving state holds its
// buffers in them, q4_xc_carve)
struct XciP { int* cmap; int* owner; unsigned* stamp; unsigned char* ref; int s0, n; unsigned st; int live; unsigned* ctl; };   // st: their stamp (0, or XC_HELD); live > 0: slots in use from now on, < 0: no copies under way any more
extern "C" __global__ void __launch_bounds__(256) q4_xci(XciP p) {
    for (int s = p.s0 + blockIdx.x * blockDim.x + threadIdx.x; s < p.n; s += gridDim.x * blockDim.x) {
        const int o = p.owner[s];
        if (o >= 0) p.cmap[o] = -1;
        p.owner[s] = -1; p.stamp[s] = p.st; p.ref[s] = 0;
    }
    if (p.live > 0 && blockIdx.x == 0 && threadIdx.x == 0) p.ctl[3] = (unsigned)p.live;
    if (p.live < 0 && blockIdx.x == 0 && threadIdx.x == 0) p.ctl[4] = 0u;
}
// the blobs q4_xcm queued, host -> VRAM: 16-byte loads over the bus, four in flight per thread
struct XccP { const unsigned* ctl; const unsigned long long* cq; };
extern "C" __global__ void __launch_bounds__(256) q4_xcc(XccP p) {
    const int n = (int)p.ctl[2];
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int i = 0; i < n; i++) {
        const uint4* s = (const uint4*)p.cq[3 * i]; uint4* d = (uint4*)p.cq[3 * i + 1]; const size_t nv = (size_t)(p.cq[3 * i + 2] / 16ull);
        size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        for (; k + 3 * stride < nv; k += 4 * stride) {
            const uint4 a = s[k], b = s[k + stride], c = s[k + 2 * stride], e = s[k + 3 * stride];
            d[k] = a; d[k + stride] = b; d[k + 2 * stride] = c; d[k + 3 * stride] = e;
        }
        for (; k < nv; k += stride) d[k] = s[k];
    }
}
#endif
// reduced rows of a product whose partials no kernel consumes (segmented lm_head of a small model): Y[t][row]
struct RedP { QRed r; float* Y; };
extern "C" __global__ void q4_redk(RedP p) {
    const size_t tot = (size_t)p.r.m * p.r.T;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < tot; k += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(k / p.r.m), row = (int)(k % p.r.m);
        p.Y[(size_t)t * p.r.ldy + row] = qred(p.r, t, row);
    }
}
)KERNEL";

// ------------------------------------------------------------------------------------------------ host side
// host mirrors of the kernel parameter structures (same field order and types: same layout)
typedef unsigned long long q4p;
struct QRedH { q4p P, Y; int32_t nseg, m, ldy, T; };
struct Q4MkH { q4p tmpl, sel; int32_t npair, KK; q4p X; int32_t ldx, xpair; q4p Y; int32_t m, nunits; q4p P; int32_t pstride; q4p kind; int32_t nseg, pad; };
struct FKVHost { q4p tab, data, grpoff, hs, base; int32_t lo[8]; uint32_t esc[8]; uint32_t c_cum1, c_cum2, c_f0, c_f1, c_f2; int32_t n, m, nseg, sbk, pad; };
static_assert(sizeof(FKVHost) == 144, "FKV layout");
struct MkKH { q4p tmpl, kind, sel; int32_t npair, KK; q4p X; int32_t ldx, xpair; q4p Y; int32_t m, bpj; q4p P; int32_t pstride; q4p err; };
struct HcnPH { q4p X, injw; int32_t mode; QRedH o; Q4MkH dn; q4p wt, ord; QRedH sh; q4p sgv, nw, HN, iw, INJ; int32_t H, hc; float eps; };
struct HcuPH { FXJobHost up; QRedH d; q4p HN, mixed; int32_t H, hc, R, pad; q4p iw, INJ, S; };
struct MixPH { QRedH u; q4p HN, mixed; int32_t H, hc; };
struct HcsPH { QRedH d; q4p S; int32_t R, hc; };
struct DensePH4 { q4p W; int32_t rows, n; q4p X; int32_t ldx, T; q4p Y; int32_t ldy; };
struct GdnPH { q4p X; int32_t ldx; QRedH q, z; q4p in_a, in_b, A_log, dt_bias, cw, gw, conv, ssm, core, bconv, bssm, trx, tra, trb; int32_t T, H, nk, nv, kd, vd, K, sig, mode; float eps; int32_t h0, pad; };
struct GdaPH { GdnPH g; q4p gv, gz, gq, gk, gg; };
struct GdpPH { q4p X; int32_t ldx; QRedH q, z; q4p in_a, in_b, A_log, dt_bias, cw, conv, gv, gz, gq, gk, gg; int32_t T, H, nk, nv, kd, vd, K; q4p pa, pb; };
struct GdrPH { q4p gv, gq, gk, gg, ssm, go; int32_t T, nk, nv, kd, vd; };
struct GdoPH { q4p go, gz, gw, core; QRedH q; q4p conv; int32_t T, nk, nv, kd, vd, K, sig; float eps; };
struct QprepPH { QRedH q, k, v; q4p IQ; int32_t ldiq; q4p qn, kn, iqn, ikn, rope; int32_t ldr; q4p Qr, Iqn, kc, vc, ik, kg, pos; int32_t T, nh, nkv, hd, rd, ih, ihd, G, t_out; float eps; int32_t ldc; };
struct QselPH { q4p Iqn, kg, pos; int32_t t_out, ih, ihd, G, kmax; q4p scg; int32_t ldscg; q4p vis, nvis; int32_t ldvis; };
struct QsumPH { q4p C; int32_t ldc, ih, G, kmax, g0, ng; q4p pos, scg; int32_t ldscg; float dv; };
struct AsdPH { q4p Qr, Qb, S, P, vis, nvis; int32_t ldvis; q4p pos; int32_t rows, nh, nkv, hd, L; float scale; };          // q4_aqb / q4_asd (Metal: dense attention)
struct AogPH { q4p O; QRedH q; q4p core; int32_t ldcore, rows, nh, nkv, hd; };
struct AttnPH4 { q4p Qr; QRedH q; q4p kc, vc, vis, nvis; int32_t ldvis; q4p pos; int32_t t_out, nh, nkv, hd, maxk, nbmax; float scale; q4p sc, part, core; int32_t ldcore; };
struct RoutePH4 { q4p lgt, X; int32_t ldx, H, E, KK; q4p sel, wt, ord, cnt, sgw, sgv; QRedH g, u; q4p sa; int32_t SI; float rp; int32_t kmin; };
struct EactPH { Q4MkH p; q4p act; int32_t I; };
struct Q4GrpPH { q4p sel, kind, tmpl, grp; int32_t np, E, GS, pad; };               // must match struct Q4GrpP of the kernel source
struct Q4MkGH { Q4MkH p; q4p grp; };                                              // must match struct MkG
struct PleAPH { q4p KEY, VAL, X, nk, nq, nc, GV, GVN; int32_t H, hc; float eps; };
struct PleBPH { q4p X, GV, GVN, cw, st, bak; int32_t HC, Kc, dil, T, mode; };
struct MtpInPH { q4p S, E, nh, ne, HNM, EN; int32_t H, hc; float eps; };
struct MtpAddPH { QRedH hp, e; q4p X; int32_t H, hc, n; };
struct RedPH { QRedH r; q4p Y; };
struct AmaxPH { q4p x; int32_t ld, n; q4p cv, ci, out, mx, pmax; };
struct TopkPH { q4p x; int32_t ld, n, K, nb; q4p cv, ci, ov, oi; };
static const int Q4_TOPK_MAX = 64;                     // top-k of the sampler served on the device (candidates: nb x K <= 8 192)

struct Q4GHC { CUdeviceptr norm = 0, inj = 0; };
struct Q4GLayer {
    Q4GHC hca, hcm;
    CUdeviceptr in_a = 0, in_b = 0, A_log = 0, dt_bias = 0, conv_w = 0, gnorm_w = 0;
    CUdeviceptr q_norm = 0, k_norm = 0, idx_qk = 0, idx_qn = 0, idx_kn = 0;
    CUdeviceptr router = 0, shared_gate = 0, cnt = 0;
    CUdeviceptr ple_key = 0, ple_value = 0, ple_nk = 0, ple_nq = 0, ple_nc = 0, ple_conv = 0;
    CUdeviceptr t13 = 0, t2 = 0;                    // job templates of the routed experts (FXJob per expert; F1X4 or FX8)
    CUdeviceptr k13 = 0, k2 = 0, kind = 0;          // mixed placement: FKV templates of the FV2 experts, kind [n_exp] (0 fixed width, 1 FV2)
    int n_fx = 0, n_fk = 0, n_fv = 0, n_od = 0, seg13 = 1, seg2 = 1;
    int n_fxo = 0;                                  // fixed-width experts not in F1X4 (FX6 / FX8: q4_fwm, not grouped)
    bool xgt_ok = true;                             // every F1X4 / F1XV expert has segments of whole pairs (q4_xgt)
    CUdeviceptr xc_ids = 0;                         // the tier-5 experts of the layer (q4_xc_prefetch: all of them, before the layer)
    int n_xc = 0, row = -1;                         // tier-5 experts of the layer (cached in VRAM: q4_xcm before the experts run); row of the layer
};
struct Q4Df;                                           // the DFlash2 drafter (q4_dflash.inc)
struct Q4Gpu {
    CUmodule mod = nullptr;
    bool t2as3 = true;                                 // Metal: FX6 / FX8 products of 2 tokens by the kernels of 3 (FORMIC_Q4_T2AS3)
    CUfunction f_gdrm = nullptr;                       // Metal: the fast delta rule with a state column over 4 threads (cu2msl patch; FORMIC_Q4_READ_GDRM=0: q4_gdrf)
    CUfunction qfw[9] = { nullptr }, qfw8[9] = { nullptr };     // Metal: the F1X4 / FX8 dense kernels of this module (they follow its kernel variants)
    CUfunction f_gda = nullptr, f_gdb = nullptr;                // Gated DeltaNet of a decoding pass in two launches (CUDA; FORMIC_Q4_GDN_TWO=0: q4_gdn)
    CUfunction f_gdp = nullptr, f_gdr = nullptr, f_gdo = nullptr, f_gdrf = nullptr; bool gdn_split = true; int gdn_dsplit = 0;     // split Gated DeltaNet of the block reading (CUDA only); of the decoding passes (Metal)
    CUfunction f_hcn = nullptr, f_hcu[9] = { nullptr }, f_mix = nullptr, f_hcs = nullptr, f_dense = nullptr, f_gdn = nullptr, f_qprep = nullptr, f_qsel = nullptr,
               f_attn = nullptr, f_route = nullptr, f_fwm = nullptr, f_eact = nullptr, f_ple_a = nullptr, f_ple_b = nullptr, f_mtp_in = nullptr, f_mtp_add = nullptr,
               f_argmax = nullptr, f_red = nullptr, f_fkm = nullptr;
    // mixed placement of the experts: tier [(layers (+ MTP)) x n_exp] = 0 fixed width in VRAM, 1 FV2 in VRAM, 2 FV2 in page-locked host memory
    std::vector<uint8_t> tier; std::unordered_map<const FE8*, FKVHost> fkv; std::vector<void*> pinned; CUdeviceptr arena = 0;
    double fv_res_bytes = 0, fv_str_bytes = 0, fx_exp_bytes = 0; int n_t0 = 0, n_t1 = 0, n_t2 = 0; bool any_fk = false;
    // tier 4: F1XV experts (3 or 4 bits per value, kernel q4_fvm); xv_off: word offset of the escape stream in the aux array
    CUfunction f_grp = nullptr, f_fvg = nullptr, f_fwg = nullptr;       // experts grouped by expert (block reading)
    CUfunction f_fvc = nullptr, f_fwc = nullptr;                         // the same on the Tensor Cores (not bit-identical)
    CUfunction f_wide[3][2] = { { nullptr } }; int wide_occ[3][2] = { { 0 } };   // dense kernels of 16 / 32 tokens: [format F1X4, FX8, FX6][16, 32]
    CUfunction f_wx[3][2] = { { nullptr } };          // S5 exact dense kernels with shared inputs: [format][32, 64 tokens]
    bool read_wx = true, wx_all = true;                // read_wx: the block reading's exact products use them; wx_all: every segment is whole pairs
    bool read_rows = true;                             // block reading: the row kernels (norms, injections, mixes, routing) by groups of W rows, not per chunk of 8
    bool wx_ok(int wi) const { return read_wx && wx_all && wi >= 1 && f_wx[0][wi - 1] && f_wx[1][wi - 1] && f_wx[2][wi - 1]; }
    CUfunction f_widec[3][3] = { { nullptr } }; int widec_occ[3][3] = { { 0 } }; // the same on the Tensor Cores: [format][16, 32, 64] (not bit-identical)
    bool read_tc = false;                              // block reading: dense products on the Tensor Cores (FORMIC_Q4_READ_TC)
    bool read_atc = true;                              // ... and the QSA attention of a stage in one Tensor-Core launch (q4_atc; FORMIC_Q4_READ_ATC=0: the four kernels)
    float route_p = 0.f; int route_kmin = 0;           // dynamic routing (FORMIC_Q4_ROUTE_P, FORMIC_Q4_ROUTE_KMIN; research): see q4_route
    bool blas_rbf = false;                              // cuBLAS outputs rounded to bf16 (FORMIC_Q4_READ_RBF=1; default: left in fp32)
    int qsc_blas = 1;                                   // block reading: the indexer scores by cuBLAS (FORMIC_Q4_READ_QBLAS=0: q4_qsc)
    bool read_mseg = true;                              // block reading: the grouped experts by row tile, all segments at once (FORMIC_Q4_READ_MSEG)
    bool read_bprep = true;                             // block reading: the attention preparation of a stage in one launch (FORMIC_Q4_READ_BPREP)
    int dense_blas = 1;                                 // block reading: the fp32 matrices by cuBLAS (FORMIC_Q4_READ_DBLAS=0: the engine kernel)
    bool read_bsel = true;                              // block reading: the indexer selection of a stage in one launch (FORMIC_Q4_READ_BSEL)
    int read_layers = -1;                               // rows of a group read layer by layer (FORMIC_Q4_READ_LAYERS; -1: automatic, 0: off)
    bool read_blas = false; size_t blas_mb = 160;      // block reading: dense products by cuBLAS (FORMIC_Q4_READ_BLAS=0: the engine's kernels)
    // Metal builds (Apple GPUs, no Tensor Cores): the same products on the simdgroup matrices of the backend (q4_blas_load), and
    // the routed experts of a block written out in bf16 by chunks of experts then multiplied grouped (q4_mx_run; FORMIC_Q4_READ_MX=0:
    // the engine's grouped kernels). On CUDA builds FORMIC_Q4_READ_MX=1 runs that path with a plain kernel (q4_xbg; a check of it)
    bool read_mtl = false, read_mx = false; int mx_ch = 64;
    CUfunction f_unpack_tab = nullptr, f_xbg = nullptr;
    // Metal: dense QSA attention of a stage on the matrix units (two products per kv head against the keys [0, L): q4_gblock_layer)
    // while the context is at most ad_max positions (FORMIC_Q4_READ_ADENSE; 0: never; above it the four kernels of the engine)
    CUfunction f_aqb = nullptr, f_asd = nullptr, f_aog = nullptr; int ad_max = 0;
    int read_k = 0;                                    // Metal, fast reading: experts per token of the blocks (FORMIC_Q4_READ_EXPERTS; 0: those of the writing)
    // Metal, fast reading in 8-bit integers (FORMIC_Q4_READ_I8; int8 x int8 on the matrix units: 117 TOP/s against 62 TFLOP/s in bf16,
    // Apple M5 Max): 8-bit copies of the kept dense matrices and of the routed experts with a scale per row (wkeep8 by matrix,
    // mx_keep8 by template table: {int8 weights, row scales}); the inputs of a product are converted to 8 bits per row.
    bool read_i8 = false;
    std::unordered_map<const void*, std::pair<CUdeviceptr, CUdeviceptr>> wkeep8; std::unordered_map<CUdeviceptr, std::pair<CUdeviceptr, CUdeviceptr>> mx_keep8;
    CUfunction f_w8sim = nullptr; bool w8sim = false;   // DIAGNOSTIC (FORMIC_Q4_READ_W8SIM, Metal): kept bf16 weights rounded to 8 bits per row
    CUfunction f_tobq = nullptr; bool q8sim = false;   // DIAGNOSTIC (FORMIC_Q4_READ_Q8SIM, Metal): inputs of the dense products rounded to 8 bits per row
    // bf16 copies of the routed experts of a layer kept on the card (fm_q4_mx_keep; unified memory with room for them): by the
    // address of the layer's template table (D.t13 / D.t2) -> [n_exp][M][K] bf16. A kept layer is never written out again by
    // q4_mx_run: one grouped launch for its 256 experts instead of a write and a launch per chunk.
    std::unordered_map<CUdeviceptr, CUdeviceptr> mx_keep; size_t mx_keep_bytes = 0; int mx_keep_layers = 0;
    int read_sub = 64;                                 // rows of a stage (a layer read stage by stage): 64, or 256 with cuBLAS (FORMIC_Q4_READ_SUB)
    std::unordered_map<const void*, CUdeviceptr> wkeep; size_t wkeep_bytes = 0;   // cuBLAS: bf16 copies of the dense matrices kept on the card
    uint64_t n_blas = 0, n_blas_miss = 0;              // products enqueued on cuBLAS / wide products left to the engine's kernels
    CUfunction f_fvm = nullptr, f_hci = nullptr, f_amax[4] = { nullptr, nullptr, nullptr, nullptr }, f_topk[2] = { nullptr, nullptr }, f_qsc = nullptr, f_asc = nullptr, f_asm = nullptr, f_aval = nullptr, f_aout = nullptr, f_atc = nullptr, f_unpack = nullptr, f_unpack2 = nullptr, f_tobf = nullptr, f_rbf = nullptr, f_qsum = nullptr, f_xgt = nullptr, f_pleg = nullptr; std::unordered_map<const FE8*, int> xv_off; int n_t4 = 0, n_fxv = 0; double fxv_exp_bytes = 0;
    // tier 3: experts loaded on demand. FV2 blobs uploaded from the page cache into an LRU cache of VRAM slots when the
    // routing of a layer asks for them (the pass then stops at each routing: one synchronisation per layer)
    struct OdSlot { int row = -1, e = -1; uint64_t tick = 0; };
    std::vector<int32_t> od_blk_sel;                          // Metal, block reading with experts on demand: the block's selections (q4_gblock)
    bool od = false; std::vector<OdSlot> od_slots; std::vector<int32_t> od_map; CUdeviceptr od_arena = 0; size_t od_s13 = 0, od_s2 = 0; uint64_t od_tick = 0;
    uint8_t* od_stage = nullptr; FKVHost* od_tstage = nullptr; int32_t* od_sel = nullptr; int od_stage_n = 0;
    // wall clock of the host side (fm_q4_gpu_times): [0] pass: inputs staged (embedding, PLE rows, rope) [1] of which PLE rows
    // [2] pass: graph launch call [3] pass: wait [4] MTP: inputs [5] MTP: launch [6] MTP: wait [7] commit [8..10] calls
    double tm[12] = { 0 };
    uint64_t od_hits = 0, od_miss = 0; double od_up_bytes = 0, od_bytes_req = 0, od_t_build = 0, od_t_wait = 0, od_t_enq = 0; int od_n3 = 0;
    // tier 5: F1XV experts in page-locked host memory, cached in a pool of VRAM slots managed by the card (q4_xcm / q4_xcc)
    CUfunction f_xcm = nullptr, f_xcc = nullptr; bool xc = false; int n_t5 = 0, xc_n = 0; size_t xc_sb = 0; double xc_bytes_req = 0, xc_host_bytes = 0;
    CUdeviceptr xc_arena = 0, xc_cmap = 0, xc_owner = 0, xc_stamp = 0, xc_ref = 0, xc_ctl = 0, xc_cnt = 0, xc_src = 0, xc_len = 0, xc_rel13 = 0, xc_rel2 = 0, xc_cq = 0;
    uint64_t* xc_qh = nullptr;                               // the queue of the copies read by the host (page-locked), for the copy engine
    CUdeviceptr xc_ctl2 = 0, xc_cq2 = 0; CUevent xc_ev[2] = { nullptr, nullptr }; bool xc_pf = false;
    // the experts of the next layer copied while the current one computes (q4_xc_ahead), in a pass of the writing: how many per
    // token (0: off), the layer the last estimate was made for, the last layer of the pass being enqueued (-1: none)
    struct Q4Vis* vis = nullptr;                        // the vision tower on the card (q4_vision.inc)
    std::shared_ptr<struct Q4Vm> vm;                    // the blocks shared by the conversations and the experts (q4_vm.inc)
    struct Q4XhGpu* xh = nullptr;                       // the experts computed by the processor (q4_xh.inc)
    CUfunction f_m[10] = { nullptr }; bool multi_ok = false;        // the kernels of a group pass (q4_multi.inc)
    CUfunction f_xca = nullptr; int xc_ahead = 0, xca_for = -1, xca_hi = -1; CUdeviceptr xca_lp[2] = { 0, 0 }, xca_bias = 0, xca_sel = 0;
    float xca_th = 0.f; std::vector<CUdeviceptr> xca_w; CUdeviceptr xca_ctl[3] = { 0, 0, 0 }, xca_cq[2] = { 0, 0 }; CUevent xca_ev = nullptr;   // [layer]: matrix of the estimate for the layer after it
    // the state whose prompt-reading buffers are carved out of the top of the pool (q4_xc_carve): during its reading only the
    // slots [0, xc_n_pf) hold experts; the writing (and every other state) uses all xc_n of them
    // Slots in use: the pool [0, xc_n), then the room the context lends (q4_kv_lend): the entries of the key / value caches past
    // the text read so far hold nothing, and with a context of 131 072 positions they are 3 GB of a 12 GB card -- 1 800 experts.
    // xc_live: slots in use; lend_pos[i]: first position whose entries the slot xc_n + i covers (descending); xc_held: the
    // region of the reading buffers is held (its slots are marked, q4_xc_carve_take)
    CUdeviceptr xc_addr = 0; int xc_cap = 0, xc_live = 0, lend_front = 0; std::vector<int> lend_pos; struct Q4GState* xc_lender = nullptr; bool xc_held = false; bool xc_sweep = false;   // xc_sweep: a reading of several conversations is under way, its region stays held
    struct Q4GState* xc_carver = nullptr; int xc_n_pf = 0; CUfunction f_xci = nullptr;   // prefetch of a layer's experts (q4_xc_prefetch)
    std::vector<FXJobHost> xc_r13, xc_r2; std::vector<uint64_t> xc_hsrc; std::vector<uint32_t> xc_hlen;   // [rows x n_exp]: blob templates (offsets), host address, bytes
    // arena of the fixed-width experts (chunks of 64 MiB): tens of thousands of device allocations are slow under WDDM / WSL
    // and each one is rounded up by the driver; the records listed here hold arena addresses (never freed one by one)
    CUdeviceptr ar_cur = 0; size_t ar_cap = 0, ar_off = 0; std::vector<FVGpu*> ar_recs;
    // fixed-width format of each placed matrix: 0 F1X4, 1 FX8, 2 FX6 (the value of FXJob.pad0 for the kernels)
    std::unordered_map<const FE8*, int> fmt; CUfunction f_fw6[9] = { nullptr }; int fw6_occ[9] = { 0 }; bool use_fx6 = true; int n_fx6 = 0;
    std::vector<Q4GLayer> L; Q4GLayer mtp; Q4GHC mixer, mtp_mixer; CUdeviceptr mtp_ne = 0, mtp_nh = 0;
    int seg13 = 1, seg2 = 1, nu13 = 0, nu2 = 0, fwm_grid = 0;                 // routed experts: segments, units per pair, grid of q4_fwm
    int pd_seg = 1, pa_seg = 1, pb_seg = 1, pc_seg = 1, po_seg = 1, psg_seg = 1, psd_seg = 1, pu_seg = 1, ph_seg = 1;   // most segments of each partial buffer
    int hcu_warps = 4; bool fuse_hcu = true; int fw8_mode = -1; int lw = 8; bool use_graph = true;
    // warps per block: lw dense / grouped products, ew routed experts; *_pf: the same for the passes of Q4_PF_T tokens and more
    // (prompt reading); grid caps per multiprocessor: dense_mult (q4_dense), lin_target (fx8 blocks per job), fw_mult (q4_fwm)
    int ew = 8, lw_pf = 8, ew_pf = 8, dense_mult = 16, lin_target = 4, fwm_occ = 4, fw_mult = 1, fw_mult_pf = 1, gdn_batch = 16, fwv_ra = 1;
    int read_block = 256;                              // rows of a prompt-reading block (q4_gblock); <= Q4_TG: reading by passes
    bool read_group = true;                            // experts of a block grouped by expert (q4_gmoe_blk); false: chunk by chunk, as in a pass
    int dec_group = 4;                                 // passes of at least this many tokens: experts grouped by expert as well (q4_moe_b); 0: never
    int hcu_split = 1;                                 // passes of at least this many tokens: the `down` outputs of a fused hyper-connection reduced once by q4_hcs; 0: never
    int gdn_heads = 0, gdn_rows = 0;                   // block reading: value heads per launch of the recurrence (0: one per multiprocessor), rows per launch (0: those of a dense launch)
    int read_wide = 8;                                 // rows per dense launch of a block read stage by stage (q4_gblock_layer): 8, 16, 32, 64 (Tensor Cores); 0: chunk by chunk
    int lwT(int T) const { return T >= Q4_PF_T ? lw_pf : lw; }
    int ewT(int T) const { return T >= Q4_PF_T ? ew_pf : ew; }
    uint64_t fwm_gridT(int T, int sms) const { return (uint64_t)fwm_occ * (uint64_t)std::max(1, sms) * (uint64_t)(T >= Q4_PF_T ? fw_mult_pf : fw_mult); }   // lw: warps per block of the product kernels                // FORMIC_Q4_* switches (all exact)
    bool ready = false; double weight_bytes = 0, small_bytes = 0; int n_fx4 = 0, n_fx8 = 0;
    const char* tag = "";                                                     // phase of the pass (prefix of the profile labels)
    std::map<std::string, double> prof_ms; std::map<std::string, uint64_t> prof_n; bool prof = false; CUevent pe0 = nullptr, pe1 = nullptr;
    Q4Df* df = nullptr; std::vector<int> df_tap;       // DFlash2 drafter, and the tap index of each layer (-1: not read)
    std::vector<CUdeviceptr> allocs;
};
struct Q4Mt;                                            // the tables of a group pass (q4_multi.inc)
struct Q4GState {
    // a group pass (several conversations in one pass, q4_multi.inc): tg = rows its pass buffers hold; mt: the tables of the pass
    // being enqueued (null: an ordinary state); no_graph: its launches are never captured (the state it works on changes)
    int tg = 0; Q4Mt* mt = nullptr; bool no_graph = false; int graph_after = 0;   /* graph_after: a shape is captured once it has been used that many times */
    CUstream stream = nullptr;                          // its own stream when a thread is bound to it (fm_q4_state_thread)
    // block reading with cuBLAS: handle, workspace, the bf16 weights of the matrices written out for the current block
    // (wdec, a bump area emptied when full: one layer's dense matrices fit), the bf16 inputs of a product (xb)
    void* blas = nullptr; CUdeviceptr blas_ws = 0, wdec = 0, xb = 0; size_t wdec_cap = 0, wdec_used = 0, xb_cap = 0;
    CUdeviceptr mxw = 0; size_t mxw_bytes = 0;          // the bf16 experts of a chunk (q4_mx_run): mx_ch experts of the largest kind
    std::vector<std::pair<const void*, size_t>> wdec_map;
    // q4_read_fit: the trial of a size (fit_strict: nothing outside the expert pool), done once, rows of the groups in force (0: the model's)
    bool fit_strict = false, fit_done = false; int s_want = 0, s_most = 0;      // s_most: rows of a group at most (0: no limit)
    // carved out of the expert pool (q4_xc_carve): the region [carve_top - carve_used, carve_top), allocated downwards
    struct Q4Gpu* lend_k = nullptr;                     // this state lends the unused room of its caches to the expert pool (q4_kv_lend)
    struct Q4Gpu* carve_k = nullptr; CUdeviceptr carve_top = 0; size_t carve_cap = 0, carve_used = 0;
    bool pe_small = false;                              // block buffers made with no room for expert partials (every layer merged)
    bool wdec_frozen = false;                           // reading layer by layer: the area holds the matrices of one layer, written before its blocks
    // reading layer by layer (q4_gsuper): the streams and the pass inputs of every row of the group, between two layers
    CUdeviceptr sX = 0, sAUX = 0; size_t s_rows = 0; bool s_fail = false;
    // MTP entries of a block computed with it (q4_gmtp_blk): normalised streams / MX, normalised embeddings (stage rows), the
    // embeddings of the next tokens and the MTP pass inputs of the block (and their pinned staging); blk_mtp: the last block did them
    int w_rows = 0;                                     // rows of the stage buffers (w*)
    CUdeviceptr wGA = 0, wGB = 0;                       // DeltaNet in_a / in_b products of a stage (cuBLAS, q4_gdp reads them)
    CUdeviceptr wPKEY = 0, wPVAL = 0, wPROW = 0;        // (wPROW: the PLE rows of the stage, contiguous)
                      // PLE keys / values of a stage (one strided-batched GEMM each)
    CUdeviceptr wQSC = 0;                               // indexer dot products of a stage, one tile of Q4_QSC_GT groups (cuBLAS scores)
    CUdeviceptr wIQN = 0, wSCG = 0;                     // indexer queries and group scores of a whole stage (the selection in one launch)
    CUdeviceptr wHNM = 0, wEN = 0, bME = 0, bMAUX = 0; float* bme_h = nullptr; uint8_t* bmaux_h = nullptr; bool mtp_blk_ok = false, blk_mtp = false;
    GpuBackend* G = nullptr; int max_ctx = 0, maxk = 0, nbmax = 0;
    int kg_cap = 0;                                    // group keys whose memory is there (a conversation of the shared reserve, q4_vm.inc; 0: all of them)
    int cg_cap = 0;                                    // complete groups the indexer score grid of the pass being enqueued covers (a power of two)
    std::vector<CUdeviceptr> sn_conv, sn_ssm; CUdeviceptr sn_pconv = 0;       // snapshot of the recurrent states (fm_q4_state_snapshot)
    std::vector<CUdeviceptr> conv, ssm, bconv, bssm, trx, tra, trb, kc, vc, ik, kg;
    CUdeviceptr pconv = 0, bpconv = 0;
    // per-pass inputs: X (streams, updated in place by the pass) and AUX = [pos (4 ints)] [per token: PLE rows | cs | sn | csg | sng]
    CUdeviceptr X = 0, AUX = 0; float* x_h = nullptr; uint8_t* aux_h = nullptr; int32_t* out_h = nullptr; int auxrec = 0;
    float* tkv_h = nullptr; int32_t* tki_h = nullptr;         // top-k of the rows of the last pass (values, indices), pinned
    CUdeviceptr HN = 0, INJ[2] = { 0, 0 }, MIXED = 0, YD = 0, PD = 0, SD = 0, YU = 0, PU = 0, YA = 0, PA = 0, YB = 0, PB = 0, YC = 0, PC = 0, YO = 0, PO = 0, CORE = 0,
                IQ = 0, QR = 0, IQN = 0, ASC = 0, APART = 0, VIS = 0, NVIS = 0, SCG = 0, YSG = 0, PSG = 0, YSU = 0, PSU = 0, YSD = 0, PSD = 0, SA = 0, SGV = 0,
                SEL = 0, GRP = 0, WT = 0, ORD = 0, RLG = 0, AMV = 0, AMI = 0, AMX = 0, TCV = 0, TCI = 0, TKV = 0, TKI = 0, PE1 = 0, YE1 = 0, EACT = 0, PE2 = 0, YE2 = 0, KEY = 0, VAL = 0, GV = 0, GVN = 0, MIXF = 0, LOGITS = 0, PH = 0, ARG = 0, SBUF = 0;
    // MTP block: its streams, inputs and position (entry index, rope tables)
    CUdeviceptr MX = 0, ME = 0, MSIN = 0, HNM = 0, EN = 0, MAUX = 0; float* me_h = nullptr; uint8_t* maux_h = nullptr; int mtp_row = 0;
    int pend = 0, pend_bucket = 0; std::vector<int32_t> pend_tok;           // pending verification pass
    int last_T = 0;                                   // rows of the last main pass (X holds their final streams)
    // prompt reading by blocks (q4_gblock): per chunk of Q4_TG rows, the buffers that live across the layers of a pass -- the
    // streams, the pass inputs, and what the MoE of a layer leaves for the next hyper-connection. blk_cap: chunks allocated.
    int blk_cap = 0; CUdeviceptr bX = 0, bAUX = 0, bMIXED = 0, bSEL = 0, bWT = 0, bORD = 0, bSA = 0, bSGV = 0, bINJ = 0, bYE2 = 0, bPE2 = 0, bYSD = 0, bPSD = 0;
    size_t bs[13] = { 0 };                             // bytes per chunk of each of them, in that order
    CUdeviceptr bYE1 = 0, bPE1 = 0, bEACT = 0, bGRP = 0; // scratch of the experts of a whole block: gate / up outputs and partials, activations, group table
    // block read stage by stage (q4_gblock_layer): what a dense product of the whole block writes, and the rows the stages hand to each other
    CUdeviceptr wHN = 0, wSD = 0, wYD = 0, wPD = 0, wYU = 0, wPU = 0, wINJ0 = 0, wYA = 0, wPA = 0, wYB = 0, wPB = 0, wYC = 0, wPC = 0, wYO = 0, wPO = 0, wCORE = 0, wIQ = 0,
                wYSG = 0, wPSG = 0, wYSU = 0, wPSU = 0, wRLG = 0, wYSD = 0, wPSD = 0; bool wide_ok = false;
    CUdeviceptr wQR = 0, wVIS = 0, wNVIS = 0;           // q4_atc: queries and visible lists of every row of a stage
    CUdeviceptr wASC = 0, wAPART = 0;                   // Metal: scores and value partials of every row of a stage (the four attention kernels on a whole stage)
    CUdeviceptr wAQB = 0, wAS = 0, wAP = 0, wAO = 0; int ad_lmax = 0, ad_cap = 0;   // dense attention: bf16 queries, scores and probabilities [nkv][rows * rq][L], outputs; L of the block being read (0: off)
    CUdeviceptr GDA = 0;                                    // what q4_gda gives q4_gdb (one layer at a time)
    std::vector<CUdeviceptr> tgv, tgq, tgk, tgg; CUdeviceptr dgz = 0, dgo = 0, dgc = 0;   // Metal: split Gated DeltaNet of the decoding passes (q4_gdn_dsplit)
    CUdeviceptr wGV = 0, wGZ = 0, wGO = 0, wGQ = 0, wGK = 0, wGG = 0;      // split Gated DeltaNet: per (row, head) values between its three kernels
    float* bx_h = nullptr; uint8_t* baux_h = nullptr; bool blk_fail = false;
    struct Gr { CUgraphExec ex = nullptr; uint64_t epoch = 0, used = 0;  int seen = 0; };
    std::unordered_map<uint64_t, Gr> graphs; uint64_t graph_tick = 0;
    // DFlash2 drafter: features of the tapped layers (ring of positions, bf16), keys / values of its layers (rings); positions
    // [df_from, df_done) are in the rings; df_stale: the state was restored or forked (the rings no longer match it)
    CUdeviceptr df_feat = 0, df_kc = 0, df_vc = 0; int df_done = 0, df_from = 0, df_stale = 0;
    std::vector<CUdeviceptr> allocs; std::vector<void*> pinned; size_t dev_bytes = 0;
};
static inline bool q4_gpu_on(Q4Model& m) { return m.use_gpu && m.qg && m.qg->ready; }
static inline bool q4_gstate_pending(Q4State& S) { return S.g && S.g->pend != 0; }

// cuBLAS (block reading, FORMIC_Q4_READ_BLAS): loaded at run time like NVRTC -- $FORMIC_CUBLAS (the Python layer points it
// at the nvidia-cublas-cu12 wheel), else the system library. Absent: the products stay on the engine's own kernels.
struct Q4Blas {
    void* h = nullptr; bool tried = false, ok = false;
    int (*create)(void**) = nullptr; int (*destroy)(void*) = nullptr; int (*set_stream)(void*, CUstream) = nullptr;
    int (*set_ws)(void*, void*, size_t) = nullptr;
    int (*gemm)(void*, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int) = nullptr;
    int (*gemm_sb)(void*, int, int, int, int, int, const void*, const void*, int, int, long long, const void*, int, int, long long, const void*, void*, int, int, long long,
                   int, int, int) = nullptr;                // cublasGemmStridedBatchedEx (optional)
};
static Q4Blas g_q4blas;
#if defined(__APPLE__) && defined(FORMIC_METAL)
// Metal builds: the same calls served by the backend on the simdgroup matrices (native/metal_backend.mm), checked against the
// CPU at the first handle; fmm_ggemm: the grouped products of the routed experts (q4_mx_run). FORMIC_METAL_GEMM=0: none
extern "C" {
int fmm_blas_create(void** h); int fmm_blas_destroy(void* h); int fmm_blas_set_stream(void* h, void* s); int fmm_blas_set_ws(void*, void*, size_t);
int fmm_blas_gemm(void* h, int transa, int transb, int m, int n, int k, const void* alpha, const void* A, int Atype, int lda,
                  const void* B, int Btype, int ldb, const void* beta, void* C, int Ctype, int ldc, int compute, int algo);
int fmm_ggemm(void* h, unsigned long long W, int e0, int e1, long long ws, int M, int K, unsigned long long X, int ldx, unsigned long long Y,
              unsigned long long grp, int np, int KK, int xpair, int rnd, int max_groups);
int fmm_gemm_info(int* out, int n); void fmm_serial_hint(int on); int fmm_metal_macro(const char* name, int def);
int fmm_quant8(unsigned long long Wbf, int rows, int K, unsigned long long W8, unsigned long long sw);
int fmm_tob8(void* h, unsigned long long X, int ldx, int K, int rows);
int fmm_gemm_i8(void* h, int m, int n, int k, unsigned long long W8, int lda, unsigned long long sw, unsigned long long C, int ldc, int rnd);
int fmm_ggemm_i8(void* h, unsigned long long W8, unsigned long long sw, int e0, int e1, long long ws, int M, int K, unsigned long long X, int ldx, unsigned long long Y,
                 unsigned long long grp, int np, int KK, int xpair, int rnd, int max_groups);
}
static const bool Q4_METAL = true;
#else
static const bool Q4_METAL = false;
#endif
static bool q4_blas_load() {
    Q4Blas& B = g_q4blas; if (B.tried) return B.ok; B.tried = true;
#if defined(__APPLE__) && defined(FORMIC_METAL)
    { const char* e = getenv("FORMIC_METAL_GEMM"); if (e && e[0] == '0') return false; }
    *(void**)&B.create = (void*)&fmm_blas_create; *(void**)&B.destroy = (void*)&fmm_blas_destroy;
    *(void**)&B.set_stream = (void*)&fmm_blas_set_stream; *(void**)&B.set_ws = (void*)&fmm_blas_set_ws;
    *(void**)&B.gemm = (void*)&fmm_blas_gemm; B.gemm_sb = nullptr;
    { void* h = nullptr; if (fmm_blas_create(&h) != 0) return false; fmm_blas_destroy(h); }   // compiled and self-tested now
    B.ok = true;
    return true;
#endif
    const char* p = getenv("FORMIC_CUBLAS");
#ifdef _WIN32
    const char* def = "cublas64_12.dll";
#else
    const char* def = "libcublas.so.12";
#endif
    B.h = dl_open(p && *p ? p : def); if (!B.h && p && *p) B.h = dl_open(def);
    if (!B.h) return false;
    *(void**)&B.create = dl_sym(B.h, "cublasCreate_v2"); *(void**)&B.destroy = dl_sym(B.h, "cublasDestroy_v2");
    *(void**)&B.set_stream = dl_sym(B.h, "cublasSetStream_v2"); *(void**)&B.set_ws = dl_sym(B.h, "cublasSetWorkspace_v2");
    *(void**)&B.gemm = dl_sym(B.h, "cublasGemmEx"); *(void**)&B.gemm_sb = dl_sym(B.h, "cublasGemmStridedBatchedEx");
    B.ok = B.create && B.destroy && B.set_stream && B.set_ws && B.gemm;
    return B.ok;
}
static void q4_kv_unlend(Q4GState& g);
static void q4_vm_free(Q4State& S); static void q4_vm_close(Q4Gpu& K); static void q4_vis_close(Q4Model& m); static bool q4_vm_need(Q4Model& m, Q4State& S, int upto);
static bool q4_vm_begin(Q4Model& m, Q4State& S, size_t fixed); static CUdeviceptr q4_vm_fixed(Q4State& S, size_t bytes);
static void q4_gstate_free(Q4State& S) {
    if (S.vm) q4_vm_free(S);
    Q4GState* g = S.g; if (!g) return;
    if (g->lend_k && g->lend_k->xc_lender == g) q4_kv_unlend(*g);
    if (g->carve_k && g->carve_k->xc_carver == g) { if (g->carve_k->xc_held && g->G) { g->G->api.cuMemsetD32(g->carve_k->xc_stamp + (CUdeviceptr)((size_t)g->carve_k->xc_n_pf * 4), 0, (size_t)(g->carve_k->xc_n - g->carve_k->xc_n_pf)); g->carve_k->xc_held = false; } g->carve_k->xc_carver = nullptr; g->carve_k->xc_n_pf = g->carve_k->xc_n; }
    if (g->blas && g_q4blas.ok) { g_q4blas.destroy(g->blas); g->blas = nullptr; }
    if (g->G) {
        for (auto& kv : g->graphs) if (kv.second.ex) g->G->api.cuGraphExecDestroy(kv.second.ex);
        for (auto p : g->allocs) g->G->api.cuMemFree(p);
        for (auto p : g->pinned) g->G->api.cuMemFreeHost(p);
    }
    delete g; S.g = nullptr;
}
static void q4_xh_free(Q4Gpu& K);
static void q4_gpu_free(Q4Model& m) {
    if (!m.qg) return;
    if (m.gpu) { q4_vis_close(m); q4_vm_close(*m.qg); }
    q4_xh_free(*m.qg);                                      // (its threads watch the page-locked memory freed below)
    for (FVGpu* D : m.qg->ar_recs) { D->fxdata = 0; D->fxexc = 0; D->fxexcb = 0; D->hs = 0; }       // arena addresses: freed with the arena
    if (m.qg->xc_lender) { m.qg->xc_lender->lend_k = nullptr; m.qg->xc_lender = nullptr; }
    if (m.gpu) { for (auto p : m.qg->allocs) m.gpu->api.cuMemFree(p); for (auto h : m.qg->pinned) m.gpu->api.cuMemFreeHost(h); m.gpu->graph_epoch++; }
    delete m.qg; m.qg = nullptr; m.use_gpu = false;
}
static bool q4_galloc(GpuBackend& G, std::vector<CUdeviceptr>& owner, CUdeviceptr& p, size_t bytes, size_t* acc = nullptr) {
    if (!G.check(G.api.cuMemAlloc(&p, std::max<size_t>(bytes, 64)), "q4 alloc (VRAM)")) { set_err(G.err); return false; }
    owner.push_back(p); if (acc) *acc += std::max<size_t>(bytes, 64); return true;
}
static bool q4_upf(GpuBackend& G, Q4Gpu& K, CUdeviceptr& p, const std::vector<float>& v) {
    if (!q4_galloc(G, K.allocs, p, v.size() * 4)) return false;
    K.small_bytes += (double)v.size() * 4;
    if (!v.empty() && !G.check(G.api.cuMemcpyHtoD(p, v.data(), v.size() * 4), "q4 upload")) { set_err(G.err); return false; }
    return true;
}
// Switches of the GPU graph: a value set by fm_q4_gpu_option (the machine tuner) comes first, then the environment variable.
static std::unordered_map<std::string, int> g_q4_opt;
// Metal kernel variants that formic tune explores (env name, macro, default when nothing was compiled yet): a value set by
// fm_q4_gpu_option reaches the next compilation of the module as -DFMM_X (q4_gpu_compile); else the environment, else the default
// of the backend (native/metal_backend.mm). Order = their place at the end of fm_q4_gpu_switches (formic/q4/tune.py SWITCH_ORDER).
static const struct { const char* env; const char* mac; int def; } Q4_METAL_VARIANTS[] = {
    { "FORMIC_METAL_XB", "FMM_XB", 4 }, { "FORMIC_METAL_VK", "FMM_VK", 3 }, { "FORMIC_METAL_FW", "FMM_FW", 1 }, { "FORMIC_METAL_FWG", "FMM_FWG", 1 },
    { "FORMIC_METAL_FW6", "FMM_FW6", 0 }, { "FORMIC_METAL_NOPF", "FMM_NOPF", 32 }, { "FORMIC_METAL_SEGX", "FMM_SEGX", 1 }, { "FORMIC_METAL_ROUTE", "FMM_ROUTE", 2 } };
static int q4_env_int(const char* name, int dflt) {
    const auto it = g_q4_opt.find(name); if (it != g_q4_opt.end()) return it->second;
    const char* e = getenv(name); return e && *e ? atoi(e) : dflt;
}

// per-kernel profile (FORMIC_Q4_PROF=1 or fm_q4_gpu_prof): every launch timed with CUDA events and synchronised; graphs off
struct Q4PScope {
    GpuBackend& G; Q4Gpu& K; std::string lab; bool on;
    Q4PScope(GpuBackend& g, Q4Gpu& k, const char* l) : G(g), K(k), on(k.prof && !g.capturing && !fm_tl_capturing) { if (on) { lab = std::string(k.tag) + l; G.api.cuEventRecord(K.pe0, FM_SCOMP(G)); } }
    ~Q4PScope() {
        if (!on) return;
        G.api.cuEventRecord(K.pe1, FM_SCOMP(G)); G.api.cuEventSynchronize(K.pe1);
        float t = 0.f; if (G.api.cuEventElapsedTime(&t, K.pe0, K.pe1) == 0) { K.prof_ms[lab] += t; K.prof_n[lab]++; }
    }
};
// measurement aid: FORMIC_Q4_SKIP=<label>,<label>... leaves these launches out of the passes (the results are then wrong: only
// the time of a pass means something) -- what a kind of launch really costs inside the graph
static bool q4_skip(const char* lab) {
    static const std::string list = [] { const char* e = getenv("FORMIC_Q4_SKIP"); return std::string(e ? e : ""); }();
    if (list.empty()) return false;
    const std::string k = std::string(",") + lab + ","; return (std::string(",") + list + ",").find(k) != std::string::npos;
}
// measurement aid: FORMIC_Q4_TWICE=<label>,<label>... launches these FORMIC_Q4_TWICE_N more times (default 1) inside the passes
// (the results are wrong for the kernels that update their input): what a launch costs again when its inputs were just read
static int q4_twice(const char* lab) {
    static const std::string list = [] { const char* e = getenv("FORMIC_Q4_TWICE"); return std::string(e ? e : ""); }();
    if (list.empty()) return 0;
    static const int n = std::max(1, q4_env_int("FORMIC_Q4_TWICE_N", 1));
    const std::string k = std::string(",") + lab + ","; return (std::string(",") + list + ",").find(k) != std::string::npos ? n : 0;
}
// measurement aid: FORMIC_Q4_PREWARM=<label>,... copies the weights of these products to a scratch buffer right before their launch
// (they are then in the caches); FORMIC_Q4_PREWARM_CTL=1 copies as many bytes of another scratch buffer instead (the same cost,
// nothing warmed): the difference of the two pass times is what cold weights cost these launches
static bool q4_prewarm(const char* lab) {
    static const std::string list = [] { const char* e = getenv("FORMIC_Q4_PREWARM"); return std::string(e ? e : ""); }();
    if (list.empty()) return false;
    const std::string k = std::string(",") + lab + ","; return (std::string(",") + list + ",").find(k) != std::string::npos;
}
static bool q4_dup_on(const Q4Gpu& K) { static const bool on = q4_env_int("FORMIC_Q4_DUP", 0) != 0; return on && K.prof; }
static bool q4_launch(Q4Model& m, const char* lab, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void* prm) {
    GpuBackend& G = *m.gpu;
    void* args[] = { prm };
    if (q4_skip(lab)) return true;
    {   Q4PScope ps(G, *m.qg, lab);
        if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, FM_SCOMP(G), args), lab)) { set_err(G.err); return false; } }
    for (int r = q4_twice(lab); r > 0; r--) G.launch(f, gx, gy, 1, bx, 1, 1, 0, FM_SCOMP(G), args);
    // measurement aid (FORMIC_Q4_DUP=1 with the profile on): the kernels whose result does not depend on their own output run a
    // second time under the label "<name>~2"; that run finds its inputs in the caches: the difference is the price of cold memory
    if (q4_dup_on(*m.qg) && (!strncmp(lab, "q4_fwm", 6) || !strncmp(lab, "q4_fvm", 6) || !strncmp(lab, "q4_dense", 8) || !strcmp(lab, "q4_hcu") || !strcmp(lab, "q4_hcn") || !strcmp(lab, "q4_asc") || !strcmp(lab, "q4_aval"))) {
        const std::string l2 = std::string(lab) + "~2"; Q4PScope ps(G, *m.qg, l2.c_str());
        if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, FM_SCOMP(G), args), lab)) { set_err(G.err); return false; }
    }
    G.n_launch++; return true;
}

// compile the Qwen4 module (portable math + the FV2 kernel source for the fx / fw units + the Qwen4 kernels)
// the switches read by the host when it launches (no compilation, no new placement)
static void q4_xh_switches(Q4Model& m);
static void q4_read_switches(Q4Model& m) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg;
    { int nb = 0; K.fwm_occ = (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_fwm, 256, 0) == 0 && nb > 0 ? nb : 4);
      K.fw_mult = std::max(1, std::min(16, q4_env_int("FORMIC_Q4_FW_MULT", 1))); K.fw_mult_pf = std::max(1, std::min(16, q4_env_int("FORMIC_Q4_PF_FW_MULT", K.fw_mult)));
      K.fwm_grid = K.fwm_occ * std::max(1, G.sms) * K.fw_mult; }
    if (!K.pe0) { a.cuEventCreate(&K.pe0, 0); a.cuEventCreate(&K.pe1, 0); }
    K.prof = q4_env_int("FORMIC_Q4_PROF", 0) != 0; K.hcu_warps = std::max(1, std::min(8, q4_env_int("FORMIC_Q4_HCU_WARPS", 4)));
    // Large cards (measured on the RTX 3090, 82 multiprocessors): a small product is a few hundred warps, and what it costs is
    // the time of one warp, which shrinks when the warps are spread two per block over the whole card and when the FX8
    // products use the kernel that reads a pair at once (fw8) even for one token. Small cards (measured on the RTX 2050, 16
    // multiprocessors) keep the blocks of 8 warps and the fx8 kernel at T = 1. FORMIC_Q4_FW8 / FORMIC_Q4_LIN_WARPS force one.
    const bool big = G.sms >= 40;
    K.fuse_hcu = q4_env_int("FORMIC_Q4_FUSE_HCU", 1) != 0; K.fw8_mode = q4_env_int("FORMIC_Q4_FW8", big ? 1 : -1);
    const auto warps = [](int w, int dflt) { return (w == 1 || w == 2 || w == 4 || w == 8) ? w : dflt; };
    K.lw = warps(q4_env_int("FORMIC_Q4_LIN_WARPS", big ? 2 : 8), 8); K.ew = warps(q4_env_int("FORMIC_Q4_EXP_WARPS", K.lw), K.lw);
    K.lw_pf = warps(q4_env_int("FORMIC_Q4_PF_LIN_WARPS", K.lw), K.lw); K.ew_pf = warps(q4_env_int("FORMIC_Q4_PF_EXP_WARPS", K.ew), K.ew);
    K.dense_mult = std::max(1, std::min(256, q4_env_int("FORMIC_Q4_DENSE_MULT", 16))); K.lin_target = std::max(1, std::min(64, q4_env_int("FORMIC_Q4_LIN_TARGET", 4)));
    K.use_graph = q4_env_int("FORMIC_Q4_GRAPH", 1) != 0;
    K.read_group = q4_env_int("FORMIC_Q4_READ_GROUP", 1) != 0;
    // passes of several tokens (verification of the drafts): an expert selected by several tokens is decoded once for them
    // (q4_grp + q4_fwg / q4_fvg, the kernels of the block reading: same bits) in passes of FORMIC_Q4_DEC_GROUP tokens or more
    // (default 4; 0: never, one decode per pair). Measured on the full model (RTX 3090): the grouping costs 0.95 ms on a pass of
    // 2 tokens and 0.5 ms on 3, is even on 4 and saves 0.5 to 0.9 ms on 6 to 8 (q4_grp is a fixed cost)
    // (Metal: never by default -- measured on an Apple M5 Max, passes of 4 / 6 / 8 tokens: 35.4 / 42.5 / 50.6 ms grouped, 28.9 / 37.7 /
    // 47.4 ms with one decode per pair)
    // (then, with the grouped unit written for Apple GPUs -- FMM_FWG --, from 3 tokens: sampled writing on real text, 3 adaptive
    // drafts 76.0 -> 79.4 tokens/s, 6 adaptive drafts 65.2 -> 71.6; a third to a half of the expert decodes of such a pass are shared)
    { const int v = q4_env_int("FORMIC_Q4_DEC_GROUP", Q4_METAL ? 3 : 4); K.dec_group = v <= 0 ? 0 : std::max(2, v); }
    // Metal: the segments of `down` reduced once by q4_hcs only from 5 tokens; below, by every q4_hcu block (Apple M5 Max, alternated:
    // pass of 1 row 15.44 -> 15.23 ms, of 4 rows 22.23 -> 22.13 ms; the same values, see q4_hcu)
    { const int v = q4_env_int("FORMIC_Q4_HCU_SPLIT", Q4_METAL ? 5 : 1); K.hcu_split = std::max(0, v); }
    // Reading on the Tensor Cores: the default where they exist (sm_80 and later). Not bit-identical to the reference (see
    // Q4_WIDEC); FORMIC_Q4_READ_TC=0 (--read-exact) reads by the same blocks with the exact products. The decoding never uses it.
    K.read_tc = !Q4_METAL && cuda_tensor_cores(G) && q4_env_int("FORMIC_Q4_READ_TC", 1) != 0; K.read_atc = q4_env_int("FORMIC_Q4_READ_ATC", 1) != 0;
    // Metal (Apple GPUs): no Tensor Cores, but the products of the cuBLAS reading on the simdgroup matrices of the backend (fast,
    // not bit-identical, like the Tensor Cores: --exact-read / FORMIC_Q4_READ_TC=0 turns it off as well)
    K.read_blas = (K.read_tc || (Q4_METAL && q4_env_int("FORMIC_Q4_READ_TC", 1) != 0)) && K.f_unpack && K.f_tobf && q4_env_int("FORMIC_Q4_READ_BLAS", 1) != 0 && q4_blas_load();
    K.read_mtl = Q4_METAL && K.read_blas;
    K.mx_ch = std::max(8, std::min(256, q4_env_int("FORMIC_Q4_MX_EXPERTS", 64)));
    K.ad_max = 0; K.read_k = 0; K.read_i8 = false; K.t2as3 = q4_env_int("FORMIC_Q4_T2AS3", 1) != 0; K.q8sim = Q4_METAL && q4_env_int("FORMIC_Q4_READ_Q8SIM", 0) != 0; K.w8sim = Q4_METAL && q4_env_int("FORMIC_Q4_READ_W8SIM", 0) != 0;
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (K.read_mtl) K.read_k = std::max(0, std::min(64, q4_env_int("FORMIC_Q4_READ_EXPERTS", 0)));
    fmm_serial_hint(q4_env_int("FORMIC_METAL_SERIAL", 1));       // this graph enqueues on one stream per state: serial encoders until two streams are seen
    {   // the dense attention needs the NN product of the backend (matrix units); its buffers (6 bytes per row, head and key) are kept
        // under 1 / 64 of the device memory: 32 768 keys on 128 GB, 8 192 on 24 GB, 4 096 on 16 GB
        int gi[9] = { 0 }; fmm_gemm_info(gi, 9);
        K.read_i8 = K.read_mtl && gi[8] > 0 && q4_env_int("FORMIC_Q4_READ_I8", 1) != 0;
        if (K.read_mtl && gi[7] > 0) {
            // (96 GB and more: up to 1 / 16 of the memory and 131 072 keys -- Apple M5 Max, 8-bit products, prompts of 60 000 / 100 000
            // tokens: 1 651 / 1 411 -> 1 808 / 1 492 tokens/s with the dense attention kept beyond 32 768 keys)
            const bool big = (double)G.total >= 96e9;
            int lim = 2048; const double room = (double)G.total / (big ? 16.0 : 64.0) / ((double)std::max(256, K.read_sub) * m.c.n_heads * 6.0);
            while (lim < (big ? 131072 : 32768) && lim * 2 <= room) lim *= 2;
            K.ad_max = std::max(0, q4_env_int("FORMIC_Q4_READ_ADENSE", room >= 2048 ? lim : 0));
        }
    }
#endif
    K.read_mx = K.read_blas && K.f_unpack_tab && (K.read_mtl ? q4_env_int("FORMIC_Q4_READ_MX", 1) != 0 : (K.f_xbg && G.cc_major >= 8 && q4_env_int("FORMIC_Q4_READ_MX", 0) != 0));
    K.blas_mb = (size_t)std::max(32, q4_env_int("FORMIC_Q4_BLAS_MB", 160));
    // (Metal, matrix units: stages of 512 rows where the device has 48 GB or more -- larger products run closer to the peak of the
    // matrix units: Apple M5 Max, 8 192 tokens: 1 790 -> 2 008 tokens/s; 1 024 rows: 1 922)
    { const int sb = q4_env_int("FORMIC_Q4_READ_SUB", K.read_mtl ? ((double)G.total >= 48e9 ? 512 : 256) : K.read_blas ? 256 : 64); K.read_sub = std::max(Q4_TG * 2, std::min(1024, (sb / 64) * 64 ? (sb / 64) * 64 : 64)); }
    { const char* rp = getenv("FORMIC_Q4_ROUTE_P"); K.route_p = rp ? (float)atof(rp) : 0.f; K.route_kmin = q4_env_int("FORMIC_Q4_ROUTE_KMIN", 8); }
    K.gdn_split = q4_env_int("FORMIC_Q4_GDN_SPLIT", 1) != 0;
    // Metal: the decoding passes of 2 tokens or more (plain, verification, commit) by the three kernels of the reading (q4_gdn_dsplit);
    // FORMIC_Q4_GDN_DEC_SPLIT = smallest pass that takes them, 0 = the single kernel q4_gdn as on CUDA
    K.gdn_dsplit = Q4_METAL ? std::max(0, q4_env_int("FORMIC_Q4_GDN_DEC_SPLIT", 2)) : 0;
    K.gdn_heads = std::max(0, q4_env_int("FORMIC_Q4_GDN_HEADS", 0)); K.gdn_rows = std::max(0, q4_env_int("FORMIC_Q4_GDN_ROWS", 0));
    // S5: the exact block reading by the kernels that share the inputs (q4_wx*, FORMIC_Q4_READ_WX=0: the per-lane kernels of 8
    // rows, as before); rows per dense launch then default to 64
    K.read_wx = q4_env_int("FORMIC_Q4_READ_WX", 1) != 0;
    K.read_rows = q4_env_int("FORMIC_Q4_READ_ROWS", 1) != 0;
    { const int w = q4_env_int("FORMIC_Q4_READ_WIDE", K.read_tc ? 32 : K.read_wx ? 64 : 8); K.read_wide = (w == 8 || w == 16 || w == 32 || w == 64) ? w : 0; }
    { const int rb = q4_env_int("FORMIC_Q4_READ_BLOCK", 256); K.read_block = rb <= Q4_TG ? 0 : std::min(4096, (rb / Q4_TG) * Q4_TG); }
    { const int v = q4_env_int("FORMIC_Q4_READ_LAYERS", -1); K.read_layers = v < 0 ? -1 : (v / Q4_TG) * Q4_TG; }
    K.read_bsel = q4_env_int("FORMIC_Q4_READ_BSEL", 1) != 0;
    K.dense_blas = q4_env_int("FORMIC_Q4_READ_DBLAS", 1) != 0 ? 1 : 0;
    K.qsc_blas = q4_env_int("FORMIC_Q4_READ_QBLAS", 1) != 0 ? 1 : 0;
    K.read_mseg = q4_env_int("FORMIC_Q4_READ_MSEG", 1) != 0;
    K.read_bprep = q4_env_int("FORMIC_Q4_READ_BPREP", 1) != 0;
    q4_xh_switches(m);
}
static std::string q4_multi_src(); static void q4_multi_funcs(GpuBackend& G, Q4Gpu& K); static std::string q4_xh_src(); static void q4_xh_funcs(GpuBackend& G, Q4Gpu& K);
static bool q4_gpu_compile(Q4Model& m) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg;
    const std::string src = std::string("typedef unsigned int u32;\n") + FM_MATH_SRC + "\n" + FV2_KERNEL_SRC + "\n" + Q4_KERNEL_SRC + q4_multi_src() + q4_xh_src();
    void* prog = nullptr;
    if (a.nvrtcCreateProgram(&prog, src.c_str(), "q4.cu", 0, nullptr, nullptr) != 0) { set_err("nvrtcCreateProgram failed (q4)"); return false; }
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(G.arch);
    std::vector<std::string> ov = { arch, "--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-default-device",
                                    "-DF3_WARPS=" + std::to_string(G.f3_warps), std::string("-DF3_KGLOBAL=") + (G.f3_kglobal ? "1" : "0"),
                                    "-DFWV_RA=" + std::to_string(K.fwv_ra = std::max(1, std::min(6, q4_env_int("FORMIC_Q4_FWV_RA", 1)))),
                                    "-DQ4_H=" + std::to_string(m.c.hidden), "-DQ4_HCN=" + std::to_string(m.c.hc_count * m.c.hidden),
                                    "-DQ4_MAXK=" + std::to_string(m.c.idx_budget + m.c.idx_group), "-DQ4_SREG=" + std::to_string((m.c.lin_dk <= 128 && m.c.lin_dv <= 128 && q4_env_int("FORMIC_Q4_GDN_SREG", 1)) ? m.c.lin_dk : 0), "-DQ4_GB=" + std::to_string(K.gdn_batch = std::max(4, std::min(64, q4_env_int("FORMIC_Q4_GDN_BATCH", 16)))),
                                    std::string("-DQ4_XS=") + ((size_t)m.c.hc_count * m.c.hidden * 4 <= Q4_XS_CAP ? "1" : "0") };
    if (!Q4_METAL && G.cc_major < 8 && cuda_tensor_cores(G)) ov.push_back("-DTC_HALF=1");       // fp16 operands, also when an RTX 30 plays an older card (FORMIC_CC_LIMIT)
    if (Q4_METAL)                                           // the Metal variants chosen by formic tune (a profile, or the tuning itself)
        for (const auto& v : Q4_METAL_VARIANTS) { const auto it = g_q4_opt.find(v.env); if (it != g_q4_opt.end()) ov.push_back(std::string("-D") + v.mac + "=" + std::to_string(it->second)); }
    std::vector<const char*> opts; for (auto& o : ov) opts.push_back(o.c_str());
    cuda_arch_check(G, "q4.cu", src.c_str(), (int)opts.size(), opts.data());
    const int rc = a.nvrtcCompileProgram(prog, (int)opts.size(), opts.data());
    size_t ls = 0; a.nvrtcGetProgramLogSize(prog, &ls); std::string log(ls, '\0'); if (ls) a.nvrtcGetProgramLog(prog, &log[0]);
    if (rc != 0) { a.nvrtcDestroyProgram(&prog); set_err("NVRTC compilation failed (q4): " + log); return false; }
    size_t cs = 0; a.nvrtcGetCUBINSize(prog, &cs); std::vector<char> cubin(cs); a.nvrtcGetCUBIN(prog, cubin.data()); a.nvrtcDestroyProgram(&prog);
    // a switch changed live (formic tune) recompiles the module: the old one is unloaded first, or every recompilation keeps
    // its kernels in VRAM (measured on an RTX 3060 12 GB: the tuning ran out of memory after a few of them). The graphs
    // captured with it are never launched again: fm_q4_gpu_option moves graph_epoch before any launch.
    if (K.mod && a.cuModuleUnload) { a.cuModuleUnload(K.mod); K.mod = nullptr; }
    if (!G.check(a.cuModuleLoadData(&K.mod, cubin.data()), "q4 module load")) { set_err(G.err); return false; }
    struct { CUfunction* f; const char* n; } fs[] = { { &K.f_hcn, "q4_hcn" }, { &K.f_hci, "q4_hci" }, { &K.f_hcu[1], "q4_hcu1" }, { &K.f_hcu[2], "q4_hcu2" }, { &K.f_hcu[3], "q4_hcu3" }, { &K.f_hcu[4], "q4_hcu4" },
        { &K.f_hcu[5], "q4_hcu5" }, { &K.f_hcu[6], "q4_hcu6" }, { &K.f_hcu[7], "q4_hcu7" }, { &K.f_hcu[8], "q4_hcu8" }, { &K.f_mix, "q4_mix" }, { &K.f_hcs, "q4_hcs" },
        { &K.f_dense, "q4_dense" }, { &K.f_gdn, "q4_gdn" }, { &K.f_qprep, "q4_qprep" }, { &K.f_qsel, "q4_qsel" }, { &K.f_qsc, "q4_qsc" }, { &K.f_asc, "q4_asc" }, { &K.f_asm, "q4_asm" }, { &K.f_aval, "q4_aval" }, { &K.f_aout, "q4_aout" }, { &K.f_route, "q4_route" },
        { &K.f_fwm, "q4_fwm" }, { &K.f_eact, "q4_eact" }, { &K.f_ple_a, "q4_ple_a" }, { &K.f_ple_b, "q4_ple_b" }, { &K.f_mtp_in, "q4_mtp_in" }, { &K.f_mtp_add, "q4_mtp_add" },
        { &K.f_topk[0], "q4_topk_a" }, { &K.f_topk[1], "q4_topk_b" }, { &K.f_amax[0], "q4_amax_a" }, { &K.f_amax[1], "q4_amax_b" }, { &K.f_amax[2], "q4_amax_c" }, { &K.f_amax[3], "q4_amax_d" }, { &K.f_red, "q4_redk" }, { &K.f_fkm, "q4_fkm" }, { &K.f_fvm, "q4_fvm" },
        { &K.f_grp, "q4_grp" }, { &K.f_fvg, "q4_fvg" }, { &K.f_fwg, "q4_fwg" } };
    for (auto& e : fs) if (!G.check(a.cuModuleGetFunction(e.f, K.mod, e.n), "q4 get function")) { set_err(G.err + " " + e.n); return false; }
    // the expert cache (tier 5) exists on CUDA only (not in the Metal module): without its kernels no placement uses it
    if (a.cuModuleGetFunction(&K.f_xcm, K.mod, "q4_xcm") != 0 || a.cuModuleGetFunction(&K.f_xcc, K.mod, "q4_xcc") != 0) K.f_xcm = K.f_xcc = nullptr;
    if (a.cuModuleGetFunction(&K.f_xci, K.mod, "q4_xci") != 0) K.f_xci = nullptr;
    q4_multi_funcs(G, K); q4_xh_funcs(G, K);
    if (a.cuModuleGetFunction(&K.f_xca, K.mod, "q4_xca") != 0) K.f_xca = nullptr;
    // Metal: the dense products of the decoding by this module's own F1X4 / FX8 kernels (same source as the backend's): a kernel
    // variant chosen by formic tune or a profile (-DFMM_X, set after the backend was compiled) reaches them too
    for (int t = 1; t <= 8; t++) {
        K.qfw[t] = K.qfw8[t] = nullptr;
        if (Q4_METAL && (a.cuModuleGetFunction(&K.qfw[t], K.mod, ("fw_t" + std::to_string(t)).c_str()) != 0 || a.cuModuleGetFunction(&K.qfw8[t], K.mod, ("fw8_t" + std::to_string(t)).c_str()) != 0)) K.qfw[t] = K.qfw8[t] = nullptr;
    }
    // the Tensor-Core attention of the block reading (sm_80 and later, CUDA only): without it the four attention kernels
    if (a.cuModuleGetFunction(&K.f_atc, K.mod, "q4_atc") != 0) K.f_atc = nullptr;
    if (a.cuModuleGetFunction(&K.f_aqb, K.mod, "q4_aqb") != 0 || a.cuModuleGetFunction(&K.f_asd, K.mod, "q4_asd") != 0 || a.cuModuleGetFunction(&K.f_aog, K.mod, "q4_aog") != 0) K.f_aqb = K.f_asd = K.f_aog = nullptr;
    if (a.cuModuleGetFunction(&K.f_unpack, K.mod, "q4_unpack") != 0 || a.cuModuleGetFunction(&K.f_tobf, K.mod, "q4_tobf") != 0) K.f_unpack = K.f_tobf = nullptr;
    if (a.cuModuleGetFunction(&K.f_unpack2, K.mod, "q4_unpack2") != 0) K.f_unpack2 = nullptr;
    if (a.cuModuleGetFunction(&K.f_rbf, K.mod, "q4_rbf") != 0) K.f_rbf = nullptr;
    K.blas_rbf = q4_env_int("FORMIC_Q4_READ_RBF", 0) != 0;      // off: same fidelity over 64 positions on an RTX 3060 (KL 0.0074 / 0.0046)
    if (a.cuModuleGetFunction(&K.f_qsum, K.mod, "q4_qsum") != 0) K.f_qsum = nullptr;
    if (a.cuModuleGetFunction(&K.f_pleg, K.mod, "q4_pleg") != 0) K.f_pleg = nullptr;
    if (a.cuModuleGetFunction(&K.f_unpack_tab, K.mod, "q4_unpack_tab") != 0) K.f_unpack_tab = nullptr;
    if (a.cuModuleGetFunction(&K.f_xbg, K.mod, "q4_xbg") != 0) K.f_xbg = nullptr;
    if (!cuda_tensor_cores(G) || q4_env_int("FORMIC_Q4_READ_XGT", 1) == 0 || a.cuModuleGetFunction(&K.f_xgt, K.mod, "q4_xgt") != 0) K.f_xgt = nullptr;

    // the split Gated DeltaNet of the block reading (CUDA, state column in registers): without it q4_gdn reads the blocks
    if (Q4_METAL || q4_env_int("FORMIC_Q4_GDN_TWO", 1) == 0 || a.cuModuleGetFunction(&K.f_gda, K.mod, "q4_gda") != 0 || a.cuModuleGetFunction(&K.f_gdb, K.mod, "q4_gdb") != 0) K.f_gda = K.f_gdb = nullptr;
    if (a.cuModuleGetFunction(&K.f_gdp, K.mod, "q4_gdp") != 0 || a.cuModuleGetFunction(&K.f_gdr, K.mod, "q4_gdr") != 0 || a.cuModuleGetFunction(&K.f_gdo, K.mod, "q4_gdo") != 0) K.f_gdp = K.f_gdr = K.f_gdo = nullptr;
    if (q4_env_int("FORMIC_Q4_READ_GDRF", 1) == 0 || a.cuModuleGetFunction(&K.f_gdrf, K.mod, "q4_gdrf") != 0) K.f_gdrf = nullptr;
    if (a.cuModuleGetFunction(&K.f_tobq, K.mod, "q4_tobq") != 0) K.f_tobq = nullptr;
    if (a.cuModuleGetFunction(&K.f_w8sim, K.mod, "q4_w8sim") != 0) K.f_w8sim = nullptr;
    if (q4_env_int("FORMIC_Q4_READ_GDRM", 1) == 0 || a.cuModuleGetFunction(&K.f_gdrm, K.mod, "q4_gdrm") != 0) K.f_gdrm = nullptr;
    for (int t = 1; t <= 8; t++) {
        if (!G.check(a.cuModuleGetFunction(&K.f_fw6[t], K.mod, ("q4_fw6_t" + std::to_string(t)).c_str()), "q4 get function")) { set_err(G.err); return false; }
        int nb = 0; K.fw6_occ[t] = a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_fw6[t], 256, 0) == 0 && nb > 0 ? nb : 4;
    }
    K.use_fx6 = q4_env_int("FORMIC_Q4_FX6", 1) != 0;
    { const char* nm[3] = { "q4_wf4_t", "q4_wf8_t", "q4_wf6_t" }; const char* nx[3] = { "q4_wx4_t", "q4_wx8_t", "q4_wx6_t" };
      for (int f = 0; f < 3; f++) for (int w = 0; w < 2; w++) {
          if (a.cuModuleGetFunction(&K.f_wx[f][w], K.mod, (std::string(nx[f]) + (w ? "64" : "32")).c_str()) != 0) K.f_wx[f][w] = nullptr;
          if (a.cuModuleGetFunction(&K.f_wide[f][w], K.mod, (std::string(nm[f]) + (w ? "32" : "16")).c_str()) != 0) { K.f_wide[f][w] = nullptr; continue; }
          int nb = 0; K.wide_occ[f][w] = a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_wide[f][w], 256, 0) == 0 && nb > 0 ? nb : 2;
      }
      if (!cuda_tensor_cores(G) || a.cuModuleGetFunction(&K.f_fvc, K.mod, "q4_fvc") != 0) K.f_fvc = nullptr;
      if (!cuda_tensor_cores(G) || a.cuModuleGetFunction(&K.f_fwc, K.mod, "q4_fwc") != 0) K.f_fwc = nullptr;
      const char* nc[3] = { "q4_wc4_t", "q4_wc8_t", "q4_wc6_t" }; const char* tw[3] = { "16", "32", "64" };
      for (int f = 0; f < 3; f++) for (int w = 0; w < 3; w++) {
          if (!cuda_tensor_cores(G) || a.cuModuleGetFunction(&K.f_widec[f][w], K.mod, (std::string(nc[f]) + tw[w]).c_str()) != 0) { K.f_widec[f][w] = nullptr; continue; }
          int nb = 0; K.widec_occ[f][w] = a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_widec[f][w], 256, 0) == 0 && nb > 0 ? nb : 2;
      } }
    q4_read_switches(m);
    return true;
}

// placement: every E8 matrix of the text graph resident at fixed width -- routed experts in F1X4 (FX8 when a matrix does not
// fit F1X4: values outside int8), every other matrix in FX8 -- built from the verified FV2 views and checked row by row.
// budget: VRAM bytes allowed for the weights (0 = no check). The embedding stays on the host (rows decoded on the CPU).
// ---- FX6 view of a matrix (layout: kernel fw6_unit), built from the verified FV2 view; every row is decoded back from the
// view and compared with the FV2 codes before the upload. Same tiles / pairs / segments / exception index as FX8.
static uint64_t fx6_est_bytes(const FE8& M) {
    const FV& F = *M.fv; const uint64_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1;
    return (uint64_t)((M.m + 31) / 32) * (M.n / 64) * 13 * 32 * 4 + (uint64_t)M.m * 4 + (uint64_t)M.m * nseg * 4 + (uint64_t)M.m * (M.n / 32) * 64 * 2 / 100;
}
static bool fx6_build(Model& md, const FE8& M, FXHost& X) {
    const FV& F = *M.fv; const uint32_t n = M.n, m = M.m, nb = n / 8, ntiles = (m + 31) / 32, npairs = n / 64;
    X.npairs = (int)npairs;
    X.nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? (int)F.nseg : 1;
    X.sbk = X.nseg > 1 ? (int)F.seg_blocks : (int)nb;
    X.data.assign((size_t)ntiles * npairs * 13 * 32, 0u);
    std::vector<std::vector<int16_t>> exc_rows(m); std::vector<std::vector<uint32_t>> exc_half(m); std::atomic<int> bad{ 0 };
    auto W = [&](size_t t, size_t p, size_t word, int lane) -> uint32_t& { return X.data[((t * npairs + p) * 13 + word) * 32 + lane]; };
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
                        meta |= (uint32_t)c << (4 * h + b);
                        for (int i = 0; i < 8; i++) {
                            if ((uu[i] & 1) != c) { bad = 2; return; }          // not a doubled-E8 point
                            const int vi = (uu[i] - c) / 2; v[8 * b + i] = vi; vmin = std::min(vmin, vi); vmax = std::max(vmax, vi);
                        }
                    }
                    if (vmin < -32768 || vmax > 32767) { bad = 3; return; }    // outside int16: not representable
                    if (vmax - vmin <= 63 && vmin >= -1024 && vmin <= 1023) {
                        meta |= ((uint32_t)vmin & 0x7ffu) << (10 + 11 * h);
                        for (int k = 0; k < 32; k++) {
                            const uint32_t code = (uint32_t)(v[k] - vmin), bit = 6 * k, wi = 6 * h + (bit >> 5), sh = bit & 31;
                            W(t, p, wi, lane) |= code << sh;
                            if (sh > 26) W(t, p, wi + 1, lane) |= code >> (32 - sh);
                        }
                    } else {
                        meta |= 1u << (8 + h);
                        for (int k = 0; k < 32; k++) exc_rows[row].push_back((int16_t)v[k]);
                        exc_half[row].push_back(2 * p + h);
                    }
                }
                W(t, p, 12, lane) = meta;
            }
            // verification: decode the row back from the FX6 layout (mirror of fw6_unit) and compare with FV2
            size_t e = 0;
            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t p = j / 8, w = j % 8, h = w / 4, q = w & 3, wi = 6 * h + q + (q >> 1);
                const uint32_t meta = W(t, p, 12, lane), lo = W(t, p, wi, lane), hi = W(t, p, wi + 1, lane);
                const int c = (meta >> w) & 1; const bool esc = (meta >> (8 + h)) & 1;
                const int vmin = h ? ((int32_t)meta >> 21) : ((int32_t)(meta << 11) >> 21);
                const uint64_t x = (q & 1) ? ((uint64_t)(lo >> 16) | ((uint64_t)hi << 16)) : ((uint64_t)lo | ((uint64_t)(hi & 0xffffu) << 32));
                for (int i = 0; i < 8; i++) {
                    const int vi = esc ? (int)exc_rows[row][32 * e + (w & 3) * 8 + i] : vmin + (int)((x >> (6 * i)) & 63);
                    if (2 * vi + c != u[8 * j + i]) { bad = 4; return; }
                }
                if (esc && (w & 3) == 3) e++;
            }
        }
    });
    if (bad) { set_err("FX6 build failed for " + M.name + " (code " + std::to_string(bad.load()) + ")"); return false; }
    std::vector<uint64_t> off(m + 1, 0);
    for (uint32_t r = 0; r < m; r++) off[r + 1] = off[r] + exc_half[r].size();
    X.n_exc = off[m];
    X.exc.assign((size_t)X.n_exc * 16 + 16, 0u);
    for (uint32_t r = 0; r < m; r++) if (!exc_rows[r].empty()) memcpy((uint8_t*)X.exc.data() + off[r] * 64, exc_rows[r].data(), exc_rows[r].size() * 2);
    X.excb.assign((size_t)m * X.nseg, 0u);
    for (uint32_t r = 0; r < m; r++)
        for (int sg = 0; sg < X.nseg; sg++) {
            const uint32_t half0 = (uint32_t)(sg * X.sbk) / 4; const auto& hv = exc_half[r];
            X.excb[(size_t)r * X.nseg + sg] = (uint32_t)(off[r] + (std::lower_bound(hv.begin(), hv.end(), half0) - hv.begin()));
        }
    if (off[m] > 0xffffffffull / 16) { set_err("FX6: too many exceptions in " + M.name); return false; }
    return true;
}
// upload the FX6 view (through the execution cache <cache>/fx1/<matrix>.fx6 when FORMIC_FX_CACHE=1, as the other views).
// Returns 0 on success, 1 when the matrix has too many escaped halves for the format to pay (the caller takes FX8), -1 on error.
static int q4_fx6_upload(Q4Model& m, FVGpu& D, const FE8& M) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; FXHost X; bool have = false;
    std::string path;
    if (fx_cache_on()) {
        std::string nm = M.name; for (char& ch : nm) if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
        path = join_path(join_path(m.cache, "fx1"), nm + ".fx6");
        MappedFile f;
        if (f.open(path) && f.size >= sizeof(FXFileHdr)) {
            FXFileHdr h; memcpy(&h, f.data, sizeof h); const FV& F = *M.fv;
            const uint32_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1, sbk = nseg > 1 ? F.seg_blocks : M.n / 8; const uint64_t pay = (h.n_data + h.n_exc + h.n_excb) * 4;
            if (!memcmp(h.magic, "FMFX0001", 8) && h.w8 == 2 && h.m == M.m && h.n == M.n && h.nseg == nseg && h.sbk == sbk && h.npairs == M.n / 64 && sizeof h + pay == f.size
                && h.src_crc == fx_src_crc(M) && h.pay_crc == crc32_buf(f.data + sizeof h, pay)) {
                const uint32_t* q = (const uint32_t*)(f.data + sizeof h);
                X.data.assign(q, q + h.n_data); q += h.n_data; X.exc.assign(q, q + h.n_exc); q += h.n_exc; X.excb.assign(q, q + h.n_excb);
                X.nseg = (int)h.nseg; X.sbk = (int)h.sbk; X.npairs = (int)h.npairs; X.n_exc = h.n_excs; have = true; g_fx_cache_hits++;
            }
        }
    }
    if (!have) {
        if (!fx6_build(m, M, X)) return -1;
        g_fx_cache_builds++;
        if (fx_cache_on()) {
            FXFileHdr h{}; memcpy(h.magic, "FMFX0001", 8); h.w8 = 2; h.m = M.m; h.n = M.n; h.nseg = (uint32_t)X.nseg; h.sbk = (uint32_t)X.sbk; h.npairs = (uint32_t)X.npairs;
            h.n_data = X.data.size(); h.n_exc = X.exc.size(); h.n_excb = X.excb.size(); h.n_excs = X.n_exc; h.src_crc = fx_src_crc(M);
            uint32_t c = crc32_buf((const uint8_t*)X.data.data(), X.data.size() * 4); c = crc32_buf((const uint8_t*)X.exc.data(), X.exc.size() * 4, c);
            h.pay_crc = crc32_buf((const uint8_t*)X.excb.data(), X.excb.size() * 4, c);
            const std::string dir = join_path(m.cache, "fx1"), tmp = path + ".tmp";
#ifdef _WIN32
            CreateDirectoryA(dir.c_str(), nullptr);
#else
            mkdir(dir.c_str(), 0755);
#endif
            if (FILE* fp = fopen(tmp.c_str(), "wb")) {
                bool ok = fwrite(&h, sizeof h, 1, fp) == 1 && fwrite(X.data.data(), 4, X.data.size(), fp) == X.data.size() && fwrite(X.exc.data(), 4, X.exc.size(), fp) == X.exc.size()
                       && fwrite(X.excb.data(), 4, X.excb.size(), fp) == X.excb.size();
                ok = fclose(fp) == 0 && ok;
                if (ok) { std::remove(path.c_str()); ok = std::rename(tmp.c_str(), path.c_str()) == 0; }
                if (!ok) std::remove(tmp.c_str());
            }
        }
    }
    if (X.n_exc * 10 > (uint64_t)M.m * (M.n / 32)) return 1;        // more than 10 % of the halves escaped: FX8 is smaller and simpler
    auto up = [&](CUdeviceptr& p, const void* src, size_t bytes) {
        return G.check(a.cuMemAlloc(&p, std::max<size_t>(bytes, 64)), "FX6 alloc (VRAM)") && G.check(a.cuMemcpyHtoD(p, src, bytes), "FX6 upload");
    };
    if (!up(D.fxdata, X.data.data(), X.data.size() * 4) || !up(D.fxexc, X.exc.data(), X.exc.size() * 4) || !up(D.fxexcb, X.excb.data(), X.excb.size() * 4)
        || !up(D.hs, M.half_step.data(), (size_t)M.m * 4)) { set_err(G.err + " while placing " + M.name); return -1; }
    D.fx = true; D.fx8 = false; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs;
    D.fx_bytes = (X.data.size() + X.exc.size() + X.excb.size()) * 4 + (uint64_t)M.m * 4;
    D.resident_bytes += D.fx_bytes; D.gpu_groups = 0;
    return 0;
}
// fixed-width format tried first for a matrix of the Qwen4 graph: routed experts of the text model F1X4 (2.9 bits per weight:
// 99.9 % of the halves fit 4 bits); hyper-connections FX8 (7 bits per weight); every other matrix FX6
static inline bool q4_is_hc(const FE8& M) { return M.name.find("hyper_connection") != std::string::npos; }
static inline int q4_fmt_first(const Q4Gpu& K, const FE8& M);
static double q4_fx_est(const Q4Gpu& K, const FE8& M) { const int f = q4_fmt_first(K, M); return (double)(f == 0 ? fx_est_bytes(M) : f == 2 ? fx6_est_bytes(M) : fx8_est_bytes(M)); }

// ---- mixed placement of the routed experts (cards that cannot hold every expert at fixed width, unified-memory machines)
// tier of expert e of layer `row` (row = n_layers: the MTP block); 0 when no plan was given
static inline int q4_tier(const Q4Gpu& K, const fm_q4_config& c, int row, int e) { return K.tier.empty() ? 0 : K.tier[(size_t)row * c.n_exp + e]; }
// FV2 "blob" of one matrix for q4_fkm: [tables 30720 B | half steps m x 4 | group offsets (m / 8 + 1) x 8 | data + padding]
static size_t q4_blob_bytes(const FE8& M) { return 30720 + (size_t)M.m * 4 + ((size_t)M.m / 8 + 1) * 8 + (((size_t)M.fv->h.data_len + 64 + 7) & ~(size_t)7); }
// the 7 x 4096 symbol slots of an FV2 view, rebuilt from its file (as fv_open builds them; its checks were made then): Metal releases
// the experts' tables once their GPU formats are built (q4_slots_release) and an expert loaded on demand rebuilds them here
static void q4_fv_slots(const FV& F, std::vector<uint32_t>& out) {
    const uint8_t* b = F.file.data; uint64_t p = F.h.off_tabs; out.assign((size_t)7 * 4096, 0);
    for (int t = 0; t < 7; t++) {
        uint32_t ns; memcpy(&ns, b + p + 4, 4); p += 8; uint32_t c = 0;
        for (uint32_t s = 0; s < ns; s++) { uint16_t f; memcpy(&f, b + p + 2 * s, 2); for (uint32_t k = 0; k < f; k++) out[(size_t)t * 4096 + c + k] = s | ((uint32_t)f << 8) | (k << 20); c += f; }
        p += 2 * (uint64_t)ns; p = (p + 3) & ~3ull;
    }
}
static void q4_blob_write(const FE8& M, uint8_t* dst, uint64_t addr, FKVHost& h) {
    const FV& F = *M.fv; const size_t ng = M.m / 8, total = q4_blob_bytes(M); uint32_t* tab = (uint32_t*)dst; memset(dst, 0, 30720);
    thread_local std::vector<uint32_t> tl; const uint32_t* slot = F.slot.empty() ? (q4_fv_slots(F, tl), tl.data()) : F.slot.data();
    uint8_t* vsym = dst; uint32_t* vfc = tab + 2048; uint8_t* ksym = dst + 10240; uint32_t* kfc = tab + 2560 + 4096;
    for (int t = 0; t < 2; t++) for (int sl = 0; sl < 4096; sl++) {          // coordinate tables 1, 2: symbol bytes + f | cum << 16
        const uint32_t e = slot[(size_t)(1 + t) * 4096 + sl], sy = e & 255; vsym[(size_t)t * 4096 + sl] = (uint8_t)sy; vfc[(size_t)t * 256 + sy] = ((e >> 8) & 4095) | ((uint32_t)(sl - (e >> 20)) << 16); }
    for (int t = 0; t < 4; t++) for (int sl = 0; sl < 4096; sl++) {          // last-coordinate tables 3 .. 6
        const uint32_t e = slot[(size_t)(3 + t) * 4096 + sl], sy = e & 255; ksym[(size_t)t * 4096 + sl] = (uint8_t)sy; kfc[(size_t)t * 256 + sy] = ((e >> 8) & 4095) | ((uint32_t)(sl - (e >> 20)) << 16); }
    size_t o = 30720; const size_t o_hs = o; memcpy(dst + o, M.half_step.data(), (size_t)M.m * 4); o += (size_t)M.m * 4;
    const size_t o_go = o; memcpy(dst + o, F.grpoff, (ng + 1) * 8); o += (ng + 1) * 8;
    memcpy(dst + o, F.data, F.h.data_len); memset(dst + o + F.h.data_len, 0, total - o - F.h.data_len);
    uint32_t f3[3] = { 0, 0, 0 };
    for (int sl = 0; sl < 4096; sl++) { const uint32_t e = slot[sl], sy = e & 255; if (sy < 3) f3[sy] = (e >> 8) & 4095; }
    h = FKVHost{}; h.tab = addr; h.hs = addr + o_hs; h.grpoff = addr + o_go; h.data = addr + o; h.base = 0;
    for (int t = 0; t < 8; t++) { h.lo[t] = F.lo[t]; h.esc[t] = F.esc[t]; }
    h.c_f0 = f3[0]; h.c_f1 = f3[1]; h.c_f2 = f3[2]; h.c_cum1 = f3[0]; h.c_cum2 = f3[0] + f3[1];
    h.n = (int32_t)M.n; h.m = (int32_t)M.m; h.nseg = F.nseg > 1 ? (int32_t)F.nseg : 1; h.sbk = F.nseg > 1 ? (int32_t)F.seg_blocks : (int32_t)(M.n / 8);
}
static inline bool q4_main_expert(const FE8& M) { return M.name.find(".mlp.experts.") != std::string::npos && M.name.rfind("mtp.", 0) != 0; }
static inline int q4_fmt_first(const Q4Gpu& K, const FE8& M) { return q4_main_expert(M) ? 0 : (q4_is_hc(M) || !K.use_fx6) ? 1 : 2; }
static CUdeviceptr q4_arena_put(Q4Model& m, const void* src, size_t bytes) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const size_t al = (std::max<size_t>(bytes, 64) + 255) & ~(size_t)255, CH = (size_t)64 << 20;
    if (K.ar_cur == 0 || K.ar_off + al > K.ar_cap) {
        const size_t cap = std::max(CH, al); CUdeviceptr p = 0;
        if (!q4_galloc(G, K.allocs, p, cap)) return 0;
        K.ar_cur = p; K.ar_cap = cap; K.ar_off = 0;
    }
    const CUdeviceptr d = K.ar_cur + K.ar_off;
    if (bytes && !G.check(G.api.cuMemcpyHtoD(d, src, bytes), "expert arena upload")) { set_err(G.err); return 0; }
    K.ar_off += al; return d;
}
// F1X4 view of a routed expert, in the arena (fx_upload with the same execution cache, without one allocation per array)
static bool q4_fx4_upload(Q4Model& m, FVGpu& D, const FE8& M) {
    FXHost X;
    if (fx_cache_on() && fx_cache_load(m, M, false, X)) g_fx_cache_hits++;
    else { if (!fx_build(m, M, X)) return false; g_fx_cache_builds++; if (fx_cache_on()) fx_cache_save(m, M, false, X); }
    const CUdeviceptr a0 = q4_arena_put(m, X.data.data(), X.data.size() * 4), a1 = q4_arena_put(m, X.exc.data(), X.exc.size() * 4),
                      a2 = q4_arena_put(m, X.excb.data(), X.excb.size() * 4), a3 = q4_arena_put(m, M.half_step.data(), (size_t)M.m * 4);
    if (!a0 || !a1 || !a2 || !a3) return false;
    D.fxdata = a0; D.fxexc = a1; D.fxexcb = a2; D.hs = a3; m.qg->ar_recs.push_back(&D);
    D.fx = true; D.fx8 = false; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs;
    D.fx_bytes = (X.data.size() + X.exc.size() + X.excb.size()) * 4 + (uint64_t)M.m * 4;
    D.resident_bytes += D.fx_bytes; D.gpu_groups = 0;
    return true;
}
// ---- F1XV view of a routed expert (fxv.inc builds and verifies it against the FV2 codes), repacked for q4_fvm: the wide
// and escape streams in one array, one start per row for each. Kept as an FXHost: data = planes, exc = [wide | escapes],
// excb = [row x 2], n_exc = word offset of the escapes. Execution cache <cache>/fx1/<matrix>.fxv when FORMIC_FX_CACHE=1.
static uint64_t q4_fxv_est_bytes(const FE8& M) {
    const FV& F = *M.fv; const uint64_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1;
    return (uint64_t)((M.m + 31) / 32) * (M.n / 64) * 7 * 32 * 4 + (uint64_t)M.m * (M.n / 32) * 2 + (uint64_t)M.m * (12 + 2 * nseg);      // planes + half of the halves wide + starts, prefixes and steps
}
static std::string q4_fxc_path(const Q4Model& m, const FE8& M, const char* ext) {
    std::string nm = M.name; for (char& ch : nm) if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
    return join_path(join_path(m.cache, "fx1"), nm + ext);
}
static bool q4_fxc_load(const Q4Model& m, const FE8& M, uint32_t kind, const char* ext, FXHost& X) {
    MappedFile f; if (!f.open(q4_fxc_path(m, M, ext)) || f.size < sizeof(FXFileHdr)) return false;
    FXFileHdr h; memcpy(&h, f.data, sizeof h); const FV& F = *M.fv;
    const uint32_t nseg = (F.nseg > 1 && (!F.res.empty() || F.virt)) ? F.nseg : 1, sbk = nseg > 1 ? F.seg_blocks : M.n / 8; const uint64_t pay = (h.n_data + h.n_exc + h.n_excb) * 4;
    if (memcmp(h.magic, "FMFX0001", 8) || h.w8 != kind || h.m != M.m || h.n != M.n || h.nseg != nseg || h.sbk != sbk || h.npairs != M.n / 64 || sizeof h + pay != f.size
        || h.src_crc != fx_src_crc(M) || h.pay_crc != crc32_buf(f.data + sizeof h, pay)) return false;
    const uint32_t* q = (const uint32_t*)(f.data + sizeof h);
    X.data.assign(q, q + h.n_data); q += h.n_data; X.exc.assign(q, q + h.n_exc); q += h.n_exc; X.excb.assign(q, q + h.n_excb);
    X.nseg = (int)h.nseg; X.sbk = (int)h.sbk; X.npairs = (int)h.npairs; X.n_exc = h.n_excs;
    return true;
}
static void q4_fxc_save(const Q4Model& m, const FE8& M, uint32_t kind, const char* ext, const FXHost& X) {
    FXFileHdr h{}; memcpy(h.magic, "FMFX0001", 8); h.w8 = kind; h.m = M.m; h.n = M.n; h.nseg = (uint32_t)X.nseg; h.sbk = (uint32_t)X.sbk; h.npairs = (uint32_t)X.npairs;
    h.n_data = X.data.size(); h.n_exc = X.exc.size(); h.n_excb = X.excb.size(); h.n_excs = X.n_exc; h.src_crc = fx_src_crc(M);
    uint32_t c = crc32_buf((const uint8_t*)X.data.data(), X.data.size() * 4); c = crc32_buf((const uint8_t*)X.exc.data(), X.exc.size() * 4, c);
    h.pay_crc = crc32_buf((const uint8_t*)X.excb.data(), X.excb.size() * 4, c);
    const std::string dir = join_path(m.cache, "fx1"), path = q4_fxc_path(m, M, ext), tmp = path + ".tmp";
#ifdef _WIN32
    CreateDirectoryA(dir.c_str(), nullptr);
#else
    mkdir(dir.c_str(), 0755);
#endif
    FILE* fp = fopen(tmp.c_str(), "wb"); if (!fp) return;
    bool ok = fwrite(&h, sizeof h, 1, fp) == 1 && fwrite(X.data.data(), 4, X.data.size(), fp) == X.data.size() && fwrite(X.exc.data(), 4, X.exc.size(), fp) == X.exc.size()
           && fwrite(X.excb.data(), 4, X.excb.size(), fp) == X.excb.size();
    ok = fclose(fp) == 0 && ok;
    if (ok) { std::remove(path.c_str()); ok = std::rename(tmp.c_str(), path.c_str()) == 0; }
    if (!ok) std::remove(tmp.c_str());
}
// the F1XV view of a matrix in host memory (execution cache, else built from the verified FV2 view): 0 = built, 1 = the codes
// do not suit the format. X.data planes, X.exc = wide stream (+ 2 spare words) then escape stream at word X.n_exc, X.excb =
// first wide word and first escaped half of each row, then the u16 prefixes of the (row, segment) pairs.
static int q4_fxv_host(Q4Model& m, const FE8& M, FXHost& X) {
    if (fx_cache_on() && q4_fxc_load(m, M, 4, ".fxv", X)) { g_fx_cache_hits++; return 0; }
    {
        FXVHost V; if (!fxv_build(m, M, V)) return 1;
        // segments of whole pairs, prefixes on one byte, few escapes: else another format
        if (V.n_exc * 20 > V.n_halves || M.n / 32 > 255 || (V.sbk & 7)) return 1;
        X.data.swap(V.data); X.npairs = V.npairs; X.nseg = V.nseg; X.sbk = V.sbk;
        X.exc.assign(V.wide.begin(), V.wide.begin() + (size_t)V.n_wide); X.exc.push_back(0); X.exc.push_back(0); X.n_exc = V.n_wide + 2;
        X.exc.insert(X.exc.end(), V.exc.begin(), V.exc.end());
        const size_t ns = (size_t)V.nseg, nw = ((size_t)M.m * ns + 1) / 2;
        X.excb.assign((size_t)M.m * 2 + nw, 0); uint16_t* pf = (uint16_t*)(X.excb.data() + (size_t)M.m * 2);
        for (uint32_t r = 0; r < M.m; r++) {
            const uint32_t w0 = V.wb[(size_t)r * ns], e0 = V.eb[(size_t)r * ns]; X.excb[2 * (size_t)r] = w0; X.excb[2 * (size_t)r + 1] = e0;
            for (size_t q = 0; q < ns; q++) pf[(size_t)r * ns + q] = (uint16_t)((V.wb[(size_t)r * ns + q] - w0) | ((V.eb[(size_t)r * ns + q] - e0) << 8));
        }
        g_fx_cache_builds++;
        if (fx_cache_on()) q4_fxc_save(m, M, 4, ".fxv", X);
    }
    return 0;
}
// returns 0 = placed (arena), 1 = the codes of this matrix do not suit the format (values outside int8, or more than 5 % of
// escaped halves): the caller takes another format, -1 = error. The caller records D in ar_recs when it keeps it.
static int q4_fxv_upload(Q4Model& m, FVGpu& D, const FE8& M) {
    Q4Gpu& K = *m.qg; FXHost X;
    if (q4_fxv_host(m, M, X)) return 1;
    const CUdeviceptr a0 = q4_arena_put(m, X.data.data(), X.data.size() * 4), a1 = q4_arena_put(m, X.exc.data(), X.exc.size() * 4),
                      a2 = q4_arena_put(m, X.excb.data(), X.excb.size() * 4), a3 = q4_arena_put(m, M.half_step.data(), (size_t)M.m * 4);
    if (!a0 || !a1 || !a2 || !a3) return -1;
    D.fxdata = a0; D.fxexc = a1; D.fxexcb = a2; D.hs = a3;
    D.fx = true; D.fx8 = false; D.fx_nseg = X.nseg; D.fx_sbk = X.sbk; D.fx_npairs = X.npairs;
    D.fx_bytes = (X.data.size() + X.exc.size() + X.excb.size()) * 4 + (uint64_t)M.m * 4;
    D.resident_bytes += D.fx_bytes; D.gpu_groups = 0; K.xv_off[&M] = (int)X.n_exc;
    return 0;
}
// place one matrix at fixed width: the format of its family, then the wider ones if its codes do not fit
static bool q4_fx_place(Q4Model& m, const FE8& M, std::unique_ptr<FVGpu>& D, int& fmt) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg;
    for (fmt = q4_fmt_first(K, M); fmt != 3; fmt = fmt == 0 ? (K.use_fx6 ? 2 : 1) : fmt == 2 ? 1 : 3) {
        D = std::make_unique<FVGpu>();
        if (fmt == 0) { if (q4_fx4_upload(m, *D, M)) return true; continue; }       // nothing allocated for D on failure
        else if (fmt == 2) { const int r = q4_fx6_upload(m, *D, M); if (r == 0) return true; if (r < 0) return false; }
        else return fx_upload(m, *D, M, true);
        gpu_free_matrix(G, *D);
    }
    return false;
}
// tier 5: the F1XV view of both matrices of each tier-5 expert, as one blob in page-locked host memory (chunks of 1 GiB), and
// its job templates with the four arrays of each matrix as offsets in the blob (q4_xcm adds the slot, or the host address).
// An expert whose codes do not suit F1XV goes to tier 2 (FV2 in host memory). The VRAM pool is made by q4_xc_setup.
static size_t q4_al16(size_t v) { return (v + 15) & ~(size_t)15; }
static bool q4_xc_place(Q4Model& m) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int E = c.n_exp; const size_t R = (size_t)c.n_layers + 1;
    std::vector<int> ids;
    for (int row = 0; row < c.n_layers && !K.tier.empty(); row++) for (int e = 0; e < E; e++) if (K.tier[(size_t)row * E + e] == 5) ids.push_back(row * E + e);
    if (ids.empty()) return true;
    if (!K.f_xcm || !K.f_xcc) { set_err("GPU graph: tier 5 (experts cached in VRAM) needs the CUDA backend; this backend has no expert cache"); return false; }
    K.xc_r13.assign(R * E, FXJobHost{}); K.xc_r2.assign(R * E, FXJobHost{}); K.xc_hsrc.assign(R * E, 0); K.xc_hlen.assign(R * E, 0);
    std::mutex mu; uint8_t* cur = nullptr; size_t cap = 0, off = 0, maxb = 0; std::atomic<int> bad{ 0 }; const size_t CH = (size_t)1 << 30;
    // one expert after the other: the F1XV build runs on the thread pool itself (a nested run would wait for itself)
    for (int i = 0; i < (int)ids.size() && !bad; i++) [&]() {
        const int key = ids[i], row = key / E, e = key - row * E; const FE8* Ms[2] = { m.L[row].gu[e], m.L[row].dn[e] };
        FXHost X[2];
        for (int q = 0; q < 2; q++) {
            if (!Ms[q]->fv) { bad = 2; return; }
            if (q4_fxv_host(m, *Ms[q], X[q])) { K.tier[key] = 2; return; }          // codes outside F1XV: FV2 in host memory
        }
        size_t o4[2][4], n = 0;
        for (int q = 0; q < 2; q++) {
            o4[q][0] = n; n += q4_al16(X[q].data.size() * 4); o4[q][1] = n; n += q4_al16(X[q].exc.size() * 4);
            o4[q][2] = n; n += q4_al16(X[q].excb.size() * 4); o4[q][3] = n; n += q4_al16((size_t)Ms[q]->m * 4);
        }
        uint8_t* dst = nullptr;
        {   std::lock_guard<std::mutex> lk(mu);
            if (!cur || off + n > cap) {
                // chunks of 1 GiB, the last one of what is left to copy: a whole one passed the limit of the driver on Windows with a
                // plan 0.5 GB under it. Refused: smaller ones, down to 64 MiB.
                void* h = nullptr; a.cuCtxSetCurrent(G.ctx); size_t want = std::max(n, std::min(CH, (ids.size() - (size_t)i) * std::max(maxb, n)));
                while (a.cuMemAllocHost(&h, want) != 0) { h = nullptr; if (want <= std::max(n, (size_t)64 << 20)) { bad = 1; return; } want = std::max(n, want / 2); }
                K.pinned.push_back(h); cur = (uint8_t*)h; cap = want; off = 0;
            }
            dst = cur + off; off += n; K.xc_host_bytes += (double)n; maxb = std::max(maxb, n); }
        memset(dst, 0, n);
        for (int q = 0; q < 2; q++) {
            memcpy(dst + o4[q][0], X[q].data.data(), X[q].data.size() * 4); memcpy(dst + o4[q][1], X[q].exc.data(), X[q].exc.size() * 4);
            memcpy(dst + o4[q][2], X[q].excb.data(), X[q].excb.size() * 4); memcpy(dst + o4[q][3], Ms[q]->half_step.data(), (size_t)Ms[q]->m * 4);
            FXJobHost h{}; h.data = o4[q][0]; h.exc = o4[q][1]; h.excb = o4[q][2]; h.hs = o4[q][3];
            h.n = (int32_t)Ms[q]->n; h.m = (int32_t)Ms[q]->m; h.nseg = X[q].nseg; h.sbk = X[q].sbk; h.npairs = X[q].npairs; h.pad0 = 3; h.pad1 = (int32_t)X[q].n_exc;
            (q ? K.xc_r2 : K.xc_r13)[key] = h;
        }
        K.xc_hsrc[key] = (uint64_t)(uintptr_t)dst; K.xc_hlen[key] = (uint32_t)n;
    }();
    if (bad == 1) { set_err("GPU graph: page-locked host memory for the cached experts (tier 5): not enough host memory"); return false; }
    if (bad == 2) { set_err("GPU graph: no FV2 view for a tier-5 expert (run the Qwen4 prepare)"); return false; }
    K.n_t5 = 0; for (int key : ids) if (K.tier[key] == 5) K.n_t5++;
    K.xc_sb = (maxb + 255) & ~(size_t)255;
    return true;
}
// a blob template at a base address (the host copy, before the expert has a slot)
static FXJobHost q4_xc_at(FXJobHost h, uint64_t b) { h.data += b; h.exc += b; h.excb += b; h.hs += b; return h; }

// placement: every E8 matrix of the text graph but the embedding (rows read on the host). Non-expert matrices: FX8 in VRAM.
// Experts by tier (K.tier, default 0): 0 = fixed width in VRAM (F1X4; FX8 when the codes do not fit, as in the MTP block),
// 1 = FV2 in VRAM, 2 = FV2 in page-locked host memory. Fixed-width views are built from the verified FV2 views and checked
// row by row. budget: VRAM bytes allowed for the weights (0 = no check).
static bool q4_gpu_place(Q4Model& m, double budget) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    for (auto& D : G.mats) gpu_free_matrix(G, *D);
    G.mats.clear(); for (auto& M : m.mats) M->fvg = nullptr;
    G.mode = 0; G.resident_bytes = 0; G.graph_epoch++;
    std::unordered_map<const FE8*, int> tr; int n_t3 = 0;
    // MTP experts (wider codes): not cached on demand, not in F1XV
    if (m.mtp_on && !K.tier.empty()) for (int e = 0; e < c.n_exp; e++) { uint8_t& t = K.tier[(size_t)c.n_layers * c.n_exp + e]; if (t == 3 || t == 5) t = 2; if (t == 4) t = 0; }
    // tier 4: both matrices of the expert in F1XV (arena); an expert whose codes do not suit the format goes back to tier 0
    for (int row = 0; row < c.n_layers && !K.tier.empty(); row++)
        for (int e = 0; e < c.n_exp; e++) {
            uint8_t& t = K.tier[(size_t)row * c.n_exp + e]; if (t != 4) continue;
            const FE8* Ms[2] = { m.L[row].gu[e], m.L[row].dn[e] };
            if (!Ms[0]->fv || !Ms[1]->fv) { set_err("GPU graph: no FV2 view for " + Ms[0]->name + " (run the Qwen4 prepare)"); return false; }
            auto Da = std::make_unique<FVGpu>(), Db = std::make_unique<FVGpu>();
            const int ra = q4_fxv_upload(m, *Da, *Ms[0]), rb = ra == 0 ? q4_fxv_upload(m, *Db, *Ms[1]) : 1;
            if (ra < 0 || rb < 0) return false;
            if (ra || rb) { t = 0; K.xv_off.erase(Ms[0]); K.xv_off.erase(Ms[1]); continue; }
            FVGpu* Ds[2] = { Da.get(), Db.get() }; K.n_t4++;
            for (int q = 0; q < 2; q++) {
                K.fmt[Ms[q]] = 3; K.n_fxv++; K.ar_recs.push_back(Ds[q]); K.fxv_exp_bytes += (double)Ds[q]->resident_bytes;
                G.resident_bytes += Ds[q]->resident_bytes; K.weight_bytes += (double)Ds[q]->resident_bytes; const_cast<FE8*>(Ms[q])->fvg = Ds[q];
            }
            G.mats.push_back(std::move(Da)); G.mats.push_back(std::move(Db));
        }
    if (!q4_xc_place(m)) return false;
    auto mark = [&](const Q4Layer& Ly, int row) { for (int e = 0; e < c.n_exp; e++) { const int t = q4_tier(K, c, row, e); tr[Ly.gu[e]] = t; tr[Ly.dn[e]] = t; if (t == 4 || t == 5) continue; (t == 0 ? K.n_t0 : t == 1 ? K.n_t1 : t == 2 ? K.n_t2 : n_t3)++;
        if (t == 3) { K.od_s13 = std::max(K.od_s13, q4_blob_bytes(*Ly.gu[e])); K.od_s2 = std::max(K.od_s2, q4_blob_bytes(*Ly.dn[e])); } } };
    for (int i = 0; i < c.n_layers; i++) mark(m.L[i], i);
    if (m.mtp_on) mark(m.mtpL, c.n_layers);
    struct Pl { const FE8* M; bool res; size_t off; int chunk; };
    std::vector<Pl> pl; double est = 0; size_t vsz = 0; std::vector<size_t> csz(1, 0); const size_t CH = (size_t)1 << 30;
    for (auto& M : m.mats) {
        if (M.get() == m.embed) continue;
        if (!M->fv) { set_err("GPU graph: no FV2 view for " + M->name + " (run the Qwen4 prepare)"); return false; }
        if (M->m % 8 || M->n % 64) { set_err("GPU graph: " + M->name + " is not eligible for a fixed-width view (rows % 8, columns % 64)"); return false; }
        const auto it = tr.find(M.get()); const int t = it == tr.end() ? 0 : it->second;
        if (t == 0) { est += q4_fx_est(K, *M); continue; }
        if (t == 3 || t == 4 || t == 5) continue;             // on demand: nothing resident; F1XV: already placed; cached: host blobs
        const size_t nb = q4_blob_bytes(*M);
        if (t == 1) { pl.push_back({ M.get(), true, vsz, -1 }); vsz += nb; }
        else { if (csz.back() + nb > CH) csz.push_back(0); pl.push_back({ M.get(), false, csz.back(), (int)csz.size() - 1 }); csz.back() += nb; }
    }
    if (budget > 0 && est + (double)vsz > budget) { set_err("GPU graph: the placement needs about " + std::to_string((est + (double)vsz) / 1e9) + " GB of VRAM, budget " + std::to_string(budget / 1e9) + " GB"); return false; }
    for (auto& M : m.mats) {
        if (M.get() == m.embed) continue;
        const auto it = tr.find(M.get()); if (it != tr.end() && it->second != 0) continue;
        std::unique_ptr<FVGpu> D; int fmt = 0;
        if (!q4_fx_place(m, *M, D, fmt)) return false;
        K.fmt[M.get()] = fmt; (fmt == 0 ? K.n_fx4 : fmt == 1 ? K.n_fx8 : K.n_fx6)++;
        if (D->fx_nseg > 1 && D->fx_sbk % 8) K.wx_all = false;   // S5 kernels: segments of whole pairs only
        if (it != tr.end()) K.fx_exp_bytes += (double)D->resident_bytes;
        G.resident_bytes += D->resident_bytes; K.weight_bytes += (double)D->resident_bytes; M->fvg = D.get(); G.mats.push_back(std::move(D));
    }
    if (!pl.empty()) {                                    // FV2 experts: one VRAM arena, page-locked chunks of at most 1 GiB
        if (vsz && !q4_galloc(G, K.allocs, K.arena, vsz)) return false;
        std::vector<uint8_t*> chunks;
        for (size_t n : csz) {
            void* h = nullptr;
            if (n && !G.check(a.cuMemAllocHost(&h, n), "page-locked host memory for the streamed experts")) { set_err(G.err); return false; }
            if (h) K.pinned.push_back(h);
            chunks.push_back((uint8_t*)h);
        }
        std::vector<FKVHost> hv(pl.size()); std::atomic<int> bad{ 0 };
        m.pool->run((int)pl.size(), [&](int i, int) {
            const Pl& q = pl[i]; const size_t nb = q4_blob_bytes(*q.M);
            if (!q.res) { uint8_t* h = chunks[q.chunk] + q.off; q4_blob_write(*q.M, h, (uint64_t)(uintptr_t)h, hv[i]); return; }
            thread_local std::vector<uint8_t> buf; buf.resize(nb);
            q4_blob_write(*q.M, buf.data(), (uint64_t)(K.arena + q.off), hv[i]);
            a.cuCtxSetCurrent(G.ctx);
            if (a.cuMemcpyHtoD(K.arena + q.off, buf.data(), nb) != 0) bad = 1;
        });
        if (bad) { set_err("GPU graph: upload of the FV2 experts failed"); return false; }
        for (size_t i = 0; i < pl.size(); i++) { K.fkv[pl[i].M] = hv[i]; (pl[i].res ? K.fv_res_bytes : K.fv_str_bytes) += (double)q4_blob_bytes(*pl[i].M); }
        K.any_fk = true; G.resident_bytes += vsz; K.weight_bytes += (double)vsz;
    }
    if (n_t3) { K.od = true; K.any_fk = true; K.od_n3 = n_t3; }      // the cache itself is sized after the small tensors (q4_od_setup)
    G.mode = 1;
    return true;
}
// on-demand cache (tier 3), allocated once everything else is in VRAM: slots of (gate_up blob | down blob) in what is left
// minus the reserve of a decoding state, page-locked staging for the misses of one step
static bool q4_od_setup(Q4Model& m, double budget) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    if (!K.od) return true;
    const size_t sb = K.od_s13 + K.od_s2; size_t fr = 0, tot = 0; a.cuMemGetInfo(&fr, &tot);
    double avail = K.od_bytes_req > 0 ? K.od_bytes_req : (double)fr - m.od_reserve;
    if (budget > 0) avail = std::min(avail, budget - (double)G.resident_bytes);
    const int need = Q4_TG * c.top_k, n = (int)std::min<double>(std::max(0.0, avail) / (double)sb, (double)K.od_n3);
    if (n < std::min(need, K.od_n3)) { set_err("GPU graph: the on-demand expert cache needs at least " + std::to_string((double)need * sb / 1e9) + " GB of VRAM (" + std::to_string(avail / 1e9) + " GB left)"); return false; }
    if (!q4_galloc(G, K.allocs, K.od_arena, (size_t)n * sb)) return false;
    void* h = nullptr;
    if (!G.check(a.cuMemAllocHost(&h, (size_t)need * sb + (size_t)need * 2 * sizeof(FKVHost) + (size_t)need * 4 + 64), "page-locked staging of the on-demand experts")) { set_err(G.err); return false; }
    K.pinned.push_back(h); K.od_stage = (uint8_t*)h; K.od_tstage = (FKVHost*)(K.od_stage + (size_t)need * sb); K.od_sel = (int32_t*)(K.od_tstage + (size_t)need * 2); K.od_stage_n = need;
    K.od_slots.assign(n, Q4Gpu::OdSlot()); K.od_map.assign((size_t)(c.n_layers + 1) * c.n_exp, -1);
    G.resident_bytes += (size_t)n * sb; K.weight_bytes += (double)n * sb; G.graph_epoch++;
    return true;
}
// tier 5: the pool of VRAM slots (xc_bytes_req, else what is free minus the reserve of a state; at most one slot per tier-5
// expert, at least 64), and the tables of q4_xcm. A pool of fewer slots than the experts one layer selects in a launch still
// gives the right bits: the experts that find no slot are read from host memory (q4_xcm).
// The matrix of the estimate for layer l + 1 (q4_xc_ahead): the router of that layer, plus a correction fitted once on traces of
// the model (fm_q4_set_ahead; formic/q4/expert_ahead_F14.npz): estimate = p + A p + B g + c, p = the router of l + 1 and g = the
// router of l on the same input -- so one product by R' = (I + A) R[l + 1] + B R[l]. Precision of the 4 first estimates of a
// token on texts out of the fit: 0.68 for the router alone, 0.87 with the correction.
static bool q4_xca_weights(Q4Model& m) {
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; const fm_q4_config& c = m.c; const int E = c.n_exp, H = c.hidden, L = c.n_layers;
    K.xca_w.assign(L, 0);
    if (m.ahead_ab.size() != (size_t)(L - 1) * E * 2 * E || m.ahead_c.size() != (size_t)(L - 1) * E) { for (int l = 0; l + 1 < L; l++) K.xca_w[l] = K.L[l + 1].router; return true; }
    std::vector<float> Q((size_t)E * H);
    for (int l = 0; l + 1 < L; l++) {
        const float* AB = m.ahead_ab.data() + (size_t)l * E * 2 * E; const float* R1 = m.L[l + 1].router.data(); const float* R0 = m.L[l].router.data();
        m.pool->run(E, [&](int e, int) {
            float* q = Q.data() + (size_t)e * H; memcpy(q, R1 + (size_t)e * H, sizeof(float) * H);
            for (int i = 0; i < E; i++) { const float a = AB[(size_t)e * 2 * E + i], b = AB[(size_t)e * 2 * E + E + i]; const float* r1 = R1 + (size_t)i * H; const float* r0 = R0 + (size_t)i * H;
                                          for (int h = 0; h < H; h++) q[h] += a * r1[h] + b * r0[h]; }
        });
        if (!q4_galloc(G, K.allocs, K.xca_w[l], Q.size() * 4) || !G.check(G.api.cuMemcpyHtoD(K.xca_w[l], Q.data(), Q.size() * 4), "expert estimates")) return false;
    }
    std::vector<float> b((size_t)(L + 1) * E, 0.f); memcpy(b.data() + E, m.ahead_c.data(), sizeof(float) * (size_t)(L - 1) * E);
    return G.check(G.api.cuMemcpyHtoD(K.xca_bias, b.data(), b.size() * 4), "expert estimates");
}
static bool q4_xh_setup(Q4Model& m);
static bool q4_xc_setup(Q4Model& m, double budget) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    if (!K.n_t5) return true;
    const size_t RE = ((size_t)c.n_layers + 1) * c.n_exp, sb = K.xc_sb; size_t fr = 0, tot = 0; a.cuMemGetInfo(&fr, &tot);
    // the pool never takes what the decoding state and its reading buffers will need: the plan asks for a size from estimates,
    // and on an RTX 3060 (12 GB) the rest of the placement took 0.86 GB more than planned -- the pool then left 0.74 GB, the
    // buffers of the block reading did not fit and every prompt was read 8 tokens at a time (measured: 149 instead of 230 tokens/s)
    double avail = (double)fr - m.od_reserve - (K.od ? K.od_bytes_req : 0.0);
    if (K.xc_bytes_req > 0) avail = std::min(avail, K.xc_bytes_req);
    if (budget > 0) avail = std::min(avail, budget - (double)G.resident_bytes);
    const int nmin = std::max(1, q4_env_int("FORMIC_Q4_XC_MIN_SLOTS", 64));   // fewer only for the tests (evictions, pool full)
    const int n = (int)std::min<double>(std::max(0.0, avail) / (double)sb, (double)std::max(K.n_t5, nmin));
    if (n < nmin) { set_err("GPU graph: the cache of the experts kept in host memory needs at least " + std::to_string(nmin) + " slots, " + std::to_string((double)nmin * sb / 1e9) + " GB of VRAM (" + std::to_string(avail / 1e9) + " GB left)"); return false; }
    auto up = [&](CUdeviceptr& d, const void* src, size_t bytes) { return q4_galloc(G, K.allocs, d, bytes) && G.check(a.cuMemcpyHtoD(d, src, bytes), "expert cache tables"); };
    const size_t cap = (size_t)std::max(n, K.n_t5) + 4;           // (the tables: for the slots lent by the context too, q4_kv_lend)
    std::vector<int32_t> minus((size_t)std::max<size_t>(RE, cap), -1); std::vector<uint64_t> addr(cap, 0);
    if (!q4_galloc(G, K.allocs, K.xc_arena, (size_t)n * sb) || !up(K.xc_cmap, minus.data(), RE * 4) || !up(K.xc_owner, minus.data(), cap * 4)
        || !q4_galloc(G, K.allocs, K.xc_stamp, cap * 4) || !q4_galloc(G, K.allocs, K.xc_ref, (cap + 3) & ~(size_t)3)
        || !q4_galloc(G, K.allocs, K.xc_ctl, 32) || !q4_galloc(G, K.allocs, K.xc_cnt, 64) || !q4_galloc(G, K.allocs, K.xc_cq, (size_t)3 * 8 * c.n_exp)
        || !q4_galloc(G, K.allocs, K.xc_ctl2, 16) || !q4_galloc(G, K.allocs, K.xc_cq2, (size_t)3 * 8 * c.n_exp)
        || !up(K.xc_src, K.xc_hsrc.data(), RE * 8) || !up(K.xc_len, K.xc_hlen.data(), RE * 4)
        || !up(K.xc_rel13, K.xc_r13.data(), RE * sizeof(FXJobHost)) || !up(K.xc_rel2, K.xc_r2.data(), RE * sizeof(FXJobHost))) { set_err(G.err.empty() ? g_err : G.err); return false; }
    for (int i = 0; i < n; i++) addr[i] = (uint64_t)K.xc_arena + (uint64_t)i * sb;
    const uint32_t c0[8] = { 0, 0, 0, (uint32_t)n, 0, 0, 0, 0 };
    if (!up(K.xc_addr, addr.data(), cap * 8) || !G.check(a.cuMemsetD32(K.xc_stamp, 0, cap), "zero") || !G.check(a.cuMemsetD32(K.xc_ref, 0, ((cap + 3) & ~(size_t)3) / 4), "zero")
        || !G.check(a.cuMemcpyHtoD(K.xc_ctl, c0, 32), "expert cache tables") || !G.check(a.cuMemsetD32(K.xc_cnt, 0, 16), "zero")) { set_err(G.err); return false; }
    K.xc_ahead = std::max(0, std::min(16, q4_env_int("FORMIC_Q4_XC_AHEAD", 8))); { const char* e = getenv("FORMIC_Q4_XC_AHEAD_MARGIN"); K.xca_th = e && *e ? (float)atof(e) : 0.08f; }
    if (n < 512 || c.n_exp > 512 || !K.f_xca || !G.s_copy) K.xc_ahead = 0;     // (a small pool: every slot counts for the layer at hand)
    if (K.xc_ahead && (!q4_galloc(G, K.allocs, K.xca_lp[0], (size_t)Q4_GR * c.n_exp * 4) || !q4_galloc(G, K.allocs, K.xca_lp[1], (size_t)Q4_GR * c.n_exp * 4)
        || !q4_galloc(G, K.allocs, K.xca_bias, RE * 4) || !q4_galloc(G, K.allocs, K.xca_sel, (size_t)Q4_GR * 32 * 4) || !G.check(a.cuMemsetD32(K.xca_bias, 0, RE), "zero")
        || !q4_galloc(G, K.allocs, K.xca_ctl[0], 32) || !q4_galloc(G, K.allocs, K.xca_ctl[1], 32) || !q4_galloc(G, K.allocs, K.xca_ctl[2], 32)
        || !q4_galloc(G, K.allocs, K.xca_cq[0], (size_t)3 * 8 * c.n_exp) || !q4_galloc(G, K.allocs, K.xca_cq[1], (size_t)3 * 8 * c.n_exp) || !q4_xca_weights(m))) { set_err(G.err.empty() ? g_err : G.err); return false; }
    K.xc_live = n; K.xc_cap = (int)cap - 4;
    K.xc_n = n; K.xc = true; G.resident_bytes += (size_t)n * sb;
    return q4_xh_setup(m);
}
// tier 5, in the pass: q4_xcm then q4_xcc for the selections sel [np] of layer D (before its expert kernels)
struct XcPH { q4p sel; int32_t np, row, E, nslots; q4p cmap, owner, stamp, ref, ctl, cnt, src, len, rel13, rel2, t13, t2, slots, sbytes, cq; int32_t prot, pad; q4p nq, addr; };
struct XcaPH { q4p lp, bias, la0, lp0, bias0; int32_t T, E, K, KK; q4p sel; float th; int32_t pad; };
struct XccPH { q4p ctl, cq; };
struct XciPH { q4p cmap, owner, stamp, ref; int32_t s0, n; uint32_t st; int32_t live; q4p ctl; };
static bool q4_xc_run(Q4Model& m, const Q4GLayer& D, CUdeviceptr sel, int np, int prot = 0) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg;
    XcPH p{ sel, np, D.row, m.c.n_exp, 0, K.xc_cmap, K.xc_owner, K.xc_stamp, K.xc_ref, K.xc_ctl, K.xc_cnt, K.xc_src, K.xc_len, K.xc_rel13, K.xc_rel2,
            D.t13, D.t2, K.xc_arena, (q4p)K.xc_sb, K.xc_cq, prot | (K.xc_pf ? 1 : 0), 0, 0, K.xc_addr };         // (copies ahead under way: their slots are not taken)
    XccPH q{ K.xc_ctl, K.xc_cq };
    return q4_launch(m, "q4_xcm", K.f_xcm, 1, 1, 256, &p) && q4_launch(m, "q4_xcc", K.f_xcc, (unsigned)std::max(1, G.sms * 4), 1, 256, &q);
}
// The reading of a group layer by layer uses every expert of a layer: the tier-5 experts of the NEXT layer get their slots on
// the compute stream (q4_xcm on all of them, ordered with the other assignments), then are copied on the copy stream while the
// current layer computes (a snapshot of the copy queue, so that the assignments of the current layer's blocks can go on);
// q4_xc_wait makes the compute stream wait for them before that layer. Only with a pool of 3 layers of them or more: the
// slots of the current layer (just behind the hand) are never the ones taken. FORMIC_Q4_XC_PREFETCH=0: off.
// returns 1 when the copies are under way, 0 when not done here (the layer copies its experts itself), -1 on an error
// prot 3: the slots of the assignment made just before are not taken either (the copies start before the current layer computes)
static int q4_xc_prefetch(Q4Model& m, const Q4GLayer& D, int prot = 2) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg;
    if (!K.xc || !D.n_xc || !D.xc_ids || !K.xc_ctl2 || !G.s_copy || q4_env_int("FORMIC_Q4_XC_PREFETCH", 1) == 0) return 0;
    int mx = 0; for (const auto& L : K.L) mx = std::max(mx, L.n_xc);
    if (K.xc_live - (K.xc_held ? K.xc_n - K.xc_n_pf : 0) < 3 * mx) return 0;
    if (!K.xc_ev[0] && (a.cuEventCreate(&K.xc_ev[0], 2 /* disable timing */) != 0 || a.cuEventCreate(&K.xc_ev[1], 2) != 0)) { K.xc_ev[0] = K.xc_ev[1] = nullptr; return 0; }
    XcPH p{ D.xc_ids, D.n_xc, D.row, m.c.n_exp, 0, K.xc_cmap, K.xc_owner, K.xc_stamp, K.xc_ref, K.xc_ctl, K.xc_cnt, K.xc_src, K.xc_len, K.xc_rel13, K.xc_rel2,
            D.t13, D.t2, K.xc_arena, (q4p)K.xc_sb, K.xc_cq, prot, 0, 0, K.xc_addr };
    XccPH q{ K.xc_ctl2, K.xc_cq2 };
    if (!q4_launch(m, "q4_xcm", K.f_xcm, 1, 1, 256, &p)) return -1;
    if ((prot & 4) && q4_env_int("FORMIC_Q4_XC_DMA", 1) != 0) {
        // by the copy engine: the host reads the queue (what the layer before launched ends first; this one is not launched yet) and
        // asks for the copies one by one, a few microseconds each. The kernel below takes half of the card from the layer that
        // computes meanwhile (RTX 3060, PCIe 3.0, 1 000 tokens: see FORMIC_Q4_XC_DMA=0)
        if (!K.xc_qh) { void* h = nullptr; if (a.cuMemAllocHost(&h, 32 + (size_t)24 * m.c.n_exp) == 0 && h) { K.pinned.push_back(h); K.xc_qh = (uint64_t*)h; } }
        if (K.xc_qh) {
            if (!G.check(a.cuMemcpyDtoHAsync(K.xc_qh, K.xc_ctl, 16, FM_SCOMP(G)), "copy queue") || !G.check(a.cuMemcpyDtoHAsync(K.xc_qh + 4, K.xc_cq, (size_t)24 * D.n_xc, FM_SCOMP(G)), "copy queue")
                || !G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
            const uint32_t n = std::min<uint32_t>(((const uint32_t*)K.xc_qh)[2], (uint32_t)D.n_xc); const uint64_t* cq = K.xc_qh + 4;
            if (q4_env_int("FORMIC_Q4_GS_TRACE", 0) > 1) { const uint32_t* q = (const uint32_t*)K.xc_qh; fprintf(stderr, "[prefetch] row %d: %u of %d, epoch %u hand %u slots %u, first %llu -> %llu, %llu bytes\n", D.row, n, D.n_xc, q[0], q[1], q[3], (unsigned long long)cq[0], (unsigned long long)cq[1], (unsigned long long)cq[2]); }
            for (uint32_t i = 0; i < n; i++) if (!G.check(a.cuMemcpyHtoDAsync((CUdeviceptr)cq[3 * i + 1], (const void*)(uintptr_t)cq[3 * i], (size_t)cq[3 * i + 2], G.s_copy), "expert copy")) { set_err(G.err); return -1; }
            if (!G.check(a.cuEventRecord(K.xc_ev[1], G.s_copy), "event")) { set_err(G.err); return -1; }
            if (a.cuStreamQuery) a.cuStreamQuery(G.s_copy);  // (Windows: sent to the card now)
            K.xc_pf = true; return 1;
        }
    }
    if (!G.check(a.cuMemcpyDtoDAsync(K.xc_ctl2, K.xc_ctl, 16, FM_SCOMP(G)), "prefetch queue") || !G.check(a.cuMemcpyDtoDAsync(K.xc_cq2, K.xc_cq, (size_t)3 * 8 * D.n_xc, FM_SCOMP(G)), "prefetch queue")
        || !G.check(a.cuEventRecord(K.xc_ev[0], FM_SCOMP(G)), "event") || !G.check(a.cuStreamWaitEvent(G.s_copy, K.xc_ev[0], 0), "event")) { set_err(G.err); return -1; }
    { void* args[] = { &q };
      if (!G.check(G.launch(K.f_xcc, (unsigned)std::max(4, G.sms / 2), 1, 1, 256, 1, 1, 0, G.s_copy, args), "q4_xcc")) { set_err(G.err); return -1; } G.n_launch++; }
    if (!G.check(a.cuEventRecord(K.xc_ev[1], G.s_copy), "event")) { set_err(G.err); return -1; }
    K.xc_pf = true; return 1;
}
static bool q4_xc_mark(Q4Model& m, int s0, int s1, uint32_t st, int live);
static bool q4_xc_wait(Q4Model& m, bool reading = false) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg;
    if (!K.xc_pf) return true;
    K.xc_pf = false;
    if (!G.check(G.api.cuStreamWaitEvent(FM_SCOMP(G), K.xc_ev[1], 0), "event")) { set_err(G.err); return false; }
    return !reading || q4_xc_mark(m, 0, 0, 0u, -1);
}
// The same idea in a pass of the writing (cards whose experts come over the bus): the selection of the next layer is only known
// once its attention is done, and copying the missing experts then leaves the card idle (RTX 3060, PCIe 3.0, 131 072 positions:
// 26 of the 53 ms of a pass of 2 tokens). So that selection is estimated now -- the router of the next layer on the input of the
// experts of this one (q4_xca) -- and the missing ones are copied on the copy stream while this layer's experts and the next
// layer's attention compute. The real selection is made as before: what the estimate missed is copied then, what it brought for
// nothing cost some bus. Same bits. FORMIC_Q4_XC_AHEAD: experts estimated per token (default 8, 0: off).
static bool q4_dense_g(Q4Model& m, const char* lab, CUdeviceptr W, int rows, int n, CUdeviceptr X, int ldx, int T, CUdeviceptr Y, int ldy);
// the queue (ctl, cq) copied on the copy stream after what the compute stream has done so far; `done` is recorded behind it
static bool q4_xc_send(Q4Model& m, CUdeviceptr ctl, CUdeviceptr cq, CUevent done) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; XccPH q{ ctl, cq }; void* args[] = { &q };
    if (!G.check(a.cuEventRecord(K.xc_ev[0], FM_SCOMP(G)), "event") || !G.check(a.cuStreamWaitEvent(G.s_copy, K.xc_ev[0], 0), "event")) { set_err(G.err); return false; }
    // few blocks: they only wait for the bus (4 give its full rate), the multiprocessors stay with the pass
    if (!q4_skip("q4_xcc") && !G.check(G.launch(K.f_xcc, 8, 1, 1, 256, 1, 1, 0, G.s_copy, args), "q4_xcc")) { set_err(G.err); return false; }
    G.n_launch++;
    if (!G.check(a.cuEventRecord(done, G.s_copy), "event")) { set_err(G.err); return false; }
    return true;
}
static bool q4_xh_on(Q4Model& m, int T); static bool q4_xh_assign(Q4Model& m, const Q4GLayer& D, CUdeviceptr sel, int np, CUdeviceptr ctl, bool cpu, CUdeviceptr cq, CUdeviceptr cnt, int kpt);
static bool q4_xh_ring(Q4Model& m, CUdeviceptr sel, CUdeviceptr MIXED, int T); static bool q4_xh_wait(Q4Model& m, const Q4MkH& p2); static CUdeviceptr q4_xh_kinds(Q4Model& m);
static bool q4_xc_ahead(Q4Model& m, CUdeviceptr RLG, CUdeviceptr MIXED, int li, int T) {
    Q4Gpu& K = *m.qg; const fm_q4_config& c = m.c; const int E = c.n_exp, nx = li + 1, par = nx & 1;
    if (nx >= K.xca_hi || !K.L[nx].n_xc || !K.xca_w[li]) { K.xca_for = -1; return true; }
    const Q4GLayer& D = K.L[nx]; const bool known = K.xca_for == li; const CUdeviceptr lp = K.xca_lp[par];
    if (!q4_dense_g(m, "q4_dense_ahead", K.xca_w[li], E, c.hidden, MIXED, c.hidden, T, lp, E)) return false;
    XcaPH s{ lp, K.xca_bias + (CUdeviceptr)((size_t)nx * E * 4), known ? RLG : 0, K.xca_lp[li & 1], K.xca_bias + (CUdeviceptr)((size_t)li * E * 4), T, E, K.xc_ahead, c.top_k, K.xca_sel, K.xca_th, 0 };
    if (!q4_launch(m, "q4_xca", K.f_xca, (unsigned)T, 1, 256, &s)) return false;
    XcPH p{ K.xca_sel, T * K.xc_ahead, D.row, E, 0, K.xc_cmap, K.xc_owner, K.xc_stamp, K.xc_ref, K.xc_ctl, K.xc_cnt + 32, K.xc_src, K.xc_len, K.xc_rel13, K.xc_rel2,
            D.t13, D.t2, K.xc_arena, (q4p)K.xc_sb, K.xca_cq[par], 1, 0, K.xca_ctl[par], K.xc_addr };
    if (!(q4_xh_on(m, T) ? q4_xh_assign(m, D, K.xca_sel, T * K.xc_ahead, K.xca_ctl[par], false, K.xca_cq[par], K.xc_cnt + 32, K.xc_ahead) : q4_launch(m, "q4_xcm_ahead", K.f_xcm, 1, 1, 256, &p)) || !q4_xc_send(m, K.xca_ctl[par], K.xca_cq[par], K.xc_ev[1])) return false;
    K.xca_for = nx; return true;
}
// a pass of the writing with these copies: are they on for it?
static bool q4_xca_on(Q4Model& m, int T) {
    CudaApi& a = m.gpu->api; Q4Gpu& K = *m.qg;
    if (K.xca_hi <= 0 || !K.xc || K.xc_ahead <= 0 || T > (q4_tl_exact ? Q4_GR : Q4_TG) || m.c.top_k > K.xc_ahead * 8 || K.prof) return false;
    if (!K.xc_ev[0] && (a.cuEventCreate(&K.xc_ev[0], 2 /* disable timing */) != 0 || a.cuEventCreate(&K.xc_ev[1], 2) != 0)) { K.xc_ev[0] = K.xc_ev[1] = nullptr; K.xc_ahead = 0; return false; }
    if (!K.xca_ev && a.cuEventCreate(&K.xca_ev, 2) != 0) { K.xca_ev = nullptr; K.xc_ahead = 0; return false; }
    return true;
}
#if defined(__APPLE__) && defined(FORMIC_METAL)
// Mac, a small-memory Mac simulated (FORMIC_Q4_SIM_SSD=1, never by default): every expert loaded on demand also pays a real read
// of its bytes from the SSD past the page cache (F_NOCACHE), at a random place of a scratch file of FORMIC_Q4_SIM_SSD_GB (4 by
// default) written once past the cache -- what a Mac pays whose memory cannot keep the package's pages. The blob itself is
// still built from the page cache: same bits, only the time of the read is added (counted in od_build_s).
static uint64_t g_sim_ssd_span = 0;
static int q4_sim_ssd_fd() {
    static int fd = -2;
    if (fd != -2) return fd;
    fd = -1; const char* e = getenv("FORMIC_Q4_SIM_SSD"); if (!e || e[0] != '1') return fd;
    const char* g = getenv("FORMIC_Q4_SIM_SSD_GB"); const uint64_t size = (uint64_t)((g && *g ? atof(g) : 4.0) * 1e9) & ~(uint64_t)((64 << 20) - 1);
    const char* td = getenv("TMPDIR"); const std::string path = std::string(td && *td ? td : "/tmp") + "/formic_sim_ssd_" + std::to_string((long)getpid()) + ".bin";
    const int w = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600); if (w < 0) return fd;
    fcntl(w, F_NOCACHE, 1); std::vector<uint64_t> blk((64 << 20) / 8); uint64_t x = 88172645463325252ull;
    for (auto& v : blk) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
    for (uint64_t o = 0; o < size; o += 64 << 20) if (::pwrite(w, blk.data(), 64 << 20, (off_t)o) != (ssize_t)(64 << 20)) { ::close(w); ::unlink(path.c_str()); return fd; }
    ::fsync(w); ::close(w);
    fd = ::open(path.c_str(), O_RDONLY); ::unlink(path.c_str());      // (gone from the disk when the process ends)
    if (fd >= 0) { fcntl(fd, F_NOCACHE, 1); g_sim_ssd_span = size - (16 << 20); }
    fprintf(stderr, "[q4] SSD simulated: every expert loaded on demand is also read from a %.1f GB scratch file past the page cache\n", size / 1e9);
    return fd;
}
#endif
// tier 3: the experts the routing of layer `row` selected (ids in od_sel, np of them) are in VRAM before their kernels run.
// A miss takes the least recently used slot not needed by this step; its two blobs are built from the FV2 view (page cache)
// by the pool, then uploaded with the templates that point to the slot. Called between two segments of a pass (stream idle).
static bool q4_od_load(Q4Model& m, int row, const Q4Layer& Ly, const Q4GLayer& D, int np, const int32_t* sel = nullptr) {
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_q4_config& c = q4_cfg(m); const int E = c.n_exp; const size_t sb = K.od_s13 + K.od_s2;
    struct Miss { int e, slot; }; std::vector<Miss> miss; const uint64_t tick = ++K.od_tick;
    for (int k = 0; k < np; k++) {
        const int e = (sel ? sel : K.od_sel)[k];
        if (e < 0 || e >= E) { set_err("GPU graph: bad expert id from the routing"); return false; }
        if (q4_tier(K, c, row, e) != 3) continue;
        int32_t& sl = K.od_map[(size_t)row * E + e];
        if (sl >= 0) { if (K.od_slots[sl].tick != tick) K.od_hits++; K.od_slots[sl].tick = tick; continue; }
        int best = -1; uint64_t bt = ~0ull;
        for (int q = 0; q < (int)K.od_slots.size(); q++) if (K.od_slots[q].tick != tick && K.od_slots[q].tick < bt) { bt = K.od_slots[q].tick; best = q; }
        // (Metal: more misses than the staging holds are built and copied in turns -- its copies take the bytes at the call)
        if (best < 0 || (!Q4_METAL && (int)miss.size() >= K.od_stage_n)) { set_err("GPU graph: on-demand expert cache too small for one step"); return false; }
        Q4Gpu::OdSlot& o = K.od_slots[best]; if (o.row >= 0) K.od_map[(size_t)o.row * E + o.e] = -1;
        o.row = row; o.e = e; o.tick = tick; sl = best; miss.push_back({ e, best }); K.od_miss++;
    }
    if (miss.empty()) return true;
    for (size_t b0 = 0; b0 < miss.size(); b0 += (size_t)K.od_stage_n) {
    const size_t nb = std::min(miss.size() - b0, (size_t)K.od_stage_n);
    const double tb0 = now_s();
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (q4_sim_ssd_fd() >= 0) {                              // (simulation only: the SSD read of each missing expert, see q4_sim_ssd_fd)
        const int fd = q4_sim_ssd_fd();
        m.pool->run((int)nb * 2, [&](int i, int) {
            const Miss& q = miss[b0 + i / 2]; const FE8* M = (i & 1) ? Ly.dn[q.e] : Ly.gu[q.e]; const size_t n = q4_blob_bytes(*M);
            uint64_t h = (tick * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(b0 + i + 1) * 0xBF58476D1CE4E5B9ull); h ^= h >> 31; h *= 0x94D049BB133111EBull; h ^= h >> 29;
            std::vector<uint8_t> buf(n); (void)::pread(fd, buf.data(), n, (off_t)((h % g_sim_ssd_span) & ~(uint64_t)16383));
        });
    }
#endif
    m.pool->run((int)nb * 2, [&](int i, int) {
        const Miss& q = miss[b0 + i / 2]; const bool dn = (i & 1) != 0; const FE8* M = dn ? Ly.dn[q.e] : Ly.gu[q.e]; const size_t off = dn ? K.od_s13 : 0;
        q4_blob_write(*M, K.od_stage + (size_t)(i / 2) * sb + off, (uint64_t)K.od_arena + (uint64_t)q.slot * sb + off, K.od_tstage[i]);
    });
    const double tb1 = now_s(); K.od_t_build += tb1 - tb0;
    for (size_t i = 0; i < nb; i++) {
        const Miss& q = miss[b0 + i]; const FE8* A = Ly.gu[q.e]; const FE8* B = Ly.dn[q.e]; const CUdeviceptr dst = K.od_arena + (CUdeviceptr)((size_t)q.slot * sb);
        const size_t na = q4_blob_bytes(*A), nbb = q4_blob_bytes(*B); K.od_up_bytes += (double)(na + nbb);
        if (!G.check(a.cuMemcpyHtoDAsync(dst, K.od_stage + i * sb, na, FM_SCOMP(G)), "expert upload") || !G.check(a.cuMemcpyHtoDAsync(dst + K.od_s13, K.od_stage + i * sb + K.od_s13, nbb, FM_SCOMP(G)), "expert upload")
            || !G.check(a.cuMemcpyHtoDAsync(D.k13 + (CUdeviceptr)((size_t)q.e * sizeof(FKVHost)), &K.od_tstage[2 * i], sizeof(FKVHost), FM_SCOMP(G)), "expert template")
            || !G.check(a.cuMemcpyHtoDAsync(D.k2 + (CUdeviceptr)((size_t)q.e * sizeof(FKVHost)), &K.od_tstage[2 * i + 1], sizeof(FKVHost), FM_SCOMP(G)), "expert template")) { set_err(G.err); return false; }
    }
    K.od_t_enq += now_s() - tb1;
    }
    return true;
}
// job of a matrix placed at fixed width; pad0 tells the kernels its format (0 F1X4, 1 FX8, 2 FX6, 3 F1XV)
static FXJobHost q4_fxjob(const Q4Gpu& K, const FE8& M, CUdeviceptr X, int ldx, CUdeviceptr Y, int ldy) {
    FXJobHost h = fxjob(*M.fvg, M, X, ldx, Y, ldy); h.pad0 = K.fmt.at(&M);
    if (h.pad0 == 3) h.pad1 = K.xv_off.at(&M);            // F1XV: where the escape stream starts in the aux array
    return h;
}
static FXJobHost q4_tmpl(const Q4Gpu& K, const FE8* M, int ldx) { return q4_fxjob(K, *M, 0, ldx, 0, (int)M->m); }

// after the placement: device copies of the small tensors, expert job templates, grids
static bool q4_gpu_upload(Q4Model& m) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    if (c.lin_dv % 32 || c.lin_dv < 64 || c.lin_dk % 32 || c.lin_dk > 128 || c.lin_dk > c.lin_dv || c.lin_dv > 512
        || c.lin_nv % c.lin_nk || c.conv_k < 2 || c.conv_k > 17 || c.head_dim % 32 || c.head_dim > 512 || 512 % c.head_dim || c.n_heads % c.n_kv || c.n_heads / c.n_kv > 16 || (c.n_heads / c.n_kv) * c.head_dim > 4096 || c.rot_dim > 256
        || c.rot_dim > c.head_dim || c.rot_dim > c.idx_hd || c.idx_hd % 32 || c.idx_hd > 512 || c.idx_heads * c.idx_hd > 2048 || c.idx_budget + c.idx_group > 8192 || c.idx_budget % c.idx_group || c.hidden % 32 || c.hidden > 4096
        || c.hc_count > 8 || c.hc_count * 32 > 1024 || c.n_exp > 512 || c.top_k > 64 || c.shared_inter % 8 || c.inter % 8 || c.ple_embed % 8
        || (c.ple_conv_k - 1) * c.ple_dil > 64) { set_err("GPU graph: unsupported Qwen4 geometry"); return false; }
    auto hc = [&](Q4GHC& d, const Q4HC& h) { return q4_upf(G, K, d.norm, h.norm) && (h.inject.empty() || q4_upf(G, K, d.inj, h.inject)); };
    auto layer = [&](Q4GLayer& D, const Q4Layer& Ly, int row) -> bool {
        bool ok = hc(D.hca, Ly.hca) && hc(D.hcm, Ly.hcm) && q4_upf(G, K, D.router, Ly.router) && q4_upf(G, K, D.shared_gate, Ly.shared_gate);
        if (!Ly.attn) ok = ok && q4_upf(G, K, D.in_a, Ly.in_a) && q4_upf(G, K, D.in_b, Ly.in_b) && q4_upf(G, K, D.A_log, Ly.g1.A_log) && q4_upf(G, K, D.dt_bias, Ly.g1.dt_bias)
                              && q4_upf(G, K, D.conv_w, Ly.g1.conv_w) && q4_upf(G, K, D.gnorm_w, Ly.gnorm_w);
        else ok = ok && q4_upf(G, K, D.q_norm, Ly.q_norm) && q4_upf(G, K, D.k_norm, Ly.k_norm) && q4_upf(G, K, D.idx_qk, Ly.idx_qk) && q4_upf(G, K, D.idx_qn, Ly.idx_qn) && q4_upf(G, K, D.idx_kn, Ly.idx_kn);
        if (Ly.ple) ok = ok && q4_upf(G, K, D.ple_key, Ly.ple_key) && q4_upf(G, K, D.ple_value, Ly.ple_value) && q4_upf(G, K, D.ple_nk, Ly.ple_nk) && q4_upf(G, K, D.ple_nq, Ly.ple_nq)
                             && q4_upf(G, K, D.ple_nc, Ly.ple_nc) && q4_upf(G, K, D.ple_conv, Ly.ple_conv);
        if (!ok) return false;
        if (!q4_galloc(G, K.allocs, D.cnt, (size_t)c.n_exp * 4) || !G.check(G.api.cuMemsetD32(D.cnt, 0, c.n_exp), "zero")) return false;
        D.row = row;
        std::vector<FXJobHost> t13(c.n_exp), t2(c.n_exp); std::vector<FKVHost> k13(c.n_exp), k2(c.n_exp); std::vector<int32_t> kind(c.n_exp, 0);
        for (int e = 0; e < c.n_exp; e++) {
            int s13, s2;
            const int tr_ = q4_tier(K, c, row, e);
            if (tr_ == 0 || tr_ == 4) {
                t13[e] = q4_tmpl(K, Ly.gu[e], c.hidden); t2[e] = q4_tmpl(K, Ly.dn[e], c.inter); s13 = t13[e].nseg; s2 = t2[e].nseg;
                if (tr_ == 4) { kind[e] = 2; D.n_fv++; } else { D.n_fx++; if (t13[e].pad0 != 0 || t2[e].pad0 != 0) D.n_fxo++; }
                if ((t13[e].sbk & 7) || (t2[e].sbk & 7) || t13[e].sbk <= 0 || t2[e].sbk <= 0) D.xgt_ok = false;
            }
            else if (tr_ == 5) {                                // cached F1XV: the host copy until q4_xcm gives it a slot
                const size_t key = (size_t)row * c.n_exp + e; t13[e] = q4_xc_at(K.xc_r13[key], K.xc_hsrc[key]); t2[e] = q4_xc_at(K.xc_r2[key], K.xc_hsrc[key]);
                s13 = t13[e].nseg; s2 = t2[e].nseg; kind[e] = 2; D.n_fv++; D.n_xc++;
                if ((t13[e].sbk & 7) || (t2[e].sbk & 7) || t13[e].sbk <= 0 || t2[e].sbk <= 0) D.xgt_ok = false;
            }
            else if (tr_ == 3) { kind[e] = 1; s13 = Ly.gu[e]->fv->nseg > 1 ? (int)Ly.gu[e]->fv->nseg : 1; s2 = Ly.dn[e]->fv->nseg > 1 ? (int)Ly.dn[e]->fv->nseg : 1; D.n_fk++; D.n_od++; }   // templates written at load
            else { k13[e] = K.fkv.at(Ly.gu[e]); k2[e] = K.fkv.at(Ly.dn[e]); kind[e] = 1; s13 = k13[e].nseg; s2 = k2[e].nseg; D.n_fk++; }
            if (e == 0) { D.seg13 = s13; D.seg2 = s2; }
            if (s13 != D.seg13 || s2 != D.seg2) { set_err("GPU graph: experts of a layer with different segmentations"); return false; }
        }
        K.seg13 = std::max(K.seg13, D.seg13); K.seg2 = std::max(K.seg2, D.seg2);
        auto upt = [&](CUdeviceptr& d, const void* src, size_t bytes) { return q4_galloc(G, K.allocs, d, bytes) && G.check(G.api.cuMemcpyHtoD(d, src, bytes), "templates"); };
        if (D.n_xc) { std::vector<int32_t> ids; for (int e = 0; e < c.n_exp; e++) if (q4_tier(K, c, row, e) == 5) ids.push_back(e);
                      if (!upt(D.xc_ids, ids.data(), ids.size() * 4)) { set_err(G.err); return false; } }
        if (!upt(D.t13, t13.data(), t13.size() * sizeof(FXJobHost)) || !upt(D.t2, t2.data(), t2.size() * sizeof(FXJobHost))
            || (D.n_fk && (!upt(D.k13, k13.data(), k13.size() * sizeof(FKVHost)) || !upt(D.k2, k2.data(), k2.size() * sizeof(FKVHost))))
            || ((D.n_fk || D.n_fv) && !upt(D.kind, kind.data(), kind.size() * 4))) { set_err(G.err); return false; }
        auto sg = [](const FE8* M) { return M->fvg->fx_nseg; };
        K.pd_seg = std::max({ K.pd_seg, sg(Ly.hca.down), sg(Ly.hcm.down) }); K.pu_seg = std::max({ K.pu_seg, sg(Ly.hca.up), sg(Ly.hcm.up) });
        if (!Ly.attn) { K.pa_seg = std::max(K.pa_seg, sg(Ly.qkv)); K.pb_seg = std::max(K.pb_seg, sg(Ly.z)); K.po_seg = std::max(K.po_seg, sg(Ly.out)); }
        else { K.pa_seg = std::max(K.pa_seg, sg(Ly.q)); K.pb_seg = std::max(K.pb_seg, sg(Ly.k)); K.pc_seg = std::max(K.pc_seg, sg(Ly.v)); K.po_seg = std::max(K.po_seg, sg(Ly.o)); }
        K.psg_seg = std::max({ K.psg_seg, sg(Ly.sg), sg(Ly.su) }); K.psd_seg = std::max(K.psd_seg, sg(Ly.sd));
        return true;
    };
    K.L.resize(c.n_layers);
    for (int i = 0; i < c.n_layers; i++) if (!layer(K.L[i], m.L[i], i)) return false;
    if (!hc(K.mixer, m.mixer)) return false;
    K.pd_seg = std::max(K.pd_seg, m.mixer.down->fvg->fx_nseg); K.pu_seg = std::max(K.pu_seg, m.mixer.up->fvg->fx_nseg);
    K.ph_seg = m.head->fvg->fx_nseg;
    if (m.mtp_on) {
        if (!layer(K.mtp, m.mtpL, c.n_layers) || !hc(K.mtp_mixer, m.mtp_mixer) || !q4_upf(G, K, K.mtp_ne, m.mtp_ne) || !q4_upf(G, K, K.mtp_nh, m.mtp_nh)) return false;
        K.pd_seg = std::max(K.pd_seg, m.mtp_mixer.down->fvg->fx_nseg); K.pu_seg = std::max(K.pu_seg, m.mtp_mixer.up->fvg->fx_nseg);
        K.pa_seg = std::max(K.pa_seg, m.mtp_fce->fvg->fx_nseg); K.pb_seg = std::max(K.pb_seg, m.mtp_fch->fvg->fx_nseg);
    }
    K.nu13 = (2 * c.inter + 31) / 32 * K.seg13; K.nu2 = (c.hidden + 31) / 32 * K.seg2;
    K.ready = true; G.graph_epoch++;
    return true;
}

// parts: 1 = what a conversation keeps (recurrent states, their copies for a verification, caches), 2 = the buffers of a pass of
// `rows` tokens; 3 = both (an ordinary state)
static bool q4_vm_state(Q4Model& m, Q4State& S);
static bool q4_gstate_alloc(Q4Model& m, Q4State& S, int parts = 3, int rows = Q4_TG) {
    // (m.c, not q4_cfg: a state is often made while its first block is read, and its pass buffers must hold the experts of the writing)
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = m.c; auto* g = new Q4GState(); g->G = &G; S.g = g; auto& o = g->allocs; size_t* ac = &g->dev_bytes;
    const int TG = rows, H = c.hidden, hc = c.hc_count, HC = hc * H, R = c.hc_lowrank, nv = c.lin_nv, VD = nv * c.lin_dv, C = 2 * c.lin_nk * c.lin_dk + VD;
    const int CH = 2 * nv * c.lin_dk + VD;                  // conv history of q4_gdn: the q / k channels once per value head
    const int QD = c.n_heads * c.head_dim, KVD = c.n_kv * c.head_dim, ihd = c.idx_hd, IQD = (c.idx_heads + 1) * ihd, E = c.n_exp, KK = c.top_k, I = c.inter, SI = c.shared_inter;
    const int rd = c.rot_dim, PE = c.ple_embed, SL = (c.ple_conv_k - 1) * c.ple_dil, npair = TG * KK, mctx = S.max_ctx;
    g->tg = (parts & 2) ? TG : 0; g->max_ctx = mctx; g->maxk = std::min(mctx, c.idx_budget + c.idx_group); g->nbmax = (g->maxk + 127) / 128;
    if (S.light && parts == 1) {                             // (a conversation of a group: its recurrent states in blocks of the reserve, q4_vm.inc)
        const size_t a = 256 * 8, one = ((size_t)(c.conv_k - 1) * CH + (size_t)nv * c.lin_dk * c.lin_dv) * 8 + (size_t)Q4_TG * (C + 2 * nv) * 4 + a;
        if (!q4_vm_begin(m, S, one * m.n_gdn + (size_t)std::max(1, SL) * HC * 8 + a)) return false;
    }
    auto F = [&](CUdeviceptr& p, size_t n) { if (S.vm) { p = q4_vm_fixed(S, n * 4); if (p) { if (ac) *ac += n * 4; return true; } } return q4_galloc(G, o, p, n * 4, ac); };
    bool ok = true;
    g->conv.resize(m.n_gdn); g->ssm.resize(m.n_gdn); g->bconv.resize(m.n_gdn); g->bssm.resize(m.n_gdn); g->trx.resize(m.n_gdn); g->tra.resize(m.n_gdn); g->trb.resize(m.n_gdn);
    for (int k = 0; k < m.n_gdn && ok && (parts & 1); k++)
        ok = F(g->conv[k], (size_t)(c.conv_k - 1) * CH) && F(g->ssm[k], (size_t)nv * c.lin_dk * c.lin_dv) && F(g->bconv[k], (size_t)(c.conv_k - 1) * CH) && F(g->bssm[k], (size_t)nv * c.lin_dk * c.lin_dv)
          && F(g->trx[k], (size_t)Q4_TG * C) && F(g->tra[k], (size_t)Q4_TG * nv) && F(g->trb[k], (size_t)Q4_TG * nv);
    const int nq = m.n_qsa + (m.mtp_on ? 1 : 0);
    g->kc.resize(nq); g->vc.resize(nq); g->ik.resize(nq); g->kg.resize(nq);
    if (ok && parts == 1 && S.light) { if (!q4_vm_state(m, S)) return false; }
    else for (int k = 0; k < nq && ok && (parts & 1); k++)
        ok = q4_galloc(G, o, g->kc[k], (size_t)mctx * KVD * 2, ac) && q4_galloc(G, o, g->vc[k], (size_t)mctx * KVD * 2, ac) && q4_galloc(G, o, g->ik[k], (size_t)mctx * ihd * 2, ac)
          && F(g->kg[k], (size_t)(mctx / c.idx_group + 1) * ihd);
    g->auxrec = PE + 4 * rd;
    if (parts & 1) ok = ok && F(g->pconv, (size_t)std::max(1, SL) * HC) && F(g->bpconv, (size_t)std::max(1, SL) * HC);
    if (!(parts & 2)) return ok;
    ok = ok && F(g->X, (size_t)TG * HC) && F(g->AUX, 4 + (size_t)TG * g->auxrec)
      && F(g->HN, (size_t)TG * HC) && F(g->INJ[0], (size_t)TG * hc) && F(g->INJ[1], (size_t)TG * hc) && F(g->MIXED, (size_t)TG * H)
      && F(g->YD, (size_t)TG * R) && F(g->PD, (size_t)K.pd_seg * TG * R) && F(g->SD, (size_t)TG * R) && F(g->YU, (size_t)TG * HC) && F(g->PU, (size_t)K.pu_seg * TG * HC)
      && F(g->YA, (size_t)TG * std::max({ C, 2 * QD, H })) && F(g->PA, (size_t)K.pa_seg * TG * std::max({ C, 2 * QD, H })) && F(g->YB, (size_t)TG * hc * std::max(VD, std::max(KVD, H)))
      && F(g->PB, (size_t)K.pb_seg * TG * hc * std::max(VD, std::max(KVD, H))) && F(g->YC, (size_t)TG * KVD) && F(g->PC, (size_t)K.pc_seg * TG * KVD)
      && F(g->YO, (size_t)TG * H) && F(g->PO, (size_t)K.po_seg * TG * H) && F(g->CORE, (size_t)TG * std::max(VD, QD))
      && F(g->IQ, (size_t)TG * IQD) && F(g->QR, (size_t)TG * QD) && F(g->IQN, (size_t)TG * c.idx_heads * ihd)
      && F(g->ASC, (size_t)TG * c.n_heads * g->maxk) && F(g->APART, (size_t)TG * c.n_heads * g->nbmax * c.head_dim) && F(g->VIS, (size_t)TG * (c.idx_budget + c.idx_group))
      && F(g->NVIS, TG) && F(g->SCG, (size_t)TG * (mctx / c.idx_group + 1))
      && F(g->YSG, (size_t)TG * SI) && F(g->PSG, (size_t)K.psg_seg * TG * SI) && F(g->YSU, (size_t)TG * SI) && F(g->PSU, (size_t)K.psg_seg * TG * SI)
      && F(g->YSD, (size_t)TG * H) && F(g->PSD, (size_t)K.psd_seg * TG * H) && F(g->SA, (size_t)TG * SI) && F(g->SGV, TG) && F(g->RLG, (size_t)TG * E) && F(g->AMV, (size_t)TG * 128) && F(g->AMI, (size_t)TG * 128) && F(g->AMX, TG)
      && F(g->TCV, (size_t)TG * 8192) && F(g->TCI, (size_t)TG * 8192) && F(g->TKV, (size_t)TG * Q4_TOPK_MAX) && F(g->TKI, (size_t)TG * Q4_TOPK_MAX)
      && F(g->SEL, npair) && F(g->GRP, 16 + (size_t)npair * 10) && F(g->WT, npair) && F(g->ORD, npair) && F(g->PE1, (size_t)npair * K.seg13 * 2 * I) && F(g->YE1, (size_t)npair * 2 * I) && F(g->EACT, (size_t)npair * I)
      && F(g->PE2, (size_t)npair * K.seg2 * H) && F(g->YE2, (size_t)npair * H)
      && F(g->KEY, (size_t)TG * HC) && F(g->VAL, (size_t)TG * H) && F(g->GV, (size_t)TG * HC) && F(g->GVN, (size_t)TG * HC)
      && F(g->MIXF, (size_t)TG * H) && F(g->LOGITS, (size_t)TG * c.vocab) && (K.ph_seg <= 1 || F(g->PH, (size_t)K.ph_seg * TG * c.vocab)) && F(g->ARG, TG) && F(g->SBUF, (size_t)TG * (4 + 2 * 4096));
    if (ok && m.mtp_on) ok = F(g->MX, (size_t)TG * HC) && F(g->ME, (size_t)TG * H) && F(g->MSIN, (size_t)TG * HC) && F(g->HNM, (size_t)TG * HC) && F(g->EN, (size_t)TG * H) && F(g->MAUX, (size_t)TG * (4 + g->auxrec));
    if (ok && !Q4_METAL) ok = F(g->GDA, (size_t)TG * 2 * (VD + (size_t)c.lin_nk * c.lin_dk + nv));
    if (ok && Q4_METAL && K.gdn_dsplit > 0) {               // what q4_gdp gives q4_gdr, kept per layer from a verification pass to its commit
        const size_t KD = (size_t)c.lin_nk * c.lin_dk;
        g->tgv.resize(m.n_gdn); g->tgq.resize(m.n_gdn); g->tgk.resize(m.n_gdn); g->tgg.resize(m.n_gdn);
        for (int k = 0; k < m.n_gdn && ok; k++) ok = F(g->tgv[k], (size_t)TG * VD) && F(g->tgq[k], (size_t)TG * KD) && F(g->tgk[k], (size_t)TG * KD) && F(g->tgg[k], (size_t)TG * nv * 2);
        ok = ok && F(g->dgz, (size_t)TG * VD) && F(g->dgo, (size_t)TG * VD) && F(g->dgc, (size_t)TG * VD);
    }
    if (!ok) return false;
    auto pin = [&](size_t bytes) -> void* { void* p = nullptr; if (!ok) return nullptr; if (!G.check(G.api.cuMemAllocHost(&p, std::max<size_t>(bytes, 64)), "pinned host buffer")) { ok = false; set_err(G.err); return nullptr; } g->pinned.push_back(p); return p; };
    g->x_h = (float*)pin((size_t)TG * HC * 4); g->aux_h = (uint8_t*)pin((4 + (size_t)TG * g->auxrec) * 4); g->out_h = (int32_t*)pin((size_t)TG * 4 + 64);
    g->tkv_h = (float*)pin((size_t)TG * Q4_TOPK_MAX * 4); g->tki_h = (int32_t*)pin((size_t)TG * Q4_TOPK_MAX * 4);
    if (m.mtp_on) { g->me_h = (float*)pin((size_t)TG * H * 4); g->maux_h = (uint8_t*)pin((size_t)TG * (4 + g->auxrec) * 4); }
    return ok;
}
// The room lent by the context. The caches of the keys and values of a state are allocated for its whole context, and the
// entries past the text read so far hold nothing: until the text gets there, they are slots of the expert pool. A write of
// entries (a pass, a block, a fork, a parked state coming back) first takes back the slots in its way (q4_kv_need); a write
// at an earlier position (another conversation) makes every entry after it void, and that room is lent again. One state
// lends (the first one). Nothing changes in the results: the pool only decides what is copied over the bus. RTX 3060, context
// of 131 072 positions: 979 slots for a long text, 2 780 for a short one. FORMIC_Q4_KV_LEND=0: off.
static bool q4_xc_mark(Q4Model& m, int s0, int s1, uint32_t st, int live); static bool q4_xc_carve_take(Q4Model& m, Q4GState& g, bool reading = true);
static bool q4_kv_need(Q4Model& m, Q4State& S, int upto) {
    if (S.vm) return q4_vm_need(m, S, upto);
    Q4Gpu& K = *m.qg; if (!K.xc || !S.g || K.xc_lender != S.g) return true;
    const int front = (upto + 256 + 2047) / 2048 * 2048;                        // (256: the drafts of a pass, the MTP entries)
    if (front <= K.lend_front && front + 4096 > K.lend_front) return true;
    const int act = K.xc_live - K.xc_n, k = (int)(std::partition_point(K.lend_pos.begin(), K.lend_pos.end(), [&](int p) { return p >= front; }) - K.lend_pos.begin());
    K.lend_front = front;
    if (k == act) return true;
    if (!q4_xc_mark(m, K.xc_n + std::min(k, act), K.xc_n + std::max(k, act), 0u, K.xc_n + k)) return false;
    K.xc_live = K.xc_n + k; return true;
}
static bool q4_kv_lend(Q4Model& m, Q4State& S) {
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; Q4GState& g = *S.g; const fm_q4_config& c = m.c; const size_t sb = K.xc_sb;
    static const bool on = q4_env_int("FORMIC_Q4_KV_LEND", 1) != 0;
    if (!on || !K.xc || !K.f_xci || K.xc_lender || g.stream || g.max_ctx < 16384 || K.xc_cap <= K.xc_n) return true;
    std::vector<std::pair<int, uint64_t>> v;
    const auto add = [&](CUdeviceptr base, size_t per) {                        // per: bytes of a position; whole slots, from the end
        const uint64_t lo = (uint64_t)base, hi = lo + (uint64_t)g.max_ctx * per;
        for (uint64_t e = hi & ~(uint64_t)255; e >= lo + sb; ) { e = (e - sb) & ~(uint64_t)255; if (e < lo) break; v.push_back({ (int)((e - lo) / per), e }); }
    };
    for (size_t k = 0; k < g.kc.size(); k++) { add(g.kc[k], (size_t)c.n_kv * c.head_dim * 2); add(g.vc[k], (size_t)c.n_kv * c.head_dim * 2); add(g.ik[k], (size_t)c.idx_hd * 2); }
    std::stable_sort(v.begin(), v.end(), [](const std::pair<int, uint64_t>& a, const std::pair<int, uint64_t>& b) { return a.first > b.first; });
    if ((int)v.size() > K.xc_cap - K.xc_n) v.resize((size_t)(K.xc_cap - K.xc_n));
    if (v.empty()) return true;
    std::vector<uint64_t> ad(v.size()); K.lend_pos.resize(v.size());
    for (size_t i = 0; i < v.size(); i++) { K.lend_pos[i] = v[i].first; ad[i] = v[i].second; }
    if (!G.check(G.api.cuMemcpyHtoD(K.xc_addr + (CUdeviceptr)((size_t)K.xc_n * 8), ad.data(), ad.size() * 8), "expert cache tables")) { set_err(G.err); return false; }
    K.xc_lender = &g; g.lend_k = &K; K.xc_live = K.xc_n; K.lend_front = 1 << 30;
    return true;
}
static void q4_kv_unlend(Q4GState& g) {                              // the state is freed: its slots leave the pool first
    Q4Gpu& K = *g.lend_k; const int n = K.xc_live - K.xc_n; CudaApi& a = g.G->api; g.lend_k = nullptr; K.xc_lender = nullptr; K.lend_pos.clear();
    a.cuStreamSynchronize(FM_SCOMP(*g.G));
    if (n > 0) {
        std::vector<int32_t> ow((size_t)n); a.cuMemcpyDtoH(ow.data(), K.xc_owner + (CUdeviceptr)((size_t)K.xc_n * 4), (size_t)n * 4);
        for (int32_t o : ow) if (o >= 0) a.cuMemsetD32(K.xc_cmap + (CUdeviceptr)((size_t)o * 4), 0xffffffffu, 1);
        a.cuMemsetD32(K.xc_owner + (CUdeviceptr)((size_t)K.xc_n * 4), 0xffffffffu, (size_t)n); a.cuMemsetD32(K.xc_stamp + (CUdeviceptr)((size_t)K.xc_n * 4), 0, (size_t)n);
    }
    a.cuMemsetD32(K.xc_ctl + 12, (unsigned)K.xc_n, 1); K.xc_live = K.xc_n;
}
static bool q4_gstate_zero(Q4Model& m, Q4State& S) {                // recurrent states and histories to zero (the caches are written before they are read)
    Q4GState& g = *S.g; GpuBackend& G = *m.gpu; const fm_q4_config& c = m.c; const size_t C = 2 * (size_t)c.lin_nk * c.lin_dk + (size_t)c.lin_nv * c.lin_dv;
    // on the stream of the passes, and waited for: cuMemsetD32 returns before the card has written (its own stream), and a conversation closed
    // at once gave back memory still being written (CUDA error 700 at the first request after a load, RTX 3060 under Windows, 2026-12-26)
    const auto z = [&](CUdeviceptr p, unsigned v, size_t n) { return G.api.cuMemsetD32Async(p, v, n, FM_SCOMP(G)); };
    bool ok = true;
    for (int k = 0; k < m.n_gdn && ok; k++) ok = G.check(z(g.conv[k], 0, (size_t)(c.conv_k - 1) * (2 * c.lin_nv * c.lin_dk + c.lin_nv * c.lin_dv)), "zero") && G.check(z(g.ssm[k], 0, (size_t)c.lin_nv * c.lin_dk * c.lin_dv), "zero");
    ok = ok && G.check(z(g.pconv, 0, (size_t)std::max(1, (c.ple_conv_k - 1) * c.ple_dil) * c.hc_count * c.hidden), "zero");
    ok = ok && G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "zero");
    if (!ok) set_err(G.err);
    g.pend = 0; g.last_T = 0; g.mtp_row = 0; g.df_done = g.df_from = 0; g.df_stale = 0;
    return ok;
}
static void q4_gstate_reset(Q4Model& m, Q4State& S) { if (S.g && m.gpu) { m.gpu->api.cuStreamSynchronize(FM_SCOMP(*m.gpu)); q4_gstate_zero(m, S); } }

// ---- products with device inputs / outputs: one launch per kind of fixed-width view for the jobs of a stage (T <= 8 tokens);
// the segment reduction is left to the consumer (red[j]: partials of job j, or its reduced rows when it has one segment)
struct QJ { const FE8* M; CUdeviceptr X; int ldx; CUdeviceptr Y; CUdeviceptr P; };
static bool q4_lin(Q4Model& m, const char* lab, const QJ* jobs, int nj, int T, QRedH* red) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; Q4PScope ps(G, K, lab);
    if (q4_tl_exact && T > 8 && T != 16 && T <= 32) T = T < 16 ? 16 : 32;       // (the rows past the group's are never read)
    const bool wide = T == 16 || T == 32 || T == 64; const int wi = T == 64 ? 2 : T == 32 ? 1 : 0;
    if (T < 1 || (T > 8 && !wide) || nj > 6) { set_err("q4_lin: 1 .. 8, 16, 32 or 64 tokens, at most 6 products"); return false; }
    const bool tc = wide && K.read_tc && !q4_tl_exact;    // wide launches belong to the block reading: on the Tensor Cores when asked (never a group pass)
    double dup_s = 0; int nl = 0; const bool skip = q4_skip(lab);
    for (int fmt = 0; fmt < 3; fmt++) {
        // Metal: the FX6 / FX8 products of a pass of 2 tokens by the kernels of 3 (the third row is whatever the buffers hold and
        // is never read): on an Apple M5 Max q4_fw6_t2 takes 7.0 ms per pass where q4_fw6_t3 takes 5.4 and q4_fw6_t1 5.5 (and
        // fw8_t2 1.7 against 1.2). Same operations on the two rows: same bits. FORMIC_Q4_T2AS3=0: the kernels of 2.
        const int T0 = T; const int T = (Q4_METAL && T0 == 2 && fmt != 0 && K.t2as3) ? 3 : T0;
        FXLaunchHost L{}; uint64_t units = 0;
        for (int j = 0; j < nj; j++) {
            const FE8& M = *jobs[j].M; const auto it = K.fmt.find(&M);
            if (it == K.fmt.end() || !M.fvg) { set_err("q4_lin: " + M.name + " is not resident at fixed width"); return false; }
            if (it->second != fmt) continue;
            FXJobHost h = q4_fxjob(K, M, jobs[j].X, jobs[j].ldx, jobs[j].Y, (int)M.m);
            h.nunits = ((h.m + 31) / 32) * h.nseg; h.P = h.nseg > 1 ? jobs[j].P : 0; units += h.nunits;
            red[j] = QRedH{ h.nseg > 1 ? (q4p)jobs[j].P : 0ull, (q4p)jobs[j].Y, h.nseg, h.m, h.m, T };
            L.job[L.njobs++] = h;
        }
        if (!L.njobs) continue;
        // fw / fw8 / fw6: every warp of an occupancy-sized grid strides over the units; fx8: blocks assigned per job (measured
        // faster at T = 1 on the RTX 2050; FORMIC_Q4_FW8 = 0 / 1 forces one or the other)
        const bool use_fw = wide ? true : fmt == 1 ? ((K.fw8_mode >= 0 ? K.fw8_mode != 0 : T > 1) && G.fw8[T]) : true;
        const bool wx = wide && !tc && K.wx_ok(wi);           // S5: exact, inputs shared by a thread block of 8 tiles x one segment
        CUfunction f = wx ? K.f_wx[fmt][wi - 1] : wide ? (tc ? K.f_widec[fmt][wi] : wi < 2 ? K.f_wide[fmt][wi] : nullptr) : fmt == 0 ? (K.qfw[T] ? K.qfw[T] : G.fw[0][T]) : fmt == 2 ? K.f_fw6[T] : use_fw ? (K.qfw8[T] ? K.qfw8[T] : G.fw8[T]) : G.fx8[T];
        int blocks = 0, bdim = 256;
        if (wx) {
            for (int k = 0; k < L.njobs; k++) blocks += ((L.job[k].m + 255) / 256) * L.job[k].nseg;
        } else if (use_fw) {
            const int occ = wide ? (tc ? K.widec_occ[fmt][wi] : K.wide_occ[fmt][wi < 2 ? wi : 0]) : fmt == 0 ? G.fw_occ[0][T] : fmt == 2 ? K.fw6_occ[T] : G.fw8_occ[T];
            const int lw = K.lwT(T); bdim = 32 * lw;           // the same warps in thinner blocks: the small products spread over more multiprocessors
            blocks = (int)std::min<uint64_t>((uint64_t)std::max(1, G.sms) * std::max(1, occ) * (8 / lw), (units + lw - 1) / lw);
            for (int k = 0; k < L.njobs; k++) { L.job[k].upw = 1; L.job[k].block0 = 0; }
        } else {
            const uint64_t target = (uint64_t)std::max(1, G.sms) * K.lin_target; const int upw = (int)std::max<uint64_t>(1, units / (target * 8));
            for (int k = 0; k < L.njobs; k++) { L.job[k].upw = upw; L.job[k].block0 = blocks; blocks += (L.job[k].nunits + 8 * upw - 1) / (8 * upw); }
        }
        void* args[] = { &L };
        if (skip) continue;
        if (q4_prewarm(lab)) {
            static CUdeviceptr scr = 0, scr2 = 0; const size_t cap = (size_t)512 << 20; static const bool ctl = q4_env_int("FORMIC_Q4_PREWARM_CTL", 0) != 0;
            if (!scr) { G.api.cuMemAlloc(&scr, cap); G.api.cuMemAlloc(&scr2, cap); }
            for (int k = 0; k < L.njobs; k++) {
                const size_t bytes = std::min(cap, (size_t)((L.job[k].m + 31) / 32) * L.job[k].npairs * (fmt == 0 ? 9 : fmt == 2 ? 13 : 18) * 32 * 4);
                G.api.cuMemcpyDtoDAsync(scr, ctl ? scr2 : (CUdeviceptr)L.job[k].data, bytes, FM_SCOMP(G));
            }
        }
        if (!f || !G.check(G.launch(f, blocks, 1, 1, bdim, 1, 1, 0, FM_SCOMP(G), args), lab)) { set_err(f ? G.err : std::string("q4_lin: kernel missing")); return false; }
        G.n_launch++; nl++;
        // (FORMIC_Q4_TWICE_FLUSH = 1: 256 MB copied between scratch buffers before each repeat, so that it finds nothing in the
        // caches; = 2: the copies alone, without the repeats -- their cost)
        for (int r = q4_twice(lab); r > 0; r--) {
            static const int fl = q4_env_int("FORMIC_Q4_TWICE_FLUSH", 0); static CUdeviceptr fa = 0, fb = 0;
            if (fl) { if (!fa) { G.api.cuMemAlloc(&fa, (size_t)256 << 20); G.api.cuMemAlloc(&fb, (size_t)256 << 20); }
                      G.api.cuMemcpyDtoDAsync(fa, fb, (size_t)256 << 20, FM_SCOMP(G)); }
            if (fl != 2) G.launch(f, blocks, 1, 1, bdim, 1, 1, 0, FM_SCOMP(G), args);
        }
        if (q4_dup_on(K)) { G.api.cuStreamSynchronize(FM_SCOMP(G)); const double t0 = now_s(); G.launch(f, blocks, 1, 1, bdim, 1, 1, 0, FM_SCOMP(G), args); G.api.cuStreamSynchronize(FM_SCOMP(G)); dup_s += now_s() - t0; }
    }
    if (q4_dup_on(K) && nl) { const std::string l2 = std::string(K.tag) + lab + "~2"; K.prof_ms[l2] += 1e3 * dup_s; K.prof_n[l2] += nl; }
    return true;
}
static bool q4_dense_blas(Q4Model& m, const char* lab, CUdeviceptr W, int rows, int n, CUdeviceptr X, int ldx, int T, CUdeviceptr Y);
static bool q4_dense_g(Q4Model& m, const char* lab, CUdeviceptr W, int rows, int n, CUdeviceptr X, int ldx, int T, CUdeviceptr Y, int ldy) {
    // the block reading with cuBLAS: these fp32 matrices (router, indexer, PLE) as a GEMM on the bf16 Tensor Cores (their
    // values and the inputs are bf16 values: exact products), the output rounded as below. RTX 3060, 8K: 1.9 s of 14.5 here
    if (T >= 8 && ldy == rows && q4_dense_blas(m, lab, W, rows, n, X, ldx, T, Y)) return true;
    DensePH4 p{ W, rows, n, X, ldx, T, Y, ldy };
    const int w = m.qg->lwT(T);
    const unsigned blocks = (unsigned)std::min<uint64_t>(((uint64_t)rows * T + w - 1) / w, (uint64_t)std::max(1, m.gpu->sms) * m.qg->dense_mult * (8 / w));
    return q4_launch(m, lab, m.qg->f_dense, blocks, 1, 32 * w, &p);
}

// how the output of the previous block reaches the streams: folded into the next q4_hcn (or flushed by q4_flush)
struct Q4Inj { int mode = 0; QRedH o{}; Q4MkH dn{}; QRedH sh{}; CUdeviceptr injw = 0; };
// q4_hcn on rows [0, T) of X: [injection of `prev`] + norms -> HN (+ injection weights -> INJ if iw). norms = false: injection only
static bool q4_hcn_g(Q4Model& m, Q4GState& g, const Q4Inj& prev, CUdeviceptr X, int T, CUdeviceptr nw, CUdeviceptr iw, CUdeviceptr INJ, bool norms = true) {
    const fm_q4_config& c = q4_cfg(m); HcnPH a{};
    a.X = X; a.injw = prev.injw; a.mode = prev.mode; a.o = prev.o; a.dn = prev.dn; a.wt = g.WT; a.ord = g.ORD; a.sh = prev.sh; a.sgv = g.SGV;
    a.nw = nw; a.HN = norms ? g.HN : 0; a.iw = iw; a.INJ = INJ; a.H = c.hidden; a.hc = c.hc_count; a.eps = c.eps;
    if (prev.mode && !q4_launch(m, "q4_hci", m.qg->f_hci, T, (unsigned)((c.hidden + 127) / 128), 128, &a)) return false;
    if (!norms) return true;
    return q4_launch(m, "q4_hcn", m.qg->f_hcn, T, 1, 1024, &a);
}
// the second half of the hyper-connection can run fused (q4_hcu): FX8 `up`, whole 64-column pairs, at most 16 warps per quad
static bool q4_hc_fused(const Q4Model& m, const Q4HC& h) {
    const Q4Gpu& K = *m.qg; const FVGpu* U = h.up->fvg;
    return K.fuse_hcu && U && U->fx && K.fmt.at(h.up) == 1 && m.c.hc_lowrank <= 256 && U->fx_sbk % 8 == 0 && m.c.hc_count * std::max(1, U->fx_nseg) <= 16;
}
// one hyper-connection after q4_hcn: HN -> MIXED rows [0, T); iw / INJ: the injection weights to compute here (fused path only)
static bool q4_hc_g(Q4Model& m, Q4GState& g, const Q4HC& h, int T, CUdeviceptr MIXED, CUdeviceptr iw = 0, CUdeviceptr INJ = 0) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, hc = c.hc_count, HC = hc * H, R = c.hc_lowrank;
    QJ jd{ h.down, g.HN, HC, g.YD, g.PD }; QRedH rd;
    if (!q4_lin(m, "lin_hc_down", &jd, 1, T, &rd)) return false;
    if (q4_hc_fused(m, h)) {
        HcuPH u{}; u.up = q4_fxjob(K, *h.up, 0, 256, 0, HC); u.d = rd; u.HN = g.HN; u.mixed = MIXED; u.H = H; u.hc = hc; u.R = R; u.iw = iw; u.INJ = INJ;
        if (K.hcu_split > 0 && T >= K.hcu_split && rd.nseg > 1) {   // the segments of `down` reduced (and activated) once, not by every quad block
            HcsPH s{ rd, g.SD, R, hc };
            if (!q4_launch(m, "q4_hcs", K.f_hcs, T, (unsigned)((R + 63) / 64), 64, &s)) return false;
            u.S = g.SD;
        }
        (void)G;
        for (int t0 = 0; t0 < T; t0 += Q4_TG) {
            const int Tn = std::min(Q4_TG, T - t0); HcuPH v = u; const CUdeviceptr r = (CUdeviceptr)t0;
            if (t0) { v.d.P = rd.P ? rd.P + r * rd.m * 4 : 0; v.d.Y = rd.Y + r * rd.ldy * 4; v.HN = u.HN + r * HC * 4; v.mixed = u.mixed + r * H * 4; if (u.INJ) v.INJ = u.INJ + r * hc * 4; if (u.S) v.S = u.S + r * R * 4; }
            if (!q4_launch(m, "q4_hcu", K.f_hcu[Tn], (unsigned)(H / 32 + (iw ? hc : 0)), 1, 32 * hc * std::max(1, u.up.nseg), &v)) return false;
        }
        return true;
    }
    if (iw) { set_err("q4_hc_g: the injection weights belong to q4_hcn on the generic path"); return false; }
    HcsPH s{ rd, g.SD, R, hc };
    if (!q4_launch(m, "q4_hcs", K.f_hcs, T, 1, 256, &s)) return false;
    QJ ju{ h.up, g.SD, R, g.YU, g.PU }; QRedH ru;
    if (!q4_lin(m, "lin_hc_up", &ju, 1, T, &ru)) return false;
    MixPH x{ ru, g.HN, MIXED, H, hc };
    return q4_launch(m, "q4_mix", K.f_mix, T, 1, 1024, &x);
}
// q4_hcn + hyper-connection of a sublayer: the injection weights go to the fused q4_hcu when it runs, else to q4_hcn
static bool q4_hcx(Q4Model& m, Q4GState& g, const Q4Inj& prev, CUdeviceptr X, int T, CUdeviceptr nw, CUdeviceptr iw, CUdeviceptr INJ, const Q4HC& h, CUdeviceptr MIXED) {
    if (q4_skip("inj_dots")) iw = 0;                        // measurement aid: no injection weights (the results are then wrong)
    const bool fz = iw && q4_hc_fused(m, h);
    return q4_hcn_g(m, g, prev, X, T, nw, fz ? 0 : iw, INJ) && q4_hc_g(m, g, h, T, MIXED, fz ? iw : 0, fz ? INJ : 0);
}
// MoE of rows [0, T) of MIXED (routing on the device); the combination is left to the next q4_hcn (out)
// part a: shared expert gate / up products and the routing (selection, weights, shared activation); od: the selection also
// goes to the host (experts loaded on demand)
static bool q4_moe_a(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, CUdeviceptr MIXED, int T) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, KK = c.top_k, SI = c.shared_inter;
    QJ js[2] = { { Ly.sg, MIXED, H, g.YSG, g.PSG }, { Ly.su, MIXED, H, g.YSU, g.PSU } }; QRedH rs[2];
    if (!q4_lin(m, "lin_shared_gu", js, 2, T, rs)) return false;
    // the router logits by the dense kernel, one warp per (expert, token) over the whole card; q4_route selects
    if (!q4_dense_g(m, "q4_dense_route", D.router, c.n_exp, H, MIXED, H, T, g.RLG, c.n_exp)) return false;
    RoutePH4 r{ g.RLG, MIXED, H, H, c.n_exp, KK, g.SEL, g.WT, g.ORD, D.cnt, D.shared_gate, g.SGV, rs[0], rs[1], g.SA, SI, K.route_p, K.route_kmin };
    if (!q4_launch(m, "q4_route", K.f_route, T, 1, 512, &r)) return false;
    if (D.n_od && !G.check(G.api.cuMemcpyDtoHAsync(K.od_sel, g.SEL, (size_t)T * KK * 4, FM_SCOMP(G)), "routing download")) { set_err(G.err); return false; }
    return true;
}
// part b: the routed experts (fixed-width pairs by q4_fwm, FV2 pairs by q4_fkm: both write the same Y / P of the pair), the
// shared expert's down product; the combination is left to the next q4_hcn (out)
static bool q4_moe_b(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, CUdeviceptr MIXED, int T, Q4Inj& out, CUdeviceptr injw) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, KK = c.top_k, I = c.inter, SI = c.shared_inter, np = T * KK;
    const int nu13 = (2 * I + 31) / 32 * D.seg13, nu2 = (H + 31) / 32 * D.seg2; const CUdeviceptr P1 = D.seg13 > 1 ? g.PE1 : 0, P2 = D.seg2 > 1 ? g.PE2 : 0;
    const bool xh = D.n_xc && D.n_fv && q4_xh_on(m, T);       // the processor computes a part of the missing experts
    const CUdeviceptr kinds = xh ? q4_xh_kinds(m) : (D.n_fk || D.n_fv) ? D.kind : 0;
    QJ jd{ Ly.sd, g.SA, SI, g.YSD, g.PSD }; QRedH rsd; bool sd_done = false;
    if (D.n_xc && q4_xca_on(m, T)) {
        // cached experts, a pass of the writing: the missing ones are copied on the copy stream (behind those of this layer copied
        // ahead of time, if any); meanwhile the card estimates the next layer's experts and computes the shared one
        XcPH x{ g.SEL, np, D.row, c.n_exp, 0, K.xc_cmap, K.xc_owner, K.xc_stamp, K.xc_ref, K.xc_ctl, K.xc_cnt, K.xc_src, K.xc_len, K.xc_rel13, K.xc_rel2,
                D.t13, D.t2, K.xc_arena, (q4p)K.xc_sb, K.xc_cq, 1, 0, K.xca_ctl[2], K.xc_addr };
        if (xh ? !q4_xh_assign(m, D, g.SEL, np, K.xca_ctl[2], true, K.xc_cq, K.xc_cnt, 0) || !q4_xh_ring(m, g.SEL, MIXED, T) : !q4_launch(m, "q4_xcm", K.f_xcm, 1, 1, 256, &x)) return false;
        if (!q4_xc_send(m, K.xca_ctl[2], K.xc_cq, K.xca_ev)) return false;
        if (!q4_xc_ahead(m, g.RLG, MIXED, (int)(&Ly - m.L.data()), T) || !q4_lin(m, "lin_shared_down", &jd, 1, T, &rsd)) return false;
        sd_done = true;
        if (!G.check(G.api.cuStreamWaitEvent(FM_SCOMP(G), K.xca_ev, 0), "event")) { set_err(G.err); return false; }
    } else if (xh) {
        XccPH q{ K.xc_ctl, K.xc_cq };
        if (!q4_xh_assign(m, D, g.SEL, np, 0, true, K.xc_cq, K.xc_cnt, 0) || !q4_xh_ring(m, g.SEL, MIXED, T) || !q4_launch(m, "q4_xcc", K.f_xcc, (unsigned)std::max(1, G.sms * 4), 1, 256, &q)) return false;
    } else if (D.n_xc && !q4_xc_run(m, D, g.SEL, np)) return false;   // cached experts: in VRAM (or read from the host) before they run
    // several tokens: the F1X4 / F1XV pairs grouped by expert (one decode for the tokens of an expert), the others as below
    const bool grp = K.dec_group > 0 && T >= K.dec_group && (D.n_fx || D.n_fv) && g.GRP;
    Q4MkH p1{ D.t13, g.SEL, np, KK, MIXED, H, 0, g.YE1, 2 * I, nu13, P1, D.seg13 * 2 * I, kinds, D.seg13, grp ? 1 : 0 };
    const int w = K.ewT(T); const uint64_t gmax = K.fwm_gridT(T, G.sms) * (8 / w);
    const unsigned gg1 = (unsigned)std::min<uint64_t>(((uint64_t)np * nu13 + w - 1) / w, gmax);
    Q4MkGH ga1{ p1, g.GRP };
    if (grp) {
        Q4GrpPH gp{ g.SEL, kinds, D.t13, g.GRP, np, c.n_exp, 8, 0 };
        if (!q4_launch(m, "q4_grp", K.f_grp, 1, 1, 256, &gp)) return false;
        if (D.n_fx && (!q4_launch(m, "q4_fwg_gu", K.f_fwg, gg1, 1, 32 * w, &ga1) || !q4_launch(m, "q4_fwm_gu", K.f_fwm, gg1, 1, 32 * w, &p1))) return false;
        if (D.n_fv && !q4_launch(m, "q4_fvg_gu", K.f_fvg, gg1, 1, 32 * w, &ga1)) return false;
    } else {
        if (D.n_fx && !q4_launch(m, "q4_fwm_gu", K.f_fwm, gg1, 1, 32 * w, &p1)) return false;
        if (D.n_fv && !q4_launch(m, "q4_fvm_gu", K.f_fvm, gg1, 1, 32 * w, &p1)) return false;
    }
    if (D.n_fk) {
        const int bpj = ((2 * I + 31) / 32 + 31) / 32; MkKH k1{ D.k13, D.kind, g.SEL, np, KK, MIXED, H, 0, g.YE1, 2 * I, bpj, P1, D.seg13 * 2 * I, G.dErr };
        if (!q4_launch(m, "q4_fkm_gu", K.f_fkm, (unsigned)(np * bpj), 1, 1024, &k1)) return false;
    }
    if (!sd_done && !q4_lin(m, "lin_shared_down", &jd, 1, T, &rsd)) return false;
    EactPH ea{ p1, g.EACT, I };
    { Q4PScope ps(G, K, "q4_eact"); void* args[] = { &ea };
      if (!G.check(G.launch(K.f_eact, (unsigned)((I + 255) / 256), (unsigned)np, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_eact")) { set_err(G.err); return false; } G.n_launch++; }
    Q4MkH p2{ D.t2, g.SEL, np, KK, g.EACT, I, 1, g.YE2, H, nu2, P2, D.seg2 * H, kinds, D.seg2, grp ? 1 : 0 };
    const unsigned gg2 = (unsigned)std::min<uint64_t>(((uint64_t)np * nu2 + w - 1) / w, gmax);
    Q4MkGH ga2{ p2, g.GRP };
    if (grp) {
        if (D.n_fx && (!q4_launch(m, "q4_fwg_down", K.f_fwg, gg2, 1, 32 * w, &ga2) || !q4_launch(m, "q4_fwm_down", K.f_fwm, gg2, 1, 32 * w, &p2))) return false;
        if (D.n_fv && !q4_launch(m, "q4_fvg_down", K.f_fvg, gg2, 1, 32 * w, &ga2)) return false;
    } else {
        if (D.n_fx && !q4_launch(m, "q4_fwm_down", K.f_fwm, gg2, 1, 32 * w, &p2)) return false;
        if (D.n_fv && !q4_launch(m, "q4_fvm_down", K.f_fvm, gg2, 1, 32 * w, &p2)) return false;
    }
    if (D.n_fk) {
        const int bpj = ((H + 31) / 32 + 31) / 32; MkKH k2{ D.k2, D.kind, g.SEL, np, KK, g.EACT, I, 1, g.YE2, H, bpj, P2, D.seg2 * H, G.dErr };
        if (!q4_launch(m, "q4_fkm_down", K.f_fkm, (unsigned)(np * bpj), 1, 1024, &k2)) return false;
    }
    if (xh && !q4_xh_wait(m, p2)) return false;
    out = Q4Inj{}; out.mode = 2; out.dn = p2; out.sh = rsd; out.injw = injw;
    return true;
}
static bool q4_moe_g(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, CUdeviceptr MIXED, int T, Q4Inj& out, CUdeviceptr injw) {
    return q4_moe_a(m, g, Ly, D, MIXED, T) && q4_moe_b(m, g, Ly, D, MIXED, T, out, injw);
}
// QSA attention of rows [0, T) of MIXED (they become the entries pos .. of the KV state `slot`); outputs for the rows
// [t_out, T) only -> CORE rows [0, T - t_out), then o_proj -> red (rows relative to t_out). aux: the pass inputs (position,
// rope records). beyond: a query of the pass has more complete groups than the indexer budget.
// the attention itself, once q / k / v (rq, rkv) and the indexer projections (g.IQ) of the rows are there: caches written, visible
// set, scores, values -> g.CORE rows (To of them). Shared by the pass (q4_qsa_g) and by the block reading (q4_gblock_layer).
// qr / vis / nvis (q4_atc of the block reading): where the queries and the visible lists of these rows go, and no attention here
static bool q4_mt_qsa(Q4Model& m, Q4GState& g, const Q4GLayer& D, int slot, int T, int t_out, CUdeviceptr aux, bool beyond, const QRedH& rq, const QRedH* rkv);
static bool q4_mt_gdn(Q4Model& m, Q4GState& g, int k, GdnPH& p, int mode); static bool q4_mt_ple(Q4Model& m, Q4GState& g, PleBPH& b);
static bool q4_qsa_core(Q4Model& m, Q4GState& g, const Q4GLayer& D, int slot, int T, int t_out, CUdeviceptr aux, bool beyond, const QRedH& rq, const QRedH* rkv,
                        CUdeviceptr qr = 0, CUdeviceptr vis = 0, CUdeviceptr nvis = 0, bool nosel = false, int ldc = 0) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    const int nh = c.n_heads, nkv = c.n_kv, hd = c.head_dim, QD = nh * hd, ihd = c.idx_hd, IQD = (c.idx_heads + 1) * ihd, To = T - t_out;
    if (g.mt) return q4_mt_qsa(m, g, D, slot, T, t_out, aux, beyond, rq, rkv);
    QprepPH p{}; p.q = rq; p.k = rkv[0]; p.v = rkv[1]; p.IQ = g.IQ; p.ldiq = IQD; p.qn = D.q_norm; p.kn = D.k_norm; p.iqn = D.idx_qn; p.ikn = D.idx_kn;
    p.rope = aux + 16 + (CUdeviceptr)((size_t)c.ple_embed * 4); p.ldr = g.auxrec;
    p.Qr = qr ? qr : g.QR; p.Iqn = g.IQN; p.kc = g.kc[slot]; p.vc = g.vc[slot]; p.ik = g.ik[slot]; p.kg = g.kg[slot]; p.pos = aux;
    p.T = T; p.nh = nh; p.nkv = nkv; p.hd = hd; p.rd = c.rot_dim; p.ih = c.idx_heads; p.ihd = ihd; p.G = c.idx_group; p.t_out = t_out; p.eps = c.eps; p.ldc = ldc;
    { Q4PScope ps(G, K, "q4_qprep"); void* args[] = { &p };
      if (!G.check(G.launch(K.f_qprep, (unsigned)T, (unsigned)(nh + nkv + c.idx_heads + 1), 1, 32, 1, 1, 0, FM_SCOMP(G), args), "q4_qprep")) { set_err(G.err); return false; } G.n_launch++; }
    if (To <= 0) return true;
    const int ldvis = c.idx_budget + c.idx_group;
    if (beyond && !nosel) {
        QselPH s{ g.IQN, g.kg[slot], aux, t_out, c.idx_heads, ihd, c.idx_group, c.idx_budget / c.idx_group, g.SCG, g.max_ctx / c.idx_group + 1, vis ? vis : g.VIS, nvis ? nvis : g.NVIS, ldvis };
        const int cgc = std::min(g.max_ctx / c.idx_group + 1, std::max(1, g.cg_cap));
        if (!q4_launch(m, "q4_qsc", K.f_qsc, To, (unsigned)((cgc + 31) / 32), 1024, &s) || !q4_launch(m, "q4_qsel", K.f_qsel, To, 1, 1024, &s)) return false;
    }
    if (qr) return true;
    AttnPH4 a{}; a.Qr = g.QR; a.q = rq; a.kc = g.kc[slot]; a.vc = g.vc[slot]; a.vis = beyond ? g.VIS : 0; a.nvis = beyond ? g.NVIS : 0; a.ldvis = ldvis; a.pos = aux;
    a.t_out = t_out; a.nh = nh; a.nkv = nkv; a.hd = hd; a.maxk = g.maxk; a.nbmax = g.nbmax; a.scale = 1.0f / sqrtf((float)hd); a.sc = g.ASC; a.part = g.APART; a.core = g.CORE; a.ldcore = QD;
    return q4_launch(m, "q4_asc", K.f_asc, To * nkv, (unsigned)((g.maxk + 31) / 32), 1024, &a) && q4_launch(m, "q4_asm", K.f_asm, To * nh, 1, 1024, &a)
        && q4_launch(m, "q4_aval", K.f_aval, To * nh, (unsigned)g.nbmax, hd, &a) && q4_launch(m, "q4_aout", K.f_aout, To * nh, 1, hd, &a);
}
static bool q4_qsa_g(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, int slot, CUdeviceptr MIXED, int T, int t_out, CUdeviceptr aux, bool beyond, QRedH& red) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    const int H = c.hidden, nh = c.n_heads, nkv = c.n_kv, hd = c.head_dim, QD = nh * hd, ihd = c.idx_hd, IQD = (c.idx_heads + 1) * ihd, To = T - t_out;
    QRedH rq{}, rkv[2];
    if (t_out == 0) {                                        // every token is a query: q, k and v in one launch
        QJ j3[3] = { { Ly.q, MIXED, H, g.YA, g.PA }, { Ly.k, MIXED, H, g.YB, g.PB }, { Ly.v, MIXED, H, g.YC, g.PC } }; QRedH r3[3];
        if (!q4_lin(m, "lin_qsa_qkv", j3, 3, T, r3)) return false;
        rq = r3[0]; rkv[0] = r3[1]; rkv[1] = r3[2];
    } else {
        if (To > 0) { QJ jq{ Ly.q, MIXED + (CUdeviceptr)((size_t)t_out * H * 4), H, g.YA, g.PA }; if (!q4_lin(m, "lin_qsa_q", &jq, 1, To, &rq)) return false; }
        QJ jk[2] = { { Ly.k, MIXED, H, g.YB, g.PB }, { Ly.v, MIXED, H, g.YC, g.PC } };
        if (!q4_lin(m, "lin_qsa_kv", jk, 2, T, rkv)) return false;
    }
    if (!q4_dense_g(m, "q4_dense_idx", D.idx_qk, IQD, H, MIXED, H, T, g.IQ, IQD)) return false;
    if (!q4_qsa_core(m, g, D, slot, T, t_out, aux, beyond, rq, rkv)) return false;
    if (To <= 0) return true;
    (void)G; (void)K; (void)hd;
    QJ jo{ Ly.o, g.CORE, QD, g.YO, g.PO };
    return q4_lin(m, "lin_qsa_o", &jo, 1, To, &red);
}
// Gated DeltaNet of rows [0, T) of MIXED; mode 0 / 1 (verification: state saved, inputs traced) -> out_proj output (red);
// mode 2: the state after the first T traced tokens of the pending pass, from the saved state (no products, no output)
// the recurrence itself (q4_gdn): in_proj outputs r[0] (q, k, v) and r[1] (z) of the rows -> g.CORE rows
// heads: value heads per launch (0: all of them in one). A launch of several tokens goes over the 64 KB state of each head
// once per token: with no more heads than multiprocessors in a launch, each state stays in the cache of its multiprocessor
// from the first token of the launch to the last (measured on the RTX 2050, 16 multiprocessors for 32 heads).
static bool q4_gdn_core(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, CUdeviceptr MIXED, int T, int mode, const QRedH* r, int heads = 0, bool fast = false) {
    Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, nv = c.lin_nv, k = Ly.slot;
    GdnPH p{};
    p.X = MIXED; p.ldx = H; p.q = r[0]; p.z = r[1]; p.in_a = D.in_a; p.in_b = D.in_b; p.A_log = D.A_log; p.dt_bias = D.dt_bias; p.cw = D.conv_w; p.gw = D.gnorm_w;
    p.conv = g.conv[k]; p.ssm = g.ssm[k]; p.core = g.CORE; p.bconv = g.bconv[k]; p.bssm = g.bssm[k]; p.trx = g.trx[k]; p.tra = g.tra[k]; p.trb = g.trb[k];
    p.T = T; p.H = H; p.nk = c.lin_nk; p.nv = nv; p.kd = c.lin_dk; p.vd = c.lin_dv; p.K = c.conv_k; p.sig = c.gate_sigmoid; p.mode = mode; p.eps = c.eps;
    if (mode == 0 && K.gdn_split && K.f_gdp && g.wGV && T <= std::max(64, g.w_rows) /* the scratch holds the stage rows */ && c.lin_dv <= 128 && c.lin_dk <= c.lin_dv) {
        const int nk = c.lin_nk, kd = c.lin_dk, vd = c.lin_dv;
        GdpPH a{}; a.X = MIXED; a.ldx = H; a.q = r[0]; a.z = r[1]; a.in_a = D.in_a; a.in_b = D.in_b; a.A_log = D.A_log; a.dt_bias = D.dt_bias; a.cw = D.conv_w; a.conv = g.conv[k];
        // block reading on the Tensor Cores: the in_a / in_b products of the T rows by cuBLAS first (two GEMMs of nv rows),
        // instead of two dot products of H per (row, head) in q4_gdp (each row read again by every head)
        if (fast && g.wGA && g.wGB && T <= g.w_rows && q4_dense_blas(m, "q4_gdn_ab", D.in_a, nv, H, MIXED, H, T, g.wGA) && q4_dense_blas(m, "q4_gdn_ab", D.in_b, nv, H, MIXED, H, T, g.wGB)) { a.pa = g.wGA; a.pb = g.wGB; }
        a.gv = g.wGV; a.gz = g.wGZ; a.gq = g.wGQ; a.gk = g.wGK; a.gg = g.wGG; a.T = T; a.H = H; a.nk = nk; a.nv = nv; a.kd = kd; a.vd = vd; a.K = c.conv_k;
        GdrPH b{}; b.gv = g.wGV; b.gq = g.wGQ; b.gk = g.wGK; b.gg = g.wGG; b.ssm = g.ssm[k]; b.go = g.wGO; b.T = T; b.nk = nk; b.nv = nv; b.kd = kd; b.vd = vd;
        GdoPH o{}; o.go = g.wGO; o.gz = g.wGZ; o.gw = D.gnorm_w; o.core = g.CORE; o.q = r[0]; o.conv = g.conv[k]; o.T = T; o.nk = nk; o.nv = nv; o.kd = kd; o.vd = vd; o.K = c.conv_k; o.sig = c.gate_sigmoid; o.eps = c.eps;
        // the fast recurrence: each head over `split` blocks (2 per multiprocessor in all, columns per block a multiple of 32)
        int split = 1;
        if (fast && K.f_gdrf) while (split < 4 && nv * split < 2 * std::max(1, m.gpu->sms) && vd % (32 * split * 2) == 0) split *= 2;
        CUfunction fr = fast && K.f_gdrf ? K.f_gdrf : K.f_gdr; unsigned rgx = (unsigned)(nv * split); int rbx = vd / split;
        if (fast && K.f_gdrm && kd == 128 && vd % 64 == 0) { fr = K.f_gdrm; rgx = (unsigned)(nv * (vd / 64)); rbx = 256; }   // Metal: 8 SIMD-groups of 8 columns per block
        return q4_launch(m, "q4_gdp", K.f_gdp, (unsigned)T, (unsigned)nv, vd, &a) && q4_launch(m, "q4_gdr", fr, rgx, 1, rbx, &b)
            && q4_launch(m, "q4_gdo", K.f_gdo, (unsigned)T, (unsigned)nv, vd, &o);
    }
    const int per = heads > 0 ? std::min(heads, nv) : nv;
    for (int h0 = 0; h0 < nv; h0 += per) {
        p.h0 = h0;
        if (!q4_launch(m, mode == 2 ? "q4_gdn_replay" : "q4_gdn", K.f_gdn, (unsigned)std::min(per, nv - h0), 1, c.lin_dv, &p)) return false;
    }
    return true;
}
// Metal: the Gated DeltaNet of a decoding pass by the three kernels of the block reading (q4_gdp for every (token, head) at once,
// q4_gdr the delta rule, q4_gdo the outputs and the conv history: the same operations in the same order as q4_gdn, same bits).
// On an Apple M5 Max q4_gdn took 28 us for 1 token and 79 us for 4 (one block per head runs the tokens one after the other,
// barriers and all); the three kernels 44 us for 4. r: the partials of the qkv and z products of the T tokens.
//   mode 0 (plain pass): state and conv history advanced by T tokens.
//   mode 1 (verification): the same, after the reduced qkv rows are kept (trx: the conv history of any shorter commit needs them),
//     what q4_gdp gives q4_gdr is kept per layer (tgv / tgq / tgk / tgg) and state and history are saved (bssm / bconv).
//   mode 2 (commit of n < T tokens, T = n here): state and history restored, the delta rule replayed on the first n tokens from
//     what was kept, the history moved by n tokens (q4_gdo: its outputs go to a scratch buffer).
static bool q4_gdn_dsplit(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, CUdeviceptr MIXED, int T, int mode, const QRedH* r) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, nv = c.lin_nv, nk = c.lin_nk, kd = c.lin_dk, vd = c.lin_dv, k = Ly.slot;
    const size_t nssm = (size_t)nv * kd * vd * 4, nconv = (size_t)(c.conv_k - 1) * (2 * nv * kd + nv * vd) * 4;
    QRedH rq{};
    if (mode == 1) {
        RedPH rr{ r[0], g.trx[k] };
        if (!q4_launch(m, "q4_redk", K.f_red, (unsigned)std::max(1, G.sms * 2), 1, 256, &rr)) return false;
        if (!G.check(G.api.cuMemcpyDtoDAsync(g.bssm[k], g.ssm[k], nssm, FM_SCOMP(G)), "gdn state save") || !G.check(G.api.cuMemcpyDtoDAsync(g.bconv[k], g.conv[k], nconv, FM_SCOMP(G)), "gdn conv save")) { set_err(G.err); return false; }
    } else if (mode == 2) {
        if (!G.check(G.api.cuMemcpyDtoDAsync(g.ssm[k], g.bssm[k], nssm, FM_SCOMP(G)), "gdn state restore") || !G.check(G.api.cuMemcpyDtoDAsync(g.conv[k], g.bconv[k], nconv, FM_SCOMP(G)), "gdn conv restore")) { set_err(G.err); return false; }
        if (T <= 0) return true;
    }
    if (mode == 0) rq = r[0]; else { rq.P = 0; rq.Y = (q4p)g.trx[k]; rq.nseg = 1; rq.m = 2 * nk * kd + nv * vd; rq.ldy = rq.m; rq.T = T; }
    if (mode != 2) {
        GdpPH a{}; a.X = MIXED; a.ldx = H; a.q = rq; a.z = r[1]; a.in_a = D.in_a; a.in_b = D.in_b; a.A_log = D.A_log; a.dt_bias = D.dt_bias; a.cw = D.conv_w; a.conv = g.conv[k];
        a.gv = g.tgv[k]; a.gz = g.dgz; a.gq = g.tgq[k]; a.gk = g.tgk[k]; a.gg = g.tgg[k]; a.T = T; a.H = H; a.nk = nk; a.nv = nv; a.kd = kd; a.vd = vd; a.K = c.conv_k;
        if (!q4_launch(m, "q4_gdp", K.f_gdp, (unsigned)T, (unsigned)nv, vd, &a)) return false;
    }
    GdrPH b{}; b.gv = g.tgv[k]; b.gq = g.tgq[k]; b.gk = g.tgk[k]; b.gg = g.tgg[k]; b.ssm = g.ssm[k]; b.go = g.dgo; b.T = T; b.nk = nk; b.nv = nv; b.kd = kd; b.vd = vd;
    GdoPH o{}; o.go = g.dgo; o.gz = g.dgz; o.gw = D.gnorm_w; o.core = mode == 2 ? g.dgc : g.CORE; o.q = rq; o.conv = g.conv[k]; o.T = T; o.nk = nk; o.nv = nv; o.kd = kd; o.vd = vd; o.K = c.conv_k; o.sig = c.gate_sigmoid; o.eps = c.eps;
    return q4_launch(m, mode == 2 ? "q4_gdr_replay" : "q4_gdr", K.f_gdr, (unsigned)nv, 1, vd, &b) && q4_launch(m, mode == 2 ? "q4_gdo_replay" : "q4_gdo", K.f_gdo, (unsigned)T, (unsigned)nv, vd, &o);
}
static bool q4_gdn_ds_ok(const Q4Model& m, const Q4GState& g) {
    const Q4Gpu& K = *m.qg; const fm_q4_config& c = m.c;
    return Q4_METAL && K.gdn_dsplit > 0 && K.f_gdp && K.f_gdr && K.f_gdo && K.f_red && !g.tgv.empty() && c.lin_dv <= 128 && c.lin_dk <= c.lin_dv;
}
static bool q4_gdn_g(Q4Model& m, Q4GState& g, const Q4Layer& Ly, const Q4GLayer& D, CUdeviceptr MIXED, int T, int mode, QRedH* red) {
    Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, nv = c.lin_nv, VD = nv * c.lin_dv, k = Ly.slot;
    GdnPH p{}; QRedH r[2]{};
    if (mode != 2) { QJ ji[2] = { { Ly.qkv, MIXED, H, g.YA, g.PA }, { Ly.z, MIXED, H, g.YB, g.PB } }; if (!q4_lin(m, "lin_gdn_in", ji, 2, T, r)) return false; }
    p.X = MIXED; p.ldx = H; p.q = r[0]; p.z = r[1]; p.in_a = D.in_a; p.in_b = D.in_b; p.A_log = D.A_log; p.dt_bias = D.dt_bias; p.cw = D.conv_w; p.gw = D.gnorm_w;
    p.core = g.CORE; p.T = T; p.H = H; p.nk = c.lin_nk; p.nv = nv; p.kd = c.lin_dk; p.vd = c.lin_dv; p.K = c.conv_k; p.sig = c.gate_sigmoid; p.mode = mode; p.eps = c.eps;
    if (g.mt) {                                             // a group pass: one block per head and per conversation
        if (!q4_mt_gdn(m, g, k, p, mode)) return false;
        if (mode == 2) return true;
        QJ jm{ Ly.out, g.CORE, VD, g.YO, g.PO };
        return q4_lin(m, "lin_gdn_out", &jm, 1, T, red);
    }
    p.conv = g.conv[k]; p.ssm = g.ssm[k]; p.bconv = g.bconv[k]; p.bssm = g.bssm[k]; p.trx = g.trx[k]; p.tra = g.tra[k]; p.trb = g.trb[k];
    // Metal: passes of gdn_dsplit tokens or more by the three kernels (a commit follows what its verification pass did: g.vsplit)
    // (g.pend: the tokens of the pending verification pass -- this code also runs when a graph is recorded only, so nothing is remembered here)
    const bool ds = q4_gdn_ds_ok(m, g) && T <= Q4_TG && (mode == 2 ? g.pend : T) >= K.gdn_dsplit;
    if (ds) { if (!q4_gdn_dsplit(m, g, Ly, D, MIXED, T, mode, r)) return false; }
    else if (mode != 2 && K.f_gda && g.GDA && T <= 8 && c.lin_dv == 128 && c.lin_dk == 128 && c.conv_k <= 8) {
        const size_t KD = (size_t)c.lin_nk * c.lin_dk * Q4_TG * 4, V = (size_t)VD * Q4_TG * 4; GdaPH a{ p, g.GDA, g.GDA + V, g.GDA + 2 * V, g.GDA + 2 * V + KD, g.GDA + 2 * V + 2 * KD };
        if (!q4_launch(m, "q4_gda", K.f_gda, (unsigned)T, (unsigned)nv, 128, &a) || !q4_launch(m, "q4_gdb", K.f_gdb, (unsigned)nv, 1, 128, &a)) return false;
    }
    else if (!q4_launch(m, mode == 2 ? "q4_gdn_replay" : "q4_gdn", K.f_gdn, nv, 1, c.lin_dv, &p)) return false;
    if (mode == 2) return true;
    QJ jo{ Ly.out, g.CORE, VD, g.YO, g.PO };
    return q4_lin(m, "lin_gdn_out", &jo, 1, T, red);
}
// PLE layer on rows [0, T) of X (in place); mode as q4_gdn_g
static bool q4_ple_g(Q4Model& m, Q4GState& g, const Q4GLayer& D, CUdeviceptr X, int T, CUdeviceptr aux, int mode, CUdeviceptr key = 0, CUdeviceptr val = 0) {
    Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, hc = c.hc_count, HC = hc * H;
    if (mode != 2) {
        const CUdeviceptr rows = aux + 16;
        if (!key && (!q4_dense_g(m, "q4_dense_ple", D.ple_key, HC, c.ple_embed, rows, g.auxrec, T, g.KEY, HC) || !q4_dense_g(m, "q4_dense_ple", D.ple_value, H, c.ple_embed, rows, g.auxrec, T, g.VAL, H))) return false;
        PleAPH a{ key ? key : g.KEY, val ? val : g.VAL, X, D.ple_nk, D.ple_nq, D.ple_nc, g.GV, g.GVN, H, hc, c.eps };
        if (!q4_launch(m, "q4_ple_a", K.f_ple_a, T, 1, 1024, &a)) return false;
    }
    PleBPH b{ X, g.GV, g.GVN, D.ple_conv, g.pconv, g.bpconv, HC, c.ple_conv_k, c.ple_dil, T, mode };
    if (g.mt) return q4_mt_ple(m, g, b);
    return q4_launch(m, "q4_ple_b", K.f_ple_b, (unsigned)std::min((HC + 255) / 256, std::max(1, m.gpu->sms) * 8), 1, 256, &b);
}
// the K best logits of n rows of LOGITS -> TKV / TKI rows [0, n) and, after the pass, the pinned copies tkv_h / tki_h
static bool q4_topk_ok(const Q4Model& m, int K) { return K >= 1 && K <= Q4_TOPK_MAX && m.c.vocab >= K && (m.c.vocab + 2047) / 2048 <= 128; }
static bool q4_topk_g(Q4Model& m, Q4GState& g, int n, int Kk, int cols = 0) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; Q4PScope ps(G, K, "q4_topk"); const int V = m.c.vocab, nb = 8192 / Q4_TOPK_MAX;      // 128 chunks
    TopkPH a{ g.LOGITS, V, cols > 0 ? cols : V, Kk, nb, g.TCV, g.TCI, g.TKV, g.TKI }; void* args[] = { &a };   // (cols: the first columns only)
    if (!G.check(G.launch(K.f_topk[0], (unsigned)n, nb, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_topk_a") || !G.check(G.launch(K.f_topk[1], (unsigned)n, 1, 1, 1024, 1, 1, 0, FM_SCOMP(G), args), "q4_topk_b")
        || !G.check(G.api.cuMemcpyDtoHAsync(g.tkv_h, g.TKV, (size_t)n * Kk * 4, FM_SCOMP(G)), "top-k download") || !G.check(G.api.cuMemcpyDtoHAsync(g.tki_h, g.TKI, (size_t)n * Kk * 4, FM_SCOMP(G)), "top-k download")) { set_err(G.err); return false; }
    G.n_launch += 2; return true;
}
// argmax of n rows of LOGITS -> out [n] (int); pmax (may be 0): the probability of each maximum (float)
static bool q4_amax_g(Q4Model& m, Q4GState& g, int n, CUdeviceptr out, CUdeviceptr pmax) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; Q4PScope ps(G, K, "q4_argmax"); const int V = m.c.vocab, nb = 128;
    AmaxPH a{ g.LOGITS, V, V, g.AMV, g.AMI, out, (pmax ? g.AMX : 0), pmax }; int nbv = nb; void* a1[] = { &a }; void* a2[] = { &a, &nbv };
    if (!G.check(G.launch(K.f_amax[0], (unsigned)n, nb, 1, 256, 1, 1, 0, FM_SCOMP(G), a1), "q4_amax_a") || !G.check(G.launch(K.f_amax[1], (unsigned)n, 1, 1, 128, 1, 1, 0, FM_SCOMP(G), a2), "q4_amax_b")) { set_err(G.err); return false; }
    G.n_launch += 2;
    if (!pmax) return true;
    if (!G.check(G.launch(K.f_amax[2], (unsigned)n, nb, 1, 256, 1, 1, 0, FM_SCOMP(G), a1), "q4_amax_c") || !G.check(G.launch(K.f_amax[3], (unsigned)n, 1, 1, 128, 1, 1, 0, FM_SCOMP(G), a2), "q4_amax_d")) { set_err(G.err); return false; }
    G.n_launch += 2; return true;
}
// lm_head of n rows of mixer outputs -> LOGITS rows [0, n) (reduced: the head of a small model is segmented)
static bool q4_head_g(Q4Model& m, Q4GState& g, CUdeviceptr Xrows, int n) {
    QJ jh{ m.head, Xrows, m.c.hidden, g.LOGITS, g.PH }; QRedH rh;
    if (!q4_lin(m, "lin_head", &jh, 1, n, &rh)) return false;
    if (rh.nseg <= 1) return true;
    RedPH r{ rh, g.LOGITS };
    return q4_launch(m, "q4_redk", m.qg->f_red, (unsigned)std::max(1, m.gpu->sms * 2), 1, 256, &r);
}

// the launches of one pass of T <= Q4_TG tokens whose inputs are staged in x_h / aux_h: every layer, the final mixer, then
// the lm_head of the last nlog rows (0: none) and their argmax -> out_h. spec: verification pass (states saved, traced).
// Segments lo .. hi of the pass (0 .. n_layers: the whole pass). Segment s = [s == 0: input uploads] [s >= 1: the routed
// experts of layer s - 1] [s < n_layers: layer s up to its routing] [s == n_layers: final mixer, head]. With experts loaded
// on demand the host runs one segment at a time and loads the selected experts in between; else one call runs them all.
// One segment of a pass, in two halves. b: the routed experts of layer sg - 1 (its routing is known; on-demand experts are
// loaded between the two). a: layer sg up to its routing -- or, after the last layer, the final mix and the head.
static bool q4_gseg_b(Q4Model& m, Q4State& S, int sg, int T, Q4Inj& prev) {
    Q4Gpu& K = *m.qg; Q4GState& g = *S.g;
    K.tag = m.L[sg - 1].attn ? "qsa:" : "gdn:";
    return q4_moe_b(m, g, m.L[sg - 1], K.L[sg - 1], g.MIXED, T, prev, g.INJ[1]);
}
static bool q4df_capture(Q4Model& m, Q4GState& g, int layer, CUdeviceptr src, int n, CUdeviceptr pos);
static bool q4_gseg_a(Q4Model& m, Q4State& S, int sg, int T, bool spec, int nlog, bool beyond, int topk, Q4Inj& prev) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, L = c.n_layers;
    if (sg < L) {
        const Q4Layer& Ly = m.L[sg]; const Q4GLayer& D = K.L[sg]; K.tag = Ly.attn ? "qsa:" : "gdn:";
        if (Ly.ple) {
            if (prev.mode && !q4_hcn_g(m, g, prev, g.X, T, 0, 0, 0, false)) return false;       // the streams must be complete before the PLE reads them
            prev = Q4Inj{};
            if (!q4_ple_g(m, g, D, g.X, T, g.AUX, spec ? 1 : 0)) return false;
        }
        if (!q4_hcx(m, g, prev, g.X, T, D.hca.norm, D.hca.inj, g.INJ[0], Ly.hca, g.MIXED)) return false;
        if (!q4df_capture(m, g, sg, g.MIXED, T, g.AUX)) return false;   // the drafter reads the attention input of some layers
        QRedH rb{};
        if (!Ly.attn) { if (!q4_gdn_g(m, g, Ly, D, g.MIXED, T, spec ? 1 : 0, &rb)) return false; }
        else if (!q4_qsa_g(m, g, Ly, D, Ly.slot, g.MIXED, T, 0, g.AUX, beyond, rb)) return false;
        prev = Q4Inj{}; prev.mode = 1; prev.o = rb; prev.injw = g.INJ[0];
        if (!q4_hcx(m, g, prev, g.X, T, D.hcm.norm, D.hcm.inj, g.INJ[1], Ly.hcm, g.MIXED)) return false;
        return q4_moe_a(m, g, Ly, D, g.MIXED, T);
    }
    K.tag = "fin:";
    if (!q4_hcn_g(m, g, prev, g.X, T, K.mixer.norm, 0, 0) || !q4_hc_g(m, g, m.mixer, T, g.MIXF)) return false;
    if (nlog > 0) {
        if (!q4_head_g(m, g, g.MIXF + (CUdeviceptr)((size_t)(T - nlog) * H * 4), nlog)) return false;
        if (topk > 0) { if (!q4_topk_g(m, g, nlog, topk)) return false; }
        else {
            if (!q4_amax_g(m, g, nlog, g.ARG, 0)) return false;
            if (!G.check(a.cuMemcpyDtoHAsync(g.out_h, g.ARG, (size_t)nlog * 4, FM_SCOMP(G)), "ids download")) { set_err(G.err); return false; }
        }
    }
    return true;
}
static bool q4_gpass(Q4Model& m, Q4State& S, int T, bool spec, int nlog, bool beyond, int lo, int hi, int topk = 0) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const int HC = c.hc_count * c.hidden;
    Q4Inj prev;
    struct Ahead { Q4Gpu& K; Ahead(Q4Gpu& k, int h) : K(k) { K.xca_hi = h; K.xca_for = -1; } ~Ahead() { K.xca_hi = -1; } } ahead(*m.qg, std::min(hi, c.n_layers));   // (the layers this pass goes through)
    for (int sg = lo; sg <= hi; sg++) {
        if (sg == 0 && (!G.check(a.cuMemcpyHtoDAsync(g.X, g.x_h, (size_t)T * HC * 4, FM_SCOMP(G)), "streams upload")
                        || !G.check(a.cuMemcpyHtoDAsync(g.AUX, g.aux_h, 16 + (size_t)T * g.auxrec * 4, FM_SCOMP(G)), "pass inputs upload"))) { set_err(G.err); return false; }
        if (sg >= 1 && !q4_gseg_b(m, S, sg, T, prev)) return false;
        if (!q4_gseg_a(m, S, sg, T, spec, nlog, beyond, topk, prev)) return false;
    }
    return true;
}
// run `enq` through a captured CUDA graph (captured at its first use for this key and this state) or directly
template <class F> static bool q4_graph_run(Q4Model& m, Q4GState& g, uint64_t key, F&& enq) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    if (!(m.qg->use_graph && G.graphs_avail && G.graphs_on && !m.qg->prof) || g.no_graph) return enq();
    // at most FORMIC_Q4_GRAPHS executable graphs per state (default 400): the reading layer by layer keeps one per (layer,
    // block size) and a server sees many sizes -- each new one costs device memory (an RTX 3060 ran out of it at a graph launch
    // in an agent's turn). The least recently used go first; they are captured again if they come back.
    if (!g.graphs.count(key)) {
        static const size_t cap = (size_t)std::max(64, q4_env_int("FORMIC_Q4_GRAPHS", 400));
        while (g.graphs.size() >= cap) {
            auto old = g.graphs.begin();
            for (auto it = g.graphs.begin(); it != g.graphs.end(); ++it) if (it->second.used < old->second.used) old = it;
            if (old->second.ex) a.cuGraphExecDestroy(old->second.ex);
            g.graphs.erase(old);
        }
    }
    auto& e = g.graphs[key]; e.used = ++g.graph_tick;
    if (!e.ex && e.seen < g.graph_after) { e.seen++; return enq(); }       // rare shapes (the end of a prompt beside answers): a capture takes longer than the pass
    if (!e.ex || e.epoch != G.graph_epoch) {
        if (e.ex) { a.cuGraphExecDestroy(e.ex); e.ex = nullptr; }
        CUgraph gr = nullptr; const uint64_t ep = G.graph_epoch;
        fm_tl_capturing = true;
        const bool began = a.cuStreamBeginCapture(FM_SCOMP(G), 2 /* relaxed */) == 0;
        const bool ok = began && enq();
        const CUresult er = began ? a.cuStreamEndCapture(FM_SCOMP(G), &gr) : (CUresult)-1;
        fm_tl_capturing = false;
        if (ok && er == 0 && gr && ep == G.graph_epoch && a.cuGraphInstantiateWithFlags(&e.ex, gr, 0) == 0) { e.epoch = ep; G.n_graph_capture++; }
        if (gr) a.cuGraphDestroy(gr);
        if (!began) return enq();                         // capture not available: direct launches
        if (!ok) return false;
        if (!e.ex) return enq();                          // could not instantiate: direct launches (nothing was executed during the capture)
    }
    if (!G.check(a.cuGraphLaunch(e.ex, FM_SCOMP(G)), "graph launch")) { set_err(G.err); return false; }
    G.n_graph_launch++; return true;
}
// rope record of one cache entry: [cos | sin] of its rope position, then [cos | sin] of the first position of the group it completes
static void q4_rope_rec(const Q4Model& m, const Q4State& S, int entry, int rpos, float* rec) {
    const int rd = m.c.rot_dim, G = m.c.idx_group;
    q4_rope_at(m, S, rpos, rec, rec + rd);
    if ((entry + 1) % G == 0) q4_rope_at(m, S, rpos - (G - 1), rec + 2 * rd, rec + 3 * rd); else memset(rec + 2 * rd, 0, sizeof(float) * 2 * rd);
}
static bool q4df_state_alloc(Q4Model& m, Q4State& S);
static bool q4_gstate_ready(Q4Model& m, Q4State& S) {
    if (S.g) return q4df_state_alloc(m, S);           // the drafter's buffers, when a drafter was loaded after the state was made
    if (S.light ? !q4_gstate_alloc(m, S, 1) : (!q4_gstate_alloc(m, S) || !q4_kv_lend(m, S))) { q4_gstate_free(S); return false; }
    return q4_gstate_zero(m, S) && q4df_state_alloc(m, S);
}
// mixed placement: the FV2 decode checks the end state of every stream it reads (as the fk kernel); a failure is an error
static bool q4_fk_ok(Q4Model& m) {
    if (!m.qg->any_fk) return true;
    int e = 0; m.gpu->api.cuMemcpyDtoH(&e, m.gpu->dErr, 4);
    if (!e) return true;
    m.gpu->api.cuMemsetD32(m.gpu->dErr, 0, 1); set_err("GPU graph: FV2 integrity failure in an expert (corrupt view or memory)"); return false;
}
// The indexer scores are launched on a grid that covers the complete groups of the context: it is sized by powers of two of
// the context reached (bucket index in the graph key: one more capture each time the context doubles past 4 096 groups).
static int q4_cg_bucket(Q4GState& g, int groups) {
    int b = 0, cap = 4096;
    while (cap < groups && b < 20) { cap <<= 1; b++; }
    g.cg_cap = cap; return b;
}
// ---- one snapshot of the recurrent states per state. The KV caches and the indexer keys are append-only (an entry only
// depends on the tokens before it), so going back to a position needs the Gated DeltaNet states, the conv histories and the
// PLE history of that position, nothing else. save: copy the live states to the snapshot buffers (allocated at the first use).
static bool q4_gsnap(Q4Model& m, Q4State& S, bool save) {
    if (!S.g) return true;                             // no device state yet: nothing was fed on the GPU graph
    Q4GState& g = *S.g; GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_q4_config& c = q4_cfg(m);
    if (!save) g.df_stale = 1;
    if (g.pend) { set_err("snapshot: a verification pass is pending"); return false; }
    const size_t nconv = (size_t)(c.conv_k - 1) * (2 * (size_t)c.lin_nv * c.lin_dk + (size_t)c.lin_nv * c.lin_dv) * 4, nssm = (size_t)c.lin_nv * c.lin_dk * c.lin_dv * 4;
    const size_t npc = (size_t)std::max(1, (c.ple_conv_k - 1) * c.ple_dil) * c.hc_count * c.hidden * 4;
    if (g.sn_conv.empty()) {
        if (!save) { set_err("no snapshot on the device"); return false; }
        g.sn_conv.resize(m.n_gdn); g.sn_ssm.resize(m.n_gdn);
        for (int k = 0; k < m.n_gdn; k++) if (!q4_galloc(G, g.allocs, g.sn_conv[k], nconv, &g.dev_bytes) || !q4_galloc(G, g.allocs, g.sn_ssm[k], nssm, &g.dev_bytes)) { g.sn_conv.clear(); g.sn_ssm.clear(); return false; }
        if (!q4_galloc(G, g.allocs, g.sn_pconv, npc, &g.dev_bytes)) { g.sn_conv.clear(); g.sn_ssm.clear(); return false; }
    }
    bool ok = G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize");
    for (int k = 0; k < m.n_gdn && ok; k++)
        ok = G.check(a.cuMemcpyDtoD(save ? g.sn_conv[k] : g.conv[k], save ? g.conv[k] : g.sn_conv[k], nconv), "snapshot") && G.check(a.cuMemcpyDtoD(save ? g.sn_ssm[k] : g.ssm[k], save ? g.ssm[k] : g.sn_ssm[k], nssm), "snapshot");
    ok = ok && G.check(a.cuMemcpyDtoD(save ? g.sn_pconv : g.pconv, save ? g.pconv : g.sn_pconv, npc), "snapshot");
    if (!ok) { set_err(G.err); return false; }
    if (!save) g.last_T = 0;                           // the rows of the last pass no longer belong to this position
    return true;
}
// fm_q4_state_fork on the device: the per-position caches of positions [0, n) of A copied into B (allocated if it never ran)
static bool q4_gfork(Q4Model& m, Q4State& A, Q4State& B, int n) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_q4_config& c = q4_cfg(m);
    if (A.g->pend || (B.g && B.g->pend)) { set_err("fork: a verification pass is pending"); return false; }
    if (!B.g && !q4_gstate_alloc(m, B, B.light ? 1 : 3)) return false;
    if (!q4_kv_need(m, B, n)) return false;
    B.g->df_stale = 1;
    Q4GState& ga = *A.g; Q4GState& gb = *B.g; const size_t KVD = (size_t)c.n_kv * c.head_dim, ihd = (size_t)c.idx_hd, ng = (size_t)n / c.idx_group + 1;
    bool ok = G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize");
    for (size_t k = 0; k < ga.kc.size() && k < gb.kc.size() && ok && n > 0; k++)
        ok = G.check(a.cuMemcpyDtoD(gb.kc[k], ga.kc[k], (size_t)n * KVD * 2), "fork") && G.check(a.cuMemcpyDtoD(gb.vc[k], ga.vc[k], (size_t)n * KVD * 2), "fork")
          && G.check(a.cuMemcpyDtoD(gb.ik[k], ga.ik[k], (size_t)n * ihd * 2), "fork")
          && G.check(a.cuMemcpyDtoD(gb.kg[k], ga.kg[k], std::min(ng, (size_t)gb.max_ctx / c.idx_group + 1) * ihd * 4), "fork");
    if (!ok) { set_err(G.err); return false; }
    gb.last_T = 0;
    return true;
}
// checkpoint in a host buffer (fm_q4_state_save / fm_q4_state_load): the recurrent states of the device, layer after layer
static bool q4_gckpt(Q4Model& m, Q4State& S, bool save, unsigned char* buf, size_t nconv, size_t nssm, size_t npc) {
    Q4GState& g = *S.g; GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    if (g.pend) { set_err("checkpoint: a verification pass is pending"); return false; }
    if (!save) g.df_stale = 1;
    bool ok = G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize"); unsigned char* w = buf;
    for (int k = 0; k < m.n_gdn && ok; k++) {
        ok = save ? G.check(a.cuMemcpyDtoH(w, g.conv[k], nconv), "checkpoint") : G.check(a.cuMemcpyHtoD(g.conv[k], w, nconv), "checkpoint"); w += nconv;
        ok = ok && (save ? G.check(a.cuMemcpyDtoH(w, g.ssm[k], nssm), "checkpoint") : G.check(a.cuMemcpyHtoD(g.ssm[k], w, nssm), "checkpoint")); w += nssm;
    }
    ok = ok && (save ? G.check(a.cuMemcpyDtoH(w, g.pconv, npc), "checkpoint") : G.check(a.cuMemcpyHtoD(g.pconv, w, npc), "checkpoint"));
    if (!ok) { set_err(G.err); return false; }
    if (!save) g.last_T = 0;                           // the rows of the last pass no longer belong to this position
    return true;
}
// parking (fm_q4_state_park / fm_q4_state_unpark): the per-position caches of entries [0, n) of every attention slot (QSA
// layers, then the MTP block), device <-> host buffer, in the layout of q4_park_slot_bytes: keys, values, indexer keys (bf16
// bits), group keys (floats, n / G + 1 of them). Load: the destination's device buffers are allocated first if it never ran.
static bool q4_gpark(Q4Model& m, Q4State& S, bool save, unsigned char* buf, int n) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_q4_config& c = q4_cfg(m);
    if (!save && !q4_gstate_ready(m, S)) return false;
    if (!S.g) { set_err("park: the state has no device copy"); return false; }
    Q4GState& g = *S.g;
    if (g.pend) { set_err("park: a verification pass is pending"); return false; }
    if (n > g.max_ctx) { set_err("park: more entries than the state holds"); return false; }
    if (!save) { g.df_stale = 1; if (!q4_kv_need(m, S, n)) return false; }
    const size_t KVD = (size_t)c.n_kv * c.head_dim, ihd = (size_t)c.idx_hd, ng = (size_t)n / c.idx_group + 1;
    const size_t bkv = (size_t)n * KVD * 2, bik = (size_t)n * ihd * 2, bkg = ng * ihd * 4;
    bool ok = G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize"); unsigned char* w = buf;
    auto cp = [&](CUdeviceptr d, unsigned char* h, size_t bytes) { return save ? G.check(a.cuMemcpyDtoH(h, d, bytes), "park") : G.check(a.cuMemcpyHtoD(d, h, bytes), "park"); };
    for (size_t k = 0; k < g.kc.size() && ok && n > 0; k++) {
        ok = cp(g.kc[k], w, bkv) && cp(g.vc[k], w + bkv, bkv) && cp(g.ik[k], w + 2 * bkv, bik) && cp(g.kg[k], w + 2 * bkv + bik, bkg);
        w += 2 * bkv + bik + bkg;
    }
    if (!ok) { set_err(G.err); return false; }
    if (!save) g.last_T = 0;
    return true;
}
// one pass on the device: stage the inputs, run, bring back what was asked. logits: rows [T - nlog, T) (may be null);
// arg: their argmax (may be null). S.pos is not advanced.
static void q4_xh_begin(Q4Model& m); static void q4_xh_end(Q4Model& m); static bool q4_xh_ok(Q4Model& m);
struct Q4XhPass { Q4Model& m; Q4XhPass(Q4Model& m_) : m(m_) { q4_xh_begin(m); } ~Q4XhPass() { q4_xh_end(m); } };       // the threads of q4_xh.inc are awake
static int q4_gchunk(Q4Model& m, Q4State& S, const int32_t* tok, int T, const float* rows_in, bool spec, int nlog, float* logits, int32_t* arg,
                     int topk = 0, float* tkv = nullptr, int32_t* tki = nullptr) {
    GpuBackend& G = *m.gpu; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, hc = c.hc_count, PE = c.ple_embed;
    if (S.pos + T > S.max_ctx) { set_err("context full: " + std::to_string(S.pos + T) + " positions for a state of " + std::to_string(S.max_ctx) + " (no silent truncation)"); return -1; }
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    if (!q4_gstate_ready(m, S)) return -1;
    Q4GState& g = *S.g; double* tm = m.qg->tm; const double tp0 = now_s();
    if (!g.X) { set_err("this conversation decodes in a group (fm_q4_group_*)"); return -1; }
    if (!q4_xc_carve_take(m, g, false) || !q4_kv_need(m, S, S.pos + T)) return -1;       // the slots of the pool are what they should be before the pass
    Q4XhPass awake(m);
    std::vector<float> E((size_t)T * H); q4_embed(m, tok, T, E.data()); q4_mm_embed(m, S, S.pos, T, E.data());
    for (int t = 0; t < T; t++) for (int s = 0; s < hc; s++) memcpy(g.x_h + ((size_t)t * hc + s) * H, E.data() + (size_t)t * H, sizeof(float) * H);
    int32_t* ph = (int32_t*)g.aux_h; ph[0] = S.pos; ph[1] = ph[2] = ph[3] = 0; float* rec = (float*)(g.aux_h + 16);
    const bool ple = c.ple_layer > 0 && c.ple_layer <= c.n_layers;
    if (ple) {
        if (rows_in) for (int t = 0; t < T; t++) memcpy(rec + (size_t)t * g.auxrec, rows_in + (size_t)t * PE, sizeof(float) * PE);
        else {
            if (!m.ple.codes) { set_err("the PLE table is not attached (fm_q4_ple_open) and no rows were given"); return -1; }
            const double tr0 = now_s();
            std::vector<float> rows((size_t)T * PE); q4_ple_rows(m, tok, T, S.ctx, rows.data());
            tm[1] += now_s() - tr0;
            for (int t = 0; t < T; t++) memcpy(rec + (size_t)t * g.auxrec, rows.data() + (size_t)t * PE, sizeof(float) * PE);
        }
    }
    for (int t = 0; t < T; t++) q4_rope_rec(m, S, S.pos + t, S.pos + t, rec + (size_t)t * g.auxrec + PE);
    const bool beyond = S.pos + T - 1 >= c.idx_budget + c.idx_group - 1;
    if (topk > 0 && !q4_topk_ok(m, topk)) { set_err("top-k on the device: 1 .. 64 (and a vocabulary of at most 262 144)"); return -1; }
    const int cgb = q4_cg_bucket(g, (S.pos + T) / c.idx_group + 1);
    const uint64_t key = (uint64_t)T | ((uint64_t)nlog << 8) | ((uint64_t)(spec ? 1 : 0) << 16) | ((uint64_t)(beyond ? 1 : 0) << 17) | ((uint64_t)topk << 32) | ((uint64_t)cgb << 44);
    const double tp1 = now_s(); tm[0] += tp1 - tp0;
    if (!m.qg->od) { if (!q4_graph_run(m, g, key, [&] { return q4_gpass(m, S, T, spec, nlog, beyond, 0, c.n_layers, topk); })) return -1; }
    else                                                  // experts on demand: stop at each routing, load what it selected
        for (int sg = 0; sg <= c.n_layers; sg++) {
            if (!q4_graph_run(m, g, key | ((uint64_t)(sg + 1) << 20), [&] { return q4_gpass(m, S, T, spec, nlog, beyond, sg, sg, topk); })) return -1;
            if (sg == c.n_layers || !m.qg->L[sg].n_od) continue;
            G.n_sync++; const double tw0 = now_s();
            if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
            m.qg->od_t_wait += now_s() - tw0;
            if (!q4_od_load(m, sg, m.L[sg], m.qg->L[sg], T * c.top_k)) return -1;
        }
    if (logits && nlog > 0 && !G.check(G.api.cuMemcpyDtoHAsync(logits, g.LOGITS, (size_t)nlog * c.vocab * 4, FM_SCOMP(G)), "logits download")) { set_err(G.err); return -1; }
    G.n_sync++; const double tp2 = now_s(); tm[2] += tp2 - tp1;
    if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    tm[3] += now_s() - tp2; tm[8] += 1;
    if (!q4_fk_ok(m) || !q4_xh_ok(m)) return -1;
    if (arg && nlog > 0 && !topk) memcpy(arg, g.out_h, sizeof(int32_t) * nlog);
    if (topk > 0 && nlog > 0) { if (tkv) memcpy(tkv, g.tkv_h, sizeof(float) * nlog * topk); if (tki) memcpy(tki, g.tki_h, sizeof(int32_t) * nlog * topk); }
    g.last_T = T;
    return 0;
}
// ---- Prompt reading by blocks. A block of N rows (N a multiple of Q4_TG, up to Q4_BLK_MAX) goes through the model layer by
// layer instead of pass by pass: for each layer, every chunk of Q4_TG rows in turn -- the recurrent states and the KV caches
// of a layer advance from chunk to chunk exactly as they do from pass to pass -- then the routed experts of the whole block.
// Same kernels on the same inputs in an order that respects every dependency: the bits of the pass-by-pass reading. What
// the block brings is what can then be shared between its rows: an expert selected by several tokens is decoded once
// (q4_gmoe_blk). The buffers that live across the layers are kept per chunk (Q4GState::b*); the others are scratch.
static const int Q4_QSC_GT = 4096;               // groups per tile of the cuBLAS indexer scores
static const int Q4_BLK_MAX = 4096;               // FORMIC_Q4_READ_BLOCK up to this (the default stays 256: 0.26 GB of buffers per state)
static const int Q4_SUB = 64;                   // (historical) rows of a stage; the stage size in force is Q4Gpu::read_sub (FORMIC_Q4_READ_SUB)
// the routed experts of layer `li` for the B chunks of a block at once, grouped by expert, then what q4_moe_b leaves per chunk
// (shared down product, injection of the chunk). The per-chunk buffers are contiguous over the block: pair k of chunk ch is
// pair ch * Q4_TG * top_k + k of the block.
struct Q4WRed { CUdeviceptr P = 0, Y = 0; int nseg = 1, m = 0, W = 0; };
static QRedH q4_wred(const Q4WRed& w, int r0) {                    // the rows [r0, r0 + Q4_TG) of a wide product (r0 a multiple of Q4_TG, W too)
    const int j = r0 / w.W, t0 = r0 - j * w.W;
    return QRedH{ w.nseg > 1 ? w.P + (CUdeviceptr)(((size_t)j * w.nseg * w.W + t0) * w.m * 4) : 0ull, w.Y + (CUdeviceptr)((size_t)r0 * w.m * 4), w.nseg, w.m, w.m, w.W };
}
// nj products of N rows (N a multiple of W) by launches of W rows; job k reads rows of X (stride ldx) and writes Y / P
// types of the cuBLAS products: bf16 matrices and inputs, or fp16 on RTX 20 (q4_unpack and q4_tobf write what the card takes); the products of
// fp32 matrices on the bf16 Tensor Cores (CUBLAS_COMPUTE_32F_FAST_16BF), or in fp32 on RTX 20
static int q4_blas_ty(const GpuBackend& G) { return !Q4_METAL && G.cc_major < 8 ? 2 : 14; }
static int q4_blas_fast(const GpuBackend& G) { return !Q4_METAL && G.cc_major < 8 ? 68 : 75; }
static thread_local Q4GState* q4_tl_blk = nullptr;    // the state whose block is being enqueued (q4_gblock): its cuBLAS buffers
// bf16 weights of a matrix for this block (written out at its first product of the block; nullptr when it cannot be)
static CUdeviceptr q4_blas_w(Q4Model& m, Q4GState& g, const FE8& M) {
    { const auto kt = m.qg->wkeep.find((const void*)&M); if (kt != m.qg->wkeep.end()) return kt->second; }   // kept on the card at load
    for (auto& e : g.wdec_map) if (e.first == (const void*)&M) return g.wdec + e.second;
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg;
    const auto it = K.fmt.find(&M); if (it == K.fmt.end() || it->second > 2 || !M.fvg) return 0;
    const size_t bytes = ((size_t)M.m * M.n * 2 + 255) & ~(size_t)255;
    if (bytes > g.wdec_cap || M.n % 8 || g.wdec_frozen) return 0;       // frozen: what the layer's preparation did not write is read by the engine kernels
    if (g.wdec_used + bytes > g.wdec_cap) { g.wdec_used = 0; g.wdec_map.clear(); }       // a new layer: the area starts over
    FXJobHost h = q4_fxjob(K, M, 0, 0, 0, 0); CUdeviceptr W = g.wdec + g.wdec_used;
    const bool by_pair = K.f_unpack2 && M.n % 64 == 0 && (size_t)h.npairs * 64 == M.n;
    const unsigned units = (unsigned)(((M.m + 31) / 32) * (size_t)(by_pair ? h.npairs : h.nseg));
    { Q4PScope ps(G, K, "blas_unpack"); void* args[] = { &h, &W };
      if (!G.check(G.launch(by_pair ? K.f_unpack2 : K.f_unpack, (units + 7) / 8, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_unpack")) { set_err(G.err); return 0; } G.n_launch++; }
    g.wdec_map.push_back({ (const void*)&M, g.wdec_used }); g.wdec_used += bytes;
    return W;
}
// the products of N rows by cuBLAS: X (fp32, stride ldx) -> bf16, Y [N][m] = X W^T in fp32 (one segment: the consumers read Y)
static bool q4_lin_blas(Q4Model& m, Q4GState& g, const char* lab, const QJ* jobs, int nj, int N, int W, Q4WRed* out) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; CUdeviceptr Wd[6];
    for (int k = 0; k < nj; k++) {
        if ((size_t)N * jobs[k].M->n > g.xb_cap) return false;
        Wd[k] = q4_blas_w(m, g, *jobs[k].M); if (!Wd[k]) return false;
    }
    int last8 = -1, lastbf = -1;                            // the job whose inputs were converted last (8 bits / bf16): q, k, v read the same rows
    for (int k = 0; k < nj; k++) {
        const FE8& M = *jobs[k].M; int n_ = (int)M.n, m_ = (int)M.m, rows = N, ldx = jobs[k].ldx;
        CUdeviceptr X = jobs[k].X, Xb = g.xb;
#if defined(__APPLE__) && defined(FORMIC_METAL)
        if (K.read_i8) {                                    // 8-bit weights of this matrix: the inputs as 8-bit integers, then the 8-bit product
            const auto k8 = K.wkeep8.find((const void*)&M);
            if (k8 != K.wkeep8.end()) {
                int st = 0; g_q4blas.set_stream(g.blas, FM_SCOMP(G));
                if (last8 < 0 || X != jobs[last8].X || ldx != jobs[last8].ldx || n_ != (int)jobs[last8].M->n) {
                    Q4PScope ps(G, K, "blas_tob8"); st = fmm_tob8(g.blas, (unsigned long long)X, ldx, n_, rows); G.n_launch++; last8 = k; }
                if (st == 0) { Q4PScope ps(G, K, lab);
                               st = fmm_gemm_i8(g.blas, m_, N, n_, (unsigned long long)k8->second.first, n_, (unsigned long long)k8->second.second, (unsigned long long)jobs[k].Y, m_, K.blas_rbf ? 1 : 0); }
                if (st != 0) { set_err("8-bit matrix product failed (status " + std::to_string(st) + ")"); return false; }
                out[k] = Q4WRed{ 0, jobs[k].Y, 1, m_, W }; K.n_blas++;
                continue;
            }
        }
#endif
        const bool conv = lastbf < 0 || X != jobs[lastbf].X || ldx != jobs[lastbf].ldx || n_ != (int)jobs[lastbf].M->n; lastbf = k;
        if (conv)                                                                                      // q, k, v read the same rows: converted once
        { Q4PScope ps(G, K, "blas_tobf"); void* args[] = { &X, &ldx, &Xb, &n_, &rows };
          const unsigned gx = (unsigned)std::min<size_t>(4096, ((size_t)N * n_ + 255) / 256);
          if (K.q8sim && K.f_tobq) { if (!G.check(G.launch(K.f_tobq, (unsigned)N, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_tobq")) { set_err(G.err); return false; } }
          else if (!G.check(G.launch(K.f_tobf, gx, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_tobf")) { set_err(G.err); return false; } G.n_launch++; }
        const float al = 1.f, be = 0.f; int st;
        { Q4PScope ps(G, K, lab);
          g_q4blas.set_stream(g.blas, FM_SCOMP(G));
          st = g_q4blas.gemm(g.blas, 1 /* W^T */, 0, m_, N, n_, &al, (const void*)Wd[k], q4_blas_ty(G), n_, (const void*)g.xb, q4_blas_ty(G), n_, &be, (void*)jobs[k].Y, 0 /* fp32 */, m_,
                             68 /* compute fp32 */, -1 /* default algorithm */); }
        if (st != 0) { set_err("cuBLAS GEMM failed (status " + std::to_string(st) + ")"); return false; }
        if (K.f_rbf && K.blas_rbf) { CUdeviceptr Y = jobs[k].Y; unsigned long long ne = (unsigned long long)N * m_; void* args[] = { &Y, &ne };
                       Q4PScope ps(G, K, "blas_round"); const unsigned gx = (unsigned)std::min<unsigned long long>(8192, (ne + 255) / 256);
                       if (!G.check(G.launch(K.f_rbf, gx, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_rbf")) { set_err(G.err); return false; } G.n_launch++; }
        out[k] = Q4WRed{ 0, jobs[k].Y, 1, m_, W }; K.n_blas++;
    }
    return true;
}
static bool q4_dense_blas(Q4Model& m, const char* lab, CUdeviceptr W, int rows, int n, CUdeviceptr X, int ldx, int T, CUdeviceptr Y) {
    Q4Gpu& K = *m.qg; Q4GState* gp = q4_tl_blk;
    if (!K.read_blas || !(K.read_tc || K.read_mtl) || !gp || !gp->blas || !K.f_rbf || K.dense_blas == 0) return false;
    GpuBackend& G = *m.gpu; Q4GState& g = *gp; const float al = 1.f, be = 0.f; int st;
    { Q4PScope ps(G, K, lab);
      g_q4blas.set_stream(g.blas, FM_SCOMP(G));
      st = g_q4blas.gemm(g.blas, 1 /* W^T */, 0, rows, T, n, &al, (const void*)W, 0 /* fp32 */, n, (const void*)X, 0, ldx, &be, (void*)Y, 0, rows,
                         q4_blas_fast(G), K.read_mtl ? -2 /* Metal: outputs rounded to bf16 by the product itself */ : -1); }
    if (st != 0) { K.dense_blas = 0; return false; }                      // not available here: the engine kernel from now on
    if (K.read_mtl) { K.n_blas++; return true; }
    unsigned long long ne = (unsigned long long)T * rows; void* args[] = { &Y, &ne };
    { Q4PScope ps(G, K, "blas_round"); const unsigned gx = (unsigned)std::min<unsigned long long>(8192, (ne + 255) / 256);
      if (!G.check(G.launch(K.f_rbf, gx, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_rbf")) { set_err(G.err); return false; } G.n_launch++; }
    K.n_blas++; return true;
}
static bool q4_lin_wide(Q4Model& m, const char* lab, const QJ* jobs, int nj, int N, int W, Q4WRed* out) {
    Q4Gpu& K = *m.qg; int nseg[6];
    if (K.read_blas && q4_tl_blk && q4_tl_blk->blas && N >= 16 && q4_lin_blas(m, *q4_tl_blk, lab, jobs, nj, N, W, out)) return true;
    if (K.read_blas) K.n_blas_miss++;
    for (int k = 0; k < nj; k++) {
        const FXJobHost h = q4_fxjob(K, *jobs[k].M, 0, jobs[k].ldx, 0, (int)jobs[k].M->m);
        nseg[k] = h.nseg; out[k] = Q4WRed{ jobs[k].P, jobs[k].Y, h.nseg, h.m, W };
    }
    for (int j = 0; j < N / W; j++) {
        QJ jj[6]; QRedH r[6];
        for (int k = 0; k < nj; k++) {
            const size_t mk = jobs[k].M->m;
            jj[k] = QJ{ jobs[k].M, jobs[k].X + (CUdeviceptr)((size_t)j * W * jobs[k].ldx * 4), jobs[k].ldx, jobs[k].Y + (CUdeviceptr)((size_t)j * W * mk * 4),
                        jobs[k].P + (CUdeviceptr)((size_t)j * nseg[k] * W * mk * 4) };
        }
        if (!q4_lin(m, lab, jj, nj, W, r)) return false;
    }
    return true;
}
// W: rows per dense launch when the block is read stage by stage (0: the shared down product chunk by chunk)
// the grouped experts of layer D can run merged (one unit per row tile, no partials): see q4_gmoe_blk
// the routed experts of layer D by q4_mx_run: every expert of the layer a plain F1X4 one on the card (no F1XV, FV2, FX6 / FX8, cache)
static int q4_read_topk(const Q4Model& m) { const Q4Gpu* K = m.qg; return (K && K->read_mtl && K->read_k > 0 && K->read_k < m.c.top_k) ? K->read_k : 0; }
static bool q4_mx_ok(const Q4Gpu& K, const Q4GLayer& D) { return K.read_mx && D.n_fx > 0 && D.n_fv == 0 && D.n_fk == 0 && D.n_fxo == 0 && D.n_xc == 0; }
static bool q4_mseg_ok(const Q4Gpu& K, const Q4GLayer& D) { return ((K.read_tc && K.f_fvc && K.f_fwc) || q4_mx_ok(K, D)) && K.read_mseg && D.n_fk == 0 && D.n_fxo == 0; }
static bool q4_mseg_all(const Q4Model& m) { if (!m.qg->read_group) return false; for (const auto& D : m.qg->L) if (!q4_mseg_ok(*m.qg, D)) return false; return !m.qg->L.empty(); }
// One kind of product of the routed experts of a block on the matrix units -- gate_up (templates D.t13, inputs the MIXED rows of
// the tokens, M = 2 I) or down (D.t2, inputs the EACT rows of the pairs, M = H): the experts by chunks of mx_ch written out in
// bf16 [M][Kc] (q4_unpack_tab) and the groups of the chunk multiplied (Metal: fmm_ggemm on the simdgroup matrices; CUDA: q4_xbg,
// the check of this path). One row per pair, rounded to bf16 (the merged layout of q4_xgt: no partials). The groups (q4_grp,
// at most 64 pairs) are at g.bGRP.
static bool q4_mx_run(Q4Model& m, Q4GState& g, CUdeviceptr tab, int nseg, int M, int Kc, CUdeviceptr X, int ldx, int xpair, CUdeviceptr Y, int np, const char* lab) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); const int E = c.n_exp, KK = c.top_k;
    const unsigned long long ws = (unsigned long long)M * Kc;
    const int maxg = (np + 63) / 64 + E;                     // groups: whole ones, plus at most one partial group per expert
#if defined(__APPLE__) && defined(FORMIC_METAL)
    { const auto k8 = K.mx_keep8.find(tab);                  // its experts are kept as 8-bit integers: one launch on the 8-bit matrix units
      if (k8 != K.mx_keep8.end() && g.blas) {
          Q4PScope ps(G, K, lab);
          g_q4blas.set_stream(g.blas, FM_SCOMP(G));
          const int st = fmm_ggemm_i8(g.blas, (unsigned long long)k8->second.first, (unsigned long long)k8->second.second, 0, E, (long long)ws, M, Kc, (unsigned long long)X, ldx,
                                      (unsigned long long)Y, (unsigned long long)g.bGRP, np, KK, xpair, 1, maxg);
          G.n_launch++;
          if (st != 0) { set_err("block reading: 8-bit expert products failed (status " + std::to_string(st) + ")"); return false; }
          return true;
      } }
    { const auto kt = K.mx_keep.find(tab);                   // the bf16 experts of this layer are kept on the card: one launch, nothing to write out
      if (kt != K.mx_keep.end()) {
          Q4PScope ps(G, K, lab);
          if (g.blas) g_q4blas.set_stream(g.blas, FM_SCOMP(G));
          const int st = fmm_ggemm(g.blas, (unsigned long long)kt->second, 0, E, (long long)ws, M, Kc, (unsigned long long)X, ldx, (unsigned long long)Y, (unsigned long long)g.bGRP, np, KK, xpair, 1, maxg);
          G.n_launch++;
          if (st != 0) { set_err("block reading: grouped expert products failed (status " + std::to_string(st) + ")"); return false; }
          return true;
      } }
#endif
    if (!g.mxw || ws * (unsigned long long)K.mx_ch * 2ull > (unsigned long long)g.mxw_bytes) { set_err("block reading: no room for the bf16 experts"); return false; }
    const unsigned units = (unsigned)(((M + 31) / 32) * (size_t)std::max(1, nseg));
    for (int e0 = 0; e0 < E; e0 += K.mx_ch) {
        const int ne = std::min(K.mx_ch, E - e0), e1 = e0 + ne;
        { CUdeviceptr t = tab, Wb = g.mxw; int ee = e0; unsigned long long w_ = ws; void* args[] = { &t, &ee, &Wb, &w_ };
          Q4PScope ps(G, K, "mx_unpack");
          if (!G.check(G.launch(K.f_unpack_tab, (units + 7) / 8, (unsigned)ne, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_unpack_tab")) { set_err(G.err); return false; }
          G.n_launch++; }
        int st = 0;
        { Q4PScope ps(G, K, lab);
#if defined(__APPLE__) && defined(FORMIC_METAL)
          if (g.blas) g_q4blas.set_stream(g.blas, FM_SCOMP(G));
          st = fmm_ggemm(g.blas, (unsigned long long)g.mxw, e0, e1, (long long)ws, M, Kc, (unsigned long long)X, ldx, (unsigned long long)Y, (unsigned long long)g.bGRP, np, KK, xpair, 1, maxg);
#else
          CUdeviceptr Wb = g.mxw, Xp = X, Yp = Y, Gp = g.bGRP; int a_e0 = e0, a_e1 = e1, a_M = M, a_K = Kc, a_ldx = ldx, a_np = np, a_KK = KK, a_xp = xpair; unsigned long long w_ = ws;
          void* args[] = { &Wb, &a_e0, &a_e1, &w_, &a_M, &a_K, &Xp, &a_ldx, &Yp, &Gp, &a_np, &a_KK, &a_xp };
          if (!K.f_xbg || !G.check(G.launch(K.f_xbg, (unsigned)((M + 255) / 256), (unsigned)maxg, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_xbg")) { set_err(K.f_xbg ? G.err : "q4_xbg missing"); return false; }
#endif
          G.n_launch++; }
        if (st != 0) { set_err("block reading: grouped expert products failed (status " + std::to_string(st) + ")"); return false; }
    }
    return true;
}
static bool q4_gmoe_blk(Q4Model& m, Q4State& S, int li, int B, std::vector<Q4Inj>& prev, int W) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const Q4Layer& Ly = m.L[li]; const Q4GLayer& D = K.L[li];
    const int H = c.hidden, KK = c.top_k, I = c.inter, SI = c.shared_inter, TG = Q4_TG, np = B * TG * KK, T = B * TG;
    K.tag = Ly.attn ? "qsa:" : "gdn:";
    const CUdeviceptr kinds = (D.n_fk || D.n_fv) ? D.kind : 0;
    const bool tc = K.read_tc && K.f_fvc && K.f_fwc;          // Tensor Cores: groups of up to 64 tokens of an expert
    // merged: every expert of the layer in the grouped Tensor-Core kernels -> one unit per row tile for all its segments, the
    // results written once (no partials, nothing to reduce). FORMIC_Q4_READ_MSEG=0: by segments
    const bool mg = q4_mseg_ok(K, D);
    if (!mg && g.pe_small) { set_err("block reading: the expert partials were sized for merged units (reading settings changed)"); return false; }
    // the experts on the matrix units (q4_mx_run): Metal, or the check of that path on CUDA builds
    const bool mx = mg && q4_mx_ok(K, D) && g.mxw;
    if (mg && !mx && !tc) { set_err("block reading: merged experts without their kernels"); return false; }
    const int s13 = mg ? 1 : D.seg13, s2 = mg ? 1 : D.seg2;
    const int nu13 = (2 * I + 31) / 32 * s13, nu2 = (H + 31) / 32 * s2; const CUdeviceptr P1 = s13 > 1 ? g.bPE1 : 0, P2 = s2 > 1 ? g.bPE2 : 0;
    if (D.n_xc && !q4_xc_run(m, D, g.bSEL, np)) return false;
    Q4GrpPH gp{ g.bSEL, kinds, D.t13, g.bGRP, np, c.n_exp, (tc || mx) ? 64 : 8, 0 };
    const CUfunction f_fw = tc ? K.f_fwc : K.f_fwg, f_fv = tc ? K.f_fvc : K.f_fvg;
    if (!q4_launch(m, "q4_grp", K.f_grp, 1, 1, 256, &gp)) return false;
    const int w = K.ewT(T); const uint64_t gmax = K.fwm_gridT(T, G.sms) * (8 / w);
    Q4MkGH a1{ Q4MkH{ D.t13, g.bSEL, np, KK, g.bMIXED, H, 0, g.bYE1, 2 * I, nu13, P1, s13 * 2 * I, kinds, s13, mg ? 3 : 1 }, g.bGRP };
    const unsigned g1 = (unsigned)std::min<uint64_t>(((uint64_t)np * nu13 + w - 1) / w, gmax);
    // the tiled kernel (both kinds in one launch) when the layer runs merged and its segments are whole pairs
    const bool xgt = !mx && mg && K.f_xgt && D.xgt_ok; const unsigned gx = (unsigned)std::max(1, G.sms) * 8;
    if (mx) { if (!q4_mx_run(m, g, D.t13, D.seg13, 2 * I, H, g.bMIXED, H, 0, g.bYE1, np, "mx_gu")) return false; }
    else if (xgt) { if (!q4_launch(m, "q4_xgt_gu", K.f_xgt, gx, 1, 128, &a1)) return false; }
    else {
    if (D.n_fx && (!q4_launch(m, "q4_fwg_gu", f_fw, g1, 1, 32 * w, &a1) || (D.n_fxo && !q4_launch(m, "q4_fwm_gu", K.f_fwm, g1, 1, 32 * w, &a1.p)))) return false;
    if (D.n_fv && !q4_launch(m, "q4_fvg_gu", f_fv, g1, 1, 32 * w, &a1)) return false;
    }
    if (D.n_fk) {
        const int bpj = ((2 * I + 31) / 32 + 31) / 32; MkKH k1{ D.k13, D.kind, g.bSEL, np, KK, g.bMIXED, H, 0, g.bYE1, 2 * I, bpj, P1, D.seg13 * 2 * I, G.dErr };
        if (!q4_launch(m, "q4_fkm_gu", K.f_fkm, (unsigned)(np * bpj), 1, 1024, &k1)) return false;
    }
    EactPH ea{ a1.p, g.bEACT, I };
    { Q4PScope ps(G, K, "q4_eact"); void* args[] = { &ea };
      if (!G.check(G.launch(K.f_eact, (unsigned)((I + 255) / 256), (unsigned)np, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_eact")) { set_err(G.err); return false; } G.n_launch++; }
    Q4MkGH a2{ Q4MkH{ D.t2, g.bSEL, np, KK, g.bEACT, I, 1, g.bYE2, H, nu2, P2, s2 * H, kinds, s2, mg ? 3 : 1 }, g.bGRP };
    const unsigned g2 = (unsigned)std::min<uint64_t>(((uint64_t)np * nu2 + w - 1) / w, gmax);
    if (mx) { if (!q4_mx_run(m, g, D.t2, D.seg2, H, I, g.bEACT, I, 1, g.bYE2, np, "mx_down")) return false; }
    else if (xgt) { if (!q4_launch(m, "q4_xgt_down", K.f_xgt, gx, 1, 128, &a2)) return false; }
    else {
    if (D.n_fx && (!q4_launch(m, "q4_fwg_down", f_fw, g2, 1, 32 * w, &a2) || (D.n_fxo && !q4_launch(m, "q4_fwm_down", K.f_fwm, g2, 1, 32 * w, &a2.p)))) return false;
    if (D.n_fv && !q4_launch(m, "q4_fvg_down", f_fv, g2, 1, 32 * w, &a2)) return false;
    }
    if (D.n_fk) {
        const int bpj = ((H + 31) / 32 + 31) / 32; MkKH k2{ D.k2, D.kind, g.bSEL, np, KK, g.bEACT, I, 1, g.bYE2, H, bpj, P2, D.seg2 * H, G.dErr };
        if (!q4_launch(m, "q4_fkm_down", K.f_fkm, (unsigned)(np * bpj), 1, 1024, &k2)) return false;
    }
    const int npc = TG * KK; Q4WRed wsd;
    if (W) { QJ jd{ Ly.sd, g.bSA, SI, g.wYSD, g.wPSD }; if (!q4_lin_wide(m, "lin_shared_down", &jd, 1, T, W, &wsd)) return false; }
    for (int ch = 0; ch < B; ch++) {                          // per chunk: the shared expert's down product, and the injection left for the next q4_hcn
        const size_t o = (size_t)ch; QRedH rsd;
        if (W) rsd = q4_wred(wsd, ch * TG);
        else {
            const CUdeviceptr SA = g.bSA + o * g.bs[6], YSD = g.bYSD + o * g.bs[11], PSD = g.bPSD + o * g.bs[12];
            QJ jd{ Ly.sd, SA, SI, YSD, PSD };
            if (!q4_lin(m, "lin_shared_down", &jd, 1, TG, &rsd)) return false;
        }
        Q4Inj out{}; out.mode = 2;
        out.dn = Q4MkH{ D.t2, g.bSEL + o * g.bs[3], npc, KK, g.bEACT + o * (size_t)npc * I * 4, I, 1, g.bYE2 + o * (size_t)npc * H * 4, H, nu2, P2 ? g.bPE2 + o * (size_t)npc * s2 * H * 4 : 0, s2 * H, kinds, s2, 0 };
        out.sh = rsd; out.injw = g.bINJ + o * g.bs[8]; prev[ch] = out;
    }
    return true;
}
struct Q4BlkPtr { CUdeviceptr X, AUX, MIXED, SEL, WT, ORD, SA, SGV, INJ, YE2, PE2, YSD, PSD; };
static Q4BlkPtr q4_blk_get(const Q4GState& g) { return Q4BlkPtr{ g.X, g.AUX, g.MIXED, g.SEL, g.WT, g.ORD, g.SA, g.SGV, g.INJ[1], g.YE2, g.PE2, g.YSD, g.PSD }; }
static void q4_blk_set(Q4GState& g, const Q4BlkPtr& p) { g.X = p.X; g.AUX = p.AUX; g.MIXED = p.MIXED; g.SEL = p.SEL; g.WT = p.WT; g.ORD = p.ORD; g.SA = p.SA; g.SGV = p.SGV; g.INJ[1] = p.INJ;
                                                          g.YE2 = p.YE2; g.PE2 = p.PE2; g.YSD = p.YSD; g.PSD = p.PSD; }
static Q4BlkPtr q4_blk_chunk(const Q4GState& g, int c) {
    const CUdeviceptr* b[13] = { &g.bX, &g.bAUX, &g.bMIXED, &g.bSEL, &g.bWT, &g.bORD, &g.bSA, &g.bSGV, &g.bINJ, &g.bYE2, &g.bPE2, &g.bYSD, &g.bPSD }; CUdeviceptr v[13];
    for (int i = 0; i < 13; i++) v[i] = *b[i] + (CUdeviceptr)((size_t)c * g.bs[i]);
    return Q4BlkPtr{ v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12] };
}
// The prompt-reading buffers of a state carved out of the top of the expert pool (12 / 16 GB cards: experts in host memory).
// They are scratch for the duration of one reading call, and the writing needs the pool: before, they were allocated next to
// it and the pool lost their room for good (RTX 3060: 2 033 slots -> 1 228, writing 45 -> 39 tokens/s). One state carves
// (the first one to read by blocks); the pool keeps at least three layers of experts plus 32 slots for its readings.
// FORMIC_Q4_XC_SHARE=0: allocated apart, as before.
static int q4_read_layers(const Q4Model& m); static int q4_read_layers_of(const Q4Model& m, const Q4State& S); static bool q4_gsuper_alloc(Q4Model& m, Q4State& S, size_t rows);
static void q4_xc_carve_init(Q4Model& m, Q4GState& g) {
    Q4Gpu& K = *m.qg;
    if (g.carve_cap || !K.xc || K.xc_carver || g.stream || !K.f_xci || q4_env_int("FORMIC_Q4_XC_SHARE", 1) == 0) return;
    // the pool keeps one layer of them plus 32 slots (the reading layer by layer needs a layer at a time; the copy ahead of
    // the next layer turns itself off below 3 layers): with a context of 131 072 positions an RTX 3060 has 1 150 slots, and
    // keeping 3 layers left no room for the buffers -- allocated beside the pool, they took the last memory (graph launch failed)
    int mx = 0; for (const auto& L : K.L) mx = std::max(mx, L.n_xc);
    const int keep = std::max(64, mx + 32);
    if (K.xc_n <= keep + 16) return;
    g.carve_k = &K; g.carve_top = K.xc_arena + (CUdeviceptr)((size_t)K.xc_n * K.xc_sb); g.carve_cap = (size_t)(K.xc_n - keep) * K.xc_sb; g.carve_used = 0;
    K.xc_carver = &g; K.xc_n_pf = K.xc_n;
}
// a buffer of the prompt reading: carved when this state carves and there is room, else its own allocation
static bool q4_balloc(Q4Model& m, Q4GState& g, CUdeviceptr& p, size_t bytes) {
    if (g.carve_cap) {
        const size_t b = (std::max<size_t>(bytes, 64) + 255) & ~(size_t)255;
        if (g.carve_used + b <= g.carve_cap) {
            g.carve_used += b; p = g.carve_top - (CUdeviceptr)g.carve_used;
            Q4Gpu& K = *m.qg; K.xc_n_pf = (int)((p - K.xc_arena) / K.xc_sb);   // slots wholly below the carved region
            return true;
        }
    }
    // beside the pool: only if 0.6 GB stay free (cuBLAS and the graphs allocate at their first use); else no buffer, and the
    // state reads pass by pass (slower) instead of failing at a graph launch
    if (g.fit_strict) { set_err("no room for the reading buffers in the expert pool"); return false; }
    if (g.carve_cap) { size_t fr = 0, tot = 0; m.gpu->api.cuMemGetInfo(&fr, &tot); if ((double)fr < (double)bytes + 0.6e9) { set_err("no room for the reading buffers"); return false; } }
    return q4_galloc(*m.gpu, g.allocs, p, bytes, &g.dev_bytes);
}
// before a reading of the carving state: the slots of its region hold none of the experts the cache knows and are not taken
// (marked); before a pass of the writing, or the reading of another state: they are slots again (nothing kept in the region)
static bool q4_xc_mark(Q4Model& m, int s0, int s1, uint32_t st, int live) {
    Q4Gpu& K = *m.qg; if (s0 >= s1 && live == 0) return true;
    XciPH p{ K.xc_cmap, K.xc_owner, K.xc_stamp, K.xc_ref, s0, s1, st, live, K.xc_ctl };
    return q4_launch(m, "q4_xci", K.f_xci, (unsigned)std::max(1, std::min(64, (s1 - s0 + 255) / 256)), 1, 256, &p);
}
static bool q4_xc_carve_take(Q4Model& m, Q4GState& g, bool reading) {
    Q4Gpu& K = *m.qg;
    if (!K.xc || !K.f_xci || K.xc_sweep) return true;
    const bool want = reading && g.carve_cap && K.xc_carver == &g && K.xc_n_pf < K.xc_n;
    if (want == K.xc_held) return true;
    if (!q4_xc_mark(m, K.xc_n_pf, K.xc_n, want ? 0xffffffffu : 0u, 0)) return false;
    K.xc_held = want; return true;
}
// the block buffers were made for other reading settings (merged experts on / off, e.g. FORMIC_Q4_READ_TC changed live by
// the tuning): made again (the old ones stay with the state), the graphs and the cuBLAS handle with them
static void q4_gblk_drop(Q4GState& g) {
    for (auto& kv : g.graphs) if (kv.second.ex) g.G->api.cuGraphExecDestroy(kv.second.ex);
    g.graphs.clear();
    if (g.blas && g_q4blas.ok) { g_q4blas.destroy(g.blas); g.blas = nullptr; }
    g.blk_cap = 0; g.wide_ok = false; g.w_rows = 0; g.s_rows = 0; g.s_fail = false; g.mtp_blk_ok = false; g.wdec_cap = g.xb_cap = 0; g.wdec_used = 0; g.wdec_map.clear();
    if (g.carve_cap) g.carve_used = 0;
}
static void q4_gblk_recheck(Q4Model& m, Q4State& S) {
    if (!S.g || !S.g->blk_cap || S.g->pe_small == q4_mseg_all(m)) return;
    q4_gblk_drop(*S.g);
}
static bool q4_gblk_alloc(Q4Model& m, Q4State& S, int chunks) {
    Q4GState& g = *S.g; if (g.blk_cap >= chunks) return true;     // a larger block than before: new buffers (the old ones are freed with the state)
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; fm_q4_config c = q4_cfg(m); { const int rk = q4_read_topk(m); if (rk > 0) c.top_k = rk; }   // (the block buffers: for the experts of the reading)
    const int TG = Q4_TG, H = c.hidden, hc = c.hc_count, HC = hc * H, np = TG * c.top_k, SI = c.shared_inter;
    // the routed experts on the matrix units (q4_mx_run): their bf16 area first, as it decides whether the experts run merged;
    // without the room for it the model goes back to the engine's grouped kernels (the other states are rebuilt by q4_gblk_recheck)
    if (K.read_mx && !g.mxw) {
        const size_t b = (size_t)K.mx_ch * std::max((size_t)2 * c.inter * H, (size_t)H * c.inter) * 2;
        if (q4_balloc(m, g, g.mxw, b)) g.mxw_bytes = b; else { g.mxw = 0; K.read_mx = false; set_err(""); }
    }
    // every layer's experts merged (q4_mseg_ok): no partials of the expert products -- a quarter of the buffers of a row
    const bool pes = q4_mseg_all(m); const int seg2b = pes ? 1 : K.seg2, seg13b = pes ? 1 : K.seg13; g.pe_small = pes;
    const size_t bs[13] = { (size_t)TG * HC * 4, 16 + (size_t)TG * g.auxrec * 4, (size_t)TG * H * 4, (size_t)np * 4, (size_t)np * 4, (size_t)np * 4, (size_t)TG * SI * 4, (size_t)TG * 4,
                            (size_t)TG * hc * 4, (size_t)np * H * 4, pes ? 32 : (size_t)np * seg2b * H * 4, (size_t)TG * H * 4, (size_t)K.psd_seg * TG * H * 4 };
    CUdeviceptr* b[13] = { &g.bX, &g.bAUX, &g.bMIXED, &g.bSEL, &g.bWT, &g.bORD, &g.bSA, &g.bSGV, &g.bINJ, &g.bYE2, &g.bPE2, &g.bYSD, &g.bPSD };
    const int npf0 = K.xc_n_pf; q4_xc_carve_init(m, g);
    for (int i = 0; i < 13; i++) { g.bs[i] = (bs[i] + 31) & ~(size_t)31; if (!q4_balloc(m, g, *b[i], g.bs[i] * chunks)) return false; }
    {   // stage-by-stage buffers; when they do not fit, the block is read chunk by chunk (wide_ok stays false)
        const size_t rall = (size_t)TG * chunks, rows = std::min<size_t>(rall, (size_t)K.read_sub), R = c.hc_lowrank, nv = c.lin_nv, VD = nv * c.lin_dv, C = 2 * (size_t)c.lin_nk * c.lin_dk + VD, QD = (size_t)c.n_heads * c.head_dim,
                     KVD = (size_t)c.n_kv * c.head_dim, IQD = (size_t)(c.idx_heads + 1) * c.idx_hd, mA = std::max({ C, 2 * QD, (size_t)H }), mB = std::max({ VD, KVD, (size_t)H });
        struct { CUdeviceptr* p; size_t n; } w[] = {
            { &g.wHN, rows * HC }, { &g.wSD, rows * R }, { &g.wYD, rows * R }, { &g.wPD, K.pd_seg * rows * R }, { &g.wYU, rows * HC }, { &g.wPU, K.pu_seg * rows * HC },
            { &g.wINJ0, rows * hc }, { &g.wYA, rows * mA }, { &g.wPA, K.pa_seg * rows * mA }, { &g.wYB, rows * mB }, { &g.wPB, K.pb_seg * rows * mB }, { &g.wYC, rows * KVD },
            { &g.wPC, K.pc_seg * rows * KVD }, { &g.wYO, rows * H }, { &g.wPO, K.po_seg * rows * H }, { &g.wCORE, rows * std::max(VD, QD) }, { &g.wIQ, rows * IQD },
            { &g.wYSG, rows * SI }, { &g.wPSG, K.psg_seg * rows * SI }, { &g.wYSU, rows * SI }, { &g.wPSU, K.psg_seg * rows * SI }, { &g.wRLG, rows * (size_t)c.n_exp },
            { &g.wYSD, rall * H }, { &g.wPSD, K.psd_seg * rall * H },
            { &g.wGV, rows * VD }, { &g.wGZ, rows * VD }, { &g.wGO, rows * VD }, { &g.wGQ, rows * (size_t)c.lin_nk * c.lin_dk }, { &g.wGK, rows * (size_t)c.lin_nk * c.lin_dk }, { &g.wGG, rows * nv * 2 },
            { &g.wQR, rows * QD }, { &g.wVIS, rows * (size_t)(c.idx_budget + c.idx_group) }, { &g.wNVIS, rows },
            { &g.wASC, K.read_mtl ? rows * (size_t)c.n_heads * g.maxk : 0 }, { &g.wAPART, K.read_mtl ? rows * (size_t)c.n_heads * g.nbmax * c.head_dim : 0 },
            { &g.wIQN, rows * (size_t)c.idx_heads * c.idx_hd }, { &g.wSCG, rows * (size_t)(g.max_ctx / c.idx_group + 1) },
            { &g.wQSC, K.read_blas ? rows * (size_t)c.idx_heads * Q4_QSC_GT : 0 },
            { &g.wPKEY, (c.ple_layer > 0 && K.read_blas) ? rows * HC : 0 }, { &g.wPVAL, (c.ple_layer > 0 && K.read_blas) ? rows * (size_t)H : 0 },
            { &g.wPROW, (c.ple_layer > 0 && K.read_blas) ? rows * (size_t)c.ple_embed : 0 },
            { &g.wGA, K.read_blas ? rows * (size_t)nv : 0 }, { &g.wGB, K.read_blas ? rows * (size_t)nv : 0 } };
        bool okw = true;
        for (auto& e : w) if (okw && !q4_balloc(m, g, *e.p, std::max<size_t>(e.n, 16) * 4)) okw = false;
        g.wide_ok = okw; g.w_rows = okw ? (int)rows : 0; if (!okw) set_err("");
        // Metal: the dense attention of a stage (scores and probabilities of every (row, head) against the keys [0, L), L up to
        // ad_lmax); without the room for them the four attention kernels keep the work
        g.ad_lmax = 0;
        if (okw && K.ad_max > 0 && K.f_asd && !g.wAS) {
            int lm = 2048; while (lm < K.ad_max && lm < g.max_ctx) lm *= 2;
            lm = std::min(lm, g.max_ctx);
            const size_t rh = rows * (size_t)c.n_heads;
            if (q4_balloc(m, g, g.wAQB, rh * c.head_dim * 2) && q4_balloc(m, g, g.wAO, rh * c.head_dim * 4) && q4_balloc(m, g, g.wAS, rh * (size_t)lm * 4) && q4_balloc(m, g, g.wAP, rh * (size_t)lm * 2 + 64)) g.ad_lmax = lm;
            else { g.wAS = 0; set_err(""); }
        } else if (g.wAS && g.wAP) { int lm = 2048; while (lm < K.ad_max && lm < g.max_ctx) lm *= 2; g.ad_lmax = std::min(lm, g.max_ctx); }
        // cuBLAS products (states reading by blocks of 256 rows or more): handle, 32 MB of workspace, the bf16 weight area, the
        // bf16 inputs of the largest product (8 192 columns for the stage rows, the whole block for the shared expert)
        if (okw && K.read_blas && !g.blas && q4_read_block_of(m, S) >= 256) {
            const size_t xbe = std::max<size_t>((size_t)K.read_sub, rall) * 8192;
            void* h = nullptr;
            if (g_q4blas.create(&h) == 0) {
                if (q4_balloc(m, g, g.blas_ws, (size_t)32 << 20) && q4_balloc(m, g, g.wdec, K.blas_mb << 20)
                    && q4_balloc(m, g, g.xb, xbe * 2) && g_q4blas.set_ws(h, (void*)g.blas_ws, (size_t)32 << 20) == 0) {
                    g.blas = h; g.wdec_cap = K.blas_mb << 20; g.xb_cap = xbe;
                } else { g_q4blas.destroy(h); set_err(""); }
            }
        } else if (okw && g.blas) {                         // a larger block: the bf16 inputs of its whole-block products
            const size_t xbe = std::max<size_t>((size_t)K.read_sub, rall) * 8192;
            if (xbe > g.xb_cap) { CUdeviceptr nx = 0; if (q4_balloc(m, g, nx, xbe * 2)) { g.xb = nx; g.xb_cap = xbe; } else set_err(""); }
        }
        g.mtp_blk_ok = false;
        if (okw && m.mtp_on && g.blas) {
            void* p0 = nullptr; void* p1 = nullptr;
            if (q4_balloc(m, g, g.wHNM, rows * HC * 4) && q4_balloc(m, g, g.wEN, rows * H * 4)
                && q4_balloc(m, g, g.bME, rall * H * 4) && q4_balloc(m, g, g.bMAUX, g.bs[1] * chunks)
                && G.api.cuMemAllocHost(&p0, rall * H * 4) == 0 && (g.pinned.push_back(p0), G.api.cuMemAllocHost(&p1, g.bs[1] * chunks) == 0)) {
                g.pinned.push_back(p1); g.bme_h = (float*)p0; g.bmaux_h = (uint8_t*)p1; g.mtp_blk_ok = true;
            } else set_err("");
        }
    }
    const size_t npb = (size_t)np * chunks, I = (size_t)c.inter;
    if (!q4_balloc(m, g, g.bYE1, npb * 2 * I * 4) || !q4_balloc(m, g, g.bPE1, pes ? 64 : npb * seg13b * 2 * I * 4)      // (every layer merged: no partial results)
       
        || !q4_balloc(m, g, g.bEACT, npb * I * 4) || !q4_balloc(m, g, g.bGRP, (16 + npb * 10) * 4)) return false;
    // the group buffers of the reading layer by layer with them (carved once: a later carve would move the slot limit under
    // graphs already captured); a carve that moved the limit drops the graphs of this state
    if (g.carve_cap && q4_read_layers(m) > 0) q4_gsuper_alloc(m, S, (size_t)q4_read_layers_of(m, S));
    if (g.carve_cap && npf0 != 0 && npf0 != K.xc_n_pf) { for (auto& kv : g.graphs) if (kv.second.ex) G.api.cuGraphExecDestroy(kv.second.ex); g.graphs.clear(); }
    void* p0 = nullptr; void* p1 = nullptr;
    if (!G.check(G.api.cuMemAllocHost(&p0, g.bs[0] * chunks), "pinned host buffer") || !G.check(G.api.cuMemAllocHost(&p1, g.bs[1] * chunks), "pinned host buffer")) { set_err(G.err); return false; }
    g.pinned.push_back(p0); g.pinned.push_back(p1); g.bx_h = (float*)p0; g.baux_h = (uint8_t*)p1; g.blk_cap = chunks;
    return true;
}
// the block size in force (rows; 0: reading by passes): FORMIC_Q4_READ_BLOCK, a multiple of Q4_TG up to Q4_BLK_MAX
// Metal: the block reading also runs with experts on demand (FORMIC_Q4_OD_BLOCK=0: by passes, as elsewhere) when the cache holds
// the experts of a whole layer: the block stops after each routing and loads what all its rows selected (q4_gblock)
static bool q4_od_blk(const Q4Model& m) {
    return Q4_METAL && m.qg && m.qg->od && q4_env_int("FORMIC_Q4_OD_BLOCK", 1) != 0 && (int)m.qg->od_slots.size() >= q4_cfg(m).n_exp;
}
static int q4_read_block(const Q4Model& m) { return m.qg && (!m.qg->od || q4_od_blk(m)) ? m.qg->read_block : 0; }
// rows per block for one state: the model's, or less when the state asked for it (fm_q4_state_read_block: the side slot of a
// server reads by blocks of 64 rows, half the buffers of a block of 256)
static int q4_read_block_of(const Q4Model& m, const Q4State& S) {
    const int rb = q4_read_block(m); if (S.read_cap < 0) return 0;
    return S.read_cap > 0 ? std::min(rb, std::max(2 * Q4_TG, (S.read_cap / Q4_TG) * Q4_TG)) : rb;
}
// ---- A layer of a block, stage by stage. Inside a layer nothing links the rows of a block but the recurrence of the Gated
// DeltaNet and the caches of the attention; everything else is row by row. So each dense product is launched ONCE for the
// whole block, W rows per launch (one decode of the weights for W rows instead of Q4_TG), and the kernels that follow read
// their window of Q4_TG rows in it: the partials of a launch of W tokens sit at P[(seg * W + t) * m + row], and QRed only uses
// its field T as that stride -- a window is P + t0 * m with T = W. Same kernels, same values, same order: same bits.
// rows per launch of the row kernels of a layer read stage by stage: the W rows of one dense launch (their partials share one
// QRed window, P + t0 * m with T = W), Q4_TG when FORMIC_Q4_READ_ROWS=0 (one launch per chunk, as before). The per-chunk buffers
// (b*, w*) are contiguous over the block, so a group of chunks is addressed from its first chunk.
static int q4_row_group(const Q4Gpu& K, int W, int N) { return K.read_rows && W > Q4_TG && N % W == 0 ? W : Q4_TG; }
// one hyper-connection for the block (generic path of q4_hc_g): HN rows -> MIXED rows
static bool q4_hc_blk(Q4Model& m, Q4State& S, const Q4HC& h, int ch0, int B, int W) {
    Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, hc = c.hc_count, HC = hc * H, R = c.hc_lowrank, TG = Q4_TG, N = B * TG;
    QJ jd{ h.down, g.wHN, HC, g.wYD, g.wPD }; Q4WRed wd, wu;
    if (!q4_lin_wide(m, "lin_hc_down", &jd, 1, N, W, &wd)) return false;
    // the row kernels by groups of GW rows (q4_hcs, q4_mix: one block per row), the rows of one dense launch: a launch per chunk of
    // 8 rows kept 8 blocks on the card (measured on the RTX 3090: 40 800 launches of each for 4 096 tokens). Same rows, same values.
    // cuBLAS products (one segment, rows contiguous): the row kernels take the whole stage in one launch
    const int GW = q4_row_group(K, W, N), GWd = wd.nseg <= 1 ? N : GW;
    for (int r0 = 0; r0 < N; r0 += GWd) {
        HcsPH sp{ q4_wred(wd, r0), g.wSD + (CUdeviceptr)((size_t)r0 * R * 4), R, hc };
        if (!q4_launch(m, "q4_hcs", K.f_hcs, GWd, 1, 256, &sp)) return false;
    }
    QJ ju{ h.up, g.wSD, R, g.wYU, g.wPU };
    if (!q4_lin_wide(m, "lin_hc_up", &ju, 1, N, W, &wu)) return false;
    const int GWu = wu.nseg <= 1 ? N : GW;
    for (int r0 = 0; r0 < N; r0 += GWu) {
        MixPH x{ q4_wred(wu, r0), g.wHN + (CUdeviceptr)((size_t)r0 * HC * 4), g.bMIXED + (CUdeviceptr)((size_t)(ch0 + r0 / TG) * g.bs[2]), H, hc };
        if (!q4_launch(m, "q4_mix", K.f_mix, GWu, 1, 1024, &x)) return false;
    }
    return true;
}
// layer sg (0 .. L - 1) for the chunks [ch0, ch0 + B) of a block: from the injection of the previous MoE (prev) to the routing.
// The stage buffers (w*) hold these chunks only, from their first row; the block buffers (b*) hold the whole block.
// the indexer scores of the N stage rows (queries wIQN, positions from g.AUX) against the groups [0, cgc) of the cache slot, by
// tiles of Q4_QSC_GT groups: an fp32 GEMM (the dot products) then q4_qsum. Before: q4_qsc, one warp per (row, group) with FFMA,
// 0.46 s of 14.5 at 8K on an RTX 3060 and quadratic in the prompt. Returns false when it cannot (the caller uses q4_qsc).
static bool q4_qsc_blas(Q4Model& m, Q4GState& g, int slot, int N, int cgc) {
    Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); GpuBackend& G = *m.gpu;
    if (!K.read_blas || !g.blas || !g.wQSC || !K.f_qsum || K.qsc_blas == 0 || N > g.w_rows) return false;
    const int ih = c.idx_heads, ihd = c.idx_hd; const float al = 1.f, be = 0.f;
    if (g.kg_cap > 0) cgc = std::min(cgc, g.kg_cap);         // (this product reads every key of the grid, the ones after the text too)
    for (int g0 = 0; g0 < cgc; g0 += Q4_QSC_GT) {
        const int ng = std::min(Q4_QSC_GT, cgc - g0); int st;
        { Q4PScope ps(G, K, "lin_qsc");
          g_q4blas.set_stream(g.blas, FM_SCOMP(G));
          st = g_q4blas.gemm(g.blas, 1, 0, ng, N * ih, ihd, &al, (const void*)(g.kg[slot] + (CUdeviceptr)((size_t)g0 * ihd * 4)), 0, ihd, (const void*)g.wIQN, 0, ihd,
                             &be, (void*)g.wQSC, 0, Q4_QSC_GT, 68 /* fp32 */, -1); }
        if (st != 0) { K.qsc_blas = 0; return g0 == 0 ? false : (set_err("cuBLAS indexer scores failed"), false); }
        QsumPH q{ g.wQSC, Q4_QSC_GT, ih, c.idx_group, c.idx_budget / c.idx_group, g0, ng, g.AUX, g.wSCG, g.max_ctx / c.idx_group + 1, __builtin_sqrtf((float)ihd) };
        if (!q4_launch(m, "q4_qsum", K.f_qsum, (unsigned)N, (unsigned)std::max(1, std::min(16, (ng + 255) / 256)), 256, &q)) return false;
    }
    return true;
}
static bool q4_ple_batch(Q4Model& m, Q4GState& g, const Q4GLayer& D, int ch0, int B) {
    Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m); GpuBackend& G = *m.gpu;
    if (!K.read_blas || !(K.read_tc || K.read_mtl) || !g.blas || !g.wPKEY || !g.wPVAL || !g.wPROW || !K.f_rbf || !K.f_pleg || B * Q4_TG > g.w_rows) return false;
    const int H = c.hidden, HC = c.hc_count * H, PE = c.ple_embed, TG = Q4_TG, N = B * TG; const float al = 1.f, be = 0.f;
    {   CUdeviceptr src = g.bAUX + (CUdeviceptr)((size_t)ch0 * g.bs[1]), dst = g.wPROW; unsigned long long bs1f = g.bs[1] / 4; int ar = g.auxrec, pe = PE, nr = N;
        void* args[] = { &src, &bs1f, &ar, &pe, &nr, &dst };
        if (!G.check(G.launch(K.f_pleg, (unsigned)std::min<long long>(4096, ((long long)N * PE + 255) / 256), 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_pleg")) { set_err(G.err); return false; } G.n_launch++; }
    int st;
    { Q4PScope ps(G, K, "q4_dense_ple"); g_q4blas.set_stream(g.blas, FM_SCOMP(G));
      st = g_q4blas.gemm(g.blas, 1, 0, HC, N, PE, &al, (const void*)D.ple_key, 0, PE, (const void*)g.wPROW, 0, PE, &be, (void*)g.wPKEY, 0, HC, q4_blas_fast(G), -1);
      if (st == 0) st = g_q4blas.gemm(g.blas, 1, 0, H, N, PE, &al, (const void*)D.ple_value, 0, PE, (const void*)g.wPROW, 0, PE, &be, (void*)g.wPVAL, 0, H, q4_blas_fast(G), -1); }
    if (st != 0) return false;
    CUdeviceptr Y[2] = { g.wPKEY, g.wPVAL }; const unsigned long long ne[2] = { (unsigned long long)N * HC, (unsigned long long)N * H };
    for (int i = 0; i < 2; i++) { CUdeviceptr y = Y[i]; unsigned long long n_ = ne[i]; void* args[] = { &y, &n_ };
        if (!G.check(G.launch(K.f_rbf, (unsigned)std::min<unsigned long long>(8192, (n_ + 255) / 256), 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_rbf")) { set_err(G.err); return false; } G.n_launch++; }
    return true;
}
static bool q4_gblock_layer(Q4Model& m, Q4State& S, int sg, int ch0, int B, int W, bool beyond, std::vector<Q4Inj>& prev) {
    Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const Q4Layer& Ly = m.L[sg]; const Q4GLayer& D = K.L[sg];
    const int H = c.hidden, hc = c.hc_count, HC = hc * H, KK = c.top_k, SI = c.shared_inter, TG = Q4_TG, N = B * TG, E = c.n_exp;
    const int nv = c.lin_nv, VD = nv * c.lin_dv, QD = c.n_heads * c.head_dim, IQD = (c.idx_heads + 1) * c.idx_hd;
    K.tag = Ly.attn ? "qsa:" : "gdn:";
    const Q4BlkPtr own = q4_blk_get(g); const CUdeviceptr oHN = g.HN, oINJ0 = g.INJ[0], oIQ = g.IQ, oRLG = g.RLG, oCORE = g.CORE;
    const CUdeviceptr MIX0 = g.bMIXED + (CUdeviceptr)((size_t)ch0 * g.bs[2]);       // MIXED rows of these chunks
    auto chunk = [&](int ch, int core_ld) {
        q4_blk_set(g, q4_blk_chunk(g, ch0 + ch)); const size_t r0 = (size_t)ch * TG;
        g.HN = g.wHN + (CUdeviceptr)(r0 * HC * 4); g.INJ[0] = g.wINJ0 + (CUdeviceptr)(r0 * hc * 4); g.IQ = g.wIQ + (CUdeviceptr)(r0 * IQD * 4);
        g.RLG = g.wRLG + (CUdeviceptr)(r0 * E * 4); g.CORE = g.wCORE + (CUdeviceptr)(r0 * core_ld * 4);
    };
    auto done = [&](bool ok) { q4_blk_set(g, own); g.HN = oHN; g.INJ[0] = oINJ0; g.IQ = oIQ; g.RLG = oRLG; g.CORE = oCORE; return ok; };
    const int cld = Ly.attn ? QD : VD;
    // row kernels by groups of GW rows (q4_row_group): a group is addressed from its first chunk; the injection of the previous
    // MoE of a group is that of its first chunk with T = GW rows (its pairs, weights and shared-expert window follow contiguously)
    const int GW = q4_row_group(K, W, N);
    // 1. [PLE], injection of the previous MoE, norms of the attention hyper-connection (and its injection weights)
    if (Ly.ple || GW == TG) {
        // the PLE keys / values of every chunk of the stage by one GEMM each on the rows gathered (q4_pleg; the rows of a chunk follow its
        // header; the chunks are bs[1] apart): before, two GEMMs of 8 rows per chunk (RTX 3060, 8K: 0.29 s of 8.9)
        const bool pb = Ly.ple && q4_ple_batch(m, g, D, ch0, B);
        for (int ch = 0; ch < B; ch++) {
            chunk(ch, cld);
            if (Ly.ple) {
                if (prev[ch0 + ch].mode && !q4_hcn_g(m, g, prev[ch0 + ch], g.X, TG, 0, 0, 0, false)) return done(false);
                prev[ch0 + ch] = Q4Inj{};
                if (!q4_ple_g(m, g, D, g.X, TG, g.AUX, 0, pb ? g.wPKEY + (CUdeviceptr)((size_t)ch * TG * HC * 4) : 0, pb ? g.wPVAL + (CUdeviceptr)((size_t)ch * TG * H * 4) : 0)) return done(false);
            }
            if (!q4_hcn_g(m, g, prev[ch0 + ch], g.X, TG, D.hca.norm, D.hca.inj, g.INJ[0])) return done(false);
        }
    } else {
        const int GWi = (prev[ch0].mode == 0 || prev[ch0].sh.nseg <= 1) ? N : GW;     // the previous MoE's shared down by cuBLAS: contiguous
        for (int r0 = 0; r0 < N; r0 += GWi) {
            chunk(r0 / TG, cld);
            if (!q4_hcn_g(m, g, prev[ch0 + r0 / TG], g.X, GWi, D.hca.norm, D.hca.inj, g.INJ[0])) return done(false);
        }
    }
    // 2. hyper-connection -> MIXED
    if (!q4_hc_blk(m, S, Ly.hca, ch0, B, W)) return done(false);
    if (!q4df_capture(m, g, sg, MIX0, N, q4_blk_chunk(g, ch0).AUX)) return done(false);
    // 3. attention: its projections for the block, the recurrence / the caches chunk after chunk, the output projection for the block
    Q4WRed wo;
    if (!Ly.attn) {
        QJ ji[2] = { { Ly.qkv, MIX0, H, g.wYA, g.wPA }, { Ly.z, MIX0, H, g.wYB, g.wPB } }; Q4WRed wr[2];
        if (!q4_lin_wide(m, "lin_gdn_in", ji, 2, N, W, wr)) return done(false);
        // the recurrence: one launch per group of W rows (the rows of one dense launch), the heads by groups of at most one
        // per multiprocessor (FORMIC_Q4_GDN_HEADS: 0 = automatic, else heads per launch)
        // (cuBLAS products: one segment, rows contiguous -> the whole stage in one launch of each kernel)
        const int hp = K.gdn_heads > 0 ? K.gdn_heads : std::max(1, m.gpu->sms);
        const int GW = (wr[0].nseg <= 1 && wr[1].nseg <= 1 && N <= g.w_rows) ? N : K.gdn_rows > 0 ? std::min(W, K.gdn_rows) : W;
        for (int r0 = 0; r0 < N; r0 += GW) {
            chunk(r0 / TG, cld); const QRedH r[2] = { q4_wred(wr[0], r0), q4_wred(wr[1], r0) };
            if (!q4_gdn_core(m, g, Ly, D, g.MIXED, GW, 0, r, hp, K.read_tc || K.read_mtl)) return done(false);
        }
        QJ jo{ Ly.out, g.wCORE, VD, g.wYO, g.wPO };
        if (!q4_lin_wide(m, "lin_gdn_out", &jo, 1, N, W, &wo)) return done(false);
    } else {
        QJ j3[3] = { { Ly.q, MIX0, H, g.wYA, g.wPA }, { Ly.k, MIX0, H, g.wYB, g.wPB }, { Ly.v, MIX0, H, g.wYC, g.wPC } }; Q4WRed w3[3];
        if (!q4_lin_wide(m, "lin_qsa_qkv", j3, 3, N, W, w3)) return done(false);
        if (!q4_dense_g(m, "q4_dense_idx", D.idx_qk, IQD, H, MIX0, H, N, g.wIQ, IQD)) return done(false);
        const bool atc = K.read_tc && K.read_atc && K.f_atc && g.wQR && c.head_dim == 256 && c.n_kv > 0 && c.n_heads == 8 * c.n_kv;
        const int ldvis = c.idx_budget + c.idx_group;
        // the indexer selection of the whole stage in one launch, once every row's keys are in the caches (each row only scores
        // the groups complete at its position: same values as chunk by chunk); FORMIC_Q4_READ_BSEL=0: chunk by chunk
        // Metal (no Tensor Cores): the same staging -- the preparation and the indexer selection of the whole stage in one launch
        // each, then the four attention kernels of the engine (q4_asc, q4_asm, q4_aval, q4_aout: exact on their inputs) for the N
        // rows at once instead of chunk by chunk (Apple M5 Max: they were 23 % of the GPU time of a reading, in 5 launches per
        // chunk of 8 rows). Needs the one-segment products of the matrix units (the gate rows are then read in place).
        const bool atm = !atc && K.read_mtl && K.read_atc && g.wQR && g.wASC && g.wAPART && w3[0].nseg <= 1 && w3[1].nseg <= 1 && w3[2].nseg <= 1;
        const bool bsel = (atc || atm) && beyond && g.wIQN && g.wSCG && K.read_bsel;
        const CUdeviceptr oIQN = g.IQN; const int nq = c.idx_heads * c.idx_hd;
        // with one-segment products (cuBLAS) the preparation of the whole stage in one launch: the rope records of row t are in
        // chunk t / 8, bs[1] bytes apart (q4_qprep with ldc)
        const bool bprep = (atc || atm) && (bsel || !beyond) && g.wIQN && w3[0].nseg <= 1 && w3[1].nseg <= 1 && w3[2].nseg <= 1 && K.read_bprep;
        if (bprep) {                                          // (the index queries of every row go to the stage buffer, selection or not)
            chunk(0, cld); g.IQN = g.wIQN;
            const QRedH rq = q4_wred(w3[0], 0), rkv[2] = { q4_wred(w3[1], 0), q4_wred(w3[2], 0) };
            if (!q4_qsa_core(m, g, D, Ly.slot, N, 0, g.AUX, beyond, rq, rkv, g.wQR, g.wVIS, g.wNVIS, true, (int)(g.bs[1] / 4))) { g.IQN = oIQN; return done(false); }
        }
        else for (int ch = 0; ch < B; ch++) {
            chunk(ch, cld); const QRedH rq = q4_wred(w3[0], ch * TG), rkv[2] = { q4_wred(w3[1], ch * TG), q4_wred(w3[2], ch * TG) }; const size_t r0 = (size_t)ch * TG;
            if (bsel) g.IQN = g.wIQN + (CUdeviceptr)(r0 * nq * 4);
            if (atc || atm) { if (!q4_qsa_core(m, g, D, Ly.slot, TG, 0, g.AUX, beyond, rq, rkv, g.wQR + (CUdeviceptr)(r0 * QD * 4), g.wVIS + (CUdeviceptr)(r0 * ldvis * 4), g.wNVIS + (CUdeviceptr)(r0 * 4), bsel)) { g.IQN = oIQN; return done(false); } }
            else if (!q4_qsa_core(m, g, D, Ly.slot, TG, 0, g.AUX, beyond, rq, rkv)) return done(false);
        }
        g.IQN = oIQN;
        if (bsel) {
            chunk(0, cld);
            QselPH s{ g.wIQN, g.kg[Ly.slot], g.AUX, 0, c.idx_heads, c.idx_hd, c.idx_group, c.idx_budget / c.idx_group, g.wSCG, g.max_ctx / c.idx_group + 1, g.wVIS, g.wNVIS, ldvis };
            const int cgc = std::min(g.max_ctx / c.idx_group + 1, std::max(1, g.cg_cap));
            if (!q4_qsc_blas(m, g, Ly.slot, N, cgc) && !q4_launch(m, "q4_qsc", K.f_qsc, N, (unsigned)((cgc + 31) / 32), 1024, &s)) return done(false);
            if (!q4_launch(m, "q4_qsel", K.f_qsel, N, 1, 1024, &s)) return done(false);
        }
        if (atc) {                                            // every row's caches and visible list are there: the attention of the N rows
            chunk(0, cld);                                    // AUX of the first chunk: the positions of the rows follow it
            AttnPH4 a{}; a.Qr = g.wQR; a.q = q4_wred(w3[0], 0); a.kc = g.kc[Ly.slot]; a.vc = g.vc[Ly.slot]; a.vis = beyond ? g.wVIS : 0; a.nvis = beyond ? g.wNVIS : 0;
            a.ldvis = ldvis; a.pos = g.AUX; a.t_out = 0; a.nh = c.n_heads; a.nkv = c.n_kv; a.hd = c.head_dim; a.maxk = g.maxk; a.nbmax = g.nbmax;
            a.scale = 1.0f / sqrtf((float)c.head_dim); a.sc = g.ASC; a.part = g.APART; a.core = g.wCORE; a.ldcore = QD;
            if (!q4_launch(m, "q4_atc", K.f_atc, (unsigned)(N * c.n_kv), 1, 128, &a)) return done(false);
        }
        // dense: the scores of the N rows against the keys [0, L) and their values by two products per kv head on the matrix units
        const int ADL = g.ad_cap; const int rqh = c.n_kv > 0 ? c.n_heads / c.n_kv : 0;
        const bool dense = atm && ADL > 0 && K.f_aqb && K.f_asd && K.f_aog && g.blas && g.wAS && g.wAP && g.wAQB && g.wAO && N <= g.w_rows && rqh > 0 && c.head_dim <= 256;
        if (dense) {
            chunk(0, cld); GpuBackend& G = *m.gpu;
            const int nh = c.n_heads, nkv = c.n_kv, hd = c.head_dim; const size_t NR = (size_t)N * rqh; const float al = 1.f, be = 0.f;
            AsdPH sp{}; sp.Qr = g.wQR; sp.Qb = g.wAQB; sp.S = g.wAS; sp.P = g.wAP; sp.vis = beyond ? g.wVIS : 0; sp.nvis = beyond ? g.wNVIS : 0; sp.ldvis = ldvis; sp.pos = g.AUX;
            sp.rows = N; sp.nh = nh; sp.nkv = nkv; sp.hd = hd; sp.L = ADL; sp.scale = 1.0f / sqrtf((float)hd);
            if (!q4_launch(m, "q4_aqb", K.f_aqb, (unsigned)(N * nh), 1, hd, &sp)) return done(false);
            for (int kh = 0; kh < nkv; kh++) {                // S [rows * rq][L] = Q K^T: the keys of kv head kh, one every nkv * hd in the cache
                Q4PScope ps(G, K, "attn_scores"); g_q4blas.set_stream(g.blas, FM_SCOMP(G));
                const int st = g_q4blas.gemm(g.blas, 1, 0, ADL, (int)NR, hd, &al, (const void*)(g.kc[Ly.slot] + (CUdeviceptr)((size_t)kh * hd * 2)), 14, nkv * hd,
                                             (const void*)(g.wAQB + (CUdeviceptr)((size_t)kh * NR * hd * 2)), 14, hd, &be, (void*)(g.wAS + (CUdeviceptr)((size_t)kh * NR * ADL * 4)), 0, ADL, 68, -1);
                if (st != 0) { set_err("dense attention: scores product failed (status " + std::to_string(st) + ")"); return done(false); }
                G.n_launch++;
            }
            { Q4PScope ps(G, K, "attn_zero");
              if (!G.check(G.api.cuMemsetD32(g.wAP, 0u, ((size_t)nkv * NR * ADL * 2 + 3) / 4), "probabilities reset")) { set_err(G.err); return done(false); } }
            if (!q4_launch(m, "q4_asd", K.f_asd, (unsigned)(N * nh), 1, 256, &sp)) return done(false);
            for (int kh = 0; kh < nkv; kh++) {                // O [rows * rq][hd] = P V: the values as they are in the cache ([L][hd], one every nkv * hd)
                Q4PScope ps(G, K, "attn_values"); g_q4blas.set_stream(g.blas, FM_SCOMP(G));
                const int st = g_q4blas.gemm(g.blas, 0, 0, hd, (int)NR, ADL, &al, (const void*)(g.vc[Ly.slot] + (CUdeviceptr)((size_t)kh * hd * 2)), 14, nkv * hd,
                                             (const void*)(g.wAP + (CUdeviceptr)((size_t)kh * NR * ADL * 2)), 14, ADL, &be, (void*)(g.wAO + (CUdeviceptr)((size_t)kh * NR * hd * 4)), 0, hd, 68, -1);
                if (st != 0) { set_err("dense attention: values product failed (status " + std::to_string(st) + ")"); return done(false); }
                G.n_launch++;
            }
            AogPH op{}; op.O = g.wAO; op.q = q4_wred(w3[0], 0); op.core = g.wCORE; op.ldcore = QD; op.rows = N; op.nh = nh; op.nkv = nkv; op.hd = hd;
            if (!q4_launch(m, "q4_aog", K.f_aog, (unsigned)(N * nh), 1, hd, &op)) return done(false);
        }
        else if (atm) {                                       // the same rows by the four kernels of the engine
            chunk(0, cld);
            AttnPH4 a{}; a.Qr = g.wQR; a.q = q4_wred(w3[0], 0); a.kc = g.kc[Ly.slot]; a.vc = g.vc[Ly.slot]; a.vis = beyond ? g.wVIS : 0; a.nvis = beyond ? g.wNVIS : 0;
            a.ldvis = ldvis; a.pos = g.AUX; a.t_out = 0; a.nh = c.n_heads; a.nkv = c.n_kv; a.hd = c.head_dim; a.maxk = g.maxk; a.nbmax = g.nbmax;
            a.scale = 1.0f / sqrtf((float)c.head_dim); a.sc = g.wASC; a.part = g.wAPART; a.core = g.wCORE; a.ldcore = QD;
            if (!q4_launch(m, "q4_asc", K.f_asc, (unsigned)(N * c.n_kv), (unsigned)((g.maxk + 31) / 32), 1024, &a) || !q4_launch(m, "q4_asm", K.f_asm, (unsigned)(N * c.n_heads), 1, 1024, &a)
                || !q4_launch(m, "q4_aval", K.f_aval, (unsigned)(N * c.n_heads), (unsigned)g.nbmax, c.head_dim, &a) || !q4_launch(m, "q4_aout", K.f_aout, (unsigned)(N * c.n_heads), 1, c.head_dim, &a)) return done(false);
        }
        QJ jo{ Ly.o, g.wCORE, QD, g.wYO, g.wPO };
        if (!q4_lin_wide(m, "lin_qsa_o", &jo, 1, N, W, &wo)) return done(false);
    }
    // 4. injection of the attention output, norms of the MoE hyper-connection (and its injection weights), hyper-connection
    const int GWo = wo.nseg <= 1 ? N : GW;
    for (int r0 = 0; r0 < N; r0 += GWo) {
        chunk(r0 / TG, cld); Q4Inj pv{}; pv.mode = 1; pv.o = q4_wred(wo, r0); pv.injw = g.INJ[0];
        if (!q4_hcn_g(m, g, pv, g.X, GWo, D.hcm.norm, D.hcm.inj, g.INJ[1])) return done(false);
    }
    if (!q4_hc_blk(m, S, Ly.hcm, ch0, B, W)) return done(false);
    // 5. shared expert gate / up and the router for the block, then the routing chunk by chunk
    QJ js[2] = { { Ly.sg, MIX0, H, g.wYSG, g.wPSG }, { Ly.su, MIX0, H, g.wYSU, g.wPSU } }; Q4WRed ws[2];
    if (!q4_lin_wide(m, "lin_shared_gu", js, 2, N, W, ws)) return done(false);
    if (!q4_dense_g(m, "q4_dense_route", D.router, E, H, MIX0, H, N, g.wRLG, E)) return done(false);
    const int GWr = (ws[0].nseg <= 1 && ws[1].nseg <= 1) ? N : GW;
    for (int r0 = 0; r0 < N; r0 += GWr) {
        chunk(r0 / TG, cld);
        RoutePH4 r{ g.RLG, g.MIXED, H, H, E, KK, g.SEL, g.WT, g.ORD, D.cnt, D.shared_gate, g.SGV, q4_wred(ws[0], r0), q4_wred(ws[1], r0), g.SA, SI, K.route_p, K.route_kmin };
        if (!q4_launch(m, "q4_route", K.f_route, GWr, 1, 512, &r)) return done(false);
    }
    return done(true);
}
// N rows (a multiple of Q4_TG, N <= blk_cap * Q4_TG), no logits. Returns 0, 1 when the block cannot be used here (the caller
// reads these rows pass by pass: a threshold of the indexer is crossed inside the block), or -1 (fm_last_error).
static bool q4_gblk_fold(Q4Model& m, Q4State& S, int B, int W, std::vector<Q4Inj>& prev);
static bool q4_gmtp_ready(const Q4Model& m, const Q4GState& g); static void q4_gmtp_stage(Q4Model& m, Q4State& S, int pos0, const int32_t* nxt, int N);
static bool q4_gmtp_blk(Q4Model& m, Q4State& S, int B, int W);
static int q4_gblock(Q4Model& m, Q4State& S, const int32_t* tok, int N, const int32_t* nxt) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, hc = c.hc_count, PE = c.ple_embed, TG = Q4_TG, L = c.n_layers, B = N / TG;
    if (N < 2 * TG || N % TG || N > Q4_BLK_MAX) return 1;
    if (S.pos + N > S.max_ctx) { set_err("context full: " + std::to_string(S.pos + N) + " positions for a state of " + std::to_string(S.max_ctx) + " (no silent truncation)"); return -1; }
    for (int t = 0; t < N; t++) if (tok[t] < 0 || tok[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    if (!q4_gstate_ready(m, S)) return -1;
    Q4GState& g = *S.g;
    const int lim = c.idx_budget + c.idx_group - 1; const bool beyond = S.pos + TG - 1 >= lim;
    if (beyond != (S.pos + N - 1 >= lim)) return 1;                                   // the indexer starts inside the block
    const int cgb = q4_cg_bucket(g, (S.pos + N) / c.idx_group + 1);
    if (cgb != q4_cg_bucket(g, (S.pos + TG) / c.idx_group + 1)) { q4_cg_bucket(g, (S.pos + N) / c.idx_group + 1); return 1; }   // its grid grows inside the block
    if (g.blk_fail) return 1;
    q4_gblk_recheck(m, S);
    if (!q4_gblk_alloc(m, S, std::max(B, q4_read_block_of(m, S) / TG))) { g.blk_fail = true; return 1; }      // no room for the block buffers: this state reads pass by pass
    if (!q4_xc_carve_take(m, g) || !q4_kv_need(m, S, S.pos + N)) return -1;
    double* tm = m.qg->tm; const double tp0 = now_s();
    // inputs of every chunk, as q4_gchunk stages them for a pass
    std::vector<float> E((size_t)N * H); q4_embed(m, tok, N, E.data()); q4_mm_embed(m, S, S.pos, N, E.data());
    const bool ple = c.ple_layer > 0 && c.ple_layer <= c.n_layers; std::vector<float> rows;
    if (ple) {
        if (!m.ple.codes) { set_err("the PLE table is not attached (fm_q4_ple_open)"); return -1; }
        const double tr0 = now_s(); rows.resize((size_t)N * PE); q4_ple_rows(m, tok, N, S.ctx, rows.data()); tm[1] += now_s() - tr0;
    }
    for (int ch = 0; ch < B; ch++) {
        float* xh = (float*)((uint8_t*)g.bx_h + (size_t)ch * g.bs[0]); uint8_t* ah = g.baux_h + (size_t)ch * g.bs[1];
        for (int t = 0; t < TG; t++) for (int s2 = 0; s2 < hc; s2++) memcpy(xh + ((size_t)t * hc + s2) * H, E.data() + (size_t)(ch * TG + t) * H, sizeof(float) * H);
        int32_t* ph = (int32_t*)ah; ph[0] = S.pos + ch * TG; ph[1] = ph[2] = ph[3] = 0; float* rec = (float*)(ah + 16);
        for (int t = 0; t < TG; t++) {
            if (ple) memcpy(rec + (size_t)t * g.auxrec, rows.data() + (size_t)(ch * TG + t) * PE, sizeof(float) * PE);
            q4_rope_rec(m, S, S.pos + ch * TG + t, S.pos + ch * TG + t, rec + (size_t)t * g.auxrec + PE);
        }
    }
    // grouped: the rows, the routing and the expert outputs of the chunks must follow each other without padding (they do: the
    // chunk sizes are multiples of 32 bytes); the partials are addressed by pair over the whole block
    const bool grouped = m.qg->read_group && c.n_exp <= 1024 && g.bs[2] == (size_t)TG * H * 4 && g.bs[3] == (size_t)TG * c.top_k * 4 && g.bs[6] == (size_t)TG * c.shared_inter * 4;
    // stage by stage: needs the grouped experts (contiguous block buffers), the wide buffers, the kernels of W tokens
    int W = grouped && g.wide_ok ? m.qg->read_wide : 0;
    if (W > 8) {                // W rows per dense launch: it must divide the block and its sub-blocks, and its kernels must be there
        const Q4Gpu& Kq = *m.qg;       // (Tensor Cores: sm_80 and later, 16 / 32 / 64 rows; exact: 16 / 32). Halved until it fits: a block
        const auto has = [&](int w) {  // of 16 rows is read by launches of 16 whatever the setting, so the result does not depend on it.
            const int wi = w == 64 ? 2 : w == 32 ? 1 : 0;
            return Kq.read_tc ? (Kq.f_widec[0][wi] && Kq.f_widec[1][wi] && Kq.f_widec[2][wi])
                              : (Kq.wx_ok(wi) || (w < 64 && Kq.f_wide[0][wi] && Kq.f_wide[1][wi] && Kq.f_wide[2][wi]));
        };
        const int SUB = Kq.read_sub;
        while (W > 8 && (N % W || (N > SUB && SUB % W) || !has(W))) W /= 2;
    }
    // the MTP entries of the block's rows with it (one graph), when its products can go to cuBLAS
    const bool mtpb = nxt && W > 8 && q4_gmtp_ready(m, g) && S.mtp_n == S.pos && S.mtp_n + N <= S.max_ctx;
    if (mtpb) q4_gmtp_stage(m, S, S.pos, nxt, N);
    // Metal, dense attention: the keys [0, L) of this block, L the power of 2 that holds its last row (a graph per L)
    int adb = 0; g.ad_cap = 0;
    if (g.ad_lmax > 0 && S.pos + N <= g.ad_lmax) { int cap = 2048; adb = 1; while (cap < S.pos + N) { cap <<= 1; adb++; } g.ad_cap = std::min(cap, g.ad_lmax); }
    struct AdReset { Q4GState& g; ~AdReset() { g.ad_cap = 0; } } ad_reset{ g };
    const uint64_t key = (3ull << 40) | (uint64_t)N | ((uint64_t)(beyond ? 1 : 0) << 17) | ((uint64_t)(grouped ? 1 : 0) << 18) | ((uint64_t)(mtpb ? 1 : 0) << 19) | ((uint64_t)W << 20) | ((uint64_t)(m.qg->read_tc ? 1 : 0) << 28) | ((uint64_t)adb << 30) | ((uint64_t)cgb << 44);
    const double tp1 = now_s(); tm[0] += tp1 - tp0;
    const Q4BlkPtr own = q4_blk_get(g); std::vector<Q4Inj> prev(B);
    g.wdec_used = 0; g.wdec_map.clear(); q4_tl_blk = &g;           // cuBLAS products: every matrix written out again for this block
    struct BlkReset { ~BlkReset() { q4_tl_blk = nullptr; } } blk_reset;
    // one segment of the block: the experts of layer sg - 1, then layer sg up to its routing (sg = L: the last injection)
    auto seg = [&](int sg) -> bool {
            if (sg >= 1) {
                if (grouped) { q4_blk_set(g, own); if (!q4_gmoe_blk(m, S, sg - 1, B, prev, W)) return false; }
                else for (int ch = 0; ch < B; ch++) { q4_blk_set(g, q4_blk_chunk(g, ch)); if (!q4_gseg_b(m, S, sg, TG, prev[ch])) return false; }
            }
            if (W && sg < L) {                              // stage by stage, read_sub rows at a time
                q4_blk_set(g, own); const int sc = m.qg->read_sub / TG;
                for (int c0 = 0; c0 < B; c0 += sc) if (!q4_gblock_layer(m, S, sg, c0, std::min(sc, B - c0), W, beyond, prev)) return false;
            }
            // after the last layer only the injection of its MoE into the streams (the MTP reads them): no logits are made, the
            // final hyper-connection of q4_gseg_a (norms, mixer for the head) was computed chunk by chunk for nothing
            else if (W && sg == L && grouped) { q4_blk_set(g, own); if (!q4_gblk_fold(m, S, B, W, prev)) return false; }
            else for (int ch = 0; ch < B; ch++) { q4_blk_set(g, q4_blk_chunk(g, ch)); if (!q4_gseg_a(m, S, sg, TG, false, 0, beyond, 0, prev[ch])) return false; }
            return true; };
    auto head = [&]() -> bool {
        if (!G.check(a.cuMemcpyHtoDAsync(g.bX, g.bx_h, g.bs[0] * B, FM_SCOMP(G)), "streams upload")
            || !G.check(a.cuMemcpyHtoDAsync(g.bAUX, g.baux_h, g.bs[1] * B, FM_SCOMP(G)), "pass inputs upload")) { set_err(G.err); return false; }
        for (auto& pv : prev) pv = Q4Inj{};
        return true; };
    auto tail = [&]() -> bool {
        if (mtpb) {
            if (!G.check(a.cuMemcpyHtoDAsync(g.bME, g.bme_h, (size_t)N * H * 4, FM_SCOMP(G)), "MTP inputs upload")
                || !G.check(a.cuMemcpyHtoDAsync(g.bMAUX, g.bmaux_h, g.bs[1] * B, FM_SCOMP(G)), "MTP inputs upload")) { set_err(G.err); return false; }
            q4_blk_set(g, own); if (!q4_gmtp_blk(m, S, B, W)) return false;
        }
        return true; };
    bool ok = true;
    if (!m.qg->od) ok = q4_graph_run(m, g, key, [&] { if (!head()) return false; for (int sg = 0; sg <= L; sg++) if (!seg(sg)) return false; return tail(); });
    else {                                                  // Metal, experts on demand (q4_od_blk): a graph per segment, as q4_gchunk does
        // (allocated once at its largest: a graph keeps the address its copies write to)
        std::vector<int32_t>& bsel = m.qg->od_blk_sel; if (bsel.size() < (size_t)Q4_BLK_MAX * c.top_k) bsel.assign((size_t)Q4_BLK_MAX * std::max(c.top_k, 16), 0);
        for (int sg = 0; sg <= L && ok; sg++) {
            const bool load = sg < L && m.qg->L[sg].n_od;
            ok = q4_graph_run(m, g, key | ((uint64_t)(sg + 1) << 58), [&] {
                if (sg == 0 && !head()) return false;
                if (!seg(sg)) return false;
                if (sg == L && !tail()) return false;
                if (load)                                   // the selections of each chunk (their buffers are sized for the largest top-k)
                    for (int ch = 0; ch < B; ch++)
                        if (!G.check(a.cuMemcpyDtoHAsync(bsel.data() + (size_t)ch * TG * c.top_k, g.bSEL + (CUdeviceptr)((size_t)ch * g.bs[3]), (size_t)TG * c.top_k * 4, FM_SCOMP(G)), "routing download")) { set_err(G.err); return false; }
                return true; });
            if (!ok || !load) continue;
            G.n_sync++; const double tw0 = now_s();
            if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
            m.qg->od_t_wait += now_s() - tw0;
            if (!q4_od_load(m, sg, m.L[sg], m.qg->L[sg], N * c.top_k, bsel.data())) return -1;
        }
    }
    q4_blk_set(g, own);
    if (!ok) return -1;
    g.blk_mtp = mtpb;
    G.n_sync++; const double tp2 = now_s(); tm[2] += tp2 - tp1;
    if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    tm[3] += now_s() - tp2; tm[8] += B;
    if (!q4_fk_ok(m)) return -1;
    g.last_T = 0;
    return 0;
}
// after q4_gblock: the final streams of chunk ch become the rows of "the last pass" (the MTP entries are computed from them)
static void q4_gblock_rows(Q4State& S, int ch, bool on) {
    Q4GState& g = *S.g; static thread_local CUdeviceptr own = 0;
    if (on) { if (!own) own = g.X; g.X = g.bX + (CUdeviceptr)((size_t)ch * g.bs[0]); g.last_T = Q4_TG; }
    else if (own) { g.X = own; own = 0; g.last_T = 0; }
}
// ---- MTP entries of a whole block (kv_only for every row): the block's final streams (bX) and the embeddings of the next
// tokens (bME) -> the MTP block's hyper-connection, k / v and indexer keys -> its caches, stage by stage like the layers.
// Before: q4_mtp_gpu2 for each chunk of 8 rows, about 12 launches per row and a synchronisation per chunk. cuBLAS only (its
// products have no partial segments: the w buffers of the layers hold them whatever the shapes).
static bool q4_gmtp_ready(const Q4Model& m, const Q4GState& g) {
    const Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    if (!m.mtp_on || !K.read_blas || !g.blas || !g.mtp_blk_ok || q4_env_int("FORMIC_Q4_READ_MTP", 1) == 0) return false;
    if ((size_t)K.read_sub * c.hc_count * c.hidden > g.xb_cap) return false;
    const FE8* Ms[4] = { m.mtp_fce, m.mtp_fch, m.mtpL.k, m.mtpL.v };
    for (const FE8* M : Ms) {
        if (!M) return false;
        if (K.wkeep.count(M)) continue;
        const auto it = K.fmt.find(M); if (it == K.fmt.end() || it->second > 2 || !M->fvg || M->n % 8) return false;
        if (((size_t)M->m * M->n * 2 + 255) > g.wdec_cap) return false;
    }
    return true;
}
// the MTP inputs of the N rows from S.pos (entries S.pos + i, rope position + 1), staged in the pinned buffers
static void q4_gmtp_stage(Q4Model& m, Q4State& S, int pos0, const int32_t* nxt, int N) {
    Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const int TG = Q4_TG, PE = c.ple_embed;
    q4_embed(m, nxt, N, g.bme_h);
    for (int ch = 0; ch < N / TG; ch++) {
        uint8_t* ah = g.bmaux_h + (size_t)ch * g.bs[1]; int32_t* ph = (int32_t*)ah; const int e0 = pos0 + ch * TG;
        ph[0] = e0; ph[1] = ph[2] = ph[3] = 0; float* rec = (float*)(ah + 16);
        for (int t = 0; t < TG; t++) { float* r = rec + (size_t)t * g.auxrec; memset(r, 0, sizeof(float) * PE); q4_rope_rec(m, S, e0 + t, e0 + t + 1, r + PE); }
    }
}
static bool q4_gmtp_blk(Q4Model& m, Q4State& S, int B, int W) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m);
    const int H = c.hidden, hc = c.hc_count, HC = hc * H, TG = Q4_TG, IQD = (c.idx_heads + 1) * c.idx_hd;
    const Q4Layer& Ly = m.mtpL; const Q4GLayer& D = K.mtp; K.tag = "mtp:";
    const Q4BlkPtr own = q4_blk_get(g); const CUdeviceptr oHN = g.HN, oINJ0 = g.INJ[0], oIQ = g.IQ;
    auto done = [&](bool ok) { q4_blk_set(g, own); g.HN = oHN; g.INJ[0] = oINJ0; g.IQ = oIQ; return ok; };
    const int sc = std::max(1, K.read_sub / TG);
    for (int c0 = 0; c0 < B; c0 += sc) {
        const int Bs = std::min(sc, B - c0), R = Bs * TG; const size_t r0 = (size_t)c0 * TG;
        MtpInPH in{ g.bX + (CUdeviceptr)(r0 * HC * 4), g.bME + (CUdeviceptr)(r0 * H * 4), K.mtp_nh, K.mtp_ne, g.wHNM, g.wEN, H, hc, c.eps };
        { Q4PScope ps(G, K, "q4_mtp_in"); void* args[] = { &in };
          if (!G.check(G.launch(K.f_mtp_in, (unsigned)R, (unsigned)(hc + 1), 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_mtp_in")) { set_err(G.err); return done(false); } G.n_launch++; }
        QJ je{ m.mtp_fce, g.wEN, H, g.wYO, g.wPO }, jh{ m.mtp_fch, g.wHNM, H, g.wYU, g.wPU }; Q4WRed re, rh;
        if (!q4_lin_blas(m, g, "lin_mtp_fc", &je, 1, R, W, &re) || !q4_lin_blas(m, g, "lin_mtp_fc", &jh, 1, R * hc, W, &rh)) return done(false);
        MtpAddPH ad{ q4_wred(rh, 0), q4_wred(re, 0), g.wHNM, H, hc, R };           // MX over the normalised streams (read by the GEMM already)
        if (!q4_launch(m, "q4_mtp_add", K.f_mtp_add, (unsigned)std::min<size_t>(8192, ((size_t)R * HC + 255) / 256), 1, 256, &ad)) return done(false);
        q4_blk_set(g, q4_blk_chunk(g, c0)); g.HN = g.wHN; g.INJ[0] = g.wINJ0;
        if (!q4_hcn_g(m, g, Q4Inj{}, g.wHNM, R, D.hca.norm, D.hca.inj, g.INJ[0])) return done(false);
        if (!q4_hc_blk(m, S, Ly.hca, c0, Bs, W)) return done(false);
        const CUdeviceptr MIX0 = g.bMIXED + (CUdeviceptr)((size_t)c0 * g.bs[2]);
        QJ j2[2] = { { Ly.k, MIX0, H, g.wYB, g.wPB }, { Ly.v, MIX0, H, g.wYC, g.wPC } }; Q4WRed w2[2];
        if (!q4_lin_blas(m, g, "lin_mtp_kv", j2, 2, R, W, w2)) return done(false);
        if (!q4_dense_g(m, "q4_dense_idx", D.idx_qk, IQD, H, MIX0, H, R, g.wIQ, IQD)) return done(false);
        for (int ch = 0; ch < Bs; ch++) {
            g.IQ = g.wIQ + (CUdeviceptr)((size_t)ch * TG * IQD * 4);
            const QRedH rkv[2] = { q4_wred(w2[0], ch * TG), q4_wred(w2[1], ch * TG) };
            if (!q4_qsa_core(m, g, D, m.n_qsa, TG, TG, g.bMAUX + (CUdeviceptr)((size_t)(c0 + ch) * g.bs[1]), false, QRedH{}, rkv)) return done(false);
        }
    }
    return done(true);
}
static bool q4_gblk_mtp_take(Q4State& S) { if (!S.g) return false; const bool v = S.g->blk_mtp; S.g->blk_mtp = false; return v; }
// ---- Reading layer by layer. A group of blocks goes through layer 0 block after block, then layer 1, ...: what a layer needs
// from outside -- its experts kept in host memory (copied into the VRAM cache, tier 5) and its bf16 weights for cuBLAS -- goes
// over the bus once per group instead of once per block. Between two layers only the streams of the rows are kept (sX), the
// MoE output being injected into them at the end of each layer (q4_gblk_fold: the injection a pass does at the start of the
// next layer, same values). Each (layer, block size) is a CUDA graph; the block's rows are copied in and out of the block
// buffers around it. On an RTX 3060 on PCIe 3.0, 13.4 GB of experts in host memory went over the bus once per block of 256
// rows (about 1.1 s each).
static int q4_cg_bucket_of(int groups) { int b = 0, cap = 4096; while (cap < groups && b < 20) { cap <<= 1; b++; } return b; }
// a block of N rows at position pos can be read at once (the checks of q4_gblock, without side effects)
static bool q4_gblock_fits(const Q4Model& m, const Q4State& S, int pos, int N) {
    const fm_q4_config& c = q4_cfg(m); const int TG = Q4_TG;
    if (N < 2 * TG || N % TG || N > Q4_BLK_MAX || pos + N > S.max_ctx) return false;
    const int lim = c.idx_budget + c.idx_group - 1;
    if ((pos + TG - 1 >= lim) != (pos + N - 1 >= lim)) return false;
    return q4_cg_bucket_of((pos + N) / c.idx_group + 1) == q4_cg_bucket_of((pos + TG) / c.idx_group + 1);
}
// the injection of the MoE outputs of the block's chunks into their streams (then nothing is left pending between layers)
static bool q4_gblk_fold(Q4Model& m, Q4State& S, int B, int W, std::vector<Q4Inj>& prev) {
    Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const int TG = Q4_TG, N = B * TG; const Q4BlkPtr own = q4_blk_get(g);
    const int GW = q4_row_group(K, W, N), GWi = GW == TG ? TG : (prev[0].mode == 0 || prev[0].sh.nseg <= 1) ? N : GW;
    bool ok = true;
    for (int r0 = 0; r0 < N && ok; r0 += GWi) {
        const int ch = r0 / TG; q4_blk_set(g, q4_blk_chunk(g, ch));
        if (prev[ch].mode) ok = q4_hcn_g(m, g, prev[ch], g.X, GWi, 0, 0, 0, false);
    }
    for (auto& p : prev) p = Q4Inj{};
    q4_blk_set(g, own); return ok;
}
// the bf16 weights of layer li for cuBLAS, written before its blocks (outside the graphs, always at the same offsets); the
// graphs of the layer find them there (wdec_frozen: nothing else is written during them)
static bool q4_blas_layer_prep(Q4Model& m, Q4GState& g, int li) {
    Q4Gpu& K = *m.qg; g.wdec_frozen = false; g.wdec_used = 0; g.wdec_map.clear();
    if (!K.read_blas || !g.blas) { g.wdec_frozen = true; return true; }
    const Q4Layer& Ly = m.L[li];
    const FE8* Ms[14] = { Ly.hca.down, Ly.hca.up, Ly.hcm.down, Ly.hcm.up, Ly.qkv, Ly.z, Ly.out, Ly.q, Ly.k, Ly.v, Ly.o, Ly.sg, Ly.su, Ly.sd };
    for (const FE8* M : Ms) {
        if (!M || !M->fvg || K.wkeep.count(M)) continue;
        const size_t bytes = ((size_t)M->m * M->n * 2 + 255) & ~(size_t)255;
        if (g.wdec_used + bytes > g.wdec_cap) continue;                  // does not fit: the engine kernels for this one
        const auto it = K.fmt.find(M); if (it == K.fmt.end() || it->second > 2 || M->n % 8) continue;
        if (!q4_blas_w(m, g, *M)) return false;
    }
    g.wdec_frozen = true; return true;
}
static int q4_read_layers(const Q4Model& m);
static bool q4_gsuper_alloc(Q4Model& m, Q4State& S, size_t rows) {
    Q4GState& g = *S.g; if (g.s_rows >= rows) return true;
    if (g.s_fail) return false;
    GpuBackend& G = *m.gpu; const size_t HC = (size_t)m.c.hc_count * m.c.hidden;
    const size_t want = std::max(rows, (size_t)std::max(0, q4_read_layers_of(m, S)));
    if (g.s_rows) { set_err("layer-by-layer reading: a larger group than the first"); return false; }
    if (!q4_balloc(m, g, g.sX, want * HC * 4) || !q4_balloc(m, g, g.sAUX, (want / Q4_TG) * g.bs[1])) { g.s_fail = true; set_err(""); return false; }
    g.s_rows = want; return true;
}
// the rows the reading of a group gives to the MTP: chunk ch of the group (its final streams in sX)
static void q4_gsuper_rows(Q4State& S, int ch, bool on) {
    Q4GState& g = *S.g; static thread_local CUdeviceptr own = 0; const size_t HC = (size_t)g.bs[0] / Q4_TG;
    if (on) { if (!own) own = g.X; g.X = g.sX + (CUdeviceptr)((size_t)ch * Q4_TG * HC); g.last_T = Q4_TG; }
    else if (own) { g.X = own; own = 0; g.last_T = 0; }
}
// rows per group read layer by layer: FORMIC_Q4_READ_LAYERS, else 8 192 when experts live in host memory (tiers 2 and 5), else 0
static int q4_read_layers(const Q4Model& m) {
    const Q4Gpu& K = *m.qg; if (K.read_layers >= 0) return K.read_layers;
    for (uint8_t t : K.tier) if (t == 2 || t == 5) return 8192;
    return 0;
}
// the same for a state: smaller groups when its reading buffers had to (q4_read_fit)
static int q4_read_layers_of(const Q4Model& m, const Q4State& S) { const int n0 = q4_read_layers(m), n = S.g && S.g->s_most > 0 ? std::min(n0, S.g->s_most) : n0; return S.g && S.g->s_want > 0 ? std::min(n, S.g->s_want) : n; }
// The first reading of the state that takes its buffers out of the expert pool (q4_xc_carve): the largest blocks and groups whose
// buffers all fit there. With a large context the pool is small (RTX 3060: 1 095 slots at 131 072 positions, 818 at 163 840, 540
// at 196 608); before, what did not fit was given up buffer by buffer -- the cuBLAS products first, then the reading by blocks:
// 880 tokens/s at 131 072 positions, 445 at 163 840, 78 at 180 224 (2026-12-24). The rows read are the same whatever the sizes.
static void q4_read_fit(Q4Model& m, Q4State& S) {
    Q4Gpu& K = *m.qg; if (!K.xc || K.xc_carver || !K.f_xci || q4_env_int("FORMIC_Q4_XC_SHARE", 1) == 0) return;
    if (!q4_gstate_ready(m, S)) return;
    Q4GState& g = *S.g; if (g.fit_done || g.blk_cap || g.blk_fail || g.stream) return;
    g.fit_done = true; const int rb0 = q4_read_block_of(m, S), gl0 = q4_read_layers_of(m, S), cap0 = S.read_cap;
    if (rb0 < 256 || gl0 < 1024) return;
    static const int cand[][2] = { { 4096, 8192 }, { 2048, 8192 }, { 1024, 8192 }, { 1024, 4096 }, { 1024, 2048 }, { 512, 4096 }, { 512, 2048 }, { 256, 2048 }, { 256, 1024 } };
    for (const auto& cd : cand) {
        if (cd[0] > rb0 || cd[1] > gl0) continue;
        const size_t np0 = g.pinned.size(); g.fit_strict = true; g.s_want = cd[1]; S.read_cap = cd[0] < rb0 ? cd[0] : cap0;
        const bool ok = q4_gblk_alloc(m, S, cd[0] / Q4_TG) && g.carve_cap && g.wide_ok && (!K.read_blas || !g_q4blas.ok || g.blas) && (!m.mtp_on || !g.blas || g.mtp_blk_ok) && (int)g.s_rows >= cd[1];
        g.fit_strict = false; if (ok) return;
        q4_gblk_drop(g); K.xc_n_pf = K.xc_n; set_err("");
        for (size_t i = np0; i < g.pinned.size(); i++) g.G->api.cuMemFreeHost(g.pinned[i]);      // (nothing was launched with them)
        g.pinned.resize(np0);
        if (!g.carve_cap) break;                                   // (the pool cannot give anything)
    }
    g.bx_h = nullptr; g.baux_h = nullptr; g.s_want = 0; S.read_cap = cap0;                               // nothing fits whole: buffer by buffer, as before
}
// blocks Ns (each one fits, q4_gblock_fits) of the tokens tok, from S.pos; the state does not move (the caller advances it
// chunk by chunk with the MTP entries). Returns 0, 1 when the group cannot be read this way (the caller reads block by block)
// sw: the blocks belong to several conversations of a group (q4_multi.inc): block i to who[i], its rows from position pos + at[i] on;
// S is then the reader (its buffers, no graphs), which borrows the caches and the recurrent states of the conversation of each
// block. After every layer, with nothing under way on the card, cb may run passes of the writing (0: go on).
struct Q4Sweep { std::vector<Q4State*> who; std::vector<int> at; int (*cb)(void*, int) = nullptr; void* arg = nullptr; double t_cb = 0; };
static void q4_gborrow(Q4GState& a, Q4GState& b);
struct Q4Bind { Q4GState *g, *o; Q4Bind(Q4GState& g_, Q4Sweep* sw, size_t i) : g(&g_), o(sw ? sw->who[i]->g : nullptr) { if (o) q4_gborrow(*g, *o); } ~Q4Bind() { if (o) q4_gborrow(*g, *o); } };
static int q4_gsuper(Q4Model& m, Q4State& S, const int32_t* tok, const std::vector<int>& Ns, const int32_t* nxt, Q4Sweep* sw) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    const int H = c.hidden, hc = c.hc_count, HC = hc * H, PE = c.ple_embed, TG = Q4_TG, L = c.n_layers;
    int rows = 0, Bmax = 0;
    const auto whose = [&](size_t i) -> Q4State& { return sw ? *sw->who[i] : S; };
    for (size_t i = 0; i < Ns.size(); i++) { const int N = Ns[i]; if (!q4_gblock_fits(m, whose(i), whose(i).pos + (sw ? sw->at[i] : rows), N)) return 1; rows += N; Bmax = std::max(Bmax, N / TG); }
    for (int t = 0; t < rows; t++) if (tok[t] < 0 || tok[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    if (!q4_gstate_ready(m, S)) return -1;
    Q4GState& g = *S.g;
    if (g.blk_fail) return 1;
    q4_gblk_recheck(m, S);
    if (!q4_gblk_alloc(m, S, std::max(Bmax, q4_read_block_of(m, S) / TG))) { g.blk_fail = true; return 1; }
    const bool grouped = K.read_group && c.n_exp <= 1024 && g.bs[2] == (size_t)TG * H * 4 && g.bs[3] == (size_t)TG * c.top_k * 4 && g.bs[6] == (size_t)TG * c.shared_inter * 4;
    if (!grouped || !g.wide_ok || K.read_wide <= 8) return 1;
    if (!q4_gsuper_alloc(m, S, (size_t)rows)) return 1;
    bool mtps = nxt != nullptr; for (size_t i = 0; i < Ns.size() && sw; i++) mtps = mtps && whose(i).mtp_n == whose(i).pos && whose(i).pos + sw->at[i] + Ns[i] <= whose(i).max_ctx;
    if (sw && m.mtp_on && !(mtps && q4_gmtp_ready(m, g))) return 2;
    if (!q4_xc_carve_take(m, g)) return -1;
    if (sw) { for (size_t i = 0; i < Ns.size(); i++) if (!q4_kv_need(m, whose(i), whose(i).pos + sw->at[i] + Ns[i])) return -1; }
    else if (!q4_kv_need(m, S, S.pos + rows)) return -1;
    double* tm = K.tm; const double tp0 = now_s();
    // inputs of every row of the group
    std::vector<float> E((size_t)rows * H); q4_embed(m, tok, rows, E.data());
    if (!sw) q4_mm_embed(m, S, S.pos, rows, E.data()); else for (size_t i = 0, r = 0; i < Ns.size(); r += (size_t)Ns[i++]) q4_mm_embed(m, whose(i), whose(i).pos + sw->at[i], Ns[i], E.data() + r * H);
    const bool ple = c.ple_layer > 0 && c.ple_layer <= c.n_layers; std::vector<float> prow;
    if (ple) {
        if (!m.ple.codes) { set_err("the PLE table is not attached (fm_q4_ple_open)"); return -1; }
        const double tr0 = now_s(); prow.resize((size_t)rows * PE);
        if (!sw) q4_ple_rows(m, tok, rows, S.ctx, prow.data());
        else for (size_t i = 0, r = 0; i < Ns.size();) {        // (the blocks of a conversation follow each other)
            size_t j = i; int n = 0; while (j < Ns.size() && sw->who[j] == sw->who[i]) n += Ns[j++];
            q4_ple_rows(m, tok + r, n, whose(i).ctx, prow.data() + r * PE); r += (size_t)n; i = j;
        }
        tm[1] += now_s() - tr0;
    }
    struct Blk { int r0, N, B, W; bool beyond; int cgb; int p0; size_t id; };
    std::vector<Blk> bl; const int lim = c.idx_budget + c.idx_group - 1;
    {   int r0 = 0;
        for (size_t id = 0; id < Ns.size(); id++) {
            const int N = Ns[id], p0 = whose(id).pos + (sw ? sw->at[id] : r0);
            Blk b{ r0, N, N / TG, K.read_wide, p0 + TG - 1 >= lim, q4_cg_bucket_of((p0 + N) / c.idx_group + 1), p0, id };
            const auto has = [&](int w) { const int wi = w == 64 ? 2 : w == 32 ? 1 : 0;
                return K.read_tc ? (K.f_widec[0][wi] && K.f_widec[1][wi] && K.f_widec[2][wi]) : (K.wx_ok(wi) || (w < 64 && K.f_wide[0][wi] && K.f_wide[1][wi] && K.f_wide[2][wi])); };
            while (b.W > 8 && (N % b.W || (N > K.read_sub && K.read_sub % b.W) || !has(b.W))) b.W /= 2;
            if (b.W <= 8) return 1;
            bl.push_back(b); r0 += N;
        }
    }
    // staged through the pinned block buffers, block by block
    for (const Blk& b : bl) {
        for (int ch = 0; ch < b.B; ch++) {
            float* xh = (float*)((uint8_t*)g.bx_h + (size_t)ch * g.bs[0]); uint8_t* ah = g.baux_h + (size_t)ch * g.bs[1]; const int q0 = b.r0 + ch * TG;
            for (int t = 0; t < TG; t++) for (int s2 = 0; s2 < hc; s2++) memcpy(xh + ((size_t)t * hc + s2) * H, E.data() + (size_t)(q0 + t) * H, sizeof(float) * H);
            int32_t* ph = (int32_t*)ah; ph[0] = b.p0 + ch * TG; ph[1] = ph[2] = ph[3] = 0; float* rec = (float*)(ah + 16);
            for (int t = 0; t < TG; t++) {
                if (ple) memcpy(rec + (size_t)t * g.auxrec, prow.data() + (size_t)(q0 + t) * PE, sizeof(float) * PE);
                q4_rope_rec(m, whose(b.id), b.p0 + ch * TG + t, b.p0 + ch * TG + t, rec + (size_t)t * g.auxrec + PE);
            }
        }
        if (!G.check(a.cuMemcpyHtoDAsync(g.sX + (CUdeviceptr)((size_t)b.r0 * HC * 4), g.bx_h, g.bs[0] * b.B, FM_SCOMP(G)), "streams upload")
            || !G.check(a.cuMemcpyHtoDAsync(g.sAUX + (CUdeviceptr)((size_t)(b.r0 / TG) * g.bs[1]), g.baux_h, g.bs[1] * b.B, FM_SCOMP(G)), "pass inputs upload")
            || !G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    }
    const double tp1 = now_s(); tm[0] += tp1 - tp0;
    const Q4BlkPtr own = q4_blk_get(g); std::vector<Q4Inj> prev(Bmax);
    q4_tl_blk = &g;
    struct Reset { Q4GState& g; ~Reset() { q4_tl_blk = nullptr; g.wdec_frozen = false; g.wdec_used = 0; g.wdec_map.clear(); } } reset{ g };
    struct Hold { Q4Gpu& K; ~Hold() { K.xc_sweep = false; } } hold{ K }; K.xc_sweep = sw != nullptr;
    const bool pf_ok = !g.stream && !K.prof; const bool early = pf_ok && K.xc && rows >= 128 && q4_env_int("FORMIC_Q4_XC_EARLY", 1) != 0 && q4_env_int("FORMIC_Q4_XC_PREFETCH", 1) != 0;              // (a state on its own stream: other states share the copy stream)
    const bool trace = q4_env_int("FORMIC_Q4_GS_TRACE", 0) != 0;
    // the experts this reading brings turn in the first slots of the pool (two layers of them), the others keep what the writing uses
    const auto ring = [&](unsigned n, unsigned at = 0) { return a.cuMemsetD32Async(K.xc_ctl + 20, n, 1, FM_SCOMP(G)) == 0 && a.cuMemsetD32Async(K.xc_ctl + 28, at, 1, FM_SCOMP(G)) == 0; };
    struct Ring { bool on; const decltype(ring)& f; ~Ring() { if (on) f(0u); } } rg{ false, ring };
    // Those slots may be lent by the memory of the conversations (after slot xc_n), and an answer that grows between two layers takes
    // blocks back: the place is chosen again after every callback. (Before: chosen once, the reading then wrote into unmapped memory --
    // CUDA error 700 with several long conversations, RTX 3060, 2026-12-28.)
    int ring_at = -1; const auto ring_place = [&]() -> bool {
        int mx = 0; for (const auto& D : K.L) mx = std::max(mx, D.n_xc);
        // (not in the slots that hold the buffers of the reading: after them, else before)
        const int want = q4_env_int("FORMIC_Q4_XC_RING", 1), R = std::max(mx + 64, want > 1 ? want : 2 * mx + 64), h0 = K.xc_held ? K.xc_n_pf : K.xc_n;
        int at = K.xc_live - K.xc_n >= R ? K.xc_n : h0 >= R ? 0 : -1;
        if (!mx || K.xc_live - (K.xc_held ? K.xc_n - K.xc_n_pf : 0) < R + 2 * mx) at = -1;
        if (ring_at >= 0 && ring_at + R <= (ring_at ? K.xc_live : h0) && at >= 0) return true;        // it is still there
        if (at == ring_at) return true;
        if (trace) fprintf(stderr, "[group reading] %d tokens, slots %d + %d for the buffers + %d lent, %d of the reading from %d on (before: %d)\n", rows, h0, K.xc_n - h0, K.xc_live - K.xc_n, R, at, ring_at);
        ring_at = at; rg.on = at >= 0;
        if (!ring(at >= 0 ? (unsigned)R : 0u, at >= 0 ? (unsigned)at : 0u)) { set_err("expert cache tables"); return false; }
        return true;
    };
    const bool ringed = early && q4_env_int("FORMIC_Q4_XC_RING", 1) != 0;
    if (ringed && !ring_place()) return -1;
    double tt[8] = { 0 }, tz = now_s();
    const auto lap = [&](int k) { if (!trace) return; const double t = now_s(); tt[k] += t - tz; tz = t; };
    const auto lap_sync = [&](int k) { if (!trace) return; a.cuStreamSynchronize(FM_SCOMP(G)); lap(k); };
    struct Trace { bool on; double* t; ~Trace() { if (on) fprintf(stderr, "[group reading] prep %.0f, copies wait %.0f, slots %.0f, queue+send %.0f, launch %.0f, compute wait %.0f, callback %.0f ms\n", 1e3 * t[0], 1e3 * t[1], 1e3 * t[2], 1e3 * t[3], 1e3 * t[4], 1e3 * t[5], 1e3 * t[6]); } } tr{ trace, tt };
    for (int li = 0; li < L; li++) {
        if (!q4_blas_layer_prep(m, g, li)) return -1;
        lap_sync(0);
        if (!q4_xc_wait(m, true)) return -1;
        lap_sync(1);
        bool pf_done = false;
        if (early && li + 1 < L) {
            // every expert of this layer has its slot (they are there already, but for the first layer and what passes of the writing
            // took meanwhile), then those of the next one start over the bus while this layer computes: a group of one block has
            // nothing else to compute during the copies (RTX 3060, 1 000 tokens: one second of the 2.3 was the bus alone)
            const Q4GLayer& D = K.L[li];
            if (D.n_xc && D.xc_ids && !q4_xc_run(m, D, D.xc_ids, D.n_xc, 4)) return -1;
            if (trace && q4_env_int("FORMIC_Q4_GS_TRACE", 0) > 1) { uint32_t q[8]; a.cuMemcpyDtoH(q, K.xc_ctl, 32); unsigned long long cn[4]; a.cuMemcpyDtoH(cn, K.xc_cnt, 32); fprintf(stderr, "[layer %d] %u copied at its start, epoch %u ring %u hand %u; found %llu copied %llu host %llu; laps %.1f %.1f %.1f %.1f %.1f %.1f\n", li, q[2], q[0], q[5], q[6], cn[0], cn[1], cn[2], 1e3 * tt[0], 1e3 * tt[1], 1e3 * tt[2], 1e3 * tt[3], 1e3 * tt[4], 1e3 * tt[5]); }
            lap_sync(2);
            const int r = q4_xc_prefetch(m, K.L[li + 1], 7); if (r < 0) return -1;
            pf_done = r > 0; lap(3);
        }
        for (const Blk& b : bl) {
            const size_t xo = (size_t)b.r0 * HC * 4, ao = (size_t)(b.r0 / TG) * g.bs[1];
            if (!G.check(a.cuMemcpyDtoDAsync(g.bX, g.sX + (CUdeviceptr)xo, (size_t)b.N * HC * 4, FM_SCOMP(G)), "streams copy")
                || !G.check(a.cuMemcpyDtoDAsync(g.bAUX, g.sAUX + (CUdeviceptr)ao, g.bs[1] * b.B, FM_SCOMP(G)), "pass inputs copy")) { set_err(G.err); return -1; }
            g.cg_cap = 4096 << b.cgb;
            const uint64_t key = (5ull << 40) | (uint64_t)b.N | ((uint64_t)(b.beyond ? 1 : 0) << 17) | ((uint64_t)b.W << 20) | ((uint64_t)(K.read_tc ? 1 : 0) << 28)
                               | ((uint64_t)li << 29) | ((uint64_t)b.cgb << 44);
            Q4Bind bind(g, sw, b.id);
            const bool ok = q4_graph_run(m, g, key, [&] {
                for (int i = 0; i < b.B; i++) prev[i] = Q4Inj{};
                q4_blk_set(g, own); const int sc = K.read_sub / TG;
                for (int c0 = 0; c0 < b.B; c0 += sc) if (!q4_gblock_layer(m, S, li, c0, std::min(sc, b.B - c0), b.W, b.beyond, prev)) return false;
                q4_blk_set(g, own);
                if (!q4_gmoe_blk(m, S, li, b.B, prev, b.W)) return false;
                return q4_gblk_fold(m, S, b.B, b.W, prev); });
            q4_blk_set(g, own);
            if (!ok) return -1;
            if (!G.check(a.cuMemcpyDtoDAsync(g.sX + (CUdeviceptr)xo, g.bX, (size_t)b.N * HC * 4, FM_SCOMP(G)), "streams copy")) { set_err(G.err); return -1; }
            // after the first block of this layer (its own assignments done): the next layer's experts start over the bus
            if (!pf_done && pf_ok && li + 1 < L) { pf_done = true; if (q4_xc_prefetch(m, K.L[li + 1]) < 0) return -1; }
            if (g.no_graph && a.cuStreamQuery) a.cuStreamQuery(FM_SCOMP(G));      // (Windows gathers the launches: more than 2 s of them at once and it resets the card)
        }
        lap(4); lap_sync(5);
        if (g.no_graph && !(sw && sw->cb) && (li & 1)) { if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; } }
        if (sw && sw->cb) {
            // the experts copied ahead are there, their slots are ordinary ones; then nothing is under way
            if (!q4_xc_wait(m, true) || !G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize") || (G.s_copy && !G.check(a.cuStreamSynchronize(G.s_copy), "synchronize"))) { if (!G.err.empty()) set_err(G.err); return -1; }
            const auto* blk0 = q4_tl_blk; const void* md0 = q4_tl_model; const fm_q4_config cf0 = q4_tl_cfg; const double tc = now_s(); q4_tl_blk = nullptr; q4_tl_model = nullptr;
            const int r = sw->cb(sw->arg, li); q4_tl_blk = const_cast<Q4GState*>(blk0); q4_tl_cfg = cf0; q4_tl_model = md0; sw->t_cb += now_s() - tc;
            if (r) { set_err("cancelled"); return -2; }
            if (ringed && !ring_place()) return -1;
        }
        lap(6);
    }
    if (!q4_xc_wait(m, true)) return -1;
    // the MTP entries of the group, block by block (the MTP weights written once)
    const bool mtpb = sw ? m.mtp_on && mtps : nxt && q4_gmtp_ready(m, g) && S.mtp_n == S.pos && S.mtp_n + rows <= S.max_ctx;
    if (mtpb) {
        g.wdec_frozen = false; g.wdec_used = 0; g.wdec_map.clear();
        const FE8* Ms[6] = { m.mtp_fce, m.mtp_fch, m.mtpL.hca.down, m.mtpL.hca.up, m.mtpL.k, m.mtpL.v };
        for (const FE8* M : Ms) {
            if (!M || !M->fvg || K.wkeep.count(M)) continue;
            const auto it = K.fmt.find(M); if (it == K.fmt.end() || it->second > 2 || M->n % 8) continue;
            if (g.wdec_used + (((size_t)M->m * M->n * 2 + 255) & ~(size_t)255) > g.wdec_cap) continue;
            if (!q4_blas_w(m, g, *M)) return -1;
        }
        g.wdec_frozen = true;
        for (const Blk& b : bl) {
            g.cg_cap = 4096 << b.cgb;                          // (blocks of several conversations: each its own grid)
            Q4Bind bind(g, sw, b.id); q4_gmtp_stage(m, S, b.p0, nxt + b.r0, b.N);
            if (!G.check(a.cuMemcpyDtoDAsync(g.bX, g.sX + (CUdeviceptr)((size_t)b.r0 * HC * 4), (size_t)b.N * HC * 4, FM_SCOMP(G)), "streams copy")
                || !G.check(a.cuMemcpyHtoDAsync(g.bME, g.bme_h, (size_t)b.N * H * 4, FM_SCOMP(G)), "MTP inputs upload")
                || !G.check(a.cuMemcpyHtoDAsync(g.bMAUX, g.bmaux_h, g.bs[1] * b.B, FM_SCOMP(G)), "MTP inputs upload")) { set_err(G.err); return -1; }
            const uint64_t key = (6ull << 40) | (uint64_t)b.N | ((uint64_t)b.W << 20) | ((uint64_t)(K.read_tc ? 1 : 0) << 28) | ((uint64_t)b.cgb << 44);
            const bool ok = q4_graph_run(m, g, key, [&] { q4_blk_set(g, own); return q4_gmtp_blk(m, S, b.B, b.W); });
            q4_blk_set(g, own);
            if (!ok) return -1;
            if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }    // the staging is reused by the next block
        }
    }
    g.blk_mtp = mtpb;
    G.n_sync++; const double tp2 = now_s(); tm[2] += tp2 - tp1;
    if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    tm[3] += now_s() - tp2; tm[8] += rows / TG;
    if (!q4_fk_ok(m)) return -1;
    g.last_T = 0;
    return 0;
}
static int q4_forward_gpu2(Q4Model& m, Q4State& S, const int32_t* tok, int n, const float* rows, float* logits, int all_logits, int32_t* arg, int chunk) {
    const fm_q4_config& c = q4_cfg(m);
    if (S.g && S.g->pend) { set_err("a verification pass is pending (fm_q4_spec_commit first)"); return -1; }
    if (n <= 0) return 0;
    chunk = chunk > 0 ? std::min(chunk, Q4_TG) : Q4_TG;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int T = std::min(chunk, n - t0); const bool last = t0 + T == n;
        const int nlog = all_logits ? T : (last && (logits || arg) ? 1 : 0);
        if (q4_gchunk(m, S, tok + t0, T, rows ? rows + (size_t)t0 * c.ple_embed : nullptr, false, nlog, logits ? (all_logits ? logits + (size_t)t0 * c.vocab : logits) : nullptr,
                      arg ? (all_logits ? arg + t0 : arg) : nullptr) != 0) return -1;
        S.pos += T; q4_ctx_push(S, tok + t0, T);
        if (m.cancel.load()) { set_err("cancelled"); return -2; }
    }
    return n;
}
static int q4_forward_gpu(Q4Model& m, Q4State& S, const int32_t* tok, int n, const float* rows, float* logits, int all_logits, int chunk) {
    return q4_forward_gpu2(m, S, tok, n, rows, logits, all_logits, nullptr, chunk);
}
static int q4_verify_gpu2(Q4Model& m, Q4State& S, const int32_t* tok, int T, const float* rows, float* logits, int32_t* arg) {
    if (S.g && S.g->pend) { set_err("a verification pass is already pending"); return -1; }
    if (T < 1 || T > Q4_TG) { set_err("verification pass on the GPU graph: 1 .. " + std::to_string(Q4_TG) + " tokens"); return -1; }
    if (q4_gchunk(m, S, tok, T, rows, true, T, logits, arg) != 0) return -1;
    S.g->pend = T; S.g->pend_tok.assign(tok, tok + T);
    return T;
}
static int q4_verify_gpu(Q4Model& m, Q4State& S, const int32_t* tok, int T, const float* rows, float* logits) { return q4_verify_gpu2(m, S, tok, T, rows, logits, nullptr); }
// the same pass with the K best logits of every row instead of the logits
static int q4_verify_topk_gpu(Q4Model& m, Q4State& S, const int32_t* tok, int T, int K, float* tkv, int32_t* tki) {
    if (S.g && S.g->pend) { set_err("a verification pass is already pending"); return -1; }
    if (T < 1 || T > Q4_TG) { set_err("verification pass on the GPU graph: 1 .. " + std::to_string(Q4_TG) + " tokens"); return -1; }
    if (q4_gchunk(m, S, tok, T, nullptr, true, T, nullptr, nullptr, K, tkv, tki) != 0) return -1;
    S.g->pend = T; S.g->pend_tok.assign(tok, tok + T);
    return T;
}
static int q4_commit_gpu(Q4Model& m, Q4State& S, int n) {
    if (!S.g || !S.g->pend) { set_err("no verification pass is pending"); return -1; }
    Q4GState& g = *S.g; GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const int T = g.pend;
    if (n < 0 || n > T) { set_err("bad commit length"); return -1; }
    if (n < T) {                                          // states = replay of the first n traced tokens from the saved states (one graph)
        const double tc0 = now_s();
        const uint64_t dsk = q4_gdn_ds_ok(m, g) && T >= K.gdn_dsplit ? 1ull << 32 : 0ull;      // (Metal: the commit follows what its verification pass did)
        if (!q4_graph_run(m, g, (2ull << 40) | dsk | (uint64_t)n, [&] {
                for (int i = 0; i < m.c.n_layers; i++) {
                    const Q4Layer& Ly = m.L[i]; K.tag = "commit:";
                    if (Ly.ple && !q4_ple_g(m, g, K.L[i], g.X, n, g.AUX, 2)) return false;
                    if (!Ly.attn && !q4_gdn_g(m, g, Ly, K.L[i], g.MIXED, n, 2, nullptr)) return false;
                }
                return true; })) return -1;
        G.n_sync++;
        if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
        g.last_T = n; K.tm[7] += now_s() - tc0; K.tm[10] += 1;
    }
    S.pos += n; q4_ctx_push(S, g.pend_tok.data(), n); g.pend = 0;
    return n;
}
static int q4_streams_gpu(Q4Model& m, Q4State& S, int r0, int n, float* out) {
    GpuBackend& G = *m.gpu; Q4GState& g = *S.g; const size_t HC = (size_t)m.c.hc_count * m.c.hidden;
    if (r0 < 0 || n < 0 || r0 + n > g.last_T) { set_err("streams: rows out of the last pass"); return -1; }
    if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize") || !G.check(G.api.cuMemcpyDtoH(out, g.X + (CUdeviceptr)((size_t)r0 * HC * 4), (size_t)n * HC * 4), "streams download")) { set_err(G.err); return -1; }
    return n;
}
// position i of a batch of the MTP block on the device (inputs staged: ME row i, aux block i, streams in MSIN row i).
// kv_only: the position only feeds the KV cache of the block. Else: logits row -> LOGITS, argmax and its probability ->
// out_h[0 .. 1], block output streams left in MX row 0.
static bool q4_gmtp_pos(Q4Model& m, Q4State& S, int i, bool kv_only, bool beyond, int topk = 0) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; Q4GState& g = *S.g; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, hc = c.hc_count;
    const CUdeviceptr Si = g.MSIN + (CUdeviceptr)((size_t)i * hc * H * 4), Ei = g.ME + (CUdeviceptr)((size_t)i * H * 4), aux = g.MAUX + (CUdeviceptr)((size_t)i * (16 + (size_t)g.auxrec * 4));
    K.tag = "mtp:";
    MtpInPH in{ Si, Ei, K.mtp_nh, K.mtp_ne, g.HNM, g.EN, H, hc, c.eps };
    { Q4PScope ps(G, K, "q4_mtp_in"); void* args[] = { &in };
      if (!G.check(G.launch(K.f_mtp_in, 1, (unsigned)(hc + 1), 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_mtp_in")) { set_err(G.err); return false; } G.n_launch++; }
    QJ je{ m.mtp_fce, g.EN, H, g.YA, g.PA }, jh{ m.mtp_fch, g.HNM, H, g.YB, g.PB }; QRedH re, rh;
    if (!q4_lin(m, "lin_mtp_fc", &je, 1, 1, &re) || !q4_lin(m, "lin_mtp_fc", &jh, 1, hc, &rh)) return false;
    MtpAddPH ad{ rh, re, g.MX, H, hc, 1 };
    if (!q4_launch(m, "q4_mtp_add", K.f_mtp_add, (unsigned)((hc * H + 255) / 256), 1, 256, &ad)) return false;
    const Q4Layer& Ly = m.mtpL; const Q4GLayer& D = K.mtp; Q4Inj prev; QRedH rb{};
    if (!q4_hcx(m, g, prev, g.MX, 1, D.hca.norm, D.hca.inj, g.INJ[0], Ly.hca, g.MIXED)) return false;
    if (!q4_qsa_g(m, g, Ly, D, m.n_qsa, g.MIXED, 1, kv_only ? 1 : 0, aux, beyond, rb)) return false;
    if (kv_only) return true;
    prev.mode = 1; prev.o = rb; prev.injw = g.INJ[0];
    if (!q4_hcx(m, g, prev, g.MX, 1, D.hcm.norm, D.hcm.inj, g.INJ[1], Ly.hcm, g.MIXED)) return false;
    if (!q4_moe_g(m, g, Ly, D, g.MIXED, 1, prev, g.INJ[1])) return false;
    if (!q4_hcn_g(m, g, prev, g.MX, 1, K.mtp_mixer.norm, 0, 0) || !q4_hc_g(m, g, m.mtp_mixer, 1, g.MIXF)) return false;
    if (Q4_METAL && topk > 0 && m.dh && G.g_dh_gemv) {
        // Metal, sampled drafts: the drafts' own lm_head (FORMIC_Q4_DRAFT_HEAD: 4-bit codes, one bf16 scale per 64 columns, all the
        // vocabulary or its most frequent tokens; gpu_graph.inc draft_head_build). It only proposes the drafts: the verification
        // pass reads the exact lm_head, so the tokens written do not change (a draft from it may be accepted less often)
        const DraftHead& Dh = *m.dh; CUdeviceptr q = Dh.q, sc = Dh.sc, xin = g.MIXF, lo = g.LOGITS; int rows = Dh.rows, Hh = c.hidden, gs = Dh.group;
        void* args[] = { &q, &sc, &xin, &lo, &rows, &Hh, &gs };
        { Q4PScope ps(G, K, "q4_dhead");
          if (!G.check(G.launch(G.g_dh_gemv, (unsigned)(((size_t)rows * 32 + 255) / 256), 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "draft head")) { set_err(G.err); return false; } G.n_launch++; }
        return q4_topk_g(m, g, 1, topk, rows);
    }
    if (!q4_head_g(m, g, g.MIXF, 1)) return false;
    if (topk > 0) return q4_topk_g(m, g, 1, topk);
    if (!q4_amax_g(m, g, 1, g.ARG, g.ARG + 4)) return false;
    return G.check(a.cuMemcpyDtoHAsync(g.out_h, g.ARG, 8, FM_SCOMP(G)), "ids download") || (set_err(G.err), false);
}
// MTP drafter on the device: see q4_mtp_cpu. streams: host rows [n x hc * H], or null with n == 1 to chain on the block's own
// output; src_row >= 0: the streams are rows src_row .. of the last main pass (already on the device). out_last: compute the
// output of the last position (arg: its greedy token, conf: the probability the block gives it). A batch of up to Q4_TG
// positions is one CUDA graph and one synchronisation.
static int q4_mtp_gpu2(Q4Model& m, Q4State& S, const int32_t* next_tok, int n, const float* streams, int src_row, float* logits_last, float* mixed_last, int32_t* arg,
                       bool out_last = true, float* conf = nullptr, int topk = 0, float* tkv = nullptr, int32_t* tki = nullptr) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_q4_config& c = q4_cfg(m); const int H = c.hidden, HC = c.hc_count * H;
    if (!m.mtp_on) { set_err("no MTP block loaded"); return -1; }
    if (n < 1 || n > Q4_TMAX) { set_err("MTP: 1 .. 64 positions per call"); return -1; }
    if (!q4_gstate_ready(m, S)) return -1;
    Q4GState& g = *S.g; const size_t ab = 16 + (size_t)g.auxrec * 4;
    if (!streams && src_row < 0 && n != 1) { set_err("MTP chain: one position"); return -1; }
    if (src_row >= 0 && src_row + n > g.last_T) { set_err("MTP: stream rows out of the last pass"); return -1; }
    if (S.mtp_n + n > S.max_ctx) { set_err("context full (MTP cache)"); return -1; }
    for (int i = 0; i < n; i++) if (next_tok[i] < 0 || next_tok[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    for (int i0 = 0; i0 < n; i0 += Q4_TG) {
        const int nb = std::min(Q4_TG, n - i0), e0 = S.mtp_n; const bool olast = out_last && i0 + nb == n; double* tm = m.qg->tm; const double tq0 = now_s();
        q4_embed(m, next_tok + i0, nb, g.me_h);
        for (int i = 0; i < nb; i++) {
            int32_t* ph = (int32_t*)(g.maux_h + (size_t)i * ab); ph[0] = e0 + i; ph[1] = ph[2] = ph[3] = 0;
            q4_rope_rec(m, S, e0 + i, e0 + i + 1, (float*)(g.maux_h + (size_t)i * ab + 16) + c.ple_embed);
        }
        // the hidden streams of the positions -> MSIN (outside the graph: the source changes from call to call)
        bool ok = true;
        if (streams) ok = G.check(a.cuMemcpyHtoDAsync(g.MSIN, streams + (size_t)i0 * HC, (size_t)nb * HC * 4, FM_SCOMP(G)), "MTP streams upload");
        else if (src_row >= 0) ok = G.check(a.cuMemcpyDtoDAsync(g.MSIN, g.X + (CUdeviceptr)((size_t)(src_row + i0) * HC * 4), (size_t)nb * HC * 4, FM_SCOMP(G)), "MTP streams copy");
        else ok = G.check(a.cuMemcpyDtoDAsync(g.MSIN, g.MX, (size_t)HC * 4, FM_SCOMP(G)), "MTP streams copy");
        if (!ok) { set_err(G.err); return -1; }
        const bool beyond = e0 + nb - 1 >= c.idx_budget + c.idx_group - 1;
        const int cgb = q4_cg_bucket(g, (e0 + nb) / c.idx_group + 1);
        const uint64_t key = (1ull << 40) | (uint64_t)nb | ((uint64_t)(olast ? 1 : 0) << 8) | ((uint64_t)(beyond ? 1 : 0) << 9) | ((uint64_t)topk << 32) | ((uint64_t)cgb << 44);
        const double tq1 = now_s(); tm[4] += tq1 - tq0;
        if (!q4_graph_run(m, g, key, [&] {
                if (!G.check(a.cuMemcpyHtoDAsync(g.ME, g.me_h, (size_t)nb * H * 4, FM_SCOMP(G)), "MTP inputs upload")
                    || !G.check(a.cuMemcpyHtoDAsync(g.MAUX, g.maux_h, (size_t)nb * ab, FM_SCOMP(G)), "MTP inputs upload")) { set_err(G.err); return false; }
                for (int i = 0; i < nb; i++) if (!q4_gmtp_pos(m, S, i, !(olast && i == nb - 1), beyond, topk)) return false;
                return true; })) return -1;
        if (olast) {
            if (logits_last && !G.check(a.cuMemcpyDtoHAsync(logits_last, g.LOGITS, (size_t)c.vocab * 4, FM_SCOMP(G)), "logits download")) { set_err(G.err); return -1; }
            if (mixed_last && !G.check(a.cuMemcpyDtoHAsync(mixed_last, g.MIXF, (size_t)H * 4, FM_SCOMP(G)), "mixed download")) { set_err(G.err); return -1; }
        }
        G.n_sync++; const double tq2 = now_s(); tm[5] += tq2 - tq1;
        if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
        tm[6] += now_s() - tq2; tm[9] += 1;
        if (!q4_fk_ok(m)) return -1;
        S.mtp_n += nb;
    }
    if (out_last && topk > 0) { if (tkv) memcpy(tkv, g.tkv_h, sizeof(float) * topk); if (tki) memcpy(tki, g.tki_h, sizeof(int32_t) * topk); }
    if (Q4_METAL && out_last && topk > 0 && tki && m.dh && !m.dh->identity)       // draft head on a subset: its rows -> token ids
        for (int i = 0; i < topk; i++) tki[i] = tki[i] >= 0 && tki[i] < (int)m.dh->ids.size() ? m.dh->ids[tki[i]] : tki[i];
    else if (out_last) { if (arg) *arg = g.out_h[0]; if (conf) memcpy(conf, &g.out_h[1], 4); }
    return n;
}
static int q4_mtp_gpu(Q4Model& m, Q4State& S, const int32_t* next_tok, int n, const float* streams, float* logits_last, float* mixed_last) {
    return q4_mtp_gpu2(m, S, next_tok, n, streams, -1, logits_last, mixed_last, nullptr);
}
// expert selection counters of the device -> Ly.cnt (then zeroed on the device)
static void q4_gpu_counts(Q4Model& m) {
    if (!m.qg || !m.qg->ready || !m.gpu) return;
    GpuBackend& G = *m.gpu; std::vector<int32_t> v(m.c.n_exp);
    G.api.cuStreamSynchronize(FM_SCOMP(G));
    for (int i = 0; i < m.c.n_layers; i++) {
        if (G.api.cuMemcpyDtoH(v.data(), m.qg->L[i].cnt, (size_t)m.c.n_exp * 4) != 0) continue;
        for (int e = 0; e < m.c.n_exp; e++) m.L[i].cnt[e] += (uint64_t)v[e];
        G.api.cuMemsetD32(m.qg->L[i].cnt, 0, m.c.n_exp);
    }
}

// ------------------------------------------------------------------------------------------------ GPU entry points
// CUDA init, placement of every matrix at fixed width, compilation of the Qwen4 module, small tensors. budget: VRAM bytes for
// the weights (0: no check). Returns 0, or -1 (fm_last_error).
#if defined(__APPLE__) && defined(FORMIC_METAL)
// Mac: the CPU-side symbol tables of the routed experts' FV2 views (7 x 4096 entries, 114 KB per matrix: 2.4 GB for the 21 000
// expert matrices of Formic V2 Flash) serve to build their GPU formats; once placed, the experts run from the GPU and an expert
// loaded on demand rebuilds its tables (q4_blob_write). release = false: rebuilt in place (before a new placement).
static void q4_slots_release(Q4Model& m, bool release) {
    const int R = (int)m.L.size() + (m.mtp_on ? 1 : 0);
    for (int r = 0; r < R; r++) {
        const Q4Layer& Ly = r < (int)m.L.size() ? m.L[r] : m.mtpL;
        for (size_t e = 0; e < Ly.gu.size() && e < Ly.dn.size(); e++)
            for (FE8* M : { Ly.gu[e], Ly.dn[e] }) {
                if (!M || !M->fv) continue;
                if (release) std::vector<uint32_t>().swap(M->fv->slot);
                else if (M->fv->slot.empty()) q4_fv_slots(*M->fv, M->fv->slot);
            }
    }
}
#endif
FM_API int fm_q4_gpu_setup(void* p, const char* nvrtc, int device, double budget) {
    Q4Model& m = Q4(p);
    for (auto& Mp : m.mats) if (Mp.get() != m.embed && (!Mp->fv || !Mp->fv->virt)) { set_err("GPU graph: attach the FV2 cache and fix the segmentation first (open_cache)"); return -1; }
    if (!m.gpu && fm_gpu_init(p, nvrtc, device) != 0) return -1;
    m.graph_enabled = false; m.gpu_enabled = false;                 // the CPU graph of this model never borrows the GPU products
    q4_gpu_free(m); m.qg = new Q4Gpu();
#if defined(__APPLE__) && defined(FORMIC_METAL)
    q4_slots_release(m, false);                                // (a new placement builds GPU formats again: the tables back first)
#endif
    if (!q4_gpu_compile(m) || !q4_gpu_place(m, budget) || !q4_gpu_upload(m)) { const std::string e = g_err; q4_gpu_free(m); set_err(e); return -1; }
    m.use_gpu = true;
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (q4_env_int("FORMIC_Q4_FREE_SLOTS", 1)) q4_slots_release(m, true);
#endif
    return 0;
}
// the same with a placement plan of the experts: tier [(n_layers (+ 1 with the MTP block)) x n_exp], see q4_gpu_place.
// report (may be null, 9 values): experts in tiers 0, 1, 2, expert bytes fixed-width / FV2 in VRAM / FV2 on the host, VRAM free
// after setup, experts in tier 4 (F1XV) and their bytes.
FM_API int fm_q4_gpu_setup2(void* p, const char* nvrtc, int device, double budget, const uint8_t* tier, int n_tier, double* report) {
    Q4Model& m = Q4(p); const size_t need = (size_t)(m.c.n_layers + (m.mtp_on ? 1 : 0)) * m.c.n_exp;
    for (auto& Mp : m.mats) if (Mp.get() != m.embed && (!Mp->fv || !Mp->fv->virt)) { set_err("GPU graph: attach the FV2 cache and fix the segmentation first (open_cache)"); return -1; }
    if (tier && (size_t)n_tier != need) { set_err("GPU graph: the placement plan has " + std::to_string(n_tier) + " entries, " + std::to_string(need) + " expected"); return -1; }
    if (!m.gpu && fm_gpu_init(p, nvrtc, device) != 0) return -1;
    m.graph_enabled = false; m.gpu_enabled = false;
    q4_gpu_free(m); m.qg = new Q4Gpu();
#if defined(__APPLE__) && defined(FORMIC_METAL)
    q4_slots_release(m, false);                                // (a new placement builds GPU formats again: the tables back first)
#endif
    if (tier) { m.qg->tier.assign(tier, tier + need); for (auto t : m.qg->tier) if (t > 5) { q4_gpu_free(m); set_err("GPU graph: bad tier in the placement plan"); return -1; } }
    m.qg->od_bytes_req = m.od_bytes; m.qg->xc_bytes_req = m.xc_bytes;
    if (!q4_gpu_compile(m) || !q4_gpu_place(m, budget) || !q4_gpu_upload(m) || !q4_xc_setup(m, budget) || !q4_od_setup(m, budget)) { const std::string e = g_err; q4_gpu_free(m); set_err(e); return -1; }
    m.use_gpu = true;
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (q4_env_int("FORMIC_Q4_FREE_SLOTS", 1)) q4_slots_release(m, true);
#endif
    if (report) {
        size_t fr = 0, tot = 0; m.gpu->api.cuMemGetInfo(&fr, &tot); const Q4Gpu& K = *m.qg;
        report[0] = K.n_t0; report[1] = K.n_t1; report[2] = K.n_t2; report[3] = K.fx_exp_bytes; report[4] = K.fv_res_bytes; report[5] = K.fv_str_bytes; report[6] = (double)fr;
        report[7] = K.n_t4; report[8] = K.fxv_exp_bytes;
    }
    return 0;
}
// sizes for the placement planner: out [(n_layers (+ MTP)) x n_exp x 3] = bytes of the expert (its two matrices) at fixed
// width (estimate), as an FV2 blob, and in F1XV (estimate; 0 = not offered: MTP block); other[0] = estimate of the non-expert
// matrices at fixed width (always in VRAM)
FM_API int fm_q4_expert_bytes(void* p, double* out, double* other) {
    Q4Model& m = Q4(p); const fm_q4_config& c = q4_cfg(m); const int rows = c.n_layers + (m.mtp_on ? 1 : 0); std::unordered_map<const FE8*, int> ex;
    const bool use6 = q4_env_int("FORMIC_Q4_FX6", 1) != 0;
    for (int r = 0; r < rows; r++) {
        const Q4Layer& Ly = r < c.n_layers ? m.L[r] : m.mtpL;
        for (int e = 0; e < c.n_exp; e++) {
            double fx = 0, fv = 0, xv = 0;
            for (const FE8* M : { Ly.gu[e], Ly.dn[e] }) {
                if (!M->fv) { set_err("no FV2 view for " + M->name); return -1; }
                fx += (double)(q4_main_expert(*M) ? fx_est_bytes(*M) : (use6 ? fx6_est_bytes(*M) : fx8_est_bytes(*M))); fv += (double)q4_blob_bytes(*M); ex[M] = 1;
                if (r < c.n_layers) xv += (double)q4_fxv_est_bytes(*M);
            }
            double* o3 = out + ((size_t)r * c.n_exp + e) * 3; o3[0] = fx; o3[1] = fv; o3[2] = xv;
        }
    }
    double o = 0;
    for (auto& M : m.mats) if (M.get() != m.embed && !ex.count(M.get()) && M->fv) o += (double)((q4_is_hc(*M) || !use6) ? fx8_est_bytes(*M) : fx6_est_bytes(*M));
    if (other) other[0] = o;
    return rows;
}
// Binds the calling thread to a decoding state: the CUDA context is made current and the state's own stream takes the
// thread's launches, so that several threads, each with its state, decode at once on the card with one copy of the weights
// (agents in parallel). on = 0: the thread goes back to the shared stream. Every expert must be on the card (the caches of
// tiers 3 and 5 are not shared between threads).
FM_API int fm_q4_state_thread(void* p, void* s, int on) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (!q4_gpu_on(m)) { set_err("concurrent states: the model runs on the CPU"); return -1; }
    GpuBackend& G = *m.gpu;
    if (!G.check(G.api.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return -1; }
    if (!on) { fm_tl_stream = nullptr; return 0; }
    if (m.qg->xc || m.qg->od) { set_err("concurrent states need every expert on the card (experts in host memory or loaded on demand)"); return -1; }
    if (!q4_gstate_ready(m, S)) return -1;
    Q4GState& g = *S.g;
    if (!g.stream && !G.check(G.api.cuStreamCreate(&g.stream, 1), "stream")) { set_err(G.err); return -1; }
    fm_tl_stream = g.stream; return 0;
}
// cuBLAS reading: bf16 copies of the dense matrices of the text layers (hyper-connections, Gated DeltaNet, QSA, shared expert)
// written out once and kept on the card, so that no block writes them out again (about 3.2 GB for Formic V2 Flash). Up to
// max_bytes (layer by layer, from the first); returns the bytes kept, or -1. Call it after the placement, before the states.
FM_API double fm_q4_blas_keep(void* p, double max_bytes) {
    Q4Model& m = Q4(p);
    if (!q4_gpu_on(m)) { set_err("bf16 copies: the model runs on the CPU"); return -1; }
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg;
    if (!K.read_blas || !K.f_unpack) return 0;
    if (!G.check(G.api.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return -1; }
    for (const Q4Layer& Ly : m.L) {
        const FE8* Ms[13] = { Ly.hca.down, Ly.hca.up, Ly.hcm.down, Ly.hcm.up, Ly.qkv, Ly.z, Ly.out, Ly.q, Ly.k, Ly.v, Ly.o, Ly.sg, Ly.su };
        const FE8* Mx[14]; int nm = 0; for (auto M : Ms) Mx[nm++] = M; Mx[nm++] = Ly.sd;
        size_t need = 0;
        for (int i = 0; i < nm; i++) { const FE8* M = Mx[i]; if (!M || !M->fvg || K.wkeep.count(M)) continue; const auto it = K.fmt.find(M); if (it == K.fmt.end() || it->second > 2 || M->n % 8) continue;
                                       need += ((size_t)M->m * M->n * 2 + 255) & ~(size_t)255; }
        if ((double)(K.wkeep_bytes + need) > max_bytes) break;              // layers are kept whole: the next ones write theirs out per block
        for (int i = 0; i < nm; i++) {
            const FE8* M = Mx[i]; if (!M || !M->fvg || K.wkeep.count(M)) continue; const auto it = K.fmt.find(M); if (it == K.fmt.end() || it->second > 2 || M->n % 8) continue;
            const size_t bytes = ((size_t)M->m * M->n * 2 + 255) & ~(size_t)255; CUdeviceptr W = 0;
            if (!q4_galloc(G, K.allocs, W, bytes)) return (double)K.wkeep_bytes;   // no more room: what is kept stays
            FXJobHost h = q4_fxjob(K, *M, 0, 0, 0, 0); const bool by_pair = K.f_unpack2 && M->n % 64 == 0 && (size_t)h.npairs * 64 == M->n;
            const unsigned units = (unsigned)(((M->m + 31) / 32) * (size_t)(by_pair ? h.npairs : h.nseg)); void* args[] = { &h, &W };
            if (!G.check(G.launch(by_pair ? K.f_unpack2 : K.f_unpack, (units + 7) / 8, 1, 1, 256, 1, 1, 0, G.s_comp, args), "q4_unpack")) { set_err(G.err); return -1; }
            if (K.w8sim && K.f_w8sim) { CUdeviceptr Wp = W; int n_ = (int)M->n; void* a8[] = { &Wp, &n_ };
                if (!G.check(G.launch(K.f_w8sim, (unsigned)M->m, 1, 1, 256, 1, 1, 0, G.s_comp, a8), "q4_w8sim")) { set_err(G.err); return -1; } }
            K.wkeep[(const void*)M] = W; K.wkeep_bytes += bytes; G.resident_bytes += bytes;
#if defined(__APPLE__) && defined(FORMIC_METAL)
            if (K.read_i8 && !K.wkeep8.count((const void*)M)) {         // its 8-bit copy and row scales (the bf16 copy stays for the products that keep bf16)
                CUdeviceptr W8 = 0, sw = 0;
                if (q4_galloc(G, K.allocs, W8, (size_t)M->m * M->n + 64) && q4_galloc(G, K.allocs, sw, (size_t)M->m * 4 + 64)
                    && fmm_quant8((unsigned long long)W, (int)M->m, (int)M->n, (unsigned long long)W8, (unsigned long long)sw) == 0) K.wkeep8[(const void*)M] = { W8, sw };
            }
#endif
        }
    }
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "synchronize")) { set_err(G.err); return -1; }
    return (double)K.wkeep_bytes;
}
// Routed experts on the matrix units (q4_mx_run): bf16 copies of the experts of whole layers written out once and kept on the
// card, from the first layer, up to max_bytes (about 1.6 GB per layer for Formic V2 Flash, 66 GB for all of them). Meant for
// unified memory with room to spare: a block then reads them in place instead of writing 256 experts out per layer. Returns
// the bytes kept (0: nothing to keep here), or -1. Call it after the placement; the copies are never used by the decoding.
FM_API double fm_q4_mx_keep(void* p, double max_bytes) {
    Q4Model& m = Q4(p);
    if (!q4_gpu_on(m)) { set_err("bf16 experts: the model runs on the CPU"); return -1; }
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = q4_cfg(m);
    if (!K.read_mx || !K.read_mtl || !K.f_unpack_tab) return 0;
    if (!G.check(G.api.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return -1; }
    const int E = c.n_exp, H = c.hidden, I = c.inter;
    const size_t b13 = (size_t)E * (size_t)(2 * I) * H * 2, b2 = (size_t)E * (size_t)H * I * 2;
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (K.read_i8) {                                        // 8-bit copies: a layer is written out in bf16 in a scratch area, then converted row by row
        CUdeviceptr scratch = 0; const size_t q13 = b13 / 2 + (size_t)E * 2 * I * 4, q2 = b2 / 2 + (size_t)E * H * 4;
        if (G.api.cuMemAlloc(&scratch, std::max(b13, b2)) != 0) return (double)K.mx_keep_bytes;
        for (const Q4GLayer& D : K.L) {
            if (!q4_mx_ok(K, D) || !D.t13 || !D.t2 || K.mx_keep8.count(D.t13)) continue;
            if ((double)(K.mx_keep_bytes + q13 + q2) > max_bytes) break;
            const struct { CUdeviceptr tab; int M, Kc, nseg; } kinds[2] = { { D.t13, 2 * I, H, D.seg13 }, { D.t2, H, I, D.seg2 } }; bool ok = true;
            for (const auto& k : kinds) {
                CUdeviceptr W8 = 0, sw = 0;
                if (!q4_galloc(G, K.allocs, W8, (size_t)E * k.M * k.Kc + 64) || !q4_galloc(G, K.allocs, sw, (size_t)E * k.M * 4 + 64)) { ok = false; break; }
                const unsigned units = (unsigned)(((k.M + 31) / 32) * (size_t)std::max(1, k.nseg)); unsigned long long ws = (unsigned long long)k.M * k.Kc;
                CUdeviceptr t = k.tab, Wb = scratch; int e0 = 0; void* args[] = { &t, &e0, &Wb, &ws };
                if (!G.check(G.launch(K.f_unpack_tab, (units + 7) / 8, (unsigned)E, 1, 256, 1, 1, 0, G.s_comp, args), "q4_unpack_tab")) { set_err(G.err); G.api.cuMemFree(scratch); return -1; }
                if (fmm_quant8((unsigned long long)scratch, E * k.M, k.Kc, (unsigned long long)W8, (unsigned long long)sw) != 0) { ok = false; break; }
                if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "synchronize")) { set_err(G.err); G.api.cuMemFree(scratch); return -1; }
                K.mx_keep8[k.tab] = { W8, sw };
            }
            if (!ok) { K.mx_keep8.erase(D.t13); K.mx_keep8.erase(D.t2); break; }
            K.mx_keep_bytes += q13 + q2; K.mx_keep_layers++; G.resident_bytes += q13 + q2;
        }
        G.api.cuStreamSynchronize(G.s_comp); G.api.cuMemFree(scratch);
        return (double)K.mx_keep_bytes;
    }
#endif
    for (const Q4GLayer& D : K.L) {
        if (!q4_mx_ok(K, D) || !D.t13 || !D.t2 || K.mx_keep.count(D.t13)) continue;
        if ((double)(K.mx_keep_bytes + b13 + b2) > max_bytes) break;
        CUdeviceptr W13 = 0, W2 = 0;
        if (!q4_galloc(G, K.allocs, W13, b13) || !q4_galloc(G, K.allocs, W2, b2)) break;      // no more room: what is kept stays
        const struct { CUdeviceptr tab, W; int M, Kc, nseg; } kinds[2] = { { D.t13, W13, 2 * I, H, D.seg13 }, { D.t2, W2, H, I, D.seg2 } };
        for (const auto& k : kinds) {
            const unsigned units = (unsigned)(((k.M + 31) / 32) * (size_t)std::max(1, k.nseg)); unsigned long long ws = (unsigned long long)k.M * k.Kc;
            CUdeviceptr t = k.tab, Wb = k.W; int e0 = 0; void* args[] = { &t, &e0, &Wb, &ws };
            if (!G.check(G.launch(K.f_unpack_tab, (units + 7) / 8, (unsigned)E, 1, 256, 1, 1, 0, G.s_comp, args), "q4_unpack_tab")) { set_err(G.err); return -1; }
            if (K.w8sim && K.f_w8sim) { CUdeviceptr Wp = k.W; int n_ = k.Kc; void* a8[] = { &Wp, &n_ };
                if (!G.check(G.launch(K.f_w8sim, (unsigned)k.M, (unsigned)E, 1, 256, 1, 1, 0, G.s_comp, a8), "q4_w8sim")) { set_err(G.err); return -1; } }
        }
        K.mx_keep[D.t13] = W13; K.mx_keep[D.t2] = W2; K.mx_keep_bytes += b13 + b2; K.mx_keep_layers++; G.resident_bytes += b13 + b2;
        if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "synchronize")) { set_err(G.err); return -1; }
    }
    return (double)K.mx_keep_bytes;
}
FM_API void fm_q4_gpu_enable(void* p, int on) { Q4Model& m = Q4(p); m.use_gpu = on != 0 && m.qg && m.qg->ready; }
// out: weight bytes, small tensor bytes, F1X4 matrices, FX8 matrices, kernel launches, graph launches, graph captures, synchronisations
FM_API int fm_q4_gpu_info(void* p, double* out, int n) {
    Q4Model& m = Q4(p); if (!m.qg || !m.gpu) return 0;
    const double v[17] = { m.qg->weight_bytes, m.qg->small_bytes, (double)m.qg->n_fx4, (double)m.qg->n_fx8, (double)m.gpu->n_launch, (double)m.gpu->n_graph_launch, (double)m.gpu->n_graph_capture, (double)m.gpu->n_sync,
                           (double)m.qg->n_fx6, (double)m.qg->od_slots.size(), (double)m.qg->od_hits, (double)m.qg->od_miss, m.qg->od_up_bytes, m.qg->od_t_build, m.qg->od_t_wait, m.qg->od_t_enq, (double)m.qg->n_fxv };
    for (int i = 0; i < n && i < 17; i++) out[i] = v[i];
    return 17;
}
// tier 5 (experts cached in VRAM): out = slots, bytes per slot, tier-5 experts, host bytes of their copies, selections found
// resident, blobs copied, experts read from host memory (pool full), bytes copied, blobs copied ahead of time (q4_xc_ahead),
// their bytes; reset = 1 zeroes the counters
FM_API int fm_q4_xc_stats(void* p, double* out, int n, int reset) {
    Q4Model& m = Q4(p); if (!m.qg || !m.gpu) return 0;
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; unsigned long long c4[8] = { 0 };
    if (K.xc) {
        if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize") || !G.check(G.api.cuMemcpyDtoH(c4, K.xc_cnt, 64), "cache counters")) { set_err(G.err); return -1; }
        if (reset && !G.check(G.api.cuMemsetD32(K.xc_cnt, 0, 16), "zero")) { set_err(G.err); return -1; }
    }
    const double v[10] = { (double)K.xc_live, (double)K.xc_sb, (double)K.n_t5, K.xc_host_bytes, (double)c4[0], (double)c4[1], (double)c4[2], (double)c4[3], (double)c4[5], (double)c4[7] };
    for (int i = 0; i < n && i < 10; i++) out[i] = v[i];
    return 10;
}
FM_API double fm_q4_gstate_bytes(void* s) { Q4State& S = *(Q4State*)s; return S.g ? (double)S.g->dev_bytes : 0.0; }
// per-kernel profile: on = 1 times every launch (synchronised, CUDA graphs bypassed), 0 stops; the text lists "label ms count"
// measurement: microseconds per launch of a kernel that does nothing (q4_hcs with no row), n launches in a row of `blocks`
// blocks of 256 threads, through a captured CUDA graph (graph != 0) or as direct launches: the floor a launch costs here
FM_API double fm_q4_gpu_nop(void* p, int n, int blocks, int graph, int reps) {
    Q4Model& m = Q4(p); if (!m.qg || !m.gpu) return -1;
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg;
    HcsPH hp{}; hp.R = 0; hp.hc = 1; void* args[] = { &hp };
    auto enq = [&] { for (int i = 0; i < n; i++) if (!G.check(G.launch(K.f_hcs, (unsigned)blocks, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "nop")) return false; return true; };
    a.cuStreamSynchronize(FM_SCOMP(G));
    CUgraphExec ex = nullptr;
    if (graph) {
        CUgraph gr = nullptr;
        if (a.cuStreamBeginCapture(FM_SCOMP(G), 2) != 0) return -2;
        const bool ok = enq(); a.cuStreamEndCapture(FM_SCOMP(G), &gr);
        if (!ok || !gr || a.cuGraphInstantiateWithFlags(&ex, gr, 0) != 0) { if (gr) a.cuGraphDestroy(gr); return -3; }
        a.cuGraphDestroy(gr);
    }
    for (int w = 0; w < 2; w++) { if (graph) a.cuGraphLaunch(ex, FM_SCOMP(G)); else enq(); a.cuStreamSynchronize(FM_SCOMP(G)); }
    const double t0 = now_s();
    for (int r = 0; r < reps; r++) { if (graph) a.cuGraphLaunch(ex, FM_SCOMP(G)); else enq(); a.cuStreamSynchronize(FM_SCOMP(G)); }
    const double dt = now_s() - t0;
    if (ex) a.cuGraphExecDestroy(ex);
    return 1e6 * dt / ((double)reps * n);
}
// Set one switch of the GPU graph on a loaded model (every value gives the same tokens): name = the environment variable
// name. compile != 0: the switch is a macro of the kernel source, the module is compiled again. unset != 0: back to the
// environment / the default. The captured CUDA graphs are dropped.
FM_API int fm_q4_gpu_option(void* p, const char* name, int value, int compile, int unset) {
    Q4Model& m = Q4(p);
    if (unset) g_q4_opt.erase(name); else g_q4_opt[name] = value;
    if (!m.qg || !m.qg->ready || !m.gpu) return 0;
    GpuBackend& G = *m.gpu;
    if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    const bool pr = m.qg->prof;
    if (compile) { if (!q4_gpu_compile(m)) return -1; }
    else q4_read_switches(m);
    m.qg->prof = pr;
    G.graph_epoch++;
    return 0;
}
// measurement: attributes of a kernel of the Qwen4 module by name -> out[0..3] = registers per thread, local (spill) bytes,
// static shared bytes, max threads per block (-1 if the entry does not exist)
FM_API int fm_q4_func_attr(void* p, const char* name, int* out) {
    Q4Model& m = Q4(p); if (!m.qg || !m.qg->mod || !m.gpu) return -1;
    CudaApi& a = m.gpu->api; CUfunction f = nullptr;
    if (a.cuModuleGetFunction(&f, m.qg->mod, name) != 0 || !f) return -1;
    a.cuFuncGetAttribute(&out[0], 4, f); a.cuFuncGetAttribute(&out[1], 3, f); a.cuFuncGetAttribute(&out[2], 1, f); a.cuFuncGetAttribute(&out[3], 0, f);
    return 0;
}
// the switches in force, in the order of formic/q4/tune.py SWITCH_ORDER; returns their number
FM_API int fm_q4_gpu_switches(void* p, int* out, int cap) {
    Q4Model& m = Q4(p); if (!m.qg) return 0; const Q4Gpu& K = *m.qg;
    // (READ_TC: the mode of the reading, on the Tensor Cores or -- Metal -- on the matrix units; a tuner that sets the switches it
    // read back must not turn the fast reading of a Mac off)
    const int v[] = { K.lw, K.ew, K.lw_pf, K.ew_pf, K.fw_mult, K.fw_mult_pf, K.dense_mult, K.lin_target, K.fw8_mode, K.hcu_warps, K.fuse_hcu ? 1 : 0, K.use_graph ? 1 : 0, K.gdn_batch, K.fwv_ra,
                      K.read_block, K.read_group ? 1 : 0, K.read_wide, (K.read_tc || K.read_mtl) ? 1 : 0, K.hcu_split, K.read_wx ? 1 : 0, K.read_rows ? 1 : 0 };
    int n = (int)(sizeof(v) / sizeof(v[0])); for (int i = 0; i < n && i < cap; i++) out[i] = v[i];
#if defined(__APPLE__) && defined(FORMIC_METAL)
    // Metal: the switches of the decoding written for Apple GPUs, then the kernel variants in force (Q4_METAL_VARIANTS)
    {   const int w[] = { K.dec_group, K.gdn_dsplit, K.t2as3 ? 1 : 0 };
        for (int x : w) { if (n < cap) out[n] = x; n++; }
        for (const auto& mv : Q4_METAL_VARIANTS) { if (n < cap) out[n] = fmm_metal_macro(mv.mac, mv.def); n++; } }
#endif
    return n;
}
// what identifies the card for a tuning profile: multiprocessors, compute capability, total memory
FM_API int fm_q4_gpu_id(void* p, double* out) {
    Q4Model& m = Q4(p); if (!m.gpu || !m.gpu->ready) return -1;
    size_t fr = 0, tot = 0; m.gpu->api.cuMemGetInfo(&fr, &tot);
    out[0] = m.gpu->sms; out[1] = m.gpu->cc_major * 10 + m.gpu->cc_minor; out[2] = (double)tot; out[3] = (double)fr; return 0;
}
// how the prompts are read on this model: out[0] rows per block (0: by passes of Q4_TG, e.g. experts on demand), out[1] rows per
// dense launch, out[2] 1 when the products of the reading are on the Tensor Cores (not bit-identical), out[3] 1 when the
// experts on demand are what turns the blocks off
// how a state reads its prompts: out[0] 1 when its stage buffers are there (else chunk by chunk), out[1] 1 with its cuBLAS
// buffers, out[2] rows of its block buffers, out[3] its device bytes (MB), out[4] rows of its layer-by-layer group buffers,
// out[5] 1 when its block buffers could not be made, out[6] 1 when its group buffers could not be made, out[7] slots the expert
// pool keeps while it reads (0: its buffers are not in the pool)
FM_API int fm_q4_state_read_info(void* s, int* out) {
    Q4State& S = *(Q4State*)s; for (int i = 0; i < 8; i++) out[i] = 0;
    if (!S.g) return 0;
    const Q4GState& g = *S.g;
    out[0] = g.wide_ok ? 1 : 0; out[1] = g.blas ? 1 : 0; out[2] = g.blk_cap * Q4_TG; out[3] = (int)(g.dev_bytes >> 20); out[4] = (int)g.s_rows; out[5] = g.blk_fail ? 1 : 0; out[6] = g.s_fail ? 1 : 0;
    out[7] = g.carve_k && g.carve_k->xc_carver == &g ? g.carve_k->xc_n_pf : 0;
    return 0;
}
// host memory the driver accepts to page-lock now, up to `want` bytes: taken by chunks as the experts are (q4_gpu_place), then
// given back at once (about 2 s for 16 GB). Windows caps it near half of the machine's memory, what the other programs have the
// driver share included: 16.24 GB of 34.3 on a PC with nothing open, never the same (2026-12-24).
FM_API double fm_q4_host_lockable(void* p, double want) {
    Q4Model& m = Q4(p); if (!m.gpu) return 0; CudaApi& a = m.gpu->api; std::vector<void*> v; double got = 0;
    for (const size_t n : { (size_t)1 << 30, (size_t)128 << 20 }) while (got < want) { void* h = nullptr; if (a.cuMemAllocHost(&h, n) != 0 || !h) break; v.push_back(h); got += (double)n; }
    for (void* h : v) a.cuMemFreeHost(h);
    return got;
}
FM_API int fm_q4_read_mode(void* p, int* out) {
    Q4Model& m = Q4(p); if (!m.qg) return -1;
    const Q4Gpu& K = *m.qg; const int rb = q4_read_block(m), W = K.read_group ? K.read_wide : 0;
    const bool tc = rb > 0 && K.read_group && K.read_tc && ((K.f_fvc && K.f_fwc) || (W > 8 && K.f_widec[0][W == 64 ? 2 : W == 32 ? 1 : 0]));
    out[0] = rb; out[1] = rb > 0 ? W : 0; out[2] = tc ? 1 : 0; out[3] = K.od && K.read_block > 0 ? 1 : 0;
    out[7] = q4_read_layers(m);
    {   int nm = 0, nx = 0, fxo = 0, fk = 0;                  // layers with merged experts, with the tiled kernel; FX6 / FX8 and FV2 experts
        for (const auto& D : K.L) { const bool mg = q4_mseg_ok(K, D); nm += mg; nx += mg && !q4_mx_ok(K, D) && K.f_xgt && D.xgt_ok; fxo += D.n_fxo; fk += D.n_fk; }
        out[8] = nm; out[9] = nx; out[10] = fxo; out[11] = fk; }
    // bit 2: the routed experts of the merged layers on the matrix units (q4_mx_run); bit 3: Metal products (simdgroup matrices)
    out[4] = (g_q4blas.ok ? 1 : 0) | (K.read_blas ? 2 : 0) | (K.read_mx ? 4 : 0) | (K.read_mtl ? 8 : 0) | (K.read_i8 ? 16 : 0); out[5] = (int)std::min<uint64_t>(K.n_blas, 2000000000ull); out[6] = (int)std::min<uint64_t>(K.n_blas_miss, 2000000000ull);
    return 0;
}
// wall-clock split of the host side since the last reset: see Q4Gpu::tm (seconds, then the three call counts)
FM_API int fm_q4_gpu_times(void* p, double* out, int n, int reset) {
    Q4Model& m = Q4(p); if (!m.qg) return 0;
    for (int i = 0; i < n && i < 12; i++) out[i] = m.qg->tm[i];
    if (reset) for (double& v : m.qg->tm) v = 0;
    return 12;
}
FM_API void fm_q4_gpu_prof(void* p, int on) { Q4Model& m = Q4(p); if (m.qg) { m.qg->prof = on != 0; if (on) { m.qg->prof_ms.clear(); m.qg->prof_n.clear(); } } }
FM_API int fm_q4_gpu_prof_text(void* p, char* buf, int cap) {
    Q4Model& m = Q4(p); std::string s;
    if (m.qg) for (auto& kv : m.qg->prof_ms) s += kv.first + " " + std::to_string(kv.second) + " " + std::to_string(m.qg->prof_n[kv.first]) + "\n";
    if (buf && cap > 0) { const int n = std::min((int)s.size(), cap - 1); memcpy(buf, s.data(), n); buf[n] = 0; }
    return (int)s.size();
}

#include "q4_dflash.inc"
