// ink_gpu.inc -- Inkling text graph on the GPU (included by ink.inc). Every activation, the KV caches, the convolution
// histories and the expert routing stay in VRAM; per pass only the token embeddings (decoded on the CPU) go up and the
// requested logits come down. The sparse MoE is routed ON THE DEVICE: a kernel writes the F1X4 job table of the selected
// (token, expert) pairs into device memory and the kernel ink_fxd runs fx_body (unchanged) on it, so a decoding step has
// no host synchronisation and is captured as one CUDA graph.
//
// Numeric contract: every kernel reproduces the CPU Inkling graph (ink.inc) operation by operation -- same bf16 rounding
// points, same summation orders (dot_f32 = 4 x 8 FMA lanes + hsum8, sumsq32 = 32 interleaved partials, sequential
// softmax / value sums, 32 interleaved partials for the attention denominator), same portable exp / log / tanh -- and the
// linears go through the shared fx / fk kernels (bit-identical to the CPU GEMV in FFMA). So GPU logits == CPU logits.

static const char* INK_KERNEL_SRC = R"KERNEL(
typedef unsigned short u16;
__device__ __forceinline__ float rr(float x, int f) { return f ? bf16r(x) : x; }
// exact emulation of the CPU dot_f32 (n % 8 == 0): 4 accumulators of 8 lanes (FMA), then (s0+s1)+(s2+s3), then hsum8
__device__ __forceinline__ float hsum8_(const float* L) {
    const float a0 = __fadd_rn(L[0], L[4]), a1 = __fadd_rn(L[1], L[5]), a2 = __fadd_rn(L[2], L[6]), a3 = __fadd_rn(L[3], L[7]);
    return __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
}
template <typename TW> __device__ __forceinline__ float ldw(const TW* p, int i);
template <> __device__ __forceinline__ float ldw<float>(const float* p, int i) { return p[i]; }
template <> __device__ __forceinline__ float ldw<u16>(const u16* p, int i) { return __uint_as_float(((unsigned)p[i]) << 16); }
template <typename TB = float>
__device__ float cdot_s(const float* a, const TB* bb, int n) {
    if (n & 7) { float s = 0.f; for (int i = 0; i < n; i++) s = __fadd_rn(s, __fmul_rn(a[i], ldw(bb, i))); return s; }
    float s[4][8];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int l = 0; l < 8; l++) s[q][l] = 0.f;
    int i = 0;
    for (; i + 32 <= n; i += 32)
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int l = 0; l < 8; l++) s[q][l] = __fmaf_rn(a[i + 8 * q + l], ldw(bb, i + 8 * q + l), s[q][l]);
    for (; i < n; i += 8)
#pragma unroll
        for (int l = 0; l < 8; l++) s[0][l] = __fmaf_rn(a[i + l], ldw(bb, i + l), s[0][l]);
    float L[8];
#pragma unroll
    for (int l = 0; l < 8; l++) L[l] = __fadd_rn(__fadd_rn(s[0][l], s[1][l]), __fadd_rn(s[2][l], s[3][l]));
    return hsum8_(L);
}
// the same dot with one warp (lane j = accumulator j / 8, lane j % 8); every lane returns the result
template <typename TW>
__device__ float cdot_w(const TW* a, const float* b, int n, int lane) {
    if (n & 7) { float s = 0.f; for (int i = 0; i < n; i++) s = __fadd_rn(s, __fmul_rn(ldw(a, i), b[i])); return s; }
    float s = 0.f; int i = 0;
    for (; i + 384 <= n; i += 384) {                             // 12 pairs requested together, accumulated in order
        float va[12], vb[12];
#pragma unroll
        for (int k = 0; k < 12; k++) { va[k] = ldw(a, i + 32 * k + lane); vb[k] = b[i + 32 * k + lane]; }
#pragma unroll
        for (int k = 0; k < 12; k++) s = __fmaf_rn(va[k], vb[k], s);
    }
    for (; i + 32 <= n; i += 32) s = __fmaf_rn(ldw(a, i + lane), b[i + lane], s);
    for (; i < n; i += 8) if (lane < 8) s = __fmaf_rn(ldw(a, i + lane), b[i + lane], s);
    const int l = lane & 7;
    const float v0 = __shfl_sync(0xffffffffu, s, l), v1 = __shfl_sync(0xffffffffu, s, 8 + l), v2 = __shfl_sync(0xffffffffu, s, 16 + l), v3 = __shfl_sync(0xffffffffu, s, 24 + l);
    const float Lv = __fadd_rn(__fadd_rn(v0, v1), __fadd_rn(v2, v3));
    float L[8];
#pragma unroll
    for (int k = 0; k < 8; k++) L[k] = __shfl_sync(0xffffffffu, Lv, k);
    return hsum8_(L);
}
// the horizontal sum of cdot_w
__device__ __forceinline__ float warp_hsum(const float s, const int lane) {
    const int l = lane & 7;
    const float v0 = __shfl_sync(0xffffffffu, s, l), v1 = __shfl_sync(0xffffffffu, s, 8 + l), v2 = __shfl_sync(0xffffffffu, s, 16 + l), v3 = __shfl_sync(0xffffffffu, s, 24 + l);
    const float Lv = __fadd_rn(__fadd_rn(v0, v1), __fadd_rn(v2, v3)); float L[8];
#pragma unroll
    for (int k = 0; k < 8; k++) L[k] = __shfl_sync(0xffffffffu, Lv, k);
    return hsum8_(L);
}
// CPU sumsq32: 32 interleaved partials (x_i^2 to partial i % 32), combined in ascending order; one warp, all lanes get it
__device__ float wss32(const float* x, int n, int lane) {
    float p = 0.f; int i = lane;
    for (; i + 16 * 32 <= n; i += 16 * 32) {
        float v[16];
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = x[i + 32 * k];
#pragma unroll
        for (int k = 0; k < 16; k++) p = __fadd_rn(p, __fmul_rn(v[k], v[k]));
    }
    for (; i < n; i += 32) p = __fadd_rn(p, __fmul_rn(x[i], x[i]));
    float s = 0.f;
    for (int k = 0; k < 32; k++) { const float pk = __shfl_sync(0xffffffffu, p, k); s = k == 0 ? pk : __fadd_rn(s, pk); }
    return s;
}
__device__ float ss32_serial(const float* x, int n) {
    float p[32];
    for (int k = 0; k < 32; k++) p[k] = 0.f;
    for (int i = 0; i < n; i++) p[i & 31] = __fadd_rn(p[i & 31], __fmul_rn(x[i], x[i]));
    float s = p[0]; for (int k = 1; k < 32; k++) s = __fadd_rn(s, p[k]);
    return s;
}
// x[0 .. H) -> shared memory by every thread of the block, up to 12 values per thread requested together
__device__ __forceinline__ void ld_sh(const float* x, float* xs, const int H) {
    for (int i = threadIdx.x; i < H; i += 12 * blockDim.x) {
        float v[12];
#pragma unroll
        for (int k = 0; k < 12; k++) v[k] = i + k * blockDim.x < H ? x[i + k * blockDim.x] : 0.f;
#pragma unroll
        for (int k = 0; k < 12; k++) if (i + k * blockDim.x < H) xs[i + k * blockDim.x] = v[k];
    }
}
__device__ __forceinline__ float rinv(float ss, int n, float eps) { return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps))); }
__device__ __forceinline__ float softcap_(float x, float c) { return __fmul_rn(ink_tanhf(__fdiv_rn(x, c)), c); }

// ---- y = round(w * (x * rsqrt(mean(x^2) + eps))) for up to 3 (x, w, y) triplets; grid (T, n_io), one warp
struct RmsP { const float* x[3]; const float* w[3]; float* y[3]; int H; float eps; int flow; };
// 256 threads: x loaded in parallel into shared memory, warp 0 does the sumsq32 chain (same order), all threads write
extern "C" __global__ void __launch_bounds__(256) ink_rmsr(RmsP p) {
    const int t = blockIdx.x, k = blockIdx.y;
    const float* x = p.x[k] + (size_t)t * p.H; float* y = p.y[k] + (size_t)t * p.H; const float* w = p.w[k];
    __shared__ float xs[4096]; __shared__ float rs;
    ld_sh(x, xs, p.H);
    __syncthreads();
    if (threadIdx.x < 32) { const float r = rinv(wss32(xs, p.H, threadIdx.x), p.H, p.eps); if (threadIdx.x == 0) rs = r; }
    __syncthreads();
    const float r = rs;
    for (int i = threadIdx.x; i < p.H; i += 12 * blockDim.x) {
        float v[12];
#pragma unroll
        for (int k = 0; k < 12; k++) v[k] = i + k * blockDim.x < p.H ? w[i + k * blockDim.x] : 0.f;
#pragma unroll
        for (int k = 0; k < 12; k++) { const int j = i + k * blockDim.x; if (j < p.H) y[j] = rr(__fmul_rn(v[k], __fmul_rn(xs[j], r)), p.flow); }
    }
}
// ---- block attention residual of each token (grid T, 256 threads); tmp: [T][8][H] scratch
struct BarP { const float* st[8]; int ns; const float* part; const float* Q; int nq; float* out[4]; int H; float sc; float* tmp; };
extern "C" __global__ void __launch_bounds__(1024) ink_bar(BarP p) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, n = p.ns + 1, H = p.H;
    float* tmp = p.tmp + (size_t)t * 8 * H;
    __shared__ float sc[4][8];
    for (int j = warp; j < n; j += nw) {
        const float* x = (j < p.ns ? p.st[j] : p.part) + (size_t)t * H;
        const float r = rinv(wss32(x, H, lane), H, 1e-6f); int i = lane;
        for (; i + 8 * 32 <= H; i += 8 * 32) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = x[i + 32 * k];
#pragma unroll
            for (int k = 0; k < 8; k++) tmp[(size_t)j * H + i + 32 * k] = __fmul_rn(v[k], r);
        }
        for (; i < H; i += 32) tmp[(size_t)j * H + i] = __fmul_rn(x[i], r);
    }
    __syncthreads();
    for (int k = warp; k < p.nq * n; k += nw) {
        const int q = k / n, j = k % n;
        const float d = cdot_w<float>(p.Q + (size_t)q * H, tmp + (size_t)j * H, H, lane);
        if (lane == 0) sc[q][j] = __fmul_rn(d, p.sc);
    }
    __syncthreads();
    if (threadIdx.x < p.nq) {
        const int q = threadIdx.x; float mx = -__int_as_float(0x7f800000);
        for (int j = 0; j < n; j++) mx = fmaxf(mx, sc[q][j]);
        float den = 0.f;
        for (int j = 0; j < n; j++) { const float e = fm_expf(__fsub_rn(sc[q][j], mx)); sc[q][j] = e; den = __fadd_rn(den, e); }
        for (int j = 0; j < n; j++) sc[q][j] = __fdiv_rn(sc[q][j], den);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = j < n ? tmp[(size_t)j * H + i] : 0.f;
        for (int q = 0; q < p.nq; q++) {
            float o = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < n) o = __fadd_rn(o, __fmul_rn(sc[q][j], v[j]));
            p.out[q][(size_t)t * H + i] = o;
        }
    }
}
// ---- message gate of each token: (1 - tanh(F g)) h + tanh(M g) m, g = round(down(round([unw(h), unw(m)]))); three
// kernels so that the 64 down rows and the H outputs run on many SMs (same operations as the CPU, same order)
typedef unsigned short MGT;                    // the gates are BF16 values, read as their bits (checked at the upload)
struct MsgP { const float* h; const float* m; float* out; const MGT* down; const MGT* fg; const MGT* mg; int H, R; float eps; int flow; float* tmp; float* gd; };
extern "C" __global__ void __launch_bounds__(256) ink_msg_a(MsgP p) {   // grid (T, 2), 256 threads: the two normed, rounded halves of g
    const int t = blockIdx.x, half = blockIdx.y, H = p.H;
    const float* x = (half == 0 ? p.h : p.m) + (size_t)t * H;
    __shared__ float xs[4096]; __shared__ float rs;
    ld_sh(x, xs, H);
    __syncthreads();
    if (threadIdx.x < 32) { const float r = rinv(wss32(xs, H, threadIdx.x), H, p.eps); if (threadIdx.x == 0) rs = r; }
    __syncthreads();
    const float r = rs;
    for (int i = threadIdx.x; i < H; i += blockDim.x) p.tmp[(size_t)t * 2 * H + (size_t)half * H + i] = rr(__fmul_rn(xs[i], r), p.flow);
}
extern "C" __global__ void __launch_bounds__(256) ink_msg_b(MsgP p) {   // grid (T, R / 8): one warp per down row
    const int t = blockIdx.x, lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= p.R) return;
    const float d = cdot_w<MGT>(p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);
    if (lane == 0) p.gd[(size_t)t * p.R + r] = rr(d, p.flow);
}
// grid (T, H / 8): one warp per output (cdot_w = the same 4 x 8 lanes as cdot_s, coalesced row reads)
// rows [r0, r0 + 128) of token t: one warp per 16 rows for the two products, then one thread per row (same operations per row)
__device__ __forceinline__ void msg_c_body(const MsgP& p, const int t, const int r0) {
    const int H = p.H, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float gd[128], fs[128], gs[128];
    if (r0 >= H) return;
    for (int r = threadIdx.x; r < p.R; r += blockDim.x) gd[r] = p.gd[(size_t)t * p.R + r];
    __syncthreads();
    if (p.R == 64) {
        for (int a = 16 * warp; a < 16 * warp + 16; a += 4) {
            float vf[4][2], vm[4][2]; const float g0 = gd[lane], g1 = gd[32 + lane];
#pragma unroll
            for (int k = 0; k < 4; k++) { const int i = min(r0 + a + k, H - 1); const MGT* f = p.fg + (size_t)i * 64 + lane; const MGT* m = p.mg + (size_t)i * 64 + lane; vf[k][0] = ldw(f, 0); vf[k][1] = ldw(f, 32); vm[k][0] = ldw(m, 0); vm[k][1] = ldw(m, 32); }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float f = warp_hsum(__fmaf_rn(vf[k][1], g1, __fmaf_rn(vf[k][0], g0, 0.f)), lane), m = warp_hsum(__fmaf_rn(vm[k][1], g1, __fmaf_rn(vm[k][0], g0, 0.f)), lane);
                if (lane == 0) { fs[a + k] = f; gs[a + k] = m; }
            }
        }
    } else
        for (int a = 16 * warp; a < 16 * warp + 16; a++) {
            const int i = min(r0 + a, H - 1); const float f = cdot_w<MGT>(p.fg + (size_t)i * p.R, gd, p.R, lane), m = cdot_w<MGT>(p.mg + (size_t)i * p.R, gd, p.R, lane);
            if (lane == 0) { fs[a] = f; gs[a] = m; }
        }
    __syncthreads();
    const int k = threadIdx.x, i = r0 + k; if (k >= 128 || i >= H) return;
    const float f = ink_tanhf(fs[k]), g = ink_tanhf(gs[k]);
    const float hv = p.h[(size_t)t * H + i], mv = p.m[(size_t)t * H + i];
    p.out[(size_t)t * H + i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, f), hv), __fmul_rn(g, mv));
}
extern "C" __global__ void __launch_bounds__(256) ink_msg_c(MsgP p) { msg_c_body(p, blockIdx.x, blockIdx.y * 128); }
// ---- small dense products: Y[t * ldy + r] = round?(W_r . X_t), W f32 or bf16 bits; one warp per (row, token)
struct DenseP { const void* W; int bf; int rows, n; const float* X; int ldx, T; float* Y; int ldy, round, flow; };
__device__ __forceinline__ void dense_one(const DenseP& p, int k, int lane) {
    const int r = k / p.T, t = k % p.T;
    const float* x = p.X + (size_t)t * p.ldx;
    const float v = p.bf ? cdot_w<u16>((const u16*)p.W + (size_t)r * p.n, x, p.n, lane) : cdot_w<float>((const float*)p.W + (size_t)r * p.n, x, p.n, lane);
    if (lane == 0) p.Y[(size_t)t * p.ldy + r] = p.round ? rr(v, p.flow) : v;
}
extern "C" __global__ void __launch_bounds__(256) ink_dense(DenseP p) {
    const int lane = threadIdx.x & 31, k = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (k >= p.rows * p.T) return;
    dense_one(p, k, lane);
}
// two independent dense products in one launch (rows of a, then rows of b): same per-row operations
struct DenseP2 { DenseP a, b; };
extern "C" __global__ void __launch_bounds__(256) ink_dense2(DenseP2 q) {
    const int lane = threadIdx.x & 31, k = blockIdx.x * 8 + (threadIdx.x >> 5), na = q.a.rows * q.a.T;
    if (k < na) dense_one(q.a, k, lane);
    else if (k - na < q.b.rows * q.b.T) dense_one(q.b, k - na, lane);
}
)KERNEL" R"KERNEL(
// ---- queries and relative states: (Log)ScaledL2Clip per head; grid T, threads = nh (queries) + nh (relative states)
struct QrelP { float* Q; const float* qs; float* RS; const float* rsc; int nh, hd, dr; float clip, rclip; int full; float alpha, floor_; const int* pos; int flow; };
// grid (T, 2 * nh), one block of 128 threads per head vector: the scaled values are loaded in parallel into shared memory,
// then one thread sums the squares in index order (the CPU order), then all threads write (same operations, same bits)
extern "C" __global__ void __launch_bounds__(128) ink_qrel(QrelP p) {
    const int t = blockIdx.x, k = blockIdx.y, i0 = threadIdx.x;
    const bool isq = k < p.nh; const int h = isq ? k : k - p.nh, d = isq ? p.hd : p.dr;
    float* y = isq ? p.Q + ((size_t)t * p.nh + h) * p.hd : p.RS + ((size_t)t * p.nh + h) * p.dr;
    const float* sc = (isq ? p.qs : p.rsc) + (size_t)h * d; const float clip = isq ? p.clip : p.rclip;
    __shared__ float ys[512]; __shared__ float sf;
    for (int i = i0; i < d; i += blockDim.x) ys[i] = __fmul_rn(y[i], sc[i]);
    __syncthreads();
    if (i0 == 0) {
        float ss = 0.f;
        for (int i = 0; i < d; i++) ss = __fadd_rn(ss, __fmul_rn(ys[i], ys[i]));
        sf = fminf(__fdiv_rn(clip, __fadd_rn(__fsqrt_rn(ss), 1e-6f)), 1.0f);
    }
    __syncthreads();
    const float f = sf;
    const float v = fmaxf(__fdiv_rn((float)(p.pos[0] + t + 1), p.floor_), 1.0f);
    const float tau = __fadd_rn(1.0f, __fmul_rn(p.alpha, fm_logf(v)));
    for (int i = i0; i < d; i += blockDim.x) { float z = rr(__fmul_rn(ys[i], f), p.flow); if (p.full) z = rr(__fmul_rn(z, tau), p.flow); y[i] = z; }
}
// ---- keys / values: short conv (static or dynamic) with history, L2 clip / unweighted RMSNorm, ring store; grid nkv, hd thr
struct KVP { const float* Kp; const float* Vp; const float* kw; const float* vw; const float* DK; const float* DV; float* kh; float* vh; float* kc; float* vc;
             int KD, hd, K, dyn, nkv, cap, T; float dv, clip, eps; const int* pos; int flow, kv16; float* klog; float* vlog;
             const int* pt; int psh; };
// R1 (paged KV): pt = page table of the state (page id of positions [j << psh, (j + 1) << psh)), null = contiguous / ring buffer.
// Only the row address changes: every kernel keeps its order of computation (criterion PG1).
__device__ __forceinline__ size_t kv_row(const int* pt, int psh, int cap, int kp) {
    return pt ? (((size_t)pt[kp >> psh] << psh) | (size_t)(kp & ((1 << psh) - 1))) : (size_t)(kp % cap);
}
// klog / vlog (speculative verification passes, else null): rows 0..K-2 = the history before the pass, row K-1+t = input of
// token t; the history after the first n tokens is rows n..n+K-2 (ink_hcommit). The outputs do not depend on the logs.
extern "C" __global__ void __launch_bounds__(512) ink_kv(KVP p) {
    const int g = blockIdx.x, i = threadIdx.x, c = g * p.hd + i, K = p.K, C = p.KD;
    __shared__ float sk[512], sv[512], sf[2];
    if (p.klog) for (int j = 0; j < K - 1; j++) { p.klog[(size_t)j * C + c] = p.kh[(size_t)j * C + c]; p.vlog[(size_t)j * C + c] = p.vh[(size_t)j * C + c]; }
    const bool k4 = K == 4;                                 // K = 4: weights and history requested together, history kept in registers
    float hh[2][3], ww[2][4];
    if (k4) {
#pragma unroll
        for (int j = 0; j < 3; j++) { hh[0][j] = p.kh[(size_t)j * C + c]; hh[1][j] = p.vh[(size_t)j * C + c]; }
#pragma unroll
        for (int j = 0; j < 4; j++) { const size_t o = p.dyn ? (size_t)j * C + c : (size_t)c * 4 + j; ww[0][j] = p.kw[o]; ww[1][j] = p.vw[o]; }
    }
    for (int t = 0; t < p.T; t++) {
        float out[2];
        if (k4) {
            const float x0 = p.Kp[(size_t)t * C + c], x1 = p.Vp[(size_t)t * C + c]; float dy[2][4];
            if (p.dyn) {
                const size_t o = (size_t)t * p.nkv * 4 + (size_t)g * 4;
#pragma unroll
                for (int j = 0; j < 4; j++) { dy[0][j] = p.DK[o + j]; dy[1][j] = p.DV[o + j]; }
            }
            if (p.klog) { p.klog[(size_t)(3 + t) * C + c] = x0; p.vlog[(size_t)(3 + t) * C + c] = x1; }
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const float x = u ? x1 : x0; const float* h = hh[u]; const float* w = ww[u]; float s;
                if (!p.dyn) s = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.f, __fmul_rn(w[0], h[0])), __fmul_rn(w[1], h[1])), __fmul_rn(w[2], h[2])), __fmul_rn(w[3], x));
                else { const float* d = dy[u]; s = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.f, __fmul_rn(x, __fadd_rn(w[0], d[0]))), __fmul_rn(h[2], __fadd_rn(w[1], d[1]))), __fmul_rn(h[1], __fadd_rn(w[2], d[2]))), __fmul_rn(h[0], __fadd_rn(w[3], d[3]))); }
                out[u] = rr(__fdiv_rn(__fadd_rn(s, x), p.dv), p.flow);
                hh[u][0] = hh[u][1]; hh[u][1] = hh[u][2]; hh[u][2] = x;
            }
            if (t == p.T - 1)
#pragma unroll
                for (int j = 0; j < 3; j++) { p.kh[(size_t)j * C + c] = hh[0][j]; p.vh[(size_t)j * C + c] = hh[1][j]; }
        } else
        for (int u = 0; u < 2; u++) {
            const float x = (u ? p.Vp : p.Kp)[(size_t)t * C + c]; const float* w = u ? p.vw : p.kw; float* hist = u ? p.vh : p.kh;
            if (p.klog) (u ? p.vlog : p.klog)[(size_t)(K - 1 + t) * C + c] = x;
            float s = 0.f;
            if (!p.dyn) {
                for (int j = 0; j < K - 1; j++) s = __fadd_rn(s, __fmul_rn(w[(size_t)c * K + j], hist[(size_t)j * C + c]));
                s = __fadd_rn(s, __fmul_rn(w[(size_t)c * K + K - 1], x));
            } else {
                const float* dyn = (u ? p.DV : p.DK) + (size_t)t * p.nkv * K + (size_t)g * K;
                for (int lag = 0; lag < K; lag++) {
                    const float xv = lag == 0 ? x : hist[(size_t)(K - 1 - lag) * C + c];
                    s = __fadd_rn(s, __fmul_rn(xv, __fadd_rn(w[(size_t)lag * C + c], dyn[lag])));
                }
            }
            out[u] = rr(__fdiv_rn(__fadd_rn(s, x), p.dv), p.flow);
            for (int j = 0; j + 1 < K - 1; j++) hist[(size_t)j * C + c] = hist[(size_t)(j + 1) * C + c];
            if (K > 1) hist[(size_t)(K - 2) * C + c] = x;
        }
        sk[i] = out[0]; sv[i] = out[1];
        __syncthreads();
        if (i == 0) {
            float ss = 0.f; for (int k = 0; k < p.hd; k++) ss = __fadd_rn(ss, __fmul_rn(sk[k], sk[k]));
            sf[0] = fminf(__fdiv_rn(p.clip, __fadd_rn(__fsqrt_rn(ss), 1e-6f)), 1.0f);
        } else if (i == 1) sf[1] = rinv(ss32_serial(sv, p.hd), p.hd, p.eps);
        __syncthreads();
        const size_t slot = kv_row(p.pt, p.psh, p.cap, p.pos[0] + t) * C;
        const float kv = rr(__fmul_rn(sk[i], sf[0]), p.flow), vv = rr(__fmul_rn(sv[i], sf[1]), p.flow);
        if (p.kv16) { ((u16*)p.kc)[slot + c] = (u16)(__float_as_uint(kv) >> 16); ((u16*)p.vc)[slot + c] = (u16)(__float_as_uint(vv) >> 16); }
        else { p.kc[slot + c] = kv; p.vc[slot + c] = vv; }
        __syncthreads();
    }
}
// ---- attention of each (token, head): scores with relative bias, sink, softmax, values, output gate; grid T * nh, 128 thr
struct AttnP { const float* Q; const float* RS; const float* SK; const float* G; const float* kc; const float* vc; const float* proj;
               int E, dr, nh, nkv, hd, cap, window, sl, maxk; const int* pos; float scale; float* sc; float* core; int flow; float* part; int nbmax, kv16;
               const int* pt; int psh; };
// 512 threads: scores in parallel; values by blocks of 128 keys (thread groups of hd threads take blocks in turn, block sums
// in global scratch), then the block sums in block order -- the CPU order (ink.inc, INK_KB)
extern "C" __global__ void __launch_bounds__(512) ink_attn(AttnP p) {
    const int b = blockIdx.x, t = b / p.nh, h = b % p.nh, g = h / (p.nh / p.nkv), KD = p.nkv * p.hd, QD = p.nh * p.hd;
    const int pp = p.pos[0] + t, lo = p.sl ? max(0, pp - p.window + 1) : 0, nk = pp - lo + 1;
    const float* q = p.Q + (size_t)t * QD + (size_t)h * p.hd; const float* rs = p.RS + ((size_t)t * p.nh + h) * p.dr;
    float* S = p.sc + (size_t)b * p.maxk;
    const float sink = p.SK[(size_t)t * p.nh + h];
    __shared__ float red[512]; __shared__ float sden; __shared__ float qsh[512];
    for (int i = threadIdx.x; i < p.hd; i += blockDim.x) qsh[i] = q[i];
    __syncthreads();
    float mx = sink;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const int kp = lo + j, d = pp - kp;
        const size_t ko = kv_row(p.pt, p.psh, p.cap, kp) * KD + (size_t)g * p.hd;
        const float dq = p.kv16 ? cdot_s<u16>(qsh, (const u16*)p.kc + ko, p.hd) : cdot_s<float>(qsh, p.kc + ko, p.hd);
        float s = rr(__fmul_rn(rr(dq, p.flow), p.scale), p.flow);
        if (d < p.E) { float bb = 0.f; for (int r = 0; r < p.dr; r++) bb = __fadd_rn(bb, __fmul_rn(rs[r], p.proj[(size_t)r * p.E + d])); s = rr(__fadd_rn(s, rr(bb, p.flow)), p.flow); }
        S[j] = s; mx = fmaxf(mx, s);
    }
    red[threadIdx.x] = mx; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = fm_expf(__fsub_rn(S[j], mx));
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x; float pl = 0.f;
        for (int j = lane; j < nk; j += 32) pl = __fadd_rn(pl, S[j]);
        float den = 0.f;
        for (int k = 0; k < 32; k++) { const float v = __shfl_sync(0xffffffffu, pl, k); den = k == 0 ? v : __fadd_rn(den, v); }
        if (lane == 0) sden = __fadd_rn(den, fm_expf(__fsub_rn(sink, mx)));
    }
    __syncthreads();
    const float den = sden;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = rr(__fdiv_rn(S[j], den), p.flow);     // probabilities, once
    __syncthreads();
    const int ng = blockDim.x / p.hd, grp = threadIdx.x / p.hd, i = threadIdx.x % p.hd, nb = (nk + 127) / 128;
    float* P = p.part + (size_t)b * p.nbmax * p.hd;
    if (grp < ng) {
        const size_t vo = (size_t)g * p.hd + i;
        for (int kb = grp; kb < nb; kb += ng) {
            float s = 0.f;
            if (p.pt) {                                  // paged KV: same sum, same order, rows through the page table
                if (p.kv16) { const u16* vb = (const u16*)p.vc + vo; for (int j = kb * 128; j < min(nk, kb * 128 + 128); j++) s = __fadd_rn(s, __fmul_rn(S[j], ldw(vb, (int)(kv_row(p.pt, p.psh, p.cap, lo + j) * KD)))); }
                else { const float* vb = p.vc + vo; for (int j = kb * 128; j < min(nk, kb * 128 + 128); j++) s = __fadd_rn(s, __fmul_rn(S[j], vb[kv_row(p.pt, p.psh, p.cap, lo + j) * KD])); }
            } else
            if (p.kv16) { const u16* vb = (const u16*)p.vc + vo; for (int j = kb * 128; j < min(nk, kb * 128 + 128); j++) s = __fadd_rn(s, __fmul_rn(S[j], ldw(vb, (int)((size_t)((lo + j) % p.cap) * KD)))); }
            else { const float* vb = p.vc + vo; for (int j = kb * 128; j < min(nk, kb * 128 + 128); j++) s = __fadd_rn(s, __fmul_rn(S[j], vb[(size_t)((lo + j) % p.cap) * KD])); }
            P[(size_t)kb * p.hd + i] = s;
        }
    }
    __syncthreads();
    if (threadIdx.x < p.hd) {
        float acc = P[i];
        for (int kb = 1; kb < nb; kb++) acc = __fadd_rn(acc, P[(size_t)kb * p.hd + i]);
        const float gt = p.G[(size_t)t * QD + (size_t)h * p.hd + i];
        p.core[(size_t)t * QD + (size_t)h * p.hd + i] = rr(__fmul_rn(rr(acc, p.flow), fm_sigmoidf(gt)), p.flow);
    }
}
// ---- post-attention / post-MLP short conv (channels, tokens in order); mode 0: out = boundary ? v : h + v; mode 1:
// out = round(res + v)
struct PConvP { const float* x; const float* w; float* hist; int C, K, T, mode, boundary; float dv; const float* h; const float* res; float* out; int flow; float* log; };
extern "C" __global__ void ink_pconv(PConvP p) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= p.C) return;
    const int K = p.K;
    if (p.log) for (int j = 0; j < K - 1; j++) p.log[(size_t)j * p.C + c] = p.hist[(size_t)j * p.C + c];     // same log as ink_kv
    if (K == 4 && p.T == 1) {
        const float h0 = p.hist[c], h1 = p.hist[p.C + c], h2 = p.hist[2 * p.C + c], x = p.x[c], base = p.mode == 0 ? (p.boundary ? 0.f : p.h[c]) : p.res[c]; const float4 w = *(const float4*)(p.w + (size_t)c * 4);
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.f, __fmul_rn(w.x, h0)), __fmul_rn(w.y, h1)), __fmul_rn(w.z, h2)), __fmul_rn(w.w, x));
        const float v = rr(__fdiv_rn(__fadd_rn(s, x), p.dv), p.flow);
        if (p.log) p.log[3 * (size_t)p.C + c] = x;
        p.hist[c] = h1; p.hist[p.C + c] = h2; p.hist[2 * p.C + c] = x;
        p.out[c] = p.mode == 0 ? (p.boundary ? v : __fadd_rn(base, v)) : rr(__fadd_rn(base, v), p.flow);
        return;
    }
    for (int t = 0; t < p.T; t++) {
        const float x = p.x[(size_t)t * p.C + c]; float s = 0.f;
        if (p.log) p.log[(size_t)(K - 1 + t) * p.C + c] = x;
        for (int j = 0; j < K - 1; j++) s = __fadd_rn(s, __fmul_rn(p.w[(size_t)c * K + j], p.hist[(size_t)j * p.C + c]));
        s = __fadd_rn(s, __fmul_rn(p.w[(size_t)c * K + K - 1], x));
        const float v = rr(__fdiv_rn(__fadd_rn(s, x), p.dv), p.flow);
        for (int j = 0; j + 1 < K - 1; j++) p.hist[(size_t)j * p.C + c] = p.hist[(size_t)(j + 1) * p.C + c];
        if (K > 1) p.hist[(size_t)(K - 2) * p.C + c] = x;
        const size_t o = (size_t)t * p.C + c;
        if (p.mode == 0) p.out[o] = p.boundary ? v : __fadd_rn(p.h[o], v);
        else p.out[o] = rr(__fadd_rn(p.res[o], v), p.flow);
    }
}
)KERNEL" R"KERNEL(
// ---- router: sigmoid scores, top-k on score + bias (ties: lower expert first), normalised weights, ascending order
struct TopP { const float* lg; const float* eb; int NE, KK; float scale; int* sel; float* wt; int* ord; int* cnt; };
// one block of 128 threads per token (n_exp <= 512): each round picks the largest score + bias among the experts not yet
// chosen, ties to the lower expert id (= the CPU partial_sort order); the selection does not depend on the reduction order
extern "C" __global__ void __launch_bounds__(128) ink_topk(TopP p) {
    const int t = blockIdx.x, tid = threadIdx.x; const float* l = p.lg + (size_t)t * p.NE;
    __shared__ float s[512], bb[512]; __shared__ float rv[128]; __shared__ int ri[128]; __shared__ int idx[64];
    for (int e = tid; e < p.NE; e += blockDim.x) { s[e] = fm_sigmoidf(l[e]); bb[e] = __fadd_rn(s[e], p.eb[e]); }
    __syncthreads();
    // one pass: the rank of expert e in the strict order (score + bias descending, then lower id) is its round number in the
    // round-by-round selection above, so idx[rank] = e gives the same list
    (void)ri;
    for (int e = tid; e < p.NE; e += blockDim.x) {
        const float v = bb[e]; int rank = 0;
        for (int f = 0; f < p.NE; f++) { const float w = bb[f]; rank += (w > v) || (w == v && f < e); }
        if (rank < p.KK) idx[rank] = e;
    }
    __syncthreads();
    if (tid == 0) { float sum = 0.f; for (int k = 0; k < p.KK; k++) sum = __fadd_rn(sum, s[idx[k]]); rv[0] = sum; }
    __syncthreads();
    if (tid < p.KK) {                                       // ord[r] = slot of the r-th smallest expert id
        const int k = tid, e = idx[k];
        p.sel[t * p.KK + k] = e; p.wt[t * p.KK + k] = __fmul_rn(__fdiv_rn(s[e], __fadd_rn(rv[0], 1e-20f)), p.scale);
        if (p.cnt) atomicAdd(p.cnt + e, 1);
        int rank = 0; for (int j = 0; j < p.KK; j++) rank += idx[j] < e;
        p.ord[t * p.KK + rank] = k;
    }
}
// sampling on the device: max, then the candidates with (x - max) / T >= -cut (index, logit; order of arrival) and the
// probability mass of the others relative to the max (sum of exp in double); out = [count, max, tail mass, idx[cap], val[cap]]
__device__ __forceinline__ void samp_body(const float* x, int n, float invT, float cut, int cap, char* out);
extern "C" __global__ void __launch_bounds__(1024) ink_samp(const float* x, int n, float invT, float cut, int cap, char* out) { samp_body(x, n, invT, cut, cap, out); }
// the same for the T rows of a verification pass (row b: logits x + b * ld, output out + b * ostride)
extern "C" __global__ void __launch_bounds__(1024) ink_samp_rows(const float* x, int ld, int n, float invT, float cut, int cap, char* out, int ostride) {
    samp_body(x + (size_t)blockIdx.x * ld, n, invT, cut, cap, out + (size_t)blockIdx.x * ostride);
}
__device__ __forceinline__ void samp_body(const float* x, int n, float invT, float cut, int cap, char* out) {
    __shared__ float v[1024]; __shared__ double d[1024]; __shared__ int cnt;
    const int tid = threadIdx.x;
    float m = -__int_as_float(0x7f800000);
    for (int i = tid; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    v[tid] = m; if (tid == 0) cnt = 0; __syncthreads();
    for (int o = 512; o > 0; o >>= 1) { if (tid < o) v[tid] = fmaxf(v[tid], v[tid + o]); __syncthreads(); }
    m = v[0];
    int* ci = (int*)(out + 16); float* cv = (float*)(out + 16 + (size_t)cap * 4);
    double so = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float z = __fmul_rn(__fsub_rn(x[i], m), invT);
        if (z >= -cut) { const int q = atomicAdd(&cnt, 1); if (q < cap) { ci[q] = i; cv[q] = x[i]; } }
        else so += (double)expf(z);
    }
    d[tid] = so; __syncthreads();
    for (int o = 512; o > 0; o >>= 1) { if (tid < o) d[tid] += d[tid + o]; __syncthreads(); }
    if (tid == 0) { *(int*)out = cnt; *(float*)(out + 4) = m; *(double*)(out + 8) = d[0]; }
}
// greedy decoding on the device: first index of the largest logit (numpy argmax), one block of 1024 threads
__device__ __forceinline__ void argmax_body(const float* x, int n, int* out);
extern "C" __global__ void __launch_bounds__(1024) ink_argmax(const float* x, int n, int* out) { argmax_body(x, n, out); }
extern "C" __global__ void __launch_bounds__(1024) ink_argmax_rows(const float* x, int ld, int n, int* out) { argmax_body(x + (size_t)blockIdx.x * ld, n, out + blockIdx.x); }
// commit of a speculative verification pass: the history of each convolution after the first n tokens of the pass is rows
// n .. n + K-2 of its log (written by ink_kv / ink_pconv); one table entry per (application, convolution)
struct HcE { float* hist; const float* log; int C, pad; };
extern "C" __global__ void ink_hcommit(const HcE* tab, int n, int Km1) {
    const HcE e = tab[blockIdx.y];
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < Km1 * e.C; k += gridDim.x * blockDim.x) e.hist[k] = e.log[(size_t)n * e.C + k];
}
__device__ __forceinline__ void argmax_body(const float* x, int n, int* out) {
    __shared__ float v[1024]; __shared__ int ix[1024];
    float bv = 0.f; int bi = -1;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (bi < 0 || x[i] > bv) { bv = x[i]; bi = i; }
    v[threadIdx.x] = bv; ix[threadIdx.x] = bi; __syncthreads();
    for (int o = 512; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const int j = ix[threadIdx.x + o];
            if (j >= 0 && (ix[threadIdx.x] < 0 || v[threadIdx.x + o] > v[threadIdx.x] || (v[threadIdx.x + o] == v[threadIdx.x] && j < ix[threadIdx.x]))) { v[threadIdx.x] = v[threadIdx.x + o]; ix[threadIdx.x] = j; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = ix[0];
}
// ---- F1X4 job table of the selected (token, expert) pairs: job k = template of expert sel[k], X row, Y row k
struct MkP { const FXJob* tmpl; const int* sel; int npair, KK; const float* X; int ldx, xpair; float* Y; int m, bpj, upw, nunits; FXJob* jobs; float* P; int pstride; };
__device__ __forceinline__ FXJob mk_job(const MkP& p, int k) {
    FXJob J = p.tmpl[p.sel[k]];
    J.X = p.X + (size_t)(p.xpair ? k : k / p.KK) * p.ldx; J.Y = p.Y + (size_t)k * p.m; J.P = p.P ? p.P + (size_t)k * p.pstride : 0;
    J.ldx = p.ldx; J.ldy = p.m; J.block0 = k * p.bpj; J.upw = p.upw; J.nunits = p.nunits;
    return J;
}
extern "C" __global__ void ink_mkjobs(MkP p) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= p.npair) return;
    p.jobs[k] = mk_job(p, k);
}
// fused job table + expert products: block b runs pair b / bpj with the job built in place (same job as ink_mkjobs)
extern "C" __global__ void __launch_bounds__(256) ink_fxm(MkP p) {
    const int k = blockIdx.x / p.bpj; if (k >= p.npair) return;
    const FXJob J = mk_job(p, k);
    fx_body<1, false>(J);
}
// the same pairs with the session-8 fw unit (whole pairs read 9 words at a time + read-ahead; same decode, products and
// epilogue as fx -> bit-identical), grid sized to the occupancy, warps take the (pair, tile, segment) units grid-stride
extern "C" __global__ void __launch_bounds__(256, FW_MINB) ink_fwm(MkP p) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = p.npair * p.nunits;
    int kc = -1; FXJob J;
    for (int g = blockIdx.x * 8 + warp; g < tot; g += gridDim.x * 8) {
        const int k = g / p.nunits, u = g - k * p.nunits;
        if (k != kc) { J = mk_job(p, k); kc = k; }
        fw_unit<1, false>(J, u, lane, warp);
    }
}
// value of row i of pair k: the fx output, or the ordered reduction of its K-segment partials (= ink_red)
__device__ __forceinline__ float pair_row(const MkP& p, int k, int i) {
    if (!p.P) return p.Y[(size_t)k * p.m + i];
    const int nseg = p.pstride / p.m;                      // every expert of a layer has the same K segments
    const float* P = p.P + (size_t)k * p.pstride + i; float s = 0.f;
    for (int q = 0; q < nseg; q += 12) {
        float v[12];
#pragma unroll
        for (int u = 0; u < 12; u++) v[u] = q + u < nseg ? P[(size_t)(q + u) * p.m] : 0.f;
#pragma unroll
        for (int u = 0; u < 12; u++) if (q + u < nseg) s = q + u ? __fadd_rn(s, v[u]) : v[u];
    }
    return bf16r(s);
}
// w13 reduction + softcapped SwiGLU (= ink_red then ink_act); grid ((I + 255) / 256, npair)
struct RedActP { MkP p; float* act; int I; float gcap, ucap; int flow; };
extern "C" __global__ void ink_red_act(RedActP q) {
    const int k = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= q.I || k >= q.p.npair) return;
    const float g = pair_row(q.p, k, i), u = pair_row(q.p, k, q.I + i);
    q.act[(size_t)k * q.I + i] = rr(__fmul_rn(__fmul_rn(softcap_(g, q.gcap), fm_sigmoidf(g)), softcap_(u, q.ucap)), q.flow);
}
// w2 reduction + combine of the pairs of each token in ascending expert order (= ink_red then ink_combine); grid ((H + 255) / 256, T)
struct RedCombP { MkP p; const float* wt; const int* ord; int KK, H; float* out; int flow; };
__device__ __forceinline__ float comb_row(const RedCombP& q, const int t, const int i) {
    float acc = 0.f; const int nseg = q.p.P ? q.p.pstride / q.p.m : 0;
    if (q.KK == 8 && nseg > 0) {                           // the 8 experts of the token advance together, segment by segment
        int od[8]; float w[8], s[8], v[8];
#pragma unroll
        for (int r = 0; r < 8; r++) od[r] = q.ord[t * 8 + r];
#pragma unroll
        for (int r = 0; r < 8; r++) w[r] = q.wt[t * 8 + od[r]];
        const float* P = q.p.P + (size_t)t * 8 * q.p.pstride + i;
#pragma unroll
        for (int r = 0; r < 8; r++) s[r] = P[(size_t)od[r] * q.p.pstride];
        for (int g = 1; g < nseg; g++) {
#pragma unroll
            for (int r = 0; r < 8; r++) v[r] = P[(size_t)od[r] * q.p.pstride + (size_t)g * q.p.m];
#pragma unroll
            for (int r = 0; r < 8; r++) s[r] = __fadd_rn(s[r], v[r]);
        }
#pragma unroll
        for (int r = 0; r < 8; r++) acc = __fadd_rn(acc, __fmul_rn(bf16r(s[r]), w[r]));
        return acc;
    }
    for (int r = 0; r < q.KK; r++) { const int s = q.ord[t * q.KK + r], k = t * q.KK + s; acc = __fadd_rn(acc, __fmul_rn(pair_row(q.p, k, i), q.wt[k])); }
    return acc;
}
extern "C" __global__ void ink_red_comb(RedCombP q) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= q.H) return;
    q.out[(size_t)t * q.H + i] = rr(comb_row(q, t, i), q.flow);
}
// ordered reduction of the K-segment partials of each pair (T = 1): y = bf16(((p_0 + p_1) + p_2) + ...), fk_reduce order
extern "C" __global__ void ink_red(const FXJob* jobs, int nj) {
    const FXJob& J = jobs[blockIdx.y]; if ((int)blockIdx.y >= nj || J.nseg <= 1) return;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < J.m; row += gridDim.x * blockDim.x) {
        float s = J.P[row];
        for (int q = 1; q < J.nseg; q++) s = __fadd_rn(s, J.P[(size_t)q * J.m + row]);
        J.Y[row] = bf16r(s);
    }
}
// FV2 experts (VRAM-saving placement): the same job tables for the fk kernel (fk_body unchanged, ESC variant: correct for
// matrices with and without escapes), its symbol table loaded per block exactly as fk_kernel_body does
struct MkFP { const FKJob* tmpl; const int* sel; int npair, KK; const float* X; int ldx, xpair; float* Y; int m, bpj, upw, nunits; FKJob* jobs; };
extern "C" __global__ void ink_mkjobs_fk(MkFP p) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= p.npair) return;
    FKJob J = p.tmpl[p.sel[k]];
    J.X = p.X + (size_t)(p.xpair ? k : k / p.KK) * p.ldx; J.Y = p.Y + (size_t)k * p.m; J.P = 0;
    J.ldx = p.ldx; J.ldy = p.m; J.block0 = k * p.bpj; J.upw = p.upw; J.nunits = p.nunits;
    p.jobs[k] = J;
}
extern "C" __global__ void __launch_bounds__(256) ink_fkd(const FKJob* jobs, int nj, int* err) {
    int j = 0; while (j + 1 < nj && (int)blockIdx.x >= jobs[j + 1].block0) j++;
    const FKJob& J = jobs[j];
    u32* vt = s_vt;
#if FK_VT8
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) ((u8*)vt)[i] = (u8)(__ldg(J.vtab + i) & 255u);
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) { u32 e = __ldg(J.vtab + i); if ((e >> 20) == 0) vt[2048 + (i >> 12) * 256 + (e & 255u)] = ((e >> 8) & 4095u) | ((u32)(i & 4095) << 16); }
#else
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) vt[i] = __ldg(J.vtab + i);
#endif
    __syncthreads();
    fk_body<1, true, false>(J, vt, err);
}
// MIXED experts (hybrid "mixed"): per expert kind[e] = 0 (F1X4 resident, kernel fx) or 1 (FV2, read over PCIe, kernel fk).
// One block compacts the pairs of the pass into an fx table and an fk table (pair order kept), with their counts; the two
// kernels are launched over the worst-case grid and the blocks beyond the counts exit. fx and fk give identical bits.
struct MkMP { const FXJob* tx; const FKJob* tk; const int* kind; const int* sel; int npair, KK; const float* X; int ldx, xpair; float* Y; int m;
              int bpjx, upwx, nux, bpjk, upwk, nuk; FXJob* jx; FKJob* jk; int* cnt; };
extern "C" __global__ void __launch_bounds__(512) ink_mkjobs_mix(MkMP p) {
    __shared__ int kd[512];
    const int k = threadIdx.x;
    if (k < p.npair) kd[k] = p.kind[p.sel[k]];
    __syncthreads();
    if (k < p.npair) {
        int ix = 0, ik = 0; for (int j = 0; j < k; j++) { if (kd[j]) ik++; else ix++; }
        const float* X = p.X + (size_t)(p.xpair ? k : k / p.KK) * p.ldx; float* Y = p.Y + (size_t)k * p.m;
        if (!kd[k]) { FXJob J = p.tx[p.sel[k]]; J.X = X; J.Y = Y; J.P = 0; J.ldx = p.ldx; J.ldy = p.m; J.block0 = ix * p.bpjx; J.upw = p.upwx; J.nunits = p.nux; p.jx[ix] = J; }
        else { FKJob J = p.tk[p.sel[k]]; J.X = X; J.Y = Y; J.P = 0; J.ldx = p.ldx; J.ldy = p.m; J.block0 = ik * p.bpjk; J.upw = p.upwk; J.nunits = p.nuk; p.jk[ik] = J; }
    }
    if (k == 0) { int nx = 0; for (int j = 0; j < p.npair; j++) nx += kd[j] == 0; p.cnt[0] = nx; p.cnt[1] = p.npair - nx; }
}
extern "C" __global__ void __launch_bounds__(256) ink_fxd_c(const FXJob* jobs, const int* cnt, int bpj) {
    const int j = blockIdx.x / bpj; if (j >= cnt[0]) return;
    fx_body<1, false>(jobs[j]);
}
extern "C" __global__ void __launch_bounds__(256) ink_fkd_c(const FKJob* jobs, const int* cnt, int bpj, int* err) {
    const int j = blockIdx.x / bpj; if (j >= cnt[1]) return;
    const FKJob& J = jobs[j];
    u32* vt = s_vt;
#if FK_VT8
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) ((u8*)vt)[i] = (u8)(__ldg(J.vtab + i) & 255u);
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) { u32 e = __ldg(J.vtab + i); if ((e >> 20) == 0) vt[2048 + (i >> 12) * 256 + (e & 255u)] = ((e >> 8) & 4095u) | ((u32)(i & 4095) << 16); }
#else
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) vt[i] = __ldg(J.vtab + i);
#endif
    __syncthreads();
    fk_body<1, true, false>(J, vt, err);
}
// fx_body (unchanged) on a job table in device memory, one token per job
extern "C" __global__ void __launch_bounds__(256) ink_fxd(const FXJob* jobs, int nj) {
    int j = 0; while (j + 1 < nj && (int)blockIdx.x >= jobs[j + 1].block0) j++;
    fx_body<1, false>(jobs[j]);
}
// ---- softcapped SwiGLU of each pair; combine of the pairs of each token in ascending expert order
extern "C" __global__ void ink_act(const float* gu, float* act, int npair, int I, float gcap, float ucap, int flow) {
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (k >= (size_t)npair * I) return;
    const size_t pr = k / I, i = k % I; const float g = gu[pr * 2 * I + i], u = gu[pr * 2 * I + I + i];
    act[k] = rr(__fmul_rn(__fmul_rn(softcap_(g, gcap), fm_sigmoidf(g)), softcap_(u, ucap)), flow);
}
extern "C" __global__ void ink_combine(const float* dn, const float* wt, const int* ord, int T, int KK, int H, float* out, int flow) {
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (k >= (size_t)T * H) return;
    const int t = (int)(k / H), i = (int)(k % H); float acc = 0.f;
    for (int r = 0; r < KK; r++) { const int s = ord[t * KK + r]; acc = __fadd_rn(acc, __fmul_rn(dn[((size_t)t * KK + s) * H + i], wt[t * KK + s])); }
    out[k] = rr(acc, flow);
}
extern "C" __global__ void ink_softcap(const float* in, int ldi, float* out, int V, int T, float cap) {
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (k >= (size_t)T * V) return;
    const size_t t = k / V, v = k % V; out[k] = softcap_(in[t * ldi + v], cap);
}
)KERNEL";

// ------------------------------------------------------------------------------------------------ host side
struct RmsPH { CUdeviceptr x[3], w[3], y[3]; int H; float eps; int flow; };
struct BarPH { CUdeviceptr st[8]; int ns; CUdeviceptr part, Q; int nq; CUdeviceptr out[4]; int H; float sc; CUdeviceptr tmp; };
struct MsgPH { CUdeviceptr h, m, out, down, fg, mg; int H, R; float eps; int flow; CUdeviceptr tmp, gd; };
struct DensePH { CUdeviceptr W; int bf, rows, n; CUdeviceptr X; int ldx, T; CUdeviceptr Y; int ldy, round, flow; };
struct DenseP2H { DensePH a, b; };
#if defined(__APPLE__) && defined(FORMIC_METAL)
struct DenseCxH { CUdeviceptr sm, nb, em, eo, es; };
struct DenseP2XH { DensePH a, b; DenseCxH c; };
#endif
struct QrelPH { CUdeviceptr Q, qs, RS, rsc; int nh, hd, dr; float clip, rclip; int full; float alpha, floor_; CUdeviceptr pos; int flow; };
struct KVPH { CUdeviceptr Kp, Vp, kw, vw, DK, DV, kh, vh, kc, vc; int KD, hd, K, dyn, nkv, cap, T; float dv, clip, eps; CUdeviceptr pos; int flow, kv16; CUdeviceptr klog, vlog; CUdeviceptr pt; int psh; };
struct AttnPH { CUdeviceptr Q, RS, SK, G, kc, vc, proj; int E, dr, nh, nkv, hd, cap, window, sl, maxk; CUdeviceptr pos; float scale; CUdeviceptr sc, core; int flow; CUdeviceptr part; int nbmax, kv16; CUdeviceptr pt; int psh; };
struct PConvPH { CUdeviceptr x, w, hist; int C, K, T, mode, boundary; float dv; CUdeviceptr h, res, out; int flow; CUdeviceptr log; };
struct HcEH { CUdeviceptr hist, log; int C, pad; };
struct TopPH { CUdeviceptr lg, eb; int NE, KK; float scale; CUdeviceptr sel, wt, ord, cnt; };
struct MkMPH { CUdeviceptr tx, tk, kind, sel; int npair, KK; CUdeviceptr X; int ldx, xpair; CUdeviceptr Y; int m, bpjx, upwx, nux, bpjk, upwk, nuk; CUdeviceptr jx, jk, cnt; };
struct MkPH { CUdeviceptr tmpl, sel; int npair, KK; CUdeviceptr X; int ldx, xpair; CUdeviceptr Y; int m, bpj, upw, nunits; CUdeviceptr jobs; CUdeviceptr P; int pstride; };
struct RedActPH { MkPH p; CUdeviceptr act; int I; float gcap, ucap; int flow; };
struct RedCombPH { MkPH p; CUdeviceptr wt, ord; int KK, H; CUdeviceptr out; int flow; };

#include "ink_fast.inc"                             // session "vitesse 3090": kernels A / B + host mirrors + switches
#include "ink_group.inc"                            // session "vitesse 2": experts grouped by expert (T > 1 passes)
#include "ink_f3.inc"                               // F3 experts (3 bits per weight)
#include "ink_read.inc"                             // block reading of the prompts
#include "ink_attng.inc"                            // attention of the token passes by groups of heads
#include "ink_hcache.inc"                           // VRAM cache of the experts kept in host memory
#include "ink_vec.inc"                              // the vector steps of a layer in one launch
#include "ink_dspark.inc"                           // session "vitesse 2", phase 4: DSpark drafter (kernels + structs)

struct InkGLayer {
    CUdeviceptr qscale = 0, relscale = 0, relproj = 0, sink = 0, ogate = 0, kconv = 0, vconv = 0, kstat = 0, vstat = 0, kwp = 0, vwp = 0;
    CUdeviceptr in_ln = 0, q_ln = 0, k_ln = 0, v_ln = 0, post_ln = 0, pa_conv = 0, pm_conv = 0, attn_q = 0, mlp_q = 0, router = 0, ebias = 0;
    CUdeviceptr mg[4][3] = { { 0 } };
    CUdeviceptr og8 = 0, og8s = 0;                   // output gate in 8 bits and its scales (ink_attng.inc)
    CUdeviceptr t13 = 0, t2 = 0;                     // job templates of the experts (F1X4, or FV2 when fk)
    bool fk = false; int mode = 0;                  // experts: 0 all F1X4, 1 all FV2, 2 mixed, 3 F3 (and FV2 for the experts that do not fit)
    int nfv2 = 0;                                    // mode 3: number of FV2 experts of the layer
    CUdeviceptr tk13 = 0, tk2 = 0, kind = 0;         // mixed: FV2 templates and kind per expert
    CUdeviceptr cnt = 0;                             // expert selection counters (int32 per expert)
#if defined(__APPLE__) && defined(FORMIC_METAL)
    CUdeviceptr og_sm = 0, og_nb = 0, og_em = 0, og_eo = 0, og_es = 0;   // Metal: compact lossless output-gate view (ink_dense2c)
#endif
};
// R1 (paged KV): one pool of fixed-size pages per application with GLOBAL attention (same page id in every application's
// buffer), shared by the states created paged; the sliding applications keep their per-state ring (window + chunk rows).
struct InkKVPool {
    int psh = 8, P = 256, npages = 0;              // rows per page = 1 << psh
    std::vector<CUdeviceptr> k, v;                 // per application: pool buffer (0 for a sliding application)
    std::vector<int> free;                         // free page ids (LIFO)
    size_t bytes = 0;
};
struct InkGpu {
    CUmodule mod = nullptr;
    InkKVPool* pool = nullptr;                      // R1, fm_ink_kv_pool
    CUfunction f_lp = nullptr;      // W2 logits processor (lp_kernels.inc)
    CUfunction f_rmsr = nullptr, f_bar = nullptr, f_msg = nullptr, f_msg_b = nullptr, f_msg_c = nullptr, f_dense = nullptr, f_qrel = nullptr, f_kv = nullptr, f_attn = nullptr, f_pconv = nullptr,
               f_topk = nullptr, f_mkjobs = nullptr, f_fxd = nullptr, f_act = nullptr, f_combine = nullptr, f_softcap = nullptr, f_argmax = nullptr, f_mkjobs_fk = nullptr, f_fkd = nullptr, f_mkjobs_mix = nullptr, f_fxd_c = nullptr, f_fkd_c = nullptr, f_red = nullptr, f_samp = nullptr, f_dense2 = nullptr, f_fxm = nullptr, f_red_act = nullptr, f_red_comb = nullptr, f_fwm = nullptr, f_samp_rows = nullptr, f_argmax_rows = nullptr, f_hcommit = nullptr; int fw_grid = 0;
#if defined(__APPLE__) && defined(FORMIC_METAL)
    CUfunction f_dense2c = nullptr;                  // compact output gates (Metal)
#endif
    CUfunction f_msg3[3] = { nullptr, nullptr, nullptr }, f_bar_m = nullptr, f_barn = nullptr, f_route = nullptr, f_rcpc = nullptr,
               f_attn_v = nullptr, f_attn_sc = nullptr, f_attn_den = nullptr, f_attn_val = nullptr, f_attn_fin = nullptr;   // ink_fast.inc
    CUfunction f_grp_build = nullptr, f_grp_gather = nullptr, f_fwg[4] = { nullptr, nullptr, nullptr, nullptr }, f_red_act_g = nullptr, f_red_comb_g = nullptr;
    int fwg_grid[4] = { 0, 0, 0, 0 };                // ink_group.inc (resident blocks of each class kernel)
    int ag_segk = 64;      // positions per warp in the sliding layers
    CUfunction f_vec = nullptr; bool vec = false; int vec_W = 0, vec_nb = 0, vec_n = 0; CUdeviceptr vec_cnt = 0, vec_px = 0;      // ink_vec.inc: channels per block, blocks, passes since the counter was cleared
    CUfunction f_f3t = nullptr; int f3t_slots = 0;          // products by tables (ink_f3t): blocks resident on the card
    CUfunction f_f3m = nullptr, f_fks = nullptr, f_f3g[4] = { nullptr, nullptr, nullptr, nullptr }, f_fksg[4] = { nullptr, nullptr, nullptr, nullptr };   // F3 experts (ink_f3.inc)
    struct HostX { int layer, e; uint8_t* at; size_t bytes, cap; }; struct InkAdapt* ad = nullptr;      // experts in host memory, and their VRAM cache (ink_hcache.inc)
    CUfunction f_hcp = nullptr, f_hcc = nullptr; std::vector<HostX> hostx; std::vector<CUdeviceptr> hid; CUdeviceptr hc_mem = 0, hc_x = 0, hc_slots = 0, hc_plan = 0; size_t hc_slotb = 0; int hc_n = 0;
    CUfunction f_gate8 = nullptr, f_ung8 = nullptr; int g8 = 0;                              // output gate in 8 bits: 0 no, 1 yes, 2 both kept (tests)
    CUfunction f_ag[2] = { nullptr, nullptr }, f_agq[2] = { nullptr, nullptr }, f_kvq = nullptr; bool kv8 = false, flex = false; CUdeviceptr ag_part = 0, ag_cnt = 0; bool ag = false;      // attention by groups of heads (ink_attng.inc)
    CUfunction f_x3 = nullptr, f_ratt = nullptr, f_rattq = nullptr, f_rd_tobf = nullptr, f_rd_b2h = nullptr, f_rd_q = nullptr, f_rd_kv = nullptr, f_rd_hist = nullptr, f_rd_pconv = nullptr, f_rd_msg = nullptr, f_rd_act = nullptr, f_rd_comb = nullptr,
               f_rd_grp = nullptr, f_rd_unpack = nullptr; int x3_grid = 0; bool rd_on = true; struct InkRead* rd = nullptr;      // block reading (ink_read.inc)
    bool bfw = false;                                // router, sinks, message gates and dynamic conv projections held as bf16 bits (exact)
    bool f3_req = false, f3_table = false; int f3_table_T = 16; int f3_grid = 0, f3g_grid[4] = { 0, 0, 0, 0 }, sbpj13 = 0, sbpj2 = 0;       // sbpj: blocks of one FV2 expert beside F3 experts (K segments)
    CUfunction f_fwp[3] = { nullptr, nullptr, nullptr }; int fwp_grid[3] = { 0, 0, 0 };   // phase 1b, 2 / 3 / 4 stages
    CUevent ev_fork = nullptr, ev_join = nullptr;        // phases 2-3 (FORMIC_INK_PAR): branches on the side stream
    InkDS* ds = nullptr;                                // DSpark drafter (fm_ink_dspark_setup)
    std::vector<InkGLayer> L;
    CUdeviceptr embed_norm = 0, final_norm = 0, final_q = 0, msg_q = 0;
    int upw13 = 1, upw2 = 1, bpj13 = 0, bpj2 = 0, nu13 = 0, nu2 = 0, seg13 = 1, seg2 = 1;                 // F1X4 pair grids
    int kupw13 = 1, kupw2 = 1, kbpj13 = 0, kbpj2 = 0, knu13 = 0, knu2 = 0;           // FV2 pair grids
    bool ready = false, hybrid = false, mixed_req = false;
    double streamed_bytes = 0, resident_expert_bytes = 0; int n_streamed = 0, n_resident = 0;
    std::vector<CUdeviceptr> allocs;
    std::vector<void*> pinned;                       // page-locked chunks of the streamed experts (hybrid)
    std::unordered_map<const FE8*, uint64_t> host_src;   // streamed expert -> address of its FV2 data in a pinned chunk
};
static const int INK_TG = 64;                        // most tokens per GPU pass (graph tables); the pass size of a
                                                     // state is InkGState::tg (FORMIC_INK_CHUNK, 16 by default, 16..64)

struct InkGState {
    GpuBackend* G = nullptr; int max_ctx = 0, maxk = 0, nbmax = 0, tg = 16; bool kv16 = false;   // tg: tokens per pass
    bool kv8 = false, flex = false; int nfull = 0, npt = 0; CUdeviceptr ftab = 0; std::vector<unsigned long long> ftab_h; std::vector<InkPl> places; InkAdapt* ad = nullptr;   // KV in 8 bits; global KV in the places of the experts (ink_flex.inc)
    std::vector<CUdeviceptr> kc, vc, kh, vh, pah, pmh;
    CUdeviceptr sbuf = 0;                      // device sampling output (INK_SCAP candidates)
    CUdeviceptr pos = 0, arg = 0, apart = 0, X0 = 0, bar_tmp = 0, msg_tmp = 0, scores = 0, logits = 0, logit_out = 0;
    std::vector<CUdeviceptr> hb;                     // output of each application [TG x H]
    CUdeviceptr x[3] = { 0, 0, 0 }, gm[3] = { 0, 0, 0 }, msg[4] = { 0, 0, 0, 0 }, qin = 0, kin = 0, vin = 0, Q = 0, Kp = 0, Vp = 0, RS = 0, Gt = 0, SK = 0, DK = 0, DV = 0, core = 0, at = 0, res = 0, mi = 0, gmi = 0, xn = 0, mo = 0;
    CUdeviceptr lg = 0, sel = 0, wt = 0, ord = 0, gu = 0, act = 0, dn = 0, j13 = 0, j2 = 0, fx = 0, fxn = 0, jk13 = 0, jk2 = 0, mcnt = 0, pP = 0;
    // speculative verification (fm_ink_verify / fm_ink_spec_commit): input logs of the 4 convolutions of each application
    // ((K-1 + TG) rows each), commit table, multi-row argmax / sampling outputs, pending pass length (0 = none)
    std::vector<CUdeviceptr> lkh, lvh, lpah, lpmh; CUdeviceptr ctab = 0, argv = 0, sbufv = 0; int nct = 0, pend = 0;
    int bv_r0 = -1;                                  // R1 batched verification: first row of this state in the owner's last pass
    // ink_fast.inc scratch: 3 message-gate scratch areas, the messages of every loop layer of a pass, their bar scratch,
    // split-attention maxima; cur_end = position after the pass being enqueued (attention variant = f(bucket))
    CUdeviceptr msg_tmp3 = 0, msgall = 0, bar_tmp_m = 0, mxp = 0; int cur_end = 0;
    // ink_group.inc: job table, counters (jobs, pairs, distinct experts, visits), grouped inputs / partials / outputs
    CUdeviceptr gt = 0, gstat = 0, xg = 0, xa = 0, pg13 = 0, pg2 = 0, yg13 = 0, yg2 = 0;
    InkDSState* ds = nullptr;                        // DSpark drafter context of this state (buffers in allocs)
    InkKVPool* pool = nullptr; CUdeviceptr pt = 0;    // R1: paged state (global applications' KV in the pool), page table
    std::vector<int> pages;                          // host copy of the page table (pages[j] = page of rows [j*P, (j+1)*P))
    size_t dev_bytes = 0;                            // R1 capacity: bytes of this state's own allocations
    std::vector<CUdeviceptr> allocs;
    struct Gr { CUgraphExec ex = nullptr; uint64_t epoch = 0; int bucket = 0; } graph[INK_TG + 1], graph_v[INK_TG + 1];   // graph_v: verification passes
    struct BGr { CUgraphExec ex = nullptr; uint64_t epoch = 0; int seen = 0; bool failed = false; };
    std::unordered_map<uint64_t, BGr> bgraph;        // R1 (CG1): batch passes of which this state is the owner (ink_batch.inc)
    ~InkGState() {
        if (!G) return;
        for (auto& kv : bgraph) if (kv.second.ex) G->api.cuGraphExecDestroy(kv.second.ex);
        for (auto& g : graph) if (g.ex) G->api.cuGraphExecDestroy(g.ex);
        for (auto& g : graph_v) if (g.ex) G->api.cuGraphExecDestroy(g.ex);
        delete ds;
        if (pool) for (int pg : pages) pool->free.push_back(pg);
        if (flex && ad) for (auto& q : places) ad->vfree.push_back(q);
        for (auto p : allocs) G->api.cuMemFree(p);
    }
};
