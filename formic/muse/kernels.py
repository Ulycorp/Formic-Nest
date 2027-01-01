"""Kernels of the Muse engine (CUDA C++, compiled at the first start by NVRTC).

A pass holds up to T8 = 8 or 16 tokens. Matrices are read directly in the FG format by Tensor-Core kernels (fg_source): every warp takes the
same number of groups of 256 columns, whatever the tile they belong to, and leaves one partial sum per tile it touched; the small kernels that
follow add the partial sums and the list of extreme weights, then do the norms, the rotary embedding, the activations.

Layouts. Inputs x of a matrix: bf16 in the order of the B fragments of mma.m16n8k16, [token / 8][group][16][lane] x 4 values: value (token, col) is
at FRAG(token, col). Partial sums: Y[(segment * T8 + token) * rows + row]. Keys and values: see `att`."""
import numpy as np


def plan(words, V):
    n = 256 // V; tot = 32 * words - 8; k0 = tot // n; n1 = tot - k0 * n
    return [k0 + ((i + 1) * n1 // n - i * n1 // n) for i in range(n)]


HEAD = r"""
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8; typedef signed char s8; typedef unsigned long long u64;
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
struct Ctl { int T, pos, a, b; int dep[64]; unsigned long long anc[64]; };             // a = 1 (passes of the model): the tokens are a tree: depth of each one, and which ones it sees
#define FRAG(tok, col, ng) ((((size_t)((tok) >> 3) * (ng) + ((col) >> 8)) * 512 + (((col) >> 2) & 15) * 32 + ((tok) & 7) * 4 + (((col) >> 6) & 3)) * 4 + ((col) & 3))
// inputs of a matrix: fragments (passes of up to 16 tokens) or plain rows (blocks of a prompt, Ctl.b = 1)
#define XAT(ctl, tok, col, ng) ((ctl)->b ? (size_t)(tok) * ((ng) * 256) + (col) : FRAG(tok, col, ng))
__device__ __forceinline__ float bff(const u16 h) { return __uint_as_float((u32)h << 16); }
// inputs of the matrices of the passes: fp16 (the products are added up in fp16 over 256 columns, twice as fast as fp32 on these cards, then in fp32)
__device__ __forceinline__ float hff(const u16 h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
__device__ __forceinline__ u16 hf(const float f) { u16 r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u16 xv(const Ctl* c, const float f);
__device__ __forceinline__ u32 bf(const float f) { const u32 u = __float_as_uint(f); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }
__device__ __forceinline__ u16 xv(const Ctl* c, const float f) { return c->b == 1 ? (u16)bf(f) : hf(f); }
__device__ __forceinline__ u32 pk(const float a, const float b) { const u32 u = __float_as_uint(b); return bf(a) | ((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float hlo(const u32 x) { return hff((u16)x); }
__device__ __forceinline__ float hhi(const u32 x) { return hff((u16)(x >> 16)); }
// RTX 20 (HALF, sm_75): Tensor Cores for fp16 and integers, no bf16, smaller products (16 x 8 x 8 in fp16, 8 x 8 x 16 in integers). The same fragments
// then go through in two or four parts, and what the bf16 products read (st, pv) is written in fp16
#ifndef HALF
#define HALF (__CUDA_ARCH__ < 800)
#endif
#if HALF
__device__ __forceinline__ void mmh(u32* d, const u32* a, const u32 b0, const u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(a[3]), "r"(b1)); }
__device__ __forceinline__ void mma(float* d, const u32* a, const u32 b0, const u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[2]), "r"(a[3]), "r"(b1)); }
__device__ __forceinline__ void mq8(int* d, const u32 a, const u32 b) {              // 8 rows, 16 columns
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b)); }
__device__ __forceinline__ void mqu(int* d, const u32 a, const u32 b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b)); }
__device__ __forceinline__ void mi8(int* d, const u32* a, const uint2 b) { mq8(d, a[0], b.x); mq8(d + 2, a[1], b.x); mq8(d, a[2], b.y); mq8(d + 2, a[3], b.y); }
__device__ __forceinline__ void mu8(int* d, const u32* a, const uint2 b) { FOR(i, 4) d[i] = 0; mqu(d, a[0], b.x); mqu(d + 2, a[1], b.x); mqu(d, a[2], b.y); mqu(d + 2, a[3], b.y); }
__device__ __forceinline__ void mmi(int* d, const uint4& a, const uint2& b) { const u32 v[4] = { a.x, a.y, a.z, a.w }; mi8(d, v, b); }
__device__ __forceinline__ void mm0(int* d, const uint4& a, const uint2& b) { FOR(i, 4) d[i] = 0; mmi(d, a, b); }
// weights of an attention x values: fp16 stops at 65504, so the weights of these 16 keys are taken relative to the largest one of each row
__device__ __forceinline__ void pv(float (*O)[4], const float (*C)[4], const uint4* v) {
    float m0 = fmaxf(fmaxf(C[0][0], C[0][1]), fmaxf(C[1][0], C[1][1])), m1 = fmaxf(fmaxf(C[0][2], C[0][3]), fmaxf(C[1][2], C[1][3]));
    for (int x = 1; x < 4; x <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, x)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, x)); }
    const float f0 = m0 > 0.f ? 1024.f / m0 : 0.f, f1 = m1 > 0.f ? 1024.f / m1 : 0.f, g0 = m0 * (1.f / 1024.f), g1 = m1 * (1.f / 1024.f);
    #define PH(a, b) ((u32)hf(a) | (u32)hf(b) << 16)
    const u32 pa[4] = { PH(C[0][0] * f0, C[0][1] * f0), PH(C[0][2] * f1, C[0][3] * f1), PH(C[1][0] * f0, C[1][1] * f0), PH(C[1][2] * f1, C[1][3] * f1) };
    FOR(j, 16) { float D[4] = { 0.f, 0.f, 0.f, 0.f }; const uint4 w = v[j >> 1]; if (j & 1) mma(D, pa, w.z, w.w); else mma(D, pa, w.x, w.y);
        O[j][0] = fmaf(D[0], g0, O[j][0]); O[j][1] = fmaf(D[1], g0, O[j][1]); O[j][2] = fmaf(D[2], g1, O[j][2]); O[j][3] = fmaf(D[3], g1, O[j][3]); }
}
__device__ __forceinline__ u16 st(const float f) { return hf(f); }                 // queries, keys and values of the products in floating point
#else
__device__ __forceinline__ u16 st(const float f) { return (u16)bf(f); }
__device__ __forceinline__ void mmh(u32* d, const u32* a, const u32 b0, const u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void mma(float* d, const u32* a, const u32 b0, const u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void pv(float (*O)[4], const float (*C)[4], const uint4* v) {
    const u32 pa[4] = { pk(C[0][0], C[0][1]), pk(C[0][2], C[0][3]), pk(C[1][0], C[1][1]), pk(C[1][2], C[1][3]) };
    FOR(j, 8) { mma(O[2 * j], pa, v[j].x, v[j].y); mma(O[2 * j + 1], pa, v[j].z, v[j].w); } }
#endif
// warp that holds unit u when W warps share N units in equal ranges [w * N / W, (w + 1) * N / W)
__device__ __forceinline__ int wof(const long long u, const long long W, const long long N) { return (int)(((u + 1) * W - 1) / N); }
"""

# --------------------------------------------------------------------------------------------------------------- matrices in FG, read directly
FG = r"""
struct P { const u32* D; const u32* LUT; const uint2* X; float* Y; int tiles, ng, R; };                 // R: rows of the whole product
extern "C" __global__ void __launch_bounds__(TH) fg(P p) {
    __shared__ u32 lut[LW]; for (int i = threadIdx.x; i < LW; i += TH) lut[i] = p.LUT[i];
    const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3; const char* lb = (const char*)lut;
    const int S0 = 8 + c * QB - HL, wb = c ? S0 >> 5 : 0, sh = S0 & 31; const bool c0 = c == 0;
    const long long N = (long long)p.tiles * p.ng, NW_ = (long long)gridDim.x * (TH / 32); const int me = blockIdx.x * (TH / 32) + (threadIdx.x >> 5);
    int u = (int)(me * N / NW_); const int ub = (int)((me + 1) * N / NW_);
    __syncthreads();
    if (u >= ub) return;
    int t = u / p.ng, g = u - t * p.ng; const size_t R = p.R; float acc[2][N8][4]; FOR(h, 2) FOR(n, N8) FOR(k, 4) acc[h][n][k] = 0.f;
    const u32* d = p.D + (size_t)u * (W * 32) + r + wb * 32; u32 raw[4][NR];
    #define LOAD FOR(q, 4) FOR(k, NR) raw[q][k] = d[k * 32 + 8 * q];
    LOAD
    uint2 xq[AV][N8]; FOR(z, AV) FOR(n, N8) xq[z][n] = p.X[((size_t)n * p.ng + g) * 512 + 32 * z + lane];
    for (;;) {
        u32 al[4][NA]; float sc[4]; u32 dd[2][N8][2]; const bool more = u + 1 < ub; const int gn = g + 1 == p.ng ? 0 : g + 1;
        const u32 e4 = __shfl_sync(0xffffffffu, (raw[0][0] >> 24) | ((raw[1][0] >> 24) << 8) | ((raw[2][0] >> 24) << 16) | (raw[3][0] & 0xff000000u), lane & 28);
        FOR(q, 4) { sc[q] = exp2f((float)((int)((e4 >> (8 * q)) & 255u) - 128) * 0.0625f);
            u32 pr = c0 ? 0u : raw[q][0]; if (c0) raw[q][0] &= 0xffffffu;
            FOR(k, NA) { const u32 nx = c0 ? raw[q][k] : (k + 1 < NR ? raw[q][k + 1] : 0u); al[q][k] = __funnelshift_l(nx, pr, sh); pr = nx; } }
        d += W * 32; if (more) { LOAD }
        FOR(h, 2) FOR(n, N8) FOR(k, 2) dd[h][n][k] = 0u;
        uint2 xb[N8];
        BODY
        FOR(h, 2) FOR(n, N8) { acc[h][n][0] = fmaf(hlo(dd[h][n][0]), sc[2 * h], acc[h][n][0]); acc[h][n][1] = fmaf(hhi(dd[h][n][0]), sc[2 * h], acc[h][n][1]); acc[h][n][2] = fmaf(hlo(dd[h][n][1]), sc[2 * h + 1], acc[h][n][2]); acc[h][n][3] = fmaf(hhi(dd[h][n][1]), sc[2 * h + 1], acc[h][n][3]); }
        if (gn == 0 || !more) {
            const size_t s = me - wof((long long)t * p.ng, NW_, N);
            FOR(n, N8) FOR(h, 2) { float* y = p.Y + (s * (8 * N8) + 8 * n + 2 * c) * R + 32 * t + 16 * h + r; y[0] = acc[h][n][0]; y[R] = acc[h][n][1]; y[8] = acc[h][n][2]; y[R + 8] = acc[h][n][3]; }
            if (!more) break;
            FOR(h, 2) FOR(n, N8) FOR(k, 4) acc[h][n][k] = 0.f;
            t++;
        }
        u++; g = gn;
    }
}
"""


def fg_source(W, V, L, N8, TH=512, AV=1):
    """W words of 32 bits per group of 256 weights, V weights per step, windows of L bits; 8 * N8 tokens; AV: steps of x read ahead"""
    K = plan(W, V); n4 = len(K) // 4; QB = sum(K[:n4]); F = np.cumsum(K[:n4]); sz = 2 if V == 2 else 1; ix = []
    assert all(K[i] == K[i % n4] for i in range(len(K))) and QB * 4 == 32 * W - 8
    for i in range(n4):
        b = L + int(F[i]); w = (b - 1) // 32; d = 32 * (w + 1) - b; m = ((1 << L) - 1) << sz
        if d + L <= 32: e = f"(a{w} >> {d - sz})" if d >= sz else f"(a{w} << {sz - d})"
        elif d >= sz: e = f"__funnelshift_r(a{w}, a{w - 1}, {d - sz})"
        else: e = f"(__funnelshift_r(a{w}, a{w - 1}, {d}) << {sz})"
        ix.append(f"({e} & 0x{m:x}u)")
    NA = (L + QB + 31) // 32; NR = max([(8 + QB + 31) // 32] + [(((8 + c * QB - L) & 31) + L + QB + 31) // 32 for c in range(1, 4)]); C = []
    for j in range(16):
        jj = j + AV
        C.append(f"FOR(n, N8) xb[n] = xq[{j % AV}][n]; " + (f"FOR(n, N8) xq[{j % AV}][n] = p.X[((size_t)n * p.ng + g) * 512 + {32 * jj} + lane];" if jj < 16
                 else f"if (more) FOR(n, N8) xq[{j % AV}][n] = p.X[((size_t)n * p.ng + gn) * 512 + {32 * (jj - 16)} + lane];"))
        for h in (0, 1):
            C.append("{ u32 a[4];")
            for z, (q, s) in enumerate(((2 * h, 0), (2 * h + 1, 0), (2 * h, 1), (2 * h + 1, 1))):
                C.append("{ const u32 " + ", ".join(f"a{k} = al[{q}][{k}]" for k in range(NA)) + "; ")
                if V == 2: C.append(f"a[{z}] = *(const u32*)(lb + {ix[2 * j + s]}); }}")
                else: C.append(f"a[{z}] = (u32)*(const u16*)(lb + {ix[4 * j + 2 * s]}) | (u32)*(const u16*)(lb + {ix[4 * j + 2 * s + 1]}) << 16; }}")
            C.append(f"FOR(n, N8) mmh(dd[{h}][n], a, xb[n].x, xb[n].y); }}")
    D = dict(W=W, QB=QB, NA=NA, NR=NR, HL=L, N8=N8, TH=TH, LW=(1 << L) if V == 2 else (1 << L) // 2, AV=AV)
    return HEAD + "".join(f"#define {k} {v}\n" for k, v in D.items()) + FG.replace("BODY", "\n        ".join(C))


# --------------------------------------------------------------------------------------------------------------- blocks of 256 tokens, in 8 bits
# The weights (their table rounded to 8 bits) and the inputs (8 bits, a scale per token and per group of 256 columns) are multiplied as integers: four times
# the throughput of the bf16 products of these cards. A block of threads writes 128 rows x 256 columns out in shared memory, then its 16 warps multiply
# them by 16 tokens each.
FGB = r"""
struct Q8 { const u16* X; uint2* O; uint2* sx; const Ctl* c; int ng, TC; };
extern "C" __global__ void __launch_bounds__(512) q8(Q8 p) {              // fp16 fragments -> 8 bits: O[tok / 8][group][8 steps][lane], sx[group][token]: the scale, and a factor from 1 to 15 per step or pair of steps
    const int lane = threadIdx.x & 31, J = lane >> 2, c = lane & 3;
    for (int u = blockIdx.x * 16 + (threadIdx.x >> 5); u < p.c->T * p.ng; u += gridDim.x * 16) {
        const int g = u % p.ng, tok = u / p.ng, l = (tok & 7) * 4 + c; const uint2* x = (const uint2*)p.X + ((size_t)(tok >> 3) * p.ng + g) * 512 + 64 * J + l; const uint2 a = x[0], b = x[32];
        float v[8] = { hlo(a.x), hhi(a.x), hlo(a.y), hhi(a.y), hlo(b.x), hhi(b.x), hlo(b.y), hhi(b.y) }, m = 0.f; FOR(k, 8) m = fmaxf(m, fabsf(v[k]));
        for (int o = 1; o < 32 / NS; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float mg = m; for (int o = 32 / NS; o < 32; o <<= 1) mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
        mg = fmaxf(mg, 1e-12f) * (1.f / 15.f); int f = (int)ceilf(m / mg - 1e-3f); f = f < 1 ? 1 : f > 15 ? 15 : f; u32 fw = (u32)f << (4 * (lane / (32 / NS))); for (int o = 32 / NS; o < 32; o <<= 1) fw |= __shfl_xor_sync(0xffffffffu, fw, o);
        const float e = mg * (1.f / 127.f); if (lane == 0) p.sx[(size_t)g * p.TC + tok] = make_uint2((u32)__float_as_int(NS == 1 ? 15.f * e : e), fw); const float im = 1.f / (e * (float)f);
        u32 q[8]; FOR(k, 8) q[k] = (u32)__float_as_int(fminf(fmaxf(rintf(v[k] * im), -127.f), 127.f) + 12582912.f) & 255u;
        p.O[((size_t)(tok >> 3) * p.ng + g) * 256 + 32 * J + l] = make_uint2(q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24, q[4] | q[5] << 8 | q[6] << 16 | q[7] << 24);
    }
}
#if !HALF
__device__ __forceinline__ void mmi(int* d, const uint4& a, const uint2& b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y)); }
__device__ __forceinline__ void mm0(int* d, const uint4& a, const uint2& b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(0)); }
#endif
// tiles: two ranges of the same length [t0, ...), [t1, ...) (the same rows of two matrices), nb blocks of 128 rows in all
struct B8 { const u32* D; const u32* LUT; const uint2* X; const uint2* sx; float* Y; int t0, t1, nb, ng, TC, R; float ts; };
extern __shared__ float sr[];                                            // 128 floats: past the 48 KB of the static part
extern "C" __global__ void __launch_bounds__(512) fgb(B8 p) {
    __shared__ u32 lut[LW]; __shared__ uint4 w8[2048]; for (int i = threadIdx.x; i < LW; i += 512) lut[i] = p.LUT[i];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = lane >> 2, c = lane & 3; const char* lb = (const char*)lut;
    const int S0 = 8 + c * QB - HL, wb = c ? S0 >> 5 : 0, sh = S0 & 31; const bool c0 = c == 0;
    const long long N = (long long)p.nb * p.ng, NW = gridDim.x; const int me = blockIdx.x, ub = (int)((me + 1) * N / NW); int u = (int)(me * N / NW), t = u / p.ng, g = u - t * p.ng; const size_t R = p.R;
    const int q = warp & 3, t4 = warp >> 2, f = 2 * t4 + (q >> 1); float acc[8][2][4]; FOR(i, 8) FOR(n, 2) FOR(k, 4) acc[i][n][k] = 0.f; u32 raw[NR];
    #define LOAD(t, g) { const int tb = (t) < p.nb / 2 ? p.t0 + 4 * (t) : p.t1 + 4 * ((t) - p.nb / 2); const u32* d = p.D + ((size_t)(tb + t4) * p.ng + (g)) * (W * 32) + 8 * q + r + wb * 32; FOR(k, NR) raw[k] = d[k * 32]; }
    if (u < ub) LOAD(t, g)
    __syncthreads();
    while (u < ub) {
        const uint2* x = p.X + ((size_t)(2 * warp) * p.ng + g) * 256 + lane; const uint2* sx = p.sx + (size_t)g * p.TC + 16 * warp + 2 * c; uint2 x0[8], x1[8]; FOR(J, 8) x0[J] = x[32 * J]; x += (size_t)p.ng * 256; FOR(J, 8) x1[J] = x[32 * J];
        uint2 s4[4] = { sx[0], sx[1], sx[8], sx[9] }; const bool end = g + 1 == p.ng || u + 1 == ub; const int tn = g + 1 == p.ng ? t + 1 : t, gn = g + 1 == p.ng ? 0 : g + 1;
        {   u32 al[NA];
            if (c0) sr[32 * t4 + 8 * q + r] = exp2f((float)((int)(raw[0] >> 24) - 128) * 0.0625f) * p.ts;
            u32 pr = c0 ? 0u : raw[0]; if (c0) raw[0] &= 0xffffffu;
            FOR(k, NA) { const u32 nx = c0 ? raw[k] : (k + 1 < NR ? raw[k + 1] : 0u); al[k] = __funnelshift_l(nx, pr, sh); pr = nx; }
            uint2* o = (uint2*)&w8[(size_t)f * 256 + lane] + (q & 1);
            BODY
        }
        if (u + 1 < ub) LOAD(tn, gn)                                         // on its way while this unit is multiplied
        __syncthreads();
        FOR(i, 8) {
            const uint4* z = w8 + 256 * i + lane; const float s0 = sr[16 * i + r], s1 = sr[16 * i + r + 8];
#if NS == 1
            int dd[2][4]; FOR(J, 8) { const uint4 y = z[32 * J], a = make_uint4(y.x, y.z, y.y, y.w); if (J == 0) { mm0(dd[0], a, x0[J]); mm0(dd[1], a, x1[J]); } else { mmi(dd[0], a, x0[J]); mmi(dd[1], a, x1[J]); } }
            FOR(n, 2) FOR(k, 4) acc[i][n][k] = fmaf((float)dd[n][k] * __int_as_float((int)s4[2 * n + (k & 1)].x), k < 2 ? s0 : s1, acc[i][n][k]);
#else
            int tt[2][4]; FOR(n, 2) FOR(k, 4) tt[n][k] = 0;
            for (int J = 0; J < 8; J += 8 / NS) {
                int dd[2][4]; FOR(e, 8 / NS) { const uint4 y = z[32 * (J + e)], a = make_uint4(y.x, y.z, y.y, y.w); if (e == 0) { mm0(dd[0], a, x0[J]); mm0(dd[1], a, x1[J]); } else { mmi(dd[0], a, x0[J + e]); mmi(dd[1], a, x1[J + e]); } }
                FOR(n, 2) FOR(k, 4) tt[n][k] += dd[n][k] * (int)((s4[2 * n + (k & 1)].y >> (4 * (J * NS / 8))) & 15u);
            }
            FOR(n, 2) FOR(k, 4) acc[i][n][k] = fmaf((float)tt[n][k] * __int_as_float((int)s4[2 * n + (k & 1)].x), k < 2 ? s0 : s1, acc[i][n][k]);
#endif
        }
        if (end) {
            const size_t s = me - wof((long long)t * p.ng, NW, N); float* y = p.Y + (s * p.TC + 16 * warp + 2 * c) * R + 128 * t + r;
            FOR(i, 8) FOR(n, 2) FOR(k, 4) { y[(8 * n + (k & 1)) * R + 16 * i + 8 * (k >> 1)] = acc[i][n][k]; acc[i][n][k] = 0.f; }
        }
        u++; t = tn; g = gn;
        __syncthreads();
    }
}
"""


def _steps(W, V, L):
    K = plan(W, V); n4 = len(K) // 4; QB = sum(K[:n4]); F = np.cumsum(K[:n4]); sz = 2 if V == 2 else 1; ix = []
    for i in range(n4):
        b = L + int(F[i]); w = (b - 1) // 32; d = 32 * (w + 1) - b; m = ((1 << L) - 1) << sz
        if d + L <= 32: e = f"(a{w} >> {d - sz})" if d >= sz else f"(a{w} << {sz - d})"
        elif d >= sz: e = f"__funnelshift_r(a{w}, a{w - 1}, {d - sz})"
        else: e = f"(__funnelshift_r(a{w}, a{w - 1}, {d}) << {sz})"
        ix.append(f"({e} & 0x{m:x}u)")
    NA = (L + QB + 31) // 32; NR = max([(8 + QB + 31) // 32] + [(((8 + c * QB - L) & 31) + L + QB + 31) // 32 for c in range(1, 4)]); return QB, NA, NR, ix


def fgb_source(W, V, L, NS=8):
    """products in 8 bits, 256 tokens; the table holds bytes (V per window)"""
    QB, NA, NR, ix = _steps(W, V, L); C = ["const u32 " + ", ".join(f"a{k} = al[{k}]" for k in range(NA)) + ";"]
    for j in range(8):
        if V == 2: C.append("{ const u32 " + ", ".join(f"x{s} = *(const u16*)(lb + ({ix[4 * j + s]} >> 1))" for s in range(4)) + f"; o[{64 * j}] = make_uint2(x0 | x1 << 16, x2 | x3 << 16); }}")
        else: C.append("{ const u32 " + ", ".join(f"x{s} = *(const unsigned char*)(lb + ({ix[8 * j + s]} >> 1))" for s in range(8)) + f"; o[{64 * j}] = make_uint2(x0 | x1 << 8 | x2 << 16 | x3 << 24, x4 | x5 << 8 | x6 << 16 | x7 << 24); }}")
    D = dict(W=W, QB=QB, NA=NA, NR=NR, HL=L, LW=(1 << L) * V // 4, NS=NS)
    return HEAD + "".join(f"#define {k} {v}\n" for k, v in D.items()) + FGB.replace("BODY", "\n            ".join(C))


# --------------------------------------------------------------------------------------------------------------- everything else
TEXT = HEAD + r"""
#define H 6656
#define I 19968
#define QD 4096
// one product Y = W x: partial sums of the warps, then the extreme weights (row pointers, columns, values), times the scale of the matrix
struct Lin { const float* Y; const u8* cnt; const u32* ep; const u16* ec; const float* ev; const u16* X; int R, ng, T8; float b[4]; };
__device__ __forceinline__ float lin(const Lin& L, const int tok, const int row) {
    if (!L.ep) return L.Y[(size_t)tok * L.R + row];                         // already summed
    float v = 0.f; const float* y = L.Y + (size_t)tok * L.R + row; const size_t st = (size_t)L.T8 * L.R; const int n = L.cnt[row >> 5];
    for (int s = 0; s < n; s++) v += y[s * st];
    for (u32 e = L.ep[row]; e < L.ep[row + 1]; e++) v += L.ev[e] * hff(L.X[FRAG(tok, (int)L.ec[e], L.ng)]);
    return v;
}
#define BSUM(dst, v) { const float s_ = wsum(v); if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s_; __syncthreads(); if (threadIdx.x == 0) { float a_ = 0.f; for (int i_ = 0; i_ < (int)(blockDim.x >> 5); i_++) a_ += sh[i_]; sh[16] = a_; } __syncthreads(); dst = sh[16]; __syncthreads(); }

// the sums of the rows of a warp (a tile) for 8 tokens (n: first one): partial sums, then the extreme weights. A few rows hold most of these: the warp takes
// the whole list of the tile, 128 at a time, adds up each 32 by running sums that start again at each row, and every row takes the one at its end
__device__ __forceinline__ void sum8(const Lin& L, const int n, const int row, float* v) {
    const int ns = L.cnt[row >> 5], lane = threadIdx.x & 31; const u32 e0 = L.ep[row], e1 = L.ep[row + 1]; const size_t R = L.R; FOR(t, 8) v[t] = 0.f;
    const float* y = L.Y + (size_t)n * R + row; const size_t st = (size_t)L.T8 * R; int s = 0;
    for (; s + 3 < ns; s += 4) { float a[4][8]; FOR(k, 4) FOR(t, 8) a[k][t] = y[(s + k) * st + t * R]; FOR(k, 4) FOR(t, 8) v[t] += a[k][t]; }
    for (; s + 1 < ns; s += 2) { float a[2][8]; FOR(k, 2) FOR(t, 8) a[k][t] = y[(s + k) * st + t * R]; FOR(k, 2) FOR(t, 8) v[t] += a[k][t]; }
    if (s < ns) { float a[8]; FOR(t, 8) a[t] = y[s * st + t * R]; FOR(t, 8) v[t] += a[t]; }
    const u16* X = L.X + FRAG(n, 0, L.ng); const u32 P0 = __shfl_sync(0xffffffffu, e0, 0), P1 = __shfl_sync(0xffffffffu, e1, 31);
    for (u32 b = P0; b < P1; b += 128u) {
        float w[4]; u16 a[4][8]; u32 c[4]; const int nk = P1 - b > 96u ? 4 : (int)((P1 - b + 31u) >> 5);
        for (int k = 0; k < nk; k++) { const u32 e = b + 32 * k + lane; const bool in = e < P1; c[k] = in ? L.ec[e] : 0u; w[k] = in ? L.ev[e] : 0.f; }
        for (int k = 0; k < nk; k++) { const u16* x = X + FRAG(0, (int)c[k], L.ng); FOR(t, 8) a[k][t] = x[16 * t]; }
        for (int k = 0; k < nk; k++) {
            const u32 b0 = b + 32 * k; const int lo = e0 > b0 ? (int)(e0 - b0) : 0, hi = e1 < b0 ? 0 : e1 - b0 > 32u ? 32 : (int)(e1 - b0); const bool in = hi > lo;
            u32 f = in ? 1u << lo : 1u; for (int o = 16; o; o >>= 1) f |= __shfl_xor_sync(0xffffffffu, f, o);
            const int far = lane - (31 - __clz(f & (0xffffffffu >> (31 - lane))));                        // entries of the same row before this one
            FOR(t, 8) {
                float z = w[k] * hff(a[k][t]); for (int o = 1; o < 32; o <<= 1) { const float q = __shfl_up_sync(0xffffffffu, z, o); if (far >= o) z += q; }
                const float q = __shfl_sync(0xffffffffu, z, in ? hi - 1 : 0); if (in) v[t] += q;
            }
        }
    }
}
// the whole sums of a product: out[token][row]; a block takes 256 rows and 8 tokens
struct SP { Lin L; float* out; };
extern "C" __global__ void __launch_bounds__(256) sum(SP p) {
    const Lin& L = p.L; const int nb = (L.R + 255) >> 8, n = blockIdx.x / nb * 8, row = (blockIdx.x % nb) * 256 + threadIdx.x; float v[8]; if (row >= L.R) return;
    sum8(L, n, row, v); FOR(t, 8) p.out[(size_t)(n + t) * L.R + row] = v[t];
}
// end of a sub-layer in two launches without a wait inside: h += w1 * norm(y), x = w2 * norm(h). `sms`: the sums y, and what the two norms need of each 256 rows
// (sums of y y, h h, h w1 y, w1 y w1 y: the norm of the new h follows from them). `nrs`: the rest, 256 rows and 8 tokens per block. A few rows of h are
// thousands of times larger than the others and the branch may cancel them: the largest of each 32 rows stays out of the sums, and is squared after the addition
struct SS { Lin L; float* out; const float* h; const float* w1; float4* st; float2* big; };
extern "C" __global__ void __launch_bounds__(256) sms(SS p) {
    __shared__ float4 sh[8][8]; const Lin& L = p.L; const int nb = H >> 8, b = blockIdx.x % nb, n = blockIdx.x / nb * 8, row = b * 256 + threadIdx.x, wp = threadIdx.x >> 5, lane = threadIdx.x & 31; float v[8], h[8]; const float w1 = p.w1[row];
    FOR(t, 8) h[t] = p.h[(size_t)(n + t) * H + row];
    sum8(L, n, row, v);
    FOR(t, 8) {
        const float y = v[t] * L.b[0], z = y * w1; float x = h[t], u = z; p.out[(size_t)(n + t) * H + row] = y;
        u32 m = (__float_as_uint(fabsf(x)) & ~31u) | (u32)lane; for (int o = 16; o; o >>= 1) { const u32 q = __shfl_xor_sync(0xffffffffu, m, o); m = q > m ? q : m; }
        if ((int)(m & 31u) == lane) { p.big[(size_t)(n + t) * (H >> 5) + (row >> 5)] = make_float2(x, u); x = u = 0.f; }
        const float4 q = make_float4(wsum(y * y), wsum(x * x), wsum(x * u), wsum(u * u)); if (lane == t) sh[t][wp] = q;
    }
    __syncthreads();
    if (threadIdx.x < 8) { const int t = threadIdx.x; float4 a = sh[t][0]; for (int i = 1; i < 8; i++) { const float4 q = sh[t][i]; a.x += q.x; a.y += q.y; a.z += q.z; a.w += q.w; } p.st[(n + t) * nb + b] = a; }
}
struct NS { const float* y; float* h; u16* X; const float* w1; const float* w2; const float4* st; const float2* big; const Ctl* c; float e1, e2; };
extern "C" __global__ void __launch_bounds__(256) nrs(NS p) {
    __shared__ float m1[8], m2[8]; const int nb = H >> 8, n = blockIdx.x / nb * 8, row = (blockIdx.x % nb) * 256 + threadIdx.x, wp = threadIdx.x >> 5, lane = threadIdx.x & 31; if (n >= p.c->T) return;
    float y[8], h[8]; float2 g[7]; const float w1 = p.w1[row], w2 = p.w2[row]; const float4 s = lane < nb ? p.st[(n + wp) * nb + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    FOR(i, 7) { const int j = 32 * i + lane; g[i] = j < (H >> 5) ? p.big[(size_t)(n + wp) * (H >> 5) + j] : make_float2(0.f, 0.f); }
    FOR(t, 8) { y[t] = p.y[(size_t)(n + t) * H + row]; h[t] = p.h[(size_t)(n + t) * H + row]; }
    const float k = rsqrtf(wsum(s.x) / H + p.e1); float a = s.y + 2.f * k * s.z + k * k * s.w; FOR(i, 7) { const float q = g[i].x + k * g[i].y; a += q * q; }
    a = wsum(a); if (lane == 0) { m1[wp] = k; m2[wp] = rsqrtf(a / H + p.e2); }
    __syncthreads();
    FOR(t, 8) if (n + t < p.c->T) { const float v = h[t] + y[t] * m1[t] * w1; p.h[(size_t)(n + t) * H + row] = v; p.X[XAT(p.c, n + t, row, 26)] = xv(p.c, v * m2[t] * w2); }
}
// rows computed by the processor, in host memory -> their place among the partial sums (the only ones of these rows)
struct HC { const float* h; float* Y; int n, R, T; };
extern "C" __global__ void __launch_bounds__(256) hcp(HC p) { const int t = blockIdx.x; for (int i = threadIdx.x; i < p.n; i += 256) p.Y[(size_t)t * p.R + i] = p.h[(size_t)t * p.n + i]; }
// inputs written straight into host memory: a copy command would wait for the copies of weights (and for the change of engine: 0.5 ms per layer on Windows)
struct XH { const uint4* a; uint4* b; int n; };
extern "C" __global__ void __launch_bounds__(256) xhp(XH p) { const int i = blockIdx.x * 256 + threadIdx.x; if (i < p.n) p.b[i] = p.a[i]; }
// silu(gate) * up -> input of down_proj, from the partial sums; 256 columns and 8 tokens per block
struct MP { Lin L; u16* X; const Ctl* c; };
extern "C" __global__ void __launch_bounds__(256) act(MP p) {
    const int n = blockIdx.x / (I / 256) * 8, d = (blockIdx.x % (I / 256)) * 256 + threadIdx.x; if (n >= p.c->T) return; float g[8], u[8]; sum8(p.L, n, d, g); sum8(p.L, n, I + d, u);
    FOR(t, 8) { const float a = g[t] * p.L.b[0]; p.X[FRAG(n + t, d, 78)] = hf(a / (1.f + __expf(-a)) * (u[t] * p.L.b[1])); }
}

// rows of the embedding table in FG (4.875 bits, one weight per step) -> h, normalised (nrm = 1) or not
struct EP { const u32* rows; const u16* tab; const u32* xp; const u32* xe; float* h; float base; int words, L, nrm, T; };
extern "C" __global__ void __launch_bounds__(512) emb(EP p) {
    __shared__ float sh[17]; const int tok = blockIdx.x; if (tok >= p.T) return;
    const int n1 = 32 * p.words - 8 - 1024; float v[13], s = 0.f;
    FOR(k, 13) {
        const int col = k * 512 + threadIdx.x, i = col & 255, fin = 8 + 4 * (i + 1) + (((i + 1) * n1) >> 8), w = (fin - 1) >> 5, r = 32 * (w + 1) - fin; const u32* q = p.rows + ((size_t)tok * 26 + (col >> 8)) * p.words;
        const u32 lo = q[w], hi = w ? q[w - 1] : 0u; const int nb = fin - 8 < p.L ? fin - 8 : p.L; const float sc = exp2f((float)((int)(q[0] >> 24) - 128) * 0.0625f);
        v[k] = bff(p.tab[__funnelshift_r(lo, hi, r) & ((1u << nb) - 1u)]) * sc;
        for (u32 e = p.xp[tok]; e < p.xp[tok + 1]; e++) if ((int)(p.xe[e] >> 16) == col) v[k] += sc * (float)(((int)(p.xe[e] << 21)) >> 21) * 0.03125f;
        v[k] *= p.base; s += v[k] * v[k];
    }
    float m = 1.f; if (p.nrm) { BSUM(s, s) m = rsqrtf(s / H + 1e-5f); }
    FOR(k, 13) p.h[(size_t)tok * H + k * 512 + threadIdx.x] = v[k] * m;
}

// end of a sub-layer: h += w1 * norm(branch), then the input of the next one: x = w2 * norm(h) in fragment order. L.Y null: no branch
struct NP { Lin L; float* h; u16* X; const float* w1; const float* w2; const Ctl* c; float e1, e2; };
extern "C" __global__ void __launch_bounds__(512) nrm(NP p) {
    __shared__ float sh[17]; const int tok = blockIdx.x; if (tok >= p.c->T) return;
    float v[13]; float* h = p.h + (size_t)tok * H + threadIdx.x;
    if (p.L.Y) {
        float s = 0.f; FOR(k, 13) { v[k] = lin(p.L, tok, k * 512 + threadIdx.x) * p.L.b[0]; s += v[k] * v[k]; }
        BSUM(s, s) const float m = rsqrtf(s / H + p.e1); FOR(k, 13) { v[k] = h[k * 512] + v[k] * m * p.w1[k * 512 + threadIdx.x]; h[k * 512] = v[k]; }
    } else { FOR(k, 13) v[k] = h[k * 512]; }
    float s = 0.f; FOR(k, 13) s += v[k] * v[k];
    BSUM(s, s) const float m = rsqrtf(s / H + p.e2); FOR(k, 13) { const int col = k * 512 + threadIdx.x; p.X[XAT(p.c, tok, col, 26)] = xv(p.c, v[k] * m * p.w2[col]); }
}

// queries (normalised, scaled, rotated) as A fragments [token][kv head][8 blocks of 16 dims][lane] x 4 words: rows = the 16 heads that share a kv head;
// keys as B fragments [kv head][slot / 8][4][lane] x uint4; values as B fragments [kv head][slot / 16][8][lane] x uint4 (their keys are the inner dimension)
struct QP { Lin L; u16* Q; u16* K; u16* V; float* sc; const Ctl* c; int R, rope; float qs, theta; };                 // sc: not null = 8-bit keys and values, their scales [2 (keys, values)][kv head][slot]
__device__ __forceinline__ size_t KIX(const int kh, const int s, const int d, const int R) { return ((((size_t)kh * (R >> 3) + (s >> 3)) * 4 + (d >> 5)) * 32 + (s & 7) * 4 + ((d >> 1) & 3)) * 8 + (((d >> 4) & 1) * 2 + ((d >> 3) & 1)) * 2 + (d & 1); }
__device__ __forceinline__ size_t VIX(const int kh, const int s, const int d, const int R) { return ((((size_t)kh * (R >> 4) + (s >> 4)) * 8 + (d >> 4)) * 32 + (d & 7) * 4 + ((s >> 1) & 3)) * 8 + (((d >> 3) & 1) * 2 + ((s >> 3) & 1)) * 2 + (s & 1); }
// 8 bits: fragments of mma.m16n8k32. Keys: [kv head][slot / 8][4 blocks of 32 dims][lane] x 8 bytes; values: [kv head][slot / 32][dim / 8][lane] x 8 bytes, the 32 keys
// in the order in which the scores leave the first product, so that they enter the second one where they are. Queries: [token](4096 bytes, then the scales of the 32 heads)
__device__ __forceinline__ size_t KI8(const int kh, const int s, const int d, const int R) { return ((((size_t)kh * (R >> 3) + (s >> 3)) * 4 + (d >> 5)) * 32 + (s & 7) * 4 + ((d >> 2) & 3)) * 8 + ((d >> 4) & 1) * 4 + (d & 3); }
__device__ __forceinline__ size_t VI8(const int kh, const int s, const int d, const int R) { return ((((size_t)kh * (R >> 5) + (s >> 5)) * 16 + (d >> 3)) * 32 + (d & 7) * 4 + ((s >> 1) & 3)) * 8 + ((s >> 4) & 1) * 4 + ((s >> 3) & 1) * 2 + (s & 1); }
extern "C" __global__ void __launch_bounds__(512) qkv(QP p) {
    const int tok = blockIdx.x; if (tok >= p.c->T) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, pos = p.c->pos + (p.c->a == 1 ? p.c->dep[tok] : tok), slot = (p.c->pos + tok) % p.R; float co[2], si[2];
    FOR(i, 2) { if (p.rope) { const float a = (float)pos * exp2f(-(float)(lane + 32 * i) * (1.f / 64.f) * p.theta); sincosf(a, &si[i], &co[i]); } else { co[i] = 1.f; si[i] = 0.f; } }
    for (int z = 0; z < 3; z++) {
        const int hd = warp + 16 * z; float v[4]; const bool q = z < 2;
        if (!q && warp >= 4) break;
        const int kh = warp & 1, row = q ? hd * 128 : warp < 2 ? QD + kh * 128 : QD + 256 + kh * 128; const float b = p.L.b[q ? 0 : warp < 2 ? 1 : 2]; float s = 0.f;
        FOR(k, 4) { v[k] = lin(p.L, tok, row + 32 * k + lane) * b; s += v[k] * v[k]; }
        if (q || warp < 2) {
            const float m = rsqrtf(wsum(s) * (1.f / 128.f) + 1e-5f) * (q ? p.qs : 1.f);
            FOR(i, 2) { const float x1 = v[i] * m, x2 = v[i + 2] * m; v[i] = x1 * co[i] - x2 * si[i]; v[i + 2] = x2 * co[i] + x1 * si[i]; }
        }
        if (p.sc) {
            float m = 0.f; FOR(k, 4) m = fmaxf(m, fabsf(v[k]));
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            m = fmaxf(m, 1e-20f) * (1.f / 127.f); const float im = 1.f / m;
            if (q) { s8* o = (s8*)p.Q + (size_t)tok * (2 * QD); if (lane == 0) ((float*)(o + QD))[hd] = m;
                FOR(k, 4) { const int d = 32 * k + lane; o[((((hd >> 4) * 4 + k) * 32 + (hd & 7) * 4 + ((d >> 2) & 3)) * 4 + ((hd >> 3) & 1) + 2 * ((d >> 4) & 1)) * 4 + (d & 3)] = (s8)rintf(v[k] * im); }
                continue; }
            if (lane == 0) p.sc[(size_t)((warp >> 1) * 2 + kh) * p.R + slot] = m;
            FOR(k, 4) { const int d = 32 * k + lane; const s8 x = (s8)rintf(v[k] * im); if (warp < 2) ((s8*)p.K)[KI8(kh, slot, d, p.R)] = x; else ((s8*)p.V)[VI8(kh, slot, d, p.R)] = x; }
            continue;
        }
        FOR(k, 4) { const int d = 32 * k + lane; const u16 x = st(v[k]);
            if (q) p.Q[((((size_t)tok * 2 + (hd >> 4)) * 8 + (d >> 4)) * 32 + (hd & 7) * 4 + ((d >> 1) & 3)) * 8 + (((hd >> 3) & 1) + 2 * ((d >> 3) & 1)) * 2 + (d & 1)] = x;
            else if (warp < 2) p.K[KIX(kh, slot, d, p.R)] = x; else p.V[VIX(kh, slot, d, p.R)] = x; }
    }
}

// attention: 16 queries (the heads of one kv head, one token) x a segment of the keys. The queries and keys are normalised: the scores stay within
// +-44, so exp() needs no maximum. N[token][kv head][segment][head][132]: 128 sums of weight * value, then 4 parts of the sum of the weights.
// The warps of a block are the tokens of a pass on the same segment: they read the same keys and values, which come once from the memory of the card
struct AP { const uint4* Q; const void* K; const void* V; const float* sc; float* N; const Ctl* c; int R, win, S, T8; };
__device__ __forceinline__ void att_(const AP& p) {
    const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3; const int T = p.c->T, pos = p.c->pos; const bool tr = p.c->a == 1;
    for (int un = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); un < p.T8 * 2 * p.S; un += gridDim.x * (blockDim.x >> 5)) {
        const int tok = un % p.T8, s = un / p.T8 % p.S, kh = un / (p.T8 * p.S), t0 = p.T8 > 16 && !tr ? tok & ~7 : 0, t1 = p.T8 > 16 && !tr && t0 + 8 < T ? t0 + 7 : T - 1, last = pos + (tr ? p.c->dep[tok] : tok), lo = p.win && last >= p.win ? last - p.win + 1 : 0, top = pos + t1, l0 = p.win && pos + t0 >= p.win ? pos + t0 - p.win + 1 : 0, ca = l0 >> 4, nc = (top >> 4) - ca + 1;
        if (tok >= T) continue;
        const unsigned long long an = tr ? p.c->anc[tok] : tok < 63 ? (2ull << tok) - 1ull : ~0ull;
        const int c0 = ca + (int)((long long)nc * s / p.S), c1 = ca + (int)((long long)nc * (s + 1) / p.S); u32 qa[8][4]; float O[16][4], den[2] = { 0.f, 0.f };
        FOR(k, 8) { const uint4 q = p.Q[(((size_t)tok * 2 + kh) * 8 + k) * 32 + lane]; qa[k][0] = q.x; qa[k][1] = q.y; qa[k][2] = q.z; qa[k][3] = q.w; }
        FOR(k, 16) FOR(i, 4) O[k][i] = 0.f;
        for (int ch = c0; ch < c1; ch++) {
            const int cs = ch % (p.R >> 4); const uint4* kp = (const uint4*)p.K + (((size_t)kh * (p.R >> 3) + 2 * cs) * 4) * 32 + lane; const uint4* vp = (const uint4*)p.V + (((size_t)kh * (p.R >> 4) + cs) * 8) * 32 + lane; float C[2][4];
            FOR(b, 2) FOR(i, 4) C[b][i] = 0.f;
            FOR(b, 2) FOR(j, 4) { const uint4 k = kp[(4 * b + j) * 32]; mma(C[b], qa[2 * j], k.x, k.y); mma(C[b], qa[2 * j + 1], k.z, k.w); }
            FOR(b, 2) FOR(i, 4) { const int key = 16 * ch + 8 * b + 2 * c + (i & 1); const float x = C[b][i];
                float e = key < lo || (tr ? key >= pos && (key - pos > 63 || !((an >> (key - pos)) & 1ull)) : key > last) ? 0.f : __expf(x); den[i >> 1] += e; C[b][i] = e; }
            uint4 vv[8]; FOR(j, 8) vv[j] = vp[32 * j];
            pv(O, C, vv);
        }
        float* n = p.N + (((size_t)tok * 2 + kh) * p.S + s) * 16 * 132 + r * 132;
        FOR(k, 16) { n[8 * k + 2 * c] = O[k][0]; n[8 * k + 2 * c + 1] = O[k][1]; n[8 * 132 + 8 * k + 2 * c] = O[k][2]; n[8 * 132 + 8 * k + 2 * c + 1] = O[k][3]; }
        n[128 + c] = den[0]; n[8 * 132 + 128 + c] = den[1];
    }
}
extern "C" __global__ void __launch_bounds__(256) att(AP p) { att_(p); }
// the same in 8 bits, by 32 keys: scores = integers x the scales of the query and of the key; the weights are rounded to 8 bits below the largest of the 32
#if !HALF
__device__ __forceinline__ void mi8(int* d, const u32* a, const uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y)); }
__device__ __forceinline__ void mu8(int* d, const u32* a, const uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(0)); }
#endif
extern "C" __global__ void __launch_bounds__(256) att8(AP p) {
    const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3; const int T = p.c->T, pos = p.c->pos; const bool tr = p.c->a == 1;
    for (int un = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); un < p.T8 * 2 * p.S; un += gridDim.x * (blockDim.x >> 5)) {
        const int tok = un % p.T8, s = un / p.T8 % p.S, kh = un / (p.T8 * p.S), t0 = p.T8 > 16 && !tr ? tok & ~7 : 0, t1 = p.T8 > 16 && !tr && t0 + 8 < T ? t0 + 7 : T - 1, last = pos + (tr ? p.c->dep[tok] : tok), lo = p.win && last >= p.win ? last - p.win + 1 : 0, top = pos + t1, l0 = p.win && pos + t0 >= p.win ? pos + t0 - p.win + 1 : 0, ca = l0 >> 5, nc = (top >> 5) - ca + 1;
        if (tok >= T) continue;
        const unsigned long long an = tr ? p.c->anc[tok] : tok < 63 ? (2ull << tok) - 1ull : ~0ull;
        const int c0 = ca + (int)((long long)nc * s / p.S), c1 = ca + (int)((long long)nc * (s + 1) / p.S), sure = tr ? pos : last + 1; u32 qa[4][4]; float O[16][4], den[2] = { 0.f, 0.f };
        const char* Q = (const char*)p.Q + (size_t)tok * (2 * QD); const float q0 = ((const float*)(Q + QD))[kh * 16 + r], q1 = ((const float*)(Q + QD))[kh * 16 + r + 8];
        FOR(k, 4) { const uint4 q = ((const uint4*)Q)[(kh * 4 + k) * 32 + lane]; qa[k][0] = q.x; qa[k][1] = q.y; qa[k][2] = q.z; qa[k][3] = q.w; }
        FOR(k, 16) FOR(i, 4) O[k][i] = 0.f;
        for (int ch = c0; ch < c1; ch++) {
            const int cs = ch % (p.R >> 5); const uint2* kp = (const uint2*)p.K + (((size_t)kh * (p.R >> 3) + 4 * cs) * 4) * 32 + lane; const uint2* vp = (const uint2*)p.V + (((size_t)kh * (p.R >> 5) + cs) * 16) * 32 + lane; const float* sk = p.sc + (size_t)kh * p.R + 32 * cs + 2 * c; const float* sv = sk + 2 * (size_t)p.R;
            int C[4][4]; float E[4][4], m0 = 0.f, m1 = 0.f; uint2 kk[16], vv[16]; float wk[4][2], wv[4][2]; const bool edge = 32 * ch < lo || 32 * ch + 32 > sure;
            FOR(j, 16) kk[j] = kp[32 * j]; FOR(j, 16) vv[j] = vp[32 * j]; FOR(b, 4) FOR(i, 2) { wk[b][i] = sk[8 * b + i]; wv[b][i] = sv[8 * b + i]; }      // asked for together: one wait for the memory
            FOR(b, 4) FOR(i, 4) C[b][i] = 0;
            FOR(b, 4) FOR(j, 4) mi8(C[b], qa[j], kk[4 * b + j]);
            FOR(b, 4) FOR(i, 2) { const float w = wk[b][i]; float z = wv[b][i], e0 = __expf((float)C[b][i] * (q0 * w)), e1 = __expf((float)C[b][i + 2] * (q1 * w));
                if (edge) { const int key = 32 * ch + 8 * b + 2 * c + i; if (key < lo || (tr ? key >= pos && (key - pos > 63 || !((an >> (key - pos)) & 1ull)) : key > last)) e0 = e1 = z = 0.f; }
                den[0] += e0; den[1] += e1; e0 *= z; e1 *= z; E[b][i] = e0; E[b][i + 2] = e1; m0 = fmaxf(m0, e0); m1 = fmaxf(m1, e1); }
            m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
            const float f0 = m0 > 0.f ? 255.f / m0 : 0.f, f1 = m1 > 0.f ? 255.f / m1 : 0.f, g0 = m0 * (1.f / 255.f), g1 = m1 * (1.f / 255.f);
            #define U8(e, f) ((u32)__float_as_int(fmaf(e, f, 12582912.f)) & 255u)
            #define P8(b, i, f) (U8(E[b][i], f) | U8(E[b][i + 1], f) << 8 | U8(E[b + 1][i], f) << 16 | U8(E[b + 1][i + 1], f) << 24)
            const u32 pa[4] = { P8(0, 0, f0), P8(0, 2, f1), P8(2, 0, f0), P8(2, 2, f1) };
            FOR(j, 16) { int D[4]; mu8(D, pa, vv[j]); O[j][0] = fmaf((float)D[0], g0, O[j][0]); O[j][1] = fmaf((float)D[1], g0, O[j][1]); O[j][2] = fmaf((float)D[2], g1, O[j][2]); O[j][3] = fmaf((float)D[3], g1, O[j][3]); }
        }
        float* n = p.N + (((size_t)tok * 2 + kh) * p.S + s) * 16 * 132 + r * 132;
        FOR(k, 16) { n[8 * k + 2 * c] = O[k][0]; n[8 * k + 2 * c + 1] = O[k][1]; n[8 * 132 + 8 * k + 2 * c] = O[k][2]; n[8 * 132 + 8 * k + 2 * c + 1] = O[k][3]; }
        n[128 + c] = den[0]; n[8 * 132 + 128 + c] = den[1];
    }
}
// segments of the attention -> output of the heads x sigmoid(gate) -> input of o_proj
struct OP { Lin L; const float* N; u16* X; const Ctl* c; int S; };
extern "C" __global__ void __launch_bounds__(512) ato(OP p) {
    __shared__ float dn[32]; const int tok = blockIdx.x; if (tok >= p.c->T) return;
    const float* N = p.N + (size_t)tok * 2 * p.S * 16 * 132; const size_t st = 16 * 132; float a[8], g[8], q = 0.f; const float* n[8]; const float* nd = N + (size_t)(threadIdx.x >> 6) * p.S * st + ((threadIdx.x >> 2) & 15) * 132 + 128 + (threadIdx.x & 3);
    FOR(k, 8) { const int d = k * 512 + threadIdx.x, h = d >> 7; n[k] = N + (size_t)(h >> 4) * p.S * st + (h & 15) * 132 + (d & 127); a[k] = 0.f; g[k] = lin(p.L, tok, QD + 512 + d); }
    for (int s = 0; s < p.S; s++) { float v[8]; FOR(k, 8) v[k] = n[k][s * st]; if (threadIdx.x < 128) q += nd[s * st]; FOR(k, 8) a[k] += v[k]; }
    if (threadIdx.x < 128) { for (int o = 2; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o); if ((threadIdx.x & 3) == 0) dn[threadIdx.x >> 2] = 1.f / q; }
    __syncthreads();
    FOR(k, 8) { const int d = k * 512 + threadIdx.x; a[k] *= dn[d >> 7] / (1.f + __expf(-g[k] * p.L.b[3])); }
    FOR(k, 8) p.X[XAT(p.c, tok, k * 512 + threadIdx.x, 16)] = xv(p.c, a[k]);
}
// logits = cap * tanh(mult * (head x) / cap), 8 blocks per token
struct LP { Lin L; float* out; const Ctl* c; int V; float mult, cap; };
extern "C" __global__ void __launch_bounds__(512) lgt(LP p) {
    const int tok = blockIdx.x >> 3; if (tok >= p.c->T) return;
    const int a = (int)((long long)p.V * (blockIdx.x & 7) / 8), b = (int)((long long)p.V * ((blockIdx.x & 7) + 1) / 8);
    for (int v = a + threadIdx.x; v < b; v += 512) p.out[(size_t)tok * p.V + v] = p.cap * tanhf(lin(p.L, tok, v) * p.L.b[0] * p.mult / p.cap);
}
// the K best logits (values within +-cap): histogram, threshold, then the entries above it, not sorted. n[tok] entries (at most M), z[tok] = log sum exp
__device__ __forceinline__ int bin_(const float x, const float k, const float cap) { const int b = (int)((x + cap) * k); return b < 0 ? 0 : b > 4095 ? 4095 : b; }
struct TP { const float* l; int* id; float* val; int* n; float* z; const Ctl* c; int V, K, M; float cap; };
extern "C" __global__ void __launch_bounds__(512) topk(TP p) {
    __shared__ u32 hi[4096]; __shared__ int cut, cnt; __shared__ float sh[17]; const int tok = blockIdx.x; if (tok >= p.c->T) return;
    for (int i = threadIdx.x; i < 4096; i += 512) hi[i] = 0u;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    const float* l = p.l + (size_t)tok * p.V; const float k = 4096.f / (2.f * p.cap); float a = 0.f;
    for (int v = threadIdx.x; v < p.V; v += 512) { const float x = l[v]; a += expf(x); const int b = bin_(x, k, p.cap); if (b > 0) atomicAdd(&hi[b], 1u); }
    BSUM(a, a)
    if (threadIdx.x == 0) { u32 s = 0u; int b = 4095; for (; b > 0; b--) { s += hi[b]; if ((int)s >= p.K) break; } cut = b; }
    __syncthreads();
    const int ct = cut;
    for (int v = threadIdx.x; v < p.V; v += 512) { const float x = l[v]; if (bin_(x, k, p.cap) >= ct) { const int i = atomicAdd(&cnt, 1); if (i < p.M) { p.id[tok * p.M + i] = v; p.val[tok * p.M + i] = x; } } }
    __syncthreads();
    if (threadIdx.x == 0) { p.n[tok] = cnt; p.z[tok] = logf(a); }
}
// the path kept in a tree becomes the text: node s[j] -> place j, for j = 1 to n (s[j] >= j, increasing: read then written in this order)
struct LY { void* K; void* V; float* sc; int R, b8; };
struct MV { const LY* y; u16* f; int nl, fR, pos, n; unsigned char s[64]; };
extern "C" __global__ void __launch_bounds__(512) mov(MV p) {
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < p.nl) { const LY y = p.y[b]; const int kh = t & 1, kv = (t >> 1) & 1, d = t >> 2; void* a = kv ? y.V : y.K;
        for (int j = 1; j <= p.n; j++) { const int from = (p.pos + p.s[j]) % y.R, to = (p.pos + j) % y.R; if (p.s[j] == j) continue;
            const size_t o = y.b8 ? (kv ? VI8(kh, from, d, y.R) : KI8(kh, from, d, y.R)) : kv ? VIX(kh, from, d, y.R) : KIX(kh, from, d, y.R), z = y.b8 ? (kv ? VI8(kh, to, d, y.R) : KI8(kh, to, d, y.R)) : kv ? VIX(kh, to, d, y.R) : KIX(kh, to, d, y.R);
            if (y.b8) { ((s8*)a)[z] = ((s8*)a)[o]; if (d == 0) y.sc[(size_t)(2 * kv + kh) * y.R + to] = y.sc[(size_t)(2 * kv + kh) * y.R + from]; } else ((u16*)a)[z] = ((u16*)a)[o]; }
    } else if (p.f) { const int c = (b - p.nl) * 512 + t; for (int j = 1; j <= p.n; j++) if (p.s[j] != j) p.f[(size_t)((p.pos + j) % p.fR) * (5 * H) + c] = p.f[(size_t)((p.pos + p.s[j]) % p.fR) * (5 * H) + c]; }
}
// rows of h -> a ring of features for the draft model (bf16)
struct CP { const float* h; u16* f; const Ctl* c; int R, taps, tap; };
extern "C" __global__ void __launch_bounds__(512) cap(CP p) {
    const int tok = blockIdx.x; if (tok >= p.c->T) return;
    u16* f = p.f + ((size_t)((p.c->pos + tok) % p.R) * p.taps + p.tap) * H; FOR(k, 13) f[k * 512 + threadIdx.x] = (u16)bf(p.h[(size_t)tok * H + k * 512 + threadIdx.x]);
}
"""

# --------------------------------------------------------------------------------------------------------------- the DFlash2 drafter
DRAFT = TEXT + r"""
// features of n positions (ring of R, [taps][H]) -> input of fc (130 groups)
struct DGP { const u16* f; u16* X; const Ctl* c; int R; };
extern "C" __global__ void __launch_bounds__(512) dgat(DGP p) {
    const int tok = blockIdx.x; if (tok >= p.c->T) return; const u16* f = p.f + (size_t)((p.c->pos + tok) % p.R) * (5 * H);
    FOR(k, 65) { const int d = k * 512 + threadIdx.x; p.X[FRAG(tok, d, 130)] = hf(bff(f[d])); }
}
// w * norm(product) -> fragment order
struct DNP { Lin L; u16* X; const float* w; const Ctl* c; };
extern "C" __global__ void __launch_bounds__(512) dctx(DNP p) {
    __shared__ float sh[17]; const int tok = blockIdx.x; if (tok >= p.c->T) return; float v[13], s = 0.f;
    FOR(k, 13) { v[k] = lin(p.L, tok, k * 512 + threadIdx.x) * p.L.b[0]; s += v[k] * v[k]; }
    BSUM(s, s) const float m = rsqrtf(s / H + 1e-5f); FOR(k, 13) { const int d = k * 512 + threadIdx.x; p.X[FRAG(tok, d, 26)] = hf(v[k] * m * p.w[d]); }
}
#define DKV 1024
struct DKP { Lin L; float b[10]; u16* K; u16* V; const float* kn; const Ctl* c; int R; float theta; };       // kn: k_norm of the 5 layers
__device__ __forceinline__ void drope(float* v, const int pos, const int lane, const float th) {
    FOR(i, 2) { float s, c; sincosf((float)pos * exp2f(-(float)(lane + 32 * i) * (1.f / 64.f) * th), &s, &c); const float a = v[i], b = v[i + 2]; v[i] = a * c - b * s; v[i + 2] = b * c + a * s; }
}
extern "C" __global__ void __launch_bounds__(512) dkv(DKP p) {
    const int tok = blockIdx.x / 5, l = blockIdx.x % 5; if (tok >= p.c->T) return;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, kh = w & 7, isv = w >> 3, pos = p.c->pos + tok, slot = pos % p.R; float v[4], s = 0.f; const size_t o = (size_t)l * p.R * DKV;
    FOR(k, 4) { v[k] = lin(p.L, tok, l * 2048 + isv * 1024 + kh * 128 + 32 * k + lane) * p.b[2 * l + isv]; s += v[k] * v[k]; }
    if (!isv) { const float m = rsqrtf(wsum(s) * (1.f / 128.f) + 1e-5f); FOR(k, 4) v[k] *= m * p.kn[l * 128 + 32 * k + lane]; drope(v, pos, lane, p.theta); }
    FOR(k, 4) { const int d = 32 * k + lane; if (isv) p.V[o + VIX(kh, slot, d, p.R)] = st(v[k]); else p.K[o + KIX(kh, slot, d, p.R)] = st(v[k]); }
}
// convolution before a sub-layer: x2[t] = sum over 2 taps (base + dyn) * x1[t - tap]; the dynamic part of the one after it is kept
struct DCP { Lin L; const float* x1; const float* base; float* dyn; u16* X; const Ctl* c; };
extern "C" __global__ void __launch_bounds__(512) dcnv(DCP p) {
    __shared__ float dy[1664]; const int t = blockIdx.x; if (t >= p.c->T) return;
    for (int i = threadIdx.x; i < 1664; i += 512) { const float v = lin(p.L, t, i) * p.L.b[0]; dy[i] = v; p.dyn[t * 1664 + i] = v; }
    __syncthreads();
    FOR(k, 13) { const int d = k * 512 + threadIdx.x; float y = (p.base[d] + dy[d >> 4]) * p.x1[(size_t)t * H + d]; if (t) y += (p.base[H + d] + dy[416 + (d >> 4)]) * p.x1[(size_t)(t - 1) * H + d]; p.X[FRAG(t, d, 26)] = hf(y); }
}
// convolution after a sub-layer, residual, then w * norm: input of the next one, kept in fp32 (x1) and in fragment order
struct DFP { Lin L; const float* base; const float* dyn; float* h; float* x1; u16* X; const float* w; const Ctl* c; };
extern "C" __global__ void __launch_bounds__(512) dfin(DFP p) {
    __shared__ float sh[17]; const int t = blockIdx.x; if (t >= p.c->T) return; float v[13], s = 0.f; float* h = p.h + (size_t)t * H + threadIdx.x;
    FOR(k, 13) { const int d = k * 512 + threadIdx.x; float y = h[k * 512];
        if (p.L.Y) { y += (p.base[2 * H + d] + p.dyn[t * 1664 + 832 + (d >> 4)]) * lin(p.L, t, d) * p.L.b[0]; if (t) y += (p.base[3 * H + d] + p.dyn[t * 1664 + 1248 + (d >> 4)]) * lin(p.L, t - 1, d) * p.L.b[0]; h[k * 512] = y; }
        v[k] = y; s += y * y; }
    BSUM(s, s) const float m = rsqrtf(s / H + 1e-5f); FOR(k, 13) { const int d = k * 512 + threadIdx.x; const float x = v[k] * m * p.w[d]; p.x1[(size_t)t * H + d] = x; p.X[FRAG(t, d, 26)] = hf(x); }
}
// queries, keys and values of the block: A fragments of 16 queries = 4 tokens x the 4 heads of a kv head; [tokens / 4][kv head]
struct DQP { Lin L; u16* Q; u16* K; u16* V; const float* qn; const float* kn; const Ctl* c; int R; float theta; };
extern "C" __global__ void __launch_bounds__(512) dqkv(DQP p) {
    const int tok = blockIdx.x; if (tok >= p.c->T) return; const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, pos = p.c->pos + tok, slot = pos % p.R;
    for (int z = 0; z < 3; z++) {
        const bool q = z < 2, isv = !q && w >= 8; const int hd = w + 16 * z, kh = w & 7, row = q ? hd * 128 : QD + (isv ? 1024 : 0) + kh * 128; float v[4], s = 0.f; const float b = p.L.b[q ? 0 : isv ? 2 : 1];
        FOR(k, 4) { v[k] = lin(p.L, tok, row + 32 * k + lane) * b; s += v[k] * v[k]; }
        if (!isv) { const float m = rsqrtf(wsum(s) * (1.f / 128.f) + 1e-5f) * (q ? 0.08838834764831845f : 1.f); FOR(k, 4) v[k] *= m * (q ? p.qn : p.kn)[32 * k + lane]; drope(v, pos, lane, p.theta); }
        const int r = (tok & 3) * 4 + (hd & 3);
        FOR(k, 4) { const int d = 32 * k + lane; const u16 x = st(v[k]);
            if (q) p.Q[((((size_t)(tok >> 2) * 8 + (hd >> 2)) * 8 + (d >> 4)) * 32 + (r & 7) * 4 + ((d >> 1) & 3)) * 8 + ((r >> 3) + 2 * ((d >> 3) & 1)) * 2 + (d & 1)] = x;
            else if (isv) p.V[VIX(kh, slot, d, p.R)] = x; else p.K[KIX(kh, slot, d, p.R)] = x; }
    }
}
// attention of the block over the context (from position c->a) and the whole block, both ways (c->b: only the rows before)
struct DAP { const uint4* Q; const uint4* K; const uint4* V; float* N; const Ctl* c; int R, win, S; };
extern "C" __global__ void __launch_bounds__(256) datt(DAP p) {
    const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3; const int T = p.c->T;
    for (int un = blockIdx.x * 8 + (threadIdx.x >> 5); un < (T >> 2) * 8 * p.S; un += gridDim.x * 8) {
        const int s = un % p.S, kh = (un / p.S) & 7, tg = un / (8 * p.S), last = p.c->pos + T - 1, l0 = last - p.win + 1, lo = l0 > p.c->a ? l0 : p.c->a, ca = lo >> 4, nc = (last >> 4) - ca + 1;
        const int c0 = ca + nc * s / p.S, c1 = ca + nc * (s + 1) / p.S; u32 qa[8][4]; float O[16][4], den[2] = { 0.f, 0.f };
        FOR(k, 8) { const uint4 q = p.Q[(((size_t)tg * 8 + kh) * 8 + k) * 32 + lane]; qa[k][0] = q.x; qa[k][1] = q.y; qa[k][2] = q.z; qa[k][3] = q.w; }
        FOR(k, 16) FOR(i, 4) O[k][i] = 0.f;
        for (int ch = c0; ch < c1; ch++) {
            const int cs = ch % (p.R >> 4); const uint4* kp = p.K + (((size_t)kh * (p.R >> 3) + 2 * cs) * 4) * 32 + lane; const uint4* vp = p.V + (((size_t)kh * (p.R >> 4) + cs) * 8) * 32 + lane; float C[2][4]; uint4 vv[8];
            FOR(b, 2) FOR(i, 4) C[b][i] = 0.f;
            FOR(j, 8) vv[j] = vp[32 * j];
            FOR(b, 2) FOR(j, 4) { const uint4 k = kp[(4 * b + j) * 32]; mma(C[b], qa[2 * j], k.x, k.y); mma(C[b], qa[2 * j + 1], k.z, k.w); }
            FOR(b, 2) FOR(i, 4) { const int key = 16 * ch + 8 * b + 2 * c + (i & 1), top = p.c->b ? p.c->pos + 4 * tg + ((r + 8 * (i >> 1)) >> 2) : last; const float e = key < lo || key > top ? 0.f : __expf(C[b][i]); C[b][i] = e; den[i >> 1] += e; }
            pv(O, C, vv);
        }
        float* n = p.N + (size_t)un * 16 * 132 + r * 132;
        FOR(k, 16) { n[8 * k + 2 * c] = O[k][0]; n[8 * k + 2 * c + 1] = O[k][1]; n[8 * 132 + 8 * k + 2 * c] = O[k][2]; n[8 * 132 + 8 * k + 2 * c + 1] = O[k][3]; }
        n[128 + c] = den[0]; n[8 * 132 + 128 + c] = den[1];
    }
}
struct DOP { const float* N; u16* X; const Ctl* c; int S; };
extern "C" __global__ void __launch_bounds__(512) dato(DOP p) {
    __shared__ float dn[32]; const int t = blockIdx.x; if (t >= p.c->T) return; const size_t st = 16 * 132; const float* N = p.N + (size_t)(t >> 2) * 8 * p.S * st + (t & 3) * 4 * 132; float a[8], q = 0.f; const float* n[8];
    const float* nd = N + (size_t)(threadIdx.x >> 4) * p.S * st + ((threadIdx.x >> 2) & 3) * 132 + 128 + (threadIdx.x & 3);
    FOR(k, 8) { const int d = k * 512 + threadIdx.x, h = d >> 7; n[k] = N + (size_t)(h >> 2) * p.S * st + (h & 3) * 132 + (d & 127); a[k] = 0.f; }
    for (int s = 0; s < p.S; s++) { float v[8]; FOR(k, 8) v[k] = n[k][s * st]; if (threadIdx.x < 128) q += nd[s * st]; FOR(k, 8) a[k] += v[k]; }
    if (threadIdx.x < 128) { for (int o = 2; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o); if ((threadIdx.x & 3) == 0) dn[threadIdx.x >> 2] = 1.f / q; }
    __syncthreads();
    FOR(k, 8) { const int d = k * 512 + threadIdx.x; a[k] *= dn[d >> 7]; }
    FOR(k, 8) p.X[FRAG(t, k * 512 + threadIdx.x, 16)] = hf(a[k]);
}
// a product as it is, fp32
struct DRP { Lin L; float* out; const Ctl* c; int R; };
extern "C" __global__ void __launch_bounds__(256) drow(DRP p) { const int t = blockIdx.x; if (t >= p.c->T) return; for (int i = threadIdx.x; i < p.R; i += 256) p.out[t * p.R + i] = lin(p.L, t, i) * p.L.b[0]; }
"""
