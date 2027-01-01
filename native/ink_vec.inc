// ink_vec.inc -- the vector steps of a layer in one launch (Formic V1.5, 30 Dec 2026). Between two large products a token goes through some ten
// small kernels (reduction, short conv, block residual, message gate, norm, router, choice of the experts): a few microseconds each, 48 times
// per token. ink_vec does them in one launch: block b keeps the channels [b * W, b * W + W) of the vectors in its shared memory, and the blocks
// exchange the few sums that need every channel (dot products, norms, the 64 values of a gate) through global memory.
//   from: 0 = the state is read, 1 = it comes from the experts (w2 partials, combine, short conv), 2 = from the attention (o partials, short conv)
//   nio:  outputs = norm(gate(block residual(states))) (0: none); route: router product, top-k, plan of the expert cache (block 0)
// The norm of a weighted sum of states comes from their dot products, so one exchange gives the scores, the sum and its norm. Same formulas and
// same bf16 rounding points as the kernels it replaces; the sums are taken in another order (not bit-identical); a token gives the same
// values alone or in a pass of several.
// Every block must be resident: the grid has at most one block per SM. The wait is bounded: a block that never comes sets the error flag.
static const char* INK_VEC_SRC = R"KERNEL(
#define VEC_N 576                               // tokens * channels of a block
#ifndef VCUT
#define VCUT(k)
#endif
#define VEC_PS 1152                             // values of an exchange: 6 tokens x 3 gates x 64
struct VecP { int T, H, W, flow, from, oseg, bound; float eps, sc; unsigned* cnt; float* px; int* err; RedCombP r; const float* oP; const float* cw; float* hist; float* log; const float* base; float* out; float dv;
    int ns, nq, nio, gates, route, hcn; const float* st[8]; const float* part; const float* Q; const float* m[3]; const u16* dn[3]; const u16* fg[3]; const u16* mg[3]; const float* ln[3]; float* y[3];
    const u16* Rt; TopP tp; HcP hc; };
__device__ __forceinline__ float vec_sum(float s) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s; }
__device__ __forceinline__ float vec_rinv(const float ss, const int H, const float eps) { return rsqrtf(__fmaf_rn(ss, 1.f / H, eps)); }      // rounded square root of the card (1 ulp or so)
__device__ __forceinline__ float vec_lo(const u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float vec_hi(const u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ void vec_wait(unsigned* c, const unsigned nb, int* err) {          // the counter gains nb per exchange
    if (threadIdx.x == 0) {
        const unsigned v = atomicAdd(c, 1u), g = (v / nb + 1u) * nb; const volatile unsigned* q = c;
        for (int k = 0; (int)(*q - g) < 0; k++) if (k > (1 << 20) || ((k & 1023) == 1023 && *(const volatile int*)err)) { *err = 77; break; }
    }
    __syncthreads(); }
__device__ __forceinline__ void vec_get(const float* px, const int nb, const int cnt, float* Z) {      // sums over the blocks, in block order
    for (int v = threadIdx.x; v < cnt; v += 512) {
        float s = 0.f;
        for (int k = 0; k < nb; k += 24) {
            float x[24];
#pragma unroll
            for (int j = 0; j < 24; j++) x[j] = k + j < nb ? *(const volatile float*)(px + (size_t)(k + j) * VEC_PS + v) : 0.f;
#pragma unroll
            for (int j = 0; j < 24; j++) s += x[j];
        }
        Z[v] = s;
    }
    __syncthreads(); }
__device__ __forceinline__ void vec_xch(const VecP& p, const int region, const int cnt, float* Z) {
    const int nb = gridDim.x; __threadfence(); __syncthreads(); vec_wait(p.cnt, nb, p.err); vec_get(p.px + (size_t)region * nb * VEC_PS, nb, cnt, Z); }
__device__ __forceinline__ float vec_comb(const RedCombP& q, const int t, const int i) {                // = comb_row (KK = 8), every partial requested together
    const int nseg = q.p.pstride / q.p.m; int od[8]; float w[8], s[8]; float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 8; r++) od[r] = q.ord[t * 8 + r];
#pragma unroll
    for (int r = 0; r < 8; r++) { w[r] = q.wt[t * 8 + od[r]]; s[r] = 0.f; }
    const float* P = q.p.P + (size_t)t * 8 * q.p.pstride + i;
    for (int g = 0; g < nseg; g += 6) {
        float v[6][8];
#pragma unroll
        for (int u = 0; u < 6; u++)
#pragma unroll
            for (int r = 0; r < 8; r++) v[u][r] = g + u < nseg ? P[(size_t)od[r] * q.p.pstride + (size_t)(g + u) * q.p.m] : 0.f;
#pragma unroll
        for (int u = 0; u < 6; u++)
#pragma unroll
            for (int r = 0; r < 8; r++) s[r] = g + u ? __fadd_rn(s[r], v[u][r]) : v[u][r];
    }
#pragma unroll
    for (int r = 0; r < 8; r++) acc = __fadd_rn(acc, __fmul_rn(bf16r(s[r]), w[r]));
    return acc; }
__device__ __forceinline__ float vec_red(const float* P, const int nseg, const int T, const int H, const int t, const int i) {      // = fk_reduce
    float s = 0.f; P += (size_t)t * H + i;
    for (int g = 0; g < nseg; g += 24) {
        float v[24];
#pragma unroll
        for (int u = 0; u < 24; u++) v[u] = g + u < nseg ? P[(size_t)(g + u) * T * H] : 0.f;
#pragma unroll
        for (int u = 0; u < 24; u++) s = g + u ? __fadd_rn(s, v[u]) : v[u];
    }
    return bf16r(s); }
extern "C" __global__ void __launch_bounds__(512) ink_vec(VecP p) {
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, T = p.T, H = p.H, c0 = b * p.W, w = min(p.W, H - c0), N = T * w, n = p.ns + 1;
    __shared__ __align__(16) float S[5][VEC_N], O[3][VEC_N], M[3][VEC_N], On[3][VEC_N], Mn[3][VEC_N], Z[VEC_PS], Qs[3][128]; __shared__ float A[6][3][5], Rx[6][3], Rm[6][3];
    float* const part = S[n - 1];
    // the vectors that are only read: requested first, stored after the short conv
    const int n1 = p.nio ? p.ns * N : 0, n2 = n1 + p.gates * N, n3 = n2 + (p.nio ? p.nq * w : 0), n4 = n3 + (p.from ? 0 : N); float v[9];
#pragma unroll
    for (int u = 0; u < 9; u++) {
        const int z = tid + 512 * u; if (z >= n4) { v[u] = 0.f; continue; }
        const float* s; int k;
        if (z < n1) { s = p.st[z / N]; k = z % N; } else if (z < n2) { s = p.m[(z - n1) / N]; k = (z - n1) % N; } else if (z < n3) { s = p.Q + (size_t)((z - n2) / w) * H; k = (z - n2) % w; } else { s = p.part; k = z - n3; }
        v[u] = s[(size_t)(k / w) * H + c0 + k % w];
    }
    if (p.from) {
        for (int k = tid; k < N; k += 512) { const int t = k / w, i = c0 + k - t * w; part[k] = p.from == 1 ? rr(vec_comb(p.r, t, i), p.flow) : vec_red(p.oP, p.oseg, T, H, t, i); }
        __syncthreads();
        if (tid < w) {                                       // short conv, tokens in order (= ink_pconv, K = 4)
            const int i = c0 + tid; float h0 = p.hist[i], h1 = p.hist[H + i], h2 = p.hist[2 * H + i]; const float4 q = *(const float4*)(p.cw + (size_t)i * 4); float bs[6];
#pragma unroll
            for (int t = 0; t < 6; t++) bs[t] = t < T && !p.bound ? p.base[(size_t)t * H + i] : 0.f;
            if (p.log) { p.log[i] = h0; p.log[H + i] = h1; p.log[2 * H + i] = h2; }
            for (int t = 0; t < T; t++) {
                const float x = part[t * w + tid], s = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(q.x, h0), __fmul_rn(q.y, h1)), __fmul_rn(q.z, h2)), __fmul_rn(q.w, x)), r = rr(__fdiv_rn(__fadd_rn(s, x), p.dv), p.flow);
                if (p.log) p.log[(size_t)(3 + t) * H + i] = x;
                h0 = h1; h1 = h2; h2 = x; const float o = p.from == 1 ? rr(__fadd_rn(bs[t], r), p.flow) : p.bound ? r : __fadd_rn(bs[t], r);
                part[t * w + tid] = o; p.out[(size_t)t * H + i] = o;
            }
            p.hist[i] = h0; p.hist[H + i] = h1; p.hist[2 * H + i] = h2;
        }
    }
    VCUT(1)
    if (!p.nio) return;
#pragma unroll
    for (int u = 0; u < 9; u++) {
        const int z = tid + 512 * u; if (z >= n4) continue;
        if (z < n1) S[z / N][z % N] = v[u]; else if (z < n2) M[(z - n1) / N][(z - n1) % N] = v[u]; else if (z < n3) Qs[(z - n2) / w][(z - n2) % w] = v[u]; else part[z - n3] = v[u];
    }
    __syncthreads();
    // exchange 0: dot products of the states with each other and with the queries, squares of the messages
    const int ng = n * (n + 1) / 2, nd = ng + p.nq * n, KV = nd + p.gates, reg = nb * VEC_PS; float* const px = p.px + (size_t)b * VEC_PS;
    for (int z = warp; z < KV * T; z += 16) {
        const int t = z / KV, e = z - t * KV; const float *a, *q;
        if (e < ng) { int j = 0; while ((j + 1) * (j + 2) / 2 <= e) j++; a = S[j] + t * w; q = S[e - j * (j + 1) / 2] + t * w; }
        else if (e < nd) { a = Qs[(e - ng) / n]; q = S[(e - ng) % n] + t * w; }
        else a = q = M[e - nd] + t * w;
        float s = 0.f; for (int c = lane; c < w; c += 32) s = __fmaf_rn(a[c], q[c], s);
        s = vec_sum(s); if (lane == 0) px[z] = s;
    }
    VCUT(2)
    vec_xch(p, 0, KV * T, Z);
    VCUT(3)
    if (tid < T * p.nq) {
        const int t = tid / p.nq, q = tid - t * p.nq; const float* z = Z + t * KV; float r[5], e[5], mx = -1e30f, den = 0.f, ss = 0.f;
        for (int j = 0; j < n; j++) { r[j] = vec_rinv(z[j * (j + 1) / 2 + j], H, 1e-6f); e[j] = __fmul_rn(__fmul_rn(z[ng + q * n + j], r[j]), p.sc); mx = fmaxf(mx, e[j]); }
        for (int j = 0; j < n; j++) { e[j] = fm_expf(__fsub_rn(e[j], mx)); den = __fadd_rn(den, e[j]); }
        for (int j = 0; j < n; j++) { e[j] = __fmul_rn(__fdiv_rn(e[j], den), r[j]); A[t][q][j] = e[j]; }
        for (int j = 0; j < n; j++) for (int l = 0; l <= j; l++) ss += (l == j ? 1.f : 2.f) * e[j] * e[l] * z[j * (j + 1) / 2 + l];
        Rx[t][q] = vec_rinv(ss, H, p.eps);
    }
    if (tid < T * p.gates) { const int t = tid / p.gates, u = tid - t * p.gates; Rm[t][u] = vec_rinv(Z[t * KV + nd + u], H, p.eps); }
    __syncthreads();
    for (int k = tid; k < N; k += 512) {
        const int t = k / w, i = c0 + k - t * w; float x[3], l[3];
#pragma unroll
        for (int u = 0; u < 3; u++) l[u] = !p.gates && u < p.nio ? p.ln[u][i] : 0.f;
        for (int q = 0; q < p.nq; q++) { x[q] = 0.f; for (int j = 0; j < n; j++) x[q] = __fmaf_rn(A[t][q][j], S[j][k], x[q]); }
        if (p.gates) { for (int q = 0; q < p.nq; q++) { O[q][k] = x[q]; On[q][k] = rr(__fmul_rn(x[q], Rx[t][q]), p.flow); } for (int u = 0; u < p.gates; u++) Mn[u][k] = rr(__fmul_rn(M[u][k], Rm[t][u]), p.flow); }
        else for (int u = 0; u < p.nio; u++) { const int q = min(u, p.nq - 1); const float o = rr(__fmul_rn(l[u], __fmul_rn(x[q], Rx[t][q])), p.flow); O[u][k] = o; p.y[u][(size_t)t * H + i] = o; }
    }
    __syncthreads();
    VCUT(4)
    if (p.gates) {
        // message gates: (1 - tanh(F g)) x + tanh(G g) m, g = round(down [norm(x), norm(m)]); exchange 1: the 64 values of g
        const int rows = p.gates * 64, hw = w / 2;
        for (int z0 = warp; z0 < rows; z0 += 64) {
            u32 d[4][4];
#pragma unroll
            for (int a = 0; a < 4; a++) {
                const int z = min(z0 + 16 * a, rows - 1); const u32* s = (const u32*)(p.dn[z >> 6] + (size_t)(z & 63) * 2 * H + c0);
#pragma unroll
                for (int j = 0; j < 4; j++) { const int c = lane + 32 * j; d[a][j] = c < w ? s[c < hw ? c : H / 2 + c - hw] : 0u; }
            }
            for (int t = 0; t < T; t++)
#pragma unroll
                for (int a = 0; a < 4; a++) {
                    const int z = z0 + 16 * a; if (z >= rows) continue;
                    const int u = z >> 6; const float *X = On[min(u, p.nq - 1)] + t * w, *Y = Mn[u] + t * w; float s = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) { const int c = lane + 32 * j; if (c < w) { const float* f = c < hw ? X + 2 * c : Y + 2 * (c - hw); s = __fmaf_rn(vec_lo(d[a][j]), f[0], s); s = __fmaf_rn(vec_hi(d[a][j]), f[1], s); } }
                    s = vec_sum(s); if (lane == 0) px[reg + t * rows + z] = s;
                }
        }
        VCUT(5)
        vec_xch(p, 1, rows * T, Z);
        VCUT(6)
        for (int z = tid; z < rows * T; z += 512) Z[z] = rr(Z[z], p.flow);
        __syncthreads();
        for (int z0 = warp; z0 < p.gates * w; z0 += 96) {
            u32 f[6], g[6];
#pragma unroll
            for (int a = 0; a < 6; a++) { const int z = min(z0 + 16 * a, p.gates * w - 1), u = z / w; const size_t at = (size_t)(c0 + z - u * w) * 64; f[a] = ((const u32*)(p.fg[u] + at))[lane]; g[a] = ((const u32*)(p.mg[u] + at))[lane]; }
            for (int t = 0; t < T; t++)
#pragma unroll
                for (int a = 0; a < 6; a++) {
                    const int z = z0 + 16 * a; if (z >= p.gates * w) continue;
                    const int u = z / w; const float* q = Z + (t * p.gates + u) * 64 + 2 * lane; const float q0 = q[0], q1 = q[1];
                    const float s = vec_sum(__fmaf_rn(vec_hi(f[a]), q1, __fmul_rn(vec_lo(f[a]), q0))), r = vec_sum(__fmaf_rn(vec_hi(g[a]), q1, __fmul_rn(vec_lo(g[a]), q0)));
                    if (lane == 0) { On[u][t * w + z - u * w] = s; Mn[u][t * w + z - u * w] = r; }
                }
        }
        __syncthreads();
        for (int z = tid; z < p.gates * N; z += 512) { const int u = z / N, k = z - u * N; On[u][k] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, ink_tanhf(On[u][k])), O[min(u, p.nq - 1)][k]), __fmul_rn(ink_tanhf(Mn[u][k]), M[u][k])); }
        __syncthreads();
        VCUT(7)
        for (int z = warp; z < p.gates * T; z += 16) {            // exchange 2: the norms of the outputs
            const float* x = On[z % p.gates] + (z / p.gates) * w; float s = 0.f; for (int c = lane; c < w; c += 32) s = __fmaf_rn(x[c], x[c], s);
            s = vec_sum(s); if (lane == 0) px[2 * reg + z] = s;
        }
        vec_xch(p, 2, p.gates * T, Z);
        for (int z = tid; z < p.gates * N; z += 512) {
            const int u = z / N, k = z - u * N, t = k / w, i = c0 + k - t * w;
            const float o = rr(__fmul_rn(p.ln[u][i], __fmul_rn(On[u][k], vec_rinv(Z[t * p.gates + u], H, p.eps))), p.flow); O[u][k] = o; p.y[u][(size_t)t * H + i] = o;
        }
        __syncthreads();
    }
    VCUT(8)
    if (!p.route) return;
    // router product (exchange 3, block 0 only), then the choice of the experts (= ink_topk)
    const int NE = p.tp.NE, KK = p.tp.KK;
    for (int z0 = warp; z0 < NE; z0 += 128) {
        u32 d[8][2];
#pragma unroll
        for (int a = 0; a < 8; a++) { const u32* s = (const u32*)(p.Rt + (size_t)min(z0 + 16 * a, NE - 1) * H + c0); d[a][0] = s[lane]; d[a][1] = lane + 32 < w / 2 ? s[lane + 32] : 0u; }
        for (int t = 0; t < T; t++)
#pragma unroll
            for (int a = 0; a < 8; a++) {
                const int e = z0 + 16 * a; if (e >= NE) continue;
                const float* x = O[0] + t * w + 2 * lane; float s = lane < w / 2 ? __fmaf_rn(vec_hi(d[a][0]), x[1], __fmul_rn(vec_lo(d[a][0]), x[0])) : 0.f;
                if (lane + 32 < w / 2) s = __fmaf_rn(vec_hi(d[a][1]), x[65], __fmaf_rn(vec_lo(d[a][1]), x[64], s));
                s = vec_sum(s); if (lane == 0) px[3 * reg + t * NE + e] = s;
            }
    }
    VCUT(9)
    __threadfence(); __syncthreads();
    if (b) { if (tid == 0) atomicAdd(p.cnt, 1u); return; }
    vec_wait(p.cnt, nb, p.err); vec_get(p.px + 3 * (size_t)reg, nb, NE * T, Z);
    float *eb = O[0], *s = O[1], *bb = O[2]; int* idx = (int*)Mn[0];
    if (tid < NE) eb[tid] = p.tp.eb[tid];
    for (int t = 0; t < T; t++) {
        int* const id = idx + t * KK;
        __syncthreads();
        if (tid < NE) { s[tid] = fm_sigmoidf(Z[t * NE + tid]); bb[tid] = __fadd_rn(s[tid], eb[tid]); }
        __syncthreads();
        for (int e = warp; e < NE; e += 16) {
            const float q = bb[e]; int c = 0; for (int f = lane; f < NE; f += 32) { const float o = bb[f]; c += (o > q) || (o == q && f < e); }
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
            if (lane == 0 && c < KK) id[c] = e;
        }
        __syncthreads();
        if (tid < KK) {
            const int e = id[tid]; float sum = 0.f; int rank = 0; for (int k = 0; k < KK; k++) { sum = __fadd_rn(sum, s[id[k]]); rank += id[k] < e; }
            p.tp.sel[t * KK + tid] = e; p.tp.wt[t * KK + tid] = __fmul_rn(__fdiv_rn(s[e], __fadd_rn(sum, 1e-20f)), p.tp.scale); p.tp.ord[t * KK + rank] = tid; if (p.tp.cnt) atomicAdd(p.tp.cnt + e, 1);
        }
    }
    if (p.hcn) { __syncthreads(); int* z = (int*)S; hc_plan(p.hc, tid < p.hc.n ? idx[tid] : 0, z, z + 128, z + 256, z + 384, z[512]); }
}
)KERNEL";
struct VecPH { int T, H, W, flow, from, oseg, bound; float eps, sc; CUdeviceptr cnt, px, err; RedCombPH r; CUdeviceptr oP, cw, hist, log, base, out; float dv;
    int ns, nq, nio, gates, route, hcn; CUdeviceptr st[8], part, Q, m[3], dn[3], fg[3], mg[3], ln[3], y[3], Rt; TopPH tp; HcPH hc; };
