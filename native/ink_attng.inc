// ink_attng.inc -- attention of the token passes of Inkling by groups of heads (Formic V1.5, 30 Dec 2026). The 3 heads that share a
// key / value head and up to 2 tokens are computed together: the KV rows are read once instead of once per (token, head), which
// is what limits the writing speed of long conversations. One launch: every warp takes one segment of the positions (aligned on
// absolute positions: a token gives the same result alone or in a pass), online softmax inside the segment; a block merges its 4
// segments, the last block of the group merges the blocks in order. Scores as ink_attn_v; probabilities unrounded and sums in another order (not bit-identical).
// ---- keys / values in 8 bits (one scale per row and head of 128 values, its largest value / 127): half the memory and half the reading of
// BF16, an error at the level of the BF16 rounding of the reference. Blocks of 32 rows: [32 rows x 8 heads x 128 bytes][8 heads x 32 scales].
// A sliding layer keeps a ring of blocks; a global layer either contiguous blocks or pages of 93 blocks (one place of an expert each,
// ink_flex.inc): pt != 0, kc / vc = tables of the addresses of its pages.
static const char* INK_K8_SRC = R"KERNEL(
#define K8_BLK 33792
#define K8_PR 2976
__device__ __forceinline__ unsigned char* k8_blk(const void* base, const int* pt, const int cap, const int row) {
    if (pt) return (unsigned char*)((const unsigned long long*)base)[row / K8_PR] + (size_t)((row % K8_PR) >> 5) * K8_BLK;
    return (unsigned char*)base + (size_t)((row % cap) >> 5) * K8_BLK;
}
__device__ __forceinline__ void k8_put(void* base, const int* pt, const int cap, const int row, const int g, const int i, const float v, const float mx) {
    unsigned char* b = k8_blk(base, pt, cap, row); const float s = mx * (1.f / 127.f), q = s > 0.f ? rintf(v / s) : 0.f; const int r = row & 31;
    b[r * 1024 + g * 128 + i] = (unsigned char)(signed char)(int)fminf(fmaxf(q, -127.f), 127.f); if (i == 0) ((float*)(b + 32768))[g * 32 + r] = s;
}
)KERNEL";
// token passes: short conv of the keys and values with history (as ink_kv), norm, store; grid 8 heads, 128 threads
static const char* INK_KVQ_SRC = R"KERNEL(
extern "C" __global__ void __launch_bounds__(128) ink_kvq(KVP p) {
    const int g = blockIdx.x, i = threadIdx.x, c = g * 128 + i, C = p.KD, lane = i & 31, warp = i >> 5; __shared__ float ps[4][4]; float hh[2][3], ww[2][4];
#pragma unroll
    for (int j = 0; j < 3; j++) { hh[0][j] = p.kh[(size_t)j * C + c]; hh[1][j] = p.vh[(size_t)j * C + c]; if (p.klog) { p.klog[(size_t)j * C + c] = hh[0][j]; p.vlog[(size_t)j * C + c] = hh[1][j]; } }
#pragma unroll
    for (int j = 0; j < 4; j++) { const size_t o = p.dyn ? (size_t)j * C + c : (size_t)c * 4 + j; ww[0][j] = p.kw[o]; ww[1][j] = p.vw[o]; }
    const int P0 = p.pos[0];
    for (int t = 0; t < p.T; t++) {
        const float x[2] = { p.Kp[(size_t)t * C + c], p.Vp[(size_t)t * C + c] }; float dy[2][4], out[2];
        if (p.dyn) {
            const size_t o = (size_t)t * p.nkv * 4 + (size_t)g * 4;
#pragma unroll
            for (int j = 0; j < 4; j++) { dy[0][j] = p.DK[o + j]; dy[1][j] = p.DV[o + j]; }
        }
        if (p.klog) { p.klog[(size_t)(3 + t) * C + c] = x[0]; p.vlog[(size_t)(3 + t) * C + c] = x[1]; }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const float* h = hh[u]; const float* w = ww[u]; float s;
            if (!p.dyn) s = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w[0], h[0]), __fmul_rn(w[1], h[1])), __fmul_rn(w[2], h[2])), __fmul_rn(w[3], x[u]));
            else { const float* d = dy[u]; s = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(x[u], __fadd_rn(w[0], d[0])), __fmul_rn(h[2], __fadd_rn(w[1], d[1]))), __fmul_rn(h[1], __fadd_rn(w[2], d[2]))), __fmul_rn(h[0], __fadd_rn(w[3], d[3]))); }
            out[u] = rr(__fdiv_rn(__fadd_rn(s, x[u]), p.dv), p.flow);
            hh[u][0] = hh[u][1]; hh[u][1] = hh[u][2]; hh[u][2] = x[u];
        }
        float a = out[0] * out[0], b = out[1] * out[1], ma = fabsf(out[0]), mb = fabsf(out[1]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o)); }
        if (lane == 0) { ps[warp][0] = a; ps[warp][1] = b; ps[warp][2] = ma; ps[warp][3] = mb; }
        __syncthreads();
        const float sa = ps[0][0] + ps[1][0] + ps[2][0] + ps[3][0], sb = ps[0][1] + ps[1][1] + ps[2][1] + ps[3][1];
        const float fa = fminf(__fdiv_rn(p.clip, __fadd_rn(__fsqrt_rn(sa), 1e-6f)), 1.0f), fb = rinv(sb, 128, p.eps);
        const float xa = fmaxf(fmaxf(ps[0][2], ps[1][2]), fmaxf(ps[2][2], ps[3][2])), xb = fmaxf(fmaxf(ps[0][3], ps[1][3]), fmaxf(ps[2][3], ps[3][3]));
        k8_put(p.kc, p.pt, p.cap, P0 + t, g, i, out[0] * fa, xa * fa); k8_put(p.vc, p.pt, p.cap, P0 + t, g, i, out[1] * fb, xb * fb);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 3; j++) { p.kh[(size_t)j * C + c] = hh[0][j]; p.vh[(size_t)j * C + c] = hh[1][j]; }
}
)KERNEL";
static const char* INK_ATTNG_SRC = R"KERNEL(
#define AG_MAXB 20
#define AG_W 136
#define AG_KD 1024                              // 8 key / value heads of 128
struct AttnGP { AttnP p; float* part; int* cnt; int t0, T, segk; };       // part: [group][block][row][AG_W] = max, sum, .., 128 values
__device__ __forceinline__ float ag_merge(const float a, const float b, const int lane, const int x) {      // pair of vectors -> one: the lanes without bit x get the sum of a
    const bool hi = (lane & x) != 0; return (hi ? b : a) + __shfl_xor_sync(0xffffffffu, hi ? a : b, x); }
#define AG_B(w, k) ((float)(signed char)((w) >> (8 * (k))))
template <int TT, bool K8> __device__ __forceinline__ void ag_body(const AttnGP& a) {
    const AttnP& p = a.p; const int R = 3 * TT, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = blockIdx.x, QD = p.nh * 128;
    const int p0 = p.pos[0] + a.t0, pl = p0 + a.T - 1, lo = p.sl ? max(0, p0 - p.window + 1) : 0, b0 = lo / (4 * a.segk), nact = pl / (4 * a.segk) - b0 + 1;
    if ((int)blockIdx.y >= nact) return;
    __shared__ float Ps[4][R][32]; __shared__ float Ws[4][R][2]; __shared__ __align__(16) float Os[4][R][128]; __shared__ int last;
    const int s = 4 * (b0 + blockIdx.y) + warp;
    {
        float q[R][4], mr[R], lr[R], o[R][4]; const float* rs[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int t = a.t0 + min(r / 3, a.T - 1), h = g * 3 + r % 3; const float4 v = *((const float4*)(p.Q + (size_t)t * QD + (size_t)h * 128) + lane);
            q[r][0] = v.x; q[r][1] = v.y; q[r][2] = v.z; q[r][3] = v.w; rs[r] = p.RS + ((size_t)t * p.nh + h) * 16; mr[r] = -1e30f; lr[r] = 0.f; o[r][0] = o[r][1] = o[r][2] = o[r][3] = 0.f;
        }
        const u16* kc = (const u16*)p.kc + (size_t)g * 128; const u16* vc = (const u16*)p.vc + (size_t)g * 128;
        for (int c = s * a.segk; c < (s + 1) * a.segk; c += 32) {
            if (c + 31 < lo || c > pl) continue;
            // the 32 keys at once, then row by row: 32 consecutive rows of the store (rings and pages are multiples of 32 rows, the
            // store is zeroed when it is made: rows outside the range are read, then masked)
            const u16 *kr = 0, *vr = 0; const unsigned char *kb = 0, *vb = 0; uint2 kw[32]; float sk = 1.f, sv = 1.f;
            if (K8) {
                kb = k8_blk(p.kc, p.pt, p.cap, c); vb = k8_blk(p.vc, p.pt, p.cap, c);
                sk = ((const float*)(kb + 32768))[g * 32 + lane]; sv = ((const float*)(vb + 32768))[g * 32 + lane]; kb += g * 128 + 4 * lane; vb += g * 128 + 4 * lane;
#pragma unroll
                for (int n = 0; n < 32; n++) kw[n].x = *(const u32*)(kb + n * 1024);
            } else {
                const size_t row = kv_row(p.pt, p.psh, p.cap, c) * AG_KD + 4 * lane; kr = kc + row; vr = vc + row;
#pragma unroll
                for (int n = 0; n < 32; n++) kw[n] = *(const uint2*)(kr + n * AG_KD);
            }
            float dq[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float v8[4];
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    float d[8];
#pragma unroll
                    for (int n = 0; n < 8; n++) {
                        const uint2 k = kw[8 * b + n];
                        if (K8) d[n] = __fmaf_rn(q[r][3], AG_B(k.x, 3), __fmaf_rn(q[r][2], AG_B(k.x, 2), __fmaf_rn(q[r][1], AG_B(k.x, 1), q[r][0] * AG_B(k.x, 0))));
                        else d[n] = __fmaf_rn(q[r][3], __uint_as_float(k.y & 0xffff0000u), __fmaf_rn(q[r][2], __uint_as_float(k.y << 16), __fmaf_rn(q[r][1], __uint_as_float(k.x & 0xffff0000u), q[r][0] * __uint_as_float(k.x << 16))));
                    }
                    const float x0 = ag_merge(d[0], d[1], lane, 1), x1 = ag_merge(d[2], d[3], lane, 1), x2 = ag_merge(d[4], d[5], lane, 1), x3 = ag_merge(d[6], d[7], lane, 1);
                    v8[b] = ag_merge(ag_merge(x0, x1, lane, 2), ag_merge(x2, x3, lane, 2), lane, 4);
                }
                dq[r] = ag_merge(ag_merge(v8[0], v8[1], lane, 8), ag_merge(v8[2], v8[3], lane, 8), lane, 16); if (K8) dq[r] *= sk;
            }
            const int key = c + lane;
#pragma unroll
            for (int t = 0; t < TT; t++) {
                const int d = p0 + t - key; const bool ok = d >= 0 && key >= lo && (!p.sl || d < p.window); const bool rel = p0 + t - (c + 31) < p.E;
                float pj[16];
                if (rel) {
                    const int dd = min(max(d, 0), p.E - 1);
#pragma unroll
                    for (int k = 0; k < 16; k++) pj[k] = p.proj[(size_t)k * p.E + dd];
                }
#pragma unroll
                for (int u = 0; u < 3; u++) {
                    const int r = 3 * t + u; float v = rr(__fmul_rn(rr(dq[r], p.flow), p.scale), p.flow);
                    if (rel) {
                        float bb = 0.f;
#pragma unroll
                        for (int k = 0; k < 16; k++) bb = __fmaf_rn(rs[r][k], pj[k], bb);
                        if (d < p.E) v = rr(__fadd_rn(v, rr(bb, p.flow)), p.flow);
                    }
                    if (!ok) v = -1e30f;
                    float mx = fmaxf(mr[r], v);
#pragma unroll
                    for (int x = 1; x < 32; x <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
                    const float al = fm_expf(mr[r] - mx), e = ok ? fm_expf(v - mx) : 0.f; float ps = e; mr[r] = mx; Ps[warp][r][lane] = K8 ? (ok ? e * sv : 0.f) : e;
#pragma unroll
                    for (int x = 1; x < 32; x <<= 1) ps += __shfl_xor_sync(0xffffffffu, ps, x);
                    lr[r] = lr[r] * al + ps; o[r][0] *= al; o[r][1] *= al; o[r][2] *= al; o[r][3] *= al;
                }
            }
            __syncwarp();
            uint2 vw[32];
#pragma unroll
            for (int n = 0; n < 32; n++) { if (K8) vw[n].x = *(const u32*)(vb + n * 1024); else vw[n] = *(const uint2*)(vr + n * AG_KD); }
#pragma unroll
            for (int n = 0; n < 32; n++) {
                const u32 w = vw[n].x; const float v0 = K8 ? AG_B(w, 0) : __uint_as_float(w << 16), v1 = K8 ? AG_B(w, 1) : __uint_as_float(w & 0xffff0000u), v2 = K8 ? AG_B(w, 2) : __uint_as_float(vw[n].y << 16), v3 = K8 ? AG_B(w, 3) : __uint_as_float(vw[n].y & 0xffff0000u);
#pragma unroll
                for (int r = 0; r < R; r++) { const float e = Ps[warp][r][n]; o[r][0] = __fmaf_rn(e, v0, o[r][0]); o[r][1] = __fmaf_rn(e, v1, o[r][1]); o[r][2] = __fmaf_rn(e, v2, o[r][2]); o[r][3] = __fmaf_rn(e, v3, o[r][3]); }
            }
            __syncwarp();
        }
#pragma unroll
        for (int r = 0; r < R; r++) { if (lane == 0) { Ws[warp][r][0] = mr[r]; Ws[warp][r][1] = lr[r]; } *((float4*)Os[warp][r] + lane) = make_float4(o[r][0], o[r][1], o[r][2], o[r][3]); }
    }
    __syncthreads();
    float* P = a.part + ((size_t)g * AG_MAXB + blockIdx.y) * 12 * AG_W;
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float mb = fmaxf(fmaxf(Ws[0][r][0], Ws[1][r][0]), fmaxf(Ws[2][r][0], Ws[3][r][0])); float l = 0.f, v = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) { const float w = fm_expf(Ws[k][r][0] - mb); l += w * Ws[k][r][1]; v += w * Os[k][r][tid]; }
        if (tid == 0) *(float2*)(P + r * AG_W) = make_float2(mb, l);
        P[r * AG_W + 8 + tid] = v;
    }
    __threadfence(); __syncthreads();
    if (tid == 0) { last = atomicAdd(a.cnt + g, 1) + 1 == nact; if (last) { __threadfence(); a.cnt[g] = 0; } }
    __syncthreads();
    if (!last) return;
    // merge of the blocks (volatile: written by other blocks, never taken from this L1); Ps = max, sum of (row, block), then weights
    __shared__ float Mb[2][12][AG_MAXB]; __shared__ float den[12];
    const volatile float* W = a.part + (size_t)g * AG_MAXB * 12 * AG_W; const int nr = 3 * a.T;
    for (int k = tid; k < nr * nact; k += 128) { const volatile float* w = W + ((size_t)(k % nact) * 12 + k / nact) * AG_W; const float x = w[0], y = w[1]; Mb[0][k / nact][k % nact] = x; Mb[1][k / nact][k % nact] = y; }
    __syncthreads();
    if (tid < nr) {
        const float sink = p.SK[(size_t)(a.t0 + tid / 3) * p.nh + g * 3 + tid % 3]; float mx = sink; for (int k = 0; k < nact; k++) mx = fmaxf(mx, Mb[0][tid][k]);
        float d = fm_expf(sink - mx); for (int k = 0; k < nact; k++) { const float w = fm_expf(Mb[0][tid][k] - mx); d += w * Mb[1][tid][k]; Mb[0][tid][k] = w; }
        den[tid] = d;
    }
    __syncthreads();
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int k = 0; k < nact; k += 8) {
        float v[8][R];
#pragma unroll
        for (int u = 0; u < 8; u++)
#pragma unroll
            for (int r = 0; r < R; r++) v[u][r] = k + u < nact && r < nr ? (float)W[((size_t)(k + u) * 12 + r) * AG_W + 8 + tid] : 0.f;
#pragma unroll
        for (int u = 0; u < 8; u++) if (k + u < nact)
#pragma unroll
            for (int r = 0; r < R; r++) if (r < nr) acc[r] = __fmaf_rn(Mb[0][r][k + u], v[u][r], acc[r]);
    }
#pragma unroll
    for (int r = 0; r < R; r++) if (r < nr) {
        const size_t at = (size_t)(a.t0 + r / 3) * QD + (size_t)(g * 3 + r % 3) * 128 + tid;
        p.core[at] = rr(__fmul_rn(rr(__fdiv_rn(acc[r], den[r]), p.flow), fm_sigmoidf(p.G[at])), p.flow);
    }
}
extern "C" __global__ void __launch_bounds__(128) ink_ag1(AttnGP a) { ag_body<1, false>(a); }
extern "C" __global__ void __launch_bounds__(128) ink_ag2(AttnGP a) { ag_body<2, false>(a); }
extern "C" __global__ void __launch_bounds__(128) ink_ag1q(AttnGP a) { ag_body<1, true>(a); }
extern "C" __global__ void __launch_bounds__(128) ink_ag2q(AttnGP a) { ag_body<2, true>(a); }
)KERNEL";
// ---- output gate in 8 bits (one scale per 128 columns of a row): the largest matrix of the layer kept in BF16 costs as much reading
// as its experts; the error is at the level of the BF16 rounding of its result, which only goes through a sigmoid
static const char* INK_G8_SRC = R"KERNEL(
struct Gate8P { const u32* w; const float* s; int rows, n; const float* X; int ldx, T; float* Y; int ldy, flow; DenseP b; };      // b: the sinks (bf16), rows after those of the gate
extern "C" __global__ void __launch_bounds__(256) ink_gate8(Gate8P p) {
    const int lane = threadIdx.x & 31, k = blockIdx.x * 8 + (threadIdx.x >> 5), G = (p.T + 3) / 4, na = p.rows * G;
    if (k >= na) { if (k - na < p.b.rows * p.b.T) dense_one(p.b, k - na, lane); return; }
    const int r = k / G, t0 = 4 * (k % G), nt = min(4, p.T - t0), nw = p.n / 128;
    const u32* w = p.w + (size_t)r * (p.n / 4) + lane; const float* sc = p.s + (size_t)r * nw; const float4* x = (const float4*)(p.X + (size_t)t0 * p.ldx) + lane; const int lx = p.ldx / 4;
    float a[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int i = 0; i < nw; i += 6) {
        u32 v[6]; float4 y[6]; float c[6];
#pragma unroll
        for (int u = 0; u < 6; u++) { v[u] = i + u < nw ? w[32 * (i + u)] : 0u; c[u] = i + u < nw ? sc[i + u] : 0.f; }
        for (int t = 0; t < nt; t++) {
#pragma unroll
            for (int u = 0; u < 6; u++) if (i + u < nw) y[u] = x[(size_t)t * lx + 32 * (i + u)];
#pragma unroll
            for (int u = 0; u < 6; u++) if (i + u < nw) {
                const float d = __fmaf_rn((float)(signed char)(v[u] >> 24), y[u].w, __fmaf_rn((float)(signed char)(v[u] >> 16), y[u].z, __fmaf_rn((float)(signed char)(v[u] >> 8), y[u].y, (float)(signed char)v[u] * y[u].x)));
                a[t] = __fmaf_rn(d, c[u], a[t]);
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        float z = a[t];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) p.Y[(size_t)(t0 + t) * p.ldy + r] = rr(z, p.flow);
    }
}
// the same matrix written out in bf16 (block reading)
extern "C" __global__ void __launch_bounds__(256) rd_ung8(const u32* w, const float* s, u32* Y, int rows, int n) {
    const size_t tot = (size_t)rows * (n / 4);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < tot; i += (size_t)gridDim.x * 256) {
        const u32 v = w[i]; const float c = s[i / 32]; const float a = bf16r((float)(signed char)v * c), b = bf16r((float)(signed char)(v >> 8) * c), d = bf16r((float)(signed char)(v >> 16) * c), e = bf16r((float)(signed char)(v >> 24) * c);
        *(uint2*)(Y + 2 * i) = make_uint2((__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u), (__float_as_uint(d) >> 16) | (__float_as_uint(e) & 0xffff0000u));
    }
}
)KERNEL";
struct Gate8PH { CUdeviceptr w, s; int rows, n; CUdeviceptr X; int ldx, T; CUdeviceptr Y; int ldy, flow; DensePH b; };
struct AttnGPH { AttnPH p; CUdeviceptr part, cnt; int t0, T, segk; };
