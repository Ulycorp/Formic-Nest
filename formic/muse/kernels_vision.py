"""Kernels of the vision tower of Muse: matrices decoded to fp16, their products by Tensor Cores (fp16, added up in fp32 every 256 columns), attention over
windows or the whole image."""
import numpy as np
from .kernels import HEAD

VIS = r"""
__constant__ unsigned short FIN[256] = { FINS };
struct Dec { const u32* D; const u16* LUT; u16* W; const u32* ep; const u16* ec; const float* ev; int tiles, ng; float base; };
extern "C" __global__ void __launch_bounds__(256) dec(Dec p) {              // a block: 32 rows x 256 columns
    const int r = threadIdx.x & 31, w = threadIdx.x >> 5, t = blockIdx.x / p.ng, g = blockIdx.x - t * p.ng; const u32* d = p.D + (size_t)blockIdx.x * (WORDS * 32) + r;
    const float s = exp2f((float)((int)(d[0] >> 24) - 128) * 0.0625f) * p.base; u16* o = p.W + ((size_t)t * 32 + r) * (p.ng * 256) + g * 256 + w * 32;
    for (int j = 0; j < 32; j++) {
        const int f = FIN[w * 32 + j], q = (f - 1) >> 5, sh = 32 * (q + 1) - f, n = f - 8 < WINB ? f - 8 : WINB; const u32 lo = d[q * 32], hi = q ? d[(q - 1) * 32] : 0u;
        o[j] = hf(bff(p.LUT[__funnelshift_r(lo, hi, sh) & ((1u << n) - 1u)]) * s);
    }
}
extern "C" __global__ void __launch_bounds__(256) dex(Dec p) {              // the extreme weights
    const int row = blockIdx.x * 256 + threadIdx.x; if (row >= p.tiles * 32) return;
    for (u32 k = p.ep[row]; k < p.ep[row + 1]; k++) { u16* o = p.W + (size_t)row * (p.ng * 256) + p.ec[k]; *o = hf(hff(*o) + p.ev[k] * p.base); }
}
// place, in shared memory, of the pair of columns 2 * k2 of a row: the 32 lanes of a fragment read 32 neighbours
#define FR(row, k2, quads) ((((row) >> 3) * (quads) + ((k2) >> 2)) * 32 + ((row) & 7) * 4 + ((k2) & 3))
__device__ __forceinline__ void put4(u32* s, const int row, const int k2, const int quads, const uint4 v) { u32* q = s + FR(row, k2, quads); q[0] = v.x; q[1] = v.y; q[2] = v.z; q[3] = v.w; }
__device__ __forceinline__ float gelu(const float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }
struct Gem { const u16* X; const u16* W; const float* bias; void* Y; int n, ni, no, mode, ldn; };
extern "C" __global__ void __launch_bounds__(256) gem(Gem p) {              // Y = X W^T + bias, a block: 128 rows of X x 128 rows of W; mode 0: fp16, 1: gelu, fp16, 2: added to fp32, 3: fp16, transposed, 4: fp32
    __shared__ u32 sa[2048], sb[2048]; const int nx = (p.n + 127) / 128, px = (blockIdx.x % nx) * 128, po = (blockIdx.x / nx) * 128, id = threadIdx.x, lane = id & 31, w = id >> 5;
    const uint4* X = (const uint4*)p.X + (size_t)px * (p.ni / 8); const uint4* W = (const uint4*)p.W + (size_t)po * (p.ni / 8); float acc[16][4]; u32 dd[16][2]; FOR(n, 16) { FOR(k, 4) acc[n][k] = 0.f; dd[n][0] = dd[n][1] = 0u; }
    for (int k = 0; k < p.ni; k += 32) {
        FOR(i, 2) { const int e = id + 256 * i, row = e >> 2, q = e & 3; put4(sa, row, 4 * q, 4, X[(size_t)row * (p.ni / 8) + k / 8 + q]); put4(sb, row, 4 * q, 4, W[(size_t)row * (p.ni / 8) + k / 8 + q]); }
        __syncthreads();
        FOR(s, 2) { const u32* a_ = sa + 256 * w + 64 * s + lane; const u32 a[4] = { a_[0], a_[128], a_[32], a_[160] }; FOR(n, 16) { const u32* b = sb + 128 * n + 64 * s + lane; mmh(dd[n], a, b[0], b[32]); } }
        __syncthreads();
        if ((k & 255) == 224 || k + 32 >= p.ni) FOR(n, 16) { acc[n][0] += hlo(dd[n][0]); acc[n][1] += hhi(dd[n][0]); acc[n][2] += hlo(dd[n][1]); acc[n][3] += hhi(dd[n][1]); dd[n][0] = dd[n][1] = 0u; }
    }
    const int r = lane >> 2, c = lane & 3;
    FOR(n, 16) FOR(k, 4) {
        const int row = px + 16 * w + r + 8 * (k >> 1), col = po + 8 * n + 2 * c + (k & 1); if (row >= p.n) continue;
        const float v = acc[n][k] + (p.bias ? p.bias[col] : 0.f); const size_t o = (size_t)row * p.no + col;
        if (p.mode == 0) ((u16*)p.Y)[o] = hf(v); else if (p.mode == 1) ((u16*)p.Y)[o] = hf(gelu(v)); else if (p.mode == 2) ((float*)p.Y)[o] += v; else if (p.mode == 3) ((u16*)p.Y)[(size_t)col * p.ldn + row] = hf(v); else ((float*)p.Y)[o] = v;
    }
}
struct Ln { float* H; void* X; const float* w; const float* b; int n, back; };
extern "C" __global__ void __launch_bounds__(256) vln(Ln p) {
    __shared__ float s[8][2]; const int id = threadIdx.x; const float* h = p.H + (size_t)blockIdx.x * 1536; float v[6], a = 0.f; FOR(i, 6) { v[i] = h[id + 256 * i]; a += v[i]; }
    a = wsum(a); if (!(id & 31)) s[id >> 5][0] = a; __syncthreads(); float m = 0.f; FOR(i, 8) m += s[i][0]; m /= 1536.f; float q = 0.f; FOR(i, 6) { v[i] -= m; q += v[i] * v[i]; }
    q = wsum(q); if (!(id & 31)) s[id >> 5][1] = q; __syncthreads(); float u = 0.f; FOR(i, 8) u += s[i][1]; u = rsqrtf(u / 1536.f + 1e-5f);
    FOR(i, 6) { const int j = id + 256 * i; const float y = v[i] * u * p.w[j] + p.b[j]; const size_t o = (size_t)blockIdx.x * 1536 + j; if (p.back) ((float*)p.X)[o] = y; else ((u16*)p.X)[o] = hf(y); }
}
struct Rop { u16* X; const float2* cs; int n; };
extern "C" __global__ void __launch_bounds__(256) rop(Rop p) {              // 16 heads of 96: the angles of the column and of the row of the patch
    FOR(i, 3) { const int e = threadIdx.x + 256 * i, h = e / 48, j = e - 48 * h; u16* x = p.X + (size_t)blockIdx.x * 1536 + h * 96 + j; const float2 c = p.cs[(size_t)blockIdx.x * 48 + j]; const float a = hff(x[0]), b = hff(x[48]); x[0] = hf(a * c.x - b * c.y); x[48] = hf(b * c.x + a * c.y); }
}
struct Vat { const u16* Q; const u16* K; const u16* V; u16* O; const int* seg; int ldn; };
extern "C" __global__ void __launch_bounds__(256) vat(Vat p) {              // a block: a head, 128 queries, all the keys of their window. V: [column][patch]
    __shared__ u32 sk[4 * 12 * 32], sv[12 * 4 * 32]; const int head = blockIdx.x & 15, *z = p.seg + 3 * (blockIdx.x >> 4), a0 = z[0], a1 = z[1], q0 = z[2], id = threadIdx.x, lane = id & 31, w = id >> 5, r = lane >> 2, c = lane & 3; u32 qa[6][4]; float o[12][4], l0 = 0.f, l1 = 0.f, m0 = -1e30f, m1 = -1e30f;
    { const u32* q = (const u32*)(p.Q + (size_t)(q0 + 16 * w + r) * 1536 + head * 96) + c; FOR(s, 6) { qa[s][0] = q[8 * s]; qa[s][1] = q[8 * s + 8 * 768]; qa[s][2] = q[8 * s + 4]; qa[s][3] = q[8 * s + 4 + 8 * 768]; } }
    FOR(n, 12) FOR(k, 4) o[n][k] = 0.f;
    for (int k = a0; k < a1; k += 32) {
        FOR(i, 3) { const int e = id + 256 * i; if (e < 32 * 24) { const int key = e / 24, q = e - 24 * key; uint2 v = make_uint2(0u, 0u); if (k + key < a1) v = ((const uint2*)(p.K + (size_t)(k + key) * 1536 + head * 96))[q]; u32* t = sk + FR(key, 2 * q, 12); t[0] = v.x; t[1] = v.y; } }
        FOR(i, 3) { const int e = id + 256 * i, dim = e >> 3, q = e & 7; uint2 v = make_uint2(0u, 0u); if (k + 4 * q < a1) v = *(const uint2*)(p.V + (size_t)(head * 96 + dim) * p.ldn + k + 4 * q); u32* t = sv + FR(dim, 2 * q, 4); t[0] = v.x; t[1] = v.y; }
        __syncthreads();
        FOR(h, 2) {
            const int kk = k + 16 * h; if (kk >= a1) break;
            u32 d[2][2] = { { 0u, 0u }, { 0u, 0u } }; FOR(n, 2) FOR(s, 6) { const u32* b = sk + ((2 * h + n) * 12 + 2 * s) * 32 + lane; mmh(d[n], qa[s], b[0], b[32]); }
            float s0[4], s1[4]; const float f = 0.10206207261596577f; FOR(n, 2) { s0[2 * n] = hlo(d[n][0]) * f; s0[2 * n + 1] = hhi(d[n][0]) * f; s1[2 * n] = hlo(d[n][1]) * f; s1[2 * n + 1] = hhi(d[n][1]) * f; }
            FOR(n, 2) FOR(i, 2) if (kk + 8 * n + 2 * c + i >= a1) { s0[2 * n + i] = -1e30f; s1[2 * n + i] = -1e30f; }
            float x0 = m0, x1 = m1; FOR(i, 4) { x0 = fmaxf(x0, s0[i]); x1 = fmaxf(x1, s1[i]); } x0 = fmaxf(x0, __shfl_xor_sync(~0u, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(~0u, x0, 2)); x1 = fmaxf(x1, __shfl_xor_sync(~0u, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(~0u, x1, 2));
            const float g0 = expf(m0 - x0), g1 = expf(m1 - x1); m0 = x0; m1 = x1; float t0 = 0.f, t1 = 0.f; FOR(i, 4) { s0[i] = expf(s0[i] - x0); t0 += s0[i]; s1[i] = expf(s1[i] - x1); t1 += s1[i]; }
            t0 += __shfl_xor_sync(~0u, t0, 1); t0 += __shfl_xor_sync(~0u, t0, 2); t1 += __shfl_xor_sync(~0u, t1, 1); t1 += __shfl_xor_sync(~0u, t1, 2); l0 = l0 * g0 + t0; l1 = l1 * g1 + t1;
            #define PH(a, b) ((u32)hf(a) | (u32)hf(b) << 16)
            const u32 pa[4] = { PH(s0[0], s0[1]), PH(s1[0], s1[1]), PH(s0[2], s0[3]), PH(s1[2], s1[3]) };
            FOR(n, 12) { u32 e[2] = { 0u, 0u }; const u32* b = sv + (n * 4 + 2 * h) * 32 + lane; mmh(e, pa, b[0], b[32]); o[n][0] = o[n][0] * g0 + hlo(e[0]); o[n][1] = o[n][1] * g0 + hhi(e[0]); o[n][2] = o[n][2] * g1 + hlo(e[1]); o[n][3] = o[n][3] * g1 + hhi(e[1]); }
        }
        __syncthreads();
    }
    l0 = 1.f / l0; l1 = 1.f / l1; const int y = q0 + 16 * w + r;
    FOR(n, 12) FOR(i, 2) { const int col = head * 96 + 8 * n + 2 * c + i; if (y < a1) p.O[(size_t)y * 1536 + col] = hf(o[n][i] * l0); if (y + 8 < a1) p.O[(size_t)(y + 8) * 1536 + col] = hf(o[n][2 + i] * l1); }
}
struct Shf { const u16* X; u16* Y; const int* map; int n; };
extern "C" __global__ void __launch_bounds__(256) shf(Shf p) {              // 2 x 2 patches -> one row of 4 x 1536, the four values of a column side by side
    FOR(j, 4) { const u16* x = p.X + (size_t)p.map[blockIdx.x * 4 + j] * 1536; FOR(i, 6) { const int d = threadIdx.x + 256 * i; p.Y[(size_t)blockIdx.x * 6144 + d * 4 + j] = x[d]; } }
}
"""


def source(words, L, steps): return HEAD + VIS.replace("FINS", ", ".join(map(str, 8 + np.cumsum(steps)))).replace("WORDS", str(words)).replace("WINB", str(L))
