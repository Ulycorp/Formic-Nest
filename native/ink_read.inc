// ink_read.inc -- block reading of the prompts of Inkling (Formic V1.5, 30 Dec 2026): kernels. Included by ink_gpu.inc after ink_f3.inc.
// A block of up to 1024 tokens goes through a layer at once: dense products by cuBLAS, experts by groups of up to 64 tokens (F3
// view decoded once per group, Tensor Cores), attention by tiles of 64 tokens (Tensor Cores). Not bit-identical to the token
// path (order of the fp32 sums; same weights, formulas and roundings). Host side: ink_read_host.inc.
static const char* INK_READ_SRC = R"KERNEL(
#if __CUDA_ARCH__ >= 750
#ifndef RX_HALF
#define RX_HALF (__CUDA_ARCH__ < 800)      // the host sets it: RTX 20 cards, whose Tensor Cores know fp16 and not bf16
#endif
// ===================================================================================== block reading: grouped experts, F3 view
// One launch = every (group, tile of RX_W x 32 rows) of the group table: a group = up to 64 tokens of one expert. Pair by pair of
// 64 columns, each lane writes out the 64 codes U of its row as bf16 (exact small integers), the inputs of the group are staged
// beside them, then the products run on the Tensor Cores; y = bf16(hs * sum U x), the formula of ink_f3t (not bit-identical:
// order of the fp32 sums).
#ifndef RX_W
#define RX_W 4
#endif
#define RX_LD 72                                               // bf16 per shared row: 64 + 8 (rows on distinct banks)
struct RdE { int e, c, s; };                                    // group: expert, tokens, first of its pairs in the pair list
struct RdP { const FXJob* tmpl; const int* grp; const u16* X; u16* Y; int ldx, m, npair, xdiv; };
__device__ __forceinline__ u32 rx_prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void rx_ld4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p); asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a)); }
__device__ __forceinline__ void rx_ld2(u32& r0, u32& r1, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p); asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a)); }
__device__ __forceinline__ void rx_mma(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if RX_HALF                                                    // the same 16 columns in two halves of 8 (same fragments)
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a2), "r"(a3), "r"(b1)); }
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
#endif
__device__ __forceinline__ u16 rx_bf(const float v) { return (u16)(__float_as_uint(bf16r(v)) >> 16); }
__device__ __forceinline__ float rb_f(const u16 v) { return __uint_as_float((u32)v << 16); }
// The operands of the Tensor Cores (rx_h, rx_hp: one value, two values; rx_b2h: two stored bf16 values): bf16, or on RTX 20 the same
// bf16 values written as fp16. Nothing is lost there: fp16 holds the 8 significant bits of bf16 from 2^-17 to 65504, and what a prompt
// goes through (normalised inputs, activations up to 100, weights, probabilities times RX_PS) stays within; smaller values are
// rounded to a multiple of 2^-24.
#if RX_HALF
#define RX_PS 1024.f
__device__ __forceinline__ u32 rx_f16(const float v) { u16 r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(fminf(fmaxf(v, -65504.f), 65504.f))); return (u32)r; }
__device__ __forceinline__ u16 rx_h(const float v) { return (u16)rx_f16(bf16r(v)); }
__device__ __forceinline__ u32 rx_hx(const float a, const float b) { return rx_f16(a) | (rx_f16(b) << 16); }       // a, b already bf16 values
__device__ __forceinline__ u32 rx_hp(const float a, const float b) { return rx_hx(bf16r(a), bf16r(b)); }
__device__ __forceinline__ u32 rx_b2h(const u32 w) { return rx_hx(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); }
#else
#define RX_PS 1.f
__device__ __forceinline__ u16 rx_h(const float v) { return rx_bf(v); }
__device__ __forceinline__ u32 rx_hx(const float a, const float b) { return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u); }
__device__ __forceinline__ u32 rx_hp(const float a, const float b) { return rx_hx(bf16r(a), bf16r(b)); }
__device__ __forceinline__ u32 rx_b2h(const u32 w) { return w; }
#endif
__device__ __forceinline__ uint4 rx_b2h4(const uint4 v) { return make_uint4(rx_b2h(v.x), rx_b2h(v.y), rx_b2h(v.z), rx_b2h(v.w)); }
template <int NM>
__device__ __forceinline__ void x3_tile(const RdP& p, const FXJob& J, const RdE& ge, const int* pairs, const int rt, u16* Ws, u16* Xs) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gi = lane >> 2, ti = lane & 3;
    const int tile = RX_W * rt + warp, row = 32 * tile + lane, c = ge.c, NT = (c + 7) >> 3, npairs = J.npairs, nseg = J.nseg, spp = J.sbk >> 3;
    u32* wr = (u32*)(Ws + (size_t)(32 * warp + lane) * RX_LD);
    constexpr int XQ = 16 / RX_W;                                // 16-byte loads of a thread per pair: 64 tokens x 8 loads / threads
    constexpr int XC = 8 / XQ;
    const int st = tid / XC, sh = tid % XC; const bool sok = st < c;
    const u16* xr = p.X + (size_t)((sok ? pairs[ge.s + st] : 0) / p.xdiv) * p.ldx + 8 * XQ * sh; uint4* xw = (uint4*)(Xs + (size_t)st * RX_LD + 8 * XQ * sh);
    float acc[2][NM][4];
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int n = 0; n < NM; n++) { acc[s][n][0] = acc[s][n][1] = acc[s][n][2] = acc[s][n][3] = 0.f; }
    const u32* pb = J.data + ((size_t)tile * npairs) * 192 + lane; const u16* mt = (const u16*)J.exc; const u32* rc = J.exc + J.pad1;
    uint4 xv[XQ]; u32 nx[6]; u32 ri = 0, re = 0;
#pragma unroll
    for (int i = 0; i < XQ; i++) xv[i] = sok ? __ldg((const uint4*)xr + i) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int w = 0; w < 6; w++) nx[w] = __ldg(pb + w * 32);
    for (int pp = 0; pp < npairs; pp++) {
        const int sg = pp / spp, sp = pp - sg * spp;
        if (sp == 0) { ri = __ldg(J.excb + tile * nseg + sg) & 0xffffffu; re = __ldg(J.excb + tile * nseg + sg + 1) & 0xffffffu; }
        u32 cw[6];
#pragma unroll
        for (int w = 0; w < 6; w++) cw[w] = nx[w];
#pragma unroll
        for (int i = 0; i < XQ; i++) xw[i] = xv[i];
        pb += 192; xr += 64;
        if (pp + 1 < npairs) {
#pragma unroll
            for (int w = 0; w < 6; w++) nx[w] = __ldg(pb + w * 32);
#pragma unroll
            for (int i = 0; i < XQ; i++) if (sok) xv[i] = __ldg((const uint4*)xr + i);
        }
#pragma unroll
        for (int b = 0; b < 8; b++) {
            u32 N;
            if (b < 6) N = cw[b] & 0x77777777u;
            else { const int k = b == 6 ? 0 : 3; N = ((cw[k] >> 3) & 0x11111111u) | ((cw[k + 1] >> 2) & 0x22222222u) | ((cw[k + 2] >> 1) & 0x44444444u); }
            const bool c1 = (N & 0x10000000u) != 0u;
            N = (N & 0xefffffffu) | ((__popc(N & 0x01111111u) << 28) & 0x10000000u);
#if RX_HALF
            const u32 l0 = 0u, l1 = 0u, h0 = c1 ? 0xBCC2C5C7u : 0xC0C4C6C8u, h1 = c1 ? 0x4745423Cu : 0x46444000u, N2 = N >> 16;      // -8 .. 7 in fp16
#else
            const u32 l0 = c1 ? 0x8040A0E0u : 0x0080C000u, l1 = c1 ? 0xE0A04080u : 0xC0800000u, h0 = c1 ? 0xBFC0C0C0u : 0xC0C0C0C1u, h1 = c1 ? 0x4040403Fu : 0x40404000u, N2 = N >> 16;
#endif
            const u32 la = rx_prmt(l0, l1, N), ha = rx_prmt(h0, h1, N), lb = rx_prmt(l0, l1, N2), hb = rx_prmt(h0, h1, N2);
            *(uint4*)(wr + 4 * b) = make_uint4(rx_prmt(la, ha, 0x5140u), rx_prmt(la, ha, 0x7362u), rx_prmt(lb, hb, 0x5140u), rx_prmt(lb, hb, 0x7362u));
        }
        __syncwarp();
        for (;;) {                                              // the escaped blocks of this pair: consecutive records, lane k writes record k
            const u32 at = ri + lane; const u32 mm = at < re ? (u32)__ldg(mt + at) : 0xffffu; const bool mine = at < re && (int)((mm >> 8) & 3u) == sp;
            const u32 bl = __ballot_sync(0xffffffffu, mine); if (!bl) break;
            if (mine) {
                u32 r = __ldg(rc + at); float uf[8];
                if ((r >> 16) != 0xffffu) {
                    const int cc = (int)((r >> 28) & 1u); r = (r & 0xefffffffu) | ((__popc(r & 0x01111111u) & 1u) << 28);
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __int2float_rn(2 * (int)((r >> (4 * i)) & 15u) - 16 + cc);
                } else { const signed char* e = (const signed char*)(J.exc + (r & 0xffffu));
#pragma unroll
                    for (int i = 0; i < 8; i++) uf[i] = __int2float_rn((int)e[i]); }
                *(uint4*)(Ws + (size_t)(32 * warp + (int)(mm & 31u)) * RX_LD + 8 * ((mm >> 5) & 7u)) = make_uint4(rx_hp(uf[0], uf[1]), rx_hp(uf[2], uf[3]), rx_hp(uf[4], uf[5]), rx_hp(uf[6], uf[7]));
            }
            ri += __popc(bl); if (bl != 0xffffffffu) break;
        }
        __syncthreads();
        const int ar = lane & 15, ac = (lane >> 4) << 3, br = lane & 7, bc = ((lane >> 3) & 1) << 3;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            u32 a[2][4];
#pragma unroll
            for (int s = 0; s < 2; s++) rx_ld4(a[s][0], a[s][1], a[s][2], a[s][3], Ws + (size_t)(32 * warp + 16 * s + ar) * RX_LD + 16 * ks + ac);
#pragma unroll
            for (int n = 0; n < NM; n++) if (NM <= 1 || n < NT) {
                u32 b0, b1; rx_ld2(b0, b1, Xs + (size_t)(8 * n + br) * RX_LD + 16 * ks + bc);
#pragma unroll
                for (int s = 0; s < 2; s++) rx_mma(acc[s][n], a[s][0], a[s][1], a[s][2], a[s][3], b0, b1);
            }
        }
        __syncthreads();
    }
    float h[2][2];
#pragma unroll
    for (int s = 0; s < 2; s++) { h[s][0] = __ldg(J.hs + 32 * tile + 16 * s + gi); h[s][1] = __ldg(J.hs + 32 * tile + 16 * s + 8 + gi); }
#pragma unroll
    for (int n = 0; n < NM; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int t = 8 * n + 2 * ti + e; if (t >= c) continue;
            u16* y = p.Y + (size_t)pairs[ge.s + t] * p.m + 32 * tile + gi;
#pragma unroll
            for (int s = 0; s < 2; s++) { y[16 * s] = rx_bf(__fmul_rn(acc[s][n][e], h[s][0])); y[16 * s + 8] = rx_bf(__fmul_rn(acc[s][n][2 + e], h[s][1])); }
        }
}
extern "C" __global__ void __launch_bounds__(32 * RX_W) ink_x3(RdP p) {
    __shared__ __align__(16) u16 Ws[32 * RX_W * RX_LD]; __shared__ __align__(16) u16 Xs[64 * RX_LD];
    const RdE* GE = (const RdE*)(p.grp + 16); const int* pairs = p.grp + 16 + 3 * p.npair; const int ntile = p.m / (32 * RX_W), tot = p.grp[0] * ntile;
    for (int u = blockIdx.x; u < tot; u += gridDim.x) {
        const int g = u / ntile; const RdE ge = GE[g]; const FXJob J = p.tmpl[ge.e];
        if (ge.c <= 16) x3_tile<2>(p, J, ge, pairs, u - g * ntile, Ws, Xs); else if (ge.c <= 32) x3_tile<4>(p, J, ge, pairs, u - g * ntile, Ws, Xs); else x3_tile<8>(p, J, ge, pairs, u - g * ntile, Ws, Xs);
    }
}
// ===================================================================================== block reading: attention
// One block per (tile of 64 tokens, head), 4 warps of 16 tokens. The keys and values of the range go by chunks of 64 through
// shared memory; scores = Q K^T, relative bias = RS proj^T (16 dims, only within E keys), online softmax (the sink opens it),
// values: all on the Tensor Cores. Same roundings of the scores as ink_attn_v; unnormalised bf16 probabilities and the order of
// the sums differ (not bit-identical).
struct RdAttP { const u16* Q; const u16* RS; const float* SK; const float* G; const u16* kc; const u16* vc; const u16* projT; u16* core;
                int E, nh, nkv, cap, window, sl, P0, T, flow; float scale; const int* pt; int psh, k8; };
#define RA_HD 128
#define RA_LD 136
__device__ __forceinline__ void rx_ld2t(u32& r0, u32& r1, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p); asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a)); }
__device__ __forceinline__ u32 rx_pk(const float a, const float b) { return (__float_as_uint(bf16r(a)) >> 16) | (__float_as_uint(bf16r(b)) & 0xffff0000u); }
extern "C" __global__ void __launch_bounds__(128) ink_ratt(RdAttP p) {
    constexpr int RW = 4, TL = 64, NP = 2, DP = 64;                                  // warps and tokens of a tile; threads per key row, values of each
    constexpr int KB = 64 * RA_LD > RW * 16 * 84 ? 64 * RA_LD : RW * 16 * 84;
    __shared__ __align__(16) u16 Ks[KB]; __shared__ __align__(16) u16 Vs[64 * RA_LD]; u16 (*Bs)[16][84] = (u16 (*)[16][84])Ks;      // the relative bias takes the room of the keys once they are used
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gi = lane >> 2, ti = lane & 3, h = blockIdx.x % p.nh, tt = TL * (blockIdx.x / p.nh), g = h / (p.nh / p.nkv), KD = p.nkv * RA_HD;
    const float NEG = -__int_as_float(0x7f800000);
    const int t0 = tt + 16 * warp, tl = min(p.T, tt + TL) - 1;                      // first token of the warp, last token of the tile
    const int r0 = t0 + gi, r1 = r0 + 8; const bool ok0 = r0 < p.T, ok1 = r1 < p.T; const int q0 = ok0 ? r0 : tl, q1 = ok1 ? r1 : tl;
    u32 qa[8][4], ra[4];
    {
        const u32* a = (const u32*)(p.Q + ((size_t)q0 * p.nh + h) * RA_HD) + ti; const u32* b = (const u32*)(p.Q + ((size_t)q1 * p.nh + h) * RA_HD) + ti;
#pragma unroll
        for (int k = 0; k < 8; k++) { qa[k][0] = __ldg(a + 8 * k); qa[k][1] = __ldg(b + 8 * k); qa[k][2] = __ldg(a + 8 * k + 4); qa[k][3] = __ldg(b + 8 * k + 4); }
        const u32* c = (const u32*)(p.RS + ((size_t)q0 * p.nh + h) * 16) + ti; const u32* d = (const u32*)(p.RS + ((size_t)q1 * p.nh + h) * 16) + ti;
        ra[0] = __ldg(c); ra[1] = __ldg(d); ra[2] = __ldg(c + 4); ra[3] = __ldg(d + 4);
    }
    float mr[2] = { p.SK[(size_t)q0 * p.nh + h], p.SK[(size_t)q1 * p.nh + h] }, lr[2] = { 1.f, 1.f }, o[16][4];
#pragma unroll
    for (int m = 0; m < 16; m++) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
    const int pf = p.P0 + tt, pl = p.P0 + tl, p0 = p.P0 + r0;                      // positions: first / last token of the tile, my row gi
    const int c0 = (p.sl ? max(0, pf - p.window + 1) : 0) & ~63;
    const int key = tid / NP, hf = tid % NP;
    for (int c = c0; c <= pl; c += 64) {
        const int kp = min(c + key, pl);
        uint4* kw = (uint4*)(Ks + (size_t)key * RA_LD + DP * hf); uint4* vw = (uint4*)(Vs + (size_t)key * RA_LD + DP * hf);
        {
            const size_t ro = kv_row(p.pt, p.psh, p.cap, kp) * KD + (size_t)g * RA_HD + DP * hf; constexpr int NL = DP / 8; uint4 kv[NL], vv[NL];
#pragma unroll
            for (int i = 0; i < NL; i++) { kv[i] = *((const uint4*)(p.kc + ro) + i); vv[i] = *((const uint4*)(p.vc + ro) + i); }
#pragma unroll
            for (int i = 0; i < NL; i++) { kw[i] = rx_b2h4(kv[i]); vw[i] = rx_b2h4(vv[i]); }
        }
        __syncthreads();
        float s[8][4]; const int br = lane & 7, bc = ((lane >> 3) & 1) << 3;
#pragma unroll
        for (int n = 0; n < 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++)
#pragma unroll
            for (int n = 0; n < 8; n++) { u32 b0, b1; rx_ld2(b0, b1, Ks + (size_t)(8 * n + br) * RA_LD + 16 * k + bc); rx_mma(s[n], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1); }
        // relative bias of the 16 tokens of the warp for the 80 distances from (first token - last key of the chunk): row d0 + e
        const int d0 = p.P0 + t0 - (c + 63); const bool rel = pf - (c + 63) < p.E;      // the same for the 4 warps: barriers inside
        if (rel) {
            __syncthreads();
#pragma unroll
            for (int n = 0; n < 10; n++) {
                const int d = d0 + 8 * n + gi; const bool in = d >= 0 && d < p.E; const u32* pj = (const u32*)(p.projT + (size_t)(in ? d : 0) * 16) + ti;
                const u32 b0 = in ? __ldg(pj) : 0u, b1 = in ? __ldg(pj + 4) : 0u; float z[4] = { 0.f, 0.f, 0.f, 0.f };
                rx_mma(z, ra[0], ra[1], ra[2], ra[3], b0, b1);
                *(u32*)&Bs[warp][gi][8 * n + 2 * ti] = rx_pk(z[0], z[1]); *(u32*)&Bs[warp][gi + 8][8 * n + 2 * ti] = rx_pk(z[2], z[3]);
            }
            __syncthreads();
        }
        float mx[2] = { mr[0], mr[1] };
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int j = 8 * n + 2 * ti + (e & 1), d = p0 + (e >> 1) * 8 - (c + j);
                float v = rr(__fmul_rn(rr(s[n][e], p.flow), p.scale), p.flow);
                if (rel && d < p.E && d >= 0) v = rr(__fadd_rn(v, __uint_as_float((u32)Bs[warp][gi + (e >> 1) * 8][d - d0] << 16)), p.flow);
                s[n][e] = d >= 0 && (!p.sl || d < p.window) ? v : NEG; mx[e >> 1] = fmaxf(mx[e >> 1], s[n][e]);
            }
        u32 pa[8][2]; float al[2];
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) { mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], x)); mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], x)); }
        al[0] = fm_expf(mr[0] - mx[0]); al[1] = fm_expf(mr[1] - mx[1]); mr[0] = mx[0]; mr[1] = mx[1];
        float ps[2] = { 0.f, 0.f };
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const float a = s[n][2 * r] == NEG ? 0.f : fm_expf(s[n][2 * r] - mx[r]), b = s[n][2 * r + 1] == NEG ? 0.f : fm_expf(s[n][2 * r + 1] - mx[r]);
                const u32 w = rx_pk(a, b); pa[n][r] = RX_HALF ? rx_hx(__uint_as_float(w << 16) * RX_PS, __uint_as_float(w & 0xffff0000u) * RX_PS) : w; ps[r] += __uint_as_float(w << 16) + __uint_as_float(w & 0xffff0000u);
            }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) { ps[0] += __shfl_xor_sync(0xffffffffu, ps[0], x); ps[1] += __shfl_xor_sync(0xffffffffu, ps[1], x); }
        lr[0] = lr[0] * al[0] + ps[0]; lr[1] = lr[1] * al[1] + ps[1];
#pragma unroll
        for (int m = 0; m < 16; m++) { o[m][0] *= al[0]; o[m][1] *= al[0]; o[m][2] *= al[1]; o[m][3] *= al[1]; }
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int m = 0; m < 16; m++) { u32 b0, b1; rx_ld2t(b0, b1, Vs + (size_t)(16 * k + bc + br) * RA_LD + 8 * m); rx_mma(o[m], pa[2 * k][0], pa[2 * k][1], pa[2 * k + 1][0], pa[2 * k + 1][1], b0, b1); }
        __syncthreads();
    }
    const int QD = p.nh * RA_HD;
#pragma unroll
    for (int m = 0; m < 16; m++)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!(r ? ok1 : ok0)) continue;
            const size_t at = (size_t)(r ? r1 : r0) * QD + (size_t)h * RA_HD + 8 * m + 2 * ti; const float2 gt = *(const float2*)(p.G + at);
            const float a = rr(__fdiv_rn(o[m][2 * r], lr[r] * RX_PS), p.flow), b = rr(__fdiv_rn(o[m][2 * r + 1], lr[r] * RX_PS), p.flow);
            *(u32*)(p.core + at) = rx_hp(__fmul_rn(a, fm_sigmoidf(rr(gt.x, p.flow))), __fmul_rn(b, fm_sigmoidf(rr(gt.y, p.flow))));
        }
}
// the same for keys and values in 8 bits: they go through the Tensor Cores as whole numbers (exact in bf16), their scales are applied
// once per score and per probability; chunks further than the relative bias (nearly all of them in a long conversation) take no mask, no bias
// and no rounding of the scores
__device__ __forceinline__ float rx_ex2(const float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.44269504088896341f)); return y; }
#if __CUDA_ARCH__ < 800
__device__ __forceinline__ u32 rx_pk2(const float a, const float b) { return rx_pk(a, b); }
#else
__device__ __forceinline__ u32 rx_pk2(const float a, const float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
#endif
__device__ __forceinline__ uint4 rx_i8(const u32 a, const u32 b) {                       // 8 whole numbers -> operands of the Tensor Cores
#if RX_HALF
    const auto g = [](const u32 w, const int k) { return (float)(signed char)(w >> (8 * k)); };
    return make_uint4(rx_hx(g(a, 0), g(a, 1)), rx_hx(g(a, 2), g(a, 3)), rx_hx(g(b, 0), g(b, 1)), rx_hx(g(b, 2), g(b, 3)));
#else
    const auto f = [](const u32 w, const int k) { return __float_as_uint((float)(signed char)(w >> (8 * k))); };
    return make_uint4(rx_prmt(f(a, 0), f(a, 1), 0x7632u), rx_prmt(f(a, 2), f(a, 3), 0x7632u), rx_prmt(f(b, 0), f(b, 1), 0x7632u), rx_prmt(f(b, 2), f(b, 3), 0x7632u));
#endif
}
extern "C" __global__ void __launch_bounds__(128) ink_rattq(RdAttP p) {
    constexpr int RW = 4, TL = 64;
    __shared__ __align__(16) u16 Ks[64 * RA_LD]; __shared__ __align__(16) u16 Vs[64 * RA_LD]; __shared__ float Sk[64], Sv[64]; u16 (*Bs)[16][84] = (u16 (*)[16][84])Ks;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gi = lane >> 2, ti = lane & 3, h = blockIdx.x % p.nh, tt = TL * (blockIdx.x / p.nh), g = h / (p.nh / p.nkv);
    const float NEG = -__int_as_float(0x7f800000);
    const int t0 = tt + 16 * warp, tl = min(p.T, tt + TL) - 1;                      // first token of the warp, last token of the tile
    const int r0 = t0 + gi, r1 = r0 + 8; const bool ok0 = r0 < p.T, ok1 = r1 < p.T; const int q0 = ok0 ? r0 : tl, q1 = ok1 ? r1 : tl;
    u32 qa[8][4], ra[4];
    {
        const u32* a = (const u32*)(p.Q + ((size_t)q0 * p.nh + h) * RA_HD) + ti; const u32* b = (const u32*)(p.Q + ((size_t)q1 * p.nh + h) * RA_HD) + ti;
#pragma unroll
        for (int k = 0; k < 8; k++) { qa[k][0] = __ldg(a + 8 * k); qa[k][1] = __ldg(b + 8 * k); qa[k][2] = __ldg(a + 8 * k + 4); qa[k][3] = __ldg(b + 8 * k + 4); }
        const u32* c = (const u32*)(p.RS + ((size_t)q0 * p.nh + h) * 16) + ti; const u32* d = (const u32*)(p.RS + ((size_t)q1 * p.nh + h) * 16) + ti;
        ra[0] = __ldg(c); ra[1] = __ldg(d); ra[2] = __ldg(c + 4); ra[3] = __ldg(d + 4);
    }
    float mr[2] = { p.SK[(size_t)q0 * p.nh + h], p.SK[(size_t)q1 * p.nh + h] }, lr[2] = { 1.f, 1.f }, o[16][4];
#pragma unroll
    for (int m = 0; m < 16; m++) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
    const int pf = p.P0 + tt, pl = p.P0 + tl, p0 = p.P0 + r0;                      // positions: first / last token of the tile, my row gi
    const int c0 = (p.sl ? max(0, pf - p.window + 1) : 0) & ~63, key = tid >> 1, hf = tid & 1, br = lane & 7, bc = ((lane >> 3) & 1) << 3;
    uint4 kv[4], vv[4]; float sk = 0.f, sv = 0.f;
    const auto load = [&](const int c) {
        const int kp = min(c + key, pl); const unsigned char* kb = k8_blk(p.kc, p.pt, p.cap, kp); const unsigned char* vb = k8_blk(p.vc, p.pt, p.cap, kp); const int rb = kp & 31, at = rb * 1024 + g * 128 + 64 * hf;
        if (!hf) { sk = ((const float*)(kb + 32768))[g * 32 + rb]; sv = ((const float*)(vb + 32768))[g * 32 + rb]; }
#pragma unroll
        for (int i = 0; i < 4; i++) { kv[i] = *((const uint4*)(kb + at) + i); vv[i] = *((const uint4*)(vb + at) + i); } };
    load(c0);
    for (int c = c0; c <= pl; c += 64) {
        uint4* kw = (uint4*)(Ks + (size_t)key * RA_LD + 64 * hf); uint4* vw = (uint4*)(Vs + (size_t)key * RA_LD + 64 * hf);
#pragma unroll
        for (int i = 0; i < 4; i++) { kw[2 * i] = rx_i8(kv[i].x, kv[i].y); kw[2 * i + 1] = rx_i8(kv[i].z, kv[i].w); vw[2 * i] = rx_i8(vv[i].x, vv[i].y); vw[2 * i + 1] = rx_i8(vv[i].z, vv[i].w); }
        if (!hf) { Sk[key] = sk * p.scale; Sv[key] = sv; }
        if (c + 64 <= pl) load(c + 64);                             // the next chunk travels during this one
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++)
#pragma unroll
            for (int n = 0; n < 8; n++) { u32 b0, b1; rx_ld2(b0, b1, Ks + (size_t)(8 * n + br) * RA_LD + 16 * k + bc); rx_mma(s[n], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1); }
        const int d0 = p.P0 + t0 - (c + 63);                        // smallest distance of the warp
        float mx[2] = { mr[0], mr[1] };
        if (!p.sl && pf - (c + 63) >= p.E) {                        // the same for the 4 warps: barriers in the other branch
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const float2 z = *(const float2*)&Sk[8 * n + 2 * ti];
                s[n][0] *= z.x; s[n][1] *= z.y; s[n][2] *= z.x; s[n][3] *= z.y; mx[0] = fmaxf(mx[0], fmaxf(s[n][0], s[n][1])); mx[1] = fmaxf(mx[1], fmaxf(s[n][2], s[n][3]));
            }
        } else {
            // relative bias of the 16 tokens of the warp for the 80 distances from (first token - last key of the chunk): row d0 + e
            __syncthreads();
#pragma unroll
            for (int n = 0; n < 10; n++) {
                const int d = d0 + 8 * n + gi; const bool in = d >= 0 && d < p.E; const u32* pj = (const u32*)(p.projT + (size_t)(in ? d : 0) * 16) + ti;
                const u32 b0 = in ? __ldg(pj) : 0u, b1 = in ? __ldg(pj + 4) : 0u; float z[4] = { 0.f, 0.f, 0.f, 0.f };
                rx_mma(z, ra[0], ra[1], ra[2], ra[3], b0, b1);
                *(u32*)&Bs[warp][gi][8 * n + 2 * ti] = rx_pk2(z[0], z[1]); *(u32*)&Bs[warp][gi + 8][8 * n + 2 * ti] = rx_pk2(z[2], z[3]);
            }
            __syncwarp();
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int j = 8 * n + 2 * ti + (e & 1), d = p0 + (e >> 1) * 8 - (c + j);
                    float v = rr(s[n][e] * Sk[j], p.flow);
                    if (d < p.E && d >= 0) v = rr(__fadd_rn(v, __uint_as_float((u32)Bs[warp][gi + (e >> 1) * 8][d - d0] << 16)), p.flow);
                    s[n][e] = d >= 0 && (!p.sl || d < p.window) ? v : NEG; mx[e >> 1] = fmaxf(mx[e >> 1], s[n][e]);
                }
        }
        u32 pa[8][2]; float al[2];
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) { mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], x)); mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], x)); }
        al[0] = rx_ex2(mr[0] - mx[0]); al[1] = rx_ex2(mr[1] - mx[1]); mr[0] = mx[0]; mr[1] = mx[1];
        float ps[2] = { 0.f, 0.f };
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const float2 z = *(const float2*)&Sv[8 * n + 2 * ti];
#pragma unroll
            for (int r = 0; r < 2; r++) { const float a = rx_ex2(s[n][2 * r] - mx[r]), b = rx_ex2(s[n][2 * r + 1] - mx[r]); ps[r] += a + b; pa[n][r] = RX_HALF ? rx_hp(a * z.x * RX_PS, b * z.y * RX_PS) : rx_pk2(a * z.x, b * z.y); }
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) { ps[0] += __shfl_xor_sync(0xffffffffu, ps[0], x); ps[1] += __shfl_xor_sync(0xffffffffu, ps[1], x); }
        lr[0] = lr[0] * al[0] + ps[0]; lr[1] = lr[1] * al[1] + ps[1];
#pragma unroll
        for (int m = 0; m < 16; m++) { o[m][0] *= al[0]; o[m][1] *= al[0]; o[m][2] *= al[1]; o[m][3] *= al[1]; }
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int m = 0; m < 16; m++) { u32 b0, b1; rx_ld2t(b0, b1, Vs + (size_t)(16 * k + bc + br) * RA_LD + 8 * m); rx_mma(o[m], pa[2 * k][0], pa[2 * k][1], pa[2 * k + 1][0], pa[2 * k + 1][1], b0, b1); }
        __syncthreads();
    }
    const int QD = p.nh * RA_HD;
#pragma unroll
    for (int m = 0; m < 16; m++)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!(r ? ok1 : ok0)) continue;
            const size_t at = (size_t)(r ? r1 : r0) * QD + (size_t)h * RA_HD + 8 * m + 2 * ti; const float2 gt = *(const float2*)(p.G + at);
            const float a = rr(__fdiv_rn(o[m][2 * r], lr[r] * RX_PS), p.flow), b = rr(__fdiv_rn(o[m][2 * r + 1], lr[r] * RX_PS), p.flow);
            *(u32*)(p.core + at) = rx_hp(__fmul_rn(a, fm_sigmoidf(rr(gt.x, p.flow))), __fmul_rn(b, fm_sigmoidf(rr(gt.y, p.flow))));
        }
}
)KERNEL" R"KERNEL(// ===================================================================================== block reading: small kernels, all the rows at once
// The formulas and roundings of the token kernels (ink_qrel, ink_kv, ink_pconv, ink_msg_c, ink_act, ink_combine); every row is
// independent here: the short convolutions read the rows before theirs in the inputs of the block, then in the history.
extern "C" __global__ void rd_tobf(const float* X, u16* Y, unsigned long long n) {
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (unsigned long long)gridDim.x * blockDim.x) Y[k] = rx_h(X[k]);
}
extern "C" __global__ void rd_b2h(const u16* X, u16* Y, unsigned long long n) {      // stored bf16 weights -> operands of the Tensor Cores (X == Y allowed)
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (unsigned long long)gridDim.x * blockDim.x) Y[k] = rx_h(rb_f(X[k]));
}
// queries and relative states of token t, head h: rounded products -> scaled, clipped, bf16 (grid T * nh, 128 threads)
struct RdQP { const float* Q; const float* RS; const float* qs; const float* rsc; u16* Qb; u16* RSb; int nh, hd, dr; float clip, rclip; int full; float alpha, floor_; int P0, flow; };
extern "C" __global__ void __launch_bounds__(128) rd_q(RdQP p) {
    const int t = blockIdx.x / p.nh, h = blockIdx.x % p.nh, i = threadIdx.x, lane = i & 31, warp = i >> 5; __shared__ float ps[4][2];
    float tau = 1.f; if (p.full) tau = __fadd_rn(1.0f, __fmul_rn(p.alpha, fm_logf(fmaxf(__fdiv_rn((float)(p.P0 + t + 1), p.floor_), 1.0f))));
    const size_t qo = ((size_t)t * p.nh + h) * p.hd + i, ro = ((size_t)t * p.nh + h) * p.dr + i; const bool r = i < p.dr;
    const float y = i < p.hd ? __fmul_rn(rr(p.Q[qo], p.flow), p.qs[(size_t)h * p.hd + i]) : 0.f, z = r ? __fmul_rn(rr(p.RS[ro], p.flow), p.rsc[(size_t)h * p.dr + i]) : 0.f;
    float a = y * y, b = z * z;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
    if (lane == 0) { ps[warp][0] = a; ps[warp][1] = b; }
    __syncthreads();
    const float sa = ps[0][0] + ps[1][0] + ps[2][0] + ps[3][0], sb = ps[0][1] + ps[1][1] + ps[2][1] + ps[3][1];
    const float fa = fminf(__fdiv_rn(p.clip, __fadd_rn(__fsqrt_rn(sa), 1e-6f)), 1.0f), fb = fminf(__fdiv_rn(p.rclip, __fadd_rn(__fsqrt_rn(sb), 1e-6f)), 1.0f);
    if (i < p.hd) { float v = rr(__fmul_rn(y, fa), p.flow); if (p.full) v = rr(__fmul_rn(v, tau), p.flow); p.Qb[qo] = rx_h(v); }
    if (r) { float v = rr(__fmul_rn(z, fb), p.flow); if (p.full) v = rr(__fmul_rn(v, tau), p.flow); p.RSb[ro] = rx_h(v); }
}
// keys / values of rows r0 .. r0 + n - 1 of the block (grid n * nkv, hd = 128 threads): short conv, norm, store
struct RdKvP { const float* Kp; const float* Vp; const float* kw; const float* vw; const float* DK; const float* DV; const float* kh; const float* vh; u16* kc; u16* vc;
               int KD, hd, dyn, nkv, cap, r0, P0; float dv, clip, eps; int flow; const int* pt; int psh, k8; };
extern "C" __global__ void __launch_bounds__(128) rd_kv(RdKvP p) {
    const int t = p.r0 + blockIdx.x / p.nkv, g = blockIdx.x % p.nkv, i = threadIdx.x, c = g * p.hd + i, C = p.KD, lane = i & 31, warp = i >> 5; if (i >= p.hd) return;
    __shared__ float ps[4][4]; float x[2][4], w[2][4], d[2][4], out[2];
#pragma unroll
    for (int j = 0; j < 4; j++) {                           // j = 0: the row itself, j = 1 .. 3: the rows before
        const int q = t - j; x[0][j] = q >= 0 ? rr(p.Kp[(size_t)q * C + c], p.flow) : p.kh[(size_t)(3 + q) * C + c]; x[1][j] = q >= 0 ? rr(p.Vp[(size_t)q * C + c], p.flow) : p.vh[(size_t)(3 + q) * C + c];
        const size_t o = p.dyn ? (size_t)j * C + c : (size_t)c * 4 + j; w[0][j] = p.kw[o]; w[1][j] = p.vw[o];
        if (p.dyn) { const size_t e = (size_t)t * p.nkv * 4 + (size_t)g * 4 + j; d[0][j] = rr(p.DK[e], p.flow); d[1][j] = rr(p.DV[e], p.flow); }
    }
#pragma unroll
    for (int u = 0; u < 2; u++) {
        float s;
        if (!p.dyn) s = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w[u][0], x[u][3]), __fmul_rn(w[u][1], x[u][2])), __fmul_rn(w[u][2], x[u][1])), __fmul_rn(w[u][3], x[u][0]));
        else s = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(x[u][0], __fadd_rn(w[u][0], d[u][0])), __fmul_rn(x[u][1], __fadd_rn(w[u][1], d[u][1]))), __fmul_rn(x[u][2], __fadd_rn(w[u][2], d[u][2]))), __fmul_rn(x[u][3], __fadd_rn(w[u][3], d[u][3])));
        out[u] = rr(__fdiv_rn(__fadd_rn(s, x[u][0]), p.dv), p.flow);
    }
    float a = out[0] * out[0], b = out[1] * out[1], ma = fabsf(out[0]), mb = fabsf(out[1]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o)); }
    if (lane == 0) { ps[warp][0] = a; ps[warp][1] = b; ps[warp][2] = ma; ps[warp][3] = mb; }
    __syncthreads();
    const float sa = ps[0][0] + ps[1][0] + ps[2][0] + ps[3][0], sb = ps[0][1] + ps[1][1] + ps[2][1] + ps[3][1];
    const float fa = fminf(__fdiv_rn(p.clip, __fadd_rn(__fsqrt_rn(sa), 1e-6f)), 1.0f), fb = rinv(sb, p.hd, p.eps);
    if (p.k8) {
        const float xa = fmaxf(fmaxf(ps[0][2], ps[1][2]), fmaxf(ps[2][2], ps[3][2])), xb = fmaxf(fmaxf(ps[0][3], ps[1][3]), fmaxf(ps[2][3], ps[3][3]));
        k8_put(p.kc, p.pt, p.cap, p.P0 + t, g, i, out[0] * fa, xa * fa); k8_put(p.vc, p.pt, p.cap, p.P0 + t, g, i, out[1] * fb, xb * fb); return;
    }
    const size_t slot = kv_row(p.pt, p.psh, p.cap, p.P0 + t) * C + c;
    p.kc[slot] = rx_bf(__fmul_rn(out[0], fa)); p.vc[slot] = rx_bf(__fmul_rn(out[1], fb));
}
// history of a convolution after the block: its last 3 input rows
extern "C" __global__ void rd_hist(const float* X, int T, int C, float* hist, int flow) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < 3 * C; k += gridDim.x * blockDim.x) hist[k] = rr(X[(size_t)(T - 3) * C + k], flow);
}
// post-attention (mode 0) / post-MLP (mode 1) short conv
struct RdPcP { const float* x; const float* w; const float* hist; int C, T, mode, boundary; float dv; const float* h; const float* res; float* out; int flow; };
extern "C" __global__ void rd_pconv(RdPcP p) {
    const size_t N = (size_t)p.T * p.C;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < N; k += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(k / p.C), c = (int)(k - (size_t)t * p.C); float x[4]; const float4 w = *(const float4*)(p.w + (size_t)c * 4);
#pragma unroll
        for (int j = 0; j < 4; j++) x[j] = t - j >= 0 ? rr(p.x[k - (size_t)j * p.C], p.flow) : p.hist[(size_t)(3 + t - j) * p.C + c];
        const float base = p.mode ? p.res[k] : (p.boundary ? 0.f : p.h[k]);
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w.x, x[3]), __fmul_rn(w.y, x[2])), __fmul_rn(w.z, x[1])), __fmul_rn(w.w, x[0]));
        const float v = rr(__fdiv_rn(__fadd_rn(s, x[0]), p.dv), p.flow);
        p.out[k] = p.mode ? rr(__fadd_rn(base, v), p.flow) : (p.boundary ? v : __fadd_rn(base, v));
    }
}
extern "C" __global__ void rd_msg(const float* h, const float* m, const float* F, const float* M, float* out, unsigned long long n) {
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (unsigned long long)gridDim.x * blockDim.x)
        out[k] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, ink_tanhf(F[k])), h[k]), __fmul_rn(ink_tanhf(M[k]), m[k]));
}
extern "C" __global__ void rd_act(const u16* gu, u16* act, int np, int I, float gcap, float ucap) {
    const size_t N = (size_t)np * I;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < N; k += (size_t)gridDim.x * blockDim.x) {
        const size_t pr = k / I, i = k - pr * I; const float g = rb_f(gu[pr * 2 * I + i]), u = rb_f(gu[pr * 2 * I + I + i]);
        act[k] = rx_h(__fmul_rn(__fmul_rn(softcap_(g, gcap), fm_sigmoidf(g)), softcap_(u, ucap)));
    }
}
extern "C" __global__ void rd_comb(const u16* dn, const float* wt, const int* ord, int T, int KK, int H, float* out, int flow) {
    const size_t N = (size_t)T * H;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < N; k += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(k / H), i = (int)(k - (size_t)t * H); float v[8], w[8];
#pragma unroll
        for (int r = 0; r < 8; r++) { const int s = r < KK ? ord[t * KK + r] : 0; w[r] = r < KK ? wt[t * KK + s] : 0.f; v[r] = rb_f(dn[((size_t)t * KK + s) * H + i]); }
        float acc = 0.f;
#pragma unroll
        for (int r = 0; r < 8; r++) if (r < KK) acc = __fadd_rn(acc, __fmul_rn(v[r], w[r]));
        out[k] = rr(acc, flow);
    }
}
// group table of the np = T * KK (token, expert) pairs: grp[0] = groups; grp + 16: one RdE per group; then the pairs sorted by expert
struct RdGP { const int* sel; int* grp; int np, E, GS; };
extern "C" __global__ void __launch_bounds__(256) rd_grp(RdGP p) {
    __shared__ int cnt[256], gb[256], pb[256]; __shared__ int wc[8][256]; const int tid = threadIdx.x, GS = p.GS, lane = tid & 31, warp = tid >> 5;
    cnt[tid] = 0; __syncthreads();
    for (int k = tid; k < p.np; k += 256) atomicAdd(&cnt[p.sel[k]], 1);
    __syncthreads();
    if (tid == 0) { int g = 0, q = 0; for (int e = 0; e < p.E; e++) { gb[e] = g; pb[e] = q; g += (cnt[e] + GS - 1) / GS; q += cnt[e]; } p.grp[0] = g; p.grp[1] = q; }
    __syncthreads();
    RdE* G = (RdE*)(p.grp + 16); int* pairs = p.grp + 16 + 3 * p.np;
    if (tid < p.E) { const int c = cnt[tid]; for (int gi = 0; gi * GS < c; gi++) { RdE v; v.e = tid; v.c = min(GS, c - GS * gi); v.s = pb[tid] + GS * gi; G[gb[tid] + gi] = v; } }
    for (int k0 = 0; k0 < p.np; k0 += 256) {
        const int k = k0 + tid; const bool in = k < p.np; const int e = in ? p.sel[k] : -1;
        for (int i = lane; i < 256; i += 32) wc[warp][i] = 0;
        __syncwarp();
        const unsigned same = __match_any_sync(0xffffffffu, in ? e : -1 - lane); const int below = __popc(same & ((1u << lane) - 1u));
        if (in && below == 0) wc[warp][e] = __popc(same);
        __syncthreads();
        if (in) { int off = pb[e] + below; for (int w = 0; w < warp; w++) off += wc[w][e]; pairs[off] = k; }
        __syncthreads();
        { int a = 0; for (int w = 0; w < 8; w++) a += wc[w][tid]; pb[tid] += a; }
        __syncthreads();
    }
}
// a matrix of the F4S view written out as bf16 (fp16 on RTX 20) [m][n] (the inputs of the cuBLAS products); grid over (tile, segment), one warp each
extern "C" __global__ void __launch_bounds__(256) rd_unpack(FXJob J, u16* W) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nseg = J.nseg, npr = J.sbk >> 3;
    for (int u = blockIdx.x * 8 + warp; u < J.nunits; u += gridDim.x * 8) {
        const int tile = u / nseg, seg = u - tile * nseg, row = 32 * tile + lane; const bool ok = row < J.m; const float hs = ok ? __ldg(J.hs + row) : 0.f;
        const u32* pb = J.data + ((size_t)tile * J.npairs + seg * npr) * 256 + lane; const u32 eb = __ldg(J.excb + u), en = __ldg(J.excb + u + 1) & 0xffffffu, first = eb & 0xffffffu;
        for (int q = 0; q < npr; q++, pb += 256) {
            u32 cw[8];
#pragma unroll
            for (int w = 0; w < 8; w++) cw[w] = __ldg(pb + w * 32);
            if (!ok) continue;
            uint4* o = (uint4*)(W + (size_t)row * J.n + 8 * (size_t)seg * J.sbk + 64 * q);
#pragma unroll
            for (int b = 0; b < 8; b++) {
                u32 N = cw[b]; const float c = (N & 0x10000000u) ? -15.f : -16.f; N = (N & 0xefffffffu) | (((N & 0x01111111u) * 0x11111111u) & 0x10000000u); u32 r[4];
#pragma unroll
                for (int i = 0; i < 4; i++) r[i] = rx_hp(__fmul_rn(__fadd_rn(__int2float_rn(2 * (int)((N >> (8 * i)) & 15u)), c), hs), __fmul_rn(__fadd_rn(__int2float_rn(2 * (int)((N >> (8 * i + 4)) & 15u)), c), hs));
                o[b] = make_uint4(r[0], r[1], r[2], r[3]);
            }
        }
        __syncwarp();
        // escaped blocks: sums of their records (a value beyond 8 bits takes several); records of a block share its (lane, block)
        for (u32 at = first + lane; at < en; at += 32) {
            const u32 mt = __ldg((const u16*)J.exc + at); const int ln = (int)(mt & 31u), bl = (int)((mt >> 5) & 31u); if ((int)(mt & 1023u) == (at > first ? (int)(__ldg((const u16*)J.exc + at - 1) & 1023u) : -1)) continue;
            int U[8]; for (int i = 0; i < 8; i++) U[i] = -16;
            for (u32 a2 = at; a2 < en && (__ldg((const u16*)J.exc + a2) & 1023u) == (mt & 1023u); a2++) { const signed char* e = (const signed char*)(J.exc + J.pad1 + 2 * (size_t)a2); for (int i = 0; i < 8; i++) U[i] += (int)e[i] + 16; }
            const int r2 = 32 * tile + ln; if (r2 >= J.m) continue; const float h2 = __ldg(J.hs + r2); u16* o = W + (size_t)r2 * J.n + 8 * ((size_t)seg * J.sbk + bl);
            for (int i = 0; i < 8; i++) o[i] = rx_h(__fmul_rn((float)U[i], h2));
        }
    }
}

#endif
)KERNEL";
