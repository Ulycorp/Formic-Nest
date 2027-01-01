// fx4s_kernels.inc -- GPU products of the F4S view (fx4s.inc); included by cuda_backend.inc
// kernels: compiled with the main module after FV2_KERNEL_SRC
static const char* FS_KERNEL_SRC = R"KERNEL(
// ===================================================================================== F4S view (fx4s.inc), kernel "fs": 4 bits per weight
// The nibble q of a weight becomes the float 16 + q by placing it in the mantissa (2 integer operations, no conversion):
// sum of U x = 2 * sum (16 + q) x - sum over the blocks of (48 - c) X_b, X_b = sum of the 8 activations of the block; then y =
// bf16(hs * sum). The escaped blocks are counted U = -16 by this loop and corrected afterwards from their records.
template <int T>
__device__ __forceinline__ void fs_unit(const FXJob& J, const int u, const int lane, const int warp) {
    __shared__ float s_xb[8][T][32]; __shared__ u32 s_ix[8][4][32];
    const int nseg = J.nseg, sbk = J.sbk, tile = u / nseg, seg = u - tile * nseg, row = 32 * tile + lane, npr = sbk >> 3, ldx = J.ldx;
    const u32 eb = __ldg(J.excb + u); const float hs = __ldg(J.hs + row); const float* xp = J.X + 8 * seg * sbk;
    const u32* pb = J.data + ((size_t)tile * J.npairs + seg * npr) * 256 + lane;
    u32 nx[8];
#pragma unroll
    for (int w = 0; w < 8; w++) nx[w] = __ldg(pb + w * 32);
    if (lane < sbk) {
        float4 xa[T], xc[T];
#pragma unroll
        for (int t = 0; t < T; t++) { xa[t] = __ldg((const float4*)(xp + (size_t)t * ldx + 8 * lane)); xc[t] = __ldg((const float4*)(xp + (size_t)t * ldx + 8 * lane + 4)); }
#pragma unroll
        for (int t = 0; t < T; t++) s_xb[warp][t][lane] = __fadd_rn(__fadd_rn(__fadd_rn(xa[t].x, xa[t].y), __fadd_rn(xa[t].z, xa[t].w)), __fadd_rn(__fadd_rn(xc[t].x, xc[t].y), __fadd_rn(xc[t].z, xc[t].w)));
    }
    __syncwarp();
    float a0[T], a1[T], ab[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; ab[t] = 0.f; }
    const float* xq = xp;
    for (int p = 0; p < npr; p++) {
        u32 cw[8];
#pragma unroll
        for (int w = 0; w < 8; w++) cw[w] = nx[w];
        pb += 256;
        if (p + 1 < npr)
#pragma unroll
            for (int w = 0; w < 8; w++) nx[w] = __ldg(pb + w * 32);
#pragma unroll
        for (int b = 0; b < 8; b++, xq += 8) {
            u32 N = cw[b]; const float kc = (N & 0x10000000u) ? -47.f : -48.f;
            N = (N & 0xefffffffu) | (((N & 0x01111111u) * 0x11111111u) & 0x10000000u);
            float f[8];
#pragma unroll
            for (int i = 0; i < 8; i++) f[i] = __uint_as_float(((i < 5 ? N << (19 - 4 * i) : N >> (4 * i - 19)) & 0x00780000u) | 0x41800000u);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4 xa = __ldg((const float4*)(xq + (size_t)t * ldx)), xc = __ldg((const float4*)(xq + (size_t)t * ldx + 4));
                a0[t] = __fmaf_rn(f[0], xa.x, a0[t]); a1[t] = __fmaf_rn(f[1], xa.y, a1[t]); a0[t] = __fmaf_rn(f[2], xa.z, a0[t]); a1[t] = __fmaf_rn(f[3], xa.w, a1[t]);
                a0[t] = __fmaf_rn(f[4], xc.x, a0[t]); a1[t] = __fmaf_rn(f[5], xc.y, a1[t]); a0[t] = __fmaf_rn(f[6], xc.z, a0[t]); a1[t] = __fmaf_rn(f[7], xc.w, a1[t]);
                ab[t] = __fmaf_rn(kc, s_xb[warp][t][8 * p + b], ab[t]);
            }
        }
    }
    const int nr = (int)(eb >> 24);
    if (nr) {                                                // record k: its index is given to its row by lane k
        const u32 first = eb & 0xffffffu, last = __ldg(J.excb + u + 1) & 0xffffffu;
        for (int rb = 0; rb < nr; rb += 4) {
            const int nz = min(4, nr - rb);
            for (int r = 0; r < nz; r++) s_ix[warp][r][lane] = 0xffffffffu;
            __syncwarp();
            for (u32 at = first + lane; at < last; at += 32) { const u32 mt = __ldg((const u16*)J.exc + at); const int r = (int)(mt >> 10) - rb; if (r >= 0 && r < 4) s_ix[warp][r][mt & 31u] = (at << 5) | ((mt >> 5) & 31u); }
            __syncwarp();
            for (int r = 0; r < nz; r++) {
                const u32 ix = s_ix[warp][r][lane]; if (ix == 0xffffffffu) continue;
                const uint2 rc = __ldg((const uint2*)(J.exc + J.pad1) + (ix >> 5)); const float* xb = xp + 8 * (ix & 31u); float f[8];
#pragma unroll
                for (int i = 0; i < 8; i++) f[i] = (float)((int)(signed char)((i < 4 ? rc.x >> (8 * i) : rc.y >> (8 * i - 32)) & 255u) + 16);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const float4 xa = __ldg((const float4*)(xb + (size_t)t * ldx)), xc = __ldg((const float4*)(xb + (size_t)t * ldx + 4));
                    const float s0 = __fmaf_rn(f[3], xa.w, __fmaf_rn(f[2], xa.z, __fmaf_rn(f[1], xa.y, __fmul_rn(f[0], xa.x)))), s1 = __fmaf_rn(f[7], xc.w, __fmaf_rn(f[6], xc.z, __fmaf_rn(f[5], xc.y, __fmul_rn(f[4], xc.x))));
                    ab[t] = __fadd_rn(ab[t], __fadd_rn(s0, s1));
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float s = __fmaf_rn(2.f, __fadd_rn(a0[t], a1[t]), ab[t]);
        if (row >= J.m) continue;                            // padding rows of the last tile
        if (nseg > 1) J.P[((size_t)seg * T + t) * J.m + row] = __fmul_rn(s, hs);
        else J.Y[(size_t)t * J.ldy + row] = bf16r(__fmul_rn(s, hs));
    }
}
template <int T>
__device__ __forceinline__ void fs_body(const FXLaunch& Ls) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5; int tot = 0;
    for (int k = 0; k < Ls.njobs; k++) tot += Ls.job[k].nunits;
    for (int g = blockIdx.x * 8 + warp; g < tot; g += gridDim.x * 8) {
        int j = 0, u = g; while (u >= Ls.job[j].nunits) { u -= Ls.job[j].nunits; j++; }
        fs_unit<T>(Ls.job[j], u, lane, warp);
    }
}
#define KFS(T) extern "C" __global__ void __launch_bounds__(256) fs_t##T(const FXLaunch L) { fs_body<T>(L); }
KFS(1) KFS(2) KFS(3) KFS(4) KFS(5) KFS(6) KFS(7) KFS(8)
)KERNEL";
