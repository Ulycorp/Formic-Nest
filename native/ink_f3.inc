// ink_f3.inc -- GPU products of the F3 view (fx3.inc) for the routed experts of Inkling. Included by ink_gpu.inc.
// Same units (32-row tile x K segment), same products (fw_prod: a0 even / a1 odd coordinates, FMA in column order) and same epilogue
// as fw_unit, on the same weights bf16(f32(U) * half_step): the results are bit-identical to F1X4 and FV2.
// The decoding does no conversion: the 16 possible weights of a row are bf16 values kept in 8 registers (low and high bytes, per
// coset); the 3-bit codes are the byte selectors of prmt. The rare escaped blocks of a unit are decoded together beforehand (one
// record per lane) into shared memory, where the lane that owns one finds its 4 packed pairs.
static const char* INK_F3_SRC = R"KERNEL(
typedef unsigned short u16;
__shared__ __align__(16) u32 s_f3e[8][64][4];
__device__ __forceinline__ u32 f3_prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
// records [k0 + 0 .. 31] of the unit (record lane, word at rec + k): lane k decodes record k0 + k with the half step of its row
__device__ __forceinline__ void f3_fill(const FXJob& J, const u32 first, const int nrec, const int k0, const int tile, const int lane, u32 (*sh)[4]) {
    if (k0 + lane >= nrec) return;
    const u32 at = first + k0 + lane; const int ln = (int)(__ldg((const u16*)J.exc + at) & 31u); u32 r = __ldg(J.exc + J.pad1 + at);
    const float hs = __ldg(J.hs + 32 * tile + ln); float uf[8];
    if ((r >> 16) != 0xffffu) {
        const int c = (int)((r >> 28) & 1u); r = (r & 0xefffffffu) | ((__popc(r & 0x01111111u) & 1u) << 28);
#pragma unroll
        for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)((r >> (4 * i)) & 15u) - 16 + c), hs);
    } else {
        const signed char* e = (const signed char*)(J.exc + (r & 0xffffu));
#pragma unroll
        for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn((int)e[i]), hs);
    }
    *(uint4*)sh[(k0 + lane) & 63] = make_uint4(fy_pk(uf[0], uf[1]), fy_pk(uf[2], uf[3]), fy_pk(uf[4], uf[5]), fy_pk(uf[6], uf[7]));
}
template <int T>
__device__ __forceinline__ void f3_unit(const FXJob& J, const int u, const int lane, const int warp) {
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx, tile = u / nseg, seg = u - tile * nseg, row = 32 * tile + lane;
    const u32 first = __ldg(J.excb + u) & 0xffffffu; const int nrec = (int)((__ldg(J.excb + u + 1) & 0xffffffu) - first);
    u32 (*sh)[4] = s_f3e[warp];
    if (nrec) { f3_fill(J, first, nrec, 0, tile, lane, sh); if (nrec > 32) f3_fill(J, first, nrec, 32, tile, lane, sh); __syncwarp(); }
    int ri = 0, ws = 0;                                              // records used; window of decoded records [ws, ws + 64)
    const u32 lt = (1u << lane) - 1u;
    // the 16 weights of the row: bf16 bits of U * hs for U = 1, 3, 5, 7; the even ones are exact doublings (exponent + 1 = + 0x80)
    u32 l00, l01, h00, h01, l10, l11, h10, h11;
    {
        const float hs = __ldg(J.hs + row);
        const u32 m1 = __float_as_uint(bf16r(hs)) >> 16, m3 = __float_as_uint(bf16r(__fmul_rn(3.f, hs))) >> 16,
                  m5 = __float_as_uint(bf16r(__fmul_rn(5.f, hs))) >> 16, m7 = __float_as_uint(bf16r(__fmul_rn(7.f, hs))) >> 16;
        const u32 m2 = m1 + 0x80u, m4 = m1 + 0x100u, m8 = m1 + 0x180u, m6 = m3 + 0x80u, S = 0x80008000u;
        u32 a = m8 | (m6 << 16) | S, b = m4 | (m2 << 16) | S; l00 = f3_prmt(a, b, 0x6420u); h00 = f3_prmt(a, b, 0x7531u);      // c = 0: U = -8 -6 -4 -2
        a = m2 << 16; b = m4 | (m6 << 16); l01 = f3_prmt(a, b, 0x6420u); h01 = f3_prmt(a, b, 0x7531u);                        //           0  2  4  6
        a = m7 | (m5 << 16) | S; b = m3 | (m1 << 16) | S; l10 = f3_prmt(a, b, 0x6420u); h10 = f3_prmt(a, b, 0x7531u);        // c = 1:     -7 -5 -3 -1
        a = m1 | (m3 << 16); b = m5 | (m7 << 16); l11 = f3_prmt(a, b, 0x6420u); h11 = f3_prmt(a, b, 0x7531u);                //            1  3  5  7
    }
    float dacc[1][2][4], a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk), p1 = j1 >> 3;
    const float* xp = J.X + 8 * j0;
    const u32* pb = J.data + ((size_t)tile * J.npairs + (j0 >> 3)) * (6 * 32) + lane;
    u32 nx[6];
#pragma unroll
    for (int w = 0; w < 6; w++) nx[w] = __ldg(pb + w * 32);
    for (int p = j0 >> 3; p < p1; p++) {
        u32 cw[6];
#pragma unroll
        for (int w = 0; w < 6; w++) cw[w] = nx[w];
        pb += 6 * 32;
        if (p + 1 < p1) {                                            // next pair requested before this one is computed
#pragma unroll
            for (int w = 0; w < 6; w++) nx[w] = __ldg(pb + w * 32);
        }
#pragma unroll
        for (int b = 0; b < 8; b++) {
            u32 N;
            if (b < 6) N = cw[b] & 0x77777777u;
            else { const int k = b == 6 ? 0 : 3; N = ((cw[k] >> 3) & 0x11111111u) | ((cw[k + 1] >> 2) & 0x22222222u) | ((cw[k + 2] >> 1) & 0x44444444u); }
            const bool es = N == 0u; const u32 em = __ballot_sync(0xffffffffu, es);
            const bool c = (N & 0x10000000u) != 0u;
            N = (N & 0xefffffffu) | ((__popc(N & 0x01111111u) << 28) & 0x10000000u);
            const u32 l0 = c ? l10 : l00, l1 = c ? l11 : l01, h0 = c ? h10 : h00, h1 = c ? h11 : h01, N2 = N >> 16;
            const u32 la = f3_prmt(l0, l1, N), ha = f3_prmt(h0, h1, N), lb = f3_prmt(l0, l1, N2), hb = f3_prmt(h0, h1, N2);
            u32 pk[4] = { f3_prmt(la, ha, 0x5140u), f3_prmt(la, ha, 0x7362u), f3_prmt(lb, hb, 0x5140u), f3_prmt(lb, hb, 0x7362u) };
            if (em) {
                if (es) { const uint4 q = *(const uint4*)sh[(ri + __popc(em & lt)) & 63]; pk[0] = q.x; pk[1] = q.y; pk[2] = q.z; pk[3] = q.w; }
                ri += __popc(em);
                if (ri >= ws + 32) { ws += 32; if (ws + 32 < nrec) { __syncwarp(); f3_fill(J, first, nrec, ws + 32, tile, lane, sh); __syncwarp(); } }
            }
            fw_prod<T, false>(pk, xp, ldx, lane, warp, dacc, a0, a1); xp += 8;
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float acc = __fadd_rn(a0[t], a1[t]);
        if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
        else J.P[((size_t)seg * T + t) * J.m + row] = acc;
    }
}
)KERNEL";
// kernels on the pair tables (after ink_gpu.inc / ink_group.inc): a template whose pad0 is not 3 belongs to an FV2 expert, skipped here
static const char* INK_F3K_SRC = R"KERNEL(
#ifndef F3_MINB
#define F3_MINB 1
#endif
extern "C" __global__ void __launch_bounds__(256, F3_MINB) ink_f3m(MkP p) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = p.npair * p.nunits;
    int kc = -1; FXJob J; J.pad0 = 0;
    for (int g = blockIdx.x * 8 + warp; g < tot; g += gridDim.x * 8) {
        const int k = g / p.nunits, u = g - k * p.nunits;
        if (k != kc) { J = mk_job(p, k); kc = k; }
        if (J.pad0 == 3) f3_unit<1>(J, u, lane, warp);
    }
}
// ---- products by tables of sums (kernel ink_f3t). The 6 bits of a pair of codes select U_a x_a + U_b x_b in a table of the block's
// shared memory, built once per (input, segment of 256 columns): one read and one addition for 2 weights instead of the decoding
// of 2 bf16 weights and 2 FMA. y = bf16(sum over the segments of hs * sum), so the weight is U * hs without the bf16 rounding of
// the exact kernels: the results differ from them by ~1e-3 of a bf16 step on average, and do not depend on the number of tokens of the pass.
#ifndef TB_WARPS
#define TB_WARPS 16
#endif
#ifndef TB_RD
#define TB_RD (TB_WARPS > 16 ? 1 : TB_WARPS > 8 ? 3 : 6)      // rounds of escaped blocks handled together (48 KB of shared memory in all)
#endif
#ifndef TB_ENT
#define TB_ENT 10240
#endif
__device__ __forceinline__ u32 tb_byte(u32 x, u32 sel) { u32 r; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(x), "r"(sel)); return r; }
// table of 16 columns (640 sums): [0] block 0, pairs 0 and 1; [128] block 0, pair 3; [256] block 1, pairs 0 and 1; [384] block 1, pair 3; [512] pairs 2
__device__ __forceinline__ float tb_entry(const float* x, const int e) {
    const int r = e >> 7, i = e & 127; const bool last = r == 1 || r == 3; const int hi = (i >> 3) & 1;
    if (last) {
        const float* b = x + 8 * (r >> 1); const float u0 = (float)(2 * (i & 7) - 8), u1 = (float)(2 * (((i >> 5) & 3) * 2 + hi) - 8);
        float v = __fmaf_rn(u1, b[7], __fmul_rn(u0, b[6]));
        if ((i >> 4) & 1) { float s = b[0];
#pragma unroll
            for (int k = 1; k < 8; k++) s = __fadd_rn(s, b[k]);
            v = __fadd_rn(v, s); }
        return v;
    }
    const float* b = r == 4 ? x + 8 * hi + 4 : x + 8 * (r >> 1) + 2 * hi;
    return __fmaf_rn((float)(2 * ((i >> 4) & 7) - 8), b[1], __fmul_rn((float)(2 * (i & 7) - 8), b[0]));
}
struct TbP { MkP p; int E, bps; };                        // E pairs share the same input; bps blocks per (input, segment)
extern "C" __global__ void __launch_bounds__(TB_WARPS * 32) ink_f3t(TbP q) {
    const MkP& p = q.p; const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
    const int cb = blockIdx.x / q.bps, sub = blockIdx.x - cb * q.bps, nsg = p.pstride / p.m, gr = cb / nsg, seg = cb - gr * nsg, ntile = p.m / 32;
    __shared__ __align__(16) float tb[TB_ENT]; __shared__ float xs[288]; __shared__ float s_c[TB_WARPS][TB_RD][32];
    const FXJob J0 = p.tmpl[p.sel[gr * q.E]]; const int nc = J0.sbk * 8, npr = J0.sbk >> 3;
    const float* X = p.X + (size_t)gr * p.ldx + seg * nc;
    ld_sh(X, xs, nc); __syncthreads();
    for (int e = tid; e < nc * 40; e += blockDim.x) { const int g = e / 640; tb[e] = tb_entry(xs + 16 * g, e - 640 * g); }
    __syncthreads();
    int kc = -1; FXJob J;
    const u32 K7 = 0x77777777u;
    for (int g = sub * TB_WARPS + warp; g < q.E * ntile; g += q.bps * TB_WARPS) {
        const int ke = g / ntile, tile = g - ke * ntile, k = gr * q.E + ke, row = 32 * tile + lane;
        if (k != kc) { J = p.tmpl[p.sel[k]]; kc = k; }
        if (J.pad0 != 3) continue;
        const u32* pb = J.data + ((size_t)tile * J.npairs + seg * npr) * (6 * 32) + lane; const u32 eb = __ldg(J.excb + tile * nsg + seg); const float hs = __ldg(J.hs + row);
        u32 nx[6];
#pragma unroll
        for (int w = 0; w < 6; w++) nx[w] = __ldg(pb + w * 32);
        float acc = 0.f; const float* t = tb;
        for (int pr = 0; pr < npr; pr++, t += 2560) {
            u32 cw[6];
#pragma unroll
            for (int w = 0; w < 6; w++) cw[w] = nx[w];
            pb += 6 * 32;
            if (pr + 1 < npr)
#pragma unroll
                for (int w = 0; w < 6; w++) nx[w] = __ldg(pb + w * 32);
#pragma unroll
            for (int b = 0; b < 8; b++) {
                u32 N;
                if (b < 6) N = cw[b] & K7;
                else { const int kk = b == 6 ? 0 : 3; N = ((cw[kk] >> 3) & 0x11111111u) | ((cw[kk + 1] >> 2) & 0x22222222u) | ((cw[kk + 2] >> 1) & 0x44444444u); }
                N |= ((N & 0x01111111u) * 0x88888888u) & 0x08000000u;          // low bit of q_7 = parity of the seven others
                const float* tt = t + 640 * (b >> 1); const int o = b & 1;
                const float s0 = tt[256 * o + tb_byte(N, 0x4440u)], s1 = tt[256 * o + 8 + tb_byte(N, 0x4441u)], s2 = tt[512 + 8 * o + tb_byte(N, 0x4442u)], s3 = tt[128 + 256 * o + tb_byte(N, 0x4443u)];
                acc = __fadd_rn(acc, __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3)));
            }
        }
        // escaped blocks: the main loop counted U = -8 for their 8 weights; record k is computed by lane k, given to its row
        const u32 first = eb & 0xffffffu; const int nr = (int)(eb >> 24);
        if (nr) {
            const u32 last = __ldg(J.excb + tile * nsg + seg + 1) & 0xffffffu; float (*sc)[32] = s_c[warp];
            for (int rb = 0; rb < nr; rb += TB_RD) {
                const int nz = min(TB_RD, nr - rb);
                for (int r = 0; r < nz; r++) sc[r][lane] = 0.f;
                __syncwarp();
                for (u32 at = first + lane; at < last; at += 32) {
                    const u32 mt = __ldg((const u16*)J.exc + at), rc = __ldg(J.exc + J.pad1 + at); const int r = (int)(mt >> 10) - rb;
                    if (r < 0 || r >= TB_RD) continue;
                    const float* xb = xs + 8 * ((mt >> 5) & 31u); float s = 0.f;
                    if ((rc >> 16) != 0xffffu) {
                        const int c = (int)((rc >> 28) & 1u); const u32 q4 = (rc & 0xefffffffu) | ((__popc(rc & 0x01111111u) & 1u) << 28);
#pragma unroll
                        for (int i = 0; i < 8; i++) s = __fmaf_rn((float)(2 * (int)((q4 >> (4 * i)) & 15u) - 8 + c), xb[i], s);
                    } else { const signed char* e = (const signed char*)(J.exc + (rc & 0xffffu));
#pragma unroll
                        for (int i = 0; i < 8; i++) s = __fmaf_rn((float)((int)e[i] + 8), xb[i], s); }
                    sc[r][mt & 31u] = s;
                }
                __syncwarp();
                for (int r = 0; r < nz; r++) acc = __fadd_rn(acc, sc[r][lane]);
            }
        }
        p.P[(size_t)k * p.pstride + (size_t)seg * p.m + row] = __fmul_rn(acc, hs);
    }
}
// the FV2 experts of the same visit (the least used ones, when not every expert fits in F3): kernel fk with the K segments of the
// resume index, partials at the same places. grid npair x bpj blocks; the blocks of an F3 pair leave at once
struct MkFSP { MkFP f; const FXJob* xt; float* P; int pstride; };
__device__ __forceinline__ void fks_tables(const FKJob& J) {
    u32* vt = s_vt;
#if FK_VT8
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) ((u8*)vt)[i] = (u8)(__ldg(J.vtab + i) & 255u);
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) { u32 e = __ldg(J.vtab + i); if ((e >> 20) == 0) vt[2048 + (i >> 12) * 256 + (e & 255u)] = ((e >> 8) & 4095u) | ((u32)(i & 4095) << 16); }
#else
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) vt[i] = __ldg(J.vtab + i);
#endif
    __syncthreads();
}
extern "C" __global__ void __launch_bounds__(256) ink_fks(MkFSP q, int* err) {
    const MkFP& p = q.f; const int k = blockIdx.x / p.bpj; if (k >= p.npair) return;
    const int e = p.sel[k]; if (q.xt[e].pad0 == 3) return;
    FKJob J = p.tmpl[e];
    J.X = p.X + (size_t)(p.xpair ? k : k / p.KK) * p.ldx; J.Y = p.Y + (size_t)k * p.m; J.P = q.P ? q.P + (size_t)k * q.pstride : 0;
    J.ldx = p.ldx; J.ldy = p.m; J.block0 = k * p.bpj; J.upw = p.upw; J.nunits = p.nunits;
    fks_tables(J); if (J.stride > 9) fk_body<1, true, false>(J, s_vt, err); else fk_body<1, false, false>(J, s_vt, err);     // stride 17: index with escapes
}
// experts grouped by expert (passes of T > 1 tokens), F3 and FV2 experts
template <int TC>
__device__ __forceinline__ void f3g_body(const GrpP& p, int cls) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = p.gt->cls_n[cls] * p.nunits;
    int jc = -1; FXJob J; J.pad0 = 0;
    for (int g = blockIdx.x * 8 + warp; g < tot; g += gridDim.x * 8) {
        const int ji = g / p.nunits, u = g - ji * p.nunits;
        if (ji != jc) {
            const int j = p.gt->cls_job[cls][ji], off = p.gt->job_off[j];
            J = p.tmpl[p.gt->job_e[j]];
            J.X = p.X + (size_t)off * p.ldx; J.ldx = p.ldx; J.Y = p.Y + (size_t)off * p.m; J.ldy = p.m;
            J.P = p.P ? p.P + (size_t)off * p.segmax * p.m : 0; J.nunits = p.nunits; jc = ji;
        }
        if (J.pad0 == 3) f3_unit<TC>(J, u, lane, warp);
    }
}
extern "C" __global__ void __launch_bounds__(256, F3_MINB) ink_f3g1(GrpP p) { f3g_body<1>(p, 0); }
extern "C" __global__ void __launch_bounds__(256, F3_MINB) ink_f3g2(GrpP p) { f3g_body<2>(p, 1); }
extern "C" __global__ void __launch_bounds__(256, F3_MINB) ink_f3g4(GrpP p) { f3g_body<4>(p, 2); }
extern "C" __global__ void __launch_bounds__(256, F3_MINB) ink_f3g8(GrpP p) { f3g_body<8>(p, 3); }
template <int TC>
__device__ __forceinline__ void fksg_body(const GrpP& p, const FKJob* tk, int bpj, int cls, int* err) {
    const int ji = blockIdx.x / bpj; if (ji >= p.gt->cls_n[cls]) return;
    const int j = p.gt->cls_job[cls][ji], e = p.gt->job_e[j], off = p.gt->job_off[j]; if (p.tmpl[e].pad0 == 3) return;
    FKJob J = tk[e];
    J.X = p.X + (size_t)off * p.ldx; J.ldx = p.ldx; J.Y = p.Y + (size_t)off * p.m; J.ldy = p.m; J.P = p.P ? p.P + (size_t)off * p.segmax * p.m : 0;
    J.block0 = ji * bpj; J.upw = 1; J.nunits = p.nunits;
    fks_tables(J); if (J.stride > 9) fk_body<TC, true, false>(J, s_vt, err); else fk_body<TC, false, false>(J, s_vt, err);
}
extern "C" __global__ void __launch_bounds__(256) ink_fksg1(GrpP p, const FKJob* tk, int bpj, int* err) { fksg_body<1>(p, tk, bpj, 0, err); }
extern "C" __global__ void __launch_bounds__(256) ink_fksg2(GrpP p, const FKJob* tk, int bpj, int* err) { fksg_body<2>(p, tk, bpj, 1, err); }
extern "C" __global__ void __launch_bounds__(256) ink_fksg4(GrpP p, const FKJob* tk, int bpj, int* err) { fksg_body<4>(p, tk, bpj, 2, err); }
extern "C" __global__ void __launch_bounds__(256) ink_fksg8(GrpP p, const FKJob* tk, int bpj, int* err) { fksg_body<8>(p, tk, bpj, 3, err); }
)KERNEL";
struct MkFPH { CUdeviceptr tmpl, sel; int npair, KK; CUdeviceptr X; int ldx, xpair; CUdeviceptr Y; int m, bpj, upw, nunits; CUdeviceptr jobs; };
struct MkFSPH { MkFPH f; CUdeviceptr xt, P; int pstride; };
struct TbPH { MkPH p; int E, bps; };
