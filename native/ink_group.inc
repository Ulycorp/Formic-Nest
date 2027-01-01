// ink_group.inc -- session "vitesse 2" (docs/CRITERES_INKLING.md addendum D), phase 1a: experts grouped by expert.
// Included by ink_gpu.inc after ink_fast.inc. For a pass of T > 1 tokens (prefill, speculative verification) the F1X4 path
// reads one expert matrix per (token, expert) pair, so an expert shared by several tokens of the pass is read several
// times. Here a kernel builds on the device, after the top-k, the jobs "one expert x up to 8 of its tokens"; the products
// run through the unchanged multi-token unit fw_unit<T> (T = 1, 2, 4, 8 by size class; the T <= 8 FFMA path keeps the
// T = 1 accumulation order of every token, so every value is bit-identical to the per-pair path); the reductions read the
// partials of each pair through its (job, slot). Switch: bit 64 of ink_fast_bits (FORMIC_INK_GROUP), T > 1 only, F1X4
// placements (FV2 / hybrid / mixed keep the per-pair path).
// Phase 1b (same file): ink_fwp* = the T = 1 expert products with a cp.async pipeline (FORMIC_INK_FWP = 2 | 3 | 4 stages).

static const char* INK_GROUP_SRC = R"KERNEL(
// job table of one MoE visit: job j = expert job_e[j] x job_n[j] pairs (ascending pair index), size class c (tc = 1 << c
// slots, rows job_off[j] .. job_off[j] + tc - 1 of the grouped buffers); pair k -> (pair_job[k], pair_slot[k])
struct GrpT { int nj, np, nd, pad; int cls_n[4]; int cls_job[4][512]; int job_e[512], job_n[512], job_tc[512], job_off[512];
              int job_pair[512][8]; int pair_job[512], pair_slot[512]; };
// one thread (np <= 512 pairs, n_exp <= 512): deterministic grouping in pair order
extern "C" __global__ void ink_grp_build(const int* sel, int np, GrpT* gt, int* stats) {
    __shared__ int cur[512]; __shared__ int jn[512];
    if (threadIdx.x != 0) return;
    for (int e = 0; e < 512; e++) cur[e] = -1;
    int nj = 0, nd = 0;
    for (int k = 0; k < np; k++) {
        const int e = sel[k]; int j = cur[e];
        if (j < 0) nd++;
        if (j < 0 || jn[j] == 8) { j = nj++; gt->job_e[j] = e; jn[j] = 0; cur[e] = j; }
        const int s = jn[j]++;
        gt->job_pair[j][s] = k; gt->pair_job[k] = j; gt->pair_slot[k] = s;
    }
    int cn[4] = { 0, 0, 0, 0 }, off = 0;
    for (int j = 0; j < nj; j++) {
        const int n = jn[j], c = n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3, tc = 1 << c;
        gt->job_n[j] = n; gt->job_tc[j] = tc; gt->job_off[j] = off; off += tc; gt->cls_job[c][cn[c]++] = j;
    }
    for (int c = 0; c < 4; c++) gt->cls_n[c] = cn[c];
    gt->nj = nj; gt->np = np; gt->nd = nd;
    if (stats) { stats[0] += nj; stats[1] += np; stats[2] += nd; stats[3] += 1; }
}
// the w13 input of every pair (row k / KK of X) copied to its grouped row; grid np
extern "C" __global__ void ink_grp_gather(const GrpT* gt, const float* X, int ldx, int KK, float* Xg) {
    const int k = blockIdx.x, j = gt->pair_job[k], s = gt->pair_slot[k];
    const float* src = X + (size_t)(k / KK) * ldx; float* dst = Xg + (size_t)(gt->job_off[j] + s) * ldx;
    for (int i = threadIdx.x; i < ldx; i += blockDim.x) dst[i] = src[i];
}
// grouped products: X / Y rows and partials of job j start at its slot offset (partials: segmax x tc x m per job, the
// layout of fw_unit<tc>: P[(seg * tc + t) * m + row])
struct GrpP { const FXJob* tmpl; const GrpT* gt; const float* X; int ldx; float* P; int segmax; float* Y; int m, nunits; };
template <int TC>
__device__ __forceinline__ void fwg_body(const GrpP& p, int cls) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tot = p.gt->cls_n[cls] * p.nunits;
    int jc = -1; FXJob J;
    for (int g = blockIdx.x * 8 + warp; g < tot; g += gridDim.x * 8) {
        const int ji = g / p.nunits, u = g - ji * p.nunits;
        if (ji != jc) {
            const int j = p.gt->cls_job[cls][ji], off = p.gt->job_off[j];
            J = p.tmpl[p.gt->job_e[j]];
            J.X = p.X + (size_t)off * p.ldx; J.ldx = p.ldx; J.Y = p.Y + (size_t)off * p.m; J.ldy = p.m;
            J.P = p.P ? p.P + (size_t)off * p.segmax * p.m : 0; J.nunits = p.nunits; jc = ji;
        }
        fw_unit<TC, false>(J, u, lane, warp);
    }
}
extern "C" __global__ void __launch_bounds__(256, FW_MINB) ink_fwg1(GrpP p) { fwg_body<1>(p, 0); }
extern "C" __global__ void __launch_bounds__(256, FW_MINB) ink_fwg2(GrpP p) { fwg_body<2>(p, 1); }
extern "C" __global__ void __launch_bounds__(256, FW_MINB) ink_fwg4(GrpP p) { fwg_body<4>(p, 2); }
extern "C" __global__ void __launch_bounds__(256, FW_MINB) ink_fwg8(GrpP p) { fwg_body<8>(p, 3); }
// row i of pair k: the fx output, or the ordered reduction of its segment partials (= pair_row of the per-pair path)
__device__ __forceinline__ float grp_row(const GrpP& p, int k, int i) {
    const GrpT* gt = p.gt; const int j = gt->pair_job[k], s = gt->pair_slot[k], off = gt->job_off[j], tc = gt->job_tc[j];
    const int nseg = p.tmpl[gt->job_e[j]].nseg;
    if (nseg <= 1 || !p.P) return p.Y[(size_t)(off + s) * p.m + i];
    const float* P = p.P + (size_t)off * p.segmax * p.m; float v = P[(size_t)s * p.m + i];
    for (int q = 1; q < nseg; q++) v = __fadd_rn(v, P[((size_t)q * tc + s) * p.m + i]);
    return bf16r(v);
}
// w13 reduction + softcapped SwiGLU (= ink_red_act), the activation written to the grouped w2 input row of the pair
struct RedActGP { GrpP p; float* act; int I; float gcap, ucap; int flow; };
extern "C" __global__ void ink_red_act_g(RedActGP q) {
    const int k = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= q.I) return;
    const GrpT* gt = q.p.gt; const int j = gt->pair_job[k], s = gt->pair_slot[k];
    const float g = grp_row(q.p, k, i), u = grp_row(q.p, k, q.I + i);
    q.act[(size_t)(gt->job_off[j] + s) * q.I + i] = rr(__fmul_rn(__fmul_rn(softcap_(g, q.gcap), fm_sigmoidf(g)), softcap_(u, q.ucap)), q.flow);
}
// w2 reduction + combine in ascending expert order (= ink_red_comb); grid ((H + 255) / 256, T)
struct RedCombGP { GrpP p; const float* wt; const int* ord; int KK, H; float* out; int flow; };
extern "C" __global__ void ink_red_comb_g(RedCombGP q) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= q.H) return;
    float acc = 0.f;
    for (int r = 0; r < q.KK; r++) { const int s = q.ord[t * q.KK + r], k = t * q.KK + s; acc = __fadd_rn(acc, __fmul_rn(grp_row(q.p, k, i), q.wt[k])); }
    q.out[(size_t)t * q.H + i] = rr(acc, q.flow);
}
// ---- phase 1b: expert products at T = 1 with a per-warp cp.async pipeline (kernels ink_fwp2 / 3 / 4 = S stages).
// Same units (pair, 32-row tile, K segment) and same per-block decode / products / epilogue as fw_unit<1> (fw_dec,
// fw_dec_esc, fw_prod<1, false> are called unchanged, blocks in ascending order, same escape bookkeeping as its `one`)
// -> bit-identical. What changes: each warp streams the 1 152-byte pairs of its units (whole pairs, 16-byte cp.async)
// through an S-deep ring in shared memory, S pairs ahead, across unit boundaries, so many more loads are in flight.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cpa4(void* dst, const void* src) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
#else                                                      // RTX 20 and GTX 16: no cp.async, the same words by ordinary loads
__device__ __forceinline__ void cpa4(void* dst, const void* src) { *(u32*)dst = *(const u32*)src; }
__device__ __forceinline__ void cpa_commit() {}
template <int N> __device__ __forceinline__ void cpa_wait() {}
#endif
struct FwpCur { const u32* tb; int pp, pe; };              // producer cursor: tile base, next pair, end pair (exclusive)
__device__ __forceinline__ void fwp_unit_range(const MkP& p, int g, const u32*& tb, int& j0, int& j1) {
    const int k = g / p.nunits, u = g - k * p.nunits;
    const FXJob& T = p.tmpl[p.sel[k]];
    const int tile = u / T.nseg, seg = u - tile * T.nseg, nb = T.n / 8;
    j0 = seg * T.sbk; j1 = min(nb, j0 + T.sbk);
    tb = T.data + (size_t)tile * T.npairs * 9 * 32;
}
template <int S>
__device__ __forceinline__ void fwp_body(const MkP& p) {
    __shared__ __align__(16) u32 ring[8][S][9 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, GW = gridDim.x * 8, tot = p.npair * p.nunits;
    u32 (*rg)[9 * 32] = ring[warp];
    int pg = blockIdx.x * 8 + warp; FwpCur pc{ nullptr, 0, 0 };
    if (pg < tot) { int j0, j1; fwp_unit_range(p, pg, pc.tb, j0, j1); pc.pp = j0 >> 3; pc.pe = ((j1 - 1) >> 3) + 1; }
    int pslot = 0;
    auto produce = [&]() {                                   // one group per call (empty once every unit is issued)
        if (pg < tot) {
            const u32* src = pc.tb + (size_t)pc.pp * (9 * 32) + lane;    // each lane copies (and later reads) only its own 9 words
            u32* dst = rg[pslot] + lane;
            for (int w = 0; w < 9; w++) cpa4(dst + w * 32, src + w * 32);
            if (++pc.pp >= pc.pe) {
                pg += GW;
                if (pg < tot) { int j0, j1; fwp_unit_range(p, pg, pc.tb, j0, j1); pc.pp = j0 >> 3; pc.pe = ((j1 - 1) >> 3) + 1; }
            }
        }
        cpa_commit(); pslot = pslot + 1 == S ? 0 : pslot + 1;
    };
#pragma unroll
    for (int s = 0; s < S; s++) produce();
    int cslot = 0;
    float dacc[1][2][4];
    for (int g = blockIdx.x * 8 + warp; g < tot; g += GW) {
        const FXJob J = mk_job(p, g / p.nunits);
        const int u = g - (g / p.nunits) * p.nunits, nseg = J.nseg, tile = u / nseg, seg = u - tile * nseg, nb = J.n / 8;
        const int row = 32 * tile + lane; const bool active = row < J.m;
        const float hs = active ? J.hs[row] : 0.f;
        int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
        const int j0 = seg * J.sbk, j1 = min(nb, j0 + J.sbk);
        const float* xp = J.X + 8 * j0;
        float a0[1] = { 0.f }, a1[1] = { 0.f };
        bool esc = false;
        for (int pp = j0 >> 3; pp <= (j1 - 1) >> 3; pp++) {
            cpa_wait<S - 1>();
            u32 cw[9];
#pragma unroll
            for (int w = 0; w < 9; w++) cw[w] = rg[cslot][w * 32 + lane];
            cslot = cslot + 1 == S ? 0 : cslot + 1;
            const u32 meta = cw[8];
            const int b0 = max(j0, pp * 8), b1 = min(j1, pp * 8 + 8);
            for (int j = b0; j < b1; j++) {
                const int w = j & 7, h = w >> 2;
                if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
                const int c = (int)((meta >> (16 + w)) & 1u);
                u32 pk[4];
                if (!esc) fw_dec(cw[w], 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);
                else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8, c, hs, pk);
                fw_prod<1, false>(pk, xp, J.ldx, lane, warp, dacc, a0, a1); xp += 8;
            }
            produce();                                       // refill after the words of this slot have been used
        }
        if (active) {
            const float acc = __fadd_rn(a0[0], a1[0]);
            if (nseg == 1) J.Y[row] = bf16r(acc);
            else J.P[(size_t)seg * J.m + row] = acc;
        }
    }
    cpa_wait<0>();
}
extern "C" __global__ void __launch_bounds__(256) ink_fwp2(MkP p) { fwp_body<2>(p); }
extern "C" __global__ void __launch_bounds__(256) ink_fwp3(MkP p) { fwp_body<3>(p); }
extern "C" __global__ void __launch_bounds__(256) ink_fwp4(MkP p) { fwp_body<4>(p); }
)KERNEL";

// host mirrors (layouts of the kernel structs)
struct GrpTH { int nj, np, nd, pad; int cls_n[4]; int cls_job[4][512]; int job_e[512], job_n[512], job_tc[512], job_off[512];
               int job_pair[512][8]; int pair_job[512], pair_slot[512]; };
struct GrpPH { CUdeviceptr tmpl, gt, X; int ldx; CUdeviceptr P; int segmax; CUdeviceptr Y; int m, nunits; };
struct RedActGPH { GrpPH p; CUdeviceptr act; int I; float gcap, ucap; int flow; };
struct RedCombGPH { GrpPH p; CUdeviceptr wt, ord; int KK, H; CUdeviceptr out; int flow; };
