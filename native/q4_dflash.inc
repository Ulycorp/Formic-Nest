// q4_dflash.inc -- Formic V2: the DFlash2 drafter on the GPU graph (12 December 2026).
//
// A small block-diffusion draft model (RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0: 5 Qwen3-style layers of 2048, 16 query /
// 2 key-value heads of 128, SwiGLU 6144, two-tap dynamic convolutions around each sublayer, sliding window 2048) proposes 7
// tokens at once. Reference: dflash/model.py of z-lab/dflash (MIT). It reads, for every position of the context, the input of
// the attention of layers 19, 23, 27, 31 and 35 of the model (the `mixed` of the attention hyper-connection, "attn_mix"),
// captured here during every pass (q4df_capture). The drafter only proposes: Formic keeps a draft only when it is the token the
// model itself draws (formic/q4/engine.py), so the output never depends on it. Its arithmetic is approximate (fp32 on bf16
// weights): exactness is not asked of a proposer.
//
// Per draft (q4df_draft): the keys / values of the context positions not seen yet (fc -> hidden_norm -> k / v projections of
// each layer, k_norm, rope) go to a ring of the last positions; then the block [anchor, mask x 7] at positions pos .. pos + 7
// goes through the 5 layers; the outputs of positions 1 .. 7 go through the final norm, the model's own lm_head and its
// top-k on the device; the selector's hidden projection is computed here, the selector's walk (codebooks) in Python.

static const char* Q4DF_KERNEL_SRC = R"KERNEL(
typedef unsigned short u16;
__device__ __forceinline__ float df_bf(u16 h) { return __uint_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ u16 df_tobf(float f) { unsigned u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (u16)(u >> 16); }
__device__ __forceinline__ float df_wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

// capture: rows [0, n) of src (H floats each) are the features of tap `tap` for positions pos[0] + t (ring of R positions)
struct DfCapP { const float* src; const int* pos; u16* feat; int n, H, taps, tap, R; };
extern "C" __global__ void __launch_bounds__(256) df_cap(DfCapP p) {
    const int t = blockIdx.x; if (t >= p.n) return;
    const int pos = p.pos[0] + t; const size_t base = ((size_t)(pos % p.R) * p.taps + p.tap) * p.H;
    for (int i = threadIdx.x; i < p.H; i += blockDim.x) p.feat[base + i] = df_tobf(p.src[(size_t)t * p.H + i]);
}
// features of positions lo .. lo + n - 1 -> rows of fp32 [n x taps * H]
struct DfGatP { const u16* feat; float* out; int lo, n, W, R; };
extern "C" __global__ void __launch_bounds__(256) df_gat(DfGatP p) {
    const int t = blockIdx.x; const u16* s = p.feat + (size_t)((p.lo + t) % p.R) * p.W;
    for (int i = threadIdx.x; i < p.W; i += blockDim.x) p.out[(size_t)t * p.W + i] = df_bf(s[i]);
}
// Y[t][o] (+)= sum_i X[t][i] W[o][i] for t < n <= 8: one warp per 4 output rows (the inputs it loads serve the 4 rows), 8 bf16
// weights per lane and row at each step (I % 256 == 0)
struct DfMvP { const u16* W; const float* X; float* Y; int O, I, n, ldx, ldy, acc; };
#ifndef DF_MR
#define DF_MR 4
#endif
extern "C" __global__ void __launch_bounds__(256) df_mv(DfMvP p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, o0 = (blockIdx.x * 8 + warp) * DF_MR;
    if (o0 >= p.O) return;
    float a[DF_MR][8];
#pragma unroll
    for (int r = 0; r < DF_MR; r++)
#pragma unroll
        for (int t = 0; t < 8; t++) a[r][t] = 0.f;
    for (int i = lane * 8; i < p.I; i += 256) {
        float w[DF_MR][8];
#pragma unroll
        for (int r = 0; r < DF_MR; r++) {
            uint4 q = make_uint4(0u, 0u, 0u, 0u);
            if (o0 + r < p.O) q = *(const uint4*)(p.W + (size_t)(o0 + r) * p.I + i);
            w[r][0] = __uint_as_float(q.x << 16); w[r][1] = __uint_as_float(q.x & 0xffff0000u); w[r][2] = __uint_as_float(q.y << 16); w[r][3] = __uint_as_float(q.y & 0xffff0000u);
            w[r][4] = __uint_as_float(q.z << 16); w[r][5] = __uint_as_float(q.z & 0xffff0000u); w[r][6] = __uint_as_float(q.w << 16); w[r][7] = __uint_as_float(q.w & 0xffff0000u);
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= p.n) break;
            const float4 xa = *(const float4*)(p.X + (size_t)t * p.ldx + i), xb = *(const float4*)(p.X + (size_t)t * p.ldx + i + 4);
#pragma unroll
            for (int r = 0; r < DF_MR; r++)
                a[r][t] += w[r][0] * xa.x + w[r][1] * xa.y + w[r][2] * xa.z + w[r][3] * xa.w + w[r][4] * xb.x + w[r][5] * xb.y + w[r][6] * xb.z + w[r][7] * xb.w;
        }
    }
#pragma unroll
    for (int r = 0; r < DF_MR; r++)
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= p.n) break;
            const float s = df_wsum(a[r][t]);
            if (lane == 0 && o0 + r < p.O) { float* y = p.Y + (size_t)t * p.ldy + o0 + r; *y = p.acc ? *y + s : s; }
        }
}
// the same on the Tensor Cores (sm_80 and later): mma m16n8k16 bf16 -> fp32, 16 output rows (A = W) x the 8 rows of X (B, packed
// to bf16 on the fly). A block of 4 warps per 16 output rows, each warp a quarter of I; the quarters are added in shared
// memory. The weights are read once, 32 bytes per row and step: the products are bandwidth-bound, as they should be.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned df_pk(float a, float b) {
    unsigned r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r;
}
extern "C" __global__ void __launch_bounds__(128) df_mvt(DfMvP p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, o0 = blockIdx.x * 16;
    const int ks = p.I / 4, k0 = warp * ks, k1 = k0 + ks;
    const int ra = min(o0 + g, p.O - 1), rb = min(o0 + g + 8, p.O - 1);
    const u16* wa = p.W + (size_t)ra * p.I; const u16* wb = p.W + (size_t)rb * p.I;
    const bool xn = g < p.n; const float* x = p.X + (size_t)(xn ? g : 0) * p.ldx;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    for (int k = k0; k < k1; k += 64) {                      // 4 steps of 16 per iteration: their 16 loads are all in flight together
        unsigned A[4][4], B[4][2];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const int ka = k + 16 * s + q * 2;
            A[s][0] = __ldg((const unsigned*)(wa + ka)); A[s][1] = __ldg((const unsigned*)(wb + ka)); A[s][2] = __ldg((const unsigned*)(wa + ka + 8)); A[s][3] = __ldg((const unsigned*)(wb + ka + 8));
            B[s][0] = 0u; B[s][1] = 0u;
            if (xn) { const float2 x0 = *(const float2*)(x + ka), x1 = *(const float2*)(x + ka + 8); B[s][0] = df_pk(x0.x, x0.y); B[s][1] = df_pk(x1.x, x1.y); }
        }
#pragma unroll
        for (int s = 0; s < 4; s++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(A[s][0]), "r"(A[s][1]), "r"(A[s][2]), "r"(A[s][3]), "r"(B[s][0]), "r"(B[s][1]));
    }
    __shared__ float red[4][32][4];
    red[warp][lane][0] = c0; red[warp][lane][1] = c1; red[warp][lane][2] = c2; red[warp][lane][3] = c3;
    __syncthreads();
    if (warp == 0) {
        float s[4];
#pragma unroll
        for (int e = 0; e < 4; e++) s[e] = red[0][lane][e] + red[1][lane][e] + red[2][lane][e] + red[3][lane][e];
        // c0, c1: row g, tokens 2q, 2q + 1; c2, c3: row g + 8, the same tokens
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int row = o0 + g + (e >> 1) * 8, tok = 2 * q + (e & 1);
            if (row < p.O && tok < p.n) { float* y = p.Y + (size_t)tok * p.ldy + row; *y = p.acc ? *y + s[e] : s[e]; }
        }
    }
}
#endif
// RMS norm of rows of D values (Qwen3RMSNorm: w * x / rms): row r of X at r * D
struct DfNormP { const float* X; const u16* w; float* Y; int D; float eps; };
extern "C" __global__ void __launch_bounds__(128) df_norm(DfNormP p) {
    const float* x = p.X + (size_t)blockIdx.x * p.D; float* y = p.Y + (size_t)blockIdx.x * p.D;
    __shared__ float red[4]; float s = 0.f;
    for (int i = threadIdx.x; i < p.D; i += blockDim.x) s += x[i] * x[i];
    s = df_wsum(s); if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s; __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)p.D + p.eps);
    for (int i = threadIdx.x; i < p.D; i += blockDim.x) y[i] = df_bf(p.w[i]) * (x[i] * r);
}
// neox rope over the whole head (hd = 2 * half): rows [rows x heads x hd], row r at position pos0 + r
struct DfRopeP { float* X; int heads, hd, pos0; float lt; };
extern "C" __global__ void __launch_bounds__(64) df_rope(DfRopeP p) {
    const int r = blockIdx.x / p.heads, half = p.hd / 2, i = threadIdx.x; if (i >= half) return;
    float* x = p.X + (size_t)blockIdx.x * p.hd;
    const float f = (float)(p.pos0 + r) * expf(-(2.f * (float)i / (float)p.hd) * p.lt); float s, c; sincosf(f, &s, &c);
    const float x1 = x[i], x2 = x[i + half]; x[i] = x1 * c - x2 * s; x[i + half] = x2 * c + x1 * s;
}
// keys / values of n context rows -> the ring of layer l: kc / vc [R][nkv * hd] bf16 per layer
struct DfKvP { const float* K; const float* V; u16* kc; u16* vc; int pos0, R, D; };
extern "C" __global__ void __launch_bounds__(256) df_kv(DfKvP p) {
    const size_t slot = (size_t)((p.pos0 + blockIdx.x) % p.R) * p.D;
    for (int i = threadIdx.x; i < p.D; i += blockDim.x) { p.kc[slot + i] = df_tobf(p.K[(size_t)blockIdx.x * p.D + i]); p.vc[slot + i] = df_tobf(p.V[(size_t)blockIdx.x * p.D + i]); }
}
// attention of the 8 block rows (positions p0 + t): keys of the context ring [lo_t, p0) then of the block rows [0, t]
// (causal), lo_t = max(lo, p0 + t - win + 1). One block of 8 warps per (row, head), hd = 128: a warp takes one key at a time,
// each lane 4 of its values (coalesced), for the scores and then for the weighted values; the 8 warps' partial sums are added.
struct DfAttP { const float* Q; const u16* kc; const u16* vc; const float* Kb; const float* Vb; float* O; int p0, lo, win, R, nh, nkv, hd; float scale; };
__device__ __forceinline__ void df_ld4(const u16* p, float* v) { const uint2 u = *(const uint2*)p; v[0] = __uint_as_float(u.x << 16); v[1] = __uint_as_float(u.x & 0xffff0000u); v[2] = __uint_as_float(u.y << 16); v[3] = __uint_as_float(u.y & 0xffff0000u); }
extern "C" __global__ void __launch_bounds__(256) df_att(DfAttP p) {
    const int t = blockIdx.x, h = blockIdx.y, kh = h / (p.nh / p.nkv), D = p.nkv * 128, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float sc[2304]; __shared__ float red[8][128]; __shared__ float wm[8], ws[8];
    const float* qp = p.Q + ((size_t)t * p.nh + h) * 128 + lane * 4; const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
    const int lo = max(p.lo, p.p0 + t - p.win + 1), nc = max(0, p.p0 - lo), nk = nc + t + 1;
    float mx = -1e30f;
    for (int k = warp; k < nk; k += 8) {
        float v[4];
        if (k < nc) df_ld4(p.kc + (size_t)((lo + k) % p.R) * D + (size_t)kh * 128 + lane * 4, v);
        else { const float* kp = p.Kb + (size_t)(k - nc) * D + (size_t)kh * 128 + lane * 4; v[0] = kp[0]; v[1] = kp[1]; v[2] = kp[2]; v[3] = kp[3]; }
        const float s = df_wsum(q0 * v[0] + q1 * v[1] + q2 * v[2] + q3 * v[3]) * p.scale;
        if (lane == 0) sc[k] = s;
        mx = fmaxf(mx, s);
    }
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    float m = wm[0]; for (int w = 1; w < 8; w++) m = fmaxf(m, wm[w]);
    float sum = 0.f;
    for (int k = threadIdx.x; k < nk; k += blockDim.x) { const float e = __expf(sc[k] - m); sc[k] = e; sum += e; }
    sum = df_wsum(sum); if (lane == 0) ws[warp] = sum;
    __syncthreads();
    float tot = 0.f; for (int w = 0; w < 8; w++) tot += ws[w];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = warp; k < nk; k += 8) {
        float v[4]; const float w = sc[k];
        if (k < nc) df_ld4(p.vc + (size_t)((lo + k) % p.R) * D + (size_t)kh * 128 + lane * 4, v);
        else { const float* vp = p.Vb + (size_t)(k - nc) * D + (size_t)kh * 128 + lane * 4; v[0] = vp[0]; v[1] = vp[1]; v[2] = vp[2]; v[3] = vp[3]; }
        a0 += w * v[0]; a1 += w * v[1]; a2 += w * v[2]; a3 += w * v[3];
    }
    red[warp][lane * 4] = a0; red[warp][lane * 4 + 1] = a1; red[warp][lane * 4 + 2] = a2; red[warp][lane * 4 + 3] = a3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float s = 0.f; for (int w = 0; w < 8; w++) s += red[w][threadIdx.x];
        p.O[((size_t)t * p.nh + h) * 128 + threadIdx.x] = s / tot;
    }
}
// two-tap grouped dynamic causal convolution of the n block rows: Y[t][c] = sum_{o < 2, o <= t} (base[which][o][c] +
// dyn[t][which][o][c / gs]) * X[t - o][c]; dyn rows: [2 (prepare / finish)][2 (taps)][H / gs]
struct DfConvP { const float* X; const float* dyn; const u16* base; float* Y; int n, H, gs, which; };
extern "C" __global__ void __launch_bounds__(256) df_conv(DfConvP p) {
    const int t = blockIdx.x, G = p.H / p.gs;
    for (int c = threadIdx.x; c < p.H; c += blockDim.x) {
        float y = 0.f;
        for (int o = 0; o < 2 && o <= t; o++) {
            const float x = p.X[(size_t)(t - o) * p.H + c];
            y += df_bf(p.base[((size_t)p.which * 2 + o) * p.H + c]) * x;
            y += p.dyn[(size_t)t * 4 * G + ((size_t)p.which * 2 + o) * G + c / p.gs] * x;
        }
        p.Y[(size_t)t * p.H + c] = y;
    }
}
// elementwise: mode 0: Y = silu(A) * B; mode 1: Y += A
struct DfEwP { const float* A; const float* B; float* Y; int n, mode; };
extern "C" __global__ void __launch_bounds__(256) df_ew(DfEwP p) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        if (p.mode == 0) { const float a = p.A[i]; p.Y[i] = a / (1.f + expf(-a)) * p.B[i]; }
        else p.Y[i] += p.A[i];
    }
}
)KERNEL";

// tensors of the drafter, in the order Python passes them (formic/q4/dflash.py, TENSORS): global, then 15 per layer
enum { DF_FC = 0, DF_HNORM, DF_NORM, DF_SELH, DF_G };
enum { DL_Q = 0, DL_K, DL_V, DL_O, DL_QN, DL_KN, DL_IN, DL_POST, DL_GATE, DL_UP, DL_DOWN, DL_ABASE, DL_APROJ, DL_MBASE, DL_MPROJ, DL_N };
struct Q4Df {
    int mr = 4;                                      // output rows per warp of df_mv (DF_MR)
    CUmodule mod = nullptr; CUfunction f_mvt = nullptr, f_cap = nullptr, f_gat = nullptr, f_mv = nullptr, f_norm = nullptr, f_rope = nullptr, f_kv = nullptr, f_att = nullptr, f_conv = nullptr, f_ew = nullptr;
    int H = 2048, L = 5, nh = 16, nkv = 2, hd = 128, I = 6144, rank = 256, gs = 16, taps = 5, win = 2048, mask = 0, R = 2048 + 512; float eps = 1e-6f, lt = 0.f;
    std::vector<int> tap_layer;                      // layers of the model whose attention input is read
    std::vector<CUdeviceptr> w;                      // DF_G + DL_N * L tensors (bf16)
    std::vector<CUdeviceptr> allocs;
    // scratch of one draft (the drafts of the states of a model are made one at a time)
    CUdeviceptr X = 0, H1 = 0, H2 = 0, Q = 0, Kb = 0, Vb = 0, AO = 0, O = 0, DYN = 0, GA = 0, UP = 0, ACT = 0, YN = 0, HP = 0, FE = 0, TH = 0, KC = 0, VC = 0;
    CUdeviceptr LG = 0, LP = 0;                      // logits of the drafted rows on the Tensor-Core head (16 rows), its segment partials
    float* hp_h = nullptr; float* emb_h = nullptr;
    static const int CB = 64;                        // context rows per step of the key / value update
};
static CUdeviceptr q4df_w(const Q4Df& D, int layer, int k) { return D.w[layer < 0 ? k : DF_G + layer * DL_N + k]; }

static bool q4df_launch(Q4Model& m, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void* prm, const char* lab) {
    GpuBackend& G = *m.gpu; void* args[] = { prm }; Q4PScope ps(G, *m.qg, lab);
    if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, FM_SCOMP(G), args), lab)) { set_err(G.err); return false; }
    G.n_launch++; return true;
}
struct DfMvPH { q4p W, X, Y; int32_t O, I, n, ldx, ldy, acc; };
// Y (+)= X W^T for n rows (any n: groups of 8)
static bool q4df_mv(Q4Model& m, CUdeviceptr W, int O, int I, CUdeviceptr X, int ldx, CUdeviceptr Y, int ldy, int n, bool acc) {
    Q4Df& D = *m.qg->df; const bool tc = D.f_mvt && I % 256 == 0;
    for (int r = 0; r < n; r += 8) {
        DfMvPH p{ W, X + (q4p)((size_t)r * ldx * 4), Y + (q4p)((size_t)r * ldy * 4), O, I, std::min(8, n - r), ldx, ldy, acc ? 1 : 0 };
        if (tc) { if (!q4df_launch(m, D.f_mvt, (unsigned)((O + 15) / 16), 1, 128, &p, "df_mv")) return false; }
        else if (!q4df_launch(m, D.f_mv, (unsigned)((O + 8 * D.mr - 1) / (8 * D.mr)), 1, 256, &p, "df_mv")) return false;
    }
    return true;
}
struct DfNormPH { q4p X, w, Y; int32_t D; float eps; };
static bool q4df_norm(Q4Model& m, CUdeviceptr X, CUdeviceptr w, CUdeviceptr Y, int rows, int dim) {
    Q4Df& D = *m.qg->df; DfNormPH p{ X, w, Y, dim, D.eps }; return q4df_launch(m, D.f_norm, (unsigned)rows, 1, 128, &p, "df_norm");
}
struct DfRopePH { q4p X; int32_t heads, hd, pos0; float lt; };
static bool q4df_rope(Q4Model& m, CUdeviceptr X, int rows, int heads, int pos0) {
    Q4Df& D = *m.qg->df; DfRopePH p{ X, heads, D.hd, pos0, D.lt }; return q4df_launch(m, D.f_rope, (unsigned)(rows * heads), 1, 64, &p, "df_rope");
}
struct DfEwPH { q4p A, B, Y; int32_t n, mode; };
static bool q4df_ew(Q4Model& m, CUdeviceptr A, CUdeviceptr B, CUdeviceptr Y, int n, int mode) {
    Q4Df& D = *m.qg->df; DfEwPH p{ A, B, Y, n, mode }; return q4df_launch(m, D.f_ew, (unsigned)std::min(1024, (n + 255) / 256), 1, 256, &p, "df_ew");
}
struct DfConvPH { q4p X, dyn, base, Y; int32_t n, H, gs, which; };
static bool q4df_conv(Q4Model& m, CUdeviceptr X, CUdeviceptr dyn, CUdeviceptr base, CUdeviceptr Y, int n, int which) {
    Q4Df& D = *m.qg->df; DfConvPH p{ X, dyn, base, Y, n, D.H, D.gs, which }; return q4df_launch(m, D.f_conv, (unsigned)n, 1, 256, &p, "df_conv");
}

// the features of the tapped layers, during a pass: rows [0, n) of src at the positions pos[0] + t (pos: a device int, the
// first value of the pass inputs). Called while a pass is enqueued (possibly captured in a graph).
struct DfCapPH { q4p src, pos, feat; int32_t n, H, taps, tap, R; };
static bool q4df_capture(Q4Model& m, Q4GState& g, int layer, CUdeviceptr src, int n, CUdeviceptr pos) {
    Q4Gpu& K = *m.qg; if (!K.df || layer < 0 || layer >= (int)K.df_tap.size() || K.df_tap[layer] < 0 || !g.df_feat) return true;
    Q4Df& D = *K.df; DfCapPH p{ src, pos, g.df_feat, n, D.H, D.taps, K.df_tap[layer], D.R };
    return q4df_launch(m, D.f_cap, (unsigned)n, 1, 256, &p, "df_cap");
}
// per-state buffers of the drafter: the features ring and the key / value rings of the 5 layers (allocated before a pass is
// captured: q4_gstate_ready)
static bool q4df_state_alloc(Q4Model& m, Q4State& S) {
    Q4Gpu& K = *m.qg; Q4GState& g = *S.g; GpuBackend& G = *m.gpu; if (!K.df || g.df_feat) return true;
    Q4Df& D = *K.df; const size_t D2 = (size_t)D.nkv * D.hd;
    if (!q4_galloc(G, g.allocs, g.df_feat, (size_t)D.R * D.taps * D.H * 2, &g.dev_bytes) || !q4_galloc(G, g.allocs, g.df_kc, (size_t)D.L * D.R * D2 * 2, &g.dev_bytes)
        || !q4_galloc(G, g.allocs, g.df_vc, (size_t)D.L * D.R * D2 * 2, &g.dev_bytes)) return false;
    g.df_done = g.df_from = S.pos;
    return true;
}

// the model's lm_head on the drafted rows (YN, padded to 16 rows) and their top-kk. On the Tensor Cores where the card has
// them (one decode of the head for the 16 rows; the drafter only proposes: the order of the fp32 sums does not matter), else
// the head of the passes.
static bool q4_topk_rows(Q4Model& m, Q4GState& g, CUdeviceptr L, int n, int Kk) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const int V = m.c.vocab, nb = 8192 / Q4_TOPK_MAX;
    TopkPH a{ L, V, V, Kk, nb, g.TCV, g.TCI, g.TKV, g.TKI }; void* args[] = { &a };
    if (!G.check(G.launch(K.f_topk[0], (unsigned)n, nb, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_topk_a") || !G.check(G.launch(K.f_topk[1], (unsigned)n, 1, 1, 1024, 1, 1, 0, FM_SCOMP(G), args), "q4_topk_b")
        || !G.check(G.api.cuMemcpyDtoHAsync(g.tkv_h, g.TKV, (size_t)n * Kk * 4, FM_SCOMP(G)), "top-k download") || !G.check(G.api.cuMemcpyDtoHAsync(g.tki_h, g.TKI, (size_t)n * Kk * 4, FM_SCOMP(G)), "top-k download")) { set_err(G.err); return false; }
    G.n_launch += 2; return true;
}
static bool q4df_head(Q4Model& m, Q4GState& g, int n, int kk) {
    Q4Gpu& K = *m.qg; Q4Df& D = *K.df;
    if (!D.LG || !(m.gpu->cc_major >= 8 && K.f_widec[0][0] && K.f_widec[1][0] && K.f_widec[2][0]) || q4_env_int("FORMIC_Q4_DF_TCHEAD", 1) == 0)
        return q4_head_g(m, g, D.YN, n) && q4_topk_g(m, g, n, kk);
    const bool tc0 = K.read_tc; K.read_tc = true;
    QJ jh{ m.head, D.YN, m.c.hidden, D.LG, D.LP }; QRedH rh;
    const bool ok = q4_lin(m, "df_head", &jh, 1, 16, &rh); K.read_tc = tc0;
    if (!ok) return false;
    if (rh.nseg > 1) { RedPH r{ rh, D.LG }; if (!q4_launch(m, "q4_redk", K.f_red, (unsigned)std::max(1, m.gpu->sms * 2), 1, 256, &r)) return false; }
    return q4_topk_rows(m, g, D.LG, n, kk);
}

// one draft: the keys / values of the new context positions, then the block. Out: vals / idx [7 x kk] (top-kk of the model's
// head on the 7 drafted positions), hp [7 x rank] (the selector's hidden projection).
static int q4df_draft(Q4Model& m, Q4State& S, int anchor, int kk, float* vals, int32_t* idx, float* hp) {
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    if (!K.df) { set_err("no drafter loaded (fm_q4_df_load)"); return -1; }
    if (!q4_gstate_ready(m, S) || !q4df_state_alloc(m, S)) return -1;
    if (kk < 1 || kk > Q4_TOPK_MAX) { set_err("drafter: top-k 1 .. 64"); return -1; }
    Q4Df& D = *K.df; Q4GState& g = *S.g; const int H = D.H, p0 = S.pos, D2 = D.nkv * D.hd, BS = 8, ND = BS - 1;
    if (p0 + BS > S.max_ctx) { set_err("drafter: no room in the context"); return -1; }
    // 1. the context: keys / values of the positions [lo, p0) not yet in the rings (the last `win` positions at most)
    const int lo = std::max(std::max(g.df_done, g.df_from), p0 - D.win);
    for (int c0 = lo; c0 < p0; c0 += D.CB) {
        const int n = std::min(D.CB, p0 - c0);
        { struct { q4p feat, out; int32_t lo, n, W, R; } gp{ g.df_feat, D.FE, c0, n, D.taps * H, D.R };
                   if (!q4df_launch(m, D.f_gat, (unsigned)n, 1, 256, &gp, "df_gat")) return -1; }
        if (!q4df_mv(m, q4df_w(D, -1, DF_FC), H, D.taps * H, D.FE, D.taps * H, D.TH, H, n, false) || !q4df_norm(m, D.TH, q4df_w(D, -1, DF_HNORM), D.TH, n, H)) return -1;
        for (int l = 0; l < D.L; l++) {
            if (!q4df_mv(m, q4df_w(D, l, DL_K), D2, H, D.TH, H, D.KC, D2, n, false) || !q4df_mv(m, q4df_w(D, l, DL_V), D2, H, D.TH, H, D.VC, D2, n, false)
                || !q4df_norm(m, D.KC, q4df_w(D, l, DL_KN), D.KC, n * D.nkv, D.hd) || !q4df_rope(m, D.KC, n, D.nkv, c0)) return -1;
            struct { q4p K, V, kc, vc; int32_t pos0, R, D; } kp{ D.KC, D.VC, g.df_kc + (q4p)((size_t)l * D.R * D2 * 2), g.df_vc + (q4p)((size_t)l * D.R * D2 * 2), c0, D.R, D2 };
            if (!q4df_launch(m, D.f_kv, (unsigned)n, 1, 256, &kp, "df_kv")) return -1;
        }
    }
    g.df_done = p0;
    // 2. the block: [anchor, mask x 7] at positions p0 .. p0 + 7
    { int32_t tk[8]; tk[0] = anchor; for (int t = 1; t < BS; t++) tk[t] = D.mask;
      q4_embed(m, tk, BS, D.emb_h);
      if (!G.check(a.cuMemcpyHtoDAsync(D.X, D.emb_h, (size_t)BS * H * 4, FM_SCOMP(G)), "drafter inputs")) { set_err(G.err); return -1; } }
    const int G4 = 4 * (H / D.gs);
    for (int l = 0; l < D.L; l++) {
        // attention sublayer: norm, convolution (prepare), q / k / v, rope, attention, o, convolution (finish), residual
        if (!q4df_norm(m, D.X, q4df_w(D, l, DL_IN), D.H1, BS, H) || !q4df_mv(m, q4df_w(D, l, DL_APROJ), G4, H, D.H1, H, D.DYN, G4, BS, false)
            || !q4df_conv(m, D.H1, D.DYN, q4df_w(D, l, DL_ABASE), D.H2, BS, 0)
            || !q4df_mv(m, q4df_w(D, l, DL_Q), D.nh * D.hd, H, D.H2, H, D.Q, D.nh * D.hd, BS, false)
            || !q4df_mv(m, q4df_w(D, l, DL_K), D2, H, D.H2, H, D.Kb, D2, BS, false) || !q4df_mv(m, q4df_w(D, l, DL_V), D2, H, D.H2, H, D.Vb, D2, BS, false)
            || !q4df_norm(m, D.Q, q4df_w(D, l, DL_QN), D.Q, BS * D.nh, D.hd) || !q4df_norm(m, D.Kb, q4df_w(D, l, DL_KN), D.Kb, BS * D.nkv, D.hd)
            || !q4df_rope(m, D.Q, BS, D.nh, p0) || !q4df_rope(m, D.Kb, BS, D.nkv, p0)) return -1;
        struct { q4p Q, kc, vc, Kb, Vb, O; int32_t p0, lo, win, R, nh, nkv, hd; float scale; } ap{
            D.Q, g.df_kc + (q4p)((size_t)l * D.R * D2 * 2), g.df_vc + (q4p)((size_t)l * D.R * D2 * 2), D.Kb, D.Vb, D.AO, p0, g.df_from, D.win, D.R, D.nh, D.nkv, D.hd, 1.0f / sqrtf((float)D.hd) };
        if (!q4df_launch(m, D.f_att, (unsigned)BS, (unsigned)D.nh, 256, &ap, "df_att")
            || !q4df_mv(m, q4df_w(D, l, DL_O), H, D.nh * D.hd, D.AO, D.nh * D.hd, D.O, H, BS, false)
            || !q4df_conv(m, D.O, D.DYN, q4df_w(D, l, DL_ABASE), D.H2, BS, 1) || !q4df_ew(m, D.H2, 0, D.X, BS * H, 1)) return -1;
        // MLP sublayer: norm, convolution (prepare), SwiGLU, convolution (finish), residual
        if (!q4df_norm(m, D.X, q4df_w(D, l, DL_POST), D.H1, BS, H) || !q4df_mv(m, q4df_w(D, l, DL_MPROJ), G4, H, D.H1, H, D.DYN, G4, BS, false)
            || !q4df_conv(m, D.H1, D.DYN, q4df_w(D, l, DL_MBASE), D.H2, BS, 0)
            || !q4df_mv(m, q4df_w(D, l, DL_GATE), D.I, H, D.H2, H, D.GA, D.I, BS, false) || !q4df_mv(m, q4df_w(D, l, DL_UP), D.I, H, D.H2, H, D.UP, D.I, BS, false)
            || !q4df_ew(m, D.GA, D.UP, D.ACT, BS * D.I, 0) || !q4df_mv(m, q4df_w(D, l, DL_DOWN), H, D.I, D.ACT, D.I, D.O, H, BS, false)
            || !q4df_conv(m, D.O, D.DYN, q4df_w(D, l, DL_MBASE), D.H2, BS, 1) || !q4df_ew(m, D.H2, 0, D.X, BS * H, 1)) return -1;
    }
    // 3. final norm of rows 1 .. 7, the model's lm_head and top-k, the selector's hidden projection
    if (!q4df_norm(m, D.X + (q4p)((size_t)H * 4), q4df_w(D, -1, DF_NORM), D.YN, ND, H) || !q4df_head(m, g, ND, kk)
        || !q4df_mv(m, q4df_w(D, -1, DF_SELH), D.rank, H, D.YN, H, D.HP, D.rank, ND, false)
        || !G.check(a.cuMemcpyDtoHAsync(D.hp_h, D.HP, (size_t)ND * D.rank * 4, FM_SCOMP(G)), "drafter download")) { if (g_err.empty()) set_err(G.err); return -1; }
    if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    memcpy(vals, g.tkv_h, sizeof(float) * ND * kk); memcpy(idx, g.tki_h, sizeof(int32_t) * ND * kk); memcpy(hp, D.hp_h, sizeof(float) * ND * D.rank);
    return 0;
}

// cfg: H, L, nh, nkv, hd, I, rank, gs, taps, win, mask, then the `taps` layers of the model; feps: eps, rope theta.
// ptr / count: the DF_G + DL_N * L tensors (bf16 values), in the order of the enums above.
FM_API int fm_q4_df_load(void* p, const char* nvrtc, const int32_t* cfg, int ncfg, const float* feps, int n, const void* const* ptr, const int64_t* count) {
    Q4Model& m = Q4(p);
    if (!m.qg || !m.gpu || !m.qg->ready) { set_err("drafter: place the model on the GPU first"); return -1; }
    if (ncfg < 11) { set_err("drafter: bad configuration"); return -1; }
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg; (void)nvrtc;
    auto D = std::make_unique<Q4Df>();
    D->H = cfg[0]; D->L = cfg[1]; D->nh = cfg[2]; D->nkv = cfg[3]; D->hd = cfg[4]; D->I = cfg[5]; D->rank = cfg[6]; D->gs = cfg[7]; D->taps = cfg[8]; D->win = cfg[9]; D->mask = cfg[10];
    if (ncfg < 11 + D->taps || n != DF_G + DL_N * D->L || D->H % 256 || D->I % 256 || (D->nh * D->hd) % 256 || D->hd > 256 || D->hd % 2 || D->H % D->gs || D->win + 16 > D->R
        || D->nh % D->nkv || D->H != m.c.hidden || D->hd != 128) { set_err("drafter: unsupported geometry"); return -1; }
    for (int t = 0; t < D->taps; t++) D->tap_layer.push_back(cfg[11 + t]);
    D->eps = feps[0]; D->lt = logf(feps[1]);
    // module
    const std::string src = Q4DF_KERNEL_SRC; void* prog = nullptr;
    if (a.nvrtcCreateProgram(&prog, src.c_str(), "q4df.cu", 0, nullptr, nullptr) != 0) { set_err("nvrtcCreateProgram failed (drafter)"); return -1; }
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(G.cc_major) + std::to_string(G.cc_minor);
    D->mr = std::max(1, std::min(16, q4_env_int("FORMIC_Q4_DF_MR", 4))); const std::string mr = "-DDF_MR=" + std::to_string(D->mr);
    const char* opts[] = { arch.c_str(), "--std=c++17", "-default-device", "--use_fast_math", mr.c_str() };
    const int rc = a.nvrtcCompileProgram(prog, 5, opts);
    size_t ls = 0; a.nvrtcGetProgramLogSize(prog, &ls); std::string log(ls, '\0'); if (ls) a.nvrtcGetProgramLog(prog, &log[0]);
    if (rc != 0) { a.nvrtcDestroyProgram(&prog); set_err("NVRTC compilation failed (drafter): " + log); return -1; }
    size_t cs = 0; a.nvrtcGetCUBINSize(prog, &cs); std::vector<char> cubin(cs); a.nvrtcGetCUBIN(prog, cubin.data()); a.nvrtcDestroyProgram(&prog);
    if (!G.check(a.cuModuleLoadData(&D->mod, cubin.data()), "drafter module load")) { set_err(G.err); return -1; }
    struct { CUfunction* f; const char* n; } fs[] = { { &D->f_cap, "df_cap" }, { &D->f_gat, "df_gat" }, { &D->f_mv, "df_mv" }, { &D->f_norm, "df_norm" }, { &D->f_rope, "df_rope" },
                                                      { &D->f_kv, "df_kv" }, { &D->f_att, "df_att" }, { &D->f_conv, "df_conv" }, { &D->f_ew, "df_ew" } };
    for (auto& e : fs) if (!G.check(a.cuModuleGetFunction(e.f, D->mod, e.n), "drafter get function")) { set_err(G.err + " " + e.n); return -1; }
    if (G.cc_major < 8 || q4_env_int("FORMIC_Q4_DF_TC", 0) == 0 || a.cuModuleGetFunction(&D->f_mvt, D->mod, "df_mvt") != 0) D->f_mvt = nullptr;
    // weights
    for (int i = 0; i < n; i++) {
        CUdeviceptr d = 0;
        if (!q4_galloc(G, D->allocs, d, (size_t)count[i] * 2) || !G.check(a.cuMemcpyHtoD(d, ptr[i], (size_t)count[i] * 2), "drafter weights")) { set_err(G.err.empty() ? g_err : G.err); return -1; }
        D->w.push_back(d);
    }
    // scratch
    const int H = D->H, BS = 8, D2 = D->nkv * D->hd, G4 = 4 * (H / D->gs), CB = Q4Df::CB;
    auto F = [&](CUdeviceptr& d, size_t floats) { return q4_galloc(G, D->allocs, d, floats * 4); };
    if (!F(D->X, (size_t)BS * H) || !F(D->H1, (size_t)BS * H) || !F(D->H2, (size_t)BS * H) || !F(D->Q, (size_t)BS * D->nh * D->hd) || !F(D->Kb, (size_t)BS * D2) || !F(D->Vb, (size_t)BS * D2)
        || !F(D->AO, (size_t)BS * D->nh * D->hd) || !F(D->O, (size_t)BS * H) || !F(D->DYN, (size_t)BS * G4) || !F(D->GA, (size_t)BS * D->I) || !F(D->UP, (size_t)BS * D->I)
        || !F(D->ACT, (size_t)BS * D->I) || !F(D->YN, (size_t)16 * H) || !F(D->HP, (size_t)BS * D->rank) || !F(D->FE, (size_t)CB * D->taps * H) || !F(D->TH, (size_t)CB * H)
        || !F(D->KC, (size_t)CB * D2) || !F(D->VC, (size_t)CB * D2)) return -1;
    if (!G.check(a.cuMemsetD32(D->YN, 0, (size_t)16 * H), "zero")) { set_err(G.err); return -1; }
    if (!F(D->LG, (size_t)16 * m.c.vocab) || (K.ph_seg > 1 && !F(D->LP, (size_t)K.ph_seg * 16 * m.c.vocab))) return -1;
    void* h = nullptr;
    if (!G.check(a.cuMemAllocHost(&h, (size_t)BS * D->rank * 4 + (size_t)BS * H * 4), "drafter host buffers")) { set_err(G.err); return -1; }
    K.pinned.push_back(h); D->hp_h = (float*)h; D->emb_h = D->hp_h + (size_t)BS * D->rank;
    K.df_tap.assign(m.c.n_layers, -1);
    for (int t = 0; t < D->taps; t++) { const int L0 = D->tap_layer[t]; if (L0 < 0 || L0 >= m.c.n_layers) { set_err("drafter: a tapped layer is not in this model"); return -1; } K.df_tap[L0] = t; }
    for (auto x : D->allocs) K.allocs.push_back(x);
    K.df = D.release(); G.graph_epoch++;                // the passes captured so far do not read the features: capture them again
    return 0;
}
// vals / idx [7 x kk], hp [7 x rank]: see q4df_draft
FM_API int fm_q4_df_draft(void* p, void* s, int anchor, int kk, float* vals, int32_t* idx, float* hp) {
    return q4df_draft(Q4(p), *(Q4State*)s, anchor, kk, vals, idx, hp);
}
FM_API int fm_q4_df_loaded(void* p) { Q4Model& m = Q4(p); return m.qg && m.qg->df ? 1 : 0; }
