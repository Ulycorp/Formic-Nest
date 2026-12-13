// gpu_graph.inc -- included by formic_core.cpp. R0 v3: the whole text graph on the GPU (modes gpu and stream).
//
// Per pass, only the token embeddings (decoded on the CPU from the canonical row index), the mRoPE cos/sin values
// (computed on the CPU exactly as the CPU graph does) go up, and only the requested logits / hidden states come down:
// activations, normalisations, the Gated DeltaNet recurrence, attention, the KV cache and the recurrent states stay in
// VRAM. Every kernel reproduces the CPU R0 v3 arithmetic operation by operation (same BF16 rounding points, same
// summation orders, same portable exp/log), so the GPU graph is bit-identical to the CPU graph (tools/test_graph.py).
//
// Recurrent state transactions without copies: each GDN layer has two state buffers (cur, alt). A pass reads cur and
// writes alt (first token), then updates alt in place; commit = swap. Cancel = no swap. Speculative verification of
// T <= 8 tokens: commit(r = T) swaps; commit(r < T) replays the recurrence of the r accepted tokens from cur into alt
// using the recorded layer inputs (pre-conv qkv, a, b), then swaps (no inversion, no 151 MB copy).

static const char* GRAPH_KERNEL_SRC = R"KERNEL(
// R0 v3 draft TREE (speculative verification of up to 8 nodes in one pass). on == 0: linear pass, unchanged. Node t at
// position pos0 + depth(t) (rope tables computed on the host), its K/V written at slot pos0 + t; parent[t] < t (root:
// -1); mask[t]: bit q set iff node q is t or one of its ancestors (attention over the new tokens); save: bit t set iff the
// recurrent state after node t must be kept for a child other than t + 1. Every node sees exactly the operations, in
// the same order, as the last token of a linear verification of its root path -> bit-identical logits.
struct TreeP { int on; int parent[16]; unsigned mask[16]; int save; };      // up to SPEC_MAX = 16 nodes (A5)
__device__ __forceinline__ float bf16tof_(unsigned short h) { return __uint_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ unsigned short bf16bits_(float f) { return (unsigned short)(__float_as_uint(bf16r(f)) >> 16); }
// one warp computes the R0 v3 sum of squares of x[0..n) (32 interleaved partials, then ascending) -> lane 0..31 all get it
__device__ __forceinline__ float warp_sumsq32(const float* x, int n, int lane) {
    float p = 0.f;
    for (int i = lane; i < n; i += 32) { float v = __fmul_rn(x[i], x[i]); p = __fadd_rn(p, v); }
    float s = 0.f;
    for (int k = 0; k < 32; k++) { float pk = __shfl_sync(0xffffffffu, p, k); s = (k == 0) ? pk : __fadd_rn(s, pk); }
    return s;
}
// H = bf16(H + O) (if O) then Y = rmsnorm_1p(H) ; one warp per token
extern "C" __global__ void g_add_norm(float* H, const float* O, const float* w, float* Y, int n, float eps, int ldy) {
    const int t = blockIdx.x, lane = threadIdx.x;
    float* h = H + (size_t)t * n; float* y = Y ? Y + (size_t)t * ldy : nullptr;
    if (O) { const float* o = O + (size_t)t * n; for (int i = lane; i < n; i += 32) h[i] = bf16r(__fadd_rn(h[i], o[i])); }
    __syncwarp();
    const float ss = warp_sumsq32(h, n, lane);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    if (y) for (int i = lane; i < n; i += 32) y[i] = bf16r(__fmul_rn(__fmul_rn(h[i], r), __fadd_rn(1.0f, w[i])));
}
// H = bf16(H + O) only
extern "C" __global__ void g_add(float* H, const float* O, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) H[i] = bf16r(__fadd_rn(H[i], O[i]));
}
// G = bf16(bf16(silu(G)) * U)
extern "C" __global__ void g_swiglu(float* G, const float* U, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) G[i] = bf16r(__fmul_rn(bf16r(fm_siluf(G[i])), U[i]));
}
// GDN causal depthwise conv + SiLU for T consecutive tokens; history (K-1 x C, oldest first) read from hin, final
// history written to hout (may alias hin). act[t][c] = bf16(silu(bf16(sum_j w_j h_j + w_{K-1} x)))
// R0 v3 / 3090 (A2): the tree descriptor and the base position are read from device memory (const TreeP* / const int*)
// instead of being passed by value, so that a captured CUDA graph stays valid from one pass to the next. Same arithmetic.
// Session 7: the body is shared by g_gdn_conv (one layer) and g_gdn_conv_b (every GDN layer of a commit in one launch).
__device__ __forceinline__ void gdn_conv_dev(const float* X, const float* hin, float* hout, const float* cw, float* act, int C, int K, int T, const TreeP& tp, int c) {
    float h[16]; for (int j = 0; j < K - 1; j++) h[j] = hin[(size_t)j * C + c];
    const float* w = cw + (size_t)c * K;
    if (tp.on) {   // tree: window of node t = last K - 1 values of [history, inputs of its ancestors (root first)]
        for (int t = 0; t < T; t++) {
            int anc[16], d = 0;
            for (int q = tp.parent[t]; q >= 0; q = tp.parent[q]) anc[d++] = q;          // nearest first
            const int tot = (K - 1) + d;
            float s = 0.f;
            for (int j = 0; j < K - 1; j++) {
                const int src = tot - (K - 1) + j;
                const float hv = src < K - 1 ? h[src] : X[(size_t)anc[d - 1 - (src - (K - 1))] * C + c];
                s = __fadd_rn(s, __fmul_rn(w[j], hv));
            }
            s = __fadd_rn(s, __fmul_rn(w[K - 1], X[(size_t)t * C + c]));
            act[(size_t)t * C + c] = bf16r(fm_siluf(bf16r(s)));
        }
        return;                                                                        // history: rebuilt at commit
    }
    for (int t = 0; t < T; t++) {
        const float x = X[(size_t)t * C + c];
        float s = 0.f;
        for (int j = 0; j < K - 1; j++) s = __fadd_rn(s, __fmul_rn(w[j], h[j]));
        s = __fadd_rn(s, __fmul_rn(w[K - 1], x));
        act[(size_t)t * C + c] = bf16r(fm_siluf(bf16r(s)));
        for (int j = 0; j + 1 < K - 1; j++) h[j] = h[j + 1];
        h[K - 2] = x;
    }
    for (int j = 0; j < K - 1; j++) hout[(size_t)j * C + c] = h[j];
}
extern "C" __global__ void g_gdn_conv(const float* X, const float* hin, float* hout, const float* cw, float* act, int C, int K, int T, const TreeP* tpp) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= C) return;
    gdn_conv_dev(X, hin, hout, cw, act, C, K, T, *tpp, c);
}
// GDN recurrence for T tokens, one block of vd threads per value head (thread j owns column j of the kd x vd state).
// Inputs per token: act (q | k | v), A (dt), B (beta logits), Z (gate). Output: core[t][h*vd + j] after RMSNormGated.
// Sin = state before the pass, Sout = state after (may alias). out == null: state update only (replay).
// Session 7: shared by g_gdn_rec (one layer, head h = blockIdx.x) and g_gdn_rec_b (every GDN layer of a commit).
__device__ __forceinline__ void gdn_rec_dev(const float* Sin, float* Sout, const float* act, int act_ld,
        const float* A, const float* B, int ab_ld, const float* Z, const float* A_log, const float* dt_bias, const float* gw,
        float* out, int T, int nk, int nv, int kd, int vd, float eps, const TreeP& tp, float* tscr, int h) {
    const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
    const int rep = nv / nk, kh = h / rep;
    __shared__ float qs[128], ks[128], red[32], sc[4];
    float S[128];
    const float* si = Sin + (size_t)h * kd * vd;
    for (int i = 0; i < kd; i++) S[i] = si[(size_t)i * vd + j];
    const float qscale = __fdiv_rn(1.0f, __fsqrt_rn((float)kd));
    const size_t hs = (size_t)nv * kd * vd;                     // tree scratch: state after node t at tscr + t * hs
    for (int t = 0; t < T; t++) {
        if (tp.on && t > 0 && tp.parent[t] != t - 1) {           // tree: start from the state after the parent node
            const float* sp = tscr + (size_t)tp.parent[t] * hs + (size_t)h * kd * vd;
            for (int i = 0; i < kd; i++) S[i] = sp[(size_t)i * vd + j];
        }
        const float* a = act + (size_t)t * act_ld;
        if (j < kd) { qs[j] = a[kh * kd + j]; ks[j] = a[nk * kd + kh * kd + j]; }
        __syncthreads();
        if (warp == 0) {
            const float sq = warp_sumsq32(qs, kd, lane), sk = warp_sumsq32(ks, kd, lane);
            if (lane == 0) {
                sc[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sq, 1e-6f)));
                sc[1] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sk, 1e-6f)));
                const float bt = bf16r(fm_sigmoidf(B[(size_t)t * ab_ld + h]));
                const float g = __fmul_rn(-fm_expf(A_log[h]), fm_softplusf(__fadd_rn(A[(size_t)t * ab_ld + h], dt_bias[h])));
                sc[2] = fm_expf(g); sc[3] = bt;
            }
        }
        __syncthreads();
        float qi_j = 0.f, ki_j = 0.f;
        if (j < kd) { qi_j = __fmul_rn(__fmul_rn(qs[j], sc[0]), qscale); ki_j = __fmul_rn(ks[j], sc[1]); }
        __syncthreads();
        if (j < kd) { qs[j] = qi_j; ks[j] = ki_j; }
        __syncthreads();
        const float dec = sc[2], bt = sc[3];
        float kv = 0.f;
        for (int i = 0; i < kd; i++) { S[i] = __fmul_rn(S[i], dec); kv = __fadd_rn(kv, __fmul_rn(S[i], ks[i])); }
        const float v = a[2 * nk * kd + (size_t)h * vd + j];
        const float dl = __fmul_rn(__fsub_rn(v, kv), bt);
        float oo = 0.f;
        for (int i = 0; i < kd; i++) { S[i] = __fadd_rn(S[i], __fmul_rn(ks[i], dl)); oo = __fadd_rn(oo, __fmul_rn(S[i], qs[i])); }
        if (tp.on && ((tp.save >> t) & 1)) {
            float* sp = tscr + (size_t)t * hs + (size_t)h * kd * vd;
            for (int i = 0; i < kd; i++) sp[(size_t)i * vd + j] = S[i];
        }
        if (out) {
            const float tmp = bf16r(oo);
            // R0 v3 sum of squares over the vd outputs: partial k = sum over j = k, k+32, ... ascending
            __shared__ float tq[256];
            tq[j] = __fmul_rn(tmp, tmp);
            __syncthreads();
            if (j < 32) { float p = 0.f; for (int q = j; q < vd; q += 32) p = __fadd_rn(p, tq[q]); red[j] = p; }
            __syncthreads();
            if (j == 0) { float s = red[0]; for (int k = 1; k < 32; k++) s = __fadd_rn(s, red[k]); sc[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)vd), eps))); }
            __syncthreads();
            const float hn = bf16r(__fmul_rn(tmp, sc[0]));
            const float wh = bf16r(__fmul_rn(gw[j], hn));
            const float z = Z[(size_t)t * nv * vd + (size_t)h * vd + j];
            out[(size_t)t * nv * vd + (size_t)h * vd + j] = bf16r(__fmul_rn(wh, fm_siluf(z)));
        }
        __syncthreads();
    }
    float* so = Sout + (size_t)h * kd * vd;
    for (int i = 0; i < kd; i++) so[(size_t)i * vd + j] = S[i];
}
extern "C" __global__ void __launch_bounds__(128) g_gdn_rec(const float* Sin, float* Sout, const float* act, int act_ld,
        const float* A, const float* B, int ab_ld, const float* Z, const float* A_log, const float* dt_bias, const float* gw,
        float* out, int T, int nk, int nv, int kd, int vd, float eps, const TreeP* tpp, float* tscr) {
    gdn_rec_dev(Sin, Sout, act, act_ld, A, B, ab_ld, Z, A_log, dt_bias, gw, out, T, nk, nv, kd, vd, eps, *tpp, tscr, blockIdx.x);
}
)KERNEL" R"KERNEL(
// attention prep: one warp per (token, head); heads [0, nh) = q (norm + rope -> Qr), [nh, nh + nkv) = k (norm + rope ->
// K cache) and v (-> V cache). cs/sn: [T][rd] bf16-rounded cos / sin computed on the CPU.
extern "C" __global__ void g_attn_prep(const float* Q2, const float* Kp, const float* Vp, const float* qn, const float* kn,
        const float* cs, const float* sn, float* Qr, unsigned short* KC, unsigned short* VC, const int* dpos, int padd, int nh, int nkv, int hd, int rd, float eps) {
    const int pos0 = *dpos + padd;
    const int t = blockIdx.x, hh = blockIdx.y, lane = threadIdx.x;
    __shared__ float tmp[512];
    const bool isq = hh < nh; const int h = isq ? hh : hh - nh;
    const float* src = isq ? Q2 + (size_t)t * nh * hd * 2 + (size_t)h * hd * 2 : Kp + ((size_t)t * nkv + h) * hd;
    const float* w = isq ? qn : kn;
    const float ss = warp_sumsq32(src, hd, lane);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)hd), eps)));
    for (int i = lane; i < hd; i += 32) tmp[i] = bf16r(__fmul_rn(__fmul_rn(src[i], r), __fadd_rn(1.0f, w[i])));
    __syncwarp();
    const int half = rd / 2;
    const float* c = cs + (size_t)t * rd; const float* s = sn + (size_t)t * rd;
    float* dq = Qr + ((size_t)t * nh + h) * hd;
    for (int i = lane; i < hd; i += 32) {
        float o = tmp[i];
        if (i < rd) { const float rot = i < half ? -tmp[i + half] : tmp[i - half]; o = bf16r(__fadd_rn(bf16r(__fmul_rn(tmp[i], c[i])), bf16r(__fmul_rn(rot, s[i])))); }
        if (isq) dq[i] = o;
        else {
            const size_t off = ((size_t)(pos0 + t) * nkv + h) * hd + i;
            KC[off] = bf16bits_(o); VC[off] = bf16bits_(Vp[((size_t)t * nkv + h) * hd + i]);
        }
    }
}
// attention scores: thread per position p of (t, h): sc = (sum_i q_i k_p,i, ascending) * scale; causal npos = pos0 + t + 1
__device__ __forceinline__ bool tree_sees(const TreeP& tp, int t, int p, int pos0) {
    return !tp.on || p < pos0 || ((tp.mask[t] >> (p - pos0)) & 1u);
}
extern "C" __global__ void g_attn_scores(const float* Qr, const unsigned short* KC, float* SC, const int* dpos, int padd, int nh, int nkv, int hd, int ldsc, float scale, const TreeP* tpp) {
    const TreeP& tp = *tpp; const int pos0 = *dpos + padd;
    const int t = blockIdx.y, h = blockIdx.z, grp = nh / nkv, kvh = h / grp, npos = pos0 + t + 1;
    const int p = blockIdx.x * blockDim.x + threadIdx.x; if (p >= npos || !tree_sees(tp, t, p, pos0)) return;
    const float* q = Qr + ((size_t)t * nh + h) * hd;
    const unsigned short* kr = KC + ((size_t)p * nkv + kvh) * hd;
    float s = 0.f;
    for (int i = 0; i < hd; i++) s = __fadd_rn(s, __fmul_rn(q[i], bf16tof_(kr[i])));
    SC[((size_t)t * nh + h) * ldsc + p] = __fmul_rn(s, scale);
}
// softmax (max, exp, sequential denominator) + weighted sum of V (thread per dim, positions ascending) + sigmoid gate
extern "C" __global__ void g_attn_out(float* SC, const unsigned short* VC, const float* Q2, float* core, const int* dpos, int padd, int nh, int nkv, int hd, int ldsc, const TreeP* tpp) {
    const TreeP& tp = *tpp; const int pos0 = *dpos + padd;
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
    const int grp = nh / nkv, kvh = h / grp, npos = pos0 + t + 1;
    float* sc = SC + ((size_t)t * nh + h) * ldsc;
    __shared__ float red[256]; __shared__ float bc[2];
    float mx = -__int_as_float(0x7f800000);
    for (int p = tid; p < npos; p += nt) if (tree_sees(tp, t, p, pos0)) mx = fmaxf(mx, sc[p]);
    red[tid] = mx; __syncthreads();
    if (tid == 0) { float m = red[0]; for (int k = 1; k < nt; k++) m = fmaxf(m, red[k]); bc[0] = m; }
    __syncthreads();
    mx = bc[0];
    for (int p = tid; p < npos; p += nt) if (tree_sees(tp, t, p, pos0)) sc[p] = fm_expf(__fsub_rn(sc[p], mx));
    __syncthreads();
    if (tid == 0) { float den = 0.f; for (int p = 0; p < npos; p++) if (tree_sees(tp, t, p, pos0)) den = __fadd_rn(den, sc[p]); bc[1] = den; }
    __syncthreads();
    const float den = bc[1];
    for (int p = tid; p < npos; p += nt) if (tree_sees(tp, t, p, pos0)) sc[p] = __fdiv_rn(sc[p], den);
    __syncthreads();
    const float* gate = Q2 + (size_t)t * nh * hd * 2 + (size_t)h * hd * 2 + hd;
    for (int i = tid; i < hd; i += nt) {
        float acc = 0.f;
        const unsigned short* vr = VC + (size_t)kvh * hd + i;
        for (int p = 0; p < npos; p++) if (tree_sees(tp, t, p, pos0)) acc = __fadd_rn(acc, __fmul_rn(sc[p], bf16tof_(vr[(size_t)p * nkv * hd])));
        core[((size_t)t * nh + h) * hd + i] = bf16r(__fmul_rn(bf16r(acc), bf16r(fm_sigmoidf(gate[i]))));
    }
}
// tree commit: in each of nslots row sets (slot s at base + s * slot_stride; row r at + (pos0 + r) * row_stride), move
// row path[k] to row k for k = 0..r-1, sequentially per element (path[k] >= k, so no source is overwritten before use)
extern "C" __global__ void g_rows_gather(unsigned char* base, unsigned long long slot_stride, int row_stride, int row_bytes, int nslots, int pos0, const TreeP path, int r) {
    const int s = blockIdx.y; if (s >= nslots) return;
    unsigned char* b = base + (size_t)s * slot_stride + (size_t)pos0 * row_stride;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < row_bytes; e += gridDim.x * blockDim.x)
        for (int k = 0; k < r; k++) { const int src = path.parent[k]; if (src != k) b[(size_t)k * row_stride + e] = b[(size_t)src * row_stride + e]; }
}
// R0 v3 draft lm_head (MTP DRAFTS ONLY, never the verification): rows of int4 codes (two per byte, value + 8) with one
// bf16 scale per group of G columns; one warp per row; any summation order (no numerical contract: a draft token is
// only a proposal checked by the exact lm_head of the target).
extern "C" __global__ void g_dh_gemv(const unsigned char* q, const unsigned short* sc, const float* x, float* out, int rows, int H, int G) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const unsigned* qr = (const unsigned*)(q + (size_t)row * (H / 2));
    const unsigned short* sr = sc + (size_t)row * (H / G);
    float acc = 0.f;
    for (int k = lane; k < H / 8; k += 32) {
        const unsigned v = __ldg(qr + k);
        const float s = bf16tof_(__ldg(sr + (8 * k) / G));
        const float4 xa = *(const float4*)(x + 8 * k), xb = *(const float4*)(x + 8 * k + 4);
        float d = (float)((int)(v & 15u) - 8) * xa.x;
        d += (float)((int)((v >> 4) & 15u) - 8) * xa.y;  d += (float)((int)((v >> 8) & 15u) - 8) * xa.z;
        d += (float)((int)((v >> 12) & 15u) - 8) * xa.w; d += (float)((int)((v >> 16) & 15u) - 8) * xb.x;
        d += (float)((int)((v >> 20) & 15u) - 8) * xb.y; d += (float)((int)((v >> 24) & 15u) - 8) * xb.z;
        d += (float)((int)(v >> 28) - 8) * xb.w;
        acc += d * s;
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[row] = acc;
}
)KERNEL";

// R0 v3 / 3090 (A1, A3): device selection of logit rows. Pure reads of the logits (never changes them). One block per row.
// Output per row (int32 words, stride SEL_HDR + 2 * cap):
//   [0] number of ids written (<= cap)  [1] overflow (more logits >= kth than cap)  [2] argmax (lowest id among the maxima)
//   [3] max (float bits)  [4] kth = K-th largest value counting duplicates (float bits; = max for K = 1)
//   [5..6] sum over the row of exp(l - max), float exps summed in double (draft confidence only)  [7] count of logits >= kth
//   [8 .. 8 + cap) ids of every logit >= kth (any order)  [8 + cap .. 8 + 2 cap) their values (float bits)
// kth is found by an exact radix select on order-preserving keys (4 passes of 8 bits): the same value as
// numpy.partition(l, n - K)[n - K], and the collected set is exactly numpy.flatnonzero(l >= kth): the host sampler gets the
// same ids and values as from the full row (formic/chat.py, tests/test_select_rows.py, tools/test_select.py).
static const char* GRAPH_KERNEL_SRC2 = R"KERNEL(
#define SEL_HDR 8
extern "C" __global__ void __launch_bounds__(1024) g_select(const float* L, int ld, int n, int K, int cap, int* out) {
    const int row = blockIdx.x, tid = threadIdx.x, bs = blockDim.x;
    const float* l = L + (size_t)row * ld;
    int* o = out + (size_t)row * (SEL_HDR + 2 * cap);
    __shared__ float sv[1024]; __shared__ int si[1024]; __shared__ double sd[1024];
    __shared__ unsigned hist[256]; __shared__ unsigned s_prefix, s_mask; __shared__ int s_k, s_cnt;
    float bv = -__int_as_float(0x7f800000); int bi = 0x7fffffff;
    for (int i = tid; i < n; i += bs) { const float v = l[i]; if (v > bv) { bv = v; bi = i; } }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (int s = bs >> 1; s > 0; s >>= 1) {
        if (tid < s) { const float v2 = sv[tid + s]; const int i2 = si[tid + s];
            if (v2 > sv[tid] || (v2 == sv[tid] && i2 < si[tid])) { sv[tid] = v2; si[tid] = i2; } }
        __syncthreads();
    }
    const float mx = sv[0]; const int amax = si[0];
    double se = 0.0;
    for (int i = tid; i < n; i += bs) se += (double)expf(l[i] - mx);
    sd[tid] = se; __syncthreads();
    for (int s = bs >> 1; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid + s]; __syncthreads(); }
    float kth = mx;
    if (K > 1) {
        unsigned prefix = 0u, mask = 0u; int krem = K;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int j = tid; j < 256; j += bs) hist[j] = 0u;
            __syncthreads();
            for (int i = tid; i < n; i += bs) {
                const unsigned u = __float_as_uint(l[i]); const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned cum = 0u; int d = 255;
                for (; d > 0; d--) { if (cum + hist[d] >= (unsigned)krem) break; cum += hist[d]; }
                s_k = krem - (int)cum; s_prefix = prefix | ((unsigned)d << shift); s_mask = mask | (255u << shift);
            }
            __syncthreads();
            prefix = s_prefix; mask = s_mask; krem = s_k;
            __syncthreads();
        }
        kth = __uint_as_float((prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix);
    }
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int i = tid; i < n; i += bs) {
        const float v = l[i];
        if (v >= kth) { const int p = atomicAdd(&s_cnt, 1); if (p < cap) { o[SEL_HDR + p] = i; o[SEL_HDR + cap + p] = __float_as_int(v); } }
    }
    __syncthreads();
    if (tid == 0) {
        const int c = s_cnt; o[0] = c < cap ? c : cap; o[1] = c > cap ? 1 : 0; o[2] = amax; o[3] = __float_as_int(mx); o[4] = __float_as_int(kth);
        const unsigned long long sb = (unsigned long long)__double_as_longlong(sd[0]); o[5] = (int)(sb & 0xffffffffull); o[6] = (int)(sb >> 32); o[7] = c;
    }
}
// ---- Session 7 (task 4): GDN replay of a commit, every GDN layer in ONE launch (blockIdx.y = entry of the table). Each
// layer runs exactly the code of g_gdn_conv / g_gdn_rec (shared device functions); the layers are independent, only the
// activation scratch is per layer (actb + y * act_stride). Bit-identical to the per-layer loop (tools/test_s7.py).
struct GdnB { const float* X; const float* A; const float* B; const float* hin; float* hout; const float* cw;
              const float* Sin; float* Sout; const float* A_log; const float* dt_bias; const float* gw; };
extern "C" __global__ void g_gdn_conv_b(const GdnB* tab, float* actb, unsigned long long act_stride, int C, int K, int T, const TreeP* tpp) {
    const GdnB& b = tab[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= C) return;
    gdn_conv_dev(b.X, b.hin, b.hout, b.cw, actb + (size_t)blockIdx.y * act_stride, C, K, T, *tpp, c);
}
extern "C" __global__ void __launch_bounds__(128) g_gdn_rec_b(const GdnB* tab, const float* actb, unsigned long long act_stride, int act_ld, int ab_ld,
        int T, int nk, int nv, int kd, int vd, float eps, const TreeP* tpp) {
    const GdnB& b = tab[blockIdx.y];
    gdn_rec_dev(b.Sin, b.Sout, actb + (size_t)blockIdx.y * act_stride, act_ld, b.A, b.B, ab_ld, nullptr, b.A_log, b.dt_bias, b.gw,
                nullptr, T, nk, nv, kd, vd, eps, *tpp, nullptr, blockIdx.x);
}
// ---- Session 7 (task 5): segment reduction of a projection fused into its consumer. RedIn = the partial sums of one
// F1X4 job ([seg][T][m], nseg > 1) or its already reduced output Y (nseg == 1). red_val = EXACTLY fk_reduce:
// bf16(((p_0 + p_1) + p_2) + ...). The consumers then run the operations of g_swiglu / g_add_norm / g_add unchanged.
struct RedIn { const float* P; const float* Y; int nseg, m, ldy, T; };
__device__ __forceinline__ float red_val(const RedIn& r, int t, int row) {
    if (r.nseg <= 1) return r.Y[(size_t)t * r.ldy + row];
    float s = r.P[(size_t)t * r.m + row];
    for (int q = 1; q < r.nseg; q++) s = __fadd_rn(s, r.P[((size_t)q * r.T + t) * r.m + row]);
    return bf16r(s);
}
// G[t][i] = bf16(bf16(silu(gate)) * up), gate / up = reduced projections (g_swiglu after two fk_reduce)
extern "C" __global__ void g_red_swiglu(const RedIn g, const RedIn u, float* G, int I, int count) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count; idx += gridDim.x * blockDim.x) {
        const int t = idx / I, i = idx - t * I;
        const float gv = red_val(g, t, i), uv = red_val(u, t, i);
        G[idx] = bf16r(__fmul_rn(bf16r(fm_siluf(gv)), uv));
    }
}
// H = bf16(H + O), O = reduced projection, then Y = rmsnorm_1p(H) (g_add_norm after fk_reduce). One block of 256 threads
// per token: the element-wise parts in parallel, the sum of squares by warp 0 in the order of warp_sumsq32.
extern "C" __global__ void __launch_bounds__(256) g_red_add_norm(float* H, const RedIn o, const float* w, float* Y, int n, float eps, int ldy) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float* h = H + (size_t)t * n; float* y = Y ? Y + (size_t)t * ldy : nullptr;
    for (int i = tid; i < n; i += blockDim.x) h[i] = bf16r(__fadd_rn(h[i], red_val(o, t, i)));
    __syncthreads();
    __shared__ float s_r;
    if (tid < 32) {
        const float ss = warp_sumsq32(h, n, tid);
        if (tid == 0) s_r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    }
    __syncthreads();
    const float r = s_r;
    if (y) for (int i = tid; i < n; i += blockDim.x) y[i] = bf16r(__fmul_rn(__fmul_rn(h[i], r), __fadd_rn(1.0f, w[i])));
}
// H = bf16(H + O), O = reduced projection (g_add after fk_reduce)
extern "C" __global__ void g_red_add(float* H, const RedIn o, int n, int count) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count; idx += gridDim.x * blockDim.x) {
        const int t = idx / n, i = idx - t * n;
        H[idx] = bf16r(__fadd_rn(H[idx], red_val(o, t, i)));
    }
}
)KERNEL";
static const int SEL_HDR = 8, SEL_CAP = 64;
