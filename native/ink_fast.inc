// ink_fast.inc -- session "vitesse 3090" (docs/CRITERES_INKLING.md addendum C): new Inkling kernels (included by
// ink_gpu.inc after INK_KERNEL_SRC). Each one does exactly the operations, in the same order, of the kernels it replaces
// (so the logits stay bit-identical to the CPU graph); the old kernels are kept and the host picks with switches:
//   FORMIC_INK_MSG3  (A1) the message gates of the 3 attention inputs in one launch each (ink_msg3_a / b / c)
//   FORMIC_INK_MBAR  (A2) the message block residuals of every loop layer of a pass in one launch (ink_bar_m)
//   FORMIC_INK_ROUTE (A3) router product + top-k in one block per token, parallel order table (ink_route)
//   FORMIC_INK_BARN  (A4) block residual + RMSNorm in one kernel (ink_barn), (A5a) + the post-attention conv at T = 1
//   FORMIC_INK_PCF   (A5b) w2 reduction + combine + post-MLP conv in one kernel (ink_red_comb_pc)
//   FORMIC_INK_ATTN  (B)  attention with 16-byte key loads, no modulo in the value loop, read-ahead, 1024 threads past
//                         512 keys (ink_attn_v) and, past FORMIC_INK_ATTN_SPLIT keys, split over several blocks
//                         (ink_attn_sc / _den / _val / _fin)
// FORMIC_INK_FAST=1 turns every one on (each switch can then be set to 0); default: all off until measured on the 3090.

static const char* INK_FAST_SRC = R"KERNEL(
// ---- A1: message gates of up to 3 inputs, blockIdx.z = gate (bodies = ink_msg_a / b / c)
struct MsgP3 { MsgP g[3]; };
extern "C" __global__ void __launch_bounds__(256) ink_msg3_a(MsgP3 q) {
    const MsgP& p = q.g[blockIdx.z];
    const int t = blockIdx.x, half = blockIdx.y, H = p.H;
    const float* x = (half == 0 ? p.h : p.m) + (size_t)t * H;
    __shared__ float xs[4096]; __shared__ float rs;
    ld_sh(x, xs, H);
    __syncthreads();
    if (threadIdx.x < 32) { const float r = rinv(wss32(xs, H, threadIdx.x), H, p.eps); if (threadIdx.x == 0) rs = r; }
    __syncthreads();
    const float r = rs;
    for (int i = threadIdx.x; i < H; i += blockDim.x) p.tmp[(size_t)t * 2 * H + (size_t)half * H + i] = rr(__fmul_rn(xs[i], r), p.flow);
}
extern "C" __global__ void __launch_bounds__(256) ink_msg3_b(MsgP3 q) {
    const MsgP& p = q.g[blockIdx.z];
    const int t = blockIdx.x, lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= p.R) return;
    const float d = cdot_w<MGT>(p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);
    if (lane == 0) p.gd[(size_t)t * p.R + r] = rr(d, p.flow);
}
extern "C" __global__ void __launch_bounds__(256) ink_msg3_c(MsgP3 q) { msg_c_body(q.g[blockIdx.z], blockIdx.x, blockIdx.y * 128); }

// ---- block residual body shared by A2 / A4 (= ink_bar): normed states in tmp, scores, softmax; the caller writes the outputs
__device__ __forceinline__ void bar_scores(const BarP& p, const float* Q, int t, float* tmp, float (*sc)[16]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, n = p.ns + 1, H = p.H;
    for (int j = warp; j < n; j += nw) {
        const float* x = (j < p.ns ? p.st[j] : p.part) + (size_t)t * H;
        const float r = rinv(wss32(x, H, lane), H, 1e-6f); int i = lane;
        for (; i + 8 * 32 <= H; i += 8 * 32) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = x[i + 32 * k];
#pragma unroll
            for (int k = 0; k < 8; k++) tmp[(size_t)j * H + i + 32 * k] = __fmul_rn(v[k], r);
        }
        for (; i < H; i += 32) tmp[(size_t)j * H + i] = __fmul_rn(x[i], r);
    }
    __syncthreads();
    for (int k = warp; k < p.nq * n; k += nw) {
        const int q = k / n, j = k % n;
        const float d = cdot_w<float>(Q + (size_t)q * H, tmp + (size_t)j * H, H, lane);
        if (lane == 0) sc[q][j] = __fmul_rn(d, p.sc);
    }
    __syncthreads();
    if (threadIdx.x < p.nq) {
        const int q = threadIdx.x; float mx = -__int_as_float(0x7f800000);
        for (int j = 0; j < n; j++) mx = fmaxf(mx, sc[q][j]);
        float den = 0.f;
        for (int j = 0; j < n; j++) { const float e = fm_expf(__fsub_rn(sc[q][j], mx)); sc[q][j] = e; den = __fadd_rn(den, e); }
        for (int j = 0; j < n; j++) sc[q][j] = __fdiv_rn(sc[q][j], den);
    }
    __syncthreads();
}
// ---- A2: message block residuals of the nl loop layers of a pass (grid T x nl, 4 queries each); layer l: queries
// Q + l * 4 * H, output q -> out[0] + (l * 4 + q) * ostride, scratch tmp + (l * T + t) * 8 * H
struct BarMP { BarP b; int ostride; };
extern "C" __global__ void __launch_bounds__(1024) ink_bar_m(BarMP m) {
    const BarP& p = m.b; const int t = blockIdx.x, l = blockIdx.y, n = p.ns + 1, H = p.H;
    float* tmp = p.tmp + ((size_t)l * gridDim.x + t) * 8 * H;
    __shared__ float sc[4][16];
    bar_scores(p, p.Q + (size_t)l * 4 * H, t, tmp, sc);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = j < n ? tmp[(size_t)j * H + i] : 0.f;
        for (int q = 0; q < p.nq; q++) {
            float o = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < n) o = __fadd_rn(o, __fmul_rn(sc[q][j], v[j]));
            p.out[0][(size_t)(l * 4 + q) * m.ostride + (size_t)t * H + i] = o;
        }
    }
}
// ---- A4: block residual (nq <= 3) + RMSNorm of each output (= ink_bar then ink_rmsr); H <= 3072. A5a (T = 1 only):
// cx != 0 -> first the post-attention short conv (= ink_pconv mode 0), its output written to cres = the partial state
struct BarNP { BarP b; const float* w[3]; float* y[3]; float eps; int flow;
               const float* cx; const float* cw; float* chist; int K, boundary; float dv; const float* ch; float* cres; };
extern "C" __global__ void __launch_bounds__(1024) ink_barn(BarNP q) {
    const BarP& p = q.b; const int t = blockIdx.x, n = p.ns + 1, H = p.H, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (q.cx) {
        const int K = q.K;
        for (int c = threadIdx.x; c < H; c += blockDim.x) {
            const float x = q.cx[c]; float s = 0.f;
            for (int j = 0; j < K - 1; j++) s = __fadd_rn(s, __fmul_rn(q.cw[(size_t)c * K + j], q.chist[(size_t)j * H + c]));
            s = __fadd_rn(s, __fmul_rn(q.cw[(size_t)c * K + K - 1], x));
            const float v = rr(__fdiv_rn(__fadd_rn(s, x), q.dv), q.flow);
            for (int j = 0; j + 1 < K - 1; j++) q.chist[(size_t)j * H + c] = q.chist[(size_t)(j + 1) * H + c];
            if (K > 1) q.chist[(size_t)(K - 2) * H + c] = x;
            q.cres[c] = q.boundary ? v : __fadd_rn(q.ch[c], v);
        }
        __syncthreads();
    }
    float* tmp = p.tmp + (size_t)t * 8 * H;
    __shared__ float sc[4][16]; __shared__ float ys[3 * 3072]; __shared__ float rs[3];
    bar_scores(p, p.Q, t, tmp, sc);
    const bool raw = q.y[0] == 0;                    // no norm (message gate follows): outputs as ink_bar writes them
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        for (int k = 0; k < p.nq; k++) {
            float o = 0.f;
            for (int j = 0; j < n; j++) o = __fadd_rn(o, __fmul_rn(sc[k][j], tmp[(size_t)j * H + i]));
            if (raw) p.out[k][(size_t)t * H + i] = o; else ys[k * H + i] = o;
        }
    if (raw) return;
    __syncthreads();
    if (warp < p.nq) { const float r = rinv(wss32(ys + warp * H, H, lane), H, q.eps); if (lane == 0) rs[warp] = r; }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        for (int k = 0; k < p.nq; k++) q.y[k][(size_t)t * H + i] = rr(__fmul_rn(q.w[k][i], __fmul_rn(ys[k * H + i], rs[k])), q.flow);
}
// ---- A3: router product (one warp per expert, cdot_w = ink_dense) + top-k (= ink_topk) in one block of 1024 per token;
// the order table is built in parallel (ord[rank of idx[k] among the selected ids] = k, as the serial loop of ink_topk)
struct RouteP { const float* W; const float* X; int n; TopP tp; };
extern "C" __global__ void __launch_bounds__(1024) ink_route(RouteP q) {
    const TopP& p = q.tp; const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float s[512], bb[512]; __shared__ int idx[64]; __shared__ float ssum;
    const float* x = q.X + (size_t)t * q.n;
    for (int e = warp; e < p.NE; e += nw) {
        const float d = cdot_w<float>(q.W + (size_t)e * q.n, x, q.n, lane);
        if (lane == 0) { s[e] = fm_sigmoidf(d); bb[e] = __fadd_rn(s[e], p.eb[e]); }
    }
    __syncthreads();
    for (int e = tid; e < p.NE; e += blockDim.x) {
        const float v = bb[e]; int rank = 0;
        for (int f = 0; f < p.NE; f++) { const float w = bb[f]; rank += (w > v) || (w == v && f < e); }
        if (rank < p.KK) idx[rank] = e;
    }
    __syncthreads();
    if (tid == 0) { float sum = 0.f; for (int k = 0; k < p.KK; k++) sum = __fadd_rn(sum, s[idx[k]]); ssum = sum; }
    __syncthreads();
    if (tid < p.KK) {
        const int k = tid, e = idx[k];
        p.sel[t * p.KK + k] = e; p.wt[t * p.KK + k] = __fmul_rn(__fdiv_rn(s[e], __fadd_rn(ssum, 1e-20f)), p.scale);
        if (p.cnt) atomicAdd(p.cnt + e, 1);
        int rank = 0; for (int j = 0; j < p.KK; j++) rank += idx[j] < e;
        p.ord[t * p.KK + rank] = k;
    }
}
// ---- A5b: w2 reduction + combine (= ink_red_comb) + post-MLP short conv (= ink_pconv mode 1), tokens in order per channel;
// log: same input log as ink_pconv (verification passes)
struct RedCombPCP { RedCombP r; const float* w; float* hist; int K, T; float dv; const float* res; float* out; float* log; };
extern "C" __global__ void ink_red_comb_pc(RedCombPCP q) {
    const RedCombP& r = q.r; const int i = blockIdx.x * blockDim.x + threadIdx.x, H = r.H, K = q.K; if (i >= H) return;
    if (q.log) for (int j = 0; j < K - 1; j++) q.log[(size_t)j * H + i] = q.hist[(size_t)j * H + i];
    for (int t = 0; t < q.T; t++) {
        float acc = 0.f;
        for (int k = 0; k < r.KK; k++) { const int s = r.ord[t * r.KK + k], pk = t * r.KK + s; acc = __fadd_rn(acc, __fmul_rn(pair_row(r.p, pk, i), r.wt[pk])); }
        const float x = rr(acc, r.flow); float s = 0.f;
        if (q.log) q.log[(size_t)(K - 1 + t) * H + i] = x;
        for (int j = 0; j < K - 1; j++) s = __fadd_rn(s, __fmul_rn(q.w[(size_t)i * K + j], q.hist[(size_t)j * H + i]));
        s = __fadd_rn(s, __fmul_rn(q.w[(size_t)i * K + K - 1], x));
        const float v = rr(__fdiv_rn(__fadd_rn(s, x), q.dv), r.flow);
        for (int j = 0; j + 1 < K - 1; j++) q.hist[(size_t)j * H + i] = q.hist[(size_t)(j + 1) * H + i];
        if (K > 1) q.hist[(size_t)(K - 2) * H + i] = x;
        const size_t o = (size_t)t * H + i;
        q.out[o] = rr(__fadd_rn(q.res[o], v), r.flow);
    }
}
)KERNEL" R"KERNEL(
// ---- B: attention. Key dot = cdot_s with 16-byte loads (8 bf16 or 4 f32 per load; same lanes, same order)
__device__ __forceinline__ float cdot_kv(const float* a, const void* kp, int n, int kv16) {
    float s[4][8];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int l = 0; l < 8; l++) s[q][l] = 0.f;
    float b[8]; int i = 0;
    for (; i + 32 <= n; i += 32)
#pragma unroll
        for (int q = 0; q < 4; q++) {
            if (kv16) { const uint4 v = *(const uint4*)((const u16*)kp + i + 8 * q);
                b[0] = __uint_as_float(v.x << 16); b[1] = __uint_as_float(v.x & 0xffff0000u); b[2] = __uint_as_float(v.y << 16); b[3] = __uint_as_float(v.y & 0xffff0000u);
                b[4] = __uint_as_float(v.z << 16); b[5] = __uint_as_float(v.z & 0xffff0000u); b[6] = __uint_as_float(v.w << 16); b[7] = __uint_as_float(v.w & 0xffff0000u); }
            else { const float4 u = *(const float4*)((const float*)kp + i + 8 * q), w = *(const float4*)((const float*)kp + i + 8 * q + 4);
                b[0] = u.x; b[1] = u.y; b[2] = u.z; b[3] = u.w; b[4] = w.x; b[5] = w.y; b[6] = w.z; b[7] = w.w; }
#pragma unroll
            for (int l = 0; l < 8; l++) s[q][l] = __fmaf_rn(a[i + 8 * q + l], b[l], s[q][l]);
        }
    for (; i < n; i += 8)
#pragma unroll
        for (int l = 0; l < 8; l++) s[0][l] = __fmaf_rn(a[i + l], kv16 ? ldw((const u16*)kp, i + l) : ((const float*)kp)[i + l], s[0][l]);
    float L[8];
#pragma unroll
    for (int l = 0; l < 8; l++) L[l] = __fadd_rn(__fadd_rn(s[0][l], s[1][l]), __fadd_rn(s[2][l], s[3][l]));
    return hsum8_(L);
}
__device__ __forceinline__ float attn_score(const AttnP& p, const float* qsh, const float* rs, int g, int pp, int kp) {
    const int KD = p.nkv * p.hd, d = pp - kp;
    const size_t ko = kv_row(p.pt, p.psh, p.cap, kp) * KD + (size_t)g * p.hd;
    const float dq = p.kv16 ? cdot_kv(qsh, (const u16*)p.kc + ko, p.hd, 1) : cdot_kv(qsh, p.kc + ko, p.hd, 0);
    float s = rr(__fmul_rn(rr(dq, p.flow), p.scale), p.flow);
    if (d < p.E) {
        float bb = 0.f;
        if (p.dr == 16) {
            float a[16], b[16];
#pragma unroll
            for (int r = 0; r < 16; r++) { a[r] = rs[r]; b[r] = p.proj[(size_t)r * p.E + d]; }
#pragma unroll
            for (int r = 0; r < 16; r++) bb = __fadd_rn(bb, __fmul_rn(a[r], b[r]));
        } else for (int r = 0; r < p.dr; r++) bb = __fadd_rn(bb, __fmul_rn(rs[r], p.proj[(size_t)r * p.E + d]));
        s = rr(__fadd_rn(s, rr(bb, p.flow)), p.flow);
    }
    return s;
}
// value block kb (keys kb*128 .. +127 of the query's range) of channel i: sum in key order, 8 values read ahead
__device__ __forceinline__ float attn_vblock(const AttnP& p, const float* S, int g, int lo, int nk, int kb, int i) {
    const int KD = p.nkv * p.hd, j1 = min(nk, kb * 128 + 128);
    int j = kb * 128, slot = (lo + j) % p.cap;
    const size_t vo = (size_t)g * p.hd + i; float s = 0.f;
    if (p.pt) {                                          // R1 paged KV: rows through the page table, same order of the sum
        for (; j + 8 <= j1; j += 8) {
            float v[8], pr[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const size_t r = kv_row(p.pt, p.psh, p.cap, lo + j + u);
                v[u] = p.kv16 ? ldw((const u16*)p.vc + vo, (int)(r * KD)) : p.vc[vo + r * KD]; pr[u] = S[j + u];
            }
#pragma unroll
            for (int u = 0; u < 8; u++) s = __fadd_rn(s, __fmul_rn(pr[u], v[u]));
        }
        for (; j < j1; j++) {
            const size_t r = kv_row(p.pt, p.psh, p.cap, lo + j);
            const float v = p.kv16 ? ldw((const u16*)p.vc + vo, (int)(r * KD)) : p.vc[vo + r * KD];
            s = __fadd_rn(s, __fmul_rn(S[j], v));
        }
        return s;
    }
    for (; j + 16 <= j1; j += 16) {
        float v[16], pr[16];
#pragma unroll
        for (int u = 0; u < 16; u++) {
            v[u] = p.kv16 ? ldw((const u16*)p.vc + vo, (int)((size_t)slot * KD)) : p.vc[vo + (size_t)slot * KD];
            pr[u] = S[j + u]; if (++slot == p.cap) slot = 0;
        }
#pragma unroll
        for (int u = 0; u < 16; u++) s = __fadd_rn(s, __fmul_rn(pr[u], v[u]));
    }
    for (; j < j1; j++) {
        const float v = p.kv16 ? ldw((const u16*)p.vc + vo, (int)((size_t)slot * KD)) : p.vc[vo + (size_t)slot * KD];
        s = __fadd_rn(s, __fmul_rn(S[j], v)); if (++slot == p.cap) slot = 0;
    }
    return s;
}
// one block per (token, head), 512 or 1024 threads: the operations of ink_attn
extern "C" __global__ void __launch_bounds__(1024) ink_attn_v(AttnP p) {
    const int b = blockIdx.x, t = b / p.nh, h = b % p.nh, g = h / (p.nh / p.nkv), QD = p.nh * p.hd;
    const int pp = p.pos[0] + t, lo = p.sl ? max(0, pp - p.window + 1) : 0, nk = pp - lo + 1;
    const float* q = p.Q + (size_t)t * QD + (size_t)h * p.hd; const float* rs = p.RS + ((size_t)t * p.nh + h) * p.dr;
    float* S = p.sc + (size_t)b * p.maxk;
    const float sink = p.SK[(size_t)t * p.nh + h];
    __shared__ float red[1024]; __shared__ float sden; __shared__ float qsh[512];
    for (int i = threadIdx.x; i < p.hd; i += blockDim.x) qsh[i] = q[i];
    __syncthreads();
    float mx = sink;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) { const float s = attn_score(p, qsh, rs, g, pp, lo + j); S[j] = s; mx = fmaxf(mx, s); }
    red[threadIdx.x] = mx; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = fm_expf(__fsub_rn(S[j], mx));
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x; float pl = 0.f;
        int j = lane;
        for (; j + 16 * 32 <= ((nk + 31) & ~31) && j + 15 * 32 < nk; j += 16 * 32) {
            float v[16];
#pragma unroll
            for (int k = 0; k < 16; k++) v[k] = S[j + 32 * k];
#pragma unroll
            for (int k = 0; k < 16; k++) pl = __fadd_rn(pl, v[k]);
        }
        for (; j < nk; j += 32) pl = __fadd_rn(pl, S[j]);
        float den = 0.f;
        for (int k = 0; k < 32; k++) { const float v = __shfl_sync(0xffffffffu, pl, k); den = k == 0 ? v : __fadd_rn(den, v); }
        if (lane == 0) sden = __fadd_rn(den, fm_expf(__fsub_rn(sink, mx)));
    }
    __syncthreads();
    const float den = sden;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = rr(__fdiv_rn(S[j], den), p.flow);
    __syncthreads();
    const int ng = blockDim.x / p.hd, grp = threadIdx.x / p.hd, i = threadIdx.x % p.hd, nb = (nk + 127) / 128;
    float* P = p.part + (size_t)b * p.nbmax * p.hd;
    if (grp < ng) for (int kb = grp; kb < nb; kb += ng) P[(size_t)kb * p.hd + i] = attn_vblock(p, S, g, lo, nk, kb, i);
    __syncthreads();
    if (threadIdx.x < p.hd) {
        float acc = P[i];
        for (int kb = 1; kb < nb; kb++) acc = __fadd_rn(acc, P[(size_t)kb * p.hd + i]);
        const float gt = p.G[(size_t)t * QD + (size_t)h * p.hd + i];
        p.core[(size_t)t * QD + (size_t)h * p.hd + i] = rr(__fmul_rn(rr(acc, p.flow), fm_sigmoidf(gt)), p.flow);
    }
}
// split over several blocks per (token, head) for long ranges; mxp / den: [T * nh * nsplit] / [T * nh * 2] scratch
struct AttnSP { AttnP a; float* mxp; float* den; int ks; };
// 1) scores of keys [y * ks, (y + 1) * ks) and their max (grid T * nh x nsplit, 512 threads)
extern "C" __global__ void __launch_bounds__(512) ink_attn_sc(AttnSP s) {
    const AttnP& p = s.a; const int b = blockIdx.x, t = b / p.nh, h = b % p.nh, g = h / (p.nh / p.nkv);
    const int pp = p.pos[0] + t, lo = p.sl ? max(0, pp - p.window + 1) : 0, nk = pp - lo + 1;
    const int j0 = blockIdx.y * s.ks, j1 = min(nk, j0 + s.ks);
    const float* rs = p.RS + ((size_t)t * p.nh + h) * p.dr; float* S = p.sc + (size_t)b * p.maxk;
    __shared__ float red[512]; __shared__ float qsh[512];
    for (int i = threadIdx.x; i < p.hd; i += blockDim.x) qsh[i] = p.Q[(size_t)t * p.nh * p.hd + (size_t)h * p.hd + i];
    __syncthreads();
    float mx = -__int_as_float(0x7f800000);
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) { const float v = attn_score(p, qsh, rs, g, pp, lo + j); S[j] = v; mx = fmaxf(mx, v); }
    red[threadIdx.x] = mx; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    if (threadIdx.x == 0) s.mxp[(size_t)b * gridDim.y + blockIdx.y] = red[0];
}
// 2) max over the splits and the sink, exp of every score, denominator (32 interleaved partials, one warp, CPU order),
// probabilities (grid T * nh, 1024 threads)
extern "C" __global__ void __launch_bounds__(1024) ink_attn_den(AttnSP s, int nsplit) {
    const AttnP& p = s.a; const int b = blockIdx.x, t = b / p.nh, h = b % p.nh;
    const int pp = p.pos[0] + t, lo = p.sl ? max(0, pp - p.window + 1) : 0, nk = pp - lo + 1;
    float* S = p.sc + (size_t)b * p.maxk; const float sink = p.SK[(size_t)t * p.nh + h];
    __shared__ float smx, sden;
    if (threadIdx.x == 0) { float m = sink; for (int k = 0; k < nsplit; k++) m = fmaxf(m, s.mxp[(size_t)b * nsplit + k]); smx = m; }
    __syncthreads();
    const float mx = smx;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = fm_expf(__fsub_rn(S[j], mx));
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x; float pl = 0.f; int j = lane;
        for (; j + 32 * 7 < nk; j += 32 * 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; u++) v[u] = S[j + 32 * u];
#pragma unroll
            for (int u = 0; u < 8; u++) pl = __fadd_rn(pl, v[u]);
        }
        for (; j < nk; j += 32) pl = __fadd_rn(pl, S[j]);
        float den = 0.f;
        for (int k = 0; k < 32; k++) { const float v = __shfl_sync(0xffffffffu, pl, k); den = k == 0 ? v : __fadd_rn(den, v); }
        if (lane == 0) sden = __fadd_rn(den, fm_expf(__fsub_rn(sink, mx)));
    }
    __syncthreads();
    const float den = sden;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = rr(__fdiv_rn(S[j], den), p.flow);
}
// 3) value blocks (grid T * nh x ceil(nb / groups), blockDim = groups * hd)
extern "C" __global__ void __launch_bounds__(512) ink_attn_val(AttnSP s) {
    const AttnP& p = s.a; const int b = blockIdx.x, t = b / p.nh, h = b % p.nh, g = h / (p.nh / p.nkv);
    const int pp = p.pos[0] + t, lo = p.sl ? max(0, pp - p.window + 1) : 0, nk = pp - lo + 1, nb = (nk + 127) / 128;
    const int ng = blockDim.x / p.hd, kb = blockIdx.y * ng + threadIdx.x / p.hd, i = threadIdx.x % p.hd;
    if (threadIdx.x >= ng * p.hd || kb >= nb) return;
    p.part[(size_t)b * p.nbmax * p.hd + (size_t)kb * p.hd + i] = attn_vblock(p, p.sc + (size_t)b * p.maxk, g, lo, nk, kb, i);
}
// 4) block sums in block order, output gate (grid T * nh, hd threads)
extern "C" __global__ void __launch_bounds__(512) ink_attn_fin(AttnSP s) {
    const AttnP& p = s.a; const int b = blockIdx.x, t = b / p.nh, h = b % p.nh, QD = p.nh * p.hd, i = threadIdx.x;
    const int pp = p.pos[0] + t, lo = p.sl ? max(0, pp - p.window + 1) : 0, nk = pp - lo + 1, nb = (nk + 127) / 128;
    if (i >= p.hd) return;
    const float* P = p.part + (size_t)b * p.nbmax * p.hd;
    float acc = P[i];
    for (int kb = 1; kb < nb; kb++) acc = __fadd_rn(acc, P[(size_t)kb * p.hd + i]);
    const float gt = p.G[(size_t)t * QD + (size_t)h * p.hd + i];
    p.core[(size_t)t * QD + (size_t)h * p.hd + i] = rr(__fmul_rn(rr(acc, p.flow), fm_sigmoidf(gt)), p.flow);
}
)KERNEL";

// host mirrors
struct MsgP3H { MsgPH g[3]; };
struct BarMPH { BarPH b; int ostride; };
struct BarNPH { BarPH b; CUdeviceptr w[3], y[3]; float eps; int flow; CUdeviceptr cx, cw, chist; int K, boundary; float dv; CUdeviceptr ch, cres; };
struct RoutePH { CUdeviceptr W, X; int n; TopPH tp; };
struct RedCombPCPH { RedCombPH r; CUdeviceptr w, hist; int K, T; float dv; CUdeviceptr res, out, log; };
struct AttnSPH { AttnPH a; CUdeviceptr mxp, den; int ks; };

// switches (read once per process; fm_ink_set_fast overrides): bit 0 MSG3, 1 MBAR, 2 ROUTE, 3 BARN, 4 PCF, 5 ATTN
struct InkFast { int bits = -1; int split = 4096; };
static InkFast g_ink_fast;
static int ink_fast_bits() {
    if (g_ink_fast.bits >= 0) return g_ink_fast.bits;
    auto on = [](const char* n, bool def) { const char* e = getenv(n); return e ? e[0] != '0' : def; };
    const bool all = on("FORMIC_INK_FAST", false);
    int b = 0; const char* names[8] = { "FORMIC_INK_MSG3", "FORMIC_INK_MBAR", "FORMIC_INK_ROUTE", "FORMIC_INK_BARN", "FORMIC_INK_PCF", "FORMIC_INK_ATTN", "FORMIC_INK_GROUP", "FORMIC_INK_PAR" };
    for (int k = 0; k < 8; k++) if (on(names[k], all)) b |= 1 << k;     // bit 6 (64) GROUP, bit 7 (128) PAR (ink_group.inc)
    if (const char* e = getenv("FORMIC_INK_ATTN_SPLIT")) g_ink_fast.split = std::max(128, atoi(e));
    g_ink_fast.bits = b; return b;
}
// attention variant bucket of a pass ending at position `end` (part of the CUDA graph key): 2 = beyond the split threshold
// (split path for the layers whose range can exceed it), 1 = beyond 512 keys (1024 threads), 0 = otherwise
// phase 1b (ink_group.inc): stages of the cp.async expert kernel, 0 = off (FORMIC_INK_FWP; fm_ink_set_fwp)
static int g_ink_fwp = -1;
static int ink_fwp_stages() { if (g_ink_fwp < 0) { const char* e = getenv("FORMIC_INK_FWP"); g_ink_fwp = e ? atoi(e) : 0; } return g_ink_fwp; }
static bool g_ink_ag = false;                       // attention by groups of heads (ink_attng.inc): bucket = 3 + k for ends up to 1024 << k
static int ink_attn_bucket(int end) {
    if (g_ink_ag) { int k = 0; while ((1024 << k) < end) k++; return 3 + k; }
    if (!(ink_fast_bits() & 32)) return 0; return end > g_ink_fast.split ? 2 : end > 512 ? 1 : 0;
}
