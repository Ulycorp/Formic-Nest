// ink.inc -- Inkling 2 Mini (transformers `inkling2_loop`) text graph on the Formic core (included at the end of
// formic_core.cpp). The Qwen3.5 graph above is not touched: the Inkling model is a Model (so every generic entry point
// -- FV2 build/attach/verify, GPU placement, linears -- works on it) extended with its own layers, state and forward.
//
// Numeric flow (c.bf16_flow = 1, default): the dtype flow of transformers run with dtype=bfloat16 -- every tensor that is
// bfloat16 there is rounded to bfloat16 (RNE) at the same point; the fp32 islands (block attention residuals, message
// gates, router, convolutions, softmax) stay fp32. bf16_flow = 0: no rounding outside the linears (whose outputs are
// always bf16(fp32 sum), a property of the shared GEMV kernels). Reference: formic/ink/ref.py (NumPy oracle).
//
// Execution order of one forward: layers [0, loop_start) ; loop layers pass 0 ; passes 1..P-1 (restart from the pre-loop
// states, messages from the previous pass) ; layers [loop_end, L). Each (layer, pass) is an "application" with its own
// KV cache and convolution histories (48 for the real model). Sliding layers keep a ring of window + chunk positions.
#include "ink_math.h"
#include "vis_math.h"     // W5: portable erf (exact GELU of the vision tower)
INK_MATH_FUNCS(static inline)

struct fm_ink_config {
    int32_t hidden, n_layers, vocab, vocab_out, n_heads, n_kv, head_dim, swa_heads, swa_kv, swa_head_dim, window, d_rel;
    int32_t conv_k, block, n_exp, top_k, inter, loop_start, loop_end, passes, gate_rank, bf16_flow, chunk, pad;
    float eps, qk_clip, rel_clip, log_floor, log_alpha, gate_cap, up_cap, route_scale, logit_cap, fpad[7];
    int32_t sliding[128];
};

struct InkMsg { std::vector<float> down, forget, msg; };      // down [rank x 2H], forget / msg [H x rank]
struct InkLayer {
    bool sl = true, loop = false; int nh = 0, nkv = 0, hd = 0, E = 0, nq = 1, idx = 0;
    mutable std::vector<uint64_t> cnt;                                        // expert selections (tokens x passes), CPU graph
    FE8 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *rel = nullptr;
    std::vector<FE8*> w13, w2;
    std::vector<float> qscale, relscale, relproj, sink;                       // relproj [d_rel x E], sink [nh x H]
    std::vector<uint16_t> ogate;                                              // o_proj.gate_proj [nh*hd x H], bf16 bits
    std::vector<float> kconv, vconv, kstat, vstat, kwp, vwp;                  // conv [C x K] / static [K x C] / wproj [nkv*K x H]
    std::vector<float> in_ln, q_ln, k_ln, v_ln, post_ln, pa_conv, pm_conv;   // convs [H x K]
    std::vector<float> attn_q, mlp_q, router, ebias;                          // attn_q [nq x H], router [n_exp x H]
    InkMsg mg[4];                                                             // q, k, v, mlp (loop layers)
};

struct InkGpu; struct InkGState;
struct InkVision;                                                         // W5 vision tower (ink_vision_kernels.inc)
struct InkModel : Model {
    fm_ink_config c{};
    InkVision* vis = nullptr;
    InkGpu* ig = nullptr; bool use_gpu = false, ink_graphs = true;     // GPU graph (ink_gpu.inc)
    bool kv32 = false;                                                    // keep the KV caches in fp32 (fm_ink_set_kv32, tests)
    std::vector<InkLayer> L;
    FE8* unembed = nullptr;
    std::vector<float> embed_norm, final_norm, final_q, msg_q;               // msg_q [n_loop x 4 x H]
    struct App { int layer, pass; };
    std::vector<App> apps;
    double t_attn = 0, t_moe = 0, t_small = 0;
};

struct InkState {
    int max_ctx = 0, pos = 0;
    std::vector<int> cap;                                                     // ring capacity per application
    std::vector<std::vector<float>> kc, vc, kh, vh, pah, pmh;                 // KV [cap x nkv*hd]; conv histories [(K-1) x C]
    bool kv16 = false; std::vector<std::vector<uint16_t>> kc16, vc16;         // KV as bf16 bits (bf16 flow: the values are bf16, lossless)
    InkGState* g = nullptr; bool g_zero = true;                              // device state of the GPU graph (authoritative when used)
    bool want_paged = false;                                                  // R1: its GPU state takes the global KV from the pool
    ~InkState();
};

static const int INK_KB = 128;                       // keys per block of the attention value sums (CPU and GPU order)
static const int INK_PAGE = 256;                     // R1: rows per KV page (paged GPU states; snapshot chunks)
static void ink_pages_trim(InkState& S, int end);
static inline InkModel& INK(void* p) { return *static_cast<InkModel*>((Model*)p); }
static inline float ink_r(const InkModel& m, float x) { return m.c.bf16_flow ? bf16r(x) : x; }

// ------------------------------------------------------------------------------------------------ small dense products
// Y[t*ldy + r] = (round?) sum_i W[r*n + i] * X[t*ldx + i], fp32 accumulation (8-lane dot when n % 8 == 0)
static inline float ink_dot(const float* a, const float* b, int n) {
    if ((n & 7) == 0) return dot_f32(a, b, n);
    float s = 0.f; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}
static void ink_dense(InkModel& m, const float* W, int rows, int n, const float* X, int ldx, int T, float* Y, int ldy, bool round) {
    const int RB = 32, nb = (rows + RB - 1) / RB;
    auto task = [&](int b, int) {
        for (int r = b * RB; r < std::min(rows, (b + 1) * RB); r++)
            for (int t = 0; t < T; t++) { float v = ink_dot(W + (size_t)r * n, X + (size_t)t * ldx, n); Y[(size_t)t * ldy + r] = round ? ink_r(m, v) : v; }
    };
    if ((double)rows * n * T < 262144.0) for (int b = 0; b < nb; b++) task(b, 0); else m.pool->run(nb, task);
}
static void ink_dense_bf16(InkModel& m, const uint16_t* W, int rows, int n, const float* X, int ldx, int T, float* Y, int ldy, bool round) {
    const int RB = 32, nb = (rows + RB - 1) / RB;
    auto task = [&](int b, int) {
        std::vector<float> w(n);
        for (int r = b * RB; r < std::min(rows, (b + 1) * RB); r++) {
            const uint16_t* wr = W + (size_t)r * n; for (int i = 0; i < n; i++) w[i] = bf16tof(wr[i]);
            for (int t = 0; t < T; t++) { float v = ink_dot(w.data(), X + (size_t)t * ldx, n); Y[(size_t)t * ldy + r] = round ? ink_r(m, v) : v; }
        }
    };
    if ((double)rows * n * T < 262144.0) for (int b = 0; b < nb; b++) task(b, 0); else m.pool->run(nb, task);
}

// ------------------------------------------------------------------------------------------------ per-token building blocks
static inline float ink_rinv(const float* x, int n, float eps) { return 1.0f / sqrtf(sumsq32(x, n) / (float)n + eps); }
// Inkling2LoopRMSNorm without the final cast: y = w * (x * rsqrt(mean(x^2) + eps)), fp32
static inline void ink_rms_w(const float* x, const float* w, float* y, int n, float eps) {
    float r = ink_rinv(x, n, eps); for (int i = 0; i < n; i++) y[i] = w[i] * (x[i] * r);
}
static inline void ink_unw(const float* x, float* y, int n, float eps) { float r = ink_rinv(x, n, eps); for (int i = 0; i < n; i++) y[i] = x[i] * r; }
// block attention residual of one token: queries Q [nq x H] over the normed states [S_0..S_{ns-1}, partial]
static void ink_bar(const float* const* st, int ns, const float* partial, const float* Q, int nq, int H, float* const* out, std::vector<float>& tmp) {
    const int n = ns + 1; tmp.resize((size_t)n * H);
    for (int j = 0; j < n; j++) ink_unw(j < ns ? st[j] : partial, tmp.data() + (size_t)j * H, H, 1e-6f);
    const float sc = (float)(1.0 / sqrt((double)H));
    for (int q = 0; q < nq; q++) {
        float s[16], mx = -FM_INF;
        for (int j = 0; j < n; j++) { s[j] = ink_dot(Q + (size_t)q * H, tmp.data() + (size_t)j * H, H) * sc; mx = std::max(mx, s[j]); }
        float den = 0.f; for (int j = 0; j < n; j++) { s[j] = fm_expf(s[j] - mx); den += s[j]; }
        float* o = out[q]; for (int i = 0; i < H; i++) o[i] = 0.f;
        for (int j = 0; j < n; j++) { const float p = s[j] / den; const float* S = tmp.data() + (size_t)j * H; for (int i = 0; i < H; i++) o[i] += p * S[i]; }
    }
}
// message gate of one token: (1 - tanh(F g)) * h + tanh(M g) * m, g = bf16(down(bf16([unw(h), unw(m)])))
static void ink_msg(const InkModel& m, const InkMsg& G, const float* h, const float* msg, float* out, std::vector<float>& tmp) {
    const int H = m.c.hidden, R = m.c.gate_rank; tmp.resize((size_t)2 * H + R);
    float* g2 = tmp.data(); float* gd = g2 + 2 * H;
    ink_unw(h, g2, H, m.c.eps); ink_unw(msg, g2 + H, H, m.c.eps);
    for (int i = 0; i < 2 * H; i++) g2[i] = ink_r(m, g2[i]);
    for (int r = 0; r < R; r++) gd[r] = ink_r(m, ink_dot(G.down.data() + (size_t)r * 2 * H, g2, 2 * H));
    for (int i = 0; i < H; i++) {
        const float f = ink_tanhf(ink_dot(G.forget.data() + (size_t)i * R, gd, R)), g = ink_tanhf(ink_dot(G.msg.data() + (size_t)i * R, gd, R));
        out[i] = (1.0f - f) * h[i] + g * msg[i];
    }
}
// causal depthwise conv of one token over [history (K-1, oldest first), x]; w [C x K] (w[K-1] = current token);
// out = (conv + x) / sqrt(K + 1); the history is shifted by one (x appended)
static void ink_sconv(const InkModel& m, const float* w, int C, int K, float* hist, const float* x, float* out) {
    const float dv = (float)sqrt((double)(K + 1));
    for (int c = 0; c < C; c++) {
        const float* wc = w + (size_t)c * K; float s = 0.f;
        for (int j = 0; j < K - 1; j++) s += wc[j] * hist[(size_t)j * C + c];
        s += wc[K - 1] * x[c];
        out[c] = ink_r(m, (s + x[c]) / dv);
    }
    if (K > 1) { memmove(hist, hist + C, sizeof(float) * (size_t)(K - 2) * C); memcpy(hist + (size_t)(K - 2) * C, x, sizeof(float) * C); }
}
// dynamic conv (full layers): taps[h][d][lag] = static[lag][h*hd+d] + dyn[h*K + lag]; lag 0 = current token
static void ink_dconv(const InkModel& m, const float* stat, const float* dyn, int nheads, int C, int K, float* hist, const float* x, float* out) {
    const int hd = C / nheads; const float dv = (float)sqrt((double)(2 * K + 1));
    for (int c = 0; c < C; c++) {
        const int h = c / hd; float s = 0.f;
        for (int lag = 0; lag < K; lag++) {
            const float xv = lag == 0 ? x[c] : hist[(size_t)(K - 1 - lag) * C + c];
            s += xv * (stat[(size_t)lag * C + c] + dyn[(size_t)h * K + lag]);
        }
        out[c] = ink_r(m, (s + x[c]) / dv);
    }
    if (K > 1) { memmove(hist, hist + C, sizeof(float) * (size_t)(K - 2) * C); memcpy(hist + (size_t)(K - 2) * C, x, sizeof(float) * C); }
}
static inline float ink_tau(const InkModel& m, int pos) {
    const float v = std::max((float)(pos + 1) / m.c.log_floor, 1.0f);
    return 1.0f + m.c.log_alpha * fm_logf(v);
}
static inline float ink_softcap(float x, float c) { return ink_tanhf(x / c) * c; }

// ------------------------------------------------------------------------------------------------ attention of one application
static void ink_attention(InkModel& m, InkState& S, int a, const InkLayer& Ly, const float* qin, const float* kin, const float* vin, int T, float* Out) {
    const fm_ink_config& c = m.c; const int H = c.hidden, nh = Ly.nh, nkv = Ly.nkv, hd = Ly.hd, K = c.conv_k, E = Ly.E, dr = c.d_rel;
    const int QD = nh * hd, KD = nkv * hd;
    std::vector<float> Q((size_t)T * QD), Kp((size_t)T * KD), Vp((size_t)T * KD), RS((size_t)T * nh * dr);
    LinJob jobs[4] = { { Ly.q, qin, H, Q.data(), QD }, { Ly.k, kin, H, Kp.data(), KD }, { Ly.v, vin, H, Vp.data(), KD }, { Ly.rel, qin, H, RS.data(), nh * dr } };
    run_linears(m, jobs, 4, T);
    double t0 = now_s();
    std::vector<float> G((size_t)T * QD), SK((size_t)T * nh), DK, DV;
    ink_dense_bf16(m, Ly.ogate.data(), QD, H, qin, H, T, G.data(), QD, true);
    ink_dense(m, Ly.sink.data(), nh, H, qin, H, T, SK.data(), nh, true);
    if (!Ly.sl) {
        DK.resize((size_t)T * nkv * K); DV.resize((size_t)T * nkv * K);
        ink_dense(m, Ly.kwp.data(), nkv * K, H, kin, H, T, DK.data(), nkv * K, true);
        ink_dense(m, Ly.vwp.data(), nkv * K, H, vin, H, T, DV.data(), nkv * K, true);
    }
    const int cap = S.cap[a];
    std::vector<float> kx(KD), vx(KD);
    for (int t = 0; t < T; t++) {
        const int p = S.pos + t; const float tau = ink_tau(m, p);
        float* q = Q.data() + (size_t)t * QD;
        for (int h = 0; h < nh; h++) {                         // queries: (Log)ScaledL2Clip
            float* y = q + (size_t)h * hd; float ss = 0.f;
            for (int i = 0; i < hd; i++) { y[i] = y[i] * Ly.qscale[(size_t)h * hd + i]; ss += y[i] * y[i]; }
            const float f = std::min(c.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f);
            for (int i = 0; i < hd; i++) { y[i] = ink_r(m, y[i] * f); if (!Ly.sl) y[i] = ink_r(m, y[i] * tau); }
        }
        float* rs = RS.data() + (size_t)t * nh * dr;
        for (int h = 0; h < nh; h++) {                         // relative states
            float* y = rs + (size_t)h * dr; float ss = 0.f;
            for (int i = 0; i < dr; i++) { y[i] = y[i] * Ly.relscale[(size_t)h * dr + i]; ss += y[i] * y[i]; }
            const float f = std::min(c.rel_clip / (sqrtf(ss) + 1e-6f), 1.0f);
            for (int i = 0; i < dr; i++) { y[i] = ink_r(m, y[i] * f); if (!Ly.sl) y[i] = ink_r(m, y[i] * tau); }
        }
        // keys / values: short convolution (static or dynamic), then L2 clip (keys) / unweighted RMSNorm (values)
        if (Ly.sl) {
            ink_sconv(m, Ly.kconv.data(), KD, K, S.kh[a].data(), Kp.data() + (size_t)t * KD, kx.data());
            ink_sconv(m, Ly.vconv.data(), KD, K, S.vh[a].data(), Vp.data() + (size_t)t * KD, vx.data());
        } else {
            ink_dconv(m, Ly.kstat.data(), DK.data() + (size_t)t * nkv * K, nkv, KD, K, S.kh[a].data(), Kp.data() + (size_t)t * KD, kx.data());
            ink_dconv(m, Ly.vstat.data(), DV.data() + (size_t)t * nkv * K, nkv, KD, K, S.vh[a].data(), Vp.data() + (size_t)t * KD, vx.data());
        }
        const size_t so = (size_t)(p % cap) * KD;
        for (int g = 0; g < nkv; g++) {
            const float* kk = kx.data() + (size_t)g * hd; float ss = 0.f;
            for (int i = 0; i < hd; i++) ss += kk[i] * kk[i];
            const float f = std::min(c.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f);
            const float r = ink_rinv(vx.data() + (size_t)g * hd, hd, c.eps);
            for (int i = 0; i < hd; i++) {
                const float kv = ink_r(m, kk[i] * f), vv = ink_r(m, vx[(size_t)g * hd + i] * r); const size_t o = so + (size_t)g * hd + i;
                if (S.kv16) { S.kc16[a][o] = bf16bits(kv); S.vc16[a][o] = bf16bits(vv); } else { S.kc[a][o] = kv; S.vc[a][o] = vv; }
            }
        }
    }
    // scores, sinks, softmax, values (per query token and head)
    std::vector<float> core((size_t)T * QD);
    const float scale = (float)(1.0 / sqrt((double)hd)); const int grp = nh / nkv;
    m.pool->run(T * nh, [&](int job, int) {
        const int t = job / nh, h = job % nh, g = h / grp, p = S.pos + t;
        const int lo = Ly.sl ? std::max(0, p - c.window + 1) : 0, nk = p - lo + 1;
        const float* q = Q.data() + (size_t)t * QD + (size_t)h * hd; const float* rs = RS.data() + ((size_t)t * nh + h) * dr;
        std::vector<float> sc(nk); float mx = SK[(size_t)t * nh + h]; float kb[512];
        for (int j = 0; j < nk; j++) {
            const int kp = lo + j, d = p - kp; const size_t ko = (size_t)(kp % cap) * KD + (size_t)g * hd;
            const float* kr;
            if (S.kv16) { const uint16_t* k16 = S.kc16[a].data() + ko; for (int i = 0; i < hd; i++) kb[i] = bf16tof(k16[i]); kr = kb; } else kr = S.kc[a].data() + ko;
            float s = ink_r(m, ink_r(m, ink_dot(q, kr, hd)) * scale);
            if (d < E) { float b = 0.f; for (int r = 0; r < dr; r++) b += rs[r] * Ly.relproj[(size_t)r * E + d]; s = ink_r(m, s + ink_r(m, b)); }
            sc[j] = s; mx = std::max(mx, s);
        }
        // denominator: 32 interleaved partial sums (key j -> partial j % 32), combined in ascending order, then the sink
        // (the GPU kernel reproduces this order with one warp)
        float pp[32] = { 0 };
        for (int j = 0; j < nk; j++) { sc[j] = fm_expf(sc[j] - mx); pp[j & 31] = pp[j & 31] + sc[j]; }
        float den = pp[0]; for (int k = 1; k < 32; k++) den = den + pp[k];
        den += fm_expf(SK[(size_t)t * nh + h] - mx);
        // values: blocks of INK_KB keys summed in key order inside each block, then the block sums added in block order
        // (the GPU kernel computes the blocks in parallel)
        float acc[512], part[512];
        for (int b0 = 0; b0 < nk; b0 += INK_KB) {
            for (int i = 0; i < hd; i++) part[i] = 0.f;
            for (int j = b0; j < std::min(nk, b0 + INK_KB); j++) {
                const float pr = ink_r(m, sc[j] / den); const size_t vo = (size_t)((lo + j) % cap) * KD + (size_t)g * hd;
                if (S.kv16) { const uint16_t* v16 = S.vc16[a].data() + vo; for (int i = 0; i < hd; i++) part[i] += pr * bf16tof(v16[i]); }
                else { const float* vr = S.vc[a].data() + vo; for (int i = 0; i < hd; i++) part[i] += pr * vr[i]; }
            }
            for (int i = 0; i < hd; i++) acc[i] = b0 == 0 ? part[i] : acc[i] + part[i];
        }
        const float* gt = G.data() + (size_t)t * QD + (size_t)h * hd; float* o = core.data() + (size_t)t * QD + (size_t)h * hd;
        for (int i = 0; i < hd; i++) o[i] = ink_r(m, ink_r(m, acc[i]) * fm_sigmoidf(gt[i]));
    });
    m.t_attn += now_s() - t0;
    LinJob jo{ Ly.o, core.data(), QD, Out, H };
    run_linears(m, &jo, 1, T);
}

// ------------------------------------------------------------------------------------------------ sparse MoE
static void ink_moe(InkModel& m, const InkLayer& Ly, const float* X, int T, float* Out) {
    const fm_ink_config& c = m.c; const int H = c.hidden, I = c.inter, NE = c.n_exp, KK = c.top_k;
    double t0 = now_s();
    std::vector<float> lg((size_t)T * NE);
    ink_dense(m, Ly.router.data(), NE, H, X, H, T, lg.data(), NE, false);
    std::vector<int> sel((size_t)T * KK); std::vector<float> wt((size_t)T * KK);
    for (int t = 0; t < T; t++) {
        float s[512], b[512]; int idx[512];
        for (int e = 0; e < NE; e++) { s[e] = fm_sigmoidf(lg[(size_t)t * NE + e]); b[e] = s[e] + Ly.ebias[e]; idx[e] = e; }
        std::partial_sort(idx, idx + KK, idx + NE, [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); });
        float sum = 0.f; for (int k = 0; k < KK; k++) sum += s[idx[k]];
        for (int k = 0; k < KK; k++) { sel[(size_t)t * KK + k] = idx[k]; wt[(size_t)t * KK + k] = s[idx[k]] / (sum + 1e-20f) * c.route_scale; Ly.cnt[idx[k]]++; }
    }
    // tokens per expert, then experts grouped by token count (one run_linears per count: the kernels need one T per call)
    std::vector<std::vector<int>> toks(NE), slot(NE);
    for (int t = 0; t < T; t++) for (int k = 0; k < KK; k++) { int e = sel[(size_t)t * KK + k]; toks[e].push_back(t); slot[e].push_back(k); }
    std::vector<std::vector<float>> xin(NE), gu(NE), act(NE), dn(NE);
    std::map<int, std::vector<int>> bycount;
    for (int e = 0; e < NE; e++) if (!toks[e].empty()) {
        const int n = (int)toks[e].size(); bycount[n].push_back(e);
        xin[e].resize((size_t)n * H); for (int j = 0; j < n; j++) memcpy(xin[e].data() + (size_t)j * H, X + (size_t)toks[e][j] * H, 4 * H);
        gu[e].resize((size_t)n * 2 * I); act[e].resize((size_t)n * I); dn[e].resize((size_t)n * H);
    }
    m.t_moe += now_s() - t0;
    for (auto& kv : bycount) {
        std::vector<LinJob> js; for (int e : kv.second) js.push_back({ Ly.w13[e], xin[e].data(), H, gu[e].data(), 2 * I });
        run_linears(m, js.data(), (int)js.size(), kv.first);
    }
    t0 = now_s();
    for (int e = 0; e < NE; e++) for (size_t j = 0; j < toks[e].size(); j++) {
        const float* g = gu[e].data() + j * 2 * I; const float* u = g + I; float* o = act[e].data() + j * I;
        for (int i = 0; i < I; i++) o[i] = ink_r(m, ink_softcap(g[i], c.gate_cap) * fm_sigmoidf(g[i]) * ink_softcap(u[i], c.up_cap));
    }
    m.t_moe += now_s() - t0;
    for (auto& kv : bycount) {
        std::vector<LinJob> js; for (int e : kv.second) js.push_back({ Ly.w2[e], act[e].data(), I, dn[e].data(), H });
        run_linears(m, js.data(), (int)js.size(), kv.first);
    }
    t0 = now_s();
    std::vector<float> acc((size_t)T * H, 0.f);
    for (int e = 0; e < NE; e++) for (size_t j = 0; j < toks[e].size(); j++) {        // ascending expert order per token
        const int t = toks[e][j]; const float w = wt[(size_t)t * KK + slot[e][j]];
        const float* d = dn[e].data() + j * H; float* a = acc.data() + (size_t)t * H;
        for (int i = 0; i < H; i++) a[i] += d[i] * w;
    }
    for (size_t i = 0; i < (size_t)T * H; i++) Out[i] = ink_r(m, acc[i]);
    m.t_moe += now_s() - t0;
}

// ------------------------------------------------------------------------------------------------ one decoder layer application
typedef std::vector<std::vector<float>> InkStates;     // block states, each [T x H]

static void ink_layer(InkModel& m, InkState& S, int a, int i, const float* h, const InkStates& bs, const InkStates* msg, int T, float* out) {
    const fm_ink_config& c = m.c; const InkLayer& Ly = m.L[i]; const int H = c.hidden; const bool boundary = i % c.block == 0;
    double t0 = now_s();
    std::vector<float> qin((size_t)T * H), kin, vin;
    const bool shared = Ly.sl && !msg;                  // sliding layer without messages: q = k = v input
    if (!shared) { kin.resize((size_t)T * H); vin.resize((size_t)T * H); }
    m.pool->run(T, [&](int t, int) {
        std::vector<float> tmp, x0(H), x1(H), x2(H), g(H);
        const float* ht = h + (size_t)t * H;
        std::vector<const float*> st; for (auto& b : bs) st.push_back(b.data() + (size_t)t * H);
        float* qd = qin.data() + (size_t)t * H;
        if (Ly.sl) {
            const float* x = ht;
            if (i > 0) { float* o[1] = { x0.data() }; ink_bar(st.data(), (int)st.size(), ht, Ly.attn_q.data(), 1, H, o, tmp); x = x0.data(); }
            if (!msg) { ink_rms_w(x, Ly.in_ln.data(), qd, H, c.eps); for (int k = 0; k < H; k++) qd[k] = ink_r(m, qd[k]); }
            else {
                float* dst[3] = { qd, kin.data() + (size_t)t * H, vin.data() + (size_t)t * H };
                for (int u = 0; u < 3; u++) {
                    ink_msg(m, Ly.mg[u], x, (*msg)[u].data() + (size_t)t * H, g.data(), tmp);
                    ink_rms_w(g.data(), Ly.in_ln.data(), dst[u], H, c.eps); for (int k = 0; k < H; k++) dst[u][k] = ink_r(m, dst[u][k]);
                }
            }
        } else {
            const float* xs[3] = { ht, ht, ht };
            if (i > 0) { float* o[3] = { x0.data(), x1.data(), x2.data() }; ink_bar(st.data(), (int)st.size(), ht, Ly.attn_q.data(), 3, H, o, tmp); xs[0] = x0.data(); xs[1] = x1.data(); xs[2] = x2.data(); }
            const std::vector<float>* lns[3] = { &Ly.q_ln, &Ly.k_ln, &Ly.v_ln };
            float* dst[3] = { qd, kin.data() + (size_t)t * H, vin.data() + (size_t)t * H };
            for (int u = 0; u < 3; u++) {
                const float* x = xs[u];
                if (msg) { ink_msg(m, Ly.mg[u], x, (*msg)[u].data() + (size_t)t * H, g.data(), tmp); x = g.data(); }
                ink_rms_w(x, lns[u]->data(), dst[u], H, c.eps); for (int k = 0; k < H; k++) dst[u][k] = ink_r(m, dst[u][k]);
            }
        }
    });
    m.t_small += now_s() - t0;
    std::vector<float> at((size_t)T * H);
    ink_attention(m, S, a, Ly, qin.data(), shared ? qin.data() : kin.data(), shared ? qin.data() : vin.data(), T, at.data());
    t0 = now_s();
    std::vector<float> ac((size_t)T * H), res((size_t)T * H), xn((size_t)T * H);
    for (int t = 0; t < T; t++) ink_sconv(m, Ly.pa_conv.data(), H, c.conv_k, S.pah[a].data(), at.data() + (size_t)t * H, ac.data() + (size_t)t * H);
    for (size_t k = 0; k < (size_t)T * H; k++) res[k] = boundary ? ac[k] : h[k] + ac[k];
    m.pool->run(T, [&](int t, int) {
        std::vector<float> tmp, mi(H), g(H);
        std::vector<const float*> st; for (auto& b : bs) st.push_back(b.data() + (size_t)t * H);
        if (boundary) st.push_back(h + (size_t)t * H);
        float* o[1] = { mi.data() };
        ink_bar(st.data(), (int)st.size(), res.data() + (size_t)t * H, Ly.mlp_q.data(), 1, H, o, tmp);
        const float* x = mi.data();
        if (msg) { ink_msg(m, Ly.mg[3], x, (*msg)[3].data() + (size_t)t * H, g.data(), tmp); x = g.data(); }
        float* d = xn.data() + (size_t)t * H; ink_rms_w(x, Ly.post_ln.data(), d, H, c.eps); for (int k = 0; k < H; k++) d[k] = ink_r(m, d[k]);
    });
    m.t_small += now_s() - t0;
    std::vector<float> mo((size_t)T * H);
    ink_moe(m, Ly, xn.data(), T, mo.data());
    t0 = now_s();
    for (int t = 0; t < T; t++) {
        float* o = out + (size_t)t * H; ink_sconv(m, Ly.pm_conv.data(), H, c.conv_k, S.pmh[a].data(), mo.data() + (size_t)t * H, o);
        for (int k = 0; k < H; k++) o[k] = ink_r(m, res[(size_t)t * H + k] + o[k]);
    }
    m.t_small += now_s() - t0;
}

// ------------------------------------------------------------------------------------------------ forward of one chunk
// W5: image vectors armed for the next forward call (fm_ink_mm_arm): token t of the call takes row map[t] of rows (H floats,
// already in the flow's precision) instead of its normalised embedding (transformers: masked_scatter after the embedding norm)
struct InkMM { std::vector<float> rows; std::vector<int32_t> map; };
static thread_local InkMM* g_ink_mm = nullptr; static thread_local int g_ink_mm_off = 0;
static int ink_chunk(InkModel& m, InkState& S, const int32_t* tok, int T, float* logits, bool all_logits, float* hidden_out) {
    const fm_ink_config& c = m.c; const int H = c.hidden;
    std::vector<float> h((size_t)T * H), nh((size_t)T * H);
    embed_rows(m, tok, T, h.data());
    for (int t = 0; t < T; t++) { float* x = h.data() + (size_t)t * H; ink_rms_w(x, m.embed_norm.data(), x, H, c.eps); for (int k = 0; k < H; k++) x[k] = ink_r(m, x[k]); }
    if (g_ink_mm) for (int t = 0; t < T; t++) { const size_t q = (size_t)(g_ink_mm_off + t); const int r = q < g_ink_mm->map.size() ? g_ink_mm->map[q] : -1;
        if (r >= 0) memcpy(h.data() + (size_t)t * H, g_ink_mm->rows.data() + (size_t)r * H, 4 * (size_t)H); }
    InkStates bs; int a = 0;
    auto run = [&](int i, const InkStates* msg) {
        ink_layer(m, S, a++, i, h.data(), bs, msg, T, nh.data());
        if (i % c.block == 0) bs.push_back(h);
        h.swap(nh);
        return m.cancel.load() == 0;
    };
    for (int i = 0; i < c.loop_start; i++) if (!run(i, nullptr)) return 1;
    const std::vector<float> pre_h = h; const InkStates pre_bs = bs; const size_t npre = bs.size();
    for (int i = c.loop_start; i < c.loop_end; i++) if (!run(i, nullptr)) return 1;
    for (int pass = 1; pass < c.passes; pass++) {
        InkStates prev(bs.begin() + std::min(bs.size(), npre + 1), bs.end()); const std::vector<float> prev_h = h;
        h = pre_h; bs = pre_bs;
        for (int l = 0, i = c.loop_start; i < c.loop_end; i++, l++) {
            InkStates msg(4, std::vector<float>((size_t)T * H));
            double t0 = now_s();
            m.pool->run(T, [&](int t, int) {
                std::vector<float> tmp; std::vector<const float*> st; for (auto& b : prev) st.push_back(b.data() + (size_t)t * H);
                float* o[4]; for (int u = 0; u < 4; u++) o[u] = msg[u].data() + (size_t)t * H;
                ink_bar(st.data(), (int)st.size(), prev_h.data() + (size_t)t * H, m.msg_q.data() + (size_t)l * 4 * H, 4, H, o, tmp);
            });
            m.t_small += now_s() - t0;
            if (!run(i, &msg)) return 1;
        }
    }
    for (int i = c.loop_end; i < c.n_layers; i++) if (!run(i, nullptr)) return 1;
    // final block residual, norm, unembed, softcap
    const int t_from = all_logits ? 0 : T - 1, cnt = T - t_from;
    std::vector<float> xn((size_t)cnt * H);
    for (int t = t_from; t < T; t++) {
        std::vector<float> tmp, x(H); std::vector<const float*> st; for (auto& b : bs) st.push_back(b.data() + (size_t)t * H);
        float* o[1] = { x.data() }; ink_bar(st.data(), (int)st.size(), h.data() + (size_t)t * H, m.final_q.data(), 1, H, o, tmp);
        float* d = xn.data() + (size_t)(t - t_from) * H; ink_rms_w(x.data(), m.final_norm.data(), d, H, c.eps); for (int k = 0; k < H; k++) d[k] = ink_r(m, d[k]);
    }
    if (hidden_out) memcpy(hidden_out, xn.data(), sizeof(float) * xn.size());
    if (logits) {
        const int MR = (int)m.unembed->m;                    // >= vocab_out (padded copy: extra zero rows dropped)
        std::vector<float> full; float* dst = logits;
        if (MR != c.vocab_out) { full.resize((size_t)cnt * MR); dst = full.data(); }
        LinJob jh{ m.unembed, xn.data(), H, dst, MR };
        run_linears(m, &jh, 1, cnt);
        if (dst != logits) for (int t = 0; t < cnt; t++) memcpy(logits + (size_t)t * c.vocab_out, dst + (size_t)t * MR, 4 * (size_t)c.vocab_out);
        for (size_t k = 0; k < (size_t)cnt * c.vocab_out; k++) logits[k] = ink_softcap(logits[k], c.logit_cap);
    }
    return 0;
}

static const int INK_SCAP = 32768;          // device sampling candidates (fm_ink_forward_sample)
static int ink_forward_impl(void* p, void* s, const int32_t* tok, int n, float* logits, int all_logits, float* hidden, int32_t* next);
static bool ink_raw(const std::string& pkg, const std::string& param, std::vector<float>& dst, size_t expect, std::vector<uint16_t>* bits);
VIS_MATH_FUNCS(static inline)
#include "ink_vision_kernels.inc"   // W5: vision tower structure, CPU helpers and CUDA source
static int ink_read_block(InkModel& m, InkState& S, const int32_t* tok, int n);      // block reading (ink_read_host.inc)
static void ink_read_free(InkModel& m);
#include "ink_gpu.inc"
#include "ink_gpu_host.inc"
InkState::~InkState() { delete g; }

// ------------------------------------------------------------------------------------------------ loading
static bool ink_raw(const std::string& pkg, const std::string& param, std::vector<float>& dst, size_t expect, std::vector<uint16_t>* bits = nullptr) {
    for (const char* dt : { "bf16", "f32" }) {
        const std::string path = join_path(pkg, std::string("raw.") + dt + "." + param + ".raw");
        MappedFile f; if (!f.open(path)) continue;
        const uint8_t* b = f.data; uint64_t sz = f.size;
        if (sz < 14 || memcmp(b, "FE8RAW01", 8) != 0) { set_err("not a raw tensor: " + path); return false; }
        uint32_t crc; memcpy(&crc, b + 8, 4);
        if (crc32_buf(b + 12, sz - 12) != crc) { set_err("raw crc32 mismatch: " + path); return false; }
        uint64_t p = 12; uint8_t ld = b[p++]; std::string ty((const char*)b + p, ld); p += ld;
        uint8_t nd = b[p++]; uint64_t cnt = 1;
        for (int i = 0; i < nd; i++) { uint64_t s; memcpy(&s, b + p, 8); p += 8; cnt *= s; }
        const int es = ty == "<u2" ? 2 : ty == "<f4" ? 4 : 0;
        if (!es || p + es * cnt != sz) { set_err("unsupported raw tensor (dtype " + ty + ") " + path); return false; }
        if (expect && cnt != expect) { set_err("unexpected size for " + path); return false; }
        if (bits) { if (es != 2) { set_err("expected bf16 bits: " + path); return false; } bits->resize(cnt); memcpy(bits->data(), b + p, 2 * cnt); return true; }
        dst.resize(cnt);
        for (uint64_t i = 0; i < cnt; i++) {
            if (es == 2) { uint16_t v; memcpy(&v, b + p + 2 * i, 2); dst[i] = bf16tof(v); } else memcpy(&dst[i], b + p + 4 * i, 4);
        }
        return true;
    }
    set_err("missing small tensor " + param); return false;
}

// formic.api (W0, docs/API_MOTEUR.md): version of the documented fm_ink_* entry points
FM_API int fm_ink_api_version() { return 1; }
FM_API void* fm_ink_load(const char* pkg_dir, const char* cache_dir, const fm_ink_config* cfg, int n_threads, int page_bytes, int check_crc) {
    try {
        auto im = std::make_unique<InkModel>(); InkModel& m = *im;
        m.pkg = pkg_dir; m.cache = cache_dir; m.c = *cfg; m.graph_enabled = false;     // the Qwen GPU graph never runs here
        if (page_bytes > 0) m.page_bytes = (uint32_t)page_bytes;
        if (!init_counts(8 * 300)) { set_err("count table"); return nullptr; }
        const fm_ink_config& c = m.c; const int H = c.hidden, K = c.conv_k;
        if (c.n_layers <= 0 || c.n_layers > 128 || c.head_dim > 512 || c.swa_head_dim > 512 || c.n_exp > 512 || c.top_k > c.n_exp || K < 1 || K > 16
            || c.loop_start <= 0 || c.loop_end > c.n_layers || c.loop_start >= c.loop_end || c.passes < 1 || c.block <= 0 || c.chunk <= 0) {
            set_err("unsupported Inkling configuration"); return nullptr;
        }
        auto add = [&](const std::string& name) -> FE8* {
            auto M = std::make_unique<FE8>(); M->name = name; M->path = join_path(m.pkg, name + ".fe8");
            FE8* p = M.get(); m.mats.push_back(std::move(M)); return p;
        };
        const std::string P = "model.language_model.";
        auto raw = [&](const std::string& param, std::vector<float>& dst, size_t expect) { return ink_raw(m.pkg, P + param, dst, expect); };
        m.embed = add("llm.embed"); m.unembed = add("llm.unembed"); m.head = m.unembed;
        {   // unembed with a row count that is not a multiple of 8 (200 058): prepare writes a copy padded with zero rows
            // (identical codes and steps for the real rows, verified there); FV2 and the GPU kernels need groups of 8 rows
            const std::string pad = join_path(m.cache, "llm.unembed.pad8.fe8"); MappedFile probe;
            if (probe.open(pad)) m.unembed->path = pad;
        }
        m.embed->kind = K_OTHER; m.unembed->kind = K_HEAD;
        if (!raw("embed_tokens.embed_norm.weight", m.embed_norm, H) || !raw("norm.weight", m.final_norm, H) || !raw("final_input.query", m.final_q, H)) return nullptr;
        const int nloop = c.loop_end - c.loop_start;
        if (!raw("message_input.query", m.msg_q, (size_t)nloop * 4 * H)) return nullptr;
        m.L.resize(c.n_layers);
        for (int i = 0; i < c.n_layers; i++) {
            InkLayer& Ly = m.L[i]; const std::string p = "layers." + std::to_string(i) + ".", e = "llm.layers." + std::to_string(i) + ".";
            Ly.sl = c.sliding[i] != 0; Ly.loop = i >= c.loop_start && i < c.loop_end; Ly.idx = i; Ly.cnt.assign(c.n_exp, 0);
            Ly.nh = Ly.sl ? c.swa_heads : c.n_heads; Ly.nkv = Ly.sl ? c.swa_kv : c.n_kv; Ly.hd = Ly.sl ? c.swa_head_dim : c.head_dim; Ly.nq = Ly.sl ? 1 : 3;
            const int QD = Ly.nh * Ly.hd, KD = Ly.nkv * Ly.hd;
            Ly.q = add(e + "self_attn.q_proj.linear"); Ly.k = add(e + "self_attn.k_proj.linear"); Ly.v = add(e + "self_attn.v_proj.linear");
            Ly.o = add(e + "self_attn.o_proj.linear"); Ly.rel = add(e + "self_attn.relative_position_bias.linear");
            Ly.q->kind = Ly.k->kind = Ly.v->kind = Ly.rel->kind = K_ATTN_QKV; Ly.o->kind = K_ATTN_O;
            for (int x = 0; x < c.n_exp; x++) {
                Ly.w13.push_back(add(e + "mlp.experts.w13_weight." + std::to_string(x))); Ly.w13.back()->kind = K_MLP_GU;
                Ly.w2.push_back(add(e + "mlp.experts.w2_weight." + std::to_string(x))); Ly.w2.back()->kind = K_MLP_DOWN;
            }
            const std::string a = p + "self_attn.";
            if (!raw(a + "q_proj.norm.scale", Ly.qscale, QD) || !raw(a + "relative_position_bias.norm.scale", Ly.relscale, (size_t)Ly.nh * c.d_rel)
                || !raw(a + "relative_position_bias.proj", Ly.relproj, 0) || !raw(a + "sink_proj.weight", Ly.sink, (size_t)Ly.nh * H)) return nullptr;
            if (!ink_raw(m.pkg, P + a + "o_proj.gate_proj.weight", Ly.qscale, (size_t)QD * H, &Ly.ogate)) return nullptr;
            if (Ly.relproj.size() % c.d_rel) { set_err("relative_position_bias.proj shape"); return nullptr; }
            Ly.E = (int)(Ly.relproj.size() / c.d_rel);
            if (Ly.sl) {
                if (!raw(a + "k_proj.sconv.conv1d.weight", Ly.kconv, (size_t)KD * K) || !raw(a + "v_proj.sconv.conv1d.weight", Ly.vconv, (size_t)KD * K)) return nullptr;
            } else {
                if (!raw(a + "k_proj.sconv.static_weight", Ly.kstat, (size_t)K * KD) || !raw(a + "v_proj.sconv.static_weight", Ly.vstat, (size_t)K * KD)
                    || !raw(a + "k_proj.sconv.weight_proj.weight", Ly.kwp, (size_t)Ly.nkv * K * H) || !raw(a + "v_proj.sconv.weight_proj.weight", Ly.vwp, (size_t)Ly.nkv * K * H)) return nullptr;
            }
            if (Ly.sl) { if (!raw(p + "input_layernorm.weight", Ly.in_ln, H)) return nullptr; }
            else if (!raw(p + "q_input_layernorm.weight", Ly.q_ln, H) || !raw(p + "k_input_layernorm.weight", Ly.k_ln, H) || !raw(p + "v_input_layernorm.weight", Ly.v_ln, H)) return nullptr;
            if (!raw(p + "post_attention_layernorm.weight", Ly.post_ln, H) || !raw(p + "post_attention_convolution.conv1d.weight", Ly.pa_conv, (size_t)H * K)
                || !raw(p + "post_mlp_convolution.conv1d.weight", Ly.pm_conv, (size_t)H * K) || !raw(p + "mlp_input.query", Ly.mlp_q, H)
                || !raw(p + "mlp.gate.weight", Ly.router, (size_t)c.n_exp * H) || !raw(p + "mlp.gate.e_score_correction_bias", Ly.ebias, c.n_exp)) return nullptr;
            if (i > 0 && !raw(p + "attention_input.query", Ly.attn_q, (size_t)Ly.nq * H)) return nullptr;
            if (Ly.loop) {
                const char* gn[4] = { "q_message_gate.", "k_message_gate.", "v_message_gate.", "mlp_message_gate." };
                for (int u = 0; u < 4; u++)
                    if (!raw(p + gn[u] + "down_proj.weight", Ly.mg[u].down, (size_t)c.gate_rank * 2 * H) || !raw(p + gn[u] + "forget_gate_proj.weight", Ly.mg[u].forget, (size_t)H * c.gate_rank)
                        || !raw(p + gn[u] + "message_gate_proj.weight", Ly.mg[u].msg, (size_t)H * c.gate_rank)) return nullptr;
            }
        }
        // DSpark drafter (phase 4): its E8 matrices when the package has them (FORMIC_INK_NO_DSPARK=1: not loaded). The Markov
        // token table and hidden_out are read by Python (formic/ink/dspark.py), not here.
        if (!getenv("FORMIC_INK_NO_DSPARK")) {
            MappedFile probe;
            if (probe.open(join_path(m.pkg, "mtp.layers.0.self_attn.q_proj.weight.fe8"))) {
                for (int l = 0; l < 3; l++) {
                    const std::string q = "mtp.layers." + std::to_string(l) + ".";
                    if (!MappedFile().open(join_path(m.pkg, q + "self_attn.q_proj.weight.fe8"))) break;
                    for (const char* s2 : { "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.k_proj_ctx.weight",
                                            "self_attn.v_proj_ctx.weight" }) add(q + s2)->kind = K_ATTN_QKV;
                    add(q + "self_attn.o_proj.weight")->kind = K_ATTN_O;
                    add(q + "mlp.gate_proj.weight")->kind = K_MLP_GU; add(q + "mlp.up_proj.weight")->kind = K_MLP_GU;
                    add(q + "mlp.down_proj.weight")->kind = K_MLP_DOWN;
                }
                add("mtp.markov_head.rnn_proj.weight")->kind = K_ATTN_QKV;
            }
        }
        // applications (layer, pass) in execution order
        for (int i = 0; i < c.loop_start; i++) m.apps.push_back({ i, 0 });
        for (int ps = 0; ps < c.passes; ps++) for (int i = c.loop_start; i < c.loop_end; i++) m.apps.push_back({ i, ps });
        for (int i = c.loop_end; i < c.n_layers; i++) m.apps.push_back({ i, 0 });
        int nthreads = n_threads > 0 ? n_threads : (int)std::max(1u, std::thread::hardware_concurrency());
        m.pool = std::make_unique<Pool>(nthreads);
        std::vector<std::string> errs(m.mats.size());
        m.pool->run((int)m.mats.size(), [&](int i, int) { if (!parse_fe8(*m.mats[i], check_crc != 0)) errs[i] = g_err; });
        for (auto& e : errs) if (!e.empty()) { set_err(e); return nullptr; }
        auto expect = [&](FE8* M, uint32_t r, uint32_t n) -> bool { if (M->m != r || M->n != n) { set_err("shape mismatch for " + M->name); return false; } return true; };
        if (!expect(m.embed, c.vocab, H)) return nullptr;
        if (m.unembed->n != (uint32_t)H || m.unembed->m < (uint32_t)c.vocab_out || (m.unembed->m != (uint32_t)c.vocab_out && (m.unembed->m % 8 || m.unembed->m - c.vocab_out >= 8))) {
            set_err("shape mismatch for llm.unembed"); return nullptr;
        }
        for (auto& Ly : m.L) {
            const uint32_t QD = Ly.nh * Ly.hd, KD = Ly.nkv * Ly.hd;
            if (!expect(Ly.q, QD, H) || !expect(Ly.k, KD, H) || !expect(Ly.v, KD, H) || !expect(Ly.o, H, QD) || !expect(Ly.rel, Ly.nh * c.d_rel, H)) return nullptr;
            for (int x = 0; x < c.n_exp; x++) if (!expect(Ly.w13[x], 2 * c.inter, H) || !expect(Ly.w2[x], H, c.inter)) return nullptr;
        }
        for (auto& M : m.mats) m.max_n = std::max(m.max_n, M->n);
        m.ubuf.assign(nthreads, std::vector<int32_t>(m.max_n + 8)); m.wbuf.assign(nthreads, std::vector<float>(m.max_n + 8));
        m.wbuf8.assign(nthreads, std::vector<float>((size_t)8 * m.max_n + 8)); m.ubuf8.assign(nthreads, std::vector<int32_t>((size_t)8 * m.max_n + 8));
        double t0 = now_s();
        std::vector<bool> have; load_index(m, have);
        std::vector<int> todo;
        for (size_t i = 0; i < m.mats.size(); i++) {
            FE8& M = *m.mats[i]; uint32_t R = choose_rows_per_page(M, m.page_bytes, &M == m.embed);
            if (!have[i] || M.rows_per_page != R) todo.push_back((int)i); else m.index_loaded++;
        }
        if (!todo.empty()) {
            std::sort(todo.begin(), todo.end(), [&](int x, int y) { return m.mats[x]->stream_len > m.mats[y]->stream_len; });
            std::vector<std::string> e2(todo.size());
            m.pool->run((int)todo.size(), [&](int k, int) { FE8& M = *m.mats[todo[k]]; if (!build_matrix_index(M, choose_rows_per_page(M, m.page_bytes, &M == m.embed))) e2[k] = g_err; });
            for (auto& e : e2) if (!e.empty()) { set_err(e); return nullptr; }
            m.index_built = (int)todo.size();
            if (!save_index(m)) return nullptr;
        }
        m.index_build_s = now_s() - t0;
        for (auto& M : m.mats) m.index_bytes += M->pages.size() * sizeof(DecState);
        return static_cast<Model*>(im.release());
    } catch (const std::exception& ex) { set_err(std::string("exception: ") + ex.what()); return nullptr; }
}

FM_API void fm_ink_free(void* p) {
    if (!p) return;
    InkModel* m = &INK(p);
    ink_read_free(*m);
    if (m->ig) { if (m->gpu) { for (auto q : m->ig->allocs) m->gpu->api.cuMemFree(q); for (auto h : m->ig->pinned) m->gpu->api.cuMemFreeHost(h); } delete m->ig->ad; delete m->ig; m->ig = nullptr; }
    if (m->vis) { if (m->gpu) for (auto q : m->vis->dw) if (q) m->gpu->api.cuMemFree(q); delete m->vis; m->vis = nullptr; }
    if (m->gpu) { fm_gpu_setup(p, 0, 0, 0, 0); delete m->gpu; m->gpu = nullptr; }
    delete m;
}
FM_API void fm_ink_set_flow(void* p, int bf16_flow) { INK(p).c.bf16_flow = bf16_flow; }
FM_API int fm_ink_napps(void* p) { return (int)INK(p).apps.size(); }
FM_API void fm_ink_set_kv32(void* p, int on) { INK(p).kv32 = on != 0; }
// expert selections per (layer, expert), CPU graph + GPU graph (device counters downloaded), since load or the last reset
FM_API int fm_ink_expert_counts(void* p, int64_t* out) {
    InkModel& m = INK(p); const int NE = m.c.n_exp;
    for (int i = 0; i < m.c.n_layers; i++) for (int e = 0; e < NE; e++) out[(size_t)i * NE + e] = (int64_t)m.L[i].cnt[e];
    if (m.ig && m.ig->ready && m.gpu) {
        std::vector<int32_t> d(NE);
        for (int i = 0; i < m.c.n_layers; i++) {
            if (!m.gpu->check(m.gpu->api.cuMemcpyDtoH(d.data(), m.ig->L[i].cnt, (size_t)NE * 4), "counts")) { set_err(m.gpu->err); return -1; }
            for (int e = 0; e < NE; e++) out[(size_t)i * NE + e] += d[e];
        }
    }
    return m.c.n_layers * NE;
}
FM_API void fm_ink_expert_counts_reset(void* p) {
    InkModel& m = INK(p); for (auto& Ly : m.L) std::fill(Ly.cnt.begin(), Ly.cnt.end(), 0);
    if (m.ig && m.ig->ready && m.gpu) for (auto& D : m.ig->L) m.gpu->api.cuMemsetD32(D.cnt, 0, m.c.n_exp);
}

// KV caches of the CPU graph in host memory: only made for a state the CPU graph uses (4 GB for 128K tokens)
static void ink_host_kv(const InkModel& m, InkState& S) {
    for (size_t a = 0; a < S.cap.size(); a++) {
        const InkLayer& Ly = m.L[m.apps[a].layer]; const size_t n = (size_t)S.cap[a] * Ly.nkv * Ly.hd;
        if (S.kv16) { if (S.kc16[a].size() != n) { S.kc16[a].assign(n, 0); S.vc16[a].assign(n, 0); } } else if (S.kc[a].size() != n) { S.kc[a].assign(n, 0.f); S.vc[a].assign(n, 0.f); }
    }
}
FM_API void* fm_ink_state_new(void* p, int max_ctx) {
    InkModel& m = INK(p); const fm_ink_config& c = m.c;
    auto S = new InkState(); S->max_ctx = max_ctx; S->kv16 = c.bf16_flow != 0 && !m.kv32; const int K = std::max(1, c.conv_k - 1);
    for (auto& ap : m.apps) {
        const InkLayer& Ly = m.L[ap.layer]; const int KD = Ly.nkv * Ly.hd;
        const int cap = Ly.sl ? std::min(max_ctx, c.window + c.chunk) : max_ctx;
        S->cap.push_back(cap);
        S->kc16.emplace_back(); S->vc16.emplace_back(); S->kc.emplace_back(); S->vc.emplace_back();
        S->kh.emplace_back((size_t)K * KD, 0.f); S->vh.emplace_back((size_t)K * KD, 0.f);
        S->pah.emplace_back((size_t)K * c.hidden, 0.f); S->pmh.emplace_back((size_t)K * c.hidden, 0.f);
    }
    if (!m.use_gpu) ink_host_kv(m, *S);
    return S;
}
FM_API void fm_ink_state_free(void* s) { delete (InkState*)s; }
FM_API void fm_ink_state_reset(void* s) {
    InkState& S = *(InkState*)s; S.pos = 0; S.g_zero = true; if (S.g) S.g->pend = 0;
    if (S.g && S.g->ds) S.g->ds->pushed = 0;
    ink_pages_trim(S, 0);                                                           // R1: a paged state gives its pages back
    for (auto* v : { &S.kh, &S.vh, &S.pah, &S.pmh }) for (auto& x : *v) std::fill(x.begin(), x.end(), 0.f);
}
FM_API int fm_ink_state_pos(void* s) { return ((InkState*)s)->pos; }
FM_API double fm_ink_state_bytes(void* s) {
    InkState& S = *(InkState*)s; double b = 0;
    for (auto* v : { &S.kc, &S.vc, &S.kh, &S.vh, &S.pah, &S.pmh }) for (auto& x : *v) b += 4.0 * x.size();
    for (auto* v : { &S.kc16, &S.vc16 }) for (auto& x : *v) b += 2.0 * x.size();
    return b;
}
FM_API int fm_ink_state_copy(void* dst, void* src) {
    InkState& D = *(InkState*)dst; const InkState& S = *(const InkState*)src;
    if (S.g || D.g) { set_err("copy of a GPU state is not supported"); return -1; }
    D.max_ctx = S.max_ctx; D.pos = S.pos; D.cap = S.cap; D.kv16 = S.kv16; D.kc16 = S.kc16; D.vc16 = S.vc16; D.kc = S.kc; D.vc = S.vc; D.kh = S.kh; D.vh = S.vh; D.pah = S.pah; D.pmh = S.pmh; return 0;
}

// tokens -> logits (softcapped) of the last token, or of every token (all_logits); hidden: post-norm states (optional)
static int ink_forward_impl(void* p, void* s, const int32_t* tok, int n, float* logits, int all_logits, float* hidden, int32_t* next);
FM_API int fm_ink_forward(void* p, void* s, const int32_t* tok, int n, float* logits, int all_logits, float* hidden) {
    return ink_forward_impl(p, s, tok, n, logits, all_logits, hidden, nullptr);
}
// greedy step: forward of n tokens, *next = argmax of the last logits (on the GPU only the id is downloaded)
FM_API int fm_ink_forward_greedy(void* p, void* s, const int32_t* tok, int n, int32_t* next) {
    InkModel& m = INK(p);
    if (m.use_gpu) return ink_forward_impl(p, s, tok, n, nullptr, 0, nullptr, next);
    std::vector<float> lg(m.c.vocab_out);
    const int r = ink_forward_impl(p, s, tok, n, lg.data(), 0, nullptr, nullptr); if (r) return r;
    int b = 0; for (int i = 1; i < m.c.vocab_out; i++) if (lg[i] > lg[b]) b = i;
    *next = b; return 0;
}
static int ink_forward_impl(void* p, void* s, const int32_t* tok, int n, float* logits, int all_logits, float* hidden, int32_t* next) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s; const fm_ink_config& c = m.c;
    if (n <= 0) return 0;
    if (S.pos + n > S.max_ctx) { set_err("context full"); return -1; }
    if (S.kv16 && !c.bf16_flow) { set_err("this state stores bf16 KV caches: the fp32 flow needs a state created after set_flow(fp32)"); return -1; }
    for (int t = 0; t < n; t++) if (tok[t] < 0 || tok[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    double t0 = now_s();
    if (S.g && S.g->pend) { set_err("a verification pass is pending: fm_ink_spec_commit first"); return -1; }
    if (m.use_gpu) {                                   // GPU graph: device state, passes of <= InkGState::tg tokens
        if (!S.g && !ink_gstate_alloc(m, S)) return -1;
        if (S.g_zero) { if (!ink_gstate_zero(m, S)) return -1; S.g_zero = false; }
        const int TG = S.g->tg;                        // tokens per pass of this state (FORMIC_INK_CHUNK)
        const int rb = all_logits || g_ink_mm || g_ink_segs ? 0 : ink_read_block(m, S, tok, n - 1);      // long inputs: by blocks, up to the last token
        if (rb < 0) return -1;
        for (int c0 = rb; c0 < n; c0 += TG) {
            const int T = std::min(TG, n - c0); const bool last = c0 + T >= n;
            float* lg = nullptr;
            if (logits && (all_logits || last)) lg = all_logits ? logits + (size_t)c0 * c.vocab_out : logits;
            g_ink_mm_off = c0;
            if (ink_gpu_chunk(m, S, tok + c0, T, lg, all_logits != 0, last ? next : nullptr, nullptr, all_logits ? c0 : 0) != 0) return -1;
            if (m.ig && m.ig->ds && m.ig->ds->ready && !ink_ds_push(m, S, T, S.pos)) return -1;   // DSpark context of these rows
            S.pos += T;
        }
        if (hidden) { set_err("hidden states are not returned by the GPU graph"); return -1; }
        m.t_total += now_s() - t0; m.n_forward++; m.n_tokens += n;
        return 0;
    }
    ink_host_kv(m, S);
    for (int c0 = 0; c0 < n; c0 += c.chunk) {
        const int T = std::min(c.chunk, n - c0); const bool last = c0 + T >= n;
        float* lg = nullptr; float* hd = nullptr;
        if (logits && (all_logits || last)) lg = all_logits ? logits + (size_t)c0 * c.vocab_out : logits;
        if (hidden && (all_logits || last)) hd = all_logits ? hidden + (size_t)c0 * c.hidden : hidden;
        g_ink_mm_off = c0;
        int rc = ink_chunk(m, S, tok + c0, T, lg, all_logits, hd);
        if (rc) { m.cancel.store(0); set_err("cancelled"); return rc; }
        if (lg) lp_apply_cpu(m, lg, all_logits ? T : 1, c.vocab_out, all_logits ? c0 : 0);     // W2 (no-op unless armed)
        S.pos += T;
    }
    m.t_total += now_s() - t0; m.n_forward++; m.n_tokens += n;
    return 0;
}
FM_API int fm_ink_times(void* p, double* out, int n) {
    InkModel& m = INK(p); double v[8] = { m.t_total, m.t_linear, m.t_attn, m.t_moe, m.t_small, (double)m.n_tokens, (double)m.weights_decoded, (double)m.n_forward };
    for (int i = 0; i < n && i < 8; i++) out[i] = v[i]; return 8;
}
FM_API void fm_ink_reset_times(void* p) { InkModel& m = INK(p); m.t_total = m.t_linear = m.t_attn = m.t_moe = m.t_small = 0; m.n_tokens = 0; m.weights_decoded = 0; m.n_forward = 0; }

// W3 (moteur final): snapshots / restore / fork of Inkling states (CPU and GPU)
#include "ink_state_ops.inc"
#include "ink_batch.inc"
#include "ink_paged.inc"                            // R1: paged KV (pool, paged states, capacity)      // W4: batch passes of several sequences
#include "ink_vision.inc"     // W5: vision tower entry points
