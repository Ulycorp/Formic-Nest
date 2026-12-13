// ink_dspark.inc -- session "vitesse 2", phase 4: the DSpark drafter of Inkling 2 Mini on the GPU (docs/DSPARK_ARCHITECTURE.md;
// NumPy oracle formic/ink/ref_dspark.py). Included by ink_gpu.inc after ink_group.inc (kernels + host structs); the host code
// is in ink_dspark_host.inc (end of ink_gpu_host.inc).
//
// The drafter only PROPOSES tokens: the verification pass (fm_ink_verify, exact) decides every emitted token, so these kernels
// are not bound by the CPU bit-identity contract of the target graph (they follow the oracle's rounding points; DS1 compares
// the drafts with the oracle). Its 30 E8 matrices are those of the LUMEN package (mtp.*), resident like every matrix, and run
// through glin (F1X4 / FV2 kernels); its small tensors come from the package raw files; the Markov embedding table, the
// folded head (lm_head x hidden_out) and the mixing weights are uploaded by Python (formic/ink/dspark.py).

static const char* INK_DSPARK_SRC = R"KERNEL(
// mix of the 4 taps of each row + RMSNorm (w): out = bf16(((sum_t a_t tap_t) * rsqrt(mean(m^2) + eps)) * w); grid rows
struct DsMixP { const float* t[4]; int ldt; const float* alpha; const float* w; float* out; int ldo, H; float eps; };
extern "C" __global__ void __launch_bounds__(256) ds_mix(DsMixP p) {
    const int r = blockIdx.x; __shared__ float m[4096]; __shared__ float rs;
    const float a0 = p.alpha[0], a1 = p.alpha[1], a2 = p.alpha[2], a3 = p.alpha[3];
    for (int i = threadIdx.x; i < p.H; i += blockDim.x) {
        const size_t o = (size_t)r * p.ldt + i;
        float s = __fmul_rn(a0, p.t[0][o]); s = __fadd_rn(s, __fmul_rn(a1, p.t[1][o]));
        s = __fadd_rn(s, __fmul_rn(a2, p.t[2][o])); s = __fadd_rn(s, __fmul_rn(a3, p.t[3][o])); m[i] = s;
    }
    __syncthreads();
    if (threadIdx.x < 32) { const float q = rinv(wss32(m, p.H, threadIdx.x), p.H, p.eps); if (threadIdx.x == 0) rs = q; }
    __syncthreads();
    for (int i = threadIdx.x; i < p.H; i += blockDim.x) p.out[(size_t)r * p.ldo + i] = bf16r(__fmul_rn(__fmul_rn(m[i], rs), p.w[i]));
}
// per-head RMSNorm (w) then neox RoPE at position pos0 + row (rope = 0: norm only); optional copy to a bf16 cache row
struct DsNRP { const float* x; int ldx; const float* w; float* y; int ldy; unsigned short* cache; int ldc; int pos0, hd, rope; const float* invf; float eps; };
extern "C" __global__ void __launch_bounds__(64) ds_norm_rope(DsNRP p) {
    const int r = blockIdx.x, h = blockIdx.y, hd = p.hd, half = hd / 2;
    __shared__ float v[512]; __shared__ float rs;
    const float* x = p.x + (size_t)r * p.ldx + (size_t)h * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] = x[i];
    __syncthreads();
    if (threadIdx.x < 32) { const float q = rinv(wss32(v, hd, threadIdx.x), hd, p.eps); if (threadIdx.x == 0) rs = q; }
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[256 + i] = bf16r(__fmul_rn(__fmul_rn(v[i], rs), p.w[i]));
    __syncthreads();
    float* y = p.y + (size_t)r * p.ldy + (size_t)h * hd;
    unsigned short* c = p.cache ? p.cache + (size_t)(p.pos0 + r) * p.ldc + (size_t)h * hd : nullptr;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float o1 = v[256 + i], o2 = v[256 + i + half];
        if (p.rope) {
            const float ang = __fmul_rn((float)(p.pos0 + r), p.invf[i]), cs = cosf(ang), sn = sinf(ang);
            const float a = o1, b = o2;
            o1 = bf16r(__fsub_rn(__fmul_rn(a, cs), __fmul_rn(b, sn))); o2 = bf16r(__fadd_rn(__fmul_rn(b, cs), __fmul_rn(a, sn)));
        }
        y[i] = o1; y[i + half] = o2;
        if (c) { c[i] = (unsigned short)(__float_as_uint(o1) >> 16); c[i + half] = (unsigned short)(__float_as_uint(o2) >> 16); }
    }
}
// rows of bf16 values (float) to a bf16 cache at positions pos0 + row
extern "C" __global__ void ds_store(const float* x, int ldx, unsigned short* cache, int ldc, int pos0, int n) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) cache[(size_t)(pos0 + r) * ldc + i] = (unsigned short)(__float_as_uint(x[(size_t)r * ldx + i]) >> 16);
}
// attention of the 8 block rows: keys = context positions [lo, P0) from the bf16 caches + the 8 block rows (bidirectional);
// scale hd^-0.5, softmax in fp32, probabilities rounded to bf16, fp32 value sums, output bf16. grid (rows, heads), 256 threads
struct DsAttP { const float* q; const unsigned short* kc; const unsigned short* vc; const float* kb; const float* vb; float* out; float* sc;
                int lo, P0, nb, nh, nkv, hd, maxk; float scale; };
extern "C" __global__ void __launch_bounds__(256) ds_attn(DsAttP p) {
    const int r = blockIdx.x, h = blockIdx.y, g = h / (p.nh / p.nkv), KD = p.nkv * p.hd, nctx = p.P0 - p.lo, nk = nctx + p.nb;
    const float* q = p.q + (size_t)r * p.nh * p.hd + (size_t)h * p.hd;
    float* S = p.sc + ((size_t)r * p.nh + h) * p.maxk;
    __shared__ float red[256]; __shared__ float qs[512];
    for (int i = threadIdx.x; i < p.hd; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    float mx = -__int_as_float(0x7f800000);
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        float s = 0.f;
        if (j < nctx) { const unsigned short* k = p.kc + (size_t)(p.lo + j) * KD + (size_t)g * p.hd;
                        for (int d = 0; d < p.hd; d++) s = __fmaf_rn(qs[d], __uint_as_float(((unsigned)k[d]) << 16), s); }
        else { const float* k = p.kb + (size_t)(j - nctx) * KD + (size_t)g * p.hd; for (int d = 0; d < p.hd; d++) s = __fmaf_rn(qs[d], k[d], s); }
        s = __fmul_rn(s, p.scale); S[j] = s; mx = fmaxf(mx, s);
    }
    red[threadIdx.x] = mx; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    float sm = 0.f;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) { const float e = fm_expf(__fsub_rn(S[j], mx)); S[j] = e; sm = __fadd_rn(sm, e); }
    red[threadIdx.x] = sm; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = __fadd_rn(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    const float den = red[0]; __syncthreads();
    for (int j = threadIdx.x; j < nk; j += blockDim.x) S[j] = bf16r(__fdiv_rn(S[j], den));
    __syncthreads();
    for (int d = threadIdx.x; d < p.hd; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < nctx; j++) acc = __fmaf_rn(S[j], __uint_as_float(((unsigned)p.vc[(size_t)(p.lo + j) * KD + (size_t)g * p.hd + d]) << 16), acc);
        for (int j = 0; j < p.nb; j++) acc = __fmaf_rn(S[nctx + j], p.vb[(size_t)j * KD + (size_t)g * p.hd + d], acc);
        p.out[(size_t)r * p.nh * p.hd + (size_t)h * p.hd + d] = bf16r(acc);
    }
}
// s = R (+ A); X = bf16(rmsnorm(s) * w) from the unrounded sum; R = bf16(s). grid rows
struct DsANP { float* R; const float* A; const float* w; float* X; int H; float eps; };
extern "C" __global__ void __launch_bounds__(256) ds_add_norm(DsANP p) {
    const int r = blockIdx.x; __shared__ float s[4096]; __shared__ float rs;
    float* R = p.R + (size_t)r * p.H;
    for (int i = threadIdx.x; i < p.H; i += blockDim.x) s[i] = p.A ? __fadd_rn(R[i], p.A[(size_t)r * p.H + i]) : R[i];
    __syncthreads();
    if (threadIdx.x < 32) { const float q = rinv(wss32(s, p.H, threadIdx.x), p.H, p.eps); if (threadIdx.x == 0) rs = q; }
    __syncthreads();
    for (int i = threadIdx.x; i < p.H; i += blockDim.x) { p.X[(size_t)r * p.H + i] = bf16r(__fmul_rn(__fmul_rn(s[i], rs), p.w[i])); R[i] = bf16r(s[i]); }
}
extern "C" __global__ void ds_silu(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const float x = g[i];
    h[i] = bf16r(__fmul_rn(__fdiv_rn(x, __fadd_rn(1.0f, fm_expf(-x))), u[i]));
}
// Markov input of step i: u = [state ; w1[prev] ; hout[1 + i] ; f], prev = the anchor (i = 0) or draft i - 1
struct DsMkP { const unsigned short* w1; int r; const float* hout; int i, H; const float* f; const float* st; const int* drafts; int anchor; float* u; };
extern "C" __global__ void ds_mk_in(DsMkP p) {
    const int prev = p.i == 0 ? p.anchor : p.drafts[p.i - 1], n = 2 * p.r + 2 * p.H;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        float v;
        if (k < p.r) v = p.st[k];
        else if (k < 2 * p.r) v = __uint_as_float(((unsigned)p.w1[(size_t)prev * p.r + (k - p.r)]) << 16);
        else if (k < 2 * p.r + p.H) v = p.hout[(size_t)(1 + p.i) * p.H + (k - 2 * p.r)];
        else v = p.f[k - 2 * p.r - p.H];
        p.u[k] = v;
    }
}
// gated recurrence: chunks (gate, cand, out) of raw + bias rounded to bf16; state and latent updates (oracle rounding points)
extern "C" __global__ void ds_mk_gate(const float* raw, const float* b, float* st, float* lat, int r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= r) return;
    const float g = bf16r(__fadd_rn(raw[i], b[i])), c = bf16r(__fadd_rn(raw[r + i], b[r + i])), o = bf16r(__fadd_rn(raw[2 * r + i], b[2 * r + i]));
    const float gate = bf16r(__fdiv_rn(1.0f, __fadd_rn(1.0f, fm_expf(-g)))), cand = bf16r(ink_tanhf(c));
    const float keep = bf16r(__fmul_rn(gate, st[i])), upd = bf16r(__fmul_rn(bf16r(__fsub_rn(1.0f, gate)), cand));
    st[i] = bf16r(__fadd_rn(keep, upd)); lat[i] = bf16r(ink_tanhf(o));
}
// draft logits of one step: out[v] = bf16(cap tanh(bf16(base[v] + bf16(fw[v] . lat + fb[v])) / cap)); one warp per row
struct DsLgP { const unsigned short* fw; const float* fb; const float* lat; const float* base; float* out; int V, r; float cap; };
extern "C" __global__ void __launch_bounds__(256) ds_logits(DsLgP p) {
    __shared__ float l[512];
    for (int k = threadIdx.x; k < p.r; k += blockDim.x) l[k] = p.lat[k];
    __syncthreads();
    const int lane = threadIdx.x & 31, v = blockIdx.x * 8 + (threadIdx.x >> 5); if (v >= p.V) return;
    const unsigned short* w = p.fw + (size_t)v * p.r; float s = 0.f;
    for (int k = lane; k < p.r; k += 32) s = __fmaf_rn(__uint_as_float(((unsigned)w[k]) << 16), l[k], s);
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (lane) return;
    const float bias = bf16r(__fadd_rn(s, p.fb[v])), x = bf16r(__fadd_rn(p.base[v], bias));
    p.out[v] = bf16r(__fmul_rn(p.cap, ink_tanhf(__fdiv_rn(x, p.cap))));
}
)KERNEL";

// host-side model data (InkGpu::ds) and per-state data (InkGState::ds)
struct InkDS {
    bool ready = false; int L = 3, nh = 24, nkv = 8, hd = 128, I = 9216, r = 256, win = 1024, B = 8, H = 0, V = 0, Vpad = 0; unsigned local = 5;
    int taps[4] = { 5, 23, 41, 48 }; float cap = 30.f, eps = 1e-6f;
    const FE8 *q[3], *k[3], *v[3], *o[3], *kc[3], *vc[3], *gate[3], *up[3], *down[3], *rnn = nullptr;
    CUdeviceptr alpha = 0, mask = 0, norm = 0, dfl[3], inl[3], postl[3], qn[3], kn[3], knc[3], mnorm = 0, rnnb = 0, w1 = 0, fw = 0, fb = 0, invf = 0;
    std::vector<float> mask_h;
    CUfunction f_mix = nullptr, f_nr = nullptr, f_store = nullptr, f_attn = nullptr, f_an = nullptr, f_silu = nullptr, f_mkin = nullptr, f_mkgate = nullptr, f_lg = nullptr;
    std::vector<CUdeviceptr> allocs;
};
struct InkDSState {
    int maxk = 0, pushed = 0;                              // pushed: positions whose context K/V is written
    CUdeviceptr kc[3], vc[3], ctx = 0, kraw = 0, vraw = 0, kn = 0, f = 0, R = 0, X = 0, q = 0, qn = 0, k8 = 0, kn8 = 0, v8 = 0, att = 0, o = 0,
                g8 = 0, u8 = 0, h8 = 0, M = 0, hout = 0, base = 0, u = 0, raw = 0, st = 0, lat = 0, lg = 0, drafts = 0, sc = 0, e0 = 0;
};
struct DsMixPH { CUdeviceptr t[4]; int ldt; CUdeviceptr alpha, w, out; int ldo, H; float eps; };
struct DsNRPH { CUdeviceptr x; int ldx; CUdeviceptr w, y; int ldy; CUdeviceptr cache; int ldc; int pos0, hd, rope; CUdeviceptr invf; float eps; };
struct DsAttPH { CUdeviceptr q, kc, vc, kb, vb, out, sc; int lo, P0, nb, nh, nkv, hd, maxk; float scale; };
struct DsANPH { CUdeviceptr R, A, w, X; int H; float eps; };
struct DsMkPH { CUdeviceptr w1; int r; CUdeviceptr hout; int i, H; CUdeviceptr f, st, drafts; int anchor; CUdeviceptr u; };
struct DsLgPH { CUdeviceptr fw, fb, lat, base, out; int V, r; float cap; };
