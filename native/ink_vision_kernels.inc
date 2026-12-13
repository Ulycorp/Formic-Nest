// ------------------------------------------------------------------------------------------------ W5: Inkling vision tower
// CPU and CUDA implementations of the SAME float32 computation (bit-identical, criterion VI1), mirror of the NumPy oracle
// formic/ink/ref_vision.py (float32 flow, criteria VI2a / VI2b of addendum E.2). Weights: BF16 values (decoded from the package
// by the caller, formic/ink/vision.py), float32 on the host, BF16 bits on the device (exact). Fixed orders shared by both sides:
//   dot(a, b, n), n % 8 == 0: 8 partial sums s_k = sum over i = k mod 8 of a_i * b_i (mul then add), then s_0 + s_1 + ... + s_7
//   LayerNorm: mean = (sequential sum) / n ; var = (sequential sum of (x - mean)^2) / n ; y = (x - mean) / sqrt(var + eps) * w + b
//   attention (per image, per head, per query): s_j = dot(q, k_j) * scale ; m = max ; e_j = fm_expf(s_j - m) ;
//   den = sequential sum ; out_d = sequential sum over j of (e_j / den) * v_jd
//   GELU = 0.5 x (1 + vis_erff(x / sqrt 2)) (vis_math.h) ; layer scale: x = x + lambda * y ; RoPE / position taps from the host.
struct InkVision {
    int H = 0, L = 0, nh = 0, hd = 0, I = 0, P = 20, M = 2, G = 32, TH = 0; float eps = 1e-5f;
    std::vector<std::vector<float>> w;                 // tensors in the order of fm_ink_vision_setup
    std::vector<CUdeviceptr> dw; bool on_gpu = false;   // device copies (bf16 bits for matrices, fp32 for vectors)
    CUfunction f_lin = nullptr, f_ln = nullptr, f_rope = nullptr, f_attn = nullptr, f_gelu = nullptr, f_axpy = nullptr, f_pos = nullptr;
};
enum { VW_PATCH = 0, VW_POS, VW_CLS, VW_CLSPOS, VW_PRELN_W, VW_PRELN_B, VW_M1, VW_M2, VW_LAYER0 };
enum { VL_QW = 0, VL_QB, VL_KW, VL_KB, VL_VW, VL_VB, VL_OW, VL_OB, VL_F1W, VL_F1B, VL_F2W, VL_F2B, VL_LN1W, VL_LN1B, VL_LN2W, VL_LN2B, VL_LAM1, VL_LAM2, VL_N };

static const char* INK_VISION_SRC = R"KERNEL(
__device__ __forceinline__ float vis_dot(const float* a, const u16* b, int n) {
    float s[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < n; i += 8)
        for (int k = 0; k < 8; k++) s[k] = s[k] + a[i + k] * __uint_as_float((unsigned)b[i + k] << 16);
    float r = s[0]; for (int k = 1; k < 8; k++) r = r + s[k]; return r;
}
__device__ __forceinline__ float vis_dotf(const float* a, const float* b, int n) {
    float s[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < n; i += 8)
        for (int k = 0; k < 8; k++) s[k] = s[k] + a[i + k] * b[i + k];
    float r = s[0]; for (int k = 1; k < 8; k++) r = r + s[k]; return r;
}
// Y[t * ldy + j] = dot(X_t, W_j) (+ b_j)
extern "C" __global__ void vis_lin(const float* X, int ldx, const u16* W, const float* b, float* Y, int ldy, int T, int M, int N) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (k >= (long long)T * M) return;
    const int t = (int)(k / M), j = (int)(k % M);
    float y = vis_dot(X + (size_t)t * ldx, W + (size_t)j * N, N);
    if (b) y = y + b[j];
    Y[(size_t)t * ldy + j] = y;
}
extern "C" __global__ void vis_ln(const float* X, const float* w, const float* b, float* Y, int H, float eps) {
    const float* x = X + (size_t)blockIdx.x * H; float* y = Y + (size_t)blockIdx.x * H;
    __shared__ float sm, sr;
    if (threadIdx.x == 0) {
        float s = 0.f; for (int i = 0; i < H; i++) s = s + x[i];
        const float m = s / (float)H; float v = 0.f; for (int i = 0; i < H; i++) { const float d = x[i] - m; v = v + d * d; }
        sm = m; sr = sqrtf(v / (float)H + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x) y[i] = (x[i] - sm) / sr * w[i] + b[i];
}
// q, k [T x nh x hd] in place: out = x * cos + rot(x) * sin, rot((x1, x2)) = (-x2, x1); cs / sn [T x hd]
extern "C" __global__ void vis_rope(float* q, float* k, const float* cs, const float* sn, int T, int nh, int hd) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (e >= (long long)T * nh * (hd / 2)) return;
    const int pr = (int)(e % (hd / 2)), h = (int)((e / (hd / 2)) % nh), t = (int)(e / ((long long)(hd / 2) * nh));
    const int i0 = 2 * pr, i1 = i0 + 1; const size_t o = ((size_t)t * nh + h) * hd;
    const float c0 = cs[(size_t)t * hd + i0], c1 = cs[(size_t)t * hd + i1], s0 = sn[(size_t)t * hd + i0], s1 = sn[(size_t)t * hd + i1];
    for (int u = 0; u < 2; u++) {
        float* x = u ? k : q; const float x1 = x[o + i0], x2 = x[o + i1];
        x[o + i0] = x1 * c0 + (-x2) * s0; x[o + i1] = x2 * c1 + x1 * s1;
    }
}
// one block per (query t, head h); seg[t] = (first row, rows) of t's image; S scratch [T x nh x maxk]
extern "C" __global__ void vis_attn(const float* q, const float* k, const float* v, float* o, const int* seg, int nh, int hd, float scale, float* S, int maxk) {
    const int t = blockIdx.x, h = blockIdx.y, a = seg[2 * t], n = seg[2 * t + 1];
    const float* qv = q + ((size_t)t * nh + h) * hd; float* s = S + ((size_t)t * nh + h) * maxk;
    __shared__ float red[256]; __shared__ float sden;
    float mx = -__int_as_float(0x7f800000);
    for (int j = threadIdx.x; j < n; j += blockDim.x) { const float x = vis_dotf(qv, k + ((size_t)(a + j) * nh + h) * hd, hd) * scale; s[j] = x; mx = fmaxf(mx, x); }
    red[threadIdx.x] = mx; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) s[j] = fm_expf(s[j] - mx);
    __syncthreads();
    if (threadIdx.x == 0) { float d = 0.f; for (int j = 0; j < n; j++) d = d + s[j]; sden = d; }
    __syncthreads();
    const float den = sden;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; j++) acc = acc + (s[j] / den) * v[((size_t)(a + j) * nh + h) * hd + d];
        o[((size_t)t * nh + h) * hd + d] = acc;
    }
}
extern "C" __global__ void vis_gelu_k(float* x, long long n) { const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = vis_gelu(x[i]); }
extern "C" __global__ void vis_axpy(float* x, const float* lam, const float* y, int T, int H) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)T * H) return;
    x[i] = x[i] + lam[i % H] * y[i];
}
// X[p] (patch embeddings) += sum_k E[idx[p][k]] * w[p][k], k = 0..3 in order
extern "C" __global__ void vis_pos(float* X, const u16* E, const int* idx, const float* wt, int P, int H) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (e >= (long long)P * H) return;
    const int p = (int)(e / H), d = (int)(e % H);
    float s = __uint_as_float((unsigned)E[(size_t)idx[4 * p] * H + d] << 16) * wt[4 * p];
    for (int q = 1; q < 4; q++) s = s + __uint_as_float((unsigned)E[(size_t)idx[4 * p + q] * H + d] << 16) * wt[4 * p + q];
    X[e] = X[e] + s;
}
)KERNEL";

// ---- CPU side (same operations)
static inline float vis_dot_cpu(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    alignas(32) float s[8]; _mm256_storeu_ps(s, acc);
    float r = s[0]; for (int k = 1; k < 8; k++) r = r + s[k]; return r;
}

static void vis_lin_cpu(InkModel& m, const float* X, int ldx, const std::vector<float>& W, const float* b, float* Y, int ldy, int T, int M, int N) {
    const int RB = 16, nb = (M + RB - 1) / RB;
    m.pool->run(nb, [&](int bi, int) {
        for (int j = bi * RB; j < std::min(M, (bi + 1) * RB); j++) for (int t = 0; t < T; t++) {
            float y = vis_dot_cpu(X + (size_t)t * ldx, W.data() + (size_t)j * N, N);
            if (b) y = y + b[j];
            Y[(size_t)t * ldy + j] = y;
        }
    });
}
static void vis_ln_cpu(const float* X, const float* w, const float* b, float* Y, int T, int H, float eps) {
    for (int t = 0; t < T; t++) {
        const float* x = X + (size_t)t * H; float* y = Y + (size_t)t * H;
        float s = 0.f; for (int i = 0; i < H; i++) s = s + x[i];
        const float mm = s / (float)H; float v = 0.f; for (int i = 0; i < H; i++) { const float d = x[i] - mm; v = v + d * d; }
        const float sr = sqrtf(v / (float)H + eps);
        for (int i = 0; i < H; i++) y[i] = (x[i] - mm) / sr * w[i] + b[i];
    }
}
static void vis_rope_cpu(float* q, float* k, const float* cs, const float* sn, int T, int nh, int hd) {
    for (int t = 0; t < T; t++) for (int h = 0; h < nh; h++) for (int pr = 0; pr < hd / 2; pr++) {
        const int i0 = 2 * pr, i1 = i0 + 1; const size_t o = ((size_t)t * nh + h) * hd;
        const float c0 = cs[(size_t)t * hd + i0], c1 = cs[(size_t)t * hd + i1], s0 = sn[(size_t)t * hd + i0], s1 = sn[(size_t)t * hd + i1];
        for (int u = 0; u < 2; u++) { float* x = u ? k : q; const float x1 = x[o + i0], x2 = x[o + i1]; x[o + i0] = x1 * c0 + (-x2) * s0; x[o + i1] = x2 * c1 + x1 * s1; }
    }
}
static void vis_attn_cpu(InkModel& m, const float* q, const float* k, const float* v, float* o, const std::vector<int>& seg, int T, int nh, int hd, float scale) {
    m.pool->run(T * nh, [&](int b, int) {
        const int t = b / nh, h = b % nh, a = seg[2 * t], n = seg[2 * t + 1];
        std::vector<float> s((size_t)n); const float* qv = q + ((size_t)t * nh + h) * hd;
        float mx = -INFINITY;
        for (int j = 0; j < n; j++) { const float* kv = k + ((size_t)(a + j) * nh + h) * hd;
            float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }; for (int i = 0; i < hd; i += 8) for (int kk = 0; kk < 8; kk++) acc[kk] = acc[kk] + qv[i + kk] * kv[i + kk];
            float r = acc[0]; for (int kk = 1; kk < 8; kk++) r = r + acc[kk];
            s[(size_t)j] = r * scale; mx = std::max(mx, s[(size_t)j]); }
        for (int j = 0; j < n; j++) s[(size_t)j] = fm_expf(s[(size_t)j] - mx);
        float den = 0.f; for (int j = 0; j < n; j++) den = den + s[(size_t)j];
        for (int d = 0; d < hd; d++) { float acc = 0.f; for (int j = 0; j < n; j++) acc = acc + (s[(size_t)j] / den) * v[((size_t)(a + j) * nh + h) * hd + d];
            o[((size_t)t * nh + h) * hd + d] = acc; }
    });
}

