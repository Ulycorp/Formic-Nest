// The vision tower of Formic V2 on the graphics card (images, scanned pages).
//
// Same computation as fm_vision_forward (formic_core.cpp), with the same bf16 rounding points; the products and the attention run
// on the Tensor Cores (bf16 x bf16 -> fp32), so the sums are rounded in another order: not bit-identical to the processor's.
// Nothing stays on the card between two images: the weights (0.8 GB as bf16) are decoded by the processor block after block into
// two buffers and cross the bus while the card computes the block before, and the working memory is borrowed from the shared
// reserve of the conversations and the experts (q4_vm.inc), or from what is free. Must run on the thread that owns the card.
static const char* Q4V_KERNEL_SRC = R"KERNEL(
typedef unsigned short u16; typedef unsigned int u32;
__device__ __forceinline__ u32 rb(float x) { u32 b = __float_as_uint(x); b += 0x7fffu + ((b >> 16) & 1u); return b >> 16; }      // nearest, ties to even
__device__ __forceinline__ float bf(u16 x) { return __uint_as_float((u32)x << 16); }
__device__ __forceinline__ float rf(float x) { return __uint_as_float(rb(x) << 16); }
__device__ __forceinline__ void ldm4(u32* r, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm2(u32& r0, u32& r1, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p); asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldm2t(u32& r0, u32& r1, const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p); asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void mma(float* d, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Y [T x M] = bf16(X [T x n] . W [M x n]' + b); act 1: then GELU (tanh), 2: GELU (erf). n: a multiple of 16. Block: 64 rows x 64 outputs
extern "C" __global__ void __launch_bounds__(256) v_lin(const u16* X, const int ldx, const u16* W, const float* b, u16* Y, const int ldy, const int T, const int M, const int n, const int act) {
    __shared__ __align__(16) u16 Xs[64 * 72]; __shared__ __align__(16) u16 Ws[64 * 72];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t0 = blockIdx.x * 64, m0 = blockIdx.y * 64, r = tid >> 2, c = 16 * (tid & 3), wr = (warp & 3) * 16, wc = (warp >> 2) * 32;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const uint4 z = make_uint4(0, 0, 0, 0); const bool hx = t0 + r < T, hw = m0 + r < M;
    const u16* xr = X + (size_t)(t0 + r) * ldx + c; const u16* wrw = W + (size_t)(m0 + r) * n + c; uint4* xd = (uint4*)(Xs + r * 72 + c); uint4* wd = (uint4*)(Ws + r * 72 + c);
    for (int k0 = 0; k0 < n; k0 += 64) {
        const bool in = k0 + c < n;
        if (in && hx) { const uint4* s = (const uint4*)(xr + k0); xd[0] = s[0]; xd[1] = s[1]; } else { xd[0] = z; xd[1] = z; }
        if (in && hw) { const uint4* s = (const uint4*)(wrw + k0); wd[0] = s[0]; wd[1] = s[1]; } else { wd[0] = z; wd[1] = z; }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            u32 a[4]; ldm4(a, Xs + (wr + (lane & 15)) * 72 + 16 * ks + 8 * (lane >> 4));
#pragma unroll
            for (int q = 0; q < 4; q++) { u32 b0, b1; ldm2(b0, b1, Ws + (wc + 8 * q + (lane & 7)) * 72 + 16 * ks + 8 * ((lane >> 3) & 1)); mma(acc[q], a, b0, b1); }
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = t0 + wr + (lane >> 2) + 8 * (i >> 1), m = m0 + wc + 8 * q + 2 * (lane & 3) + (i & 1);
            if (t < T && m < M) {
                float v = rf(acc[q][i] + b[m]);
                if (act == 1) v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))); else if (act == 2) v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
                Y[(size_t)t * ldy + m] = (u16)rb(v);
            }
        }
}
// LayerNorm (eps 1e-6) of T rows of H values (a multiple of 32), one warp each
extern "C" __global__ void __launch_bounds__(256) v_ln(const u16* X, const float* w, const float* b, u16* Y, const int T, const int H) {
    const int lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5); if (t >= T) return;
    const u16* x = X + (size_t)t * H; u16* y = Y + (size_t)t * H;
    float s = 0.f; for (int i = lane; i < H; i += 32) s += bf(x[i]);
#pragma unroll
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    const float mu = s / (float)H; float v = 0.f; for (int i = lane; i < H; i += 32) { const float d = bf(x[i]) - mu; v += d * d; }
#pragma unroll
    for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    const float r = 1.0f / sqrtf(v / (float)H + 1e-6f);
    for (int i = lane; i < H; i += 32) y[i] = (u16)rb((bf(x[i]) - mu) * r * w[i] + b[i]);
}
extern "C" __global__ void v_add(u16* X, const u16* Y, const long long n) { const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) X[i] = (u16)rb(bf(X[i]) + bf(Y[i])); }
// rotary embedding of the queries and the keys, in place: QKV [N x 3 x nh x hd]; rc / rs [N x hd]
extern "C" __global__ void v_rope(u16* QKV, const float* rc, const float* rs, const int N, const int nh, const int hd) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; const int h2 = hd / 2, per = 2 * nh * h2; if (e >= (long long)N * per) return;
    const int t = (int)(e / per), o = (int)(e % per), i = o % h2, j = o / h2; u16* x = QKV + (size_t)t * 3 * nh * hd + j * hd; const float* c = rc + (size_t)t * hd; const float* s = rs + (size_t)t * hd;
    const float a = bf(x[i]), b = bf(x[i + h2]); x[i] = (u16)rb(a * c[i] - b * s[i]); x[i + h2] = (u16)rb(b * c[i + h2] + a * s[i + h2]);
}
// attention of all the patches of an image: block = 128 queries of a head (16 per warp) against all the keys, 64 at a time; the
// softmax is made on the way (the largest score so far; what was summed is scaled when it changes). hd = 72, padded to 80
#define VD 80
extern "C" __global__ void __launch_bounds__(256) v_attn(const u16* QKV, u16* O, const int N, const int nh, const float scale) {
    __shared__ __align__(16) u16 Ks[64 * VD]; __shared__ __align__(16) u16 Vs[64 * VD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q0 = blockIdx.x * 128, h = blockIdx.y, H = nh * 72, ld = 3 * H; const uint4 z = make_uint4(0, 0, 0, 0);
    if (tid < 128) *(uint4*)((tid < 64 ? Ks : Vs) + (tid & 63) * VD + 72) = z;
    for (int i = tid; i < 1152; i += 256) {                       // the queries: 64 rows in each buffer
        const int p = i / 576, r = (i % 576) / 9, c = (i % 9) * 8, t = q0 + 64 * p + r;
        *(uint4*)((p ? Vs : Ks) + r * VD + c) = t < N ? *(const uint4*)(QKV + (size_t)t * ld + h * 72 + c) : z;
    }
    __syncthreads();
    u32 qa[5][4]; const u16* qs = (warp < 4 ? Ks : Vs) + ((warp & 3) * 16 + (lane & 15)) * VD + 8 * (lane >> 4);
#pragma unroll
    for (int k = 0; k < 5; k++) ldm4(qa[k], qs + 16 * k);
    float o[9][4], m[2], den[2] = { 0.f, 0.f }; m[0] = m[1] = -1e30f;
#pragma unroll
    for (int d = 0; d < 9; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    for (int j0 = 0; j0 < N; j0 += 64) {
        __syncthreads();
        for (int i = tid; i < 1152; i += 256) {
            const int p = i / 576, r = (i % 576) / 9, c = (i % 9) * 8, t = j0 + r;
            *(uint4*)((p ? Vs : Ks) + r * VD + c) = t < N ? *(const uint4*)(QKV + (size_t)t * ld + (p + 1) * H + h * 72 + c) : z;
        }
        __syncthreads();
        float s[8][4], mx[2]; mx[0] = mx[1] = -1e30f;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.f;
#pragma unroll
            for (int k = 0; k < 5; k++) { u32 b0, b1; ldm2(b0, b1, Ks + (8 * t + (lane & 7)) * VD + 16 * k + 8 * ((lane >> 3) & 1)); mma(s[t], qa[k], b0, b1); }
            const int key = j0 + 8 * t + 2 * (lane & 3);
#pragma unroll
            for (int i = 0; i < 4; i++) { s[t][i] = key + (i & 1) < N ? s[t][i] * scale : -1e30f; mx[i >> 1] = fmaxf(mx[i >> 1], s[t][i]); }
        }
        float f[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1)); mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const float n = fmaxf(m[i], mx[i]); f[i] = expf(m[i] - n); m[i] = n; den[i] *= f[i];
        }
#pragma unroll
        for (int d = 0; d < 9; d++) { o[d][0] *= f[0]; o[d][1] *= f[0]; o[d][2] *= f[1]; o[d][3] *= f[1]; }
#pragma unroll
        for (int a = 0; a < 4; a++) {
            u32 pa[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int t = 2 * a + (i >> 1), w = i & 1; const u32 x = rb(expf(s[t][2 * w] - m[w])), y = rb(expf(s[t][2 * w + 1] - m[w]));
                den[w] += __uint_as_float(x << 16) + __uint_as_float(y << 16); pa[i] = x | (y << 16);
            }
#pragma unroll
            for (int d = 0; d < 9; d++) { u32 b0, b1; ldm2t(b0, b1, Vs + (16 * a + 8 * ((lane >> 3) & 1) + (lane & 7)) * VD + 8 * d); mma(o[d], pa, b0, b1); }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) { den[i] += __shfl_xor_sync(0xffffffffu, den[i], 1); den[i] += __shfl_xor_sync(0xffffffffu, den[i], 2); }
#pragma unroll
    for (int d = 0; d < 9; d++)
#pragma unroll
        for (int i = 0; i < 4; i++) { const int t = q0 + warp * 16 + (lane >> 2) + 8 * (i >> 1); if (t < N) O[(size_t)t * H + h * 72 + 8 * d + 2 * (lane & 3) + (i & 1)] = (u16)rb(o[d][i] / den[i >> 1]); }
}
)KERNEL";

struct Q4Vis {
    CUmodule mod = nullptr; CUstream s = nullptr; CUevent ev[2] = { nullptr, nullptr }; CUfunction f_lin = nullptr, f_ln = nullptr, f_add = nullptr, f_rope = nullptr, f_attn = nullptr;
    unsigned char* host[2] = { nullptr, nullptr }; size_t host_len = 0; std::vector<uint16_t> pos; int bad = 0; std::string why; double t[4] = { 0, 0, 0, 0 };     // t: decoding, waiting, all, images
};
static size_t q4_vis_buf(const Model& v) {                    // bytes of one buffer of weights: a block, or the first matrix of the merger, with their vectors
    const auto& B = v.v_blocks[0]; auto M = [](const FE8* m) { return (size_t)m->m * m->n * 2; };
    const size_t blk = M(B.qkv) + M(B.proj) + M(B.fc1) + M(B.fc2) + 4 * ((size_t)4 * v.v_patch->m + B.qkv->m + B.proj->m + B.fc1->m + B.fc2->m);
    return std::max(blk, M(v.v_mfc1) + 4 * (size_t)v.v_mfc1->m + 8 * (size_t)v.v_patch->m) + 16 * 256;
}
static const int Q4V_F = 1024;                                // rows of the MLP at once
static size_t q4_vis_bytes(const Model& v, int N) {
    const size_t Hv = v.v_patch->m, I = v.v_blocks[0].fc1->m, n = (size_t)N, hd = Hv / 16;
    const size_t in = std::max((size_t)v.v_patch->n * 2 * n, 6 * Hv * n);      // the patches are read before the first queries are written there
    return 2 * q4_vis_buf(v) + in + 3 * 2 * Hv * n + (size_t)Q4V_F * I * 2 + 2 * 4 * n * 128 + (hd > 128 ? 1u << 20 : 0) + 16 * 256;
}
static bool q4_vis_setup(Q4Model& m) {
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    if (K.vis) return !K.vis->bad;
    K.vis = new Q4Vis(); Q4Vis& V = *K.vis; auto no = [&](const std::string& w) { V.bad = 1; V.why = w; return false; };
    if (Q4_METAL || G.cc_major < 8) return no("this card has no bf16 Tensor Cores");
    if (q4_env_int("FORMIC_Q4_VISION_GPU", 1) == 0) return no("FORMIC_Q4_VISION_GPU=0");
    const Model& v = *m.vis; const int Hv = (int)v.v_patch->m;
    if (Hv != 72 * m.vis_heads || Hv % 32 || v.v_patch->n % 16 || v.v_blocks[0].fc1->m % 16) return no("another shape of vision tower");
    void* prog = nullptr; if (a.nvrtcCreateProgram(&prog, Q4V_KERNEL_SRC, "q4v.cu", 0, nullptr, nullptr) != 0) return no("nvrtcCreateProgram failed (vision)");
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(G.arch); const char* opts[] = { arch.c_str(), "--std=c++17", "-default-device" };
    const int rc = a.nvrtcCompileProgram(prog, 3, opts); size_t ls = 0; a.nvrtcGetProgramLogSize(prog, &ls); std::string log(ls, '\0'); if (ls) a.nvrtcGetProgramLog(prog, &log[0]);
    if (rc != 0) { a.nvrtcDestroyProgram(&prog); return no("NVRTC compilation failed (vision): " + log); }
    size_t cs = 0; a.nvrtcGetCUBINSize(prog, &cs); std::vector<char> cubin(cs); a.nvrtcGetCUBIN(prog, cubin.data()); a.nvrtcDestroyProgram(&prog);
    if (!G.check(a.cuModuleLoadData(&V.mod, cubin.data()), "vision module load")) return no(G.err);
    struct { CUfunction* f; const char* n; } fs[] = { { &V.f_lin, "v_lin" }, { &V.f_ln, "v_ln" }, { &V.f_add, "v_add" }, { &V.f_rope, "v_rope" }, { &V.f_attn, "v_attn" } };
    for (auto& e : fs) if (!G.check(a.cuModuleGetFunction(e.f, V.mod, e.n), "vision get function")) return no(G.err + " " + e.n);
    if (!G.check(a.cuStreamCreate(&V.s, 0), "vision stream") || !G.check(a.cuEventCreate(&V.ev[0], 0), "vision event") || !G.check(a.cuEventCreate(&V.ev[1], 0), "vision event")) return no(G.err);
    V.host_len = q4_vis_buf(v);
    for (auto& h : V.host) { void* q = nullptr; if (!G.check(a.cuMemAllocHost(&q, V.host_len), "vision host buffers")) return no(G.err); K.pinned.push_back(q); h = (unsigned char*)q; }
    return true;
}
static void q4_vis_close(Q4Model& m) { Q4Gpu& K = *m.qg; if (K.vis && K.vis->mod && m.gpu->api.cuModuleUnload) m.gpu->api.cuModuleUnload(K.vis->mod); delete K.vis; K.vis = nullptr; }
// the matrices as bf16 [m][n], one after the other in dst (offsets in off), decoded by the threads of the tower
static size_t q4_vis_decode(Model& v, const std::vector<const FE8*>& Ms, unsigned char* dst, size_t* off) {
    struct T { const FE8* M; uint32_t p; uint16_t* d; }; std::vector<T> ts; size_t w = 0;
    for (size_t i = 0; i < Ms.size(); i++) { off[i] = w; for (uint32_t p = 0; p < Ms[i]->npages(); p++) ts.push_back({ Ms[i], p, (uint16_t*)(dst + w) }); w = (w + (size_t)Ms[i]->m * Ms[i]->n * 2 + 255) & ~(size_t)255; }
    v.pool->run((int)ts.size(), [&](int i, int tid) {
        const T& t = ts[(size_t)i]; const FE8& M = *t.M; int32_t* u = v.ubuf[tid].data(); float* f = v.wbuf[tid].data(); Dec d = M.dec_at_page(t.p);
        for (uint32_t r = M.page_r0(t.p); r < M.page_r1(t.p); r++) {
            M.decode_row(&d, u); M.canon_row(u, r, f); uint16_t* o = t.d + (size_t)r * M.n;
            for (uint32_t c = 0; c < M.n; c++) { uint32_t b; memcpy(&b, &f[c], 4); o[c] = (uint16_t)(b >> 16); }
        }
    });
    return w;
}
struct Q4VisMem {                                             // the working memory of an image: blocks of the shared reserve, or free memory
    Q4Model& m; Q4VmBuf b; CUdeviceptr d = 0; size_t used = 0, len = 0; bool ok = false;
    Q4VisMem(Q4Model& m_, size_t bytes) : m(m_), len(bytes) {
        GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& K = *m.qg;
        if (K.vm && !K.vm->dead && K.vm->h.size() * K.vm->ch >= bytes + 32 * K.vm->ch) {
            Q4Vm& v = *K.vm; std::vector<unsigned long long> got;
            if (q4_vm_range(v, b, bytes)) {
                ok = q4_vm_take(v, b.len / v.ch, got);
                while (ok && !got.empty()) { ok = q4_vm_map(v, b.va + (CUdeviceptr)(b.h.size() * v.ch), got.back()); if (ok) { b.h.push_back(got.back()); got.pop_back(); } }
                if (!got.empty()) q4_vm_give(v, got);
            }
            if (ok) { d = b.va; return; }
            release();
        }
        size_t fr = 0, tot = 0; a.cuMemGetInfo(&fr, &tot);
        if (fr >= bytes + ((size_t)128 << 20) && a.cuMemAlloc(&d, bytes) == 0) { ok = true; return; }
        d = 0; set_err("no " + std::to_string(bytes >> 20) + " MB of video memory for an image");
    }
    void release() {
        if (!b.va) return; Q4Vm& v = *m.qg->vm; CudaApi& a = v.G->api; q4_vm_idle(v);
        for (size_t i = 0; i < b.h.size(); i++) a.cuMemUnmap(b.va + (CUdeviceptr)(i * v.ch), v.ch);
        a.cuMemAddressFree(b.va, b.len); q4_vm_give(v, b.h); b = Q4VmBuf();
    }
    CUdeviceptr get(size_t n) { n = (n + 255) & ~(size_t)255; if (used + n > len) return 0; used += n; return d + (CUdeviceptr)(used - n); }
    ~Q4VisMem() { if (b.va) release(); else if (d) m.gpu->api.cuMemFree(d); }
};
static bool q4_vis_run(Q4Model& m, const float* patches, int N, int gh, int gw, float* out) {
    Q4Gpu& K = *m.qg; GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Vis& V = *K.vis; Model& v = *m.vis; const double t0 = now_s();
    const int Hv = (int)v.v_patch->m, Pin = (int)v.v_patch->n, I = (int)v.v_blocks[0].fc1->m, nh = m.vis_heads, hd = 72, HT = m.c.hidden; const size_t n = (size_t)N; CUstream s = V.s;
    Q4VisMem mem(m, q4_vis_bytes(v, N)); if (!mem.ok) return false;
    CUdeviceptr dW[2] = { mem.get(q4_vis_buf(v)), mem.get(q4_vis_buf(v)) }, dQ = mem.get(std::max(n * Pin * 2, n * 6 * Hv)), dX = mem.get(n * Hv * 2), dN = mem.get(n * Hv * 2), dO = mem.get(n * Hv * 2),
                dF = mem.get((size_t)Q4V_F * I * 2), dc = mem.get(n * hd * 4), ds = mem.get(n * hd * 4);
    if (!ds) { set_err("vision: working memory too small"); return false; }
    struct Wait { CudaApi& a; CUstream s; ~Wait() { a.cuStreamSynchronize(s); } } wait{ a, s };             // (nothing under way when the memory goes back)
    auto run = [&](CUfunction f, unsigned gx, unsigned gy, unsigned bx, void** args, const char* w) { if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, s, args), w)) { set_err(G.err); return false; } return true; };
    auto lin = [&](CUdeviceptr X, int ldx, CUdeviceptr W, CUdeviceptr b, CUdeviceptr Y, int ldy, int T, int M, int nn, int act) { void* g[] = { &X, &ldx, &W, &b, &Y, &ldy, &T, &M, &nn, &act }; return run(V.f_lin, (unsigned)(T + 63) / 64, (unsigned)(M + 63) / 64, 256, g, "vision product"); };
    auto ln = [&](CUdeviceptr X, CUdeviceptr w, CUdeviceptr b, CUdeviceptr Y) { int T = N, H = Hv; void* g[] = { &X, &w, &b, &Y, &T, &H }; return run(V.f_ln, (unsigned)(N + 7) / 8, 1, 256, g, "vision norm"); };
    auto add = [&](CUdeviceptr X, CUdeviceptr Y) { long long e = (long long)n * Hv; void* g[] = { &X, &Y, &e }; return run(V.f_add, (unsigned)((e + 255) / 256), 1, 256, g, "vision sum"); };
    int turn = 0; size_t off[8], len = 0; unsigned char* h = nullptr; CUdeviceptr D = 0; bool used[2] = { false, false };
    // a buffer of weights: the matrices, then the vectors; the card is still at the block before
    auto open = [&](const std::vector<const FE8*>& Ms) {
        const double t1 = now_s(); if (used[turn] && !G.check(a.cuEventSynchronize(V.ev[turn]), "vision wait")) { set_err(G.err); return false; }
        const double t2 = now_s(); h = V.host[turn]; D = dW[turn]; len = q4_vis_decode(v, Ms, h, off); V.t[1] += t2 - t1; V.t[0] += now_s() - t2; return true;
    };
    auto vec = [&](const std::vector<float>& x) { const size_t o = len; memcpy(h + o, x.data(), x.size() * 4); len = (len + x.size() * 4 + 255) & ~(size_t)255; return D + (CUdeviceptr)o; };
    auto send = [&]() { if (len > V.host_len) { set_err("vision: weights too large"); return false; } if (!G.check(a.cuMemcpyHtoDAsync(D, h, len, s), "vision weights")) { set_err(G.err); return false; } return true; };
    auto close = [&]() { used[turn] = true; const bool ok = G.check(a.cuEventRecord(V.ev[turn], s), "vision event"); if (!ok) set_err(G.err); if (a.cuStreamQuery) a.cuStreamQuery(s); turn ^= 1; return ok; };
    // the patches, their learned positions (bilinear, align_corners) and their rotary angles, in the order of the processor: 2 x 2 squares
    std::vector<int> pr(n), pc(n); { size_t k = 0; const int t = N / (gh * gw); for (int ti = 0; ti < t; ti++) for (int bh = 0; bh < gh / 2; bh++) for (int bw = 0; bw < gw / 2; bw++) for (int q = 0; q < 4; q++, k++) { pr[k] = bh * 2 + (q >> 1); pc[k] = bw * 2 + (q & 1); } }
    std::vector<uint16_t> pb(n * Pin), pe(n * Hv); std::vector<float> rc(n * hd), rs(n * hd); const FE8& E = *v.v_pos; const int Gs = (int)std::lround(std::sqrt((double)E.m)), nf = hd / 4;
    if (V.pos.empty()) { size_t o1 = 0; V.pos.resize((size_t)E.m * Hv); q4_vis_decode(v, { &E }, (unsigned char*)V.pos.data(), &o1); }
    float inv[32]; for (int i = 0; i < nf; i++) inv[i] = 1.0f / powf(10000.0f, (float)(2 * i) / (float)(hd / 2));
    v.pool->run((N + 63) / 64, [&](int bi, int) {
        for (size_t k = (size_t)bi * 64; k < std::min(n, (size_t)(bi + 1) * 64); k++) {
            for (int c = 0; c < Pin; c++) { uint32_t u; memcpy(&u, &patches[k * Pin + c], 4); pb[k * Pin + c] = (uint16_t)(u >> 16); }
            const float fh = torch_linspace(0.f, (float)(Gs - 1), gh, pr[k]), fw = torch_linspace(0.f, (float)(Gs - 1), gw, pc[k]); const int h0 = (int)fh, w0 = (int)fw, h1 = std::min(h0 + 1, Gs - 1), w1 = std::min(w0 + 1, Gs - 1);
            const float dh = fh - (float)h0, dw = fw - (float)w0, wt[4] = { (1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw }; const int id[4] = { h0 * Gs + w0, h0 * Gs + w1, h1 * Gs + w0, h1 * Gs + w1 };
            for (int c = 0; c < Hv; c++) { float x = 0.f; for (int q = 0; q < 4; q++) x += bf16tof(V.pos[(size_t)id[q] * Hv + c]) * wt[q]; x = bf16r(x); uint32_t u; memcpy(&u, &x, 4); pe[k * Hv + c] = (uint16_t)(u >> 16); }
            for (int i = 0; i < hd; i++) { const int j = i % (hd / 2); const float g = j < nf ? (float)pr[k] * inv[j] : (float)pc[k] * inv[j - nf]; rc[k * hd + i] = cosf(g); rs[k * hd + i] = sinf(g); }
        }
    });
    if (!G.check(a.cuMemcpyHtoD(dQ, pb.data(), pb.size() * 2), "patches") || !G.check(a.cuMemcpyHtoD(dO, pe.data(), pe.size() * 2), "positions") || !G.check(a.cuMemcpyHtoD(dc, rc.data(), rc.size() * 4), "angles") || !G.check(a.cuMemcpyHtoD(ds, rs.data(), rs.size() * 4), "angles")) { set_err(G.err); return false; }
    { if (!open({ v.v_patch })) return false; const CUdeviceptr b = vec(v.v_patch_b); if (!send() || !lin(dQ, Pin, D + off[0], b, dX, Hv, N, Hv, Pin, 0) || !add(dX, dO) || !close()) return false; }
    int done = 0;
    for (auto& B : v.v_blocks) {
        if (g_vision_debug_blocks >= 0 && done == g_vision_debug_blocks) break;
        done++;
        if (!open({ B.qkv, B.proj, B.fc1, B.fc2 })) return false;
        const CUdeviceptr n1w = vec(B.n1w), n1b = vec(B.n1b), n2w = vec(B.n2w), n2b = vec(B.n2b), qb = vec(B.qkv_b), ob = vec(B.proj_b), f1 = vec(B.fc1_b), f2 = vec(B.fc2_b);
        if (!send() || !ln(dX, n1w, n1b, dN) || !lin(dN, Hv, D + off[0], qb, dQ, 3 * Hv, N, 3 * Hv, Hv, 0)) return false;
        { int T = N, H = nh, d = hd; void* g[] = { &dQ, &dc, &ds, &T, &H, &d }; if (!run(V.f_rope, (unsigned)(((long long)N * nh * hd + 255) / 256), 1, 256, g, "vision rope")) return false; }
        { int T = N, H = nh; float sc = 1.0f / sqrtf((float)hd); void* g[] = { &dQ, &dN, &T, &H, &sc }; if (!run(V.f_attn, (unsigned)(N + 127) / 128, (unsigned)nh, 256, g, "vision attention")) return false; }
        if (!lin(dN, Hv, D + off[1], ob, dO, Hv, N, Hv, Hv, 0) || !add(dX, dO) || !ln(dX, n2w, n2b, dN)) return false;
        for (int r = 0; r < N; r += Q4V_F) { const int T = std::min(Q4V_F, N - r); const CUdeviceptr o = (CUdeviceptr)((size_t)r * Hv * 2); if (!lin(dN + o, Hv, D + off[2], f1, dF, I, T, I, Hv, 1) || !lin(dF, I, D + off[3], f2, dO + o, Hv, T, Hv, I, 0)) return false; }
        if (!add(dX, dO) || !close()) return false;
    }
    std::vector<uint16_t> r; size_t nr;
    if (g_vision_debug_blocks >= 0) nr = n * Hv;                                                             // tests: the residual stream after that many blocks
    else {
        const int M4 = N / 4; nr = (size_t)M4 * HT;
        { if (!open({ v.v_mfc1 })) return false; const CUdeviceptr w = vec(v.v_mnw), b = vec(v.v_mnb), b1 = vec(v.v_mfc1_b); if (!send() || !ln(dX, w, b, dN) || !lin(dN, 4 * Hv, D + off[0], b1, dO, 4 * Hv, M4, 4 * Hv, 4 * Hv, 2) || !close()) return false; }
        { if (!open({ v.v_mfc2 })) return false; const CUdeviceptr b2 = vec(v.v_mfc2_b); if (!send() || !lin(dO, 4 * Hv, D + off[0], b2, dX, HT, M4, HT, 4 * Hv, 0) || !close()) return false; }
    }
    const double t1 = now_s(); r.resize(nr); if (!G.check(a.cuStreamSynchronize(s), "vision") || !G.check(a.cuMemcpyDtoH(r.data(), dX, nr * 2), "vision result")) { set_err(G.err); return false; }
    for (size_t i = 0; i < nr; i++) out[i] = bf16tof(r[i]);
    V.t[1] += now_s() - t1; V.t[2] += now_s() - t0; V.t[3] += 1; return true;
}
// what an image of N patches needs on this card, in bytes (0: images are computed by the processor here)
FM_API double fm_q4_vision_gpu_bytes(void* p, int N) {
    Q4Model& m = Q4(p); if (!m.vis || !q4_gpu_on(m)) return 0;
    if (!m.gpu->check(m.gpu->api.cuCtxSetCurrent(m.gpu->ctx), "context")) return 0;
    if (!q4_vis_setup(m)) { set_err(m.qg->vis->why); return 0; }
    return (double)q4_vis_bytes(*m.vis, N);
}
// as fm_q4_vision_forward, on the card. 0: done; 1: not possible now (fm_last_error says why): use fm_q4_vision_forward
FM_API int fm_q4_vision_forward_gpu(void* p, const float* patches, int N, const int32_t* grids, int nimg, float* out) {
    Q4Model& m = Q4(p); if (!m.vis || !q4_gpu_on(m)) { set_err("no vision tower, or the GPU graph is off"); return 1; }
    GpuBackend& G = *m.gpu; if (!G.check(G.api.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return 1; }
    if (!q4_vis_setup(m)) { set_err(m.qg->vis->why); return 1; }
    const size_t H = g_vision_debug_blocks >= 0 ? (size_t)m.vis->v_patch->m * 4 : (size_t)m.c.hidden; int k = 0;
    for (int g = 0; g < nimg; g++) {
        const int t = grids[3 * g], h = grids[3 * g + 1], w = grids[3 * g + 2], n = t * h * w; if (t < 1 || h < 2 || w < 2 || h % 2 || w % 2 || k + n > N) { set_err("bad vision grid"); return -1; }
        if (!q4_vis_run(m, patches + (size_t)k * m.vis->v_patch->n, n, h, w, out + (size_t)(k / 4) * H)) return 1;
        k += n;
    }
    return 0;
}
FM_API int fm_q4_vision_times(void* p, double* out) { Q4Model& m = Q4(p); if (!m.qg || !m.qg->vis) return 0; for (int i = 0; i < 4; i++) out[i] = m.qg->vis->t[i]; return 1; }
