// f1_paged_kernels.inc -- included by cuda_backend.inc after gpu_graph_kernels.inc. R1 (paged KV of F1): copies of g_attn_prep,
// g_attn_scores, g_attn_out and g_rows_gather whose K / V rows are addressed through the state's page table (pt[p >> psh] =
// page of position p; pages of 1 << psh rows in the pool of each attention slot). The original kernels are unchanged; these
// variants keep their order of computation exactly (only the row address differs): logits bit-identical (criterion PG1).
static const char* KV_PAGED_SRC = R"KERNEL(
__device__ __forceinline__ size_t pg_row(const int* pt, int psh, int p) { return ((size_t)pt[p >> psh] << psh) | (size_t)(p & ((1 << psh) - 1)); }
extern "C" __global__ void g_attn_prep_pg(const float* Q2, const float* Kp, const float* Vp, const float* qn, const float* kn,
        const float* cs, const float* sn, float* Qr, unsigned short* KC, unsigned short* VC, const int* dpos, int padd, int nh, int nkv, int hd, int rd, float eps,
        const int* pt, int psh) {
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
            const size_t off = (pg_row(pt, psh, pos0 + t) * nkv + h) * hd + i;
            KC[off] = bf16bits_(o); VC[off] = bf16bits_(Vp[((size_t)t * nkv + h) * hd + i]);
        }
    }
}
extern "C" __global__ void g_attn_scores_pg(const float* Qr, const unsigned short* KC, float* SC, const int* dpos, int padd, int nh, int nkv, int hd, int ldsc, float scale, const TreeP* tpp,
        const int* pt, int psh) {
    const TreeP& tp = *tpp; const int pos0 = *dpos + padd;
    const int t = blockIdx.y, h = blockIdx.z, grp = nh / nkv, kvh = h / grp, npos = pos0 + t + 1;
    const int p = blockIdx.x * blockDim.x + threadIdx.x; if (p >= npos || !tree_sees(tp, t, p, pos0)) return;
    const float* q = Qr + ((size_t)t * nh + h) * hd;
    const unsigned short* kr = KC + (pg_row(pt, psh, p) * nkv + kvh) * hd;
    float s = 0.f;
    for (int i = 0; i < hd; i++) s = __fadd_rn(s, __fmul_rn(q[i], bf16tof_(kr[i])));
    SC[((size_t)t * nh + h) * ldsc + p] = __fmul_rn(s, scale);
}
extern "C" __global__ void g_attn_out_pg(float* SC, const unsigned short* VC, const float* Q2, float* core, const int* dpos, int padd, int nh, int nkv, int hd, int ldsc, const TreeP* tpp,
        const int* pt, int psh) {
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
        for (int p = 0; p < npos; p++) if (tree_sees(tp, t, p, pos0)) acc = __fadd_rn(acc, __fmul_rn(sc[p], bf16tof_(vr[pg_row(pt, psh, p) * nkv * hd])));
        core[((size_t)t * nh + h) * hd + i] = bf16r(__fmul_rn(bf16r(acc), bf16r(fm_sigmoidf(gate[i]))));
    }
}
// tree commit of the KV rows, paged: row k of slot s is pool row pg_row(pos0 + k) of the slot
extern "C" __global__ void g_rows_gather_pg(unsigned char* base, unsigned long long slot_stride, int row_stride, int row_bytes, int nslots, int pos0, const TreeP path, int r,
        const int* pt, int psh) {
    const int s = blockIdx.y; if (s >= nslots) return;
    unsigned char* b = base + (size_t)s * slot_stride;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < row_bytes; e += gridDim.x * blockDim.x)
        for (int k = 0; k < r; k++) { const int src = path.parent[k]; if (src != k) b[pg_row(pt, psh, pos0 + k) * row_stride + e] = b[pg_row(pt, psh, pos0 + src) * row_stride + e]; }
}
)KERNEL";
