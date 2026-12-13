// ------------------------------------------------------------------------------------------------ logits processor (W2)
// Definition registered before any implementation: addendum E of docs/CRITERES_INKLING.md (= addendum I of
// docs/CRITERES_NUMERIQUES_R0V3.md). Per output row r of the next call, a sparse table of entries (token v, flags, bias b,
// generated count c_gen) and an optional bit mask of allowed tokens; in this order, float32 IEEE, no contraction:
//   flags & 1 : l = l + b                                   (logit bias)
//   flags & 2 : l = l > 0 ? l / rep : l * rep               (repetition penalty, the token occurs in prompt + output)
//   flags & 4 : s = float(c_gen) * freq ; s = s + pres ; l = l - s      (presence / frequency, the token occurs in the output)
//   mask bit 0: l = -inf
// A token without entry and with its mask bit set is untouched (no "+ 0"). The CPU (lp_apply_cpu, lp.inc) and the kernel below
// do the same operations in the same order: the processed rows are bit-identical (criterion LP2). Both modules (F1, Inkling) are
// compiled with --fmad=false.
struct LPArm {
    bool on = false;
    int V = 0, rows = 0, mwords = 0;                // row length; rows of the table; mask words per row (0 = no mask)
    float rep = 1.f, pres = 0.f, freq = 0.f;
    std::vector<float> prm;                         // rows x 3 (rep, pres, freq) of every row (W4: rows of several requests)
    std::vector<int32_t> off, ids, flags, cgen;     // off[rows + 1] into the entry arrays
    std::vector<float> bias;
    std::vector<uint32_t> mask;                     // rows x mwords (bit v set = token v allowed)
    // device copy (CUdeviceptr values), capacities in elements; a capacity change bumps the CUDA graph epoch
    unsigned long long d_off = 0, d_ids = 0, d_flags = 0, d_cgen = 0, d_bias = 0, d_mask = 0, d_prm = 0;
    size_t cap_rows = 0, cap_ent = 0, cap_mask = 0, cap_prm = 0;
    uint64_t uploads = 0, applied_cpu = 0, applied_gpu = 0;
};

static const char* LP_KERNEL_SRC = R"KERNEL(
// one block per row; entries first (each token appears at most once per row), then the mask
extern "C" __global__ void __launch_bounds__(256) fm_lp_rows(float* L, int ld, int V, const int* off, const int* ids, const int* flags,
        const float* bias, const int* cgen, const float* prm, const unsigned* mask, int mwords, int row0) {
    const int r = blockIdx.x, tr = row0 + r;
    const float rep = prm[(size_t)tr * 3], pres = prm[(size_t)tr * 3 + 1], freq = prm[(size_t)tr * 3 + 2];
    float* x = L + (size_t)r * ld;
    for (int e = off[tr] + threadIdx.x; e < off[tr + 1]; e += blockDim.x) {
        const int v = ids[e], f = flags[e];
        float l = x[v];
        if (f & 1) l = l + bias[e];
        if (f & 2) l = l > 0.f ? l / rep : l * rep;
        if (f & 4) { float s = (float)cgen[e] * freq; s = s + pres; l = l - s; }
        x[v] = l;
    }
    if (mwords > 0) {
        __syncthreads();
        const unsigned* m = mask + (size_t)tr * mwords;
        for (int v = threadIdx.x; v < V; v += blockDim.x)
            if (!((m[v >> 5] >> (v & 31)) & 1u)) x[v] = -__int_as_float(0x7f800000);
    }
}
)KERNEL";
