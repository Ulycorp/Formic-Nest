// ------------------------------------------------------------------------------------------------ logits processor (W2), host side
// Table layout and arithmetic: lp_kernels.inc. The caller (formic/api/logits.py) arms the tables right before the call whose output
// rows they describe (row r of the table = output row r of that call: the last row of a forward, or every row of a verification
// pass / tree), then disarms. The processor is applied inside the core on every row it returns, selects from or samples from:
// CPU graph (lp_apply_cpu after the LM head), F1 GPU graph (before g_select / the logits download, also inside CUDA graphs:
// graph key bit 49) and Inkling GPU graph (before ink_samp / ink_argmax / the row outputs of a verification pass).
static void lp_apply_cpu(Model& md, float* rows, int nrows, int ld, int row0) {
    LPArm& A = md.lp;
    if (!A.on) return;
    for (int r = 0; r < nrows; r++) {
        const int tr = row0 + r;
        if (tr < 0 || tr >= A.rows) continue;
        float* x = rows + (size_t)r * ld;
        for (int e = A.off[tr]; e < A.off[tr + 1]; e++) {
            const int v = A.ids[e], f = A.flags[e];
            float l = x[v];
            if (f & 1) l = l + A.bias[e];
            const float rep = A.prm[(size_t)tr * 3], pres = A.prm[(size_t)tr * 3 + 1], freq = A.prm[(size_t)tr * 3 + 2];
            if (f & 2) l = l > 0.f ? l / rep : l * rep;
            if (f & 4) { float s = (float)A.cgen[e] * freq; s = s + pres; l = l - s; }
            x[v] = l;
        }
        if (A.mwords > 0) {
            const uint32_t* m = A.mask.data() + (size_t)tr * A.mwords;
            for (int v = 0; v < A.V; v++) if (!((m[v >> 5] >> (v & 31)) & 1u)) x[v] = -INFINITY;
        }
    }
    A.applied_cpu++;
}

// copy the armed tables to the device (compute stream, before the kernels that read them; never during a graph capture)
static bool lp_upload(GpuBackend& G, LPArm& A) {
    if (!A.on) return true;
    const size_t ne = std::max<size_t>(1, A.ids.size()), nr = (size_t)A.rows + 1, nm = std::max<size_t>(1, A.mask.size());
    size_t c0 = A.cap_rows * 4, c1 = A.cap_ent * 4, c2 = A.cap_ent * 4, c3 = A.cap_ent * 4, c4 = A.cap_ent * 4, c5 = A.cap_mask * 4, c6 = A.cap_prm * 4;
    CUdeviceptr p0 = A.d_off, p1 = A.d_ids, p2 = A.d_flags, p3 = A.d_cgen, p4 = A.d_bias, p5 = A.d_mask, p6 = A.d_prm;
    if (!gpu_ensure(G, p0, c0, nr * 4) || !gpu_ensure(G, p1, c1, ne * 4) || !gpu_ensure(G, p2, c2, ne * 4) || !gpu_ensure(G, p3, c3, ne * 4)
        || !gpu_ensure(G, p4, c4, ne * 4) || !gpu_ensure(G, p5, c5, nm * 4) || !gpu_ensure(G, p6, c6, (size_t)A.rows * 3 * 4)) return false;
    A.d_off = p0; A.d_ids = p1; A.d_flags = p2; A.d_cgen = p3; A.d_bias = p4; A.d_mask = p5; A.d_prm = p6;
    A.cap_rows = c0 / 4; A.cap_ent = std::min(std::min(c1, c2), std::min(c3, c4)) / 4; A.cap_mask = c5 / 4; A.cap_prm = c6 / 4;
    CudaApi& a = G.api; const size_t n = A.ids.size();
    bool ok = G.check(a.cuMemcpyHtoDAsync(A.d_off, A.off.data(), nr * 4, G.s_comp), "lp upload");
    if (ok && n) ok = G.check(a.cuMemcpyHtoDAsync(A.d_ids, A.ids.data(), n * 4, G.s_comp), "lp upload")
                && G.check(a.cuMemcpyHtoDAsync(A.d_flags, A.flags.data(), n * 4, G.s_comp), "lp upload")
                && G.check(a.cuMemcpyHtoDAsync(A.d_cgen, A.cgen.data(), n * 4, G.s_comp), "lp upload")
                && G.check(a.cuMemcpyHtoDAsync(A.d_bias, A.bias.data(), n * 4, G.s_comp), "lp upload");
    if (ok && !A.mask.empty()) ok = G.check(a.cuMemcpyHtoDAsync(A.d_mask, A.mask.data(), A.mask.size() * 4, G.s_comp), "lp upload");
    if (ok) ok = G.check(a.cuMemcpyHtoDAsync(A.d_prm, A.prm.data(), A.prm.size() * 4, G.s_comp), "lp upload");
    G.h2d_bytes += (nr + 4 * n + A.mask.size()) * 4; A.uploads++;
    return ok;
}

// launch the processor on `rows` rows at L (stride ld), table rows row0.. ; f = fm_lp_rows of the module in use
static bool lp_launch(GpuBackend& G, CUfunction f, LPArm& A, CUdeviceptr L, int ld, int rows, int row0) {
    if (!A.on || rows <= 0) return true;
    if (!f) { G.err = "logits processor kernel missing"; return false; }
    int V = A.V, mw = A.mwords, r0 = row0;
    CUdeviceptr off = A.d_off, ids = A.d_ids, fl = A.d_flags, bias = A.d_bias, cg = A.d_cgen, mask = A.d_mask, prm = A.d_prm;
    void* args[] = { &L, &ld, &V, &off, &ids, &fl, &bias, &cg, &prm, &mask, &mw, &r0 };
    if (!G.check(G.launch(f, (unsigned)rows, 1, 1, 256, 1, 1, 0, G.s_comp, args), "logits processor")) return false;
    G.n_launch++; A.applied_gpu++;
    return true;
}

// rows: table rows (1..64); off[rows + 1]; entries ids / flags / bias / cgen (off[rows] of them, ids < V, distinct per row);
// rep / pres / freq: penalty parameters; mask: rows x mwords words (mwords = (V + 31) / 32) or mwords = 0. V = length of a
// logits row of this model (F1 vocab, Inkling vocab_out). The tables stay armed until fm_lp_disarm.
FM_API int fm_lp_arm(void* mp, int V, int rows, const int32_t* off, const int32_t* ids, const int32_t* flags, const float* bias,
                     const int32_t* cgen, float rep, float pres, float freq, int mwords, const uint32_t* mask) {
    Model& md = *(Model*)mp; LPArm& A = md.lp;
    if (rows < 1 || rows > 64 || V < 1 || !off || off[0] != 0) { set_err("fm_lp_arm: bad table shape"); return -1; }
    for (int r = 0; r < rows; r++) if (off[r + 1] < off[r]) { set_err("fm_lp_arm: offsets must not decrease"); return -1; }
    const int n = off[rows];
    if (n > 0 && (!ids || !flags || !bias || !cgen)) { set_err("fm_lp_arm: missing entry arrays"); return -1; }
    for (int e = 0; e < n; e++) if (ids[e] < 0 || ids[e] >= V) { set_err("fm_lp_arm: token id out of range"); return -1; }
    if (mwords != 0 && (mwords != (V + 31) / 32 || !mask)) { set_err("fm_lp_arm: mask words must be (V + 31) / 32"); return -1; }
    if (!(rep > 0.f)) { set_err("fm_lp_arm: repetition penalty must be > 0"); return -1; }
    A.V = V; A.rows = rows; A.mwords = mwords; A.rep = rep; A.pres = pres; A.freq = freq;
    A.prm.assign((size_t)rows * 3, 0.f); for (int r = 0; r < rows; r++) { A.prm[(size_t)r * 3] = rep; A.prm[(size_t)r * 3 + 1] = pres; A.prm[(size_t)r * 3 + 2] = freq; }
    A.off.assign(off, off + rows + 1); A.ids.assign(ids, ids + n); A.flags.assign(flags, flags + n); A.bias.assign(bias, bias + n);
    A.cgen.assign(cgen, cgen + n);
    if (mwords) A.mask.assign(mask, mask + (size_t)rows * mwords); else A.mask.clear();
    A.on = true;
    return 0;
}
// W4: per-row penalty parameters (rows x 3: rep, pres, freq), after fm_lp_arm (a batch pass holds rows of several requests)
FM_API int fm_lp_set_params(void* mp, const float* prm) {
    LPArm& A = ((Model*)mp)->lp; if (!A.on) { set_err("fm_lp_set_params: arm the tables first"); return -1; }
    for (int r = 0; r < A.rows; r++) if (!(prm[(size_t)r * 3] > 0.f)) { set_err("fm_lp_set_params: repetition penalty must be > 0"); return -1; }
    A.prm.assign(prm, prm + (size_t)A.rows * 3); return 0;
}
FM_API void fm_lp_disarm(void* mp) { ((Model*)mp)->lp.on = false; }
// out[0..2] = table uploads, CPU applications, GPU launches (tests: the processor really ran where expected)
FM_API int fm_lp_stats(void* mp, double* out) {
    const LPArm& A = ((Model*)mp)->lp; out[0] = (double)A.uploads; out[1] = (double)A.applied_cpu; out[2] = (double)A.applied_gpu; return 3;
}
