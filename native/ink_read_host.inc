// ink_read_host.inc -- block reading of the prompts of Inkling (Formic V1.5): host side; kernels in ink_read.inc. Included after q4.inc
// (cuBLAS loader g_q4blas). Entry: ink_read_block, called by ink_forward_impl for the long inputs; the last token of a prompt always
// goes through the token path (its logits). FORMIC_INK_READ=0: never; FORMIC_INK_READ_ROWS: tokens per block (default 512).
struct RdPH { CUdeviceptr tmpl, grp, X, Y; int ldx, m, npair, xdiv; };
struct RdAttPH { CUdeviceptr Q, RS, SK, G, kc, vc, projT, core; int E, nh, nkv, cap, window, sl, P0, T, flow; float scale; CUdeviceptr pt; int psh, k8; };
struct RdQPH { CUdeviceptr Q, RS, qs, rsc, Qb, RSb; int nh, hd, dr; float clip, rclip; int full; float alpha, floor_; int P0, flow; };
struct RdKvPH { CUdeviceptr Kp, Vp, kw, vw, DK, DV, kh, vh, kc, vc; int KD, hd, dyn, nkv, cap, r0, P0; float dv, clip, eps; int flow; CUdeviceptr pt; int psh, k8; };
struct RdPcPH { CUdeviceptr x, w, hist; int C, T, mode, boundary; float dv; CUdeviceptr h, res, out; int flow; };
struct RdGPH { CUdeviceptr sel, grp; int np, E, GS; };
struct InkRead {
    bool failed = false; int N = 0; void* blas = nullptr; std::vector<CUdeviceptr> allocs, projT; std::vector<CUdeviceptr> pool;
    CUdeviceptr X0 = 0, x[3] = {}, gm[3] = {}, in[3] = {}, at = 0, res = 0, msg[4] = {}, tmp = 0, bar_tmp = 0, Xb = 0, Q = 0, Kp = 0, Vp = 0, RS = 0, Gt = 0, SK = 0, DK = 0, DV = 0,
                Qb = 0, RSb = 0, core = 0, gd = 0, gdb = 0, lg = 0, sel = 0, wt = 0, ord = 0, grp = 0, pa = 0, ws = 0, wh = 0;
    size_t bytes = 0, wbytes = 0; uint64_t blocks = 0, tokens = 0;
};
static void ink_read_free(InkModel& m) {
    if (!m.ig || !m.ig->rd) return; InkRead* R = m.ig->rd;
    if (m.gpu) { m.gpu->api.cuStreamSynchronize(m.gpu->s_comp); if (R->blas) g_q4blas.destroy(R->blas); for (auto p : R->allocs) m.gpu->api.cuMemFree(p); }
    delete R; m.ig->rd = nullptr;
}
// RTX 20: the Tensor Cores know fp16 and not bf16; the operands of the block reading are written in fp16 (rx_h in ink_read.inc)
static bool ink_half(const InkModel& m) { return m.gpu && m.gpu->cc_major < 8; }
// sizes: every buffer of a block of N rows (bytes)
static size_t ink_read_sizes(InkModel& m, InkRead* R, int N, std::vector<std::pair<CUdeviceptr*, size_t>>& v, size_t& wbytes) {
    const fm_ink_config& c = m.c; const size_t H = c.hidden, KK = c.top_k, th = (size_t)N * H * 4; size_t QD = 0, KD = 0, nh = 0, nkv = 0; wbytes = 0;
    for (auto& Ly : m.L) { QD = std::max<size_t>(QD, Ly.nh * Ly.hd); KD = std::max<size_t>(KD, Ly.nkv * Ly.hd); nh = std::max<size_t>(nh, Ly.nh); nkv = std::max<size_t>(nkv, Ly.nkv);
        size_t b = 0; for (const FE8* M : { Ly.q, Ly.k, Ly.v, Ly.rel, Ly.o }) b += ((size_t)M->m * M->n * 2 + 255) & ~(size_t)255; b += (size_t)Ly.nh * Ly.hd * H * 2; wbytes = std::max(wbytes, b); }
    InkRead z; InkRead& r = R ? *R : z; const size_t np = N * KK, pairs = np * (size_t)(3 * c.inter + H) * 2 + 1024;
    v = { { &r.X0, th }, { &r.x[0], th }, { &r.x[1], th }, { &r.x[2], th }, { &r.gm[0], th }, { &r.gm[1], th }, { &r.gm[2], th }, { &r.in[0], th }, { &r.in[1], th }, { &r.in[2], th }, { &r.at, th }, { &r.res, th },
          { &r.msg[0], th }, { &r.msg[1], th }, { &r.msg[2], th }, { &r.msg[3], th }, { &r.tmp, 2 * th }, { &r.bar_tmp, (size_t)128 * 8 * H * 4 }, { &r.Xb, th }, { &r.Q, (size_t)N * std::max(QD, H) * 4 }, { &r.Gt, (size_t)N * std::max(QD, H) * 4 },
          { &r.Kp, N * KD * 4 }, { &r.Vp, N * KD * 4 }, { &r.RS, N * nh * c.d_rel * 4 }, { &r.SK, N * nh * 4 }, { &r.DK, N * nkv * c.conv_k * 4 }, { &r.DV, N * nkv * c.conv_k * 4 }, { &r.Qb, N * QD * 2 }, { &r.RSb, N * nh * c.d_rel * 2 },
          { &r.core, N * QD * 2 }, { &r.gd, (size_t)N * c.gate_rank * 4 }, { &r.gdb, (size_t)N * c.gate_rank * 2 }, { &r.lg, (size_t)N * c.n_exp * 4 }, { &r.sel, np * 4 }, { &r.wt, np * 4 }, { &r.ord, np * 4 }, { &r.grp, (16 + 4 * np) * 4 },
          { &r.pa, std::max(pairs, wbytes) }, { &r.ws, (size_t)32 << 20 } };
    if (ink_half(m)) v.push_back({ &r.wh, H * std::max({ (size_t)2 * c.gate_rank, (size_t)c.n_exp, 4 * nkv, nh }) * 2 });       // RTX 20: a small stored matrix in fp16
    size_t t = 10 * th; for (auto& e : v) t += (e.second + 255) & ~(size_t)255; return t;
}
static bool ink_read_ok(InkModel& m) {                              // every matrix in the view its block kernel reads
    if (!m.use_gpu || !m.ig || !m.ig->ready || !m.ig->bfw || !m.ig->f_x3 || m.c.conv_k != 4 || m.c.top_k > 8 || m.c.n_exp > 256 || !m.c.bf16_flow || m.c.d_rel != 16) return false;
    for (size_t i = 0; i < m.L.size(); i++) {
        const InkLayer& L = m.L[i]; if (m.ig->L[i].mode != 3 || m.ig->L[i].nfv2 || L.hd != 128 || (int)L.q->m != L.nh * L.hd || (int)L.k->m != L.nkv * L.hd || (int)L.v->m != L.nkv * L.hd || (int)L.rel->m != L.nh * 16 || (int)L.o->m != m.c.hidden) return false;
        for (const FE8* M : { L.q, L.k, L.v, L.rel, L.o }) if (!M->fvg || !M->fvg->fx4s) return false;
    }
    return true;
}
static uint16_t ink_f16(float f) {                                  // nearest fp16, ties to even
    const uint16_t s = std::signbit(f) ? 0x8000 : 0; const float a = std::min(std::fabs(f), 65504.f); if (a == 0.f) return s;
    int e; std::frexp(a, &e); e = std::max(e - 1, -14); const int q = (int)std::nearbyint(std::ldexp((double)a, 10 - e));             // a = q * 2^(e - 10)
    return (uint16_t)(s | (((e + 14) << 10) + q));                  // q holds the leading 1 of a normal value: exponent field e + 15
}
static InkRead* ink_read_get(InkModel& m) {
    static const int want = [] { const char* e = getenv("FORMIC_INK_READ"); if (e && e[0] == '0') return 0; const char* r = getenv("FORMIC_INK_READ_ROWS"); return std::max(64, std::min(2048, r ? atoi(r) : 512)) & ~63; }();
    if (!want) return nullptr; InkGpu& K = *m.ig; if (K.rd) return K.rd->failed ? nullptr : K.rd;
    K.rd = new InkRead(); InkRead& R = *K.rd; R.failed = true; GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    if (!ink_read_ok(m) || !q4_blas_load()) return nullptr;
    for (int N = want; N >= 128; N >>= 1) {                         // fewer rows when the memory is short
        std::vector<std::pair<CUdeviceptr*, size_t>> v; ink_read_sizes(m, &R, N, v, R.wbytes); bool ok = true; R.bytes = 0;
        for (int k = 0; k < 10; k++) v.push_back({ nullptr, (size_t)N * m.c.hidden * 4 });
        R.pool.clear(); for (auto& e : v) { CUdeviceptr p = 0; if (a.cuMemAlloc(&p, std::max<size_t>(e.second, 64)) != 0) { ok = false; break; } R.allocs.push_back(p); R.bytes += e.second; if (e.first) *e.first = p; else R.pool.push_back(p); }
        if (ok) { R.N = N; break; }
        for (auto p : R.allocs) a.cuMemFree(p); R.allocs.clear();
    }
    if (!R.N) return nullptr;
    for (auto& L : m.L) {                                           // relative projections [E][16], bf16
        const int E = L.E, dr = m.c.d_rel; std::vector<uint16_t> t((size_t)E * dr); for (int r = 0; r < dr; r++) for (int d = 0; d < E; d++) { const float f = bf16r(L.relproj[(size_t)r * E + d]); uint32_t x; memcpy(&x, &f, 4); t[(size_t)d * dr + r] = ink_half(m) ? ink_f16(f) : (uint16_t)(x >> 16); }
        CUdeviceptr p = 0; if (!ink_upv(G, R.allocs, p, t)) return nullptr; R.projT.push_back(p);
    }
    if (g_q4blas.create(&R.blas) != 0) { R.blas = nullptr; return nullptr; }
    g_q4blas.set_stream(R.blas, G.s_comp); g_q4blas.set_ws(R.blas, (void*)(uintptr_t)R.ws, (size_t)32 << 20);
    R.failed = false; return &R;
}
struct InkReadRun {
    InkModel& m; InkState& S; InkRead& R; GpuBackend& G; InkGpu& K; InkGState& g; const fm_ink_config& c; int T, P0, H, flow; float bsc;
    bool elem(CUfunction f, size_t n, void** args) { return ink_launchv(G, f, (unsigned)std::min<size_t>(4096, (n + 255) / 256), 256, args); }
    bool tobf(CUdeviceptr X, CUdeviceptr Y, size_t n) { unsigned long long k = n; void* a[] = { &X, &Y, &k }; return elem(K.f_rd_tobf, n, a); }
    bool b2h(CUdeviceptr X, CUdeviceptr Y, size_t n) { unsigned long long k = n; void* a[] = { &X, &Y, &k }; return elem(K.f_rd_b2h, n, a); }
    // stored: W is one of the matrices kept in bf16 on the card (not a matrix written out by unpack): fp16 first on RTX 20
    bool gemm(const char* lab, CUdeviceptr W, int rows, int n, CUdeviceptr X, CUdeviceptr Y, bool stored = false) {
        const bool hf = ink_half(m); const int ty = hf ? 2 : 14;    // CUDA_R_16F, CUDA_R_16BF
        if (stored && hf) { if (!b2h(W, R.wh, (size_t)rows * n)) return false; W = R.wh; }
        const float al = 1.f, be = 0.f; InkPScope ps(G, lab);
        const int st = g_q4blas.gemm(R.blas, 1, 0, rows, T, n, &al, (const void*)(uintptr_t)W, ty, n, (const void*)(uintptr_t)X, ty, n, &be, (void*)(uintptr_t)Y, 0, rows, 68, -1);
        if (st) { set_err("cuBLAS product failed (status " + std::to_string(st) + ")"); return false; } return true;
    }
    CUdeviceptr row(CUdeviceptr p, int r, size_t w) { return p + (CUdeviceptr)((size_t)r * w); }
    bool hist(CUdeviceptr X, int C, CUdeviceptr h) { int t = T, cc = C, fl = flow; void* a[] = { &X, &t, &cc, &h, &fl }; return elem(K.f_rd_hist, (size_t)3 * C, a); }
    bool bar(const std::vector<CUdeviceptr>& st, CUdeviceptr part, CUdeviceptr Q, int nq, const CUdeviceptr* outs) {
        for (int r = 0; r < T; r += 128) {
            BarPH p{}; p.ns = (int)st.size(); for (int k = 0; k < p.ns; k++) p.st[k] = row(st[k], r, (size_t)H * 4);
            p.part = row(part, r, (size_t)H * 4); p.Q = Q; p.nq = nq; for (int k = 0; k < nq; k++) p.out[k] = row(outs[k], r, (size_t)H * 4); p.H = H; p.sc = bsc; p.tmp = R.bar_tmp;
            if (!ink_launch(G, K.f_bar, (unsigned)std::min(128, T - r), 1, 1024, &p)) return false;
        }
        return true;
    }
    bool rms(int n, const CUdeviceptr* x, const CUdeviceptr* w, const CUdeviceptr* y) {
        RmsPH r{}; r.H = H; r.eps = c.eps; r.flow = flow; for (int k = 0; k < n; k++) { r.x[k] = x[k]; r.w[k] = w[k]; r.y[k] = y[k]; } return ink_launch(G, K.f_rmsr, (unsigned)T, (unsigned)n, 256, &r); }
    // message gate u of a layer: (1 - tanh(F g)) h + tanh(M g) m
    bool msgk(const InkGLayer& D, int u, CUdeviceptr hx, CUdeviceptr mm, CUdeviceptr dst) {
        MsgPH p{ hx, mm, dst, 0, 0, 0, H, c.gate_rank, c.eps, flow, R.tmp, 0 };
        if (!ink_launch(G, K.f_msg, (unsigned)T, 2, 256, &p) || !tobf(R.tmp, R.pa, (size_t)T * 2 * H) || !gemm("rd_gemm_msg", D.mg[u][0], c.gate_rank, 2 * H, R.pa, R.gd, true) || !tobf(R.gd, R.gdb, (size_t)T * c.gate_rank)
            || !gemm("rd_gemm_msg", D.mg[u][1], H, c.gate_rank, R.gdb, R.Q, true) || !gemm("rd_gemm_msg", D.mg[u][2], H, c.gate_rank, R.gdb, R.Gt, true)) return false;
        CUdeviceptr F = R.Q, M = R.Gt; unsigned long long n = (unsigned long long)T * H; void* a[] = { &hx, &mm, &F, &M, &dst, &n }; return elem(K.f_rd_msg, (size_t)n, a);
    }
    bool unpack(const FE8* M, CUdeviceptr W) { FXJobHost J = fxjob(*M->fvg, *M, 0, (int)M->n, 0, (int)M->m); J.nunits = (int)((M->m + 31) / 32) * J.nseg; void* a[] = { &J, &W }; return ink_launchv(G, K.f_rd_unpack, (unsigned)((J.nunits + 7) / 8), 256, a); }
    bool layer(int a, int i, CUdeviceptr h, const std::vector<CUdeviceptr>& bs, const CUdeviceptr* msg, CUdeviceptr out) {
        const InkLayer& Ly = m.L[i]; const InkGLayer& D = K.L[i]; const bool boundary = i % c.block == 0, sl = Ly.sl; const int nh = Ly.nh, nkv = Ly.nkv, hd = Ly.hd, QD = nh * hd, KD = nkv * hd, KK = c.top_k, I = c.inter;
        CUdeviceptr xs[3] = { h, h, h }; const int nin = sl && !msg ? 1 : 3;
        if (i > 0) { if (!bar(bs, h, D.attn_q, sl ? 1 : 3, R.x)) return false; for (int u = 0; u < 3; u++) xs[u] = R.x[sl ? 0 : u]; }
        if (msg) for (int u = 0; u < 3; u++) { if (!msgk(D, u, xs[u], msg[u], R.gm[u])) return false; xs[u] = R.gm[u]; }
        { const CUdeviceptr ln[3] = { sl ? D.in_ln : D.q_ln, sl ? D.in_ln : D.k_ln, sl ? D.in_ln : D.v_ln }; if (!rms(nin, xs, ln, R.in)) return false; }
        // dense products: the matrices of the layer written out in bf16, then cuBLAS
        CUdeviceptr W[5], w = R.pa; { int k = 0; for (const FE8* M : { Ly.q, Ly.k, Ly.v, Ly.rel, Ly.o }) { W[k] = w; if (!unpack(M, w)) return false; w += (CUdeviceptr)(((size_t)M->m * M->n * 2 + 255) & ~(size_t)255); k++; } }
        CUdeviceptr og = D.ogate; if (!og) { og = w; int rows = QD, n = H; CUdeviceptr q8 = D.og8, sc = D.og8s; void* ar[] = { &q8, &sc, &og, &rows, &n }; if (!elem(K.f_ung8, (size_t)rows * n / 4, ar)) return false; }
        if (ink_half(m)) { if (!b2h(og, w, (size_t)QD * H)) return false; og = w; }
        const size_t nx = (size_t)T * H; if (!tobf(R.in[0], R.Xb, nx)) return false;
        if (!gemm("rd_gemm_q", W[0], QD, H, R.Xb, R.Q) || !gemm("rd_gemm_rel", W[3], nh * c.d_rel, H, R.Xb, R.RS) || !gemm("rd_gemm_gate", og, QD, H, R.Xb, R.Gt) || !gemm("rd_gemm_small", D.sink, nh, H, R.Xb, R.SK, true)) return false;
        if (nin == 3 && !tobf(R.in[1], R.Xb, nx)) return false;
        if (!gemm("rd_gemm_kv", W[1], KD, H, R.Xb, R.Kp) || (!sl && !gemm("rd_gemm_small", D.kwp, nkv * 4, H, R.Xb, R.DK, true))) return false;
        if (nin == 3 && !tobf(R.in[2], R.Xb, nx)) return false;
        if (!gemm("rd_gemm_kv", W[2], KD, H, R.Xb, R.Vp) || (!sl && !gemm("rd_gemm_small", D.vwp, nkv * 4, H, R.Xb, R.DV, true))) return false;
        { RdQPH p{ R.Q, R.RS, D.qscale, D.relscale, R.Qb, R.RSb, nh, hd, c.d_rel, c.qk_clip, c.rel_clip, sl ? 0 : 1, c.log_alpha, c.log_floor, P0, flow }; if (!ink_launch(G, K.f_rd_q, (unsigned)(T * nh), 1, 128, &p)) return false; }
        const int cap = ink_cap(m, Ly, g.max_ctx), sub = sl ? std::max(64, (cap - c.window) & ~63) : T; const bool pg = g.pool && !sl;
        for (int r = 0; r < T; r += sub) {                          // a ring only holds window + chunk rows: stored and read by parts
            const int n = std::min(sub, T - r);
            RdKvPH k{ R.Kp, R.Vp, sl ? D.kconv : D.kstat, sl ? D.vconv : D.vstat, R.DK, R.DV, g.kh[a], g.vh[a], g.kc[a], g.vc[a], KD, hd, sl ? 0 : 1, nkv, cap, r, P0, (float)sqrt((double)(sl ? 5 : 9)), c.qk_clip, c.eps, flow, g.flex && !sl ? (CUdeviceptr)1 : pg ? g.pt : 0, g.pool ? g.pool->psh : 0, g.kv8 ? 1 : 0 };
            if (!ink_launch(G, K.f_rd_kv, (unsigned)(n * nkv), 1, 128, &k)) return false;
            RdAttPH p{ row(R.Qb, r, (size_t)QD * 2), row(R.RSb, r, (size_t)nh * c.d_rel * 2), row(R.SK, r, (size_t)nh * 4), row(R.Gt, r, (size_t)QD * 4), g.kc[a], g.vc[a], R.projT[i], row(R.core, r, (size_t)QD * 2), Ly.E, nh, nkv, cap, c.window, sl ? 1 : 0, P0 + r, n, flow,
                       (float)(1.0 / sqrt((double)hd)), g.flex && !sl ? (CUdeviceptr)1 : pg ? g.pt : 0, g.pool ? g.pool->psh : 0, g.kv8 ? 1 : 0 };
            if (!ink_launch(G, p.k8 ? K.f_rattq : K.f_ratt, (unsigned)((n + 63) / 64 * nh), 1, 128, &p)) return false;
        }
        if (!hist(R.Kp, KD, g.kh[a]) || !hist(R.Vp, KD, g.vh[a]) || !gemm("rd_gemm_o", W[4], H, QD, R.core, R.at)) return false;
        const float dv = (float)sqrt((double)(c.conv_k + 1));
        { RdPcPH p{ R.at, D.pa_conv, g.pah[a], H, T, 0, boundary ? 1 : 0, dv, h, 0, R.res, flow }; void* ar[] = { &p }; if (!elem(K.f_rd_pconv, nx, ar) || !hist(R.at, H, g.pah[a])) return false; }
        std::vector<CUdeviceptr> mst = bs; if (boundary) mst.push_back(h);
        if (!bar(mst, R.res, D.mlp_q, 1, R.x)) return false; CUdeviceptr mx = R.x[0];
        if (msg) { if (!msgk(D, 3, mx, msg[3], R.gm[0])) return false; mx = R.gm[0]; }
        if (!rms(1, &mx, &D.post_ln, R.in) || !tobf(R.in[0], R.Xb, nx) || !gemm("rd_gemm_small", D.router, c.n_exp, H, R.Xb, R.lg, true)) return false;
        { TopPH p{ R.lg, D.ebias, c.n_exp, KK, c.route_scale, R.sel, R.wt, R.ord, D.cnt }; if (!ink_launch(G, K.f_topk, (unsigned)T, 1, 128, &p)) return false; }
        const int np = T * KK; CUdeviceptr gu = R.pa, act = gu + (CUdeviceptr)((size_t)np * 2 * I * 2), dn = act + (CUdeviceptr)((size_t)np * I * 2);
        { RdGPH p{ R.sel, R.grp, np, c.n_exp, 64 }; if (!ink_launch(G, K.f_rd_grp, 1, 1, 256, &p)) return false; }
        const auto grid = [&](int rows) { return (unsigned)std::min<size_t>((size_t)K.x3_grid, (size_t)(np / 64 + std::min(np, c.n_exp)) * (rows / 128)); };
        { RdPH p{ D.t13, R.grp, R.Xb, gu, H, 2 * I, np, KK }; if (!ink_launch(G, K.f_x3, grid(2 * I), 1, 128, &p)) return false; }
        { int n = np, ii = I; float gc = c.gate_cap, uc = c.up_cap; void* ar[] = { &gu, &act, &n, &ii, &gc, &uc }; if (!elem(K.f_rd_act, (size_t)np * I, ar)) return false; }
        { RdPH p{ D.t2, R.grp, act, dn, I, H, np, 1 }; if (!ink_launch(G, K.f_x3, grid(H), 1, 128, &p)) return false; }
        { CUdeviceptr wt = R.wt, od = R.ord, o = R.at; int t = T, kk = KK, hh = H, fl = flow; void* ar[] = { &dn, &wt, &od, &t, &kk, &hh, &o, &fl }; if (!elem(K.f_rd_comb, nx, ar)) return false; }
        { RdPcPH p{ R.at, D.pm_conv, g.pmh[a], H, T, 1, 0, dv, 0, R.res, out, flow }; void* ar[] = { &p }; if (!elem(K.f_rd_pconv, nx, ar) || !hist(R.at, H, g.pmh[a])) return false; }
        return true;
    }
    bool run(const int32_t* tok) {                                  // the pass of ink_gpass without the head
        if (g_itl.mode == 2) { ink_tl_collect(G); ink_tl_mark(G, ""); }
        std::vector<float> E((size_t)T * H); embed_rows(m, tok, T, E.data());
        if (!G.check(G.api.cuMemcpyHtoDAsync(R.X0, E.data(), E.size() * 4, G.s_comp), "embed upload")) { set_err(G.err); return false; }
        if (!rms(1, &R.X0, &K.embed_norm, &R.X0)) return false;
        CUdeviceptr h = R.X0, pre_h = 0, prev_h = 0; std::vector<CUdeviceptr> bs, pre_bs, prev; int a = 0;
        auto step = [&](int i, const CUdeviceptr* msg) {
            CUdeviceptr out = 0; const auto has = [](const std::vector<CUdeviceptr>& v, CUdeviceptr p) { return std::find(v.begin(), v.end(), p) != v.end(); };
            for (auto p : R.pool) if (p != h && p != pre_h && p != prev_h && !has(bs, p) && !has(pre_bs, p) && !has(prev, p)) { out = p; break; }
            if (!out) { set_err("block reading: too many block states"); return false; }
            if (!layer(a, i, h, bs, msg, out)) return false;
            a++; if (i % c.block == 0) bs.push_back(h); h = out; return true;
        };
        for (int i = 0; i < c.loop_start; i++) if (!step(i, nullptr)) return false;
        pre_h = h; pre_bs = bs; const size_t npre = bs.size();
        for (int i = c.loop_start; i < c.loop_end; i++) if (!step(i, nullptr)) return false;
        for (int pass = 1; pass < c.passes; pass++) {
            prev.assign(bs.begin() + std::min(bs.size(), npre + 1), bs.end()); prev_h = h; h = pre_h; bs = pre_bs;
            for (int l = 0, i = c.loop_start; i < c.loop_end; i++, l++) if (!bar(prev, prev_h, K.msg_q + (CUdeviceptr)((size_t)l * 4 * H * 4), 4, R.msg) || !step(i, R.msg)) return false;
        }
        pre_h = prev_h = 0; pre_bs.clear(); prev.clear();
        for (int i = c.loop_end; i < c.n_layers; i++) if (!step(i, nullptr)) return false;
        return true;
    }
};
// reads the first tokens of tok[0 .. n) by blocks (S.pos advances); returns how many (0: not available, the token path reads them)
static int g_ink_rd_min = 14;                                       // smallest block (>= 3, the convolutions): below it the token path is faster (RTX 3060)
static int ink_read_block(InkModel& m, InkState& S, const int32_t* tok, int n) {
    const int mn = g_ink_rd_min; if (n < mn || !S.kv16 || !m.ig || !m.ig->rd_on || (m.ig->ds && m.ig->ds->ready)) return 0;
    InkRead* R = ink_read_get(m); if (!R) return 0;
    int done = 0; GpuBackend& G = *m.gpu; if (S.g->flex && !ink_pages_ensure(m, S, S.pos + n)) return -1;       // the places of the whole prompt at once
    while (n - done >= mn) {
        const int T = std::min(R->N, n - done); if (!ink_pages_ensure(m, S, S.pos + T)) return -1;
        InkReadRun r{ m, S, *R, G, *m.ig, *S.g, m.c, T, S.pos, m.c.hidden, m.c.bf16_flow, (float)(1.0 / sqrt((double)m.c.hidden)) };
        if (!r.run(tok + done)) return -1;
        S.pos += T; done += T; R->blocks++; R->tokens += T;
        if (m.ig->ad) { m.ig->ad->pending = 0; if (!ink_adapt(m, T, n - done >= mn ? 64 : 96)) return -1; }
    }
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "block reading")) { set_err(G.err); return -1; }
    if (g_itl.mode == 2) ink_tl_collect(G);
    return done;
}
FM_API void fm_ink_set_kv8(void* p, int on) { InkModel& m = INK(p); if (m.ig) m.ig->kv8 = on != 0 && m.ig->f_kvq && m.ig->ag; }      // TESTS: keys and values of the next states in 8 bits or BF16
FM_API void fm_ink_set_read(void* p, int on) { InkModel& m = INK(p); if (m.ig) m.ig->rd_on = on != 0; if (on > 1) g_ink_rd_min = std::max(3, on); }      // block reading on / off; > 1: the smallest block
// [rows per block, bytes of the buffers, blocks read, tokens read]
FM_API int fm_ink_read_info(void* p, double* out) {
    InkModel& m = INK(p); InkRead* R = m.use_gpu && m.ig ? ink_read_get(m) : nullptr; for (int k = 0; k < 4; k++) out[k] = 0; if (!R) return 1;
    out[0] = R->N; out[1] = (double)R->bytes; out[2] = (double)R->blocks; out[3] = (double)R->tokens; return 0;
}
// cache of the experts kept in host memory: [slots, bytes of a slot, experts in host memory, copies, uses found in the cache,
// rounds of exchanges, exchanges, their time in ms, experts that left their place to the context, places filled again, free places, context in the places]
FM_API int fm_ink_hcache_info(void* p, double* out) {
    InkModel& m = INK(p); for (int k = 0; k < 12; k++) out[k] = 0; if (!m.ig || !m.gpu) return 1; InkGpu& K = *m.ig;
    out[0] = K.hc_n; out[1] = (double)K.hc_slotb; out[2] = (double)K.hostx.size();
    if (K.ad) { const InkAdapt& A = *K.ad; int nh = 0; for (auto& x : A.x) nh += x.vram ? 0 : 1; out[2] = nh; out[5] = (double)A.rounds; out[6] = (double)A.swaps; out[7] = A.ms; out[8] = (double)A.evicted; out[9] = (double)A.filled; out[10] = (double)A.vfree.size(); out[11] = K.flex ? 1 : 0; }
    if (K.hc_n) { int32_t v[4]; if (!m.gpu->check(m.gpu->api.cuMemcpyDtoH(v, K.hc_plan, 16), "cache counters")) return 1; out[3] = v[2]; out[4] = v[3]; } return 0;
}
