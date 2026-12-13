// ------------------------------------------------------------------------------------------------ W5: Inkling vision tower, entry points
// (structure, orders and kernel source: ink_vision_kernels.inc)
// ---- setup: cfg = { H, L, nh, I, P, M, G, TH }, fcfg = { eps }; tensors in the order VW_* then VL_* for each layer
FM_API int fm_ink_vision_setup(void* p, const int* cfg, const float* fcfg, const float* const* tensors, const int64_t* sizes, int ntensors) {
    InkModel& m = INK(p);
    auto* V = new InkVision(); V->H = cfg[0]; V->L = cfg[1]; V->nh = cfg[2]; V->I = cfg[3]; V->P = cfg[4]; V->M = cfg[5]; V->G = cfg[6]; V->TH = cfg[7];
    V->hd = V->H / V->nh; V->eps = fcfg[0];
    if (ntensors != VW_LAYER0 + VL_N * V->L || V->H % 8 || V->I % 8 || V->hd % 8 || (V->P * V->P * 3) % 8) { delete V; set_err("vision setup: bad tensor list / shapes"); return -1; }
    V->w.resize((size_t)ntensors);
    for (int i = 0; i < ntensors; i++) V->w[(size_t)i].assign(tensors[i], tensors[i] + sizes[i]);
    delete m.vis; m.vis = V;
    if (fcfg[1] != 0.0f && m.use_gpu && m.ig && m.gpu) {      // fcfg[1] = 0: CPU tower only (VRAM short)                     // device copies: matrices as bf16 bits (exact), vectors as fp32
        GpuBackend& G = *m.gpu; CudaApi& a = G.api;
        V->dw.assign((size_t)ntensors, 0);
        auto is_mat = [&](int i) { if (i == VW_PATCH || i == VW_POS || i == VW_M1 || i == VW_M2) return true; if (i < VW_LAYER0) return false;
                                   const int r = (i - VW_LAYER0) % VL_N; return r == VL_QW || r == VL_KW || r == VL_VW || r == VL_OW || r == VL_F1W || r == VL_F2W; };
        for (int i = 0; i < ntensors; i++) {
            const auto& t = V->w[(size_t)i];
            if (is_mat(i)) {
                std::vector<uint16_t> bits(t.size()); for (size_t k = 0; k < t.size(); k++) { uint32_t u; memcpy(&u, &t[k], 4); bits[k] = (uint16_t)(u >> 16); }
                if (!G.check(a.cuMemAlloc(&V->dw[(size_t)i], bits.size() * 2), "vision weights") || !G.check(a.cuMemcpyHtoD(V->dw[(size_t)i], bits.data(), bits.size() * 2), "vision upload")) {
                    set_err(G.err); for (auto q : V->dw) if (q) a.cuMemFree(q); V->dw.clear(); return -1; }
            } else if (!G.check(a.cuMemAlloc(&V->dw[(size_t)i], t.size() * 4), "vision weights") || !G.check(a.cuMemcpyHtoD(V->dw[(size_t)i], t.data(), t.size() * 4), "vision upload")) {
                set_err(G.err); for (auto q : V->dw) if (q) a.cuMemFree(q); V->dw.clear(); return -1; }
        }
        struct { CUfunction* f; const char* n; } fs[] = { { &V->f_lin, "vis_lin" }, { &V->f_ln, "vis_ln" }, { &V->f_rope, "vis_rope" }, { &V->f_attn, "vis_attn" },
                                                         { &V->f_gelu, "vis_gelu_k" }, { &V->f_axpy, "vis_axpy" }, { &V->f_pos, "vis_pos" } };
        for (auto& e : fs) if (!G.check(a.cuModuleGetFunction(e.f, m.ig->mod, e.n), "vision function")) { set_err(G.err + " " + e.n); return -1; }
        V->on_gpu = true;
    }
    return 0;
}

// host-side tables of the native patches of every image (patch vectors, position taps / weights, RoPE cos / sin, segments)
struct VisTables { int T = 0, P = 0; std::vector<float> pat, cs, sn, wts; std::vector<int> idx, seg, prow, img_a, img_n, tok0; };
static void vis_tables(const InkVision& V, int nimg, const int* grids, const float* pixels, VisTables& Z) {
    const int m = V.M, pz = V.P, S = m * pz, F = pz * pz * 3, hd = V.hd, sd = hd / 2;
    size_t poff = 0; int tok = 0;
    std::vector<float> inv((size_t)sd / 2); for (int i = 0; i < sd / 2; i++) inv[(size_t)i] = 1.0f / powf(10000.0f, (float)(2 * i) / (float)sd);
    for (int g = 0; g < nimg; g++) {
        const int rows = grids[2 * g], cols = grids[2 * g + 1], nt = rows * cols, h = rows * m, w = cols * m, P = h * w;
        Z.img_a.push_back(Z.T); Z.img_n.push_back(P + 1); Z.tok0.push_back(tok);
        auto rope_row = [&](int ph, int pw) {             // cos / sin of position (ph, pw): [w freqs, h freqs] each value twice
            for (int part = 0; part < 2; part++) for (int i = 0; i < sd / 2; i++) {
                const float f = (float)(part == 0 ? pw : ph) * inv[(size_t)i];
                for (int r = 0; r < 2; r++) { Z.cs.push_back(cosf(f)); Z.sn.push_back(sinf(f)); }
            }
        };
        Z.prow.push_back(-1); rope_row(0, 0); Z.T++;       // class token
        for (int k = 0; k < P; k++) {
            const int in_col = k % m, in_row = (k / m) % m, bw = w / m, bc = (k / (m * m)) % bw, br = k / (m * m * bw);
            const int row = br * m + in_row, col = bc * m + in_col, t = k / (m * m), my = (k / m) % m, mx = k % m;
            const float* src = pixels + poff + (size_t)t * S * S * 3;
            for (int py = 0; py < pz; py++) for (int px = 0; px < pz; px++) for (int c = 0; c < 3; c++)
                Z.pat.push_back(src[((size_t)(my * pz + py) * S + (mx * pz + px)) * 3 + c]);
            for (int ax = 0; ax < 2; ax++) { (void)ax; }
            auto taps = [&](int index, int size, int* tp, float* tw) {
                const float s = ((float)index + 0.5f) * (float)V.G / (float)size - 0.5f; const float fl = floorf(s);
                for (int o = 0; o < 2; o++) { int q = (int)fl + o; tp[o] = q < 0 ? 0 : (q > V.G - 1 ? V.G - 1 : q); const float d = fabsf(s - fl - (float)o); tw[o] = std::max(1.0f - d, 0.0f); }
            };
            int ht[2], wt[2]; float hw[2], ww[2]; taps(row, h, ht, hw); taps(col, w, wt, ww);
            for (int a2 = 0; a2 < 2; a2++) for (int b2 = 0; b2 < 2; b2++) { Z.idx.push_back(ht[a2] * V.G + wt[b2]); Z.wts.push_back(hw[a2] * ww[b2]); }
            Z.prow.push_back(Z.P++); rope_row(row + 1, col + 1); Z.T++;
        }
        (void)F;
        poff += (size_t)nt * S * S * 3; tok += nt;
    }
    for (size_t g = 0; g < Z.img_a.size(); g++) for (int j = 0; j < Z.img_n[g]; j++) { Z.seg.push_back(Z.img_a[g]); Z.seg.push_back(Z.img_n[g]); }
}

// images: grids[2 * g] = rows, grids[2 * g + 1] = cols (language-model tokens); pixels [sum rows * cols, 40, 40, 3] (preprocessed);
// out [sum rows * cols, TH] float32. gpu != 0: CUDA (needs the GPU graph), else CPU.
FM_API int fm_ink_vision_forward(void* p, int nimg, const int* grids, const float* pixels, float* out, int gpu) {
    InkModel& m = INK(p);
    if (!m.vis) { set_err("vision tower not set up (fm_ink_vision_setup)"); return -1; }
    InkVision& V = *m.vis; const int H = V.H, nh = V.nh, hd = V.hd, I = V.I, F = V.P * V.P * 3, MM = V.M * V.M;
    VisTables Z; vis_tables(V, nimg, grids, pixels, Z);
    const int T = Z.T, P = Z.P; const float scale = 1.0f / sqrtf((float)hd);
    auto W = [&](int i) -> const std::vector<float>& { return V.w[(size_t)i]; };
    auto LW = [&](int l, int r) { return VW_LAYER0 + l * VL_N + r; };
    if (!gpu) {
        std::vector<float> pe((size_t)P * H), x((size_t)T * H), hn((size_t)T * H), q((size_t)T * H), k((size_t)T * H), v((size_t)T * H), o((size_t)T * H), y((size_t)T * H), f1((size_t)T * I);
        vis_lin_cpu(m, Z.pat.data(), F, W(VW_PATCH), nullptr, pe.data(), H, P, H, F);
        for (int pp = 0; pp < P; pp++) for (int d = 0; d < H; d++) {
            float s = W(VW_POS)[(size_t)Z.idx[4 * pp] * H + d] * Z.wts[4 * pp];
            for (int qq = 1; qq < 4; qq++) s = s + W(VW_POS)[(size_t)Z.idx[4 * pp + qq] * H + d] * Z.wts[4 * pp + qq];
            pe[(size_t)pp * H + d] = pe[(size_t)pp * H + d] + s;
        }
        for (int t = 0; t < T; t++) for (int d = 0; d < H; d++) x[(size_t)t * H + d] = Z.prow[t] < 0 ? W(VW_CLS)[d] + W(VW_CLSPOS)[d] : pe[(size_t)Z.prow[t] * H + d];
        vis_ln_cpu(x.data(), W(VW_PRELN_W).data(), W(VW_PRELN_B).data(), x.data(), T, H, V.eps);
        for (int l = 0; l < V.L; l++) {
            vis_ln_cpu(x.data(), W(LW(l, VL_LN1W)).data(), W(LW(l, VL_LN1B)).data(), hn.data(), T, H, V.eps);
            vis_lin_cpu(m, hn.data(), H, W(LW(l, VL_QW)), W(LW(l, VL_QB)).data(), q.data(), H, T, H, H);
            vis_lin_cpu(m, hn.data(), H, W(LW(l, VL_KW)), W(LW(l, VL_KB)).data(), k.data(), H, T, H, H);
            vis_lin_cpu(m, hn.data(), H, W(LW(l, VL_VW)), W(LW(l, VL_VB)).data(), v.data(), H, T, H, H);
            vis_rope_cpu(q.data(), k.data(), Z.cs.data(), Z.sn.data(), T, nh, hd);
            vis_attn_cpu(m, q.data(), k.data(), v.data(), o.data(), Z.seg, T, nh, hd, scale);
            vis_lin_cpu(m, o.data(), H, W(LW(l, VL_OW)), W(LW(l, VL_OB)).data(), y.data(), H, T, H, H);
            for (size_t i = 0; i < x.size(); i++) x[i] = x[i] + W(LW(l, VL_LAM1))[i % H] * y[i];
            vis_ln_cpu(x.data(), W(LW(l, VL_LN2W)).data(), W(LW(l, VL_LN2B)).data(), hn.data(), T, H, V.eps);
            vis_lin_cpu(m, hn.data(), H, W(LW(l, VL_F1W)), W(LW(l, VL_F1B)).data(), f1.data(), I, T, I, H);
            for (auto& z : f1) z = vis_gelu(z);
            vis_lin_cpu(m, f1.data(), I, W(LW(l, VL_F2W)), W(LW(l, VL_F2B)).data(), y.data(), H, T, H, I);
            for (size_t i = 0; i < x.size(); i++) x[i] = x[i] + W(LW(l, VL_LAM2))[i % H] * y[i];
        }
        const int PH = (int)(W(VW_M1).size() / ((size_t)MM * H));
        for (size_t g = 0; g < Z.img_a.size(); g++) {
            const int nt = (Z.img_n[g] - 1) / MM; std::vector<float> hh((size_t)nt * PH);
            vis_lin_cpu(m, x.data() + (size_t)(Z.img_a[g] + 1) * H, MM * H, W(VW_M1), nullptr, hh.data(), PH, nt, PH, MM * H);
            for (auto& z : hh) z = vis_gelu(z);
            vis_lin_cpu(m, hh.data(), PH, W(VW_M2), nullptr, out + (size_t)Z.tok0[g] * V.TH, V.TH, nt, V.TH, PH);
        }
        return 0;
    }
    if (!V.on_gpu) { set_err("vision tower: no device copy (set it up after the GPU placement)"); return -1; }
    GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    std::vector<CUdeviceptr> bufs; auto alloc = [&](size_t bytes) { CUdeviceptr d = 0; if (!G.check(a.cuMemAlloc(&d, std::max<size_t>(bytes, 4)), "vision buffers")) return (CUdeviceptr)0; bufs.push_back(d); return d; };
    struct Free { std::vector<CUdeviceptr>& b; CudaApi& a; ~Free() { for (auto d : b) a.cuMemFree(d); } } fr{ bufs, a };
    const int PH = (int)(W(VW_M1).size() / ((size_t)MM * H)); int maxk = 0; for (int n : Z.img_n) maxk = std::max(maxk, n);
    CUdeviceptr dpat = alloc(Z.pat.size() * 4), dx = alloc((size_t)T * H * 4), dhn = alloc((size_t)T * H * 4), dq = alloc((size_t)T * H * 4), dk = alloc((size_t)T * H * 4),
                dv = alloc((size_t)T * H * 4), dout = alloc((size_t)T * H * 4), dy = alloc((size_t)T * H * 4), df = alloc((size_t)T * I * 4), dcs = alloc(Z.cs.size() * 4),
                dsn = alloc(Z.sn.size() * 4), didx = alloc(Z.idx.size() * 4), dwt = alloc(Z.wts.size() * 4), dseg = alloc(Z.seg.size() * 4), dS = alloc((size_t)T * nh * maxk * 4),
                dpe = alloc((size_t)P * H * 4), dhh = alloc((size_t)T * PH * 4), dres = alloc((size_t)T * V.TH * 4);
    for (CUdeviceptr d : bufs) if (!d) { set_err(G.err); return -1; }
    bool ok = G.check(a.cuMemcpyHtoD(dpat, Z.pat.data(), Z.pat.size() * 4), "u") && G.check(a.cuMemcpyHtoD(dcs, Z.cs.data(), Z.cs.size() * 4), "u")
           && G.check(a.cuMemcpyHtoD(dsn, Z.sn.data(), Z.sn.size() * 4), "u") && G.check(a.cuMemcpyHtoD(didx, Z.idx.data(), Z.idx.size() * 4), "u")
           && G.check(a.cuMemcpyHtoD(dwt, Z.wts.data(), Z.wts.size() * 4), "u") && G.check(a.cuMemcpyHtoD(dseg, Z.seg.data(), Z.seg.size() * 4), "u");
    auto lin = [&](CUdeviceptr X, int ldx, int wi, int bi, CUdeviceptr Y, int ldy, int TT, int Mo, int N) {
        CUdeviceptr Wd = V.dw[(size_t)wi], Bd = bi >= 0 ? V.dw[(size_t)bi] : 0; void* args[] = { &X, &ldx, &Wd, &Bd, &Y, &ldy, &TT, &Mo, &N };
        return G.check(G.launch(V.f_lin, (unsigned)(((long long)TT * Mo + 127) / 128), 1, 1, 128, 1, 1, 0, G.s_comp, args), "vis lin");
    };
    auto ln = [&](CUdeviceptr X, int wi, int bi, CUdeviceptr Y) { CUdeviceptr w_ = V.dw[(size_t)wi], b_ = V.dw[(size_t)bi]; int HH = H; float e = V.eps; void* args[] = { &X, &w_, &b_, &Y, &HH, &e };
        return G.check(G.launch(V.f_ln, (unsigned)T, 1, 1, 256, 1, 1, 0, G.s_comp, args), "vis ln"); };
    auto axpy = [&](int li) { CUdeviceptr L_ = V.dw[(size_t)li]; int TT = T, HH = H; void* args[] = { &dx, &L_, &dy, &TT, &HH };
        return G.check(G.launch(V.f_axpy, (unsigned)(((long long)T * H + 255) / 256), 1, 1, 256, 1, 1, 0, G.s_comp, args), "vis axpy"); };
    auto gelu = [&](CUdeviceptr X, long long n) { void* args[] = { &X, &n }; return G.check(G.launch(V.f_gelu, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, G.s_comp, args), "vis gelu"); };
    ok = ok && lin(dpat, F, VW_PATCH, -1, dpe, H, P, H, F);
    { CUdeviceptr E = V.dw[VW_POS]; int PP = P, HH = H; void* args[] = { &dpe, &E, &didx, &dwt, &PP, &HH };
      ok = ok && G.check(G.launch(V.f_pos, (unsigned)(((long long)P * H + 255) / 256), 1, 1, 256, 1, 1, 0, G.s_comp, args), "vis pos"); }
    // rows of x: class rows from the host (fp32 sum), patch rows copied from pe
    std::vector<float> clsr((size_t)H); for (int d = 0; d < H; d++) clsr[(size_t)d] = W(VW_CLS)[d] + W(VW_CLSPOS)[d];
    for (int t = 0; ok && t < T; t++) {
        if (Z.prow[t] < 0) ok = G.check(a.cuMemcpyHtoDAsync(dx + (CUdeviceptr)((size_t)t * H * 4), clsr.data(), (size_t)H * 4, G.s_comp), "u");
    }
    for (size_t g = 0; ok && g < Z.img_a.size(); g++)      // the patches of an image are consecutive in pe and in x (after its class row)
        ok = G.check(a.cuMemcpyDtoDAsync(dx + (CUdeviceptr)((size_t)(Z.img_a[g] + 1) * H * 4), dpe + (CUdeviceptr)((size_t)Z.prow[Z.img_a[g] + 1] * H * 4), (size_t)(Z.img_n[g] - 1) * H * 4, G.s_comp), "copy");
    ok = ok && ln(dx, VW_PRELN_W, VW_PRELN_B, dx);
    for (int l = 0; ok && l < V.L; l++) {
        ok = ln(dx, LW(l, VL_LN1W), LW(l, VL_LN1B), dhn) && lin(dhn, H, LW(l, VL_QW), LW(l, VL_QB), dq, H, T, H, H) && lin(dhn, H, LW(l, VL_KW), LW(l, VL_KB), dk, H, T, H, H)
          && lin(dhn, H, LW(l, VL_VW), LW(l, VL_VB), dv, H, T, H, H);
        if (ok) { int TT = T, n_h = nh, h_d = hd; void* args[] = { &dq, &dk, &dcs, &dsn, &TT, &n_h, &h_d };
                  ok = G.check(G.launch(V.f_rope, (unsigned)(((long long)T * nh * (hd / 2) + 255) / 256), 1, 1, 256, 1, 1, 0, G.s_comp, args), "vis rope"); }
        if (ok) { int n_h = nh, h_d = hd, mk = maxk; float sc = scale; void* args[] = { &dq, &dk, &dv, &dout, &dseg, &n_h, &h_d, &sc, &dS, &mk };
                  ok = G.check(G.launch(V.f_attn, (unsigned)T, (unsigned)nh, 1, 256, 1, 1, 0, G.s_comp, args), "vis attn"); }
        ok = ok && lin(dout, H, LW(l, VL_OW), LW(l, VL_OB), dy, H, T, H, H) && axpy(LW(l, VL_LAM1)) && ln(dx, LW(l, VL_LN2W), LW(l, VL_LN2B), dhn)
          && lin(dhn, H, LW(l, VL_F1W), LW(l, VL_F1B), df, I, T, I, H) && gelu(df, (long long)T * I) && lin(df, I, LW(l, VL_F2W), LW(l, VL_F2B), dy, H, T, H, I) && axpy(LW(l, VL_LAM2));
    }
    for (size_t g = 0; ok && g < Z.img_a.size(); g++) {
        const int nt = (Z.img_n[g] - 1) / MM;
        ok = lin(dx + (CUdeviceptr)((size_t)(Z.img_a[g] + 1) * H * 4), MM * H, VW_M1, -1, dhh, PH, nt, PH, MM * H) && gelu(dhh, (long long)nt * PH)
          && lin(dhh, PH, VW_M2, -1, dres + (CUdeviceptr)((size_t)Z.tok0[g] * V.TH * 4), V.TH, nt, V.TH, PH);
    }
    int ntok = 0; for (int g = 0; g < nimg; g++) ntok += grids[2 * g] * grids[2 * g + 1];
    ok = ok && G.check(a.cuMemcpyDtoHAsync(out, dres, (size_t)ntok * V.TH * 4, G.s_comp), "vision download") && G.check(a.cuStreamSynchronize(G.s_comp), "sync");
    if (!ok) { set_err(G.err); return -1; }
    return 0;
}
// W5: arm / disarm image vectors for the next forward calls of this thread (rows [nrows x hidden], map [ntok]: row or -1)
FM_API int fm_ink_mm_arm(void* p, const float* rows, int nrows, const int32_t* map, int ntok) {
    InkModel& m = INK(p); const int H = m.c.hidden;
    for (int t = 0; t < ntok; t++) if (map[t] >= nrows) { set_err("mm: row index out of range"); return -1; }
    static thread_local InkMM mm; mm.rows.assign(rows, rows + (size_t)nrows * H); mm.map.assign(map, map + ntok); g_ink_mm = &mm;
    return 0;
}
FM_API void fm_ink_mm_disarm(void*) { g_ink_mm = nullptr; }
// tests: the portable erf on the CPU
FM_API float fm_vis_erf(float x) { return vis_erff(x); }
