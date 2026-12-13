// ink_dspark_host.inc -- host side of the DSpark drafter (kernels and structs: ink_dspark.inc). Included at the end of
// ink_gpu_host.inc. Entry points: fm_ink_dspark_setup, fm_ink_dspark_draft; the context K/V of every committed position is
// written by ink_ds_push, called after each GPU pass of fm_ink_forward* and by fm_ink_spec_commit.

static const FE8* ink_find_mat(InkModel& m, const std::string& name) {
    for (auto& M : m.mats) if (M->name == name) return M.get();
    return nullptr;
}
static bool ink_ds_launch(GpuBackend& G, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void* prm) {
    void* args[] = { prm };
    if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, G.s_comp, args), "dspark launch")) { set_err(G.err); return false; }
    G.n_launch++; return true;
}
static bool ink_ds_alloc(GpuBackend& G, std::vector<CUdeviceptr>& o, CUdeviceptr& p, size_t bytes) {
    if (!G.check(G.api.cuMemAlloc(&p, std::max<size_t>(bytes, 16)), "dspark alloc")) { set_err(G.err); return false; }
    o.push_back(p); return true;
}
static bool ink_ds_state(InkModel& m, InkState& S) {
    InkGState& g = *S.g; if (g.ds) return true;
    InkDS& D = *m.ig->ds; GpuBackend& G = *m.gpu; auto& o = g.allocs; auto* d = new InkDSState(); g.ds = d;
    const int H = D.H, KD = D.nkv * D.hd, QD = D.nh * D.hd, TG = g.tg;
    d->maxk = S.max_ctx + D.B;
    bool ok = true;
    for (int l = 0; l < D.L && ok; l++) ok = ink_ds_alloc(G, o, d->kc[l], (size_t)S.max_ctx * KD * 2) && ink_ds_alloc(G, o, d->vc[l], (size_t)S.max_ctx * KD * 2);
    ok = ok && ink_ds_alloc(G, o, d->ctx, (size_t)TG * H * 4) && ink_ds_alloc(G, o, d->kraw, (size_t)TG * KD * 4) && ink_ds_alloc(G, o, d->vraw, (size_t)TG * KD * 4)
         && ink_ds_alloc(G, o, d->kn, (size_t)TG * KD * 4) && ink_ds_alloc(G, o, d->f, (size_t)H * 4)
         && ink_ds_alloc(G, o, d->R, (size_t)D.B * H * 4) && ink_ds_alloc(G, o, d->X, (size_t)D.B * H * 4) && ink_ds_alloc(G, o, d->q, (size_t)D.B * QD * 4)
         && ink_ds_alloc(G, o, d->qn, (size_t)D.B * QD * 4) && ink_ds_alloc(G, o, d->k8, (size_t)D.B * KD * 4) && ink_ds_alloc(G, o, d->kn8, (size_t)D.B * KD * 4)
         && ink_ds_alloc(G, o, d->v8, (size_t)D.B * KD * 4) && ink_ds_alloc(G, o, d->att, (size_t)D.B * QD * 4) && ink_ds_alloc(G, o, d->o, (size_t)D.B * H * 4)
         && ink_ds_alloc(G, o, d->g8, (size_t)D.B * D.I * 4) && ink_ds_alloc(G, o, d->u8, (size_t)D.B * D.I * 4) && ink_ds_alloc(G, o, d->h8, (size_t)D.B * D.I * 4)
         && ink_ds_alloc(G, o, d->M, (size_t)D.B * H * 4) && ink_ds_alloc(G, o, d->hout, (size_t)D.B * H * 4) && ink_ds_alloc(G, o, d->base, (size_t)(D.B - 1) * D.Vpad * 4)
         && ink_ds_alloc(G, o, d->u, (size_t)(2 * D.r + 2 * H) * 4) && ink_ds_alloc(G, o, d->raw, (size_t)3 * D.r * 4) && ink_ds_alloc(G, o, d->st, (size_t)D.r * 4)
         && ink_ds_alloc(G, o, d->lat, (size_t)D.r * 4) && ink_ds_alloc(G, o, d->lg, (size_t)D.Vpad * 4) && ink_ds_alloc(G, o, d->drafts, 64)
         && ink_ds_alloc(G, o, d->sc, (size_t)D.B * D.nh * d->maxk * 4);
    return ok;
}
// context K/V of the T rows of the last pass (positions pos0 .. pos0 + T - 1), and the Markov features of the last row
static bool ink_ds_push(InkModel& m, InkState& S, int T, int pos0) {
    InkDS& D = *m.ig->ds; GpuBackend& G = *m.gpu; InkGState& g = *S.g;
    if (!ink_ds_state(m, S)) return false;
    InkDSState& d = *g.ds; const int H = D.H, KD = D.nkv * D.hd, NA = (int)g.hb.size();
    if (pos0 != d.pushed) { set_err("dspark: context positions out of order (enable the drafter before the first pass)"); return false; }
    CUdeviceptr tp[4];
    for (int k = 0; k < 4; k++) tp[k] = D.taps[k] >= NA ? g.fxn : g.hb[D.taps[k] - 1];
    for (int l = 0; l < D.L; l++) {
        DsMixPH mp{ { tp[0], tp[1], tp[2], tp[3] }, H, D.alpha + (CUdeviceptr)(l * 4 * 4), D.dfl[l], d.ctx, H, H, D.eps };
        if (!ink_ds_launch(G, D.f_mix, T, 1, 256, &mp)) return false;
        DJ jobs[2] = { { D.kc[l], d.ctx, H, d.kraw, KD }, { D.vc[l], d.ctx, H, d.vraw, KD } };
        if (!glin(m, jobs, 2, T)) { set_err(G.err); return false; }
        DsNRPH nr{ d.kraw, KD, D.knc[l], d.kn, KD, d.kc[l], KD, pos0, D.hd, 1, D.invf, D.eps };
        if (!ink_ds_launch(G, D.f_nr, T, D.nkv, 64, &nr)) return false;
        CUdeviceptr vr = d.vraw, vcache = d.vc[l]; int ld = KD, p0 = pos0, n = KD; void* args[] = { &vr, &ld, &vcache, &ld, &p0, &n };
        if (!G.check(G.launch(D.f_store, T, 1, 1, 256, 1, 1, 0, G.s_comp, args), "dspark store")) { set_err(G.err); return false; }
    }
    {   CUdeviceptr t[4]; for (int k = 0; k < 4; k++) t[k] = tp[k] + (CUdeviceptr)((size_t)(T - 1) * H * 4);
        DsMixPH mp{ { t[0], t[1], t[2], t[3] }, H, D.alpha + (CUdeviceptr)(D.L * 4 * 4), D.mnorm, d.f, H, H, D.eps };
        if (!ink_ds_launch(G, D.f_mix, 1, 1, 256, &mp)) return false; }
    d.pushed = pos0 + T;
    return true;
}

// cfg: L, nh, nkv, hd, I, r, win, B, local-layer bit mask, taps[4]; fcfg: eps, cap. alpha [(L+1) x 4] (bf16 values), invf [hd/2],
// w1 [w1rows x r] bf16 bits, fw [frows x r] bf16 bits, fb [frows] (frows = rows of the padded lm_head)
FM_API int fm_ink_dspark_setup(void* p, const int* cfg, const float* fcfg, const float* alpha, const float* invf, const uint16_t* w1, int w1rows,
                               const uint16_t* fw, const float* fb, int frows) {
    InkModel& m = INK(p);
    if (!m.use_gpu || !m.ig || !m.ig->mod) { set_err("dspark: set up the GPU graph first"); return -1; }
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; InkGpu& K = *m.ig;
    if (!K.ds) K.ds = new InkDS();
    InkDS& D = *K.ds; auto& o = D.allocs;
    D.L = cfg[0]; D.nh = cfg[1]; D.nkv = cfg[2]; D.hd = cfg[3]; D.I = cfg[4]; D.r = cfg[5]; D.win = cfg[6]; D.B = cfg[7]; D.local = (unsigned)cfg[8];
    for (int k = 0; k < 4; k++) D.taps[k] = cfg[9 + k];
    D.eps = fcfg[0]; D.cap = fcfg[1]; D.H = m.c.hidden; D.V = m.c.vocab_out; D.Vpad = (int)m.unembed->m;
    if (D.L > 3 || D.hd > 256 || D.H > 4096 || 2 * D.r > 512 || frows != D.Vpad) { set_err("dspark: unsupported configuration"); return -1; }
    char nm[160];
    for (int l = 0; l < D.L; l++) {
        auto mat = [&](const char* suffix) { snprintf(nm, sizeof nm, "mtp.layers.%d.%s", l, suffix); return ink_find_mat(m, nm); };
        D.q[l] = mat("self_attn.q_proj.weight"); D.k[l] = mat("self_attn.k_proj.weight"); D.v[l] = mat("self_attn.v_proj.weight");
        D.o[l] = mat("self_attn.o_proj.weight"); D.kc[l] = mat("self_attn.k_proj_ctx.weight"); D.vc[l] = mat("self_attn.v_proj_ctx.weight");
        D.gate[l] = mat("mlp.gate_proj.weight"); D.up[l] = mat("mlp.up_proj.weight"); D.down[l] = mat("mlp.down_proj.weight");
        for (const FE8* M : { D.q[l], D.k[l], D.v[l], D.o[l], D.kc[l], D.vc[l], D.gate[l], D.up[l], D.down[l] })
            if (!M || !M->fvg) { set_err(std::string("dspark: matrix missing or not resident: ") + nm); return -1; }
    }
    D.rnn = ink_find_mat(m, "mtp.markov_head.rnn_proj.weight");
    if (!D.rnn || !D.rnn->fvg) { set_err("dspark: mtp.markov_head.rnn_proj.weight missing or not resident"); return -1; }
    auto raw = [&](const std::string& param, size_t n, CUdeviceptr& dst, std::vector<float>* keep = nullptr) {
        std::vector<float> v; if (!ink_raw(m.pkg, param, v, n, nullptr)) return false;
        if (keep) *keep = v;
        return ink_upv(G, o, dst, v);
    };
    bool ok = raw("mtp.mask_embed", D.H, D.mask, &D.mask_h) && raw("mtp.norm.weight", D.H, D.norm)
              && raw("mtp.markov_head.dflare_norm.weight", D.H, D.mnorm) && raw("mtp.markov_head.rnn_proj.bias", 3 * D.r, D.rnnb);
    for (int l = 0; l < D.L && ok; l++) {
        const std::string P = "mtp.layers." + std::to_string(l) + ".";
        ok = raw(P + "dflare_norm.weight", D.H, D.dfl[l]) && raw(P + "input_layernorm.weight", D.H, D.inl[l]) && raw(P + "post_attention_layernorm.weight", D.H, D.postl[l])
             && raw(P + "self_attn.q_norm.weight", D.hd, D.qn[l]) && raw(P + "self_attn.k_norm.weight", D.hd, D.kn[l]) && raw(P + "self_attn.k_norm_ctx.weight", D.hd, D.knc[l]);
    }
    ok = ok && ink_up(G, o, D.alpha, alpha, (size_t)(D.L + 1) * 4 * 4) && ink_up(G, o, D.invf, invf, (size_t)D.hd / 2 * 4)
         && ink_up(G, o, D.w1, w1, (size_t)w1rows * D.r * 2) && ink_up(G, o, D.fw, fw, (size_t)frows * D.r * 2) && ink_up(G, o, D.fb, fb, (size_t)frows * 4);
    if (!ok) return -1;
    struct { CUfunction* f; const char* n; } fs[] = { { &D.f_mix, "ds_mix" }, { &D.f_nr, "ds_norm_rope" }, { &D.f_store, "ds_store" }, { &D.f_attn, "ds_attn" },
        { &D.f_an, "ds_add_norm" }, { &D.f_silu, "ds_silu" }, { &D.f_mkin, "ds_mk_in" }, { &D.f_mkgate, "ds_mk_gate" }, { &D.f_lg, "ds_logits" } };
    for (auto& e : fs) if (!G.check(a.cuModuleGetFunction(e.f, K.mod, e.n), "dspark get function")) { set_err(G.err + " " + e.n); return -1; }
    D.ready = true;
    return 0;
}

// 7 (= B - 1) greedy drafts after `anchor` (the token at position S.pos, not yet processed by the target)
FM_API int fm_ink_dspark_draft(void* p, void* s, int anchor, int32_t* out) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s;
    if (!m.ig || !m.ig->ds || !m.ig->ds->ready) { set_err("dspark: not set up"); return -1; }
    if (!S.g || !ink_ds_state(m, S)) { if (!S.g) set_err("dspark: the state has not run a pass"); return -1; }
    InkDS& D = *m.ig->ds; GpuBackend& G = *m.gpu; CudaApi& a = G.api; InkGState& g = *S.g; InkDSState& d = *g.ds; InkGpu& K = *m.ig;
    const int H = D.H, KD = D.nkv * D.hd, QD = D.nh * D.hd, B = D.B, P0 = S.pos, nd = B - 1;
    if (d.pushed != P0) { set_err("dspark: the context is not up to date"); return -1; }
    if (P0 < 1 || P0 + B > S.max_ctx) { set_err("dspark: position out of range"); return -1; }
    // block input: row 0 = embed_norm(embed(anchor)), rows 1..B-1 = mask_embed
    std::vector<float> e((size_t)B * H);
    embed_rows(m, &anchor, 1, e.data());
    for (int r = 1; r < B; r++) std::copy(D.mask_h.begin(), D.mask_h.end(), e.begin() + (size_t)r * H);
    if (!G.check(a.cuMemcpyHtoDAsync(d.R, e.data(), e.size() * 4, G.s_comp), "dspark upload")) { set_err(G.err); return -1; }
    { RmsPH r{}; r.H = H; r.eps = m.c.eps; r.flow = 1; r.x[0] = d.R; r.w[0] = K.embed_norm; r.y[0] = d.R; if (!ink_launch(G, K.f_rmsr, 1, 1, 256, &r)) return -1; }
    const float scale = 1.0f / sqrtf((float)D.hd);
    for (int l = 0; l < D.L; l++) {
        DsANPH an{ d.R, l == 0 ? 0 : d.M, D.inl[l], d.X, H, D.eps };
        if (!ink_ds_launch(G, D.f_an, B, 1, 256, &an)) return -1;
        DJ qkv[3] = { { D.q[l], d.X, H, d.q, QD }, { D.k[l], d.X, H, d.k8, KD }, { D.v[l], d.X, H, d.v8, KD } };
        if (!glin(m, qkv, 3, B)) { set_err(G.err); return -1; }
        DsNRPH nq{ d.q, QD, D.qn[l], d.qn, QD, 0, 0, P0, D.hd, 1, D.invf, D.eps };
        DsNRPH nk{ d.k8, KD, D.kn[l], d.kn8, KD, 0, 0, P0, D.hd, 1, D.invf, D.eps };
        if (!ink_ds_launch(G, D.f_nr, B, D.nh, 64, &nq) || !ink_ds_launch(G, D.f_nr, B, D.nkv, 64, &nk)) return -1;
        const int lo = ((D.local >> l) & 1) ? std::max(0, P0 - D.win) : 0;
        DsAttPH at{ d.qn, d.kc[l], d.vc[l], d.kn8, d.v8, d.att, d.sc, lo, P0, B, D.nh, D.nkv, D.hd, d.maxk, scale };
        if (!ink_ds_launch(G, D.f_attn, B, D.nh, 256, &at)) return -1;
        DJ jo{ D.o[l], d.att, QD, d.o, H };
        if (!glin(m, &jo, 1, B)) { set_err(G.err); return -1; }
        DsANPH an2{ d.R, d.o, D.postl[l], d.X, H, D.eps };
        if (!ink_ds_launch(G, D.f_an, B, 1, 256, &an2)) return -1;
        DJ gu[2] = { { D.gate[l], d.X, H, d.g8, D.I }, { D.up[l], d.X, H, d.u8, D.I } };
        if (!glin(m, gu, 2, B)) { set_err(G.err); return -1; }
        { CUdeviceptr gg = d.g8, uu = d.u8, hh = d.h8; int n = B * D.I; void* args[] = { &gg, &uu, &hh, &n };
          if (!G.check(G.launch(D.f_silu, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, G.s_comp, args), "dspark silu")) { set_err(G.err); return -1; } }
        DJ dn{ D.down[l], d.h8, D.I, d.M, H };
        if (!glin(m, &dn, 1, B)) { set_err(G.err); return -1; }
    }
    { DsANPH fin{ d.R, d.M, D.norm, d.hout, H, D.eps }; if (!ink_ds_launch(G, D.f_an, B, 1, 256, &fin)) return -1; }
    { DJ jb{ m.unembed, d.hout + (CUdeviceptr)((size_t)H * 4), H, d.base, D.Vpad }; if (!glin(m, &jb, 1, nd)) { set_err(G.err); return -1; } }
    if (!G.check(a.cuMemsetD32(d.st, 0, D.r), "dspark zero")) { set_err(G.err); return -1; }
    for (int i = 0; i < nd; i++) {
        DsMkPH mk{ D.w1, D.r, d.hout, i, H, d.f, d.st, d.drafts, anchor, d.u };
        if (!ink_ds_launch(G, D.f_mkin, 1, 1, 256, &mk)) return -1;
        DJ jr{ D.rnn, d.u, 2 * D.r + 2 * H, d.raw, 3 * D.r };
        if (!glin(m, &jr, 1, 1)) { set_err(G.err); return -1; }
        { CUdeviceptr rw = d.raw, bb = D.rnnb, st = d.st, lt = d.lat; int r = D.r; void* args[] = { &rw, &bb, &st, &lt, &r };
          if (!G.check(G.launch(D.f_mkgate, (unsigned)((D.r + 255) / 256), 1, 1, 256, 1, 1, 0, G.s_comp, args), "dspark gate")) { set_err(G.err); return -1; } }
        DsLgPH lg{ D.fw, D.fb, d.lat, d.base + (CUdeviceptr)((size_t)i * D.Vpad * 4), d.lg, D.V, D.r, D.cap };
        if (!ink_ds_launch(G, D.f_lg, (unsigned)((D.V + 7) / 8), 1, 256, &lg)) return -1;
        { CUdeviceptr in = d.lg, op = d.drafts + (CUdeviceptr)(i * 4); int V = D.V; void* args[] = { &in, &V, &op };
          if (!ink_launchv(G, K.f_argmax, 1, 1024, args)) return -1; }
    }
    if (!G.check(a.cuMemcpyDtoHAsync(out, d.drafts, (size_t)nd * 4, G.s_comp), "dspark download") || !G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
    return nd;
}
