// ink_gpu_host.inc -- host side of the Inkling GPU graph (kernels and structures in ink_gpu.inc; included by ink.inc).

// per-kernel profile (fm_ink_prof): every launch timed with CUDA events and synchronised -> only without CUDA graphs
struct InkProf { bool on = false; CUevent e0 = nullptr, e1 = nullptr; std::map<std::string, double> ms; std::map<std::string, uint64_t> n; std::map<CUfunction, std::string> name; };
static InkProf g_iprof;
// fm_ink_prof(2): the timeline of the direct passes, events without any synchronisation (the launches follow each other as in a real
// pass); "x" = time between the end of the previous scope and the end of this one, "(gap) x" = the part before its start. 3: whole graphs
struct InkTline { int mode = 0; std::vector<CUevent> pool; std::vector<std::string> lab; size_t n = 0; };
static InkTline g_itl;
static void ink_tl_mark(GpuBackend& G, const std::string& lab) {
    if (g_itl.n == g_itl.pool.size()) { CUevent e = nullptr; if (G.api.cuEventCreate(&e, 0)) return; g_itl.pool.push_back(e); }
    G.api.cuEventRecord(g_itl.pool[g_itl.n++], G.s_comp); g_itl.lab.push_back(lab);
}
static void ink_tl_collect(GpuBackend& G) {
    if (!g_itl.n) return; G.api.cuStreamSynchronize(G.s_comp);
    for (size_t k = 1; k < g_itl.n; k++) { if (g_itl.lab[k].empty()) continue; float t = 0.f; if (G.api.cuEventElapsedTime(&t, g_itl.pool[k - 1], g_itl.pool[k]) == 0) { g_iprof.ms[g_itl.lab[k]] += t; g_iprof.n[g_itl.lab[k]]++; } }
    g_itl.n = 0; g_itl.lab.clear();
}
struct InkPScope {                                   // times the launches enqueued in its scope under one label
    GpuBackend& G; std::string lab; bool on;
    InkPScope(GpuBackend& g, const std::string& l) : G(g), lab(l), on(g_iprof.on && !g.capturing) { if (on && g_itl.mode == 2) return; if (on) G.api.cuEventRecord(g_iprof.e0, G.s_comp); }
    ~InkPScope() {
        if (!on) return;
        if (g_itl.mode == 2) { ink_tl_mark(G, lab); return; }
        G.api.cuEventRecord(g_iprof.e1, G.s_comp); G.api.cuEventSynchronize(g_iprof.e1);
        float t = 0.f; if (G.api.cuEventElapsedTime(&t, g_iprof.e0, g_iprof.e1) == 0) { g_iprof.ms[lab] += t; g_iprof.n[lab]++; }
    }
};
static std::string ink_fname(CUfunction f) { auto it = g_iprof.name.find(f); return it == g_iprof.name.end() ? std::string("?") : it->second; }
// fm_ink_dup("name"): the kernels of that name (or lin_* product) run twice in the passes captured afterwards; the time added to a
// graph is the real cost of the kernel (a kernel launched alone costs ~8 us of submission, ~0.6 us inside a graph)
static std::string g_ink_dup;
static bool ink_dup(const std::string& n) { return !g_ink_dup.empty() && n == g_ink_dup; }
static bool ink_skip(const std::string& n) { return g_ink_dup.size() > 1 && g_ink_dup[0] == '-' && g_ink_dup.compare(1, std::string::npos, n) == 0; }      // "-name": left out (time only, the values are wrong)
static bool ink_launch(GpuBackend& G, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void* prm) {
    InkPScope ps(G, ink_fname(f));
    if (ink_skip(ink_fname(f))) return true;
    void* args[] = { prm };
    if (ink_dup(ink_fname(f)) && !G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, G.s_comp, args), "ink launch")) { set_err(G.err); return false; }
    if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, G.s_comp, args), "ink launch")) { set_err(G.err); return false; }
    G.n_launch++; return true;
}
// phases 2-3: one launch on the side stream (branch of the CUDA graph when capturing), fork / join with the main stream
static bool ink_launch_side(GpuBackend& G, CUfunction f, unsigned gx, unsigned gy, unsigned bx, void* prm) {
    void* args[] = { prm };
    if (!G.check(G.launch(f, gx, gy, 1, bx, 1, 1, 0, G.s_side, args), "ink launch (side)")) { set_err(G.err); return false; }
    G.n_launch++; return true;
}
static bool ink_fork(GpuBackend& G, CUevent ev) {
    if (!G.check(G.api.cuEventRecord(ev, G.s_comp), "fork") || !G.check(G.api.cuStreamWaitEvent(G.s_side, ev, 0), "fork")) { set_err(G.err); return false; }
    return true;
}
static bool ink_join(GpuBackend& G, CUevent ev) {
    if (!G.check(G.api.cuEventRecord(ev, G.s_side), "join") || !G.check(G.api.cuStreamWaitEvent(G.s_comp, ev, 0), "join")) { set_err(G.err); return false; }
    return true;
}
static bool ink_launchv(GpuBackend& G, CUfunction f, unsigned gx, unsigned bx, void** args) {
    InkPScope ps(G, ink_fname(f));
    if (ink_skip(ink_fname(f))) return true;
    if (ink_dup(ink_fname(f)) && !G.check(G.launch(f, gx, 1, 1, bx, 1, 1, 0, G.s_comp, args), "ink launch")) { set_err(G.err); return false; }
    if (!G.check(G.launch(f, gx, 1, 1, bx, 1, 1, 0, G.s_comp, args), "ink launch")) { set_err(G.err); return false; }
    G.n_launch++; return true;
}
static thread_local size_t g_ink_galloc_bytes = 0;  // R1 capacity: running total of ink_galloc (read around a state allocation)
static bool ink_galloc(GpuBackend& G, std::vector<CUdeviceptr>& owner, CUdeviceptr& p, size_t bytes) {
    if (!G.check(G.api.cuMemAlloc(&p, std::max<size_t>(bytes, 4)), "ink alloc")) { set_err(G.err); return false; }
    g_ink_galloc_bytes += std::max<size_t>(bytes, 4);
    owner.push_back(p); return true;
}
static bool ink_up(GpuBackend& G, std::vector<CUdeviceptr>& owner, CUdeviceptr& p, const void* src, size_t bytes) {
    if (!ink_galloc(G, owner, p, bytes)) return false;
    if (bytes && !G.check(G.api.cuMemcpyHtoD(p, src, bytes), "ink upload")) { set_err(G.err); return false; }
    return true;
}
template <typename V> static bool ink_upv(GpuBackend& G, std::vector<CUdeviceptr>& o, CUdeviceptr& p, const V& v) { return ink_up(G, o, p, v.data(), v.size() * sizeof(v[0])); }
// output gate o_proj.gate_proj [nh * hd x H] (BF16 bits): uploaded as is, or on Metal (FORMIC_METAL_OGC, see ink_dense2c) as the
// compact lossless view, built here and checked value by value against the BF16 bits (any mismatch: error, nothing used)
static bool ink_up_ogate(InkModel& m, GpuBackend& G, std::vector<CUdeviceptr>& o, InkGLayer& D, const InkLayer& Ly) {
#if defined(__APPLE__) && defined(FORMIC_METAL)
    static const bool ogc = [] { const char* e = getenv("FORMIC_METAL_OGC"); return e && *e ? e[0] != '0' : true; }();   // default on (M3 full clock: ~57.2 -> ~55.7 ms / token)
    const int H = m.c.hidden; const size_t rows = Ly.ogate.size() / (size_t)H;
    if (ogc && H % 128 == 0 && rows * (size_t)H == Ly.ogate.size()) {
        const int W = H / 4;                                        // words (and half-words) per row
        std::vector<uint32_t> sm(rows * W, 0); std::vector<uint16_t> nb(rows * W, 0); std::vector<uint8_t> em(rows, 0);
        std::vector<uint32_t> eo(rows + 1, 0), es;
        for (size_t r = 0; r < rows; r++) {
            const uint16_t* x = Ly.ogate.data() + r * H;
            int emax = 0; for (int j = 0; j < H; j++) emax = std::max(emax, (int)((x[j] >> 7) & 255));
            em[r] = (uint8_t)emax; eo[r] = (uint32_t)es.size();
            for (int j = 0; j < H; j++) {
                const int blk = j / 128, q = (j % 128) / 32, lane = j % 32, e = (x[j] >> 7) & 255, code = emax - e;
                const bool esc = e == 0 || code < 0 || code > 14;
                sm[r * W + blk * 32 + lane] |= (uint32_t)(((x[j] >> 8) & 128) | (x[j] & 127)) << (8 * q);
                nb[r * W + blk * 32 + lane] |= (uint16_t)((esc ? 15 : code) << (4 * q));
                if (esc) es.push_back(((uint32_t)j << 16) | x[j]);
            }
            for (int j = 0; j < H; j++) {                           // rebuild exactly as the kernel does
                const int blk = j / 128, q = (j % 128) / 32, lane = j % 32;
                const uint32_t smq = (sm[r * W + blk * 32 + lane] >> (8 * q)) & 255u, code = (nb[r * W + blk * 32 + lane] >> (4 * q)) & 15u;
                uint32_t bits = 0;
                if (code != 15u) bits = ((smq & 128u) << 8) | ((uint32_t)(emax - (int)code) << 7) | (smq & 127u);
                else for (size_t k = eo[r]; k < es.size(); k++) if ((int)(es[k] >> 16) == j) { bits = es[k] & 0xffffu; break; }
                if (bits != x[j]) { set_err("compact output-gate view: value mismatch (FORMIC_METAL_OGC=0 keeps BF16)"); return false; }
            }
        }
        eo[rows] = (uint32_t)es.size(); if (es.empty()) es.push_back(0);
        return ink_upv(G, o, D.og_sm, sm) && ink_upv(G, o, D.og_nb, nb) && ink_upv(G, o, D.og_em, em) && ink_upv(G, o, D.og_eo, eo) && ink_upv(G, o, D.og_es, es);
    }
#endif
#if !(defined(__APPLE__) && defined(FORMIC_METAL))
    if (m.ig->g8) {
        const int H8 = m.c.hidden, nw = H8 / 128; const size_t rows = Ly.ogate.size() / (size_t)H8; std::vector<int8_t> q(rows * H8); std::vector<float> sc(rows * nw);
        for (size_t r = 0; r < rows; r++) for (int b = 0; b < nw; b++) {
            const uint16_t* x = Ly.ogate.data() + r * H8 + (size_t)b * 128; float v[128], mx = 0.f; for (int t = 0; t < 128; t++) { const uint32_t u = (uint32_t)x[t] << 16; memcpy(&v[t], &u, 4); mx = std::max(mx, fabsf(v[t])); }
            const float d = mx > 0.f ? mx / 127.f : 1.f; sc[r * nw + b] = d; for (int t = 0; t < 128; t++) q[r * H8 + (size_t)b * 128 + t] = (int8_t)lrintf(v[t] / d);
        }
        if (!ink_upv(G, o, D.og8, q) || !ink_upv(G, o, D.og8s, sc)) return false; if (m.ig->g8 == 1) return true;
    }
#endif
    (void)m; return ink_upv(G, o, D.ogate, Ly.ogate);
}

// compile the Inkling module (portable math + the FV2 kernel source for fx_body + the Inkling kernels), same NVRTC options
static bool ink_gpu_compile(InkModel& m) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; InkGpu& K = *m.ig;
    const std::string INK_MATH_SRC = std::string(FM_STR(INK_MATH_FUNCS(__device__ __forceinline__))) + "\n" + FM_STR(VIS_MATH_FUNCS(__device__ __forceinline__));
    const std::string src = std::string("typedef unsigned int u32;\n") + FM_MATH_SRC + "\n" + INK_MATH_SRC + "\n" + FM_KSRC(FV2_KERNEL_SRC) + "\n" + FM_KSRC(INK_F3_SRC) + "\n" + FM_KSRC(INK_KERNEL_SRC) + "\n" + FM_KSRC(INK_FAST_SRC) + "\n" + FM_KSRC(INK_GROUP_SRC) + "\n" + FM_KSRC(INK_F3K_SRC) + "\n" + FM_KSRC(INK_K8_SRC) + "\n" + FM_KSRC(INK_READ_SRC) + "\n" + FM_KSRC(INK_KVQ_SRC) + "\n" + FM_KSRC(INK_ATTNG_SRC) + "\n" + FM_KSRC(INK_G8_SRC) + "\n" + FM_KSRC(INK_HC_SRC) + "\n" + FM_KSRC(INK_VEC_SRC) + "\n" + FM_KSRC(INK_DSPARK_SRC) + "\n" + LP_KERNEL_SRC + "\n" + INK_VISION_SRC;
    void* prog = nullptr;
    if (a.nvrtcCreateProgram(&prog, src.c_str(), "ink.cu", 0, nullptr, nullptr) != 0) { set_err("nvrtcCreateProgram failed (ink)"); return false; }
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(G.arch);
    std::vector<std::string> ov = { arch, "--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-default-device",
                                    "-DF3_WARPS=" + std::to_string(G.f3_warps), std::string("-DF3_KGLOBAL=") + (G.f3_kglobal ? "1" : "0") };
    if (G.cc_major < 8) ov.push_back("-DRX_HALF=1");         // fp16 operands (ink_read.inc), also when an RTX 30 plays an older card (FORMIC_CC_LIMIT)
    std::vector<const char*> opts; for (auto& o : ov) opts.push_back(o.c_str());
    cuda_arch_check(G, "ink.cu", src.c_str(), (int)opts.size(), opts.data());
    const int rc = a.nvrtcCompileProgram(prog, (int)opts.size(), opts.data());
    size_t ls = 0; a.nvrtcGetProgramLogSize(prog, &ls); std::string log(ls, '\0'); if (ls) a.nvrtcGetProgramLog(prog, &log[0]);
    if (rc != 0) { a.nvrtcDestroyProgram(&prog); set_err("NVRTC compilation failed (ink): " + log); return false; }
    size_t cs = 0; a.nvrtcGetCUBINSize(prog, &cs); std::vector<char> cubin(cs); a.nvrtcGetCUBIN(prog, cubin.data()); a.nvrtcDestroyProgram(&prog);
    if (!G.check(a.cuModuleLoadData(&K.mod, cubin.data()), "ink module load")) { set_err(G.err); return false; }
    struct { CUfunction* f; const char* n; } fs[] = { { &K.f_rmsr, "ink_rmsr" }, { &K.f_bar, "ink_bar" }, { &K.f_msg, "ink_msg_a" }, { &K.f_msg_b, "ink_msg_b" }, { &K.f_msg_c, "ink_msg_c" }, { &K.f_dense, "ink_dense" },
        { &K.f_qrel, "ink_qrel" }, { &K.f_kv, "ink_kv" }, { &K.f_attn, "ink_attn" }, { &K.f_pconv, "ink_pconv" }, { &K.f_topk, "ink_topk" },
        { &K.f_mkjobs, "ink_mkjobs" }, { &K.f_fxd, "ink_fxd" }, { &K.f_act, "ink_act" }, { &K.f_combine, "ink_combine" }, { &K.f_softcap, "ink_softcap" }, { &K.f_argmax, "ink_argmax" }, { &K.f_mkjobs_fk, "ink_mkjobs_fk" }, { &K.f_fkd, "ink_fkd" }, { &K.f_mkjobs_mix, "ink_mkjobs_mix" }, { &K.f_fxd_c, "ink_fxd_c" }, { &K.f_fkd_c, "ink_fkd_c" }, { &K.f_red, "ink_red" }, { &K.f_samp, "ink_samp" }, { &K.f_dense2, "ink_dense2" }, { &K.f_fxm, "ink_fxm" }, { &K.f_red_act, "ink_red_act" }, { &K.f_red_comb, "ink_red_comb" }, { &K.f_fwm, "ink_fwm" },
        { &K.f_samp_rows, "ink_samp_rows" }, { &K.f_argmax_rows, "ink_argmax_rows" }, { &K.f_hcommit, "ink_hcommit" },
        { &K.f_msg3[0], "ink_msg3_a" }, { &K.f_msg3[1], "ink_msg3_b" }, { &K.f_msg3[2], "ink_msg3_c" }, { &K.f_bar_m, "ink_bar_m" }, { &K.f_barn, "ink_barn" },
        { &K.f_route, "ink_route" }, { &K.f_rcpc, "ink_red_comb_pc" }, { &K.f_attn_v, "ink_attn_v" }, { &K.f_attn_sc, "ink_attn_sc" },
        { &K.f_attn_den, "ink_attn_den" }, { &K.f_attn_val, "ink_attn_val" }, { &K.f_attn_fin, "ink_attn_fin" },
        { &K.f_grp_build, "ink_grp_build" }, { &K.f_grp_gather, "ink_grp_gather" }, { &K.f_fwg[0], "ink_fwg1" }, { &K.f_fwg[1], "ink_fwg2" },
        { &K.f_fwg[2], "ink_fwg4" }, { &K.f_fwg[3], "ink_fwg8" }, { &K.f_red_act_g, "ink_red_act_g" }, { &K.f_red_comb_g, "ink_red_comb_g" },
        { &K.f_fwp[0], "ink_fwp2" }, { &K.f_fwp[1], "ink_fwp3" }, { &K.f_fwp[2], "ink_fwp4" }, { &K.f_f3m, "ink_f3m" }, { &K.f_f3t, "ink_f3t" }, { &K.f_fks, "ink_fks" }, { &K.f_f3g[0], "ink_f3g1" }, { &K.f_f3g[1], "ink_f3g2" }, { &K.f_f3g[2], "ink_f3g4" }, { &K.f_f3g[3], "ink_f3g8" },
        { &K.f_fksg[0], "ink_fksg1" }, { &K.f_fksg[1], "ink_fksg2" }, { &K.f_fksg[2], "ink_fksg4" }, { &K.f_fksg[3], "ink_fksg8" }, { &K.f_lp, "fm_lp_rows" } };
    for (auto& e : fs) { if (!G.check(a.cuModuleGetFunction(e.f, K.mod, e.n), "ink get function")) { set_err(G.err + " " + e.n); return false; } g_iprof.name[*e.f] = e.n; }
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (!G.check(a.cuModuleGetFunction(&K.f_dense2c, K.mod, "ink_dense2c"), "ink get function")) { set_err(G.err + " ink_dense2c"); return false; }
    g_iprof.name[K.f_dense2c] = "ink_dense2c";
#endif
#if !(defined(__APPLE__) && defined(FORMIC_METAL))
    {                                                       // grouped attention, keys and values in 8 bits, expert cache, merged ends of a layer: every card
        struct { CUfunction* f; const char* n; } nf[] = { { &K.f_ag[0], "ink_ag1" }, { &K.f_ag[1], "ink_ag2" }, { &K.f_agq[0], "ink_ag1q" }, { &K.f_agq[1], "ink_ag2q" }, { &K.f_kvq, "ink_kvq" }, { &K.f_gate8, "ink_gate8" },
            { &K.f_hcp, "ink_hcp" }, { &K.f_hcc, "ink_hcc" }, { &K.f_vec, "ink_vec" } };
        for (auto& e : nf) { if (!G.check(a.cuModuleGetFunction(e.f, K.mod, e.n), "ink get function")) { set_err(G.err + " " + e.n); return false; } g_iprof.name[*e.f] = e.n; }
    }
    if (cuda_tensor_cores(G)) {                             // block reading (Tensor Cores: bf16, or fp16 on RTX 20)
        struct { CUfunction* f; const char* n; } rf[] = { { &K.f_x3, "ink_x3" }, { &K.f_ratt, "ink_ratt" }, { &K.f_rattq, "ink_rattq" }, { &K.f_rd_tobf, "rd_tobf" }, { &K.f_rd_b2h, "rd_b2h" }, { &K.f_rd_q, "rd_q" }, { &K.f_rd_kv, "rd_kv" }, { &K.f_rd_hist, "rd_hist" },
            { &K.f_ung8, "rd_ung8" }, { &K.f_rd_pconv, "rd_pconv" }, { &K.f_rd_msg, "rd_msg" }, { &K.f_rd_act, "rd_act" }, { &K.f_rd_comb, "rd_comb" }, { &K.f_rd_grp, "rd_grp" }, { &K.f_rd_unpack, "rd_unpack" } };
        for (auto& e : rf) { if (!G.check(a.cuModuleGetFunction(e.f, K.mod, e.n), "ink get function")) { set_err(G.err + " " + e.n); return false; } g_iprof.name[*e.f] = e.n; }
        int nb = 0; K.x3_grid = (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_x3, 128, 0) == 0 && nb > 0 ? nb : 2) * std::max(1, G.sms);
    }
#endif
    if (!g_iprof.e0) { a.cuEventCreate(&g_iprof.e0, 0); a.cuEventCreate(&g_iprof.e1, 0); }
    // fw expert kernel: grid = resident blocks (occupancy x SMs x FORMIC_INK_FW_MULT); FORMIC_INK_FW=0 keeps fx
    { const char* e = getenv("FORMIC_INK_FW"); const char* mu = getenv("FORMIC_INK_FW_MULT"); int nb = 0;
      if (!(e && e[0] == '0') && a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_fwm, 256, 0) == 0 && nb > 0)
          K.fw_grid = nb * std::max(1, G.sms) * (mu ? std::max(1, atoi(mu)) : 1); }
    for (int c = 0; c < 4; c++) { int nb = 0;                // grouped experts: occupancy grid of each size class
        if (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_fwg[c], 256, 0) == 0 && nb > 0) K.fwg_grid[c] = nb * std::max(1, G.sms);
        else K.fwg_grid[c] = 2 * std::max(1, G.sms); }
    auto occ = [&](CUfunction f, int dflt) { int nb = 0; return (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0) == 0 && nb > 0 ? nb : dflt) * std::max(1, G.sms); };
    { int nb = 0; K.f3t_slots = (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_f3t, 512, 0) == 0 && nb > 0 ? nb : 1) * std::max(1, G.sms); }
    K.f3_grid = occ(K.f_f3m, 3); for (int c = 0; c < 4; c++) K.f3g_grid[c] = occ(K.f_f3g[c], 2);
    if (!K.ev_fork) { a.cuEventCreate(&K.ev_fork, 2 /* disable timing */); a.cuEventCreate(&K.ev_join, 2); }
    for (int c = 0; c < 3; c++) { int nb = 0;                // phase 1b kernels
        if (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, K.f_fwp[c], 256, 0) == 0 && nb > 0) K.fwp_grid[c] = nb * std::max(1, G.sms);
        else K.fwp_grid[c] = std::max(1, G.sms); }
    return true;
}

// after fm_gpu_setup (mode gpu, every matrix resident; experts in F1X4): small tensors and expert job templates
static bool ink_gpu_upload(InkModel& m) {
    GpuBackend& G = *m.gpu; InkGpu& K = *m.ig; const fm_ink_config& c = m.c; auto& o = K.allocs;
    for (auto& Ly : m.L) if (Ly.hd > 512) { set_err("ink GPU graph: head dim > 512"); return false; }
    if (c.hidden > 4096 || c.gate_rank > 128) { set_err("ink GPU graph: hidden > 4096 or gate rank > 128 (shared-memory kernels)"); return false; }
    for (auto& M : m.mats) if (M.get() != m.embed && !M->fvg) { set_err("ink GPU graph: matrix not resident: " + M->name); return false; }
    K.L.resize(c.n_layers);
    for (int i = 0; i < c.n_layers; i++) {
        const InkLayer& Ly = m.L[i]; InkGLayer& D = K.L[i];
#if defined(__APPLE__) && defined(FORMIC_METAL)
        const bool bf_small = false;
#else
        const bool bf_small = true;                         // sinks, router and dynamic conv projections as bf16 bits (below)
#endif
        bool ok = ink_upv(G, o, D.qscale, Ly.qscale) && ink_upv(G, o, D.relscale, Ly.relscale) && ink_upv(G, o, D.relproj, Ly.relproj)
                  && (bf_small || ink_upv(G, o, D.sink, Ly.sink)) && ink_up_ogate(m, G, o, D, Ly) && ink_upv(G, o, D.post_ln, Ly.post_ln)
                  && ink_upv(G, o, D.pa_conv, Ly.pa_conv) && ink_upv(G, o, D.pm_conv, Ly.pm_conv) && ink_upv(G, o, D.mlp_q, Ly.mlp_q)
                  && (bf_small || ink_upv(G, o, D.router, Ly.router)) && ink_upv(G, o, D.ebias, Ly.ebias) && ink_upv(G, o, D.attn_q, Ly.attn_q);
        if (Ly.sl) ok = ok && ink_upv(G, o, D.kconv, Ly.kconv) && ink_upv(G, o, D.vconv, Ly.vconv) && ink_upv(G, o, D.in_ln, Ly.in_ln);
        else ok = ok && ink_upv(G, o, D.kstat, Ly.kstat) && ink_upv(G, o, D.vstat, Ly.vstat) && (bf_small || (ink_upv(G, o, D.kwp, Ly.kwp) && ink_upv(G, o, D.vwp, Ly.vwp)))
                  && ink_upv(G, o, D.q_ln, Ly.q_ln) && ink_upv(G, o, D.k_ln, Ly.k_ln) && ink_upv(G, o, D.v_ln, Ly.v_ln);
        auto upbf = [&](CUdeviceptr& d, const std::vector<float>& v) {      // the values as their BF16 bits (exact, checked)
            std::vector<uint16_t> b(v.size());
            for (size_t k = 0; k < v.size(); k++) { uint32_t x; memcpy(&x, &v[k], 4); if (x & 0xffffu) { set_err("a gate or router value is not BF16-exact"); return false; } b[k] = (uint16_t)(x >> 16); }
            return ink_upv(G, o, d, b);
        };
#if defined(__APPLE__) && defined(FORMIC_METAL)
        if (Ly.loop && fmm_msgbf()) {                       // Metal FMM_MSGBF: the same values as their BF16 bits (exact, checked)
            auto upb = [&](CUdeviceptr& d, const std::vector<float>& v) {
                std::vector<uint16_t> b(v.size());
                for (size_t k = 0; k < v.size(); k++) { uint32_t x; memcpy(&x, &v[k], 4);
                    if (x & 0xffffu) { set_err("message gate value not BF16-exact (FORMIC_METAL_MSGBF=0 keeps f32)"); return false; } b[k] = (uint16_t)(x >> 16); }
                return ink_upv(G, o, d, b);
            };
            for (int u = 0; u < 4; u++) ok = ok && upb(D.mg[u][0], Ly.mg[u].down) && upb(D.mg[u][1], Ly.mg[u].forget) && upb(D.mg[u][2], Ly.mg[u].msg);
        } else
#endif
#if !(defined(__APPLE__) && defined(FORMIC_METAL))
        K.bfw = true;
        ok = ok && upbf(D.sink, Ly.sink) && upbf(D.router, Ly.router) && (Ly.sl || (upbf(D.kwp, Ly.kwp) && upbf(D.vwp, Ly.vwp)));
        if (Ly.loop) for (int u = 0; u < 4; u++) ok = ok && upbf(D.mg[u][0], Ly.mg[u].down) && upbf(D.mg[u][1], Ly.mg[u].forget) && upbf(D.mg[u][2], Ly.mg[u].msg);
#else
        if (Ly.loop) for (int u = 0; u < 4; u++) ok = ok && ink_upv(G, o, D.mg[u][0], Ly.mg[u].down) && ink_upv(G, o, D.mg[u][1], Ly.mg[u].forget) && ink_upv(G, o, D.mg[u][2], Ly.mg[u].msg);
#endif
        ok = ok && ink_galloc(G, o, D.cnt, (size_t)c.n_exp * 4) && G.check(G.api.cuMemsetD32(D.cnt, 0, c.n_exp), "zero");
        if (!ok) return false;
        // experts: all F1X4 (kernel fx) or all FV2 fully resident (kernel fk); FFMA, unsegmented
        auto is_fx = [](const FE8* M) { return M->fvg->fx && !M->fvg->tc && !M->fvg->fx8 && !M->fvg->fx3; };
        auto is_f3 = [](const FE8* M) { return M->fvg->fx && M->fvg->fx3; };
        auto is_fk = [&](const FE8* M) { return !M->fvg->fx && !M->fvg->f3 && !M->fvg->tc && (M->fvg->gpu_groups == M->m / 8 || (M->fvg->gpu_groups == 0 && (M->fvg->pinned || K.host_src.count(M)))) && !(M->fv->nseg > 1 && M->fvg->res); };
        int nf3 = 0; for (int e = 0; e < c.n_exp; e++) nf3 += is_f3(Ly.w13[e]) && is_f3(Ly.w2[e]);
        if (nf3 || K.f3_req) {                                 // F3 experts + (when they do not all fit) FV2 ones with the same K segments
            std::vector<FXJobHost> x13(c.n_exp), x2(c.n_exp); std::vector<FKJobHost> k13(c.n_exp), k2(c.n_exp); D.mode = 3; D.fk = false; D.nfv2 = c.n_exp - nf3;
            for (int e = 0; e < c.n_exp; e++) {
                const FE8* A = Ly.w13[e]; const FE8* B = Ly.w2[e];
                if (is_f3(A) && is_f3(B)) { x13[e] = fxjob(*A->fvg, *A, 0, c.hidden, 0, 2 * c.inter); x2[e] = fxjob(*B->fvg, *B, 0, c.inter, 0, c.hidden); }
                else {
                    if (A->fvg->fx || B->fvg->fx || A->fvg->gpu_groups != A->m / 8 || B->fvg->gpu_groups != B->m / 8) { set_err("ink GPU graph (F3): an expert is neither F3 nor resident FV2"); return false; }
                    k13[e] = fkjob(*A->fvg, *A, A->fvg->data, 0, A->m / 8, 0, c.hidden, 0, 2 * c.inter); k2[e] = fkjob(*B->fvg, *B, B->fvg->data, 0, B->m / 8, 0, c.inter, 0, c.hidden);
                    x13[e].nseg = k13[e].nseg; x2[e].nseg = k2[e].nseg; x13[e].sbk = k13[e].sbk; x2[e].sbk = k2[e].sbk; x13[e].m = 2 * c.inter; x2[e].m = c.hidden; x13[e].pad0 = x2[e].pad0 = 0;
                }
                if (K.seg13 <= 1 && x13[e].nseg > 1) K.seg13 = x13[e].nseg;
                if (K.seg2 <= 1 && x2[e].nseg > 1) K.seg2 = x2[e].nseg;
                if (x13[e].nseg != std::max(1, K.seg13) || x2[e].nseg != std::max(1, K.seg2)) { set_err("ink GPU graph (F3): the experts do not share the same K segments"); return false; }
            }
            if (!ink_upv(G, o, D.t13, x13) || !ink_upv(G, o, D.t2, x2) || (D.nfv2 && (!ink_upv(G, o, D.tk13, k13) || !ink_upv(G, o, D.tk2, k2)))) return false;
            continue;
        }
        bool allfx = true, allfk = true, eachok = true;
        for (int e = 0; e < c.n_exp; e++) {
            const bool x = is_fx(Ly.w13[e]) && is_fx(Ly.w2[e]), k = is_fk(Ly.w13[e]) && is_fk(Ly.w2[e]);
            allfx = allfx && x; allfk = allfk && k; eachok = eachok && (x || k);
        }
        if (!eachok) { set_err("ink GPU graph: each expert must be F1X4 (both matrices) or FV2 (resident or streamed), FFMA, unsegmented"); return false; }
        D.mode = allfx ? 0 : allfk ? 1 : 2; D.fk = D.mode == 1;
        auto src = [&](const FE8* M) { auto it = K.host_src.find(M); return it != K.host_src.end() ? (CUdeviceptr)it->second : M->fvg->pinned ? (CUdeviceptr)(uintptr_t)M->fvg->pinned : M->fvg->data; };
        std::vector<FXJobHost> x13(c.n_exp), x2(c.n_exp); std::vector<FKJobHost> k13(c.n_exp), k2(c.n_exp); std::vector<int32_t> kind(c.n_exp, 0);
        for (int e = 0; e < c.n_exp; e++) {
            const FE8* A = Ly.w13[e]; const FE8* B = Ly.w2[e];
            if (is_fx(A) && is_fx(B)) { x13[e] = fxjob(*A->fvg, *A, 0, c.hidden, 0, 2 * c.inter); x2[e] = fxjob(*B->fvg, *B, 0, c.inter, 0, c.hidden); }
            else { kind[e] = 1;   // a streamed expert (hybrid) is read by the kernel in page-locked host memory (unified addressing)
                   k13[e] = fkjob(*A->fvg, *A, src(A), 0, A->m / 8, 0, c.hidden, 0, 2 * c.inter); k2[e] = fkjob(*B->fvg, *B, src(B), 0, B->m / 8, 0, c.inter, 0, c.hidden);
                   for (FKJobHost* h : { &k13[e], &k2[e] }) { h->nseg = 1; h->res = 0; h->sbk = h->n / 8; } }
        }
        for (int e = 0; e < c.n_exp; e++) if (!kind[e]) { K.seg13 = std::max(K.seg13, x13[e].nseg); K.seg2 = std::max(K.seg2, x2[e].nseg); }
        if (D.mode == 0) { if (!ink_upv(G, o, D.t13, x13) || !ink_upv(G, o, D.t2, x2)) return false; }
        else if (D.mode == 1) { if (!ink_upv(G, o, D.t13, k13) || !ink_upv(G, o, D.t2, k2)) return false; }
        else if (!ink_upv(G, o, D.t13, x13) || !ink_upv(G, o, D.t2, x2) || !ink_upv(G, o, D.tk13, k13) || !ink_upv(G, o, D.tk2, k2) || !ink_upv(G, o, D.kind, kind)) return false;
    }
    if (!ink_upv(G, o, K.embed_norm, m.embed_norm) || !ink_upv(G, o, K.final_norm, m.final_norm) || !ink_upv(G, o, K.final_q, m.final_q) || !ink_upv(G, o, K.msg_q, m.msg_q)) return false;
    // grid of the pair launches: same unit split heuristic as gpu_launch_fx (results do not depend on it)
    auto grid = [&](int mrows, int& nu, int& upw, int& bpj) {
        nu = (mrows + 31) / 32; const uint64_t tot = (uint64_t)nu * c.top_k, target = (uint64_t)std::max(1, G.sms) * 4;
        upw = (int)std::max<uint64_t>(1, tot / (target * 8)); bpj = (nu + 8 * upw - 1) / (8 * upw);
    };
    auto gridseg = [&](int mrows, int nseg, int& nu, int& upw, int& bpj) {     // units = 32-row tiles x K-segments
        nu = (mrows + 31) / 32 * nseg; const uint64_t tot = (uint64_t)nu * c.top_k, target = (uint64_t)std::max(1, G.sms) * 4;
        upw = (int)std::max<uint64_t>(1, tot / (target * 8)); bpj = (nu + 8 * upw - 1) / (8 * upw);
    };
    gridseg(2 * c.inter, K.seg13, K.nu13, K.upw13, K.bpj13); gridseg(c.hidden, K.seg2, K.nu2, K.upw2, K.bpj2);
    K.sbpj13 = (K.nu13 + 7) / 8; K.sbpj2 = (K.nu2 + 7) / 8;
    // partial sums of the segmented linears (glin / gpu_launch_fx): sized now, a CUDA graph capture cannot grow it
    if (!gpu_ensure(G, G.dP, G.capP, (size_t)64 << 20)) { set_err(G.err); return false; }
    auto kgrid = [&](int mrows, int& nu, int& upw, int& bpj) {          // fk units: 4 groups of 8 rows (gpu_launch_fk)
        nu = (mrows / 8 + 3) / 4; const uint64_t tot = (uint64_t)nu * c.top_k, target = (uint64_t)std::max(1, G.sms) * 4;
        upw = (int)std::max<uint64_t>(1, tot / (target * 8)); bpj = (nu + 8 * upw - 1) / (8 * upw);
    };
    kgrid(2 * c.inter, K.knu13, K.kupw13, K.kbpj13); kgrid(c.hidden, K.knu2, K.kupw2, K.kbpj2);
    K.ready = true; return true;
}

static int ink_cap(const InkModel& m, const InkLayer& Ly, int max_ctx) { return Ly.sl ? std::min(max_ctx, m.c.window + m.c.chunk) : max_ctx; }

static thread_local int g_ink_alloc_tg = 0;          // W4: rows per pass of the next state allocation (0 = FORMIC_INK_CHUNK / 16)
static thread_local bool g_ink_alloc_paged = false;  // R1: the next state allocation takes its global KV from the pool
// R1: pages of the rows [0, end) of a paged state; new pages come from the pool (error if it is empty: never a silent truncation)
static bool ink_flex_ensure(InkModel& m, InkGState& g, int end);
static void ink_flex_trim(InkGState& g, int end);
static bool ink_pages_ensure(InkModel& m, InkState& S, int end) {
    if (S.g && S.g->flex) return ink_flex_ensure(m, *S.g, end);
    if (!S.g || !S.g->pool) return true;
    InkGState& g = *S.g; InkKVPool& P = *g.pool; const int need = (end + P.P - 1) >> P.psh, have = (int)g.pages.size();
    if (need <= have) return true;
    if (need - have > (int)P.free.size()) { set_err("KV pool full: " + std::to_string(need - have) + " page(s) needed, " + std::to_string(P.free.size()) + " free (" + std::to_string(P.npages) + " in the pool)"); return false; }
    for (int j = have; j < need; j++) { g.pages.push_back(P.free.back()); P.free.pop_back(); }
    GpuBackend& G = *m.gpu;
    if (!G.check(G.api.cuMemcpyHtoD(g.pt + (CUdeviceptr)((size_t)have * 4), g.pages.data() + have, (size_t)(need - have) * 4), "page table upload")) { set_err(G.err); return false; }
    return true;
}
// R1: give back the pages beyond the rows [0, end)
static void ink_pages_trim(InkState& S, int end) {
    if (S.g && S.g->flex) return ink_flex_trim(*S.g, end);
    if (!S.g || !S.g->pool) return;
    InkGState& g = *S.g; const int keep = (end + g.pool->P - 1) >> g.pool->psh;
    while ((int)g.pages.size() > keep) { g.pool->free.push_back(g.pages.back()); g.pages.pop_back(); }
}
static bool ink_gstate_alloc(InkModel& m, InkState& S) {
    GpuBackend& G = *m.gpu; const fm_ink_config& c = m.c; auto* g = new InkGState(); g->G = &G; S.g = g; auto& o = g->allocs;
    // tokens per pass (phase 5): FORMIC_INK_CHUNK, 16..min(64, chunk of the model: the sliding KV rings hold window + chunk)
    { const char* e = getenv("FORMIC_INK_CHUNK"); int tg = g_ink_alloc_tg > 0 ? g_ink_alloc_tg : (e ? atoi(e) : 16); g->tg = std::max(16, std::min(std::min(INK_TG, std::max(16, c.chunk)), tg)); }
    g->max_ctx = S.max_ctx; g->kv16 = S.kv16; const int TG = g->tg, H = c.hidden, NA = (int)m.apps.size(), Km1 = std::max(1, c.conv_k - 1);
    int maxQD = 0, maxKD = 0, maxnh = 0, maxnkv = 0, maxcap = 0;
    for (auto& Ly : m.L) { maxQD = std::max(maxQD, Ly.nh * Ly.hd); maxKD = std::max(maxKD, Ly.nkv * Ly.hd); maxnh = std::max(maxnh, Ly.nh); maxnkv = std::max(maxnkv, Ly.nkv); }
    const size_t b0 = g_ink_galloc_bytes; struct BytesAt { InkGState* g; size_t b0; ~BytesAt() { g->dev_bytes = g_ink_galloc_bytes - b0; } } bytes_at{ g, b0 };
    const bool want = g_ink_alloc_paged || S.want_paged;
    InkKVPool* pool = (want && m.ig && m.ig->pool) ? m.ig->pool : nullptr;
    if (want && !pool) { set_err("paged state: no KV pool (fm_ink_kv_pool first)"); return false; }
    if (pool) { g->pool = pool; if (!ink_galloc(G, o, g->pt, (size_t)((S.max_ctx + pool->P - 1) >> pool->psh) * 4)) return false; }
    g->kv8 = m.ig && m.ig->kv8 && !pool && S.kv16; g->flex = g->kv8 && m.ig->flex && m.ig->ad; int nf = 0;
    if (g->flex) {
        g->ad = m.ig->ad; for (auto& ap : m.apps) g->nfull += m.L[ap.layer].sl ? 0 : 1; g->npt = (S.max_ctx + 2975) / 2976; g->ftab_h.assign((size_t)2 * g->nfull * g->npt, 0);
        if (!ink_galloc(G, o, g->ftab, g->ftab_h.size() * 8)) return false;
    }
    for (int a = 0; a < NA; a++) {
        const InkLayer& Ly = m.L[m.apps[a].layer]; const int KD = Ly.nkv * Ly.hd; const int cap = ink_cap(m, Ly, S.max_ctx); maxcap = std::max(maxcap, cap);
        CUdeviceptr p;
        if (g->flex && !Ly.sl) { for (auto* v : { &g->kc, &g->vc }) v->push_back(g->ftab + (CUdeviceptr)((size_t)(nf++) * g->npt * 8)); }      // tables of the pages
        else
        if (pool && !Ly.sl) { g->kc.push_back(pool->k[a]); g->vc.push_back(pool->v[a]); }       // global KV: rows of the pool's pages
        else
        for (auto* v : { &g->kc, &g->vc }) { const size_t nb = g->kv8 ? (size_t)((cap + 31) / 32) * 33792 : (size_t)((cap + 31) & ~31) * KD * (S.kv16 ? 2 : 4); if (!ink_galloc(G, o, p, nb) || !G.check(G.api.cuMemsetD32(p, 0, nb / 4), "zero")) return false; v->push_back(p); }
        for (auto* v : { &g->kh, &g->vh }) { if (!ink_galloc(G, o, p, (size_t)Km1 * KD * 4)) return false; v->push_back(p); }
        for (auto* v : { &g->pah, &g->pmh }) { if (!ink_galloc(G, o, p, (size_t)Km1 * H * 4)) return false; v->push_back(p); }
        if (!ink_galloc(G, o, p, (size_t)TG * H * 4)) return false; g->hb.push_back(p);
    }
    if (m.ig && m.ig->ag) maxcap = 128;                    // attention by groups of heads: no scratch per key
    g->maxk = maxcap; g->nbmax = (maxcap + 127) / 128;
    { int maxhd = 0; for (auto& Ly : m.L) maxhd = std::max(maxhd, Ly.hd);
      if (!ink_galloc(G, o, g->apart, (size_t)TG * maxnh * g->nbmax * maxhd * 4)) return false; }
    const size_t th = (size_t)TG * H * 4, npair = (size_t)TG * c.top_k;
    bool ok = ink_galloc(G, o, g->pos, 4) && ink_galloc(G, o, g->arg, 4) && ink_galloc(G, o, g->sbuf, 16 + (size_t)INK_SCAP * 8) && ink_galloc(G, o, g->X0, th) && ink_galloc(G, o, g->bar_tmp, th * 8) && ink_galloc(G, o, g->msg_tmp, th * 2 + (size_t)TG * c.gate_rank * 4)
        && ink_galloc(G, o, g->scores, (size_t)TG * maxnh * g->maxk * 4) && ink_galloc(G, o, g->logits, (size_t)TG * m.unembed->m * 4)
        && ink_galloc(G, o, g->logit_out, (size_t)TG * c.vocab_out * 4);
    for (int k = 0; k < 3 && ok; k++) ok = ink_galloc(G, o, g->x[k], th) && ink_galloc(G, o, g->gm[k], th);
    for (int k = 0; k < 4 && ok; k++) ok = ink_galloc(G, o, g->msg[k], th);
    ok = ok && ink_galloc(G, o, g->qin, th) && ink_galloc(G, o, g->kin, th) && ink_galloc(G, o, g->vin, th) && ink_galloc(G, o, g->Q, (size_t)TG * maxQD * 4)
        && ink_galloc(G, o, g->Kp, (size_t)TG * maxKD * 4) && ink_galloc(G, o, g->Vp, (size_t)TG * maxKD * 4) && ink_galloc(G, o, g->RS, (size_t)TG * maxnh * c.d_rel * 4)
        && ink_galloc(G, o, g->Gt, (size_t)TG * maxQD * 4) && ink_galloc(G, o, g->SK, (size_t)TG * maxnh * 4)
        && ink_galloc(G, o, g->DK, (size_t)TG * maxnkv * c.conv_k * 4) && ink_galloc(G, o, g->DV, (size_t)TG * maxnkv * c.conv_k * 4)
        && ink_galloc(G, o, g->core, (size_t)TG * maxQD * 4) && ink_galloc(G, o, g->at, th)
        && ink_galloc(G, o, g->res, th) && ink_galloc(G, o, g->mi, th) && ink_galloc(G, o, g->gmi, th) && ink_galloc(G, o, g->xn, th) && ink_galloc(G, o, g->mo, th)
        && ink_galloc(G, o, g->lg, (size_t)TG * c.n_exp * 4) && ink_galloc(G, o, g->sel, npair * 4) && ink_galloc(G, o, g->wt, npair * 4) && ink_galloc(G, o, g->ord, npair * 4)
        && ink_galloc(G, o, g->gu, npair * 2 * c.inter * 4) && ink_galloc(G, o, g->act, npair * c.inter * 4) && ink_galloc(G, o, g->dn, npair * H * 4)
        && ink_galloc(G, o, g->j13, npair * std::max(sizeof(FXJobHost), sizeof(FKJobHost))) && ink_galloc(G, o, g->j2, npair * std::max(sizeof(FXJobHost), sizeof(FKJobHost)))
        && ink_galloc(G, o, g->fx, th) && ink_galloc(G, o, g->fxn, th)
        && ink_galloc(G, o, g->jk13, npair * sizeof(FKJobHost)) && ink_galloc(G, o, g->jk2, npair * sizeof(FKJobHost)) && ink_galloc(G, o, g->mcnt, 8)
        && ink_galloc(G, o, g->pP, npair * (size_t)std::max(m.ig->seg13 * 2 * c.inter, m.ig->seg2 * H) * 4);
    {   const size_t slots = 2 * npair, segm = (size_t)std::max(1, std::max(m.ig->seg13, m.ig->seg2));   // ink_group.inc
        ok = ok && ink_galloc(G, o, g->gt, sizeof(GrpTH)) && ink_galloc(G, o, g->gstat, 16) && ink_galloc(G, o, g->xg, slots * H * 4)
             && ink_galloc(G, o, g->xa, slots * c.inter * 4) && ink_galloc(G, o, g->pg13, slots * segm * 2 * c.inter * 4)
             && ink_galloc(G, o, g->pg2, slots * segm * H * 4) && ink_galloc(G, o, g->yg13, slots * 2 * c.inter * 4) && ink_galloc(G, o, g->yg2, slots * H * 4);
        if (ok) for (CUdeviceptr q : { g->gstat, g->xg, g->xa }) ok = G.check(G.api.cuMemsetD32(q, 0, q == g->gstat ? 4 : (q == g->xg ? slots * H : slots * c.inter)), "zero"); }
    // speculative verification: one log block per (application, convolution), commit table, T-row argmax / sampling outputs
    ok = ok && ink_galloc(G, o, g->argv, (size_t)TG * 4) && ink_galloc(G, o, g->sbufv, (size_t)TG * (16 + (size_t)INK_SCAP * 8));
    {   const size_t nl = (size_t)std::max(1, c.loop_end - c.loop_start), msgs = th * 2 + (size_t)TG * c.gate_rank * 4;
        ok = ok && ink_galloc(G, o, g->msg_tmp3, 3 * msgs) && ink_galloc(G, o, g->msgall, nl * 4 * th) && ink_galloc(G, o, g->bar_tmp_m, nl * th * 8)
             && ink_galloc(G, o, g->mxp, (size_t)TG * maxnh * ((maxcap + 1023) / 1024) * 4); }
    if (ok && c.conv_k > 1) {
        std::vector<HcEH> tab; const size_t rows = (size_t)(c.conv_k - 1) + TG;
        for (int a = 0; a < NA && ok; a++) {
            const InkLayer& Ly = m.L[m.apps[a].layer]; const int KD = Ly.nkv * Ly.hd; CUdeviceptr p;
            ok = ink_galloc(G, o, p, rows * KD * 4); g->lkh.push_back(p); tab.push_back({ g->kh[a], p, KD, 0 });
            ok = ok && ink_galloc(G, o, p, rows * KD * 4); g->lvh.push_back(p); tab.push_back({ g->vh[a], p, KD, 0 });
            ok = ok && ink_galloc(G, o, p, rows * H * 4); g->lpah.push_back(p); tab.push_back({ g->pah[a], p, H, 0 });
            ok = ok && ink_galloc(G, o, p, rows * H * 4); g->lpmh.push_back(p); tab.push_back({ g->pmh[a], p, H, 0 });
        }
        ok = ok && ink_upv(G, o, g->ctab, tab); g->nct = (int)tab.size();
    }
    return ok;
}
static bool ink_gstate_zero(InkModel& m, InkState& S) {          // histories to zero (caches are written before they are read)
    InkGState& g = *S.g; GpuBackend& G = *m.gpu; const fm_ink_config& c = m.c; const int Km1 = std::max(1, c.conv_k - 1);
    for (size_t a = 0; a < m.apps.size(); a++) {
        const InkLayer& Ly = m.L[m.apps[a].layer]; const size_t KD = (size_t)Ly.nkv * Ly.hd;
        if (!G.check(G.api.cuMemsetD32(g.kh[a], 0, Km1 * KD), "zero") || !G.check(G.api.cuMemsetD32(g.vh[a], 0, Km1 * KD), "zero")
            || !G.check(G.api.cuMemsetD32(g.pah[a], 0, (size_t)Km1 * c.hidden), "zero") || !G.check(G.api.cuMemsetD32(g.pmh[a], 0, (size_t)Km1 * c.hidden), "zero")) { set_err(G.err); return false; }
    }
    return true;
}

// W4 continuous batching: during a batch pass, the pass rows are split in segments, one per sequence (its state, its rows). The
// state-free kernels (norms, messages, products, MoE, head) run once over all rows (the weights are read once for every
// sequence); the kernels that read or write a state (queries' position, K / V conv + ring store, attention, the two short convs)
// are the SAME kernels launched once per segment, with that segment's state buffers and row offsets: identical arithmetic per
// row, hence the batch identity (criterion B1, tools/batch_test.py). nullptr = the single-sequence pass (unchanged).
struct InkSeg { InkState* S; int r0, n; };
static thread_local const std::vector<InkSeg>* g_ink_segs = nullptr;
// a short conv (post-attention: mlp = false, history pah; post-MLP: mlp = true, history pmh): one launch, or one per segment
static bool ink_pconv_segs(InkModel& m, const PConvPH& p, const std::vector<InkSeg>* segs, int a, bool mlp) {
    GpuBackend& G = *m.gpu; InkGpu& K = *m.ig; const int H = m.c.hidden;
    if (!segs) { PConvPH q0 = p; return ink_launch(G, K.f_pconv, (H + 255) / 256, 1, 256, &q0); }
    for (const InkSeg& sg : *segs) {
        const CUdeviceptr o = (CUdeviceptr)((size_t)sg.r0 * H * 4); PConvPH q = p;
        q.x = p.x + o; q.hist = mlp ? sg.S->g->pmh[a] : sg.S->g->pah[a]; q.T = sg.n;
        q.log = p.log ? (mlp ? sg.S->g->lpmh[a] : sg.S->g->lpah[a]) : 0;       // R1: each sequence's log (batched verification)
        if (p.h) q.h = p.h + o;
        if (p.res) q.res = p.res + o;
        q.out = p.out + o;
        if (!ink_launch(G, K.f_pconv, (H + 255) / 256, 1, 256, &q)) return false;
    }
    return true;
}

// one layer application on the device (mirror of ink_layer)
// attention of T tokens by groups of heads: launches of up to 2 tokens; segments of the positions that depend on the bucket only
// (a sliding layer always reads the same number of keys: its segments keep one size, else a long conversation leaves them to a few warps)
static bool ink_attng(InkGpu& K, GpuBackend& G, const AttnPH& p, int T, int bk) {
    const int end = 1024 << (bk - 3), segk = p.sl ? K.ag_segk : std::max(64, end / 64), span = p.sl ? std::min(end, p.window + 4) : end, nb = std::min(20, (span + 4 * segk - 1) / (4 * segk) + 1);
    for (int t = 0; t < T; t += 2) {
        const int n = std::min(2, T - t); AttnGPH q{ p, K.ag_part, K.ag_cnt, t, n, segk };
        InkPScope ps(G, p.sl ? "ink_ag_sliding" : "ink_ag_full");
        if (!ink_launch(G, (p.kv16 == 2 ? K.f_agq : K.f_ag)[n - 1], (unsigned)p.nkv, (unsigned)nb, 128, &q)) return false;
    }
    return true;
}
// ---- ink_vec: what the next launch finishes (the experts of the previous layer or the attention of this one), then what it prepares
struct InkPend { int from = 0; RedCombPH r{}; CUdeviceptr oP = 0, cw = 0, hist = 0, log = 0, base = 0, out = 0; int oseg = 0, bound = 0; };
static bool ink_vec(InkModel& m, InkGState& g, int T, InkPend& f, const std::vector<CUdeviceptr>& st, CUdeviceptr part, CUdeviceptr Q, int nq, int nio, const CUdeviceptr* ln, const CUdeviceptr* y,
                    const InkGLayer* gD = nullptr, int g0 = 0, int gates = 0, const CUdeviceptr* msg = nullptr, const InkGLayer* route = nullptr, CUdeviceptr hid = 0) {
    GpuBackend& G = *m.gpu; InkGpu& K = *m.ig; const fm_ink_config& c = m.c; VecPH p{};
    p.T = T; p.H = c.hidden; p.W = K.vec_W; p.flow = c.bf16_flow; p.eps = c.eps; p.sc = (float)(1.0 / sqrt((double)c.hidden)); p.cnt = K.vec_cnt; p.px = K.vec_px; p.err = G.dErr;
    p.from = f.from; p.r = f.r; p.oP = f.oP; p.oseg = f.oseg; p.cw = f.cw; p.hist = f.hist; p.log = f.log; p.base = f.base; p.out = f.out; p.bound = f.bound; p.dv = (float)sqrt((double)(c.conv_k + 1));
    p.ns = (int)st.size(); for (int k = 0; k < p.ns; k++) p.st[k] = st[k]; p.part = part; p.Q = Q; p.nq = nq; p.nio = nio; p.gates = gates;
    for (int k = 0; k < nio; k++) { p.ln[k] = ln[k]; p.y[k] = y[k]; }
    for (int k = 0; k < gates; k++) { p.m[k] = msg[g0 + k]; p.dn[k] = gD->mg[g0 + k][0]; p.fg[k] = gD->mg[g0 + k][1]; p.mg[k] = gD->mg[g0 + k][2]; }
    if (route) { p.route = 1; p.Rt = route->router; p.tp = TopPH{ g.lg, route->ebias, c.n_exp, c.top_k, c.route_scale, g.sel, g.wt, g.ord, route->cnt };
        if (hid) { p.hcn = 1; p.hc = HcPH{ g.sel, hid, K.hc_x, K.hc_slots, K.hc_plan, K.hc_mem, K.hc_slotb, K.hc_n, T * c.top_k }; } }
    f = InkPend{}; return ink_launch(G, K.f_vec, (unsigned)K.vec_nb, 1, 512, &p);
}
static bool ink_glayer(InkModel& m, InkGState& g, int a, int i, CUdeviceptr h, const std::vector<CUdeviceptr>& bs, const CUdeviceptr* msg, int T, CUdeviceptr out, bool spec, InkPend* vp = nullptr) {
    GpuBackend& G = *m.gpu; InkGpu& K = *m.ig; const fm_ink_config& c = m.c; const InkLayer& Ly = m.L[i]; const InkGLayer& D = K.L[i];
    const int H = c.hidden, KK = c.top_k, flow = c.bf16_flow; const bool boundary = i % c.block == 0, shared = Ly.sl && !msg;
    const float bsc = (float)(1.0 / sqrt((double)H));
    const int fb = ink_fast_bits();
    const std::vector<InkSeg>* segs = g_ink_segs;
    const bool fMSG3 = fb & 1, fROUTE = (fb & 4) && !K.bfw && c.n_exp <= 512 && KK <= 64, fBARN = (fb & 8) && H <= 3072, fPCF = (fb & 16) && !segs, fATTN = fb & 32;
    // A4 / A5a: block residual + norm (w, y: per query; y[0] = 0 -> raw outputs outs[]); conv: post-attention conv first (T = 1)
    auto barn = [&](const std::vector<CUdeviceptr>& st, CUdeviceptr part, CUdeviceptr Q, int nq, const CUdeviceptr* outs, const CUdeviceptr* w, const CUdeviceptr* y, bool conv) {
        BarNPH q{}; BarPH& p = q.b; p.ns = (int)st.size(); for (int k = 0; k < p.ns; k++) p.st[k] = st[k];
        p.part = part; p.Q = Q; p.nq = nq; for (int k = 0; k < nq; k++) { p.out[k] = outs ? outs[k] : 0; q.w[k] = w ? w[k] : 0; q.y[k] = y ? y[k] : 0; }
        p.H = H; p.sc = bsc; p.tmp = g.bar_tmp; q.eps = c.eps; q.flow = flow;
        if (conv) { q.cx = g.at; q.cw = D.pa_conv; q.chist = g.pah[a]; q.K = c.conv_k; q.boundary = boundary ? 1 : 0; q.dv = (float)sqrt((double)(c.conv_k + 1)); q.ch = h; q.cres = part; }
        return ink_launch(G, K.f_barn, T, 1, 1024, &q);
    };
    auto msgk3 = [&](int n, const int* us, const CUdeviceptr* hx, const CUdeviceptr* mm, const CUdeviceptr* dst) {      // A1
        MsgP3H q{}; const size_t msgs = (size_t)g.tg * 2 * H * 4 + (size_t)g.tg * c.gate_rank * 4;
        for (int k = 0; k < n; k++) { const CUdeviceptr tb = g.msg_tmp3 + (CUdeviceptr)(k * msgs);
            q.g[k] = MsgPH{ hx[k], mm[k], dst[k], D.mg[us[k]][0], D.mg[us[k]][1], D.mg[us[k]][2], H, c.gate_rank, c.eps, flow, tb, tb + (CUdeviceptr)((size_t)g.tg * 2 * H * 4) }; }
        void* args[] = { &q };
        const unsigned gy[3] = { 2u, (unsigned)((c.gate_rank + 7) / 8), (unsigned)((H + 127) / 128) };
        for (int s = 0; s < 3; s++) {
            if (ink_skip(ink_fname(K.f_msg3[s]))) continue;
            InkPScope ps(G, ink_fname(K.f_msg3[s])); for (int rp = ink_dup(ink_fname(K.f_msg3[s])) ? 0 : 1; rp < 2; rp++)
            if (!G.check(G.launch(K.f_msg3[s], (unsigned)T, gy[s], (unsigned)n, 256, 1, 1, 0, G.s_comp, args), "ink msg3")) { set_err(G.err); return false; }
            G.n_launch++;
        }
        return true;
    };
    auto bar = [&](const std::vector<CUdeviceptr>& st, CUdeviceptr part, CUdeviceptr Q, int nq, const CUdeviceptr* outs) {
        BarPH p{}; p.ns = (int)st.size(); for (int k = 0; k < p.ns; k++) p.st[k] = st[k];
        p.part = part; p.Q = Q; p.nq = nq; for (int k = 0; k < nq; k++) p.out[k] = outs[k]; p.H = H; p.sc = bsc; p.tmp = g.bar_tmp;
        return ink_launch(G, K.f_bar, T, 1, 1024, &p);
    };
    auto msgk = [&](int u, CUdeviceptr hx, CUdeviceptr mm, CUdeviceptr dst) {
        MsgPH p{ hx, mm, dst, D.mg[u][0], D.mg[u][1], D.mg[u][2], H, c.gate_rank, c.eps, flow, g.msg_tmp, g.msg_tmp + (CUdeviceptr)((size_t)g.tg * 2 * H * 4) };
        return ink_launch(G, K.f_msg, T, 2, 256, &p) && ink_launch(G, K.f_msg_b, T, (c.gate_rank + 7) / 8, 256, &p) && ink_launch(G, K.f_msg_c, T, (H + 127) / 128, 256, &p);
    };
    auto dense = [&](CUdeviceptr W, int bf, int rows, int n, CUdeviceptr X, CUdeviceptr Y, int round) {
        DensePH p{ W, bf, rows, n, X, n, T, Y, rows, round, flow };
        return ink_launch(G, K.f_dense, (rows * T + 7) / 8, 1, 256, &p);
    };
    const bool par = (ink_fast_bits() & 128) != 0 && K.ev_fork && K.ev_join && G.s_side;   // phases 2-3: parallel branches
    auto dense2 = [&](CUdeviceptr W1, int bf1, int rows1, CUdeviceptr X1, CUdeviceptr Y1, CUdeviceptr W2, int bf2, int rows2, CUdeviceptr X2, CUdeviceptr Y2, bool side = false) {
        DenseP2H p{ { W1, bf1, rows1, H, X1, H, T, Y1, rows1, 1, flow }, { W2, bf2, rows2, H, X2, H, T, Y2, rows2, 1, flow } };
        if (side) return ink_launch_side(G, K.f_dense2, ((rows1 + rows2) * T + 7) / 8, 1, 256, &p);
        return ink_launch(G, K.f_dense2, ((rows1 + rows2) * T + 7) / 8, 1, 256, &p);
    };
    // attention inputs
    const CUdeviceptr qin = g.qin, kin = shared ? g.qin : g.kin, vin = shared ? g.qin : g.vin;
    if (vp && i > 0) {
        const CUdeviceptr ln[3] = { Ly.sl ? D.in_ln : D.q_ln, Ly.sl ? D.in_ln : D.k_ln, Ly.sl ? D.in_ln : D.v_ln }, y[3] = { qin, kin, vin };
        if (!ink_vec(m, g, T, *vp, bs, h, D.attn_q, Ly.sl ? 1 : 3, shared ? 1 : 3, ln, y, &D, 0, msg ? 3 : 0, msg)) return false;
    } else if (Ly.sl) {
        CUdeviceptr x = h;
        if (!msg && fBARN && i > 0) { if (!barn(bs, h, D.attn_q, 1, nullptr, &D.in_ln, &qin, false)) return false; }
        else {
        if (i > 0) { if (!bar(bs, h, D.attn_q, 1, &g.x[0])) return false; x = g.x[0]; }
        RmsPH r{}; r.H = H; r.eps = c.eps; r.flow = flow; int nio = 1;
        if (!msg) { r.x[0] = x; r.w[0] = D.in_ln; r.y[0] = qin; }
        else {
            if (fMSG3) { const int us[3] = { 0, 1, 2 }; const CUdeviceptr hx[3] = { x, x, x }; if (!msgk3(3, us, hx, msg, g.gm)) return false; }
            else for (int u = 0; u < 3; u++) if (!msgk(u, x, msg[u], g.gm[u])) return false;
            const CUdeviceptr dst[3] = { qin, kin, vin }; nio = 3;
            for (int u = 0; u < 3; u++) { r.x[u] = g.gm[u]; r.w[u] = D.in_ln; r.y[u] = dst[u]; }
        }
        if (!ink_launch(G, K.f_rmsr, T, nio, 256, &r)) return false;
        }
    } else {
        CUdeviceptr xs[3] = { h, h, h };
        const CUdeviceptr ln[3] = { D.q_ln, D.k_ln, D.v_ln }, dst[3] = { qin, kin, vin };
        if (!msg && fBARN && i > 0) { if (!barn(bs, h, D.attn_q, 3, nullptr, ln, dst, false)) return false; }
        else {
        if (i > 0) { if (!bar(bs, h, D.attn_q, 3, g.x)) return false; xs[0] = g.x[0]; xs[1] = g.x[1]; xs[2] = g.x[2]; }
        if (msg && fMSG3) { const int us[3] = { 0, 1, 2 }; const CUdeviceptr hx[3] = { xs[0], xs[1], xs[2] }; if (!msgk3(3, us, hx, msg, g.gm)) return false; for (int u = 0; u < 3; u++) xs[u] = g.gm[u]; }
        else if (msg) for (int u = 0; u < 3; u++) { if (!msgk(u, xs[u], msg[u], g.gm[u])) return false; xs[u] = g.gm[u]; }
        RmsPH r{}; r.H = H; r.eps = c.eps; r.flow = flow;
        for (int u = 0; u < 3; u++) { r.x[u] = xs[u]; r.w[u] = ln[u]; r.y[u] = dst[u]; }
        if (!ink_launch(G, K.f_rmsr, T, 3, 256, &r)) return false;
        }
    }
    // attention
    const int nh = Ly.nh, nkv = Ly.nkv, hd = Ly.hd, QD = nh * hd, KD = nkv * hd, Kc = c.conv_k, cap = ink_cap(m, Ly, g.max_ctx);
    DJ jobs[4] = { { Ly.q, qin, H, g.Q, QD }, { Ly.k, kin, H, g.Kp, KD }, { Ly.v, vin, H, g.Vp, KD }, { Ly.rel, qin, H, g.RS, nh * c.d_rel } };
    // the output gate, the sinks and the dynamic conv weights read the same inputs as q / k / v / rel and write other buffers:
    // with FORMIC_INK_PAR they run on the side stream while glin runs (same kernels, same values)
    // output gate + sinks (ink_dense2; on Metal with the compact view: ink_dense2c, same values)
    auto ogate2 = [&](bool side) {
#if defined(__APPLE__) && defined(FORMIC_METAL)
        if (D.og_sm) {
            DenseP2XH p{ { 0, 1, QD, H, qin, H, T, g.Gt, QD, 1, flow }, { D.sink, 0, nh, H, qin, H, T, g.SK, nh, 1, flow }, { D.og_sm, D.og_nb, D.og_em, D.og_eo, D.og_es } };
            const unsigned nb = (unsigned)(((QD + nh) * T + 7) / 8);
            return side ? ink_launch_side(G, K.f_dense2c, nb, 1, 256, &p) : ink_launch(G, K.f_dense2c, nb, 1, 256, &p);
        }
#endif
        if (K.g8 && D.og8 && !(K.g8 == 2 && !K.f3_table)) {
            Gate8PH p{ D.og8, D.og8s, QD, H, qin, H, T, g.Gt, QD, flow, { D.sink, K.bfw ? 1 : 0, nh, H, qin, H, T, g.SK, nh, 1, flow } }; const unsigned nb = (unsigned)((QD * ((T + 3) / 4) + nh * T + 7) / 8);
            return side ? ink_launch_side(G, K.f_gate8, nb, 1, 256, &p) : ink_launch(G, K.f_gate8, nb, 1, 256, &p);
        }
        return dense2(D.ogate, 1, QD, qin, g.Gt, D.sink, K.bfw ? 1 : 0, nh, qin, g.SK, side);
    };
    if (par && !ink_fork(G, K.ev_fork)) return false;
    if (par) {
        if (!ogate2(true)) return false;
        if (!Ly.sl && !dense2(D.kwp, K.bfw ? 1 : 0, nkv * Kc, kin, g.DK, D.vwp, K.bfw ? 1 : 0, nkv * Kc, vin, g.DV, true)) return false;
    }
    { InkPScope ps(G, Ly.sl ? "lin_qkvr_sliding" : "lin_qkvr_full"); if (!ink_skip("lin_qkvr")) if ((ink_dup("lin_qkvr") && !glin(m, jobs, 4, T)) || !glin(m, jobs, 4, T)) { set_err(G.err); return false; } }
    if (par) { if (!ink_join(G, K.ev_join)) return false; }
    else {
    if (!ogate2(false)) return false;
    if (!Ly.sl && !dense2(D.kwp, K.bfw ? 1 : 0, nkv * Kc, kin, g.DK, D.vwp, K.bfw ? 1 : 0, nkv * Kc, vin, g.DV)) return false;
    }
    // queries / relative states and the K / V conv + cache write are independent: with FORMIC_INK_PAR, kv on the side stream
    if (par && !ink_fork(G, K.ev_fork)) return false;
    { QrelPH p{ g.Q, D.qscale, g.RS, D.relscale, nh, hd, c.d_rel, c.qk_clip, c.rel_clip, Ly.sl ? 0 : 1, c.log_alpha, c.log_floor, g.pos, flow };
      if (!segs) { if (!ink_launch(G, K.f_qrel, T, 2 * nh, 128, &p)) return false; }
      else for (const InkSeg& sg : *segs) {
          QrelPH q = p; q.Q = g.Q + (CUdeviceptr)((size_t)sg.r0 * QD * 4); q.RS = g.RS + (CUdeviceptr)((size_t)sg.r0 * nh * c.d_rel * 4); q.pos = sg.S->g->pos;
          if (!ink_launch(G, K.f_qrel, sg.n, 2 * nh, 128, &q)) return false;
      } }
    { KVPH p{ g.Kp, g.Vp, Ly.sl ? D.kconv : D.kstat, Ly.sl ? D.vconv : D.vstat, g.DK, g.DV, g.kh[a], g.vh[a], g.kc[a], g.vc[a], KD, hd, Kc, Ly.sl ? 0 : 1, nkv,
               cap, T, (float)sqrt((double)(Ly.sl ? Kc + 1 : 2 * Kc + 1)), c.qk_clip, c.eps, g.pos, flow, g.kv16 ? 1 : 0, spec && Kc > 1 ? g.lkh[a] : 0, spec && Kc > 1 ? g.lvh[a] : 0,
               g.flex && !Ly.sl ? (CUdeviceptr)1 : (g.pool && !Ly.sl) ? g.pt : 0, g.pool ? g.pool->psh : 0 };
      const CUfunction fkv = g.kv8 ? K.f_kvq : K.f_kv;
      if (!segs) { if (par ? !ink_launch_side(G, fkv, nkv, 1, hd, &p) : !ink_launch(G, fkv, nkv, 1, hd, &p)) return false; }
      else for (const InkSeg& sg : *segs) {
          const InkGState& sgg = *sg.S->g; KVPH q = p; const size_t r0 = (size_t)sg.r0;
          q.Kp = g.Kp + (CUdeviceptr)(r0 * KD * 4); q.Vp = g.Vp + (CUdeviceptr)(r0 * KD * 4);
          q.DK = g.DK + (CUdeviceptr)(r0 * nkv * Kc * 4); q.DV = g.DV + (CUdeviceptr)(r0 * nkv * Kc * 4);
          q.kh = sgg.kh[a]; q.vh = sgg.vh[a]; q.kc = sgg.kc[a]; q.vc = sgg.vc[a]; q.cap = ink_cap(m, Ly, sgg.max_ctx); q.T = sg.n; q.pos = sgg.pos;
          q.klog = spec && Kc > 1 ? sgg.lkh[a] : 0; q.vlog = spec && Kc > 1 ? sgg.lvh[a] : 0;   // R1: logs of each sequence (batched verification)
          q.pt = (sgg.pool && !Ly.sl) ? sgg.pt : 0; q.psh = sgg.pool ? sgg.pool->psh : 0;
          if (par ? !ink_launch_side(G, K.f_kv, nkv, 1, hd, &q) : !ink_launch(G, K.f_kv, nkv, 1, hd, &q)) return false;
      } }
    if (par && !ink_join(G, K.ev_join)) return false;
    if (segs) {                                           // W4: one launch of the attention kernel per sequence
        for (const InkSeg& sg : *segs) {
            const InkGState& sgg = *sg.S->g; const size_t r0 = (size_t)sg.r0; const int scap = ink_cap(m, Ly, sgg.max_ctx);
            AttnPH q{ g.Q + (CUdeviceptr)(r0 * QD * 4), g.RS + (CUdeviceptr)(r0 * nh * c.d_rel * 4), g.SK + (CUdeviceptr)(r0 * nh * 4), g.Gt + (CUdeviceptr)(r0 * QD * 4),
                      sgg.kc[a], sgg.vc[a], D.relproj, Ly.E, c.d_rel, nh, nkv, hd, scap, c.window, Ly.sl ? 1 : 0, g.maxk, sgg.pos,
                      (float)(1.0 / sqrt((double)hd)), g.scores + (CUdeviceptr)(r0 * nh * g.maxk * 4), g.core + (CUdeviceptr)(r0 * QD * 4), flow,
                      g.apart + (CUdeviceptr)(r0 * nh * g.nbmax * hd * 4), g.nbmax, g.kv16 ? 1 : 0,
                      (sgg.pool && !Ly.sl) ? sgg.pt : 0, sgg.pool ? sgg.pool->psh : 0 };
            const int bk = ink_attn_bucket(sg.S->pos + sg.n);
            if (K.ag && bk >= 3) { if (!ink_attng(K, G, q, sg.n, bk)) return false; }
            else if (!fATTN || hd % 8 || KD % 8 || bk == 2) { if (!ink_launch(G, K.f_attn, sg.n * nh, 1, 512, &q)) return false; }
            else { const unsigned thr = bk == 0 || (Ly.sl && c.window <= 512) ? 512 : 1024; if (!ink_launch(G, K.f_attn_v, sg.n * nh, 1, thr, &q)) return false; }
        }
    } else
    { AttnPH p{ g.Q, g.RS, g.SK, g.Gt, g.kc[a], g.vc[a], D.relproj, Ly.E, c.d_rel, nh, nkv, hd, cap, c.window, Ly.sl ? 1 : 0, g.maxk, g.pos,
                (float)(1.0 / sqrt((double)hd)), g.scores, g.core, flow, g.apart, g.nbmax, g.kv8 ? 2 : g.kv16 ? 1 : 0,
                g.flex && !Ly.sl ? (CUdeviceptr)1 : (g.pool && !Ly.sl) ? g.pt : 0, g.pool ? g.pool->psh : 0 };
      const int bk = ink_attn_bucket(g.cur_end);
      if (K.ag && bk >= 3) { if (!ink_attng(K, G, p, T, bk)) return false; }
      else if (!fATTN || hd % 8 || KD % 8) { if (!ink_launch(G, K.f_attn, T * nh, 1, 512, &p)) return false; }
      else if (bk == 2 && (!Ly.sl || c.window > g_ink_fast.split)) {        // B, split over several blocks per (token, head)
          AttnSPH s{ p, g.mxp, 0, 1024 }; const unsigned nsp = (unsigned)((cap + 1023) / 1024), ng = 512 / hd, nbl = (unsigned)((cap + 127) / 128);
          int ns = (int)nsp; void* ad[] = { &s, &ns };
          if (!ink_launch(G, K.f_attn_sc, T * nh, nsp, 512, &s)) return false;
          { InkPScope ps(G, "ink_attn_den"); if (!G.check(G.launch(K.f_attn_den, (unsigned)(T * nh), 1, 1, 1024, 1, 1, 0, G.s_comp, ad), "ink attn den")) { set_err(G.err); return false; } G.n_launch++; }
          if (!ink_launch(G, K.f_attn_val, T * nh, (nbl + ng - 1) / ng, ng * hd, &s)) return false;
          if (!ink_launch(G, K.f_attn_fin, T * nh, 1, hd, &s)) return false;
      } else {
          const unsigned thr = bk == 0 || (Ly.sl && c.window <= 512) ? 512 : 1024;
          if (!ink_launch(G, K.f_attn_v, T * nh, 1, thr, &p)) return false;
      } }
    const int Km = c.conv_k; RedInHost ored{}; bool odef = false;
    if (vp) {                                               // the reduction of the output product, the short conv, ... the choice of the experts in one launch
        InkPScope ps(G, "lin_o"); DJ jo{ Ly.o, g.core, QD, g.at, H }; if (ink_dup("lin_o") && !glin(m, &jo, 1, T)) { set_err(G.err); return false; }
        if (!glin(m, &jo, 1, T, &ored, &odef)) { set_err(G.err); return false; }
        if (!odef || !ored.P) { set_err("ink_vec: the output product was not left as partials"); return false; }
    } else
    { InkPScope ps(G, "lin_o"); DJ jo{ Ly.o, g.core, QD, g.at, H }; if (!ink_skip("lin_o")) if ((ink_dup("lin_o") && !glin(m, &jo, 1, T)) || !glin(m, &jo, 1, T)) { set_err(G.err); return false; } }
    if (vp) {
        std::vector<CUdeviceptr> vst = bs; if (boundary) vst.push_back(h); const bool hc = K.hc_n && K.hid[i] && T * KK <= 128;
        InkPend f; f.from = 2; f.oP = ored.P; f.oseg = ored.nseg; f.cw = D.pa_conv; f.hist = g.pah[a]; f.log = spec && Km > 1 ? g.lpah[a] : 0; f.base = h; f.bound = boundary ? 1 : 0; f.out = g.res;
        if (!ink_vec(m, g, T, f, vst, 0, D.mlp_q, 1, 1, &D.post_ln, &g.xn, &D, 3, msg ? 1 : 0, msg, &D, hc ? K.hid[i] : 0)) return false;
        if (hc && !ink_launch(G, K.f_hcc, (unsigned)(4 * std::max(1, G.sms)), 1, 256, &K.hc_plan)) return false;
    } else {
    const bool pc_in_bar = fBARN && T == 1 && !spec && Kc > 1 && !segs;   // A5a: the conv runs at the start of the MLP bar
    if (!pc_in_bar) { PConvPH p{ g.at, D.pa_conv, g.pah[a], H, Kc, T, 0, boundary ? 1 : 0, (float)sqrt((double)(Kc + 1)), h, 0, g.res, flow, spec && Kc > 1 ? g.lpah[a] : 0 };
      if (!ink_pconv_segs(m, p, segs, a, false)) return false; }
    // MLP input: block residual (+ the layer input at a block boundary), message gate, norm
    std::vector<CUdeviceptr> mst = bs; if (boundary) mst.push_back(h);
    if (fBARN && !msg) { if (!barn(mst, g.res, D.mlp_q, 1, nullptr, &D.post_ln, &g.xn, pc_in_bar)) return false; }
    else {
    if (fBARN) { if (!barn(mst, g.res, D.mlp_q, 1, &g.mi, nullptr, nullptr, pc_in_bar)) return false; }
    else if (!bar(mst, g.res, D.mlp_q, 1, &g.mi)) return false;
    CUdeviceptr mx = g.mi;
    if (msg) { if (!msgk(3, g.mi, msg[3], g.gmi)) return false; mx = g.gmi; }
    { RmsPH r{}; r.H = H; r.eps = c.eps; r.flow = flow; r.x[0] = mx; r.w[0] = D.post_ln; r.y[0] = g.xn; if (!ink_launch(G, K.f_rmsr, T, 1, 256, &r)) return false; }
    }
    // MoE routed on the device: router, top-k, pair job tables, fx_body on each pair, act, combine
    if (fROUTE) { RoutePH q{ D.router, g.xn, H, TopPH{ g.lg, D.ebias, c.n_exp, KK, c.route_scale, g.sel, g.wt, g.ord, D.cnt } }; if (!ink_launch(G, K.f_route, T, 1, 1024, &q)) return false; }
    else {
    if (!dense(D.router, K.bfw ? 1 : 0, c.n_exp, H, g.xn, g.lg, 0)) return false;
    { TopPH p{ g.lg, D.ebias, c.n_exp, KK, c.route_scale, g.sel, g.wt, g.ord, D.cnt }; if (!ink_launch(G, K.f_topk, T, 1, 128, &p)) return false; }
    if (K.hc_n && K.hid[i] && T * KK <= 128) {              // chosen experts that live in host memory: into their VRAM cache
        HcPH p{ g.sel, K.hid[i], K.hc_x, K.hc_slots, K.hc_plan, K.hc_mem, K.hc_slotb, K.hc_n, T * KK }; if (!ink_launch(G, K.f_hcp, 1, 1, 128, &p) || !ink_launch(G, K.f_hcc, (unsigned)(4 * std::max(1, G.sms)), 1, 256, &K.hc_plan)) return false; }
    }
    }
    int np = T * KK; const int I = c.inter;
    const bool fuse = getenv("FORMIC_INK_NOFUSE") == nullptr;
    const bool f3tab = D.mode == 3 && K.f3_table && fuse && T <= K.f3_table_T;      // products by tables of sums (ink_f3t)
    MkPH pend[2]; bool pending[2] = { false, false };       // fused path: reduction left to ink_red_act / ink_red_comb
    auto pairs = [&](CUdeviceptr tmpl, CUdeviceptr X, int ldx, int xpair, CUdeviceptr Y, int mrows, CUdeviceptr jobs, bool w13) {
        if (D.mode == 2) {                                  // mixed: compaction, then the fx and fk kernels over worst-case grids
            const CUdeviceptr jk = w13 ? g.jk13 : g.jk2;
            MkMPH p{ tmpl, w13 ? D.tk13 : D.tk2, D.kind, g.sel, np, KK, X, ldx, xpair, Y, mrows, w13 ? K.bpj13 : K.bpj2, w13 ? K.upw13 : K.upw2, w13 ? K.nu13 : K.nu2,
                     w13 ? K.kbpj13 : K.kbpj2, w13 ? K.kupw13 : K.kupw2, w13 ? K.knu13 : K.knu2, jobs, jk, g.mcnt };
            if (!ink_launch(G, K.f_mkjobs_mix, 1, 1, 512, &p)) return false;   // up to 512 pairs (passes of 64 tokens)
            int bx = w13 ? K.bpj13 : K.bpj2, bk = w13 ? K.kbpj13 : K.kbpj2; CUdeviceptr jt = jobs, cn = g.mcnt, jt2 = jk, er = G.dErr;
            void* ax[] = { &jt, &cn, &bx }; if (!ink_launchv(G, K.f_fxd_c, (unsigned)(np * bx), 256, ax)) return false;
            void* ak[] = { &jt2, &cn, &bk, &er }; return ink_launchv(G, K.f_fkd_c, (unsigned)(np * bk), 256, ak);
        }
        if (!D.fk) {
            const int seg = w13 ? K.seg13 : K.seg2;
            MkPH p{ tmpl, g.sel, np, KK, X, ldx, xpair, Y, mrows, w13 ? K.bpj13 : K.bpj2, w13 ? K.upw13 : K.upw2, w13 ? K.nu13 : K.nu2, jobs,
                    seg > 1 ? g.pP : 0, seg * mrows };
            if (D.mode == 3) {                                  // F3 experts, then the FV2 ones of the visit (if the layer has any)
                pend[w13 ? 0 : 1] = p; pending[w13 ? 0 : 1] = true;
                if (f3tab) {                                    // tables of sums: E pairs of a token share the input of w13
                    TbPH q{ p, w13 ? KK : 1, 1 }; const int cb = np / q.E * seg; q.bps = std::max(1, K.f3t_slots / cb);
                    if (!ink_launch(G, K.f_f3t, (unsigned)(cb * q.bps), 1, 512, &q)) return false;
                } else {
                const unsigned need = (unsigned)(((size_t)np * (w13 ? K.nu13 : K.nu2) + 7) / 8);
                if (!ink_launch(G, K.f_f3m, std::min<unsigned>(need, (unsigned)K.f3_grid), 1, 256, &p)) return false;
                }
                if (!D.nfv2) return true;
                const int bj = w13 ? K.sbpj13 : K.sbpj2;
                MkFSPH q{ { w13 ? D.tk13 : D.tk2, g.sel, np, KK, X, ldx, xpair, Y, mrows, bj, 1, w13 ? K.nu13 : K.nu2, 0 }, tmpl, p.P, p.pstride };
                CUdeviceptr er = G.dErr; void* args[] = { &q, &er }; return ink_launchv(G, K.f_fks, (unsigned)(np * bj), 256, args);
            }
            if (fuse) {
                pend[w13 ? 0 : 1] = p; pending[w13 ? 0 : 1] = true;
                const int fwp = ink_fwp_stages();
                if (fwp >= 2 && fwp <= 4 && T == 1) {           // phase 1b: cp.async pipeline (FORMIC_INK_FWP)
                    const unsigned need = (unsigned)(((size_t)np * (w13 ? K.nu13 : K.nu2) + 7) / 8);
                    return ink_launch(G, K.f_fwp[fwp - 2], std::min<unsigned>(need, (unsigned)K.fwp_grid[fwp - 2]), 1, 256, &p);
                }
                if (K.fw_grid > 0) {                           // fw units (default; FORMIC_INK_FW=0: fx)
                    const unsigned need = (unsigned)(((size_t)np * (w13 ? K.nu13 : K.nu2) + 7) / 8);
                    return ink_launch(G, K.f_fwm, std::min<unsigned>(need, (unsigned)K.fw_grid), 1, 256, &p);
                }
                return ink_launch(G, K.f_fxm, (unsigned)(np * (w13 ? K.bpj13 : K.bpj2)), 1, 256, &p);
            }
            if (!ink_launch(G, K.f_mkjobs, (np + 63) / 64, 1, 64, &p)) return false;
            CUdeviceptr jt = jobs; void* args[] = { &jt, &np };
            if (!ink_launchv(G, K.f_fxd, (unsigned)(np * (w13 ? K.bpj13 : K.bpj2)), 256, args)) return false;
            if (seg > 1) { void* ra[] = { &jt, &np }; if (!G.check(G.launch(K.f_red, (unsigned)((mrows + 255) / 256), (unsigned)np, 1, 256, 1, 1, 0, G.s_comp, ra), "ink red")) { set_err(G.err); return false; } G.n_launch++; }
            return true;
        }
        MkPH p{ tmpl, g.sel, np, KK, X, ldx, xpair, Y, mrows, w13 ? K.kbpj13 : K.kbpj2, w13 ? K.kupw13 : K.kupw2, w13 ? K.knu13 : K.knu2, jobs, 0, 0 };
        if (!ink_launch(G, K.f_mkjobs_fk, (np + 63) / 64, 1, 64, &p)) return false;
        CUdeviceptr jt = jobs, er = G.dErr; void* args[] = { &jt, &np, &er }; return ink_launchv(G, K.f_fkd, (unsigned)(np * (w13 ? K.kbpj13 : K.kbpj2)), 256, args);
    };
    if (((ink_fast_bits() & 64) || D.mode == 3) && !f3tab && T > 1 && !D.fk && D.mode != 2 && fuse && np <= 512) {    // phase 1a: grouped by expert
        { CUdeviceptr sl = g.sel, gtp = g.gt, st = g.gstat; int n = np; void* args[] = { &sl, &n, &gtp, &st }; if (!ink_launchv(G, K.f_grp_build, 1, 32, args)) return false; }
        { CUdeviceptr gtp = g.gt, x = g.xn, xg = g.xg; int ld = H, kk = KK; void* args[] = { &gtp, &x, &ld, &kk, &xg }; if (!ink_launchv(G, K.f_grp_gather, (unsigned)np, 256, args)) return false; }
        GrpPH p13{ D.t13, g.gt, g.xg, H, K.seg13 > 1 ? g.pg13 : 0, std::max(1, K.seg13), g.yg13, 2 * I, K.nu13 };
        GrpPH p2{ D.t2, g.gt, g.xa, I, K.seg2 > 1 ? g.pg2 : 0, std::max(1, K.seg2), g.yg2, H, K.nu2 };
        // worst case per class: every pair its own job in that class (the kernels read the real count on the device)
        auto cls = [&](GrpPH& gp) { for (int c = 0; c < 4; c++) {
            const unsigned need = (unsigned)(((size_t)std::max(1, np >> c) * gp.nunits + 7) / 8);
            if (D.mode == 3) {
                if (!ink_launch(G, K.f_f3g[c], std::min<unsigned>(need, (unsigned)K.f3g_grid[c]), 1, 256, &gp)) return false;
                if (!D.nfv2) continue;
                const bool w13 = gp.tmpl == D.t13; int bj = w13 ? K.sbpj13 : K.sbpj2; CUdeviceptr tk = w13 ? D.tk13 : D.tk2, er = G.dErr;
                void* args[] = { &gp, &tk, &bj, &er }; const int njm = std::min(std::max(1, np >> c), D.nfv2 * (T <= 8 ? 1 : (T + 7) / 8) + np / 8);
                (void)njm; if (!ink_launchv(G, K.f_fksg[c], (unsigned)(std::max(1, np >> c) * bj), 256, args)) return false;
                continue;
            }
            if (!ink_launch(G, K.f_fwg[c], std::min<unsigned>(need, (unsigned)K.fwg_grid[c]), 1, 256, &gp)) return false; } return true; };
        if (!cls(p13)) return false;
        { RedActGPH q{ p13, g.xa, I, c.gate_cap, c.up_cap, flow }; if (!ink_launch(G, K.f_red_act_g, (unsigned)((I + 255) / 256), (unsigned)np, 256, &q)) return false; }
        if (!cls(p2)) return false;
        { RedCombGPH q{ p2, g.wt, g.ord, KK, H, g.mo, flow }; if (!ink_launch(G, K.f_red_comb_g, (unsigned)((H + 255) / 256), (unsigned)T, 256, &q)) return false; }
        PConvPH p{ g.mo, D.pm_conv, g.pmh[a], H, Kc, T, 1, 0, (float)sqrt((double)(Kc + 1)), 0, g.res, out, flow, spec && Kc > 1 ? g.lpmh[a] : 0 };
        return ink_pconv_segs(m, p, segs, a, true);
    }
    if (!pairs(D.t13, g.xn, H, 0, g.gu, 2 * I, g.j13, true)) return false;
    if (pending[0]) { RedActPH q{ pend[0], g.act, I, c.gate_cap, c.up_cap, flow }; if (!ink_launch(G, K.f_red_act, (unsigned)((I + 255) / 256), (unsigned)np, 256, &q)) return false; }
    else { CUdeviceptr gu = g.gu, ac = g.act; int II = I, fl = flow; float gc = c.gate_cap, uc = c.up_cap; void* args[] = { &gu, &ac, &np, &II, &gc, &uc, &fl };
      if (!ink_launchv(G, K.f_act, (unsigned)(((size_t)np * I + 255) / 256), 256, args)) return false; }
    if (!pairs(D.t2, g.act, I, 1, g.dn, H, g.j2, false)) return false;
    if (vp) {                                               // finished by the launch that prepares the next layer
        if (!pending[1]) { set_err("ink_vec: the experts were not left as partials"); return false; }
        InkPend f; f.from = 1; f.r = RedCombPH{ pend[1], g.wt, g.ord, KK, H, 0, flow }; f.cw = D.pm_conv; f.hist = g.pmh[a]; f.log = spec && Kc > 1 ? g.lpmh[a] : 0; f.base = g.res; f.out = out; *vp = f; return true;
    }
    if (pending[1] && fPCF) {                               // A5b: reduction + combine + post-MLP conv
        RedCombPCPH q{ RedCombPH{ pend[1], g.wt, g.ord, KK, H, g.mo, flow }, D.pm_conv, g.pmh[a], Kc, T, (float)sqrt((double)(Kc + 1)), g.res, out, spec && Kc > 1 ? g.lpmh[a] : 0 };
        return ink_launch(G, K.f_rcpc, (H + 255) / 256, 1, 256, &q);
    }
    if (pending[1]) { RedCombPH q{ pend[1], g.wt, g.ord, KK, H, g.mo, flow }; if (!ink_launch(G, K.f_red_comb, (unsigned)((H + 255) / 256), (unsigned)T, 256, &q)) return false; }
    else { CUdeviceptr dn = g.dn, wt = g.wt, od = g.ord, mo = g.mo; int TT = T, kk = KK, HH = H, fl = flow; void* args[] = { &dn, &wt, &od, &TT, &kk, &HH, &mo, &fl };
      if (!ink_launchv(G, K.f_combine, (unsigned)(((size_t)T * H + 255) / 256), 256, args)) return false; }
    { PConvPH p{ g.mo, D.pm_conv, g.pmh[a], H, Kc, T, 1, 0, (float)sqrt((double)(Kc + 1)), 0, g.res, out, flow, spec && Kc > 1 ? g.lpmh[a] : 0 };
      if (!ink_pconv_segs(m, p, segs, a, true)) return false; }
    return true;
}

// the launches of one pass of T <= INK_TG tokens (embeddings already in g.X0, first position in g.pos); logits in g.logit_out
static bool ink_gpass(InkModel& m, InkGState& g, int T, bool all_logits, bool spec = false) {
    GpuBackend& G = *m.gpu; if (g_itl.mode == 2 && !G.capturing) { ink_tl_collect(G); ink_tl_mark(G, ""); } InkGpu& K = *m.ig; const fm_ink_config& c = m.c; const int H = c.hidden, flow = c.bf16_flow;
    const float bsc = (float)(1.0 / sqrt((double)H));
    { RmsPH r{}; r.H = H; r.eps = c.eps; r.flow = flow; r.x[0] = g.X0; r.w[0] = K.embed_norm; r.y[0] = g.X0; if (!ink_launch(G, K.f_rmsr, T, 1, 256, &r)) return false; }
    if (g_ink_mm && !g_ink_segs)                           // W5: image vectors replace the normalised embeddings of their tokens
        for (int t = 0; t < T; t++) {
            const size_t q = (size_t)(g_ink_mm_off + t); const int ri = q < g_ink_mm->map.size() ? g_ink_mm->map[q] : -1;
            if (ri >= 0 && !G.check(G.api.cuMemcpyHtoDAsync(g.X0 + (CUdeviceptr)((size_t)t * H * 4), g_ink_mm->rows.data() + (size_t)ri * H, (size_t)H * 4, G.s_comp), "image rows")) { set_err(G.err); return false; }
        }
    CUdeviceptr h = g.X0; std::vector<CUdeviceptr> bs; int a = 0;
    const bool vec = K.vec && !g_ink_segs && T <= 6 && T * K.vec_W <= 576 && K.f3_table && T <= K.f3_table_T; InkPend pd;      // the small steps grouped (ink_vec.inc)
    auto flush = [&] { return !pd.from || ink_vec(m, g, T, pd, {}, 0, 0, 0, 0, nullptr, nullptr); };
    auto run = [&](int i, const CUdeviceptr* msg) {
        const CUdeviceptr out = g.hb[a];
        if (!ink_glayer(m, g, a, i, h, bs, msg, T, out, spec, vec ? &pd : nullptr)) return false;
        a++; if (i % c.block == 0) bs.push_back(h);
        h = out; return true;
    };
    for (int i = 0; i < c.loop_start; i++) if (!run(i, nullptr)) return false;
    const CUdeviceptr pre_h = h; const std::vector<CUdeviceptr> pre_bs = bs; const size_t npre = bs.size();
    for (int i = c.loop_start; i < c.loop_end; i++) if (!run(i, nullptr)) return false;
    for (int pass = 1; pass < c.passes; pass++) {
        const std::vector<CUdeviceptr> prev(bs.begin() + std::min(bs.size(), npre + 1), bs.end()); const CUdeviceptr prev_h = h;
        h = pre_h; bs = pre_bs;
        if (!flush()) return false;
        const bool mbar = (ink_fast_bits() & 2) != 0;
        if (mbar) {                                         // A2: the messages of the nl loop layers of this pass, one launch
            BarMPH q{}; BarPH& p = q.b; p.ns = (int)prev.size(); for (int k = 0; k < p.ns; k++) p.st[k] = prev[k];
            p.part = prev_h; p.Q = K.msg_q; p.nq = 4; p.out[0] = g.msgall; p.H = H; p.sc = bsc; p.tmp = g.bar_tmp_m; q.ostride = g.tg * H;
            if (!ink_launch(G, K.f_bar_m, T, c.loop_end - c.loop_start, 1024, &q)) return false;
        }
        for (int l = 0, i = c.loop_start; i < c.loop_end; i++, l++) {
            if (mbar) {
                CUdeviceptr mg[4]; for (int u = 0; u < 4; u++) mg[u] = g.msgall + (CUdeviceptr)((size_t)(l * 4 + u) * g.tg * H * 4);
                if (!run(i, mg)) return false;
                continue;
            }
            BarPH p{}; p.ns = (int)prev.size(); for (int k = 0; k < p.ns; k++) p.st[k] = prev[k];
            p.part = prev_h; p.Q = K.msg_q + (CUdeviceptr)((size_t)l * 4 * H * 4); p.nq = 4; for (int k = 0; k < 4; k++) p.out[k] = g.msg[k];
            p.H = H; p.sc = bsc; p.tmp = g.bar_tmp;
            if (!ink_launch(G, K.f_bar, T, 1, 1024, &p)) return false;
            if (!run(i, g.msg)) return false;
        }
    }
    for (int i = c.loop_end; i < c.n_layers; i++) if (!run(i, nullptr)) return false;
    const int t0 = all_logits ? 0 : T - 1, cnt = T - t0;
    if (vec) { if (!ink_vec(m, g, T, pd, bs, h, K.final_q, 1, 1, &K.final_norm, &g.fxn)) return false; }
    else
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if ((ink_fast_bits() & 8) && H <= 2688) {             // A4 (Metal: 32 KB of threadgroup memory -> ys[3 * 2688], cu2msl)
#else
    if ((ink_fast_bits() & 8) && H <= 3072) {             // A4: final block residual + norm in one kernel
#endif
        BarNPH q{}; BarPH& p = q.b; p.ns = (int)bs.size(); for (int k = 0; k < p.ns; k++) p.st[k] = bs[k];
        p.part = h; p.Q = K.final_q; p.nq = 1; p.H = H; p.sc = bsc; p.tmp = g.bar_tmp; q.w[0] = K.final_norm; q.y[0] = g.fxn; q.eps = c.eps; q.flow = flow;
        if (!ink_launch(G, K.f_barn, T, 1, 1024, &q)) return false;
    } else {
    { BarPH p{}; p.ns = (int)bs.size(); for (int k = 0; k < p.ns; k++) p.st[k] = bs[k];
      p.part = h; p.Q = K.final_q; p.nq = 1; p.out[0] = g.fx; p.H = H; p.sc = bsc; p.tmp = g.bar_tmp;
      if (!ink_launch(G, K.f_bar, T, 1, 1024, &p)) return false; }
    { RmsPH r{}; r.H = H; r.eps = c.eps; r.flow = flow; r.x[0] = g.fx; r.w[0] = K.final_norm; r.y[0] = g.fxn; if (!ink_launch(G, K.f_rmsr, T, 1, 256, &r)) return false; }
    }
    const int MR = (int)m.unembed->m;
    CUdeviceptr hsrc = g.fxn + (CUdeviceptr)((size_t)t0 * H * 4); int hcnt = cnt;
    if (g_ink_segs && !all_logits) {                       // W4: last row of each segment -> rows 0..ns-1 of g.fx
        const std::vector<InkSeg>& sv = *g_ink_segs; hsrc = g.fx; hcnt = (int)sv.size();
        for (size_t k = 0; k < sv.size(); k++)
            if (!G.check(G.api.cuMemcpyDtoDAsync(g.fx + (CUdeviceptr)(k * H * 4), g.fxn + (CUdeviceptr)((size_t)(sv[k].r0 + sv[k].n - 1) * H * 4), (size_t)H * 4, G.s_comp), "batch gather")) { set_err(G.err); return false; }
    }
    { InkPScope ps(G, "lin_head"); DJ jh{ m.unembed, hsrc, H, g.logits, MR }; if ((ink_dup("lin_head") && !glin(m, &jh, 1, hcnt)) || !glin(m, &jh, 1, hcnt)) { set_err(G.err); return false; } }
    { CUdeviceptr in = g.logits, outp = g.logit_out; int ld = MR, V = c.vocab_out, TT = hcnt; float cap = c.logit_cap; void* args[] = { &in, &ld, &outp, &V, &TT, &cap };
      if (!ink_launchv(G, K.f_softcap, (unsigned)(((size_t)hcnt * V + 255) / 256), 256, args)) return false; }
    return true;
}

// device sampling request (fm_ink_forward_sample): the last pass of the call runs ink_samp instead of the argmax
struct InkSampReq { float invT, cut; int cnt; float mx; double tail; int32_t* ci; float* cv; float* full; };
static thread_local InkSampReq* g_ink_samp = nullptr;
static thread_local bool g_ink_samp_full = false;   // W2 logprobs: also download the whole (processed) row next to the candidates
// verification pass request (fm_ink_verify): mode 0 = argmax of every row (ids[T]); mode 1 = sampling candidates of every
// row (ci / cv [T x INK_SCAP], full [T x V] for the rows with too many candidates, info [T x 4])
struct InkVerReq { int mode; float invT, cut; int32_t* ids; int32_t* ci; float* cv; float* full; double* info; };
// tables of the experts in host memory (cache empty) from the places of m.ig->ad
#include "ink_flex.inc"
static bool ink_hc_tables(InkModel& m) {
    InkGpu& K = *m.ig; GpuBackend& G = *m.gpu; CudaApi& a = G.api; InkAdapt& A = *K.ad; const int NE = m.c.n_exp, NL = m.c.n_layers;
    std::vector<HcXH> hx; std::vector<int32_t> id((size_t)NL * NE, -1), sl((size_t)K.hc_n * 2, 0); std::vector<FXJobHost> t13(NE), t2(NE); for (int k = 0; k < K.hc_n; k++) sl[(size_t)k * 2] = -1;
    for (int i = 0; i < NL; i++) {
        for (int e = 0; e < NE; e++) {
            const XPlace& P = A.x[(size_t)i * NE + e]; t13[e] = P.j13; t2[e] = P.j2; if (P.vram) continue;
            HcXH h{}; h.o13 = P.j13; h.o2 = P.j2; h.host = P.at; h.p13 = K.L[i].t13 + (CUdeviceptr)((size_t)e * sizeof(FXJobHost)); h.p2 = K.L[i].t2 + (CUdeviceptr)((size_t)e * sizeof(FXJobHost));
            h.bytes = (int32_t)P.bytes; h.slot = -1; id[(size_t)i * NE + e] = (int32_t)hx.size(); hx.push_back(h);
        }
        if (!G.check(a.cuMemcpyHtoD(K.L[i].t13, t13.data(), t13.size() * sizeof(FXJobHost)), "expert templates") || !G.check(a.cuMemcpyHtoD(K.L[i].t2, t2.data(), t2.size() * sizeof(FXJobHost)), "expert templates")
            || !G.check(a.cuMemcpyHtoD(K.hid[i], id.data() + (size_t)i * NE, (size_t)NE * 4), "expert table")) { set_err(G.err); return false; }
    }
    if ((!hx.empty() && !G.check(a.cuMemcpyHtoD(K.hc_x, hx.data(), hx.size() * sizeof(HcXH)), "expert table")) || !G.check(a.cuMemcpyHtoD(K.hc_slots, sl.data(), sl.size() * 4), "expert slots")) { set_err(G.err); return false; }
    return true;
}
static bool ink_adapt(InkModel& m, int tokens, int max_swaps) {
    InkGpu& K = *m.ig; InkAdapt& A = *K.ad; GpuBackend& G = *m.gpu; CudaApi& a = G.api; const int NE = m.c.n_exp, NL = m.c.n_layers;
    if (!G.check(a.cuStreamSynchronize(G.s_comp), "adapt")) { set_err(G.err); return false; }
    const double t1 = now_s();                                   // the wait for the passes in flight is not a cost of the exchange
    const double dec = pow(0.5, tokens / 4096.0); std::vector<int32_t> c(NE);
    for (int i = 0; i < NL; i++) {
        if (!G.check(a.cuMemcpyDtoH(c.data(), K.L[i].cnt, (size_t)NE * 4), "expert counts")) { set_err(G.err); return false; }
        for (int e = 0; e < NE; e++) { const size_t k = (size_t)i * NE + e; A.score[k] = A.score[k] * dec + (double)std::max(0, c[e] - A.last[k]); A.last[k] = c[e]; }
    }
    std::vector<int> hot, cold; for (int k = 0; k < NL * NE; k++) (A.x[k].vram ? cold : hot).push_back(k);
    const size_t nh = std::min<size_t>(hot.size(), max_swaps), nc = std::min<size_t>(cold.size(), 2 * (size_t)max_swaps);
    std::partial_sort(hot.begin(), hot.begin() + nh, hot.end(), [&](int x, int y) { return A.score[x] > A.score[y] || (A.score[x] == A.score[y] && x < y); });
    std::partial_sort(cold.begin(), cold.begin() + nc, cold.end(), [&](int x, int y) { return A.score[x] < A.score[y] || (A.score[x] == A.score[y] && x < y); });
    int n = 0; std::vector<char> used(nc, 0);
    for (size_t p0 = 0; p0 < nh && !A.vfree.empty(); p0++) {                  // places given back by a conversation: the hottest experts of the host memory
        const int k = hot[p0]; XPlace& X = A.x[k]; const InkPl was{ X.at, X.cap }; size_t b = A.vfree.size(); for (size_t i = 0; i < A.vfree.size(); i++) if (A.vfree[i].cap >= X.bytes) { b = i; break; }
        if (b == A.vfree.size()) continue;
        const InkPl to = A.vfree[b]; A.vfree[b] = A.vfree.back(); A.vfree.pop_back();
        if (!G.check(a.cuMemcpyHtoDAsync(to.at, (const void*)(uintptr_t)X.at, X.bytes, G.s_comp), "expert in")) { set_err(G.err); return false; }
        ink_move_expert(m, k, to, true); A.hfree.push_back(was); A.filled++; n++;
    }
    const int nfill = n;
    for (size_t p = 0; p < nh; p++) {
        XPlace& X = A.x[hot[p]]; if (X.vram) continue;
        const double sx = A.score[hot[p]]; size_t q = 0; while (q < nc && (used[q] || A.x[cold[q]].cap < X.bytes || A.spare_cap < A.x[cold[q]].bytes)) q++;
        if (q >= nc || sx <= A.score[cold[q]] * 1.2 + 3) { if (sx <= 3) break; continue; }
        XPlace& Y = A.x[cold[q]]; const CUdeviceptr hv = X.at, vv = Y.at; const size_t hc = X.cap, vc = Y.cap;
        if (!G.check(a.cuMemcpyDtoHAsync(A.spare, vv, Y.bytes, G.s_comp), "expert out") || !G.check(a.cuMemcpyHtoDAsync(vv, (const void*)(uintptr_t)hv, X.bytes, G.s_comp), "expert in")) { set_err(G.err); return false; }
        ink_move_expert(m, cold[q], { (CUdeviceptr)(uintptr_t)A.spare, A.spare_cap }, false); ink_move_expert(m, hot[p], { vv, vc }, true); A.spare = (void*)(uintptr_t)hv; A.spare_cap = hc; used[q] = 1; n++;
    }
    bool ok = true; if (n) ok = G.check(a.cuStreamSynchronize(G.s_comp), "adapt") && ink_hc_tables(m);
    A.rounds++; A.swaps += n - nfill; A.ms += (now_s() - t1) * 1e3; return ok;
}
// called before a pass of T tokens
static inline bool ink_adapt_tick(InkModel& m, int T) {
    if (!m.ig->ad) return true; InkAdapt& A = *m.ig->ad; A.pending += T; if (A.pending < 64) return true;
    const int n = A.pending; A.pending = 0; return ink_adapt(m, n, 24);
}
static int ink_gpu_chunk(InkModel& m, InkState& S, const int32_t* tok, int T, float* logits, bool all_logits, int32_t* argmax_out = nullptr, const InkVerReq* vr = nullptr, int lp_row0 = 0) {
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; const fm_ink_config& c = m.c; InkGState& g = *S.g;
    if (!ink_pages_ensure(m, S, S.pos + T) || !ink_adapt_tick(m, T)) return -1;      // R1 (paged state only); experts that follow the text
    std::vector<float> E((size_t)T * c.hidden); embed_rows(m, tok, T, E.data());
    static thread_local int pos_h = 0; pos_h = S.pos;
    if (m.ig->vec && ++m.ig->vec_n > 4096) { m.ig->vec_n = 0; if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync") || !G.check(a.cuMemsetD32(m.ig->vec_cnt, 0, 1), "zero")) { set_err(G.err); return -1; } }      // far from 2^32
    if (!G.check(a.cuMemcpyHtoDAsync(g.X0, E.data(), E.size() * 4, G.s_comp), "embed upload") || !G.check(a.cuMemcpyHtoDAsync(g.pos, &pos_h, 4, G.s_comp), "pos upload")) { set_err(G.err); return -1; }
    const bool spec = vr != nullptr; if (spec) all_logits = true;
    const bool use_graph = G.graphs_on && m.ink_graphs && (!all_logits || spec) && !g_ink_mm;     // W5: image passes run direct
    g.cur_end = S.pos + T; const int bucket = ink_attn_bucket(g.cur_end);
    if (use_graph) {
        auto& e = spec ? g.graph_v[T] : g.graph[T];
        if (!e.ex || e.epoch != G.graph_epoch || e.bucket != bucket) {
            if (e.ex) { a.cuGraphExecDestroy(e.ex); e.ex = nullptr; }
            CUgraph gr = nullptr; const uint64_t ep = G.graph_epoch;
            G.capturing = true;
            const bool began = a.cuStreamBeginCapture(G.s_comp, 2 /* relaxed */) == 0;
            const bool ok = began && ink_gpass(m, g, T, spec, spec);
            const CUresult er = began ? a.cuStreamEndCapture(G.s_comp, &gr) : (CUresult)-1;
            G.capturing = false;
            if (ok && er == 0 && gr && ep == G.graph_epoch && a.cuGraphInstantiateWithFlags(&e.ex, gr, 0) == 0) { e.epoch = ep; e.bucket = bucket; G.n_graph_capture++; }
            if (gr) a.cuGraphDestroy(gr);
            if (!ok) return -1;
        }
        if (e.ex) {
            if (g_itl.mode == 3) { ink_tl_collect(G); ink_tl_mark(G, ""); }
            if (!G.check(a.cuGraphLaunch(e.ex, G.s_comp), "graph launch")) { set_err(G.err); return -1; } G.n_graph_launch++;
            if (g_itl.mode == 3) ink_tl_mark(G, "graph " + std::to_string(T));
        }
        else if (!ink_gpass(m, g, T, spec, spec)) return -1;
    } else if (!ink_gpass(m, g, T, all_logits, spec)) return -1;
    const int cnt = all_logits ? T : 1;
    if (m.lp.on && (spec || argmax_out || logits)) {   // W2: processor on the rows this pass outputs (before any selection)
        if (!lp_upload(G, m.lp) || !lp_launch(G, m.ig->f_lp, m.lp, g.logit_out, c.vocab_out, cnt, spec ? 0 : lp_row0)) { set_err(G.err); return -1; }
    }
    if (spec) {                                        // T-row outputs of a verification pass
        CUdeviceptr in = g.logit_out; int V = c.vocab_out, TT = T;
        if (vr->mode == 0) {
            CUdeviceptr o = g.argv; void* args[] = { &in, &V, &V, &o };
            if (!G.check(G.launch(m.ig->f_argmax_rows, (unsigned)T, 1, 1, 1024, 1, 1, 0, G.s_comp, args), "ink argmax rows")) { set_err(G.err); return -1; }
            G.n_launch++;
            if (!G.check(a.cuMemcpyDtoHAsync(vr->ids, g.argv, (size_t)T * 4, G.s_comp), "ids download")) { set_err(G.err); return -1; }
        } else {
            const int ost = 16 + INK_SCAP * 8; int cap = INK_SCAP; CUdeviceptr o = g.sbufv; float invT = vr->invT, cut = vr->cut; int ostr = ost;
            void* args[] = { &in, &V, &V, &invT, &cut, &cap, &o, &ostr };
            if (!G.check(G.launch(m.ig->f_samp_rows, (unsigned)T, 1, 1, 1024, 1, 1, 0, G.s_comp, args), "ink samp rows")) { set_err(G.err); return -1; }
            G.n_launch++;
            std::vector<unsigned char> hdr((size_t)T * 16);
            for (int r = 0; r < T; r++) if (!G.check(a.cuMemcpyDtoHAsync(hdr.data() + (size_t)r * 16, g.sbufv + (CUdeviceptr)((size_t)r * ost), 16, G.s_comp), "sample download")) { set_err(G.err); return -1; }
            if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
            for (int r = 0; r < T; r++) {
                int n_; float mx; double tail; memcpy(&n_, &hdr[(size_t)r * 16], 4); memcpy(&mx, &hdr[(size_t)r * 16 + 4], 4); memcpy(&tail, &hdr[(size_t)r * 16 + 8], 8);
                double* inf = vr->info + (size_t)r * 4; inf[0] = n_; inf[1] = mx; inf[2] = tail; inf[3] = INK_SCAP;
                const CUdeviceptr rb = g.sbufv + (CUdeviceptr)((size_t)r * ost);
                bool okd = true;
                if (n_ <= INK_SCAP) okd = G.check(a.cuMemcpyDtoHAsync(vr->ci + (size_t)r * INK_SCAP, rb + 16, (size_t)n_ * 4, G.s_comp), "sample download")
                                    && G.check(a.cuMemcpyDtoHAsync(vr->cv + (size_t)r * INK_SCAP, rb + 16 + (CUdeviceptr)((size_t)INK_SCAP * 4), (size_t)n_ * 4, G.s_comp), "sample download");
                else okd = G.check(a.cuMemcpyDtoHAsync(vr->full + (size_t)r * V, in + (CUdeviceptr)((size_t)r * V * 4), (size_t)V * 4, G.s_comp), "logits download");
                if (!okd) { set_err(G.err); return -1; }
            }
        }
        (void)TT; argmax_out = nullptr;
    }
    if (argmax_out && g_ink_samp) {                     // sampling: the candidates come down (the whole row if there are too many)
        InkSampReq& R = *g_ink_samp;
        CUdeviceptr in = g.logit_out + (CUdeviceptr)((size_t)(cnt - 1) * c.vocab_out * 4), o = g.sbuf; int V = c.vocab_out, cap = INK_SCAP;
        void* args[] = { &in, &V, &R.invT, &R.cut, &cap, &o };
        if (!ink_launchv(G, m.ig->f_samp, 1, 1024, args)) return -1;
        unsigned char hdr[16];
        if (!G.check(a.cuMemcpyDtoHAsync(hdr, g.sbuf, 16, G.s_comp), "sample download") || !G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
        memcpy(&R.cnt, hdr, 4); memcpy(&R.mx, hdr + 4, 4); memcpy(&R.tail, hdr + 8, 8);
        if (R.cnt <= INK_SCAP) {
            if (!G.check(a.cuMemcpyDtoHAsync(R.ci, g.sbuf + 16, (size_t)R.cnt * 4, G.s_comp), "sample download")
                || !G.check(a.cuMemcpyDtoHAsync(R.cv, g.sbuf + 16 + (CUdeviceptr)((size_t)INK_SCAP * 4), (size_t)R.cnt * 4, G.s_comp), "sample download")) { set_err(G.err); return -1; }
            if (g_ink_samp_full && R.full && !G.check(a.cuMemcpyDtoHAsync(R.full, in, (size_t)c.vocab_out * 4, G.s_comp), "logits download")) { set_err(G.err); return -1; }
        } else if (!G.check(a.cuMemcpyDtoHAsync(R.full, in, (size_t)c.vocab_out * 4, G.s_comp), "logits download")) { set_err(G.err); return -1; }
    } else if (argmax_out) {                            // greedy: only the token id comes down
        CUdeviceptr in = g.logit_out + (CUdeviceptr)((size_t)(cnt - 1) * c.vocab_out * 4), o = g.arg; int V = c.vocab_out; void* args[] = { &in, &V, &o };
        if (!ink_launchv(G, m.ig->f_argmax, 1, 1024, args)) return -1;
        if (!G.check(a.cuMemcpyDtoHAsync(argmax_out, g.arg, 4, G.s_comp), "argmax download")) { set_err(G.err); return -1; }
    }
    if (logits && !G.check(a.cuMemcpyDtoHAsync(logits, g.logit_out, (size_t)cnt * c.vocab_out * 4, G.s_comp), "logits download")) { set_err(G.err); return -1; }
    if (!G.check(a.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
    if (const int er = fm_gpu_error(&m, 1)) { m.ig->vec_n = 1 << 30; set_err(er == 77 ? "the blocks of a kernel did not run together (FORMIC_INK_VEC=0 avoids it)" : "GPU decode integrity flag"); return -1; }
    return 0;
}

// ------------------------------------------------------------------------------------------------ entry points
// forward (GPU graph) + sampling candidates of the last token: cnt (> INK_SCAP: full[] holds the whole logit row instead),
// max logit, tail = sum over the other tokens of exp((x - max) / T); ci / cv hold INK_SCAP entries
// W2 (logprobs): the same, and the whole row is also written to full[] (the candidates still drive the draw)
FM_API int fm_ink_forward_sample(void* p, void* s, const int32_t* tok, int n, float temperature, float cut, int32_t* ci, float* cv, float* full, double* info);
FM_API int fm_ink_forward_sample_full(void* p, void* s, const int32_t* tok, int n, float temperature, float cut, int32_t* ci, float* cv, float* full, double* info) {
    g_ink_samp_full = true; const int r = fm_ink_forward_sample(p, s, tok, n, temperature, cut, ci, cv, full, info); g_ink_samp_full = false;
    return r;
}
FM_API int fm_ink_forward_sample(void* p, void* s, const int32_t* tok, int n, float temperature, float cut, int32_t* ci, float* cv, float* full, double* info) {
    InkModel& m = INK(p);
    if (!m.use_gpu) { set_err("fm_ink_forward_sample needs the GPU graph"); return -1; }
    InkSampReq R{ 1.0f / temperature, cut, 0, 0.f, 0.0, ci, cv, full }; int32_t nx = 0;
    g_ink_samp = &R; const int r = ink_forward_impl(p, s, tok, n, nullptr, 0, nullptr, &nx); g_ink_samp = nullptr;
    if (r) return r;
    info[0] = R.cnt; info[1] = R.mx; info[2] = R.tail; info[3] = INK_SCAP;
    return 0;
}
// GPU graph: CUDA init (fm_gpu_init), placement of every matrix in mode gpu (F1X4 "all" recommended: the experts must be
// F1X4), compilation of the Inkling module, upload of the small tensors. budget = VRAM bytes for the weights.
FM_API int fm_ink_gpu_setup(void* p, const char* nvrtc, int device, double budget, const char* f1x4) {
    InkModel& m = INK(p);
    if (!m.gpu && fm_gpu_init(p, nvrtc, device) != 0) return -1;
    m.graph_enabled = false;
    fm_gpu_set_f1x4(p, f1x4);
    if (fm_gpu_setup(p, 1, budget, 1.0, 0) != 0) return -1;
    if (!m.ig) m.ig = new InkGpu();
    if (!m.ig->mod && !ink_gpu_compile(m)) return -1;
    if (!ink_gpu_upload(m)) return -1;
    return 0;
}
// speculative verification pass (GPU graph): T <= INK_TG tokens [last emitted token, drafts...] from the current position,
// every row's logits computed (bit-identical to token-by-token decoding), outputs per row (InkVerReq). The state position
// does not advance and the pass stays pending until fm_ink_spec_commit(n) keeps its first n tokens (KV entries beyond them
// are never read: the sliding rings hold window + chunk >= window + INK_TG positions). logits: optional [T x V].
FM_API int fm_ink_verify(void* p, void* s, const int32_t* tok, int T, int mode, float temperature, float cut, int32_t* ids, int32_t* ci, float* cv, float* full, double* info, float* logits) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s; const fm_ink_config& c = m.c;
    if (!m.use_gpu) { set_err("fm_ink_verify needs the GPU graph"); return -1; }
    if (T < 1 || T > 16) { set_err("verification pass: 1 <= T <= 16"); return -1; }
    if (S.pos + T > S.max_ctx) { set_err("context full"); return -1; }
    if (c.conv_k < 2) { set_err("verification pass: convolution kernel < 2 not supported"); return -1; }
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    if (S.g && S.g->pend) { set_err("a verification pass is pending: fm_ink_spec_commit first"); return -1; }
    if (!S.g && !ink_gstate_alloc(m, S)) return -1;
    if (S.g_zero) { if (!ink_gstate_zero(m, S)) return -1; S.g_zero = false; }
    const double t0 = now_s();
    InkVerReq R{ mode, 1.0f / (temperature > 0 ? temperature : 1.0f), cut, ids, ci, cv, full, info };
    if (ink_gpu_chunk(m, S, tok, T, logits, true, nullptr, &R) != 0) return -1;
    S.g->pend = T; m.t_total += now_s() - t0; m.n_forward++;
    return 0;
}
// keep the first n (1..T) tokens of the pending verification pass: convolution histories rebuilt from the logs, position += n
static bool ink_ds_push(InkModel& m, InkState& S, int T, int pos0);   // ink_dspark_host.inc
FM_API int fm_ink_spec_commit(void* p, void* s, int n) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s;
    if (!S.g || !S.g->pend) { set_err("no pending verification pass"); return -1; }
    InkGState& g = *S.g; GpuBackend& G = *m.gpu;
    if (n < 1 || n > g.pend) { set_err("commit: 1 <= n <= T"); return -1; }
    if (n < g.pend) {
        CUdeviceptr tb = g.ctab; int nn = n, km1 = m.c.conv_k - 1; void* args[] = { &tb, &nn, &km1 };
        if (!G.check(G.launch(m.ig->f_hcommit, 8, (unsigned)g.nct, 1, 256, 1, 1, 0, G.s_comp, args), "ink hcommit") || !G.check(G.api.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
        G.n_launch++;
    }
    if (m.ig && m.ig->ds && m.ig->ds->ready && !ink_ds_push(m, S, n, S.pos)) { g.pend = 0; return -1; }   // drafter context
    S.pos += n; m.n_tokens += n; g.pend = 0;
    return 0;
}
// switches of ink_fast.inc at run time (bits: 1 MSG3, 2 MBAR, 4 ROUTE, 8 BARN, 16 PCF, 32 ATTN; -1 = environment again);
// split = keys above which the attention is split over several blocks (0 = unchanged). The CUDA graphs are re-captured.
FM_API void fm_ink_set_fast(void* p, int bits, int split) {
    g_ink_fast.bits = bits; if (bits < 0) ink_fast_bits(); if (split > 0) g_ink_fast.split = std::max(128, split);
    InkModel& m = INK(p); if (m.gpu) m.gpu->graph_epoch++;
}
FM_API int fm_ink_get_fast(void) { return ink_fast_bits(); }
// DSpark taps of the rows of the last GPU pass (phase 4): out[k][t][H] = the input of application apps[k] (its block-residual
// partial = the output of application apps[k] - 1, InkGState::hb), or, for apps[k] >= number of applications, the final-norm
// output (g.fxn, the input of the lm_head). Rows 0 .. T-1 of the last pass (T <= its length).
FM_API int fm_ink_taps(void* p, void* s, int T, const int* apps, int n, float* out) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s;
    if (!m.use_gpu || !S.g) { set_err("fm_ink_taps needs the GPU graph and a state that ran a pass"); return -1; }
    GpuBackend& G = *m.gpu; InkGState& g = *S.g; const size_t H = m.c.hidden, NA = g.hb.size();
    if (T < 1 || T > g.tg) { set_err("fm_ink_taps: bad row count"); return -1; }
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "sync")) { set_err(G.err); return -1; }
    for (int k = 0; k < n; k++) {
        if (apps[k] < 1) { set_err("fm_ink_taps: tap index must be >= 1"); return -1; }
        const CUdeviceptr src = (size_t)apps[k] >= NA ? g.fxn : g.hb[apps[k] - 1];
        if (!G.check(G.api.cuMemcpyDtoH(out + (size_t)k * T * H, src, (size_t)T * H * 4), "taps")) { set_err(G.err); return -1; }
    }
    return 0;
}
// phase 1b: stages of the cp.async expert kernel (0 = off; FORMIC_INK_FWP, or fm_ink_set_fwp at run time)
FM_API void fm_ink_set_fwp(void* p, int stages) { g_ink_fwp = stages; InkModel& m = INK(p); if (m.gpu) m.gpu->graph_epoch++; }
// micro-benchmark of one MoE product (no graph state needed): the n experts ids[] (F1X4 views uploaded temporarily, with
// their FV2-K segments if attached) applied to one input row, as one visit of the per-pair path launches them.
// variant 0 = ink_fwm (fw unit), 2 / 3 / 4 = ink_fwp with that many stages, 9 = device-to-device copy of the same bytes.
// out[0] ms per launch, out[1] view bytes read, out[2] GB/s, out[3] max |difference| of the outputs vs variant 0 (0 = same bits)
FM_API int fm_ink_bench_experts(void* p, const int* ids, int n, int variant, int reps, double* out) {
    InkModel& m = INK(p);
    if (!m.gpu || !m.gpu->ready) { set_err("CUDA backend not initialised"); return -1; }
    if (!m.ig) m.ig = new InkGpu();
    if (!m.ig->mod && !ink_gpu_compile(m)) return -1;
    GpuBackend& G = *m.gpu; CudaApi& a = G.api; InkGpu& K = *m.ig;
    std::vector<FVGpu> tmp3(n); std::vector<FXJobHost> tm3; double b3 = 0; CUdeviceptr dt3 = 0;
    std::vector<FVGpu> tmp(n); std::vector<FXJobHost> tm; double bytes = 0; int nseg = 1, mrows = 0, ncols = 0;
    bool ok = true;
    for (int e = 0; e < n && ok; e++) {
        FE8& M = *m.mats[ids[e]];
        if (variant == 5) { FX3Host X; if (!fx3_eligible(M)) { set_err("F3: matrix not eligible"); ok = false; break; } if (!fx3_build(m, M, X) || !fx3_upload(m, tmp3[e], M, X)) { ok = false; break; }
            tm3.push_back(fxjob(tmp3[e], M, 0, (int)M.n, 0, (int)M.m)); b3 += (double)tmp3[e].fx_bytes; }
        if (!fx_upload(m, tmp[e], M, false)) { ok = false; break; }
        tm.push_back(fxjob(tmp[e], M, 0, (int)M.n, 0, (int)M.m)); bytes += (double)tmp[e].fx_bytes;
        nseg = tm.back().nseg; mrows = (int)M.m; ncols = (int)M.n;
    }
    std::vector<CUdeviceptr> bufs; auto alloc = [&](CUdeviceptr& d, size_t b) { if (!ok) return; if (!G.check(a.cuMemAlloc(&d, b), "alloc")) ok = false; else bufs.push_back(d); };
    CUdeviceptr dt = 0, ds = 0, dx = 0, dy = 0, dp = 0, dy0 = 0, dp0 = 0, dcp = 0, dcp2 = 0;
    if (variant == 5) { alloc(dt3, tm3.size() * sizeof(FXJobHost)); ok = ok && G.check(a.cuMemcpyHtoD(dt3, tm3.data(), tm3.size() * sizeof(FXJobHost)), "up"); }
    alloc(dt, tm.size() * sizeof(FXJobHost)); alloc(ds, (size_t)n * 4); alloc(dx, (size_t)ncols * 4);
    alloc(dy, (size_t)n * mrows * 4); alloc(dp, (size_t)n * nseg * mrows * 4); alloc(dy0, (size_t)n * mrows * 4); alloc(dp0, (size_t)n * nseg * mrows * 4);
    if (variant == 9) { alloc(dcp, (size_t)bytes + 64); alloc(dcp2, (size_t)bytes + 64); }
    float ms = 0.f; double diff = 0;
    if (ok) {
        std::vector<int> sel(n); for (int e = 0; e < n; e++) sel[e] = e;
        std::vector<float> X(ncols); for (int k = 0; k < ncols; k++) X[k] = bf16r((float)((k * 2654435761u) % 2001) / 1000.0f - 1.0f);
        ok = G.check(a.cuMemcpyHtoD(dt, tm.data(), tm.size() * sizeof(FXJobHost)), "up") && G.check(a.cuMemcpyHtoD(ds, sel.data(), n * 4), "up")
             && G.check(a.cuMemcpyHtoD(dx, X.data(), ncols * 4), "up");
        const int tiles = (mrows + 31) / 32, nu = tiles * nseg;
        auto launch = [&](int v, CUdeviceptr y, CUdeviceptr pp) {
            MkPH q{ dt, ds, n, n, dx, ncols, 0, y, mrows, 0, 1, nu, 0, nseg > 1 ? pp : 0, nseg * mrows };
            const unsigned need = (unsigned)(((size_t)n * nu + 7) / 8);
            if (v == 9) return G.check(a.cuMemsetD32(dcp2, 0, (size_t)bytes / 4), "write");   // reference: write bandwidth
            if (v == 5) { q.tmpl = dt3; return ink_launch(G, K.f_f3m, std::min<unsigned>(need, (unsigned)K.f3_grid), 1, 256, &q); }
            if (v == 0) return ink_launch(G, K.f_fwm, std::min<unsigned>(need, (unsigned)std::max(1, K.fw_grid)), 1, 256, &q);
            return ink_launch(G, K.f_fwp[v - 2], std::min<unsigned>(need, (unsigned)K.fwp_grid[v - 2]), 1, 256, &q);
        };
        if (ok && variant != 9) {                           // reference outputs (variant 0) and this variant's, compared
            ok = launch(0, dy0, dp0) && launch(variant, dy, dp) && G.check(a.cuStreamSynchronize(G.s_comp), "sync");
            const size_t cnt = nseg > 1 ? (size_t)n * nseg * mrows : (size_t)n * mrows;
            std::vector<float> r0(cnt), r1(cnt);
            ok = ok && G.check(a.cuMemcpyDtoH(r0.data(), nseg > 1 ? dp0 : dy0, cnt * 4), "down") && G.check(a.cuMemcpyDtoH(r1.data(), nseg > 1 ? dp : dy, cnt * 4), "down");
            for (size_t k = 0; ok && k < cnt; k++) if (memcmp(&r0[k], &r1[k], 4)) diff = std::max(diff, (double)std::fabs(r0[k] - r1[k]) + 1e-30);
        }
        for (double tw = now_s(); ok && now_s() - tw < 0.2;) ok = launch(variant, dy, dp) && G.check(a.cuStreamSynchronize(G.s_comp), "sync");
        if (ok) {
            a.cuEventRecord(G.ev_k0, G.s_comp);
            for (int r = 0; r < reps && ok; r++) ok = launch(variant, dy, dp);
            a.cuEventRecord(G.ev_k1, G.s_comp);
            ok = ok && G.check(a.cuEventSynchronize(G.ev_k1), "sync") && G.check(a.cuEventElapsedTime(&ms, G.ev_k0, G.ev_k1), "elapsed");
        }
    }
    for (auto d : bufs) a.cuMemFree(d);
    for (auto& t : tmp) gpu_free_matrix(G, t);
    for (auto& t : tmp3) gpu_free_matrix(G, t);
    if (variant == 5) bytes = b3;
    if (!ok) { if (G.err.size()) set_err(G.err); return -1; }
    out[0] = ms / std::max(1, reps); out[1] = bytes; out[2] = bytes / (out[0] * 1e6); out[3] = diff;
    return 0;
}
// grouped experts (ink_group.inc): counters of a state since the last reset: out[0] jobs (= expert matrices read per
// product), out[1] pairs, out[2] distinct experts, out[3] grouped MoE visits; reset != 0 zeroes them afterwards
FM_API int fm_ink_group_stats(void* p, void* s, int* out, int reset) {
    InkModel& m = INK(p); InkState& S = *(InkState*)s;
    if (!m.use_gpu || !S.g) { for (int k = 0; k < 4; k++) out[k] = 0; return 0; }
    GpuBackend& G = *m.gpu;
    if (!G.check(G.api.cuStreamSynchronize(G.s_comp), "sync") || !G.check(G.api.cuMemcpyDtoH(out, S.g->gstat, 16), "group stats")) { set_err(G.err); return -1; }
    if (reset && !G.check(G.api.cuMemsetD32(S.g->gstat, 0, 4), "group stats")) { set_err(G.err); return -1; }
    return 0;
}
FM_API void fm_ink_prof(int on) { g_iprof.on = on == 1 || on == 2; g_itl.mode = on; if (on) { g_iprof.ms.clear(); g_iprof.n.clear(); } }
// products of the F3 experts: tables of sums for the passes of at most `t` tokens, 0 = exact kernels
FM_API int fm_ink_set_vec(void* p, int on) { InkModel& m = INK(p); if (!m.ig || !m.ig->vec_px) return -1; if (on >= 32) m.ig->ag_segk = on; else m.ig->vec = on != 0; if (m.gpu) m.gpu->graph_epoch++; return 0; }      // A/B measurements
FM_API void fm_ink_set_table(void* p, int t) { InkModel& m = INK(p); if (m.ig) { m.ig->f3_table = t > 0; m.ig->f3_table_T = t; } if (m.gpu) m.gpu->graph_epoch++; }
FM_API void fm_ink_dup(void* p, const char* name) { g_ink_dup = name ? name : ""; if (INK(p).gpu) INK(p).gpu->graph_epoch++; }
// "name ms count" lines, longest first
FM_API int fm_ink_prof_get(char* buf, int cap) {
    std::vector<std::pair<double, std::string>> v; for (auto& e : g_iprof.ms) v.push_back({ e.second, e.first });
    std::sort(v.rbegin(), v.rend()); std::string s;
    for (auto& e : v) s += e.second + " " + std::to_string(e.first) + " " + std::to_string(g_iprof.n[e.second]) + "\n";
    if (buf && cap > 0) { strncpy(buf, s.c_str(), cap - 1); buf[cap - 1] = 0; }
    return (int)s.size();
}
static void G_pinned_free(GpuBackend& G, void* h) { G.api.cuMemFreeHost(h); }
// Placement of Formic V1.5 on cards that cannot hold its experts in F1X4 (12 GB): non-expert matrices in F1X4, experts in F3 (3 bits
// per weight, read directly) by decreasing score; the ones that do not fit stay in F3 in page-locked host memory, read over PCIe by the
// same kernels (host != 0), or go to FV2 beside the others in VRAM (host = 0).
// budget = VRAM bytes for all the weights. report[0..5] = F3 experts, FV2 experts, F3 bytes, FV2 bytes, share of the score in F3, seconds, experts and bytes in host memory.
FM_API int fm_ink_gpu_setup_f3(void* p, const char* nvrtc, int device, double budget, const float* scores, int max_f3, int host, double kv_full, double* report) {
    // host: 1 experts in host memory allowed, + 2 keys / values in 8 bits; kv_full: bytes of the global KV of the whole context (not in the reserve of the caller)
    InkModel& m = INK(p); const fm_ink_config& c = m.c; const int NE = c.n_exp; const double t0 = now_s();
    if (!m.gpu && fm_gpu_init(p, nvrtc, device) != 0) return -1;
    m.graph_enabled = false; GpuBackend& G = *m.gpu; CudaApi& a = G.api; G.use_fw = true;     // attention products: kernel fw
    struct Cand { double score; int layer, e; }; std::vector<Cand> cand; double tot = 0, kept = 0, b3 = 0, b2 = 0; int n3 = 0, n2 = 0;
    for (int i = 0; i < c.n_layers; i++) for (int e = 0; e < NE; e++) {
        cand.push_back({ scores ? (double)scores[(size_t)i * NE + e] : 0.0, i, e }); tot += cand.back().score;
        if (!fx3_eligible(*m.L[i].w13[e]) || !fx3_eligible(*m.L[i].w2[e])) { set_err("F3 placement: the experts need FV2 views and K segments of whole 64-column pairs (`formic prepare`)"); return -1; }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& x, const Cand& y) { return x.score > y.score || (x.score == y.score && (x.e < y.e || (x.e == y.e && x.layer < y.layer))); });
    std::vector<std::pair<FE8*, FV*>> hidden;                    // experts hidden from the generic placement
    for (auto& Ly : m.L) for (int e = 0; e < NE; e++) for (FE8* M : { Ly.w13[e], Ly.w2[e] }) { hidden.push_back({ M, M->fv }); M->fv = nullptr; }
    // attention, head and drafter: F4S (4 bits, read directly); FORMIC_INK_F4S=0: F1X4
    std::vector<FE8*> fours; { const char* e = getenv("FORMIC_INK_F4S"); if (!(e && e[0] == '0')) for (auto& M : m.mats)
        if (M->fv && fx4s_eligible(*M) && ((M->name.find("self_attn") != std::string::npos && M->name.compare(0, 4, "mtp.") != 0) || M->name == "llm.unembed" || (m.place_mtp && M->name.compare(0, 4, "mtp.") == 0))) { fours.push_back(M.get()); hidden.push_back({ M.get(), M->fv }); M->fv = nullptr; } }
    bool others = false; for (auto& M : m.mats) others = others || (M->fv && M->name.rfind("visual.", 0) != 0 && (m.place_mtp || M->name.rfind("mtp.", 0) != 0));
    fm_gpu_set_f1x4(p, "only:self_attn,llm.unembed"); const int rc = fm_gpu_setup(p, others ? 1 : 0, budget, 1.0, 0);
    if (!rc) G.mode = 1;
    for (auto& h : hidden) h.first->fv = h.second;
    if (rc) return -1;
    auto fv2b = [&](const FE8& M) { const FV& F = *M.fv; auto al = [](size_t x) { return (double)((x + 255) & ~(size_t)255); };
        return al((size_t)M.m * 4) + al(((size_t)M.m / 8 + 1) * 8) + al(2 * 4096 * 4) + al(4 * 4096) + al(4 * 256 * 4) + al(F.res.size() * 4) + al(F.h.data_len + 64); };
    double b4 = 0; for (auto* M : fours) b4 += (double)fx4s_est_bytes(*M);
    double left2 = 0; if (!host) for (auto& k : cand) left2 += fv2b(*m.L[k.layer].w13[k.e]) + fv2b(*m.L[k.layer].w2[k.e]);
    const bool gate8 = [] { const char *e = getenv("FORMIC_INK_G8"), *t = getenv("FORMIC_INK_TABLE"); return !(e && e[0] != '1') && !(t && t[0] == '0'); }();
    double bs = 0;                                                 // the small matrices and vectors uploaded after the weights
    for (auto& Ly : m.L) { bs += 2.0 * (Ly.sink.size() + Ly.router.size() + Ly.kwp.size() + Ly.vwp.size() + (gate8 ? 0.516 : 1.0) * Ly.nh * Ly.hd * c.hidden) + 4.0 * Ly.relproj.size();
        if (Ly.loop) for (int u = 0; u < 4; u++) bs += 2.0 * (Ly.mg[u].down.size() + Ly.mg[u].forget.size() + Ly.mg[u].msg.size()); }
    double room = budget - (double)G.resident_bytes - b4 - bs;
    if (room < std::max(left2, 1.0)) { set_err("F3 placement: the experts need " + std::to_string(left2 / 1e9) + " GB in FV2, " + std::to_string(room / 1e9) + " GB available"); return -1; }
    size_t slotb = 0; int nslot = 0; double nc = 0;
    bool kv8 = (host & 2) && c.bf16_flow && c.d_rel == 16 && c.conv_k == 4; { const char *e = getenv("FORMIC_INK_AG"), *t = getenv("FORMIC_INK_TABLE"), *k = getenv("FORMIC_INK_KV8"); kv8 = kv8 && !(e && e[0] == '0') && !(t && t[0] == '0') && !(k && k[0] == '0'); }
    for (auto& Ly : m.L) kv8 = kv8 && Ly.hd == 128 && Ly.nh == 24 && Ly.nkv == 8 && (!Ly.sl || (c.window + c.chunk) % 32 == 0);
    double want = 0; for (auto& k : cand) want += (double)fx3_est_bytes(*m.L[k.layer].w13[k.e]) + (double)fx3_est_bytes(*m.L[k.layer].w2[k.e]) + 4096;
    const bool flex = kv8 && kv_full > 0 && want * 1.01 + kv_full > room && want / cand.size() >= (double)K8_PAGE;      // the context takes the places of the experts as it grows
    if (!flex) room -= std::max(0.0, kv_full);
    if (room <= 0) { set_err("F3 placement: no room for the experts beside the context"); return -1; }
    const bool tight = host && (flex || want * 1.01 > room);
    if (tight) {                                                   // VRAM cache of the experts in host memory
        const char* e = getenv("FORMIC_INK_HCACHE"); const double x = want / cand.size(); slotb = (size_t)(x * 1.15) & ~(size_t)255;
        nslot = e ? std::max(0, std::min(128, atoi(e))) : std::max(10, std::min(128, (int)((want * 1.01 + (flex ? kv_full : 0.0) - room) / x / (flex ? 12 : 6)))); if (nslot && nslot < 8) nslot = 8;
        nc = (double)slotb * nslot; if (nc > room / 4) { nslot = 0; nc = 0; }
        left2 = nc;
    }
    const size_t cap = (size_t)(b4 + std::min(room, std::max(want * 1.01 + (flex ? nc + kv_full + 64e6 : 0.0), left2))) & ~(size_t)255;
    CUdeviceptr base = 0; if (!ink_galloc(G, m.ig ? m.ig->allocs : (m.ig = new InkGpu(), m.ig->allocs), base, cap)) return -1;
    GpuArena A; A.at = base; A.end = base + cap; struct Use { ~Use() { g_arena = nullptr; } } use; g_arena = &A;
    for (auto* M : fours) {
        FX4SHost X; if (!fx4s_build(m, *M, X, M->m > 8192 ? 32 : 16)) return -1;          // segments of 128 columns (256 for the head)
        auto D = std::make_unique<FVGpu>(); D->arena = true; if (!fx4s_upload(m, *D, *M, X)) return -1;
        G.resident_bytes += D->resident_bytes; M->fvg = D.get(); G.mats.push_back(std::move(D));
    }
    const size_t place = tight ? ((size_t)(want / cand.size()) + 255) & ~(size_t)255 : 0;      // experts that may change places: places of one size
    std::vector<XPlace> xp(place ? (size_t)c.n_layers * NE : 0);
    double rmin = 1e18, rmax = 0;
    bool f3 = true; double bh = 0; int nh = 0; uint8_t *hp = nullptr, *he = nullptr;      // page-locked chunk being filled
    for (auto& k : cand) {
        FE8* Ms[2] = { m.L[k.layer].w13[k.e], m.L[k.layer].w2[k.e] }; if (!host) left2 -= fv2b(*Ms[0]) + fv2b(*Ms[1]);
        FX3Host X[2]; bool in3 = f3 && (max_f3 < 0 || n3 < max_f3);
        if (in3 || host) {
            for (int q = 0; q < 2; q++) if (!fx3_build(m, *Ms[q], X[q])) return -1;
            const double raw = (double)(fx3_bytes(X[0], *Ms[0]) + fx3_bytes(X[1], *Ms[1])); rmin = std::min(rmin, raw); rmax = std::max(rmax, raw); const double need = std::max(raw, (double)place);
            if (in3 && place) { XPlace& Q = xp[(size_t)k.layer * NE + k.e]; Q.at = A.at; Q.bytes = (size_t)raw; Q.cap = (size_t)need; Q.vram = true; }
            if (in3 && (double)(A.end - A.at) - need < left2 + 4096) { in3 = false; f3 = false; }
            if (!in3 && host) {
                const size_t nb = (size_t)need;
                if (!hp || hp + nb > he) { const size_t ch = std::max<size_t>((size_t)64 << 20, nb); void* h = nullptr; if (!G.check(a.cuMemAllocHost(&h, ch), "page-locked memory for the experts")) { set_err(G.err); return -1; } m.ig->pinned.push_back(h); hp = (uint8_t*)h; he = hp + ch; }
                m.ig->hostx.push_back({ k.layer, k.e, hp, (size_t)raw, nb }); uint8_t* h0 = hp;
                if (place) { XPlace& Q = xp[(size_t)k.layer * NE + k.e]; Q.at = (CUdeviceptr)(uintptr_t)hp; Q.bytes = (size_t)raw; Q.cap = nb; Q.vram = false; }
                for (int q = 0; q < 2; q++) { auto D = std::make_unique<FVGpu>(); D->arena = true; fx3_place_host(*D, *Ms[q], X[q], hp); hp += D->fx_bytes; Ms[q]->fvg = D.get(); G.mats.push_back(std::move(D)); }
                hp = h0 + nb;
                bh += need; nh++; continue;
            }
        }
        for (int q = 0; q < 2; q++) {
            auto D = std::make_unique<FVGpu>(); D->arena = true;
            if (in3) { if (!fx3_upload(m, *D, *Ms[q], X[q])) return -1; b3 += (double)D->fx_bytes; }
            else { if (!gpu_upload_matrix(G, *D, *Ms[q], Ms[q]->m / 8)) { set_err(G.err + " while placing " + Ms[q]->name); return -1; } b2 += (double)D->resident_bytes; }
            G.resident_bytes += D->resident_bytes; Ms[q]->fvg = D.get(); G.mats.push_back(std::move(D));
        }
        if (in3 && place) A.at = xp[(size_t)k.layer * NE + k.e].at + xp[(size_t)k.layer * NE + k.e].cap;
        if (in3) { n3++; kept += k.score; } else n2++;
    }
    if (nslot && (flex || !m.ig->hostx.empty())) {
        slotb = ((size_t)rmax + 255) & ~(size_t)255;
        nslot = (int)std::min<size_t>(nslot, (size_t)(A.end - A.at) / slotb); if (nslot < 8 || gpu_dalloc(a, &m.ig->hc_mem, slotb * nslot) != 0) nslot = 0;
    }
    std::vector<InkPl> rest; if (flex && nslot) while (A.end - A.at >= place) { rest.push_back({ A.at, place }); A.at += place; }      // room left: places for the context
    g_arena = nullptr; m.ig->f3_req = true;
    { const char* e = getenv("FORMIC_INK_TABLE"); m.ig->f3_table = !(e && e[0] == '0'); if (e && atoi(e) > 1) m.ig->f3_table_T = atoi(e); }   // 0: exact kernels
    for (auto& Ly : m.L) if (Ly.w13[0]->fv->seg_blocks > 32 || Ly.w2[0]->fv->seg_blocks > 32) m.ig->f3_table = false;
    { const char* e = getenv("FORMIC_INK_G8"); m.ig->g8 = m.ig->f3_table && c.hidden % 128 == 0 ? (e ? atoi(e) : 1) : 0; }     // output gate in 8 bits (0: BF16)
    if (!m.ig->mod && !ink_gpu_compile(m)) return -1;
    if (!ink_gpu_upload(m)) return -1;
    if (nslot && m.ig->f_hcp) {                                    // cache of the experts in host memory, and their exchanges with VRAM
        InkGpu& K = *m.ig; auto* A2 = new InkAdapt(); K.ad = A2; A2->x = std::move(xp); A2->place = place; A2->vfree = rest; std::vector<FXJobHost> t(NE); bool ok = true;
        for (int i = 0; i < c.n_layers && ok; i++) for (int w = 0; w < 2 && ok; w++) {
            ok = G.check(a.cuMemcpyDtoH(t.data(), w ? K.L[i].t2 : K.L[i].t13, t.size() * sizeof(FXJobHost)), "read the templates"); for (int e = 0; e < NE; e++) (w ? A2->x[(size_t)i * NE + e].j2 : A2->x[(size_t)i * NE + e].j13) = t[e]; }
        double tot2 = 0; for (auto& k : cand) tot2 += k.score; A2->score.assign((size_t)c.n_layers * NE, 0.0); A2->last.assign((size_t)c.n_layers * NE, 0);
        for (auto& k : cand) A2->score[(size_t)k.layer * NE + k.e] = tot2 > 0 ? k.score / tot2 * 50.0 * (double)m.apps.size() * c.top_k : 0.0;
        for (int i = 0; i < c.n_layers && ok; i++) ok = G.check(a.cuMemcpyDtoH(A2->last.data() + (size_t)i * NE, K.L[i].cnt, (size_t)NE * 4), "expert counts");
        A2->spare_cap = place; ok = ok && G.check(a.cuMemAllocHost(&A2->spare, place), "page-locked memory for the experts"); if (ok) K.pinned.push_back(A2->spare);
        std::vector<HcXH> hx(flex ? (size_t)c.n_layers * NE : K.hostx.size()); std::vector<int32_t> sl((size_t)nslot * 2, 0), pl(4 + 128 * 6, 0), id(NE, -1); K.hid.assign(c.n_layers, 0); K.hc_slotb = slotb; K.hc_n = nslot;
        ok = ok && ink_upv(G, K.allocs, K.hc_x, hx) && ink_upv(G, K.allocs, K.hc_slots, sl) && ink_upv(G, K.allocs, K.hc_plan, pl); for (int i = 0; i < c.n_layers; i++) ok = ok && ink_upv(G, K.allocs, K.hid[i], id);
        if (!ok) { if (!G.err.empty()) set_err(G.err); return -1; }
        if (!ink_hc_tables(m)) return -1;
    }
    {   const char* e = getenv("FORMIC_INK_AG"); bool ok = m.ig->f3_table && !(e && e[0] == '0') && m.ig->f_ag[0] && c.bf16_flow && c.d_rel == 16;
        for (auto& Ly : m.L) ok = ok && Ly.hd == 128 && Ly.nh == 24 && Ly.nkv == 8 && (!Ly.sl || (c.window + c.chunk) % 32 == 0);
        if (ok && !m.ig->ag_part) ok = ink_galloc(G, m.ig->allocs, m.ig->ag_part, (size_t)16 * 20 * 12 * 136 * 4) && ink_galloc(G, m.ig->allocs, m.ig->ag_cnt, 64) && G.check(a.cuMemsetD32(m.ig->ag_cnt, 0, 16), "zero");
        m.ig->ag = g_ink_ag = ok; m.ig->kv8 = ok && kv8; m.ig->flex = flex && m.ig->ad != nullptr;
        {   const char* v = getenv("FORMIC_INK_VEC"); const int W = 32 * ((c.hidden / 32 + G.sms - 1) / std::max(1, G.sms)); InkGpu& K = *m.ig;      // ink_vec.inc: a slice of 32 .. 128 channels per block, one block per SM
            bool vk = ok && !(v && v[0] == '0') && K.f_vec && K.bfw && W <= 128 && c.hidden % 64 == 0 && c.conv_k == 4 && c.top_k == 8 && c.n_exp <= 128 && c.gate_rank == 64;
            if (vk && !K.vec_px) { K.vec_W = W; K.vec_nb = (c.hidden + W - 1) / W;
                vk = ink_galloc(G, K.allocs, K.vec_px, (size_t)4 * K.vec_nb * 1152 * 4) && ink_galloc(G, K.allocs, K.vec_cnt, 256) && G.check(a.cuMemsetD32(K.vec_cnt, 0, 64), "zero"); }
            K.vec = vk; }
        if ((kv8 && !ok) || (flex && !m.ig->flex)) { set_err("F3 placement: the context in 8 bits is not available on this card (FORMIC_INK_KV8=0)"); return -1; } }
    if (report) { report[0] = n3; report[1] = n2; report[2] = b3; report[3] = b2; report[4] = tot > 0 ? kept / tot : 1.0; report[5] = now_s() - t0; report[6] = nh; report[7] = bh; report[8] = bs; report[9] = m.ig->hc_n; report[10] = rmin; report[11] = rmax; report[12] = (double)place; }
    return 0;
}
// Hybrid placement for GPUs that cannot hold every expert (10-12 GB and below): FV2 everywhere; the non-expert matrices
// and as many experts as fit in VRAM (free memory minus `reserve` bytes for the KV caches and buffers, and within `budget`)
// are resident (at most expert_cap bytes of experts if > 0), by decreasing score (scores[layer * n_exp + e], e.g. fm_ink_expert_counts of a calibration run; null =
// the same share of experts in every layer); the other experts stay in page-locked host memory and the fk kernel reads
// them over PCIe (unified addressing). Routing stays on the device, a decoding step is still one CUDA graph, and the
// logits are bit-identical (same kernel, same data, other memory). report[0..5] = resident experts, streamed experts,
// resident expert bytes, streamed bytes, share of the score held in VRAM, VRAM left.
FM_API int fm_ink_gpu_setup_hybrid(void* p, const char* nvrtc, int device, double budget, double reserve, double expert_cap, const float* scores, double* report) {
    InkModel& m = INK(p); const fm_ink_config& c = m.c; const int NE = c.n_exp;
    if (!m.gpu && fm_gpu_init(p, nvrtc, device) != 0) return -1;
    m.graph_enabled = false;
    static const bool tim = getenv("FORMIC_INK_TIMING") != nullptr; double tq = now_s();
    auto lap = [&](const char* w) { if (tim) { fprintf(stderr, "[ink hybrid] %-28s %7.1f s\n", w, now_s() - tq); tq = now_s(); } };
    std::vector<std::pair<FE8*, FV*>> hidden;                    // experts hidden from the generic placement
    for (auto& Ly : m.L) for (int e = 0; e < NE; e++) for (FE8* M : { Ly.w13[e], Ly.w2[e] }) { hidden.push_back({ M, M->fv }); M->fv = nullptr; }
    // attention and head in F1X4 (faster decode, +~0.2 GB) when it fits, else FV2
    fm_gpu_set_f1x4(p, "only:self_attn,llm.unembed");
    int rc = fm_gpu_setup(p, 1, budget, 1.0, 0);
    if (rc) { fm_gpu_set_f1x4(p, ""); rc = fm_gpu_setup(p, 1, budget, 1.0, 0); }
    for (auto& h : hidden) h.first->fv = h.second;
    lap("non-expert placement");
    if (rc) return -1;
    if (!m.ig) m.ig = new InkGpu();
    if (!m.ig->mod && !ink_gpu_compile(m)) return -1;
    InkGpu& K = *m.ig;
    for (auto q : K.pinned) G_pinned_free(*m.gpu, q);
    K.pinned.clear(); K.host_src.clear();
    GpuBackend& G = *m.gpu; CudaApi& a = G.api;
    for (auto& h : hidden) if (!h.first->fv) { set_err("hybrid placement: expert without verified FV2 view " + h.first->name); return -1; }
    size_t fr = 0, tot = 0; a.cuMemGetInfo(&fr, &tot);
    double avail = std::min((double)fr - reserve, budget - (double)G.resident_bytes);
    if (expert_cap > 0) avail = std::min(avail, expert_cap);        // simulate a smaller card: VRAM given to the experts
    struct Cand { double score; int layer, e; };
    std::vector<Cand> cand;
    for (int i = 0; i < c.n_layers; i++) for (int e = 0; e < NE; e++) cand.push_back({ scores ? (double)scores[(size_t)i * NE + e] : 0.0, i, e });
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& x, const Cand& y) { return x.score > y.score || (x.score == y.score && (x.e < y.e || (x.e == y.e && x.layer < y.layer))); });
    double used = 0, kept = 0, total_score = 0, sbytes = 0, rbytes = 0; int nres = 0, nstr = 0;
    for (auto& k : cand) total_score += k.score;
    // arena: ONE VRAM block (fk tables of every expert + FV2 data of the resident ones) and page-locked chunks of <= 1 GiB for
    // the streamed data (tens of thousands of small allocations are very slow under WDDM / WSL)
    const double tables = 2.0 * (2 * 4096 * 4 + 4 * 4096 + 4 * 256 * 4);          // fk tables of the two matrices (always in VRAM)
    auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
    struct Pl { FE8* M; bool res; size_t t_off, d_off; int chunk; size_t h_off; };
    const bool mixed = K.mixed_req; std::vector<FE8*> fxres;
    std::vector<Pl> pl; size_t vsz = 0; std::vector<size_t> csz(1, 0); const size_t CH = (size_t)1 << 30;
    for (auto& k : cand) {
        const InkLayer& Ly = m.L[k.layer]; FE8* Ms[2] = { Ly.w13[k.e], Ly.w2[k.e] };
        double bytes = tables; for (FE8* M : Ms) bytes += (double)M->fv->h.data_len + (double)M->m * 4 + ((double)M->m / 8 + 1) * 8 + 64;
        if (mixed) { bytes = 0; for (FE8* M : Ms) bytes += (double)fx_est_bytes(*M) + 4096; }       // resident in F1X4
        const bool res = used + bytes <= avail;
        if (res) { used += bytes; kept += k.score; nres++; } else nstr++;
        if (res && mixed) { for (FE8* M : Ms) fxres.push_back(M); rbytes += bytes; continue; }
        for (FE8* M : Ms) {
            const size_t ng = M->m / 8, dl = M->fv->h.data_len;
            Pl q{ M, res, vsz, 0, -1, 0 };
            vsz += al(2 * 4096 * 4) + al(4 * 4096) + al(4 * 256 * 4) + al((size_t)M->m * 4) + al((ng + 1) * 8);
            if (res) { q.d_off = vsz; vsz += al(dl + 64); rbytes += (double)dl; }
            else { const size_t need = al(dl + 64); if (csz.back() + need > CH) csz.push_back(0); q.chunk = (int)csz.size() - 1; q.h_off = csz.back(); csz.back() += need; sbytes += (double)dl; }
            pl.push_back(q);
        }
    }
    CUdeviceptr arena = 0;
    if (!ink_galloc(G, K.allocs, arena, vsz)) return -1;
    lap("arena plan + VRAM alloc");
    std::vector<uint8_t*> chunks;
    for (size_t n : csz) {
        if (!n) continue;
        void* h = nullptr;
        if (!G.check(a.cuMemAllocHost(&h, n), "page-locked host memory for the streamed experts")) { set_err(G.err); return -1; }
        K.pinned.push_back(h); chunks.push_back((uint8_t*)h);
    }
    lap("page-locked alloc");
    std::vector<uint8_t> stg; size_t stg_base = 0;
    auto flush = [&]() -> bool {
        if (stg.empty()) return true;
        if (!G.check(a.cuMemcpyHtoD(arena + stg_base, stg.data(), stg.size()), "expert arena upload")) { set_err(G.err); return false; }
        stg_base += stg.size(); stg.clear(); return true;
    };
    bool put_ok = true;
    auto put = [&](size_t off, const void* src, size_t n) {          // staging of contiguous runs; a gap starts a new run
        if (stg_base + stg.size() < off) { if (!stg.empty()) put_ok = put_ok && flush(); stg_base = off; }
        const uint8_t* b = (const uint8_t*)src; stg.insert(stg.end(), b, b + n); };
    for (auto& q : pl) {
        FE8& M = *q.M; const FV& F = *M.fv; const size_t ng = M.m / 8;
        std::vector<uint32_t> vt((size_t)2 * 4096); std::vector<uint8_t> ks((size_t)4 * 4096); std::vector<uint32_t> kf((size_t)4 * 256, 0);
        for (int s2 = 0; s2 < 4096; s2++) { vt[s2] = F.slot[4096 + s2]; vt[4096 + s2] = F.slot[2 * 4096 + s2]; }
        for (int t = 0; t < 4; t++) for (int s2 = 0; s2 < 4096; s2++) ks[(size_t)t * 4096 + s2] = (uint8_t)(F.slot[(size_t)(3 + t) * 4096 + s2] & 255);
        for (int t = 0; t < 4; t++) for (int s2 = 0; s2 < 4096; s2++) { uint32_t e = F.slot[(size_t)(3 + t) * 4096 + s2]; kf[(size_t)t * 256 + (e & 255)] = ((e >> 8) & 4095) | ((uint32_t)(s2 - (e >> 20)) << 16); }
        uint32_t f3[3] = { 0, 0, 0 };
        for (int s2 = 0; s2 < 4096; s2++) { uint32_t e = F.slot[s2], sy = e & 255; if (sy < 3) f3[sy] = (e >> 8) & 4095; }
        size_t o = q.t_off;
        const size_t o_vt = o; o += al(vt.size() * 4); const size_t o_ks = o; o += al(ks.size()); const size_t o_kf = o; o += al(kf.size() * 4);
        const size_t o_hs = o; o += al((size_t)M.m * 4); const size_t o_go = o;
        put(o_vt, vt.data(), vt.size() * 4); put(o_ks, ks.data(), ks.size()); put(o_kf, kf.data(), kf.size() * 4);
        put(o_hs, M.half_step.data(), (size_t)M.m * 4); put(o_go, F.grpoff, (ng + 1) * 8);
        auto D = std::make_unique<FVGpu>();
        D->vtab = arena + o_vt; D->ksym = arena + o_ks; D->kfc = arena + o_kf; D->hs = arena + o_hs; D->grpoff = arena + o_go;
        D->c_f0 = f3[0]; D->c_f1 = f3[1]; D->c_f2 = f3[2]; D->c_cum1 = f3[0]; D->c_cum2 = f3[0] + f3[1];
        if (q.res) { D->data = arena + q.d_off; D->gpu_groups = (uint32_t)ng; }     // data copied below, in parallel
        else { K.host_src[&M] = (uint64_t)(uintptr_t)(chunks[q.chunk] + q.h_off); D->gpu_groups = 0; }
        if (stg.size() > ((size_t)256 << 20) && !flush()) return -1;
        M.fvg = D.get(); G.mats.push_back(std::move(D));
    }
    if (!flush() || !put_ok) return -1;
    lap("tables");
    for (FE8* M : fxres) {                          // mixed: resident experts built in F1X4 from their verified FV2 view
        auto D = std::make_unique<FVGpu>();
        if (!fx_upload(m, *D, *M)) return -1;
        G.resident_bytes += D->resident_bytes; M->fvg = D.get(); G.mats.push_back(std::move(D));
    }
    lap("F1X4 resident experts");
    // expert data, in parallel (the reads from the mapped FV2 files dominate): streamed -> page-locked chunk, resident ->
    // thread buffer -> VRAM
    std::atomic<int> bad{ 0 };
    m.pool->run((int)pl.size(), [&](int i, int) {
        const Pl& q = pl[i]; const FV& F = *q.M->fv; const size_t len = F.h.data_len;
        if (!q.res) { uint8_t* h = chunks[q.chunk] + q.h_off; memcpy(h, F.data, len); memset(h + len, 0, 64); return; }
        thread_local std::vector<uint8_t> buf; buf.assign(F.data, F.data + len);
        a.cuCtxSetCurrent(G.ctx);
        if (a.cuMemcpyHtoD(arena + q.d_off, buf.data(), len) != 0) bad = 1;
    });
    if (bad) { set_err("expert data upload failed"); return -1; }
    lap("expert data (parallel)");
    G.resident_bytes += vsz;
    if (!ink_gpu_upload(m)) return -1;
    lap("small tensors + templates");
    // the job templates hold the addresses; the arena is owned by InkGpu: forget them in the generic records (no double free,
    // and the CPU path never sends an expert to the GPU)
    for (auto& q : pl) { FVGpu& D = *q.M->fvg; D.vtab = D.ksym = D.kfc = D.hs = D.grpoff = D.data = 0; D.gpu_groups = 0; }
    m.ig->hybrid = nstr > 0; m.ig->n_resident = nres; m.ig->n_streamed = nstr; m.ig->streamed_bytes = sbytes; m.ig->resident_expert_bytes = rbytes;
    a.cuMemGetInfo(&fr, &tot);
    if (report) { report[0] = nres; report[1] = nstr; report[2] = rbytes; report[3] = sbytes; report[4] = total_score > 0 ? kept / total_score : (double)nres / std::max(1, nres + nstr); report[5] = (double)fr; }
    m.use_gpu = true;
    return 0;
}
// next fm_ink_gpu_setup_hybrid: resident experts in F1X4 (mixed passes: fx + fk kernels) instead of FV2
FM_API void fm_ink_set_hybrid_mixed(void* p, int on) { InkModel& m = INK(p); if (!m.ig) m.ig = new InkGpu(); m.ig->mixed_req = on != 0; }
FM_API void fm_ink_gpu_use(void* p, int on) {
    InkModel& m = INK(p); m.use_gpu = on != 0 && m.ig && m.ig->ready;
    if (m.ig && m.ig->ready && !m.ig->L.empty() && m.ig->L[0].mode == 3) m.gpu_enabled = m.use_gpu;      // F3 experts: their places are only known to the graph, the CPU graph multiplies on the CPU
}
FM_API void fm_ink_gpu_graphs(void* p, int on) { INK(p).ink_graphs = on != 0; }
FM_API int fm_ink_gpu_stats(void* p, double* out, int n) {
    InkModel& m = INK(p); double v[4] = { 0, 0, 0, 0 };
    if (m.gpu) { v[0] = (double)m.gpu->n_launch; v[1] = (double)m.gpu->n_graph_launch; v[2] = (double)m.gpu->n_graph_capture; v[3] = (double)m.gpu->resident_bytes; }
    for (int i = 0; i < n && i < 4; i++) out[i] = v[i]; return 4;
}

#include "ink_dspark_host.inc"                      // DSpark drafter: setup, context push, drafts
