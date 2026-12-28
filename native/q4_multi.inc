// q4_multi.inc -- Formic V2: several conversations in one pass of the GPU graph (25 December 2026; included by q4_gpu.inc).
//
// A pass of the writing costs a card with experts in host memory about 13 ms whatever it computes, then a little per row. A
// GROUP PASS gives its rows to several conversations: the rows of a conversation follow each other (its last token, then its
// drafts), every product, norm, hyper-connection and expert sees one batch of up to 16 rows, and only the blocks that keep
// something per conversation -- the Gated DeltaNet states, the attention caches, the PLE history -- look up which one a row
// belongs to. Those blocks are the kernels of the ordinary pass: their text is taken from Q4_KERNEL_SRC when the module is
// compiled, with the block index and the row pointers moved to the first row of the conversation (q4_multi_src). Same
// operations in the same order: a conversation gets the bits it gets alone, whatever the others do.
//
// Objects. A conversation is a LIGHT state (Q4State::light): the recurrent states, their copies for a verification, the caches,
// no pass buffers. The group (Q4Group) owns the pass buffers of 16 rows and the tables; the reader (its second set of pass
// buffers) lends its own to a light state while a prompt is read (fm_q4_group_read). CUDA only.

// one record per (block of the model, conversation): device addresses of what the conversation keeps there, rows in the pass
struct Q4MSH { q4p a[7]; int16_t T, mode, r0, pad; };
static_assert(sizeof(Q4MSH) == 64, "Q4MS layout");
template <class PH> struct Q4MWH { PH p; q4p hdr, pos, ms; };           // parameters of a group kernel: those of the ordinary one, then the tables

static std::string q4_multi_body(const std::string& src, const char* name) {      // the body { ... } of a kernel, block index renamed
    const size_t at = src.find(std::string(" ") + name + "("); if (at == std::string::npos) return "";
    const size_t b0 = src.find('{', at); int d = 0; size_t e = b0;
    for (; e < src.size(); e++) { if (src[e] == '{') d++; else if (src[e] == '}' && --d == 0) break; }
    std::string b = src.substr(b0, e - b0 + 1); const std::string from = "blockIdx.x", to = "bx_";
    for (size_t i = b.find(from); i != std::string::npos; i = b.find(from, i + to.size())) b.replace(i, from.size(), to);
    return b;
}
static std::string q4_multi_src() {
    if (Q4_METAL) return "";
    const std::string s = Q4_KERNEL_SRC; std::string o = R"KERNEL(
// ---- group passes (q4_multi.inc)
struct Q4MS { unsigned long long a[7]; short T, mode, r0, pad; };
__device__ __forceinline__ QRed q4m_sh(QRed r, int r0) { if (r.P) r.P += (size_t)r0 * r.m; if (r.Y) r.Y += (size_t)r0 * r.ldy; return r; }
#define Q4M_TAB const int* hdr; const int* pos; const Q4MS* ms;
struct MGath { const float* src; float* dst; const int* idx; int n, w; };
extern "C" __global__ void q4m_gath(MGath p) {
    const float* s = p.src + (size_t)p.idx[blockIdx.x] * p.w; float* d = p.dst + (size_t)blockIdx.x * p.w;
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < p.w; i += gridDim.y * blockDim.x) d[i] = s[i];
}
)KERNEL";
    struct K { const char* name; const char* st; const char* lb; const char* pre; };
    static const K ks[] = {
        { "q4_gdn", "GdnP", "__launch_bounds__(Q4_GDN_LB)",
          "const int s_ = blockIdx.y; const Q4MS M_ = w_.ms[s_]; if (M_.T <= 0) return; const int r0_ = M_.r0, bx_ = blockIdx.x;\n"
          "p.X += (size_t)r0_ * p.ldx; p.q = q4m_sh(p.q, r0_); p.z = q4m_sh(p.z, r0_); p.core += (size_t)r0_ * p.nv * p.vd; p.T = M_.T; p.mode = M_.mode;\n"
          "p.conv = (float*)M_.a[0]; p.ssm = (float*)M_.a[1]; p.bconv = (float*)M_.a[2]; p.bssm = (float*)M_.a[3]; p.trx = (float*)M_.a[4]; p.tra = (float*)M_.a[5]; p.trb = (float*)M_.a[6];" },
        { "q4_ple_b", "PleBP", "",
          "const int s_ = blockIdx.y; const Q4MS M_ = w_.ms[s_]; if (M_.T <= 0) return; const int r0_ = M_.r0, bx_ = blockIdx.x;\n"
          "p.X += (size_t)r0_ * p.HC; p.GV += (size_t)r0_ * p.HC; p.GVN += (size_t)r0_ * p.HC; p.T = M_.T; p.mode = M_.mode; p.st = (float*)M_.a[0]; p.bak = (float*)M_.a[1];" },
        { "q4_qprep", "QprepP", "__launch_bounds__(32)",
          "const int s_ = w_.hdr[blockIdx.x]; const Q4MS M_ = w_.ms[s_]; const int r0_ = M_.r0, bx_ = blockIdx.x - r0_;\n"
          "p.q = q4m_sh(p.q, r0_); p.k = q4m_sh(p.k, r0_); p.v = q4m_sh(p.v, r0_); p.IQ += (size_t)r0_ * p.ldiq; p.rope += (size_t)r0_ * p.ldr; p.Qr += (size_t)r0_ * p.nh * p.hd; p.Iqn += (size_t)r0_ * p.ih * p.ihd;\n"
          "p.kc = (u16*)M_.a[0]; p.vc = (u16*)M_.a[1]; p.ik = (u16*)M_.a[2]; p.kg = (float*)M_.a[3]; p.pos = w_.pos + 4 * s_;" },
        { "q4_qsc", "QselP", "__launch_bounds__(1024)",
          "const int s_ = w_.hdr[blockIdx.x]; const Q4MS M_ = w_.ms[s_]; const int r0_ = M_.r0, bx_ = blockIdx.x - r0_;\n"
          "p.Iqn += (size_t)r0_ * p.ih * p.ihd; p.scg += (size_t)r0_ * p.ldscg; p.kg = (const float*)M_.a[3]; p.pos = w_.pos + 4 * s_;" },
        { "q4_qsel", "QselP", "__launch_bounds__(1024)",
          "const int s_ = w_.hdr[blockIdx.x]; const Q4MS M_ = w_.ms[s_]; const int r0_ = M_.r0, bx_ = blockIdx.x - r0_;\n"
          "p.scg += (size_t)r0_ * p.ldscg; p.vis += (size_t)r0_ * p.ldvis; p.nvis += r0_; p.pos = w_.pos + 4 * s_;" },
#define Q4M_ATTN(DIV) \
          "const int s_ = w_.hdr[blockIdx.x / " DIV "]; const Q4MS M_ = w_.ms[s_]; const int r0_ = M_.r0, bx_ = blockIdx.x - r0_ * " DIV ";\n" \
          "p.Qr += (size_t)r0_ * p.nh * p.hd; p.q = q4m_sh(p.q, r0_); if (p.vis) { p.vis += (size_t)r0_ * p.ldvis; p.nvis += r0_; } p.sc += (size_t)r0_ * p.nh * p.maxk; p.part += (size_t)r0_ * p.nh * p.nbmax * p.hd; p.core += (size_t)r0_ * p.ldcore;\n" \
          "p.kc = (const u16*)M_.a[0]; p.vc = (const u16*)M_.a[1]; p.pos = w_.pos + 4 * s_;"
        { "q4_asc", "AttnP", "__launch_bounds__(1024)", Q4M_ATTN("p.nkv") },
        { "q4_asm", "AttnP", "__launch_bounds__(1024)", Q4M_ATTN("p.nh") },
        { "q4_aval", "AttnP", "__launch_bounds__(512)", Q4M_ATTN("p.nh") },
        { "q4_aout", "AttnP", "__launch_bounds__(512)", Q4M_ATTN("p.nh") },
#undef Q4M_ATTN
    };
    for (const K& k : ks) {
        const std::string b = q4_multi_body(s, k.name), n = k.name + 3;
        if (b.empty()) return "";
        o += "struct M_" + n + " { " + k.st + " p; Q4M_TAB };\nextern \"C\" __global__ void " + k.lb + " q4m_" + n + "(M_" + n + " w_) {\n" + k.st + " p = w_.p; " + k.pre + "\n" + b + "\n}\n";
    }
    return o;
}
enum { Q4M_GDN = 0, Q4M_PLE, Q4M_QPREP, Q4M_QSC, Q4M_QSEL, Q4M_ASC, Q4M_ASM, Q4M_AVAL, Q4M_AOUT, Q4M_GATH, Q4M_N };
static void q4_multi_funcs(GpuBackend& G, Q4Gpu& K) {
    static const char* nm[Q4M_N] = { "q4m_gdn", "q4m_ple_b", "q4m_qprep", "q4m_qsc", "q4m_qsel", "q4m_asc", "q4m_asm", "q4m_aval", "q4m_aout", "q4m_gath" };
    K.multi_ok = !Q4_METAL;
    for (int i = 0; i < Q4M_N; i++) if (Q4_METAL || G.api.cuModuleGetFunction(&K.f_m[i], K.mod, nm[i]) != 0) { K.f_m[i] = nullptr; K.multi_ok = false; }
}

// ---- the tables of a pass: [row -> conversation: 32 ints][position of each: 16 x 4 ints][records: blocks x 16]. Three sets
// (verification, commit, drafts), each with its pinned staging, so that a graph holds the addresses of its own.
struct Q4MtTab { CUdeviceptr dev = 0; uint8_t* h = nullptr; };
struct Q4Mt {
    int nblk = 0, ns = 1; size_t bytes = 0; Q4MtTab t[3]; int cur = 0;     // ns: conversations the launches cover (1, 2, 4, 8, 16)
    static const size_t HDR = 32 * 4 + Q4_GR * 16;
    CUdeviceptr hdr() const { return t[cur].dev; }
    CUdeviceptr pos() const { return t[cur].dev + 128; }
    CUdeviceptr ms(int blk) const { return t[cur].dev + (CUdeviceptr)(HDR + (size_t)blk * Q4_GR * sizeof(Q4MSH)); }
    int32_t* h_hdr() { return (int32_t*)t[cur].h; }
    int32_t* h_pos(int s) { return (int32_t*)(t[cur].h + 128) + 4 * s; }
    Q4MSH& h_ms(int blk, int s) { return ((Q4MSH*)(t[cur].h + HDR))[(size_t)blk * Q4_GR + s]; }
};
// blocks: the Gated DeltaNet slots, the attention slots (the MTP block's last), the PLE layer
static int q4_mt_attn(const Q4Model& m, int slot) { return m.n_gdn + slot; }
static int q4_mt_ple_blk(const Q4Model& m) { return m.n_gdn + m.n_qsa + (m.mtp_on ? 1 : 0); }
template <class PH> static Q4MWH<PH> q4_mt_w(const Q4Mt& t, const PH& p, int blk) { Q4MWH<PH> w{}; w.p = p; w.hdr = (q4p)t.hdr(); w.pos = (q4p)t.pos(); w.ms = (q4p)t.ms(blk); return w; }
static bool q4_mt_gdn(Q4Model& m, Q4GState& g, int k, GdnPH& p, int mode) {
    auto w = q4_mt_w(*g.mt, p, k); const fm_q4_config& c = m.c;
    return q4_launch(m, mode == 2 ? "q4_gdn_replay" : "q4_gdn", m.qg->f_m[Q4M_GDN], c.lin_nv, (unsigned)g.mt->ns, c.lin_dv, &w);
}
static bool q4_mt_ple(Q4Model& m, Q4GState& g, PleBPH& b) {
    auto w = q4_mt_w(*g.mt, b, q4_mt_ple_blk(m));
    return q4_launch(m, "q4_ple_b", m.qg->f_m[Q4M_PLE], (unsigned)std::min((b.HC + 255) / 256, std::max(1, m.gpu->sms) * 8), (unsigned)g.mt->ns, 256, &w);
}
static bool q4_mt_qsa(Q4Model& m, Q4GState& g, const Q4GLayer& D, int slot, int T, int t_out, CUdeviceptr aux, bool beyond, const QRedH& rq, const QRedH* rkv) {
    GpuBackend& G = *m.gpu; Q4Gpu& K = *m.qg; const fm_q4_config& c = m.c; const Q4Mt& t = *g.mt; const int blk = q4_mt_attn(m, slot);
    const int nh = c.n_heads, nkv = c.n_kv, hd = c.head_dim, QD = nh * hd, ihd = c.idx_hd, IQD = (c.idx_heads + 1) * ihd;
    QprepPH p{}; p.q = rq; p.k = rkv[0]; p.v = rkv[1]; p.IQ = g.IQ; p.ldiq = IQD; p.qn = D.q_norm; p.kn = D.k_norm; p.iqn = D.idx_qn; p.ikn = D.idx_kn;
    p.rope = aux + 16 + (CUdeviceptr)((size_t)c.ple_embed * 4); p.ldr = g.auxrec; p.Qr = g.QR; p.Iqn = g.IQN;
    p.T = T; p.nh = nh; p.nkv = nkv; p.hd = hd; p.rd = c.rot_dim; p.ih = c.idx_heads; p.ihd = ihd; p.G = c.idx_group; p.t_out = t_out; p.eps = c.eps;
    auto wp = q4_mt_w(t, p, blk);
    { Q4PScope ps(G, K, "q4_qprep"); void* args[] = { &wp };
      if (!G.check(G.launch(K.f_m[Q4M_QPREP], (unsigned)T, (unsigned)(nh + nkv + c.idx_heads + 1), 1, 32, 1, 1, 0, FM_SCOMP(G), args), "q4_qprep")) { set_err(G.err); return false; } G.n_launch++; }
    if (t_out >= T) return true;                             // caches only
    const int ldvis = c.idx_budget + c.idx_group, ldscg = g.max_ctx / c.idx_group + 1;
    if (beyond) {
        QselPH s{ g.IQN, 0, 0, 0, c.idx_heads, ihd, c.idx_group, c.idx_budget / c.idx_group, g.SCG, ldscg, g.VIS, g.NVIS, ldvis };
        auto ws = q4_mt_w(t, s, blk); const int cgc = std::min(ldscg, std::max(1, g.cg_cap));
        if (!q4_launch(m, "q4_qsc", K.f_m[Q4M_QSC], (unsigned)T, (unsigned)((cgc + 31) / 32), 1024, &ws) || !q4_launch(m, "q4_qsel", K.f_m[Q4M_QSEL], (unsigned)T, 1, 1024, &ws)) return false;
    }
    AttnPH4 a{}; a.Qr = g.QR; a.q = rq; a.vis = beyond ? g.VIS : 0; a.nvis = beyond ? g.NVIS : 0; a.ldvis = ldvis;
    a.t_out = 0; a.nh = nh; a.nkv = nkv; a.hd = hd; a.maxk = g.maxk; a.nbmax = g.nbmax; a.scale = 1.0f / sqrtf((float)hd); a.sc = g.ASC; a.part = g.APART; a.core = g.CORE; a.ldcore = QD;
    auto wa = q4_mt_w(t, a, blk);
    return q4_launch(m, "q4_asc", K.f_m[Q4M_ASC], T * nkv, (unsigned)((g.maxk + 31) / 32), 1024, &wa) && q4_launch(m, "q4_asm", K.f_m[Q4M_ASM], T * nh, 1, 1024, &wa)
        && q4_launch(m, "q4_aval", K.f_m[Q4M_AVAL], T * nh, (unsigned)g.nbmax, hd, &wa) && q4_launch(m, "q4_aout", K.f_m[Q4M_AOUT], T * nh, 1, hd, &wa);
}

static void q4_gborrow(Q4GState& a, Q4GState& b) {          // the caches and the recurrent states of two states, exchanged
    std::swap(a.conv, b.conv); std::swap(a.ssm, b.ssm); std::swap(a.bconv, b.bconv); std::swap(a.bssm, b.bssm); std::swap(a.trx, b.trx); std::swap(a.tra, b.tra); std::swap(a.trb, b.trb);
    std::swap(a.kc, b.kc); std::swap(a.vc, b.vc); std::swap(a.ik, b.ik); std::swap(a.kg, b.kg); std::swap(a.pconv, b.pconv); std::swap(a.bpconv, b.bpconv); std::swap(a.kg_cap, b.kg_cap);
}
// ---- the group
struct Q4Group {
    Q4Model* m = nullptr; Q4State S;                         // S.g: the pass buffers of 16 rows (no state of its own)
    Q4State rd;                                              // rd.g: the pass and block buffers of the reader (no state of its own)
    Q4Mt mt; CUdeviceptr MY = 0, IDX = 0; int32_t* idx_h = nullptr;
    std::vector<Q4State*> last; std::vector<int> last_r0, last_T;     // the conversations of the last verification pass
    std::vector<Q4State*> my;                                // whose streams the rows of MY are (the last drafts)
};
static const char* Q4_GROUP_ERR = "group passes: 1 .. 16 conversations and 1 .. 16 rows, at most 8 per conversation";
static int q4_mt_bucket(int n) { int b = 1; while (b < n) b *= 2; return b; }
static bool q4_vm_state(Q4Model& m, Q4State& S) {           // the caches of a light state
    GpuBackend& G = *m.gpu; const fm_q4_config& c = m.c; Q4GState& g = *S.g; const size_t KVD = (size_t)c.n_kv * c.head_dim, mctx = (size_t)S.max_ctx;
    if (S.vm) { for (size_t k = 0; k < g.kc.size(); k++) { const Q4VmBuf* b = &S.vm->b[4 * k]; g.kc[k] = b[0].va; g.vc[k] = b[1].va; g.ik[k] = b[2].va; g.kg[k] = b[3].va; } return true; }
    for (size_t k = 0; k < g.kc.size(); k++)
        if (!q4_galloc(G, g.allocs, g.kc[k], mctx * KVD * 2, &g.dev_bytes) || !q4_galloc(G, g.allocs, g.vc[k], mctx * KVD * 2, &g.dev_bytes) || !q4_galloc(G, g.allocs, g.ik[k], mctx * c.idx_hd * 2, &g.dev_bytes)
            || !q4_galloc(G, g.allocs, g.kg[k], (mctx / c.idx_group + 1) * c.idx_hd * 4, &g.dev_bytes)) return false;
    return true;
}
static void q4_group_free(Q4Group* g) {
    if (!g) return;
    if (g->S.g) g->S.g->mt = nullptr;
    q4_gstate_free(g->S); q4_gstate_free(g->rd); delete g;
}
// a group for conversations of at most max_ctx positions each
FM_API void* fm_q4_group_new(void* p, int max_ctx) {
    Q4Model& m = Q4(p);
    if (!q4_gpu_on(m) || !m.qg->multi_ok) { set_err("group passes need the CUDA graph"); return nullptr; }
    if (m.qg->od) { set_err("group passes: no experts loaded on demand (a smaller context, or fewer programs open)"); return nullptr; }
    if (max_ctx < 1) { set_err("bad context size"); return nullptr; }
    GpuBackend& G = *m.gpu;
    if (!G.check(G.api.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return nullptr; }
    auto* gr = new Q4Group(); gr->m = &m; gr->S.max_ctx = max_ctx; gr->rd.max_ctx = max_ctx;
    auto fail = [&]() -> void* { const std::string e = g_err; q4_group_free(gr); set_err(e); return nullptr; };
    if (!q4_gstate_alloc(m, gr->S, 2, Q4_GR) || !q4_gstate_alloc(m, gr->rd, 2, Q4_TG)) return fail();
    Q4GState& g = *gr->S.g; gr->rd.g->no_graph = true; g.graph_after = std::max(0, q4_env_int("FORMIC_Q4_GROUP_CAPTURE", 3));
    // 2 048 tokens read at once at most when the experts come over the bus: as fast as 4 096 (1 019 against 1 017 tokens/s, RTX 3060), and the
    // buffers leave 0.26 GB more to the experts of the answers being written
    if (m.qg->xc) gr->rd.g->s_most = std::max(1024, q4_env_int("FORMIC_Q4_GROUP_READ", 2048));
    const size_t HC = (size_t)m.c.hc_count * m.c.hidden; Q4Mt& t = gr->mt; t.nblk = q4_mt_ple_blk(m) + 1; t.bytes = Q4Mt::HDR + (size_t)t.nblk * Q4_GR * sizeof(Q4MSH);
    if (!q4_galloc(G, g.allocs, gr->MY, (size_t)Q4_GR * HC * 4, &g.dev_bytes) || !q4_galloc(G, g.allocs, gr->IDX, 64 * 4, &g.dev_bytes)) return fail();
    auto pin = [&](size_t n) -> void* { void* h = nullptr; if (!G.check(G.api.cuMemAllocHost(&h, n), "pinned host buffer")) { set_err(G.err); return nullptr; } g.pinned.push_back(h); memset(h, 0, n); return h; };
    gr->idx_h = (int32_t*)pin(64 * 4); if (!gr->idx_h) return fail();
    for (auto& tb : t.t) { if (!q4_galloc(G, g.allocs, tb.dev, t.bytes, &g.dev_bytes)) return fail(); tb.h = (uint8_t*)pin(t.bytes); if (!tb.h) return fail(); }
    g.mt = &t; g.pend = 0; g.last_T = 0;
    return gr;
}
FM_API void fm_q4_group_free(void* grp) { q4_group_free((Q4Group*)grp); }
// the rows one reading of the group can take (the buffers it found room for; 0: not made yet)
FM_API int fm_q4_group_rows(void* grp) { Q4Group& gr = *(Q4Group*)grp; return gr.rd.g ? (int)gr.rd.g->s_rows : 0; }
FM_API double fm_q4_group_bytes(void* grp) { Q4Group& gr = *(Q4Group*)grp; return (double)(gr.S.g ? gr.S.g->dev_bytes : 0) + (double)(gr.rd.g ? gr.rd.g->dev_bytes : 0); }
// a conversation of a group (freed, saved, forked, parked by the functions of the ordinary states)
FM_API void* fm_q4_state_new_light(void* p, int max_ctx) {
    void* s = fm_q4_state_new(p, max_ctx); if (!s) return nullptr;
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; S.light = true;
    if (!q4_gstate_ready(m, S)) { const std::string e = g_err; fm_q4_state_free(s); set_err(e); return nullptr; }
    return s;
}
// the pass buffers of the reader with the state of a conversation, for the time of a reading
struct Q4Borrow {
    Q4State& S; Q4GState *own, *r;
    static void sw(Q4GState& a, Q4GState& b) { q4_gborrow(a, b); }
    Q4Borrow(Q4Group& gr, Q4State& s) : S(s), own(s.g), r(gr.rd.g) { sw(*own, *r); S.g = r; r->last_T = 0; r->pend = 0; }
    ~Q4Borrow() { S.g = own; sw(*own, *r); own->last_T = 0; own->pend = 0; r->last_T = 0; }
};
// feeds n tokens to a light state (fm_q4_feed with the buffers of the reader)
FM_API int fm_q4_group_read(void* p, void* grp, void* s, const int32_t* tokens, int n, int next_tok) {
    Q4Model& m = Q4(p); Q4Group& gr = *(Q4Group*)grp; Q4State& S = *(Q4State*)s;
    if (!S.light || !S.g) { set_err("group: not a conversation of a group"); return -1; }
    if (S.g->pend) { set_err("a verification pass is pending"); return -1; }
    Q4Borrow b(gr, S); return fm_q4_feed(p, s, tokens, n, next_tok);
}
static bool q4_group_check(Q4Model& m, Q4Group& gr, int n, void* const* states);
// One reading of several conversations: counts[i] tokens (a multiple of 16) of tokens for states[i], next_tok[i] = the token that
// follows them. got[i]: how many of them were read (a block does not cross the start of the indexer nor a growth of its grid:
// 0 .. counts[i], what is left goes in the next call, or by a pass of the group when nothing could be read). Layer by layer, so that the experts of a layer come over the bus once for all of them; cb(arg, layer) after each
// layer: passes of the group may run there (for other conversations), 0 = go on. Returns the rows read, 0 when this cannot be
// done here (nothing was read: fm_q4_group_read then), -1 on an error, -2 when cb stopped it (the conversations read are void).
FM_API int fm_q4_group_sweep(void* p, void* grp, int n, void* const* states, const int32_t* tokens, const int32_t* counts, const int32_t* next_tok, int32_t* got, int (*cb)(void*, int), void* arg) {
    Q4Model& m = Q4(p); Q4Group& gr = *(Q4Group*)grp; const fm_q4_config& c = m.c;
    if (!q4_group_check(m, gr, n, states)) return -1;
    Q4Sweep sw; sw.cb = cb; sw.arg = arg; std::vector<int> Ns; std::vector<int32_t> nx, tk; int rows = 0; Q4State& R = gr.rd;
    for (int i = 0; i < n; i++) {
        Q4State& S = *(Q4State*)states[i];
        if (S.g->pend || S.spec_n) { set_err("a verification pass is pending"); return -1; }
        if (counts[i] < 16 || counts[i] % 16) { set_err("group reading: a multiple of 16 tokens per conversation"); return -1; }
        if (S.pos + counts[i] > S.max_ctx) { set_err("context full: " + std::to_string(S.pos + counts[i]) + " positions for a conversation of " + std::to_string(S.max_ctx) + " (no silent truncation)"); return -1; }
        if (m.mtp_on && (S.mtp_n != S.pos || next_tok[i] < 0 || next_tok[i] >= c.vocab)) { set_err("feed: the MTP cache must follow the state and the next token must be given"); return -1; }
        rows += counts[i];
    }
    R.pos = 0; if (rows >= 2 * Q4_TG) q4_read_fit(m, R);
    const int rb = q4_read_block_of(m, R), glim = q4_read_layers_of(m, R); if (rb < 16 || rows > glim) { set_err("group reading: " + std::to_string(rows) + " rows, blocks of " + std::to_string(rb) + ", at most " + std::to_string(glim) + " rows at once"); return 0; }
    for (int i = 0, t0 = 0; i < n; t0 += counts[i++]) {
        Q4State& S = *(Q4State*)states[i]; int u = 0;
        while (u < counts[i]) {                                  // the blocks of fm_q4_feed
            const int left = counts[i] - u; int p2 = 64; while (p2 * 2 <= left && p2 * 2 <= rb) p2 *= 2;
            int N = left >= rb ? rb : left >= 64 ? p2 : left / 16 * 16;
            while (N && !q4_gblock_fits(m, S, S.pos + u, N)) N = N > 64 ? 64 : N > 16 ? 16 : 0;
            if (!N) break;
            Ns.push_back(N); sw.who.push_back(&S); sw.at.push_back(u); u += N;
        }
        got[i] = u; for (int t = 0; t < u; t++) { tk.push_back(tokens[t0 + t]); nx.push_back(t + 1 < counts[i] ? tokens[t0 + t + 1] : next_tok[i]); }
    }
    rows = (int)tk.size(); if (!rows) return 0;
    int r; { Q4TopkScope ks(m, q4_read_topk(m)); r = q4_gsuper(m, R, tk.data(), Ns, m.mtp_on ? nx.data() : nullptr, &sw); }
    if (r < 0) return r;
    if (r > 0) { set_err("group reading: the reader cannot read by blocks here (" + std::to_string(r) + ")"); return 0; }
    for (int i = 0, t0 = 0; i < n; t0 += counts[i++]) {
        Q4State& S = *(Q4State*)states[i]; if (!got[i]) continue;
        S.pos += got[i]; q4_ctx_push(S, tokens + t0, got[i]); if (m.mtp_on) S.mtp_n += got[i]; S.g->last_T = 0;
    }
    R.pos = 0; return rows;
}
// the tables of set `set`: conversation i of the pass keeps rows [r0[i], r0[i] + T[i]), mode[i] for its recurrent blocks (0 plain,
// 1 verification, 2 replay), entries from pos[i]
static void q4_mt_fill(Q4Model& m, Q4Group& gr, int set, int n, Q4State* const* st, const int* r0, const int* T, const int* mode, const int* pos, int slot_lo, int slot_hi, bool rec) {
    Q4Mt& t = gr.mt; t.cur = set; t.ns = q4_mt_bucket(n); memset(t.t[set].h, 0, t.bytes);
    for (int s = 0; s < n; s++) {
        const Q4GState& g = *st[s]->g;
        if (pos) { t.h_pos(s)[0] = pos[s]; for (int i = 0; i < T[s]; i++) t.h_hdr()[r0[s] + i] = s; }
        const auto put = [&](int blk, std::initializer_list<CUdeviceptr> a) { Q4MSH& r = t.h_ms(blk, s); int i = 0; for (CUdeviceptr v : a) r.a[i++] = (q4p)v; r.T = (int16_t)T[s]; r.mode = (int16_t)mode[s]; r.r0 = (int16_t)r0[s]; };
        if (rec) {
            for (int k = 0; k < m.n_gdn; k++) put(k, { g.conv[k], g.ssm[k], g.bconv[k], g.bssm[k], g.trx[k], g.tra[k], g.trb[k] });
            put(q4_mt_ple_blk(m), { g.pconv, g.bpconv });
        }
        for (int k = slot_lo; k < slot_hi; k++) put(q4_mt_attn(m, k), { g.kc[k], g.vc[k], g.ik[k], g.kg[k] });
    }
}
static bool q4_mt_up(Q4Model& m, Q4Mt& t) {                 // (inside the graph of the pass)
    GpuBackend& G = *m.gpu; return G.check(G.api.cuMemcpyHtoDAsync(t.t[t.cur].dev, t.t[t.cur].h, t.bytes, FM_SCOMP(G)), "group tables upload") || (set_err(G.err), false);
}
static bool q4_group_check(Q4Model& m, Q4Group& gr, int n, void* const* states) {
    if (n < 1 || n > Q4_GR) { set_err(Q4_GROUP_ERR); return false; }
    for (int i = 0; i < n; i++) {
        const Q4State* S = (const Q4State*)states[i];
        if (!S || !S->light || !S->g || S->max_ctx > gr.S.max_ctx) { set_err("group: not a conversation of this group"); return false; }
        for (int j = 0; j < i; j++) if (states[j] == states[i]) { set_err("group: the same conversation twice"); return false; }
    }
    (void)m; return true;
}
struct Q4Exact { Q4Exact() { q4_tl_exact = true; } ~Q4Exact() { q4_tl_exact = false; } };
// a verification pass of n conversations: counts[i] tokens of tokens (one after the other) for states[i], the K best logits of
// every row -> tkv / tki [rows x K]. fm_q4_group_commit then keeps the first keep[i] tokens of each. Returns the rows.
FM_API int fm_q4_group_verify(void* p, void* grp, int n, void* const* states, const int32_t* tokens, const int32_t* counts, int K, float* tkv, int32_t* tki) {
    Q4Model& m = Q4(p); Q4Group& gr = *(Q4Group*)grp; const fm_q4_config& c = m.c; GpuBackend& G = *m.gpu; Q4GState& g = *gr.S.g;
    const int H = c.hidden, hc = c.hc_count, PE = c.ple_embed;
    if (!q4_topk_arg(m, K) || !q4_topk_ok(m, K) || !q4_group_check(m, gr, n, states)) return -1;
    int R = 0, r0[Q4_GR], T[Q4_GR], mode[Q4_GR], pos[Q4_GR]; Q4State* st[Q4_GR]; bool beyond = false; int top = 0;
    for (int i = 0; i < n; i++) {
        Q4State& S = *(Q4State*)states[i]; st[i] = &S; T[i] = counts[i]; r0[i] = R; R += T[i]; pos[i] = S.pos;
        if (T[i] < 1 || T[i] > Q4_TG || R > Q4_GR) { set_err(Q4_GROUP_ERR); return -1; }
        if (S.g->pend) { set_err("a verification pass is already pending"); return -1; }
        if (S.pos + T[i] > S.max_ctx) { set_err("context full: " + std::to_string(S.pos + T[i]) + " positions for a conversation of " + std::to_string(S.max_ctx) + " (no silent truncation)"); return -1; }
        mode[i] = T[i] > 1 ? 1 : 0;                          // one row: always kept, nothing to save
        beyond = beyond || S.pos + T[i] - 1 >= c.idx_budget + c.idx_group - 1; top = std::max(top, S.pos + T[i]);
    }
    for (int t = 0; t < R; t++) if (tokens[t] < 0 || tokens[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    double* tm = m.qg->tm; const double tp0 = now_s(); Q4Exact ex; Q4XhPass awake(m);
    if (!q4_xc_carve_take(m, g, false)) return -1;
    for (int i = 0; i < n; i++) if (!q4_kv_need(m, *st[i], pos[i] + T[i])) return -1;
    // the inputs: embeddings, PLE rows and rope records of every row
    std::vector<float> E((size_t)R * H); q4_embed(m, tokens, R, E.data());
    for (int i = 0; i < n; i++) q4_mm_embed(m, *st[i], pos[i], T[i], E.data() + (size_t)r0[i] * H);
    for (int t = 0; t < R; t++) for (int s = 0; s < hc; s++) memcpy(g.x_h + ((size_t)t * hc + s) * H, E.data() + (size_t)t * H, sizeof(float) * H);
    memset(g.aux_h, 0, 16); float* rec = (float*)(g.aux_h + 16);
    if (c.ple_layer > 0 && c.ple_layer <= c.n_layers) {
        if (!m.ple.codes) { set_err("the PLE table is not attached (fm_q4_ple_open)"); return -1; }
        const double tr0 = now_s(); std::vector<float> rows((size_t)R * PE);
        const int32_t *tk[Q4_GR], *cx[Q4_GR]; for (int i = 0; i < n; i++) { tk[i] = tokens + r0[i]; cx[i] = st[i]->ctx; }
        q4_ple_ask(m, n, tk, T, cx);
        for (int i = 0; i < n; i++) q4_ple_rows(m, tokens + r0[i], T[i], st[i]->ctx, rows.data() + (size_t)r0[i] * PE, true);
        tm[1] += now_s() - tr0;
        for (int t = 0; t < R; t++) memcpy(rec + (size_t)t * g.auxrec, rows.data() + (size_t)t * PE, sizeof(float) * PE);
    }
    for (int i = 0; i < n; i++) for (int t = 0; t < T[i]; t++) q4_rope_rec(m, *st[i], pos[i] + t, pos[i] + t, rec + (size_t)(r0[i] + t) * g.auxrec + PE);
    q4_mt_fill(m, gr, 0, n, st, r0, T, mode, pos, 0, m.n_qsa, true);
    const int cgb = q4_cg_bucket(g, top / c.idx_group + 1);
    const uint64_t key = (uint64_t)R | ((uint64_t)gr.mt.ns << 8) | ((uint64_t)(beyond ? 1 : 0) << 17) | ((uint64_t)K << 32) | ((uint64_t)cgb << 44);
    const double tp1 = now_s(); tm[0] += tp1 - tp0;
    if (!q4_graph_run(m, g, key, [&] { return q4_mt_up(m, gr.mt) && q4_gpass(m, gr.S, R, true, R, beyond, 0, c.n_layers, K); })) return -1;
    G.n_sync++; const double tp2 = now_s(); tm[2] += tp2 - tp1;
    if (!G.check(G.api.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    tm[3] += now_s() - tp2; tm[8] += 1;
    if (!q4_fk_ok(m) || !q4_xh_ok(m)) return -1;
    if (tkv) memcpy(tkv, g.tkv_h, sizeof(float) * R * K);
    if (tki) memcpy(tki, g.tki_h, sizeof(int32_t) * R * K);
    gr.last.assign(st, st + n); gr.last_r0.assign(r0, r0 + n); gr.last_T.assign(T, T + n); g.last_T = R; gr.my.clear();
    for (int i = 0; i < n; i++) { st[i]->g->pend = T[i]; st[i]->g->pend_tok.assign(tokens + r0[i], tokens + r0[i] + T[i]); }
    return R;
}
static int q4_group_find(const std::vector<Q4State*>& v, const Q4State* S) { for (size_t i = 0; i < v.size(); i++) if (v[i] == S) return (int)i; return -1; }
// keeps the first keep[i] tokens of the last verification pass for states[i] (each of them pending)
FM_API int fm_q4_group_commit(void* p, void* grp, int n, void* const* states, const int32_t* keep) {
    Q4Model& m = Q4(p); Q4Group& gr = *(Q4Group*)grp; Q4GState& g = *gr.S.g; Q4Gpu& K = *m.qg;
    if (!q4_group_check(m, gr, n, states)) return -1;
    int nr = 0, r0[Q4_GR], T[Q4_GR], mode[Q4_GR]; Q4State* st[Q4_GR];
    for (int i = 0; i < n; i++) {
        Q4State& S = *(Q4State*)states[i]; const int j = q4_group_find(gr.last, &S);
        if (j < 0 || !S.g->pend) { set_err("no verification pass is pending"); return -1; }
        if (keep[i] < 1 || keep[i] > S.g->pend) { set_err("bad commit length"); return -1; }
        if (keep[i] < S.g->pend) { st[nr] = &S; r0[nr] = gr.last_r0[j]; T[nr] = keep[i]; mode[nr] = 2; nr++; }
    }
    if (nr) {                                                // the states of those whose drafts were not all kept: replayed from the saved ones
        const double tc0 = now_s(); Q4Exact ex;
        q4_mt_fill(m, gr, 1, nr, st, r0, T, mode, nullptr, 0, 0, true);
        if (!q4_graph_run(m, g, (2ull << 40) | (uint64_t)gr.mt.ns, [&] {
                if (!q4_mt_up(m, gr.mt)) return false;
                for (int i = 0; i < m.c.n_layers; i++) {
                    const Q4Layer& Ly = m.L[i]; K.tag = "commit:";
                    if (Ly.ple && !q4_ple_g(m, g, K.L[i], g.X, 1, g.AUX, 2)) return false;
                    if (!Ly.attn && !q4_gdn_g(m, g, Ly, K.L[i], g.MIXED, 1, 2, nullptr)) return false;
                }
                return true; })) return -1;
        // (no wait: the staging of the replay is its own, and the next pass of the group synchronises before it is written again)
        K.tm[7] += now_s() - tc0; K.tm[10] += 1;
    }
    for (int i = 0; i < n; i++) { Q4State& S = *(Q4State*)states[i]; S.pos += keep[i]; q4_ctx_push(S, S.g->pend_tok.data(), keep[i]); S.g->pend = 0; }
    return n;
}
// the MTP entries of n conversations: next_tok holds counts[i] tokens for states[i], which follow the rows row0[i] .. of its part of
// the last verification pass; row0[i] < 0 for all of them: chained drafts (one token each, on the streams of the last call). Then,
// for those with want[i], the K best logits of the block after their last token -> tkv / tki [n x K]. Returns 1.
FM_API int fm_q4_group_feed(void* p, void* grp, int n, void* const* states, const int32_t* row0, const int32_t* next_tok, const int32_t* counts, const int32_t* want, int K, float* tkv, int32_t* tki) {
    Q4Model& m = Q4(p); Q4Group& gr = *(Q4Group*)grp; const fm_q4_config& c = m.c; GpuBackend& G = *m.gpu; CudaApi& a = G.api; Q4Gpu& Kg = *m.qg; Q4GState& g = *gr.S.g;
    const int H = c.hidden, hc = c.hc_count, HC = hc * H;
    if (!m.mtp_on) return 0;
    if (!q4_topk_arg(m, K) || !q4_topk_ok(m, K) || !q4_group_check(m, gr, n, states)) return -1;
    int R = 0, no = 0, r0[Q4_GR], T[Q4_GR], mode[Q4_GR], pos[Q4_GR], src[Q4_GR], out[Q4_GR]; Q4State* st[Q4_GR]; bool beyond = false; int top = 0; const bool chain = row0[0] < 0;
    for (int i = 0; i < n; i++) {
        Q4State& S = *(Q4State*)states[i]; st[i] = &S; T[i] = counts[i]; r0[i] = R; mode[i] = 0; pos[i] = S.mtp_n;
        if (T[i] < 1 || T[i] > Q4_TG || R + T[i] > Q4_GR || (row0[i] < 0) != chain || (chain && T[i] != 1)) { set_err(Q4_GROUP_ERR); return -1; }
        const int j = q4_group_find(chain ? gr.my : gr.last, &S);
        if (j < 0 || (!chain && row0[i] + T[i] > gr.last_T[j])) { set_err("MTP: stream rows out of the last pass"); return -1; }
        if (S.mtp_n + T[i] > S.max_ctx) { set_err("context full (MTP cache)"); return -1; }
        for (int t = 0; t < T[i]; t++) src[R + t] = chain ? j : gr.last_r0[j] + row0[i] + t;
        R += T[i]; if (!want || want[i]) out[no++] = R - 1;
        beyond = beyond || S.mtp_n + T[i] - 1 >= c.idx_budget + c.idx_group - 1; top = std::max(top, S.mtp_n + T[i]);
    }
    for (int t = 0; t < R; t++) if (next_tok[t] < 0 || next_tok[t] >= c.vocab) { set_err("token id out of range"); return -1; }
    double* tm = Kg.tm; const double tq0 = now_s(); Q4Exact ex;
    for (int i = 0; i < n; i++) if (!q4_kv_need(m, *st[i], pos[i] + T[i])) return -1;
    q4_embed(m, next_tok, R, g.me_h); memset(g.maux_h, 0, 16); float* rec = (float*)(g.maux_h + 16);
    for (int i = 0; i < n; i++) for (int t = 0; t < T[i]; t++) q4_rope_rec(m, *st[i], pos[i] + t, pos[i] + t + 1, rec + (size_t)(r0[i] + t) * g.auxrec + c.ple_embed);
    for (int t = 0; t < R; t++) gr.idx_h[t] = src[t];
    for (int i = 0; i < no; i++) gr.idx_h[32 + i] = out[i];
    q4_mt_fill(m, gr, 2, n, st, r0, T, mode, pos, m.n_qsa, m.n_qsa + 1, false);
    const int cgb = q4_cg_bucket(g, top / c.idx_group + 1);
    const uint64_t key = (1ull << 40) | (uint64_t)R | ((uint64_t)no << 8) | ((uint64_t)(beyond ? 1 : 0) << 17) | ((uint64_t)(chain ? 1 : 0) << 18) | ((uint64_t)K << 32) | ((uint64_t)cgb << 44);
    const double tq1 = now_s(); tm[4] += tq1 - tq0;
    auto gath = [&](CUdeviceptr s, CUdeviceptr d, int at, int rows) { struct { q4p src, dst, idx; int32_t n, w; } q{ (q4p)s, (q4p)d, (q4p)(gr.IDX + (CUdeviceptr)at * 4), rows, HC }; return q4_launch(m, "q4_gath", Kg.f_m[Q4M_GATH], (unsigned)rows, (unsigned)((HC + 255) / 256), 256, &q); };
    if (!q4_graph_run(m, g, key, [&] {
            if (!q4_mt_up(m, gr.mt) || !G.check(a.cuMemcpyHtoDAsync(gr.IDX, gr.idx_h, 64 * 4, FM_SCOMP(G)), "MTP inputs upload") || !G.check(a.cuMemcpyHtoDAsync(g.ME, g.me_h, (size_t)R * H * 4, FM_SCOMP(G)), "MTP inputs upload")
                || !G.check(a.cuMemcpyHtoDAsync(g.MAUX, g.maux_h, 16 + (size_t)R * g.auxrec * 4, FM_SCOMP(G)), "MTP inputs upload")) { if (!G.err.empty()) set_err(G.err); return false; }
            Kg.tag = "mtp:";
            if (!gath(chain ? gr.MY : g.X, g.MSIN, 0, R)) return false;
            MtpInPH in{ g.MSIN, g.ME, Kg.mtp_nh, Kg.mtp_ne, g.HNM, g.EN, H, hc, c.eps };
            { Q4PScope ps(G, Kg, "q4_mtp_in"); void* args[] = { &in };
              if (!G.check(G.launch(Kg.f_mtp_in, (unsigned)R, (unsigned)(hc + 1), 1, 256, 1, 1, 0, FM_SCOMP(G), args), "q4_mtp_in")) { set_err(G.err); return false; } G.n_launch++; }
            const int per = std::max(1, 32 / hc);            // rows whose hc streams make one exact product (32 at most)
            for (int t0 = 0; t0 < R; t0 += per) {
                const int Tn = std::min(per, R - t0); const CUdeviceptr r = (CUdeviceptr)t0;
                QJ je{ m.mtp_fce, g.EN + r * H * 4, H, g.YA, g.PA }, jh{ m.mtp_fch, g.HNM + r * HC * 4, H, g.YB, g.PB }; QRedH re, rh;
                if (!q4_lin(m, "lin_mtp_fc", &je, 1, Tn, &re) || !q4_lin(m, "lin_mtp_fc", &jh, 1, Tn * hc, &rh)) return false;
                MtpAddPH ad{ rh, re, g.MX + r * HC * 4, H, hc, Tn };
                if (!q4_launch(m, "q4_mtp_add", Kg.f_mtp_add, (unsigned)(((size_t)Tn * HC + 255) / 256), 1, 256, &ad)) return false;
            }
            const Q4Layer& Ly = m.mtpL; const Q4GLayer& D = Kg.mtp; Q4Inj prev; QRedH rb{};
            if (!q4_hcx(m, g, prev, g.MX, R, D.hca.norm, D.hca.inj, g.INJ[0], Ly.hca, g.MIXED)) return false;
            if (!q4_qsa_g(m, g, Ly, D, m.n_qsa, g.MIXED, R, no ? 0 : R, g.MAUX, beyond, rb)) return false;
            if (!no) return true;
            prev.mode = 1; prev.o = rb; prev.injw = g.INJ[0];
            if (!q4_hcn_g(m, g, prev, g.MX, R, 0, 0, 0, false) || !gath(g.MX, gr.MY, 32, no)) return false;   // then the last row of each only
            if (!q4_hcx(m, g, Q4Inj{}, gr.MY, no, D.hcm.norm, D.hcm.inj, g.INJ[1], Ly.hcm, g.MIXED)) return false;
            if (!q4_moe_g(m, g, Ly, D, g.MIXED, no, prev, g.INJ[1])) return false;
            if (!q4_hcn_g(m, g, prev, gr.MY, no, Kg.mtp_mixer.norm, 0, 0) || !q4_hc_g(m, g, m.mtp_mixer, no, g.MIXF)) return false;
            return q4_head_g(m, g, g.MIXF, no) && q4_topk_g(m, g, no, K); })) return -1;
    G.n_sync++; const double tq2 = now_s(); tm[5] += tq2 - tq1;
    if (!G.check(a.cuStreamSynchronize(FM_SCOMP(G)), "synchronize")) { set_err(G.err); return -1; }
    tm[6] += now_s() - tq2; tm[9] += 1;
    if (!q4_fk_ok(m)) return -1;
    if (no) gr.my.clear();
    for (int i = 0, o = 0; i < n; i++) {
        st[i]->mtp_n += T[i];
        if (want && !want[i]) continue;
        if (tkv) memcpy(tkv + (size_t)i * K, g.tkv_h + (size_t)o * K, sizeof(float) * K);
        if (tki) memcpy(tki + (size_t)i * K, g.tki_h + (size_t)o * K, sizeof(int32_t) * K);
        gr.my.push_back(st[i]); o++;
    }
    return 1;
}
