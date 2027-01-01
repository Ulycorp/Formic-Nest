// q4.inc -- Qwen4-35B-A3B (transformers 5.26 `qwen4_moe`, package "Formic V2") on the Formic core (included at the end of
// formic_core.cpp, after ink.inc). The Qwen3.5 graph (F1) and the Inkling graph are not touched: the Qwen4 model is a Model (so
// every generic entry point -- FV2 build / attach / verify, GPU placement, matrix access, fused decode + GEMV -- works on it)
// extended with its own layers, state and forward.
//
// This file: configuration, package loader (text model + optional MTP block + PLE table), the NATIVE CPU GRAPH (the numeric
// reference of the engine: every sum has a fixed order that the GPU kernels of q4_gpu.inc reproduce bit for bit), per-layer
// states, speculative verification passes with exact commit, the MTP drafter. Specification: formic/q4/ref.py (NumPy oracle,
// checked against transformers 5.26.0); criteria: docs/CRITERES_QWEN4.md.
//
// Numeric flow: the bf16 flow of transformers run with dtype=bfloat16 -- every tensor that is bfloat16 there is rounded to
// bfloat16 (RNE) at the same point; the fp32 islands (inside the RMS norms, router softmax, delta rule, attention softmax)
// stay fp32. Linear outputs are bf16(fp32 sum) in the segment order of the FV2-K index (R0 v3 contract of the GEMV kernels).
//
// Package layout (LUMEN_Q1_V3.1/formic_v2, directory `coeur/`): one .fe8 per E8 matrix, named by the Hugging Face parameter
// without `model.language_model.` and `.weight`; routed experts one file per expert (`...mlp.experts.gate_up_proj.<e>`
// [2 * inter, H], rows [0, inter) = gate, [inter, 2 * inter) = up; `...down_proj.<e>` [H, inter]); small tensors as
// `raw.bf16.model.language_model.<param>.raw`. MTP block (`annexes/mtp`): `mtp.<checkpoint name>.weight.fe8`,
// `raw.mtp.<name>.raw`. PLE table: fixed-width code file written by formic/q4/ple_table.py.

struct fm_q4_config {
    int32_t hidden, n_layers, vocab, n_heads, n_kv, head_dim, lin_nk, lin_nv, lin_dk, lin_dv, conv_k, n_exp, top_k, inter, shared_inter;
    int32_t hc_count, hc_lowrank, rot_dim, idx_heads, idx_kv, idx_hd, idx_budget, idx_group, ple_layer, ple_embed, ple_conv_k, ple_dil;
    int32_t gate_sigmoid, bf16_flow, pad[3];
    float eps, rope_theta, fpad[6];
    int32_t layer_is_attn[128];
};

// One hyper-connection (Qwen4MoeTextGatedResidual): hc_norm [hc * H], input_mix_weight_down [rank x hc * H] and
// input_mix_weight_up [hc * H x rank] (E8), block_inject_weight [hc x hc * H] (bf16, absent from the final mixers).
struct Q4HC { FE8 *down = nullptr, *up = nullptr; std::vector<float> norm, inject; };
struct Q4Layer {
    bool attn = false, ple = false; int idx = 0, slot = -1;                    // slot: index among the GDN layers / the QSA layers
    Q4HC hca, hcm;
    FE8 *qkv = nullptr, *z = nullptr, *out = nullptr;                          // Gated DeltaNet (linear_attention layers)
    std::vector<float> in_a, in_b, gnorm_w;                                    // in_proj_a / b [nv x H], norm [dv]
    Layer g1;                                                                  // conv_w [C x K], A_log, dt_bias for the gdn_* blocks of the core
    FE8 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;                // QSA (full_attention layers); q carries the output gate
    std::vector<float> q_norm, k_norm, idx_qk, idx_qn, idx_kn;                 // indexer: index_qk_proj [(heads + kv) * hd x H]
    FE8 *sg = nullptr, *su = nullptr, *sd = nullptr;                           // shared expert
    std::vector<FE8*> gu, dn;                                                  // routed experts: gate_up [2 * inter x H], down [H x inter]
    std::vector<float> router, shared_gate;                                    // router [n_exp x H], shared_expert_gate [H]
    std::vector<float> ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;   // PLE layer (one layer of the model)
    mutable std::vector<uint64_t> cnt;                                         // expert selections (for the hybrid placement)
};
// PLE n-gram table: E8 doubled codes at fixed width (int8), one step for the whole table; value = bf16(f32(code) * half_step)
struct Q4PleTable {
    MappedFile f; const int8_t* codes = nullptr; uint64_t rows = 0; int dim = 0, heads = 0, ngram = 0; float half_step = 0.f; int32_t eos = 0;
    std::vector<int64_t> sizes, offs; std::vector<uint64_t> mult;
};
// Pages of mapped files asked from the disk ahead of their use, all at once: a page fault reads one page and waits for it, so the
// 16 rows of a token cost 16 disk latencies one after the other (measured 2026-12-24, RTX 3060 PC with 32 GB and a SATA SSD:
// 0.5 ms per fault, 5 to 30 ms per writing pass out of 45 to 75). One thread of its own, started at the first request.
struct Q4PageIO {
    struct Range { void* a; size_t n; };                       // WIN32_MEMORY_RANGE_ENTRY
    std::thread th; std::mutex mu; std::condition_variable cv; std::vector<Range> q; bool stop = false, started = false;
    static void fetch(const Range* r, size_t n) {
        if (!n) return;
#ifdef _WIN32
        typedef BOOL (WINAPI *PrefetchFn)(HANDLE, ULONG_PTR, void*, ULONG);
        static const PrefetchFn f = (PrefetchFn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");      // Windows 8 and later
        if (f) f(GetCurrentProcess(), n, (void*)r, 0);
#else
        const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE) - 1;
        for (size_t i = 0; i < n; i++) { const uintptr_t a = (uintptr_t)r[i].a & ~pg; madvise((void*)a, ((uintptr_t)r[i].a + r[i].n - a + pg) & ~pg, MADV_WILLNEED); }
#endif
    }
    void post(const std::vector<Range>& r) {
        if (r.empty()) return;
        { std::lock_guard<std::mutex> l(mu); if (stop) return; q.insert(q.end(), r.begin(), r.end());
          if (!started) { started = true; th = std::thread([this] { run(); }); } }
        cv.notify_one();
    }
    void run() {
        std::vector<Range> w;
        for (;;) {
            { std::unique_lock<std::mutex> l(mu); cv.wait(l, [this] { return stop || !q.empty(); }); if (stop) return; w.swap(q); }
            fetch(w.data(), w.size()); w.clear();
        }
    }
    void end() { { std::lock_guard<std::mutex> l(mu); stop = true; } cv.notify_one(); if (th.joinable()) th.join(); }
};
struct Q4Gpu; struct Q4GState;
struct Q4Model : Model {
    fm_q4_config c{};
    std::vector<Q4Layer> L;
    Q4HC mixer;                                                                // hyper_connection_mixer before lm_head
    int n_gdn = 0, n_qsa = 0;
    bool mtp_on = false;                                                       // MTP block loaded (drafts only)
    Q4Layer mtpL; Q4HC mtp_mixer; FE8 *mtp_fce = nullptr, *mtp_fch = nullptr; std::vector<float> mtp_ne, mtp_nh;
    Q4PleTable ple;
    MappedFile emb; const uint16_t* emb_rows = nullptr;                        // dense embedding rows (bf16 bits), optional cache
    std::vector<float> ahead_ab, ahead_c;                                      // fitted correction of the estimate of the next layer's experts (fm_q4_set_ahead)
    double xc_bytes = 0;                                                       // VRAM of the cache of the tier-5 experts (0: what is free at setup minus the reserve)
    double od_bytes = 0, od_reserve = 0.35e9;                                  // VRAM of the on-demand expert cache (0: what is free at setup minus the reserve of a state)
    float spec_min_prob = 0.f;                                                 // drafts are chained while the product of their probabilities stays above
    int ple_par = -1; double ple_ema = 0; uint64_t ple_calls = 0;                                      // PLE rows read in parallel (-1: decided from the measured read time)
    Q4PageIO pio; int ple_ahead = -1;                                          // rows asked from the disk ahead (-1: FORMIC_Q4_PLE_AHEAD, else on Windows only)
    std::atomic<bool> ple_stop{ false }; std::thread ple_warm;                 // background warm-up of the table in the page cache
    Q4Gpu* qg = nullptr; bool use_gpu = false;                                 // GPU graph (q4_gpu.inc)
    int chunk = 64;                                                            // tokens per pass of a prefill (CPU graph)
    double t_hc = 0, t_gdn = 0, t_attn = 0, t_moe = 0, t_ple = 0, t_head = 0;
    // multimodal input: the vision tower (a Model of its own: its matrices are not part of the text graph nor of the GPU
    // placement), and the mRoPE sections (frequency j of the rotary dimension follows axis h when j % 3 == 1 and
    // j < 3 * mrope_h, axis w when j % 3 == 2 and j < 3 * mrope_w, axis t otherwise: Qwen4MoeTextRotaryEmbedding)
    std::unique_ptr<Model> vis; int vis_heads = 16; int mrope_h = 11, mrope_w = 10;
};
static inline Q4Model& Q4(void* p) { return *static_cast<Q4Model*>((Model*)p); }

// KV state of one QSA layer (or of the MTP block): keys / values / indexer keys as bf16 bits, one row per entry; group keys
// (mean of G indexer keys, normed, rotated at the group's first position) as bf16 values, written when a group completes
struct Q4Attn { std::vector<uint16_t> kc, vc, ik; std::vector<float> kg; };
struct Q4Trace { std::vector<float> x, a, b; };
struct Q4State;
static void q4_gstate_free(Q4State& S);
struct Q4State {
    int max_ctx = 0, pos = 0;
    int read_cap = 0;                                          // rows per prompt-reading block: 0 = the model's, -1 = pass by pass, else at most this
    std::vector<std::vector<float>> conv, ssm;                 // per GDN slot: conv inputs [(K-1) x C] oldest first, state [nv x dk x dv]
    std::vector<Q4Attn> at;                                    // per QSA slot; at[n_qsa] = MTP block
    std::vector<float> pconv;                                  // PLE: the previous (Kc-1) * dil normalised gated values [.. x hc * H]
    int32_t ctx[4] = { 0, 0, 0, 0 };                           // previous tokens, most recent first (n-gram context of the PLE table)
    // 3D rope positions (t, h, w): recorded for positions [0, mp.size() / 3) when a multimodal prompt was fed; a position
    // beyond is a text position: p + rdelta on the three axes (get_rope_index: rope_delta = max position + 1 - length)
    std::vector<int32_t> mp; int rdelta = 0;
    // image features waiting for their positions [mf_p0, mf_p0 + mf_idx.size()): row mf_idx[p - mf_p0] of mf_rows (or -1)
    // replaces the token embedding of position p
    int mf_p0 = 0; std::vector<int32_t> mf_idx; std::vector<float> mf_rows;
    std::vector<float> streams; int streams_n = 0;             // output of the last layer for the rows of the last pass [n x hc * H]
    int mtp_n = 0;                                             // entries of the MTP KV cache (entry j = position j + 1)
    std::vector<float> mtp_streams;                            // MTP block output streams of the last draft [hc * H] (chained drafts)
    // pending speculative verification (fm_q4_verify): what is needed to keep only the first n tokens of the pass
    int spec_n = 0; std::vector<std::vector<float>> s_conv, s_ssm; std::vector<Q4Trace> tr; std::vector<float> plog; std::vector<int32_t> s_tok;
    Q4GState* g = nullptr;                                     // device copy (GPU graph): authoritative when present
    struct Q4VmState* vm = nullptr;                            // the blocks of its caches (q4_vm.inc)
    bool light = false;                                        // a conversation decoded in group passes: its state only, no pass buffers (q4_multi.inc)
    // one snapshot (fm_q4_state_snapshot): position, MTP entries, n-gram context; host copies of the recurrent states when the
    // CPU graph holds them (the GPU graph keeps its copies on the device)
    int sn_pos = -1, sn_mtp = 0; int32_t sn_ctx[4] = { 0, 0, 0, 0 }; size_t sn_mp = 0; int sn_rdelta = 0; std::vector<std::vector<float>> sn_conv, sn_ssm; std::vector<float> sn_pconv;
    ~Q4State();
};

FM_API int fm_q4_api_version() { return 3; }

static const int Q4_KB = 128;                  // keys per block of the attention value sums (CPU and GPU order)
static const int Q4_TMAX = 64;                 // most tokens per pass

// sum of n values in the order one GPU warp computes it: 32 interleaved partials (x_i to partial i % 32), then the partials
// in ascending order
static inline float q4_sum32(const float* x, int n) {
    float p[32] = { 0 };
    for (int i = 0; i < n; i++) p[i & 31] = p[i & 31] + x[i];
    float s = p[0]; for (int k = 1; k < 32; k++) s = s + p[k];
    return s;
}
// raw small tensor from a file path ("<u2" = bf16 bits, "<f4"); dst as float
static bool q4_raw_file(const std::string& path, std::vector<float>& dst, size_t expect) {
    MappedFile f; if (!f.open(path)) { set_err("missing small tensor " + path); return false; }
    const uint8_t* b = f.data; uint64_t sz = f.size;
    if (sz < 14 || memcmp(b, "FE8RAW01", 8) != 0) { set_err("not a raw tensor: " + path); return false; }
    uint32_t crc; memcpy(&crc, b + 8, 4);
    if (crc32_buf(b + 12, sz - 12) != crc) { set_err("raw crc32 mismatch: " + path); return false; }
    uint64_t p = 12; uint8_t ld = b[p++]; std::string ty((const char*)b + p, ld); p += ld;
    uint8_t nd = b[p++]; uint64_t cnt = 1;
    for (int i = 0; i < nd; i++) { uint64_t s; memcpy(&s, b + p, 8); p += 8; cnt *= s; }
    const int es = ty == "<u2" ? 2 : ty == "<f4" ? 4 : 0;
    if (!es || p + es * cnt != sz) { set_err("unsupported raw tensor (dtype " + ty + ") " + path); return false; }
    if (expect && cnt != expect) { set_err("unexpected size for " + path); return false; }
    dst.resize(cnt);
    for (uint64_t i = 0; i < cnt; i++) { if (es == 2) { uint16_t v; memcpy(&v, b + p + 2 * i, 2); dst[i] = bf16tof(v); } else memcpy(&dst[i], b + p + 4 * i, 4); }
    return true;
}
// a whole E8 matrix decoded to its canonical bf16 weights (small matrices only: the MTP indexer projection)
static bool q4_dense_from_fe8(const std::string& path, std::vector<float>& dst, uint32_t rows, uint32_t n) {
    FE8 M; M.name = path; M.path = path;
    if (!parse_fe8(M, true)) return false;
    if (M.m != rows || M.n != n) { set_err("shape mismatch for " + path); return false; }
    dst.resize((size_t)rows * n); std::vector<int32_t> u(n);
    Dec d{ M.stream, 0, (int64_t)M.stream_len, 0, 0 }; dec_init(&d);
    for (uint32_t r = 0; r < rows; r++) { M.decode_row(&d, u.data()); M.canon_row(u.data(), r, dst.data() + (size_t)r * n); }
    return true;
}

static void* q4_load_impl(const char* pkg_dir, const char* cache_dir, const fm_q4_config* cfg, int n_threads, int page_bytes, int check_crc, const char* mtp_dir) {
    try {
        auto qm = std::make_unique<Q4Model>(); Q4Model& m = *qm;
        m.pkg = pkg_dir; m.cache = cache_dir; m.c = *cfg; m.graph_enabled = false;     // the Qwen3.5 GPU graph never runs here
        if (page_bytes > 0) m.page_bytes = (uint32_t)page_bytes;
        if (!init_counts(8 * 300)) { set_err("count table"); return nullptr; }
        const fm_q4_config& c = m.c; const int H = c.hidden, HC = c.hc_count * c.hidden;
        if (c.n_layers <= 0 || c.n_layers > 128 || c.head_dim > 512 || c.n_exp > 512 || c.top_k > c.n_exp || c.top_k > 64 || c.conv_k < 2 || c.conv_k > 16
            || c.hc_count < 1 || c.hc_count > 8 || c.lin_nv % c.lin_nk || c.n_heads % c.n_kv || c.rot_dim > c.head_dim || c.rot_dim % 2 || c.rot_dim > c.idx_hd
            || c.lin_dk > 256 || c.lin_dv > 256 || c.rot_dim > 256 || c.idx_hd > 512 || c.idx_group < 1 || c.idx_budget % c.idx_group || c.idx_kv != 1 || H % 8 || !c.bf16_flow
            || c.ple_conv_k > 8 || c.ple_dil > 8) {
            set_err("unsupported Qwen4 configuration"); return nullptr;
        }
        const std::string pkg = pkg_dir, mdir = mtp_dir ? mtp_dir : "";
        auto add = [&](const std::string& dir, const std::string& name, int kind) -> FE8* {
            auto M = std::make_unique<FE8>(); M->name = name; M->path = join_path(dir, name + ".fe8"); M->kind = kind;
            FE8* p = M.get(); m.mats.push_back(std::move(M)); return p;
        };
        const std::string P = "model.language_model.";
        const int KD = c.lin_nk * c.lin_dk, VD = c.lin_nv * c.lin_dv, CD = 2 * KD + VD, QD = c.n_heads * c.head_dim, KVD = c.n_kv * c.head_dim;
        const size_t IQN = (size_t)(c.idx_heads + c.idx_kv) * c.idx_hd;
        // one decoder layer: `e8` = prefix of the E8 names in `dir`, `suf` = their suffix ("" in the core, ".weight" in the MTP block),
        // rawf(param relative to the layer, dst, expected count)
        auto load_layer = [&](Q4Layer& Ly, const std::string& dir, const std::string& e8, const std::string& suf, const std::function<bool(const std::string&, std::vector<float>&, size_t)>& rawf, bool mtp) -> bool {
            auto hc = [&](const std::string& p, Q4HC& h) -> bool {
                h.down = add(dir, e8 + p + "input_mix_weight_down" + suf, K_OTHER); h.up = add(dir, e8 + p + "input_mix_weight_up" + suf, K_OTHER);
                return rawf(p + "hc_norm.weight", h.norm, HC) && rawf(p + "block_inject_weight.weight", h.inject, (size_t)c.hc_count * HC);
            };
            Ly.cnt.assign(c.n_exp, 0);
            if (!hc("attn_hyper_connection.", Ly.hca) || !hc("mlp_hyper_connection.", Ly.hcm)) return false;
            if (!Ly.attn) {
                const std::string a = "linear_attn.";
                Ly.qkv = add(dir, e8 + a + "in_proj_qkv" + suf, K_GDN_IN); Ly.z = add(dir, e8 + a + "in_proj_z" + suf, K_GDN_IN); Ly.out = add(dir, e8 + a + "out_proj" + suf, K_GDN_OUT);
                if (!rawf(a + "in_proj_a.weight", Ly.in_a, (size_t)c.lin_nv * H) || !rawf(a + "in_proj_b.weight", Ly.in_b, (size_t)c.lin_nv * H)
                    || !rawf(a + "conv1d.weight", Ly.g1.conv_w, (size_t)CD * c.conv_k) || !rawf(a + "A_log", Ly.g1.A_log, c.lin_nv)
                    || !rawf(a + "dt_bias", Ly.g1.dt_bias, c.lin_nv) || !rawf(a + "norm.weight", Ly.gnorm_w, c.lin_dv)) return false;
            } else {
                const std::string a = "self_attn.";
                Ly.q = add(dir, e8 + a + "q_proj" + suf, K_ATTN_QKV); Ly.k = add(dir, e8 + a + "k_proj" + suf, K_ATTN_QKV); Ly.v = add(dir, e8 + a + "v_proj" + suf, K_ATTN_QKV);
                Ly.o = add(dir, e8 + a + "o_proj" + suf, K_ATTN_O);
                if (!rawf(a + "q_norm.weight", Ly.q_norm, c.head_dim) || !rawf(a + "k_norm.weight", Ly.k_norm, c.head_dim)
                    || !rawf(a + "indexer.q_layernorm.weight", Ly.idx_qn, c.idx_hd) || !rawf(a + "indexer.k_layernorm.weight", Ly.idx_kn, c.idx_hd)) return false;
                if (mtp) {      // E8 in the MTP block: decoded once, used as a dense matrix like the core's raw tensor
                    if (!q4_dense_from_fe8(join_path(dir, e8 + a + "indexer.index_qk_proj" + suf + ".fe8"), Ly.idx_qk, (uint32_t)IQN, (uint32_t)H)) return false;
                } else if (!rawf(a + "indexer.index_qk_proj.weight", Ly.idx_qk, IQN * H)) return false;
            }
            const std::string e = "mlp.";
            Ly.sg = add(dir, e8 + e + "shared_expert.gate_proj" + suf, K_MLP_GU); Ly.su = add(dir, e8 + e + "shared_expert.up_proj" + suf, K_MLP_GU);
            Ly.sd = add(dir, e8 + e + "shared_expert.down_proj" + suf, K_MLP_DOWN);
            for (int x = 0; x < c.n_exp; x++) {
                Ly.gu.push_back(add(dir, e8 + e + "experts.gate_up_proj." + std::to_string(x), K_MLP_GU));
                Ly.dn.push_back(add(dir, e8 + e + "experts.down_proj." + std::to_string(x), K_MLP_DOWN));
            }
            if (!rawf(e + "gate.weight", Ly.router, (size_t)c.n_exp * H) || !rawf(e + "shared_expert_gate.weight", Ly.shared_gate, H)) return false;
            if (Ly.ple) {
                const std::string q = "ple.";
                if (!rawf(q + "key_proj.weight", Ly.ple_key, (size_t)HC * c.ple_embed) || !rawf(q + "value_proj.weight", Ly.ple_value, (size_t)H * c.ple_embed)
                    || !rawf(q + "norm_key.weight", Ly.ple_nk, HC) || !rawf(q + "norm_query.weight", Ly.ple_nq, HC) || !rawf(q + "norm_conv.weight", Ly.ple_nc, HC)
                    || !rawf(q + "conv1d.weight", Ly.ple_conv, (size_t)HC * c.ple_conv_k)) return false;
            }
            return true;
        };
        m.embed = add(pkg, "embed_tokens", K_OTHER); m.head = add(pkg, "lm_head", K_HEAD);
        m.mixer.down = add(pkg, "hyper_connection_mixer.input_mix_weight_down", K_OTHER); m.mixer.up = add(pkg, "hyper_connection_mixer.input_mix_weight_up", K_OTHER);
        if (!ink_raw(m.pkg, P + "hyper_connection_mixer.hc_norm.weight", m.mixer.norm, HC)) return nullptr;
        m.L.resize(c.n_layers);
        for (int i = 0; i < c.n_layers; i++) {
            Q4Layer& Ly = m.L[i]; const std::string p = "layers." + std::to_string(i) + ".";
            Ly.idx = i; Ly.attn = c.layer_is_attn[i] != 0; Ly.ple = (i + 1) == c.ple_layer; Ly.slot = Ly.attn ? m.n_qsa++ : m.n_gdn++;
            if (Ly.ple && Ly.attn) { set_err("PLE on a full_attention layer is not supported"); return nullptr; }
            if (!load_layer(Ly, pkg, p, "", [&](const std::string& q, std::vector<float>& d, size_t n) { return ink_raw(m.pkg, P + p + q, d, n); }, false)) return nullptr;
        }
        if (!mdir.empty()) {                     // MTP block: one QSA decoder layer + its own mixer + two projections
            Q4Layer& Ly = m.mtpL; Ly.idx = c.n_layers; Ly.attn = true; Ly.ple = false; Ly.slot = m.n_qsa;
            auto mraw = [&](const std::string& q, std::vector<float>& d, size_t n) { return q4_raw_file(join_path(mdir, "raw.mtp." + q + ".raw"), d, n); };
            if (!load_layer(Ly, mdir, "mtp.layers.0.", ".weight", [&](const std::string& q, std::vector<float>& d, size_t n) { return mraw("layers.0." + q, d, n); }, true)) return nullptr;
            m.mtp_mixer.down = add(mdir, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", K_MTP); m.mtp_mixer.up = add(mdir, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", K_MTP);
            m.mtp_fce = add(mdir, "mtp.fc_embedding.weight", K_MTP); m.mtp_fch = add(mdir, "mtp.fc_hidden.weight", K_MTP);
            if (!mraw("hyper_connection_mixer.hc_norm.weight", m.mtp_mixer.norm, HC) || !mraw("pre_fc_norm_embedding.weight", m.mtp_ne, H) || !mraw("pre_fc_norm_hidden.weight", m.mtp_nh, HC)) return nullptr;
            m.mtp_on = true;
        }
        int nthreads = n_threads > 0 ? n_threads : (int)std::max(1u, std::thread::hardware_concurrency());
        m.pool = std::make_unique<Pool>(nthreads);
        std::vector<std::string> errs(m.mats.size());
        m.pool->run((int)m.mats.size(), [&](int i, int) { if (!parse_fe8(*m.mats[i], check_crc != 0)) errs[i] = g_err; });
        for (auto& e : errs) if (!e.empty()) { set_err(e); return nullptr; }
        auto expect = [&](FE8* M, uint32_t r, uint32_t n) -> bool { if (M->m != r || M->n != n) { set_err("shape mismatch for " + M->name); return false; } return true; };
        auto expect_hc = [&](Q4HC& h) { return expect(h.down, c.hc_lowrank, HC) && expect(h.up, HC, c.hc_lowrank); };
        auto expect_layer = [&](Q4Layer& Ly) -> bool {
            if (!expect_hc(Ly.hca) || !expect_hc(Ly.hcm)) return false;
            if (!Ly.attn) { if (!expect(Ly.qkv, CD, H) || !expect(Ly.z, VD, H) || !expect(Ly.out, H, VD)) return false; }
            else if (!expect(Ly.q, 2 * QD, H) || !expect(Ly.k, KVD, H) || !expect(Ly.v, KVD, H) || !expect(Ly.o, H, QD)) return false;
            if (!expect(Ly.sg, c.shared_inter, H) || !expect(Ly.su, c.shared_inter, H) || !expect(Ly.sd, H, c.shared_inter)) return false;
            for (int x = 0; x < c.n_exp; x++) if (!expect(Ly.gu[x], 2 * c.inter, H) || !expect(Ly.dn[x], H, c.inter)) return false;
            return true;
        };
        if (!expect(m.embed, c.vocab, H) || !expect(m.head, c.vocab, H) || !expect_hc(m.mixer)) return nullptr;
        for (auto& Ly : m.L) if (!expect_layer(Ly)) return nullptr;
        if (m.mtp_on && (!expect_layer(m.mtpL) || !expect_hc(m.mtp_mixer) || !expect(m.mtp_fce, H, H) || !expect(m.mtp_fch, H, H))) return nullptr;
        for (auto& M : m.mats) m.max_n = std::max(m.max_n, M->n);
        m.ubuf.assign(nthreads, std::vector<int32_t>(m.max_n + 8)); m.wbuf.assign(nthreads, std::vector<float>(m.max_n + 8));
        m.wbuf8.assign(nthreads, std::vector<float>((size_t)8 * m.max_n + 8)); m.ubuf8.assign(nthreads, std::vector<int32_t>((size_t)8 * m.max_n + 8));
        double t0 = now_s();
        std::vector<bool> have; load_index(m, have);
        std::vector<int> todo;
        for (size_t i = 0; i < m.mats.size(); i++) {
            FE8& M = *m.mats[i]; uint32_t R = choose_rows_per_page(M, m.page_bytes, &M == m.embed);
            if (!have[i] || M.rows_per_page != R) todo.push_back((int)i); else m.index_loaded++;
        }
        if (!todo.empty()) {
            std::sort(todo.begin(), todo.end(), [&](int x, int y) { return m.mats[x]->stream_len > m.mats[y]->stream_len; });
            std::vector<std::string> e2(todo.size());
            m.pool->run((int)todo.size(), [&](int k, int) { FE8& M = *m.mats[todo[k]]; if (!build_matrix_index(M, choose_rows_per_page(M, m.page_bytes, &M == m.embed))) e2[k] = g_err; });
            for (auto& e : e2) if (!e.empty()) { set_err(e); return nullptr; }
            m.index_built = (int)todo.size();
            if (!save_index(m)) return nullptr;
        }
        m.index_build_s = now_s() - t0;
        for (auto& M : m.mats) m.index_bytes += M->pages.size() * sizeof(DecState);
        // RoPE inverse frequencies, torch formula: 1 / (base ** (arange(0, dim, 2, float32) / dim)) in float32
        const int half = c.rot_dim / 2; m.rope_inv.resize(half);
        for (int i = 0; i < half; i++) { float e = (float)(2 * i) / (float)c.rot_dim; m.rope_inv[i] = 1.0f / powf(c.rope_theta, e); }
        return static_cast<Model*>(qm.release());
    } catch (const std::exception& ex) { set_err(std::string("exception: ") + ex.what()); return nullptr; }
}
FM_API void* fm_q4_load(const char* pkg_dir, const char* cache_dir, const fm_q4_config* cfg, int n_threads, int page_bytes, int check_crc) {
    return q4_load_impl(pkg_dir, cache_dir, cfg, n_threads, page_bytes, check_crc, nullptr);
}
// mtp_dir: directory of the MTP block (null or "" = no drafter)
FM_API void* fm_q4_load2(const char* pkg_dir, const char* cache_dir, const fm_q4_config* cfg, int n_threads, int page_bytes, int check_crc, const char* mtp_dir) {
    return q4_load_impl(pkg_dir, cache_dir, cfg, n_threads, page_bytes, check_crc, (mtp_dir && *mtp_dir) ? mtp_dir : nullptr);
}
FM_API int fm_q4_has_mtp(void* p) { return Q4(p).mtp_on ? 1 : 0; }

// PLE table: fixed-width int8 codes [rows x dim] at `offset` of the file; hashing constants computed by the caller (formic/q4:
// prime sizes and offsets of the `heads` hashed tables, odd multipliers of the n-gram positions)
FM_API int fm_q4_ple_open(void* p, const char* path, int64_t offset, int64_t rows, int dim, float half_step, int heads, int ngram, int eos,
                          const int64_t* sizes, const int64_t* offs, const uint64_t* mult) {
    Q4Model& m = Q4(p); Q4PleTable& t = m.ple;
    if (heads <= 0 || ngram < 2 || ngram > 4 || heads % (ngram - 1) || heads * dim != m.c.ple_embed) { set_err("PLE table: unexpected geometry"); return -1; }
    if (!t.f.open(path) || (uint64_t)offset + (uint64_t)rows * dim > t.f.size) { set_err(std::string("cannot map the PLE table ") + path); return -1; }
    t.codes = (const int8_t*)t.f.data + offset; t.rows = (uint64_t)rows; t.dim = dim; t.heads = heads; t.ngram = ngram; t.half_step = half_step; t.eos = eos;
    t.sizes.assign(sizes, sizes + heads); t.offs.assign(offs, offs + heads); t.mult.assign(mult, mult + ngram);
    for (int h = 0; h < heads; h++) if (t.sizes[h] <= 0 || (uint64_t)(t.offs[h] + t.sizes[h]) > t.rows) { set_err("PLE table: head out of range"); return -1; }
    return 0;
}
// rows of the table read for `tok` given the previous tokens ctx[0] (most recent), ctx[1]: [heads] indices
// (Qwen4MoeTextNGramEmbedding: a shifted token is EOS as soon as an EOS lies between it and the current token)
static void q4_ple_indices(const Q4PleTable& t, int32_t tok, const int32_t* ctx, int64_t* out) {
    const int hp = t.heads / (t.ngram - 1); int64_t sh[4]; sh[0] = tok; bool cut = false;
    for (int k = 1; k < t.ngram; k++) { if (ctx[k - 1] == t.eos) cut = true; sh[k] = cut ? t.eos : ctx[k - 1]; }
    uint64_t mixed = (uint64_t)sh[0] * t.mult[0];
    for (int ng = 2; ng <= t.ngram; ng++) {
        mixed ^= (uint64_t)sh[ng - 1] * t.mult[ng - 1];
        for (int h = (ng - 2) * hp; h < (ng - 1) * hp; h++) { int64_t r = (int64_t)mixed % t.sizes[h]; if (r < 0) r += t.sizes[h]; out[h] = r + t.offs[h]; }
    }
}
static bool q4_ple_ahead(Q4Model& m) {
    if (m.ple_ahead < 0) {
        const char* e = getenv("FORMIC_Q4_PLE_AHEAD");
#ifdef _WIN32
        m.ple_ahead = e && *e ? (atoi(e) != 0) : 1;
#else
        m.ple_ahead = e && *e ? (atoi(e) != 0) : 0;            // Linux and macOS: the parallel read below, as measured there
#endif
    }
    return m.ple_ahead != 0;
}
static void q4_row_ranges(const Q4PleTable& t, const int64_t* idx, size_t n, std::vector<Q4PageIO::Range>& out) {
    out.reserve(out.size() + n);
    for (size_t k = 0; k < n; k++) out.push_back({ (void*)(t.codes + (size_t)idx[k] * t.dim), (size_t)t.dim });
}
// the concatenated n-gram rows of T tokens [T x ple_embed] (bf16 values); ctx = previous tokens before tok[0]. The table
// (20 GB) is read through the page cache: a row that is not in memory costs a disk read. When the reads are slow (measured),
// the heads x T pages are first touched in parallel by the pool, so the reads overlap instead of following one another.
static void q4_ple_rows(Q4Model& m, const int32_t* tok, int T, const int32_t* ctx0, float* rows, bool asked = false) {     // asked: q4_ple_ask was called for them
    const Q4PleTable& t = m.ple; int32_t ctx[4] = { ctx0[0], ctx0[1], ctx0[2], ctx0[3] }; const int nh = t.heads;
    std::vector<int64_t> idx((size_t)T * nh);
    for (int i = 0; i < T; i++) { q4_ple_indices(t, tok[i], ctx, idx.data() + (size_t)i * nh); for (int k = 3; k > 0; k--) ctx[k] = ctx[k - 1]; ctx[0] = tok[i]; }
    const double t0 = now_s(); const bool ahead = q4_ple_ahead(m);
    if (ahead && !asked) { std::vector<Q4PageIO::Range> r; q4_row_ranges(t, idx.data(), idx.size(), r); Q4PageIO::fetch(r.data(), r.size()); }   // what was not asked ahead: all at once
    // more than 25 us per row: page faults, read in parallel. A parallel read hides the latency of the rows, so one call in 32
    // reads them one after the other again and its time replaces the estimate (a table that is now in memory goes back to the
    // serial read: waking the pool costs more than 16 rows that are there).
    const bool slow = !ahead && m.ple_par < 0 && m.ple_ema > 25e-6, probe = slow && (++m.ple_calls % 32 == 0);
    const bool par = m.ple_par > 0 || (slow && !probe);
    if (par) m.pool->run(T * nh, [&](int k, int) { const int8_t* c = t.codes + (size_t)idx[k] * t.dim; volatile int8_t sink = c[0]; sink = c[t.dim - 1]; (void)sink; });
    for (int i = 0; i < T; i++)
        for (int h = 0; h < nh; h++) {
            const int8_t* c = t.codes + (size_t)idx[(size_t)i * nh + h] * t.dim; float* o = rows + (size_t)i * m.c.ple_embed + (size_t)h * t.dim;
            for (int j = 0; j < t.dim; j++) o[j] = bf16r((float)c[j] * t.half_step);
        }
    const double per_row = (now_s() - t0) / (double)(T * nh);
    if (probe) m.ple_ema = per_row;
    else if (!par) m.ple_ema = m.ple_ema == 0 ? per_row : 0.9 * m.ple_ema + 0.1 * per_row;
}
// the rows of several conversations (T[i] tokens after ctx[i]) asked from the disk in one go: their waits overlap instead of adding up
static void q4_ple_ask(Q4Model& m, int n, const int32_t* const* tok, const int* T, const int32_t* const* ctx0) {
    if (!q4_ple_ahead(m)) return;
    const Q4PleTable& t = m.ple; std::vector<Q4PageIO::Range> r; std::vector<int64_t> idx((size_t)t.heads);
    for (int i = 0; i < n; i++) {
        int32_t ctx[4] = { ctx0[i][0], ctx0[i][1], ctx0[i][2], ctx0[i][3] };
        for (int k = 0; k < T[i]; k++) { q4_ple_indices(t, tok[i][k], ctx, idx.data()); q4_row_ranges(t, idx.data(), idx.size(), r); for (int j = 3; j > 0; j--) ctx[j] = ctx[j - 1]; ctx[0] = tok[i][k]; }
    }
    Q4PageIO::fetch(r.data(), r.size());
}
// The tokens tok[0 .. T) will follow the tokens fed to the state so far: the pages of the PLE rows (and of the embedding) of
// tok[from .. T) are asked from the disk now, in the background, while the GPU works on something else. Changes no result.
FM_API void fm_q4_ple_prefetch(void* p, void* s, const int32_t* tok, int T, int from);
// warm the page cache with the table in the background (machines with enough memory): on = 0 stops it
FM_API int fm_q4_ple_warm(void* p, int on) {
    Q4Model& m = Q4(p);
    m.ple_stop = true; if (m.ple_warm.joinable()) m.ple_warm.join();
    if (!on || !m.ple.codes) return 0;
    m.ple_stop = false; const int8_t* base = m.ple.codes; const uint64_t bytes = m.ple.rows * (uint64_t)m.ple.dim; std::atomic<bool>* stop = &m.ple_stop;
    m.ple_warm = std::thread([base, bytes, stop] { volatile int8_t sink = 0; for (uint64_t o = 0; o < bytes && !stop->load(std::memory_order_relaxed); o += 4096) sink = base[o]; (void)sink; });
    return 0;
}
FM_API void fm_q4_set_ondemand(void* p, double bytes, double reserve) { Q4(p).od_bytes = bytes; if (reserve > 0) Q4(p).od_reserve = reserve; }
FM_API void fm_q4_set_xcache(void* p, double bytes) { Q4(p).xc_bytes = bytes; }
// the correction of the estimate of the next layer's experts (q4_xca_weights): AB [layers - 1][n_exp][2 n_exp], c [layers - 1][n_exp]; before the placement
FM_API int fm_q4_set_ahead(void* p, const float* AB, const float* c, int layers, int n_exp) {
    Q4Model& m = Q4(p); if (layers != m.c.n_layers || n_exp != m.c.n_exp) { set_err("expert estimates of another model"); return -1; }
    m.ahead_ab.assign(AB, AB + (size_t)(layers - 1) * n_exp * 2 * n_exp); m.ahead_c.assign(c, c + (size_t)(layers - 1) * n_exp); return 0;
}
FM_API void fm_q4_set_spec(void* p, float min_prob, int ple_par) { Q4Model& m = Q4(p); m.spec_min_prob = min_prob; m.ple_par = ple_par; }
FM_API int fm_q4_ple_indices(void* p, const int32_t* tok, int T, const int32_t* ctx, int64_t* out) {      // tests: [T x heads]
    Q4Model& m = Q4(p); if (!m.ple.codes) { set_err("no PLE table"); return -1; }
    int32_t c[4] = { ctx ? ctx[0] : m.ple.eos, ctx ? ctx[1] : m.ple.eos, m.ple.eos, m.ple.eos };
    for (int i = 0; i < T; i++) { q4_ple_indices(m.ple, tok[i], c, out + (size_t)i * m.ple.heads); for (int k = 3; k > 0; k--) c[k] = c[k - 1]; c[0] = tok[i]; }
    return 0;
}

// ---- dense embedding rows. Decoding one row of the E8 embedding means decoding its index page from the start (about a
// millisecond per new token); the cache file holds every canonical row as bf16 bits (vocab x H x 2 bytes, read through the
// page cache: one 4 KiB page per distinct token). build != 0: (re)write the file from the package, row by row == canon_row.
struct Q4EmbHdr { char magic[8]; uint32_t rows, n, src_crc, pad; };
FM_API int fm_q4_embed_cache(void* p, const char* path, int build) {
    Q4Model& m = Q4(p); const FE8& E = *m.embed; const uint32_t n = E.n, rows = E.m;
    const uint32_t src = crc32_buf(E.file.data, std::min<uint64_t>(E.file.size, 1 << 20)) ^ (uint32_t)E.file.size;
    if (build) {
        const std::string tmp = std::string(path) + ".tmp"; FILE* fo = fopen(tmp.c_str(), "wb");
        if (!fo) { set_err(std::string("cannot write ") + tmp); return -1; }
        Q4EmbHdr h{}; memcpy(h.magic, "FMQ4EMB1", 8); h.rows = rows; h.n = n; h.src_crc = src; bool ok = fwrite(&h, sizeof h, 1, fo) == 1;
        const uint32_t np = (rows + E.rows_per_page - 1) / E.rows_per_page, PB = 64;      // pages decoded in parallel, written in order
        std::vector<std::vector<uint16_t>> buf(PB);
        for (uint32_t p0 = 0; p0 < np && ok; p0 += PB) {
            const int k = (int)std::min<uint32_t>(PB, np - p0);
            m.pool->run(k, [&](int i, int tid) {
                const uint32_t pg = p0 + i, r0 = E.page_r0(pg), r1 = std::min<uint32_t>(rows, r0 + E.rows_per_page);
                buf[i].resize((size_t)(r1 - r0) * n); std::vector<float> w(n); int32_t* u = m.ubuf[tid].data(); Dec d = E.dec_at_page(pg);
                for (uint32_t r = r0; r < r1; r++) { E.decode_row(&d, u); E.canon_row(u, r, w.data()); uint16_t* o = buf[i].data() + (size_t)(r - r0) * n; for (uint32_t j = 0; j < n; j++) o[j] = bf16bits(w[j]); }
            });
            for (int i = 0; i < k && ok; i++) ok = fwrite(buf[i].data(), 2, buf[i].size(), fo) == buf[i].size();
        }
        ok = fclose(fo) == 0 && ok;
        if (ok) { std::remove(path); ok = std::rename(tmp.c_str(), path) == 0; }
        if (!ok) { std::remove(tmp.c_str()); set_err(std::string("embedding cache: write failed ") + path); return -1; }
    }
    m.emb_rows = nullptr; m.emb = MappedFile();
    if (!m.emb.open(path) || m.emb.size < sizeof(Q4EmbHdr)) { set_err(std::string("embedding cache: cannot open ") + path); return -1; }
    Q4EmbHdr h; memcpy(&h, m.emb.data, sizeof h);
    if (memcmp(h.magic, "FMQ4EMB1", 8) || h.rows != rows || h.n != n || h.src_crc != src || m.emb.size != sizeof h + (uint64_t)rows * n * 2) { set_err(std::string("embedding cache does not match the package (rebuild it): ") + path); return -1; }
    m.emb_rows = (const uint16_t*)(m.emb.data + sizeof h);
    return 0;
}
// token embeddings [T x H] (canonical bf16 values): the dense cache when attached, else the package rows (exact row cache)
static void q4_embed(Q4Model& m, const int32_t* tok, int T, float* out) {
    if (!m.emb_rows) { embed_rows(m, tok, T, out); return; }
    const size_t n = m.embed->n;
    for (int t = 0; t < T; t++) { const uint16_t* r = m.emb_rows + (size_t)tok[t] * n; float* o = out + (size_t)t * n; for (size_t j = 0; j < n; j++) o[j] = bf16tof(r[j]); }
}

// Segmentation of the E8 products (numeric contract of the Qwen4 graph, docs/CRITERES_QWEN4.md): columns cut in nseg segments
// of seg_cols columns, the same on every machine. Policy measured on the RTX 3090 for Formic V1.5 (units = 32-row tiles x
// segments): routed experts 2 048 units and at least 256 columns per segment, other matrices 4 096 units and at least 128.
static uint32_t q4_seg_cols(const FE8& M) {
    const bool ex = M.name.find(".mlp.experts.") != std::string::npos;
    const uint32_t target = ex ? 2048 : 4096, min_cols = ex ? 256 : 128, tiles = (M.m + 31) / 32;
    const uint32_t nseg = std::max<uint32_t>(1, std::min<uint32_t>((target + tiles - 1) / tiles, M.n / min_cols));
    if (nseg <= 1) return M.n;
    return (((M.n + nseg - 1) / nseg) + 7) / 8 * 8;
}
// apply the policy to every matrix that has its FV2 view (after fm_fv_attach). Returns the number of matrices WITHOUT a view
// (the native graph needs them all, the embedding excepted: it is read by rows).
FM_API int fm_q4_set_segments(void* p) {
    Q4Model& m = Q4(p); int missing = 0;
    for (auto& Mp : m.mats) {
        FE8& M = *Mp; if (&M == m.embed) continue;
        if (!M.fv) { missing++; continue; }
        FV& F = *M.fv; const uint32_t sc = q4_seg_cols(M), nb = M.n / 8;
        F.virt = true;
        if (sc >= M.n) { F.seg_blocks = 0; F.nseg = 1; if (!F.res.empty()) { set_err("resume index of " + M.name + " does not follow the Qwen4 segmentation"); return -1; } continue; }
        const uint32_t sbk = sc / 8, nseg = (nb + sbk - 1) / sbk;
        if (!F.res.empty() && (F.seg_blocks != sbk || F.nseg != nseg)) { set_err("resume index of " + M.name + " does not follow the Qwen4 segmentation (rebuild it)"); return -1; }
        F.seg_blocks = sbk; F.nseg = nseg;
    }
    return missing;
}
FM_API int fm_q4_seg_cols(void* p, int i) { Q4Model& m = Q4(p); if (i < 0 || i >= (int)m.mats.size()) return -1; return (int)q4_seg_cols(*m.mats[i]); }

FM_API void fm_q4_ple_prefetch(void* p, void* s, const int32_t* tok, int T, int from) {
    Q4Model& m = Q4(p); const Q4PleTable& t = m.ple; if (!t.codes || T <= 0 || !q4_ple_ahead(m)) return;
    const Q4State& S = *(const Q4State*)s; int32_t ctx[4] = { S.ctx[0], S.ctx[1], S.ctx[2], S.ctx[3] };
    std::vector<int64_t> idx; std::vector<Q4PageIO::Range> r;
    for (int i = 0; i < T; i++) {
        if (tok[i] < 0 || tok[i] >= m.c.vocab) return;
        if (i >= from) {
            const size_t k = idx.size(); idx.resize(k + t.heads); q4_ple_indices(t, tok[i], ctx, idx.data() + k);
            if (m.emb_rows) r.push_back({ (void*)(m.emb_rows + (size_t)tok[i] * m.embed->n), (size_t)m.embed->n * 2 });
        }
        for (int k = 3; k > 0; k--) ctx[k] = ctx[k - 1];
        ctx[0] = tok[i];
    }
    q4_row_ranges(t, idx.data(), idx.size(), r); m.pio.post(r);
}

struct Q4Gpu;
static void q4_gpu_free(Q4Model& m);
FM_API void fm_q4_free(void* p) {
    if (!p) return;
    Q4Model* m = &Q4(p);
    m->ple_stop = true; if (m->ple_warm.joinable()) m->ple_warm.join();
    m->pio.end();
    q4_gpu_free(*m);
    if (m->gpu) { fm_gpu_setup(p, 0, 0, 0, 0); delete m->gpu; m->gpu = nullptr; }
    delete m;
}

// ------------------------------------------------------------------------------------------------ native blocks (CPU)
// Each block is the transcription of the oracle formic/q4/ref.py (same operations, same rounding points) with a fixed order
// for every sum: dot_f32 (4 x 8 FMA lanes), sumsq32 / q4_sum32 (32 interleaved partials), sequential head and stream sums,
// portable fm_expf. The CUDA kernels of q4_gpu.inc reproduce exactly these orders.

// Y[t * ldy + r] = bf16(W[r] . X[t]) for a small dense bf16 matrix held as fp32 (n % 8 == 0)
static void q4_dense(Q4Model& m, const float* W, int rows, int n, const float* X, int ldx, int T, float* Y, int ldy) {
    auto task = [&](int r, int) { for (int t = 0; t < T; t++) Y[(size_t)t * ldy + r] = bf16r(dot_f32(W + (size_t)r * n, X + (size_t)t * ldx, n)); };
    if ((double)rows * n * T < 262144.0) for (int r = 0; r < rows; r++) task(r, 0); else m.pool->run(rows, task);
}

// Qwen4MoeTextGatedResidual. X [T x hc * H] -> mixed [T x H], inj [T x hc] (null for the final mixers, which have no injection).
static void q4_hc(Q4Model& m, const Q4HC& h, const float* X, int T, float* mixed, float* inj) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hc = c.hc_count, HC = hc * H, R = c.hc_lowrank; const double t0 = now_s();
    std::vector<float> hn((size_t)T * HC), d((size_t)T * R), u((size_t)T * HC);
    m.pool->run(T * hc, [&](int k, int) {
        const float* x = X + (size_t)k * H; float* o = hn.data() + (size_t)k * H; const float* w = h.norm.data() + (size_t)(k % hc) * H;
        const float r = 1.0f / sqrtf(sumsq32(x, H) / (float)H + c.eps);
        for (int j = 0; j < H; j++) o[j] = bf16r((x[j] * r) * (1.0f + w[j]));
    });
    LinJob jd{ h.down, hn.data(), HC, d.data(), R }; run_linears(m, &jd, 1, T);
    for (size_t i = 0; i < d.size(); i++) d[i] = bf16r(siluf_(bf16r(d[i] / (float)hc)));
    LinJob ju{ h.up, d.data(), R, u.data(), HC }; run_linears(m, &ju, 1, T);
    m.pool->run(T, [&](int t, int) {
        const float* uu = u.data() + (size_t)t * HC; const float* nn = hn.data() + (size_t)t * HC; float* o = mixed + (size_t)t * H;
        for (int j = 0; j < H; j++) {
            float s = 0.f;
            for (int q = 0; q < hc; q++) s += bf16r(bf16r(sigmoidf_(uu[(size_t)q * H + j])) * nn[(size_t)q * H + j]);
            o[j] = bf16r(s / (float)hc);
        }
    });
    if (inj) {
        q4_dense(m, h.inject.data(), hc, HC, hn.data(), HC, T, inj, hc);
        for (int i = 0; i < T * hc; i++) inj[i] = bf16r(2.0f * bf16r(sigmoidf_(bf16r(inj[i] / (float)hc))));
    }
    m.t_hc += now_s() - t0;
}
// out [T x hc * H] = bf16(hyper[t] + bf16(blk[t][j] * inj[t][s])) on every stream s
static void q4_inject(Q4Model& m, const float* hyper, const float* blk, const float* inj, int T, float* out) {
    const int H = m.c.hidden, hc = m.c.hc_count;
    m.pool->run(T * hc, [&](int k, int) {
        const int t = k / hc, s = k % hc; const float w = inj[(size_t)t * hc + s]; const float* b = blk + (size_t)t * H;
        const float* x = hyper + (size_t)k * H; float* o = out + (size_t)k * H;
        for (int j = 0; j < H; j++) o[j] = bf16r(x[j] + bf16r(b[j] * w));
    });
}

// router of one token: softmax in fp32 over the bf16 logits (denominator: q4_sum32), top-k by decreasing probability (ties:
// lowest expert first), weights renormalised over the selection (sum in rank order) then rounded to bf16
static void q4_route(const fm_q4_config& c, const float* z, int32_t* ix, float* wt) {
    const int E = c.n_exp, K = c.top_k; float pr[512]; float mx = z[0];
    for (int e = 1; e < E; e++) if (z[e] > mx) mx = z[e];
    for (int e = 0; e < E; e++) pr[e] = fm_expf(z[e] - mx);
    const float sum = q4_sum32(pr, E);
    for (int e = 0; e < E; e++) pr[e] = pr[e] / sum;
    float pk[64]; float tot = 0.f;
    for (int e = 0; e < E; e++) {                 // rank of e in the strict order (probability descending, then lower index) = its turn
        int rank = 0; const float v = pr[e];
        for (int f = 0; f < E; f++) rank += (pr[f] > v) || (pr[f] == v && f < e);
        if (rank < K) { ix[rank] = e; pk[rank] = v; }
    }
    for (int k = 0; k < K; k++) tot += pk[k];
    for (int k = 0; k < K; k++) wt[k] = bf16r(pk[k] / tot);
}
// Qwen4MoeTextSparseMoeBlock of one layer. X [T x H] -> Y [T x H]. idx_out [T x top_k] (may be null): the routed experts by
// decreasing probability. Expert contributions are added in bf16 in increasing expert index, then the gated shared expert.
static void q4_moe(Q4Model& m, const Q4Layer& Ly, const float* X, int T, float* Y, int32_t* idx_out, float* wts_out) {
    const fm_q4_config& c = m.c; const int H = c.hidden, E = c.n_exp, K = c.top_k, I = c.inter, SI = c.shared_inter; const double t0 = now_s();
    std::vector<float> g((size_t)T * SI), u((size_t)T * SI), sh((size_t)T * H);
    { LinJob j[2] = { { Ly.sg, X, H, g.data(), SI }, { Ly.su, X, H, u.data(), SI } }; run_linears(m, j, 2, T); }
    for (size_t i = 0; i < g.size(); i++) g[i] = bf16r(bf16r(siluf_(g[i])) * u[i]);
    { LinJob j{ Ly.sd, g.data(), SI, sh.data(), H }; run_linears(m, &j, 1, T); }
    std::vector<float> lg((size_t)T * E), wt((size_t)T * K); std::vector<int32_t> ix((size_t)T * K);
    q4_dense(m, Ly.router.data(), E, H, X, H, T, lg.data(), E);
    for (int t = 0; t < T; t++) { q4_route(c, lg.data() + (size_t)t * E, ix.data() + (size_t)t * K, wt.data() + (size_t)t * K); for (int k = 0; k < K; k++) Ly.cnt[ix[(size_t)t * K + k]]++; }
    // tokens of each expert, experts grouped by token count (one run_linears per count: the kernels take one T per call)
    std::vector<std::vector<int>> toks(E), slot(E);
    for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) { const int e = ix[(size_t)t * K + k]; toks[e].push_back(t); slot[e].push_back(k); }
    std::vector<std::vector<float>> xin(E), gu(E), act(E), dn(E); std::map<int, std::vector<int>> bycount;
    for (int e = 0; e < E; e++) if (!toks[e].empty()) {
        const int n = (int)toks[e].size(); bycount[n].push_back(e);
        xin[e].resize((size_t)n * H); for (int j = 0; j < n; j++) memcpy(xin[e].data() + (size_t)j * H, X + (size_t)toks[e][j] * H, sizeof(float) * H);
        gu[e].resize((size_t)n * 2 * I); act[e].resize((size_t)n * I); dn[e].resize((size_t)n * H);
    }
    for (auto& kv : bycount) { std::vector<LinJob> js; for (int e : kv.second) js.push_back({ Ly.gu[e], xin[e].data(), H, gu[e].data(), 2 * I }); run_linears(m, js.data(), (int)js.size(), kv.first); }
    for (int e = 0; e < E; e++) for (size_t j = 0; j < toks[e].size(); j++) {
        const float* gg = gu[e].data() + j * 2 * I; float* o = act[e].data() + j * I;
        for (int i = 0; i < I; i++) o[i] = bf16r(bf16r(siluf_(gg[i])) * gg[I + i]);
    }
    for (auto& kv : bycount) { std::vector<LinJob> js; for (int e : kv.second) js.push_back({ Ly.dn[e], act[e].data(), I, dn[e].data(), H }); run_linears(m, js.data(), (int)js.size(), kv.first); }
    for (size_t i = 0; i < (size_t)T * H; i++) Y[i] = 0.f;
    for (int e = 0; e < E; e++) for (size_t j = 0; j < toks[e].size(); j++) {      // increasing expert index: the order of the bf16 additions
        const int t = toks[e][j]; const float w = wt[(size_t)t * K + slot[e][j]]; float* y = Y + (size_t)t * H; const float* d = dn[e].data() + j * H;
        for (int i = 0; i < H; i++) y[i] = bf16r(y[i] + bf16r(d[i] * w));
    }
    std::vector<float> sgv(T); q4_dense(m, Ly.shared_gate.data(), 1, H, X, H, T, sgv.data(), 1);
    for (int t = 0; t < T; t++) {
        const float s = bf16r(sigmoidf_(sgv[t])); float* y = Y + (size_t)t * H; const float* d = sh.data() + (size_t)t * H;
        for (int j = 0; j < H; j++) y[j] = bf16r(y[j] + bf16r(s * d[j]));
    }
    if (idx_out) memcpy(idx_out, ix.data(), sizeof(int32_t) * ix.size());
    if (wts_out) memcpy(wts_out, wt.data(), sizeof(float) * wt.size());
    m.t_moe += now_s() - t0;
}

// Qwen4MoeTextGatedDeltaNet of one linear_attention layer for T consecutive tokens, with the building blocks of the Qwen3.5
// graph of this core (gdn_conv_act / gdn_conv_push / gdn_gates / gdn_head: same module family). Differences handled here:
// in_proj_a / in_proj_b are small dense bf16 tensors, and the gate of the output norm is a sigmoid (`output_gate_type`).
// conv [(K - 1) x C] and ssm [nv x dk x dv] are updated in place; tr (may be null): the inputs needed to replay the state.
static fm_config q4_gdn_cfg(const fm_q4_config& c) {
    fm_config f{}; f.hidden = c.hidden; f.lin_nk = c.lin_nk; f.lin_nv = c.lin_nv; f.lin_dk = c.lin_dk; f.lin_dv = c.lin_dv; f.conv_k = c.conv_k; f.eps = c.eps; return f;
}
static void q4_gdn(Q4Model& m, const Q4Layer& Ly, float* conv, float* ssm, const float* X, int T, float* Y, Q4Trace* tr) {
    const fm_q4_config& c = m.c; const int H = c.hidden, nv = c.lin_nv, vd = c.lin_dv, VD = nv * vd, C = 2 * c.lin_nk * c.lin_dk + VD; const double t0 = now_s();
    const fm_config f = q4_gdn_cfg(c);
    std::vector<float> QKV((size_t)T * C), Z((size_t)T * VD), A((size_t)T * nv), B((size_t)T * nv), core((size_t)T * VD);
    { LinJob j[2] = { { Ly.qkv, X, H, QKV.data(), C }, { Ly.z, X, H, Z.data(), VD } }; run_linears(m, j, 2, T); }
    q4_dense(m, Ly.in_b.data(), nv, H, X, H, T, B.data(), nv); q4_dense(m, Ly.in_a.data(), nv, H, X, H, T, A.data(), nv);
    if (tr) { tr->x = QKV; tr->a = A; tr->b = B; }
    std::vector<float> act((size_t)C), g(nv), beta(nv);
    for (int t = 0; t < T; t++) {
        const float* x = QKV.data() + (size_t)t * C;
        gdn_conv_act(Ly.g1, f, conv, x, act.data()); gdn_conv_push(f, conv, x);
        gdn_gates(Ly.g1, f, A.data() + (size_t)t * nv, B.data() + (size_t)t * nv, g.data(), beta.data());
        float* co = core.data() + (size_t)t * VD;
        m.pool->run(nv, [&](int h, int) {
            float o[256], tmp[256];
            gdn_head(f, ssm, act.data(), g.data(), beta.data(), h, o);
            for (int j = 0; j < vd; j++) tmp[j] = bf16r(o[j]);
            const float r = 1.0f / sqrtf(sumsq32(tmp, vd) / (float)vd + c.eps);
            const float* zz = Z.data() + (size_t)t * VD + (size_t)h * vd;
            for (int j = 0; j < vd; j++) {
                const float wh = bf16r(Ly.gnorm_w[j] * bf16r(tmp[j] * r));
                co[(size_t)h * vd + j] = bf16r(wh * (c.gate_sigmoid ? sigmoidf_(zz[j]) : siluf_(zz[j])));
            }
        });
    }
    LinJob jo{ Ly.out, core.data(), VD, Y, H }; run_linears(m, &jo, 1, T);
    m.t_gdn += now_s() - t0;
}
// state of the layer after the first n tokens of a traced pass, from the state before the pass (exact: the same recurrences)
static void q4_gdn_replay(Q4Model& m, const Q4Layer& Ly, float* conv, float* ssm, const Q4Trace& tr, int n) {
    const fm_q4_config& c = m.c; const int nv = c.lin_nv, C = 2 * c.lin_nk * c.lin_dk + nv * c.lin_dv; const fm_config f = q4_gdn_cfg(c);
    std::vector<float> act((size_t)C), g(nv), beta(nv);
    for (int t = 0; t < n; t++) {
        const float* x = tr.x.data() + (size_t)t * C;
        gdn_conv_act(Ly.g1, f, conv, x, act.data()); gdn_conv_push(f, conv, x);
        gdn_gates(Ly.g1, f, tr.a.data() + (size_t)t * nv, tr.b.data() + (size_t)t * nv, g.data(), beta.data());
        m.pool->run(nv, [&](int h, int) { gdn_head(f, ssm, act.data(), g.data(), beta.data(), h, nullptr); });
    }
}

// cos / sin of one position [rot_dim] as bf16 values (text positions: the three mRoPE axes are equal)
static inline void q4_rope(const Q4Model& m, int pos, float* cs, float* sn) {
    const int rd = m.c.rot_dim, half = rd / 2;
    for (int i = 0; i < rd; i++) { const float fr = (float)pos * m.rope_inv[i % half]; cs[i] = bf16r(cosf(fr)); sn[i] = bf16r(sinf(fr)); }
}
// 3D position of position p of the state (t, h, w)
static inline void q4_pos3(const Q4State& S, int p, int* o) {
    if (p >= 0 && (size_t)p * 3 + 2 < S.mp.size()) { o[0] = S.mp[(size_t)p * 3]; o[1] = S.mp[(size_t)p * 3 + 1]; o[2] = S.mp[(size_t)p * 3 + 2]; }
    else o[0] = o[1] = o[2] = p + S.rdelta;
}
// cos / sin of position p of the state (mRoPE, interleaved sections): equal to q4_rope(p) for a text-only state
static inline void q4_rope_at(const Q4Model& m, const Q4State& S, int p, float* cs, float* sn) {
    int a[3]; q4_pos3(S, p, a);
    if (a[0] == a[1] && a[1] == a[2]) { q4_rope(m, a[0], cs, sn); return; }
    const int rd = m.c.rot_dim, half = rd / 2;
    for (int i = 0; i < rd; i++) {
        const int j = i % half, ax = (j % 3 == 1 && j < 3 * m.mrope_h) ? 1 : (j % 3 == 2 && j < 3 * m.mrope_w) ? 2 : 0;
        const float fr = (float)a[ax] * m.rope_inv[j]; cs[i] = bf16r(cosf(fr)); sn[i] = bf16r(sinf(fr));
    }
}
// the armed image features replace the embeddings of the positions [p0, p0 + T) they cover
static void q4_mm_embed(const Q4Model& m, const Q4State& S, int p0, int T, float* E) {
    if (S.mf_idx.empty()) return;
    const int H = m.c.hidden;
    for (int t = 0; t < T; t++) {
        const int k = p0 + t - S.mf_p0;
        if (k < 0 || k >= (int)S.mf_idx.size() || S.mf_idx[k] < 0) continue;
        memcpy(E + (size_t)t * H, S.mf_rows.data() + (size_t)S.mf_idx[k] * H, sizeof(float) * H);
    }
}
// y = rope(rmsnorm_1p(src)) on the first rot_dim values of a head of dimension d (rotate_half convention)
static inline void q4_norm_rope(const float* src, const float* w, int d, int rd, float eps, const float* cs, const float* sn, float* dst) {
    float tmp[512]; rmsnorm_1p(src, w, tmp, d, eps); const int half = rd / 2;
    for (int i = 0; i < rd; i++) { const float rot = i < half ? -tmp[i + half] : tmp[i - half]; dst[i] = bf16r(bf16r(tmp[i] * cs[i]) + bf16r(rot * sn[i])); }
    for (int i = rd; i < d; i++) dst[i] = tmp[i];
}
// entries of the KV cache a query at entry index e may read, in ascending order (Qwen4MoeTextQSAIndexer +
// select_compression_indices): every entry <= e while the complete groups fit the budget, else the `budget / G` best
// complete groups (score = sum over the index heads of relu(q_h . k_group) / sqrt(hd); ties: lowest group first) plus the
// entries after the last complete group. iq: the index queries of the token (normed, rotated) [idx_heads x idx_hd].
static void q4_visible(const fm_q4_config& c, const Q4Attn& A, int e, const float* iq, std::vector<int>& vis, std::vector<float>& sc) {
    const int G = c.idx_group, kmax = c.idx_budget / G, cg = (e + 1) / G, ihd = c.idx_hd; vis.clear();
    if (cg <= kmax) { for (int j = 0; j <= e; j++) vis.push_back(j); return; }
    sc.resize(cg); const float dv = sqrtf((float)ihd);
    for (int g = 0; g < cg; g++) {
        const float* kg = A.kg.data() + (size_t)g * ihd; float s = 0.f;
        for (int h = 0; h < c.idx_heads; h++) { const float d = dot_f32(iq + (size_t)h * ihd, kg, ihd); s += d > 0.f ? d : 0.f; }
        sc[g] = s / dv;
    }
    std::vector<int> ord(cg); for (int g = 0; g < cg; g++) ord[g] = g;
    std::nth_element(ord.begin(), ord.begin() + kmax, ord.end(), [&](int x, int y) { return sc[x] > sc[y] || (sc[x] == sc[y] && x < y); });
    std::sort(ord.begin(), ord.begin() + kmax);
    for (int k = 0; k < kmax; k++) for (int j = 0; j < G; j++) vis.push_back(ord[k] * G + j);
    for (int j = cg * G; j <= e; j++) vis.push_back(j);
}
// Qwen4MoeTextAttention (QSA) of T tokens. The tokens become the entries e0 .. e0 + T - 1 of the KV state A; rope position of
// token t = rpos0 + t (rpos0 = e0 for the text layers, e0 + 1 for the MTP block). Outputs are computed for the tokens
// [out_from, T) only (Y rows of the others are left untouched): the MTP block needs the last one only.
static void q4_attn(Q4Model& m, const Q4State& S, const Q4Layer& Ly, Q4Attn& A, int e0, int rpos0, const float* X, int T, int out_from, float* Y) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hd = c.head_dim, nh = c.n_heads, nkv = c.n_kv, rd = c.rot_dim, QD = nh * hd, KVD = nkv * hd;
    const int ihd = c.idx_hd, ih = c.idx_heads, IQ = (ih + 1) * ihd, G = c.idx_group, To = T - out_from;
    std::vector<float> Q2((size_t)To * 2 * QD), Kp((size_t)T * KVD), Vp((size_t)T * KVD), Iq((size_t)T * IQ);
    if (out_from == 0) { LinJob j[3] = { { Ly.q, X, H, Q2.data(), 2 * QD }, { Ly.k, X, H, Kp.data(), KVD }, { Ly.v, X, H, Vp.data(), KVD } }; run_linears(m, j, 3, T); }
    else {
        LinJob jq{ Ly.q, X + (size_t)out_from * H, H, Q2.data(), 2 * QD }; run_linears(m, &jq, 1, To);
        LinJob j[2] = { { Ly.k, X, H, Kp.data(), KVD }, { Ly.v, X, H, Vp.data(), KVD } }; run_linears(m, j, 2, T);
    }
    const double t0 = now_s();
    q4_dense(m, Ly.idx_qk.data(), IQ, H, X, H, T, Iq.data(), IQ);
    std::vector<float> Qr((size_t)To * QD), Iqn((size_t)To * ih * ihd), CS((size_t)T * rd), SN((size_t)T * rd);
    for (int t = 0; t < T; t++) {
        const int e = e0 + t; float* cs = CS.data() + (size_t)t * rd; float* sn = SN.data() + (size_t)t * rd;
        q4_rope_at(m, S, rpos0 + t, cs, sn);
        for (int g = 0; g < nkv; g++) {                               // keys (normed, rotated) and values of the entry
            float kk[512]; q4_norm_rope(Kp.data() + ((size_t)t * nkv + g) * hd, Ly.k_norm.data(), hd, rd, c.eps, cs, sn, kk);
            uint16_t* kd = A.kc.data() + ((size_t)e * nkv + g) * hd; uint16_t* vdst = A.vc.data() + ((size_t)e * nkv + g) * hd; const float* vv = Vp.data() + ((size_t)t * nkv + g) * hd;
            for (int i = 0; i < hd; i++) { kd[i] = bf16bits(kk[i]); vdst[i] = bf16bits(vv[i]); }
        }
        { const float* ik = Iq.data() + (size_t)t * IQ + (size_t)ih * ihd; uint16_t* d = A.ik.data() + (size_t)e * ihd; for (int i = 0; i < ihd; i++) d[i] = bf16bits(ik[i]); }
        if ((e + 1) % G == 0) {                                       // the entry completes a group: its key = rope(norm(mean)) at the group's first position
            const int g = e / G; float mean[512], cg[256], sg[256];
            for (int i = 0; i < ihd; i++) { float s = 0.f; for (int q = 0; q < G; q++) s += bf16tof(A.ik[(size_t)(g * G + q) * ihd + i]); mean[i] = bf16r(s / (float)G); }
            q4_rope_at(m, S, rpos0 - e0 + g * G, cg, sg);
            q4_norm_rope(mean, Ly.idx_kn.data(), ihd, rd, c.eps, cg, sg, A.kg.data() + (size_t)g * ihd);
        }
        if (t >= out_from) {
            const int to = t - out_from;
            for (int h = 0; h < nh; h++) q4_norm_rope(Q2.data() + ((size_t)to * nh + h) * 2 * hd, Ly.q_norm.data(), hd, rd, c.eps, cs, sn, Qr.data() + ((size_t)to * nh + h) * hd);
            for (int h = 0; h < ih; h++) q4_norm_rope(Iq.data() + (size_t)t * IQ + (size_t)h * ihd, Ly.idx_qn.data(), ihd, rd, c.eps, cs, sn, Iqn.data() + ((size_t)to * ih + h) * ihd);
        }
    }
    // scores, softmax, values, output gate: one job per (token, kv head); its query heads share the visible keys
    std::vector<float> core((size_t)To * QD); const float scale = 1.0f / sqrtf((float)hd); const int grp = nh / nkv;
    std::vector<std::vector<int>> VIS(To);
    m.pool->run(To, [&](int to, int) { std::vector<float> sc; q4_visible(c, A, e0 + out_from + to, Iqn.data() + (size_t)to * ih * ihd, VIS[to], sc); });
    m.pool->run(To * nkv, [&](int job, int) {
        const int to = job / nkv, g = job % nkv; const std::vector<int>& vis = VIS[to]; const int nk = (int)vis.size();
        std::vector<float> kf((size_t)nk * hd), vf((size_t)nk * hd), sc(nk);
        for (int r = 0; r < nk; r++) {
            const uint16_t* kr = A.kc.data() + ((size_t)vis[r] * nkv + g) * hd; const uint16_t* vr = A.vc.data() + ((size_t)vis[r] * nkv + g) * hd;
            float* kd = kf.data() + (size_t)r * hd; float* vdst = vf.data() + (size_t)r * hd;
            for (int i = 0; i < hd; i++) { kd[i] = bf16tof(kr[i]); vdst[i] = bf16tof(vr[i]); }
        }
        for (int h = g * grp; h < (g + 1) * grp; h++) {
            const float* q = Qr.data() + ((size_t)to * nh + h) * hd; float mx = -FM_INF;
            for (int r = 0; r < nk; r++) { const float s = dot_f32(q, kf.data() + (size_t)r * hd, hd) * scale; sc[r] = s; if (s > mx) mx = s; }
            for (int r = 0; r < nk; r++) sc[r] = fm_expf(sc[r] - mx);
            const float den = q4_sum32(sc.data(), nk);                    // 32 interleaved partials over the visible keys
            // values: blocks of Q4_KB keys summed in key order inside each block, then the block sums in block order
            float acc[512], part[512];
            for (int b0 = 0; b0 < nk; b0 += Q4_KB) {
                for (int i = 0; i < hd; i++) part[i] = 0.f;
                for (int r = b0; r < std::min(nk, b0 + Q4_KB); r++) { const float pr = bf16r(sc[r] / den); const float* vr = vf.data() + (size_t)r * hd; for (int i = 0; i < hd; i++) part[i] += pr * vr[i]; }
                for (int i = 0; i < hd; i++) acc[i] = b0 == 0 ? part[i] : acc[i] + part[i];
            }
            const float* gate = Q2.data() + ((size_t)to * nh + h) * 2 * hd + hd; float* o = core.data() + ((size_t)to * nh + h) * hd;
            for (int i = 0; i < hd; i++) o[i] = bf16r(bf16r(acc[i]) * bf16r(sigmoidf_(gate[i])));
        }
    });
    m.t_attn += now_s() - t0;
    LinJob jo{ Ly.o, core.data(), QD, Y + (size_t)out_from * H, H }; run_linears(m, &jo, 1, To);
}

// Qwen4MoeTextPLELayer: X [T x hc * H] += gated n-gram values + dilated convolution. rows [T x ple_embed]; pconv: the previous
// (Kc - 1) * dil normalised gated values (oldest first), updated; plog (may be null): those values followed by the T new ones.
static void q4_ple(Q4Model& m, const Q4Layer& Ly, float* pconv, float* X, const float* rows, int T, std::vector<float>* plog) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hc = c.hc_count, HC = hc * H, PE = c.ple_embed, Kc = c.ple_conv_k, dil = c.ple_dil, SL = (Kc - 1) * dil; const double t0 = now_s();
    std::vector<float> key((size_t)T * HC), val((size_t)T * H), gv((size_t)T * HC), hist((size_t)(SL + T) * HC);
    q4_dense(m, Ly.ple_key.data(), HC, PE, rows, PE, T, key.data(), HC); q4_dense(m, Ly.ple_value.data(), H, PE, rows, PE, T, val.data(), H);
    memcpy(hist.data(), pconv, sizeof(float) * (size_t)SL * HC);
    const float sH = sqrtf((float)H);
    m.pool->run(T * hc, [&](int k, int) {
        const int t = k / hc, s = k % hc; std::vector<float> pr(H);
        const float* kx = key.data() + (size_t)k * H; const float* x = X + (size_t)k * H;
        const float rk = 1.0f / sqrtf(sumsq32(kx, H) / (float)H + c.eps), rq = 1.0f / sqrtf(sumsq32(x, H) / (float)H + c.eps);
        const float* wk = Ly.ple_nk.data() + (size_t)s * H; const float* wq = Ly.ple_nq.data() + (size_t)s * H;
        for (int j = 0; j < H; j++) pr[j] = bf16r(bf16r((kx[j] * rk) * (1.0f + wk[j])) * bf16r((x[j] * rq) * (1.0f + wq[j])));
        float gt = bf16r(bf16r(q4_sum32(pr.data(), H)) / sH);
        gt = bf16r(bf16r(sqrtf(std::max(fabsf(gt), 1e-6f))) * (gt > 0.f ? 1.0f : (gt < 0.f ? -1.0f : 0.0f)));
        const float sg = bf16r(sigmoidf_(gt)); float* o = gv.data() + (size_t)k * H; const float* vv = val.data() + (size_t)t * H;
        for (int j = 0; j < H; j++) o[j] = bf16r(sg * vv[j]);
        const float rc = 1.0f / sqrtf(sumsq32(o, H) / (float)H + c.eps); const float* wc = Ly.ple_nc.data() + (size_t)s * H;
        float* hn = hist.data() + (size_t)(SL + t) * HC + (size_t)s * H;
        for (int j = 0; j < H; j++) hn[j] = bf16r((o[j] * rc) * (1.0f + wc[j]));
    });
    m.pool->run(T * hc, [&](int k, int) {
        const int t = k / hc, s = k % hc; float* x = X + (size_t)k * H; const float* g = gv.data() + (size_t)k * H;
        for (int j = 0; j < H; j++) {
            const int ch = s * H + j; const float* w = Ly.ple_conv.data() + (size_t)ch * Kc; float a = 0.f;
            for (int q = 0; q < Kc; q++) a += hist[(size_t)(t + q * dil) * HC + ch] * w[q];          // x[t - 9], x[t - 6], x[t - 3], x[t]
            x[j] = bf16r(x[j] + bf16r(g[j] + bf16r(siluf_(bf16r(a)))));
        }
    });
    memcpy(pconv, hist.data() + (size_t)T * HC, sizeof(float) * (size_t)SL * HC);
    if (plog) *plog = hist;
    m.t_ple += now_s() - t0;
}

// ------------------------------------------------------------------------------------------------ states
Q4State::~Q4State() { q4_gstate_free(*this); }
static void q4_state_zero(const Q4Model& m, Q4State& S) {
    S.pos = 0; S.spec_n = 0; S.streams_n = 0; S.mtp_n = 0;
    S.mp.clear(); S.rdelta = 0; S.mf_p0 = 0; S.mf_idx.clear(); S.mf_rows.clear();
    for (auto& v : S.conv) std::fill(v.begin(), v.end(), 0.f);
    for (auto& v : S.ssm) std::fill(v.begin(), v.end(), 0.f);
    std::fill(S.pconv.begin(), S.pconv.end(), 0.f);
    const int32_t eos = m.ple.codes ? m.ple.eos : 0; for (int k = 0; k < 4; k++) S.ctx[k] = eos;
}
// host buffers of a state (recurrent states, KV caches): allocated at the first pass of the CPU graph, so that a state used
// only by the GPU graph, whose copy lives in VRAM, does not hold them in host memory too
static void q4_state_host(const Q4Model& m, Q4State& S) {
    if (!S.at.empty() || !S.conv.empty() || !S.pconv.empty()) return;
    const fm_q4_config& c = m.c; const int C = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, KVD = c.n_kv * c.head_dim, HC = c.hc_count * c.hidden, max_ctx = S.max_ctx;
    S.conv.assign(m.n_gdn, std::vector<float>((size_t)(c.conv_k - 1) * C, 0.f)); S.ssm.assign(m.n_gdn, std::vector<float>((size_t)c.lin_nv * c.lin_dk * c.lin_dv, 0.f));
    S.at.resize(m.n_qsa + (m.mtp_on ? 1 : 0));
    for (auto& A : S.at) { A.kc.assign((size_t)max_ctx * KVD, 0); A.vc.assign((size_t)max_ctx * KVD, 0); A.ik.assign((size_t)max_ctx * c.idx_hd, 0); A.kg.assign((size_t)(max_ctx / c.idx_group + 1) * c.idx_hd, 0.f); }
    S.pconv.assign((size_t)(c.ple_conv_k - 1) * c.ple_dil * HC, 0.f);
}
FM_API void* fm_q4_state_new(void* p, int max_ctx) {
    Q4Model& m = Q4(p); if (max_ctx < 1) { set_err("bad context size"); return nullptr; }
    auto S = new Q4State(); S->max_ctx = max_ctx;
    q4_state_zero(m, *S);
    return S;
}
FM_API void fm_q4_state_free(void* s) { delete (Q4State*)s; }
static void q4_gstate_reset(Q4Model& m, Q4State& S);
FM_API void fm_q4_state_reset(void* p, void* s) { Q4State& S = *(Q4State*)s; q4_state_zero(Q4(p), S); q4_gstate_reset(Q4(p), S); S.sn_pos = -1; }
// ---- one snapshot per state: keep the state as it is at the current position, come back to it later. The tokens fed after
// the snapshot are forgotten at the restore; the tokens before it must not change (the caches of the positions before the
// snapshot are shared). Used by the server: the state at the end of a prompt serves the next request of the conversation.
static bool q4_gsnap(Q4Model& m, Q4State& S, bool save);
FM_API int fm_q4_state_snapshot(void* p, void* s) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (S.spec_n) { set_err("snapshot: a verification pass is pending"); return -1; }
    if (m.gpu && S.g && !q4_gsnap(m, S, true)) return -1;
    S.sn_conv = S.conv; S.sn_ssm = S.ssm; S.sn_pconv = S.pconv;                       // empty when the CPU graph never ran on this state
    S.sn_pos = S.pos; S.sn_mtp = S.mtp_n; memcpy(S.sn_ctx, S.ctx, sizeof S.ctx); S.sn_mp = std::min(S.mp.size(), (size_t)3 * S.pos); S.sn_rdelta = S.rdelta;
    return S.pos;
}
FM_API int fm_q4_state_restore(void* p, void* s) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (S.sn_pos < 0) { set_err("no snapshot"); return -1; }
    if (S.spec_n) { set_err("restore: a verification pass is pending"); return -1; }
    if (m.gpu && S.g && !q4_gsnap(m, S, false)) return -1;
    if (!S.sn_conv.empty()) { S.conv = S.sn_conv; S.ssm = S.sn_ssm; S.pconv = S.sn_pconv; }
    S.pos = S.sn_pos; S.mtp_n = S.sn_mtp; memcpy(S.ctx, S.sn_ctx, sizeof S.ctx); S.streams_n = 0;
    S.mp.resize(std::min(S.mp.size(), S.sn_mp)); S.rdelta = S.sn_rdelta; S.mf_idx.clear(); S.mf_rows.clear();
    return S.pos;
}
FM_API int fm_q4_state_snapshot_pos(void* s) { return ((Q4State*)s)->sn_pos; }
// ---- checkpoints kept by the caller, as many as it wants: the same content as the snapshot (the recurrent states at the
// current position: Gated DeltaNet states, conv histories, PLE history; position, MTP entries, n-gram context), written in a
// host buffer. fm_q4_state_load brings the state back to that position: the tokens fed after it are forgotten, and the
// caller guarantees that the tokens BEFORE it are still the ones the state holds (the KV caches of the earlier positions are
// not in the checkpoint: they are append-only and stay on the device). A server keeps a list of them along a conversation
// and restarts from the nearest one before the first token that changed, instead of reading the conversation again.
// fm_q4_state_read_block: rows per prompt-reading block for this state (0: the model's setting; 8 or less: pass by pass). The
// block buffers of a state are sized by it at its first block (256 rows: about 0.26 GB, 64 rows: 0.13 GB).
FM_API void fm_q4_state_read_block(void* p, void* s, int rows) { (void)p; ((Q4State*)s)->read_cap = rows <= 0 ? 0 : rows <= 8 ? -1 : rows; }
// fm_q4_state_fork: the caches of positions [0, n) of a state copied into another state of the same model (KV caches,
// indexer keys, group keys, 3D positions): with a checkpoint taken at position n (fm_q4_state_load on the destination), a
// second conversation starts from the first n tokens of the first one without reading them, and the first one is untouched.
static bool q4_gfork(Q4Model& m, Q4State& A, Q4State& B, int n);
// Experts per token of the fast block reading when it differs from the writing's (q4_read_topk; Metal: the prompts read with the
// model's own 8 experts while the answers are written with 12). The override holds for the calling thread while it enqueues a
// block (fm_q4_feed): every function of the GPU graph takes its configuration through q4_cfg.
// (q4_cfg returns a reference: to the model's configuration, or to the calling thread's copy of it while the override holds --
// a copy per call left dangling pointers behind, 2026-12-18)
static thread_local fm_q4_config q4_tl_cfg; static thread_local const void* q4_tl_model = nullptr;
static inline const fm_q4_config& q4_cfg(const Q4Model& m) { return q4_tl_model == (const void*)&m ? q4_tl_cfg : m.c; }
struct Q4TopkScope {
    explicit Q4TopkScope(const Q4Model& m, int k) { if (k > 0) { q4_tl_cfg = m.c; q4_tl_cfg.top_k = k; q4_tl_model = (const void*)&m; } }
    ~Q4TopkScope() { q4_tl_model = nullptr; }
};
static int q4_read_topk(const Q4Model& m);
static void q4_read_fit(Q4Model& m, Q4State& S); static int q4_read_layers_of(const Q4Model& m, const Q4State& S);
static int q4_read_block(const Q4Model& m); static int q4_read_block_of(const Q4Model& m, const Q4State& S); static int q4_gblock(Q4Model& m, Q4State& S, const int32_t* tok, int N, const int32_t* nxt); static void q4_gblock_rows(Q4State& S, int ch, bool on);
static bool q4_gblk_mtp_take(Q4State& S);
static bool q4_gblock_fits(const Q4Model& m, const Q4State& S, int pos, int N); static int q4_read_layers(const Q4Model& m);
struct Q4Sweep; static int q4_gsuper(Q4Model& m, Q4State& S, const int32_t* tok, const std::vector<int>& Ns, const int32_t* nxt, Q4Sweep* sw = nullptr); static void q4_gsuper_rows(Q4State& S, int ch, bool on);
FM_API int fm_q4_state_fork(void* p, void* src, void* dst, int n) {
    Q4Model& m = Q4(p); Q4State& A = *(Q4State*)src; Q4State& B = *(Q4State*)dst; const fm_q4_config& c = m.c;
    if (&A == &B || n < 0 || n > A.max_ctx || n > B.max_ctx) { set_err("fork: bad range"); return -1; }
    if (A.spec_n || B.spec_n) { set_err("fork: a verification pass is pending"); return -1; }
    if (m.gpu && A.g) { if (!q4_gfork(m, A, B, n)) return -1; }
    if (!A.at.empty()) {                                            // host caches (CPU graph)
        q4_state_host(m, B); const size_t KVD = (size_t)c.n_kv * c.head_dim, ng = (size_t)n / c.idx_group + 1;
        for (size_t k = 0; k < A.at.size() && k < B.at.size(); k++) {
            std::copy(A.at[k].kc.begin(), A.at[k].kc.begin() + (size_t)n * KVD, B.at[k].kc.begin()); std::copy(A.at[k].vc.begin(), A.at[k].vc.begin() + (size_t)n * KVD, B.at[k].vc.begin());
            std::copy(A.at[k].ik.begin(), A.at[k].ik.begin() + (size_t)n * c.idx_hd, B.at[k].ik.begin());
            std::copy(A.at[k].kg.begin(), A.at[k].kg.begin() + std::min(A.at[k].kg.size(), ng * c.idx_hd), B.at[k].kg.begin());
        }
    }
    B.mp.assign(A.mp.begin(), A.mp.begin() + std::min(A.mp.size(), (size_t)3 * n)); B.mf_idx.clear(); B.mf_rows.clear(); B.streams_n = 0; B.sn_pos = -1;
    return n;
}
struct Q4Ckpt { uint32_t magic, gpu; int32_t pos, mtp_n, ctx[4], rdelta, n_gdn; uint64_t nconv, nssm, npc; };
static const uint32_t Q4_CKPT_MAGIC = 0x34514b43u;                 // "CKQ4"
static bool q4_gckpt(Q4Model& m, Q4State& S, bool save, unsigned char* buf, size_t nconv, size_t nssm, size_t npc);
static void q4_ckpt_sizes(const Q4Model& m, const Q4State& S, bool gpu, size_t& nconv, size_t& nssm, size_t& npc) {
    const fm_q4_config& c = m.c;
    if (gpu) {
        nconv = (size_t)(c.conv_k - 1) * (2 * (size_t)c.lin_nv * c.lin_dk + (size_t)c.lin_nv * c.lin_dv) * 4; nssm = (size_t)c.lin_nv * c.lin_dk * c.lin_dv * 4;
        npc = (size_t)std::max(1, (c.ple_conv_k - 1) * c.ple_dil) * c.hc_count * c.hidden * 4;
    } else {
        nconv = S.conv.empty() ? 0 : S.conv[0].size() * 4; nssm = S.ssm.empty() ? 0 : S.ssm[0].size() * 4; npc = S.pconv.size() * 4;
    }
}
FM_API int64_t fm_q4_state_ckpt_bytes(void* p, void* s) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; size_t a, b, c2; q4_ckpt_sizes(m, S, m.gpu && S.g, a, b, c2);
    return (int64_t)(sizeof(Q4Ckpt) + (size_t)m.n_gdn * (a + b) + c2);
}
FM_API int64_t fm_q4_state_save(void* p, void* s, void* buf, int64_t cap) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const bool gpu = m.gpu && S.g;
    if (S.spec_n) { set_err("checkpoint: a verification pass is pending"); return -1; }
    size_t nconv, nssm, npc; q4_ckpt_sizes(m, S, gpu, nconv, nssm, npc);
    const size_t need = sizeof(Q4Ckpt) + (size_t)m.n_gdn * (nconv + nssm) + npc;
    if (cap < (int64_t)need) { set_err("checkpoint: buffer too small"); return -1; }
    Q4Ckpt h{}; h.magic = Q4_CKPT_MAGIC; h.gpu = gpu ? 1u : 0u; h.pos = S.pos; h.mtp_n = S.mtp_n; memcpy(h.ctx, S.ctx, sizeof h.ctx); h.rdelta = S.rdelta; h.n_gdn = m.n_gdn;
    h.nconv = nconv; h.nssm = nssm; h.npc = npc; unsigned char* w = (unsigned char*)buf; memcpy(w, &h, sizeof h); w += sizeof h;
    if (gpu) { if (!q4_gckpt(m, S, true, w, nconv, nssm, npc)) return -1; }
    else {
        for (int k = 0; k < m.n_gdn; k++) { if (nconv) memcpy(w, S.conv[k].data(), nconv); w += nconv; if (nssm) memcpy(w, S.ssm[k].data(), nssm); w += nssm; }
        if (npc) memcpy(w, S.pconv.data(), npc);
    }
    return (int64_t)need;
}
FM_API int fm_q4_state_load(void* p, void* s, const void* buf, int64_t n) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const bool gpu = m.gpu && S.g;
    if (S.spec_n) { set_err("checkpoint: a verification pass is pending"); return -1; }
    Q4Ckpt h; if (n < (int64_t)sizeof h) { set_err("checkpoint: truncated"); return -1; }
    memcpy(&h, buf, sizeof h); size_t nconv, nssm, npc; q4_ckpt_sizes(m, S, gpu, nconv, nssm, npc);
    if (h.magic != Q4_CKPT_MAGIC || h.n_gdn != m.n_gdn || (h.gpu != 0) != gpu || h.nconv != nconv || h.nssm != nssm || h.npc != npc
        || n < (int64_t)(sizeof h + (size_t)m.n_gdn * (nconv + nssm) + npc) || h.pos < 0 || h.pos > S.max_ctx) { set_err("checkpoint: not a checkpoint of this state"); return -1; }
    const unsigned char* r = (const unsigned char*)buf + sizeof h;
    if (gpu) { if (!q4_gckpt(m, S, false, (unsigned char*)r, nconv, nssm, npc)) return -1; }
    else {
        for (int k = 0; k < m.n_gdn; k++) { if (nconv) memcpy(S.conv[k].data(), r, nconv); r += nconv; if (nssm) memcpy(S.ssm[k].data(), r, nssm); r += nssm; }
        if (npc) memcpy(S.pconv.data(), r, npc);
    }
    S.pos = h.pos; S.mtp_n = h.mtp_n; memcpy(S.ctx, h.ctx, sizeof S.ctx); S.streams_n = 0;
    S.mp.resize(std::min(S.mp.size(), (size_t)3 * h.pos)); S.rdelta = h.rdelta; S.mf_idx.clear(); S.mf_rows.clear();
    if (S.sn_pos > h.pos) S.sn_pos = -1;                           // the built-in snapshot was taken after this position: its tokens are forgotten
    return S.pos;
}
// experts per token (top-k of the router) for every later pass: set before the decoding states are first used (their pair
// buffers are sized with it: a smaller value than at their creation still works, a larger one does not)
FM_API int fm_q4_set_top_k(void* p, int k) {
    Q4Model& m = Q4(p);
    if (k < 1 || k > 64 || k > m.c.n_exp) { set_err("experts per token: 1 to 64, at most the number of experts"); return -1; }
    m.c.top_k = k;
    if (m.gpu) m.gpu->graph_epoch++;                               // graphs captured with another top-k are never launched again
    return 0;
}
FM_API int fm_q4_state_pos(void* s) { return ((Q4State*)s)->pos; }
FM_API int fm_q4_state_mtp_n(void* s) { return ((Q4State*)s)->mtp_n; }
FM_API int fm_q4_state_set_mtp_n(void* s, int n) { Q4State& S = *(Q4State*)s; if (n < 0 || n > S.mtp_n) { set_err("bad MTP entry count"); return -1; } S.mtp_n = n; return 0; }
// ---- parking (a server with more conversations than decoding states): the COMPLETE state at its current position in a host
// buffer -- the checkpoint (recurrent states, position, MTP entries, n-gram context, rope delta), then the per-position caches
// of entries [0, n) (n = max(position, MTP entries)) of every QSA layer and of the MTP block (keys, values, indexer keys as
// bf16 bits, group keys), then the 3D rope positions. fm_q4_state_unpark puts it into any state of the same model whose
// context holds n positions (its device buffers allocated if it never ran): that state then holds exactly what the parked one
// held, so the conversation goes on as if it had never left its state (the next pass reads the same caches and recurrent
// states) instead of being read again. About 27 KB per position for Qwen4-35B-A3B (11 attention slots) plus the 67 MB of the
// checkpoint: 0.9 GB for 32 768 positions, copied in a fraction of a second.
struct Q4Park { uint32_t magic, gpu; int32_t n, nq, nmp, pad; uint64_t ckpt, per_slot; };
static const uint32_t Q4_PARK_MAGIC = 0x4b525051u;                 // "QPRK"
static bool q4_gpark(Q4Model& m, Q4State& S, bool save, unsigned char* buf, int n);
static inline bool q4_gpu_on(Q4Model& m);
static inline bool q4_gstate_pending(Q4State& S);
static int q4_park_n(const Q4State& S) { return std::min(S.max_ctx, std::max(S.pos, S.mtp_n)); }
static size_t q4_park_slot_bytes(const Q4Model& m, int n) {          // one attention slot: kc, vc, ik (bf16 bits), kg (floats)
    const fm_q4_config& c = m.c; const size_t KVD = (size_t)c.n_kv * c.head_dim;
    return n <= 0 ? 0 : 2 * (size_t)n * KVD * 2 + (size_t)n * c.idx_hd * 2 + ((size_t)n / c.idx_group + 1) * c.idx_hd * 4;
}
FM_API int64_t fm_q4_state_park_bytes(void* p, void* s) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const int n = q4_park_n(S), nq = m.n_qsa + (m.mtp_on ? 1 : 0);
    return (int64_t)(sizeof(Q4Park) + (size_t)fm_q4_state_ckpt_bytes(p, s) + (size_t)nq * q4_park_slot_bytes(m, n) + S.mp.size() * 4);
}
FM_API int64_t fm_q4_state_park(void* p, void* s, void* buf, int64_t cap) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c; const bool gpu = m.gpu && S.g;
    if (S.spec_n || (S.g && q4_gstate_pending(S))) { set_err("park: a verification pass is pending"); return -1; }
    const int n = q4_park_n(S), nq = m.n_qsa + (m.mtp_on ? 1 : 0); const size_t ck = (size_t)fm_q4_state_ckpt_bytes(p, s), per = q4_park_slot_bytes(m, n);
    const size_t need = sizeof(Q4Park) + ck + (size_t)nq * per + S.mp.size() * 4;
    if (cap < (int64_t)need) { set_err("park: buffer too small"); return -1; }
    if (!gpu && n > 0 && (int)S.at.size() != nq) { set_err("park: the state holds no caches"); return -1; }
    Q4Park h{}; h.magic = Q4_PARK_MAGIC; h.gpu = gpu ? 1u : 0u; h.n = n; h.nq = nq; h.nmp = (int32_t)S.mp.size(); h.ckpt = ck; h.per_slot = per;
    unsigned char* w = (unsigned char*)buf; memcpy(w, &h, sizeof h); w += sizeof h;
    if (fm_q4_state_save(p, s, w, (int64_t)ck) != (int64_t)ck) return -1;
    w += ck;
    if (gpu) { if (!q4_gpark(m, S, true, w, n)) return -1; }
    else if (n > 0) {
        const size_t KVD = (size_t)c.n_kv * c.head_dim, ng = (size_t)n / c.idx_group + 1; unsigned char* o = w;
        for (int k = 0; k < nq; k++) {
            const Q4Attn& A = S.at[k];
            memcpy(o, A.kc.data(), (size_t)n * KVD * 2); o += (size_t)n * KVD * 2; memcpy(o, A.vc.data(), (size_t)n * KVD * 2); o += (size_t)n * KVD * 2;
            memcpy(o, A.ik.data(), (size_t)n * c.idx_hd * 2); o += (size_t)n * c.idx_hd * 2;
            const size_t nk = std::min(ng * c.idx_hd, A.kg.size()); memcpy(o, A.kg.data(), nk * 4); if (nk < ng * c.idx_hd) memset(o + nk * 4, 0, (ng * c.idx_hd - nk) * 4); o += ng * c.idx_hd * 4;
        }
    }
    w += (size_t)nq * per;
    if (!S.mp.empty()) memcpy(w, S.mp.data(), S.mp.size() * 4);
    return (int64_t)need;
}
FM_API int fm_q4_state_unpark(void* p, void* s, const void* buf, int64_t len) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c;
    Q4Park h; if (len < (int64_t)sizeof h) { set_err("park: truncated"); return -1; }
    memcpy(&h, buf, sizeof h); const int nq = m.n_qsa + (m.mtp_on ? 1 : 0);
    if (h.magic != Q4_PARK_MAGIC || h.nq != nq || h.n < 0 || h.nmp < 0 || h.per_slot != q4_park_slot_bytes(m, h.n)
        || len < (int64_t)(sizeof h + h.ckpt + (size_t)nq * h.per_slot + (size_t)h.nmp * 4)) { set_err("park: not a parked state of this model"); return -1; }
    if (h.n > S.max_ctx) { set_err("park: the parked conversation holds " + std::to_string(h.n) + " positions, the state " + std::to_string(S.max_ctx)); return -1; }
    if (S.spec_n || (S.g && q4_gstate_pending(S))) { set_err("park: a verification pass is pending"); return -1; }
    if (h.gpu && !q4_gpu_on(m)) { set_err("park: parked on the GPU graph, the model runs on the CPU"); return -1; }
    if (!h.gpu && h.n > 0 && q4_gpu_on(m)) { set_err("park: parked on the CPU graph, the model runs on the GPU"); return -1; }
    const unsigned char* r = (const unsigned char*)buf + sizeof h; const unsigned char* ck = r; r += h.ckpt;
    if (h.gpu) { if (!q4_gpark(m, S, false, (unsigned char*)r, h.n)) return -1; }        // allocates the device state if it never ran
    else {
        q4_state_host(m, S);
        if (h.n > 0) {
            const size_t KVD = (size_t)c.n_kv * c.head_dim, ng = (size_t)h.n / c.idx_group + 1; const unsigned char* o = r;
            for (int k = 0; k < nq; k++) {
                Q4Attn& A = S.at[k];
                memcpy(A.kc.data(), o, (size_t)h.n * KVD * 2); o += (size_t)h.n * KVD * 2; memcpy(A.vc.data(), o, (size_t)h.n * KVD * 2); o += (size_t)h.n * KVD * 2;
                memcpy(A.ik.data(), o, (size_t)h.n * c.idx_hd * 2); o += (size_t)h.n * c.idx_hd * 2;
                memcpy(A.kg.data(), o, std::min(ng * c.idx_hd, A.kg.size()) * 4); o += ng * c.idx_hd * 4;
            }
        }
    }
    r += (size_t)nq * h.per_slot;
    const int pos = fm_q4_state_load(p, s, ck, (int64_t)h.ckpt);
    if (pos < 0) return -1;
    S.mp.assign((const int32_t*)r, (const int32_t*)r + h.nmp); S.sn_pos = -1;   // the built-in snapshot belonged to the conversation the state held
    return pos;
}

// ------------------------------------------------------------------------------------------------ forward (CPU graph)
// one decoder layer on X [T x hc * H] (in place). A: KV state of the layer if QSA. Text layers: e0 = rpos0 = S.pos.
static void q4_layer(Q4Model& m, const Q4Layer& Ly, Q4State& S, float* X, int T, const float* rows, bool spec, Q4Attn* A, int e0, int rpos0, int out_from) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hc = c.hc_count;
    std::vector<float> mixed((size_t)T * H), inj((size_t)T * hc), blk((size_t)T * H);
    if (Ly.ple) q4_ple(m, Ly, S.pconv.data(), X, rows, T, spec ? &S.plog : nullptr);
    q4_hc(m, Ly.hca, X, T, mixed.data(), inj.data());
    if (!Ly.attn) q4_gdn(m, Ly, S.conv[Ly.slot].data(), S.ssm[Ly.slot].data(), mixed.data(), T, blk.data(), spec ? &S.tr[Ly.slot] : nullptr);
    else q4_attn(m, S, Ly, *A, e0, rpos0, mixed.data(), T, out_from, blk.data());
    // tokens before out_from only feed the KV cache (MTP block): their rows are not computed further
    float* Xo = X + (size_t)out_from * hc * H; const int To = T - out_from;
    q4_inject(m, Xo, blk.data() + (size_t)out_from * H, inj.data() + (size_t)out_from * hc, To, Xo);
    q4_hc(m, Ly.hcm, Xo, To, mixed.data(), inj.data());
    q4_moe(m, Ly, mixed.data(), To, blk.data(), nullptr, nullptr);
    q4_inject(m, Xo, blk.data(), inj.data(), To, Xo);
}
// one pass of T <= Q4_TMAX tokens at positions S.pos ..: final mixer outputs -> mixed [T x H]; S.pos is not advanced
static bool q4_pass(Q4Model& m, Q4State& S, const int32_t* tok, int T, const float* rows_in, bool spec, float* mixed) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hc = c.hc_count, HC = hc * H;
    q4_state_host(m, S);
    if (S.pos + T > S.max_ctx) { set_err("context full: " + std::to_string(S.pos + T) + " positions for a state of " + std::to_string(S.max_ctx) + " (no silent truncation)"); return false; }
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= c.vocab) { set_err("token id out of range"); return false; }
    std::vector<float> E((size_t)T * H), X((size_t)T * HC), rows;
    q4_embed(m, tok, T, E.data()); q4_mm_embed(m, S, S.pos, T, E.data());
    for (int t = 0; t < T; t++) for (int s = 0; s < hc; s++) memcpy(X.data() + ((size_t)t * hc + s) * H, E.data() + (size_t)t * H, sizeof(float) * H);
    if (c.ple_layer > 0 && c.ple_layer <= c.n_layers && !rows_in) {
        if (!m.ple.codes) { set_err("the PLE table is not attached (fm_q4_ple_open) and no rows were given"); return false; }
        rows.resize((size_t)T * c.ple_embed); q4_ple_rows(m, tok, T, S.ctx, rows.data()); rows_in = rows.data();
    }
    for (auto& Ly : m.L) q4_layer(m, Ly, S, X.data(), T, rows_in, spec, Ly.attn ? &S.at[Ly.slot] : nullptr, S.pos, S.pos, 0);
    S.streams = X; S.streams_n = T;
    q4_hc(m, m.mixer, X.data(), T, mixed, nullptr);
    return true;
}
static void q4_ctx_push(Q4State& S, const int32_t* tok, int n) { for (int i = 0; i < n; i++) { for (int k = 3; k > 0; k--) S.ctx[k] = S.ctx[k - 1]; S.ctx[0] = tok[i]; } }
static void q4_head(Q4Model& m, const float* mixed, int T, float* logits) {
    const double t0 = now_s(); LinJob jh{ m.head, mixed, m.c.hidden, logits, m.c.vocab }; run_linears(m, &jh, 1, T); m.t_head += now_s() - t0;
}
static int q4_forward_cpu(Q4Model& m, Q4State& S, const int32_t* tok, int n, const float* rows, float* logits, int all_logits, int chunk) {
    const fm_q4_config& c = m.c; const int H = c.hidden;
    if (S.spec_n) { set_err("a verification pass is pending (fm_q4_spec_commit first)"); return -1; }
    if (n <= 0) return 0;
    chunk = chunk > 0 ? std::min(chunk, Q4_TMAX) : std::min(m.chunk, Q4_TMAX);
    std::vector<float> mixed((size_t)chunk * H);
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int T = std::min(chunk, n - t0);
        if (!q4_pass(m, S, tok + t0, T, rows ? rows + (size_t)t0 * c.ple_embed : nullptr, false, mixed.data())) return -1;
        if (logits) {
            if (all_logits) q4_head(m, mixed.data(), T, logits + (size_t)t0 * c.vocab);
            else if (t0 + T == n) q4_head(m, mixed.data() + (size_t)(T - 1) * H, 1, logits);
        }
        S.pos += T; q4_ctx_push(S, tok + t0, T);
        if (m.cancel.load()) { set_err("cancelled"); return -2; }
    }
    return n;
}
// speculative verification: T <= 16 tokens at positions S.pos .., every row of logits; the position does not move until
// fm_q4_spec_commit(n) keeps the first n tokens
static int q4_verify_cpu(Q4Model& m, Q4State& S, const int32_t* tok, int T, const float* rows, float* logits) {
    const fm_q4_config& c = m.c;
    if (S.spec_n) { set_err("a verification pass is already pending"); return -1; }
    if (T < 1 || T > SPEC_MAX) { set_err("verification pass: 1 .. 16 tokens"); return -1; }
    q4_state_host(m, S);
    S.s_conv = S.conv; S.s_ssm = S.ssm; S.tr.assign(m.n_gdn, Q4Trace()); S.s_tok.assign(tok, tok + T);
    std::vector<float> mixed((size_t)T * c.hidden);
    if (!q4_pass(m, S, tok, T, rows, true, mixed.data())) { S.conv = S.s_conv; S.ssm = S.s_ssm; return -1; }
    if (logits) q4_head(m, mixed.data(), T, logits);
    S.spec_n = T;
    return T;
}
static int q4_commit_cpu(Q4Model& m, Q4State& S, int n) {
    const fm_q4_config& c = m.c; const int T = S.spec_n;
    if (!T) { set_err("no verification pass is pending"); return -1; }
    if (n < 0 || n > T) { set_err("bad commit length"); return -1; }
    if (n < T) {
        S.conv = S.s_conv; S.ssm = S.s_ssm;
        for (auto& Ly : m.L) if (!Ly.attn) q4_gdn_replay(m, Ly, S.conv[Ly.slot].data(), S.ssm[Ly.slot].data(), S.tr[Ly.slot], n);
        if (!S.plog.empty()) memcpy(S.pconv.data(), S.plog.data() + (size_t)n * c.hc_count * c.hidden, sizeof(float) * S.pconv.size());   // rows n .. n + SL - 1
        S.streams_n = n;
    }
    S.pos += n; q4_ctx_push(S, S.s_tok.data(), n); S.spec_n = 0;
    S.s_conv.clear(); S.s_ssm.clear(); S.tr.clear(); S.plog.clear();
    return n;
}

// ------------------------------------------------------------------------------------------------ MTP drafter (CPU)
// n positions through the MTP block: next_tok[i] = the token at position p + 1 + i, streams [n x hc * H] = the output of the last
// layer of the main model at positions p + i (p = entries already in the MTP cache), or null to chain on the block's own
// output streams of the previous call (a deeper draft: an extension of the engine, drafts only). Only the last position's
// output is computed: logits_last [vocab] (may be null), mixed_last [H] (may be null). The n entries are appended to the cache.
static int q4_mtp_cpu(Q4Model& m, Q4State& S, const int32_t* next_tok, int n, const float* streams, float* logits_last, float* mixed_last) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hc = c.hc_count, HC = hc * H;
    if (!m.mtp_on) { set_err("no MTP block loaded"); return -1; }
    if (n < 1 || n > Q4_TMAX) { set_err("MTP: 1 .. 64 positions per call"); return -1; }
    q4_state_host(m, S);
    if (!streams) { if (n != 1 || (int)S.mtp_streams.size() != HC) { set_err("MTP chain: one position, after a previous call"); return -1; } streams = S.mtp_streams.data(); }
    if (S.mtp_n + n > S.max_ctx) { set_err("context full (MTP cache)"); return -1; }
    std::vector<float> E((size_t)n * H), En((size_t)n * H), Ep((size_t)n * H), hn((size_t)n * HC), hp((size_t)n * HC), X((size_t)n * HC);
    q4_embed(m, next_tok, n, E.data());
    m.pool->run(n, [&](int t, int) { rmsnorm_1p(E.data() + (size_t)t * H, m.mtp_ne.data(), En.data() + (size_t)t * H, H, c.eps); });
    { LinJob j{ m.mtp_fce, En.data(), H, Ep.data(), H }; run_linears(m, &j, 1, n); }
    m.pool->run(n * hc, [&](int k, int) { rmsnorm_1p(streams + (size_t)k * H, m.mtp_nh.data() + (size_t)(k % hc) * H, hn.data() + (size_t)k * H, H, c.eps); });
    { LinJob j{ m.mtp_fch, hn.data(), H, hp.data(), H }; run_linears(m, &j, 1, n * hc); }          // one row per (position, stream)
    for (int t = 0; t < n; t++) for (int s = 0; s < hc; s++) {
        const float* a = hp.data() + ((size_t)t * hc + s) * H; const float* e = Ep.data() + (size_t)t * H; float* o = X.data() + ((size_t)t * hc + s) * H;
        for (int j = 0; j < H; j++) o[j] = bf16r(a[j] + e[j]);
    }
    q4_layer(m, m.mtpL, S, X.data(), n, nullptr, false, &S.at[m.n_qsa], S.mtp_n, S.mtp_n + 1, n - 1);
    S.mtp_n += n;
    const float* last = X.data() + (size_t)(n - 1) * HC;
    S.mtp_streams.assign(last, last + HC);
    std::vector<float> mx(H); q4_hc(m, m.mtp_mixer, last, 1, mx.data(), nullptr);
    if (mixed_last) memcpy(mixed_last, mx.data(), sizeof(float) * H);
    if (logits_last) q4_head(m, mx.data(), 1, logits_last);
    return n;
}

#include "q4_gpu.inc"

// ------------------------------------------------------------------------------------------------ public entry points
// logits: [n x vocab] if all_logits, else [vocab] (the last token); rows (may be null): PLE rows [n x ple_embed] given by the
// caller instead of the attached table (tests). chunk: tokens per pass (0 = default). Returns n, or < 0 (fm_last_error).
FM_API int fm_q4_forward(void* p, void* s, const int32_t* tokens, int n, const float* rows, float* logits, int all_logits, int chunk) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (q4_gpu_on(m)) return q4_forward_gpu(m, S, tokens, n, rows, logits, all_logits, chunk);
    return q4_forward_cpu(m, S, tokens, n, rows, logits, all_logits, chunk);
}
// greedy helper: feeds n tokens and returns the first index of the largest logit of the last one (ids[0]) or of every one
// (all != 0: ids [n]). On the GPU graph only the ids come back from the device.
FM_API int fm_q4_forward_ids(void* p, void* s, const int32_t* tokens, int n, const float* rows, int32_t* ids, int all, int chunk) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (q4_gpu_on(m)) return q4_forward_gpu2(m, S, tokens, n, rows, nullptr, all, ids, chunk);
    const int nr = all ? n : 1; std::vector<float> lg((size_t)std::max(nr, 1) * m.c.vocab);
    const int r = q4_forward_cpu(m, S, tokens, n, rows, lg.data(), all, chunk); if (r < 0) return r;
    for (int i = 0; i < nr; i++) { const float* x = lg.data() + (size_t)i * m.c.vocab; int b = 0; for (int j = 1; j < m.c.vocab; j++) if (x[j] > x[b]) b = j; ids[i] = b; }
    return r;
}
FM_API int fm_q4_verify(void* p, void* s, const int32_t* tokens, int T, const float* rows, float* logits) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (q4_gpu_on(m)) return q4_verify_gpu(m, S, tokens, T, rows, logits);
    return q4_verify_cpu(m, S, tokens, T, rows, logits);
}
FM_API int fm_q4_spec_commit(void* p, void* s, int n) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (q4_gpu_on(m)) return q4_commit_gpu(m, S, n);
    return q4_commit_cpu(m, S, n);
}
FM_API int fm_q4_mtp(void* p, void* s, const int32_t* next_tokens, int n, const float* streams, float* logits_last, float* mixed_last) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (q4_gpu_on(m)) return q4_mtp_gpu(m, S, next_tokens, n, streams, logits_last, mixed_last);
    return q4_mtp_cpu(m, S, next_tokens, n, streams, logits_last, mixed_last);
}
// output of the last layer (before the final mixer) for rows [r0, r0 + n) of the last pass: out [n x hc * H]
FM_API int fm_q4_streams(void* p, void* s, int r0, int n, float* out) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const size_t HC = (size_t)m.c.hc_count * m.c.hidden;
    if (q4_gpu_on(m) && S.g) return q4_streams_gpu(m, S, r0, n, out);
    if (r0 < 0 || n < 0 || r0 + n > S.streams_n) { set_err("streams: rows out of the last pass"); return -1; }
    memcpy(out, S.streams.data() + (size_t)r0 * HC, sizeof(float) * (size_t)n * HC); return n;
}
FM_API void fm_q4_set_chunk(void* p, int chunk) { Q4(p).chunk = std::max(1, std::min(Q4_TMAX, chunk)); }

// ------------------------------------------------------------------------------------------------ speculative decoding
// Greedy decoding with MTP drafts, exact: every emitted token is the first argmax of the main model's logits, and a pass of
// T tokens gives the rows a token-by-token decode gives (Q-X1 / Q-X4), so the output is the plain greedy output.
// Invariant between calls: the MTP cache holds one entry per fed position j: (last-layer streams of j, token j + 1).
static inline int32_t q4_argmax(const float* x, int n) { int b = 0; for (int j = 1; j < n; j++) if (x[j] > x[b]) b = j; return b; }
// MTP entries for rows [0, n) of the last main pass; next_tok[i] = the token that follows row i. depth > 0: drafts[0] = the
// block's greedy token after next_tok[n - 1], then depth - 1 chained drafts whose cache entries are dropped again.
static inline float q4_pmax(const float* x, int n, int b) { double sm = 0; for (int j = 0; j < n; j++) sm += exp((double)x[j] - (double)x[b]); return (float)(1.0 / sm); }
static int q4_mtp_feed(Q4Model& m, Q4State& S, const int32_t* next_tok, int n, int depth, int32_t* drafts, int row0 = 0) {
    if (!m.mtp_on) return 0;
    const bool gpu = q4_gpu_on(m); std::vector<float> lg; float conf = 1.f, pr = 1.f;
    if (gpu) { if (q4_mtp_gpu2(m, S, next_tok, n, nullptr, row0, nullptr, nullptr, depth > 0 ? drafts : nullptr, depth > 0, &pr) < 0) return -1; }
    else {
        if (row0 < 0 || row0 + n > S.streams_n) { set_err("MTP feed: rows out of the last pass"); return -1; }
        lg.resize(m.c.vocab);
        if (q4_mtp_cpu(m, S, next_tok, n, S.streams.data() + (size_t)row0 * m.c.hc_count * m.c.hidden, depth > 0 ? lg.data() : nullptr, nullptr) < 0) return -1;
        if (depth > 0) { drafts[0] = q4_argmax(lg.data(), m.c.vocab); pr = q4_pmax(lg.data(), m.c.vocab, drafts[0]); }
    }
    if (depth <= 0) return 0;
    int k = 1; conf = pr;
    for (; k < depth; k++) {                                         // chained drafts, while the chain stays likely to be accepted
        if (S.mtp_n + 1 > S.max_ctx || (m.spec_min_prob > 0 && conf < m.spec_min_prob)) break;
        if (gpu) { if (q4_mtp_gpu2(m, S, drafts + k - 1, 1, nullptr, -1, nullptr, nullptr, drafts + k, true, &pr) < 0) return -1; }
        else { if (q4_mtp_cpu(m, S, drafts + k - 1, 1, nullptr, lg.data(), nullptr) < 0) return -1; drafts[k] = q4_argmax(lg.data(), m.c.vocab); pr = q4_pmax(lg.data(), m.c.vocab, drafts[k]); }
        conf *= pr;
    }
    S.mtp_n -= (k - 1);                                              // chained entries are not entries of true positions
    return k;
}
// prompt: feeds n tokens; nxt = the greedy token after the last one; with the MTP block, its cache entries for the n
// positions and `depth` drafts of the tokens after nxt. Returns the number of drafts (0 without MTP), or < 0.
FM_API int fm_q4_spec_prefill(void* p, void* s, const int32_t* tokens, int n, int depth, int32_t* nxt, int32_t* drafts) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c; const bool gpu = q4_gpu_on(m);
    if (n < 1) { set_err("empty prompt"); return -1; }
    if (S.spec_n || (S.g && q4_gstate_pending(S))) { set_err("a verification pass is pending"); return -1; }
    if (m.mtp_on && S.mtp_n != S.pos) { set_err("the MTP cache does not follow the state (reset the state)"); return -1; }
    const int chunk = gpu ? Q4_TG : std::min(m.chunk, Q4_TMAX); int nd = 0; std::vector<int32_t> nx(chunk); std::vector<float> mixed, lg;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int T = std::min(chunk, n - t0); const bool last = t0 + T == n; int32_t id = 0;
        if (gpu) { if (q4_gchunk(m, S, tokens + t0, T, nullptr, false, last ? 1 : 0, nullptr, last ? &id : nullptr) != 0) return -1; }
        else {
            mixed.resize((size_t)T * c.hidden);
            if (!q4_pass(m, S, tokens + t0, T, nullptr, false, mixed.data())) return -1;
            if (last) { lg.resize(c.vocab); q4_head(m, mixed.data() + (size_t)(T - 1) * c.hidden, 1, lg.data()); id = q4_argmax(lg.data(), c.vocab); }
        }
        S.pos += T; q4_ctx_push(S, tokens + t0, T);
        for (int i = 0; i < T; i++) nx[i] = t0 + i + 1 < n ? tokens[t0 + i + 1] : id;
        if (m.mtp_on) { nd = q4_mtp_feed(m, S, nx.data(), T, last ? depth : 0, drafts); if (nd < 0) return -1; }
        if (last) *nxt = id;
        if (m.cancel.load()) { set_err("cancelled"); return -2; }
    }
    return nd;
}
// Sampled decoding (the caller draws the tokens from the logits): the prompt with the MTP entries of every position but the
// last (its next token is not drawn yet); logits [vocab] of the last position. Then fm_q4_spec_feed(row of the last pass,
// next tokens, depth) gives the entries of the rows whose next token is now known, and the drafts.
FM_API int fm_q4_spec_prefill_logits(void* p, void* s, const int32_t* tokens, int n, float* logits) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c; const bool gpu = q4_gpu_on(m);
    if (n < 1) { set_err("empty prompt"); return -1; }
    if (S.spec_n || (S.g && q4_gstate_pending(S))) { set_err("a verification pass is pending"); return -1; }
    if (m.mtp_on && S.mtp_n != S.pos) { set_err("the MTP cache does not follow the state (reset the state)"); return -1; }
    const int chunk = gpu ? Q4_TG : std::min(m.chunk, Q4_TMAX); std::vector<float> mixed; int last_T = 0;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int T = std::min(chunk, n - t0); const bool last = t0 + T == n; last_T = T;
        if (gpu) { if (q4_gchunk(m, S, tokens + t0, T, nullptr, false, last ? 1 : 0, last ? logits : nullptr, nullptr) != 0) return -1; }
        else {
            mixed.resize((size_t)T * c.hidden);
            if (!q4_pass(m, S, tokens + t0, T, nullptr, false, mixed.data())) return -1;
            if (last) q4_head(m, mixed.data() + (size_t)(T - 1) * c.hidden, 1, logits);
        }
        S.pos += T; q4_ctx_push(S, tokens + t0, T);
        const int nf = last ? T - 1 : T;                              // rows whose next token is a prompt token
        if (m.mtp_on && nf > 0 && q4_mtp_feed(m, S, tokens + t0 + 1, nf, 0, nullptr) < 0) return -1;
        if (m.cancel.load()) { set_err("cancelled"); return -2; }
    }
    return last_T;                                                    // rows of the last pass
}
// ---- multimodal input
// the vision tower of the package (annexes/vision: E8 matrices and raw small tensors named model.visual.*), loaded in a Model
// of its own; heads: vision_config.num_heads
FM_API int fm_q4_vision_open(void* p, const char* dir, int heads) {
    Q4Model& m = Q4(p);
    try {
        auto vm = std::make_unique<Model>(); Model& v = *vm; v.pkg = dir; v.page_bytes = m.page_bytes; v.cfg.hidden = m.c.hidden;
        const std::string d = dir, P = "model.visual.";
        auto add = [&](const std::string& name) { auto M = std::make_unique<FE8>(); M->name = name; M->path = join_path(d, P + name + ".fe8"); M->kind = K_OTHER; FE8* q = M.get(); v.mats.push_back(std::move(M)); return q; };
        auto raw = [&](const std::string& name, std::vector<float>& dst) { return q4_raw_file(join_path(d, "raw." + P + name + ".raw"), dst, 0); };
        v.has_vision = true;
        v.v_patch = add("patch_embed.proj.weight"); v.v_pos = add("pos_embed.weight"); v.v_mfc1 = add("merger.linear_fc1.weight"); v.v_mfc2 = add("merger.linear_fc2.weight");
        if (!raw("patch_embed.proj.bias", v.v_patch_b) || !raw("merger.norm.weight", v.v_mnw) || !raw("merger.norm.bias", v.v_mnb)
            || !raw("merger.linear_fc1.bias", v.v_mfc1_b) || !raw("merger.linear_fc2.bias", v.v_mfc2_b)) return -1;
        for (int b = 0;; b++) {
            const std::string q = "blocks." + std::to_string(b) + ".";
            MappedFile pr; if (!pr.open(join_path(d, P + q + "attn.qkv.weight.fe8"))) break;
            Model::VBlock B; B.qkv = add(q + "attn.qkv.weight"); B.proj = add(q + "attn.proj.weight"); B.fc1 = add(q + "mlp.linear_fc1.weight"); B.fc2 = add(q + "mlp.linear_fc2.weight");
            if (!raw(q + "norm1.weight", B.n1w) || !raw(q + "norm1.bias", B.n1b) || !raw(q + "norm2.weight", B.n2w) || !raw(q + "norm2.bias", B.n2b)
                || !raw(q + "attn.qkv.bias", B.qkv_b) || !raw(q + "attn.proj.bias", B.proj_b) || !raw(q + "mlp.linear_fc1.bias", B.fc1_b) || !raw(q + "mlp.linear_fc2.bias", B.fc2_b)) return -1;
            v.v_blocks.push_back(std::move(B));
        }
        if (v.v_blocks.empty()) { set_err(std::string("no vision tower in ") + dir); return -1; }
        v.pool = std::make_unique<Pool>(m.pool ? m.pool->size() : (int)std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::string> errs(v.mats.size());
        m.pool->run((int)v.mats.size(), [&](int i, int) { FE8& M = *v.mats[i]; if (!parse_fe8(M, true) || !build_matrix_index(M, choose_rows_per_page(M, v.page_bytes, false))) errs[i] = g_err; });
        for (auto& e : errs) if (!e.empty()) { set_err(e); return -1; }
        const uint32_t Hv = v.v_patch->m, I = v.v_blocks[0].fc1->m;
        bool ok = v.v_patch_b.size() == Hv && v.v_pos->n == Hv && v.v_mnw.size() == Hv && v.v_mfc1->n == 4 * Hv && v.v_mfc1->m == 4 * Hv && v.v_mfc2->n == 4 * Hv && v.v_mfc2->m == (uint32_t)m.c.hidden;
        for (auto& B : v.v_blocks)
            ok = ok && B.qkv->m == 3 * Hv && B.qkv->n == Hv && B.proj->m == Hv && B.proj->n == Hv && B.fc1->m == I && B.fc1->n == Hv && B.fc2->m == Hv && B.fc2->n == I
                    && B.qkv_b.size() == 3 * Hv && B.fc1_b.size() == I && B.n1w.size() == Hv;
        if (!ok || heads < 1 || Hv % heads) { set_err("unexpected vision tensor shapes"); return -1; }
        for (auto& M : v.mats) v.max_n = std::max(v.max_n, M->n);
        const int nt = v.pool->size();
        v.ubuf.assign(nt, std::vector<int32_t>(v.max_n + 8)); v.wbuf.assign(nt, std::vector<float>(v.max_n + 8));
        m.vis = std::move(vm); m.vis_heads = heads;
        return (int)m.vis->v_blocks.size();
    } catch (const std::exception& ex) { set_err(std::string("exception: ") + ex.what()); return -1; }
}
FM_API int fm_q4_has_vision(void* p) { return Q4(p).vis ? 1 : 0; }
// patches [N x (3 * T * P * P)] (normalised pixels, bf16 values, processor order), grids [nimg x 3] (t, h, w in patches)
// -> out [N / 4 x hidden]: one row per visual token
FM_API int fm_q4_vision_forward(void* p, const float* patches, int N, const int32_t* grids, int nimg, float* out) {
    Q4Model& m = Q4(p);
    if (!m.vis) { set_err("the vision tower is not loaded (fm_q4_vision_open)"); return -1; }
    return fm_vision_forward(m.vis.get(), patches, N, grids, nimg, m.vis_heads, out);
}
FM_API void fm_q4_set_mrope(void* p, int sec_h, int sec_w) { Q4(p).mrope_h = sec_h; Q4(p).mrope_w = sec_w; }
// the next positions [p0, p0 + n) of the state: their 3D rope positions pos3 [n x 3], and fidx [n] (row of feats [nf x H]
// that replaces the token embedding, or -1); rdelta: the rope delta of the text positions after them. The positions between
// what was recorded and p0 are text positions of the previous delta. p0 must not be before the current position.
FM_API int fm_q4_mm_arm(void* p, void* s, int p0, int n, const int32_t* pos3, const int32_t* fidx, const float* feats, int nf, int rdelta) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const int H = m.c.hidden;
    if (p0 < S.pos || n < 0 || p0 + n > S.max_ctx) { set_err("multimodal positions: outside the state or before its position"); return -1; }
    for (int i = 0; i < n; i++) if (fidx[i] >= nf) { set_err("multimodal positions: feature row out of range"); return -1; }
    for (int q = (int)(S.mp.size() / 3); q < p0; q++) { const int v = q + S.rdelta; S.mp.push_back(v); S.mp.push_back(v); S.mp.push_back(v); }
    S.mp.resize((size_t)p0 * 3); S.mp.insert(S.mp.end(), pos3, pos3 + (size_t)n * 3); S.rdelta = rdelta;
    S.mf_p0 = p0; S.mf_idx.assign(fidx, fidx + n); S.mf_rows.assign(feats, feats + (size_t)nf * H);
    return 0;
}
// feeds n tokens with nothing computed after the last layer (no logits); with the MTP block, its cache entries for the n
// positions: next_tok is the token that follows tokens[n - 1] (it must be known: a prompt fed in several calls).
FM_API int fm_q4_feed(void* p, void* s, const int32_t* tokens, int n, int next_tok) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c; const bool gpu = q4_gpu_on(m);
    if (n < 1) return 0;
    if (S.spec_n || (S.g && q4_gstate_pending(S))) { set_err("a verification pass is pending"); return -1; }
    if (m.mtp_on && (S.mtp_n != S.pos || next_tok < 0 || next_tok >= c.vocab)) { set_err("feed: the MTP cache must follow the state and the next token must be given"); return -1; }
    const int chunk = gpu ? Q4_TG : std::min(m.chunk, Q4_TMAX); std::vector<int32_t> nx(chunk); std::vector<float> mixed;
    if (gpu && n >= 2 * Q4_TG) q4_read_fit(m, S);
    const int rb = gpu ? q4_read_block_of(m, S) : 0;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        // by blocks while a whole block is left, then by the largest power of 2 from 64 rows that is left, then one block of the
        // largest multiple of 16, then pass by pass (15 rows at most): 255 rows left are 128 + 64 + 48 + 15 (before: 64 + 64 + 64 +
        // 16 + 16 + 16 + 15).
        // The rows read by blocks are the same whatever the block size: the Tensor-Core reading does not depend on it.
        auto size_at = [&](int left) {                      // sizes kept to a few values (powers of 2 from 64, then 48 / 32 / 16): each new size
            int p2 = 64;                                    // is one more CUDA graph to capture, and a block of 1 024 rows takes long to capture
#if defined(__APPLE__) && defined(FORMIC_METAL)
            // Metal: a graph is a recorded command list, cheap to capture, and a small block fills the tiles of the routed
            // experts badly (1 000 rows as 512 + 256 + 128 + 64 + 32 + 8 were read at 673 tokens/s where whole blocks give
            // 1 174, Apple M5 Max): what is left goes in one block of whole 64 rows (1 000 = 960 + 32 + 8)
            if (left >= 64 && left < rb && gpu) return left / 64 * 64;
#endif
            while (p2 * 2 <= left && p2 * 2 <= rb) p2 *= 2;
            return left >= rb ? rb : left >= 64 ? p2 : left >= 16 ? left / 16 * 16 : 0;
        };
        int N = 0;
        if (rb >= 2 * Q4_TG) N = size_at(n - t0);
#if defined(__APPLE__) && defined(FORMIC_METAL)
        if (gpu && N > 64) {    // Metal: a block that crosses the start of the indexer, or a growth of its grid, is refused by q4_gblock
            // and its rows went by blocks of 64 (a block of 4 096 rows from position 0: 32 blocks of 64 first). Cut it there.
            const int lim = c.idx_budget + c.idx_group - 1, pos = S.pos; int room = N;
            if (pos + Q4_TG - 1 < lim) room = std::min(room, lim - pos);
            { int cap = 4096; const int g0 = (pos + Q4_TG) / c.idx_group + 1; while (cap < g0) cap <<= 1; room = std::min(room, c.idx_group * cap - 1 - pos); }
            if (room < N && room >= 64) N = room / 64 * 64;
        }
#endif
        // several blocks read layer by layer (q4_gsuper): the blocks this loop would read one after the other, up to
        // q4_read_layers rows; the state advances chunk by chunk afterwards, with the MTP entries, as below
        // (from two blocks of any size: a prompt of 2 047 rows with blocks of 1 024 is 1 024 + 512 + 256 + ..., read block by
        // block it brought every expert of host memory over the bus for each of them -- 264 instead of 479 tokens/s, RTX 3060)
        const int glim = (gpu && N) ? q4_read_layers_of(m, S) : 0;
        if (glim >= N && n - t0 > N) {
            std::vector<int> Ns; int rows = 0;
            for (int u = t0; u < n;) {
                int Nb = size_at(n - u);
                while (Nb && !q4_gblock_fits(m, S, S.pos + rows, Nb)) Nb = Nb > 64 ? 64 : Nb > 16 ? 16 : 0;
                if (!Nb || rows + Nb > glim) break;
                Ns.push_back(Nb); rows += Nb; u += Nb;
            }
            std::vector<int32_t> nxg(rows); for (int i = 0; i < rows; i++) nxg[i] = t0 + i + 1 < n ? tokens[t0 + i + 1] : next_tok;
            int r = 1; if (Ns.size() >= 2) { Q4TopkScope tk(m, q4_read_topk(m)); r = q4_gsuper(m, S, tokens + t0, Ns, m.mtp_on ? nxg.data() : nullptr); }
            if (r < 0) return -1;
            if (r == 0) {
                const bool mdone = q4_gblk_mtp_take(S);
                for (int ch = 0; ch < rows / Q4_TG; ch++) {
                    const int b0 = t0 + ch * Q4_TG;
                    S.pos += Q4_TG; q4_ctx_push(S, tokens + b0, Q4_TG);
                    if (mdone) { S.mtp_n += Q4_TG; continue; }
                    for (int i = 0; i < Q4_TG; i++) nx[i] = b0 + i + 1 < n ? tokens[b0 + i + 1] : next_tok;
                    q4_gsuper_rows(S, ch, true);
                    const int rm = m.mtp_on ? q4_mtp_feed(m, S, nx.data(), Q4_TG, 0, nullptr) : 0;
                    q4_gsuper_rows(S, ch, false);
                    if (rm < 0) return -1;
                }
                t0 += rows - chunk;
                if (m.cancel.load()) { set_err("cancelled"); return -2; }
                continue;
            }
        }
        // a block that crosses a threshold of the indexer cannot be read at once: a smaller block (64 rows, then 16), then a pass
        std::vector<int32_t> nxb;
        while (N) {
            nxb.resize(N); for (int i = 0; i < N; i++) nxb[i] = t0 + i + 1 < n ? tokens[t0 + i + 1] : next_tok;
            int r; { Q4TopkScope tk(m, q4_read_topk(m)); r = q4_gblock(m, S, tokens + t0, N, m.mtp_on ? nxb.data() : nullptr); }
            if (r < 0) return -1;
            if (r == 0) break;
            N = N > 64 ? 64 : N > 16 ? 16 : 0;
        }
        if (N) {
            {
                const bool mdone = q4_gblk_mtp_take(S);
                for (int ch = 0; ch < N / Q4_TG; ch++) {
                    const int b0 = t0 + ch * Q4_TG;
                    S.pos += Q4_TG; q4_ctx_push(S, tokens + b0, Q4_TG);
                    if (mdone) { S.mtp_n += Q4_TG; continue; }
                    for (int i = 0; i < Q4_TG; i++) nx[i] = b0 + i + 1 < n ? tokens[b0 + i + 1] : next_tok;
                    q4_gblock_rows(S, ch, true);
                    const int rm = m.mtp_on ? q4_mtp_feed(m, S, nx.data(), Q4_TG, 0, nullptr) : 0;
                    q4_gblock_rows(S, ch, false);
                    if (rm < 0) return -1;
                }
                t0 += N - chunk;
                if (m.cancel.load()) { set_err("cancelled"); return -2; }
                continue;
            }
        }
        const int T = std::min(chunk, n - t0);
        if (gpu) { if (q4_gchunk(m, S, tokens + t0, T, nullptr, false, 0, nullptr, nullptr) != 0) return -1; }
        else { mixed.resize((size_t)T * c.hidden); if (!q4_pass(m, S, tokens + t0, T, nullptr, false, mixed.data())) return -1; }
        S.pos += T; q4_ctx_push(S, tokens + t0, T);
        for (int i = 0; i < T; i++) nx[i] = t0 + i + 1 < n ? tokens[t0 + i + 1] : next_tok;
        if (m.mtp_on && q4_mtp_feed(m, S, nx.data(), T, 0, nullptr) < 0) return -1;
        if (m.cancel.load()) { set_err("cancelled"); return -2; }
    }
    return n;
}
// ---- sampled decoding with a top-k sampler. The sampler only needs the K best logits of a row, in decreasing order (ties:
// lowest index): on the GPU graph they are selected on the device (q4_topk), so a megabyte of logits per row no longer
// comes down and the host no longer sorts the vocabulary at every token. tkv / tki: [rows x K].
static void q4_topk_host(const float* lg, int n, int K, float* v, int32_t* ix) {
    std::vector<int32_t> id(n); for (int i = 0; i < n; i++) id[i] = i;
    std::partial_sort(id.begin(), id.begin() + K, id.end(), [lg](int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < K; k++) { ix[k] = id[k]; v[k] = lg[id[k]]; }
}
static bool q4_topk_arg(const Q4Model& m, int K) { if (K < 1 || K > 64 || K > m.c.vocab) { set_err("top-k: 1 .. 64"); return false; } return true; }
// the prompt (MTP entries of every position but the last, as fm_q4_spec_prefill_logits); top-k of the last position.
// Returns the rows of the last pass.
FM_API int fm_q4_topk_prefill(void* p, void* s, const int32_t* tokens, int n, int K, float* tkv, int32_t* tki) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c; const bool gpu = q4_gpu_on(m);
    if (n < 1) { set_err("empty prompt"); return -1; }
    if (!q4_topk_arg(m, K)) return -1;
    if (S.spec_n || (S.g && q4_gstate_pending(S))) { set_err("a verification pass is pending"); return -1; }
    if (m.mtp_on && S.mtp_n != S.pos) { set_err("the MTP cache does not follow the state (reset the state)"); return -1; }
    const int chunk = gpu ? Q4_TG : std::min(m.chunk, Q4_TMAX); std::vector<float> mixed, lg; int last_T = 0;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int T = std::min(chunk, n - t0); const bool last = t0 + T == n; last_T = T;
        if (gpu) { if (q4_gchunk(m, S, tokens + t0, T, nullptr, false, last ? 1 : 0, nullptr, nullptr, last ? K : 0, tkv, tki) != 0) return -1; }
        else {
            mixed.resize((size_t)T * c.hidden);
            if (!q4_pass(m, S, tokens + t0, T, nullptr, false, mixed.data())) return -1;
            if (last) { lg.resize(c.vocab); q4_head(m, mixed.data() + (size_t)(T - 1) * c.hidden, 1, lg.data()); q4_topk_host(lg.data(), c.vocab, K, tkv, tki); }
        }
        S.pos += T; q4_ctx_push(S, tokens + t0, T);
        const int nf = last ? T - 1 : T;
        if (m.mtp_on && nf > 0 && q4_mtp_feed(m, S, tokens + t0 + 1, nf, 0, nullptr) < 0) return -1;
        if (m.cancel.load()) { set_err("cancelled"); return -2; }
    }
    return last_T;
}
// verification pass on T tokens: top-k of every row (fm_q4_spec_commit(n) then keeps the first n)
FM_API int fm_q4_topk_verify(void* p, void* s, const int32_t* tokens, int T, int K, float* tkv, int32_t* tki) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (!q4_topk_arg(m, K)) return -1;
    if (q4_gpu_on(m)) return q4_verify_topk_gpu(m, S, tokens, T, K, tkv, tki);
    std::vector<float> lg((size_t)T * m.c.vocab);
    if (q4_verify_cpu(m, S, tokens, T, nullptr, lg.data()) < 0) return -1;
    for (int i = 0; i < T; i++) q4_topk_host(lg.data() + (size_t)i * m.c.vocab, m.c.vocab, K, tkv + (size_t)i * K, tki + (size_t)i * K);
    return T;
}
// MTP entries of rows [row0, row0 + n) of the last pass (next_tok[i] follows row row0 + i), then the top-k of the block's
// logits for the token after next_tok[n - 1]: the law the caller draws its draft from. row0 < 0 with n == 1: chained draft
// (the block continues on its own output: next_tok[0] is itself a draft; fm_q4_topk_unchain drops such entries again).
// Returns 1, or 0 without an MTP block.
FM_API int fm_q4_topk_feed(void* p, void* s, int row0, const int32_t* next_tok, int n, int K, float* tkv, int32_t* tki) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (!m.mtp_on) return 0;
    if (!q4_topk_arg(m, K)) return -1;
    if (row0 < 0 && (n != 1 || S.mtp_n + 1 > S.max_ctx)) { set_err("chained draft: one position, inside the context"); return -1; }
    if (q4_gpu_on(m)) { if (q4_mtp_gpu2(m, S, next_tok, n, nullptr, row0, nullptr, nullptr, nullptr, true, nullptr, K, tkv, tki) < 0) return -1; return 1; }
    if (row0 >= 0 && row0 + n > S.streams_n) { set_err("MTP feed: rows out of the last pass"); return -1; }
    std::vector<float> lg(m.c.vocab);
    if (q4_mtp_cpu(m, S, next_tok, n, row0 >= 0 ? S.streams.data() + (size_t)row0 * m.c.hc_count * m.c.hidden : nullptr, lg.data(), nullptr) < 0) return -1;
    q4_topk_host(lg.data(), m.c.vocab, K, tkv, tki);
    return 1;
}
FM_API int fm_q4_topk_unchain(void* p, void* s, int k) {
    Q4State& S = *(Q4State*)s; (void)p;
    if (k < 0 || k > S.mtp_n) { set_err("unchain: bad count"); return -1; }
    S.mtp_n -= k; return 0;
}
// MTP entries of rows [row0, row0 + n) of the last pass (next_tok[i] follows row row0 + i), then `depth` drafts
FM_API int fm_q4_spec_feed(void* p, void* s, int row0, const int32_t* next_tok, int n, int depth, int32_t* drafts) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s;
    if (!m.mtp_on) return 0;
    return q4_mtp_feed(m, S, next_tok, n, depth, drafts, row0);
}
// one step: in[0] = the next token (exact, not fed yet), in[1 .. n_in) = drafts of the tokens after it. Runs the pass on these
// n_in tokens, keeps the accepted prefix (1 + a tokens), and returns the a + 1 tokens that follow them in out_new (the last
// one is the next call's in[0]); n_drafts / drafts: the new drafts after it. Returns a + 1, or < 0.
FM_API int fm_q4_spec_step(void* p, void* s, const int32_t* in, int n_in, int depth, int32_t* out_new, int32_t* drafts, int32_t* n_drafts) {
    Q4Model& m = Q4(p); Q4State& S = *(Q4State*)s; const fm_q4_config& c = m.c; const bool gpu = q4_gpu_on(m);
    const int T = n_in; int32_t ids[SPEC_MAX];
    if (T < 1 || T > (gpu ? Q4_TG : SPEC_MAX)) { set_err("speculative step: bad token count"); return -1; }
    if (S.pos + T > S.max_ctx) { set_err("context full"); return -1; }
    if (gpu) {
        if (T == 1) { if (q4_forward_gpu2(m, S, in, 1, nullptr, nullptr, 0, ids, 1) < 0) return -1; }
        else if (q4_verify_gpu2(m, S, in, T, nullptr, nullptr, ids) < 0) return -1;
    } else {
        std::vector<float> lg((size_t)T * c.vocab);
        if (T == 1) { if (q4_forward_cpu(m, S, in, 1, nullptr, lg.data(), 0, 1) < 0) return -1; }
        else if (q4_verify_cpu(m, S, in, T, nullptr, lg.data()) < 0) return -1;
        for (int i = 0; i < T; i++) ids[i] = q4_argmax(lg.data() + (size_t)i * c.vocab, c.vocab);
    }
    int a = 0; while (a + 1 < T && ids[a] == in[a + 1]) a++;
    const int n = a + 1;
    if (T > 1 && (gpu ? q4_commit_gpu(m, S, n) : q4_commit_cpu(m, S, n)) < 0) return -1;
    for (int i = 0; i < n; i++) out_new[i] = ids[i];
    int nd = 0;
    if (m.mtp_on) { nd = q4_mtp_feed(m, S, ids, n, depth, drafts); if (nd < 0) return -1; }
    if (n_drafts) *n_drafts = nd;
    return n;
}

// ---- single blocks (test rig of formic/q4/native.py: the oracle graph with native blocks)
// which: 0 = attention hyper-connection of the layer, 1 = MLP hyper-connection, 2 = final mixer (layer ignored, inj unused)
FM_API int fm_q4_hc(void* p, int layer, int which, const float* X, int T, float* mixed, float* inj) {
    Q4Model& m = Q4(p);
    if (which == 2) { q4_hc(m, m.mixer, X, T, mixed, nullptr); return 0; }
    if (layer < 0 || layer >= m.c.n_layers) { set_err("bad layer"); return -1; }
    q4_hc(m, which ? m.L[layer].hcm : m.L[layer].hca, X, T, mixed, inj); return 0;
}
FM_API int fm_q4_inject(void* p, const float* hyper, const float* blk, const float* inj, int T, float* out) { q4_inject(Q4(p), hyper, blk, inj, T, out); return 0; }
FM_API int fm_q4_moe(void* p, int layer, const float* X, int T, float* Y, int32_t* idx_out, float* wts_out) {
    Q4Model& m = Q4(p); if (layer < 0 || layer >= m.c.n_layers) { set_err("bad layer"); return -1; }
    q4_moe(m, m.L[layer], X, T, Y, idx_out, wts_out); return 0;
}
FM_API int fm_q4_gdn(void* p, int layer, const float* X, int T, float* conv, float* ssm, float* Y) {
    Q4Model& m = Q4(p);
    if (layer < 0 || layer >= m.c.n_layers || m.L[layer].attn) { set_err("not a linear_attention layer"); return -1; }
    q4_gdn(m, m.L[layer], conv, ssm, X, T, Y, nullptr); return 0;
}
// expert selections counted since the load or the last reset: out [n_layers x n_exp]
FM_API int fm_q4_expert_counts(void* p, int64_t* out, int reset) {
    Q4Model& m = Q4(p);
    q4_gpu_counts(m);                                           // device counters -> Ly.cnt
    for (int i = 0; i < m.c.n_layers; i++) for (int e = 0; e < m.c.n_exp; e++) { if (out) out[(size_t)i * m.c.n_exp + e] = (int64_t)m.L[i].cnt[e]; if (reset) m.L[i].cnt[e] = 0; }
    return m.c.n_layers * m.c.n_exp;
}
// out: matrices, index entries built now, index entries loaded, index bytes, index build seconds, E8 weights, package bytes of the matrices
FM_API int fm_q4_info(void* p, double* out, int n) {
    Q4Model& m = Q4(p); double w = 0, b = 0;
    for (auto& M : m.mats) { w += (double)M->m * M->n; b += (double)M->file.size; }
    const double v[7] = { (double)m.mats.size(), (double)m.index_built, (double)m.index_loaded, (double)m.index_bytes, m.index_build_s, w, b };
    for (int i = 0; i < n && i < 7; i++) out[i] = v[i];
    return 7;
}
// seconds spent per block family since the load or the last reset (CPU graph): hc, gdn, attn (without its linears), moe, ple, head
FM_API int fm_q4_times(void* p, double* out, int reset) {
    Q4Model& m = Q4(p); const double v[6] = { m.t_hc, m.t_gdn, m.t_attn, m.t_moe, m.t_ple, m.t_head };
    for (int i = 0; i < 6; i++) out[i] = v[i];
    if (reset) m.t_hc = m.t_gdn = m.t_attn = m.t_moe = m.t_ple = m.t_head = 0;
    return 6;
}
#include "q4_xh.inc"
#include "q4_vm.inc"
#include "q4_multi.inc"
#include "q4_vision.inc"
