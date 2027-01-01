// formic_core.cpp -- Formic Nest (formerly Formic Runtime R0 v2), native core (CPU backend).
//
// * Exact port of the V7 FE8 range decoder (LUMEN_Q1_V3.1/formic_v7/codec/fe8c.c) with an explicit, resumable state.
// * Compatibility view: an index of decoder states (pos, x, range) at page boundaries (groups of whole rows). The index
//   changes no byte of the canonical stream; it is built once by a sequential decode and cached separately.
// * Canonical weight (numeric_contract.json): w = bf16_rne( f32(u) * (f32(step) / 2) ) [ / f32(col_scale) before rounding ].
// * Fused decode + GEMV / small GEMM by pages on persistent worker threads; never a dense copy of a whole matrix.
// * Qwen3.5 text graph (64 layers: 48 Gated DeltaNet + 16 gated full attention), BF16 rounding at the same tensor
//   boundaries as the transformers BF16 reference, FP32 GDN state, BF16 KV cache.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <memory>
#include <chrono>
#include <algorithm>
#include <limits>
#include <map>
#include <unordered_map>
#include <deque>
#include "fm_math.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
// The environment as the process has it now. The C library of this DLL (msvcrt, MinGW builds) keeps its own copy, made when it
// was loaded: what Python sets afterwards (os.environ: the path of cuBLAS, --exact-read, the settings of a profile) never got
// here, and on Windows every prompt was read without cuBLAS (found on an RTX 3060, 2026-12-24).
static const char* fm_getenv(const char* name) {
    static std::mutex mu; static std::map<std::string, std::deque<std::string>> seen;      // (the strings given out stay valid)
    SetLastError(0); const DWORD n = GetEnvironmentVariableA(name, nullptr, 0); if (!n) return nullptr;
    std::string v((size_t)n, '\0'); const DWORD k = GetEnvironmentVariableA(name, &v[0], n); if (k >= n) return nullptr; v.resize(k);
    std::lock_guard<std::mutex> lk(mu); auto& q = seen[name]; if (q.empty() || q.back() != v) q.push_back(v);
    return q.back().c_str();
}
#define getenv fm_getenv
#define FM_API extern "C" __declspec(dllexport)
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#define FM_API extern "C" __attribute__((visibility("default")))
#endif
#include "simd8.h"      // AVX2 on x86-64; exact 8-lane emulation elsewhere (ARM64) or with FORMIC_SIMD_SCALAR (addendum H1)

#define FM_VERSION "formic-r0v2-core 0.1.0"
#define INDEX_MAGIC "FMIDX001"

// ------------------------------------------------------------------------------------------------ errors
static thread_local std::string g_err;
static void set_err(const std::string& s) { g_err = s; }
FM_API const char* fm_last_error() { return g_err.c_str(); }
FM_API const char* fm_version() { return FM_VERSION; }
// formic.api (W0, docs/API_MOTEUR.md): version of the documented fm_* entry points (bumped on any incompatible change)
FM_API int fm_api_version() { return 1; }
FM_API const char* fm_simd() { return FM_SIMD_NAME; }      // "avx2", "emul8-arm64" or "emul8-scalar" (addendum H1)

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------------------------------------ numerics
static inline float bf16r(float f) {          // round-to-nearest-even to bfloat16, returned as float
    uint32_t b; memcpy(&b, &f, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = (b | 0x00400000u) & 0xffff0000u;
    else { b += 0x7fffu + ((b >> 16) & 1u); b &= 0xffff0000u; }
    memcpy(&f, &b, 4); return f;
}
static inline uint16_t bf16bits(float f) { float r = bf16r(f); uint32_t b; memcpy(&b, &r, 4); return (uint16_t)(b >> 16); }
static inline float bf16tof(uint16_t h) { uint32_t b = (uint32_t)h << 16; float f; memcpy(&f, &b, 4); return f; }
static inline __m256 bf16r8(__m256 v) {       // finite inputs only (weights, activations)
    __m256i b = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(b, 16), _mm256_set1_epi32(1));
    b = _mm256_add_epi32(b, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
    b = _mm256_and_si256(b, _mm256_set1_epi32((int)0xffff0000u));
    return _mm256_castsi256_ps(b);
}
static inline float f16tof(uint16_t h) {      // exact IEEE half -> float (subnormals included)
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, b;
    if (e == 0) {
        if (m == 0) b = s;
        else { int sh = 0; while (!(m & 0x400)) { m <<= 1; sh++; } m &= 0x3ff; b = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13); }
    } else if (e == 31) b = s | 0x7f800000u | (m << 13);
    else b = s | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}
static inline float hsum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a)); a = _mm_add_ss(a, _mm_movehdup_ps(a)); return _mm_cvtss_f32(a);
}
static inline float dot_f32(const float* a, const float* b, int n) {   // n % 8 == 0
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0; int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i < n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    return hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}
// R0 v3: portable transcendental functions shared with the GPU graph (native/fm_math.h); vision keeps libm
static const float FM_INF = std::numeric_limits<float>::infinity();
FM_MATH_FUNCS(static inline, FM_INF)
// diagnosis switches (CPU graph only, attribution of numerical differences; never used by the GPU graph):
// FORMIC_DIAG_LIBM=1 -> libm exp/log1p as in R0 v2 ; FORMIC_DIAG_SEQSUM=1 -> sequential sums of squares as in R0 v2
static const bool g_diag_libm = [] { const char* e = getenv("FORMIC_DIAG_LIBM"); return e && std::string(e) == "1"; }();
static const bool g_diag_seq = [] { const char* e = getenv("FORMIC_DIAG_SEQSUM"); return e && std::string(e) == "1"; }();
static inline float d_expf(float x) { return g_diag_libm ? expf(x) : fm_expf(x); }
static inline float sigmoidf_(float x) { return g_diag_libm ? 1.0f / (1.0f + expf(-x)) : fm_sigmoidf(x); }
static inline float siluf_(float x) { return g_diag_libm ? x / (1.0f + expf(-x)) : fm_siluf(x); }
static inline float softplusf_(float x) { return g_diag_libm ? (x > 20.0f ? x : log1pf(expf(x))) : fm_softplusf(x); }
// R0 v3 sum of squares: 32 interleaved partial sums (i = k mod 32, ascending), then the 32 partials in ascending order
// (one warp on the GPU computes exactly this)
static inline float sumsq32(const float* x, int n) {
    if (g_diag_seq) { float s = 0.f; for (int i = 0; i < n; i++) s += x[i] * x[i]; return s; }
    float p[32] = { 0 };
    for (int i = 0; i < n; i++) { float v = x[i] * x[i]; p[i & 31] = p[i & 31] + v; }
    float s = p[0]; for (int k = 1; k < 32; k++) s = s + p[k];
    return s;
}

// ------------------------------------------------------------------------------------------------ crc32 (zlib)
static uint32_t g_crc[8][256];
static void crc_init() {
    static std::once_flag f;
    std::call_once(f, [] {
        for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; g_crc[0][i] = c; }
        for (int t = 1; t < 8; t++) for (int i = 0; i < 256; i++) g_crc[t][i] = (g_crc[t - 1][i] >> 8) ^ g_crc[0][g_crc[t - 1][i] & 0xff];
    });
}
static uint32_t crc32_buf(const uint8_t* p, uint64_t n, uint32_t crc = 0) {
    crc_init(); crc = ~crc;
    while (n >= 8) {
        uint32_t a, b; memcpy(&a, p, 4); memcpy(&b, p + 4, 4); a ^= crc;
        crc = g_crc[7][a & 0xff] ^ g_crc[6][(a >> 8) & 0xff] ^ g_crc[5][(a >> 16) & 0xff] ^ g_crc[4][a >> 24] ^
              g_crc[3][b & 0xff] ^ g_crc[2][(b >> 8) & 0xff] ^ g_crc[1][(b >> 16) & 0xff] ^ g_crc[0][b >> 24];
        p += 8; n -= 8;
    }
    while (n--) crc = g_crc[0][(crc ^ *p++) & 0xff] ^ (crc >> 8);
    return ~crc;
}

// ------------------------------------------------------------------------------------------------ mapped files
struct MappedFile {
    const uint8_t* data = nullptr; uint64_t size = 0;
#ifdef _WIN32
    HANDLE hf = INVALID_HANDLE_VALUE, hm = nullptr;
    bool open(const std::string& path) {
        int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring w(wl, L'\0'); MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wl);
        hf = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li; GetFileSizeEx(hf, &li); size = (uint64_t)li.QuadPart;
        if (size == 0) return true;
        hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) return false;
        data = (const uint8_t*)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        return data != nullptr;
    }
    ~MappedFile() { if (data) UnmapViewOfFile(data); if (hm) CloseHandle(hm); if (hf != INVALID_HANDLE_VALUE) CloseHandle(hf); }
#else
    int fd = -1;
    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY); if (fd < 0) return false;
        struct stat st; fstat(fd, &st); size = (uint64_t)st.st_size; if (!size) return true;
        void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0); if (p == MAP_FAILED) return false;
        data = (const uint8_t*)p;
        ::close(fd); fd = -1;       // the mapping stays valid; Inkling maps > 12 000 files (one per expert matrix and view)
        return true;
    }
    ~MappedFile() { if (data) munmap((void*)data, size); if (fd >= 0) close(fd); }
#endif
};

// ------------------------------------------------------------------------------------------------ FE8 range decoder (exact port of fe8c.c)
static const uint64_t TOP = 1ULL << 56;
static const int LUTB = 12;
static const int PBITS = 18;

struct Tab { int32_t lo = 0, nsym = 0; int lutsh = PBITS - LUTB; std::vector<uint32_t> cum; std::vector<uint16_t> lut; };
struct Dec { const uint8_t* in; int64_t pos, len; uint64_t x, range; };
struct DecState { uint64_t pos, x, range; };

// Decoder implementation switches (they never change a decoded symbol; verified exhaustively against the V7 oracle):
//   g_fast = 0 : literal port of fe8c.c (byte-wise renormalisation loop)
//   g_fast = 1 : branchless renormalisation (k = lzcnt(range) >> 3 bytes at once, big-endian 8-byte load), same bytes
//   g_lutb     : symbol lookup-table bits (V7 uses 12; larger tables shorten the linear scan)
static int g_fast = 0;          // measured: the branchless variant is not faster on Zen 3+ (results/bench_decoder.json)
static int g_lutb = 12;
FM_API void fm_set_decoder(int fast, int lutb) { g_fast = fast; if (lutb >= 8 && lutb <= PBITS) g_lutb = lutb; }

static inline uint8_t dnext(Dec* d) { return d->pos < d->len ? d->in[d->pos++] : (d->pos++, (uint8_t)0); }
static void dec_init(Dec* d) { d->x = 0; for (int i = 0; i < 8; i++) d->x = (d->x << 8) | dnext(d); d->range = ~0ULL; }
static inline uint64_t load_be64(const uint8_t* p) {
    uint64_t v; memcpy(&v, p, 8);
#ifdef _MSC_VER
    return _byteswap_uint64(v);
#else
    return __builtin_bswap64(v);
#endif
}
template <bool F> static inline void dec_upd_t(Dec* d, uint64_t cum, uint64_t f, uint64_t r) {
    d->x -= r * cum; d->range = r * f;
    if (F) {
        // range >= 2^24 here for every model of the codec, so k <= 4; the loop below would shift exactly k bytes in.
        unsigned k = (unsigned)(_lzcnt_u64(d->range) >> 3);
        if (k) {
            if (d->pos + 8 <= d->len) {
                unsigned sh = 8 * k;
                d->x = (d->x << sh) | (load_be64(d->in + d->pos) >> (64 - sh));
                d->range <<= sh; d->pos += k;
                return;
            }
        } else return;
    }
    while (d->range < TOP) { d->x = (d->x << 8) | dnext(d); d->range <<= 8; }
}
template <bool F> static inline uint32_t dec_raw32_t(Dec* d) {
    uint64_t r = d->range >> 16, v = d->x / r; if (v > 0xFFFF) v = 0xFFFF; dec_upd_t<F>(d, v, 1, r);
    uint64_t r2 = d->range >> 16, w = d->x / r2; if (w > 0xFFFF) w = 0xFFFF; dec_upd_t<F>(d, w, 1, r2);
    return (uint32_t)((v << 16) | w);
}
template <bool F> static inline int dec_tab_t(Dec* d, const Tab* t) {
    uint64_t r = d->range >> PBITS, v = d->x / r;
    if (v >= (1ULL << PBITS)) v = (1ULL << PBITS) - 1;
    int s = t->lut[v >> t->lutsh];
    const uint32_t* cum = t->cum.data();
    while (cum[s + 1] <= v) s++;
    dec_upd_t<F>(d, cum[s], cum[s + 1] - cum[s], r);
    return s;
}

// count table T[c][k][r][s] (identical recurrence and unsigned arithmetic)
static uint64_t* g_T = nullptr; static int g_TR = 0;
#define TIDX(c, k, r, s) ((((int64_t)(c) * 9 + (k)) * (g_TR + 1) + (r)) * 4 + (s))
static bool init_counts(int rmax) {
    static std::mutex mu; std::lock_guard<std::mutex> lk(mu);
    if (g_T && g_TR >= rmax) return true;
    free(g_T); g_TR = rmax;
    g_T = (uint64_t*)calloc((size_t)2 * 9 * (g_TR + 1) * 4, sizeof(uint64_t));
    if (!g_T) return false;
    for (int c = 0; c < 2; c++) {
        g_T[TIDX(c, 0, 0, 0)] = 1;
        for (int k = 1; k <= 8; k++)
            for (int r = 0; r <= g_TR; r++)
                for (int s = 0; s < 4; s++) {
                    uint64_t acc = 0;
                    for (int a = c; a * a <= r; a += 2) {
                        acc += g_T[TIDX(c, k - 1, r - a * a, (s - a) & 3)];
                        if (a) acc += g_T[TIDX(c, k - 1, r - a * a, (s + a) & 3)];
                    }
                    g_T[TIDX(c, k, r, s)] = acc;
                }
    }
    return true;
}
template <bool F> static inline void dec_inshell_t(Dec* d, int32_t* u, int m) {
    int r = 8 * m;
    uint64_t n0 = g_T[TIDX(0, 8, r, 0)], n1 = g_T[TIDX(1, 8, r, 0)];
    int c;
    if (n0 && n1) {
        uint64_t rr = d->range / (n0 + n1), v = d->x / rr;
        c = v >= n0; dec_upd_t<F>(d, c ? n0 : 0, c ? n1 : n0, rr);
    } else c = n1 ? 1 : 0;
    int s = 0;
    for (int j = 0; j < 8; j++) {
        int k = 8 - j;
        uint64_t tot = g_T[TIDX(c, k, r, s)];
        uint64_t rr = 0, v = 0; int need = 1; int a = 0; uint64_t cum = 0, f = 0;
        for (int b = c; b * b <= r; b += 2) {
            uint64_t fp = g_T[TIDX(c, k - 1, r - b * b, (s - b) & 3)];
            if (fp == tot) { a = b; f = fp; need = 0; break; }
            if (!rr) { rr = d->range / tot; v = d->x / rr; if (v >= tot) v = tot - 1; }
            if (v < cum + fp) { a = b; f = fp; break; }
            cum += fp;
            if (b) {
                uint64_t fm = g_T[TIDX(c, k - 1, r - b * b, (s + b) & 3)];
                if (fm == tot) { a = -b; f = fm; need = 0; break; }
                if (v < cum + fm) { a = -b; f = fm; break; }
                cum += fm;
            }
        }
        if (need) dec_upd_t<F>(d, cum, f, rr);
        u[j] = a; r -= a * a; s = (s - a) & 3;
    }
}

// ------------------------------------------------------------------------------------------------ FE8 matrix
struct FE8 {
    std::string name, path;
    MappedFile file;
    int mode = -1; uint32_t m = 0, n = 0;
    uint32_t header_crc = 0; uint64_t payload_len = 0;
    std::vector<float> half_step;              // f32(step) / 2, exact
    std::vector<uint16_t> step_bits;
    std::vector<float> col_scale;              // empty if none
    int ntab = 0; Tab tabs[8];
    const uint8_t* stream = nullptr; uint64_t stream_len = 0;
    uint32_t rows_per_page = 0; std::vector<DecState> pages;
    bool shell_ok = true;
    struct FV* fv = nullptr;                   // attached lossless fast view (optional)
    struct FVGpu* fvg = nullptr;               // GPU placement of this matrix (CUDA backend)
    struct FV3* fv3 = nullptr;                 // FV3 tANS view (GPU decode), optional
    int kind = 8;                              // profiling class (K_* below)

    template <bool F> inline void decode_vec(Dec* d, int32_t* u) const {
        if (mode == 0) {
            int s = dec_tab_t<F>(d, &tabs[0]);
            if (s < tabs[0].nsym - 1) dec_inshell_t<F>(d, u, s);
            else for (int j = 0; j < 8; j++) u[j] = (int32_t)dec_raw32_t<F>(d);
        } else {
            int c = dec_tab_t<F>(d, &tabs[0]); int64_t vs = 0;
            const Tab* tc = &tabs[1 + c];
            for (int j = 0; j < 7; j++) {
                int s = dec_tab_t<F>(d, tc); int64_t v;
                if (s < tc->nsym - 1) v = tc->lo + s; else v = (int32_t)dec_raw32_t<F>(d);
                vs += v; u[j] = (int32_t)(2 * v + c);
            }
            int p = (int)(vs & 1); const Tab* tk = &tabs[3 + 2 * c + p];
            int s = dec_tab_t<F>(d, tk); int64_t k;
            if (s < tk->nsym - 1) k = tk->lo + s; else k = (int32_t)dec_raw32_t<F>(d);
            u[7] = (int32_t)(2 * (2 * k + p) + c);
        }
    }
    inline void decode_row(Dec* d, int32_t* u) const {
        const uint32_t nv = n / 8;
        if (g_fast) for (uint32_t j = 0; j < nv; j++) decode_vec<true>(d, u + 8 * j);
        else for (uint32_t j = 0; j < nv; j++) decode_vec<false>(d, u + 8 * j);
    }
    Dec dec_at_page(uint32_t p) const { const DecState& s = pages[p]; return Dec{ stream, (int64_t)s.pos, (int64_t)stream_len, s.x, s.range }; }
    uint32_t npages() const { return (uint32_t)pages.size(); }
    uint32_t page_r0(uint32_t p) const { return p * rows_per_page; }
    uint32_t page_r1(uint32_t p) const { return std::min(m, (p + 1) * rows_per_page); }
    // canonical BF16 values of one decoded row (as float)
    inline void canon_row(const int32_t* u, uint32_t row, float* w) const {
        __m256 hs = _mm256_set1_ps(half_step[row]);
        if (col_scale.empty()) {
            for (uint32_t i = 0; i < n; i += 8) {
                __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(u + i))), hs);
                _mm256_storeu_ps(w + i, bf16r8(v));
            }
        } else {
            for (uint32_t i = 0; i < n; i += 8) {
                __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(u + i))), hs);
                v = _mm256_div_ps(v, _mm256_loadu_ps(col_scale.data() + i));
                _mm256_storeu_ps(w + i, bf16r8(v));
            }
        }
    }
};

static bool rd_uvarint(const uint8_t* b, uint64_t end, uint64_t& pos, uint64_t& out) {
    out = 0; int sh = 0;
    while (true) {
        if (pos >= end || sh > 63) return false;
        uint8_t c = b[pos++]; out |= (uint64_t)(c & 0x7f) << sh; sh += 7;
        if (!(c & 0x80)) return true;
    }
}

static bool parse_fe8(FE8& M, bool check_crc) {
    if (!M.file.open(M.path)) { set_err("cannot open " + M.path); return false; }
    const uint8_t* b = M.file.data; uint64_t sz = M.file.size;
    if (sz < 32 || memcmp(b, "FE8CODC1", 8) != 0) { set_err("not an FE8 blob: " + M.path); return false; }
    uint16_t ver; memcpy(&ver, b + 8, 2); uint8_t mode = b[10], P = b[11];
    uint32_t m, n; memcpy(&m, b + 12, 4); memcpy(&n, b + 16, 4);
    uint64_t plen; memcpy(&plen, b + 20, 8); uint32_t crc; memcpy(&crc, b + 28, 4);
    if (ver != 1 || P != PBITS || mode > 1) { set_err("unsupported FE8 version/mode/P in " + M.path); return false; }
    if (n == 0 || n % 8 || m == 0) { set_err("bad FE8 shape in " + M.path); return false; }
    if (32 + plen != sz) { set_err("FE8 payload length mismatch in " + M.path); return false; }
    const uint8_t* pl = b + 32;
    if (check_crc && crc32_buf(pl, plen) != crc) { set_err("FE8 crc32 mismatch (corrupt): " + M.path); return false; }
    M.mode = mode; M.m = m; M.n = n; M.header_crc = crc; M.payload_len = plen;
    uint64_t pos = 0;
    if ((uint64_t)2 * m > plen) { set_err("truncated steps in " + M.path); return false; }
    M.half_step.resize(m); M.step_bits.resize(m);
    for (uint32_t i = 0; i < m; i++) { uint16_t h; memcpy(&h, pl + 2 * (uint64_t)i, 2); M.step_bits[i] = h; M.half_step[i] = f16tof(h) / 2.0f; }
    pos = 2 * (uint64_t)m;
    // extras
    if (pos + 2 > plen) { set_err("truncated extras in " + M.path); return false; }
    uint16_t cnt; memcpy(&cnt, pl + pos, 2); pos += 2;
    for (int e = 0; e < cnt; e++) {
        if (pos + 2 > plen) { set_err("truncated extra in " + M.path); return false; }
        uint8_t kind = pl[pos], ln = pl[pos + 1]; pos += 2;
        if (pos + ln > plen) { set_err("truncated extra name"); return false; }
        std::string nm((const char*)pl + pos, ln); pos += ln;
        if (kind != 0 || nm != "col_scale") { set_err("unsupported FE8 extra '" + nm + "' in " + M.path + " (refusing to guess its meaning)"); return false; }
        uint8_t ld = pl[pos++]; std::string dt((const char*)pl + pos, ld); pos += ld;
        uint8_t nd = pl[pos++]; uint64_t shp[8] = { 0 }; if (nd != 1) { set_err("col_scale must be 1-D"); return false; }
        memcpy(shp, pl + pos, 8); pos += 8; uint64_t nbytes; memcpy(&nbytes, pl + pos, 8); pos += 8;
        if (shp[0] != n || pos + nbytes > plen) { set_err("bad col_scale"); return false; }
        M.col_scale.resize(n);
        if (dt == "<f4") memcpy(M.col_scale.data(), pl + pos, 4 * (size_t)n);
        else if (dt == "<f2") { for (uint32_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, pl + pos + 2 * i, 2); M.col_scale[i] = f16tof(h); } }
        else { set_err("unsupported col_scale dtype " + dt); return false; }
        pos += nbytes;
    }
    // tables
    if (pos >= plen) { set_err("truncated tables"); return false; }
    int nt = pl[pos++];
    if ((mode == 0 && nt != 1) || (mode == 1 && nt != 7)) { set_err("unexpected table count in " + M.path); return false; }
    M.ntab = nt;
    for (int t = 0; t < nt; t++) {
        uint64_t z, ns;
        if (!rd_uvarint(pl, plen, pos, z) || !rd_uvarint(pl, plen, pos, ns)) { set_err("corrupt table header"); return false; }
        int64_t lo = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
        if (ns == 0 || ns > (1u << 20)) { set_err("bad table size"); return false; }
        std::vector<uint32_t> f; f.reserve((size_t)ns);
        while (f.size() < ns) {
            uint64_t v; if (!rd_uvarint(pl, plen, pos, v)) { set_err("corrupt table"); return false; }
            if (v) f.push_back((uint32_t)v);
            else { uint64_t run; if (!rd_uvarint(pl, plen, pos, run)) { set_err("corrupt table"); return false; } if (f.size() + run > ns) { set_err("corrupt table run"); return false; } f.insert(f.end(), (size_t)run, 0u); }
        }
        uint64_t sum = 0; for (auto x : f) sum += x;
        if (f.size() != ns || sum != (1ull << PBITS)) { set_err("corrupt model table (sum != 2^18) in " + M.path); return false; }
        Tab& T = M.tabs[t]; T.lo = (int32_t)lo; T.nsym = (int32_t)ns;
        T.cum.resize(ns + 1); T.cum[0] = 0; for (size_t i = 0; i < ns; i++) T.cum[i + 1] = T.cum[i] + f[i];
        // lookup table: lut[j] = symbol containing the smallest value of bucket j (decoder starts there, then scans up)
        int lb = g_lutb; T.lutsh = PBITS - lb; T.lut.resize((size_t)1 << lb);
        int s = 0, sh = PBITS - lb;
        for (int j = 0; j < (1 << lb); j++) { uint32_t v = (uint32_t)j << sh; while (s < T.nsym - 1 && T.cum[s + 1] <= v) s++; T.lut[j] = (uint16_t)s; }
    }
    if (mode == 0) {
        // shell symbols 0..nsym-2 are coded exactly; the count table (built once in fm_load, r <= 2400) must cover them
        if (8 * (M.tabs[0].nsym - 2) > g_TR) { set_err("shell index beyond the count table in " + M.path); return false; }
    }
    if (pos + 8 > plen) { set_err("truncated stream length"); return false; }
    uint64_t sl; memcpy(&sl, pl + pos, 8); pos += 8;
    if (pos + sl != plen) { set_err("stream length mismatch in " + M.path); return false; }
    M.stream = pl + pos; M.stream_len = sl;
    return true;
}

// ------------------------------------------------------------------------------------------------ fast view FV1 (lossless re-encoding)
// The SAME E8 codes U, re-encoded as one independent rANS stream per row (32-bit state, 16-bit renormalisation,
// 12-bit probabilities), with the PROD symbol structure of the codec: coset c, v_i = (u_i - c) >> 1 for i < 7 with a
// table per coset, k = v_7 >> 1 with a table per (c, parity of sum v_0..6). Out-of-range values: escape symbol + raw
// int32 stored at the head of the row. Derived, versioned, deletable; never replaces the canonical package; every row
// ends with the encoder's initial state (integrity check) and every matrix is verified against the canonical decoder.
// FV2 (this version): the 8 rows of a group (rows 8g..8g+7) are decoded in lockstep in the 8 AVX2 lanes and share ONE
// word stream, written in the exact order the decoder consumes it (steps ascending, lanes ascending among the lanes that
// renormalise) -> renormalisation is one 16-byte load + a permutation, no gather. Group layout:
// u32 nraw[8] | int32 raw (lane 0 values, lane 1 values, ...) | u32 state[8] | u16 words[] | pad to 4 bytes.
static const uint32_t FV_PB = 12, FV_MASK = (1u << FV_PB) - 1, FV_L = 1u << 16;
static const char FV_MAGIC[8] = { 'F', 'M', 'F', 'V', '0', '0', '0', '2' };
static __m256i g_perm[256];          // renormalisation permutation: lane l takes word #popcount(mask & ((1<<l)-1))
static void perm_init() {
    static std::once_flag f;
    std::call_once(f, [] {
        for (int m = 0; m < 256; m++) {
            alignas(32) int32_t idx[8];
            for (int l = 0; l < 8; l++) { int c = 0; for (int q = 0; q < l; q++) c += (m >> q) & 1; idx[l] = c; }
            g_perm[m] = _mm256_load_si256((const __m256i*)idx);
        }
    });
}
struct FVHdr {
    char magic[8]; uint32_t version, m, n, ntab, pb, flags;
    uint64_t src_size; uint32_t src_crc, data_crc;
    uint64_t total, off_steps, off_tabs, off_rows, off_data, data_len;
};
struct FV {
    MappedFile file; FVHdr h{};
    int32_t lo[8] = { 0 }; uint32_t esc[8] = { 0 };
    std::vector<uint32_t> slot;            // 7 * 4096 packed entries: sym | freq << 8 | (slot - cum) << 20
    const uint64_t* grpoff = nullptr; const uint8_t* data = nullptr;   // group g (rows 8g..8g+7): [grpoff[g], grpoff[g+1])
    uint32_t rows_per_task = 32;
    // FV2-K resume index (optional, R0 v3): the columns are cut into nseg segments of seg_blocks E8 blocks; for every
    // group g and segment s >= 1, the exact decoder state at the segment start, snapshotted from the sequential decode:
    // u32 x[8] (lane states), u32 word offset (bytes from the group start), [u32 raw cursor[8] if the matrix has escapes].
    // Segments decode independently (GPU parallelism along K). Numerical contract: per row and token, a0/a1 restart at
    // each segment, p_s = a0 + a1, y = bf16(((p_0 + p_1) + p_2) + ...) -- identical for the CPU and the GPU; nseg = 1 is
    // exactly the R0 v2 order.
    uint32_t seg_blocks = 0, nseg = 1, res_stride = 0; bool has_esc = false;
    std::vector<uint32_t> res;             // [(g * (nseg - 1) + s - 1) * res_stride]
    bool virt = false;                     // Qwen4 (q4.inc): the segmentation is fixed by the model's policy for every matrix; `res`
                                           // (resume states) is then loaded only for a matrix decoded by the GPU kernel fk
    uint32_t sb(uint32_t nb) const { return nseg > 1 ? seg_blocks : nb; }
};

// AVX2: the 8 rows of a group decoded in lockstep (lane = row). Sink receives, for each 8-column block j, the canonical
// BF16 weights w[i] and the codes u[i] of the 8 rows for the 8 coordinates (lanes = rows).
struct FV8 {
    __m256i X, RI; __m256 hs; const uint8_t* wp; const uint8_t* end; const uint8_t* rawp[8]; uint32_t nraw[8];
};
static inline void fv8_init(FV8& L, const FV& F, const FE8& M, uint32_t r0) {
    const uint32_t g = r0 / 8;
    const uint8_t* p = F.data + F.grpoff[g];
    uint32_t nr[8]; memcpy(nr, p, 32);
    const uint8_t* raw = p + 32; size_t tot = 0;
    for (int l = 0; l < 8; l++) { L.rawp[l] = raw + 4 * tot; L.nraw[l] = nr[l]; tot += nr[l]; }
    alignas(32) int32_t x[8]; memcpy(x, raw + 4 * tot, 32);
    L.X = _mm256_load_si256((const __m256i*)x); L.RI = _mm256_setzero_si256();
    L.wp = raw + 4 * tot + 32; L.end = F.data + F.grpoff[g + 1];
    L.hs = _mm256_loadu_ps(M.half_step.data() + r0);
}
FM_API void fm_set_fv_diag(int) {}      // FV1 diagnosis switch (word-gather cost), obsolete with FV2
// one rANS step for 8 lanes with per-lane table offsets (tidx = table * 4096); returns symbols
static inline __m256i fv8_step(FV8& L, const int* S, __m256i tidx) {
    const __m256i mask12 = _mm256_set1_epi32(4095), m255 = _mm256_set1_epi32(255), zero = _mm256_setzero_si256();
    __m256i slot = _mm256_and_si256(L.X, mask12);
    __m256i e = _mm256_i32gather_epi32(S, _mm256_add_epi32(tidx, slot), 4);
    __m256i f = _mm256_and_si256(_mm256_srli_epi32(e, 8), mask12);
    __m256i b = _mm256_srli_epi32(e, 20);
    __m256i x = _mm256_add_epi32(_mm256_mullo_epi32(f, _mm256_srli_epi32(L.X, FV_PB)), b);
    __m256i need = _mm256_cmpeq_epi32(_mm256_srli_epi32(x, 16), zero);
    int mk = _mm256_movemask_ps(_mm256_castsi256_ps(need));
    if (mk) {
        // the next popcount(mk) words of the shared stream go, in order, to the lanes that renormalise
        __m256i wv = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)L.wp));
        wv = _mm256_permutevar8x32_epi32(wv, g_perm[mk]);
        x = _mm256_blendv_epi8(x, _mm256_or_si256(_mm256_slli_epi32(x, 16), wv), need);
        L.wp += 2 * _mm_popcnt_u32((unsigned)mk);
    }
    L.X = x;
    return _mm256_and_si256(e, m255);
}
// value of a v/k symbol with escapes (rare) resolved from each lane's raw list
static inline __m256i fv8_value(FV8& L, __m256i s, __m256i lo, __m256i esc) {
    __m256i isesc = _mm256_cmpeq_epi32(s, esc);
    __m256i v = _mm256_add_epi32(lo, s);
    int mk = _mm256_movemask_ps(_mm256_castsi256_ps(isesc));
    if (mk) {
        alignas(32) int32_t vv[8], ri[8]; _mm256_store_si256((__m256i*)vv, v); _mm256_store_si256((__m256i*)ri, L.RI);
        for (int l = 0; l < 8; l++) if (mk & (1 << l)) { int32_t r = 0; if ((uint32_t)ri[l] < L.nraw[l]) memcpy(&r, L.rawp[l] + 4 * (size_t)ri[l], 4); vv[l] = r; ri[l]++; }
        v = _mm256_load_si256((const __m256i*)vv); L.RI = _mm256_load_si256((const __m256i*)ri);
    }
    return v;
}
template <class Sink> static inline void fv8_block(FV8& L, const FV& F, uint32_t j, Sink& sink) {
    const int* S = (const int*)F.slot.data();
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i lo_all = _mm256_loadu_si256((const __m256i*)F.lo), esc_all = _mm256_loadu_si256((const __m256i*)F.esc);
    __m256i c = fv8_step(L, S, _mm256_setzero_si256());
    __m256i t = _mm256_add_epi32(c, one);                       // table 1 + c
    __m256i tidx = _mm256_slli_epi32(t, 12);
    __m256i lo = _mm256_permutevar8x32_epi32(lo_all, t), esc = _mm256_permutevar8x32_epi32(esc_all, t);
    __m256i vs = _mm256_setzero_si256(); __m256 w[8]; __m256i u[8];
    for (int i = 0; i < 7; i++) {
        __m256i v = fv8_value(L, fv8_step(L, S, tidx), lo, esc);
        vs = _mm256_add_epi32(vs, v);
        u[i] = _mm256_add_epi32(_mm256_slli_epi32(v, 1), c);
        w[i] = bf16r8(_mm256_mul_ps(_mm256_cvtepi32_ps(u[i]), L.hs));
    }
    __m256i p = _mm256_and_si256(vs, one);
    __m256i tk = _mm256_add_epi32(_mm256_set1_epi32(3), _mm256_add_epi32(_mm256_slli_epi32(c, 1), p));
    __m256i k = fv8_value(L, fv8_step(L, S, _mm256_slli_epi32(tk, 12)), _mm256_permutevar8x32_epi32(lo_all, tk), _mm256_permutevar8x32_epi32(esc_all, tk));
    u[7] = _mm256_add_epi32(_mm256_slli_epi32(_mm256_add_epi32(_mm256_slli_epi32(k, 1), p), 1), c);
    w[7] = bf16r8(_mm256_mul_ps(_mm256_cvtepi32_ps(u[7]), L.hs));
    sink(j, w, u);
}
// software prefetch of the group's word stream
static int g_fv_prefetch = 512;      // bytes ahead; 0 disables
FM_API void fm_set_fv_prefetch(int bytes) { g_fv_prefetch = bytes; }
static inline void fv8_prefetch(const FV8& L) {
    if (g_fv_prefetch) _mm_prefetch((const char*)L.wp + g_fv_prefetch, _MM_HINT_T0);
}
// integrity at the end of a group: every lane back to the encoder's initial state, all escapes and words consumed exactly
static inline bool fv8_end_ok(const FV8& L) {
    __m256i ok = _mm256_cmpeq_epi32(L.X, _mm256_set1_epi32((int)FV_L));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(ok)) != 0xFF) return false;
    alignas(32) int32_t ri[8]; _mm256_store_si256((__m256i*)ri, L.RI);
    for (int l = 0; l < 8; l++) if ((uint32_t)ri[l] != L.nraw[l]) return false;
    return L.wp <= L.end && L.end - L.wp < 4;               // only the 4-byte alignment padding may remain
}
static inline float hsum_lane(__m256 v, int l) { alignas(32) float t[8]; _mm256_store_ps(t, v); return t[l]; }

// (FV1 had independent per-row streams and scalar alternative kernels; measured slower, removed with FV2.)
FM_API void fm_set_fv_kernel(int) {}

#include "fv3_types.inc"
#include "lp_kernels.inc"   // W2 logits processor: tables + kernel source (lp.inc: host side)
#include "cuda_backend.inc"

// ------------------------------------------------------------------------------------------------ raw small tensors
struct RawT { std::string name; std::vector<uint32_t> shape; std::vector<float> v; std::vector<uint16_t> f16; };
static bool load_raw(const std::string& path, RawT& R) {
    MappedFile f; if (!f.open(path)) { set_err("cannot open " + path); return false; }
    const uint8_t* b = f.data; uint64_t sz = f.size;
    if (sz < 14 || memcmp(b, "FE8RAW01", 8) != 0) { set_err("not a raw tensor: " + path); return false; }
    uint32_t crc; memcpy(&crc, b + 8, 4);
    if (crc32_buf(b + 12, sz - 12) != crc) { set_err("raw crc32 mismatch: " + path); return false; }
    uint64_t p = 12; uint8_t ld = b[p++]; std::string dt((const char*)b + p, ld); p += ld;
    uint8_t nd = b[p++]; uint64_t cnt = 1; R.shape.clear();
    for (int i = 0; i < nd; i++) { uint64_t s; memcpy(&s, b + p, 8); p += 8; R.shape.push_back((uint32_t)s); cnt *= s; }
    if (dt != "<f2" || p + 2 * cnt != sz) { set_err("unsupported raw tensor (dtype " + dt + ") " + path); return false; }
    R.v.resize((size_t)cnt); R.f16.resize((size_t)cnt);
    for (uint64_t i = 0; i < cnt; i++) { uint16_t h; memcpy(&h, b + p + 2 * i, 2); R.f16[i] = h; R.v[i] = f16tof(h); }
    return true;
}

// ------------------------------------------------------------------------------------------------ denormal probe / FTZ (addendum H3)
// FORMIC_FTZ=1: the CPU graph runs with subnormals flushed to zero (diagnostic witness for a GPU that flushes them).
// FORMIC_DENORM_PROBE=1: counts subnormal values at fixed points of the CPU graph; it only READS values (no change).
static const bool g_ftz = [] { const char* e = getenv("FORMIC_FTZ"); return e && std::string(e) == "1"; }();
static const bool g_dprobe = [] { const char* e = getenv("FORMIC_DENORM_PROBE"); return e && std::string(e) == "1"; }();
enum { DN_GDN_STATE, DN_GDN_DECAY, DN_GDN_OUT, DN_ATTN_PROB, DN_ATTN_OUT, DN_LINEAR_OUT, DN_NORM_OUT, DN_MLP_ACT, DN_N };
static const char* const DN_NAMES[DN_N] = { "gdn_state", "gdn_decay", "gdn_out", "attn_prob", "attn_out", "linear_out", "norm_out", "mlp_act" };
static std::atomic<uint64_t> g_dn_sub[DN_N], g_dn_tot[DN_N], g_dn_zero[DN_N];
static inline bool is_sub(float v) { uint32_t b; memcpy(&b, &v, 4); return (b & 0x7f800000u) == 0 && (b & 0x007fffffu) != 0; }
static inline void dn_count(int k, const float* v, size_t n, size_t stride = 1) {
    uint64_t s = 0, z = 0;
    for (size_t i = 0; i < n; i++) { const float x = v[i * stride]; s += is_sub(x); z += (x == 0.0f); }
    g_dn_sub[k].fetch_add(s, std::memory_order_relaxed); g_dn_tot[k].fetch_add(n, std::memory_order_relaxed);
    g_dn_zero[k].fetch_add(z, std::memory_order_relaxed);
}
static inline void fp_mode_apply() { if (g_ftz) fm_fp_ftz_on(); }
FM_API int fm_denorm_flags() { return (g_ftz ? 1 : 0) | (g_dprobe ? 2 : 0); }
// out[3 * k + 0..2] = subnormal count, total count, exact zeros, for k < DN_N; returns DN_N
FM_API int fm_denorm_stats(double* out, int n) {
    for (int k = 0; k < DN_N && 3 * k + 2 < n; k++) {
        out[3 * k] = (double)g_dn_sub[k].load(); out[3 * k + 1] = (double)g_dn_tot[k].load(); out[3 * k + 2] = (double)g_dn_zero[k].load();
    }
    return DN_N;
}
FM_API const char* fm_denorm_name(int k) { return k >= 0 && k < DN_N ? DN_NAMES[k] : ""; }
FM_API void fm_denorm_reset() { for (int k = 0; k < DN_N; k++) { g_dn_sub[k] = 0; g_dn_tot[k] = 0; g_dn_zero[k] = 0; } }

// ------------------------------------------------------------------------------------------------ thread pool (persistent workers)
class Pool {
public:
    explicit Pool(int n) : nth_(std::max(1, n)) {
        for (int i = 1; i < nth_; i++) th_.emplace_back([this, i] { fp_mode_apply(); loop(i); });
    }
    ~Pool() { { std::lock_guard<std::mutex> lk(mu_); stop_ = true; gen_++; } cv_.notify_all(); for (auto& t : th_) t.join(); }
    int size() const { return nth_; }
    // run fn(task, tid) for task in [0, ntasks), dynamic scheduling; caller participates as tid 0
    void run(int ntasks, const std::function<void(int, int)>& fn) {
        if (ntasks <= 0) return;
        fp_mode_apply();                                   // caller thread too (FORMIC_FTZ diagnostic only)
        std::lock_guard<std::mutex> callers(run_mu_);     // one caller at a time (per-thread scratch buffers are shared)
        if (nth_ == 1 || ntasks == 1) { for (int t = 0; t < ntasks; t++) fn(t, 0); return; }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn; ntasks_ = ntasks; next_.store(0); active_.store(nth_ - 1); gen_++;
        }
        cv_.notify_all();
        work(0);
        while (active_.load(std::memory_order_acquire) > 0) _mm_pause();
        fn_ = nullptr;
    }
private:
    void work(int tid) {
        while (true) { int t = next_.fetch_add(1); if (t >= ntasks_) break; (*fn_)(t, tid); }
    }
    void loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_; if (stop_) return;
            }
            work(tid);
            active_.fetch_sub(1, std::memory_order_release);
        }
    }
    int nth_; std::vector<std::thread> th_;
    std::mutex run_mu_;
    std::mutex mu_; std::condition_variable cv_; uint64_t gen_ = 0; bool stop_ = false;
    const std::function<void(int, int)>* fn_ = nullptr; int ntasks_ = 0;
    std::atomic<int> next_{ 0 }, active_{ 0 };
};

// ------------------------------------------------------------------------------------------------ config / model
struct fm_config {
    int32_t hidden, inter, n_layers, vocab, n_heads, n_kv, head_dim;
    int32_t lin_nk, lin_nv, lin_dk, lin_dv, conv_k, rot_dim;
    float eps, rope_theta;
    int32_t layer_is_attn[128];
};

struct Layer {
    bool attn = false;
    // GDN
    FE8 *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *out = nullptr;
    std::vector<float> A_log, dt_bias, conv_w, gnorm_w;
    // attention
    FE8 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
    std::vector<float> q_norm, k_norm;
    // MLP + norms
    FE8 *gate = nullptr, *up = nullptr, *down = nullptr;
    std::vector<float> in_ln, post_ln;
    int attn_slot = -1, gdn_slot = -1;
};

// ---- profiling (fm_prof_*): wall-clock time per phase, per class of linear (host wall + GPU kernel time measured with
// CUDA events when level >= 2), launch / synchronisation / transfer counters. Level 0 costs two clock reads per phase.
// R0 v3 / 3090 (A5): a speculative verification (linear or tree) checks up to SPEC_MAX tokens in one pass (was 8). The
// projections of 9..16 tokens run as chunks of <= 8 tokens per launch (unchanged kernels, same per-token order).
static const int SPEC_MAX = 16;
// P_SYNCW (R0 v3 / 3090, A0): host time blocked in stream synchronisations of the GPU graph (forward, lm_head download,
// MTP step, commit): wall time of a call minus P_SYNCW = host-side work (launches, embedding, rope, Python excluded)
// P_SELECT: device top-k / argmax selection of logit rows (A1 / A3), host side incl. its small download
enum { P_FWD, P_EMBED, P_NORM, P_GDN, P_ATTN, P_ACT, P_BACKUP, P_TRACE, P_LIN, P_LIN_ENQ, P_LIN_CPU, P_LIN_WAIT, P_HEAD, P_MTP, P_COMMIT,
       P_SYNCW, P_SELECT, P_LAUNCH, P_N };       // P_LAUNCH: host time inside cuLaunchKernel (read from the backend)
enum { K_GDN_IN, K_GDN_OUT, K_ATTN_QKV, K_ATTN_O, K_MLP_GU, K_MLP_DOWN, K_HEAD, K_MTP, K_OTHER, K_N };
struct Prof {
    int level = 0;
    double t[P_N] = { 0 };
    double kwall[K_N] = { 0 }, kgpu[K_N] = { 0 }; uint64_t kcalls[K_N] = { 0 }, kweights[K_N] = { 0 }, kbytes[K_N] = { 0 };
    uint64_t n_runlin = 0;
};
struct PScope {                                  // adds the elapsed wall time to prof.t[k] at scope exit
    double* acc; double t0;
    PScope(double* a) : acc(a), t0(now_s()) {}
    ~PScope() { *acc += now_s() - t0; }
};

struct Model {
    Prof prof;
    std::string pkg, cache;
    fm_config cfg{};
    std::vector<std::unique_ptr<FE8>> mats;
    std::vector<Layer> layers;
    FE8* embed = nullptr; FE8* head = nullptr;
    std::vector<float> final_norm;
    // MTP block (Qwen3-Next style): fc(concat(norm_e(embed(x_{p+1})), norm_h(h_p))) -> 1 gated full-attention layer -> norm -> lm_head
    bool has_mtp = false; FE8* mtp_fc = nullptr; Layer mtp_layer; std::vector<float> mtp_norm, mtp_pre_emb, mtp_pre_hid;
    // Vision tower (Qwen3.5 / Qwen3-VL style ViT, 27 blocks), run on demand on the CPU
    struct VBlock { FE8 *qkv = nullptr, *proj = nullptr, *fc1 = nullptr, *fc2 = nullptr; std::vector<float> n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b; };
    bool has_vision = false; FE8 *v_patch = nullptr, *v_pos = nullptr, *v_mfc1 = nullptr, *v_mfc2 = nullptr;
    std::vector<float> v_patch_b, v_mnw, v_mnb, v_mfc1_b, v_mfc2_b; std::vector<VBlock> v_blocks;
    std::vector<float> rope_inv;           // rot_dim/2 inverse frequencies (f32, torch formula)
    std::unique_ptr<Pool> pool;
    int n_attn = 0, n_gdn = 0;
    uint32_t max_n = 0;
    std::vector<std::vector<int32_t>> ubuf, ubuf8; std::vector<std::vector<float>> wbuf, wbuf8;
    std::vector<std::unique_ptr<FV>> fvs;
    std::vector<std::unique_ptr<struct FV3>> fv3s;
    std::atomic<int> fv_err{ 0 };
    uint64_t fv_bytes = 0; int fv_attached = 0;
    GpuBackend* gpu = nullptr; bool gpu_enabled = true;
    struct GGraph* graph = nullptr; bool graph_enabled = true;      // R0 v3 GPU text graph (gpu_graph.inc)
    struct DraftHead* dh = nullptr;                                 // R0 v3 draft lm_head for MTP drafts only (gpu_graph.inc)
    std::string fx_mode; bool fx_mode_set = false;                  // R0 v3 F1X4 selection (fm_gpu_set_f1x4; else FORMIC_F1X4)
    struct TreePHost { int32_t on = 0; int32_t parent[16] = { 0 }; uint32_t mask[16] = { 0 }; int32_t save = 0; int32_t depth[16] = { 0 }; } tree;   // draft tree of the current pass (<= SPEC_MAX nodes)
    bool place_mtp = true;                                          // place the MTP matrices in VRAM (fm_gpu_place_mtp)
    const float* mm_embeds = nullptr; const uint8_t* mm_mask = nullptr; const int32_t* mm_pos3 = nullptr; const int32_t* cur_pos3 = nullptr;
    // R0 v3 / 3090 (A1, A3): device selection of logit rows. During a call with sel_K > 0, the lm_head rows are not
    // downloaded: g_select writes per row (count, overflow, argmax, max, k-th value, sum exp, ids, values of every logit
    // >= the k-th largest) to sel_out. The rows stay in the device buffer LOG until the next head (head_gen counts the
    // heads; fm_logits_fetch gives a full row back while head_gen is unchanged).
    int sel_K = 0; int32_t* sel_out = nullptr; uint64_t head_gen = 0; int log_rows = 0, log_n = 0;
    LPArm lp;                                                       // W2 logits processor armed for the next call (lp.inc)
    bool fh_chain = false;          // GG.FH row 0 = post-norm hidden state of the last MTP step (device chaining of drafts)
    const void* fh_state = nullptr; int fh_mtp_pos = -1; uint64_t fh_epoch = 0;   // ... of that state, at that MTP position
    int single_mode = -1;           // A2: single-chunk path (-1: FORMIC_SINGLE, default on); fm_gpu_set_exec
    // A1: exact cache of decoded embedding rows (outputs of canon_row, keyed by token id; FIFO eviction)
    std::unordered_map<int32_t, std::vector<float>> ecache; std::deque<int32_t> efifo; size_t ecap = 8192; uint64_t ehit = 0, emiss = 0;
    std::atomic<int> cancel{ 0 };
    // stats
    double t_linear = 0, t_other = 0, t_total = 0; uint64_t weights_decoded = 0; uint64_t n_forward = 0, n_tokens = 0;
    uint64_t index_bytes = 0; double index_build_s = 0; int index_built = 0, index_loaded = 0;
    uint32_t page_bytes = 65536;
};

struct GdnTrace { std::vector<float> x, a, b; };
struct State {
    int max_ctx = 0, pos = 0;
    std::vector<std::vector<uint16_t>> kc, vc;     // [attn layer][max_ctx * n_kv * head_dim]
    std::vector<std::vector<float>> ssm;           // [gdn layer][nv * dk * dv]
    std::vector<std::vector<float>> conv;          // [gdn layer][(conv_k-1) * conv_dim]   oldest first
    // pending speculative verification: state before the pass + per-GDN-layer inputs, until fm_spec_commit
    int mtp_pos = 0;                               // positions already processed by the MTP layer (its KV slot is the last one)
    uint64_t epoch = 0;                            // bumped by reset / copy (invalidates a device-chained MTP hidden state)
    int rope_delta = 0;                            // mRoPE offset: text position = index + rope_delta (images advance positions by max(h, w))
    int spec_n = 0, spec_pos0 = 0; bool spec_tree = false;      // spec_tree: pending verification is a draft tree (GPU graph)
    std::vector<std::vector<float>> spec_ssm, spec_conv;
    std::vector<GdnTrace> spec_trace;
    struct GState* g = nullptr;                    // device copy (R0 v3 GPU graph); dev = the device copy is authoritative
    bool dev = false;
    bool want_paged = false;                       // R1: its device copy takes the KV rows from the pool (fm_state_set_paged)
    ~State();
};

// ------------------------------------------------------------------------------------------------ index (compatibility view)
static uint32_t choose_rows_per_page(const FE8& M, uint32_t page_bytes, bool row_access) {
    if (row_access) return 1;
    double bpr = (double)M.stream_len / M.m;
    uint32_t R = (uint32_t)std::max(1.0, std::floor(page_bytes / std::max(bpr, 1.0)));
    uint32_t cap = (M.m + 31) / 32;          // at least 32 pages when possible (parallelism)
    R = std::max(1u, std::min(R, cap));
    return R;
}

static bool build_matrix_index(FE8& M, uint32_t R) {
    M.rows_per_page = R;
    uint32_t np = (M.m + R - 1) / R;
    M.pages.assign(np, DecState{ 0, 0, 0 });
    Dec d{ M.stream, 0, (int64_t)M.stream_len, 0, 0 }; dec_init(&d);
    std::vector<int32_t> u(M.n);
    for (uint32_t row = 0; row < M.m; row++) {
        if (row % R == 0) M.pages[row / R] = DecState{ (uint64_t)d.pos, d.x, d.range };
        M.decode_row(&d, u.data());
    }
    if (d.pos > d.len + 8) { set_err("corrupt stream (read past end) in " + M.path); return false; }
    return true;
}

struct IndexEntryHdr { uint64_t file_size; uint32_t header_crc, m, n, R, npages, mode; };

static bool save_index(Model& md) {
    std::string path = md.cache + "/fe8_index_v1.bin", tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb"); if (!f) { set_err("cannot write index " + tmp); return false; }
    fwrite(INDEX_MAGIC, 1, 8, f); uint32_t cnt = (uint32_t)md.mats.size(); fwrite(&cnt, 4, 1, f);
    fwrite(&md.page_bytes, 4, 1, f);
    for (auto& mp : md.mats) {
        FE8& M = *mp; uint32_t ln = (uint32_t)M.name.size(); fwrite(&ln, 4, 1, f); fwrite(M.name.data(), 1, ln, f);
        IndexEntryHdr h{ M.file.size, M.header_crc, M.m, M.n, M.rows_per_page, M.npages(), (uint32_t)M.mode };
        fwrite(&h, sizeof(h), 1, f); fwrite(M.pages.data(), sizeof(DecState), M.pages.size(), f);
    }
    bool ok = fflush(f) == 0; fclose(f);
    if (!ok) { set_err("index write failed"); return false; }
#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) { set_err("index rename failed"); return false; }
#else
    if (rename(tmp.c_str(), path.c_str())) { set_err("index rename failed"); return false; }
#endif
    return true;
}

static void load_index(Model& md, std::vector<bool>& have) {
    have.assign(md.mats.size(), false);
    std::string path = md.cache + "/fe8_index_v1.bin";
    FILE* f = fopen(path.c_str(), "rb"); if (!f) return;
    char mg[8]; uint32_t cnt = 0, pb = 0;
    if (fread(mg, 1, 8, f) != 8 || memcmp(mg, INDEX_MAGIC, 8) || fread(&cnt, 4, 1, f) != 1 || fread(&pb, 4, 1, f) != 1 || pb != md.page_bytes) { fclose(f); return; }
    std::vector<int> byname;
    for (uint32_t e = 0; e < cnt; e++) {
        uint32_t ln; if (fread(&ln, 4, 1, f) != 1 || ln > 4096) break;
        std::string nm(ln, '\0'); if (fread(&nm[0], 1, ln, f) != ln) break;
        IndexEntryHdr h; if (fread(&h, sizeof(h), 1, f) != 1) break;
        std::vector<DecState> pg(h.npages); if (fread(pg.data(), sizeof(DecState), h.npages, f) != h.npages) break;
        for (size_t i = 0; i < md.mats.size(); i++) {
            FE8& M = *md.mats[i];
            if (M.name == nm && M.file.size == h.file_size && M.header_crc == h.header_crc && M.m == h.m && M.n == h.n && (uint32_t)M.mode == h.mode
                && h.R >= 1 && h.npages == (M.m + h.R - 1) / h.R) {
                M.rows_per_page = h.R; M.pages.swap(pg); have[i] = true; break;
            }
        }
    }
    fclose(f);
}

// ------------------------------------------------------------------------------------------------ linear kernels
struct LinJob { const FE8* M; const float* X; int ldx; float* Y; int ldy; const float* bias = nullptr; };   // Y[t*ldy + row] = bf16(W[row] . X[t] (+ bias[row], fp32))

// 8x8 float transpose (in registers): r[i] = row i -> r[j] = column j
static inline void transpose8(__m256* r) {
    __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r[0] = _mm256_permute2f128_ps(s0, s4, 0x20); r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
    r[2] = _mm256_permute2f128_ps(s2, s6, 0x20); r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
    r[4] = _mm256_permute2f128_ps(s0, s4, 0x31); r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
    r[6] = _mm256_permute2f128_ps(s2, s6, 0x31); r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}
// prefill micro-kernel: 4 rows of W (row-major, stride n) x TT tokens, register tile of 4 x TT accumulators
template <int TT> static inline void gemm_tile4(const float* W, int n, const float* X, int ldx, float* Y, int ldy, int row0, const float* bias) {
    __m256 acc[4][TT];
    for (int r = 0; r < 4; r++) for (int t = 0; t < TT; t++) acc[r][t] = _mm256_setzero_ps();
    for (int k = 0; k < n; k += 8) {
        __m256 x[TT];
        for (int t = 0; t < TT; t++) x[t] = _mm256_loadu_ps(X + (size_t)t * ldx + k);
        for (int r = 0; r < 4; r++) {
            __m256 w = _mm256_loadu_ps(W + (size_t)r * n + k);
            for (int t = 0; t < TT; t++) acc[r][t] = _mm256_fmadd_ps(w, x[t], acc[r][t]);
        }
    }
    for (int r = 0; r < 4; r++) for (int t = 0; t < TT; t++) { float v = hsum8(acc[r][t]); if (bias) v += bias[row0 + r]; Y[(size_t)t * ldy + row0 + r] = bf16r(v); }
}

static const bool g_cpu_tile_prefill = [] { const char* e = getenv("FORMIC_CPU_TILE_PREFILL"); return e && std::string(e) == "1"; }();
// FV task: rows [r0, r1) (multiple of 8) through the AVX2 8-lane decoder
static void fv_task(Model& md, const LinJob& J, uint32_t r0, uint32_t r1, int T, int tid) {
    const FE8& M = *J.M; const FV& F = *M.fv; const uint32_t nb = M.n / 8; const int n = (int)M.n;
    const uint32_t SB = F.sb(nb);                 // E8 blocks per segment (nb if not segmented)
    // segment fold: acc = p_0, then acc = acc + p_s with p_s = a0 + a1 (R0 v3 contract; nseg = 1 -> y = a0 + a1)
    auto fold = [](__m256& acc, __m256& a0, __m256& a1, bool first) {
        __m256 p = _mm256_add_ps(a0, a1); acc = first ? p : _mm256_add_ps(acc, p); a0 = _mm256_setzero_ps(); a1 = a0; };
    if (T == 1 && SB != nb) {
        const float* x = J.X;
        for (uint32_t r = r0; r + 8 <= r1; r += 8) {
            FV8 A; fv8_init(A, F, M, r); __m256 a0 = _mm256_setzero_ps(), a1 = a0, acc = a0;
            auto sa = [&](uint32_t j, const __m256* w, const __m256i*) { const float* xx = x + 8 * j;
                for (int i = 0; i < 8; i += 2) { a0 = _mm256_fmadd_ps(w[i], _mm256_broadcast_ss(xx + i), a0); a1 = _mm256_fmadd_ps(w[i + 1], _mm256_broadcast_ss(xx + i + 1), a1); } };
            for (uint32_t j = 0; j < nb; j++) {
                if (j && j % SB == 0) fold(acc, a0, a1, j == SB);
                if ((j & 7) == 0) fv8_prefetch(A);
                fv8_block(A, F, j, sa);
            }
            fold(acc, a0, a1, nb <= SB);
            if (!fv8_end_ok(A)) md.fv_err.store(1);
            alignas(32) float ya[8]; _mm256_store_ps(ya, acc);
            if (J.bias) for (int l = 0; l < 8; l++) ya[l] += J.bias[r + l];
            for (int l = 0; l < 8; l++) J.Y[r + l] = bf16r(ya[l]);
        }
    } else if (T == 1) {
        const float* x = J.X; uint32_t r = r0;
        for (; r + 16 <= r1; r += 16) {
            FV8 A, B; fv8_init(A, F, M, r); fv8_init(B, F, M, r + 8);
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
            auto sa = [&](uint32_t j, const __m256* w, const __m256i*) { const float* xx = x + 8 * j;
                a0 = _mm256_fmadd_ps(w[0], _mm256_broadcast_ss(xx + 0), a0); a1 = _mm256_fmadd_ps(w[1], _mm256_broadcast_ss(xx + 1), a1);
                a0 = _mm256_fmadd_ps(w[2], _mm256_broadcast_ss(xx + 2), a0); a1 = _mm256_fmadd_ps(w[3], _mm256_broadcast_ss(xx + 3), a1);
                a0 = _mm256_fmadd_ps(w[4], _mm256_broadcast_ss(xx + 4), a0); a1 = _mm256_fmadd_ps(w[5], _mm256_broadcast_ss(xx + 5), a1);
                a0 = _mm256_fmadd_ps(w[6], _mm256_broadcast_ss(xx + 6), a0); a1 = _mm256_fmadd_ps(w[7], _mm256_broadcast_ss(xx + 7), a1); };
            auto sb = [&](uint32_t j, const __m256* w, const __m256i*) { const float* xx = x + 8 * j;
                b0 = _mm256_fmadd_ps(w[0], _mm256_broadcast_ss(xx + 0), b0); b1 = _mm256_fmadd_ps(w[1], _mm256_broadcast_ss(xx + 1), b1);
                b0 = _mm256_fmadd_ps(w[2], _mm256_broadcast_ss(xx + 2), b0); b1 = _mm256_fmadd_ps(w[3], _mm256_broadcast_ss(xx + 3), b1);
                b0 = _mm256_fmadd_ps(w[4], _mm256_broadcast_ss(xx + 4), b0); b1 = _mm256_fmadd_ps(w[5], _mm256_broadcast_ss(xx + 5), b1);
                b0 = _mm256_fmadd_ps(w[6], _mm256_broadcast_ss(xx + 6), b0); b1 = _mm256_fmadd_ps(w[7], _mm256_broadcast_ss(xx + 7), b1); };
            for (uint32_t j = 0; j < nb; j++) {
                if ((j & 7) == 0) { fv8_prefetch(A); fv8_prefetch(B); }
                fv8_block(A, F, j, sa); fv8_block(B, F, j, sb);
            }
            if (!fv8_end_ok(A) || !fv8_end_ok(B)) md.fv_err.store(1);
            alignas(32) float ya[8], yb[8]; _mm256_store_ps(ya, _mm256_add_ps(a0, a1)); _mm256_store_ps(yb, _mm256_add_ps(b0, b1));
            if (J.bias) for (int l = 0; l < 8; l++) { ya[l] += J.bias[r + l]; yb[l] += J.bias[r + 8 + l]; }
            for (int l = 0; l < 8; l++) { J.Y[r + l] = bf16r(ya[l]); J.Y[r + 8 + l] = bf16r(yb[l]); }
        }
        for (; r + 8 <= r1; r += 8) {
            FV8 A; fv8_init(A, F, M, r); __m256 a0 = _mm256_setzero_ps(), a1 = a0;
            auto sa = [&](uint32_t j, const __m256* w, const __m256i*) { const float* xx = x + 8 * j;
                for (int i = 0; i < 8; i += 2) { a0 = _mm256_fmadd_ps(w[i], _mm256_broadcast_ss(xx + i), a0); a1 = _mm256_fmadd_ps(w[i + 1], _mm256_broadcast_ss(xx + i + 1), a1); } };
            for (uint32_t j = 0; j < nb; j++) fv8_block(A, F, j, sa);
            if (!fv8_end_ok(A)) md.fv_err.store(1);
            alignas(32) float ya[8]; _mm256_store_ps(ya, _mm256_add_ps(a0, a1));
            if (J.bias) for (int l = 0; l < 8; l++) ya[l] += J.bias[r + l];
            for (int l = 0; l < 8; l++) J.Y[r + l] = bf16r(ya[l]);
        }
    } else if (T <= 8) {
        // small batch (speculative verification): per token EXACTLY the T == 1 accumulation order (a0: coords 0,2,4,6;
        // a1: coords 1,3,5,7; column blocks in order; y = a0 + a1) -> bit-identical to token-by-token decoding
        for (uint32_t r = r0; r + 8 <= r1; r += 8) {
            FV8 A; fv8_init(A, F, M, r);
            __m256 a0[8], a1[8], acc[8];
            for (int t = 0; t < T; t++) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); acc[t] = a0[t]; }
            auto sk = [&](uint32_t j, const __m256* w, const __m256i*) {
                for (int t = 0; t < T; t++) {
                    const float* xx = J.X + (size_t)t * J.ldx + 8 * j;
                    for (int i = 0; i < 8; i += 2) {
                        a0[t] = _mm256_fmadd_ps(w[i], _mm256_broadcast_ss(xx + i), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[i + 1], _mm256_broadcast_ss(xx + i + 1), a1[t]);
                    }
                }
            };
            for (uint32_t j = 0; j < nb; j++) {
                if (j && j % SB == 0) for (int t = 0; t < T; t++) fold(acc[t], a0[t], a1[t], j == SB);
                if ((j & 7) == 0) fv8_prefetch(A); fv8_block(A, F, j, sk);
            }
            for (int t = 0; t < T; t++) fold(acc[t], a0[t], a1[t], nb <= SB);
            if (!fv8_end_ok(A)) md.fv_err.store(1);
            for (int t = 0; t < T; t++) {
                alignas(32) float ya[8]; _mm256_store_ps(ya, acc[t]);
                if (J.bias) for (int l = 0; l < 8; l++) ya[l] += J.bias[r + l];
                for (int l = 0; l < 8; l++) J.Y[(size_t)t * J.ldy + r + l] = bf16r(ya[l]);
            }
        }
    } else if (!g_cpu_tile_prefill) {
        // prefill (T > 8), R0 v3: the group is decoded ONCE into a buffer of lane vectors, then token tiles of <= 8 replay
        // EXACTLY the T <= 8 accumulation (a0/a1, segment folds) -> bit-identical to token-by-token and to the GPU
        __m256* wv = (__m256*)md.wbuf8[tid].data();          // [nb][8] vectors (lanes = the 8 rows of the group)
        for (uint32_t r = r0; r + 8 <= r1; r += 8) {
            FV8 A; fv8_init(A, F, M, r);
            auto sink = [&](uint32_t j, const __m256* w, const __m256i*) { for (int i = 0; i < 8; i++) _mm256_storeu_ps((float*)(wv + (size_t)j * 8 + i), w[i]); };
            for (uint32_t j = 0; j < nb; j++) { if ((j & 7) == 0) fv8_prefetch(A); fv8_block(A, F, j, sink); }
            if (!fv8_end_ok(A)) md.fv_err.store(1);
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int tt = std::min(8, T - t0);
                __m256 a0[8], a1[8], acc[8];
                for (int t = 0; t < tt; t++) { a0[t] = _mm256_setzero_ps(); a1[t] = a0[t]; acc[t] = a0[t]; }
                for (uint32_t j = 0; j < nb; j++) {
                    if (j && j % SB == 0) for (int t = 0; t < tt; t++) fold(acc[t], a0[t], a1[t], j == SB);
                    const __m256* w = wv + (size_t)j * 8;
                    for (int t = 0; t < tt; t++) {
                        const float* xx = J.X + (size_t)(t0 + t) * J.ldx + 8 * j;
                        for (int i = 0; i < 8; i += 2) {
                            a0[t] = _mm256_fmadd_ps(_mm256_loadu_ps((const float*)(w + i)), _mm256_broadcast_ss(xx + i), a0[t]);
                            a1[t] = _mm256_fmadd_ps(_mm256_loadu_ps((const float*)(w + i + 1)), _mm256_broadcast_ss(xx + i + 1), a1[t]);
                        }
                    }
                }
                for (int t = 0; t < tt; t++) fold(acc[t], a0[t], a1[t], nb <= SB);
                for (int t = 0; t < tt; t++) {
                    alignas(32) float ya[8]; _mm256_store_ps(ya, acc[t]);
                    if (J.bias) for (int l = 0; l < 8; l++) ya[l] += J.bias[r + l];
                    for (int l = 0; l < 8; l++) J.Y[(size_t)(t0 + t) * J.ldy + r + l] = bf16r(ya[l]);
                }
            }
        }
    } else {
        // R0 v2 prefill (FORMIC_CPU_TILE_PREFILL=1): decode the group to row-major BF16 weights (8x8 register transposes),
        // then register-blocked 4-row x 3-token tiles (different accumulation order: up to 1 bf16 ulp vs the T <= 8 path)
        float* wb = md.wbuf8[tid].data();
        for (uint32_t r = r0; r + 8 <= r1; r += 8) {
            FV8 A; fv8_init(A, F, M, r);
            auto sink = [&](uint32_t j, const __m256* w, const __m256i*) {
                __m256 c[8]; for (int i = 0; i < 8; i++) c[i] = w[i];
                transpose8(c);                                  // c[l] = the 8 weights of row l for this column block
                for (int l = 0; l < 8; l++) _mm256_storeu_ps(wb + (size_t)l * n + 8 * j, c[l]);
            };
            for (uint32_t j = 0; j < nb; j++) { if ((j & 7) == 0) fv8_prefetch(A); fv8_block(A, F, j, sink); }
            if (!fv8_end_ok(A)) md.fv_err.store(1);
            for (int half = 0; half < 2; half++) {
                const float* W4 = wb + (size_t)(4 * half) * n; const int row0 = (int)r + 4 * half;
                int t = 0;
                for (; t + 3 <= T; t += 3) gemm_tile4<3>(W4, n, J.X + (size_t)t * J.ldx, J.ldx, J.Y + (size_t)t * J.ldy, J.ldy, row0, J.bias);
                if (T - t == 2) gemm_tile4<2>(W4, n, J.X + (size_t)t * J.ldx, J.ldx, J.Y + (size_t)t * J.ldy, J.ldy, row0, J.bias);
                else if (T - t == 1) gemm_tile4<1>(W4, n, J.X + (size_t)t * J.ldx, J.ldx, J.Y + (size_t)t * J.ldy, J.ldy, row0, J.bias);
            }
        }
    }
}

// GPU part of a batch of linears: resident prefixes (+ streamed rest in stream mode) launched asynchronously.
// Returns per job the first row left to the CPU (m = nothing left). Results are collected by gpu_finish().
struct GpuPending { int j; uint32_t rows; size_t yoff; };
static bool gpu_start(Model& md, const LinJob* jobs, int nj, int T, std::vector<uint32_t>& cpu_from, std::vector<GpuPending>& pend) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api;
    cpu_from.assign(nj, 0); for (int j = 0; j < nj; j++) cpu_from[j] = 0;
    std::vector<int> use(nj, 0); size_t xneed = 0, yneed = 0;
    std::vector<const float*> xs; std::vector<size_t> xoff(nj, 0), yoff(nj, 0);
    for (int j = 0; j < nj; j++) {
        const FE8& M = *jobs[j].M;
        if (!M.fv || !M.fvg || jobs[j].bias || jobs[j].ldx != (int)M.n || jobs[j].ldy != (int)M.m) continue;
        bool stream = G.mode == 3;
        if (M.fvg->gpu_groups == 0 && !stream && !M.fvg->fx) continue;
        use[j] = 1;
        size_t k = 0; for (; k < xs.size(); k++) if (xs[k] == jobs[j].X) break;
        if (k == xs.size()) { xs.push_back(jobs[j].X); xneed += (size_t)T * M.n; }
        yoff[j] = yneed; yneed += (size_t)T * M.m;
    }
    if (!xneed) return true;
    if (!gpu_ensure(G, G.dX, G.capX, xneed * 4) || !gpu_ensure(G, G.dY, G.capY, yneed * 4)) return false;
    std::vector<size_t> xo(xs.size()); size_t o = 0;
    for (size_t k = 0; k < xs.size(); k++) {
        size_t n = 0; for (int j = 0; j < nj; j++) if (use[j] && jobs[j].X == xs[k]) n = jobs[j].M->n;
        xo[k] = o; if (!G.check(a.cuMemcpyHtoDAsync(G.dX + o * 4, xs[k], (size_t)T * n * 4, G.s_comp), "upload activations")) return false;
        o += (size_t)T * n; G.h2d_bytes += (uint64_t)T * n * 4;
    }
    if (G.timing) a.cuEventRecord(G.ev_k0, G.s_comp);
    if (G.use_fk) {                              // resident parts of all the jobs: one launch (per escape flavour)
        std::vector<FKJobHost> fj[4]; std::vector<F3JobHost> f3j[2]; std::vector<FXJobHost> fxj[2];     // fj[esc + 2 * tc], fxj[tc]
        for (int j = 0; j < nj; j++) {
            if (!use[j]) continue;
            const FE8& M = *jobs[j].M; FVGpu& D = *M.fvg;
            size_t k = 0; for (; k < xs.size(); k++) if (xs[k] == jobs[j].X) break;
            if (D.fx) { fxj[D.tc ? 1 : 0].push_back(fxjob(D, M, G.dX + xo[k] * 4, (int)M.n, G.dY + yoff[j] * 4, (int)M.m)); continue; }
            if (!D.gpu_groups) continue;
            if (D.f3) f3j[M.fv3->has_esc ? 1 : 0].push_back(f3job(D, M, D.f3data, 0, D.gpu_groups * 8, G.dX + xo[k] * 4, (int)M.n, G.dY + yoff[j] * 4, (int)M.m));
            else fj[(M.fv->has_esc ? 1 : 0) + (D.tc ? 2 : 0)].push_back(fkjob(D, M, D.data, 0, D.gpu_groups, G.dX + xo[k] * 4, (int)M.n, G.dY + yoff[j] * 4, (int)M.m));
        }
        for (int e = 0; e < 4; e++) if (!fj[e].empty() && !gpu_run_fk(G, fj[e], T, (e & 1) == 1, e >= 2)) return false;
        for (int e = 0; e < 2; e++) if (!f3j[e].empty() && !gpu_run_f3(G, f3j[e], T, e == 1)) return false;
        for (int e = 0; e < 2; e++) if (!fxj[e].empty() && !gpu_run_fx(G, fxj[e], T, e == 1)) return false;
    }
    int bstage = 0;
    for (int j = 0; j < nj; j++) {
        if (!use[j]) continue;
        const FE8& M = *jobs[j].M; FVGpu& D = *M.fvg; const uint32_t ng = M.m / 8;
        size_t k = 0; for (; k < xs.size(); k++) if (xs[k] == jobs[j].X) break;
        CUdeviceptr X = G.dX + xo[k] * 4, Y = G.dY + yoff[j] * 4;
        if (D.fx) { cpu_from[j] = M.m; pend.push_back({ j, M.m, yoff[j] }); continue; }
        if (D.f3) {
            if (G.mode == 3 && !gpu_f3_stream(G, D, M, X, (int)M.n, Y, (int)M.m, T, bstage)) return false;
            cpu_from[j] = G.mode == 3 ? M.m : D.gpu_groups * 8;
            pend.push_back({ j, cpu_from[j], yoff[j] });
            continue;
        }
        if (!G.use_fk && D.gpu_groups && !gpu_launch(G, fvdev(D, M, D.data, 0, D.gpu_groups), X, (int)M.n, T, Y, (int)M.m)) return false;
        uint32_t done = D.gpu_groups;
        if (G.mode == 3) {                       // stream the remaining groups through the two staging buffers
            int b = 0;
            while (done < ng) {
                uint32_t g1 = done; const uint64_t base = M.fv->grpoff[done];
                while (g1 < ng && M.fv->grpoff[g1 + 1] - base <= G.capStage - 64) g1++;
                if (g1 == done) { G.err = "staging buffer smaller than one group"; return false; }
                const size_t bytes = M.fv->grpoff[g1] - base;
                a.cuStreamWaitEvent(G.s_copy, G.ev_done[b], 0);
                if (!G.check(a.cuMemcpyHtoDAsync(G.dStage[b], D.stream_src(M.fv->data, base), bytes, G.s_copy), "stream upload")) return false;
                a.cuEventRecord(G.ev_copied[b], G.s_copy);
                a.cuStreamWaitEvent(G.s_comp, G.ev_copied[b], 0);
                if (G.use_fk) { std::vector<FKJobHost> one{ fkjob(D, M, G.dStage[b], done, g1 - done, X, (int)M.n, Y, (int)M.m) }; if (!gpu_run_fk(G, one, T, M.fv->has_esc, D.tc)) return false; }
                else if (!gpu_launch(G, fvdev(D, M, G.dStage[b], done, g1 - done), X, (int)M.n, T, Y, (int)M.m)) return false;
                a.cuEventRecord(G.ev_done[b], G.s_comp);
                G.streamed_bytes += bytes; done = g1; b ^= 1;
            }
        }
        cpu_from[j] = done * 8;
        pend.push_back({ j, done * 8, yoff[j] });
    }
    if (G.timing) a.cuEventRecord(G.ev_k1, G.s_comp);
    return true;
}
static bool gpu_finish(Model& md, const LinJob* jobs, int T, const std::vector<GpuPending>& pend) {
    GpuBackend& G = *md.gpu; CudaApi& a = G.api;
    for (const auto& p : pend) {
        const LinJob& J = jobs[p.j]; const FE8& M = *J.M;
        G.d2h_bytes += (uint64_t)T * p.rows * 4;
        if (p.rows == M.m) {
            if (!G.check(a.cuMemcpyDtoHAsync(J.Y, G.dY + p.yoff * 4, (size_t)T * M.m * 4, G.s_comp), "download")) return false;
        } else {
            for (int t = 0; t < T; t++)
                if (!G.check(a.cuMemcpyDtoHAsync(J.Y + (size_t)t * J.ldy, G.dY + (p.yoff + (size_t)t * M.m) * 4, (size_t)p.rows * 4, G.s_comp), "download")) return false;
        }
    }
    G.n_sync++;
    return G.check(a.cuStreamSynchronize(G.s_comp), "synchronize");
}

static void run_linears(Model& md, const LinJob* jobs, int nj, int T) {
    double t0 = now_s();
    struct Task { int j; uint32_t r0, r1; int page; uint64_t cost; };
    std::vector<Task> tasks;
    std::vector<uint32_t> cpu_from(nj, 0); std::vector<GpuPending> pend;
    const bool use_gpu = md.gpu && md.gpu->ready && md.gpu->mode && md.gpu_enabled;
    Prof& P = md.prof; const int kind = jobs[0].M->kind; P.n_runlin++; P.kcalls[kind]++;
    for (int j = 0; j < nj; j++) { P.kweights[kind] += (uint64_t)jobs[j].M->m * jobs[j].M->n; if (jobs[j].M->fv) P.kbytes[kind] += jobs[j].M->fv->h.data_len; }
    if (use_gpu) md.gpu->timing = P.level >= 2;
    double tq = now_s();
    if (use_gpu && !gpu_start(md, jobs, nj, T, cpu_from, pend)) {
        md.fv_err.store(2); set_err(md.gpu->err);
        md.gpu->api.cuStreamSynchronize(md.gpu->s_comp);
        cpu_from.assign(nj, 0); pend.clear();               // announced fallback: the CPU computes everything
    }
    P.t[P_LIN_ENQ] += now_s() - tq; tq = now_s();
    for (int j = 0; j < nj; j++) {
        const FE8* M = jobs[j].M;
        if (M->fv) { uint32_t R = M->fv->rows_per_task; for (uint32_t r = cpu_from[j]; r < M->m; r += R) { uint32_t e = std::min(M->m, r + R); tasks.push_back({ j, r, e, -1, (uint64_t)(e - r) * M->n }); } }
        else for (uint32_t p = 0; p < M->npages(); p++) tasks.push_back({ j, M->page_r0(p), M->page_r1(p), (int)p, (uint64_t)(M->page_r1(p) - M->page_r0(p)) * M->n * 3 });
    }
    // larger tasks first (balance); canonical pages are ~3x more expensive per weight
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return a.cost > b.cost; });
    md.pool->run((int)tasks.size(), [&](int ti, int tid) {
        const Task& tk = tasks[ti]; const LinJob& J = jobs[tk.j]; const FE8& M = *J.M;
        if (tk.page < 0) { fv_task(md, J, tk.r0, tk.r1, T, tid); return; }
        int32_t* u = md.ubuf[tid].data(); float* w = md.wbuf[tid].data();
        Dec d = M.dec_at_page(tk.page);
        for (uint32_t row = tk.r0; row < tk.r1; row++) {
            M.decode_row(&d, u);
            M.canon_row(u, row, w);
            for (int t = 0; t < T; t++) { float v = dot_f32(w, J.X + (size_t)t * J.ldx, (int)M.n); if (J.bias) v += J.bias[row]; J.Y[(size_t)t * J.ldy + row] = bf16r(v); }
        }
    });
    P.t[P_LIN_CPU] += now_s() - tq;
    if (!pend.empty()) {
        double tg = now_s();
        if (!gpu_finish(md, jobs, T, pend)) { md.fv_err.store(2); set_err(md.gpu->err); }
        md.gpu->t_gpu += now_s() - tg; P.t[P_LIN_WAIT] += now_s() - tg;
        if (md.gpu->timing) { float ms = 0.f; if (md.gpu->api.cuEventElapsedTime(&ms, md.gpu->ev_k0, md.gpu->ev_k1) == 0) P.kgpu[kind] += ms * 1e-3; }
    }
    uint64_t nw = 0; for (int j = 0; j < nj; j++) nw += (uint64_t)jobs[j].M->m * jobs[j].M->n;
    md.weights_decoded += nw;
    if (g_dprobe) for (int j = 0; j < nj; j++) for (int t = 0; t < T; t++) dn_count(DN_LINEAR_OUT, jobs[j].Y + (size_t)t * jobs[j].ldy, jobs[j].M->m);
    const double dt = now_s() - t0;
    md.t_linear += dt; P.t[P_LIN] += dt; P.kwall[kind] += dt;
}

// ------------------------------------------------------------------------------------------------ graph ops
static void rmsnorm_1p(const float* x, const float* w, float* y, int n, float eps) {   // Qwen3_5RMSNorm: (1 + w)
    float ss = sumsq32(x, n);
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = bf16r((x[i] * r) * (1.0f + w[i]));
    if (g_dprobe) dn_count(DN_NORM_OUT, y, (size_t)n);
}

static void embed_rows_decode(Model& md, const int32_t* tok, int T, float* H) {
    const FE8& E = *md.embed; int n = (int)E.n;
    md.pool->run(T, [&](int t, int tid) {
        uint32_t row = (uint32_t)tok[t];
        int32_t* u = md.ubuf[tid].data();
        Dec d = E.dec_at_page(row / E.rows_per_page);
        for (uint32_t r = E.page_r0(row / E.rows_per_page); r <= row; r++) E.decode_row(&d, u);
        E.canon_row(u, row, H + (size_t)t * n);
    });
}
// token embeddings: canonical rows, through the exact row cache (A1; FORMIC_EMBED_CACHE=<rows>, 0 = off, default 8192 rows
// = 168 MB). A cached row is a copy of a previous canon_row output of the same token: identical bits.
static void embed_rows(Model& md, const int32_t* tok, int T, float* H) {
    static const long cap_env = [] { const char* e = getenv("FORMIC_EMBED_CACHE"); return e ? atol(e) : -1L; }();
    const size_t cap = cap_env >= 0 ? (size_t)cap_env : md.ecap;
    const size_t n = md.embed->n;
    if (!cap) { embed_rows_decode(md, tok, T, H); return; }
    std::vector<int32_t> miss; std::vector<int> mpos;
    for (int t = 0; t < T; t++) {
        auto it = md.ecache.find(tok[t]);
        if (it != md.ecache.end()) { memcpy(H + (size_t)t * n, it->second.data(), n * 4); md.ehit++; }
        else { miss.push_back(tok[t]); mpos.push_back(t); md.emiss++; }
    }
    if (miss.empty()) return;
    std::vector<float> buf(miss.size() * n);
    embed_rows_decode(md, miss.data(), (int)miss.size(), buf.data());
    for (size_t k = 0; k < miss.size(); k++) {
        memcpy(H + (size_t)mpos[k] * n, buf.data() + k * n, n * 4);
        if (md.ecache.count(miss[k])) continue;                 // same token twice in this call
        while (md.ecache.size() >= cap && !md.efifo.empty()) { md.ecache.erase(md.efifo.front()); md.efifo.pop_front(); }
        md.ecache.emplace(miss[k], std::vector<float>(buf.data() + k * n, buf.data() + (k + 1) * n)); md.efifo.push_back(miss[k]);
    }
}

// ---- Gated DeltaNet building blocks (shared by the forward pass and the speculative replay: identical arithmetic)
// act = bf16(SiLU(bf16(causal depthwise conv over [history (K-1), x]))); history is not modified
static void gdn_conv_act(const Layer& L, const fm_config& c, const float* hist, const float* x, float* act) {
    const int conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, K = c.conv_k;
    for (int ch = 0; ch < conv_dim; ch++) {
        const float* w = L.conv_w.data() + (size_t)ch * K;
        float s = 0.f;
        for (int j = 0; j < K - 1; j++) s += w[j] * hist[(size_t)j * conv_dim + ch];
        s += w[K - 1] * x[ch];
        act[ch] = bf16r(siluf_(bf16r(s)));
    }
}
static void gdn_conv_push(const fm_config& c, float* hist, const float* x) {     // history keeps the bf16 inputs, oldest first
    const int conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv, K = c.conv_k;
    for (int j = 0; j + 1 < K - 1; j++) memcpy(&hist[(size_t)j * conv_dim], &hist[(size_t)(j + 1) * conv_dim], sizeof(float) * conv_dim);
    memcpy(&hist[(size_t)(K - 2) * conv_dim], x, sizeof(float) * conv_dim);
}
static void gdn_gates(const Layer& L, const fm_config& c, const float* At, const float* Bt, float* g, float* beta) {
    for (int h = 0; h < c.lin_nv; h++) {
        beta[h] = bf16r(sigmoidf_(Bt[h]));
        g[h] = -d_expf(L.A_log[h]) * softplusf_(At[h] + L.dt_bias[h]);
    }
}
// recurrence of one value head: updates the fp32 state; if o != null writes the head output (fp32, before bf16)
static void gdn_head(const fm_config& c, float* ssm, const float* act, const float* g, const float* beta, int h, float* o) {
    const int kd = c.lin_dk, vd = c.lin_dv, rep = c.lin_nv / c.lin_nk, kh = h / rep;
    const float qscale = 1.0f / sqrtf((float)kd);
    const float* qa = act; const float* ka = act + c.lin_nk * kd; const float* va = act + 2 * c.lin_nk * kd;
    float q[256], k[256];
    for (int i = 0; i < kd; i++) { q[i] = qa[kh * kd + i]; k[i] = ka[kh * kd + i]; }
    const float sq = sumsq32(q, kd), sk = sumsq32(k, kd);
    float rq = 1.0f / sqrtf(sq + 1e-6f), rk = 1.0f / sqrtf(sk + 1e-6f);
    for (int i = 0; i < kd; i++) { q[i] = (q[i] * rq) * qscale; k[i] = k[i] * rk; }
    float* St = ssm + (size_t)h * kd * vd;           // [kd][vd]
    const float dec = d_expf(g[h]); const float bt = beta[h];
    const float* v = va + (size_t)h * vd;
    float kv[256], dl[256], oo[256];
    for (int j = 0; j < vd; j++) kv[j] = 0.f;
    for (int i = 0; i < kd; i++) { float* row = St + (size_t)i * vd; for (int j = 0; j < vd; j++) { row[j] *= dec; kv[j] += row[j] * k[i]; } }
    for (int j = 0; j < vd; j++) { dl[j] = (v[j] - kv[j]) * bt; oo[j] = 0.f; }
    for (int i = 0; i < kd; i++) { float* row = St + (size_t)i * vd; const float ki = k[i], qi = q[i]; for (int j = 0; j < vd; j++) { row[j] += ki * dl[j]; oo[j] += row[j] * qi; } }
    if (o) for (int j = 0; j < vd; j++) o[j] = oo[j];
    if (g_dprobe) { dn_count(DN_GDN_STATE, St, (size_t)kd * vd); dn_count(DN_GDN_DECAY, &dec, 1); dn_count(DN_GDN_OUT, oo, (size_t)vd); }
}

// one Gated DeltaNet layer for T consecutive tokens (state updated in place); if trace != null, the layer inputs needed
// to replay the state (pre-conv qkv, a, b per token) are appended to it
static void gdn_layer(Model& md, Layer& L, State& S, const float* Xn, int T, float* Out,
                      std::vector<float>& QKV, std::vector<float>& Z, std::vector<float>& A, std::vector<float>& B, std::vector<float>& core,
                      GdnTrace* trace) {
    const fm_config& c = md.cfg;
    const int conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;       // 10240
    const int vdim = c.lin_nv * c.lin_dv, vd = c.lin_dv, H = c.hidden;
    QKV.resize((size_t)T * conv_dim); Z.resize((size_t)T * vdim); A.resize((size_t)T * c.lin_nv); B.resize((size_t)T * c.lin_nv);
    LinJob jobs[4] = { { L.qkv, Xn, H, QKV.data(), conv_dim }, { L.z, Xn, H, Z.data(), vdim }, { L.b, Xn, H, B.data(), c.lin_nv }, { L.a, Xn, H, A.data(), c.lin_nv } };
    run_linears(md, jobs, 4, T);
    double t0 = now_s();
    if (trace) {
        PScope ps(&md.prof.t[P_TRACE]);
        trace->x.insert(trace->x.end(), QKV.begin(), QKV.begin() + (size_t)T * conv_dim);
        trace->a.insert(trace->a.end(), A.begin(), A.begin() + (size_t)T * c.lin_nv);
        trace->b.insert(trace->b.end(), B.begin(), B.begin() + (size_t)T * c.lin_nv);
    }
    core.resize((size_t)T * vdim);
    std::vector<float>& conv = S.conv[L.gdn_slot]; std::vector<float>& ssm = S.ssm[L.gdn_slot];
    std::vector<float> act((size_t)conv_dim), g(c.lin_nv), beta(c.lin_nv);
    for (int t = 0; t < T; t++) {
        const float* x = QKV.data() + (size_t)t * conv_dim;
        gdn_conv_act(L, c, conv.data(), x, act.data());
        gdn_conv_push(c, conv.data(), x);
        gdn_gates(L, c, A.data() + (size_t)t * c.lin_nv, B.data() + (size_t)t * c.lin_nv, g.data(), beta.data());
        float* co = core.data() + (size_t)t * vdim;
        md.pool->run(c.lin_nv, [&](int h, int) {
            float o[256];
            gdn_head(c, ssm.data(), act.data(), g.data(), beta.data(), h, o);
            // core output in bf16, then RMSNormGated(head) with gate z
            float tmp[256];
            for (int j = 0; j < vd; j++) tmp[j] = bf16r(o[j]);
            const float ss = sumsq32(tmp, vd);
            const float r = 1.0f / sqrtf(ss / (float)vd + c.eps);
            const float* zz = Z.data() + (size_t)t * vdim + (size_t)h * vd;
            for (int j = 0; j < vd; j++) {
                float hn = bf16r(tmp[j] * r);
                float wh = bf16r(L.gnorm_w[j] * hn);
                co[(size_t)h * vd + j] = bf16r(wh * siluf_(zz[j]));
            }
        });
    }
    md.t_other += now_s() - t0; md.prof.t[P_GDN] += now_s() - t0;
    LinJob jo{ L.out, core.data(), vdim, Out, H };
    run_linears(md, &jo, 1, T);
}

static void attn_layer(Model& md, Layer& L, State& S, const float* Xn, int T, float* Out,
                       std::vector<float>& Q2, std::vector<float>& Kp, std::vector<float>& Vp, std::vector<float>& core) {
    const fm_config& c = md.cfg;
    const int hd = c.head_dim, nh = c.n_heads, nkv = c.n_kv, H = c.hidden, rd = c.rot_dim;
    Q2.resize((size_t)T * nh * hd * 2); Kp.resize((size_t)T * nkv * hd); Vp.resize((size_t)T * nkv * hd);
    LinJob jobs[3] = { { L.q, Xn, H, Q2.data(), nh * hd * 2 }, { L.k, Xn, H, Kp.data(), nkv * hd }, { L.v, Xn, H, Vp.data(), nkv * hd } };
    run_linears(md, jobs, 3, T);
    double t0 = now_s();
    std::vector<uint16_t>& KC = S.kc[L.attn_slot]; std::vector<uint16_t>& VC = S.vc[L.attn_slot];
    core.resize((size_t)T * nh * hd);
    std::vector<float> Qr((size_t)T * nh * hd);
    const int half = rd / 2;
    for (int t = 0; t < T; t++) {
        const int pos = S.pos + t;                 // KV slot
        // interleaved mRoPE (sections 11/11/10): frequency j uses the H position if j % 3 == 1, W if j % 3 == 2 and j < 30, else T
        int p3[3];
        if (md.cur_pos3) { p3[0] = md.cur_pos3[3 * t]; p3[1] = md.cur_pos3[3 * t + 1]; p3[2] = md.cur_pos3[3 * t + 2]; }
        else p3[0] = p3[1] = p3[2] = pos + S.rope_delta;
        float cs[256], sn[256];
        for (int i = 0; i < rd; i++) {
            const int j = i % half, ax = (j % 3 == 1) ? 1 : ((j % 3 == 2 && j < 30) ? 2 : 0);
            float fr = (float)p3[ax] * md.rope_inv[j]; cs[i] = bf16r(cosf(fr)); sn[i] = bf16r(sinf(fr));
        }
        auto norm_rope = [&](const float* src, const std::vector<float>& w, float* dst) {
            float tmp[512]; rmsnorm_1p(src, w.data(), tmp, hd, c.eps);
            for (int i = 0; i < rd; i++) {
                float rot = i < half ? -tmp[i + half] : tmp[i - half];
                dst[i] = bf16r(bf16r(tmp[i] * cs[i]) + bf16r(rot * sn[i]));
            }
            for (int i = rd; i < hd; i++) dst[i] = tmp[i];
        };
        for (int h = 0; h < nh; h++) norm_rope(Q2.data() + (size_t)t * nh * hd * 2 + (size_t)h * hd * 2, L.q_norm, Qr.data() + ((size_t)t * nh + h) * hd);
        for (int h = 0; h < nkv; h++) {
            float kk[512]; norm_rope(Kp.data() + ((size_t)t * nkv + h) * hd, L.k_norm, kk);
            uint16_t* kd = KC.data() + ((size_t)pos * nkv + h) * hd; uint16_t* vd = VC.data() + ((size_t)pos * nkv + h) * hd;
            const float* vv = Vp.data() + ((size_t)t * nkv + h) * hd;
            for (int i = 0; i < hd; i++) { kd[i] = bf16bits(kk[i]); vd[i] = bf16bits(vv[i]); }
        }
    }
    const float scale = 1.0f / sqrtf((float)hd);
    const int grp = nh / nkv;
    md.pool->run(T * nh, [&](int job, int) {
        const int t = job / nh, h = job % nh, kvh = h / grp, npos = S.pos + t + 1;
        const float* q = Qr.data() + ((size_t)t * nh + h) * hd;
        std::vector<float> sc(npos); float mx = -INFINITY;
        for (int p = 0; p < npos; p++) {
            const uint16_t* kr = KC.data() + ((size_t)p * nkv + kvh) * hd; float s = 0.f;
            for (int i = 0; i < hd; i++) s += q[i] * bf16tof(kr[i]);
            s *= scale; sc[p] = s; if (s > mx) mx = s;
        }
        float den = 0.f; for (int p = 0; p < npos; p++) { sc[p] = d_expf(sc[p] - mx); den += sc[p]; }
        float acc[512]; for (int i = 0; i < hd; i++) acc[i] = 0.f;
        for (int p = 0; p < npos; p++) {
            const float pr = sc[p] / den; const uint16_t* vr = VC.data() + ((size_t)p * nkv + kvh) * hd;
            for (int i = 0; i < hd; i++) acc[i] += pr * bf16tof(vr[i]);
        }
        if (g_dprobe) { dn_count(DN_ATTN_PROB, sc.data(), (size_t)npos); dn_count(DN_ATTN_OUT, acc, (size_t)hd); }
        const float* gate = Q2.data() + (size_t)t * nh * hd * 2 + (size_t)h * hd * 2 + hd;
        float* o = core.data() + ((size_t)t * nh + h) * hd;
        for (int i = 0; i < hd; i++) o[i] = bf16r(bf16r(acc[i]) * bf16r(sigmoidf_(gate[i])));
    });
    md.t_other += now_s() - t0; md.prof.t[P_ATTN] += now_s() - t0;
    LinJob jo{ L.o, core.data(), nh * hd, Out, H };
    run_linears(md, &jo, 1, T);
}

static void mlp_block(Model& md, Layer& L, const float* Xn, int T, float* Out, std::vector<float>& G, std::vector<float>& U) {
    const fm_config& c = md.cfg; const int I = c.inter, H = c.hidden;
    G.resize((size_t)T * I); U.resize((size_t)T * I);
    LinJob jobs[2] = { { L.gate, Xn, H, G.data(), I }, { L.up, Xn, H, U.data(), I } };
    run_linears(md, jobs, 2, T);
    double t0 = now_s();
    for (size_t i = 0; i < (size_t)T * I; i++) G[i] = bf16r(bf16r(siluf_(G[i])) * U[i]);
    if (g_dprobe) dn_count(DN_MLP_ACT, G.data(), (size_t)T * I);
    md.t_other += now_s() - t0; md.prof.t[P_ACT] += now_s() - t0;
    LinJob jd{ L.down, G.data(), I, Out, H };
    run_linears(md, &jd, 1, T);
}

#include "lp.inc"
#include "gpu_graph.inc"
static std::string join_path(const std::string& a, const std::string& b);
#include "fx4.inc"
#include "fx3.inc"       // F3 view: 3 bits per weight (routed experts of Formic V1.5)
#include "fx4s.inc"      // F4S view: 4 bits per weight (attention and head of Formic V1.5)
#include "fxv.inc"      // F1XV view (Apple Silicon plan, addendum H5): CPU build + verification, size report

// ------------------------------------------------------------------------------------------------ public API
static std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return b; char e = a.back(); return (e == '/' || e == '\\') ? a + b : a + "/" + b;
}

FM_API void* fm_load(const char* pkg_dir, const char* cache_dir, const fm_config* cfg, int n_threads, int page_bytes, int check_crc) {
    try {
        auto md = std::make_unique<Model>();
        md->pkg = pkg_dir; md->cache = cache_dir; md->cfg = *cfg;
        if (page_bytes > 0) md->page_bytes = (uint32_t)page_bytes;
        if (!init_counts(8 * 300)) { set_err("count table"); return nullptr; }
        const fm_config& c = md->cfg;
        if (c.n_layers <= 0 || c.n_layers > 128 || c.head_dim > 512 || c.lin_dk > 256 || c.lin_dv > 256 || c.rot_dim > c.head_dim || c.rot_dim > 256 || c.conv_k < 2 || c.conv_k > 16) {
            set_err("unsupported configuration"); return nullptr;
        }
        auto add = [&](const std::string& name) -> FE8* {
            auto M = std::make_unique<FE8>(); M->name = name; M->path = join_path(md->pkg, name + ".fe8");
            FE8* p = M.get(); md->mats.push_back(std::move(M)); return p;
        };
        auto raw = [&](const std::string& name, std::vector<float>& dst, size_t expect) -> bool {
            RawT R; if (!load_raw(join_path(md->pkg, "raw." + name + ".raw"), R)) return false;
            if (expect && R.v.size() != expect) { set_err("unexpected size for raw." + name); return false; }
            dst = R.v; return true;
        };
        md->embed = add("embed_tokens"); md->head = add("lm_head");
        md->layers.resize(c.n_layers);
        for (int i = 0; i < c.n_layers; i++) {
            Layer& L = md->layers[i]; std::string p = "layers." + std::to_string(i) + ".";
            L.attn = c.layer_is_attn[i] != 0;
            if (L.attn) {
                L.attn_slot = md->n_attn++;
                L.q = add(p + "self_attn.q_proj"); L.k = add(p + "self_attn.k_proj"); L.v = add(p + "self_attn.v_proj"); L.o = add(p + "self_attn.o_proj");
                if (!raw(p + "self_attn.q_norm.weight", L.q_norm, c.head_dim) || !raw(p + "self_attn.k_norm.weight", L.k_norm, c.head_dim)) return nullptr;
            } else {
                L.gdn_slot = md->n_gdn++;
                L.qkv = add(p + "linear_attn.in_proj_qkv"); L.z = add(p + "linear_attn.in_proj_z");
                L.a = add(p + "linear_attn.in_proj_a"); L.b = add(p + "linear_attn.in_proj_b"); L.out = add(p + "linear_attn.out_proj");
                int conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
                if (!raw(p + "linear_attn.A_log", L.A_log, c.lin_nv) || !raw(p + "linear_attn.dt_bias", L.dt_bias, c.lin_nv) ||
                    !raw(p + "linear_attn.conv1d.weight", L.conv_w, (size_t)conv_dim * c.conv_k) || !raw(p + "linear_attn.norm.weight", L.gnorm_w, c.lin_dv)) return nullptr;
            }
            L.gate = add(p + "mlp.gate_proj"); L.up = add(p + "mlp.up_proj"); L.down = add(p + "mlp.down_proj");
            if (!raw(p + "input_layernorm.weight", L.in_ln, c.hidden) || !raw(p + "post_attention_layernorm.weight", L.post_ln, c.hidden)) return nullptr;
        }
        if (!raw("norm.weight", md->final_norm, c.hidden)) return nullptr;
        {   // optional vision tower (F1: E8 without feedback at ~5 bpw, small tensors FP16)
            MappedFile probe;
            if (probe.open(join_path(md->pkg, "visual.patch_embed.proj.weight.fe8"))) {
                md->has_vision = true;
                md->v_patch = add("visual.patch_embed.proj.weight"); md->v_pos = add("visual.pos_embed.weight");
                md->v_mfc1 = add("visual.merger.linear_fc1.weight"); md->v_mfc2 = add("visual.merger.linear_fc2.weight");
                if (!raw("visual.patch_embed.proj.bias", md->v_patch_b, 0) || !raw("visual.merger.norm.weight", md->v_mnw, 0) ||
                    !raw("visual.merger.norm.bias", md->v_mnb, 0) || !raw("visual.merger.linear_fc1.bias", md->v_mfc1_b, 0) ||
                    !raw("visual.merger.linear_fc2.bias", md->v_mfc2_b, 0)) return nullptr;
                for (int b = 0;; b++) {
                    std::string p = "visual.blocks." + std::to_string(b) + ".";
                    MappedFile pr; if (!pr.open(join_path(md->pkg, p + "attn.qkv.weight.fe8"))) break;
                    Model::VBlock B;
                    B.qkv = add(p + "attn.qkv.weight"); B.proj = add(p + "attn.proj.weight"); B.fc1 = add(p + "mlp.linear_fc1.weight"); B.fc2 = add(p + "mlp.linear_fc2.weight");
                    if (!raw(p + "norm1.weight", B.n1w, 0) || !raw(p + "norm1.bias", B.n1b, 0) || !raw(p + "norm2.weight", B.n2w, 0) || !raw(p + "norm2.bias", B.n2b, 0) ||
                        !raw(p + "attn.qkv.bias", B.qkv_b, 0) || !raw(p + "attn.proj.bias", B.proj_b, 0) || !raw(p + "mlp.linear_fc1.bias", B.fc1_b, 0) ||
                        !raw(p + "mlp.linear_fc2.bias", B.fc2_b, 0)) return nullptr;
                    md->v_blocks.push_back(std::move(B));
                }
            }
        }
        {   // optional MTP block (present in F1: quantized at 4 bpw without feedback, never evaluated by V7)
            MappedFile probe;
            if (probe.open(join_path(md->pkg, "mtp.fc.weight.fe8"))) {
                md->has_mtp = true; md->mtp_fc = add("mtp.fc.weight");
                Layer& L = md->mtp_layer; L.attn = true; std::string p = "mtp.layers.0.";
                L.q = add(p + "self_attn.q_proj.weight"); L.k = add(p + "self_attn.k_proj.weight"); L.v = add(p + "self_attn.v_proj.weight"); L.o = add(p + "self_attn.o_proj.weight");
                L.gate = add(p + "mlp.gate_proj.weight"); L.up = add(p + "mlp.up_proj.weight"); L.down = add(p + "mlp.down_proj.weight");
                if (!raw(p + "self_attn.q_norm.weight", L.q_norm, c.head_dim) || !raw(p + "self_attn.k_norm.weight", L.k_norm, c.head_dim) ||
                    !raw(p + "input_layernorm.weight", L.in_ln, c.hidden) || !raw(p + "post_attention_layernorm.weight", L.post_ln, c.hidden) ||
                    !raw("mtp.norm.weight", md->mtp_norm, c.hidden) || !raw("mtp.pre_fc_norm_embedding.weight", md->mtp_pre_emb, c.hidden) ||
                    !raw("mtp.pre_fc_norm_hidden.weight", md->mtp_pre_hid, c.hidden)) return nullptr;
            }
        }
        for (auto& L : md->layers) {             // profiling classes
            if (L.attn) { L.q->kind = L.k->kind = L.v->kind = K_ATTN_QKV; L.o->kind = K_ATTN_O; }
            else { L.qkv->kind = L.z->kind = L.a->kind = L.b->kind = K_GDN_IN; L.out->kind = K_GDN_OUT; }
            L.gate->kind = L.up->kind = K_MLP_GU; L.down->kind = K_MLP_DOWN;
        }
        md->head->kind = K_HEAD;
        if (md->has_mtp) { Layer& L = md->mtp_layer; for (FE8* M : { md->mtp_fc, L.q, L.k, L.v, L.o, L.gate, L.up, L.down }) M->kind = K_MTP; }
        int nthreads = n_threads > 0 ? n_threads : (int)std::max(1u, std::thread::hardware_concurrency());
        md->pool = std::make_unique<Pool>(nthreads);
        // parse all FE8 headers (optionally crc over each payload) in parallel
        std::vector<std::string> errs(md->mats.size());
        md->pool->run((int)md->mats.size(), [&](int i, int) { if (!parse_fe8(*md->mats[i], check_crc != 0)) errs[i] = g_err; });
        for (auto& e : errs) if (!e.empty()) { set_err(e); return nullptr; }
        // shapes
        auto expect = [&](FE8* M, uint32_t m, uint32_t n) -> bool {
            if (M->m != m || M->n != n) { set_err("shape mismatch for " + M->name); return false; } return true; };
        if (!expect(md->embed, c.vocab, c.hidden) || !expect(md->head, c.vocab, c.hidden)) return nullptr;
        for (auto& L : md->layers) {
            if (L.attn) { if (!expect(L.q, c.n_heads * c.head_dim * 2, c.hidden) || !expect(L.k, c.n_kv * c.head_dim, c.hidden) || !expect(L.v, c.n_kv * c.head_dim, c.hidden) || !expect(L.o, c.hidden, c.n_heads * c.head_dim)) return nullptr; }
            else { int cd = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
                if (!expect(L.qkv, cd, c.hidden) || !expect(L.z, c.lin_nv * c.lin_dv, c.hidden) || !expect(L.a, c.lin_nv, c.hidden) || !expect(L.b, c.lin_nv, c.hidden) || !expect(L.out, c.hidden, c.lin_nv * c.lin_dv)) return nullptr; }
            if (!expect(L.gate, c.inter, c.hidden) || !expect(L.up, c.inter, c.hidden) || !expect(L.down, c.hidden, c.inter)) return nullptr;
        }
        if (md->has_vision) {      // internal consistency of the vision tensors (dimensions taken from the matrices)
            const uint32_t Hv = md->v_patch->m, I = md->v_blocks.empty() ? 0 : md->v_blocks[0].fc1->m;
            bool ok = !md->v_blocks.empty() && md->v_patch_b.size() == Hv && md->v_pos->n == Hv && md->v_mnw.size() == Hv &&
                      md->v_mfc1->n == 4 * Hv && md->v_mfc1->m == 4 * Hv && md->v_mfc2->n == 4 * Hv && md->v_mfc2->m == (uint32_t)c.hidden;
            for (auto& B : md->v_blocks)
                ok = ok && B.qkv->m == 3 * Hv && B.qkv->n == Hv && B.proj->m == Hv && B.proj->n == Hv && B.fc1->m == I && B.fc1->n == Hv &&
                     B.fc2->m == Hv && B.fc2->n == I && B.qkv_b.size() == 3 * Hv && B.fc1_b.size() == I && B.n1w.size() == Hv;
            if (!ok) { set_err("unexpected vision tensor shapes"); return nullptr; }
        }
        if (md->has_mtp) {
            Layer& L = md->mtp_layer; L.attn_slot = md->n_attn;          // extra KV slot after the 16 text attention layers
            if (!expect(md->mtp_fc, c.hidden, 2 * c.hidden) || !expect(L.q, c.n_heads * c.head_dim * 2, c.hidden) || !expect(L.k, c.n_kv * c.head_dim, c.hidden) ||
                !expect(L.v, c.n_kv * c.head_dim, c.hidden) || !expect(L.o, c.hidden, c.n_heads * c.head_dim) || !expect(L.gate, c.inter, c.hidden) ||
                !expect(L.up, c.inter, c.hidden) || !expect(L.down, c.hidden, c.inter)) return nullptr;
        }
        for (auto& M : md->mats) md->max_n = std::max(md->max_n, M->n);
        md->ubuf.assign(nthreads, std::vector<int32_t>(md->max_n + 8));
        md->wbuf.assign(nthreads, std::vector<float>(md->max_n + 8));
        md->wbuf8.assign(nthreads, std::vector<float>((size_t)8 * md->max_n + 8));
        md->ubuf8.assign(nthreads, std::vector<int32_t>((size_t)8 * md->max_n + 8));
        // index: load cached entries, build the missing ones (one sequential decode per matrix, matrices in parallel)
        double t0 = now_s();
        std::vector<bool> have; load_index(*md, have);
        std::vector<int> todo;
        for (size_t i = 0; i < md->mats.size(); i++) {
            FE8& M = *md->mats[i]; uint32_t R = choose_rows_per_page(M, md->page_bytes, &M == md->embed);
            if (!have[i] || M.rows_per_page != R) todo.push_back((int)i); else md->index_loaded++;
        }
        if (!todo.empty()) {
            std::sort(todo.begin(), todo.end(), [&](int a, int b) { return md->mats[a]->stream_len > md->mats[b]->stream_len; });
            std::vector<std::string> e2(todo.size());
            md->pool->run((int)todo.size(), [&](int k, int) {
                FE8& M = *md->mats[todo[k]];
                if (!build_matrix_index(M, choose_rows_per_page(M, md->page_bytes, &M == md->embed))) e2[k] = g_err;
            });
            for (auto& e : e2) if (!e.empty()) { set_err(e); return nullptr; }
            md->index_built = (int)todo.size();
            if (!save_index(*md)) return nullptr;
        }
        md->index_build_s = now_s() - t0;
        for (auto& M : md->mats) md->index_bytes += M->pages.size() * sizeof(DecState);
        // RoPE inverse frequencies, torch formula: 1 / (base ** (arange(0, dim, 2, float32) / dim)) in float32
        int half = c.rot_dim / 2; md->rope_inv.resize(half);
        for (int i = 0; i < half; i++) { float e = (float)(2 * i) / (float)c.rot_dim; md->rope_inv[i] = 1.0f / powf(c.rope_theta, e); }
        return md.release();
    } catch (const std::exception& ex) { set_err(std::string("exception: ") + ex.what()); return nullptr; }
}

FM_API int fm_gpu_setup(void* mp, int mode, double budget, double fraction, double stage_bytes);
FM_API void fm_free(void* m) {
    Model* md = (Model*)m;
    if (md->gpu) { graph_free(*md); draft_head_free(*md); fm_gpu_setup(m, 0, 0, 0, 0); delete md->gpu; md->gpu = nullptr; }   // context stays retained (process exit)
    delete md;
}
FM_API void fm_cancel(void* m, int v) { ((Model*)m)->cancel.store(v); }

FM_API int fm_info(void* mp, double* out, int nout) {
    Model& md = *(Model*)mp; double v[18] = { 0 };
    v[16] = md.fv_attached; v[17] = (double)md.fv_bytes;
    uint64_t sb = 0, nw = 0; for (auto& M : md.mats) { sb += M->file.size; nw += (uint64_t)M->m * M->n; }
    v[0] = (double)md.mats.size(); v[1] = (double)sb; v[2] = (double)nw; v[3] = (double)md.index_bytes; v[4] = md.index_build_s;
    v[5] = md.index_built; v[6] = md.index_loaded; v[7] = md.pool->size(); v[8] = md.page_bytes;
    v[9] = md.t_linear; v[10] = md.t_other; v[11] = md.t_total; v[12] = (double)md.weights_decoded; v[13] = (double)md.n_forward; v[14] = (double)md.n_tokens;
    uint64_t pages = 0; for (auto& M : md.mats) pages += M->pages.size(); v[15] = (double)pages;
    for (int i = 0; i < nout && i < 18; i++) out[i] = v[i];
    return 18;
}
FM_API void fm_reset_stats(void* mp) { Model& md = *(Model*)mp; md.t_linear = md.t_other = md.t_total = 0; md.weights_decoded = 0; md.n_forward = md.n_tokens = 0; }
// A4: resize the CPU worker pool after loading (e.g. fewer threads once the GPU graph does the work). Must not be called
// while a forward is running. Per-thread scratch buffers only grow (a smaller pool uses the first ones). -> pool size
FM_API int fm_set_threads(void* mp, int n) {
    Model& md = *(Model*)mp;
    n = std::max(1, n);
    if (md.pool && md.pool->size() == n) return n;
    md.pool.reset();                                      // joins the old workers
    md.pool = std::make_unique<Pool>(n);
    if ((int)md.ubuf.size() < n) {
        md.ubuf.resize(n, std::vector<int32_t>(md.max_n + 8)); md.wbuf.resize(n, std::vector<float>(md.max_n + 8));
        md.wbuf8.resize(n, std::vector<float>((size_t)8 * md.max_n + 8)); md.ubuf8.resize(n, std::vector<int32_t>((size_t)8 * md.max_n + 8));
    }
    return md.pool->size();
}

// ---- profiling: level 0 = phase clocks only, 2 = + CUDA event timing of the kernels of each batch of linears
FM_API void fm_prof_level(void* mp, int level) { ((Model*)mp)->prof.level = level; }
FM_API void fm_prof_reset(void* mp) {
    Model& md = *(Model*)mp; int lv = md.prof.level; md.prof = Prof(); md.prof.level = lv;
    if (md.gpu) { md.gpu->n_launch = md.gpu->n_sync = md.gpu->h2d_bytes = md.gpu->d2h_bytes = 0; md.gpu->streamed_bytes = 0; md.gpu->t_launch = 0; md.gpu->n_graph_launch = md.gpu->n_graph_capture = 0; }
}
// layout: P_N phase times | K_N x (wall, gpu, calls, weights, bytes) | n_runlin, n_launch, n_sync, h2d, d2h, streamed, n_forward, n_tokens
FM_API int fm_prof_get(void* mp, double* out, int nout) {
    Model& md = *(Model*)mp; const Prof& P = md.prof; std::vector<double> v;
    for (int i = 0; i < P_N; i++) v.push_back(i == P_LAUNCH ? (md.gpu ? md.gpu->t_launch : 0.0) : P.t[i]);
    for (int k = 0; k < K_N; k++) { v.push_back(P.kwall[k]); v.push_back(P.kgpu[k]); v.push_back((double)P.kcalls[k]); v.push_back((double)P.kweights[k]); v.push_back((double)P.kbytes[k]); }
    GpuBackend* G = md.gpu;
    v.push_back((double)P.n_runlin); v.push_back(G ? (double)G->n_launch : 0); v.push_back(G ? (double)G->n_sync : 0);
    v.push_back(G ? (double)G->h2d_bytes : 0); v.push_back(G ? (double)G->d2h_bytes : 0); v.push_back(G ? (double)G->streamed_bytes : 0);
    v.push_back((double)md.n_forward); v.push_back((double)md.n_tokens);
    v.push_back(G ? (double)G->n_graph_launch : 0); v.push_back(G ? (double)G->n_graph_capture : 0);
    for (int i = 0; i < nout && i < (int)v.size(); i++) out[i] = v[i];
    return (int)v.size();
}

// ---- matrices (tests, verification)
FM_API int fm_matrix_count(void* mp) { return (int)((Model*)mp)->mats.size(); }
FM_API const char* fm_matrix_name(void* mp, int i) { return ((Model*)mp)->mats[i]->name.c_str(); }
FM_API int fm_matrix_find(void* mp, const char* name) {
    Model& md = *(Model*)mp; for (size_t i = 0; i < md.mats.size(); i++) if (md.mats[i]->name == name) return (int)i; return -1;
}
FM_API int fm_matrix_info(void* mp, int i, int64_t* out) {   // m, n, mode, rows_per_page, npages, stream_len, file_size
    FE8& M = *((Model*)mp)->mats[i];
    out[0] = M.m; out[1] = M.n; out[2] = M.mode; out[3] = M.rows_per_page; out[4] = M.npages(); out[5] = (int64_t)M.stream_len; out[6] = (int64_t)M.file.size;
    return 0;
}
// decode rows [r0, r1) through the index: codes (int32, may be null), canonical bf16 bits (may be null), steps bits (may be null)
FM_API int fm_matrix_decode(void* mp, int i, int r0, int r1, int32_t* codes, uint16_t* bf16, uint16_t* steps) {
    Model& md = *(Model*)mp; FE8& M = *md.mats[i];
    if (r0 < 0 || r1 > (int)M.m || r0 >= r1) { set_err("bad row range"); return -1; }
    uint32_t p0 = r0 / M.rows_per_page, p1 = (r1 - 1) / M.rows_per_page;
    std::atomic<int> bad{ 0 };
    md.pool->run((int)(p1 - p0 + 1), [&](int k, int tid) {
        uint32_t p = p0 + k; Dec d = M.dec_at_page(p);
        int32_t* u = md.ubuf[tid].data(); float* w = md.wbuf[tid].data();
        for (uint32_t row = M.page_r0(p); row < M.page_r1(p); row++) {
            M.decode_row(&d, u);
            if ((int)row < r0 || (int)row >= r1) continue;
            size_t off = (size_t)(row - r0) * M.n;
            if (codes) memcpy(codes + off, u, sizeof(int32_t) * M.n);
            if (bf16) { M.canon_row(u, row, w); for (uint32_t j = 0; j < M.n; j++) { uint32_t b; memcpy(&b, &w[j], 4); bf16[off + j] = (uint16_t)(b >> 16); } }
            if (steps) steps[row - r0] = M.step_bits[row];
        }
        if (p == M.npages() - 1 && d.pos > d.len + 8) bad = 1;
    });
    if (bad) { set_err("stream read past end (corrupt)"); return -2; }
    return 0;
}
// Y[t, :] = bf16( W X[t, :] ) through the fused page kernel
FM_API int fm_matrix_gemv(void* mp, int i, const float* X, int T, float* Y) {
    Model& md = *(Model*)mp; LinJob j{ md.mats[i].get(), X, (int)md.mats[i]->n, Y, (int)md.mats[i]->m };
    run_linears(md, &j, 1, T); return 0;
}
// full sequential decode (no index) -> FNV-1a 64 of the codes; checks the end-of-stream condition like fe8_decode
FM_API int fm_matrix_seqcheck(void* mp, int i, uint64_t* fnv) {
    FE8& M = *((Model*)mp)->mats[i];
    Dec d{ M.stream, 0, (int64_t)M.stream_len, 0, 0 }; dec_init(&d);
    std::vector<int32_t> u(M.n); uint64_t h = 1469598103934665603ULL;
    for (uint32_t row = 0; row < M.m; row++) {
        if (M.rows_per_page && row % M.rows_per_page == 0) {
            const DecState& s = M.pages[row / M.rows_per_page];
            if (s.pos != (uint64_t)d.pos || s.x != d.x || s.range != d.range) { set_err("index state mismatch at row " + std::to_string(row) + " of " + M.name); return -3; }
        }
        M.decode_row(&d, u.data());
        const uint8_t* b = (const uint8_t*)u.data();
        for (size_t k = 0; k < (size_t)M.n * 4; k++) { h ^= b[k]; h *= 1099511628211ULL; }
    }
    *fnv = h;
    if (d.pos > d.len + 8) { set_err("stream read past end"); return -2; }
    return 0;
}
FM_API int fm_matrix_crc(void* mp, int i) {   // 0 = payload crc32 matches header
    FE8& M = *((Model*)mp)->mats[i];
    return crc32_buf(M.file.data + 32, M.payload_len) == M.header_crc ? 0 : -1;
}
FM_API double fm_bench_decode(void* mp, int i, int pages) {     // single-thread decode throughput, weights/s
    Model& md = *(Model*)mp; FE8& M = *md.mats[i]; pages = std::min<int>(pages, (int)M.npages());
    std::vector<int32_t> u(M.n); double t0 = now_s(); uint64_t nw = 0;
    for (int p = 0; p < pages; p++) { Dec d = M.dec_at_page(p); for (uint32_t r = M.page_r0(p); r < M.page_r1(p); r++) { M.decode_row(&d, u.data()); nw += M.n; } }
    return nw / (now_s() - t0);
}

// ---- fast view FV1: build / attach / verify
#ifdef _WIN32
static FILE* fopen_wb(const std::string& p) {
    int wl = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0); std::wstring w(wl, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, &w[0], wl); return _wfopen(w.c_str(), L"wb");
}
#define fm_fseek _fseeki64
#else
static FILE* fopen_wb(const std::string& p) { return fopen(p.c_str(), "wb"); }
#define fm_fseek fseeko
#endif

FM_API int64_t fm_fv_build(void* mp, int i, const char* path_c) {
    Model& md = *(Model*)mp; FE8& M = *md.mats[i]; std::string path = path_c;
    if (M.m % 8) { set_err("fast view needs m % 8 == 0"); return -1; }
    const int W = 2048, NB = 2 * W + 1, HS = NB + 1;
    const int nth = md.pool->size();
    std::vector<std::vector<int64_t>> H(nth, std::vector<int64_t>((size_t)7 * HS, 0));
    std::atomic<int> bad{ 0 };
    auto bin = [&](int64_t* h, int t, int64_t v) { h[(size_t)t * HS + ((v >= -W && v <= W) ? (int)(v + W) : NB)]++; };
    md.pool->run((int)M.npages(), [&](int p, int tid) {
        Dec d = M.dec_at_page(p); int32_t* u = md.ubuf[tid].data(); int64_t* h = H[tid].data();
        for (uint32_t row = M.page_r0(p); row < M.page_r1(p); row++) {
            M.decode_row(&d, u);
            for (uint32_t j = 0; j < M.n / 8; j++) {
                const int32_t* uu = u + 8 * j; int c = uu[0] & 1; int64_t vs = 0;
                bin(h, 0, c);
                for (int q = 0; q < 7; q++) { if ((uu[q] & 1) != c) bad = 1; int64_t v = ((int64_t)uu[q] - c) >> 1; vs += v; bin(h, 1 + c, v); }
                if ((uu[7] & 1) != c) bad = 1;
                int64_t v7 = ((int64_t)uu[7] - c) >> 1; int pp = (int)(vs & 1); if ((v7 & 1) != pp) bad = 1;
                bin(h, 3 + 2 * c + pp, v7 >> 1);
            }
        }
    });
    if (bad) { set_err("codes are not doubled-E8 points in " + M.name); return -1; }
    std::vector<int64_t> hist((size_t)7 * HS, 0);
    for (auto& h : H) for (size_t k = 0; k < h.size(); k++) hist[k] += h[k];
    // tables: contiguous window of <= 254 symbols (+ escape), frequencies normalised to 2^12, every seen symbol >= 1
    int32_t lo[7]; uint32_t nsym[7]; std::vector<uint32_t> freq[7], cum[7];
    for (int t = 0; t < 7; t++) {
        const int64_t* h = hist.data() + (size_t)t * HS;
        int mn = -1, mx = -1;
        for (int b = 0; b < NB; b++) if (h[b]) { if (mn < 0) mn = b; mx = b; }
        int w0, wid;
        if (t == 0) { w0 = W; wid = 2; }                         // coset symbol == coset value
        else if (mn < 0) { w0 = W; wid = 1; }
        else if (mx - mn + 1 <= 254) { w0 = mn; wid = mx - mn + 1; }
        else {
            wid = 254; int64_t best = -1, cur = 0; w0 = mn;
            for (int b = mn; b < mn + wid; b++) cur += h[b];
            best = cur;
            for (int s = mn + 1; s + wid - 1 <= mx; s++) { cur += h[s + wid - 1] - h[s - 1]; if (cur > best) { best = cur; w0 = s; } }
        }
        lo[t] = w0 - W; nsym[t] = (uint32_t)wid + 1;
        std::vector<int64_t> cnt(nsym[t], 0); int64_t tot = 0;
        for (int b = 0; b < HS; b++) { if (!h[b]) continue; int s = (b < NB && b >= w0 && b < w0 + wid) ? b - w0 : wid; cnt[s] += h[b]; tot += h[b]; }
        std::vector<uint32_t> f(nsym[t], 0);
        const uint32_t P = 1u << FV_PB;
        if (tot == 0) { f[wid] = P; }
        else {
            uint64_t sum = 0;
            for (uint32_t s = 0; s < nsym[t]; s++) if (cnt[s]) { f[s] = (uint32_t)std::max<int64_t>(1, (int64_t)((double)cnt[s] * P / tot)); sum += f[s]; }
            if (!f[wid]) { f[wid] = 1; sum += 1; }                 // escape always decodable (and caps any single freq < 2^12)
            std::vector<uint32_t> order(nsym[t]); for (uint32_t s = 0; s < nsym[t]; s++) order[s] = s;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
            int64_t diff = (int64_t)P - (int64_t)sum; size_t k = 0;
            while (diff != 0) {
                uint32_t s = order[k % order.size()]; k++;
                if (!f[s]) continue;
                if (diff > 0) { f[s]++; diff--; } else if (f[s] > 1) { f[s]--; diff++; }
                if (k > 100000000) { set_err("normalisation failed"); return -1; }
            }
        }
        for (auto x : f) if (x >= P) { set_err("frequency overflow"); return -1; }
        freq[t] = f; cum[t].assign(nsym[t] + 1, 0); for (uint32_t s = 0; s < nsym[t]; s++) cum[t][s + 1] = cum[t][s] + f[s];
    }
    // file layout
    FILE* fo = fopen_wb(path + ".tmp");
    if (!fo) { set_err("cannot write " + path); return -1; }
    setvbuf(fo, nullptr, _IOFBF, 1 << 22);
    FVHdr hd{}; memcpy(hd.magic, FV_MAGIC, 8); hd.version = 2; hd.m = M.m; hd.n = M.n; hd.ntab = 7; hd.pb = FV_PB;
    hd.src_size = M.file.size; hd.src_crc = M.header_crc;
    uint64_t off = sizeof(FVHdr);
    hd.off_steps = off; off += 2 * (uint64_t)M.m; off = (off + 7) & ~7ull;
    std::vector<uint8_t> tabblob;
    for (int t = 0; t < 7; t++) {
        uint8_t b8[8]; memcpy(b8, &lo[t], 4); memcpy(b8 + 4, &nsym[t], 4); tabblob.insert(tabblob.end(), b8, b8 + 8);
        for (uint32_t s = 0; s < nsym[t]; s++) { uint16_t v = (uint16_t)freq[t][s]; tabblob.push_back(v & 0xff); tabblob.push_back(v >> 8); }
        while (tabblob.size() % 4) tabblob.push_back(0);
    }
    hd.off_tabs = off; off += tabblob.size(); off = (off + 7) & ~7ull;
    const uint32_t ngroups = M.m / 8;
    hd.off_rows = off; off += 8 * ((uint64_t)ngroups + 1); off = (off + 63) & ~63ull;
    hd.off_data = off;
    std::vector<uint8_t> zeros(64, 0);
    fwrite(&hd, sizeof(hd), 1, fo);
    fwrite(M.step_bits.data(), 2, M.m, fo);
    uint64_t pos = sizeof(FVHdr) + 2 * (uint64_t)M.m; fwrite(zeros.data(), 1, hd.off_tabs - pos, fo);
    fwrite(tabblob.data(), 1, tabblob.size(), fo); pos = hd.off_tabs + tabblob.size();
    fwrite(zeros.data(), 1, hd.off_rows - pos, fo);
    std::vector<uint64_t> grpoff((size_t)ngroups + 1, 0);
    { std::vector<uint8_t> z(8 * ((size_t)ngroups + 1), 0); fwrite(z.data(), 1, z.size(), fo); }
    pos = hd.off_rows + 8 * ((uint64_t)ngroups + 1); fwrite(zeros.data(), 1, hd.off_data - pos, fo);
    // encode: canonical pages decoded in parallel into a row buffer (rows [b0, r1), b0 multiple of 8, with the < 8
    // leftover rows of the previous block carried over), then the complete groups encoded in parallel, written in order
    uint64_t dlen = 0; uint32_t dcrc = 0;
    const uint32_t block_rows = 1024;
    const size_t n = M.n, nsteps = (size_t)M.n / 8 * 9;
    std::vector<int32_t> rows; uint32_t b0 = 0;            // rows buffer holds rows [b0, b0 + nbuf)
    uint32_t p0 = 0, gdone = 0;
    std::atomic<int> encbad{ 0 };
    while (p0 < M.npages()) {
        uint32_t p1 = p0, r0 = M.page_r0(p0);
        while (p1 < M.npages() && M.page_r1(p1) - r0 <= block_rows) p1++;
        if (p1 == p0) p1 = p0 + 1;
        uint32_t r1 = M.page_r1(p1 - 1);
        rows.resize((size_t)(r1 - b0) * n);
        md.pool->run((int)(p1 - p0), [&](int k, int) {
            uint32_t p = p0 + k; Dec d = M.dec_at_page(p);
            for (uint32_t row = M.page_r0(p); row < M.page_r1(p); row++) M.decode_row(&d, rows.data() + (size_t)(row - b0) * n);
        });
        const uint32_t g1 = r1 / 8;                         // groups [gdone, g1) are complete
        std::vector<std::vector<uint8_t>> blobs(g1 - gdone);
        md.pool->run((int)(g1 - gdone), [&](int k, int) {
            const uint32_t g = gdone + k;
            std::vector<uint16_t> sy[8]; std::vector<uint8_t> tb[8]; std::vector<int32_t> raw[8];
            for (int l = 0; l < 8; l++) {
                const int32_t* u = rows.data() + (size_t)(8 * g + l - b0) * n;
                sy[l].reserve(nsteps); tb[l].reserve(nsteps);
                auto put = [&](int t, int64_t v) {
                    int64_t s = v - lo[t];
                    if (s >= 0 && s < (int64_t)nsym[t] - 1) { tb[l].push_back((uint8_t)t); sy[l].push_back((uint16_t)s); }
                    else { tb[l].push_back((uint8_t)t); sy[l].push_back((uint16_t)(nsym[t] - 1)); if (v < INT32_MIN || v > INT32_MAX) encbad = 1; raw[l].push_back((int32_t)v); }
                };
                for (uint32_t j = 0; j < M.n / 8; j++) {
                    const int32_t* uu = u + 8 * j; int c = uu[0] & 1; int64_t vs = 0;
                    tb[l].push_back(0); sy[l].push_back((uint16_t)c);
                    for (int q = 0; q < 7; q++) { int64_t v = ((int64_t)uu[q] - c) >> 1; vs += v; put(1 + c, v); }
                    int64_t v7 = ((int64_t)uu[7] - c) >> 1; int pp = (int)(vs & 1); put(3 + 2 * c + pp, v7 >> 1);
                }
                if (sy[l].size() != nsteps) encbad = 1;
            }
            // reverse of the decoder's order: steps descending, lanes descending
            uint32_t x[8]; for (int l = 0; l < 8; l++) x[l] = FV_L;
            std::vector<uint16_t> words; words.reserve(nsteps * 8 / 4);
            for (size_t q = nsteps; q-- > 0;)
                for (int l = 7; l >= 0; l--) {
                    uint32_t t = tb[l][q], s = sy[l][q], f = freq[t][s], st = cum[t][s];
                    if (!f) { encbad = 1; return; }
                    if (x[l] >= (f << 20)) { words.push_back((uint16_t)(x[l] & 0xffff)); x[l] >>= 16; }
                    x[l] = ((x[l] / f) << FV_PB) + (x[l] % f) + st;
                }
            std::vector<uint8_t>& b = blobs[k];
            size_t nr = 0; for (int l = 0; l < 8; l++) nr += raw[l].size();
            b.resize(32 + 4 * nr + 32 + 2 * words.size());
            uint8_t* p = b.data();
            for (int l = 0; l < 8; l++) { uint32_t c = (uint32_t)raw[l].size(); memcpy(p + 4 * l, &c, 4); }
            p += 32;
            for (int l = 0; l < 8; l++) { if (!raw[l].empty()) memcpy(p, raw[l].data(), 4 * raw[l].size()); p += 4 * raw[l].size(); }
            memcpy(p, x, 32); p += 32;
            for (size_t q = 0; q < words.size(); q++) { uint16_t v = words[words.size() - 1 - q]; memcpy(p + 2 * q, &v, 2); }
            while (b.size() % 4) b.push_back(0);
        });
        if (encbad) { fclose(fo); set_err("encoding failed in " + M.name); return -1; }
        for (uint32_t g = gdone; g < g1; g++) {
            const auto& b = blobs[g - gdone]; grpoff[g] = dlen;
            fwrite(b.data(), 1, b.size(), fo); dcrc = crc32_buf(b.data(), b.size(), dcrc); dlen += b.size();
        }
        // carry the incomplete group's rows over to the next block
        uint32_t nb0 = g1 * 8;
        if (nb0 < r1) memmove(rows.data(), rows.data() + (size_t)(nb0 - b0) * n, sizeof(int32_t) * (size_t)(r1 - nb0) * n);
        b0 = nb0; gdone = g1; p0 = p1;
    }
    if (gdone != ngroups) { fclose(fo); set_err("group count mismatch in " + M.name); return -1; }
    grpoff[ngroups] = dlen;
    fwrite(zeros.data(), 1, 32, fo);                          // padding: the 16-byte word loads may read past a group
    hd.data_len = dlen; hd.data_crc = dcrc; hd.total = hd.off_data + dlen + 32;
    fm_fseek(fo, (int64_t)hd.off_rows, SEEK_SET); fwrite(grpoff.data(), 8, grpoff.size(), fo);
    fm_fseek(fo, 0, SEEK_SET); fwrite(&hd, sizeof(hd), 1, fo);
    bool ok = fflush(fo) == 0; fclose(fo);
    if (!ok) { set_err("write failed " + path); return -1; }
#ifdef _WIN32
    { int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0); std::wstring w(wl, L'\0'); MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wl);
      std::string t = path + ".tmp"; int wl2 = MultiByteToWideChar(CP_UTF8, 0, t.c_str(), -1, nullptr, 0); std::wstring w2(wl2, L'\0'); MultiByteToWideChar(CP_UTF8, 0, t.c_str(), -1, &w2[0], wl2);
      if (!MoveFileExW(w2.c_str(), w.c_str(), MOVEFILE_REPLACE_EXISTING)) { set_err("rename failed " + path); return -1; } }
#else
    if (rename((path + ".tmp").c_str(), path.c_str())) { set_err("rename failed"); return -1; }
#endif
    return (int64_t)hd.total;
}

static bool fv_open(FV& F, const std::string& path, const FE8& M, bool check_crc) {
    if (!F.file.open(path)) { set_err("missing " + path); return false; }
    const uint8_t* b = F.file.data; uint64_t sz = F.file.size;
    if (sz < sizeof(FVHdr)) { set_err("truncated " + path); return false; }
    memcpy(&F.h, b, sizeof(FVHdr)); const FVHdr& h = F.h;
    if (memcmp(h.magic, FV_MAGIC, 8) || h.version != 2 || h.ntab != 7 || h.pb != FV_PB) { set_err("bad or obsolete fast-view file (expected FV2; run `formic prepare --rebuild`): " + path); return false; }
    if (M.m % 8) { set_err("fast view needs m % 8 == 0"); return false; }
    if (h.m != M.m || h.n != M.n || h.src_size != M.file.size || h.src_crc != M.header_crc || h.total != sz) { set_err("fast view does not match its canonical source: " + path); return false; }
    if (memcmp(b + h.off_steps, M.step_bits.data(), 2 * (size_t)M.m) != 0) { set_err("fast-view steps differ from canonical: " + path); return false; }
    uint64_t p = h.off_tabs; F.slot.assign((size_t)7 * 4096, 0);
    for (int t = 0; t < 7; t++) {
        int32_t lo; uint32_t ns; memcpy(&lo, b + p, 4); memcpy(&ns, b + p + 4, 4); p += 8;
        if (ns < 1 || ns > 256) { set_err("bad fast-view table"); return false; }
        uint32_t c = 0;
        for (uint32_t s = 0; s < ns; s++) {
            uint16_t f; memcpy(&f, b + p + 2 * s, 2);
            if (c + f > 4096 || f >= 4096) { set_err("bad fast-view frequencies"); return false; }
            for (uint32_t k = 0; k < f; k++) F.slot[(size_t)t * 4096 + c + k] = s | ((uint32_t)f << 8) | (k << 20);
            c += f;
        }
        if (c != 4096) { set_err("fast-view table does not sum to 2^12"); return false; }
        F.lo[t] = lo; F.esc[t] = ns - 1; p += 2 * (uint64_t)ns; p = (p + 3) & ~3ull;
    }
    F.grpoff = (const uint64_t*)(b + h.off_rows); F.data = b + h.off_data;
    const uint32_t ng = M.m / 8;
    if (F.grpoff[0] != 0 || F.grpoff[ng] != h.data_len || h.off_data + h.data_len + 32 != sz) { set_err("bad fast-view group table"); return false; }
    for (uint32_t g = 0; g < ng; g++) if (F.grpoff[g + 1] < F.grpoff[g] + 64) { set_err("bad fast-view group table"); return false; }
    for (uint32_t g = 0; g < ng && !F.has_esc; g++) { uint32_t nr[8]; memcpy(nr, F.data + F.grpoff[g], 32); for (int l = 0; l < 8; l++) if (nr[l]) F.has_esc = true; }
    perm_init();
    if (check_crc && crc32_buf(F.data, h.data_len) != h.data_crc) { set_err("fast-view data crc mismatch " + path); return false; }
    double bpr = (double)h.data_len / M.m;
    uint32_t R = (uint32_t)std::max(16.0, std::floor(65536.0 / std::max(bpr, 1.0) / 16.0) * 16.0);
    uint32_t cap = std::max(16u, ((M.m + 31) / 32 + 15) / 16 * 16);
    F.rows_per_task = std::min(R, cap);
    return true;
}

// attach <dir>/<name>.fv1 for every matrix where it exists and matches (embed_tokens keeps its row index)
FM_API int fm_fv_attach(void* mp, const char* dir, int check_crc) {
    Model& md = *(Model*)mp; int n = 0;
    std::vector<std::unique_ptr<FV>> fv(md.mats.size());
    std::vector<std::string> errs(md.mats.size());
    md.pool->run((int)md.mats.size(), [&](int i, int) {
        FE8& M = *md.mats[i];
        if (&M == md.embed) return;
        std::string path = join_path(dir, M.name + ".fv1");
        auto F = std::make_unique<FV>();
#ifdef _WIN32
        { int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0); std::wstring w(wl, L'\0'); MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wl);
          if (GetFileAttributesW(w.c_str()) == INVALID_FILE_ATTRIBUTES) return; }
#else
        { struct stat st; if (stat(path.c_str(), &st) != 0) return; }     // absent view: skipped, as on Windows
#endif
        if (fv_open(*F, path, M, check_crc != 0)) fv[i] = std::move(F); else errs[i] = g_err;
    });
    for (size_t i = 0; i < md.mats.size(); i++) {
        if (!errs[i].empty()) { set_err(errs[i]); return -1; }
        if (fv[i]) { md.mats[i]->fv = fv[i].get(); md.fv_bytes += fv[i]->file.size + fv[i]->slot.size() * 4; n++; md.fvs.push_back(std::move(fv[i])); }
    }
    md.fv_attached = n;
    return n;
}
FM_API void fm_fv_detach(void* mp) { Model& md = *(Model*)mp; for (auto& M : md.mats) M->fv = nullptr; md.fvs.clear(); md.fv_bytes = 0; md.fv_attached = 0; }
FM_API int fm_fv_error(void* mp, int reset) { Model& md = *(Model*)mp; int e = md.fv_err.load(); if (reset) md.fv_err.store(0); return e; }

// verify one attached fast view against the canonical decoder, every row: for each canonical page, its rows are decoded
// canonically; each FV group overlapping the page is decoded by the AVX2 8-lane decoder (the production decoder) to codes
// AND canonical BF16 weights, with the group integrity check; codes must equal the canonical codes and weights must equal
// canon(codes) bit for bit. Returns the number of mismatching rows (0 = identical).
FM_API int64_t fm_fv_verify(void* mp, int i) {
    Model& md = *(Model*)mp; FE8& M = *md.mats[i];
    if (!M.fv) { set_err("no fast view attached for " + M.name); return -1; }
    const FV& F = *M.fv; std::atomic<int64_t> badrows{ 0 };
    const size_t n = M.n;
    md.pool->run((int)M.npages(), [&](int p, int) {
        const uint32_t r0 = M.page_r0(p), r1 = M.page_r1(p);
        std::vector<int32_t> canon((size_t)(r1 - r0) * n);
        Dec d = M.dec_at_page(p);
        for (uint32_t row = r0; row < r1; row++) M.decode_row(&d, canon.data() + (size_t)(row - r0) * n);
        std::vector<int32_t> fc(8 * n); std::vector<float> fw(8 * n), w(n);
        for (uint32_t g = r0 / 8; g * 8 < r1; g++) {
            FV8 A; fv8_init(A, F, M, g * 8);
            auto sink = [&](uint32_t j, const __m256* ww, const __m256i* uu) {
                alignas(32) float tw[8][8]; alignas(32) int32_t tu[8][8];
                for (int q = 0; q < 8; q++) { _mm256_store_ps(tw[q], ww[q]); _mm256_store_si256((__m256i*)tu[q], uu[q]); }
                for (int l = 0; l < 8; l++) for (int q = 0; q < 8; q++) { fw[(size_t)l * n + 8 * j + q] = tw[q][l]; fc[(size_t)l * n + 8 * j + q] = tu[q][l]; }
            };
            for (uint32_t j = 0; j < M.n / 8; j++) fv8_block(A, F, j, sink);
            const bool endok = fv8_end_ok(A);
            for (int l = 0; l < 8; l++) {
                const uint32_t row = g * 8 + l;
                if (row < r0 || row >= r1) continue;             // rows of neighbouring pages are checked by those pages
                bool ok = endok && memcmp(fc.data() + (size_t)l * n, canon.data() + (size_t)(row - r0) * n, 4 * n) == 0;
                if (ok) { M.canon_row(fc.data() + (size_t)l * n, row, w.data()); ok = memcmp(w.data(), fw.data() + (size_t)l * n, 4 * n) == 0; }
                if (!ok) badrows++;
            }
        }
    });
    return badrows.load();
}

#include "fv3.inc"

// ---- FV2-K resume index: build (sequential AVX2 decode of every group, state snapshot at each segment start), save,
// attach. The FV2 payload is not modified; the index is a separate derived file <dir>/<name>.fk1.
static const char FK_MAGIC[8] = { 'F', 'M', 'F', 'K', '0', '0', '0', '1' };
struct FKHdr { char magic[8]; uint32_t version, m, n, seg_blocks, nseg, stride, has_esc, fv_data_crc; uint64_t fv_data_len, count; uint32_t crc, pad; };

static bool fk_compute(Model& md, FE8& M, uint32_t seg_cols, std::vector<uint32_t>& res, uint32_t& nseg, uint32_t& stride, bool& esc) {
    const FV& F = *M.fv; const uint32_t nb = M.n / 8, ng = M.m / 8;
    if (seg_cols % 8 || seg_cols == 0) { set_err("segment columns must be a positive multiple of 8"); return false; }
    const uint32_t sbk = seg_cols / 8; nseg = (nb + sbk - 1) / sbk;
    esc = false; for (uint32_t g = 0; g < ng && !esc; g++) { uint32_t nr[8]; memcpy(nr, F.data + F.grpoff[g], 32); for (int l = 0; l < 8; l++) if (nr[l]) esc = true; }
    stride = esc ? 17 : 9;
    res.assign((size_t)ng * (nseg > 1 ? nseg - 1 : 0) * stride, 0);
    if (nseg <= 1) return true;
    std::atomic<int> bad{ 0 };
    md.pool->run((int)((ng + 63) / 64), [&](int k, int) {
        for (uint32_t g = (uint32_t)k * 64; g < std::min(ng, (uint32_t)k * 64 + 64); g++) {
            FV8 A; fv8_init(A, F, M, g * 8); const uint8_t* base = F.data + F.grpoff[g];
            auto sink = [](uint32_t, const __m256*, const __m256i*) {};
            for (uint32_t j = 0; j < nb; j++) {
                if (j && j % sbk == 0) {
                    uint32_t* r = res.data() + ((size_t)g * (nseg - 1) + j / sbk - 1) * stride;
                    alignas(32) uint32_t x[8], ri[8]; _mm256_store_si256((__m256i*)x, A.X); _mm256_store_si256((__m256i*)ri, A.RI);
                    memcpy(r, x, 32); r[8] = (uint32_t)(A.wp - base);
                    if (esc) memcpy(r + 9, ri, 32);
                }
                fv8_block(A, F, j, sink);
            }
            if (!fv8_end_ok(A)) bad = 1;
        }
    });
    if (bad) { set_err("FV2 integrity failure while building the resume index of " + M.name); return false; }
    return true;
}

// build the resume index of matrix i with segments of seg_cols columns (seg_cols >= n -> no index); writes path if given
FM_API int fm_fk_build(void* mp, int i, int seg_cols, const char* path) {
    Model& md = *(Model*)mp; FE8& M = *md.mats[i];
    if (!M.fv) { set_err("no fast view attached for " + M.name); return -1; }
    FV& F = *M.fv; std::vector<uint32_t> res; uint32_t nseg = 1, stride = 9; bool esc = false;
    if ((uint32_t)seg_cols >= M.n) { F.nseg = 1; F.seg_blocks = 0; F.res.clear(); return 1; }
    if (!fk_compute(md, M, (uint32_t)seg_cols, res, nseg, stride, esc)) return -1;
    F.seg_blocks = (uint32_t)seg_cols / 8; F.nseg = nseg; F.res_stride = stride; F.has_esc = esc; F.res.swap(res);
    if (path && *path) {
        FKHdr h{}; memcpy(h.magic, FK_MAGIC, 8); h.version = 1; h.m = M.m; h.n = M.n; h.seg_blocks = F.seg_blocks; h.nseg = nseg; h.stride = stride;
        h.has_esc = esc; h.fv_data_crc = F.h.data_crc; h.fv_data_len = F.h.data_len; h.count = F.res.size();
        h.crc = crc32_buf((const uint8_t*)F.res.data(), F.res.size() * 4);
        std::string p = path; FILE* fo = fopen_wb(p + ".tmp"); if (!fo) { set_err("cannot write " + p); return -1; }
        fwrite(&h, sizeof(h), 1, fo); fwrite(F.res.data(), 4, F.res.size(), fo);
        bool ok = fflush(fo) == 0; fclose(fo);
        if (!ok) { set_err("write failed " + p); return -1; }
#ifdef _WIN32
        MoveFileExA((p + ".tmp").c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
        rename((p + ".tmp").c_str(), p.c_str());
#endif
    }
    return (int)nseg;
}
// attach <dir>/<name>.fk1 for every matrix with an attached FV2 view whose payload matches; returns the count
FM_API int fm_fk_attach(void* mp, const char* dir) {
    Model& md = *(Model*)mp; int cnt = 0;
    for (auto& Mp : md.mats) {
        FE8& M = *Mp; if (!M.fv) continue;
        MappedFile f; if (!f.open(join_path(dir, M.name + ".fk1"))) continue;
        if (f.size < sizeof(FKHdr)) { set_err("truncated resume index for " + M.name); return -1; }
        FKHdr h; memcpy(&h, f.data, sizeof(h));
        if (memcmp(h.magic, FK_MAGIC, 8) || h.version != 1 || h.m != M.m || h.n != M.n || h.fv_data_crc != M.fv->h.data_crc || h.fv_data_len != M.fv->h.data_len
            || f.size != sizeof(FKHdr) + 4 * h.count || h.nseg < 2 || h.count != (uint64_t)(M.m / 8) * (h.nseg - 1) * h.stride) {
            set_err("resume index does not match its FV2 view (rebuild with `formic prepare`): " + M.name); return -1; }
        if (crc32_buf(f.data + sizeof(FKHdr), 4 * h.count) != h.crc) { set_err("resume index crc mismatch: " + M.name); return -1; }
        FV& F = *M.fv; F.seg_blocks = h.seg_blocks; F.nseg = h.nseg; F.res_stride = h.stride; F.has_esc = h.has_esc != 0;
        F.res.assign((const uint32_t*)(f.data + sizeof(FKHdr)), (const uint32_t*)(f.data + sizeof(FKHdr)) + h.count);
        cnt++;
    }
    return cnt;
}
FM_API int fm_fk_info(void* mp, int i, int64_t* out) {      // nseg, seg_cols, stride, has_esc, index bytes
    FE8& M = *((Model*)mp)->mats[i]; if (!M.fv) return -1; const FV& F = *M.fv;
    out[0] = F.nseg; out[1] = (int64_t)F.seg_blocks * 8; out[2] = F.res_stride; out[3] = F.has_esc; out[4] = (int64_t)F.res.size() * 4;
    return 0;
}

// ---- CUDA backend API
FM_API int fm_gpu_init(void* mp, const char* nvrtc_path, int device) {
    Model& md = *(Model*)mp;
    if (md.gpu) return 0;
    auto G = new GpuBackend();
    if (!cuda_init(*G, nvrtc_path, device)) { delete G; return -1; }
    md.gpu = G;
    return 0;
}
// mode 1 = gpu (every FV2 matrix resident; fails if the budget is too small), 2 = hybrid (resident prefix = fraction of
// the groups of every matrix, the CPU computes the other rows concurrently), 3 = stream (resident prefix within the budget,
// the rest streamed compressed to the GPU each pass). budget = VRAM bytes allowed for weights + buffers.
FM_API int fm_gpu_setup(void* mp, int mode, double budget, double fraction, double stage_bytes) {
    Model& md = *(Model*)mp;
    if (!md.gpu || !md.gpu->ready) { set_err("CUDA backend not initialised"); return -1; }
    GpuBackend& G = *md.gpu; CudaApi& a = G.api;
    // release a previous placement
    graph_free(md);
    for (auto& D : G.mats) gpu_free_matrix(G, *D);
    G.mats.clear(); for (auto& M : md.mats) M->fvg = nullptr;
    for (int b = 0; b < 2; b++) { if (G.dStage[b]) a.cuMemFree(G.dStage[b]); G.dStage[b] = 0; } G.capStage = 0;
    G.mode = 0; G.resident_bytes = 0; G.streamed_bytes = 0;
    if (mode == 0) return 0;
    uint64_t total = 0, consts = 0;
    auto placed = [&](const FE8& M) { return M.fv && M.name.rfind("visual.", 0) != 0 && (md.place_mtp || M.name.rfind("mtp.", 0) != 0); };
    for (auto& M : md.mats) if (placed(*M)) {
        if (G.use_f3 && M->fv3) { total += M->fv3->h.data_words * 4 + 64; consts += (uint64_t)2 * 4096 * 4 + 4 * 4096 + 4 * 256 * 4 + (uint64_t)M->m * 8 + 4; continue; }
        total += M->fv->h.data_len;
        consts += (G.use_fk ? (uint64_t)2 * 4096 * 4 + 4 * 4096 + 4 * 256 * 4 + M->fv->res.size() * 4 : (uint64_t)7 * 4096 + 7 * 256 * 4) + (uint64_t)M->m * 4 + ((uint64_t)M->m / 8 + 1) * 8;
    }
    if (!total) { set_err("GPU modes need the verified FV2 fast view (run `formic prepare`)"); return -1; }
    // activation buffers of the CPU-graph path (prefill panels, logits); with the GPU graph its own arena is part of the
    // reserved state (fm_gpu_state_bytes) and only the split-K partial sums remain -> 16 MiB
    { const char* e = getenv("FORMIC_GPU_GRAPH"); if (e && std::string(e) == "0") md.graph_enabled = false; }
    const bool graph_mode = (mode == 1 || mode == 3) && md.graph_enabled && G.use_fk;
    const double act = (graph_mode ? 16.0 : 96.0) * 1024 * 1024;
    double avail = budget - consts - act - (mode == 3 ? 2 * stage_bytes : 0) - (double)G.reserve;
    // R0 v3 F1X4 (FORMIC_F1X4 = auto | all | only:<substring>): matrices held at fixed width instead of FV2
    std::vector<const FE8*> fxs;
    {
        const char* fe = getenv("FORMIC_F1X4"); const std::string fxm = md.fx_mode_set ? md.fx_mode : (fe ? fe : "");
        auto v2d = [&](const FE8& M) -> uint64_t { return M.fv->h.data_len; };
        auto v2c = [&](const FE8& M) -> uint64_t { return (uint64_t)2 * 4096 * 4 + 4 * 4096 + 4 * 256 * 4 + M.fv->res.size() * 4 + (uint64_t)M.m * 4 + ((uint64_t)M.m / 8 + 1) * 8; };
        if (!fxm.empty() && fxm != "0" && G.use_fk && (mode == 1 || mode == 3)) {
            std::vector<const FE8*> el;
            // A8: the MTP block (drafts only) at fixed width too, as FX8 (8-bit codes, FFMA); FORMIC_MTP_FX8=0 keeps it in FV2
            const char* e8 = getenv("FORMIC_MTP_FX8"); const bool mtp8 = !(e8 && std::string(e8) == "0");
            for (auto& M : md.mats) if (placed(*M) && (fx_eligible(*M) || (mtp8 && fx8_eligible(*M) && !gpu_tc_for(G, M->name))) && !(G.use_f3 && M->fv3)) el.push_back(M.get());
            if (fxm.rfind("only:", 0) == 0) {                    // comma-separated substrings
                std::vector<std::string> subs; std::string cur;
                for (char ch : fxm.substr(5) + ",") { if (ch == ',') { if (!cur.empty()) subs.push_back(cur); cur.clear(); } else cur += ch; }
                for (auto* M : el) for (auto& s : subs) if (M->name.find(s) != std::string::npos) { fxs.push_back(M); break; }
            } else if (fxm == "all") {
                fxs = el;
            } else if (fxm == "auto" && mode == 1) {
                std::stable_sort(el.begin(), el.end(), [](const FE8* x, const FE8* y) { return fx_priority(x->name) < fx_priority(y->name); });
                double spare = avail - (double)total - 128.0 * (1 << 20);
                for (auto* M : el) {
                    const double delta = (double)(fx8_eligible(*M) ? fx8_est_bytes(*M) : fx_est_bytes(*M)) - (double)(v2d(*M) + v2c(*M));
                    if (delta <= spare) { fxs.push_back(M); spare -= delta; }
                }
            }
            uint64_t fxb = 0;
            for (auto* M : fxs) { total -= v2d(*M); consts -= v2c(*M); fxb += fx8_eligible(*M) ? fx8_est_bytes(*M) : fx_est_bytes(*M); }
            avail = budget - consts - act - (mode == 3 ? 2 * stage_bytes : 0) - (double)G.reserve - (double)fxb;
            if (mode == 1 && avail < (double)total) { set_err("F1X4 (" + fxm + "): the fixed-width matrices do not fit in the VRAM budget (use FORMIC_F1X4=auto)"); return -1; }
        }
    }
    double f = 0;
    if (mode == 1) {
        if (avail < (double)total) { set_err("mode gpu needs " + std::to_string((total + consts + act) / 1e9) + " GB of VRAM for the resident text weights; budget " + std::to_string(budget / 1e9) + " GB (use --mode hybrid or stream)"); return -1; }
        f = 1.0;
    } else {
        f = std::max(0.0, std::min({ mode == 2 ? fraction : 1.0, avail / (double)total, 1.0 }));
    }
    if (mode == 3) {
        G.capStage = (size_t)stage_bytes;
        for (int b = 0; b < 2; b++) if (!G.check(a.cuMemAlloc(&G.dStage[b], G.capStage), "staging alloc")) { set_err(G.err); return -1; }
    }
    for (auto& M : md.mats) {
        if (!placed(*M)) continue;      // the vision tower runs on demand on the CPU; MTP only if requested
        auto D = std::make_unique<FVGpu>();
        D->tc = gpu_tc_for(G, M->name);
        if (std::find(fxs.begin(), fxs.end(), M.get()) != fxs.end()) {     // F1X4 / FX8: built from FV2 (verified), fully resident
            if (!fx_upload(md, *D, *M, fx8_eligible(*M))) return -1;
            G.resident_bytes += D->resident_bytes; M->fvg = D.get(); G.mats.push_back(std::move(D));
            continue;
        }
        const uint32_t ng = M->m / 8;
        uint32_t groups = mode == 1 ? ng : (uint32_t)std::floor(f * ng / 2.0) * 2;   // even -> rows multiple of 16
        if (!gpu_upload_matrix(G, *D, *M, groups)) { set_err(G.err + " while placing " + M->name); return -1; }
        G.resident_bytes += D->resident_bytes; M->fvg = D.get(); G.mats.push_back(std::move(D));
    }
    G.mode = mode;
    if (mode == 3) {   // page-locked host copy of the streamed groups: truly asynchronous copies at full link speed
        // streamed part of a matrix as (mapped base, first byte, byte count incl. the 64 bytes of decoder read-ahead for FV3)
        auto span = [&](const FE8& M, const uint8_t*& src, uint64_t& b0, uint64_t& nb) {
            if (M.fvg->f3) { src = (const uint8_t*)M.fv3->data; b0 = (uint64_t)M.fv3->rowoff[M.fvg->gpu_groups * 8] * 4; nb = M.fv3->h.data_words * 4 + 64 - b0; }
            else { src = M.fv->data; b0 = M.fv->grpoff[M.fvg->gpu_groups]; nb = M.fv->h.data_len - b0; }
        };
        uint64_t streamed = 0;
        for (auto& M : md.mats) if (M->fvg && !M->fvg->fx) { const uint8_t* s; uint64_t b0, nb; span(*M, s, b0, nb); streamed += nb; }
        const char* e = getenv("FORMIC_PIN_STREAM");
        const bool pin = e ? std::string(e) == "1" : streamed <= (3ull << 30);
        if (pin) for (auto& M : md.mats) {
            FVGpu* D = M->fvg; if (!D || D->fx) continue;
            const uint8_t* src; uint64_t b0, nb; span(*M, src, b0, nb);
            if (nb <= (M->fvg->f3 ? 64u : 0u)) continue;
            void* p = nullptr;
            if (a.cuMemAllocHost(&p, nb) != 0) break;            // not fatal: the mapped pages are used instead
            memcpy(p, src + b0, nb); D->pinned = (uint8_t*)p; D->pinned_base = b0; D->pinned_bytes = nb;
        }
    }
    // R0 v3: whole text graph on the GPU in modes gpu / stream (FORMIC_GPU_GRAPH=0 keeps the CPU graph)
    { const char* e = getenv("FORMIC_GPU_GRAPH"); if (e && std::string(e) == "0") md.graph_enabled = false; }
    if ((mode == 1 || mode == 3) && md.graph_enabled && G.use_fk && !graph_init(md)) return -1;
    return 0;
}
FM_API void fm_gpu_place_mtp(void* mp, int on) { ((Model*)mp)->place_mtp = on != 0; }
// F1X4 selection for the next fm_gpu_setup: "" / "0" off, "auto", "all", "only:<sub1>,<sub2>..."; null = back to FORMIC_F1X4
FM_API void fm_gpu_set_f1x4(void* mp, const char* m) { Model& md = *(Model*)mp; md.fx_mode_set = m != nullptr; md.fx_mode = m ? m : ""; }
FM_API void fm_gpu_reserve(void* mp, double bytes) { Model& md = *(Model*)mp; if (md.gpu) md.gpu->reserve = (uint64_t)std::max(0.0, bytes); }
// VRAM of one device state of max_ctx positions (KV of all attention slots incl. MTP, two GDN state buffers, conv
// histories, speculative trace) + graph arena estimate
FM_API double fm_gpu_state_bytes(void* mp, int max_ctx) { Model& md = *(Model*)mp; return (double)gstate_bytes_for(md, max_ctx) + 64.0 * (1 << 20); }
// ---- R1: paged KV of F1 (pool of 256-row pages for every attention slot; states marked paged before their first GPU use)
FM_API int fm_kv_pool(void* mp, int npages) {
    Model& md = *(Model*)mp;
    if (!md.gpu || !md.graph) { set_err("KV pool: the GPU graph is not set up"); return -1; }
    GGraph& GG = *md.graph; GpuBackend& G = *md.gpu;
    if (GG.kvpool) {
        if ((int)GG.kvpool->free.size() != GG.kvpool->npages) { set_err("KV pool: pages are in use (free the paged states first)"); return -1; }
        if (GG.kvpool->k) G.api.cuMemFree(GG.kvpool->k); if (GG.kvpool->v) G.api.cuMemFree(GG.kvpool->v);
        delete GG.kvpool; GG.kvpool = nullptr;
    }
    if (npages <= 0) return 0;
    auto* P = new F1KVPool(); P->npages = npages; P->slots = md.n_attn + (md.has_mtp ? 1 : 0); P->KD = (size_t)md.cfg.n_kv * md.cfg.head_dim;
    const size_t b = (size_t)P->slots * ((size_t)npages << P->psh) * P->KD * 2;
    if (!G.check(G.api.cuMemAlloc(&P->k, b), "KV pool alloc") || !G.check(G.api.cuMemAlloc(&P->v, b), "KV pool alloc")) {
        if (P->k) G.api.cuMemFree(P->k); delete P; set_err("KV pool: " + G.err); return -1;
    }
    P->bytes = 2 * b; for (int i = npages - 1; i >= 0; i--) P->free.push_back(i);
    GG.kvpool = P; return 0;
}
// out: pages, bytes per page (K + V of every attention slot), free pages, pool bytes, fixed device bytes of a paged state at max_ctx (argument)
FM_API int fm_kv_pool_info(void* mp, int max_ctx, double* out) {
    Model& md = *(Model*)mp; const fm_config& c = md.cfg; const int slots = md.n_attn + (md.has_mtp ? 1 : 0);
    const F1KVPool* P = md.graph ? md.graph->kvpool : nullptr;
    out[0] = P ? P->npages : 0; out[1] = 2.0 * slots * 256 * c.n_kv * c.head_dim * 2; out[2] = P ? (double)P->free.size() : 0; out[3] = P ? (double)P->bytes : 0;
    out[4] = (double)gstate_bytes_for(md, max_ctx) - 2.0 * slots * (double)max_ctx * c.n_kv * c.head_dim * 2 + ((max_ctx + 255) / 256) * 4.0;
    return 5;
}
FM_API int fm_state_set_paged(void* sp, int on) {
    State& S = *(State*)sp;
    if (S.g) { set_err("fm_state_set_paged: the state already has a device copy (set it before the first GPU pass)"); return -1; }
    S.want_paged = on != 0; return 0;
}
FM_API double fm_state_dev_bytes(void* sp, int* pages) {
    State& S = *(State*)sp; if (pages) *pages = S.g ? (int)S.g->pages.size() : 0;
    return S.g ? (double)S.g->bytes : 0.0;
}
FM_API void fm_graph_enable(void* mp, int on) { ((Model*)mp)->graph_enabled = on != 0; }
FM_API int fm_graph_active(void* mp) { return graph_ready(*(Model*)mp) ? 1 : 0; }
// VRAM breakdown: weights+tables+index (resident), graph arena, attention-score scratch, states allocated so far are not tracked here
FM_API int fm_gpu_mem(void* mp, double* out) {
    Model& md = *(Model*)mp; if (!md.gpu) return -1;
    uint64_t idx = 0; for (auto& D : md.gpu->mats) idx += D->index_bytes;
    out[0] = (double)md.gpu->resident_bytes; out[1] = (double)idx; out[2] = md.graph ? (double)md.graph->bytes : 0; out[3] = md.graph ? (double)md.graph->sc_bytes : 0;
    out[4] = (double)md.gpu->capP; out[5] = (double)(md.gpu->capX + md.gpu->capY); out[6] = 2.0 * md.gpu->capStage;
    return 0;
}
FM_API void fm_gpu_enable(void* mp, int on) { ((Model*)mp)->gpu_enabled = on != 0; }
FM_API const char* fm_gpu_name(void* mp) { Model& md = *(Model*)mp; return md.gpu ? md.gpu->name.c_str() : ""; }
// ready, cc, sms, total, free, resident_bytes, mode, resident_full, matrices, t_gpu, streamed, resident_frac, tc (0/1/2 = all),
// tc_matrices, f1x4_matrices, f1x4_bytes (both including FX8), fx8_matrices, fx8_bytes (A8)
FM_API int fm_gpu_info(void* mp, double* out, int n) {
    Model& md = *(Model*)mp; double v[18] = { 0 };
    if (md.gpu && md.gpu->ready) {
        GpuBackend& G = *md.gpu; size_t fr = 0, tt = 0; G.api.cuMemGetInfo(&fr, &tt);
        int full = 0, ntc = 0; uint64_t rg = 0, tg = 0;
        int nfx = 0, nfx8 = 0; uint64_t fxb = 0, fx8b = 0;
        for (auto& M : md.mats) if (M->fvg) {
            const uint32_t g = M->fvg->fx ? M->m / 8 : M->fvg->gpu_groups;
            if (g == M->m / 8) full++; rg += g; tg += M->m / 8; ntc += M->fvg->tc; nfx += M->fvg->fx; fxb += M->fvg->fx_bytes;
            if (M->fvg->fx8) { nfx8++; fx8b += M->fvg->fx_bytes; }
        }
        v[14] = nfx; v[15] = (double)fxb; v[16] = nfx8; v[17] = (double)fx8b;
        v[0] = 1; v[1] = G.cc_major * 10 + G.cc_minor; v[2] = G.sms; v[3] = (double)G.total; v[4] = (double)fr; v[5] = (double)G.resident_bytes;
        v[6] = G.mode; v[7] = full; v[8] = (double)G.mats.size(); v[9] = G.t_gpu; v[10] = (double)G.streamed_bytes; v[11] = tg ? (double)rg / tg : 0;
        v[12] = G.use_tc ? (G.tc_all ? 2 : 1) : 0; v[13] = ntc;
    }
    for (int i = 0; i < n && i < 18; i++) out[i] = v[i];
    return 18;
}
FM_API int fm_gpu_error(void* mp, int reset) {        // device-side FV2 integrity flag
    Model& md = *(Model*)mp; if (!md.gpu || !md.gpu->ready) return 0;
    int e = 0; md.gpu->api.cuMemcpyDtoH(&e, md.gpu->dErr, 4);
    if (reset) md.gpu->api.cuMemsetD32(md.gpu->dErr, 0, 1);
    return e;
}

// CUDA contexts are per thread: the context is made current by gpu_init in the initialising thread only. A caller that uses
// the model from another thread (the HTTP server handles each request in its own thread) calls this first. 0 = ok (or no GPU).
FM_API int fm_gpu_bind(void* mp) {
    Model& md = *(Model*)mp;
    if (!md.gpu || !md.gpu->ready) return 0;
    return md.gpu->check(md.gpu->api.cuCtxSetCurrent(md.gpu->ctx), "bind context") ? 0 : -1;
}
// session 8: storage of matrix i on the GPU: 0 = FV2 (or not placed), 1 = F1X4, 2 = FX8 (MTP block); -1 = bad index / no GPU
FM_API int fm_gpu_matrix_view(void* mp, int i) {
    Model& md = *(Model*)mp; if (!md.gpu || !md.gpu->ready || i < 0 || i >= (int)md.mats.size()) return -1;
    const FVGpu* D = md.mats[i]->fvg; return !D ? 0 : (D->fx8 ? 2 : (D->fx ? 1 : 0));
}
// attributes of the fk kernel for T tokens: registers per thread, local (spill) bytes, static shared bytes, max threads/block
FM_API int fm_gpu_kernel_attr(void* mp, int T, int esc, int* out) {
    Model& md = *(Model*)mp; if (!md.gpu || !md.gpu->ready || T < 1 || T > 8) return -1;
    CUfunction f = md.gpu->fk[esc ? 1 : 0][T]; CudaApi& a = md.gpu->api;
    a.cuFuncGetAttribute(&out[0], 4, f); a.cuFuncGetAttribute(&out[1], 3, f); a.cuFuncGetAttribute(&out[2], 1, f); a.cuFuncGetAttribute(&out[3], 0, f);
    return 0;
}
// kernel micro-benchmark: matrix i fully resident (temporary upload if it is not), T tokens, `reps` launches timed with
// CUDA events (after one warm-up). out: [ms per launch, weights, FV bytes, temporary upload (0/1)]
FM_API int fm_gpu_bench_matrix(void* mp, int i, int T, int reps, double* out) {
    Model& md = *(Model*)mp;
    if (!md.gpu || !md.gpu->ready) { set_err("CUDA backend not initialised"); return -1; }
    GpuBackend& G = *md.gpu; CudaApi& a = G.api; FE8& M = *md.mats[i];
    if (!M.fv) { set_err("no fast view for " + M.name); return -1; }
    if (T < 1 || T > 64) { set_err("T out of range"); return -1; }
    FVGpu tmp; FVGpu* D = M.fvg; bool temp = false;
    const char* bfx = getenv("FORMIC_BENCH_FX");                  // 1: benchmark the F1X4 view of this matrix (temporary upload)
    const bool want_fx = bfx && std::string(bfx) == "1" && (fx_eligible(M) || (fx8_eligible(M) && !gpu_tc_for(G, M.name))) && G.use_fk;
    if (want_fx && !(D && D->fx)) { tmp.tc = gpu_tc_for(G, M.name); if (!fx_upload(md, tmp, M, fx8_eligible(M))) return -1; D = &tmp; temp = true; }
    else if (!D || (!D->fx && D->gpu_groups != M.m / 8)) { if (!gpu_upload_matrix(G, tmp, M, M.m / 8)) { set_err(G.err); return -1; } D = &tmp; temp = true; tmp.tc = gpu_tc_for(G, M.name); }
    std::vector<float> X((size_t)T * M.n);
    for (size_t k = 0; k < X.size(); k++) X[k] = bf16r((float)((k * 2654435761u) % 2001) / 1000.0f - 1.0f);
    bool ok = gpu_ensure(G, G.dX, G.capX, X.size() * 4) && gpu_ensure(G, G.dY, G.capY, (size_t)T * M.m * 4)
           && G.check(a.cuMemcpyHtoD(G.dX, X.data(), X.size() * 4), "upload");
    float ms = 0.f;
    if (ok) {
        FVDevHost h = fvdev(*D, M, D->data, 0, M.m / 8);
        std::vector<FKJobHost> fj; std::vector<F3JobHost> f3j; std::vector<FXJobHost> fxj;
        if (D->fx) fxj.push_back(fxjob(*D, M, G.dX, (int)M.n, G.dY, (int)M.m));
        else if (D->f3) f3j.push_back(f3job(*D, M, D->f3data, 0, M.m, G.dX, (int)M.n, G.dY, (int)M.m));
        else fj.push_back(fkjob(*D, M, D->data, 0, M.m / 8, G.dX, (int)M.n, G.dY, (int)M.m));
        auto run = [&]() { return D->fx ? gpu_run_fx(G, fxj, T, D->tc) : D->f3 ? gpu_run_f3(G, f3j, T, M.fv3->has_esc) : (G.use_fk ? gpu_run_fk(G, fj, T, M.fv->has_esc, D->tc) : gpu_launch(G, h, G.dX, (int)M.n, T, G.dY, (int)M.m)); };
        ok = run() && G.check(a.cuStreamSynchronize(G.s_comp), "sync");
        // warm-up ~200 ms so that the GPU clocks ramp up (short latency-bound launches otherwise run at idle clocks)
        for (double tw = now_s(); ok && now_s() - tw < 0.2;) ok = run() && G.check(a.cuStreamSynchronize(G.s_comp), "sync");
        if (ok) {
            a.cuEventRecord(G.ev_k0, G.s_comp);
            for (int r = 0; r < reps && ok; r++) ok = run();
            a.cuEventRecord(G.ev_k1, G.s_comp);
            ok = ok && G.check(a.cuEventSynchronize(G.ev_k1), "sync") && G.check(a.cuEventElapsedTime(&ms, G.ev_k0, G.ev_k1), "elapsed");
        }
    }
    const double vbytes = D->fx ? (double)D->fx_bytes : (double)M.fv->h.data_len;
    if (temp) gpu_free_matrix(G, tmp);
    if (!ok) { set_err(G.err); return -1; }
    out[0] = ms / std::max(1, reps); out[1] = (double)M.m * M.n; out[2] = vbytes; out[3] = temp ? 1 : 0;
    return 0;
}

// ---- state
FM_API void* fm_state_new(void* mp, int max_ctx) {
    Model& md = *(Model*)mp; const fm_config& c = md.cfg;
    auto S = new State(); S->max_ctx = max_ctx; S->pos = 0;
    int conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
    try {
        const int slots = md.n_attn + (md.has_mtp ? 1 : 0);
        S->kc.assign(slots, std::vector<uint16_t>((size_t)max_ctx * c.n_kv * c.head_dim));
        S->vc.assign(slots, std::vector<uint16_t>((size_t)max_ctx * c.n_kv * c.head_dim));
        S->ssm.assign(md.n_gdn, std::vector<float>((size_t)c.lin_nv * c.lin_dk * c.lin_dv, 0.f));
        S->conv.assign(md.n_gdn, std::vector<float>((size_t)(c.conv_k - 1) * conv_dim, 0.f));
    } catch (...) { delete S; set_err("state allocation failed"); return nullptr; }
    return S;
}
FM_API void fm_state_free(void* s) { delete (State*)s; }
FM_API void fm_state_reset(void* sp) {
    State& S = *(State*)sp; S.pos = 0; S.mtp_pos = 0; S.rope_delta = 0; S.epoch++;
    S.spec_n = 0; S.spec_tree = false; S.spec_ssm.clear(); S.spec_conv.clear(); S.spec_trace.clear();
    for (auto& v : S.ssm) std::fill(v.begin(), v.end(), 0.f);
    for (auto& v : S.conv) std::fill(v.begin(), v.end(), 0.f);
    S.dev = false;                     // host copy (zero) authoritative; uploaded at the next GPU forward
    g_pages_trim(S, 0);                // R1: a paged state gives its pages back
    if (S.g) {                         // device copy exists: zero it in place (no 157 MB upload at the next pass)
        GState& g = *S.g; CudaApi& a = g.api; side_join(*g.G); a.cuStreamSynchronize(g.G->s_comp);
        const size_t ssw = S.ssm.empty() ? 0 : S.ssm.size() * S.ssm[0].size(), cvw = S.conv.empty() ? 0 : S.conv.size() * S.conv[0].size();
        bool ok = true;
        for (int b = 0; b < 2; b++) ok = ok && a.cuMemsetD32(g.ssm[b], 0, ssw) == 0 && a.cuMemsetD32(g.conv[b], 0, cvw) == 0;
        if (ok) { std::fill(g.cur.begin(), g.cur.end(), (uint8_t)0); S.dev = true; }
    }
}
FM_API int fm_state_pos(void* sp) { return ((State*)sp)->pos; }
FM_API int fm_state_copy(void* dst, void* src) {        // dst must have the same max_ctx
    State& D = *(State*)dst; State& S = *(State*)src;
    if (D.max_ctx != S.max_ctx) { set_err("state size mismatch"); return -1; }
    if (S.spec_n) { set_err("source state has a pending speculative verification"); return -1; }
    D.epoch++;
    D.spec_n = 0; D.spec_tree = false; D.spec_ssm.clear(); D.spec_conv.clear(); D.spec_trace.clear();
    if (S.dev && S.g && D.g && D.g->max_ctx == S.g->max_ctx && (S.g->pool || D.g->pool)) {     // R1: device -> device, paged side(s)
        GState& gs = *S.g; GState& gd = *D.g; CudaApi& a = gs.api; Model* mdp = nullptr; (void)mdp;
        const size_t per = S.kc.empty() ? 0 : S.kc[0].size() / S.max_ctx, rows = (size_t)std::max(S.pos, S.mtp_pos);
        const size_t ssb = (size_t)S.ssm.size() * (S.ssm.empty() ? 0 : S.ssm[0].size()) * 4, cvb = (size_t)S.conv.size() * (S.conv.empty() ? 0 : S.conv[0].size()) * 4;
        side_join(*gs.G); a.cuStreamSynchronize(gs.G->s_comp);
        if (gd.pool) {                                               // destination pages for the source rows
            const int need = (int)((rows + gd.pool->P - 1) >> gd.pool->psh);
            while ((int)gd.pages.size() > need) { gd.pool->free.push_back(gd.pages.back()); gd.pages.pop_back(); }
            if (need - (int)gd.pages.size() > (int)gd.pool->free.size()) { set_err("KV pool full (state copy)"); return -1; }
            const int have = (int)gd.pages.size();
            for (int j = have; j < need; j++) { gd.pages.push_back(gd.pool->free.back()); gd.pool->free.pop_back(); }
            if (need > have && a.cuMemcpyHtoD(gd.pt + (CUdeviceptr)((size_t)have * 4), gd.pages.data() + have, (size_t)(need - have) * 4) != 0) { set_err("page table upload"); return -1; }
        }
        auto addr = [&](const GState& g, const State& X, CUdeviceptr base, size_t l, size_t r) -> CUdeviceptr {   // row r of slot l
            const size_t kve = g.pool ? ((size_t)g.pool->npages << g.pool->psh) * per : (size_t)X.max_ctx * per;
            const size_t row = g.pool ? (((size_t)g.pages[r >> g.pool->psh] << g.pool->psh) | (r & (size_t)(g.pool->P - 1))) : r;
            return base + (CUdeviceptr)((l * kve + row * per) * 2);
        };
        bool ok = true;
        for (size_t l = 0; l < S.kc.size() && ok; l++)
            for (size_t r = 0; r < rows && ok;) {
                const size_t m = std::min(rows - r, (size_t)256 - (r & 255));          // never crosses a page of either side
                ok = a.cuMemcpyDtoD(addr(gd, D, gd.kc, l, r), addr(gs, S, gs.kc, l, r), m * per * 2) == 0
                  && a.cuMemcpyDtoD(addr(gd, D, gd.vc, l, r), addr(gs, S, gs.vc, l, r), m * per * 2) == 0;
                r += m;
            }
        ok = ok && a.cuMemcpyDtoD(gd.ssm[0], gs.ssm[0], ssb) == 0 && a.cuMemcpyDtoD(gd.ssm[1], gs.ssm[1], ssb) == 0
                && a.cuMemcpyDtoD(gd.conv[0], gs.conv[0], cvb) == 0 && a.cuMemcpyDtoD(gd.conv[1], gs.conv[1], cvb) == 0;
        if (!ok) { set_err("state copy (paged)"); return -1; }
        gd.cur = gs.cur; D.dev = true; D.pos = S.pos; D.mtp_pos = S.mtp_pos; D.rope_delta = S.rope_delta;
        return 0;
    }
    if (S.dev && S.g && D.g && D.g->max_ctx == S.g->max_ctx) {      // device -> device (both on the GPU)
        GState& gs = *S.g; GState& gd = *D.g; CudaApi& a = gs.api;
        const size_t kvb = (size_t)gs.slots * gs.max_ctx * (D.kc.empty() ? 0 : D.kc[0].size() / D.max_ctx) * 2;
        const size_t ssb = (size_t)S.ssm.size() * (S.ssm.empty() ? 0 : S.ssm[0].size()) * 4, cvb = (size_t)S.conv.size() * (S.conv.empty() ? 0 : S.conv[0].size()) * 4;
        side_join(*gs.G); a.cuStreamSynchronize(gs.G->s_comp);
        // whole buffers (simple and exact): KV, both GDN buffers and the current indices
        if (gs.G->check(a.cuMemcpyDtoD(gd.kc, gs.kc, kvb), "state copy") && gs.G->check(a.cuMemcpyDtoD(gd.vc, gs.vc, kvb), "state copy")
            && gs.G->check(a.cuMemcpyDtoD(gd.ssm[0], gs.ssm[0], ssb), "state copy") && gs.G->check(a.cuMemcpyDtoD(gd.ssm[1], gs.ssm[1], ssb), "state copy")
            && gs.G->check(a.cuMemcpyDtoD(gd.conv[0], gs.conv[0], cvb), "state copy") && gs.G->check(a.cuMemcpyDtoD(gd.conv[1], gs.conv[1], cvb), "state copy")) {
            gd.cur = gs.cur; D.dev = true;
            D.pos = S.pos; D.mtp_pos = S.mtp_pos; D.rope_delta = S.rope_delta;
            return 0;
        }
        set_err(gs.G->err); return -1;
    }
    if (S.dev) {                       // GPU source, host destination: download the source into the destination's host copy
        GState& gs = *S.g; CudaApi& a = gs.api; side_join(*gs.G); a.cuStreamSynchronize(gs.G->s_comp);
        const size_t per = S.kc.empty() ? 0 : S.kc[0].size() / S.max_ctx, n = (size_t)std::max(S.pos, S.mtp_pos) * per, kve = (size_t)gs.max_ctx * per;
        if (gs.pool) {                 // R1: paged source, row chunks through its page table
            const size_t rows = n / std::max<size_t>(per, 1), pk = ((size_t)gs.pool->npages << gs.pool->psh) * per;
            for (size_t l = 0; l < S.kc.size(); l++)
                for (size_t r = 0; r < rows;) {
                    const size_t m = std::min(rows - r, (size_t)gs.pool->P - (r & (size_t)(gs.pool->P - 1)));
                    const size_t row = ((size_t)gs.pages[r >> gs.pool->psh] << gs.pool->psh) | (r & (size_t)(gs.pool->P - 1));
                    a.cuMemcpyDtoH(D.kc[l].data() + r * per, gs.kc + (l * pk + row * per) * 2, m * per * 2);
                    a.cuMemcpyDtoH(D.vc[l].data() + r * per, gs.vc + (l * pk + row * per) * 2, m * per * 2);
                    r += m;
                }
        } else
        for (size_t l = 0; l < S.kc.size(); l++) { if (n) { a.cuMemcpyDtoH(D.kc[l].data(), gs.kc + l * kve * 2, n * 2); a.cuMemcpyDtoH(D.vc[l].data(), gs.vc + l * kve * 2, n * 2); } }
        for (size_t s = 0; s < S.ssm.size(); s++) {
            a.cuMemcpyDtoH(D.ssm[s].data(), gs.ssm[gs.cur[s]] + s * S.ssm[s].size() * 4, S.ssm[s].size() * 4);
            a.cuMemcpyDtoH(D.conv[s].data(), gs.conv[gs.cur[s]] + s * S.conv[s].size() * 4, S.conv[s].size() * 4);
        }
        D.pos = S.pos; D.mtp_pos = S.mtp_pos; D.rope_delta = S.rope_delta; D.dev = false;
        return 0;
    }
    D.dev = false;
    D.pos = S.pos; D.mtp_pos = S.mtp_pos; D.rope_delta = S.rope_delta; D.ssm = S.ssm; D.conv = S.conv;
    for (size_t l = 0; l < S.kc.size(); l++) {
        size_t n = (size_t)S.pos * (S.kc[l].size() / S.max_ctx);
        memcpy(D.kc[l].data(), S.kc[l].data(), n * 2); memcpy(D.vc[l].data(), S.vc[l].data(), n * 2);
    }
    return 0;
}
FM_API double fm_state_bytes(void* sp) {
    State& S = *(State*)sp; double b = 0;
    for (auto& v : S.kc) b += v.size() * 2.0; for (auto& v : S.vc) b += v.size() * 2.0;
    for (auto& v : S.ssm) b += v.size() * 4.0; for (auto& v : S.conv) b += v.size() * 4.0; return b;
}
// read GDN recurrent state / conv state / KV of one layer (tests)
FM_API int fm_state_read(void* sp, int kind, int slot, float* out, int64_t n) {
    State& S = *(State*)sp;
    if (S.dev && S.g) {                // device copy authoritative: read it directly
        GState& g = *S.g; CudaApi& a = g.api; a.cuStreamSynchronize(g.G->s_comp);
        if (kind == 0) { if ((int64_t)S.ssm.at(slot).size() != n) return -1; return a.cuMemcpyDtoH(out, g.ssm[g.cur[slot]] + (size_t)slot * n * 4, n * 4) == 0 ? 0 : -1; }
        if (kind == 1) { if ((int64_t)S.conv.at(slot).size() != n) return -1; return a.cuMemcpyDtoH(out, g.conv[g.cur[slot]] + (size_t)slot * n * 4, n * 4) == 0 ? 0 : -1; }
        const size_t kve = S.kc.at(slot).size(); const int64_t m = std::min<int64_t>(n, (int64_t)kve);
        if (g.pool) { set_err("fm_state_read: KV of a paged state (use the host copy)"); return -1; }
        std::vector<uint16_t> tmp((size_t)m);
        if (a.cuMemcpyDtoH(tmp.data(), (kind == 2 ? g.kc : g.vc) + (size_t)slot * kve * 2, (size_t)m * 2) != 0) return -1;
        for (int64_t i = 0; i < m; i++) out[i] = bf16tof(tmp[(size_t)i]);
        return 0;
    }
    if (kind == 0) { auto& v = S.ssm.at(slot); if ((int64_t)v.size() != n) return -1; memcpy(out, v.data(), n * 4); }
    else if (kind == 1) { auto& v = S.conv.at(slot); if ((int64_t)v.size() != n) return -1; memcpy(out, v.data(), n * 4); }
    else { auto& v = kind == 2 ? S.kc.at(slot) : S.vc.at(slot); int64_t m = std::min<int64_t>(n, (int64_t)v.size()); for (int64_t i = 0; i < m; i++) out[i] = bf16tof(v[i]); }
    return 0;
}

// ---- forward
// tokens [n] appended at the state's position. logits: if all_logits, [n * vocab] else [vocab] for the last token
// (may be null: no LM head). hidden_dump (may be null): [(n_layers + 1) * n * hidden] residual stream after the
// embedding and after each layer. Transactional: on cancel/error the state is restored. Returns 0, -2 cancelled, <0 error.
static int forward_impl(Model& md, State& S, const int32_t* tokens, int n, float* logits, int all_logits, float* hidden_dump, int chunk, bool spec, float* final_hidden = nullptr);

FM_API int fm_forward(void* mp, void* sp, const int32_t* tokens, int n, float* logits, int all_logits, float* hidden_dump, int chunk) {
    State& S = *(State*)sp;
    if (S.spec_n) { set_err("a speculative verification is pending: call fm_spec_commit first"); return -1; }
    return forward_impl(*(Model*)mp, S, tokens, n, logits, all_logits, hidden_dump, chunk, false);
}

// Speculative verification: process n <= 8 tokens in ONE pass (weights decoded once), logits for every position
// [n * vocab], bit-identical to n token-by-token forwards (same per-token arithmetic and accumulation order).
// The state then holds all n tokens provisionally; fm_spec_commit(r) keeps the first r (1 <= r <= n): the GDN/conv
// state is restored and the recurrence replayed for r tokens from the recorded layer inputs (no weight decoding,
// no numerical inversion); KV entries beyond r become scratch.
FM_API int fm_forward_spec(void* mp, void* sp, const int32_t* tokens, int n, float* logits) {
    State& S = *(State*)sp;
    if (S.spec_n) { set_err("a speculative verification is already pending"); return -1; }
    if (n < 1 || n > SPEC_MAX) { set_err("speculative verification supports 1..16 tokens"); return -1; }
    return forward_impl(*(Model*)mp, S, tokens, n, logits, 1, nullptr, n, true);
}

// ---- vision tower
static void layernorm_bf16(const float* x, const std::vector<float>& w, const std::vector<float>& b, float* y, int n) {   // nn.LayerNorm(eps 1e-6)
    float mu = 0.f; for (int i = 0; i < n; i++) mu += x[i]; mu /= (float)n;
    float var = 0.f; for (int i = 0; i < n; i++) { float d = x[i] - mu; var += d * d; } var /= (float)n;
    const float r = 1.0f / sqrtf(var + 1e-6f);
    for (int i = 0; i < n; i++) y[i] = bf16r((x[i] - mu) * r * w[i] + b[i]);
}
static inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
static inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }
static float torch_linspace(float a, float b, int steps, int i) {     // torch.linspace (float32), symmetric evaluation
    if (steps == 1) return a;
    const float step = (b - a) / (float)(steps - 1);
    return i < steps / 2 ? a + step * (float)i : b - step * (float)(steps - 1 - i);
}
// patches [N x (C*T*P*P)] (normalised pixels, bf16 values), grids [nimg x 3] (t, h, w in patches), heads.
// out [N/4 x hidden_text]: merged visual tokens (bf16 values), in the processor's patch order (t, h/2, w/2, 2, 2).
static int g_vision_debug_blocks = -1;   // tests: >= 0 -> return the residual stream (N x hidden_vision) after that many blocks
FM_API void fm_set_vision_debug(int nblocks) { g_vision_debug_blocks = nblocks; }
FM_API int fm_vision_forward(void* mp, const float* patches, int N, const int32_t* grids, int nimg, int heads, float* out) {
    Model& md = *(Model*)mp;
    if (!md.has_vision) { set_err("the package has no vision tower"); return -1; }
    const int Hv = (int)md.v_patch->m, Pin = (int)md.v_patch->n, I = (int)md.v_blocks[0].fc1->m, hd = Hv / heads;
    if (Hv % heads || hd % 8 || hd > 128) { set_err("unsupported vision head size"); return -1; }
    int tot = 0; for (int g = 0; g < nimg; g++) { int t = grids[3 * g], h = grids[3 * g + 1], w = grids[3 * g + 2]; if (h % 2 || w % 2 || t < 1) { set_err("bad vision grid"); return -1; } tot += t * h * w; }
    if (tot != N) { set_err("patch count does not match the grids"); return -1; }
    // positions of each patch (row, col) in processor order and its image segment
    std::vector<int> prow(N), pcol(N), seg_start(nimg + 1, 0);
    { int k = 0; for (int g = 0; g < nimg; g++) { int t = grids[3 * g], h = grids[3 * g + 1], w = grids[3 * g + 2]; seg_start[g] = k;
        for (int ti = 0; ti < t; ti++) for (int bh = 0; bh < h / 2; bh++) for (int bw = 0; bw < w / 2; bw++) for (int ih = 0; ih < 2; ih++) for (int iw = 0; iw < 2; iw++) { prow[k] = bh * 2 + ih; pcol[k] = bw * 2 + iw; k++; } }
      seg_start[nimg] = N; }
    // patch embedding (Conv3d == linear over the flattened patch) + bias
    std::vector<float> X((size_t)N * Hv), Xn((size_t)N * Hv), QKV((size_t)N * 3 * Hv), A((size_t)N * Hv), O((size_t)N * Hv), F1((size_t)N * I);
    { LinJob j{ md.v_patch, patches, Pin, X.data(), Hv, md.v_patch_b.data() }; run_linears(md, &j, 1, N); }
    // learned position embedding, bilinear interpolation of the sqrt(P) x sqrt(P) grid (align_corners), in fp32
    {
        const FE8& E = *md.v_pos; const int G = (int)std::lround(std::sqrt((double)E.m));
        std::vector<float> pe((size_t)E.m * Hv); std::vector<int32_t> u(E.n);
        for (uint32_t p = 0; p < E.npages(); p++) { Dec d = E.dec_at_page(p); for (uint32_t r = E.page_r0(p); r < E.page_r1(p); r++) { E.decode_row(&d, u.data()); E.canon_row(u.data(), r, pe.data() + (size_t)r * Hv); } }
        for (int g = 0; g < nimg; g++) {
            const int h = grids[3 * g + 1], w = grids[3 * g + 2];
            for (int k = seg_start[g]; k < seg_start[g + 1]; k++) {
                const float fh = torch_linspace(0.f, (float)(G - 1), h, prow[k]), fw = torch_linspace(0.f, (float)(G - 1), w, pcol[k]);
                const int h0 = (int)fh, w0 = (int)fw, h1 = std::min(h0 + 1, G - 1), w1 = std::min(w0 + 1, G - 1);
                const float dh = fh - (float)h0, dw = fw - (float)w0;
                const float wt[4] = { (1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw };
                const int id[4] = { h0 * G + w0, h0 * G + w1, h1 * G + w0, h1 * G + w1 };
                float* x = X.data() + (size_t)k * Hv;
                for (int c = 0; c < Hv; c++) {
                    float s = 0.f; for (int q = 0; q < 4; q++) s += pe[(size_t)id[q] * Hv + c] * wt[q];
                    x[c] = bf16r(x[c] + bf16r(s));
                }
            }
        }
    }
    // axial 2D rotary embedding (fp32): first half of each head = row angles, second half = column angles, duplicated
    const int nf = hd / 4;                     // 18 frequencies per axis for head_dim 72
    std::vector<float> inv(nf); for (int i = 0; i < nf; i++) inv[i] = 1.0f / powf(10000.0f, (float)(2 * i) / (float)(hd / 2));
    std::vector<float> rc((size_t)N * hd), rs((size_t)N * hd);
    for (int k = 0; k < N; k++)
        for (int i = 0; i < hd; i++) {
            int j = i % (hd / 2); float a = j < nf ? (float)prow[k] * inv[j] : (float)pcol[k] * inv[j - nf];
            rc[(size_t)k * hd + i] = cosf(a); rs[(size_t)k * hd + i] = sinf(a);
        }
    const float scale = 1.0f / sqrtf((float)hd);
    int nb_done = 0;
    for (auto& B : md.v_blocks) {
        if (g_vision_debug_blocks >= 0 && nb_done == g_vision_debug_blocks) break;
        nb_done++;
        for (int k = 0; k < N; k++) layernorm_bf16(X.data() + (size_t)k * Hv, B.n1w, B.n1b, Xn.data() + (size_t)k * Hv, Hv);
        { LinJob j{ B.qkv, Xn.data(), Hv, QKV.data(), 3 * Hv, B.qkv_b.data() }; run_linears(md, &j, 1, N); }
        // rotary on q and k (fp32 then bf16), layout per patch: [q (heads x hd) | k | v]
        md.pool->run(N, [&](int k, int) {
            float* row = QKV.data() + (size_t)k * 3 * Hv;
            for (int part = 0; part < 2; part++)
                for (int h = 0; h < heads; h++) {
                    float* x = row + (size_t)part * Hv + (size_t)h * hd; float tmp[128];
                    for (int i = 0; i < hd; i++) { float rot = i < hd / 2 ? -x[i + hd / 2] : x[i - hd / 2]; tmp[i] = x[i] * rc[(size_t)k * hd + i] + rot * rs[(size_t)k * hd + i]; }
                    for (int i = 0; i < hd; i++) x[i] = bf16r(tmp[i]);
                }
        });
        // bidirectional attention inside each image
        md.pool->run(N * heads, [&](int job, int) {
            const int k = job / heads, h = job % heads;
            int g = 0; while (k >= seg_start[g + 1]) g++;
            const int s0 = seg_start[g], s1 = seg_start[g + 1];
            const float* q = QKV.data() + (size_t)k * 3 * Hv + (size_t)h * hd;
            std::vector<float> sc(s1 - s0); float mx = -INFINITY;
            for (int p = s0; p < s1; p++) { float s = dot_f32(q, QKV.data() + (size_t)p * 3 * Hv + Hv + (size_t)h * hd, hd) * scale; sc[p - s0] = s; if (s > mx) mx = s; }
            float den = 0.f; for (auto& s : sc) { s = expf(s - mx); den += s; }
            float acc[128] = { 0 };
            for (int p = s0; p < s1; p++) { const float pr = sc[p - s0] / den; const float* v = QKV.data() + (size_t)p * 3 * Hv + 2 * Hv + (size_t)h * hd; for (int i = 0; i < hd; i++) acc[i] += pr * v[i]; }
            float* o = A.data() + (size_t)k * Hv + (size_t)h * hd;
            for (int i = 0; i < hd; i++) o[i] = bf16r(acc[i]);
        });
        { LinJob j{ B.proj, A.data(), Hv, O.data(), Hv, B.proj_b.data() }; run_linears(md, &j, 1, N); }
        for (size_t i = 0; i < (size_t)N * Hv; i++) X[i] = bf16r(X[i] + O[i]);
        for (int k = 0; k < N; k++) layernorm_bf16(X.data() + (size_t)k * Hv, B.n2w, B.n2b, Xn.data() + (size_t)k * Hv, Hv);
        { LinJob j{ B.fc1, Xn.data(), Hv, F1.data(), I, B.fc1_b.data() }; run_linears(md, &j, 1, N); }
        for (size_t i = 0; i < (size_t)N * I; i++) F1[i] = bf16r(gelu_tanh(F1[i]));
        { LinJob j{ B.fc2, F1.data(), I, O.data(), Hv, B.fc2_b.data() }; run_linears(md, &j, 1, N); }
        for (size_t i = 0; i < (size_t)N * Hv; i++) X[i] = bf16r(X[i] + O[i]);
        if (md.cancel.load()) { md.cancel.store(0); set_err("cancelled"); return -2; }
    }
    if (g_vision_debug_blocks >= 0) { memcpy(out, X.data(), sizeof(float) * (size_t)N * Hv); return 1; }
    // merger: LayerNorm per patch, groups of 4 consecutive patches (one 2x2 block) -> fc1 -> GELU(erf) -> fc2
    for (int k = 0; k < N; k++) layernorm_bf16(X.data() + (size_t)k * Hv, md.v_mnw, md.v_mnb, Xn.data() + (size_t)k * Hv, Hv);
    const int M4 = N / 4;
    std::vector<float> Mh((size_t)M4 * 4 * Hv);
    { LinJob j{ md.v_mfc1, Xn.data(), 4 * Hv, Mh.data(), 4 * Hv, md.v_mfc1_b.data() }; run_linears(md, &j, 1, M4); }
    for (auto& v : Mh) v = bf16r(gelu_erf(v));
    { LinJob j{ md.v_mfc2, Mh.data(), 4 * Hv, out, md.cfg.hidden, md.v_mfc2_b.data() }; run_linears(md, &j, 1, M4); }
    return 0;
}
FM_API int fm_has_vision(void* mp) { return ((Model*)mp)->has_vision ? 1 : 0; }

// multimodal forward: embeds (n x hidden) replace the token embedding where emb_mask[t] != 0; pos3 (n x 3: t, h, w) are
// the mRoPE positions of the tokens (null: position = index + rope_delta for the three axes)
FM_API int fm_forward_mm(void* mp, void* sp, const int32_t* tokens, int n, const float* embeds, const uint8_t* emb_mask, const int32_t* pos3,
                         float* logits, int all_logits, int chunk, float* final_hidden) {
    State& S = *(State*)sp; Model& md = *(Model*)mp;
    if (S.spec_n) { set_err("a speculative verification is pending: call fm_spec_commit first"); return -1; }
    md.mm_embeds = embeds; md.mm_mask = emb_mask; md.mm_pos3 = pos3;
    int rc = forward_impl(md, S, tokens, n, logits, all_logits, nullptr, chunk, false, final_hidden);
    md.mm_embeds = nullptr; md.mm_mask = nullptr; md.mm_pos3 = nullptr;
    return rc;
}
FM_API void fm_state_set_rope_delta(void* sp, int d) { ((State*)sp)->rope_delta = d; }
FM_API int fm_state_rope_delta(void* sp) { return ((State*)sp)->rope_delta; }

FM_API int fm_forward2(void* mp, void* sp, const int32_t* tokens, int n, float* logits, int all_logits, float* hidden_dump, int chunk, float* final_hidden) {
    State& S = *(State*)sp;
    if (S.spec_n) { set_err("a speculative verification is pending: call fm_spec_commit first"); return -1; }
    return forward_impl(*(Model*)mp, S, tokens, n, logits, all_logits, hidden_dump, chunk, false, final_hidden);
}
FM_API int fm_forward_spec2(void* mp, void* sp, const int32_t* tokens, int n, float* logits, float* final_hidden) {
    State& S = *(State*)sp;
    if (S.spec_n) { set_err("a speculative verification is already pending"); return -1; }
    if (n < 1 || n > SPEC_MAX) { set_err("speculative verification supports 1..16 tokens"); return -1; }
    return forward_impl(*(Model*)mp, S, tokens, n, logits, 1, nullptr, n, true, final_hidden);
}

// MTP block over n positions p = mtp_pos .. mtp_pos + n - 1: inputs = the token that FOLLOWS position p (x_{p+1}) and the
// target's post-norm hidden state h_p; returns the logits of the last position (draft for x_{p+2}) if logits != null.
// The MTP layer has its own KV slot (positions aligned with the target positions). Arithmetic: same BF16 boundaries as
// the text layers; RMSNorms (1 + w) like the rest of the checkpoint.
// hidden_last (may be null): post-mtp_norm hidden state of the last position = the LM-head input of the draft; it is
// also the hidden input of the next MTP step when drafts are chained (same convention as the target's h_p)
FM_API int fm_mtp_forward2(void* mp, void* sp, const int32_t* next_tokens, const float* hidden, int n, float* logits_last, float* hidden_last) {
    Model& md = *(Model*)mp; State& S = *(State*)sp; const fm_config& c = md.cfg;
    if (!md.has_mtp) { set_err("the package has no MTP block"); return -1; }
    if (n <= 0) return 0;
    if (S.mtp_pos + n > S.max_ctx) { set_err("MTP context full"); return -1; }
    for (int i = 0; i < n; i++) if (next_tokens[i] < 0 || next_tokens[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    PScope ps_mtp(&md.prof.t[P_MTP]);
    if (graph_ready(md)) { int rc = mtp_forward_gpu(md, S, next_tokens, hidden, n, logits_last, hidden_last); return rc; }
    if (S.dev && !gstate_download(md, S)) return -1;
    const int H = c.hidden;
    std::vector<float> E((size_t)n * H), cat((size_t)n * 2 * H), X((size_t)n * H), Xn((size_t)n * H), O((size_t)n * H), b1, b2, b3, b4;
    embed_rows(md, next_tokens, n, E.data());
    for (int t = 0; t < n; t++) {
        rmsnorm_1p(E.data() + (size_t)t * H, md.mtp_pre_emb.data(), cat.data() + (size_t)t * 2 * H, H, c.eps);
        rmsnorm_1p(hidden + (size_t)t * H, md.mtp_pre_hid.data(), cat.data() + (size_t)t * 2 * H + H, H, c.eps);
    }
    LinJob jf{ md.mtp_fc, cat.data(), 2 * H, X.data(), H };
    run_linears(md, &jf, 1, n);
    Layer& L = md.mtp_layer;
    const int save = S.pos; S.pos = S.mtp_pos;
    for (int t = 0; t < n; t++) rmsnorm_1p(X.data() + (size_t)t * H, L.in_ln.data(), Xn.data() + (size_t)t * H, H, c.eps);
    attn_layer(md, L, S, Xn.data(), n, O.data(), b1, b2, b3, b4);
    for (size_t i = 0; i < (size_t)n * H; i++) X[i] = bf16r(X[i] + O[i]);
    for (int t = 0; t < n; t++) rmsnorm_1p(X.data() + (size_t)t * H, L.post_ln.data(), Xn.data() + (size_t)t * H, H, c.eps);
    mlp_block(md, L, Xn.data(), n, O.data(), b1, b2);
    for (size_t i = 0; i < (size_t)n * H; i++) X[i] = bf16r(X[i] + O[i]);
    S.pos = save; S.mtp_pos += n;
    if (logits_last || hidden_last) {
        rmsnorm_1p(X.data() + (size_t)(n - 1) * H, md.mtp_norm.data(), Xn.data(), H, c.eps);
        if (hidden_last) memcpy(hidden_last, Xn.data(), 4 * (size_t)H);
        if (logits_last) { LinJob jh{ md.head, Xn.data(), H, logits_last, c.vocab }; run_linears(md, &jh, 1, 1); }
    }
    return 0;
}
FM_API int fm_mtp_forward(void* mp, void* sp, const int32_t* next_tokens, const float* hidden, int n, float* logits_last) {
    return fm_mtp_forward2(mp, sp, next_tokens, hidden, n, logits_last, nullptr);
}
// R0 v3 draft lm_head (MTP drafts only): build from the verified FV2 lm_head (ids == null: full vocabulary), query, free
FM_API int64_t fm_draft_head_build(void* mp, const int32_t* ids, int nids) { return draft_head_build(*(Model*)mp, ids, nids); }
FM_API int fm_draft_head_rows(void* mp) { Model& md = *(Model*)mp; return md.dh ? md.dh->rows : 0; }
FM_API int fm_draft_head_ids(void* mp, int32_t* out) {       // row -> token id (identity when built for the full vocabulary)
    Model& md = *(Model*)mp; if (!md.dh) return 0;
    for (int r = 0; r < md.dh->rows; r++) out[r] = md.dh->identity ? r : md.dh->ids[r];
    return md.dh->rows;
}
FM_API int64_t fm_draft_head_bytes(void* mp) { Model& md = *(Model*)mp; return md.dh ? (int64_t)md.dh->bytes : 0; }
FM_API void fm_draft_head_free(void* mp) { draft_head_free(*(Model*)mp); }
// as fm_mtp_forward2, but the logits of the last position come from the draft lm_head (rows = fm_draft_head_rows)
FM_API int fm_mtp_forward_draft(void* mp, void* sp, const int32_t* next_tokens, const float* hidden, int n, float* logits_rows, float* hidden_last) {
    Model& md = *(Model*)mp; State& S = *(State*)sp; const fm_config& c = md.cfg;
    if (!md.has_mtp) { set_err("the package has no MTP block"); return -1; }
    if (!md.dh) { set_err("no draft lm_head (fm_draft_head_build)"); return -1; }
    if (!graph_ready(md)) { set_err("the draft lm_head needs the GPU graph (modes gpu / stream)"); return -1; }
    if (n <= 0) return 0;
    if (S.mtp_pos + n > S.max_ctx) { set_err("MTP context full"); return -1; }
    for (int i = 0; i < n; i++) if (next_tokens[i] < 0 || next_tokens[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    PScope ps_mtp(&md.prof.t[P_MTP]);
    return mtp_forward_gpu(md, S, next_tokens, hidden, n, logits_rows, hidden_last, true);
}
FM_API int fm_has_mtp(void* mp) { return ((Model*)mp)->has_mtp ? 1 : 0; }
FM_API int fm_state_mtp_pos(void* sp) { return ((State*)sp)->mtp_pos; }
FM_API void fm_state_set_mtp_pos(void* sp, int p) { ((State*)sp)->mtp_pos = p; }

// R0 v3 draft tree: verification of n <= 8 nodes (tokens[i], parent[i]; parent[0] = -1, parent[i] < i) in one pass,
// GPU graph only. logits [n][vocab], final_hidden [n][hidden] (may be null). Commit with fm_spec_commit_path.
FM_API int fm_forward_tree(void* mp, void* sp, const int32_t* tokens, const int32_t* parent, int n, float* logits, float* final_hidden) {
    Model& md = *(Model*)mp; State& S = *(State*)sp; const fm_config& c = md.cfg;
    if (S.spec_n) { set_err("a speculative verification is already pending"); return -1; }
    if (!graph_ready(md)) { set_err("draft trees need the GPU graph (modes gpu / stream)"); return -1; }
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    return forward_tree_gpu(md, S, tokens, parent, n, logits, final_hidden);
}
// keep the accepted root path of a pending tree: path[0..r) node indices (path[0] = 0, each the parent of the next)
FM_API int fm_spec_commit_path(void* mp, void* sp, const int32_t* path, int r) {
    Model& md = *(Model*)mp; State& S = *(State*)sp;
    if (!S.spec_n || !S.spec_tree) { set_err("no pending draft tree"); return -1; }
    if (r < 0 || r > S.spec_n) { set_err("bad commit length"); return -1; }
    if (r > 0 && path[0] != 0) { set_err("the committed path must start at the root"); return -1; }
    for (int k = 1; k < r; k++) if (path[k] <= path[k - 1] || path[k] >= S.spec_n) { set_err("bad tree path"); return -1; }
    return spec_commit_gpu(md, S, r, path);
}
// ---- R0 v3 / 3090 (A1, A3): the same passes, with the logit rows selected on the device instead of downloaded.
// sel_out: n rows (forward_spec / tree) or 1 row (MTP) of fm_sel_words() int32 words (layout: g_select in
// gpu_graph_kernels.inc). K: 1 = argmax (greedy), else the sampler's top-k (<= SEL_CAP / 2). GPU graph only. The logits
// themselves are bit-identical to the plain calls (same kernels, the head is only read by g_select).
FM_API int fm_sel_words() { return SEL_HDR + 2 * SEL_CAP; }
FM_API int fm_sel_cap() { return SEL_CAP; }
struct SelScope {                                     // sets md.sel_K / md.sel_out for one call
    Model& md; SelScope(Model& m, int K, int32_t* out) : md(m) { md.sel_K = K; md.sel_out = out; }
    ~SelScope() { md.sel_K = 0; md.sel_out = nullptr; }
};
static bool sel_args_ok(Model& md, int K, const int32_t* out) {
    if (!graph_ready(md)) { set_err("device selection needs the GPU graph (modes gpu / stream)"); return false; }
    if (K < 1 || K > SEL_CAP / 2 || !out) { set_err("bad selection arguments"); return false; }
    return true;
}
FM_API int fm_forward_spec_sel(void* mp, void* sp, const int32_t* tokens, int n, int K, int32_t* sel_out, float* final_hidden) {
    Model& md = *(Model*)mp; State& S = *(State*)sp;
    if (S.spec_n) { set_err("a speculative verification is already pending"); return -1; }
    if (n < 1 || n > SPEC_MAX) { set_err("speculative verification supports 1..16 tokens"); return -1; }
    if (!sel_args_ok(md, K, sel_out)) return -1;
    SelScope sc(md, K, sel_out);
    return forward_impl(md, S, tokens, n, nullptr, 1, nullptr, n, true, final_hidden);
}
FM_API int fm_forward_tree_sel(void* mp, void* sp, const int32_t* tokens, const int32_t* parent, int n, int K, int32_t* sel_out, float* final_hidden) {
    Model& md = *(Model*)mp; State& S = *(State*)sp; const fm_config& c = md.cfg;
    if (S.spec_n) { set_err("a speculative verification is already pending"); return -1; }
    if (!sel_args_ok(md, K, sel_out)) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    SelScope sc(md, K, sel_out);
    return forward_tree_gpu(md, S, tokens, parent, n, nullptr, final_hidden);
}
// hidden == null: chained step (n = 1), hidden input = the device output of the previous MTP step. draft != 0: draft lm_head.
FM_API int fm_mtp_forward_sel(void* mp, void* sp, const int32_t* next_tokens, const float* hidden, int n, int K, int32_t* sel_out, float* hidden_last, int draft) {
    Model& md = *(Model*)mp; State& S = *(State*)sp; const fm_config& c = md.cfg;
    if (!md.has_mtp) { set_err("the package has no MTP block"); return -1; }
    if (draft && !md.dh) { set_err("no draft lm_head (fm_draft_head_build)"); return -1; }
    if (!sel_args_ok(md, K, sel_out)) return -1;
    if (n <= 0) { set_err("MTP step without positions"); return -1; }
    if (S.mtp_pos + n > S.max_ctx) { set_err("MTP context full"); return -1; }
    for (int i = 0; i < n; i++) if (next_tokens[i] < 0 || next_tokens[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    PScope ps_mtp(&md.prof.t[P_MTP]);
    SelScope sc(md, K, sel_out);
    return mtp_forward_gpu(md, S, next_tokens, hidden, n, nullptr, hidden_last, draft != 0);
}
// full logit row `row` of the last head (verification row, or 0 for an MTP step) while no other head ran since (gen)
FM_API int fm_logits_fetch(void* mp, uint64_t gen, int row, float* out) {
    Model& md = *(Model*)mp;
    if (!graph_ready(md) || gen != md.head_gen || row < 0 || row >= md.log_rows) { set_err("logit row no longer available"); return -1; }
    GpuBackend& G = *md.gpu; GGraph& GG = *md.graph;
    if (GG.log_pruned && GG.prune_gen == md.head_gen) {      // session 8: pruned head -> recompute this exact row (FFMA head)
        if (GG.fh_seq != GG.prune_fh_seq) { set_err("logit row no longer available (pruned head, hidden states rewritten)"); return -1; }
        const int H = md.cfg.hidden;
        DJ jh{ md.head, GG.prune_x0 + (size_t)row * H * 4, H, GG.LOG + (size_t)row * md.log_n * 4, md.log_n };
        if (!glin(md, &jh, 1, 1) || !g_sync(md)) { set_err(G.err); return -1; }
    }
    if (!G.check(G.api.cuMemcpyDtoH(out, GG.LOG + (size_t)row * md.log_n * 4, (size_t)md.log_n * 4), "logits fetch")) { set_err(G.err); return -1; }
    G.d2h_bytes += (uint64_t)md.log_n * 4;
    return md.log_n;
}
FM_API uint64_t fm_head_gen(void* mp) { return ((Model*)mp)->head_gen; }
// A2: execution switches for A/B measurements in one process: graphs (CUDA graphs of the single-chunk passes, mode gpu)
// and single (single-chunk path with pinned staging); -1 = unchanged. -> graphs_on | single << 1 | graphs_available << 2
FM_API int fm_gpu_set_exec(void* mp, int graphs, int single) {
    Model& md = *(Model*)mp;
    if (single >= 0) md.single_mode = single;
    if (md.gpu && graphs >= 0) md.gpu->graphs_on = md.gpu->graphs_avail && graphs != 0;
    const bool so = md.single_mode >= 0 ? md.single_mode != 0 : getenv_single_ok();
    return (md.gpu && md.gpu->graphs_on ? 1 : 0) | (so ? 2 : 0) | (md.gpu && md.gpu->graphs_avail ? 4 : 0);
}
// session 7 switches (bit-identical; -1 = unchanged): fy = F1X4 kernel without I2F and up to 16 tokens per launch, fuse =
// segment reductions fused into SwiGLU / add + norm (single-chunk passes, mode gpu), cbatch = batched GDN replay at commit.
// fy / fuse are part of the CUDA graph key (each combination keeps its own captured graphs). -> fy | fuse << 1 | cbatch << 2
// (-1 without GPU)
FM_API int fm_gpu_set_s7(void* mp, int fy, int fuse, int cbatch) {
    Model& md = *(Model*)mp;
    if (!md.gpu || !md.gpu->ready) return -1;
    GpuBackend& G = *md.gpu;
    if (fy >= 0) G.use_fy = fy != 0;
    if (fuse >= 0) G.fuse = fuse != 0;
    if (cbatch >= 0) G.commit_batch = cbatch != 0;
    return (G.use_fy ? 1 : 0) | (G.fuse ? 2 : 0) | (G.commit_batch ? 4 : 0);
}
// session 8 (audit): attributes of any kernel entry by name -> out[0..3] = registers per thread, local (spill) bytes,
// static shared bytes, max threads per block (0 on success, -1 if the entry does not exist)
FM_API int fm_gpu_func_attr(void* mp, const char* name, int* out) {
    Model& md = *(Model*)mp; if (!md.gpu || !md.gpu->ready) return -1;
    CudaApi& a = md.gpu->api; CUfunction f = nullptr;
    if (a.cuModuleGetFunction(&f, md.gpu->mod, name) != 0 || !f) return -1;
    a.cuFuncGetAttribute(&out[0], 4, f); a.cuFuncGetAttribute(&out[1], 3, f); a.cuFuncGetAttribute(&out[2], 1, f); a.cuFuncGetAttribute(&out[3], 0, f);
    return 0;
}
// session 8 switches (bit-identical; -1 = unchanged): fw = F1X4 / FX8 kernels fw / fw8 (option 2), precapture = fixed
// attention grid for pre-captured graphs (option 1; fm_gpu_precapture captures), commit_async = commit on the side stream
// (option 4), mtp_graph = CUDA graph of an MTP step (option 5), prune = exact pruned verification head (option 3).
// -> fw | precapture << 1 | commit_async << 2 | mtp_graph << 3 | prune << 4 (-1 without GPU)
FM_API int fm_gpu_set_s8(void* mp, int fw, int precapture, int commit_async, int mtp_graph, int prune) {
    Model& md = *(Model*)mp;
    if (!md.gpu || !md.gpu->ready) return -1;
    GpuBackend& G = *md.gpu;
    if (fw >= 0) G.use_fw = fw != 0;
    if (precapture >= 0) G.fixed_grid = precapture != 0;
    if (commit_async >= 0) { if (!commit_async) side_join_sync(G); G.commit_async = commit_async != 0; }
    if (mtp_graph >= 0) G.mtp_graph = mtp_graph != 0;
    if (prune >= 0) G.prune = prune != 0;
    return (G.use_fw ? 1 : 0) | (G.fixed_grid ? 2 : 0) | (G.commit_async ? 4 : 0) | (G.mtp_graph ? 8 : 0) | (G.prune ? 16 : 0);
}
// session 8 (option 1): capture the verification graphs of state sp for selection K, 1..nmax tokens, linear (and tree)
// -> number of graphs newly captured (>= 0) or -1
FM_API int fm_gpu_precapture(void* mp, void* sp, int K, int nmax, int tree) {
    Model& md = *(Model*)mp; State& S = *(State*)sp;
    if (!md.gpu || !md.gpu->ready || !md.graph) { set_err("pre-capture needs the GPU graph"); return -1; }
    return gpu_precapture(md, S, K, nmax, tree != 0);
}
// session 8 counters: [0] pruned heads, [1] pruned heads that fell back to the exact head, [2] graph captures, [3] graph launches
FM_API void fm_gpu_s8_stats(void* mp, double* out) {
    Model& md = *(Model*)mp; GpuBackend* G = md.gpu;
    out[0] = G ? (double)G->n_prune : 0; out[1] = G ? (double)G->n_prune_fallback : 0;
    out[2] = G ? (double)G->n_graph_capture : 0; out[3] = G ? (double)G->n_graph_launch : 0;
}
FM_API void fm_embed_cache_stats(void* mp, double* out) { Model& md = *(Model*)mp; out[0] = (double)md.ehit; out[1] = (double)md.emiss; out[2] = (double)md.ecache.size(); }
FM_API int fm_spec_commit(void* mp, void* sp, int r) {
    Model& md = *(Model*)mp; State& S = *(State*)sp; const fm_config& c = md.cfg;
    if (!S.spec_n) { set_err("no pending speculative verification"); return -1; }
    if (S.spec_tree) { set_err("a draft tree is pending: commit it with fm_spec_commit_path"); return -1; }
    if (r < 0 || r > S.spec_n) { set_err("bad commit length"); return -1; }
    if (S.dev) return spec_commit_gpu(md, S, r);
    double t0 = now_s();
    if (r < S.spec_n) {
        const int conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
        S.ssm.swap(S.spec_ssm); S.conv.swap(S.spec_conv);           // back to the state before the pass
        std::vector<float> act((size_t)conv_dim), g(c.lin_nv), beta(c.lin_nv);
        for (auto& L : md.layers) {
            if (L.attn) continue;
            GdnTrace& tr = S.spec_trace[L.gdn_slot];
            float* conv = S.conv[L.gdn_slot].data(); float* ssm = S.ssm[L.gdn_slot].data();
            for (int t = 0; t < r; t++) {
                const float* x = tr.x.data() + (size_t)t * conv_dim;
                gdn_conv_act(L, c, conv, x, act.data());
                gdn_conv_push(c, conv, x);
                gdn_gates(L, c, tr.a.data() + (size_t)t * c.lin_nv, tr.b.data() + (size_t)t * c.lin_nv, g.data(), beta.data());
                md.pool->run(c.lin_nv, [&](int h, int) { gdn_head(c, ssm, act.data(), g.data(), beta.data(), h, nullptr); });
            }
        }
    }
    S.pos = S.spec_pos0 + r;
    S.spec_n = 0; S.spec_tree = false; S.spec_ssm.clear(); S.spec_conv.clear(); S.spec_trace.clear();
    md.t_other += now_s() - t0; md.prof.t[P_COMMIT] += now_s() - t0;
    return 0;
}

static int forward_impl(Model& md, State& S, const int32_t* tokens, int n, float* logits, int all_logits, float* hidden_dump, int chunk, bool spec, float* final_hidden) {
    const fm_config& c = md.cfg;
    if (n <= 0) return 0;
    if (S.pos + n > S.max_ctx) { set_err("context full: position " + std::to_string(S.pos) + " + " + std::to_string(n) + " tokens > max_ctx " + std::to_string(S.max_ctx) + " (no silent truncation)"); return -1; }
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c.vocab) { set_err("token id out of range"); return -1; }
    if (graph_ready(md)) return forward_gpu(md, S, tokens, n, logits, all_logits, hidden_dump, chunk, spec, final_hidden);
    if (S.dev && !gstate_download(md, S)) return -1;           // CPU graph on a state held by the GPU
    double t0 = now_s();
    PScope ps_fwd(&md.prof.t[P_FWD]);
    State* backup = nullptr;
    try {
        PScope ps(&md.prof.t[P_BACKUP]);
        backup = new State(); backup->max_ctx = S.max_ctx; backup->pos = S.pos; backup->ssm = S.ssm; backup->conv = S.conv;   // KV beyond pos is scratch
    } catch (...) { set_err("cannot allocate the transaction backup"); return -1; }
    if (chunk <= 0) chunk = 64;
    if (spec) { S.spec_trace.assign(md.n_gdn, GdnTrace()); S.spec_pos0 = S.pos; }
    const int H = c.hidden;
    std::vector<float> Hs, Xn, O, b1, b2, b3, b4, b5;
    int rc = 0;
    for (int c0 = 0; c0 < n && rc == 0; c0 += chunk) {
        const int T = std::min(chunk, n - c0);
        Hs.assign((size_t)T * H, 0.f); Xn.assign((size_t)T * H, 0.f); O.assign((size_t)T * H, 0.f);
        { PScope ps(&md.prof.t[P_EMBED]); embed_rows(md, tokens + c0, T, Hs.data()); }
        if (md.mm_embeds) for (int t = 0; t < T; t++) if (md.mm_mask[c0 + t]) memcpy(Hs.data() + (size_t)t * H, md.mm_embeds + (size_t)(c0 + t) * H, 4 * (size_t)H);
        md.cur_pos3 = md.mm_pos3 ? md.mm_pos3 + 3 * (size_t)c0 : nullptr;
        if (hidden_dump) for (int t = 0; t < T; t++) memcpy(hidden_dump + ((size_t)0 * n + c0 + t) * H, Hs.data() + (size_t)t * H, 4 * H);
        for (int li = 0; li < c.n_layers; li++) {
            if (md.cancel.load()) { rc = -2; break; }
            Layer& L = md.layers[li];
            { PScope ps(&md.prof.t[P_NORM]); for (int t = 0; t < T; t++) rmsnorm_1p(Hs.data() + (size_t)t * H, L.in_ln.data(), Xn.data() + (size_t)t * H, H, c.eps); }
            if (L.attn) attn_layer(md, L, S, Xn.data(), T, O.data(), b1, b2, b3, b4);
            else gdn_layer(md, L, S, Xn.data(), T, O.data(), b1, b2, b3, b4, b5, spec ? &S.spec_trace[L.gdn_slot] : nullptr);
            { PScope ps(&md.prof.t[P_NORM]);
              for (size_t i = 0; i < (size_t)T * H; i++) Hs[i] = bf16r(Hs[i] + O[i]);
              for (int t = 0; t < T; t++) rmsnorm_1p(Hs.data() + (size_t)t * H, L.post_ln.data(), Xn.data() + (size_t)t * H, H, c.eps); }
            mlp_block(md, L, Xn.data(), T, O.data(), b1, b2);
            { PScope ps(&md.prof.t[P_NORM]); for (size_t i = 0; i < (size_t)T * H; i++) Hs[i] = bf16r(Hs[i] + O[i]); }
            if (hidden_dump) for (int t = 0; t < T; t++) memcpy(hidden_dump + ((size_t)(li + 1) * n + c0 + t) * H, Hs.data() + (size_t)t * H, 4 * H);
        }
        if (rc) break;
        S.pos += T;
        if (final_hidden)       // post-final-norm hidden states of every position (input of the LM head and of the MTP block)
            for (int t = 0; t < T; t++) rmsnorm_1p(Hs.data() + (size_t)t * H, md.final_norm.data(), final_hidden + (size_t)(c0 + t) * H, H, c.eps);
        if (logits) {
            bool last_chunk = c0 + T >= n;
            if (all_logits || last_chunk) {
                int t_from = all_logits ? 0 : T - 1, cnt = T - t_from;
                for (int t = t_from; t < T; t++) rmsnorm_1p(Hs.data() + (size_t)t * H, md.final_norm.data(), Xn.data() + (size_t)(t - t_from) * H, H, c.eps);
                float* dst = all_logits ? logits + (size_t)c0 * c.vocab : logits;
                LinJob jh{ md.head, Xn.data(), H, dst, c.vocab };
                PScope ps(&md.prof.t[P_HEAD]);
                run_linears(md, &jh, 1, cnt);
                lp_apply_cpu(md, dst, cnt, c.vocab, all_logits ? c0 : 0);     // W2 (no-op unless armed)
            }
        }
    }
    if (rc) {
        S.pos = backup->pos; S.ssm.swap(backup->ssm); S.conv.swap(backup->conv); md.cancel.store(0); set_err("cancelled");
        if (spec) S.spec_trace.clear();
    } else if (spec) {
        S.spec_n = n; S.spec_ssm.swap(backup->ssm); S.spec_conv.swap(backup->conv);   // kept until fm_spec_commit
    }
    delete backup;
    md.cur_pos3 = nullptr;
    md.t_total += now_s() - t0; md.n_forward++; if (!rc) md.n_tokens += n;
    return rc;
}

// W4 (moteur final): F1 batch passes of several sequences (per-sequence state kernels, shared products)
#include "f1_batch.inc"

// Inkling 2 Mini (inkling2_loop) text graph: separate entry points fm_ink_*, the Qwen3.5 graph above is unchanged
#include "ink.inc"
#include "q4.inc"      // Qwen4-35B-A3B (Formic V2): configuration, layers, package loader (5 Dec 2026)
#include "ink_read_host.inc"   // block reading of Formic V1.5 (after q4.inc: cuBLAS loader)
#include "muse_cpu.inc"      // Formic Muse: a part of the matrices computed by the processor

// Phase B (Mac): Metal backend = the CudaApi table served by Metal (native/metal_backend.mm) + MSL translations of the
// kernel sources above (native/metal/msl_gen.inc). Compiled only on macOS with FORMIC_METAL (native/build_mac.sh).
#if defined(__APPLE__) && defined(FORMIC_METAL)
#include "metal/metal_api.inc"
#endif
