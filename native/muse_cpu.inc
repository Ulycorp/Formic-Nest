// Formic Muse on the processor: product of a part of a matrix in the FG format (V = 2 weights per window) with the tokens of a pass, for the matrices that do
// not fit on the card. Weights and inputs are taken as 12-bit integers (a scale per row or token and per group of 256 columns), added up in 32 bits, then in fp32.
// The workers stay awake for a moment after a product: the next one comes a few milliseconds later.
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#define FM_AVX __attribute__((target("avx2,fma,f16c")))
namespace musecpu {
// first bit, in the W words of a row, of window p of 13 bits: 4 lanes of 32 windows, the steps of kernels.py (plan); lane 0 starts on 5 bits of zeros
constexpr int first_bit(int W, int p) { const int tot = 32 * W - 8, k0 = tot / 128, n1 = tot - k0 * 128, i = (p & 31) + 1; return 8 + (p >> 5) * (tot / 4) - 13 + i * k0 + i * n1 / 128; }
template <int W, int P> FM_AVX static inline __attribute__((always_inline)) void look(const __m256i* r, const uint32_t* lut, __m256i* w) {
    constexpr int s = first_bit(W, P), k = s < 0 ? 0 : s >> 5, o = s < 0 ? s : s & 31; __m256i i;
    if constexpr (o <= 19) i = _mm256_srli_epi32(r[k], 19 - o); else i = _mm256_or_si256(_mm256_slli_epi32(r[k], o - 19), _mm256_srli_epi32(r[k + 1], 51 - o));
    if constexpr (o != 0) i = _mm256_and_si256(i, _mm256_set1_epi32(0x1fff));
    const __m128i a = _mm256_castsi256_si128(i), b = _mm256_extracti128_si256(i, 1); const uint64_t a0 = (uint64_t)_mm_cvtsi128_si64(a), a1 = (uint64_t)_mm_extract_epi64(a, 1), b0 = (uint64_t)_mm_cvtsi128_si64(b), b1 = (uint64_t)_mm_extract_epi64(b, 1);
    const __m128i x = _mm_unpacklo_epi64(_mm_insert_epi32(_mm_cvtsi32_si128((int)lut[(uint32_t)a0]), (int)lut[a0 >> 32], 1), _mm_insert_epi32(_mm_cvtsi32_si128((int)lut[(uint32_t)a1]), (int)lut[a1 >> 32], 1));
    const __m128i y = _mm_unpacklo_epi64(_mm_insert_epi32(_mm_cvtsi32_si128((int)lut[(uint32_t)b0]), (int)lut[b0 >> 32], 1), _mm_insert_epi32(_mm_cvtsi32_si128((int)lut[(uint32_t)b1]), (int)lut[b1 >> 32], 1));
    w[2 * P] = _mm256_inserti128_si256(_mm256_castsi128_si256(x), y, 1);
}
template <int W, int... P> FM_AVX static inline __attribute__((always_inline)) void look_all(const __m256i* r, const uint32_t* lut, __m256i* w, std::integer_sequence<int, P...>) { (look<W, P>(r, lut, w), ...); }
template <int W> FM_AVX static __attribute__((noinline)) void rows8(const uint32_t* d, const uint32_t* lut, __m256i* w) {          // 8 rows of a group -> 128 x 8 pairs of weights
    __m256i r[W + 1]; for (int k = 0; k < W; k++) r[k] = _mm256_load_si256((const __m256i*)(d + k * 32)); r[W] = _mm256_setzero_si256(); r[0] = _mm256_and_si256(r[0], _mm256_set1_epi32(0xffffff)); look_all<W>(r, lut, w, std::make_integer_sequence<int, 128>());
}
typedef void (*Rows8)(const uint32_t*, const uint32_t*, __m256i*);
static Rows8 reader(int W) { return W == 21 ? rows8<21> : W == 22 ? rows8<22> : W == 23 ? rows8<23> : W == 31 ? rows8<31> : W == 32 ? rows8<32> : nullptr; }
struct Job { const uint32_t* D; int units, ng, W; Rows8 rd; const int32_t* lut; float ls; const uint16_t* X; int T; float* Y; int ldy; };
struct Host {
    int n; int64_t spin_ns; std::vector<std::thread> th; std::atomic<uint64_t> gen{ 0 }; std::atomic<int> next{ 0 }, left{ 0 }, asleep{ 0 }; std::atomic<bool> stop{ false }; std::mutex mu; std::condition_variable cv;
    int phase = 0, count = 0; Job j{}; std::vector<int32_t> xq; std::vector<float> xs; float rs[256];
    Host(int n_, int us) : n(n_ < 1 ? 1 : n_), spin_ns((int64_t)us * 1000) { for (int i = 0; i < 256; i++) rs[i] = std::exp2((float)(i - 128) * 0.0625f); for (int i = 1; i < n; i++) th.emplace_back([this] { loop(); }); }
    ~Host() { stop = true; { std::lock_guard<std::mutex> l(mu); gen++; } cv.notify_all(); for (auto& t : th) t.join(); }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            auto t0 = std::chrono::steady_clock::now(); int k = 0;
            while (gen.load(std::memory_order_acquire) == seen) {
                _mm_pause();
                if (++k >= 256) { k = 0; if ((std::chrono::steady_clock::now() - t0).count() > spin_ns) { std::unique_lock<std::mutex> l(mu); asleep++; cv.wait(l, [&] { return gen.load() != seen; }); asleep--; } }
            }
            seen = gen.load(std::memory_order_acquire); if (stop) return;
            work(); left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void work() { for (;;) { const int i = next.fetch_add(1, std::memory_order_acq_rel); if (i >= count) return; if (phase == 0) input(i); else unit(i); } }
    void run(int ph, int cnt) {
        phase = ph; count = cnt; left.store(n - 1); next.store(0, std::memory_order_release);
        { std::lock_guard<std::mutex> l(mu); gen.fetch_add(1, std::memory_order_acq_rel); }
        if (asleep.load()) cv.notify_all();
        work(); while (left.load(std::memory_order_acquire) > 0) _mm_pause();
    }
    // one group of 256 columns of the tokens: fp16 fragments [token / 8][group][16 steps][32 lanes][4] -> pairs of integers [chunk of 6 tokens][128 pairs][6]
    FM_AVX void input(int g) {
        const int T = j.T; int32_t* out = xq.data() + (size_t)g * T * 128;
        for (int t = 0; t < T; t++) {
            const uint16_t* x = j.X + (((size_t)(t >> 3) * j.ng + g) * 512) * 4 + (t & 7) * 16; __m256 v[32], m = _mm256_setzero_ps(); const __m256 sg = _mm256_set1_ps(-0.f);
            for (int s = 0; s < 16; s++) { const __m256i h = _mm256_loadu_si256((const __m256i*)(x + s * 128)); v[2 * s] = _mm256_cvtph_ps(_mm256_castsi256_si128(h)); v[2 * s + 1] = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1)); m = _mm256_max_ps(m, _mm256_max_ps(_mm256_andnot_ps(sg, v[2 * s]), _mm256_andnot_ps(sg, v[2 * s + 1]))); }
            alignas(32) float q[8]; _mm256_store_ps(q, m); float mx = 1e-12f; for (int i = 0; i < 8; i++) mx = q[i] > mx ? q[i] : mx;
            xs[(size_t)g * T + t] = mx / 2047.f; const __m256 im = _mm256_set1_ps(2047.f / mx); const int b = t / 6, nb = T - 6 * b < 6 ? T - 6 * b : 6; int32_t* o = out + (size_t)6 * b * 128 + (t - 6 * b);
            for (int s = 0; s < 16; s++) {                               // lanes c = 0..3 of the token: 4 values each, two pairs -> pair number 32 c + 2 s + (0, 1)
                const __m256i a = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v[2 * s], im)), _mm256_cvtps_epi32(_mm256_mul_ps(v[2 * s + 1], im))), 0xD8);
                alignas(32) int32_t p[8]; _mm256_store_si256((__m256i*)p, a); for (int c = 0; c < 4; c++) { o[(size_t)nb * (32 * c + 2 * s)] = p[2 * c]; o[(size_t)nb * (32 * c + 2 * s + 1)] = p[2 * c + 1]; }
            }
        }
    }
    // written by hand: 12 sums, 2 vectors of weights and 2 temporaries are the 16 registers; left to itself the compiler keeps 9 of the sums in memory
    FM_AVX static inline __attribute__((always_inline)) void step(__m256i& a0, __m256i& a1, const __m256i& w0, const __m256i& w1, const int32_t* x) {
        __m256i b, c; __asm__("vpbroadcastd %6, %2\n\tvpmaddwd %4, %2, %3\n\tvpmaddwd %5, %2, %2\n\tvpaddd %3, %0, %0\n\tvpaddd %2, %1, %1" : "+x"(a0), "+x"(a1), "=&x"(b), "=&x"(c) : "x"(w0), "x"(w1), "m"(*x));
    }
    template <int N> FM_AVX static void kern(const __m256i* w, const int32_t* x, const float* sx, __m256 s0, __m256 s1, float* y) {     // 16 rows x N tokens, one group
        __m256i a[N][2]; for (int t = 0; t < N; t++) a[t][0] = a[t][1] = _mm256_setzero_si256();
        for (int p = 0; p < 128; p++) { const __m256i w0 = w[2 * p], w1 = w[2 * p + 1];
#pragma GCC unroll 8
            for (int t = 0; t < N; t++) step(a[t][0], a[t][1], w0, w1, x + p * N + t); }
        for (int t = 0; t < N; t++) { const __m256 k = _mm256_set1_ps(sx[t]); float* o = y + 16 * t;
            _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a[t][0]), k), s0, _mm256_loadu_ps(o))); _mm256_storeu_ps(o + 8, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a[t][1]), k), s1, _mm256_loadu_ps(o + 8))); }
    }
    FM_AVX void unit(int u) {                                            // 16 rows: half a tile
        const int T = j.T, W = j.W, h = (u & 1) * 16; const uint32_t* d = j.D + (size_t)(u >> 1) * j.ng * W * 32 + h; alignas(32) float y[64 * 16]; alignas(32) __m256i w[256]; memset(y, 0, (size_t)T * 64);
        for (int g = 0; g < j.ng; g++, d += W * 32) {
            __m256 sc[2]; for (int z = 0; z < 2; z++) { sc[z] = _mm256_mul_ps(_mm256_i32gather_ps(rs, _mm256_srli_epi32(_mm256_load_si256((const __m256i*)(d + 8 * z)), 24), 4), _mm256_set1_ps(j.ls)); j.rd(d + 8 * z, (const uint32_t*)j.lut, w + z); }
            for (int k = 0; k < W; k += 1) _mm_prefetch((const char*)(d + (W + k) * 32), _MM_HINT_T0);
            const int32_t* x = xq.data() + (size_t)g * T * 128; const float* sx = xs.data() + (size_t)g * T; int t = 0;
            for (; t + 6 <= T; t += 6) kern<6>(w, x + (size_t)t * 128, sx + t, sc[0], sc[1], y + 16 * t);
            switch (T - t) { case 1: kern<1>(w, x + (size_t)t * 128, sx + t, sc[0], sc[1], y + 16 * t); break; case 2: kern<2>(w, x + (size_t)t * 128, sx + t, sc[0], sc[1], y + 16 * t); break; case 3: kern<3>(w, x + (size_t)t * 128, sx + t, sc[0], sc[1], y + 16 * t); break;
                case 4: kern<4>(w, x + (size_t)t * 128, sx + t, sc[0], sc[1], y + 16 * t); break; case 5: kern<5>(w, x + (size_t)t * 128, sx + t, sc[0], sc[1], y + 16 * t); break; }
        }
        for (int t = 0; t < T; t++) memcpy(j.Y + (size_t)t * j.ldy + 16 * u, y + 16 * t, 64);
    }
};
}
FM_API void* fm_muse_open(int threads, int spin_us) { return new musecpu::Host(threads, spin_us); }
FM_API void fm_muse_close(void* h) { delete (musecpu::Host*)h; }
// D: words of `tiles` tiles (32 rows) x ng groups, page-locked and aligned; lut: 8192 pairs of 12-bit integers, their scale ls;
// X: fp16 fragments of T tokens (T <= 32); Y[token * ldy + row] is written
FM_API int fm_muse_product(void* h, const uint32_t* D, int tiles, int ng, int W, const int32_t* lut, float ls, const uint16_t* X, int T, float* Y, int ldy) {
    auto* p = (musecpu::Host*)h; if (!p || T < 1 || T > 64 || !musecpu::reader(W) || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c")) return -1;
    p->j = { D, tiles * 2, ng, W, musecpu::reader(W), lut, ls, X, T, Y, ldy }; if (p->xq.size() < (size_t)ng * T * 128) p->xq.resize((size_t)ng * T * 128); if (p->xs.size() < (size_t)ng * T) p->xs.resize((size_t)ng * T);
    p->run(0, ng); p->run(1, tiles * 2); return 0;
}
#else
FM_API void* fm_muse_open(int, int) { return nullptr; }
FM_API void fm_muse_close(void*) {}
FM_API int fm_muse_product(void*, const uint32_t*, int, int, int, const int32_t*, float, const uint16_t*, int, float*, int) { return -1; }
#endif
