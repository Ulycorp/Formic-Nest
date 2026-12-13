// simd8.h -- portable 8-lane SIMD layer of the Formic CPU core (plan docs/PLAN_PORTAGE_MAC.md, criteria addendum H1).
//
// * x86-64 (default): the original AVX2 intrinsics from <immintrin.h>. Nothing changes in the generated code.
// * Everywhere else (ARM64 / Apple Silicon), or on x86 with -DFORMIC_SIMD_SCALAR: an emulation of exactly the intrinsics
//   used by formic_core.cpp, lane by lane, with the same IEEE-754 binary32 semantics:
//     - _mm256_fmadd_ps = one fused multiply-add per lane (std::fma, correctly rounded, like VFMADD);
//     - add / mul / div = one IEEE operation per lane (the core is built with -ffp-contract=off / no fast math);
//     - int -> float conversion = round to nearest even (C conversion in the default rounding mode, like VCVTDQ2PS);
//     - shuffles, permutes, horizontal steps reproduce the AVX lane order exactly (so hsum8 and transpose8 give the
//       same sums in the same order).
//   The emulation is plain C++ over 32-byte aligned arrays: clang -O3 vectorizes it to NEON on ARM64.
//   Bit-identity with the AVX2 build is checked by tools/test_simd_portable.py (scalar DLL vs AVX2 DLL).
//
// Include this header AFTER every system header (windows.h included): in emulation mode it renames the intrinsic
// identifiers with macros, which must not reach system declarations.
#pragma once

// Flush-to-zero diagnostic mode of the CPU (addendum H3, FORMIC_FTZ=1, never by default): x86 MXCSR FTZ + DAZ,
// ARM64 FPCR.FZ (flushes subnormal inputs and outputs). Witness for a GPU that flushes subnormals.
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
static inline void fm_fp_ftz_on() { _mm_setcsr(_mm_getcsr() | 0x8040u); }
#elif defined(__aarch64__) && !defined(_MSC_VER)
static inline void fm_fp_ftz_on() {
    unsigned long long r; __asm__ __volatile__("mrs %0, fpcr" : "=r"(r)); r |= (1ULL << 24); __asm__ __volatile__("msr fpcr, %0" :: "r"(r));
}
#else
static inline void fm_fp_ftz_on() {}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(FORMIC_SIMD_SCALAR)
#include <immintrin.h>
#define FM_SIMD_NATIVE 1
#define FM_SIMD_NAME "avx2"
static inline void fm_cpu_relax() { _mm_pause(); }
#else
#define FM_SIMD_NATIVE 0
#if defined(__aarch64__) || defined(_M_ARM64)
#define FM_SIMD_NAME "emul8-arm64"
#else
#define FM_SIMD_NAME "emul8-scalar"
#endif
#include <cstdint>
#include <cstring>
#include <cmath>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

struct alignas(32) fm_m256 { float f[8]; };
struct alignas(32) fm_m256i { int32_t i[8]; };
struct alignas(16) fm_m128 { float f[4]; };
struct alignas(16) fm_m128i { int32_t i[4]; };

#define __m256 fm_m256
#define __m256i fm_m256i
#define __m128 fm_m128
#define __m128i fm_m128i

#define FM_L8 for (int l_ = 0; l_ < 8; l_++)

static inline uint32_t fm_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float fm_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// ---- float, 8 lanes
static inline fm_m256 fm256_setzero_ps() { fm_m256 r; FM_L8 r.f[l_] = 0.0f; return r; }
static inline fm_m256 fm256_set1_ps(float a) { fm_m256 r; FM_L8 r.f[l_] = a; return r; }
static inline fm_m256 fm256_broadcast_ss(const float* p) { return fm256_set1_ps(*p); }
static inline fm_m256 fm256_loadu_ps(const float* p) { fm_m256 r; memcpy(r.f, p, 32); return r; }
static inline void fm256_storeu_ps(float* p, fm_m256 a) { memcpy(p, a.f, 32); }
static inline void fm256_store_ps(float* p, fm_m256 a) { memcpy(p, a.f, 32); }
static inline fm_m256 fm256_add_ps(fm_m256 a, fm_m256 b) { fm_m256 r; FM_L8 r.f[l_] = a.f[l_] + b.f[l_]; return r; }
static inline fm_m256 fm256_mul_ps(fm_m256 a, fm_m256 b) { fm_m256 r; FM_L8 r.f[l_] = a.f[l_] * b.f[l_]; return r; }
static inline fm_m256 fm256_div_ps(fm_m256 a, fm_m256 b) { fm_m256 r; FM_L8 r.f[l_] = a.f[l_] / b.f[l_]; return r; }
static inline fm_m256 fm256_fmadd_ps(fm_m256 a, fm_m256 b, fm_m256 c) {
    fm_m256 r; FM_L8 r.f[l_] = std::fma(a.f[l_], b.f[l_], c.f[l_]); return r;
}
static inline fm_m256 fm256_cvtepi32_ps(fm_m256i a) { fm_m256 r; FM_L8 r.f[l_] = (float)a.i[l_]; return r; }
static inline fm_m256i fm256_castps_si256(fm_m256 a) { fm_m256i r; memcpy(r.i, a.f, 32); return r; }
static inline fm_m256 fm256_castsi256_ps(fm_m256i a) { fm_m256 r; memcpy(r.f, a.i, 32); return r; }
static inline int fm256_movemask_ps(fm_m256 a) { int m = 0; FM_L8 m |= (int)(fm_f2u(a.f[l_]) >> 31) << l_; return m; }
// within each 128-bit half: [a[s0], a[s1], b[s2], b[s3]]
static inline fm_m256 fm256_shuffle_ps(fm_m256 a, fm_m256 b, int imm) {
    fm_m256 r;
    for (int h = 0; h < 8; h += 4) {
        r.f[h + 0] = a.f[h + (imm & 3)]; r.f[h + 1] = a.f[h + ((imm >> 2) & 3)];
        r.f[h + 2] = b.f[h + ((imm >> 4) & 3)]; r.f[h + 3] = b.f[h + ((imm >> 6) & 3)];
    }
    return r;
}
static inline fm_m256 fm256_unpacklo_ps(fm_m256 a, fm_m256 b) {
    fm_m256 r;
    for (int h = 0; h < 8; h += 4) { r.f[h] = a.f[h]; r.f[h + 1] = b.f[h]; r.f[h + 2] = a.f[h + 1]; r.f[h + 3] = b.f[h + 1]; }
    return r;
}
static inline fm_m256 fm256_unpackhi_ps(fm_m256 a, fm_m256 b) {
    fm_m256 r;
    for (int h = 0; h < 8; h += 4) { r.f[h] = a.f[h + 2]; r.f[h + 1] = b.f[h + 2]; r.f[h + 2] = a.f[h + 3]; r.f[h + 3] = b.f[h + 3]; }
    return r;
}
static inline fm_m256 fm256_permute2f128_ps(fm_m256 a, fm_m256 b, int imm) {
    fm_m256 r;
    for (int h = 0; h < 2; h++) {
        const int c = (imm >> (4 * h)) & 0xF;
        for (int k = 0; k < 4; k++) {
            float v;
            if (c & 8) v = 0.0f;
            else { const int s = c & 3; v = (s < 2 ? a.f : b.f)[(s & 1) * 4 + k]; }
            r.f[4 * h + k] = v;
        }
    }
    return r;
}
// ---- int32, 8 lanes
static inline fm_m256i fm256_setzero_si256() { fm_m256i r; FM_L8 r.i[l_] = 0; return r; }
static inline fm_m256i fm256_set1_epi32(int a) { fm_m256i r; FM_L8 r.i[l_] = a; return r; }
static inline fm_m256i fm256_loadu_si256(const fm_m256i* p) { fm_m256i r; memcpy(r.i, p, 32); return r; }
static inline fm_m256i fm256_load_si256(const fm_m256i* p) { fm_m256i r; memcpy(r.i, p, 32); return r; }
static inline void fm256_store_si256(fm_m256i* p, fm_m256i a) { memcpy(p, a.i, 32); }
static inline fm_m256i fm256_add_epi32(fm_m256i a, fm_m256i b) {
    fm_m256i r; FM_L8 r.i[l_] = (int32_t)((uint32_t)a.i[l_] + (uint32_t)b.i[l_]); return r;
}
static inline fm_m256i fm256_mullo_epi32(fm_m256i a, fm_m256i b) {
    fm_m256i r; FM_L8 r.i[l_] = (int32_t)((uint32_t)a.i[l_] * (uint32_t)b.i[l_]); return r;
}
static inline fm_m256i fm256_and_si256(fm_m256i a, fm_m256i b) { fm_m256i r; FM_L8 r.i[l_] = a.i[l_] & b.i[l_]; return r; }
static inline fm_m256i fm256_or_si256(fm_m256i a, fm_m256i b) { fm_m256i r; FM_L8 r.i[l_] = a.i[l_] | b.i[l_]; return r; }
static inline fm_m256i fm256_slli_epi32(fm_m256i a, int n) {
    fm_m256i r; FM_L8 r.i[l_] = n > 31 ? 0 : (int32_t)((uint32_t)a.i[l_] << n); return r;
}
static inline fm_m256i fm256_srli_epi32(fm_m256i a, int n) {
    fm_m256i r; FM_L8 r.i[l_] = n > 31 ? 0 : (int32_t)((uint32_t)a.i[l_] >> n); return r;
}
static inline fm_m256i fm256_cmpeq_epi32(fm_m256i a, fm_m256i b) { fm_m256i r; FM_L8 r.i[l_] = a.i[l_] == b.i[l_] ? -1 : 0; return r; }
static inline fm_m256i fm256_permutevar8x32_epi32(fm_m256i a, fm_m256i idx) {
    fm_m256i r; FM_L8 r.i[l_] = a.i[idx.i[l_] & 7]; return r;
}
static inline fm_m256i fm256_i32gather_epi32(const int* base, fm_m256i idx, int scale) {
    fm_m256i r; FM_L8 { int32_t v; memcpy(&v, (const char*)base + (int64_t)idx.i[l_] * scale, 4); r.i[l_] = v; } return r;
}
static inline fm_m256i fm256_blendv_epi8(fm_m256i a, fm_m256i b, fm_m256i m) {
    uint8_t ra[32], rb[32], rm[32]; memcpy(ra, a.i, 32); memcpy(rb, b.i, 32); memcpy(rm, m.i, 32);
    for (int k = 0; k < 32; k++) ra[k] = (rm[k] & 0x80) ? rb[k] : ra[k];
    fm_m256i r; memcpy(r.i, ra, 32); return r;
}
static inline fm_m256i fm256_cvtepu16_epi32(fm_m128i a) {
    uint16_t h[8]; memcpy(h, a.i, 16); fm_m256i r; FM_L8 r.i[l_] = (int32_t)h[l_]; return r;
}
// ---- 128-bit
static inline fm_m128i fm_loadu_si128(const fm_m128i* p) { fm_m128i r; memcpy(r.i, p, 16); return r; }
static inline fm_m128 fm256_castps256_ps128(fm_m256 a) { fm_m128 r; memcpy(r.f, a.f, 16); return r; }
static inline fm_m128 fm256_extractf128_ps(fm_m256 a, int h) { fm_m128 r; memcpy(r.f, a.f + 4 * (h & 1), 16); return r; }
static inline fm_m128 fm_add_ps(fm_m128 a, fm_m128 b) { fm_m128 r; for (int k = 0; k < 4; k++) r.f[k] = a.f[k] + b.f[k]; return r; }
static inline fm_m128 fm_add_ss(fm_m128 a, fm_m128 b) { fm_m128 r = a; r.f[0] = a.f[0] + b.f[0]; return r; }
static inline fm_m128 fm_movehl_ps(fm_m128 a, fm_m128 b) { fm_m128 r; r.f[0] = b.f[2]; r.f[1] = b.f[3]; r.f[2] = a.f[2]; r.f[3] = a.f[3]; return r; }
static inline fm_m128 fm_movehdup_ps(fm_m128 a) { fm_m128 r; r.f[0] = r.f[1] = a.f[1]; r.f[2] = r.f[3] = a.f[3]; return r; }
static inline float fm_cvtss_f32(fm_m128 a) { return a.f[0]; }
// ---- scalar helpers
static inline unsigned fm_popcnt_u32(unsigned v) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned c = 0; while (v) { v &= v - 1; c++; } return c;
#else
    return (unsigned)__builtin_popcount(v);
#endif
}
static inline unsigned long long fm_lzcnt_u64(unsigned long long v) {
    if (!v) return 64;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long long n = 0; while (!(v & (1ULL << 63))) { v <<= 1; n++; } return n;
#else
    return (unsigned long long)__builtin_clzll(v);
#endif
}
static inline void fm_cpu_relax() {
#if defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ __volatile__("yield");
#elif defined(_MSC_VER)
    YieldProcessor();
#endif
}
static inline void fm_prefetch(const char* p, int) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p);
#else
    (void)p;
#endif
}
#undef FM_L8

#define _mm256_setzero_ps fm256_setzero_ps
#define _mm256_set1_ps fm256_set1_ps
#define _mm256_broadcast_ss fm256_broadcast_ss
#define _mm256_loadu_ps fm256_loadu_ps
#define _mm256_storeu_ps fm256_storeu_ps
#define _mm256_store_ps fm256_store_ps
#define _mm256_add_ps fm256_add_ps
#define _mm256_mul_ps fm256_mul_ps
#define _mm256_div_ps fm256_div_ps
#define _mm256_fmadd_ps fm256_fmadd_ps
#define _mm256_cvtepi32_ps fm256_cvtepi32_ps
#define _mm256_castps_si256 fm256_castps_si256
#define _mm256_castsi256_ps fm256_castsi256_ps
#define _mm256_movemask_ps fm256_movemask_ps
#define _mm256_shuffle_ps fm256_shuffle_ps
#define _mm256_unpacklo_ps fm256_unpacklo_ps
#define _mm256_unpackhi_ps fm256_unpackhi_ps
#define _mm256_permute2f128_ps fm256_permute2f128_ps
#define _mm256_setzero_si256 fm256_setzero_si256
#define _mm256_set1_epi32 fm256_set1_epi32
#define _mm256_loadu_si256 fm256_loadu_si256
#define _mm256_load_si256 fm256_load_si256
#define _mm256_store_si256 fm256_store_si256
#define _mm256_add_epi32 fm256_add_epi32
#define _mm256_mullo_epi32 fm256_mullo_epi32
#define _mm256_and_si256 fm256_and_si256
#define _mm256_or_si256 fm256_or_si256
#define _mm256_slli_epi32 fm256_slli_epi32
#define _mm256_srli_epi32 fm256_srli_epi32
#define _mm256_cmpeq_epi32 fm256_cmpeq_epi32
#define _mm256_permutevar8x32_epi32 fm256_permutevar8x32_epi32
#define _mm256_i32gather_epi32 fm256_i32gather_epi32
#define _mm256_blendv_epi8 fm256_blendv_epi8
#define _mm256_cvtepu16_epi32 fm256_cvtepu16_epi32
#define _mm256_castps256_ps128 fm256_castps256_ps128
#define _mm256_extractf128_ps fm256_extractf128_ps
#define _mm_loadu_si128 fm_loadu_si128
#define _mm_add_ps fm_add_ps
#define _mm_add_ss fm_add_ss
#define _mm_movehl_ps fm_movehl_ps
#define _mm_movehdup_ps fm_movehdup_ps
#define _mm_cvtss_f32 fm_cvtss_f32
#define _mm_popcnt_u32 fm_popcnt_u32
#define _lzcnt_u64 fm_lzcnt_u64
#define _mm_prefetch fm_prefetch
#define _mm_pause fm_cpu_relax
#ifndef _MM_HINT_T0
#define _MM_HINT_T0 3
#endif
#endif
