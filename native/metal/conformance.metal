// conformance.metal -- J2.0 conformance probe of the Apple GPU (plan docs/PLAN_PORTAGE_MAC.md, criteria addendum H2).
// Compiled AT RUN TIME by native/metal/probe_main.mm with mathMode = safe, precise functions and FP contraction OFF.
// Each test computes, for element i, exactly the expression the CPU reference computes (probe_main.mm, compiled with
// -ffp-contract=off); the host compares the float bit patterns.
// History: written on Windows (2026-11-20); first compiled and run on an Apple M3 (2026-11-30, phase B / M2); extended
// the same day with the functions used since by the Inkling / F1 graphs (ink_tanhf, fm_sigmoidf, fm_softplusf,
// fm_log1pf, vis_erff, float -> int conversion, floor / frexp / ldexp, fmin / fmax, integer bf16 conversions) and with a
// subnormal-input test whose operand is not a compile-time constant (a * 1.0f is folded by the compiler).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// fm_math.h / ink_math.h / vis_math.h shims: the same sources as the CPU and CUDA graphs (macros FM_MATH_FUNCS,
// INK_MATH_FUNCS, VIS_MATH_FUNCS) are pasted by the host in front of this file (one source of truth)
#define floorf(x) metal::floor(x)
#define ldexpf(x, e) metal::ldexp((x), (e))
#define frexpf(x, p) metal::frexp((x), *(p))
#define FM_INF INFINITY

enum { T_ADD, T_MUL, T_FMA, T_MULADD, T_DIV, T_SQRT, T_RECSQRT, T_RSQRT, T_I2F, T_EXP, T_LOG, T_SILU, T_SUBIN, T_SUBOUT,
       T_BF16, T_SUBIN2, T_TANH, T_SIGM, T_SOFTPLUS, T_LOG1P, T_ERF, T_GELU, T_F2I, T_FLOOR, T_FREXP, T_LDEXP, T_FMIN, T_FMAX,
       T_U2F, T_BF16UP, T_SUB, T_N };

static inline float bf16r(float f) {            // round-to-nearest-even to bfloat16 (integer ops only, as on the CPU)
    uint b = as_type<uint>(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = (b | 0x00400000u) & 0xffff0000u;
    else { b += 0x7fffu + ((b >> 16) & 1u); b &= 0xffff0000u; }
    return as_type<float>(b);
}

kernel void probe(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device const float* C [[buffer(2)]],
                  device const int* I [[buffer(3)]], device float* O [[buffer(4)]], constant uint& n [[buffer(5)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float a = A[i], b = B[i], c = C[i];
    device float* o = O + (size_t)i * T_N;
    o[T_ADD] = a + b;
    o[T_MUL] = a * b;
    o[T_FMA] = metal::fma(a, b, c);
    { float p = a * b; o[T_MULADD] = p + c; }            // must NOT be contracted into one fma
    o[T_DIV] = a / b;
    o[T_SQRT] = metal::precise::sqrt(metal::fabs(a));
    o[T_RECSQRT] = 1.0f / metal::precise::sqrt(metal::fabs(a));   // the graph's form: 1.0f / sqrtf(x)
    o[T_RSQRT] = metal::precise::rsqrt(metal::fabs(a));           // informative only (not used by the graph)
    o[T_I2F] = (float)I[i];
    o[T_EXP] = fm_expf(a * 0.25f);
    o[T_LOG] = fm_logf(metal::fabs(a));
    o[T_SILU] = fm_siluf(a);
    o[T_SUBIN] = a * 1.0f;                                // subnormal input kept or flushed? (folded by the compiler)
    o[T_SUBOUT] = a * 1e-30f;                             // subnormal output kept or flushed?
    o[T_BF16] = bf16r(a * b);
    o[T_SUBIN2] = a * c + b;                              // c is not a compile-time constant (1.0 for the subnormal kind)
    const float s = a * 0x1p-100f * 0x1p-20f;             // scaled into [-~40, ~40] for the transcendental tests
    const float x = metal::fabs(s) > 64.0f ? s * 0x1p-8f : s;
    o[T_TANH] = ink_tanhf(x);
    o[T_SIGM] = fm_sigmoidf(x);
    o[T_SOFTPLUS] = fm_softplusf(x);
    o[T_LOG1P] = fm_log1pf(metal::fabs(x));
    o[T_ERF] = vis_erff(x * 0.125f);
    o[T_GELU] = vis_gelu(x * 0.125f);
    o[T_F2I] = (float)(int)(x * 1000.0f);                 // float -> int truncation (fm_expf: (int)fx)
    o[T_FLOOR] = floorf(x * 3.0f + 0.5f);
    { int e; const float m = frexpf(a, &e); o[T_FREXP] = m + (float)e; }
    o[T_LDEXP] = ldexpf(b, (int)(I[i] % 300));
    o[T_FMIN] = metal::fmin(a, c);
    o[T_FMAX] = metal::fmax(a, c);
    o[T_U2F] = (float)(uint)I[i] * 0.5f;
    o[T_BF16UP] = as_type<float>(((uint)as_type<uint>(bf16r(b)) >> 16) << 16);   // bf16 bits -> float by integer shift
    o[T_SUB] = a - c;
}

// SIMD-group facts used by the fk / fx designs: width, ballot, prefix sums, reduction order of simd_sum
kernel void simd_probe(device uint* out [[buffer(0)]], device const float* X [[buffer(1)]],
                       uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]],
                       uint gid [[thread_position_in_grid]]) {
    const bool odd = (lane & 1u) != 0;
    const simd_vote v = simd_ballot(odd);
    const uint pre = simd_prefix_exclusive_sum(lane + 1u);
    const float s = simd_sum(X[gid]);                     // compared by the host with fixed CPU orders (informative)
    if (gid < 32) {
        out[4 * gid + 0] = width;
        out[4 * gid + 1] = (uint)(static_cast<simd_vote::vote_t>(v) & 0xffffffffu);
        out[4 * gid + 2] = pre;
        out[4 * gid + 3] = as_type<uint>(s);
    }
}
