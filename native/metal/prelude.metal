// prelude.metal -- MSL definitions of the CUDA built-ins used by the Formic kernels (phase B, Mac; 2026-11-30).
// Prepended by the Metal backend to every translated module (native/metal/cu2msl.py). Semantics = CUDA with
// --fmad=false --prec-div=true --prec-sqrt=true: contraction OFF, correctly rounded + - * / sqrt fma (checked by the
// conformance probe, results/J20_metal_conformance_M3.json: bit-identical to the CPU in the normal domain; the GPU
// flushes subnormals, which the graphs do not produce -- addendum H2 / K).
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
using namespace metal;
#pragma METAL fp contract(off)

typedef unsigned int u32;
#define __CUDA_ARCH__ 0
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __restrict__
#define __trap()
#define warpSize 32
// Metal-only kernel variants (bit-identical by construction, selected at compile time by the backend; cu2msl PATCHES)
#ifndef FMM_DEC
#define FMM_DEC 0
#endif
#ifndef FMM_FW
#define FMM_FW 0
#endif
#ifndef FMM_SMALL
#define FMM_SMALL 0
#endif
#ifndef FMM_FWT
#define FMM_FWT 0
#endif
#ifndef FMM_DECF
#define FMM_DECF 0
#endif
#ifndef FMM_MSGBF
#define FMM_MSGBF 0
#endif
#ifndef FMM_NOPF
#define FMM_NOPF 0
#endif
#ifndef FMM_SYNC
#define FMM_SYNC 0
#endif
#if FMM_DEC
#define FMM_PK 8
#else
#define FMM_PK 4
#endif

// ---- barriers (CUDA __syncthreads also orders global memory inside the block)
#if FMM_SYNC
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup)
#else
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
#endif
#define __syncwarp(...) simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
#define __threadfence() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
#define __threadfence_block() threadgroup_barrier(mem_flags::mem_threadgroup)

// ---- explicitly rounded arithmetic (contraction is off: plain operators are single IEEE operations)
#define __fadd_rn(a, b) ((float)(a) + (float)(b))
#define __fsub_rn(a, b) ((float)(a) - (float)(b))
#define __fmul_rn(a, b) ((float)(a) * (float)(b))
#define __fdiv_rn(a, b) ((float)(a) / (float)(b))
#define __fmaf_rn(a, b, c) metal::fma((float)(a), (float)(b), (float)(c))
#define __frcp_rn(x) (1.0f / (float)(x))
#define __fsqrt_rn(x) metal::precise::sqrt((float)(x))
// ---- FMM_VK (env FORMIC_METAL_VK, default 1): the BF16 rounding of a decoded weight (nearest, ties to even) by three
// floating-point operations instead of the five integer ones of bf16r: g = x * 65537, r = g + (x - g) (Veltkamp's splitting at
// 16 bits; contraction is off, each operation is rounded once). The same bits for EVERY float32 mantissa and both signs as long as
// nothing overflows or becomes subnormal (enumerated on the CPU and on the GPU: outils/lab/bf16_round3.py, bf16_round3_gpu.py);
// a weight is an integer times an fp16 step: far inside. Only -0 differs (+0 here), which no accumulator can see (they start at
// +0 and an exact zero sum is +0). Apple M5 Max: a SIMD-group runs about 217 million operations per second whatever they are.
#ifndef FMM_VK
#define FMM_VK 0
#endif
#if FMM_VK
static inline __attribute__((always_inline)) float fmm_r3(const float x) { const float g = x * 65537.0f; return g + (x - g); }
#else
#define fmm_r3(x) bf16r(x)
#endif
#if FMM_VK & 1
#define fmm_r3w(x) fmm_r3(x)
#else
#define fmm_r3w(x) bf16r(x)
#endif
#define __fdividef(a, b) ((float)(a) / (float)(b))
#define fmaf(a, b, c) metal::fma((float)(a), (float)(b), (float)(c))
#define sqrtf(x) metal::precise::sqrt((float)(x))
#define rsqrtf(x) metal::precise::rsqrt((float)(x))
#define fmaxf(a, b) metal::fmax((float)(a), (float)(b))
#define fminf(a, b) metal::fmin((float)(a), (float)(b))
#define fabsf(x) metal::fabs((float)(x))
#define floorf(x) metal::floor((float)(x))
#define ceilf(x) metal::ceil((float)(x))
#define truncf(x) metal::trunc((float)(x))
#define rintf(x) metal::rint((float)(x))
#define roundf(x) metal::round((float)(x))
#define ldexpf(x, e) metal::ldexp((float)(x), (int)(e))
inline float frexpf(float x, thread int* e) { return metal::frexp(x, *e); }
// libm transcendental functions: used only where the CUDA kernels call libm directly (sampling masses, DSpark rotary
// angles, vision). They are NOT bit-identical to CUDA's or the CPU's; the graphs use the portable fm_math.h functions.
#define expf(x) metal::precise::exp((float)(x))
#define logf(x) metal::precise::log((float)(x))
#define tanhf(x) metal::precise::tanh((float)(x))
#define cosf(x) metal::precise::cos((float)(x))
#define sinf(x) metal::precise::sin((float)(x))
#define powf(a, b) metal::precise::pow((float)(a), (float)(b))
#define erff(x) vis_erff(x)
// fast-math forms of the DFlash2 drafter of Formic V2 (q4_dflash.inc, built with --use_fast_math: its arithmetic is approximate
// by design, the model keeps only the drafts it would have drawn itself)
#define __expf(x) metal::fast::exp((float)(x))
inline void sincosf(float x, thread float* s, thread float* c) { *s = metal::precise::sin(x); *c = metal::precise::cos(x); }

// ---- conversions
#define __int2float_rn(x) ((float)(int)(x))
#define __uint2float_rn(x) ((float)(uint)(x))
#define __float2int_rz(x) ((int)(float)(x))
#define __float2int_rn(x) ((int)metal::rint((float)(x)))
#define __float2uint_rz(x) ((uint)(float)(x))
#define __int_as_float(x) as_type<float>((int)(x))
#define __uint_as_float(x) as_type<float>((uint)(x))
#define __float_as_uint(x) as_type<uint>((float)(x))
#define __float_as_int(x) as_type<int>((float)(x))
#define __ldg(p) (*(p))
#define make_float2(a, b) float2((a), (b))
#define make_float4(a, b, c, d) float4((a), (b), (c), (d))
#define make_uint2(a, b) uint2((a), (b))
#define make_uint4(a, b, c, d) uint4((a), (b), (c), (d))
#define make_int2(a, b) int2((a), (b))
#define make_int4(a, b, c, d) int4((a), (b), (c), (d))

// ---- bit operations
#define __popc(x) ((int)metal::popcount((uint)(x)))
#define __popcll(x) ((int)metal::popcount((ulong)(x)))
#define __clz(x) ((int)metal::clz((uint)(x)))
#define __brev(x) metal::reverse_bits((uint)(x))
inline uint __funnelshift_r(uint lo, uint hi, uint s) { s &= 31u; return s ? ((lo >> s) | (hi << (32u - s))) : lo; }
inline uint __funnelshift_l(uint lo, uint hi, uint s) { s &= 31u; return s ? ((hi << s) | (lo >> (32u - s))) : hi; }
inline int __ffs(int x) { return x == 0 ? 0 : (int)metal::ctz((uint)x) + 1; }

// ---- SIMD-group (warp) operations: the SIMD width of Apple GPUs is 32 (probe), lanes = consecutive thread indices
#define __ballot_sync(m, p) ((uint)((simd_vote::vote_t)simd_ballot((bool)(p))))
#define __all_sync(m, p) simd_all((bool)(p))
#define __any_sync(m, p) simd_any((bool)(p))
#define __shfl_sync(m, v, s) simd_shuffle((v), (ushort)((uint)(s) & 31u))
#define __shfl_xor_sync(m, v, o, ...) simd_shuffle_xor((v), (ushort)((uint)(o) & 31u))
#define __shfl_down_sync(m, v, d, ...) simd_shuffle_down((v), (ushort)(d))
#define __shfl_up_sync(m, v, d, ...) simd_shuffle_up((v), (ushort)(d))

// ---- pointer casts preserving the address space (cu2msl: (T*)e -> _pcast<T>(e))
template <typename T, typename U> inline device T* _pcast(device U* p) { return (device T*)p; }
template <typename T, typename U> inline constant T* _pcast(constant U* p) { return (constant T*)p; }
template <typename T, typename U> inline threadgroup T* _pcast(threadgroup U* p) { return (threadgroup T*)p; }
template <typename T, typename U> inline thread T* _pcast(thread U* p) { return (thread T*)p; }

// ---- atomics (relaxed, like CUDA's)
#define _FM_ATOM(AS, NAME, T, AT, OP) inline T NAME(AS T* p, T v) { return OP((AS AT*)p, v, memory_order_relaxed); }
#define _FM_ATOMS(AS) \
    _FM_ATOM(AS, atomicAdd, int, atomic_int, atomic_fetch_add_explicit) _FM_ATOM(AS, atomicAdd, uint, atomic_uint, atomic_fetch_add_explicit) \
    _FM_ATOM(AS, atomicSub, int, atomic_int, atomic_fetch_sub_explicit) _FM_ATOM(AS, atomicSub, uint, atomic_uint, atomic_fetch_sub_explicit) \
    _FM_ATOM(AS, atomicOr, int, atomic_int, atomic_fetch_or_explicit) _FM_ATOM(AS, atomicOr, uint, atomic_uint, atomic_fetch_or_explicit) \
    _FM_ATOM(AS, atomicAnd, int, atomic_int, atomic_fetch_and_explicit) _FM_ATOM(AS, atomicAnd, uint, atomic_uint, atomic_fetch_and_explicit) \
    _FM_ATOM(AS, atomicMax, int, atomic_int, atomic_fetch_max_explicit) _FM_ATOM(AS, atomicMax, uint, atomic_uint, atomic_fetch_max_explicit) \
    _FM_ATOM(AS, atomicMin, int, atomic_int, atomic_fetch_min_explicit) _FM_ATOM(AS, atomicMin, uint, atomic_uint, atomic_fetch_min_explicit) \
    _FM_ATOM(AS, atomicExch, int, atomic_int, atomic_exchange_explicit) _FM_ATOM(AS, atomicExch, uint, atomic_uint, atomic_exchange_explicit) \
    inline int atomicCAS(AS int* p, int c, int v) { int e = c; atomic_compare_exchange_weak_explicit((AS atomic_int*)p, &e, v, memory_order_relaxed, memory_order_relaxed); return e; } \
    inline uint atomicCAS(AS uint* p, uint c, uint v) { uint e = c; atomic_compare_exchange_weak_explicit((AS atomic_uint*)p, &e, v, memory_order_relaxed, memory_order_relaxed); return e; }
_FM_ATOMS(device)
_FM_ATOMS(threadgroup)
inline float atomicAdd(device float* p, float v) { return atomic_fetch_add_explicit((device atomic_float*)p, v, memory_order_relaxed); }
inline float atomicAdd(threadgroup float* p, float v) {       // no threadgroup atomic_float: CAS loop on the bits
    threadgroup atomic_uint* q = (threadgroup atomic_uint*)p;
    uint o = atomic_load_explicit(q, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(q, &o, as_type<uint>(as_type<float>(o) + v), memory_order_relaxed, memory_order_relaxed)) {}
    return as_type<float>(o);
}
// mixed-signedness calls of the CUDA sources (atomicAdd(unsigned*, 1) etc.) resolve through these
inline uint atomicAdd(device uint* p, int v) { return atomicAdd(p, (uint)v); }
inline uint atomicAdd(threadgroup uint* p, int v) { return atomicAdd(p, (uint)v); }

// ---- double-free replacements: an IEEE binary64 bit pattern from a float-float pair (hi + lo exact), for the kernels
// whose CUDA version sums in double (sampling rest mass, g_select): documented deviation (addendum K / G).
inline ulong _fm_f2d_bits(float f) {
    const uint b = as_type<uint>(f);
    const ulong s = (ulong)(b >> 31) << 63;
    const uint e = (b >> 23) & 255u, m = b & 0x7fffffu;
    if (e == 0u) return s;                                  // zero (subnormals are flushed by the GPU anyway)
    if (e == 255u) return s | (0x7ffull << 52) | ((ulong)m << 29);
    return s | ((ulong)(e - 127u + 1023u) << 52) | ((ulong)m << 29);
}
// float-float accumulation (Knuth TwoSum, exact in round-to-nearest without contraction) replacing CUDA's double sums
inline void _fm_dd_add(thread float& hi, thread float& lo, float bh, float bl) {
    const float s = hi + bh, bb = s - hi, e0 = (hi - (s - bb)) + (bh - bb);
    const float e = e0 + (lo + bl);
    hi = s + e; lo = e - (hi - s);
}
// IEEE binary64 bits of hi + lo (|lo| <= ulp(hi) / 2), rounded to nearest even, by 64-bit integer arithmetic
inline ulong _fm_dd_to_d_bits(float hi, float lo) {
    const uint bh = as_type<uint>(hi), bl = as_type<uint>(lo);
    const int eh = (int)((bh >> 23) & 255u), el = (int)((bl >> 23) & 255u);
    if (eh == 0) return _fm_f2d_bits(lo);
    if (el == 0 || eh == 255) return _fm_f2d_bits(hi);
    const int d = eh - el;
    if (d < 24) return _fm_f2d_bits(hi + lo);
    const ulong mh = (ulong)((bh & 0x7fffffu) | 0x800000u), ml = (ulong)((bl & 0x7fffffu) | 0x800000u);
    const ulong X = mh << 39;
    ulong Y = 0; bool sticky = false;
    if (d <= 39) Y = ml << (39 - d);
    else if (d - 39 < 32) { Y = ml >> (d - 39); sticky = (ml & ((1ul << (d - 39)) - 1ul)) != 0ul; }
    else sticky = true;
    ulong M;
    if ((bl >> 31) == (bh >> 31)) M = X + Y;
    else { M = X - Y; if (sticky) M -= 1ul; }
    const int msb = 63 - (int)clz(M);
    int e2 = msb + eh - 189;
    const int r = msb - 52;
    ulong mant;
    if (r > 0) {
        const ulong rem = M & ((1ul << r) - 1ul), hf = 1ul << (r - 1);
        mant = M >> r;
        if (rem > hf || (rem == hf && (sticky || (mant & 1ul)))) { mant++; if (mant == (1ul << 53)) { mant >>= 1; e2++; } }
    } else mant = M << (-r);
    return ((ulong)(bh >> 31) << 63) | ((ulong)(e2 + 1023) << 52) | (mant & ((1ul << 52) - 1ul));
}
