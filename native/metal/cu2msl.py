"""cu2msl.py -- build-time translator of the Formic CUDA kernel sources (NVRTC strings) into Metal Shading Language.

Phase B (Mac), 2026-11-30. The CUDA kernels stay the ONE source of truth: this script reads the raw kernel strings of the
native .inc files (static const char* NAME = R"KERNEL(...)KERNEL" ...;), translates them into MSL and writes
native/metal/msl_gen.inc, which the Metal backend (native/metal_backend.mm) uses to replace each CUDA fragment found in
the source handed to the emulated NVRTC (fragment substitution, exact text match). The translation is MECHANICAL: no
arithmetic is changed, reordered or added; the numeric contract is checked by the bit-for-bit tests, not assumed.

What it does (MSL forbids pointers / references without an address space, threadgroup variables outside kernels,
built-in variables outside kernels and 'long long'):
  * kernels: extern "C" __global__ void K(params) -> struct K_A { params with device pointers }; one argument buffer
    [[buffer(0)]] (the host packs the CUDA argument list with the layout reflected by Metal), the CUDA built-ins
    threadIdx / blockIdx / blockDim / gridDim as kernel attributes, struct parameters bound as constant references,
    __launch_bounds__(N) -> [[max_total_threads_per_threadgroup(N)]];
  * helper functions: pointer / array parameters become deduced template parameters (the address space comes from the
    call), reference parameters become pointers (call sites pass &(arg), uses become (*p)), helpers that read the
    built-ins (directly or through a callee) receive them as leading parameters;
  * __shared__ variables of helpers and of program scope are declared in each kernel that (transitively) uses them and
    passed down by reference;
  * local pointer declarations with an initializer become 'auto', local references become pointers, pointer casts
    (T*)e become _pcast<T>(e) (address space preserved), 'long long' -> long, unsigned long long -> ulong;
  * 'if constexpr (TC)' branches (Tensor-Core paths, never compiled for Metal) are removed;
  * the CUDA intrinsics (__fadd_rn, __shfl_sync, __ballot_sync, atomics, ...) are defined by the MSL prelude
    (native/metal/prelude.metal) with the same IEEE semantics (see results/J20_metal_conformance_M3.json).
A few constructs that have no mechanical translation are replaced by explicit, documented PATCHES (see PATCHES):
each patch matches an exact CUDA text and fails loudly if that text changes.

Usage: python native/metal/cu2msl.py [--dump DIR]      (writes native/metal/msl_gen.inc; --dump writes one .metal per fragment)
"""
import os, re, sys, json, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.dirname(HERE)

# fragment variables, in the order of the .inc files that define them
FRAGMENT_FILES = ["cuda_backend.inc", "gpu_graph_kernels.inc", "f1_paged_kernels.inc", "lp_kernels.inc", "ink_gpu.inc",
                  "ink_fast.inc", "ink_group.inc", "ink_dspark.inc", "ink_vision_kernels.inc", "q4_gpu.inc", "q4_dflash.inc"]

# ------------------------------------------------------------------------------------------------------- tokenizer
TOK_RE = re.compile(r'''
 (?P<cont>\\\n)
|(?P<nl>\n)
|(?P<ws>[ \t\r\f\v]+)
|(?P<lc>//[^\n]*)
|(?P<bc>/\*.*?\*/)
|(?P<str>"(?:\\.|[^"\\\n])*")
|(?P<chr>'(?:\\.|[^'\\\n])*')
|(?P<num>\.?\d(?:[\w.]|[eEpP][+-])*)
|(?P<id>[A-Za-z_]\w*)
|(?P<p>\#\#|::|->|\+\+|--|<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|\.\.\.|[^\s])
''', re.S | re.X)

TRIVIA = ("cont", "nl", "ws", "lc", "bc")


class Tok:
    __slots__ = ("k", "t")

    def __init__(self, k, t):
        self.k, self.t = k, t

    def __repr__(self):
        return f"{self.k}:{self.t!r}"


def tokenize(s):
    out, pos = [], 0
    while pos < len(s):
        m = TOK_RE.match(s, pos)
        if not m:
            raise ValueError(f"tokenizer stuck at {s[pos:pos + 40]!r}")
        out.append(Tok(m.lastgroup, m.group()))
        pos = m.end()
    return out


def text(toks):
    return "".join(t.t for t in toks)


def sig(toks, i):
    """index of the next significant token at or after i"""
    while i < len(toks) and toks[i].k in TRIVIA:
        i += 1
    return i


def psig(toks, i):
    """index of the previous significant token strictly before i"""
    i -= 1
    while i >= 0 and toks[i].k in TRIVIA:
        i -= 1
    return i


def match_close(toks, i, op="(", cl=")"):
    """toks[i] is op; return the index of the matching closer"""
    d = 0
    for j in range(i, len(toks)):
        if toks[j].k in TRIVIA:
            continue
        if toks[j].t == op:
            d += 1
        elif toks[j].t == cl:
            d -= 1
            if d == 0:
                return j
    raise ValueError("unbalanced " + op + " near " + text(toks[i:i + 30]))


def match_angle(toks, i):
    """toks[i] is '<' of a template argument / parameter list; returns index of the closing '>' (handles '>>')"""
    d = 0; par = 0
    for j in range(i, len(toks)):
        t = toks[j].t
        if toks[j].k in TRIVIA:
            continue
        if t in "([{":
            par += 1
        elif t in ")]}":
            par -= 1
        elif par == 0 and t == "<":
            d += 1
        elif par == 0 and t == ">":
            d -= 1
            if d == 0:
                return j
        elif par == 0 and t == ">>":
            d -= 2
            if d <= 0:
                return j
        elif par == 0 and t in (";", "{"):
            break
    return -1


def split_top(toks, sep=","):
    """split a token list at top-level separators (parentheses / brackets / braces aware)"""
    parts, cur, d = [], [], 0
    for t in toks:
        if t.k not in TRIVIA:
            if t.t in "([{":
                d += 1
            elif t.t in ")]}":
                d -= 1
            elif t.t == sep and d == 0:
                parts.append(cur); cur = []; continue
        cur.append(t)
    parts.append(cur)
    return parts


def strip(toks):
    a, b = 0, len(toks)
    while a < b and toks[a].k in TRIVIA:
        a += 1
    while b > a and toks[b - 1].k in TRIVIA:
        b -= 1
    return toks[a:b]


def sigs(toks):
    return [t for t in toks if t.k not in TRIVIA]


# ------------------------------------------------------------------------------------------------------- patches
# Exact CUDA text -> replacement CUDA text, applied before the generic translation. Each must match exactly once in
# the fragment named; the build fails otherwise (so a change of the CUDA source forces a review of the Metal port).
PATCHES = [
    # explicit specialisations of a pointer-parameter template cannot be expressed with deduced address spaces:
    # one generic template with the same two bodies selected on the element type (same loads, same bits)
    ("INK_KERNEL_SRC",
     """template <typename TW> __device__ __forceinline__ float ldw(const TW* p, int i);
template <> __device__ __forceinline__ float ldw<float>(const float* p, int i) { return p[i]; }
template <> __device__ __forceinline__ float ldw<u16>(const u16* p, int i) { return __uint_as_float(((unsigned)p[i]) << 16); }""",
     """template <typename PW> __device__ __forceinline__ float ldw(PW p, int i) { if constexpr (sizeof(p[0]) == 2) return __uint_as_float(((unsigned)p[i]) << 16); else return p[i]; }"""),
    # FV2 prefill kernel fkp: ring depth 8 needs 42 KB of shared memory; Apple GPUs allow 32 KB per threadgroup. The
    # depth only sets how many blocks a phase stages: every token still accumulates its columns in order (same bits).
    ("FV2_KERNEL_SRC", "#define FKP_RB 8\n", "#define FKP_RB 4\n"),
    # ---- M10 (Metal only, switch FMM_DEC = env FORMIC_METAL_DEC, compile-time): cheaper F1X4 decode, SAME bits.
    # w = bf16r(f32(2 nib + off) * hs). hs = f16(step) / 2 has <= 11 significant bits and |off| <= 257, so off * hs is
    # exact and fma(nib, 2 hs, off * hs) = RN(U * hs) = fmul(f32(U), hs) (one rounding of the same exact product);
    # nib -> float by the magic number 2^23 (or + fsub, exact): no integer multiply, no int -> float conversion per weight.
    # The FFMA path also keeps the 8 rounded weights unpacked (pk[8] as float bits) instead of packing / unpacking bf16
    # pairs (identical values: unpack(pack(bf16r(a), bf16r(b))) = bf16r(a), bf16r(b)).
    ("FV2_KERNEL_SRC",
     """__device__ __forceinline__ void fw_dec(u32 code, int off, float hs, u32* pk) {          // off = 2 vmin + c
    float uf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)((code >> (4 * i)) & 15u) + off), hs);
#pragma unroll
    for (int i = 0; i < 4; i++) pk[i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
}
__device__ __forceinline__ void fw_dec_esc(const signed char* e, int c, float hs, u32* pk) {
    float uf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
#pragma unroll
    for (int i = 0; i < 4; i++) pk[i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
}""",
     """__device__ __forceinline__ void fw_dec(u32 code, int off, float hs, u32* pk) {          // off = 2 vmin + c
#if FMM_DEC
    const float bse = __fmul_rn(__int2float_rn(off), hs), hs2 = __fadd_rn(hs, hs);
#pragma unroll
    for (int i = 0; i < 8; i++) pk[i] = __float_as_uint(bf16r(__fmaf_rn(__fsub_rn(__uint_as_float(0x4B000000u | ((code >> (4 * i)) & 15u)), 8388608.0f), hs2, bse)));
#else
    float uf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)((code >> (4 * i)) & 15u) + off), hs);
#pragma unroll
    for (int i = 0; i < 4; i++) pk[i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
#endif
}
__device__ __forceinline__ void fw_dec_esc(const signed char* e, int c, float hs, u32* pk) {
    float uf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
#if FMM_DEC
#pragma unroll
    for (int i = 0; i < 8; i++) pk[i] = __float_as_uint(bf16r(uf[i]));
#else
#pragma unroll
    for (int i = 0; i < 4; i++) pk[i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
#endif
}"""),
    ("FV2_KERNEL_SRC",
     """        float wv[8];
#pragma unroll
        for (int i = 0; i < 4; i++) { wv[2 * i] = __uint_as_float(pk[i] << 16); wv[2 * i + 1] = __uint_as_float(pk[i] & 0xffff0000u); }""",
     """        float wv[8];
#if FMM_DEC
#pragma unroll
        for (int i = 0; i < 8; i++) wv[i] = __uint_as_float(pk[i]);
#else
#pragma unroll
        for (int i = 0; i < 4; i++) { wv[2 * i] = __uint_as_float(pk[i] << 16); wv[2 * i + 1] = __uint_as_float(pk[i] & 0xffff0000u); }
#endif"""),
    ("FV2_KERNEL_SRC",
     """        u32 pk[4];
        if (!esc) fw_dec(__ldg(base + ((size_t)p * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);""",
     """        u32 pk[FMM_PK];
        if (!esc) fw_dec(__ldg(base + ((size_t)p * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);"""),
    ("FV2_KERNEL_SRC",
     """                u32 pk[4];
                if (!esc) fw_dec(cw[4 * h + q], off0 + c, hs, pk);""",
     """                u32 pk[FMM_PK];
                if (!esc) fw_dec(cw[4 * h + q], off0 + c, hs, pk);"""),
    ("INK_GROUP_SRC",
     """                u32 pk[4];
                if (!esc) fw_dec(cw[w], 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);""",
     """                u32 pk[FMM_PK];
                if (!esc) fw_dec(cw[w], 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);"""),
    # fx (and the other one-word-per-block F1X4 loops): same decode formula
    ("FV2_KERNEL_SRC",
     """            if (!esc) {
                const u32 code = __ldg(base + ((size_t)p * 9 + w) * 32);
                const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((code >> (4 * i)) & 15u)) + c), hs);
            } else {
                const signed char* e = (const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
            float wv[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
            if constexpr (TC) {
                u32* tl = s_tc[warp];""",
     """            if (!esc) {
                const u32 code = __ldg(base + ((size_t)p * 9 + w) * 32);
                const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
#if FMM_DEC
                const float bse = __fmul_rn(__int2float_rn(2 * vmin + c), hs), hs2 = __fadd_rn(hs, hs);
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmaf_rn(__fsub_rn(__uint_as_float(0x4B000000u | ((code >> (4 * i)) & 15u)), 8388608.0f), hs2, bse);
#else
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((code >> (4 * i)) & 15u)) + c), hs);
#endif
            } else {
                const signed char* e = (const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
            float wv[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
            if constexpr (TC) {
                u32* tl = s_tc[warp];"""),
    # ---- M10 (Metal only, switch FMM_FW = env FORMIC_METAL_FW): F1X4 fw unit for Apple GPUs, SAME bits as fw_unit.
    # Measured on the M3 (tools/metal/fx_lab): the per-half escape bookkeeping and branch inside the hot loop cost
    # 15-35 % even when never taken (register allocation of the whole loop). Here a 64-column pair goes through the
    # original per-half logic (out of line, noinline) only when some lane of the SIMD-group has an escaped half in it
    # (~10 % of the pairs); otherwise the 8 blocks are decoded and multiplied with the values of fw_dec / fw_prod
    # (wv = bf16r(f32(2 nib + off) * hs), the same a0 / a1 FMAs in the same column order). No escape -> rec / ei unchanged.
    ("FV2_KERNEL_SRC",
     """template <int T, bool TC>
__device__ __forceinline__ void fw_unit(const FXJob& J, const int u, const int lane, const int warp) {""",
     """// weight of U = 2 v + c (FMM_W): FMM_DECF = 1 builds f32(U) * hs with ONE fma on the float whose bits are 0x4B400000 + U
// (= 1.5 * 2^23 + U, exact for |U| < 2^22) minus 1.5 * 2^23 * hs: the product is representable, so the fma returns it exactly
// (checked for every U in [-256, 255] and every positive fp16 step; with hs <= 0 only the sign of a zero weight can differ,
// which no a0 / a1 accumulator can see: they start at +0 and an exact zero sum is +0). Same integer BF16 rounding.
#if FMM_DECF
#define FMM_W(U) fmm_r3w(__fmaf_rn(__uint_as_float(0x4B400000u + (u32)(U)), hs, fmm_chs))
#else
#define FMM_W(U) fmm_r3w(__fmul_rn(__int2float_rn(U), hs))
#endif
#if FMM_FW
// FMM_XB (env FORMIC_METAL_XB, default 4): the inputs of FMM_XB tokens requested first, then their products (the same products in the
// same order; 0 = token after token, each waiting for its own inputs).
#if FMM_XB
#define FMM_FW_FMA8(T_) { _Pragma("unroll") for (int t0_ = 0; t0_ < T_; t0_ += FMM_XB) { float4 xa_[FMM_XB], xb_[FMM_XB]; \
        _Pragma("unroll") for (int u_ = 0; u_ < FMM_XB; u_++) if (t0_ + u_ < T_) { const float4* xx = (const float4*)(xp + (size_t)(t0_ + u_) * ldx); xa_[u_] = __ldg(xx); xb_[u_] = __ldg(xx + 1); } \
        _Pragma("unroll") for (int u_ = 0; u_ < FMM_XB; u_++) if (t0_ + u_ < T_) { const int t = t0_ + u_; const float4 xa = xa_[u_], xb = xb_[u_]; \
        a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]); a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]); \
        a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]); a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]); } } \
    xp += 8; }
#else
#define FMM_FW_FMA8(T_) { _Pragma("unroll") for (int t = 0; t < T_; t++) { \
        const float4* xx = (const float4*)(xp + (size_t)t * ldx); const float4 xa = __ldg(xx), xb = __ldg(xx + 1); \
        a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]); a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]); \
        a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]); a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]); } \
    xp += 8; }
#endif
template <int T>
__device__ __noinline__ void fmm_fw_slow_pair(const u32* cw, float hs, const u32* exc, int& ei, int& rec, const float* xp, int ldx,
                                              int lane, int warp, float* a0, float* a1) {
    float dacc[1][2][4];
    const u32 meta = cw[8];
    for (int h = 0; h < 2; h++) {
        const bool esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; }
        const int off0 = 2 * (int)(signed char)((meta >> (8 * h)) & 255u);
        for (int q = 0; q < 4; q++) {
            const int c = (int)((meta >> (16 + 4 * h + q)) & 1u);
            u32 pk[FMM_PK];
            if (!esc) fw_dec(cw[4 * h + q], off0 + c, hs, pk);
            else fw_dec_esc((const signed char*)(exc + (size_t)rec * 8) + q * 8, c, hs, pk);
            fw_prod<T, false>(pk, xp, ldx, lane, warp, dacc, a0, a1); xp += 8;
        }
    }
}
#endif
template <int T, bool TC>
__device__ __forceinline__ void fw_unit(const FXJob& J, const int u, const int lane, const int warp) {"""),
    ("FV2_KERNEL_SRC", "@wrap:fw_unit:FMM_FW", """    constexpr int NG = (T + 7) / 8;
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const int tile = u / nseg, seg = u - tile * nseg;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    const float fmm_chs = __fmul_rn(-12582912.0f, hs);       // exact (2 x 11 significant bits): FMM_W
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
    float dacc[NG][2][4];
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    const float* xp = J.X + 8 * j0;
    u32 meta = 0; int cur = -1; bool esc = false;
    auto one = [&](const int j) {
        const int p = j >> 3, w = j & 7, h = w >> 2;
        if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
        if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        const int c = (int)((meta >> (16 + w)) & 1u);
        u32 pk[FMM_PK];
        if (!esc) fw_dec(__ldg(base + ((size_t)p * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);
        else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8, c, hs, pk);
        fw_prod<T, false>(pk, xp, ldx, lane, warp, dacc, a0, a1); xp += 8;
    };
    int j = j0;
    for (; j < j1 && (j & 7); j++) one(j);
    const int jp = j + ((j1 - j) & ~7);
    u32 nx[9];
    // FMM_NOPF = P: a unit of at most P whole pairs reads each pair when it uses it (short FV2-K segments, Inkling: measured
    // faster), a longer one keeps the read-ahead of the next pair (F1); 0 = always read ahead. Same words, same operations.
    const bool pf = FMM_NOPF == 0 || (jp - j) > 8 * FMM_NOPF;
    if (pf && j < jp) {
        const u32* pb = base + (size_t)(j >> 3) * (9 * 32);
#pragma unroll
        for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
    }
    for (; j < jp; j += 8) {
        u32 cw[9];
        if (pf) {
#pragma unroll
            for (int w = 0; w < 9; w++) cw[w] = nx[w];
            if (j + 8 < jp) {
                const u32* pb = base + (size_t)((j >> 3) + 1) * (9 * 32);
#pragma unroll
                for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
            }
        } else {
            const u32* pb = base + (size_t)(j >> 3) * (9 * 32);
#pragma unroll
            for (int w = 0; w < 9; w++) cw[w] = __ldg(pb + w * 32);
        }
        meta = cw[8]; cur = j >> 3;
        if (!__any_sync(0xffffffffu, ((meta >> 24) & 3u) != 0u)) {     // no escaped half in the pair for any lane
            for (int w = 0; w < 8; w++) {
                const int off = 2 * (int)(signed char)((meta >> (8 * (w >> 2))) & 255u) + (int)((meta >> (16 + w)) & 1u);
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)((cw[w] >> (4 * i)) & 15u) + off);
                FMM_FW_FMA8(T)
            }
            continue;
        }
        for (int h = 0; h < 2; h++) {
            // a half with an escaped lane somewhere in the SIMD-group: every lane decodes it with a select (v = esc ?
            // exception byte : vmin + nib), the same U = 2 v + c and weight as fw_dec / fw_dec_esc (no divergence)
            const u32 eh = (meta >> (24 + h)) & 1u;
            if (eh) { rec = ei; ei++; }
            const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
            if (!__any_sync(0xffffffffu, eh != 0u)) {
                for (int q = 0; q < 4; q++) {
                    const int w = 4 * h + q, off = 2 * vmin + (int)((meta >> (16 + w)) & 1u);
                    float wv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)((cw[w] >> (4 * i)) & 15u) + off);
                    FMM_FW_FMA8(T)
                }
                continue;
            }
            const u32* ep = J.exc + (size_t)rec * 8;
            for (int q = 0; q < 4; q++) {
                const int w = 4 * h + q, c = (int)((meta >> (16 + w)) & 1u);
                const u32 e0 = eh ? __ldg(ep + 2 * q) : 0u, e1 = eh ? __ldg(ep + 2 * q + 1) : 0u;
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int ve = (int)(signed char)((((i < 4) ? e0 : e1) >> (8 * (i & 3))) & 255u);
                    const int v = eh ? ve : vmin + (int)((cw[w] >> (4 * i)) & 15u);
                    wv[i] = FMM_W(2 * v + c);
                }
                FMM_FW_FMA8(T)
            }
        }
    }
    for (; j < j1; j++) one(j);
    if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }"""),
    # ---- M10 (Metal only, switch FMM_FWT = env FORMIC_METAL_FWT): F1X4 products of T >= 2 tokens (prefill, speculative
    # verification), SAME bits as fw_unit / FMM_FW. Measured on the M3 (tools/metal/fx_lab_t.metal): at T >= 2 half of the
    # time went into the activation loads (2 float4 per block of 8 weights and per token, the same address for the 32
    # lanes). Here the 8 SIMD-groups of a threadgroup take 8 consecutive tiles of the SAME job and segment, walk its
    # columns together by chunks of 256 and read the T x 256 activations from threadgroup memory, staged once per chunk.
    # Each lane still computes its row with the fw_unit operations in the same column order (same a0 / a1 FMAs, same
    # escape bookkeeping, same head / tail blocks through fw_dec / fw_prod); only where X comes from changes.
    ("FV2_KERNEL_SRC",
     """template <int T, bool TC>
__device__ void fw_kernel_body(const FXLaunch& Ls) {""",
     """#if FMM_FWT
#define FMM_FWT_FMA8(T_, CC) { _Pragma("unroll") for (int t = 0; t < T_; t++) { \
        const float4 xa = fmm_xs[t * 64 + (CC)], xb = fmm_xs[t * 64 + (CC) + 1]; \
        a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]); a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]); \
        a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]); a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]); } }
#endif
// tile >= tiles of the job: the SIMD-group only takes part in the barriers of the chunks
template <int T>
__device__ __forceinline__ void fmm_fwt_unit(const FXJob& J, const int tile, const int seg, const int lane, const int warp, const int tid) {
    __shared__ float4 fmm_xs[(FMM_FWT && T >= 2) ? T * 64 : 1];
#if FMM_FWT
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const bool on = tile < (J.m + 31) / 32;
    const int row = 32 * tile + lane; const bool active = on && row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    const float fmm_chs = __fmul_rn(-12582912.0f, hs);       // exact (2 x 11 significant bits): FMM_W
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)(on ? tile : 0) * J.npairs * 9 * 32 + lane;
    float dacc[1][2][4];
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    u32 meta = 0; int cur = -1; bool esc = false;
    auto one = [&](const int j) {                               // a block by itself (head / tail of a segment): X from device memory
        const int p = j >> 3, w = j & 7, h = w >> 2;
        if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
        if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        const int c = (int)((meta >> (16 + w)) & 1u);
        u32 pk[FMM_PK];
        if (!esc) fw_dec(__ldg(base + ((size_t)p * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);
        else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8, c, hs, pk);
        fw_prod<T, false>(pk, J.X + 8 * j, ldx, lane, warp, dacc, a0, a1);
    };
    for (int cb = (j0 / 32) * 32; cb < j1; cb += 32) {           // chunks of 32 blocks (256 columns), pair-aligned
        const int lo = max(j0, cb), hi = min(j1, cb + 32), nq = 2 * (hi - lo);
        __syncthreads();
        for (int q = tid; q < T * nq; q += 256) {
            const int t = q / nq, c = q - t * nq;
            fmm_xs[t * 64 + 2 * (lo - cb) + c] = __ldg((const float4*)(J.X + (size_t)t * ldx + 8 * lo) + c);
        }
        __syncthreads();
        if (!on) continue;
        int j = lo;
        for (; j < hi && (j & 7); j++) one(j);
        const int jp = j + ((hi - j) & ~7);
        for (; j < jp; j += 8) {
            u32 cw[9];
            const u32* pb = base + (size_t)(j >> 3) * (9 * 32);
#pragma unroll
            for (int w = 0; w < 9; w++) cw[w] = __ldg(pb + w * 32);
            meta = cw[8]; cur = j >> 3;
            const int cc0 = 2 * (j - cb);
            if (!__any_sync(0xffffffffu, ((meta >> 24) & 3u) != 0u)) {
                for (int w = 0; w < 8; w++) {
                    const int off = 2 * (int)(signed char)((meta >> (8 * (w >> 2))) & 255u) + (int)((meta >> (16 + w)) & 1u);
                    float wv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)((cw[w] >> (4 * i)) & 15u) + off);
                    FMM_FWT_FMA8(T, cc0 + 2 * w)
                }
                continue;
            }
            for (int h = 0; h < 2; h++) {
                const u32 eh = (meta >> (24 + h)) & 1u;
                if (eh) { rec = ei; ei++; }
                const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
                if (!__any_sync(0xffffffffu, eh != 0u)) {
                    for (int q = 0; q < 4; q++) {
                        const int w = 4 * h + q, off = 2 * vmin + (int)((meta >> (16 + w)) & 1u);
                        float wv[8];
#pragma unroll
                        for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)((cw[w] >> (4 * i)) & 15u) + off);
                        FMM_FWT_FMA8(T, cc0 + 2 * w)
                    }
                    continue;
                }
                const u32* ep = J.exc + (size_t)rec * 8;
                for (int q = 0; q < 4; q++) {
                    const int w = 4 * h + q, c = (int)((meta >> (16 + w)) & 1u);
                    const u32 e0 = eh ? __ldg(ep + 2 * q) : 0u, e1 = eh ? __ldg(ep + 2 * q + 1) : 0u;
                    float wv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const int ve = (int)(signed char)((((i < 4) ? e0 : e1) >> (8 * (i & 3))) & 255u);
                        const int v = eh ? ve : vmin + (int)((cw[w] >> (4 * i)) & 15u);
                        wv[i] = FMM_W(2 * v + c);
                    }
                    FMM_FWT_FMA8(T, cc0 + 2 * w)
                }
            }
        }
        for (; j < hi; j++) one(j);
    }
    if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }
#endif
}
template <int T, bool TC>
__device__ void fw_kernel_body(const FXLaunch& Ls) {"""),
    ("FV2_KERNEL_SRC", "@wrap:fw_kernel_body:FMM_FWT", """    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if constexpr (T >= 2 && !TC) {
        // groups (job, segment, 8 consecutive tiles); the whole threadgroup walks the same group (uniform barriers)
        int totg = 0;
        for (int k = 0; k < Ls.njobs; k++) totg += (((Ls.job[k].m + 31) / 32 + 7) / 8) * Ls.job[k].nseg;
        for (int g = blockIdx.x; g < totg; g += gridDim.x) {
            int k = 0, gg = g;
            while (gg >= (((Ls.job[k].m + 31) / 32 + 7) / 8) * Ls.job[k].nseg) { gg -= (((Ls.job[k].m + 31) / 32 + 7) / 8) * Ls.job[k].nseg; k++; }
            const int grp = gg / Ls.job[k].nseg, seg = gg - grp * Ls.job[k].nseg;
            fmm_fwt_unit<T>(Ls.job[k], 8 * grp + warp, seg, lane, warp, (int)threadIdx.x);
        }
    } else {
        int tot = 0;
        for (int k = 0; k < Ls.njobs; k++) tot += Ls.job[k].nunits;
        for (int g = blockIdx.x * 8 + warp; g < tot; g += gridDim.x * 8) {
            int j = 0, u = g;
            while (u >= Ls.job[j].nunits) { u -= Ls.job[j].nunits; j++; }
            fw_unit<T, TC>(Ls.job[j], u, lane, warp);
        }
    }"""),
    # ---- M10 (Metal only, switch FMM_MSGBF = env FORMIC_METAL_MSGBF): the message-gate matrices (down / forget / message, BF16 in
    # the package, held as f32 on the GPU) uploaded as their BF16 bits and read through ldw<u16> (exact widening): the same
    # values in the same cdot_w order, half the bytes. The host uploads them the same way (ink_gpu_host.inc, same switch).
    ("INK_KERNEL_SRC", '    const float d = cdot_w<float>(p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);', '#if FMM_MSGBF\n    const float d = cdot_w<u16>((const u16*)p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);\n#else\n    const float d = cdot_w<float>(p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);\n#endif'),
    ("INK_KERNEL_SRC", '    const float f = ink_tanhf(cdot_w<float>(p.fg + (size_t)i * p.R, gd, p.R, lane)), g = ink_tanhf(cdot_w<float>(p.mg + (size_t)i * p.R, gd, p.R, lane));', '#if FMM_MSGBF\n    const float f = ink_tanhf(cdot_w<u16>((const u16*)p.fg + (size_t)i * p.R, gd, p.R, lane)), g = ink_tanhf(cdot_w<u16>((const u16*)p.mg + (size_t)i * p.R, gd, p.R, lane));\n#else\n    const float f = ink_tanhf(cdot_w<float>(p.fg + (size_t)i * p.R, gd, p.R, lane)), g = ink_tanhf(cdot_w<float>(p.mg + (size_t)i * p.R, gd, p.R, lane));\n#endif'),
    ("INK_FAST_SRC", '    const float d = cdot_w<float>(p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);', '#if FMM_MSGBF\n    const float d = cdot_w<u16>((const u16*)p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);\n#else\n    const float d = cdot_w<float>(p.down + (size_t)r * 2 * p.H, p.tmp + (size_t)t * 2 * p.H, 2 * p.H, lane);\n#endif'),
    ("INK_FAST_SRC", '    const float f = ink_tanhf(cdot_w<float>(p.fg + (size_t)i * p.R, gd, p.R, lane)), g = ink_tanhf(cdot_w<float>(p.mg + (size_t)i * p.R, gd, p.R, lane));', '#if FMM_MSGBF\n    const float f = ink_tanhf(cdot_w<u16>((const u16*)p.fg + (size_t)i * p.R, gd, p.R, lane)), g = ink_tanhf(cdot_w<u16>((const u16*)p.mg + (size_t)i * p.R, gd, p.R, lane));\n#else\n    const float f = ink_tanhf(cdot_w<float>(p.fg + (size_t)i * p.R, gd, p.R, lane)), g = ink_tanhf(cdot_w<float>(p.mg + (size_t)i * p.R, gd, p.R, lane));\n#endif'),
    # ---- M10 (Metal only): compact lossless view of the Inkling output gates (kernel ink_dense2c; host switch FORMIC_METAL_OGC)
    ("INK_KERNEL_SRC", '    if (k < na) dense_one(q.a, k, lane);\n    else if (k - na < q.b.rows * q.b.T) dense_one(q.b, k - na, lane);\n}', '    if (k < na) dense_one(q.a, k, lane);\n    else if (k - na < q.b.rows * q.b.T) dense_one(q.b, k - na, lane);\n}\n// ---- Metal only (host switch FORMIC_METAL_OGC, ink_gpu_host.inc): o_proj.gate_proj (BF16) in a compact LOSSLESS view: per value\n// one byte (sign | 7 mantissa bits) + a 4-bit exponent code relative to the row\'s largest exponent em (code 0..14: e = em - code;\n// 15: escape, the full BF16 value in the row\'s escape list, as (column << 16) | bits). Lane-interleaved by blocks of 128\n// columns: word / half-word [blk * 32 + lane] holds the values of columns blk * 128 + 32 q + lane, q = 0..3. The host rebuilds\n// and compares every value with the package\'s BF16 bits before use. The products are cdot_w\'s: s = fma(w, x, s) over the\n// columns lane, lane + 32, ... in increasing order, then the same 8-group shuffle sum -> the same bits as ink_dense2.\nstruct DenseCx { const u32* sm; const u16* nb; const unsigned char* em; const u32* eo; const u32* es; };\nstruct DenseP2X { DenseP a, b; DenseCx c; };\n__device__ __forceinline__ u32 cx_escape(const DenseCx& c, int r, int col) {\n    for (u32 k = c.eo[r]; k < c.eo[r + 1]; k++) { const u32 e = c.es[k]; if ((int)(e >> 16) == col) return e & 0xffffu; }\n    return 0u;\n}\n__device__ __forceinline__ float cdot_cx(const DenseCx& c, int r, const float* b, int n, int lane) {\n    const u32* sm = c.sm + (size_t)r * (n / 4); const u16* nb = c.nb + (size_t)r * (n / 4);\n    const int em = (int)c.em[r];\n    float s = 0.f;\n    for (int blk = 0; blk < n / 128; blk++) {\n        const u32 w4 = sm[blk * 32 + lane], e4 = (u32)nb[blk * 32 + lane];\n        float xv[4];\n#pragma unroll\n        for (int q = 0; q < 4; q++) xv[q] = b[blk * 128 + 32 * q + lane];\n#pragma unroll\n        for (int q = 0; q < 4; q++) {\n            const u32 smq = (w4 >> (8 * q)) & 255u, code = (e4 >> (4 * q)) & 15u;\n            const u32 bits = code != 15u ? (((smq & 128u) << 8) | ((u32)(em - (int)code) << 7) | (smq & 127u)) : cx_escape(c, r, blk * 128 + 32 * q + lane);\n            s = __fmaf_rn(__uint_as_float(bits << 16), xv[q], s);\n        }\n    }\n    const int l = lane & 7;\n    const float v0 = __shfl_sync(0xffffffffu, s, l), v1 = __shfl_sync(0xffffffffu, s, 8 + l), v2 = __shfl_sync(0xffffffffu, s, 16 + l), v3 = __shfl_sync(0xffffffffu, s, 24 + l);\n    const float Lv = __fadd_rn(__fadd_rn(v0, v1), __fadd_rn(v2, v3));\n    float L[8];\n#pragma unroll\n    for (int k = 0; k < 8; k++) L[k] = __shfl_sync(0xffffffffu, Lv, k);\n    return hsum8_(L);\n}\nextern "C" __global__ void __launch_bounds__(256) ink_dense2c(DenseP2X q) {\n    const int lane = threadIdx.x & 31, k = blockIdx.x * 8 + (threadIdx.x >> 5), na = q.a.rows * q.a.T;\n    if (k < na) {\n        const int r = k / q.a.T, t = k % q.a.T;\n        const float v = cdot_cx(q.c, r, q.a.X + (size_t)t * q.a.ldx, q.a.n, lane);\n        if (lane == 0) q.a.Y[(size_t)t * q.a.ldy + r] = q.a.round ? rr(v, q.a.flow) : v;\n    }\n    else if (k - na < q.b.rows * q.b.T) dense_one(q.b, k - na, lane);\n}'),
    # FORMIC_INK_BARN (opt-in): ys[3 * 3072] floats = 36 KB > the 32 KB of an Apple threadgroup; the host uses this kernel
    # only for H <= 2688 on Metal (ink_gpu_host.inc), which fits (Inkling: H = 2304). Same operations.
    ("INK_FAST_SRC", "__shared__ float ys[3 * 3072];", "__shared__ float ys[3 * 2688];"),
    # ---- M10 (Metal only, switch FMM_SMALL = env FORMIC_METAL_SMALL): serial single-thread sections of small kernels spread
    # over threads, SAME values. ink_topk: thread 0 summed the KK scores (kept: 8 ordered adds) and built the ascending-id
    # order table with an O(KK^3) loop; here thread k < KK writes its own slot, weight and counter and ord[rank of idx[k]] = k
    # (ids are distinct: the same table as the serial loop).
    ("INK_KERNEL_SRC",
     """    __syncthreads();
    if (tid == 0) {
        float sum = 0.f; for (int k = 0; k < p.KK; k++) sum = __fadd_rn(sum, s[idx[k]]);
        for (int k = 0; k < p.KK; k++) { p.sel[t * p.KK + k] = idx[k]; p.wt[t * p.KK + k] = __fmul_rn(__fdiv_rn(s[idx[k]], __fadd_rn(sum, 1e-20f)), p.scale); if (p.cnt) atomicAdd(p.cnt + idx[k], 1); }
        for (int r = 0; r < p.KK; r++) {                    // ord[r] = slot of the r-th smallest expert id
            int bs = -1; for (int k = 0; k < p.KK; k++) { int rank = 0; for (int q = 0; q < p.KK; q++) rank += idx[q] < idx[k]; if (rank == r) bs = k; }
            p.ord[t * p.KK + r] = bs;
        }
    }
}""",
     """    __syncthreads();
#if FMM_SMALL
    __shared__ float s_sum;
    if (tid == 0) { float sum = 0.f; for (int k = 0; k < p.KK; k++) sum = __fadd_rn(sum, s[idx[k]]); s_sum = sum; }
    __syncthreads();
    if (tid < p.KK) {
        const int k = tid, e = idx[k];
        p.sel[t * p.KK + k] = e; p.wt[t * p.KK + k] = __fmul_rn(__fdiv_rn(s[e], __fadd_rn(s_sum, 1e-20f)), p.scale); if (p.cnt) atomicAdd(p.cnt + e, 1);
        int rank = 0; for (int q = 0; q < p.KK; q++) rank += idx[q] < e;
        p.ord[t * p.KK + rank] = k;
    }
#else
    if (tid == 0) {
        float sum = 0.f; for (int k = 0; k < p.KK; k++) sum = __fadd_rn(sum, s[idx[k]]);
        for (int k = 0; k < p.KK; k++) { p.sel[t * p.KK + k] = idx[k]; p.wt[t * p.KK + k] = __fmul_rn(__fdiv_rn(s[idx[k]], __fadd_rn(sum, 1e-20f)), p.scale); if (p.cnt) atomicAdd(p.cnt + idx[k], 1); }
        for (int r = 0; r < p.KK; r++) {                    // ord[r] = slot of the r-th smallest expert id
            int bs = -1; for (int k = 0; k < p.KK; k++) { int rank = 0; for (int q = 0; q < p.KK; q++) rank += idx[q] < idx[k]; if (rank == r) bs = k; }
            p.ord[t * p.KK + r] = bs;
        }
    }
#endif
}"""),
    # FMM_SMALL: warp dot products / sums of squares of the small Inkling kernels: the loads of 8 consecutive iterations are
    # issued first, then the SAME FMAs / adds in the same order (one simdgroup per vector cannot hide the memory latency
    # of a load-then-FMA loop on Apple GPUs); the 32-lane partial sums: 32 shuffles first, then the same ordered adds.
    ("INK_KERNEL_SRC",
     """    for (; i + 32 <= n; i += 32) s = __fmaf_rn(ldw(a, i + lane), b[i + lane], s);
    for (; i < n; i += 8) if (lane < 8) s = __fmaf_rn(ldw(a, i + lane), b[i + lane], s);""",
     """#if FMM_SMALL
    for (; i + 256 <= n; i += 256) {
        float va[8], vb[8];
#pragma unroll
        for (int k = 0; k < 8; k++) { va[k] = ldw(a, i + 32 * k + lane); vb[k] = b[i + 32 * k + lane]; }
#pragma unroll
        for (int k = 0; k < 8; k++) s = __fmaf_rn(va[k], vb[k], s);
    }
#endif
    for (; i + 32 <= n; i += 32) s = __fmaf_rn(ldw(a, i + lane), b[i + lane], s);
    for (; i < n; i += 8) if (lane < 8) s = __fmaf_rn(ldw(a, i + lane), b[i + lane], s);"""),
    ("INK_KERNEL_SRC",
     """    float p = 0.f;
    for (int i = lane; i < n; i += 32) p = __fadd_rn(p, __fmul_rn(x[i], x[i]));
    float s = 0.f;
    for (int k = 0; k < 32; k++) { const float pk = __shfl_sync(0xffffffffu, p, k); s = k == 0 ? pk : __fadd_rn(s, pk); }
    return s;""",
     """    float p = 0.f;
    int i = lane;
#if FMM_SMALL
    for (; i + 224 < n; i += 256) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) v[k] = x[i + 32 * k];
#pragma unroll
        for (int k = 0; k < 8; k++) p = __fadd_rn(p, __fmul_rn(v[k], v[k]));
    }
#endif
    for (; i < n; i += 32) p = __fadd_rn(p, __fmul_rn(x[i], x[i]));
    float s = 0.f;
#if FMM_SMALL
    float pv[32];
#pragma unroll
    for (int k = 0; k < 32; k++) pv[k] = __shfl_sync(0xffffffffu, p, k);
    s = pv[0];
#pragma unroll
    for (int k = 1; k < 32; k++) s = __fadd_rn(s, pv[k]);
#else
    for (int k = 0; k < 32; k++) { const float pk = __shfl_sync(0xffffffffu, p, k); s = k == 0 ? pk : __fadd_rn(s, pk); }
#endif
    return s;"""),
    # FMM_SMALL (F1): g_add_norm runs one SIMD-group per token over the whole row; its three loops waited for every load.
    # Loads of 8 iterations issued first, then the same element-wise operations / the same ordered sum of squares.
    ("GRAPH_KERNEL_SRC",
     """    float p = 0.f;
    for (int i = lane; i < n; i += 32) { float v = __fmul_rn(x[i], x[i]); p = __fadd_rn(p, v); }
    float s = 0.f;
    for (int k = 0; k < 32; k++) { float pk = __shfl_sync(0xffffffffu, p, k); s = (k == 0) ? pk : __fadd_rn(s, pk); }
    return s;""",
     """    float p = 0.f;
    int i = lane;
#if FMM_SMALL
    for (; i + 224 < n; i += 256) {
        float xv[8];
#pragma unroll
        for (int k = 0; k < 8; k++) xv[k] = x[i + 32 * k];
#pragma unroll
        for (int k = 0; k < 8; k++) { float v = __fmul_rn(xv[k], xv[k]); p = __fadd_rn(p, v); }
    }
#endif
    for (; i < n; i += 32) { float v = __fmul_rn(x[i], x[i]); p = __fadd_rn(p, v); }
    float s = 0.f;
#if FMM_SMALL
    float pv[32];
#pragma unroll
    for (int k = 0; k < 32; k++) pv[k] = __shfl_sync(0xffffffffu, p, k);
    s = pv[0];
#pragma unroll
    for (int k = 1; k < 32; k++) s = __fadd_rn(s, pv[k]);
#else
    for (int k = 0; k < 32; k++) { float pk = __shfl_sync(0xffffffffu, p, k); s = (k == 0) ? pk : __fadd_rn(s, pk); }
#endif
    return s;"""),
    ("GRAPH_KERNEL_SRC",
     """    if (O) { const float* o = O + (size_t)t * n; for (int i = lane; i < n; i += 32) h[i] = bf16r(__fadd_rn(h[i], o[i])); }
    __syncwarp();
    const float ss = warp_sumsq32(h, n, lane);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
    if (y) for (int i = lane; i < n; i += 32) y[i] = bf16r(__fmul_rn(__fmul_rn(h[i], r), __fadd_rn(1.0f, w[i])));""",
     """#if FMM_SMALL
    if (O) {
        const float* o = O + (size_t)t * n; int i = lane;
        for (; i + 224 < n; i += 256) {
            float hv[8], ov[8];
#pragma unroll
            for (int k = 0; k < 8; k++) { hv[k] = h[i + 32 * k]; ov[k] = o[i + 32 * k]; }
#pragma unroll
            for (int k = 0; k < 8; k++) h[i + 32 * k] = bf16r(__fadd_rn(hv[k], ov[k]));
        }
        for (; i < n; i += 32) h[i] = bf16r(__fadd_rn(h[i], o[i]));
    }
#else
    if (O) { const float* o = O + (size_t)t * n; for (int i = lane; i < n; i += 32) h[i] = bf16r(__fadd_rn(h[i], o[i])); }
#endif
    __syncwarp();
    const float ss = warp_sumsq32(h, n, lane);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)n), eps)));
#if FMM_SMALL
    if (y) {
        int i = lane;
        for (; i + 224 < n; i += 256) {
            float hv[8], wv[8];
#pragma unroll
            for (int k = 0; k < 8; k++) { hv[k] = h[i + 32 * k]; wv[k] = w[i + 32 * k]; }
#pragma unroll
            for (int k = 0; k < 8; k++) y[i + 32 * k] = bf16r(__fmul_rn(__fmul_rn(hv[k], r), __fadd_rn(1.0f, wv[k])));
        }
        for (; i < n; i += 32) y[i] = bf16r(__fmul_rn(__fmul_rn(h[i], r), __fadd_rn(1.0f, w[i])));
    }
#else
    if (y) for (int i = lane; i < n; i += 32) y[i] = bf16r(__fmul_rn(__fmul_rn(h[i], r), __fadd_rn(1.0f, w[i])));
#endif"""),
    # cp.async expert kernels (FORMIC_INK_FWP, opt-in, measured slower than fw on the RTX 2050): not ported (no cp.async
    # in Metal, mandate). The entry points stay so that the module loads; the Metal backend refuses FORMIC_INK_FWP.
    ("INK_GROUP_SRC", "@body:fwp_body", """{ }"""),
    # Inkling sampling: the rest mass summed in double -> float-float (TwoSum) sum in the same tree order, written as
    # the IEEE double of hi + lo (Metal has no double). Candidates, max and count are unchanged. Deviation: the rest mass
    # is ~1e-15 relative from CUDA's (expf of Metal != CUDA's anyway); it never touches the logits (addendum G).
    ("INK_KERNEL_SRC",
     """    __shared__ float v[1024]; __shared__ double d[1024]; __shared__ int cnt;""",
     """    __shared__ float v[1024]; __shared__ float d[1024]; __shared__ float dl[1024]; __shared__ int cnt;"""),
    ("INK_KERNEL_SRC",
     """    double so = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float z = __fmul_rn(__fsub_rn(x[i], m), invT);
        if (z >= -cut) { const int q = atomicAdd(&cnt, 1); if (q < cap) { ci[q] = i; cv[q] = x[i]; } }
        else so += (double)expf(z);
    }
    d[tid] = so; __syncthreads();
    for (int o = 512; o > 0; o >>= 1) { if (tid < o) d[tid] += d[tid + o]; __syncthreads(); }
    if (tid == 0) { *(int*)out = cnt; *(float*)(out + 4) = m; *(double*)(out + 8) = d[0]; }""",
     """    float so = 0.f, sol = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float z = __fmul_rn(__fsub_rn(x[i], m), invT);
        if (z >= -cut) { const int q = atomicAdd(&cnt, 1); if (q < cap) { ci[q] = i; cv[q] = x[i]; } }
        else _fm_dd_add(so, sol, expf(z), 0.f);
    }
    d[tid] = so; dl[tid] = sol; __syncthreads();
    for (int o = 512; o > 0; o >>= 1) { if (tid < o) { float h = d[tid], l = dl[tid]; _fm_dd_add(h, l, d[tid + o], dl[tid + o]); d[tid] = h; dl[tid] = l; } __syncthreads(); }
    if (tid == 0) { *(int*)out = cnt; *(float*)(out + 4) = m; *(unsigned long long*)(out + 8) = _fm_dd_to_d_bits(d[0], dl[0]); }"""),
    # F1 device selection: same treatment of the softmax denominator (draft confidence only)
    ("GRAPH_KERNEL_SRC2",
     """    __shared__ float sv[1024]; __shared__ int si[1024]; __shared__ double sd[1024];""",
     """    __shared__ float sv[1024]; __shared__ int si[1024]; __shared__ float sd[1024]; __shared__ float sdl[1024];"""),
    ("GRAPH_KERNEL_SRC2",
     """    double se = 0.0;
    for (int i = tid; i < n; i += bs) se += (double)expf(l[i] - mx);
    sd[tid] = se; __syncthreads();
    for (int s = bs >> 1; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid + s]; __syncthreads(); }""",
     """    float se = 0.f, sel = 0.f;
    for (int i = tid; i < n; i += bs) _fm_dd_add(se, sel, expf(l[i] - mx), 0.f);
    sd[tid] = se; sdl[tid] = sel; __syncthreads();
    for (int s = bs >> 1; s > 0; s >>= 1) { if (tid < s) { float h = sd[tid], q = sdl[tid]; _fm_dd_add(h, q, sd[tid + s], sdl[tid + s]); sd[tid] = h; sdl[tid] = q; } __syncthreads(); }"""),
    ("GRAPH_KERNEL_SRC2",
     """const unsigned long long sb = (unsigned long long)__double_as_longlong(sd[0]);""",
     """const unsigned long long sb = _fm_dd_to_d_bits(sd[0], sdl[0]);"""),
    # exact pruned lm_head (FORMIC_PRUNE, opt-in, OFF by default): its bounds need double and directed rounding, which
    # Metal lacks. Metal version: no candidate list and the fallback flag raised -> the host recomputes the whole head
    # exactly (the documented fallback path of addendum G: bit-identical, no gain). Whole-body replacements.
    ("FV2_KERNEL_SRC", "@body:g_rownorm", """{
    const int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= J.m) return;
    rn[r] = __int_as_float(0x7f800000);
}"""),
    ("FV2_KERNEL_SRC", "@body:g_prune_cand", """{
    const int t = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) { count[t] = 0; atomicOr(flag, 1); }
}"""),
    # ---- Apple M5 Max (2026-12-18): the Gated DeltaNet of the block reading in three kernels (q4_gdp, q4_gdr / q4_gdrf, q4_gdo)
    # was kept for CUDA; on Metal the single kernel q4_gdn was 24 % of the GPU time of a prompt reading. Same sources: only the
    # guard changes (the state column in registers, Q4_SREG, is already what q4_gdn does on Metal).
    # ---- and the dense QSA attention of a stage (q4_gblock_layer, Metal only; not bit-identical, like q4_atc of the Tensor-Core
    # path): scores of every (row, head) against the keys [0, L) by one product on the matrix units, softmax over the visible
    # keys here (q4_asd, probabilities written as bf16 in a row of L zeros), values by a second product, output gate (q4_aog).
    # q4_aqb: the queries as bf16, by kv head ([nkv][rows * rq][hd]).
    ("Q4_KERNEL_SRC", "#if __CUDA_ARCH__ > 0 && Q4_SREG\nstruct GdpP {", """struct AsdP { const float* Qr; u16* Qb; const float* S; u16* P; const int* vis; const int* nvis; int ldvis; const int* pos; int rows, nh, nkv, hd, L; float scale; };
extern "C" __global__ void __launch_bounds__(256) q4_aqb(AsdP p) {
    const int b = blockIdx.x, rq = p.nh / p.nkv, to = b / p.nh, h = b % p.nh, g = h / rq, hq = h % rq, i = threadIdx.x;
    p.Qb[(((size_t)g * p.rows + to) * rq + hq) * p.hd + i] = (u16)(__float_as_uint(bf16r(p.Qr[((size_t)to * p.nh + h) * p.hd + i])) >> 16);
}
extern "C" __global__ void __launch_bounds__(256) q4_asd(AsdP p) {
    const int b = blockIdx.x, rq = p.nh / p.nkv, to = b / p.nh, h = b % p.nh, g = h / rq, hq = h % rq, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int e = p.pos[0] + to; const int* vis = p.vis ? p.vis + (size_t)to * p.ldvis : 0; const int nk = vis ? p.nvis[to] : e + 1;
    const size_t o = (((size_t)g * p.rows + to) * rq + hq) * (size_t)p.L;
    const float* S = p.S + o; u16* P = p.P + o;
    __shared__ float ex[Q4_MAXK]; __shared__ float wmx[32]; __shared__ float wsm[32];
    float mx = -__int_as_float(0x7f800000);
    for (int r = tid; r < nk; r += blockDim.x) { const float v = __fmul_rn(S[vis ? vis[r] : r], p.scale); ex[r] = v; mx = fmaxf(mx, v); }
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) mx = fmaxf(mx, __shfl_sync(0xffffffffu, mx, lane ^ q));
    if (lane == 0) wmx[warp] = mx;
    __syncthreads();
    mx = wmx[0];
    for (int w = 1; w < nw; w++) mx = fmaxf(mx, wmx[w]);
    float sm = 0.f;
    for (int r = tid; r < nk; r += blockDim.x) { const float x = fm_expf(__fsub_rn(ex[r], mx)); ex[r] = x; sm = __fadd_rn(sm, x); }
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) sm = __fadd_rn(sm, __shfl_sync(0xffffffffu, sm, lane ^ q));
    if (lane == 0) wsm[warp] = sm;
    __syncthreads();
    float den = wsm[0];
    for (int w = 1; w < nw; w++) den = __fadd_rn(den, wsm[w]);
    for (int r = tid; r < nk; r += blockDim.x) P[vis ? vis[r] : r] = (u16)(__float_as_uint(bf16r(__fdiv_rn(ex[r], den))) >> 16);
}
struct AogP { const float* O; QRed q; float* core; int ldcore, rows, nh, nkv, hd; };
extern "C" __global__ void __launch_bounds__(512) q4_aog(AogP p) {
    const int b = blockIdx.x, rq = p.nh / p.nkv, to = b / p.nh, h = b % p.nh, g = h / rq, hq = h % rq, hd = p.hd, i = threadIdx.x;
    const float acc = p.O[(((size_t)g * p.rows + to) * rq + hq) * hd + i];
    const float gate = qred(p.q, to, h * 2 * hd + hd + i);
    p.core[(size_t)to * p.ldcore + (size_t)h * hd + i] = bf16r(__fmul_rn(bf16r(acc), bf16r(fm_sigmoidf(gate))));
}
#if Q4_SREG
struct GdpP {"""),
    # ---- the delta rule of the block reading for Apple GPUs (q4_gdrm, the fast one: not bit-identical, as q4_gdrf). q4_gdrf keeps
    # the 128 values of a state column in one thread: on an Apple M5 Max a launch of 256 tokens took 1.16 ms (4.5 us per token and
    # layer), a fifth of the GPU time of a prompt reading. Here a column is held by 4 threads of the same SIMD-group (32 values
    # each, lane = 8 * quarter + column) and the two dot products are reduced by shuffles: 0.18 ms (outils/lab/gdr_lab.py).
    # Grid: value heads * vd / (8 * SIMD-groups per block); key dimension 128 only (the host checks).
    # ---- A2 (Metal only, FMM_ROUTE = env FORMIC_METAL_ROUTE): q4_route, see the comment in the patched text
    ("Q4_KERNEL_SRC", """    for (int e = tid; e < E; e += blockDim.x) {
        const float v = pr[e]; int rank = 0;
        for (int f = 0; f < E; f++) { const float w = pr[f]; rank += (w > v) || (w == v && f < e); }
        if (rank < K) { idx[rank] = e; pk[rank] = v; }
    }
    __syncthreads();
    // the gate logit of the shared expert, by the last warp while the first threads write the selection
    if (warp == nw - 1) { const float d = bf16r(q4_cdot(p.sgw, x, H, lane)); if (lane == 0) p.sgv[t] = d; }""", """#if FMM_ROUTE
    // Apple GPUs (FMM_ROUTE = env FORMIC_METAL_ROUTE): bit 1, the gate logit of the shared expert by the last warp WHILE the
    // others rank the experts (when it has none to rank); bit 2, the rank of an expert counted by two neighbour threads, each over
    // half of the experts, added by a shuffle (integer counts: the same ranks). Same values, same writes.
    const bool early = (FMM_ROUTE & 1) && E <= (int)blockDim.x - 32;
    int per = 1;                                            // threads per expert: 2, 4 or 8 when they fit in the block
    if (FMM_ROUTE & 2) while (per < 8 && E % (2 * per) == 0 && (2 * per * E) % 32 == 0 && 2 * per * E <= (int)blockDim.x - (early ? 32 : 0)) per *= 2;
    if (early && warp == nw - 1) { const float d = bf16r(q4_cdot(p.sgw, x, H, lane)); if (lane == 0) p.sgv[t] = d; }
    if (per > 1) {
        if (tid < per * E) {
            const int e = tid / per, h = tid - e * per, len = E / per, f0 = h * len, f1 = f0 + len; const float v = pr[e]; int rk = 0;
            for (int f = f0; f < f1; f++) { const float w = pr[f]; rk += (w > v) || (w == v && f < e); }
            for (int o = 1; o < per; o <<= 1) rk += __shfl_xor_sync(0xffffffffu, rk, o);
            if (h == 0 && rk < K) { idx[rk] = e; pk[rk] = v; }
        }
    } else {
        for (int e = tid; e < E; e += blockDim.x) {
            const float v = pr[e]; int rank = 0;
            for (int f = 0; f < E; f++) { const float w = pr[f]; rank += (w > v) || (w == v && f < e); }
            if (rank < K) { idx[rank] = e; pk[rank] = v; }
        }
    }
    __syncthreads();
    if (!early && warp == nw - 1) { const float d = bf16r(q4_cdot(p.sgw, x, H, lane)); if (lane == 0) p.sgv[t] = d; }
#else
    for (int e = tid; e < E; e += blockDim.x) {
        const float v = pr[e]; int rank = 0;
        for (int f = 0; f < E; f++) { const float w = pr[f]; rank += (w > v) || (w == v && f < e); }
        if (rank < K) { idx[rank] = e; pk[rank] = v; }
    }
    __syncthreads();
    // the gate logit of the shared expert, by the last warp while the first threads write the selection
    if (warp == nw - 1) { const float d = bf16r(q4_cdot(p.sgw, x, H, lane)); if (lane == 0) p.sgv[t] = d; }
#endif"""),
    ("Q4_KERNEL_SRC", "struct GdoP {", """extern "C" __global__ void __launch_bounds__(256) q4_gdrm(GdrP p) {
    const int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5, nsg = blockDim.x >> 5, vd = p.vd, kd = p.kd, nv = p.nv, cpg = 8 * nsg, gph = vd / cpg;
    const int h = blockIdx.x / gph, j = (blockIdx.x - h * gph) * cpg + sg * 8 + (lane & 7), qd = lane >> 3, kh = h / (nv / p.nk), KD = p.nk * kd, NV = nv * vd;
    __shared__ float qs[Q4_GDR_TB * 128], ks[Q4_GDR_TB * 128];
    float* Sg = p.ssm + (size_t)h * kd * vd + j + (size_t)(qd * 32) * vd;
    float Sr[32];
#pragma unroll
    for (int i = 0; i < 32; i++) Sr[i] = Sg[(size_t)i * vd];
    for (int t0 = 0; t0 < p.T; t0 += Q4_GDR_TB) {
        const int nt = min(Q4_GDR_TB, p.T - t0);
        __syncthreads();
        for (int i = tid; i < nt * 128; i += blockDim.x) {
            const int u = i / 128, c = i - u * 128; const size_t o = (size_t)(t0 + u) * KD + kh * kd + c;
            qs[i] = p.gq[o]; ks[i] = p.gk[o];
        }
        __syncthreads();
        for (int u = 0; u < nt; u++) {
            const int t = t0 + u; const float* kk = ks + u * 128 + qd * 32; const float* qq = qs + u * 128 + qd * 32;
            const float dec = p.gg[((size_t)t * nv + h) * 2], bt = p.gg[((size_t)t * nv + h) * 2 + 1], av = p.gv[(size_t)t * NV + h * vd + j];
            float k4[4] = { 0.f, 0.f, 0.f, 0.f }, o4[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int i = 0; i < 32; i++) { Sr[i] *= dec; k4[i & 3] = fmaf(Sr[i], kk[i], k4[i & 3]); }
            float kv = (k4[0] + k4[1]) + (k4[2] + k4[3]);
            kv += __shfl_sync(0xffffffffu, kv, lane ^ 8); kv += __shfl_sync(0xffffffffu, kv, lane ^ 16);     // the 4 quarters of the column
            const float dl = (av - kv) * bt;
#pragma unroll
            for (int i = 0; i < 32; i++) { Sr[i] = fmaf(kk[i], dl, Sr[i]); o4[i & 3] = fmaf(Sr[i], qq[i], o4[i & 3]); }
            float oo = (o4[0] + o4[1]) + (o4[2] + o4[3]);
            oo += __shfl_sync(0xffffffffu, oo, lane ^ 8); oo += __shfl_sync(0xffffffffu, oo, lane ^ 16);
            if (qd == 0) p.go[(size_t)t * NV + h * vd + j] = oo;
        }
    }
#pragma unroll
    for (int i = 0; i < 32; i++) Sg[(size_t)i * vd] = Sr[i];
}
struct GdoP {"""),
    # ---- q4_grp on Metal, the starts of the groups and of the pairs of each expert: one thread added the counts of the 256 experts one
    # after the other (about 10 us of the 18 us of a launch on an Apple M5 Max). FMM_GRPS (env FORMIC_METAL_GRPS, default 1): the
    # same integer prefix sums inside each SIMD-group by shuffles, then across the SIMD-groups (one thread per expert).
    ("Q4_KERNEL_SRC", "    if (tid == 0) { int g = 0, q = 0; for (int e = 0; e < p.E; e++) { gb[e] = g; pb[e] = q; g += (cnt[e] + GS - 1) / GS; q += cnt[e]; } p.grp[0] = g; }",
     """    if (FMM_GRPS && p.E <= (int)blockDim.x) {
        const int e = tid; const int gq = e < p.E ? (cnt[e] + GS - 1) / GS : 0, cq = e < p.E ? cnt[e] : 0;
        int gs = gq, cs = cq;                               // inclusive sums inside the SIMD-group
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, cs, o); if (lane >= o) { gs += a; cs += b; } }
        if (lane == 31) { wc[0][warp] = gs; wc[1][warp] = cs; }
        __syncthreads();
        int g0 = 0, q0 = 0;
        for (int w = 0; w < warp; w++) { g0 += wc[0][w]; q0 += wc[1][w]; }
        if (e < p.E) { gb[e] = g0 + gs - gq; pb[e] = q0 + cs - cq; }
        if (tid == (int)blockDim.x - 1) p.grp[0] = g0 + gs;
    } else if (tid == 0) { int g = 0, q = 0; for (int e = 0; e < p.E; e++) { gb[e] = g; pb[e] = q; g += (cnt[e] + GS - 1) / GS; q += cnt[e]; } p.grp[0] = g; }"""),
    # ---- q4_grp on Metal (no __match_any_sync): every thread scanned the whole pair list for its expert, 1 ms per launch on an
    # Apple M5 Max with blocks of 2 048 rows (24 576 pairs), 5.5 % of the GPU time of a prompt reading. Here every thread
    # places its own pairs with a shared atomic counter per expert. The pairs of an expert are then in any order: the result
    # of a pair does not depend on its place in its group (same weights, same sums).
    ("Q4_KERNEL_SRC", """    {
        for (int e = tid; e < p.E; e += blockDim.x) {
            const int c = cnt[e];
            if (!c) continue;
            int j = 0;
            for (int k = 0; k < p.np && j < c; k++) if (p.sel[k] == e) { pairs[pb[e] + j] = k; j++; }
        }
    }
}""", """    {
        for (int e = tid; e < p.E; e += blockDim.x) cnt[e] = 0;                 // (the groups are written: the counts become the fill marks)
        __syncthreads();
        for (int k = tid; k < p.np; k += blockDim.x) { const int e = p.sel[k]; if (okx[e]) { const int j = atomicAdd(&cnt[e], 1); pairs[pb[e] + j] = k; } }
    }
}"""),    # ---- DIAGNOSTIC (FORMIC_Q4_READ_Q8SIM=1, Metal): the inputs of the dense products of the fast reading rounded to 8 bits per
    # row (255 levels of the row's largest magnitude) before they are written as bf16: what activations in 8-bit integers would
    # cost in fidelity, measured before any 8-bit path is built. Grid: one block per row.
    ("Q4_KERNEL_SRC", "// fp32 rows (stride ldx) -> bf16 rows (stride n), the inputs of a cuBLAS product\n", """extern "C" __global__ void __launch_bounds__(256) q4_tobq(const float* X, int ldx, u16* Xb, int n, int rows) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float wm[8];
    const float* x = X + (size_t)r * ldx; float mx = 0.f;
    for (int k = tid; k < n; k += blockDim.x) mx = fmaxf(mx, fabsf(x[k]));
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) mx = fmaxf(mx, __shfl_sync(0xffffffffu, mx, lane ^ q));
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    mx = wm[0];
    for (int w = 1; w < nw; w++) mx = fmaxf(mx, wm[w]);
    const float sc = mx > 0.f ? 127.f / mx : 0.f, inv = mx / 127.f;
    for (int k = tid; k < n; k += blockDim.x) Xb[(size_t)r * n + k] = (u16)(__float_as_uint(bf16r(floorf(x[k] * sc + 0.5f) * inv)) >> 16);
}
// fp32 rows (stride ldx) -> bf16 rows (stride n), the inputs of a cuBLAS product
"""),    # ---- q4_tobf for Apple GPUs: four values per load and one division per four values (the CUDA loop divides per value; on an
    # Apple M5 Max the conversion was 7 % of the GPU time of a prompt reading). Same values.
    ("Q4_KERNEL_SRC", "@body:q4_tobf", """{
    if ((n & 3) == 0 && (ldx & 3) == 0) {
        const size_t n4 = (size_t)(n >> 2), tot4 = (size_t)rows * n4;
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot4; i += (size_t)gridDim.x * blockDim.x) {
            const size_t r = i / n4, k = (i - r * n4) * 4;
            const float4 v = __ldg((const float4*)(X + r * ldx + k)); u16* o = Xb + r * n + k;
            o[0] = (u16)(__float_as_uint(bf16r(v.x)) >> 16); o[1] = (u16)(__float_as_uint(bf16r(v.y)) >> 16);
            o[2] = (u16)(__float_as_uint(bf16r(v.z)) >> 16); o[3] = (u16)(__float_as_uint(bf16r(v.w)) >> 16);
        }
        return;
    }
    const size_t tot = (size_t)rows * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / n, k = i - r * n;
        Xb[i] = (u16)(__float_as_uint(bf16r(X[r * ldx + k])) >> 16);
    }
}"""),    # ---- DIAGNOSTIC (FORMIC_Q4_READ_W8SIM=1, Metal): the bf16 copies of the weights rounded to 8 bits per row (255 levels of the
    # row's largest magnitude), in place: what weights in 8-bit integers would cost. Grid: one block per row.
    ("Q4_KERNEL_SRC", "// DIAGNOSTIC anchor: 8-bit weights\n", """extern "C" __global__ void __launch_bounds__(256) q4_w8sim(u16* W, int n) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float wm[8];
    u16* w = W + ((size_t)blockIdx.x + (size_t)blockIdx.y * gridDim.x) * n; float mx = 0.f;
    for (int k = tid; k < n; k += blockDim.x) mx = fmaxf(mx, fabsf(q4_bf(w[k])));
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) mx = fmaxf(mx, __shfl_sync(0xffffffffu, mx, lane ^ q));
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    mx = wm[0];
    for (int i = 1; i < nw; i++) mx = fmaxf(mx, wm[i]);
    const float sc = mx > 0.f ? 127.f / mx : 0.f, inv = mx / 127.f;
    for (int k = tid; k < n; k += blockDim.x) w[k] = (u16)(__float_as_uint(bf16r(floorf(q4_bf(w[k]) * sc + 0.5f) * inv)) >> 16);
}
"""),    # ---- FX6 unit for Apple GPUs (switch FMM_FW6 = env FORMIC_METAL_FW6, default 1), SAME bits as fw6_unit. The dense products of
    # Formic V2 Flash (q4_fw6_t*) were 31 % of a decoding pass on an Apple M5 Max and had no Metal variant: the 48 bits of a
    # block were handled as one 64-bit value and each weight built by an integer -> float conversion and a product. Here the
    # codes are cut out of two 32-bit words, already doubled, and the weight is one exact fma on the float whose bits are
    # 0x4B400000 + 2 v + c (FMM_W of the F1X4 unit: (2 v + c) * hs is exact in fp32 -- 13 x 11 significant bits). Same
    # accumulators, same order (FMM_FW_FMA8), same epilogue.
    ("Q4_KERNEL_SRC", "template <int T, bool TC = false>\n__device__ __forceinline__ void fw6_unit(const FXJob& J, const int u, const int lane) {",
     """#define FMM_WB(B_) fmm_r3w(__fmaf_rn(__uint_as_float(B_), hs, fmm_chs))
#define FMM_FW6_BLK(LO, HI, W_) { \\
        const int h_ = (W_) >> 2, q_ = (W_) & 3, c_ = (int)((meta >> (W_)) & 1u); \\
        if (!esc) { \\
            const int vmin_ = h_ ? ((int)meta >> 21) : ((int)(meta << 11) >> 21); \\
            const u32 mb_ = 0x4B400000u + (u32)(2 * vmin_ + c_); \\
            const u32 f0_ = (q_ & 1) ? (((LO) >> 16) | ((HI) << 16)) : (LO), f1_ = (q_ & 1) ? ((HI) >> 16) : ((HI) & 0xffffu); \\
            wv[0] = FMM_WB(mb_ + ((f0_ << 1) & 126u)); wv[1] = FMM_WB(mb_ + ((f0_ >> 5) & 126u)); wv[2] = FMM_WB(mb_ + ((f0_ >> 11) & 126u)); \\
            wv[3] = FMM_WB(mb_ + ((f0_ >> 17) & 126u)); wv[4] = FMM_WB(mb_ + ((f0_ >> 23) & 126u)); \\
            wv[5] = FMM_WB(mb_ + (((f0_ >> 29) & 6u) | ((f1_ & 15u) << 3))); wv[6] = FMM_WB(mb_ + ((f1_ >> 3) & 126u)); wv[7] = FMM_WB(mb_ + ((f1_ >> 9) & 126u)); \\
        } else { \\
            const short* e_ = (const short*)(jexc + (size_t)rec * 16) + q_ * 8; \\
            _Pragma("unroll") for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)e_[i] + c_); \\
        } \\
        FMM_FW_FMA8(T) }
#define FMM_FW6_ONE(J_) { \\
        const int p_ = (J_) >> 3, w_ = (J_) & 7, hh_ = w_ >> 2, qq_ = w_ & 3, wi_ = 6 * hh_ + qq_ + (qq_ >> 1); \\
        if (p_ != cur) { meta = __ldg(base + ((size_t)p_ * 13 + 12) * 32); cur = p_; } \\
        if ((J_) == j0 || ((J_) & 3) == 0) { esc = (meta >> (8 + hh_)) & 1u; if (esc) { rec = ei; ei++; } } \\
        u32 lo_ = 0u, hi_ = 0u; \\
        if (!esc) { lo_ = __ldg(base + ((size_t)p_ * 13 + wi_) * 32); hi_ = __ldg(base + ((size_t)p_ * 13 + wi_ + 1) * 32); } \\
        FMM_FW6_BLK(lo_, hi_, w_) }
template <int T, bool TC = false>
__device__ __forceinline__ void fw6_unit(const FXJob& J, const int u, const int lane) {"""),
    ("Q4_KERNEL_SRC", "@wrap:fw6_unit:FMM_FW6", """    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const int tile = u / nseg, seg = u - tile * nseg;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    const float fmm_chs = __fmul_rn(-12582912.0f, hs);       // exact: FMM_W
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)tile * J.npairs * 13 * 32 + lane;
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    const float* xp = J.X + 8 * j0;
    u32 meta = 0; int cur = -1; bool esc = false;
    const u32* jexc = J.exc;                                 // (the macros name locals only: the Metal translation rewrites J)
    float wv[8];
    int j = j0;
    for (; j < j1 && (j & 7); j++) FMM_FW6_ONE(j)
    const int jp = j + ((j1 - j) & ~7);
    u32 nx[13];
    if (j < jp) {
        const u32* pb = base + (size_t)(j >> 3) * (13 * 32);
#pragma unroll
        for (int k = 0; k < 13; k++) nx[k] = __ldg(pb + k * 32);
    }
    for (; j < jp; j += 8) {
        u32 cw[13];
#pragma unroll
        for (int k = 0; k < 13; k++) cw[k] = nx[k];
        if (j + 8 < jp) {                                           // next pair requested before this one is computed
            const u32* pb = base + (size_t)((j >> 3) + 1) * (13 * 32);
#pragma unroll
            for (int k = 0; k < 13; k++) nx[k] = __ldg(pb + k * 32);
        }
        meta = cw[12]; cur = j >> 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esc = (meta >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; }
#pragma unroll
            for (int q = 0; q < 4; q++) { const int wi = 6 * h + q + (q >> 1); FMM_FW6_BLK(cw[wi], cw[wi + 1], 4 * h + q) }
        }
    }
    for (; j < j1; j++) FMM_FW6_ONE(j)
    if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }
"""),    # ---- q4_seg (the FX8 product inside q4_hcu) on Apple GPUs: FMM_SEG = env FORMIC_METAL_SEG, default 1. It kept two pairs of 18 words
    # ahead of the one it computes (54 words live with the accumulators of the T tokens). 1: each pair read when it is used;
    # 2: one pair ahead; 0: two pairs, as CUDA. Same words, same operations: same bits. Apple M5 Max: -1 % on a pass.
    ("Q4_KERNEL_SRC", "    u32 nx[2][18];                                              // the next two pairs are requested before this one is computed\n#pragma unroll\n    for (int a = 0; a < 2; a++) {\n        const u32* pb = base + (size_t)((j0 >> 3) + a) * (18 * 32);\n#pragma unroll\n        for (int w = 0; w < 18; w++) nx[a][w] = j0 + 8 * a < j1 ? __ldg(pb + w * 32) : 0u;\n    }\n    for (int j = j0; j < j1; j += 8) {\n        u32 cw[18];\n#pragma unroll\n        for (int w = 0; w < 18; w++) { cw[w] = nx[0][w]; nx[0][w] = nx[1][w]; }\n        if (j + 16 < j1) {\n            const u32* pb = base + (size_t)((j >> 3) + 2) * (18 * 32);\n#pragma unroll\n            for (int w = 0; w < 18; w++) nx[1][w] = __ldg(pb + w * 32);\n        }\n",
     """    u32 nx[2][18];
#pragma unroll
    for (int a = 0; a < 2; a++) {
        const u32* pb = base + (size_t)((j0 >> 3) + a) * (18 * 32);
#pragma unroll
        for (int w = 0; w < 18; w++) nx[a][w] = (FMM_SEG != 1 && (a == 0 || FMM_SEG == 0) && j0 + 8 * a < j1) ? __ldg(pb + w * 32) : 0u;
    }
    for (int j = j0; j < j1; j += 8) {
        u32 cw[18];
        if (FMM_SEG == 1) {                                     // each pair read when it is used: 18 words live instead of 54
            const u32* pb = base + (size_t)(j >> 3) * (18 * 32);
#pragma unroll
            for (int w = 0; w < 18; w++) cw[w] = __ldg(pb + w * 32);
        } else if (FMM_SEG == 2) {                              // one pair ahead: 36 words live
#pragma unroll
            for (int w = 0; w < 18; w++) cw[w] = nx[0][w];
            if (j + 8 < j1) {
                const u32* pb = base + (size_t)((j >> 3) + 1) * (18 * 32);
#pragma unroll
                for (int w = 0; w < 18; w++) nx[0][w] = __ldg(pb + w * 32);
            }
        } else {
#pragma unroll
            for (int w = 0; w < 18; w++) { cw[w] = nx[0][w]; nx[0][w] = nx[1][w]; }
            if (j + 16 < j1) {
                const u32* pb = base + (size_t)((j >> 3) + 2) * (18 * 32);
#pragma unroll
                for (int w = 0; w < 18; w++) nx[1][w] = __ldg(pb + w * 32);
            }
        }
"""),
    # ---- q4_seg, the products: the 8 inputs of each token were read one by one between the products (8 T waits per block of 8
    # weights: on an Apple M5 Max q4_hcu took 10 us for 1 token and 35 us for 4). FMM_SEGX (env FORMIC_METAL_SEGX, default 1): the
    # inputs of the T tokens first, then the same products in the same order; and the weights rounded with fmm_r3 (FMM_VK). Same bits.
    ("Q4_KERNEL_SRC", "#pragma unroll\n                for (int i = 0; i < 8; i++) wv[i] = bf16r(uf[i]);\n#pragma unroll\n                for (int t = 0; t < T; t++) {\n                    const float* xx = xp + (size_t)t * ldx;\n                    a0[t] = __fmaf_rn(wv[0], xx[0], a0[t]); a1[t] = __fmaf_rn(wv[1], xx[1], a1[t]);\n                    a0[t] = __fmaf_rn(wv[2], xx[2], a0[t]); a1[t] = __fmaf_rn(wv[3], xx[3], a1[t]);\n                    a0[t] = __fmaf_rn(wv[4], xx[4], a0[t]); a1[t] = __fmaf_rn(wv[5], xx[5], a1[t]);\n                    a0[t] = __fmaf_rn(wv[6], xx[6], a0[t]); a1[t] = __fmaf_rn(wv[7], xx[7], a1[t]);\n                }\n",
     """#pragma unroll
                for (int i = 0; i < 8; i++) wv[i] = fmm_r3(uf[i]);
                if (FMM_SEGX) {                                 // the inputs of the T tokens requested first, then the products (same order)
                    float xv[T][8];
#pragma unroll
                    for (int t = 0; t < T; t++) {
                        const float* xx = xp + (size_t)t * ldx;
#pragma unroll
                        for (int i = 0; i < 8; i++) xv[t][i] = xx[i];
                    }
#pragma unroll
                    for (int t = 0; t < T; t++) {
                        a0[t] = __fmaf_rn(wv[0], xv[t][0], a0[t]); a1[t] = __fmaf_rn(wv[1], xv[t][1], a1[t]);
                        a0[t] = __fmaf_rn(wv[2], xv[t][2], a0[t]); a1[t] = __fmaf_rn(wv[3], xv[t][3], a1[t]);
                        a0[t] = __fmaf_rn(wv[4], xv[t][4], a0[t]); a1[t] = __fmaf_rn(wv[5], xv[t][5], a1[t]);
                        a0[t] = __fmaf_rn(wv[6], xv[t][6], a0[t]); a1[t] = __fmaf_rn(wv[7], xv[t][7], a1[t]);
                    }
                } else {
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const float* xx = xp + (size_t)t * ldx;
                    a0[t] = __fmaf_rn(wv[0], xx[0], a0[t]); a1[t] = __fmaf_rn(wv[1], xx[1], a1[t]);
                    a0[t] = __fmaf_rn(wv[2], xx[2], a0[t]); a1[t] = __fmaf_rn(wv[3], xx[3], a1[t]);
                    a0[t] = __fmaf_rn(wv[4], xx[4], a0[t]); a1[t] = __fmaf_rn(wv[5], xx[5], a1[t]);
                    a0[t] = __fmaf_rn(wv[6], xx[6], a0[t]); a1[t] = __fmaf_rn(wv[7], xx[7], a1[t]);
                }
                }
"""),
    # ---- FMM_VK: the weights decoded two by two (bf16x2: an integer times the row's step) rounded with fmm_r3 (prelude)
    ("FV2_KERNEL_SRC", "    ra = bf16r(a); rb = bf16r(b);", "#if FMM_VK & 2\n    ra = fmm_r3(a); rb = fmm_r3(b);\n#else\n    ra = bf16r(a); rb = bf16r(b);\n#endif"),
    # ---- the grouped F1X4 unit (fwg_unit: an expert decoded once for the tokens of a pass that selected it) for Apple GPUs
    # (switch FMM_FWG = env FORMIC_METAL_FWG, default 1), SAME bits. It had kept the generic decode: on an Apple M5 Max a grouped
    # decode cost about 2.5 times a decode of q4_fwm, so that grouping lost although a third to a half of the expert decodes of
    # an MTP pass are redundant (outils/lab/expert_sharing.py). Here: the decode of the Metal fw_unit (FMM_W, no divergence on
    # the escapes), the products of the group's tokens on their own rows, and units of 3 and 6 tokens (a group of 3 ran the
    # unit of 4).
    ("Q4_KERNEL_SRC", "// fw_unit (F1X4) for the tokens of one group\ntemplate <int T, bool TC>\n__device__ __forceinline__ void fwg_unit(const FXJob& J, const MkP& p, const Q4GrpE& ge, const int* pairs, const int u, const int lane, const int warp) {",
     """#if FMM_XB
#define FMM_FWG_FMA8(T_) { _Pragma("unroll") for (int t0_ = 0; t0_ < T_; t0_ += FMM_XB) { float4 xa_[FMM_XB], xb_[FMM_XB]; \\
        _Pragma("unroll") for (int u_ = 0; u_ < FMM_XB; u_++) if (t0_ + u_ < T_) { const float4* xx = (const float4*)(Xp + xo[t0_ + u_]); xa_[u_] = __ldg(xx); xb_[u_] = __ldg(xx + 1); } \\
        _Pragma("unroll") for (int u_ = 0; u_ < FMM_XB; u_++) if (t0_ + u_ < T_) { const int t = t0_ + u_; const float4 xa = xa_[u_], xb = xb_[u_]; \\
        a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]); a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]); \\
        a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]); a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]); \\
        xo[t] += 8; } } }
#else
#define FMM_FWG_FMA8(T_) { _Pragma("unroll") for (int t = 0; t < T_; t++) { \\
        const float4* xx = (const float4*)(Xp + xo[t]); const float4 xa = __ldg(xx), xb = __ldg(xx + 1); \\
        a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]); a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]); \\
        a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]); a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]); \\
        xo[t] += 8; } }
#endif
// fw_unit (F1X4) for the tokens of one group
template <int T, bool TC>
__device__ __forceinline__ void fwg_unit(const FXJob& J, const MkP& p, const Q4GrpE& ge, const int* pairs, const int u, const int lane, const int warp) {"""),
    ("Q4_KERNEL_SRC", "            if (ge.c == 1) fwg_unit<1, false>(J, p, ge, pairs, u, lane, warp); else if (ge.c == 2) fwg_unit<2, false>(J, p, ge, pairs, u, lane, warp);\n            else if (ge.c <= 4) fwg_unit<4, false>(J, p, ge, pairs, u, lane, warp); else fwg_unit<8, false>(J, p, ge, pairs, u, lane, warp);",
     """            if (ge.c == 1) fwg_unit<1, false>(J, p, ge, pairs, u, lane, warp); else if (ge.c == 2) fwg_unit<2, false>(J, p, ge, pairs, u, lane, warp);
            else if (ge.c == 3) fwg_unit<3, false>(J, p, ge, pairs, u, lane, warp); else if (ge.c == 4) fwg_unit<4, false>(J, p, ge, pairs, u, lane, warp);
            else if (ge.c <= 6) fwg_unit<6, false>(J, p, ge, pairs, u, lane, warp); else fwg_unit<8, false>(J, p, ge, pairs, u, lane, warp);"""),
    ("Q4_KERNEL_SRC", "@wrap:fwg_unit:FMM_FWG", """    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk;
    const int tile = u / nseg, seg = u - tile * nseg;        // (the merged units belong to the Tensor Cores)
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    const float fmm_chs = __fmul_rn(-12582912.0f, hs);       // exact: FMM_W
    const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
    const float* Xp = p.X;
    size_t xo[T]; float a0[T], a1[T], dacc[1][2][4];
#pragma unroll
    for (int t = 0; t < T; t++) {
        const int k = pairs[ge.s + (t < ge.c ? t : 0)];
        xo[t] = (size_t)(p.xpair ? k : k / p.KK) * p.ldx + 8 * (size_t)(seg * sbk); a0[t] = 0.f; a1[t] = 0.f;
    }
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    u32 meta = 0; int cur = -1; bool esc = false;
    auto one = [&](const int j) {
        const int pq = j >> 3, w = j & 7, h = w >> 2;
        if (pq != cur) { meta = __ldg(base + ((size_t)pq * 9 + 8) * 32); cur = pq; }
        if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        const int c = (int)((meta >> (16 + w)) & 1u);
        u32 pk[FMM_PK];
        if (!esc) fw_dec(__ldg(base + ((size_t)pq * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);
        else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8, c, hs, pk);
        grp_prod_pk<T, false>(p.X, pk, lane, warp, ge.c, xo, a0, a1, dacc);
    };
    int j = j0;
    for (; j < j1 && (j & 7); j++) one(j);
    const int jp = j + ((j1 - j) & ~7);
    u32 nx[9];
    if (j < jp) {
        const u32* pb = base + (size_t)(j >> 3) * (9 * 32);
#pragma unroll
        for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
    }
    for (; j < jp; j += 8) {
        u32 cw[9];
#pragma unroll
        for (int w = 0; w < 9; w++) cw[w] = nx[w];
        if (j + 8 < jp) {
            const u32* pb = base + (size_t)((j >> 3) + 1) * (9 * 32);
#pragma unroll
            for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
        }
        meta = cw[8]; cur = j >> 3;
        if (!__any_sync(0xffffffffu, ((meta >> 24) & 3u) != 0u)) {     // no escaped half in the pair for any lane
            for (int w = 0; w < 8; w++) {
                const int off = 2 * (int)(signed char)((meta >> (8 * (w >> 2))) & 255u) + (int)((meta >> (16 + w)) & 1u);
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)((cw[w] >> (4 * i)) & 15u) + off);
                FMM_FWG_FMA8(T)
            }
            continue;
        }
        for (int h = 0; h < 2; h++) {                                  // (as the Metal fw_unit: a select instead of a divergence)
            const u32 eh = (meta >> (24 + h)) & 1u;
            if (eh) { rec = ei; ei++; }
            const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
            if (!__any_sync(0xffffffffu, eh != 0u)) {
                for (int q = 0; q < 4; q++) {
                    const int w = 4 * h + q, off = 2 * vmin + (int)((meta >> (16 + w)) & 1u);
                    float wv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) wv[i] = FMM_W(2 * (int)((cw[w] >> (4 * i)) & 15u) + off);
                    FMM_FWG_FMA8(T)
                }
                continue;
            }
            const u32* ep = J.exc + (size_t)rec * 8;
            for (int q = 0; q < 4; q++) {
                const int w = 4 * h + q, c = (int)((meta >> (16 + w)) & 1u);
                const u32 e0 = eh ? __ldg(ep + 2 * q) : 0u, e1 = eh ? __ldg(ep + 2 * q + 1) : 0u;
                float wv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int ve = (int)(signed char)((((i < 4) ? e0 : e1) >> (8 * (i & 3))) & 255u);
                    const int v = eh ? ve : vmin + (int)((cw[w] >> (4 * i)) & 15u);
                    wv[i] = FMM_W(2 * v + c);
                }
                FMM_FWG_FMA8(T)
            }
        }
    }
    for (; j < j1; j++) one(j);
    if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (t >= ge.c) continue;
            const int k = pairs[ge.s + t]; const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) p.Y[(size_t)k * p.m + row] = bf16r(acc); else p.P[(size_t)k * p.pstride + (size_t)seg * J.m + row] = acc;
        }
    }
"""),
]

# ------------------------------------------------------------------------------------------------------- types
BASE_TYPES = {"void", "bool", "char", "short", "int", "long", "float", "double", "unsigned", "signed", "size_t", "ptrdiff_t",
              "u8", "u16", "u32", "u64", "uint", "ushort", "uchar", "ulong", "half", "float2", "float3", "float4", "uint2",
              "uint3", "uint4", "int2", "int3", "int4", "ushort2", "ushort4", "uchar4", "char4", "short2", "ulonglong2",
              "longlong2", "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t"}
QUALS = {"const", "volatile", "struct", "__restrict__", "__restrict", "static", "register"}
BUILTINS = ("threadIdx", "blockIdx", "blockDim", "gridDim")
MSL_RESERVED = {"half", "device", "constant", "threadgroup", "thread", "kernel", "vertex", "fragment", "sampler", "texture",
                "access", "uniform", "ray", "visible", "object", "mesh", "coherent", "threadgroup_imageblock"}


class Ctx:
    def __init__(self):
        self.macros = set()                 # function-like macro names (top-level invocations such as K(1) K(2))
        self.types = set(BASE_TYPES)       # known type names (structs, typedefs)
        self.structs = set()
        self.funcs = {}                     # name -> FuncInfo (merged over overloads)
        self.gshared = {}                   # program-scope __shared__ name -> (decl tokens) (presence only)
        self.errors = []


class Param:
    def __init__(self, toks):
        self.toks = strip(toks)
        s = sigs(self.toks)
        self.name = None; self.is_ptr = False; self.is_ref = False; self.is_arr = False; self.default = None
        # default argument
        for k, t in enumerate(self.toks):
            if t.t == "=":
                self.default = self.toks[k + 1:]; self.toks = strip(self.toks[:k]); s = sigs(self.toks); break
        if not s:
            return
        par = [k for k, t in enumerate(s) if t.t == "("]
        if par and len(s) > par[0] + 2 and s[par[0] + 1].t == "*" and s[par[0] + 2].k == "id":
            self.name = s[par[0] + 2].t; self.is_ptr = True; self.is_ref = False
            self.base = [t.t for t in s[:par[0]] if t.k == "id" and t.t not in QUALS]; self.const = any(t.t == "const" for t in s)
            return
        if s[-1].t == "]":
            self.is_arr = True
            # name is before the first '['
            for k, t in enumerate(s):
                if t.t == "[":
                    self.name = s[k - 1].t; break
        else:
            self.name = s[-1].t if s[-1].k == "id" else None
        self.is_ptr = any(t.t == "*" for t in s)
        self.is_ref = any(t.t == "&" for t in s) and not self.is_ptr
        self.base = [t.t for t in s if t.k == "id" and t.t not in QUALS and t.t != self.name]
        self.const = any(t.t == "const" for t in s)

    def type_text(self):
        """type tokens without the name (for struct fields: keep the full declaration)"""
        return text(self.toks)


class FuncInfo:
    def __init__(self, name):
        self.name = name
        self.kernel = False
        self.uses_builtins = False
        self.calls = set()
        self.own_shared = []        # [(name, macro_decl, macro_param)]
        self.gshared_refs = set()
        self.ptr_params = None      # list of bools per param index (pointerized references)
        self.ptr_types = {}         # param index -> declared pointer type text (for nullptr arguments)
        self.need_k = False
        self.shared = []            # final ordered list of shared names passed down (strings: macro keys)
        self.defs = 0


# ------------------------------------------------------------------------------------------------------- parsing
class Unit:
    """a parsed top-level construct of a fragment"""
    def __init__(self, kind, toks, **kw):
        self.kind, self.toks = kind, toks
        self.__dict__.update(kw)


def directive_end(toks, i):
    """toks[i] is '#' starting a directive; returns index just past the terminating newline (or len)"""
    j = i
    while j < len(toks):
        if toks[j].k == "nl":
            return j + 1
        j += 1
    return j


def at_line_start(toks, i):
    j = i - 1
    while j >= 0 and toks[j].k in ("ws", "bc"):
        j -= 1
    return j < 0 or toks[j].k == "nl"


def parse_units(toks, ctx, in_macro=False):
    """split a top-level token list into units: directive, struct, func, shared, other"""
    units = []
    i = 0
    n = len(toks)
    pending = []      # trivia / template header waiting
    while i < n:
        t = toks[i]
        if t.k in TRIVIA:
            units.append(Unit("raw", [t])); i += 1; continue
        if t.t == "#" and not in_macro and at_line_start(toks, i):
            j = directive_end(toks, i)
            units.append(Unit("dir", toks[i:j])); i = j; continue
        if t.k == "id" and t.t in ctx.macros:
            o = sig(toks, i + 1)
            if o < n and toks[o].t == "(":
                c = match_close(toks, o)
                units.append(Unit("macro", toks[i:c + 1])); i = c + 1; continue
        # find the end of this declaration: ';' at depth 0, or the closing '}' of a body
        j = i; d = 0; body = None; paren_first = None
        while j < n:
            tj = toks[j]
            if tj.k in TRIVIA:
                j += 1; continue
            if tj.t == "#" and not in_macro and at_line_start(toks, j):
                break    # directive inside a declaration (should not happen at top level)
            if tj.t in "([":
                if tj.t == "(" and d == 0 and paren_first is None:
                    paren_first = j
                d += 1
            elif tj.t in ")]":
                d -= 1
            elif tj.t == "{" and d == 0:
                body = j; break
            elif tj.t == ";" and d == 0:
                break
            j += 1
        head = toks[i:j]
        hs = sigs(head)
        if body is not None:
            close = match_close(toks, body, "{", "}")
            words = [x.t for x in hs]
            if words and (words[0] in ("struct", "union") or (words[0] == "typedef" and len(words) > 1 and words[1] in ("struct", "union"))) and paren_first is None:
                end = sig(toks, close + 1)
                if end < n and toks[end].t == ";":
                    units.append(Unit("struct", toks[i:end + 1], head=head, body=(body - i, close - i))); i = end + 1; continue
                # struct definition followed by declarators
                k = end
                while k < n and toks[k].t != ";":
                    k += 1
                units.append(Unit("struct", toks[i:k + 1], head=head, body=(body - i, close - i))); i = k + 1; continue
            # function definition
            units.append(Unit("func", toks[i:close + 1], head=head, body_start=body - i)); i = close + 1; continue
        # ';'-terminated
        end = j + 1 if j < n else j
        words = [x.t for x in hs]
        if "__shared__" in words:
            units.append(Unit("shared", toks[i:end]))
        elif paren_first is not None and words and words[0] != "typedef" and "=" not in words[:words.index("(")] if "(" in words else False:
            units.append(Unit("proto", toks[i:end], head=head))
        else:
            units.append(Unit("other", toks[i:end]))
        i = end
    return units


def parse_func_head(head):
    """head tokens of a function: [template<...>] specifiers name ( params ) -> dict"""
    s_idx = [k for k, t in enumerate(head) if t.k not in TRIVIA]
    tpl = None; k0 = 0
    if s_idx and head[s_idx[0]].t == "template":
        lt = sig(head, s_idx[0] + 1)
        gt = match_angle(head, lt)
        tpl = (s_idx[0], lt, gt)
        k0 = gt + 1
    # parameter list = first '(' at depth 0 after the name (skip __launch_bounds__( ... ))
    k = k0; lb = None
    while k < len(head):
        t = head[k]
        if t.t == "__launch_bounds__":
            o = sig(head, k + 1); c = match_close(head, o)
            lb = (k, c); k = c + 1; continue
        if t.t == "(":
            break
        k += 1
    po = k; pc = match_close(head, po)
    nm = psig(head, po)
    # name may be pasted: a ## b
    name_start = nm
    while True:
        p = psig(head, name_start)
        if p >= 0 and head[p].t == "##":
            name_start = psig(head, p)
        else:
            break
    spec = head[k0:name_start]
    name_toks = head[name_start:nm + 1]
    base = name_toks[0].t
    return dict(tpl=tpl, lb=lb, po=po, pc=pc, name_start=name_start, name_end=nm, spec=spec, name_toks=name_toks,
                name=base, pasted=len(sigs(name_toks)) > 1)


def is_kernel_head(head):
    return any(t.t == "__global__" for t in head)


# ------------------------------------------------------------------------------------------------------- analysis
def collect(units, ctx, frag):
    for u in units:
        if u.kind == "dir":
            s = sigs(u.toks)
            if len(s) > 2 and s[1].t == "define":
                body = def_body(u.toks)
                if body is not None and macro_has_decls(body):
                    collect(parse_units(body, ctx, in_macro=True), ctx, frag)
        elif u.kind == "struct":
            s = sigs(u.toks)
            if s[0].t == "typedef":
                # typedef struct {...} Name;
                ctx.types.add(s[-2].t); ctx.structs.add(s[-2].t)
            else:
                ctx.types.add(s[1].t); ctx.structs.add(s[1].t)
        elif u.kind == "other":
            s = sigs(u.toks)
            if s and s[0].t == "typedef":
                ctx.types.add(s[-2].t)
        elif u.kind == "shared":
            for nm in shared_names(u.toks):
                ctx.gshared[nm] = True
    for u in units:
        if u.kind == "func":
            h = parse_func_head(u.head)
            fi = ctx.funcs.setdefault(h["name"], FuncInfo(h["name"]))
            fi.defs += 1
            if is_kernel_head(u.head):
                fi.kernel = True
            body = u.toks[u.body_start:]
            params = [Param(p) for p in split_top(u.head[h["po"] + 1:h["pc"]])]
            params = [p for p in params if p.name or sigs(p.toks)]
            if len(params) == 1 and [x.t for x in sigs(params[0].toks)] == ["void"]:
                params = []
            pp = [p.is_ref or (p.const and not p.is_ptr and not p.is_arr and any(b in ctx.structs for b in p.base)) for p in params]
            if fi.kernel:
                pp = [False] * len(params)
            for k, p in enumerate(params):
                if p.is_ptr and not fi.kernel:
                    fi.ptr_types[k] = " ".join(t.t for t in sigs(p.toks) if t.t not in ("__restrict__",) and t.t != p.name)
            if fi.ptr_params is None:
                fi.ptr_params = pp
            elif fi.ptr_params != pp:
                ctx.errors.append(f"overloads of {h['name']} pointerize different parameters")
            scan_body(body, fi, ctx)
        elif u.kind == "dir":
            pass


def macro_has_decls(body):
    """a #define body that declares functions / structs / shared variables (else: a statement or expression macro)"""
    w = {t.t for t in body if t.k == "id"}
    return bool(w & {"__global__", "__device__", "struct", "__shared__", "template"})


def def_body(dtoks):
    """tokens of the body of a #define directive (after name and optional (params)), or None"""
    s = [k for k, t in enumerate(dtoks) if t.k not in TRIVIA]
    if len(s) < 3:
        return None
    k = s[2]
    nm = dtoks[k]
    # function-like macro: '(' immediately after the name
    j = k + 1
    if j < len(dtoks) and dtoks[j].t == "(":
        j = match_close(dtoks, j) + 1
    return dtoks[j:]


def scan_body(body, fi, ctx):
    for k, t in enumerate(body):
        if t.k != "id":
            continue
        p = psig(body, k)
        prev = body[p].t if p >= 0 else ""
        if prev in (".", "->"):
            continue
        if t.t in BUILTINS:
            fi.uses_builtins = True
        if t.t in ctx.gshared:
            fi.gshared_refs.add(t.t)
        nx = sig(body, k + 1)
        if nx < len(body) and (body[nx].t == "(" or body[nx].t == "<"):
            fi.calls.add(t.t)
        if t.t == "__shared__" and not fi.kernel:
            pass
    if not fi.kernel:
        # own shared declarations
        k = 0
        while k < len(body):
            if body[k].t == "__shared__":
                st = k
                while st > 0 and body[st - 1].k in ("ws",):
                    st -= 1
                e = k
                while body[e].t != ";":
                    e += 1
                decl = body[k:e]
                for nm, dims, ty, al in shared_decls(decl):
                    if (nm, fi.name) not in [(x[0], fi.name) for x in fi.own_shared]:
                        fi.own_shared.append((nm, ty, dims, al))
                k = e
            k += 1


def shared_names(toks):
    return [d[0] for d in shared_decls(toks)]


def shared_decls(toks):
    """__shared__ [__align__(n)] [extern] TYPE a[..][..], b[..], c;  -> [(name, dims_text, type_text, align)]"""
    s = sigs(toks)
    s = [t for t in s if t.t not in ("__shared__", "extern", "static", ";")]
    al = None
    out = []
    # strip __align__(n)
    k = 0; ss = []
    while k < len(s):
        if s[k].t == "__align__":
            al = s[k + 2].t; k += 4; continue
        ss.append(s[k]); k += 1
    # type = leading identifiers until the first declarator name (an identifier followed by '[' or ',' or end)
    parts = split_top(ss, ",")
    first = parts[0]
    # find declarator in first part: last identifier before any '['
    def declarator(p):
        b = next((k for k, t in enumerate(p) if t.t == "["), len(p))
        return p[b - 1].t, text_sp(p[b:]), b - 1
    nm, dims, pos = declarator(first)
    ty = text_sp(first[:pos])
    out.append((nm, dims, ty, al))
    for p in parts[1:]:
        p = sigs(p)
        nm2, dims2, _ = declarator(p)
        out.append((nm2, dims2, ty, al))
    return out


def text_sp(ts):
    return " ".join(t.t for t in ts)


def finalize(ctx):
    # transitive closure of builtins use and shared needs
    changed = True
    for f in ctx.funcs.values():
        f.need_k = f.uses_builtins and not f.kernel
        f.sh = set(f.gshared_refs) | {f"{f.name}::{x[0]}" for x in f.own_shared}
    while changed:
        changed = False
        for f in ctx.funcs.values():
            for c in f.calls:
                g = ctx.funcs.get(c)
                if not g or g is f or g.kernel:
                    continue
                if not f.kernel and (g.need_k or g.uses_builtins) and not f.need_k:
                    f.need_k = True; changed = True
                new = g.sh - f.sh
                if new:
                    f.sh |= new; changed = True
    for f in ctx.funcs.values():
        f.shared = sorted(f.sh)


# ------------------------------------------------------------------------------------------------------- generation
def T(t, k="id"):
    return Tok(k, t)


def toks_of(s):
    return tokenize(s)


def sh_key_name(key):
    """shared key -> identifier used in kernels / pass-through parameters"""
    if "::" in key:
        fn, nm = key.split("::")
        return f"_sh_{fn}_{nm}"
    return key


class Gen:
    def __init__(self, ctx, frag):
        self.ctx, self.frag = ctx, frag
        self.shared_info = {}     # key -> (type, dims, align)
        for f in ctx.funcs.values():
            for nm, ty, dims, al in f.own_shared:
                self.shared_info[f"{f.name}::{nm}"] = (ty, dims, al)

    # ---- whole fragment
    def gen_units(self, units, in_macro=False):
        out = []
        for u in units:
            if u.kind == "raw":
                out.append(u.toks[0].t)
            elif u.kind == "macro":
                out.append(text(u.toks))
            elif u.kind == "dir":
                out.append(self.gen_dir(u.toks))
            elif u.kind == "struct":
                out.append(self.gen_struct(u.toks, u.body))
            elif u.kind == "func":
                out.append(self.gen_func(u, in_macro))
            elif u.kind == "shared":
                out.append(self.gen_gshared(u.toks, in_macro))
            elif u.kind == "proto":
                out.append(self.gen_proto(u, in_macro))
            else:
                out.append(self.gen_other(u.toks))
        return "".join(out)

    def gen_dir(self, toks):
        s = sigs(toks)
        if len(s) > 2 and s[1].t == "define":
            body = def_body(toks)
            head = toks[:len(toks) - len(body)]
            if not macro_has_decls(body):
                return text(head) + self.gen_stmts(body, {}, in_macro=True)
            units = parse_units(body, self.ctx, in_macro=True)
            if any(u.kind in ("func", "struct", "shared") for u in units):
                return text(head) + self.gen_units(units, in_macro=True)
            return text(head) + self.gen_stmts(body, {}, in_macro=True)
        return text(toks)

    def gen_other(self, toks):
        s = sigs(toks)
        if s and s[0].t == "typedef":
            return self.type_fix(text(toks))
        words = [t.t for t in s]
        if words and ("const" in words or "static" in words) and "=" in words and "(" not in words[:words.index("=")]:
            # program-scope constant table -> constant address space
            t = self.type_fix(text(toks))
            t = re.sub(r"\bstatic\s+", "", t, count=1)
            return "constant " + t
        return self.type_fix(text(toks))

    def type_fix(self, s):
        s = re.sub(r"\bunsigned\s+long\s+long\b", "ulong", s)
        s = re.sub(r"\blong\s+long\b", "long", s)
        return s

    def gen_struct(self, toks, body):
        b0, b1 = body
        inner = toks[b0 + 1:b1]
        out = []
        for decl in self.split_decls(inner):
            out.append(self.struct_field(decl))
        head = text(toks[:b0 + 1])
        tail = text(toks[b1:])
        return self.type_fix(head) + "".join(out) + self.type_fix(tail)

    def split_decls(self, toks):
        res, cur = [], []
        d = 0
        for t in toks:
            cur.append(t)
            if t.k in TRIVIA:
                continue
            if t.t in "({[":
                d += 1
            elif t.t in ")}]":
                d -= 1
            elif t.t == ";" and d == 0:
                res.append(cur); cur = []
        if cur:
            res.append(cur)
        return res

    def struct_field(self, decl):
        s = sigs(decl)
        if not any(t.t == "*" for t in s) or any(t.t == "(" for t in s):
            return self.type_fix(text(decl))
        # insert 'device' before the type (first significant token)
        k = sig(decl, 0)
        return self.type_fix(text(decl[:k]) + "device " + text(decl[k:]))

    def gen_gshared(self, toks, in_macro):
        # program-scope __shared__ -> macros _SHDECL_name / _SHPARAM_name (declared in kernels, passed to helpers)
        out = []
        for nm, dims, ty, al in shared_decls(toks):
            ty = self.type_fix(ty)
            decl = f"threadgroup {ty} {nm}{(' ' + dims) if dims else ''}"
            par = f"threadgroup {ty} (&{nm}){(' ' + dims) if dims else ''}" if dims else f"threadgroup {ty}& {nm}"
            out.append(f"#define _SHDECL_{nm} {decl}\n#define _SHPARAM_{nm} {par}\n")
        lead = text(toks[:sig(toks, 0)])
        return lead + "".join(out)

    def gen_proto(self, u, in_macro):
        # prototypes get exactly the signature transformation of their definition (same template / leading params)
        h = parse_func_head(u.head)
        if h["name"] not in self.ctx.funcs:
            return "/* prototype removed: " + " ".join(t.t for t in sigs(u.toks)).replace("*/", "* /") + " */"
        fi = self.ctx.funcs[h["name"]]
        if fi.kernel:
            return "/* kernel prototype removed */"
        return self.helper_sig(h, u.head, fi, in_macro)[0] + ";"

    # ---- functions
    def gen_func(self, u, in_macro):
        h = parse_func_head(u.head)
        fi = self.ctx.funcs[h["name"]]
        head, toks = u.head, u.toks
        body = toks[u.body_start:]
        params = [Param(p) for p in split_top(head[h["po"] + 1:h["pc"]])]
        params = [p for p in params if sigs(p.toks)]
        if len(params) == 1 and [x.t for x in sigs(params[0].toks)] == ["void"]:
            params = []
        sp = " " if in_macro else "\n"
        if fi.kernel:
            return self.gen_kernel(h, head, params, body, fi, in_macro)
        sig_txt, ptrset = self.helper_sig(h, head, fi, in_macro)
        rest = text(head[h["pc"] + 1:])
        body_txt = self.gen_stmts(body, {"ptr": ptrset, "func": fi}, in_macro)
        return sig_txt + rest + body_txt

    def helper_sig(self, h, head, fi, in_macro):
        sp = " " if in_macro else "\n"
        params = [Param(p) for p in split_top(head[h["po"] + 1:h["pc"]])]
        params = [p for p in params if sigs(p.toks)]
        if len(params) == 1 and [x.t for x in sigs(params[0].toks)] == ["void"]:
            params = []
        # helper: template parameters for pointer / array / pointerized params
        tnames = []
        newp = []
        ptrset = set()
        for k, p in enumerate(params):
            nm = p.name
            if p.is_ptr or p.is_arr:
                tn = f"_P{k}"; tnames.append(tn)
                newp.append(f"{tn} {nm}")
            elif fi.ptr_params and k < len(fi.ptr_params) and fi.ptr_params[k]:
                tn = f"_P{k}"; tnames.append(tn)
                newp.append(f"{tn} {nm}"); ptrset.add(nm)
            else:
                newp.append(self.type_fix(text(p.toks)) + ((" = " + text(p.default)) if p.default else ""))
        lead = []
        if fi.need_k:
            lead += ["uint3 threadIdx", "uint3 blockIdx", "uint3 blockDim", "uint3 gridDim"]
        for key in fi.shared:
            lead.append(self.shared_param(key, fi))
        tpl = h["tpl"]
        if tpl:
            old = text(head[tpl[1] + 1:tpl[2]]).strip()
            # '>>' closing handled by match_angle returning index of '>>' (template<...<..>> ) -- not used here
            items = [old] if old else []
            items += [f"typename {x}" for x in tnames]
            tpl_txt = "template <" + ", ".join(items) + ">" + sp
            spec_start = tpl[2] + 1
        else:
            tpl_txt = ("template <" + ", ".join(f"typename {x}" for x in tnames) + ">" + sp) if tnames else ""
            spec_start = 0
        spec = text(head[spec_start:h["name_start"]])
        spec = re.sub(r"\b__device__\b\s*", "", spec)
        spec = re.sub(r"\b__forceinline__\b", "inline __attribute__((always_inline))", spec)
        spec = re.sub(r"\b__noinline__\b", "__attribute__((noinline))", spec)
        spec = re.sub(r"\bstatic\b\s*", "", spec)
        spec = self.type_fix(spec)
        name = text(h["name_toks"])
        sig_txt = tpl_txt + spec + name + "(" + ", ".join(lead + newp) + ")"
        return sig_txt, ptrset

    def shared_param(self, key, fi):
        if "::" in key:
            fn, nm = key.split("::")
            ty, dims, al = self.shared_info[key]
            pname = nm if fn == fi.name else sh_key_name(key)
            ty = self.type_fix(ty)
            if dims.replace(" ", "") == "[]":
                return f"threadgroup {ty}* {pname}"
            return f"threadgroup {ty} (&{pname}) {dims}" if dims else f"threadgroup {ty}& {pname}"
        return f"_SHPARAM_{key}"

    def gen_kernel(self, h, head, params, body, fi, in_macro):
        sp = " " if in_macro else "\n"
        name = text(h["name_toks"])
        aname = (name + "##_A") if h["pasted"] else (name + "_A")
        fields, locs = [], []
        for p in params:
            s = sigs(p.toks)
            nm = p.name
            tt = self.type_fix(text(p.toks))
            tt = re.sub(r"__restrict__", "", tt)
            if p.is_ptr:
                fields.append("device " + tt + ";")
                ty = self.type_fix(text_sp([t for t in s if t.t not in ("__restrict__",)][:-1]))
                locs.append(f"device {ty} {nm} = _A.{nm};")
            elif any(b in self.ctx.structs for b in p.base):
                ty = self.type_fix(text_sp([t for t in s if t.t != "const"][:-1]))
                fields.append(ty + " " + nm + ";")
                locs.append(f"constant {ty}& {nm} = _A.{nm};")
            else:
                ty = self.type_fix(text_sp(s[:-1]))
                fields.append(ty + " " + nm + ";")
                tyl = re.sub(r"^const\s+", "", ty)
                locs.append(f"{tyl} {nm} = _A.{nm};")
        attrs = ""
        if h["lb"]:
            # __launch_bounds__(N): kept as [[max_total_threads_per_threadgroup(N)]] only for N >= 512 (so that such blocks
            # always launch); for smaller blocks the attribute lets the compiler raise the registers per thread and
            # measured ~10 % slower on the F1X4 kernels (Apple M3, tools/metal/fx_lab): omitted.
            lb_toks = head[h["lb"][0]:h["lb"][1] + 1]
            inner = split_top(sigs(lb_toks)[2:-1])
            nexpr = text_sp(inner[0])
            try:
                big = int(eval(nexpr, {}, {})) >= 512
            except Exception:
                big = True
            attrs = f"[[max_total_threads_per_threadgroup({nexpr})]] " if big else ""
        uses_dyn = any(t.t == "extern" for t in body) and any(t.t == "__shared__" for t in body)
        kparams = [f"constant {aname}& _A [[buffer(0)]]", "uint3 threadIdx [[thread_position_in_threadgroup]]",
                   "uint3 blockIdx [[threadgroup_position_in_grid]]", "uint3 blockDim [[threads_per_threadgroup]]",
                   "uint3 gridDim [[threadgroups_per_grid]]"]
        if uses_dyn:
            kparams.append("threadgroup uchar* _dynsmem [[threadgroup(0)]]")
        sh_decls = []
        for key in fi.shared:
            if "::" in key:
                ty, dims, al = self.shared_info[key]
                if dims.replace(" ", "") == "[]":
                    if not uses_dyn:
                        uses_dyn = True; kparams.append("threadgroup uchar* _dynsmem [[threadgroup(0)]]")
                    sh_decls.append(f"threadgroup {self.type_fix(ty)}* {sh_key_name(key)} = (threadgroup {self.type_fix(ty)}*)_dynsmem;")
                    continue
                sh_decls.append(f"threadgroup {self.type_fix(ty)} {sh_key_name(key)}{(' ' + dims) if dims else ''};")
            else:
                sh_decls.append(f"_SHDECL_{key};")
        struct_txt = f"struct {aname} {{ " + " ".join(fields) + " };" + sp
        sig_txt = attrs + f"kernel void {name}(" + ", ".join(kparams) + ")"
        bt = self.gen_stmts(body, {"ptr": set(), "func": fi, "kernel": True}, in_macro)
        # insert locals after the opening brace
        k = bt.index("{")
        bt = bt[:k + 1] + " " + " ".join(locs + sh_decls) + " " + bt[k + 1:]
        return struct_txt + sig_txt + " " + bt

    # ---- statements / expressions (token rewriting inside a body or macro body)
    def gen_stmts(self, toks, env, in_macro=False):
        toks = self.remove_tc(list(toks))
        ptr = set(env.get("ptr", set()))
        fi = env.get("func")
        is_kernel = env.get("kernel", False)
        out = []
        n = len(toks)
        i = 0
        scopes = [set()]   # local pointerized references per block
        after_dir = False
        while i < n:
            t = toks[i]
            if t.k in TRIVIA:
                out.append(t.t); i += 1; continue
            if t.t == "#" and not in_macro and at_line_start(toks, i):
                j = directive_end(toks, i)
                d = toks[i:j]
                ds = sigs(d)
                if len(ds) > 2 and ds[1].t == "define":
                    out.append(self.gen_dir(d))
                else:
                    out.append(text(d))
                after_dir = True
                i = j; continue
            if t.t == "{":
                scopes.append(set()); out.append("{"); i += 1; continue
            if t.t == "}":
                if len(scopes) > 1:
                    scopes.pop()
                out.append("}"); i += 1; continue
            # __shared__ declarations
            if t.t == "__shared__" or (t.t == "extern" and toks[sig(toks, i + 1)].t == "__shared__"):
                e = i
                while toks[e].t != ";":
                    e += 1
                decl = toks[i:e + 1]
                if is_kernel:
                    if any(x.t == "extern" for x in decl):
                        for nm, dims, ty, al in shared_decls(decl):
                            out.append(f"threadgroup {self.type_fix(ty)}* {nm} = (threadgroup {self.type_fix(ty)}*)_dynsmem;")
                    else:
                        for nm, dims, ty, al in shared_decls(decl):
                            out.append(f"threadgroup {self.type_fix(ty)} {nm}{(' ' + dims) if dims else ''};")
                else:
                    out.append("/* __shared__ hoisted to the kernels */")
                i = e + 1; continue
            # statement-start declarations
            p = psig(toks, i)
            prev = toks[p].t if p >= 0 else ";"
            ad = after_dir; after_dir = False
            if ad or prev in ("{", ";", "}", ":") or (prev == "(" and p >= 1 and toks[psig(toks, p)].t == "for") or (p < 0):
                r = self.try_local_decl(toks, i, ptr | set().union(*scopes), scopes, env)
                if r is not None:
                    txt, j = r
                    out.append(txt); i = j; continue
            # pointer casts ( [const] TYPE [const] * )
            if t.t == "(":
                r = self.try_cast(toks, i, env, scopes, ptr)
                if r is not None:
                    txt, j = r
                    out.append(txt); i = j; continue
            if t.k == "id":
                pp = toks[p].t if p >= 0 else ""
                allp = ptr | set().union(*scopes)
                if t.t in allp and pp not in (".", "->", "::"):
                    out.append(f"(*{t.t})"); i += 1; continue
                if t.t == "reinterpret_cast" or t.t == "static_cast":
                    r = self.try_cxx_cast(toks, i, env, scopes, ptr)
                    if r is not None:
                        txt, j = r
                        out.append(txt); i = j; continue
                g = self.ctx.funcs.get(t.t)
                if g is not None and not g.kernel and pp not in (".", "->"):
                    r = self.rewrite_call(toks, i, g, env, scopes, ptr, fi)
                    if r is not None:
                        txt, j = r
                        out.append(txt); i = j; continue
                if t.t == "__restrict__":
                    i += 1; continue
                if t.t in ("asm", "__asm__"):
                    o = sig(toks, i + 1)
                    while o < len(toks) and toks[o].t in ("volatile", "__volatile__"):
                        o = sig(toks, o + 1)
                    c = match_close(toks, o)
                    out.append("/* asm removed (Metal) */"); i = c + 1; continue
                if t.t == "__forceinline__":
                    out.append("inline __attribute__((always_inline))"); i += 1; continue
                if t.t == "__device__":
                    i += 1; continue
                if t.t == "unsigned" and self._peek_words(toks, i, 3) == ["unsigned", "long", "long"]:
                    j = self._skip_words(toks, i, 3); out.append("ulong"); i = j; continue
                if t.t == "long" and self._peek_words(toks, i, 2) == ["long", "long"]:
                    j = self._skip_words(toks, i, 2); out.append("long"); i = j; continue
                if t.t == "__align__":
                    o = sig(toks, i + 1); c = match_close(toks, o)
                    out.append("alignas" + text(toks[o:c + 1])); i = c + 1; continue
            out.append(t.t); i += 1
        return "".join(out)

    def _peek_words(self, toks, i, n):
        w = []; j = i
        while j < len(toks) and len(w) < n:
            if toks[j].k not in TRIVIA:
                w.append(toks[j].t)
            j += 1
        return w

    def _skip_words(self, toks, i, n):
        c = 0; j = i
        while j < len(toks) and c < n:
            if toks[j].k not in TRIVIA:
                c += 1
            j += 1
        return j

    def remove_tc(self, toks):
        """drop 'if constexpr (TC) { A } else { B }' -> '{ B }' and 'if constexpr (TC) { A }' -> '' (TC never compiled)"""
        out = []
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.t == "if":
                j = sig(toks, i + 1)
                if j < len(toks) and toks[j].t == "constexpr":
                    o = sig(toks, j + 1)
                    c = match_close(toks, o)
                    cond = [x.t for x in sigs(toks[o + 1:c])]
                    if cond == ["TC"]:
                        b = sig(toks, c + 1)
                        be = match_close(toks, b, "{", "}")
                        e = sig(toks, be + 1)
                        if e < len(toks) and toks[e].t == "else":
                            out.append(Tok("bc", "/* Tensor-Core branch removed (Metal) */"))
                            i = sig(toks, e + 1)
                            continue
                        out.append(Tok("bc", "/* Tensor-Core branch removed (Metal) */"))
                        i = be + 1
                        continue
            out.append(t)
            i += 1
        return out

    def is_type_start(self, toks, i, env):
        t = toks[i]
        if t.k != "id":
            return False
        fi = env.get("func")
        if t.t in QUALS or t.t in self.ctx.types:
            return True
        if t.t in env.get("tparams", ()):
            return True
        return False

    def try_local_decl(self, toks, i, allp, scopes, env):
        """[const] TYPE [const] (*|&) [__restrict__] NAME (= expr)? (, ...)* ;  at a statement start"""
        if not self.is_type_start(toks, i, env) and toks[i].t != "auto":
            return None
        # collect type words
        j = i; words = []
        while j < len(toks):
            tj = toks[j]
            if tj.k in TRIVIA:
                j += 1; continue
            if tj.k == "id" and (tj.t in QUALS or tj.t in self.ctx.types or tj.t == "auto" or tj.t in ("long", "short", "unsigned", "signed")):
                words.append(tj.t); j += 1; continue
            if tj.t == "::":
                j += 1; continue
            if tj.t == "<" and words:
                e = match_angle(toks, j)
                if e < 0:
                    return None
                j = e + 1; continue
            break
        if not words or all(w in QUALS for w in words):
            return None
        k = j
        if k >= len(toks) or toks[k].t not in ("*", "&"):
            return None
        kind = toks[k].t
        # declarators
        e = k; d = 0
        while e < len(toks):
            te = toks[e]
            if te.k not in TRIVIA:
                if te.t in "([{":
                    d += 1
                elif te.t in ")]}":
                    if d == 0:
                        break
                    d -= 1
                elif te.t == ";" and d == 0:
                    break
            e += 1
        decls = split_top(toks[k:e])
        tytxt = self.type_fix(text_sp([x for x in sigs(toks[i:k]) if x.t not in ("__restrict__",)]))
        outs = []
        for dd in decls:
            ds = sigs(dd)
            # leading * / & and qualifiers
            q = 0; stars = 0; ref = False
            while q < len(ds) and ds[q].t in ("*", "&", "const", "__restrict__", "volatile"):
                if ds[q].t == "*":
                    stars += 1
                if ds[q].t == "&":
                    ref = True
                q += 1
            if q >= len(ds) or ds[q].k != "id":
                return None
            nm = ds[q].t
            rest = ds[q + 1:]
            if rest and rest[0].t == "=":
                init_toks = None
                # find '=' in the token list dd (with trivia) to keep formatting
                for z, tz in enumerate(dd):
                    if tz.t == "=":
                        init_toks = dd[z + 1:]; break
                init = self.gen_stmts(init_toks, dict(env, ptr=allp), in_macro=True).strip()
                if not ref and init in ("nullptr", "0", "NULL"):
                    outs.append(f"device {tytxt}{'*' * stars} {nm} = {init};")
                    continue
                if ref:
                    outs.append(f"auto {nm} = &({init});")
                    scopes[-1].add(nm)
                else:
                    outs.append(f"auto {nm} = {init};")
            elif rest and rest[0].t == "[":
                if ref:
                    return None
                outs.append(f"device {tytxt}{'*' * stars} {nm}{text_sp(rest)};")
            elif not rest:
                if ref:
                    return None
                outs.append(f"device {tytxt}{'*' * stars} {nm};")
            else:
                return None
        # in a for-init only one declarator is allowed and the ';' is consumed by the for syntax
        end = e + 1 if e < len(toks) and toks[e].t == ";" else e
        res = " ".join(outs)
        if end == e:   # not terminated by ';' (should not happen)
            res = res.rstrip(";")
        return res, end

    def parse_unary(self, toks, i):
        """end index (exclusive) of the unary-expression starting at significant token i"""
        i = sig(toks, i)
        t = toks[i]
        if t.t in ("&", "*", "-", "+", "!", "~", "++", "--"):
            return self.parse_unary(toks, i + 1)
        if t.t == "(":
            c = match_close(toks, i)
            # a cast followed by its operand?
            inner = sigs(toks[i + 1:c])
            if inner and all(x.k == "id" or x.t in ("*", "::") for x in inner) and any(x.t in self.ctx.types for x in inner):
                return self.parse_unary(toks, c + 1)
            j = c + 1
        elif t.k in ("id", "num", "str", "chr"):
            j = i + 1
            # template args of a call: name<...>(
            nx = sig(toks, j)
            if nx < len(toks) and toks[nx].t == "<" and t.k == "id" and t.t in self.ctx.funcs:
                e = match_angle(toks, nx)
                if e > 0:
                    j = e + 1
        else:
            raise ValueError("unary operand " + text(toks[i:i + 10]))
        # postfix
        while True:
            nx = sig(toks, j)
            if nx >= len(toks):
                return j
            tn = toks[nx].t
            if tn == "(":
                j = match_close(toks, nx) + 1
            elif tn == "[":
                j = match_close(toks, nx, "[", "]") + 1
            elif tn in (".", "->"):
                j = sig(toks, nx + 1) + 1
            elif tn in ("++", "--"):
                j = nx + 1
            else:
                return j

    def try_cast(self, toks, i, env, scopes, ptr):
        c = match_close(toks, i)
        inner = sigs(toks[i + 1:c])
        if not inner or inner[-1].t != "*":
            return None
        if not all(x.k == "id" or x.t == "*" for x in inner):
            return None
        words = [x.t for x in inner if x.k == "id"]
        if not words or not any(w in self.ctx.types or w in env.get("tparams", ()) for w in words if w not in QUALS):
            return None
        stars = sum(1 for x in inner if x.t == "*")
        if stars != 1:
            return None
        ty = self.type_fix(" ".join(words))
        e = self.parse_unary(toks, c + 1)
        operand = self.gen_stmts(toks[c + 1:e], dict(env, ptr=ptr | set().union(*scopes)), in_macro=True)
        return f"_pcast<{ty}>({operand.strip()})", e

    def try_cxx_cast(self, toks, i, env, scopes, ptr):
        a = sig(toks, i + 1)
        if toks[a].t != "<":
            return None
        b = match_angle(toks, a)
        inner = sigs(toks[a + 1:b])
        if not inner or inner[-1].t != "*":
            return None
        ty = self.type_fix(" ".join(x.t for x in inner[:-1]))
        o = sig(toks, b + 1); c = match_close(toks, o)
        operand = self.gen_stmts(toks[o + 1:c], dict(env, ptr=ptr | set().union(*scopes)), in_macro=True)
        return f"_pcast<{ty}>({operand.strip()})", c + 1

    def rewrite_call(self, toks, i, g, env, scopes, ptr, fi):
        j = sig(toks, i + 1)
        targs = ""
        if j < len(toks) and toks[j].t == "<":
            e = match_angle(toks, j)
            if e < 0:
                return None
            targs = self.gen_stmts(toks[j:e + 1], env, in_macro=True)
            j = sig(toks, e + 1)
        if j >= len(toks) or toks[j].t != "(":
            return None
        c = match_close(toks, j)
        args = split_top(toks[j + 1:c])
        if len(args) == 1 and not sigs(args[0]):
            args = []
        allp = ptr | set().union(*scopes)
        outa = []
        for k, a in enumerate(args):
            at = self.gen_stmts(a, dict(env, ptr=allp), in_macro=True).strip()
            if at in ("nullptr", "NULL") and k in g.ptr_types:
                at = f"(device {self.type_fix(g.ptr_types[k])})nullptr"
            if g.ptr_params and k < len(g.ptr_params) and g.ptr_params[k]:
                at = f"&({at})"
            outa.append(at)
        lead = []
        if g.need_k:
            lead += ["threadIdx", "blockIdx", "blockDim", "gridDim"]
        for key in g.shared:
            if "::" in key:
                fn, nm = key.split("::")
                if fi is not None and fn == fi.name:
                    lead.append(nm)                     # caller owns it (recursion; not expected)
                else:
                    lead.append(sh_key_name(key))
            else:
                lead.append(key)
        return f"{toks[i].t}{targs}(" + ", ".join(lead + outa) + ")", c + 1


# ------------------------------------------------------------------------------------------------------- driver
def read_fragments():
    frags = []
    for fn in FRAGMENT_FILES:
        src = open(os.path.join(NATIVE, fn), encoding="utf-8").read()
        for m in re.finditer(r'static const char\* (\w+) = ((?:\s*R"KERNEL\(.*?\)KERNEL")+)\s*;', src, re.S):
            name = m.group(1)
            pieces = re.findall(r'R"KERNEL\((.*?)\)KERNEL"', m.group(2), re.S)
            frags.append((name, fn, "".join(pieces)))
    return frags


def apply_patches(frags):
    out = []
    for name, fn, body in frags:
        for pf, old, new in PATCHES:
            if pf != name:
                continue
            if old.startswith("@wrap:"):
                _, fname, macro = old.split(":")
                m = list(re.finditer(r"\bvoid\s+(?:__launch_bounds__\([^)]*\)\s*)?" + fname + r"\s*\(", body))
                if len(m) != 1:
                    raise SystemExit(f"cu2msl: wrap patch of {fname} matches {len(m)} times")
                o = body.index("{", m[0].end())
                d = 0
                for k in range(o, len(body)):
                    if body[k] == "{":
                        d += 1
                    elif body[k] == "}":
                        d -= 1
                        if d == 0:
                            break
                body = body[:o] + "{\n#if " + macro + "\n" + new + "\n#else" + body[o + 1:k] + "#endif\n}" + body[k + 1:]
                continue
            if old.startswith("@body:"):
                fname = old[6:]
                m = list(re.finditer(r"\bvoid\s+(?:__launch_bounds__\([^)]*\)\s*)?" + fname + r"\s*\(", body))
                if len(m) != 1:
                    raise SystemExit(f"cu2msl: body patch of {fname} matches {len(m)} times")
                o = body.index("{", m[0].end())
                d = 0
                for k in range(o, len(body)):
                    if body[k] == "{":
                        d += 1
                    elif body[k] == "}":
                        d -= 1
                        if d == 0:
                            break
                body = body[:o] + new + body[k + 1:]
                continue
            c = body.count(old)
            if c != 1:
                raise SystemExit(f"cu2msl: patch for {name} matches {c} times (CUDA source changed? review the Metal port)")
            body = body.replace(old, new)
        for rx, rep in REWRITES:
            body, n = rx.subn(rep, body)
            REWRITE_COUNT[rx.pattern] = REWRITE_COUNT.get(rx.pattern, 0) + n
        out.append((name, fn, body))
    return out


# ---- REWRITES: a construct that occurs in many units, rewritten wherever it is found (every fragment). Same operations, same order.
# The products of a block of 8 weights with the T tokens: each token requested its 8 inputs, waited, and did its products. On Apple
# GPUs (FMM_XB, see FMM_FW_FMA8) the inputs of FMM_XB tokens are requested first. Checked: at least one match in all (else the CUDA
# source changed).
_W = r"(?P<w>\w+)"
REWRITES = [(re.compile(
    r"#pragma unroll\n(?P<i>[ \t]*)for \(int t = 0; t < T; t\+\+\) \{\n"
    r"[ \t]*const float4\* xx = \(const float4\*\)\(xp \+ \(size_t\)t \* ldx\);\n"
    r"[ \t]*const float4 xa = __ldg\(xx\), xb = __ldg\(xx \+ 1\);\n"
    r"[ \t]*a0\[t\] = __fmaf_rn\(" + _W + r"\[0\], xa\.x, a0\[t\]\); a1\[t\] = __fmaf_rn\((?P=w)\[1\], xa\.y, a1\[t\]\);\n"
    r"[ \t]*a0\[t\] = __fmaf_rn\((?P=w)\[2\], xa\.z, a0\[t\]\); a1\[t\] = __fmaf_rn\((?P=w)\[3\], xa\.w, a1\[t\]\);\n"
    r"[ \t]*a0\[t\] = __fmaf_rn\((?P=w)\[4\], xb\.x, a0\[t\]\); a1\[t\] = __fmaf_rn\((?P=w)\[5\], xb\.y, a1\[t\]\);\n"
    r"[ \t]*a0\[t\] = __fmaf_rn\((?P=w)\[6\], xb\.z, a0\[t\]\); a1\[t\] = __fmaf_rn\((?P=w)\[7\], xb\.w, a1\[t\]\);\n"
    r"[ \t]*\}\n"),
    "#pragma unroll\n\\g<i>for (int t0_ = 0; t0_ < T; t0_ += (FMM_XB ? FMM_XB : 1)) {\n"
    "\\g<i>    float4 xa_[FMM_XB ? FMM_XB : 1], xb_[FMM_XB ? FMM_XB : 1];\n"
    "#pragma unroll\n\\g<i>    for (int u_ = 0; u_ < (FMM_XB ? FMM_XB : 1); u_++) if (t0_ + u_ < T) { const float4* xx = (const float4*)(xp + (size_t)(t0_ + u_) * ldx); xa_[u_] = __ldg(xx); xb_[u_] = __ldg(xx + 1); }\n"
    "#pragma unroll\n\\g<i>    for (int u_ = 0; u_ < (FMM_XB ? FMM_XB : 1); u_++) if (t0_ + u_ < T) {\n"
    "\\g<i>        const int t = t0_ + u_; const float4 xa = xa_[u_], xb = xb_[u_];\n"
    "\\g<i>        a0[t] = __fmaf_rn(\\g<w>[0], xa.x, a0[t]); a1[t] = __fmaf_rn(\\g<w>[1], xa.y, a1[t]);\n"
    "\\g<i>        a0[t] = __fmaf_rn(\\g<w>[2], xa.z, a0[t]); a1[t] = __fmaf_rn(\\g<w>[3], xa.w, a1[t]);\n"
    "\\g<i>        a0[t] = __fmaf_rn(\\g<w>[4], xb.x, a0[t]); a1[t] = __fmaf_rn(\\g<w>[5], xb.y, a1[t]);\n"
    "\\g<i>        a0[t] = __fmaf_rn(\\g<w>[6], xb.z, a0[t]); a1[t] = __fmaf_rn(\\g<w>[7], xb.w, a1[t]);\n"
    "\\g<i>    }\n"
    "\\g<i>}\n")]
REWRITE_COUNT = {}


def translate_all(frags):
    ctx = Ctx()
    for name, fn, body in frags:
        ctx.macros |= set(re.findall(r"^\s*#\s*define\s+(\w+)\(", body, re.M))
    parsed = []
    for name, fn, body in frags:
        toks = tokenize(body)
        for t in toks:
            if t.k == "id" and t.t in MSL_RESERVED:
                t.t = t.t + "_"
        toks = Gen.remove_tc(None, toks)
        units = parse_units(toks, ctx)
        parsed.append((name, fn, body, units))
    # two collection passes: types first (struct names are needed to classify params)
    for name, fn, body, units in parsed:
        for u in units:
            if u.kind == "struct":
                s = sigs(u.toks)
                if s[0].t == "typedef":
                    ctx.types.add(s[-2].t); ctx.structs.add(s[-2].t)
                else:
                    ctx.types.add(s[1].t); ctx.structs.add(s[1].t)
            elif u.kind == "other":
                s = sigs(u.toks)
                if s and s[0].t == "typedef":
                    ctx.types.add(s[-2].t)
            elif u.kind == "dir":
                s = sigs(u.toks)
                if len(s) > 2 and s[1].t == "define":
                    db = def_body(u.toks) or []
                    for uu in (parse_units(db, ctx, in_macro=True) if macro_has_decls(db) else []):
                        if uu.kind == "struct":
                            ss = sigs(uu.toks); ctx.types.add(ss[1].t); ctx.structs.add(ss[1].t)
    for name, fn, body, units in parsed:
        collect(units, ctx, name)
    finalize(ctx)
    if ctx.errors:
        raise SystemExit("cu2msl: " + "; ".join(ctx.errors))
    out = []
    for name, fn, body, units in parsed:
        g = Gen(ctx, name)
        msl = g.gen_units(units)
        out.append((name, fn, body, msl))
    return out, ctx


def cxx_raw(s, tag="MSL"):
    # split into pieces below 16 KB (MSVC limit irrelevant here, but keeps the generated file readable)
    pieces = []
    k = 0
    while k < len(s):
        cut = min(len(s), k + 12000)
        if cut < len(s):
            nl = s.rfind("\n", k, cut)
            if nl > k:
                cut = nl + 1
        pieces.append(s[k:cut]); k = cut
    if any(f'){tag}"' in p for p in pieces):
        raise SystemExit("raw string delimiter collision")
    return "\n".join(f'R"{tag}({p}){tag}"' for p in pieces)


def main():
    dump = None
    if "--dump" in sys.argv:
        dump = sys.argv[sys.argv.index("--dump") + 1]
        os.makedirs(dump, exist_ok=True)
    frags = apply_patches(read_fragments())
    for rx, _ in REWRITES:
        if REWRITE_COUNT.get(rx.pattern, 0) < 1:
            raise SystemExit("cu2msl: a rewrite matches nothing (CUDA source changed? review the Metal port)")
    print("cu2msl: rewrites applied:", sum(REWRITE_COUNT.values()), file=sys.stderr)
    res, ctx = translate_all(frags)
    prelude = open(os.path.join(HERE, "prelude.metal"), encoding="utf-8").read()
    lines = ["// msl_gen.inc -- GENERATED by native/metal/cu2msl.py from the CUDA kernel sources: DO NOT EDIT.",
             "// One entry per CUDA kernel fragment: the Metal backend replaces the fragment's exact text by its MSL",
             "// translation in the source given to the emulated NVRTC.", ""]
    lines.append("static const char* MSL_PRELUDE = " + cxx_raw(prelude) + ";")
    lines.append("struct MslFragment { const char* const* cuda; const char* msl; const char* name; };")
    for name, fn, body, msl in res:
        lines.append(f"static const char* MSL_{name} = " + cxx_raw(msl) + ";")
        if dump:
            open(os.path.join(dump, name + ".metal"), "w").write(msl)
    lines.append("static const MslFragment g_msl_fragments[] = {")
    for name, fn, body, msl in res:
        lines.append(f'    {{ &{name}, MSL_{name}, "{name}" }},')
    lines.append("};")
    h = hashlib.sha256("".join(m for _, _, _, m in res).encode()).hexdigest()[:16]
    lines.append(f'static const char* MSL_GEN_HASH = "{h}";')
    open(os.path.join(HERE, "msl_gen.inc"), "w").write("\n".join(lines) + "\n")
    if dump:
        open(os.path.join(dump, "prelude.metal"), "w").write(prelude)
    print(f"cu2msl: {len(res)} fragments, {sum(len(m) for *_, m in res)} bytes of MSL, hash {h}")


if __name__ == "__main__":
    main()
