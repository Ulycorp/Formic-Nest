// probe_main.mm -- J2.0 conformance probe (plan docs/PLAN_PORTAGE_MAC.md, criteria addendum H2), FIRST step on a Mac.
// Build:  clang++ -std=c++17 -O2 -ffp-contract=off -fobjc-arc -framework Metal -framework Foundation \
//             native/metal/probe_main.mm -o build/metal_probe
// Run:    build/metal_probe native/metal/conformance.metal native/fm_math.h > results/J20_metal_conformance.json
// It compiles conformance.metal at run time (mathMode = safe, precise functions, contraction off), runs it on inputs
// chosen to expose rounding (ties), contraction, subnormal flushing and conversions, computes the same expressions on
// the CPU and compares the bit patterns. Verdict: contract A if every test used by the graph matches, else contract B
// (the JSON lists what differs). Written on Windows (2026-11-20); first run on an Apple M3 on 2026-11-30 (phase B, M2).
// Extended on 2026-11-30: tests of ink_tanhf / fm_sigmoidf / fm_softplusf / fm_log1pf / vis_erff / vis_gelu / float -> int /
// floor / frexp / ldexp / fmin / fmax / uint -> float / bf16 bits, and for every test three counts: all inputs, the
// "normal domain" (inputs normal or zero AND IEEE result not subnormal) and the comparison with a CPU reference run
// with subnormals flushed (ARM64 FPCR.FZ, the FORMIC_FTZ witness of addendum H3).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "../fm_math.h"
#include "../ink_math.h"
#include "../vis_math.h"

static const float FM_INF_H = INFINITY;
FM_MATH_FUNCS(static inline, FM_INF_H)
INK_MATH_FUNCS(static inline)
VIS_MATH_FUNCS(static inline)

enum { T_ADD, T_MUL, T_FMA, T_MULADD, T_DIV, T_SQRT, T_RECSQRT, T_RSQRT, T_I2F, T_EXP, T_LOG, T_SILU, T_SUBIN, T_SUBOUT,
       T_BF16, T_SUBIN2, T_TANH, T_SIGM, T_SOFTPLUS, T_LOG1P, T_ERF, T_GELU, T_F2I, T_FLOOR, T_FREXP, T_LDEXP, T_FMIN, T_FMAX,
       T_U2F, T_BF16UP, T_SUB, T_N };
static const char* NAMES[T_N] = { "add", "mul", "fma", "mul_then_add", "div", "sqrt", "one_over_sqrt", "rsqrt(info)", "int_to_float",
                                  "fm_expf", "fm_logf", "fm_siluf", "subnormal_input", "subnormal_output", "bf16_round",
                                  "subnormal_input_runtime", "ink_tanhf", "fm_sigmoidf", "fm_softplusf", "fm_log1pf", "vis_erff",
                                  "vis_gelu", "float_to_int", "floor", "frexp", "ldexp", "fmin", "fmax", "uint_to_float",
                                  "bf16_bits_to_float", "sub" };
// tests whose failure breaks contract A (rsqrt is informative: the graph uses 1/sqrt)
static const bool USED[T_N] = { 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };

static inline float bf16r(float f) {
    uint32_t b; memcpy(&b, &f, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = (b | 0x00400000u) & 0xffff0000u;
    else { b += 0x7fffu + ((b >> 16) & 1u); b &= 0xffff0000u; }
    memcpy(&f, &b, 4); return f;
}
static inline uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float fromb(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

__attribute__((noinline)) static void cpu_ref(float a, float b, float c, int ia, float* o) {
    o[T_ADD] = a + b; o[T_MUL] = a * b; o[T_FMA] = std::fma(a, b, c);
    { volatile float p = a * b; o[T_MULADD] = p + c; }
    o[T_DIV] = a / b; o[T_SQRT] = std::sqrt(std::fabs(a)); o[T_RECSQRT] = 1.0f / std::sqrt(std::fabs(a));
    o[T_RSQRT] = 1.0f / std::sqrt(std::fabs(a));
    o[T_I2F] = (float)ia; o[T_EXP] = fm_expf(a * 0.25f); o[T_LOG] = fm_logf(std::fabs(a)); o[T_SILU] = fm_siluf(a);
    o[T_SUBIN] = a * 1.0f; o[T_SUBOUT] = a * 1e-30f; o[T_BF16] = bf16r(a * b);
    o[T_SUBIN2] = a * c + b;
    const float s = a * 0x1p-100f * 0x1p-20f;
    const float x = std::fabs(s) > 64.0f ? s * 0x1p-8f : s;
    o[T_TANH] = ink_tanhf(x); o[T_SIGM] = fm_sigmoidf(x); o[T_SOFTPLUS] = fm_softplusf(x); o[T_LOG1P] = fm_log1pf(std::fabs(x));
    o[T_ERF] = vis_erff(x * 0.125f); o[T_GELU] = vis_gelu(x * 0.125f);
    o[T_F2I] = (float)(int)(x * 1000.0f); o[T_FLOOR] = floorf(x * 3.0f + 0.5f);
    { int e; const float m = frexpf(a, &e); o[T_FREXP] = m + (float)e; }
    o[T_LDEXP] = ldexpf(b, (int)(ia % 300));
    o[T_FMIN] = std::fmin(a, c); o[T_FMAX] = std::fmax(a, c);
    o[T_U2F] = (float)(uint32_t)ia * 0.5f;
    { const uint32_t bb = bits(bf16r(b)); o[T_BF16UP] = fromb((bb >> 16) << 16); }
    o[T_SUB] = a - c;
}
static inline bool is_sub(float v) { const uint32_t b = bits(v); return (b & 0x7f800000u) == 0 && (b & 0x007fffffu) != 0; }
#if defined(__aarch64__)
static unsigned long long fpcr_get() { unsigned long long r; __asm__ __volatile__("mrs %0, fpcr" : "=r"(r)); return r; }
static void fpcr_set(unsigned long long r) { __asm__ __volatile__("msr fpcr, %0" :: "r"(r)); }
#else
static unsigned long long fpcr_get() { return 0; }
static void fpcr_set(unsigned long long) {}
#endif
// the same expressions with subnormals flushed to zero on the CPU (ARM64 FPCR.FZ = bit 24)
__attribute__((noinline)) static void cpu_ref_ftz(float a, float b, float c, int ia, float* o) {
    const unsigned long long r = fpcr_get(); fpcr_set(r | (1ULL << 24)); cpu_ref(a, b, c, ia, o); fpcr_set(r);
}

static std::string slurp(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) return ""; std::string s; char buf[65536]; size_t k;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k); fclose(f); return s;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) { fprintf(stderr, "usage: metal_probe conformance.metal fm_math.h\n"); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        // source = fm_math.h (macro definition) + one expansion line + conformance.metal
        std::string mathh = slurp(argv[2]), body = slurp(argv[1]);
        {   // ink_math.h and vis_math.h live next to fm_math.h
            std::string dir = argv[2]; const size_t cut = dir.find_last_of('/'); dir = cut == std::string::npos ? std::string() : dir.substr(0, cut + 1);
            mathh += "\n" + slurp((dir + "ink_math.h").c_str()) + "\n" + slurp((dir + "vis_math.h").c_str());
        }
        size_t inc = body.find("FM_MATH_FUNCS(static inline, FM_INF) is pasted");
        std::string src = mathh + "\n" + body;
        size_t anchor = src.find("enum { T_ADD");
        src.insert(anchor, "FM_MATH_FUNCS(static inline, FM_INF)\nINK_MATH_FUNCS(static inline)\nVIS_MATH_FUNCS(static inline)\n");
        (void)inc;
        MTLCompileOptions* opt = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) { opt.mathMode = MTLMathModeSafe; opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
        if (!lib) { fprintf(stderr, "compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"probe"] error:&err];
        id<MTLComputePipelineState> ss = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"simd_probe"] error:&err];
        if (!ps || !ss) { fprintf(stderr, "pipeline error: %s\n", err.localizedDescription.UTF8String); return 1; }

        // inputs: random normals over many binades, values near and below FLT_MIN, exact ties for add / mul, ints > 2^24
        const uint32_t N = 1u << 20;
        std::vector<float> A(N), B(N), C(N); std::vector<int> I(N);
        std::mt19937_64 rng(20261120);
        for (uint32_t i = 0; i < N; i++) {
            const uint32_t kind = i % 8;
            auto rnd = [&](int emin, int emax) {
                const uint32_t e = (uint32_t)(emin + (int)(rng() % (uint64_t)(emax - emin + 1)));
                return fromb(((uint32_t)(rng() & 1) << 31) | (e << 23) | (uint32_t)(rng() & 0x7fffff));
            };
            if (kind < 4) { A[i] = rnd(100, 154); B[i] = rnd(100, 154); C[i] = rnd(100, 154); }
            else if (kind == 4) { A[i] = rnd(1, 3); B[i] = rnd(120, 127); C[i] = rnd(1, 3); }               // near FLT_MIN
            else if (kind == 5) { A[i] = fromb((uint32_t)(rng() & 0x7fffff) | 1u); B[i] = 1.5f; C[i] = 1.0f; }  // subnormal inputs
            else if (kind == 6) { const float x = rnd(120, 130); A[i] = x; B[i] = x * 0x1p-24f * 1.5f; C[i] = x; } // add ties
            else { A[i] = rnd(110, 140); B[i] = rnd(110, 140); C[i] = -A[i] * B[i]; }                          // fma cancel
            I[i] = (int)(rng() & 0x7fffffff) - (int)(rng() & 0x3fffffff);
        }
        id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithBytes:C.data() length:N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bI = [dev newBufferWithBytes:I.data() length:N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bO = [dev newBufferWithLength:(size_t)N * T_N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS = [dev newBufferWithLength:32 * 4 * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bC offset:0 atIndex:2];
        [enc setBuffer:bI offset:0 atIndex:3]; [enc setBuffer:bO offset:0 atIndex:4]; [enc setBytes:&N length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:ss];
        [enc setBuffer:bS offset:0 atIndex:0]; [enc setBuffer:bA offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const float* O = (const float*)bO.contents; uint64_t bad[T_N] = { 0 }; uint32_t first[T_N]; for (int t = 0; t < T_N; t++) first[t] = UINT32_MAX;
        uint64_t bad_norm[T_N] = { 0 }, n_norm[T_N] = { 0 }, bad_ftz[T_N] = { 0 }; uint32_t first_norm[T_N]; for (int t = 0; t < T_N; t++) first_norm[t] = UINT32_MAX;
        uint64_t sub_in = 0, sub_flushed_in = 0, sub_out = 0, sub_flushed_out = 0;
        for (uint32_t i = 0; i < N; i++) {
            float r[T_N], rz[T_N]; cpu_ref(A[i], B[i], C[i], I[i], r); cpu_ref_ftz(A[i], B[i], C[i], I[i], rz);
            const bool in_norm = !is_sub(A[i]) && !is_sub(B[i]) && !is_sub(C[i]);
            for (int t = 0; t < T_N; t++) {
                const float gv = O[(size_t)i * T_N + t];
                const uint32_t g = bits(gv), c = bits(r[t]);
                const bool nan_both = std::isnan(r[t]) && std::isnan(gv);
                const bool diff = g != c && !nan_both;
                if (diff) { bad[t]++; if (first[t] == UINT32_MAX) first[t] = i; }
                if (in_norm && !is_sub(r[t])) { n_norm[t]++; if (diff) { bad_norm[t]++; if (first_norm[t] == UINT32_MAX) first_norm[t] = i; } }
                if (g != bits(rz[t]) && !(std::isnan(rz[t]) && std::isnan(gv))) bad_ftz[t]++;
            }
            if (std::fpclassify(r[T_SUBIN]) == FP_SUBNORMAL) { sub_in++; if (O[(size_t)i * T_N + T_SUBIN] == 0.0f) sub_flushed_in++; }
            if (std::fpclassify(r[T_SUBOUT]) == FP_SUBNORMAL) { sub_out++; if (O[(size_t)i * T_N + T_SUBOUT] == 0.0f) sub_flushed_out++; }
        }
        bool contractA = true, normalA = true;
        printf("{\n \"device\": \"%s\",\n \"inputs\": %u,\n \"tests\": {\n", dev.name.UTF8String, N);
        for (int t = 0; t < T_N; t++) {
            if (USED[t] && bad[t]) contractA = false;
            if (USED[t] && bad_norm[t]) normalA = false;
            printf("  \"%s\": {\"mismatches\": %llu, \"normal_domain\": %llu, \"normal_domain_mismatches\": %llu, \"mismatches_vs_cpu_ftz\": %llu, \"used_by_graph\": %s",
                   NAMES[t], (unsigned long long)bad[t], (unsigned long long)n_norm[t], (unsigned long long)bad_norm[t], (unsigned long long)bad_ftz[t], USED[t] ? "true" : "false");
            if (bad_norm[t]) {
                const uint32_t i = first_norm[t]; float r[T_N]; cpu_ref(A[i], B[i], C[i], I[i], r);
                printf(", \"first_normal\": {\"a\": \"%08x\", \"b\": \"%08x\", \"c\": \"%08x\", \"gpu\": \"%08x\", \"cpu\": \"%08x\"}",
                       bits(A[i]), bits(B[i]), bits(C[i]), bits(O[(size_t)i * T_N + t]), bits(r[t]));
            }
            if (bad[t]) {
                const uint32_t i = first[t]; float r[T_N]; cpu_ref(A[i], B[i], C[i], I[i], r);
                printf(", \"first\": {\"a\": \"%08x\", \"b\": \"%08x\", \"c\": \"%08x\", \"gpu\": \"%08x\", \"cpu\": \"%08x\"}",
                       bits(A[i]), bits(B[i]), bits(C[i]), bits(O[(size_t)i * T_N + t]), bits(r[t]));
            }
            printf("}%s\n", t + 1 < T_N ? "," : "");
        }
        const uint32_t* S = (const uint32_t*)bS.contents;
        printf(" },\n \"subnormal_inputs\": %llu, \"flushed_inputs\": %llu, \"subnormal_outputs\": %llu, \"flushed_outputs\": %llu,\n",
               (unsigned long long)sub_in, (unsigned long long)sub_flushed_in, (unsigned long long)sub_out, (unsigned long long)sub_flushed_out);
        printf(" \"simd_width\": %u, \"ballot_odd_lanes\": \"%08x\", \"prefix_sum_lane31\": %u,\n", S[0], S[1], S[4 * 31 + 2]);
        printf(" \"normal_domain_identical\": %s,\n", normalA ? "true" : "false");
        printf(" \"verdict\": \"%s\"\n}\n", contractA ? "contract A possible (bit-identical to the CPU on every probed operation)"
               : (normalA ? "subnormals flushed to zero by the GPU; every probed operation is bit-identical to the CPU in the normal domain (addendum H2: contract A in practice iff the graphs produce no subnormal)"
                          : "contract B: see the mismatching tests (addendum H2)"));
        return 0;
    }
}
