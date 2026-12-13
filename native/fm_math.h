// fm_math.h -- portable transcendental functions of the R0 v3 text graph, ONE source for the CPU (C++) and the GPU
// (NVRTC, via stringification of the same macro). Only IEEE basic operations (+ - * /, floorf, frexpf, ldexpf: exact
// on both sides) in a fixed order; compile without FMA contraction (MSVC /fp:precise, g++ -ffp-contract=off, NVRTC
// --fmad=false). Algorithms: Cephes expf / logf (range reduction + minimax polynomials, ~1 ulp), log1p by the
// Goldberg/Kahan correction. They replace libm in silu / sigmoid / softplus / softmax / GDN decay so that the CPU and
// the GPU graphs are bit-identical (numeric contract R0 v3, docs/CRITERES_NUMERIQUES_R0V3.md).
#pragma once

#define FM_MATH_FUNCS(FMQ, INF) \
FMQ float fm_expf(float x) { \
    if (!(x == x)) return x; \
    if (x > 88.72283905206835f) return INF; \
    if (x < -103.972077083991796f) return 0.0f; \
    float fx = floorf(1.44269504088896341f * x + 0.5f); \
    float r = x - fx * 0.693359375f; \
    r = r - fx * -2.12194440e-4f; \
    float z = r * r; \
    float y = 1.9875691500e-4f; \
    y = y * r + 1.3981999507e-3f; \
    y = y * r + 8.3334519073e-3f; \
    y = y * r + 4.1665795894e-2f; \
    y = y * r + 1.6666665459e-1f; \
    y = y * r + 5.0000001201e-1f; \
    y = y * z + r; \
    y = y + 1.0f; \
    return ldexpf(y, (int)fx); \
} \
FMQ float fm_logf(float x) { \
    if (!(x == x) || x == INF) return x; \
    if (x <= 0.0f) return x == 0.0f ? -INF : (INF - INF); \
    int e; float m = frexpf(x, &e); \
    if (m < 0.707106781186547524f) { e = e - 1; m = m + m - 1.0f; } else { m = m - 1.0f; } \
    float z = m * m; \
    float y = 7.0376836292e-2f; \
    y = y * m + -1.1514610310e-1f; \
    y = y * m + 1.1676998740e-1f; \
    y = y * m + -1.2420140846e-1f; \
    y = y * m + 1.4249322787e-1f; \
    y = y * m + -1.6668057665e-1f; \
    y = y * m + 2.0000714765e-1f; \
    y = y * m + -2.4999993993e-1f; \
    y = y * m + 3.3333331174e-1f; \
    y = y * m * z; \
    float fe = (float)e; \
    y = y + fe * -2.12194440e-4f; \
    y = y - 0.5f * z; \
    float r = m + y; \
    r = r + fe * 0.693359375f; \
    return r; \
} \
FMQ float fm_log1pf(float x) { \
    float u = 1.0f + x; \
    if (u == 1.0f) return x; \
    if (u == INF) return u; \
    return fm_logf(u) * (x / (u - 1.0f)); \
} \
FMQ float fm_sigmoidf(float x) { return 1.0f / (1.0f + fm_expf(-x)); } \
FMQ float fm_siluf(float x) { return x / (1.0f + fm_expf(-x)); } \
FMQ float fm_softplusf(float x) { return x > 20.0f ? x : fm_log1pf(fm_expf(x)); }

#define FM_STR2(...) #__VA_ARGS__
#define FM_STR(...) FM_STR2(__VA_ARGS__)
