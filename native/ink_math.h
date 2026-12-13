// ink_math.h -- portable tanh of the Inkling graph (softcaps, message gates), same conventions as fm_math.h: only IEEE
// basic operations in a fixed order (+ fm_expf), one source for the CPU and NVRTC (stringified macro) so that the CPU
// and GPU Inkling graphs can be bit-identical. Algorithm: Cephes tanhf (odd minimax polynomial for |x| < 0.625,
// 1 - 2 / (exp(2|x|) + 1) above, ~2 ulp).
#pragma once

#define INK_MATH_FUNCS(FMQ) \
FMQ float ink_tanhf(float x) { \
    if (!(x == x)) return x; \
    float z = x < 0.0f ? -x : x; \
    if (z > 9.01091289f) return x < 0.0f ? -1.0f : 1.0f; \
    if (z >= 0.625f) { \
        float s = fm_expf(z + z); \
        float r = 1.0f - 2.0f / (s + 1.0f); \
        return x < 0.0f ? -r : r; \
    } \
    if (x == 0.0f) return x; \
    float q = x * x; \
    float p = -5.70498872745e-3f; \
    p = p * q + 2.06390887954e-2f; \
    p = p * q + -5.37397155531e-2f; \
    p = p * q + 1.33314422036e-1f; \
    p = p * q + -3.33332819422e-1f; \
    return x + x * q * p; \
}
