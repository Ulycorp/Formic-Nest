// vis_math.h -- portable erf of the vision towers (exact GELU), same conventions as fm_math.h: IEEE basic operations in a
// fixed order (+ fm_expf), one source for the CPU and NVRTC (stringified macro), so that the CPU and GPU towers are
// bit-identical. Algorithm: Cephes erff / erfcf (single precision, polynomial for |x| < 1, exp(-x^2) * rational form above).
#pragma once

#define VIS_MATH_FUNCS(FMQ) \
FMQ float vis_erff(float x) { \
    if (!(x == x)) return x; \
    float a = x < 0.0f ? -x : x; \
    if (a < 1.0f) { \
        float z = x * x; \
        float y = 7.853861353153693e-5f; \
        y = y * z + -8.010193625184903e-4f; \
        y = y * z + 5.188327685732524e-3f; \
        y = y * z + -2.685381193529856e-2f; \
        y = y * z + 1.128358514861418e-1f; \
        y = y * z + -3.761262582423300e-1f; \
        y = y * z + 1.128379165726710e+0f; \
        return x * y; \
    } \
    if (a > 9.0f) return x < 0.0f ? -1.0f : 1.0f; \
    float z = fm_expf(-(a * a)); \
    float q = 1.0f / a, y = 1.0f / (a * a), p; \
    if (a < 2.0f) { \
        p = 2.326819970068386e-2f; \
        p = p * y + -1.387039388740657e-1f; \
        p = p * y + 3.687424674597105e-1f; \
        p = p * y + -5.824733027278666e-1f; \
        p = p * y + 6.210004621745983e-1f; \
        p = p * y + -4.944515323274145e-1f; \
        p = p * y + 3.404879937665872e-1f; \
        p = p * y + -2.741127028184656e-1f; \
        p = p * y + 5.638259427386472e-1f; \
    } else { \
        p = -1.047766399936249e+1f; \
        p = p * y + 1.297719955372516e+1f; \
        p = p * y + -7.495518717768503e+0f; \
        p = p * y + 2.921019019210786e+0f; \
        p = p * y + -1.015265279202700e+0f; \
        p = p * y + 4.218463358204948e-1f; \
        p = p * y + -2.820767439740514e-1f; \
        p = p * y + 5.641895067754075e-1f; \
    } \
    float r = 1.0f - z * q * p; \
    return x < 0.0f ? -r : r; \
} \
FMQ float vis_gelu(float x) { return 0.5f * x * (1.0f + vis_erff(x / 1.41421354f)); }
