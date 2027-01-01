// cuda_backend.inc -- included by formic_core.cpp. CUDA backend of Formic Nest (formerly Formic Runtime R0 v2).
//
// * Driver API + NVRTC loaded at RUNTIME (nvcuda.dll / libcuda.so.1, nvrtc64_120_0.dll / libnvrtc.so.12): no CUDA
//   toolkit is needed to build the core; kernels are compiled for the detected GPU (sm_XY cubin) at first use.
// * One kernel family: FV2 group decode fused with GEMV/small GEMM. 8 threads per FV2 group (lane = row) reproduce the
//   AVX2 decoder exactly (same word-stream order via __ballot_sync + prefix popcount) and the SAME per-row accumulation
//   order as the CPU T <= 8 path (a0: coords 0,2,4,6, a1: 1,3,5,7, fmaf, y = bf16(a0 + a1)) -> GPU rows are
//   bit-identical to CPU rows, so any CPU/GPU row partition gives identical results.
// * Placement per matrix: a resident prefix of `gpu_groups` FV2 groups in VRAM (gpu / hybrid modes); the remaining
//   groups run on CPU (hybrid) or are streamed to the GPU in compressed chunks through two staging buffers (stream).
#ifdef _WIN32
static void* dl_open(const char* p) { return (void*)LoadLibraryExA(p, nullptr, strchr(p, '\\') || strchr(p, '/') ? LOAD_WITH_ALTERED_SEARCH_PATH : 0); }
static void* dl_sym(void* h, const char* s) { return (void*)GetProcAddress((HMODULE)h, s); }
#else
#include <dlfcn.h>
static void* dl_open(const char* p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void* dl_sym(void* h, const char* s) { return dlsym(h, s); }
#endif

typedef int CUresult; typedef int CUdevice; typedef void* CUcontext; typedef void* CUmodule; typedef void* CUfunction;
typedef void* CUstream; typedef void* CUevent; typedef unsigned long long CUdeviceptr;
typedef void* CUgraph; typedef void* CUgraphExec;                 // A2: CUDA graphs (optional symbols)

struct CudaApi {
    void *hcu = nullptr, *hrtc = nullptr;
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int*);
    CUresult (*cuDeviceGet)(CUdevice*, int);
    CUresult (*cuDeviceGetName)(char*, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*cuDeviceTotalMem)(size_t*, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuMemGetInfo)(size_t*, size_t*);
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemAllocHost)(void**, size_t);
    CUresult (*cuMemFreeHost)(void*);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;   // W4 (batch gather)
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned, size_t);
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream*, unsigned);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned);
    CUresult (*cuEventCreate)(CUevent*, unsigned);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuModuleLoadData)(CUmodule*, const void*);
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
    CUresult (*cuGetErrorString)(CUresult, const char**);
    CUresult (*cuFuncGetAttribute)(int*, int, CUfunction);
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int);
    // A2 (optional: null if the driver lacks them -> no CUDA graphs)
    CUresult (*cuStreamBeginCapture)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;
    CUresult (*cuStreamQuery)(CUstream) = nullptr;        // optional: on Windows it hands the launches made so far over to the card
    // virtual memory (optional, q4_vm.inc)
    CUresult (*cuMemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr; CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemCreate)(unsigned long long*, size_t, const void*, unsigned long long) = nullptr; CUresult (*cuMemRelease)(unsigned long long) = nullptr;
    CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, unsigned long long, unsigned long long) = nullptr; CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = nullptr; CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const void*, size_t) = nullptr; CUresult (*cuMemGetAllocationGranularity)(size_t*, const void*, int) = nullptr; CUresult (*cuCtxGetDevice)(CUdevice*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;       // optional: a module recompiled live frees the old one
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int*, CUfunction, int, size_t) = nullptr;   // session 8 (optional)
    int (*nvrtcCreateProgram)(void**, const char*, const char*, int, const char* const*, const char* const*);
    int (*nvrtcCompileProgram)(void*, int, const char* const*);
    int (*nvrtcGetCUBINSize)(void*, size_t*);
    int (*nvrtcGetCUBIN)(void*, char*);
    int (*nvrtcGetProgramLogSize)(void*, size_t*);
    int (*nvrtcGetProgramLog)(void*, char*);
    int (*nvrtcDestroyProgram)(void**);
    int (*nvrtcVersion)(int*, int*);
};

// kernel development: FORMIC_KSRC_DIR = a folder whose <name>.cu files replace the built-in kernel sources (no rebuild of the library)
static std::string fm_ksrc(const char* name, const char* dflt) {
    const char* d = getenv("FORMIC_KSRC_DIR"); if (!d || !*d) return dflt;
    FILE* f = fopen((std::string(d) + "/" + name + ".cu").c_str(), "rb"); if (!f) return dflt;
    std::string s; char b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s;
}
#define FM_KSRC(X) fm_ksrc(#X, X)
static const char* FV2_KERNEL_SRC = R"KERNEL(
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8; typedef unsigned long long u64;
struct FVDev {
    const u8* data;      // device bytes of the groups [g0, g0 + ng) (resident prefix or streamed chunk)
    const u64* grpoff;   // device copy of the FULL group offset table of the matrix
    u64 base;            // host grpoff[g0] (offset of `data` inside the FV2 data area)
    const u8* sym;       // 7 x 4096 symbol of each slot
    const u32* fc;       // 7 x 256  freq | cum << 16
    const float* hs;     // m half steps (f32(step) / 2)
    int lo[8]; u32 esc[8];
    int n, g0, ng;
};
__device__ __forceinline__ float bf16r(float f) {
    u32 b = __float_as_uint(f); b += 0x7fffu + ((b >> 16) & 1u); b &= 0xffff0000u; return __uint_as_float(b);
}
struct Lane { u32 x; const u8* wp; const u8* raw; u32 nraw, ri; };
__device__ __forceinline__ u32 dstep(Lane& L, const FVDev& F, int tab, bool active, int gbase, int sub) {
    u32 slot = L.x & 4095u;
    u32 s = __ldg(F.sym + tab * 4096 + slot);
    u32 fc = __ldg(F.fc + tab * 256 + s);
    u32 x = (fc & 0xffffu) * (L.x >> 12) + slot - (fc >> 16);
    bool need = active && x < 65536u;
    u32 m = (__ballot_sync(0xffffffffu, need) >> gbase) & 0xffu;
    if (need) {
        u32 pre = __popc(m & ((1u << sub) - 1u));
        u32 w = (u32)L.wp[2 * pre] | ((u32)L.wp[2 * pre + 1] << 8);
        x = (x << 16) | w;
    }
    L.wp += 2 * __popc(m);
    L.x = x;
    return s;
}
__device__ __forceinline__ int dval(Lane& L, const FVDev& F, int tab, u32 s) {
    if (s < F.esc[tab]) return F.lo[tab] + (int)s;
    int v = 0;
    if (L.ri < L.nraw) { const u8* p = L.raw + 4 * L.ri; v = (int)((u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24)); }
    L.ri++; return v;
}
template <int T>
__device__ void gemv_body(const FVDev F, const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int* err) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gl = tid >> 3, lane = threadIdx.x & 31, sub = lane & 7, gbase = lane & ~7;
    const bool active = gl < F.ng;
    const int g = F.g0 + (active ? gl : 0);
    const u8* p = F.data + (F.grpoff[g] - F.base);
    Lane L;
    u32 nr[8]; u32 off = 0;
    for (int l = 0; l < 8; l++) { const u8* q = p + 4 * l; nr[l] = (u32)q[0] | ((u32)q[1] << 8) | ((u32)q[2] << 16) | ((u32)q[3] << 24); }
    for (int l = 0; l < sub; l++) off += nr[l];
    u32 tot = 0; for (int l = 0; l < 8; l++) tot += nr[l];
    L.raw = p + 32 + 4 * off; L.nraw = nr[sub]; L.ri = 0;
    const u8* st = p + 32 + 4 * tot + 4 * sub;
    L.x = (u32)st[0] | ((u32)st[1] << 8) | ((u32)st[2] << 16) | ((u32)st[3] << 24);
    L.wp = p + 32 + 4 * tot + 32;
    const int row = 8 * g + sub;
    const float hs = F.hs[row];
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int nb = F.n / 8;
    for (int j = 0; j < nb; j++) {
        int c = (int)dstep(L, F, 0, active, gbase, sub) & 1;
        int tab = 1 + c, vs = 0; float w[8];
        for (int i = 0; i < 7; i++) {
            int v = dval(L, F, tab, dstep(L, F, tab, active, gbase, sub)); vs += v;
            w[i] = bf16r(__fmul_rn(__int2float_rn(2 * v + c), hs));
        }
        int pp = vs & 1, tk = 3 + 2 * c + pp;
        int k = dval(L, F, tk, dstep(L, F, tk, active, gbase, sub));
        w[7] = bf16r(__fmul_rn(__int2float_rn(2 * (2 * k + pp) + c), hs));
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float* xx = X + (size_t)t * ldx + 8 * j;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                a0[t] = __fmaf_rn(w[i], __ldg(xx + i), a0[t]);
                a1[t] = __fmaf_rn(w[i + 1], __ldg(xx + i + 1), a1[t]);
            }
        }
    }
    if (!active) return;
    if (L.x != 65536u || L.ri != L.nraw) atomicExch(err, 1);
#pragma unroll
    for (int t = 0; t < T; t++) Y[(size_t)t * ldy + row] = bf16r(__fadd_rn(a0[t], a1[t]));
}
#define K(T) extern "C" __global__ void __launch_bounds__(128) fv2_gemv_t##T(const FVDev F, const float* X, int ldx, float* Y, int ldy, int* err) { gemv_body<T>(F, X, ldx, Y, ldy, err); }
K(1) K(2) K(3) K(4) K(5) K(6) K(7) K(8)
)KERNEL" R"KERNEL(
// ===================================================================================== R0 v3 kernel "fk" (FV2-K)
// One warp = one work unit = (tile of 4 FV2 groups = 32 rows, K segment). Lanes 8q..8q+7 decode the 8 rows of group q in
// lockstep exactly like the AVX2 decoder (shared word stream, ballot + prefix popcount). Several matrices sharing the
// same input are processed by ONE launch (blocks are assigned to jobs). The two coordinate tables (6/8 of the symbols)
// live in shared memory as packed entries; the coset symbol is decoded by comparisons; the last-coordinate tables
// (1/8 of the symbols) are read through L1. Weights: bf16_rne(f32(U) * hs) with the hardware RNE conversion (sm_80+),
// bit-identical to the CPU rounding. Accumulation per row and token: a0 (coords 0,2,4,6) / a1 (1,3,5,7) fmaf in column
// order inside a segment, p_s = a0 + a1; nseg == 1: y = bf16(p_0); else partials P[s] reduced in order by fk_reduce.
struct FKJob {
    const u8* data; const u64* grpoff; u64 base;
    const u32* vtab; const u8* ksym; const u32* kfc; const float* hs; const u32* res;
    const float* X; float* Y; float* P;
    int lo[8]; u32 esc[8];
    u32 c_cum1, c_cum2, c_f0, c_f1, c_f2;
    int n, m, ldx, ldy, g0, ng, nseg, sbk, stride, upw, block0, nunits;
};
struct FKLaunch { FKJob job[6]; int njobs; };
// (R0 v3 S4.4g: an in-kernel "last warp reduces the tile" variant of fk_reduce was measured 30 % SLOWER on the RTX 2050,
//  even when not executed -- its mere presence degrades the main loop's code -- and was removed.)
__device__ __forceinline__ float bf16r_any(float f) { return bf16r(f); }
__device__ __forceinline__ void bf16x2(float a, float b, float& ra, float& rb) {
#if __CUDA_ARCH__ >= 800
    u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
    ra = __uint_as_float(r << 16); rb = __uint_as_float(r & 0xffff0000u);
#else
    ra = bf16r(a); rb = bf16r(b);
#endif
}
struct KLane { u32 x; const u8* wp; u32 ri; };
#ifndef FK_RN2
#define FK_RN2 1           // 1: branch-free renormalisation with precomputed lane masks
#endif
#if FK_RN2
// lt = lanes of my group below me, gm = my group's 8 lanes (both precomputed per thread)
__device__ __forceinline__ void renorm2(KLane& L, u32 nx, bool active, u32 lt, u32 gm) {
    const bool need = active && nx < 65536u;
    const u32 b = __ballot_sync(0xffffffffu, need);
    const u32 w = (u32)__ldg((const unsigned short*)(L.wp + 2 * __popc(b & lt)));    // speculative read (always in bounds: group padding)
    L.x = need ? ((nx << 16) | w) : nx;
    L.wp += 2 * __popc(b & gm);
}
#endif
__device__ __forceinline__ void renorm(KLane& L, u32 nx, bool active, int gbase, int sub) {
    bool need = active && nx < 65536u;
    u32 m = (__ballot_sync(0xffffffffu, need) >> gbase) & 0xffu;
#ifdef FK_FAKEWORD
    if (need) { u32 pre = __popc(m & ((1u << sub) - 1u)); nx = (nx << 16) | (0x9e37u ^ pre); }      // timing experiment only (wrong results)
#else
    if (need) { u32 pre = __popc(m & ((1u << sub) - 1u)); nx = (nx << 16) | (u32)*(const u16*)(L.wp + 2 * pre); }
#endif
    L.wp += 2 * __popc(m);
    L.x = nx;
}
#if FK_RN2
#define RN(L, X) renorm2(L, X, active, lt, gm)
#else
#define RN(L, X) renorm(L, X, active, gbase, sub)
#endif
#ifndef FK_PF
#define FK_PF 256          // L1 prefetch distance of the word stream (bytes ahead of the read pointer, 0 = off)
#endif
#ifndef FK_VT8
#define FK_VT8 1           // 1: coordinate tables as symbol bytes + f|cum (10 KB smem instead of 32 KB, leaves L1 to the streams)
#endif
#ifndef FK_V2LOOP
#define FK_V2LOOP 0        // 1: previous loop body (kept for measurements)
#endif
// R0 v3 n°2: Tensor-Core variant of the fk kernel (entries fk_ct* / fk_ce*, chosen per matrix by the host, sm_80+):
// products bf16 x bf16 -> fp32 by mma.sync m16n8k8, any T <= 8 for the price of one. The packing pk2 TRUNCATES to bf16,
// which is exact here: weights are bf16-rounded by bf16x2 and every projection input of the graph is bf16-valued
// (outputs of bf16r in the norm / SwiGLU / GDN / attention kernels). Per matrix, T = 1 and T <= 8 give the same bits.
// per warp: 32 rows x 8 columns (one E8 block) of decoded BF16 weights, 16 B per row (conflict-free ldmatrix), 512 B
__shared__ __align__(16) u32 s_tc[8][32 * 4];
__device__ __forceinline__ u32 pk2(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }
// RTX 20 (TC_HALF, sm_75): Tensor Cores for fp16, not for bf16. The same bf16 values go through them written in fp16, which holds their 8
// significant bits from 2^-17 to 65504 (smaller values: multiples of 2^-24). tc_h: a value; tc_b2h: a pair of bf16 values
#ifndef TC_HALF
#define TC_HALF (__CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800)
#endif
#if TC_HALF
__device__ __forceinline__ u32 tc_h(const float v) { unsigned short r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(fminf(fmaxf(v, -65504.f), 65504.f))); return (u32)r; }
__device__ __forceinline__ u32 tc_b2h(const u32 w) { return tc_h(__uint_as_float(w << 16)) | (tc_h(__uint_as_float(w & 0xffff0000u)) << 16); }
__device__ __forceinline__ void mma_f16_k8(float* d, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
}
#endif
__device__ __forceinline__ void ldsm_x2(u32& r0, u32& r1, const void* p) {
#if __CUDA_ARCH__ >= 750
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
#else
    r0 = r1 = 0u; __trap();
#endif
}
__device__ __forceinline__ void mma_bf16_k8(float* d, u32 a0, u32 a1, u32 b0) {
#if TC_HALF
    mma_f16_k8(d, tc_b2h(a0), tc_b2h(a1), tc_b2h(b0));
#elif __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
#else
    __trap();
#endif
}
#if FK_VT8
__shared__ u32 s_vt[2048 + 512];               // bytes [0, 8192): 2 x 4096 symbols | words [2048, 2560): 2 x 256 f | cum << 16
#else
__shared__ u32 s_vt[2 * 4096];
#endif
// one coordinate-table step (tables 1 + c, shared memory, 32-bit addressing); returns the symbol
__device__ __forceinline__ u32 vstep(KLane& L, u32 c, bool active, int gbase, int sub, u32 lt, u32 gm) {
#if FK_VT8
    const u32 sl = L.x & 4095u;
    const u32 s = ((const u8*)s_vt)[(c << 12) | sl];
    const u32 fc = s_vt[2048u + (c << 8) + s];
    RN(L, (fc & 0xffffu) * (L.x >> 12) + sl - (fc >> 16));
    return s;
#else
    const u32 e = s_vt[(c << 12) | (L.x & 4095u)];
    RN(L, ((e >> 8) & 4095u) * (L.x >> 12) + (e >> 20));
    return e & 255u;
#endif
}
)KERNEL" R"KERNEL(
template <int T, bool ESC, bool TC>
__device__ __forceinline__ void fk_body(const FKJob& J, const u32* __restrict__ vt, int* err) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane & 7, gq = lane >> 3, gbase = lane & ~7;
    const int nb = J.n / 8;
    const int bl = blockIdx.x - J.block0;
    const u32 gm = 0xffu << gbase, lt = ((1u << lane) - 1u) & gm;
#if !FK_V2LOOP
    // job scalars hoisted to registers (no dynamically indexed parameter loads in the loop)
    const u32 cc1 = J.c_cum1, cc2 = J.c_cum2, cf0 = J.c_f0, cf1 = J.c_f1, cf2 = J.c_f2;
    const int lo1 = J.lo[1], lo2 = J.lo[2], lo3 = J.lo[3], lo4 = J.lo[4], lo5 = J.lo[5], lo6 = J.lo[6];
    const u32 es1 = J.esc[1], es2 = J.esc[2], es3 = J.esc[3], es4 = J.esc[4], es5 = J.esc[5], es6 = J.esc[6];
    const u8* __restrict__ ksym = J.ksym; const u32* __restrict__ kfc = J.kfc; const float* __restrict__ Xg = J.X;
    const int ldx = J.ldx, upw = J.upw, nunits = J.nunits, nseg = J.nseg, sbk = J.sbk;
    for (int k = 0; k < upw; k++) {
        const int u = (bl * upw + k) * 8 + warp;
        if (u >= nunits) break;                                    // warp-uniform
        const int tile = u / nseg, seg = u - tile * nseg;
        const int gl = tile * 4 + gq; const bool active = gl < J.ng;
        const int g = J.g0 + (active ? gl : 0);
        const u8* p = J.data + (J.grpoff[g] - J.base);
        u32 nr = 0, roff = 0, tot = 0;
        {   // groups are 4-byte aligned only
#pragma unroll
          for (int l = 0; l < 8; l++) { const u32 v = *(const u32*)(p + 4 * l); tot += v; if (ESC) { if (l < sub) roff += v; if (l == sub) nr = v; } } }
        const u8* raw = p + 32 + 4 * roff;
        KLane L;
        if (seg == 0) { L.x = *(const u32*)(p + 32 + 4 * tot + 4 * sub); L.wp = p + 32 + 4 * tot + 32; L.ri = 0; }
        else { const u32* r = J.res + ((size_t)g * (nseg - 1) + seg - 1) * J.stride; L.x = r[sub]; L.wp = p + r[8]; L.ri = ESC ? r[9 + sub] : 0; }
        const int row = 8 * g + sub;
        const float hs = J.hs[row];
        float dacc[2][4] = { { 0.f, 0.f, 0.f, 0.f }, { 0.f, 0.f, 0.f, 0.f } };    // TC
        const int g8 = lane >> 2, c4 = lane & 3;
        float a0[T], a1[T];                                                         // FFMA
#pragma unroll
        for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        const float* xp = Xg + 8 * j0;
        for (int j = j0; j < j1; j++, xp += 8) {
#if FK_PF
            asm volatile("prefetch.global.L1 [%0];" :: "l"(L.wp + FK_PF));
#endif
            // coset symbol: table 0 decoded by comparisons (branch-free)
            const u32 slot = L.x & 4095u;
            const bool g1 = slot >= cc1, g2 = slot >= cc2;
            const u32 f = g2 ? cf2 : (g1 ? cf1 : cf0), cm = g2 ? cc2 : (g1 ? cc1 : 0u);
            const u32 c = (g1 && !g2) ? 1u : 0u;
            RN(L, f * (L.x >> 12) + slot - cm);
            const int lov = c ? lo2 : lo1; const int ub = 2 * lov + (int)c;
            const u32 esv = c ? es2 : es1;
            float uf[8]; u32 xs = 0; int vs = 0;
#pragma unroll
            for (int i = 0; i < 7; i++) {
                const u32 s = vstep(L, c, active, gbase, sub, lt, gm);
                int U;
                if (ESC) {
                    int v = lov + (int)s;
                    if (s == esv) { v = 0; if (L.ri < nr) v = *(const int*)(raw + 4 * L.ri); L.ri++; }
                    vs += v; U = 2 * v + (int)c;
                } else { xs ^= s; U = 2 * (int)s + ub; }
                uf[i] = __fmul_rn(__int2float_rn(U), hs);
            }
            const u32 pp = ESC ? (u32)(vs & 1) : ((xs ^ (u32)lov) & 1u);
            const u32 tki = 2u * c + pp;                                 // 0..3 -> table 3 + tki
            {
                const u32 sl = L.x & 4095u;
                const u32 s = __ldg(ksym + (tki << 12) + sl);
                const u32 fc = __ldg(kfc + (tki << 8) + s);
                RN(L, (fc & 0xffffu) * (L.x >> 12) + sl - (fc >> 16));
                const int lok = tki == 0 ? lo3 : (tki == 1 ? lo4 : (tki == 2 ? lo5 : lo6));
                int k8 = lok + (int)s;
                if (ESC) { const u32 esk = tki == 0 ? es3 : (tki == 1 ? es4 : (tki == 2 ? es5 : es6));
                           if (s == esk) { k8 = 0; if (L.ri < nr) k8 = *(const int*)(raw + 4 * L.ri); L.ri++; } }
                uf[7] = __fmul_rn(__int2float_rn(2 * (2 * k8 + (int)pp) + (int)c), hs);
            }
            float w[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], w[i], w[i + 1]);
            if constexpr (TC) {   // weights of this block -> the warp's 32 x 8 tile; 2 Tensor-Core MMAs m16n8k8 (rows 0-15, 16-31), tokens = n
                u32* tl = s_tc[warp];
                *(uint4*)(tl + lane * 4) = make_uint4(pk2(w[0], w[1]), pk2(w[2], w[3]), pk2(w[4], w[5]), pk2(w[6], w[7]));
                __syncwarp();
                u32 b0 = 0u;                                             // B fragment: token g8, k = 2c4, 2c4 + 1
                if (g8 < T) { const float2 x0 = __ldg((const float2*)(xp + (size_t)g8 * ldx + 2 * c4)); b0 = pk2(x0.x, x0.y); }
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    u32 f0, f1;
                    ldsm_x2(f0, f1, tl + (16 * h + (lane & 15)) * 4);    // lanes 0-7: rows 0-7, lanes 8-15: rows 8-15
                    mma_bf16_k8(dacc[h], f0, f1, b0);
                }
                __syncwarp();
            } else {
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* xx = (const float4*)(xp + (size_t)t * ldx);
                const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                a0[t] = __fmaf_rn(w[0], xa.x, a0[t]); a1[t] = __fmaf_rn(w[1], xa.y, a1[t]);
                a0[t] = __fmaf_rn(w[2], xa.z, a0[t]); a1[t] = __fmaf_rn(w[3], xa.w, a1[t]);
                a0[t] = __fmaf_rn(w[4], xb.x, a0[t]); a1[t] = __fmaf_rn(w[5], xb.y, a1[t]);
                a0[t] = __fmaf_rn(w[6], xb.z, a0[t]); a1[t] = __fmaf_rn(w[7], xb.w, a1[t]);
            }
            }
        }
        if (active) {
            bool ok;
            if (seg == nseg - 1) ok = L.x == 65536u && (!ESC || L.ri == nr);
            else { const u32* r = J.res + ((size_t)g * (nseg - 1) + seg) * J.stride; ok = L.x == r[sub] && (u32)(L.wp - p) == r[8] && (!ESC || L.ri == r[9 + sub]); }
            if (!ok) atomicExch(err, 1);
        }
        if constexpr (TC) {
        // D fragments: element (row 16h + g8 (+8), token 2c4 (+1)); local row = lane index of the decoding lane
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int lr = 16 * h + g8 + (e >> 1) * 8, t = 2 * c4 + (e & 1);
                if (t >= T || tile * 4 + (lr >> 3) >= J.ng) continue;
                const int grow = 8 * (J.g0 + tile * 4) + lr;
                if (nseg == 1) J.Y[(size_t)t * J.ldy + grow] = bf16r(dacc[h][e]);
                else J.P[((size_t)seg * T + t) * J.m + grow] = dacc[h][e];
            }
        } else {
        if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
        }
        }
    }
)KERNEL" R"KERNEL(
#else
    for (int k = 0; k < J.upw; k++) {
        const int u = (bl * J.upw + k) * 8 + warp;
        if (u >= J.nunits) break;                                  // warp-uniform
        const int tile = u / J.nseg, seg = u - tile * J.nseg;
        const int gl = tile * 4 + gq; const bool active = gl < J.ng;
        const int g = J.g0 + (active ? gl : 0);
        const u8* p = J.data + (J.grpoff[g] - J.base);
        u32 nr = 0, roff = 0, tot = 0;
        if (ESC) { for (int l = 0; l < 8; l++) { u32 v = *(const u32*)(p + 4 * l); tot += v; if (l < sub) roff += v; if (l == sub) nr = v; } }
        else { for (int l = 0; l < 8; l++) tot += *(const u32*)(p + 4 * l); }
        const u8* raw = p + 32 + 4 * roff;
        KLane L;
        if (seg == 0) { L.x = *(const u32*)(p + 32 + 4 * tot + 4 * sub); L.wp = p + 32 + 4 * tot + 32; L.ri = 0; }
        else { const u32* r = J.res + ((size_t)g * (J.nseg - 1) + seg - 1) * J.stride; L.x = r[sub]; L.wp = p + r[8]; L.ri = ESC ? r[9 + sub] : 0; }
        const int row = 8 * g + sub;
        const float hs = J.hs[row];
        float a0[T], a1[T];
#pragma unroll
        for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        const int j0 = seg * J.sbk, j1 = min(nb, j0 + J.sbk);
        for (int j = j0; j < j1; j++) {
#if FK_PF
            asm volatile("prefetch.global.L1 [%0];" :: "l"(L.wp + FK_PF));
#endif
            // coset symbol (table 0: c in {0, 1}, escape symbol never produced by the encoder but decoded like any symbol)
            u32 slot = L.x & 4095u;
            u32 c = (slot >= J.c_cum1) + (slot >= J.c_cum2);
            u32 f = c == 0 ? J.c_f0 : (c == 1 ? J.c_f1 : J.c_f2), cm = c == 0 ? 0u : (c == 1 ? J.c_cum1 : J.c_cum2);
            renorm(L, f * (L.x >> 12) + slot - cm, active, gbase, sub);
            c &= 1u;
#if FK_VT8
            const u8* tsym = (const u8*)vt + c * 4096; const u32* tfc = vt + 2048 + c * 256;
#else
            const u32* tab = vt + c * 4096;
#endif
            const int lov = J.lo[1 + c]; const int ub = 2 * lov + (int)c;
            float uf[8]; u32 xs = 0; int vs = 0;
#pragma unroll
            for (int i = 0; i < 7; i++) {
#if FK_VT8
                u32 sl = L.x & 4095u; u32 s = tsym[sl]; u32 fc = tfc[s];
                renorm(L, (fc & 0xffffu) * (L.x >> 12) + sl - (fc >> 16), active, gbase, sub);
#else
                u32 e = tab[L.x & 4095u];
                renorm(L, ((e >> 8) & 4095u) * (L.x >> 12) + (e >> 20), active, gbase, sub);
                u32 s = e & 255u;
#endif
                int U;
                if (ESC) {
                    int v = lov + (int)s;
                    if (s == J.esc[1 + c]) { v = 0; if (L.ri < nr) v = *(const int*)(raw + 4 * L.ri); L.ri++; }
                    vs += v; U = 2 * v + (int)c;
                } else { xs ^= s; U = 2 * (int)s + ub; }
                uf[i] = __fmul_rn(__int2float_rn(U), hs);
            }
            const int pp = ESC ? (vs & 1) : (int)((xs ^ (u32)lov) & 1u);
            const int tk = 3 + 2 * (int)c + pp;
            {
                u32 sl = L.x & 4095u;
#ifdef FK_FAKEK
                u32 s = (sl * 2654435761u) >> 29; u32 fc = 512u | (s << 9 << 16);            // timing experiment only (wrong results)
#else
                u32 s = __ldg(J.ksym + (tk - 3) * 4096 + sl);
                u32 fc = __ldg(J.kfc + (tk - 3) * 256 + s);
#endif
                renorm(L, (fc & 0xffffu) * (L.x >> 12) + sl - (fc >> 16), active, gbase, sub);
                int k8 = J.lo[tk] + (int)s;
                if (ESC && s == J.esc[tk]) { k8 = 0; if (L.ri < nr) k8 = *(const int*)(raw + 4 * L.ri); L.ri++; }
                uf[7] = __fmul_rn(__int2float_rn(2 * (2 * k8 + pp) + (int)c), hs);
            }
            float w[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], w[i], w[i + 1]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* xx = (const float4*)(J.X + (size_t)t * J.ldx + 8 * j);
                float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                a0[t] = __fmaf_rn(w[0], xa.x, a0[t]); a1[t] = __fmaf_rn(w[1], xa.y, a1[t]);
                a0[t] = __fmaf_rn(w[2], xa.z, a0[t]); a1[t] = __fmaf_rn(w[3], xa.w, a1[t]);
                a0[t] = __fmaf_rn(w[4], xb.x, a0[t]); a1[t] = __fmaf_rn(w[5], xb.y, a1[t]);
                a0[t] = __fmaf_rn(w[6], xb.z, a0[t]); a1[t] = __fmaf_rn(w[7], xb.w, a1[t]);
            }
        }
        if (!active) continue;
        bool ok;
        if (seg == J.nseg - 1) ok = L.x == 65536u && (!ESC || L.ri == nr);
        else { const u32* r = J.res + ((size_t)g * (J.nseg - 1) + seg) * J.stride; ok = L.x == r[sub] && (u32)(L.wp - p) == r[8] && (!ESC || L.ri == r[9 + sub]); }
        if (!ok) atomicExch(err, 1);
#pragma unroll
        for (int t = 0; t < T; t++) {
            float acc = __fadd_rn(a0[t], a1[t]);
            if (J.nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }
#endif
}
template <int T, bool ESC, bool TC>
__device__ void fk_kernel_body(const FKLaunch& Ls, int* err) {
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    const FKJob& J = Ls.job[j];
    u32* vt = s_vt;
#if FK_VT8
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) ((u8*)vt)[i] = (u8)(__ldg(J.vtab + i) & 255u);
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) { u32 e = __ldg(J.vtab + i); if ((e >> 20) == 0) vt[2048 + (i >> 12) * 256 + (e & 255u)] = ((e >> 8) & 4095u) | ((u32)(i & 4095) << 16); }
#else
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) vt[i] = __ldg(J.vtab + i);
#endif
    __syncthreads();
    fk_body<T, ESC, TC>(J, vt, err);
}
#define KF(T) extern "C" __global__ void __launch_bounds__(256) fk_t##T(const FKLaunch L, int* err) { fk_kernel_body<T, false, false>(L, err); } \
              extern "C" __global__ void __launch_bounds__(256) fk_e##T(const FKLaunch L, int* err) { fk_kernel_body<T, true, false>(L, err); }
KF(1) KF(2) KF(3) KF(4) KF(5) KF(6) KF(7) KF(8)
#if FK_TC_AVAIL
#define KFC(T) extern "C" __global__ void __launch_bounds__(256) fk_ct##T(const FKLaunch L, int* err) { fk_kernel_body<T, false, true>(L, err); } \
               extern "C" __global__ void __launch_bounds__(256) fk_ce##T(const FKLaunch L, int* err) { fk_kernel_body<T, true, true>(L, err); }
KFC(1) KFC(2) KFC(3) KFC(4) KFC(5) KFC(6) KFC(7) KFC(8)
#endif
)KERNEL" R"KERNEL(
// ===================================================================================== R0 v3 prefill kernel "fkp"
// T in (8, 64]: weights of a unit (32 rows x segment) are decoded ONCE by a producer warp into a double-buffered ring in
// shared memory; up to 8 consumer warps (8 tokens each, lane = row) accumulate with EXACTLY the per-token order of the
// T <= 8 kernel (a0/a1 per segment) -> results bit-identical to token-by-token decoding.
#define FKP_RB 8
template <bool ESC>
__device__ void fkp_body(const FKJob& J, int T, int* err) {
    __shared__ float ring[2][FKP_RB][8][32];
    __shared__ __align__(16) float xs[8][8][FKP_RB * 8];          // per consumer warp: 8 tokens x 64 columns of activations
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane & 7, gq = lane >> 3, gbase = lane & ~7;
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const u32 gm = 0xffu << gbase, lt = ((1u << lane) - 1u) & gm;
    const u32 cc1 = J.c_cum1, cc2 = J.c_cum2, cf0 = J.c_f0, cf1 = J.c_f1, cf2 = J.c_f2;
    const int lo1 = J.lo[1], lo2 = J.lo[2], lo3 = J.lo[3], lo4 = J.lo[4], lo5 = J.lo[5], lo6 = J.lo[6];
    const u32 es1 = J.esc[1], es2 = J.esc[2], es3 = J.esc[3], es4 = J.esc[4], es5 = J.esc[5], es6 = J.esc[6];
    const int bl = blockIdx.x - J.block0;
    const int t0 = (warp - 1) * 8, tt = warp >= 1 ? max(0, min(8, T - t0)) : 0;
    for (int k = 0; k < J.upw; k++) {
        const int u = bl * J.upw + k;
        if (u >= J.nunits) break;                                  // block-uniform
        const int tile = u / nseg, seg = u - tile * nseg;
        const int gl = tile * 4 + gq; const bool active = gl < J.ng;
        const int g = J.g0 + (active ? gl : 0);
        const int row = 8 * g + sub;
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk), nblk = j1 - j0, phases = (nblk + FKP_RB - 1) / FKP_RB;
        // producer state (warp 0)
        KLane L; u32 nr = 0; const u8* p = nullptr; const u8* raw = nullptr; float hs = 0.f;
        if (warp == 0) {
            p = J.data + (J.grpoff[g] - J.base);
            u32 roff = 0, tot = 0;
            for (int l = 0; l < 8; l++) { const u32 v = *(const u32*)(p + 4 * l); tot += v; if (ESC) { if (l < sub) roff += v; if (l == sub) nr = v; } }
            raw = p + 32 + 4 * roff;
            if (seg == 0) { L.x = *(const u32*)(p + 32 + 4 * tot + 4 * sub); L.wp = p + 32 + 4 * tot + 32; L.ri = 0; }
            else { const u32* r = J.res + ((size_t)g * (nseg - 1) + seg - 1) * J.stride; L.x = r[sub]; L.wp = p + r[8]; L.ri = ESC ? r[9 + sub] : 0; }
            hs = J.hs[row];
        }
        float a0[8], a1[8];
#pragma unroll
        for (int t = 0; t < 8; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        for (int ph = 0; ph <= phases; ph++) {
            if (warp == 0 && ph < phases) {                        // produce phase ph into ring[ph & 1]
                const int jb0 = j0 + ph * FKP_RB, jb1 = min(j1, jb0 + FKP_RB);
                for (int j = jb0; j < jb1; j++) {
                    asm volatile("prefetch.global.L1 [%0];" :: "l"(L.wp + 256));
                    const u32 slot = L.x & 4095u;
                    const bool g1 = slot >= cc1, g2 = slot >= cc2;
                    const u32 f = g2 ? cf2 : (g1 ? cf1 : cf0), cm = g2 ? cc2 : (g1 ? cc1 : 0u);
                    const u32 c = (g1 && !g2) ? 1u : 0u;
                    RN(L, f * (L.x >> 12) + slot - cm);
                    const int lov = c ? lo2 : lo1; const int ub = 2 * lov + (int)c; const u32 esv = c ? es2 : es1;
                    float uf[8]; u32 xs = 0; int vs = 0;
#pragma unroll
                    for (int i = 0; i < 7; i++) {
                        const u32 s = vstep(L, c, active, gbase, sub, lt, gm);
                        int U;
                        if (ESC) { int v = lov + (int)s; if (s == esv) { v = 0; if (L.ri < nr) v = *(const int*)(raw + 4 * L.ri); L.ri++; } vs += v; U = 2 * v + (int)c; }
                        else { xs ^= s; U = 2 * (int)s + ub; }
                        uf[i] = __fmul_rn(__int2float_rn(U), hs);
                    }
                    const u32 pp = ESC ? (u32)(vs & 1) : ((xs ^ (u32)lov) & 1u);
                    const u32 tki = 2u * c + pp;
                    {
                        const u32 sl = L.x & 4095u;
                        const u32 s = __ldg(J.ksym + (tki << 12) + sl);
                        const u32 fc = __ldg(J.kfc + (tki << 8) + s);
                        RN(L, (fc & 0xffffu) * (L.x >> 12) + sl - (fc >> 16));
                        const int lok = tki == 0 ? lo3 : (tki == 1 ? lo4 : (tki == 2 ? lo5 : lo6));
                        int k8 = lok + (int)s;
                        if (ESC) { const u32 esk = tki == 0 ? es3 : (tki == 1 ? es4 : (tki == 2 ? es5 : es6));
                                   if (s == esk) { k8 = 0; if (L.ri < nr) k8 = *(const int*)(raw + 4 * L.ri); L.ri++; } }
                        uf[7] = __fmul_rn(__int2float_rn(2 * (2 * k8 + (int)pp) + (int)c), hs);
                    }
                    float w[8];
#pragma unroll
                    for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], w[i], w[i + 1]);
#pragma unroll
                    for (int i = 0; i < 8; i++) ring[ph & 1][j - jb0][i][lane] = w[i];
                }
            }
            if (warp >= 1 && tt > 0 && ph >= 1) {                  // consume phase ph - 1
                const int q = ph - 1, jb0 = j0 + q * FKP_RB, jb1 = min(j1, jb0 + FKP_RB);
                // stage this warp's activations of the phase (8 tokens x <= 64 columns) in shared memory (coalesced)
                float* xw = &xs[warp - 1][0][0];
                const int nc4 = 2 * (jb1 - jb0);
                for (int t = 0; t < tt; t++) {
                    const float4* src = (const float4*)(J.X + (size_t)(t0 + t) * ldx + 8 * jb0);
                    for (int c4 = lane; c4 < nc4; c4 += 32) ((float4*)(xw + t * (FKP_RB * 8)))[c4] = __ldg(src + c4);
                }
                __syncwarp();
                for (int j = jb0; j < jb1; j++) {
                    float w[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) w[i] = ring[q & 1][j - jb0][i][lane];
#pragma unroll
                    for (int t = 0; t < 8; t++) {
                        if (t < tt) {
                            const float4* xx = (const float4*)(xw + t * (FKP_RB * 8) + 8 * (j - jb0));
                            const float4 xa = xx[0], xb = xx[1];
                            a0[t] = __fmaf_rn(w[0], xa.x, a0[t]); a1[t] = __fmaf_rn(w[1], xa.y, a1[t]);
                            a0[t] = __fmaf_rn(w[2], xa.z, a0[t]); a1[t] = __fmaf_rn(w[3], xa.w, a1[t]);
                            a0[t] = __fmaf_rn(w[4], xb.x, a0[t]); a1[t] = __fmaf_rn(w[5], xb.y, a1[t]);
                            a0[t] = __fmaf_rn(w[6], xb.z, a0[t]); a1[t] = __fmaf_rn(w[7], xb.w, a1[t]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (warp == 0 && active) {
            bool ok;
            if (seg == nseg - 1) ok = L.x == 65536u && (!ESC || L.ri == nr);
            else { const u32* r = J.res + ((size_t)g * (nseg - 1) + seg) * J.stride; ok = L.x == r[sub] && (u32)(L.wp - p) == r[8] && (!ESC || L.ri == r[9 + sub]); }
            if (!ok) atomicExch(err, 1);
        }
        if (warp >= 1 && active) {
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < tt) {
                    const float acc = __fadd_rn(a0[t], a1[t]);
                    if (nseg == 1) J.Y[(size_t)(t0 + t) * J.ldy + row] = bf16r(acc);
                    else J.P[((size_t)seg * T + t0 + t) * J.m + row] = acc;
                }
            }
        }
    }
}
template <bool ESC>
__device__ void fkp_kernel_body(const FKLaunch& Ls, int T, int* err) {
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    const FKJob& J = Ls.job[j];
    u32* vt = s_vt;
#if FK_VT8
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) ((u8*)vt)[i] = (u8)(__ldg(J.vtab + i) & 255u);
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) { u32 e = __ldg(J.vtab + i); if ((e >> 20) == 0) vt[2048 + (i >> 12) * 256 + (e & 255u)] = ((e >> 8) & 4095u) | ((u32)(i & 4095) << 16); }
#else
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) vt[i] = __ldg(J.vtab + i);
#endif
    __syncthreads();
    fkp_body<ESC>(J, T, err);
}
extern "C" __global__ void __launch_bounds__(288) fkp_t(const FKLaunch L, int T, int* err) { fkp_kernel_body<false>(L, T, err); }
extern "C" __global__ void __launch_bounds__(288) fkp_e(const FKLaunch L, int T, int* err) { fkp_kernel_body<true>(L, T, err); }
)KERNEL" R"KERNEL(
// ===================================================================================== R0 v3 kernel "f3" (FV3 tANS view)
// One warp = 32 consecutive rows, lane = row, PRIVATE tANS stream per row (no vote, no shared word stream). Coordinate
// tables (1, 2) as full decode tables in shared memory; last-coordinate tables (3..6) contiguous (symbol byte + f|cum);
// coset table by comparisons. Same weights and same per-row accumulation (a0/a1, y = bf16(a0 + a1)) as the CPU FV2 path.
struct F3Job {
    const u32* data; const u32* rowoff; u64 base;
    const u32* vtab; const u8* ksym; const u32* kfc; const float* hs; const float* X; float* Y;
    int lo[8]; u32 esc[8];
    u32 c_f0, c_f1, c_f2, pad;
    int n, m, ldx, ldy, r0, nr, upw, block0, nunits, pad2;
};
struct F3Launch { F3Job job[6]; int njobs; };
#ifndef F3_WARPS
#define F3_WARPS 16
#endif
#ifndef F3_KGLOBAL
#define F3_KGLOBAL 0
#endif
// per-lane word FIFO: cur, nxt + 4 queued words refilled by 4 consecutive loads (whole sectors used at once: private
// streams are read without DRAM over-fetch)
#ifndef F3_FIFO
#define F3_FIFO 1
#endif
struct F3Lane { u32 st, cur, nxt, q0, q1, q2, q3, qn, bp; const u32* wp; };
#if !F3_FIFO
// variant: one word at a time through L1, with a per-lane L1 prefetch of the stream every E8 block
__device__ __forceinline__ void f3_init(F3Lane& L, const u32* wp) { L.cur = __ldg(wp); L.nxt = __ldg(wp + 1); L.wp = wp + 2; L.bp = 0; L.qn = 0; }
__device__ __forceinline__ u32 f3_read(F3Lane& L, u32 nb) {
    const u32 v = __funnelshift_r(L.cur, L.nxt, L.bp) & ((1u << nb) - 1u);
    L.bp += nb;
    if (L.bp >= 32u) { L.bp -= 32u; L.cur = L.nxt; L.nxt = __ldg(L.wp); L.wp++; }
    return v;
}
#define F3_PREFETCH(L) asm volatile("prefetch.global.L1 [%0];" :: "l"(L.wp + 16))
#else
#define F3_PREFETCH(L)
__device__ __forceinline__ void f3_init(F3Lane& L, const u32* wp) {
    L.cur = __ldg(wp); L.nxt = __ldg(wp + 1); L.q0 = __ldg(wp + 2); L.q1 = __ldg(wp + 3); L.q2 = __ldg(wp + 4); L.q3 = __ldg(wp + 5);
    L.qn = 4; L.wp = wp + 6; L.bp = 0;
}
__device__ __forceinline__ u32 f3_read(F3Lane& L, u32 nb) {
    const u32 v = __funnelshift_r(L.cur, L.nxt, L.bp) & ((1u << nb) - 1u);
    L.bp += nb;
    if (L.bp >= 32u) {
        L.bp -= 32u; L.cur = L.nxt; L.nxt = L.q0; L.q0 = L.q1; L.q1 = L.q2; L.q2 = L.q3; L.qn--;
        if (L.qn == 0u) { L.q0 = __ldg(L.wp); L.q1 = __ldg(L.wp + 1); L.q2 = __ldg(L.wp + 2); L.q3 = __ldg(L.wp + 3); L.wp += 4; L.qn = 4; }
    }
    return v;
}
#endif
__device__ __forceinline__ u32 f3_contig_step(F3Lane& L, u32 f, u32 cm) {
    const u32 y = f + L.st - cm, nb = (u32)__clz((int)y) - 19u, base = (y << nb) - 4096u;
    L.st = base + f3_read(L, nb);
    return 0;
}
template <int T, bool ESC>
__device__ __forceinline__ void f3_body(const F3Job& J, const u32* __restrict__ vt, const u8* __restrict__ ks, const u32* __restrict__ kf, int* err) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = J.n / 8, bl = blockIdx.x - J.block0;
    const u32 f0 = J.c_f0, f1 = J.c_f1, f2 = J.c_f2, cum1 = f0, cum2 = f0 + f1;
    const int lo1 = J.lo[1], lo2 = J.lo[2], lo3 = J.lo[3], lo4 = J.lo[4], lo5 = J.lo[5], lo6 = J.lo[6];
    const u32 es1 = J.esc[1], es2 = J.esc[2], es3 = J.esc[3], es4 = J.esc[4], es5 = J.esc[5], es6 = J.esc[6];
    const int ldx = J.ldx;
    for (int k = 0; k < J.upw; k++) {
        const int u = (bl * J.upw + k) * F3_WARPS + warp;
        if (u >= J.nunits) break;                                  // warp-uniform
        const int lr = u * 32 + lane; const bool active = lr < J.nr;
        const int row = J.r0 + (active ? lr : 0);
        const u32* p = J.data + (J.rowoff[row] - J.base);
        const u32 hdr = p[0], nraw = hdr >> 16; const int* raw = (const int*)(p + 1); u32 ri = 0;
        F3Lane L; L.st = hdr & 0xFFFFu; f3_init(L, p + 1 + nraw);
        const float hs = J.hs[row];
        float a0[T], a1[T];
#pragma unroll
        for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        const float* xp = J.X;
        for (int j = 0; j < nb; j++, xp += 8) {
            F3_PREFETCH(L);
            // coset (contiguous table 0, decoded by comparisons)
            const u32 s0 = (L.st >= cum1 ? 1u : 0u) + (L.st >= cum2 ? 1u : 0u);
            f3_contig_step(L, s0 == 0 ? f0 : (s0 == 1 ? f1 : f2), s0 == 0 ? 0u : (s0 == 1 ? cum1 : cum2));
            const u32 c = s0 & 1u;
            const int lov = c ? lo2 : lo1; const int ub = 2 * lov + (int)c; const u32 esv = c ? es2 : es1;
            const u32* tab = vt + (c << 12);
            float uf[8]; u32 xs = 0; int vs = 0;
#pragma unroll
            for (int i = 0; i < 7; i++) {
                const u32 e = tab[L.st];
                const u32 s = e & 255u;
                L.st = (e >> 12) + f3_read(L, (e >> 8) & 15u);
                int U;
                if (ESC) { int v = lov + (int)s; if (s == esv) { v = 0; if (ri < nraw) v = raw[ri]; ri++; } vs += v; U = 2 * v + (int)c; }
                else { xs ^= s; U = 2 * (int)s + ub; }
                uf[i] = __fmul_rn(__int2float_rn(U), hs);
            }
            const u32 pp = ESC ? (u32)(vs & 1) : ((xs ^ (u32)lov) & 1u);
            const u32 tki = 2u * c + pp;
            {
                const u32 s = ks[(tki << 12) + L.st];
                const u32 fc = kf[(tki << 8) + s];
                f3_contig_step(L, fc & 0xFFFFu, fc >> 16);
                const int lok = tki == 0 ? lo3 : (tki == 1 ? lo4 : (tki == 2 ? lo5 : lo6));
                int k8 = lok + (int)s;
                if (ESC) { const u32 esk = tki == 0 ? es3 : (tki == 1 ? es4 : (tki == 2 ? es5 : es6));
                           if (s == esk) { k8 = 0; if (ri < nraw) k8 = raw[ri]; ri++; } }
                uf[7] = __fmul_rn(__int2float_rn(2 * (2 * k8 + (int)pp) + (int)c), hs);
            }
            float w[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], w[i], w[i + 1]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* xx = (const float4*)(xp + (size_t)t * ldx);
                const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                a0[t] = __fmaf_rn(w[0], xa.x, a0[t]); a1[t] = __fmaf_rn(w[1], xa.y, a1[t]);
                a0[t] = __fmaf_rn(w[2], xa.z, a0[t]); a1[t] = __fmaf_rn(w[3], xa.w, a1[t]);
                a0[t] = __fmaf_rn(w[4], xb.x, a0[t]); a1[t] = __fmaf_rn(w[5], xb.y, a1[t]);
                a0[t] = __fmaf_rn(w[6], xb.z, a0[t]); a1[t] = __fmaf_rn(w[7], xb.w, a1[t]);
            }
        }
        if (!active) continue;
        if (L.st != 0u || (ESC && ri != nraw)) atomicExch(err, 1);
#pragma unroll
        for (int t = 0; t < T; t++) J.Y[(size_t)t * J.ldy + row] = bf16r(__fadd_rn(a0[t], a1[t]));
    }
}
template <int T, bool ESC>
__device__ void f3_kernel_body(const F3Launch& Ls, int* err) {
    extern __shared__ __align__(16) unsigned char f3sm[];
    u32* vt = (u32*)f3sm;                                     // 2 x 4096 decode entries (32 KiB)
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    const F3Job& J = Ls.job[j];
    for (int i = threadIdx.x; i < 2 * 4096; i += blockDim.x) vt[i] = __ldg(J.vtab + i);
#if F3_KGLOBAL
    __syncthreads();
    f3_body<T, ESC>(J, vt, J.ksym, J.kfc, err);               // last-coordinate tables through L1 (1/9 of the symbols)
#else
    u32* kf = vt + 2 * 4096;                                  // 4 x 256 f | cum (4 KiB)
    u8* ks = (u8*)(kf + 4 * 256);                             // 4 x 4096 symbol bytes (16 KiB)
    for (int i = threadIdx.x; i < 4 * 256; i += blockDim.x) kf[i] = __ldg(J.kfc + i);
    for (int i = threadIdx.x; i < 4 * 4096 / 4; i += blockDim.x) ((u32*)ks)[i] = __ldg((const u32*)J.ksym + i);
    __syncthreads();
    f3_body<T, ESC>(J, vt, ks, kf, err);
#endif
}
#define KF3(T) extern "C" __global__ void __launch_bounds__(F3_WARPS * 32) f3_t##T(const F3Launch L, int* err) { f3_kernel_body<T, false>(L, err); } \
               extern "C" __global__ void __launch_bounds__(F3_WARPS * 32) f3_e##T(const F3Launch L, int* err) { f3_kernel_body<T, true>(L, err); }
KF3(1) KF3(2) KF3(3) KF3(4) KF3(5) KF3(6) KF3(7) KF3(8)
)KERNEL" R"KERNEL(
// ordered reduction of the K-segment partials: y = bf16(((p_0 + p_1) + p_2) + ...)
extern "C" __global__ void fk_reduce(const FKLaunch Ls, int T) {
    const FKJob& J = Ls.job[blockIdx.y];
    if (J.nseg <= 1) return;
    const int r0 = 8 * J.g0, nrow = 8 * J.ng;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < T * nrow; idx += gridDim.x * blockDim.x) {
        const int t = idx / nrow, row = r0 + idx % nrow;
        const float* P = J.P + (size_t)t * J.m + row; const size_t st = (size_t)T * J.m;
        float s = P[0]; int q = 1;
        for (; q + 8 <= J.nseg; q += 8) {                       // 8 partials requested together, added in order
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = P[(q + k) * st];
#pragma unroll
            for (int k = 0; k < 8; k++) s = __fadd_rn(s, v[k]);
        }
        if (q < J.nseg) {
            float v[8]; const int r = J.nseg - q;
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = k < r ? P[(q + k) * st] : 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) if (k < r) s = __fadd_rn(s, v[k]);
        }
        J.Y[(size_t)t * J.ldy + row] = bf16r(s);
    }
}
)KERNEL" R"KERNEL(
// ===================================================================================== R0 v3 F1X4 view (kernel "fx")
// The SAME E8 codes U of F1, stored at fixed width (no entropy decoding): tiles of 32 rows (lane = row), pairs of 64
// columns; per (tile, pair) 9 words x 32 lanes: words 0..7 = 8 nibbles v - vmin of E8 block w (coordinate i in bits
// 4i..4i+3), word 8 = meta: vmin of the half 0 (blocks 0-3) bits 0-7, of the half 1 bits 8-15 (int8), coset bit of
// block w at bit 16 + w, escape flags of the halves at bits 24 / 25. An escaped half (range > 15) keeps its 32 values v
// as int8 in the exception array (per row, in column order; excb[row * nseg + s] = index of the first exception of the
// row touched by segment s). U = 2 v + c; weight = bf16_rne(f32(U) * half_step): bit-identical to FV2. Products,
// segments and epilogue are EXACTLY those of the fk kernel (FFMA a0 / a1 per segment, or the Tensor-Core tile).
struct FXJob {
    const u32* data; const u32* exc; const u32* excb; const float* hs; const float* X; float* Y; float* P;
    int n, m, ldx, ldy, nseg, sbk, upw, block0, nunits, npairs, pad0, pad1;
};
struct FXLaunch { FXJob job[6]; int njobs; };
template <int T, bool TC>
__device__ __forceinline__ void fx_body(const FXJob& J) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = J.n / 8, bl = blockIdx.x - J.block0, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    for (int k = 0; k < J.upw; k++) {
        const int u = (bl * J.upw + k) * 8 + warp;
        if (u >= J.nunits) break;                                  // warp-uniform
        const int tile = u / nseg, seg = u - tile * nseg;
        const int row = 32 * tile + lane; const bool active = row < J.m;
        const float hs = active ? J.hs[row] : 0.f;
        int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
        const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
        float dacc[2][4] = { { 0.f, 0.f, 0.f, 0.f }, { 0.f, 0.f, 0.f, 0.f } };
        const int g8 = lane >> 2, c4 = lane & 3;
        float a0[T], a1[T];
#pragma unroll
        for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        const float* xp = J.X + 8 * j0;
        u32 meta = 0; int cur = -1; bool esc = false;
        for (int j = j0; j < j1; j++, xp += 8) {
            const int p = j >> 3, w = j & 7, h = w >> 2;
            if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            const int c = (int)((meta >> (16 + w)) & 1u);
            float uf[8];
            if (!esc) {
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
                u32* tl = s_tc[warp];
                *(uint4*)(tl + lane * 4) = make_uint4(pk2(wv[0], wv[1]), pk2(wv[2], wv[3]), pk2(wv[4], wv[5]), pk2(wv[6], wv[7]));
                __syncwarp();
                u32 b0 = 0u;
                if (g8 < T) { const float2 x0 = __ldg((const float2*)(xp + (size_t)g8 * ldx + 2 * c4)); b0 = pk2(x0.x, x0.y); }
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    u32 f0, f1;
                    ldsm_x2(f0, f1, tl + (16 * hh + (lane & 15)) * 4);
                    mma_bf16_k8(dacc[hh], f0, f1, b0);
                }
                __syncwarp();
            } else {
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const float4* xx = (const float4*)(xp + (size_t)t * ldx);
                    const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                    a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
                    a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
                    a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
                    a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
                }
            }
        }
        if constexpr (TC) {
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 2 * c4 + (e & 1);
                    const int grow = 32 * tile + lr;
                    if (t >= T || grow >= J.m) continue;
                    if (nseg == 1) J.Y[(size_t)t * J.ldy + grow] = bf16r(dacc[hh][e]);
                    else J.P[((size_t)seg * T + t) * J.m + grow] = dacc[hh][e];
                }
        } else if (active) {
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float acc = __fadd_rn(a0[t], a1[t]);
                if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
                else J.P[((size_t)seg * T + t) * J.m + row] = acc;
            }
        }
    }
}
template <int T, bool TC>
__device__ void fx_kernel_body(const FXLaunch& Ls) {
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    fx_body<T, TC>(Ls.job[j]);
}
#define KFX(T) extern "C" __global__ void __launch_bounds__(256) fx_t##T(const FXLaunch L) { fx_kernel_body<T, false>(L); }
KFX(1) KFX(2) KFX(3) KFX(4) KFX(5) KFX(6) KFX(7) KFX(8)
#if FK_TC_AVAIL
#define KFXC(T) extern "C" __global__ void __launch_bounds__(256) fx_ct##T(const FXLaunch L) { fx_kernel_body<T, true>(L); }
KFXC(1) KFXC(2) KFXC(3) KFXC(4) KFXC(5) KFXC(6) KFXC(7) KFXC(8)
#endif
)KERNEL" R"KERNEL(
// ===================================================================================== R0 v3 / 3090 (A8): FX8 view (kernel "fx8")
// For the MTP block (drafts only), whose E8 values do not fit F1X4 (55-90 % of its 32-column halves span more than 15,
// some values exceed int8). The SAME codes U at 8 bits: per (tile, pair) 18 words x 32 lanes: words 2w / 2w + 1 = the 8
// bytes v - vmin of E8 block w (coordinate i in byte i of word 2w + i / 4); word 16 = vmin of half 0 (bits 0-15) and of
// half 1 (bits 16-31), int16; word 17 = coset bit of block w at bit w, escape flags of the halves at bits 8 / 9. An escaped
// half (range > 255) keeps its 32 values v as int16 in exc (16 words per half; excb as in F1X4). U = 2 v + c, weight =
// bf16_rne(f32(U) * half_step): bit-identical to FV2. Segments, products (FFMA a0 / a1) and epilogue: exactly fx / fk.
template <int T>
__device__ __forceinline__ void fx8_body(const FXJob& J) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = J.n / 8, bl = blockIdx.x - J.block0, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    for (int k = 0; k < J.upw; k++) {
        const int u = (bl * J.upw + k) * 8 + warp;
        if (u >= J.nunits) break;                                  // warp-uniform
        const int tile = u / nseg, seg = u - tile * nseg;
        const int row = 32 * tile + lane; const bool active = row < J.m;
        const float hs = active ? J.hs[row] : 0.f;
        int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
        const u32* base = J.data + (size_t)tile * J.npairs * 18 * 32 + lane;
        float a0[T], a1[T];
#pragma unroll
        for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        const float* xp = J.X + 8 * j0;
        u32 meta0 = 0, meta1 = 0; int cur = -1; bool esc = false;
        for (int j = j0; j < j1; j++, xp += 8) {
            const int p = j >> 3, w = j & 7, h = w >> 2;
            if (p != cur) { meta0 = __ldg(base + ((size_t)p * 18 + 16) * 32); meta1 = __ldg(base + ((size_t)p * 18 + 17) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (meta1 >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            const int c = (int)((meta1 >> w) & 1u);
            float uf[8];
            if (!esc) {
                const u32 c0 = __ldg(base + ((size_t)p * 18 + 2 * w) * 32), c1 = __ldg(base + ((size_t)p * 18 + 2 * w + 1) * 32);
                const int vmin = (int)(short)((meta0 >> (16 * h)) & 0xffffu);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c0 >> (8 * i)) & 255u)) + c), hs);
                    uf[4 + i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c1 >> (8 * i)) & 255u)) + c), hs);
                }
            } else {
                const short* e = (const short*)(J.exc + (size_t)rec * 16) + (w & 3) * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
            float wv[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* xx = (const float4*)(xp + (size_t)t * ldx);
                const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
                a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
                a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
                a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
            }
        }
        if (active) {
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float acc = __fadd_rn(a0[t], a1[t]);
                if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
                else J.P[((size_t)seg * T + t) * J.m + row] = acc;
            }
        }
    }
}
template <int T>
__device__ void fx8_kernel_body(const FXLaunch& Ls) {
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    fx8_body<T>(Ls.job[j]);
}
#define KFX8(T) extern "C" __global__ void __launch_bounds__(256) fx8_t##T(const FXLaunch L) { fx8_kernel_body<T>(L); }
KFX8(1) KFX8(2) KFX8(3) KFX8(4) KFX8(5) KFX8(6) KFX8(7) KFX8(8)
)KERNEL" R"KERNEL(
// ===================================================================================== R0 v3 / 3090 (A9): F1X4 prefill (kernel "fxp")
// T = 9..64 tokens in ONE launch. Work item = (unit = tile of 32 rows x segment, group of 8 tokens); consecutive warps of a
// block take the groups of the same unit, so its codes (a few KB) come from DRAM once and from L1 / L2 for the other
// groups, instead of one DRAM read per launch of 8 tokens. For every token the operations are EXACTLY those of fx (FFMA
// a0 / a1 per segment, or one column of the Tensor-Core tile; same epilogue, partial sums [seg][T][m] reduced by
// fk_reduce): bit-identical to chunks of 8 (tools/test_f1x4.py, T = 16 / 37). Opt-in (FORMIC_FXP=1): measure first.
template <bool TC>
__device__ __forceinline__ void fxp_body(const FXJob& J, const int T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = J.n / 8, bl = blockIdx.x - J.block0, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const int ng8 = (T + 7) / 8;
    for (int k = 0; k < J.upw; k++) {
        const int item = (bl * J.upw + k) * 8 + warp;
        if (item >= J.nunits) break;                               // warp-uniform
        const int u = item / ng8, t0 = (item - u * ng8) * 8;
        const int tile = u / nseg, seg = u - tile * nseg;
        const int row = 32 * tile + lane; const bool active = row < J.m;
        const float hs = active ? J.hs[row] : 0.f;
        const int ei0 = active ? (int)J.excb[(size_t)row * nseg + seg] : 0;
        const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
        const int g8 = lane >> 2, c4 = lane & 3;
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        {
            const int tt = min(8, T - t0);
            int ei = ei0, rec = 0;
            float dacc[2][4] = { { 0.f, 0.f, 0.f, 0.f }, { 0.f, 0.f, 0.f, 0.f } };
            float a0[8], a1[8];
#pragma unroll
            for (int t = 0; t < 8; t++) { a0[t] = 0.f; a1[t] = 0.f; }
            const float* xp = J.X + (size_t)t0 * ldx + 8 * j0;
            u32 meta = 0; int cur = -1; bool esc = false;
            for (int j = j0; j < j1; j++, xp += 8) {
                const int p = j >> 3, w = j & 7, h = w >> 2;
                if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
                if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
                const int c = (int)((meta >> (16 + w)) & 1u);
                float uf[8];
                if (!esc) {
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
                    u32* tl = s_tc[warp];
                    *(uint4*)(tl + lane * 4) = make_uint4(pk2(wv[0], wv[1]), pk2(wv[2], wv[3]), pk2(wv[4], wv[5]), pk2(wv[6], wv[7]));
                    __syncwarp();
                    u32 b0 = 0u;
                    if (g8 < tt) { const float2 x0 = __ldg((const float2*)(xp + (size_t)g8 * ldx + 2 * c4)); b0 = pk2(x0.x, x0.y); }
#pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        u32 f0, f1;
                        ldsm_x2(f0, f1, tl + (16 * hh + (lane & 15)) * 4);
                        mma_bf16_k8(dacc[hh], f0, f1, b0);
                    }
                    __syncwarp();
                } else {
#pragma unroll
                    for (int t = 0; t < 8; t++) {
                        if (t < tt) {
                            const float4* xx = (const float4*)(xp + (size_t)t * ldx);
                            const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                            a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
                            a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
                            a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
                            a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
                        }
                    }
                }
            }
            if constexpr (TC) {
#pragma unroll
                for (int hh = 0; hh < 2; hh++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 2 * c4 + (e & 1);
                        const int grow = 32 * tile + lr;
                        if (t >= tt || grow >= J.m) continue;
                        if (nseg == 1) J.Y[(size_t)(t0 + t) * J.ldy + grow] = bf16r(dacc[hh][e]);
                        else J.P[((size_t)seg * T + t0 + t) * J.m + grow] = dacc[hh][e];
                    }
            } else if (active) {
#pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < tt) {
                        const float acc = __fadd_rn(a0[t], a1[t]);
                        if (nseg == 1) J.Y[(size_t)(t0 + t) * J.ldy + row] = bf16r(acc);
                        else J.P[((size_t)seg * T + t0 + t) * J.m + row] = acc;
                    }
                }
            }
        }
    }
}
template <bool TC>
__device__ void fxp_kernel_body(const FXLaunch& Ls, int T) {
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    fxp_body<TC>(Ls.job[j], T);
}
extern "C" __global__ void __launch_bounds__(256) fxp_t(const FXLaunch L, int T) { fxp_kernel_body<false>(L, T); }
#if FK_TC_AVAIL
extern "C" __global__ void __launch_bounds__(256) fxp_ct(const FXLaunch L, int T) { fxp_kernel_body<true>(L, T); }
#endif
)KERNEL" R"KERNEL(
// ===================================================================================== session 7: F1X4 kernel "fy" (FORMIC_FY=1)
// Same view, units, segments, products and epilogue as fx (fx_body is left unchanged), with two differences:
//  1. the code -> float conversion avoids the I2F unit (16 per clock and SM on sm_86, the likely limit of fx on a fast
//     card): for an integer 0 <= x < 2^22, as_float(0x4B400000 | x) = 12582912 + x exactly, and with
//     mf = as_float(0x4B400000 - off), off = 2 vmin + c, as_float(0x4B400000 | 2 nib) - mf = 2 (vmin + nib) + c = U
//     exactly (Sterbenz). The weight is still bf16_rne(f32(U) * hs), and cvt.rn.bf16x2 already gives the packed pair of
//     the Tensor-Core tile (pk2 of the rounded weights);
//  2. T = 1..16 tokens per launch: the weights of a block are decoded once for 9..16 tokens (one mma per group of 8
//     tokens, or 16 FFMA columns) instead of two launches of 8. Each token's column runs exactly the operations of fx.
// -> bit-identical to fx (tools/test_s7.py, tools/test_f1x4.py with FORMIC_FY=1).
__device__ __forceinline__ u32 fy_pk(float lo, float hi) {              // == pk2(bf16r(lo), bf16r(hi))
#if __CUDA_ARCH__ >= 800
    u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
#else
    return (__float_as_uint(bf16r(lo)) >> 16) | (__float_as_uint(bf16r(hi)) & 0xffff0000u);
#endif
}
#define FY_M 0x4B400000u
template <int T, bool TC>
__device__ __forceinline__ void fy_body(const FXJob& J) {
    constexpr int NG = (T + 7) / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = J.n / 8, bl = blockIdx.x - J.block0, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    for (int k = 0; k < J.upw; k++) {
        const int u = (bl * J.upw + k) * 8 + warp;
        if (u >= J.nunits) break;                                  // warp-uniform
        const int tile = u / nseg, seg = u - tile * nseg;
        const int row = 32 * tile + lane; const bool active = row < J.m;
        const float hs = active ? J.hs[row] : 0.f;
        int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
        const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
        float dacc[NG][2][4];
#pragma unroll
        for (int g = 0; g < NG; g++)
#pragma unroll
            for (int e = 0; e < 4; e++) { dacc[g][0][e] = 0.f; dacc[g][1][e] = 0.f; }
        const int g8 = lane >> 2, c4 = lane & 3;
        float a0[T], a1[T];
#pragma unroll
        for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        const float* xp = J.X + 8 * j0;
        u32 meta = 0; int cur = -1; bool esc = false;
        for (int j = j0; j < j1; j++, xp += 8) {
            const int p = j >> 3, w = j & 7, h = w >> 2;
            if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            const int c = (int)((meta >> (16 + w)) & 1u);
            float uf[8];
            if (!esc) {
                const u32 code = __ldg(base + ((size_t)p * 9 + w) * 32);
                const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
                const float mf = __uint_as_float(FY_M - (u32)(2 * vmin + c));
                uf[0] = __fmul_rn(__fsub_rn(__uint_as_float(((code << 1) & 30u) | FY_M), mf), hs);
#pragma unroll
                for (int i = 1; i < 8; i++) uf[i] = __fmul_rn(__fsub_rn(__uint_as_float(((code >> (4 * i - 1)) & 30u) | FY_M), mf), hs);
            } else {
                const signed char* e = (const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
            u32 pk[4];
#pragma unroll
            for (int i = 0; i < 4; i++) pk[i] = fy_pk(uf[2 * i], uf[2 * i + 1]);
            if constexpr (TC) {
                u32* tl = s_tc[warp];
                *(uint4*)(tl + lane * 4) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                __syncwarp();
                u32 bq[NG];
#pragma unroll
                for (int g = 0; g < NG; g++) {
                    bq[g] = 0u;
                    if (8 * g + g8 < T) { const float2 x0 = __ldg((const float2*)(xp + (size_t)(8 * g + g8) * ldx + 2 * c4)); bq[g] = pk2(x0.x, x0.y); }
                }
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    u32 f0, f1;
                    ldsm_x2(f0, f1, tl + (16 * hh + (lane & 15)) * 4);
#pragma unroll
                    for (int g = 0; g < NG; g++) mma_bf16_k8(dacc[g][hh], f0, f1, bq[g]);
                }
                __syncwarp();
            } else {
                float wv[8];
#pragma unroll
                for (int i = 0; i < 4; i++) { wv[2 * i] = __uint_as_float(pk[i] << 16); wv[2 * i + 1] = __uint_as_float(pk[i] & 0xffff0000u); }
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const float4* xx = (const float4*)(xp + (size_t)t * ldx);
                    const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
                    a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
                    a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
                    a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
                    a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
                }
            }
        }
        if constexpr (TC) {
#pragma unroll
            for (int g = 0; g < NG; g++)
#pragma unroll
                for (int hh = 0; hh < 2; hh++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 8 * g + 2 * c4 + (e & 1);
                        const int grow = 32 * tile + lr;
                        if (t >= T || grow >= J.m) continue;
                        if (nseg == 1) J.Y[(size_t)t * J.ldy + grow] = bf16r(dacc[g][hh][e]);
                        else J.P[((size_t)seg * T + t) * J.m + grow] = dacc[g][hh][e];
                    }
        } else if (active) {
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float acc = __fadd_rn(a0[t], a1[t]);
                if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
                else J.P[((size_t)seg * T + t) * J.m + row] = acc;
            }
        }
    }
}
template <int T, bool TC>
__device__ void fy_kernel_body(const FXLaunch& Ls) {
    int j = 0; while (j + 1 < Ls.njobs && (int)blockIdx.x >= Ls.job[j + 1].block0) j++;
    fy_body<T, TC>(Ls.job[j]);
}
#define KFY(T) extern "C" __global__ void __launch_bounds__(256) fy_t##T(const FXLaunch L) { fy_kernel_body<T, false>(L); }
KFY(1) KFY(2) KFY(3) KFY(4) KFY(5) KFY(6) KFY(7) KFY(8) KFY(9) KFY(10) KFY(11) KFY(12) KFY(13) KFY(14) KFY(15) KFY(16)
#if FK_TC_AVAIL
#define KFYC(T) extern "C" __global__ void __launch_bounds__(256) fy_ct##T(const FXLaunch L) { fy_kernel_body<T, true>(L); }
KFYC(1) KFYC(2) KFYC(3) KFYC(4) KFYC(5) KFYC(6) KFYC(7) KFYC(8) KFYC(9) KFYC(10) KFYC(11) KFYC(12) KFYC(13) KFYC(14) KFYC(15) KFYC(16)
#endif
)KERNEL" R"KERNEL(
// ===================================================================================== session 8 (option 2): F1X4 kernel "fw" (FORMIC_FW=1)
// Same view, decode (I2F, as fx), products and epilogue as fx / fy -> bit-identical (tools/test_s8.py, test_f1x4 with
// FORMIC_FW=1). Only WHEN the words are read and WHICH warp computes a unit change:
//  1. the whole 64-column pairs of a unit are read 9 words at a time, and the 9 words of the next pair are requested
//     before the current pair is computed (FW_PF=1): more loads in flight (the F1X4 kernels were measured limited by
//     memory-level parallelism, session 8 audit);
//  2. the grid holds exactly the blocks that fit on the GPU (occupancy) and its warps take the (tile, segment) units of
//     the launch in a grid-stride loop (no partial second wave).
// The unaligned head / tail blocks of a unit go block by block as in fx. T <= 16 with Tensor Cores, <= 8 in FFMA.
#ifndef FW_PF
#define FW_PF 1
#endif
__device__ __forceinline__ void fw_dec(u32 code, int off, float hs, u32* pk) {          // off = 2 vmin + c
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
}
// products of one E8 block: packed bf16 weights pk (this lane's row) x the activations of T tokens at xp (exactly fy)
template <int T, bool TC>
__device__ __forceinline__ void fw_prod(const u32* pk, const float* xp, int ldx, int lane, int warp, float (*dacc)[2][4], float* a0, float* a1) {
    constexpr int NG = (T + 7) / 8;
    if constexpr (TC) {
        const int g8 = lane >> 2, c4 = lane & 3;
        u32* tl = s_tc[warp];
        *(uint4*)(tl + lane * 4) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        __syncwarp();
        u32 bq[NG];
#pragma unroll
        for (int g = 0; g < NG; g++) {
            bq[g] = 0u;
            if (8 * g + g8 < T) { const float2 x0 = __ldg((const float2*)(xp + (size_t)(8 * g + g8) * ldx + 2 * c4)); bq[g] = pk2(x0.x, x0.y); }
        }
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            u32 f0, f1;
            ldsm_x2(f0, f1, tl + (16 * hh + (lane & 15)) * 4);
#pragma unroll
            for (int g = 0; g < NG; g++) mma_bf16_k8(dacc[g][hh], f0, f1, bq[g]);
        }
        __syncwarp();
    } else {
        float wv[8];
#pragma unroll
        for (int i = 0; i < 4; i++) { wv[2 * i] = __uint_as_float(pk[i] << 16); wv[2 * i + 1] = __uint_as_float(pk[i] & 0xffff0000u); }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float4* xx = (const float4*)(xp + (size_t)t * ldx);
            const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
            a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
            a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
            a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
            a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
        }
    }
}
template <int T, bool TC>
__device__ __forceinline__ void fw_unit(const FXJob& J, const int u, const int lane, const int warp) {
    constexpr int NG = (T + 7) / 8;
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const int tile = u / nseg, seg = u - tile * nseg;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
    float dacc[NG][2][4];
#pragma unroll
    for (int g = 0; g < NG; g++)
#pragma unroll
        for (int e = 0; e < 4; e++) { dacc[g][0][e] = 0.f; dacc[g][1][e] = 0.f; }
    const int g8 = lane >> 2, c4 = lane & 3;
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    const float* xp = J.X + 8 * j0;
    u32 meta = 0; int cur = -1; bool esc = false;
    // one block by itself (head / tail of a unit): the fx loop body
    auto one = [&](const int j) {
        const int p = j >> 3, w = j & 7, h = w >> 2;
        if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
        if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        const int c = (int)((meta >> (16 + w)) & 1u);
        u32 pk[4];
        if (!esc) fw_dec(__ldg(base + ((size_t)p * 9 + w) * 32), 2 * (int)(signed char)((meta >> (8 * h)) & 255u) + c, hs, pk);
        else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8, c, hs, pk);
        fw_prod<T, TC>(pk, xp, ldx, lane, warp, dacc, a0, a1); xp += 8;
    };
    int j = j0;
    for (; j < j1 && (j & 7); j++) one(j);
    const int jp = j + ((j1 - j) & ~7);                         // end of the whole pairs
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
#if FW_PF
        if (j + 8 < jp) {                                       // next pair requested before this one is computed
            const u32* pb = base + (size_t)((j >> 3) + 1) * (9 * 32);
#pragma unroll
            for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
        }
#endif
        meta = cw[8]; cur = j >> 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; }
            const int off0 = 2 * (int)(signed char)((meta >> (8 * h)) & 255u);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int c = (int)((meta >> (16 + 4 * h + q)) & 1u);
                u32 pk[4];
                if (!esc) fw_dec(cw[4 * h + q], off0 + c, hs, pk);
                else fw_dec_esc((const signed char*)(J.exc + (size_t)rec * 8) + q * 8, c, hs, pk);
                fw_prod<T, TC>(pk, xp, ldx, lane, warp, dacc, a0, a1); xp += 8;
            }
        }
#if !FW_PF
        if (j + 8 < jp) {
            const u32* pb = base + (size_t)((j >> 3) + 1) * (9 * 32);
#pragma unroll
            for (int w = 0; w < 9; w++) nx[w] = __ldg(pb + w * 32);
        }
#endif
    }
    for (; j < j1; j++) one(j);
    if constexpr (TC) {
#pragma unroll
        for (int g = 0; g < NG; g++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 8 * g + 2 * c4 + (e & 1);
                    const int grow = 32 * tile + lr;
                    if (t >= T || grow >= J.m) continue;
                    if (nseg == 1) J.Y[(size_t)t * J.ldy + grow] = bf16r(dacc[g][hh][e]);
                    else J.P[((size_t)seg * T + t) * J.m + grow] = dacc[g][hh][e];
                }
    } else if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }
}
// grid-stride over the (tile, segment) units of every job of the launch (warp-uniform)
template <int T, bool TC>
__device__ void fw_kernel_body(const FXLaunch& Ls) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tot = 0;
    for (int k = 0; k < Ls.njobs; k++) tot += Ls.job[k].nunits;
    const int nwb = blockDim.x >> 5;                      // warps per block: chosen by the launch (8 for 256 threads)
    for (int g = blockIdx.x * nwb + warp; g < tot; g += gridDim.x * nwb) {
        int j = 0, u = g;
        while (u >= Ls.job[j].nunits) { u -= Ls.job[j].nunits; j++; }
        fw_unit<T, TC>(Ls.job[j], u, lane, warp);
    }
}
// minimum resident blocks of 256 threads per SM requested from the compiler (register cap; measured, session 8)
#ifndef FW_MINB
#define FW_MINB 1
#endif
#ifndef FW_MINB_TC
#define FW_MINB_TC 1
#endif
#define KFW(T) extern "C" __global__ void __launch_bounds__(256, FW_MINB) fw_t##T(const FXLaunch L) { fw_kernel_body<T, false>(L); }
KFW(1) KFW(2) KFW(3) KFW(4) KFW(5) KFW(6) KFW(7) KFW(8)
#if FK_TC_AVAIL
#define KFWC(T) extern "C" __global__ void __launch_bounds__(256, FW_MINB_TC) fw_ct##T(const FXLaunch L) { fw_kernel_body<T, true>(L); }
KFWC(1) KFWC(2) KFWC(3) KFWC(4) KFWC(5) KFWC(6) KFWC(7) KFWC(8) KFWC(9) KFWC(10) KFWC(11) KFWC(12) KFWC(13) KFWC(14) KFWC(15) KFWC(16)
#endif
)KERNEL" R"KERNEL(
// ===================================================================================== session 8 (option 2): FX8 kernel "fw8" (FORMIC_FW=1)
// The MTP block's FX8 view with the same two changes as fw: whole pairs read at once (18 words), grid-stride over the
// units with an occupancy-sized grid. Decode, products and epilogue: exactly fx8_body -> bit-identical. FFMA, T <= 8.
template <int T, bool TC = false>
__device__ __forceinline__ void fw8_unit(const FXJob& J, const int u, const int lane) {
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, ldx = J.ldx;
    const int tile = u / nseg, seg = u - tile * nseg;
    const int row = 32 * tile + lane; const bool active = row < J.m;
    const float hs = active ? J.hs[row] : 0.f;
    int ei = active ? (int)J.excb[(size_t)row * nseg + seg] : 0, rec = 0;
    const u32* base = J.data + (size_t)tile * J.npairs * 18 * 32 + lane;
    float a0[T], a1[T];
#pragma unroll
    for (int t = 0; t < T; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    constexpr int NG = (T + 7) / 8; float dacc[NG][2][4];           // Tensor-Core accumulators (TC): per group of 8 tokens, 2 mma of 16 rows
#pragma unroll
    for (int g = 0; g < NG; g++)
#pragma unroll
        for (int e = 0; e < 4; e++) { dacc[g][0][e] = 0.f; dacc[g][1][e] = 0.f; }
    const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
    const float* xp = J.X + 8 * j0;
    u32 meta0 = 0, meta1 = 0; int cur = -1; bool esc = false;
    auto blk = [&](const u32 c0, const u32 c1, const int w) {       // block w of the current pair: the fx8 loop body
        const int h = w >> 2, c = (int)((meta1 >> w) & 1u);
        float uf[8];
        if (!esc) {
            const int vmin = (int)(short)((meta0 >> (16 * h)) & 0xffffu);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c0 >> (8 * i)) & 255u)) + c), hs);
                uf[4 + i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((c1 >> (8 * i)) & 255u)) + c), hs);
            }
        } else {
            const short* e = (const short*)(J.exc + (size_t)rec * 16) + (w & 3) * 8;
#pragma unroll
            for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
        }
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) bf16x2(uf[i], uf[i + 1], wv[i], wv[i + 1]);
        if constexpr (TC) {                                          // the block on the Tensor Cores: one mma per group of 8 tokens (fw_prod)
            u32 pk[4];
#pragma unroll
            for (int i = 0; i < 4; i++) pk[i] = pk2(wv[2 * i], wv[2 * i + 1]);       // wv is bf16-valued: the truncation is exact
            fw_prod<T, true>(pk, xp, ldx, lane, threadIdx.x >> 5, dacc, a0, a1);
        } else {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float4* xx = (const float4*)(xp + (size_t)t * ldx);
            const float4 xa = __ldg(xx), xb = __ldg(xx + 1);
            a0[t] = __fmaf_rn(wv[0], xa.x, a0[t]); a1[t] = __fmaf_rn(wv[1], xa.y, a1[t]);
            a0[t] = __fmaf_rn(wv[2], xa.z, a0[t]); a1[t] = __fmaf_rn(wv[3], xa.w, a1[t]);
            a0[t] = __fmaf_rn(wv[4], xb.x, a0[t]); a1[t] = __fmaf_rn(wv[5], xb.y, a1[t]);
            a0[t] = __fmaf_rn(wv[6], xb.z, a0[t]); a1[t] = __fmaf_rn(wv[7], xb.w, a1[t]);
        }
        }
        xp += 8;
    };
    auto one = [&](const int j) {
        const int p = j >> 3, w = j & 7, h = w >> 2;
        if (p != cur) { meta0 = __ldg(base + ((size_t)p * 18 + 16) * 32); meta1 = __ldg(base + ((size_t)p * 18 + 17) * 32); cur = p; }
        if (j == j0 || (j & 3) == 0) { esc = (meta1 >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; } }
        u32 c0 = 0u, c1 = 0u;
        if (!esc) { c0 = __ldg(base + ((size_t)p * 18 + 2 * w) * 32); c1 = __ldg(base + ((size_t)p * 18 + 2 * w + 1) * 32); }
        blk(c0, c1, w);
    };
    int j = j0;
    for (; j < j1 && (j & 7); j++) one(j);
    const int jp = j + ((j1 - j) & ~7);
    for (; j < jp; j += 8) {
        const u32* pb = base + (size_t)(j >> 3) * (18 * 32);
        u32 cw[18];
#pragma unroll
        for (int k = 0; k < 18; k++) cw[k] = __ldg(pb + k * 32);
        meta0 = cw[16]; meta1 = cw[17]; cur = j >> 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            esc = (meta1 >> (8 + h)) & 1u; if (esc) { rec = ei; ei++; }
#pragma unroll
            for (int q = 0; q < 4; q++) blk(cw[2 * (4 * h + q)], cw[2 * (4 * h + q) + 1], 4 * h + q);
        }
    }
    for (; j < j1; j++) one(j);
    if constexpr (TC) {                                              // as fw_unit: each lane holds 4 results of each mma (2 rows x 2 tokens)
        const int g8 = lane >> 2, c4 = lane & 3;
#pragma unroll
        for (int g = 0; g < NG; g++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int lr = 16 * hh + g8 + (e >> 1) * 8, t = 8 * g + 2 * c4 + (e & 1);
                    const int grow = 32 * tile + lr;
                    if (t >= T || grow >= J.m) continue;
                    if (nseg == 1) J.Y[(size_t)t * J.ldy + grow] = bf16r(dacc[g][hh][e]);
                    else J.P[((size_t)seg * T + t) * J.m + grow] = dacc[g][hh][e];
                }
    } else if (active) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float acc = __fadd_rn(a0[t], a1[t]);
            if (nseg == 1) J.Y[(size_t)t * J.ldy + row] = bf16r(acc);
            else J.P[((size_t)seg * T + t) * J.m + row] = acc;
        }
    }
}
template <int T, bool TC = false>
__device__ void fw8_kernel_body(const FXLaunch& Ls) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tot = 0;
    for (int k = 0; k < Ls.njobs; k++) tot += Ls.job[k].nunits;
    const int nwb = blockDim.x >> 5;
    for (int g = blockIdx.x * nwb + warp; g < tot; g += gridDim.x * nwb) {
        int j = 0, u = g;
        while (u >= Ls.job[j].nunits) { u -= Ls.job[j].nunits; j++; }
        fw8_unit<T, TC>(Ls.job[j], u, lane);
    }
}
#define KFW8(T) extern "C" __global__ void __launch_bounds__(256) fw8_t##T(const FXLaunch L) { fw8_kernel_body<T>(L); }
KFW8(1) KFW8(2) KFW8(3) KFW8(4) KFW8(5) KFW8(6) KFW8(7) KFW8(8)
)KERNEL" R"KERNEL(
// ===================================================================================== session 8 (option 3): exact pruned verification lm_head (FORMIC_PRUNE=1)
// The verification head is first computed with the Tensor-Core F1X4 kernel (same bf16 weights and bf16 inputs, products
// exact, another summation order: the "cheap" logits c_r). For every row r a rigorous bound e_r >= |c_r - l_r| holds, l_r
// = the exact logit of the FFMA kernel (bf16(a0 + a1) in fx order). Proof sketch (docs/CRITERES_NUMERIQUES_R0V3.md,
// addendum G): the two fp32 sums differ by at most CA * S_r with S_r = sum |w x| <= |w_r|_2 |x|_2 (CA = 8e-3 = 2 x 4e-3:
// each sum is within 4e-3 S_r of the real dot product, a wide margin over FFMA chains of 2560 terms and over the
// truncating Tensor-Core adder), and each bf16
// rounding adds at most 2^-8 of its value. Let L_K = the K-th largest of (c_r - e_r). At least K rows have l_r >= L_K,
// so the K-th largest exact logit is >= L_K and every row with l_r >= that value has c_r + e_r >= L_K: it is a candidate.
// The candidates get their exact logit (g_exact_rows); every other row keeps c_r < L_K. g_select then finds on the mixed
// row exactly the argmax, max, K-th value, count and ids / values >= K-th value of the exact row (only `sumexp`, a draft
// confidence never read for verification rows, differs). Non-finite logits or more than cap candidates: fallback flag,
// the host recomputes the whole head exactly (bit-identical). fm_logits_fetch recomputes a full exact row on demand.
#define PR_CA 8.0e-3f
// per row of the F1X4 head: |w_r|_2 of the bf16 weights (sum of squares in double), rounded up (one-time)
extern "C" __global__ void g_rownorm(const FXJob J, float* rn) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= J.m) return;
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, tile = r >> 5, lane = r & 31;
    const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
    const float hs = J.hs[r];
    double ss = 0.0;
    for (int seg = 0; seg < nseg; seg++) {
        int ei = (int)J.excb[(size_t)r * nseg + seg], rec = 0;
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        u32 meta = 0; int cur = -1; bool esc = false;
        for (int j = j0; j < j1; j++) {
            const int p = j >> 3, w = j & 7, h = w >> 2;
            if (p != cur) { meta = base[((size_t)p * 9 + 8) * 32]; cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            const int c = (int)((meta >> (16 + w)) & 1u);
            float uf[8];
            if (!esc) {
                const u32 code = base[((size_t)p * 9 + w) * 32];
                const int vmin = (int)(signed char)((meta >> (8 * h)) & 255u);
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (vmin + (int)((code >> (4 * i)) & 15u)) + c), hs);
            } else {
                const signed char* e = (const signed char*)(J.exc + (size_t)rec * 8) + (w & 3) * 8;
                for (int i = 0; i < 8; i++) uf[i] = __fmul_rn(__int2float_rn(2 * (int)e[i] + c), hs);
            }
            for (int i = 0; i < 8; i++) { const double wv = (double)bf16r(uf[i]); ss += wv * wv; }
        }
    }
    rn[r] = __double2float_ru(__dsqrt_ru(ss) * (1.0 + 1e-9));
}
// one block (1024 threads) per token t: candidates of the cheap row -> cand[t][0..cap), count[t]; flag |= 1 if a row
// overflows the list or a logit / bound is not finite
extern "C" __global__ void __launch_bounds__(1024) g_prune_cand(const float* L, int ld, int n, const float* X, int H, const float* rn,
        int K, int cap, int* cand, int* count, int* flag) {
    const int t = blockIdx.x, tid = threadIdx.x, bs = blockDim.x;
    const float* l = L + (size_t)t * ld; const float* x = X + (size_t)t * H;
    __shared__ double sd[1024]; __shared__ unsigned hist[256]; __shared__ unsigned s_prefix, s_mask; __shared__ int s_k, s_cnt, s_bad;
    __shared__ float s_xn;
    double s = 0.0;
    for (int i = tid; i < H; i += bs) s += (double)x[i] * (double)x[i];
    sd[tid] = s; if (tid == 0) { s_bad = 0; s_cnt = 0; } __syncthreads();
    for (int k = bs >> 1; k > 0; k >>= 1) { if (tid < k) sd[tid] += sd[tid + k]; __syncthreads(); }
    if (tid == 0) s_xn = __double2float_ru(__dsqrt_ru(sd[0]) * (1.0 + 1e-9));
    __syncthreads();
    const float xn = s_xn;
    // bound e_r and the lower value c_r - e_r (rounded down) as an order-preserving key
    auto lower = [&](int i, float& lo, float& up) {
        const float c = l[i];
        const float acc = __fmul_ru(__fmul_ru(PR_CA, rn[i]), xn);
        const float e = __fmul_ru(__fadd_ru(__fmul_ru(acc, 1.0040f), __fmul_ru(0.0079f, fabsf(c))), 1.01f);
        lo = __fsub_rd(c, e); up = __fadd_ru(c, e);
    };
    unsigned prefix = 0u, mask = 0u; int krem = K;
    for (int shift = 24; shift >= 0; shift -= 8) {             // K-th largest lower value (exact radix select, as g_select)
        for (int j = tid; j < 256; j += bs) hist[j] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += bs) {
            float lo, up; lower(i, lo, up);
            if (!(lo == lo) || !(up == up) || fabsf(lo) == __int_as_float(0x7f800000) || fabsf(up) == __int_as_float(0x7f800000)) { s_bad = 1; continue; }
            const unsigned uu = __float_as_uint(lo); const unsigned key = (uu & 0x80000000u) ? ~uu : (uu | 0x80000000u);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0u; int d = 255;
            for (; d > 0; d--) { if (cum + hist[d] >= (unsigned)krem) break; cum += hist[d]; }
            s_k = krem - (int)cum; s_prefix = prefix | ((unsigned)d << shift); s_mask = mask | (255u << shift);
        }
        __syncthreads();
        prefix = s_prefix; mask = s_mask; krem = s_k;
        __syncthreads();
    }
    const float LK = __uint_as_float((prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix);
    for (int i = tid; i < n; i += bs) {
        float lo, up; lower(i, lo, up);
        if (up >= LK) { const int p = atomicAdd(&s_cnt, 1); if (p < cap) cand[(size_t)t * cap + p] = i; }
    }
    __syncthreads();
    if (tid == 0) { count[t] = s_cnt < cap ? s_cnt : cap; if (s_cnt > cap || s_bad) atomicOr(flag, 1); }
}
// exact logit of candidate (t, row): the FFMA operations of fx for one row and one token (a0 / a1 in block order, segment
// partials reduced in the order of fk_reduce, bf16) -> overwrites the cheap value in L
extern "C" __global__ void g_exact_rows(const FXJob J, const float* X, int H, float* L, int ld, const int* cand, const int* count, int cap, int nt) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x, t = k / cap, slot = k - t * cap;
    if (t >= nt || slot >= count[t]) return;
    const int r = cand[(size_t)t * cap + slot];
    const int nb = J.n / 8, nseg = J.nseg, sbk = J.sbk, tile = r >> 5, lane = r & 31;
    const u32* base = J.data + (size_t)tile * J.npairs * 9 * 32 + lane;
    const float hs = J.hs[r]; const float* xr = X + (size_t)t * H;
    float red = 0.f;
    for (int seg = 0; seg < nseg; seg++) {
        int ei = (int)J.excb[(size_t)r * nseg + seg], rec = 0;
        const int j0 = seg * sbk, j1 = min(nb, j0 + sbk);
        const float* xp = xr + 8 * j0;
        float a0 = 0.f, a1 = 0.f;
        u32 meta = 0; int cur = -1; bool esc = false;
        for (int j = j0; j < j1; j++, xp += 8) {
            const int p = j >> 3, w = j & 7, h = w >> 2;
            if (p != cur) { meta = __ldg(base + ((size_t)p * 9 + 8) * 32); cur = p; }
            if (j == j0 || (j & 3) == 0) { esc = (meta >> (24 + h)) & 1u; if (esc) { rec = ei; ei++; } }
            const int c = (int)((meta >> (16 + w)) & 1u);
            float uf[8];
            if (!esc) {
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
            const float4 xa = __ldg((const float4*)xp), xb = __ldg((const float4*)xp + 1);
            a0 = __fmaf_rn(wv[0], xa.x, a0); a1 = __fmaf_rn(wv[1], xa.y, a1);
            a0 = __fmaf_rn(wv[2], xa.z, a0); a1 = __fmaf_rn(wv[3], xa.w, a1);
            a0 = __fmaf_rn(wv[4], xb.x, a0); a1 = __fmaf_rn(wv[5], xb.y, a1);
            a0 = __fmaf_rn(wv[6], xb.z, a0); a1 = __fmaf_rn(wv[7], xb.w, a1);
        }
        const float acc = __fadd_rn(a0, a1);
        red = seg == 0 ? acc : __fadd_rn(red, acc);
    }
    L[(size_t)t * ld + r] = bf16r(red);
}
)KERNEL";

#include "gpu_graph_kernels.inc"
#include "f1_paged_kernels.inc"                     // R1: paged-KV variants of the attention kernels (F1)
#include "fx4s_kernels.inc"
static const std::string FM_MATH_SRC = FM_STR(FM_MATH_FUNCS(__device__ __forceinline__, __int_as_float(0x7f800000)));

struct FVDevHost {           // must match struct FVDev in the kernel source (layout checked at init)
    CUdeviceptr data, grpoff; unsigned long long base; CUdeviceptr sym, fc, hs;
    int32_t lo[8]; uint32_t esc[8];
    int32_t n, g0, ng;
};

struct FVGpu {                // per matrix
    bool tc = false;          // fk products on the Tensor Cores (fixed per matrix, see GpuBackend::use_tc)
    // R0 v3 F1X4 view (fixed width, kernel fx): the whole matrix resident in this form, no FV2 data on the GPU
    bool fx = false; CUdeviceptr fxdata = 0, fxexc = 0, fxexcb = 0; int fx_nseg = 1, fx_sbk = 0, fx_npairs = 0; uint64_t fx_bytes = 0;
    bool arena = false;       // placed in a GpuArena: not freed matrix by matrix
    bool fx4s = false;        // F4S view (fx4s.inc)
    bool fx3 = false; int fx3_rec0 = 0;   // F3 view (3 bits per weight, fx3.inc; routed experts of Inkling)
    bool fx8 = false;         // A8: the fixed-width view is FX8 (8-bit codes, MTP block; kernel fx8, FFMA only)
    CUdeviceptr data = 0, grpoff = 0, sym = 0, fc = 0, hs = 0;
    CUdeviceptr vtab = 0, ksym = 0, kfc = 0, res = 0;     // "fk" kernel tables + FV2-K resume index
    uint32_t c_cum1 = 0, c_cum2 = 0, c_f0 = 0, c_f1 = 0, c_f2 = 0;
    uint32_t gpu_groups = 0;  // resident prefix
    uint64_t resident_bytes = 0, index_bytes = 0;
    // FV3 placement (kernel f3): rows [0, 8 * gpu_groups) resident; data / tables of the FV3 view instead of FV2
    bool f3 = false; CUdeviceptr f3data = 0, f3rowoff = 0, f3vt = 0, f3ks = 0, f3kf = 0; uint32_t c3[3] = { 0, 0, 0 };
    uint8_t* pinned = nullptr; uint64_t pinned_base = 0, pinned_bytes = 0;   // page-locked host copy of the streamed groups (mode stream)
    const uint8_t* stream_src(const uint8_t* mapped, uint64_t off) const { return pinned ? pinned + (off - pinned_base) : mapped + off; }
};
struct FKJobHost {            // must match struct FKJob in the kernel source
    unsigned long long data, grpoff, base, vtab, ksym, kfc, hs, res, X, Y, P;
    int32_t lo[8]; uint32_t esc[8];
    uint32_t c_cum1, c_cum2, c_f0, c_f1, c_f2;
    int32_t n, m, ldx, ldy, g0, ng, nseg, sbk, stride, upw, block0, nunits;
};
struct FKLaunchHost { FKJobHost job[6]; int32_t njobs; };
static_assert(sizeof(FKJobHost) == 224, "FKJob layout");
struct FXJobHost {            // must match struct FXJob in the kernel source
    unsigned long long data, exc, excb, hs, X, Y, P;
    int32_t n, m, ldx, ldy, nseg, sbk, upw, block0, nunits, npairs, pad0, pad1;
};
struct FXLaunchHost { FXJobHost job[6]; int32_t njobs; };
static_assert(sizeof(FXJobHost) == 104, "FXJob layout");
// session 7 (fusion): segment partials of one F1X4 job left for the consumer kernel; must match struct RedIn (graph kernels)
struct RedInHost { unsigned long long P, Y; int32_t nseg, m, ldy, T; };
static_assert(sizeof(RedInHost) == 32, "RedIn layout");
struct F3JobHost {            // must match struct F3Job in the kernel source
    unsigned long long data, rowoff, base, vtab, ksym, kfc, hs, X, Y;
    int32_t lo[8]; uint32_t esc[8];
    uint32_t c_f0, c_f1, c_f2, pad;
    int32_t n, m, ldx, ldy, r0, nr, upw, block0, nunits, pad2;
};
struct F3LaunchHost { F3JobHost job[6]; int32_t njobs; };
static_assert(sizeof(F3JobHost) == 192, "F3Job layout");
static const int F3_SMEM = 2 * 4096 * 4 + 4 * 256 * 4 + 4 * 4096;

// Concurrent decoding states (Formic V2, fm_q4_state_thread): a thread bound to a state launches on that state's stream, so that
// several conversations run on the card at once with one copy of the weights; unbound threads use s_comp, as before.
static thread_local CUstream fm_tl_stream = nullptr;
static thread_local bool fm_tl_capturing = false;
#define FM_SCOMP(G) (fm_tl_stream ? fm_tl_stream : (G).s_comp)
struct GpuBackend {
    CudaApi api; bool ready = false; std::string name; int cc_major = 0, cc_minor = 0, sms = 0, arch = 0;
    size_t total = 0; CUcontext ctx = nullptr; CUmodule mod = nullptr; CUfunction fn[9] = { nullptr };
    CUstream s_comp = nullptr, s_copy = nullptr; CUevent ev_copied[2] = { nullptr, nullptr }, ev_done[2] = { nullptr, nullptr };
    CUdeviceptr dX = 0, dY = 0, dErr = 0, dStage[2] = { 0, 0 }; size_t capX = 0, capY = 0, capStage = 0;
    int mode = 0;             // 0 none, 1 gpu (all resident), 2 hybrid (resident prefix + CPU), 3 stream (resident prefix + streamed)
    std::vector<std::unique_ptr<FVGpu>> mats;
    uint64_t resident_bytes = 0, streamed_bytes = 0; double t_gpu = 0;
    // profiling (fm_prof_*): timing events around the kernels of one batch of linears, launch / transfer counters
    CUevent ev_k0 = nullptr, ev_k1 = nullptr; bool timing = false;
    CUfunction fk[2][9] = { { nullptr } }, fk_red = nullptr; bool use_fk = true;   // R0 v3 kernel (FORMIC_GPU_KERNEL=v2: old kernel)
    CUfunction fkp[2] = { nullptr, nullptr }; bool use_fkp = true;                 // prefill kernel (FORMIC_FKP=0: chunks of 8)
    // Tensor-Core products (FORMIC_TC=1: every text projection except lm_head and the MTP head, which keep FFMA because
    // they run mostly at T = 1 where FFMA is faster; FORMIC_TC=all: every matrix). The choice is per matrix and fixed, so
    // T = 1 and T <= 8 of a matrix still give the same bits (speculation identity).
    bool use_tc = false; bool tc_all = false; CUfunction fkc[2][9] = { { nullptr } };
    CUfunction fx[2][9] = { { nullptr } };                                         // F1X4 kernel [tc][T]
    CUfunction fx8[9] = { nullptr };                                               // A8: FX8 kernel (MTP block, FFMA) [T]
    CUfunction fxp[2] = { nullptr, nullptr }; bool use_fxp = false;                // A9: F1X4 prefill [tc] (FORMIC_FXP=1; default: chunks of 8)
    // session 7 (all bit-identical, opt-in until measured on the target card): fy = F1X4 kernel without I2F, up to 16
    // tokens per launch (FORMIC_FY=1); fuse = segment reductions fused into SwiGLU / add + norm (FORMIC_FUSE=1);
    // commit_batch = GDN replay of every layer in one launch (FORMIC_COMMIT_BATCH=1). fm_gpu_set_s7 switches them at run time.
    CUfunction fy[2][17] = { { nullptr } }; bool use_fy = false, fuse = false, commit_batch = false;
    // session 8 (options 1-5, all bit-identical, opt-in until measured on the target card; fm_gpu_set_s8 at run time):
    //  fw = F1X4 / FX8 kernels with whole-pair reads, read-ahead and an occupancy-sized grid (FORMIC_FW=1);
    //  precapture = verification graphs captured ahead of the generation + attention grid sized for the context
    //  (FORMIC_PRECAPTURE=1, fixed_grid); commit_async = GDN replay of a commit on a second stream, overlapped with the
    //  next MTP drafts (FORMIC_COMMIT_ASYNC=1); mtp_graph = CUDA graph of an MTP draft step (FORMIC_MTP_GRAPH=1);
    //  prune = exact pruned verification lm_head (FORMIC_PRUNE=1, addendum G).
    CUfunction fs[9] = { nullptr }; int fs_occ[9] = { 0 };      // F4S view: 1 to 8 tokens per launch
    CUfunction fw[2][17] = { { nullptr } }, fw8[9] = { nullptr }; int fw_occ[2][17] = { { 0 } }, fw8_occ[9] = { 0 };
    bool use_fw = false, fixed_grid = false, commit_async = false, mtp_graph = false, prune = false;
    bool fw_tc8 = false;            // fw also for Tensor-Core launches of 2..8 tokens (FORMIC_FW_TC8=1; default fx there)
    CUstream s_side = nullptr; CUevent ev_main = nullptr, ev_side = nullptr; bool side_pending = false;
    CUfunction g_rownorm = nullptr, g_prune_cand = nullptr, g_exact_rows = nullptr;
    int prune_min = 2;              // verifications of at least this many rows use the pruned head (FORMIC_PRUNE_MIN)
    uint64_t n_prune = 0, n_prune_fallback = 0;
    std::vector<RedInHost>* defer = nullptr;   // set by glin: gpu_launch_fx records the partials instead of launching fk_reduce
    CUfunction f3[2][9] = { { nullptr } }; bool use_f3 = true; int f3_warps = 16, f3_smem = F3_SMEM; bool f3_kglobal = false;   // FV3 kernel (FORMIC_F3=0: FV2 kernels)
    CUdeviceptr dP = 0; size_t capP = 0;
    uint64_t reserve = 0;     // VRAM kept out of the weight placement for the device states + graph arena (fm_gpu_reserve)
    // R0 v3 GPU text graph kernels (gpu_graph_kernels.inc)
    CUfunction g_add_norm = nullptr, g_add = nullptr, g_swiglu = nullptr, g_gdn_conv = nullptr, g_gdn_rec = nullptr,
               g_attn_prep = nullptr, g_attn_scores = nullptr, g_attn_out = nullptr, g_dh_gemv = nullptr, g_rows_gather = nullptr,
               g_select = nullptr, g_lp = nullptr;          // g_lp: W2 logits processor (lp_kernels.inc)
    CUfunction g_attn_prep_pg = nullptr, g_attn_scores_pg = nullptr, g_attn_out_pg = nullptr, g_rows_gather_pg = nullptr;   // R1 paged KV
    CUfunction g_gdn_conv_b = nullptr, g_gdn_rec_b = nullptr, g_red_swiglu = nullptr, g_red_add_norm = nullptr, g_red_add = nullptr;   // session 7
    uint64_t n_launch = 0, n_sync = 0, h2d_bytes = 0, d2h_bytes = 0;
    double t_launch = 0;            // host time inside cuLaunchKernel (A0 profile: launch overhead per pass)
    // A2: CUDA graphs of the single-chunk passes (mode gpu). graph_epoch is bumped whenever a buffer captured in a graph
    // may move (activation partials, attention scratch, tree scratch, placement): older graphs are then re-captured.
    bool graphs_avail = false, graphs_on = false; uint64_t graph_epoch = 1, n_graph_launch = 0, n_graph_capture = 0;
    bool capturing = false;
    CUresult launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, CUstream s, void** args) {
        const double t0 = now_s(); CUresult r = api.cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, s, args, nullptr); t_launch += now_s() - t0; return r;
    }
    std::string err;
    bool check(CUresult r, const char* what) {
        if (r == 0) return true;
        const char* s = nullptr; if (api.cuGetErrorString) api.cuGetErrorString(r, &s);
        err = std::string(what) + ": CUDA error " + std::to_string(r) + (s ? std::string(" (") + s + ")" : "");
        return false;
    }
};

#if defined(__APPLE__) && defined(FORMIC_METAL)
static bool metal_load(GpuBackend& G);           // native/metal/metal_api.inc (end of formic_core.cpp)
extern "C" int fmm_msgbf();                       // Metal: Inkling message gates uploaded as BF16 bits (metal_backend.mm)
#endif
#define LOADSYM(h, f, name) do { *(void**)&api.f = dl_sym(h, name); if (!api.f) { set_err(std::string("missing CUDA symbol ") + name); return false; } } while (0)

static bool cuda_load(GpuBackend& G, const char* nvrtc_path) {
    CudaApi& api = G.api;
#ifdef _WIN32
    api.hcu = dl_open("nvcuda.dll");
#else
    api.hcu = dl_open("libcuda.so.1"); if (!api.hcu) api.hcu = dl_open("libcuda.so");
#endif
#if defined(__APPLE__) && defined(FORMIC_METAL)
    if (!api.hcu) return metal_load(G);           // phase B: no CUDA driver on macOS -> the same API served by Metal
#endif
    if (!api.hcu) { set_err("CUDA driver library not found (NVIDIA driver not installed?)"); return false; }
    LOADSYM(api.hcu, cuInit, "cuInit"); LOADSYM(api.hcu, cuDeviceGetCount, "cuDeviceGetCount"); LOADSYM(api.hcu, cuDeviceGet, "cuDeviceGet");
    LOADSYM(api.hcu, cuDeviceGetName, "cuDeviceGetName"); LOADSYM(api.hcu, cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOADSYM(api.hcu, cuDeviceTotalMem, "cuDeviceTotalMem_v2"); LOADSYM(api.hcu, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOADSYM(api.hcu, cuCtxSetCurrent, "cuCtxSetCurrent"); LOADSYM(api.hcu, cuMemGetInfo, "cuMemGetInfo_v2");
    LOADSYM(api.hcu, cuMemAlloc, "cuMemAlloc_v2"); LOADSYM(api.hcu, cuMemFree, "cuMemFree_v2");
    LOADSYM(api.hcu, cuMemAllocHost, "cuMemAllocHost_v2"); LOADSYM(api.hcu, cuMemFreeHost, "cuMemFreeHost");
    LOADSYM(api.hcu, cuMemcpyHtoD, "cuMemcpyHtoD_v2"); LOADSYM(api.hcu, cuMemcpyDtoH, "cuMemcpyDtoH_v2"); LOADSYM(api.hcu, cuMemcpyDtoD, "cuMemcpyDtoD_v2");
    LOADSYM(api.hcu, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"); LOADSYM(api.hcu, cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2"); LOADSYM(api.hcu, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    LOADSYM(api.hcu, cuMemsetD32, "cuMemsetD32_v2");
    LOADSYM(api.hcu, cuMemsetD32Async, "cuMemsetD32Async");
    LOADSYM(api.hcu, cuStreamCreate, "cuStreamCreate"); LOADSYM(api.hcu, cuStreamSynchronize, "cuStreamSynchronize");
    LOADSYM(api.hcu, cuStreamWaitEvent, "cuStreamWaitEvent"); LOADSYM(api.hcu, cuEventCreate, "cuEventCreate"); LOADSYM(api.hcu, cuEventRecord, "cuEventRecord");
    LOADSYM(api.hcu, cuEventElapsedTime, "cuEventElapsedTime"); LOADSYM(api.hcu, cuEventSynchronize, "cuEventSynchronize");
    LOADSYM(api.hcu, cuModuleLoadData, "cuModuleLoadData"); LOADSYM(api.hcu, cuModuleGetFunction, "cuModuleGetFunction");
    LOADSYM(api.hcu, cuLaunchKernel, "cuLaunchKernel"); LOADSYM(api.hcu, cuGetErrorString, "cuGetErrorString");
    LOADSYM(api.hcu, cuFuncGetAttribute, "cuFuncGetAttribute"); LOADSYM(api.hcu, cuFuncSetAttribute, "cuFuncSetAttribute");
    *(void**)&api.cuStreamBeginCapture = dl_sym(api.hcu, "cuStreamBeginCapture_v2");
    *(void**)&api.cuStreamEndCapture = dl_sym(api.hcu, "cuStreamEndCapture");
    *(void**)&api.cuGraphInstantiateWithFlags = dl_sym(api.hcu, "cuGraphInstantiateWithFlags");
    *(void**)&api.cuGraphLaunch = dl_sym(api.hcu, "cuGraphLaunch");
    *(void**)&api.cuGraphExecDestroy = dl_sym(api.hcu, "cuGraphExecDestroy");
    *(void**)&api.cuGraphDestroy = dl_sym(api.hcu, "cuGraphDestroy");
    *(void**)&api.cuModuleUnload = dl_sym(api.hcu, "cuModuleUnload");
    *(void**)&api.cuStreamQuery = dl_sym(api.hcu, "cuStreamQuery");
    *(void**)&api.cuMemAddressReserve = dl_sym(api.hcu, "cuMemAddressReserve"); *(void**)&api.cuMemAddressFree = dl_sym(api.hcu, "cuMemAddressFree");
    *(void**)&api.cuMemCreate = dl_sym(api.hcu, "cuMemCreate"); *(void**)&api.cuMemRelease = dl_sym(api.hcu, "cuMemRelease");
    *(void**)&api.cuMemMap = dl_sym(api.hcu, "cuMemMap"); *(void**)&api.cuMemUnmap = dl_sym(api.hcu, "cuMemUnmap"); *(void**)&api.cuMemSetAccess = dl_sym(api.hcu, "cuMemSetAccess");
    *(void**)&api.cuMemGetAllocationGranularity = dl_sym(api.hcu, "cuMemGetAllocationGranularity"); *(void**)&api.cuCtxGetDevice = dl_sym(api.hcu, "cuCtxGetDevice"); *(void**)&api.cuCtxSynchronize = dl_sym(api.hcu, "cuCtxSynchronize");
    *(void**)&api.cuOccupancyMaxActiveBlocksPerMultiprocessor = dl_sym(api.hcu, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    std::string rp = nvrtc_path && *nvrtc_path ? nvrtc_path :
#ifdef _WIN32
        "nvrtc64_120_0.dll";
#else
        "libnvrtc.so.12";
#endif
#ifdef _WIN32
    {   // NVRTC loads nvrtc-builtins64_XYZ.dll by name at compile time: preload it from the same directory
        size_t cut = rp.find_last_of("\\/");
        if (cut != std::string::npos) {
            std::string dir = rp.substr(0, cut + 1);
            WIN32_FIND_DATAA fd; HANDLE h = FindFirstFileA((dir + "nvrtc-builtins64_*.dll").c_str(), &fd);
            if (h != INVALID_HANDLE_VALUE) { dl_open((dir + fd.cFileName).c_str()); FindClose(h); }
        }
    }
#endif
    api.hrtc = dl_open(rp.c_str());
    if (!api.hrtc) { set_err("NVRTC library not found: " + rp + " (pip install nvidia-cuda-nvrtc-cu12)"); return false; }
    LOADSYM(api.hrtc, nvrtcCreateProgram, "nvrtcCreateProgram"); LOADSYM(api.hrtc, nvrtcCompileProgram, "nvrtcCompileProgram");
    LOADSYM(api.hrtc, nvrtcGetCUBINSize, "nvrtcGetCUBINSize"); LOADSYM(api.hrtc, nvrtcGetCUBIN, "nvrtcGetCUBIN");
    LOADSYM(api.hrtc, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize"); LOADSYM(api.hrtc, nvrtcGetProgramLog, "nvrtcGetProgramLog");
    LOADSYM(api.hrtc, nvrtcDestroyProgram, "nvrtcDestroyProgram"); LOADSYM(api.hrtc, nvrtcVersion, "nvrtcVersion");
    return true;
}

// Tensor Cores: every card from RTX 30 on; among the cards of architecture 7.5 the RTX 20, TITAN RTX, Quadro RTX and T4, not the GTX 16 nor the
// small professional ones (T400 to T1200), whose instructions the compiler accepts and the card does not have
static bool cuda_tensor_cores(const GpuBackend& G) {
    if (G.cc_major >= 8) return true;
    if (G.cc_major != 7 || G.cc_minor != 5) return false;
    const size_t t = G.name.find("T4");
    return G.name.find("RTX") != std::string::npos || (t != std::string::npos && (t + 2 == G.name.size() || !isdigit((unsigned char)G.name[t + 2])));
}
// FORMIC_ARCH_CHECK=75,80,89,120 (tests only): the module is also compiled for these architectures, the result of each goes to stderr.
// Shows that the kernels build for the cards that are not at hand; what is loaded is still the module of this card.
static void cuda_arch_check(GpuBackend& G, const char* what, const char* src, int nopt, const char* const* opts) {
    if (const char* d = getenv("FORMIC_KERNEL_DUMP")) {       // the source and its options in a file: a kernel can then be measured alone
        if (FILE* f = fopen((std::string(d) + "/" + what).c_str(), "wb")) { for (int i = 0; i < nopt; i++) fprintf(f, "// %s\n", opts[i]); fputs(src, f); fclose(f); }
    }
    const char* e = getenv("FORMIC_ARCH_CHECK"); if (!e || !*e) return;
    std::string s = std::string(e) + ",", cur;
    for (char ch : s) {
        if (ch != ',') { cur += ch; continue; }
        if (cur.empty()) continue;
        const std::string arch = "--gpu-architecture=sm_" + cur; std::vector<const char*> o(opts, opts + nopt);
        for (auto& x : o) if (!strncmp(x, "--gpu-architecture=", 19)) x = arch.c_str();
        void* p = nullptr; std::string log; int rc = G.api.nvrtcCreateProgram(&p, src, what, 0, nullptr, nullptr);
        if (rc == 0) { rc = G.api.nvrtcCompileProgram(p, nopt, o.data()); size_t n = 0; G.api.nvrtcGetProgramLogSize(p, &n); log.assign(n, '\0'); if (n) G.api.nvrtcGetProgramLog(p, &log[0]); G.api.nvrtcDestroyProgram(&p); }
        fprintf(stderr, "[arch %s] %s: %s\n", cur.c_str(), what, rc == 0 ? "ok" : log.substr(0, 1500).c_str()); fflush(stderr); cur.clear();
    }
}
// FORMIC_SM_LIMIT=N (measurements only): the engine runs on N multiprocessors of the card, a CUDA green context turned into the current
// context. Timings at several N give, for each kernel, the part that a larger card shortens and the part that it does not.
// The structures are those of cuda.h (CUdevResource, 144 bytes, the number of multiprocessors at byte 96).
static bool cuda_sm_limit(GpuBackend& G, CUdevice dev, int n) {
    typedef CUresult (*FGet)(CUdevice, void*, int); typedef CUresult (*FSplit)(void*, unsigned*, const void*, void*, unsigned, unsigned);
    typedef CUresult (*FDesc)(void**, void*, unsigned); typedef CUresult (*FNew)(void**, void*, CUdevice, unsigned); typedef CUresult (*FCtx)(CUcontext*, void*);
    FGet get = nullptr; FSplit split = nullptr; FDesc gen = nullptr; FNew mk = nullptr; FCtx conv = nullptr; auto h = G.api.hcu;
    *(void**)&get = dl_sym(h, "cuDeviceGetDevResource"); *(void**)&split = dl_sym(h, "cuDevSmResourceSplitByCount"); *(void**)&gen = dl_sym(h, "cuDevResourceGenerateDesc");
    *(void**)&mk = dl_sym(h, "cuGreenCtxCreate"); *(void**)&conv = dl_sym(h, "cuCtxFromGreenCtx");
    if (!get || !split || !gen || !mk || !conv) { G.err = "FORMIC_SM_LIMIT: this driver has no green contexts"; return false; }
    alignas(8) unsigned char all[512] = {}, part[512] = {}, rest[512] = {}; unsigned ng = 1; void *desc = nullptr, *gc = nullptr; int got = 0;
    if (!G.check(get(dev, all, 1), "SM resource") || !G.check(split(part, &ng, all, rest, 0, (unsigned)n), "SM split") || !G.check(gen(&desc, part, 1), "SM descriptor")
        || !G.check(mk(&gc, desc, dev, 1), "green context") || !G.check(conv(&G.ctx, gc), "green context") || !G.check(G.api.cuCtxSetCurrent(G.ctx), "context")) return false;
    memcpy(&got, part + 96, 4); G.sms = got > 0 ? got : n; return true;
}
static bool cuda_init(GpuBackend& G, const char* nvrtc_path, int device) {
    if (!cuda_load(G, nvrtc_path)) return false;
    CudaApi& a = G.api;
    if (!G.check(a.cuInit(0), "cuInit")) { set_err(G.err); return false; }
    int cnt = 0; a.cuDeviceGetCount(&cnt);
    if (device < 0 || device >= cnt) { set_err("no such CUDA device"); return false; }
    CUdevice dev; a.cuDeviceGet(&dev, device);
    char nm[256] = { 0 }; a.cuDeviceGetName(nm, 255, dev); G.name = nm;
    a.cuDeviceGetAttribute(&G.cc_major, 75, dev); a.cuDeviceGetAttribute(&G.cc_minor, 76, dev); a.cuDeviceGetAttribute(&G.sms, 16, dev);
    G.arch = G.cc_major * 10 + G.cc_minor;
    if (const char* e = getenv("FORMIC_CC_LIMIT")) if (atoi(e) >= 50 && atoi(e) < G.arch) { G.cc_major = atoi(e) / 10; G.cc_minor = atoi(e) % 10; }   // tests: the choices made on an older card (75: RTX 20), kernels of this one
    a.cuDeviceTotalMem(&G.total, dev);
    if (!G.check(a.cuDevicePrimaryCtxRetain(&G.ctx, dev), "context") || !G.check(a.cuCtxSetCurrent(G.ctx), "context")) { set_err(G.err); return false; }
    if (const char* e = getenv("FORMIC_SM_LIMIT")) if (atoi(e) > 0 && !cuda_sm_limit(G, dev, atoi(e))) { set_err(G.err); return false; }
    // compile the kernels for this exact architecture (cubin), IEEE-exact arithmetic
    void* prog = nullptr;
    // FV2_KERNEL_SRC defines bf16r used by the others; the portable math (fm_math.h) is shared with the CPU graph
    const std::string full_src = std::string("typedef unsigned int u32;\n") + FM_MATH_SRC + "\n" + FM_KSRC(FV2_KERNEL_SRC) + "\n" + FM_KSRC(FS_KERNEL_SRC) + "\n" + GRAPH_KERNEL_SRC + "\n" + GRAPH_KERNEL_SRC2 + "\n" + LP_KERNEL_SRC + "\n" + KV_PAGED_SRC;
    if (a.nvrtcCreateProgram(&prog, full_src.c_str(), "fv2.cu", 0, nullptr, nullptr) != 0) { set_err("nvrtcCreateProgram failed"); return false; }
    std::string arch = "--gpu-architecture=sm_" + std::to_string(G.arch);
    std::vector<std::string> ov = { arch, "--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-default-device" };
    {   // f3 kernel configuration (block warps, last-coordinate tables in shared memory or through L1)
        if (const char* e = getenv("FORMIC_F3_WARPS")) G.f3_warps = std::max(1, std::min(32, atoi(e)));
        if (const char* e = getenv("FORMIC_F3_KGLOBAL")) G.f3_kglobal = std::string(e) == "1";
        G.f3_smem = G.f3_kglobal ? 2 * 4096 * 4 : F3_SMEM;
        ov.push_back("-DF3_WARPS=" + std::to_string(G.f3_warps)); ov.push_back(std::string("-DF3_KGLOBAL=") + (G.f3_kglobal ? "1" : "0"));
    }
    {   // R0 v3 n°2: Tensor-Core variant of the fk kernel (sm_80+); TC matrices then prefill through it by chunks of 8 tokens
        const char* e = getenv("FORMIC_TC");
        const std::string v = e ? e : "";
        G.use_tc = (v == "1" || v == "all") && G.cc_major >= 8; G.tc_all = v == "all";
        if (G.use_tc) ov.push_back("-DFK_TC_AVAIL=1");
    }
    if (const char* ex = getenv("FORMIC_FK_OPTS")) {           // kernel variants for measurements, e.g. "-DFK_PF=0 -DFK_VT8=1"
        std::string s = ex, cur; for (char ch : s + " ") { if (ch == ' ') { if (!cur.empty()) ov.push_back(cur); cur.clear(); } else cur += ch; }
    }
    std::vector<const char*> opts; for (auto& o : ov) opts.push_back(o.c_str());
    cuda_arch_check(G, "fv2.cu", full_src.c_str(), (int)opts.size(), opts.data());
    int rc = a.nvrtcCompileProgram(prog, (int)opts.size(), opts.data());
    size_t ls = 0; a.nvrtcGetProgramLogSize(prog, &ls); std::string log(ls, '\0'); if (ls) a.nvrtcGetProgramLog(prog, &log[0]);
    if (rc != 0) { a.nvrtcDestroyProgram(&prog); set_err("NVRTC compilation failed: " + log); return false; }
    size_t cs = 0; a.nvrtcGetCUBINSize(prog, &cs); std::vector<char> cubin(cs); a.nvrtcGetCUBIN(prog, cubin.data());
    a.nvrtcDestroyProgram(&prog);
    if (!G.check(a.cuModuleLoadData(&G.mod, cubin.data()), "module load")) { set_err(G.err); return false; }
    for (int t = 1; t <= 8; t++) {
        std::string fname = "fv2_gemv_t" + std::to_string(t);
        if (!G.check(a.cuModuleGetFunction(&G.fn[t], G.mod, fname.c_str()), "get function")) { set_err(G.err); return false; }
        if (!G.check(a.cuModuleGetFunction(&G.fk[0][t], G.mod, ("fk_t" + std::to_string(t)).c_str()), "get function") ||
            !G.check(a.cuModuleGetFunction(&G.fk[1][t], G.mod, ("fk_e" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
        if (G.use_tc && (!G.check(a.cuModuleGetFunction(&G.fkc[0][t], G.mod, ("fk_ct" + std::to_string(t)).c_str()), "get function") ||
                         !G.check(a.cuModuleGetFunction(&G.fkc[1][t], G.mod, ("fk_ce" + std::to_string(t)).c_str()), "get function"))) { set_err(G.err); return false; }
        if (!G.check(a.cuModuleGetFunction(&G.fx[0][t], G.mod, ("fx_t" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
        if (G.use_tc && !G.check(a.cuModuleGetFunction(&G.fx[1][t], G.mod, ("fx_ct" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
        if (!G.check(a.cuModuleGetFunction(&G.fx8[t], G.mod, ("fx8_t" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
    }
    if (!G.check(a.cuModuleGetFunction(&G.fk_red, G.mod, "fk_reduce"), "get function")) { set_err(G.err); return false; }
    if (!G.check(a.cuModuleGetFunction(&G.fxp[0], G.mod, "fxp_t"), "get function")
        || (G.use_tc && !G.check(a.cuModuleGetFunction(&G.fxp[1], G.mod, "fxp_ct"), "get function"))) { set_err(G.err); return false; }
    { const char* e = getenv("FORMIC_FXP"); G.use_fxp = e && std::string(e) == "1"; }        // A9: opt-in until measured faster
    for (int t = 1; t <= 16; t++) {                                                           // session 7: fy kernels
        if (!G.check(a.cuModuleGetFunction(&G.fy[0][t], G.mod, ("fy_t" + std::to_string(t)).c_str()), "get function")
            || (G.use_tc && !G.check(a.cuModuleGetFunction(&G.fy[1][t], G.mod, ("fy_ct" + std::to_string(t)).c_str()), "get function"))) { set_err(G.err); return false; }
    }
    {
        auto on = [](const char* n) { const char* e = getenv(n); return e && std::string(e) == "1"; };
        G.use_fy = on("FORMIC_FY"); G.fuse = on("FORMIC_FUSE"); G.commit_batch = on("FORMIC_COMMIT_BATCH");
        G.use_fw = on("FORMIC_FW"); G.fixed_grid = on("FORMIC_PRECAPTURE"); G.commit_async = on("FORMIC_COMMIT_ASYNC");
        G.mtp_graph = on("FORMIC_MTP_GRAPH"); G.prune = on("FORMIC_PRUNE"); G.fw_tc8 = on("FORMIC_FW_TC8");
        if (const char* e = getenv("FORMIC_PRUNE_MIN")) G.prune_min = std::max(1, atoi(e));
    }
    {   // session 8: fw / fw8 kernels and their occupancy (blocks of 256 threads per SM), pruned-head kernels
        auto occ = [&](CUfunction f) -> int {
            int nb = 0;
            if (a.cuOccupancyMaxActiveBlocksPerMultiprocessor && a.cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, 256, 0) == 0 && nb > 0) return nb;
            int regs = 64; a.cuFuncGetAttribute(&regs, 4, f);            // fallback: register file of sm_8x (64 K registers, 1536 threads)
            const int per_block = ((std::max(regs, 1) + 7) / 8) * 8 * 256;
            return std::max(1, std::min(6, 65536 / per_block));
        };
        for (int t = 1; t <= 16; t++) {
            if (t <= 8) {
                if (!G.check(a.cuModuleGetFunction(&G.fw[0][t], G.mod, ("fw_t" + std::to_string(t)).c_str()), "get function")
                    || !G.check(a.cuModuleGetFunction(&G.fw8[t], G.mod, ("fw8_t" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
                G.fw_occ[0][t] = occ(G.fw[0][t]); G.fw8_occ[t] = occ(G.fw8[t]);
                if (!G.check(a.cuModuleGetFunction(&G.fs[t], G.mod, ("fs_t" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
                G.fs_occ[t] = occ(G.fs[t]);
            }
            if (G.use_tc) {
                if (!G.check(a.cuModuleGetFunction(&G.fw[1][t], G.mod, ("fw_ct" + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
                G.fw_occ[1][t] = occ(G.fw[1][t]);
            }
        }
        if (!G.check(a.cuModuleGetFunction(&G.g_rownorm, G.mod, "g_rownorm"), "get function") || !G.check(a.cuModuleGetFunction(&G.g_prune_cand, G.mod, "g_prune_cand"), "get function")
            || !G.check(a.cuModuleGetFunction(&G.g_exact_rows, G.mod, "g_exact_rows"), "get function")) { set_err(G.err); return false; }
    }
    if (!G.check(a.cuModuleGetFunction(&G.fkp[0], G.mod, "fkp_t"), "get function") || !G.check(a.cuModuleGetFunction(&G.fkp[1], G.mod, "fkp_e"), "get function")) { set_err(G.err); return false; }
    { const char* e = getenv("FORMIC_FKP"); G.use_fkp = !(e && std::string(e) == "0"); }   // FFMA matrices only (TC: chunks of 8)    { const char* e = getenv("FORMIC_F3"); G.use_f3 = !(e && std::string(e) == "0"); }
    for (int t = 1; t <= 8; t++)
        for (int e = 0; e < 2; e++) {
            if (!G.check(a.cuModuleGetFunction(&G.f3[e][t], G.mod, ((e ? "f3_e" : "f3_t") + std::to_string(t)).c_str()), "get function")) { set_err(G.err); return false; }
            a.cuFuncSetAttribute(G.f3[e][t], 8 /* MAX_DYNAMIC_SHARED_SIZE_BYTES */, G.f3_smem);
        }
    {
        struct { CUfunction* f; const char* n; } gf[] = { { &G.g_add_norm, "g_add_norm" }, { &G.g_add, "g_add" }, { &G.g_swiglu, "g_swiglu" },
            { &G.g_gdn_conv, "g_gdn_conv" }, { &G.g_gdn_rec, "g_gdn_rec" }, { &G.g_attn_prep, "g_attn_prep" }, { &G.g_attn_scores, "g_attn_scores" },
            { &G.g_attn_out, "g_attn_out" }, { &G.g_dh_gemv, "g_dh_gemv" }, { &G.g_rows_gather, "g_rows_gather" }, { &G.g_select, "g_select" },
            { &G.g_gdn_conv_b, "g_gdn_conv_b" }, { &G.g_gdn_rec_b, "g_gdn_rec_b" }, { &G.g_red_swiglu, "g_red_swiglu" },
            { &G.g_red_add_norm, "g_red_add_norm" }, { &G.g_red_add, "g_red_add" }, { &G.g_lp, "fm_lp_rows" },
            { &G.g_attn_prep_pg, "g_attn_prep_pg" }, { &G.g_attn_scores_pg, "g_attn_scores_pg" }, { &G.g_attn_out_pg, "g_attn_out_pg" }, { &G.g_rows_gather_pg, "g_rows_gather_pg" } };
        for (auto& e : gf) if (!G.check(a.cuModuleGetFunction(e.f, G.mod, e.n), "get function")) { set_err(G.err + " " + e.n); return false; }
    }
    { const char* kv = getenv("FORMIC_GPU_KERNEL"); G.use_fk = !(kv && std::string(kv) == "v2"); }
    {   // A2: CUDA graphs (mode gpu, single-chunk passes); FORMIC_CUDA_GRAPH=0 keeps direct launches
        G.graphs_avail = a.cuStreamBeginCapture && a.cuStreamEndCapture && a.cuGraphInstantiateWithFlags && a.cuGraphLaunch && a.cuGraphExecDestroy && a.cuGraphDestroy;
        const char* e = getenv("FORMIC_CUDA_GRAPH"); G.graphs_on = G.graphs_avail && !(e && std::string(e) == "0");
    }
    if (!G.check(a.cuStreamCreate(&G.s_comp, 1), "stream") || !G.check(a.cuStreamCreate(&G.s_copy, 1), "stream")
        || !G.check(a.cuStreamCreate(&G.s_side, 1), "stream")) { set_err(G.err); return false; }
    for (int i = 0; i < 2; i++) { a.cuEventCreate(&G.ev_copied[i], 2); a.cuEventCreate(&G.ev_done[i], 2); }   // 2 = disable timing
    a.cuEventCreate(&G.ev_main, 2); a.cuEventCreate(&G.ev_side, 2);                                          // session 8: async commit
    a.cuEventCreate(&G.ev_k0, 0); a.cuEventCreate(&G.ev_k1, 0);                                              // timing events (profiling)
    if (!G.check(a.cuMemAlloc(&G.dErr, 64), "alloc") || !G.check(a.cuMemsetD32(G.dErr, 0, 16), "memset")) { set_err(G.err); return false; }
    G.ready = true;
    return true;
}

// R0 v3 n°2: which matrices use the Tensor-Core fk variant (fixed per matrix)
static bool gpu_tc_for(const GpuBackend& G, const std::string& name) {
    return G.use_tc && (G.tc_all || (name != "lm_head" && name.rfind("mtp.", 0) != 0));
}

static bool gpu_ensure(GpuBackend& G, CUdeviceptr& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (G.capturing || fm_tl_capturing) { G.err = "buffer growth during a CUDA graph capture"; return false; }
    if (p) G.api.cuMemFree(p);
    p = 0; cap = 0; G.graph_epoch++;               // captured graphs hold the old address
    size_t want = std::max(need, (size_t)1 << 20);
    if (!G.check(G.api.cuMemAlloc(&p, want), "activation buffer")) return false;
    cap = want; return true;
}

// upload the per-matrix constant data (tables, half steps, group offsets) and a resident prefix of `groups` groups
static bool gpu_upload_matrix_f3(GpuBackend& G, FVGpu& D, const FE8& M, uint32_t rows);
// VRAM of a matrix: its own allocations, or (arena set by the caller) consecutive places of one block already allocated: thousands of
// small allocations are slow and waste memory under WDDM. A matrix placed in an arena is never freed by itself (D.arena).
struct GpuArena { CUdeviceptr at = 0, end = 0; };
static thread_local GpuArena* g_arena = nullptr;
static int gpu_dalloc(CudaApi& a, CUdeviceptr* p, size_t bytes) {
    if (!g_arena) return a.cuMemAlloc(p, bytes);
    const size_t b = (bytes + 255) & ~(size_t)255; if (g_arena->at + b > g_arena->end) return 2;      // CUDA_ERROR_OUT_OF_MEMORY
    *p = g_arena->at; g_arena->at += b; return 0;
}
static bool gpu_upload_matrix(GpuBackend& G, FVGpu& D, const FE8& M, uint32_t groups) {
    if (G.use_f3 && M.fv3) return gpu_upload_matrix_f3(G, D, M, groups * 8);
    const FV& F = *M.fv; CudaApi& a = G.api;
    const uint32_t ng = M.m / 8;
    std::vector<uint8_t> sym((size_t)7 * 4096); std::vector<uint32_t> fc((size_t)7 * 256, 0);
    for (int t = 0; t < 7; t++)
        for (int s = 0; s < 4096; s++) {
            uint32_t e = F.slot[(size_t)t * 4096 + s]; uint32_t sy = e & 255, f = (e >> 8) & 4095, k = e >> 20;
            sym[(size_t)t * 4096 + s] = (uint8_t)sy; fc[(size_t)t * 256 + sy] = f | ((uint32_t)(s - k) << 16);   // cum = slot - bias
        }
    bool ok = G.check(gpu_dalloc(a, &D.hs, (size_t)M.m * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.hs, M.half_step.data(), (size_t)M.m * 4), "copy")
           && G.check(gpu_dalloc(a, &D.grpoff, ((size_t)ng + 1) * 8), "alloc") && G.check(a.cuMemcpyHtoD(D.grpoff, F.grpoff, ((size_t)ng + 1) * 8), "copy");
    if (ok && !G.use_fk)                     // R0 v2 kernel tables
        ok = G.check(gpu_dalloc(a, &D.sym, sym.size()), "alloc") && G.check(a.cuMemcpyHtoD(D.sym, sym.data(), sym.size()), "copy")
          && G.check(gpu_dalloc(a, &D.fc, fc.size() * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.fc, fc.data(), fc.size() * 4), "copy");
    if (!ok) return false;
    D.resident_bytes = (size_t)M.m * 4 + ((size_t)ng + 1) * 8 + (G.use_fk ? 0 : sym.size() + fc.size() * 4);
    if (G.use_fk) {   // "fk" tables: coordinate tables 1, 2 as packed entries; last-coordinate tables 3..6 as symbol bytes + f | cum << 16;
        // table 0 (coset) as cumulative boundaries
        std::vector<uint32_t> vt((size_t)2 * 4096); std::vector<uint8_t> ks((size_t)4 * 4096); std::vector<uint32_t> kf((size_t)4 * 256, 0);
        for (int s = 0; s < 4096; s++) { vt[s] = F.slot[4096 + s]; vt[4096 + s] = F.slot[2 * 4096 + s]; }
        for (int t = 0; t < 4; t++) for (int s = 0; s < 4096; s++) ks[(size_t)t * 4096 + s] = (uint8_t)(F.slot[(size_t)(3 + t) * 4096 + s] & 255);
        for (int t = 0; t < 4; t++) for (int s = 0; s < 4096; s++) { uint32_t e = F.slot[(size_t)(3 + t) * 4096 + s]; kf[(size_t)t * 256 + (e & 255)] = ((e >> 8) & 4095) | ((uint32_t)(s - (e >> 20)) << 16); }
        uint32_t f3[3] = { 0, 0, 0 }, c3[3] = { 0, 0, 0 };
        for (int s = 0; s < 4096; s++) { uint32_t e = F.slot[s], sy = e & 255; if (sy < 3) { f3[sy] = (e >> 8) & 4095; c3[sy] = s - (e >> 20); } }
        (void)c3;
        D.c_f0 = f3[0]; D.c_f1 = f3[1]; D.c_f2 = f3[2]; D.c_cum1 = f3[0]; D.c_cum2 = f3[0] + f3[1];   // symbols 0, 1, 2 in order
        ok = G.check(gpu_dalloc(a, &D.vtab, vt.size() * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.vtab, vt.data(), vt.size() * 4), "copy")
          && G.check(gpu_dalloc(a, &D.ksym, ks.size()), "alloc") && G.check(a.cuMemcpyHtoD(D.ksym, ks.data(), ks.size()), "copy")
          && G.check(gpu_dalloc(a, &D.kfc, kf.size() * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.kfc, kf.data(), kf.size() * 4), "copy");
        if (!ok) return false;
        D.resident_bytes += vt.size() * 4 + ks.size() + kf.size() * 4;
        if (F.nseg > 1 && !F.res.empty()) {
            if (!G.check(gpu_dalloc(a, &D.res, F.res.size() * 4), "alloc") || !G.check(a.cuMemcpyHtoD(D.res, F.res.data(), F.res.size() * 4), "copy")) return false;
            D.index_bytes = F.res.size() * 4; D.resident_bytes += D.index_bytes;
        }
    }
    groups = std::min(groups, ng);
    if (groups) {
        size_t bytes = F.grpoff[groups];
        if (!G.check(gpu_dalloc(a, &D.data, bytes + 64), "weights alloc (VRAM)")) return false;
        if (!G.check(a.cuMemcpyHtoD(D.data, F.data, bytes), "weights upload")) return false;
        D.resident_bytes += bytes;
    }
    D.gpu_groups = groups;
    return true;
}

static void gpu_free_matrix(GpuBackend& G, FVGpu& D) {
    CudaApi& a = G.api;
    if (D.arena) { D = FVGpu(); return; }
    for (CUdeviceptr* p : { &D.data, &D.sym, &D.fc, &D.hs, &D.grpoff, &D.vtab, &D.ksym, &D.kfc, &D.res, &D.f3data, &D.f3rowoff, &D.f3vt, &D.f3ks, &D.f3kf, &D.fxdata, &D.fxexc, &D.fxexcb }) { if (*p) a.cuMemFree(*p); *p = 0; }
    D.f3 = false; D.fx = false; D.fx8 = false; D.fx3 = false;
    if (D.pinned) { a.cuMemFreeHost(D.pinned); D.pinned = nullptr; D.pinned_bytes = 0; }
}

// "fk" job of matrix M over groups [g0, g0 + ng) whose bytes start at device address data
static FKJobHost fkjob(const FVGpu& D, const FE8& M, CUdeviceptr data, uint32_t g0, uint32_t ng, CUdeviceptr X, int ldx, CUdeviceptr Y, int ldy) {
    FKJobHost h{}; const FV& F = *M.fv;
    h.data = data; h.grpoff = D.grpoff; h.base = F.grpoff[g0]; h.vtab = D.vtab; h.ksym = D.ksym; h.kfc = D.kfc; h.hs = D.hs;
    for (int t = 0; t < 8; t++) { h.lo[t] = F.lo[t]; h.esc[t] = F.esc[t]; }
    h.c_cum1 = D.c_cum1; h.c_cum2 = D.c_cum2; h.c_f0 = D.c_f0; h.c_f1 = D.c_f1; h.c_f2 = D.c_f2;
    h.n = (int32_t)M.n; h.m = (int32_t)M.m; h.ldx = ldx; h.ldy = ldy; h.X = X; h.Y = Y;
    h.g0 = (int32_t)g0; h.ng = (int32_t)ng;
    const bool seg = F.nseg > 1 && D.res;
    h.nseg = seg ? (int32_t)F.nseg : 1; h.sbk = seg ? (int32_t)F.seg_blocks : (int32_t)(M.n / 8); h.res = seg ? D.res : 0;
    h.stride = (int32_t)F.res_stride;
    return h;
}
// launch a list of fk jobs (same T; same ESC flag) as one kernel (+ the ordered segment reduction if needed).
// Blocks of 8 warps; every block belongs to one job; each warp processes `upw` units (tile x segment).
static bool gpu_launch_fk(GpuBackend& G, std::vector<FKJobHost>& jobs, int T, bool esc, bool tc) {
    for (size_t j0 = 0; j0 < jobs.size(); j0 += 6) {
        FKLaunchHost L{}; L.njobs = (int32_t)std::min<size_t>(6, jobs.size() - j0);
        uint64_t units_total = 0;
        for (int k = 0; k < L.njobs; k++) { FKJobHost& h = jobs[j0 + k]; h.nunits = ((h.ng + 3) / 4) * h.nseg; units_total += h.nunits; }
        // units per warp: aim at ~4 resident blocks of 8 warps per SM over the whole launch (persistent-like, tables loaded once per block)
        const uint64_t target_blocks = (uint64_t)std::max(1, G.sms) * 4;
        int upw = (int)std::max<uint64_t>(1, units_total / (target_blocks * 8));
        size_t pneed = 0; int blocks = 0;
        for (int k = 0; k < L.njobs; k++) {
            FKJobHost& h = jobs[j0 + k]; h.upw = upw; h.block0 = blocks;
            blocks += (h.nunits + 8 * upw - 1) / (8 * upw);
            if (h.nseg > 1) pneed += (size_t)h.nseg * T * h.m;
            L.job[k] = h;
        }
        if (pneed) {
            if (!gpu_ensure(G, G.dP, G.capP, pneed * 4)) return false;
            size_t o = 0;
            for (int k = 0; k < L.njobs; k++) if (L.job[k].nseg > 1) { L.job[k].P = G.dP + o * 4; o += (size_t)L.job[k].nseg * T * L.job[k].m; }
        }
        if (!blocks) continue;
        void* args[] = { &L, &G.dErr };
        if (!G.check(G.launch((tc ? G.fkc : G.fk)[esc ? 1 : 0][T], blocks, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "fk launch")) return false;
        G.n_launch++;
        if (pneed) {
            int TT = T; void* ra[] = { &L, &TT };
            if (!G.check(G.launch(G.fk_red, std::max(1, G.sms * 2), (unsigned)L.njobs, 1, 256, 1, 1, 0, FM_SCOMP(G), ra), "reduce launch")) return false;
            G.n_launch++;
        }
    }
    return true;
}

// prefill kernel: 8 < T <= 64 tokens, each unit (32 rows x segment) decoded once; blocks of 9 warps (1 producer + 8 consumers)
static bool gpu_launch_fkp(GpuBackend& G, std::vector<FKJobHost>& jobs, int T, bool esc) {
    for (size_t j0 = 0; j0 < jobs.size(); j0 += 6) {
        FKLaunchHost L{}; L.njobs = (int32_t)std::min<size_t>(6, jobs.size() - j0);
        uint64_t units_total = 0;
        for (int k = 0; k < L.njobs; k++) { FKJobHost& h = jobs[j0 + k]; h.nunits = ((h.ng + 3) / 4) * h.nseg; units_total += h.nunits; }
        const uint64_t target_blocks = (uint64_t)std::max(1, G.sms) * 3 * 4;
        int upw = (int)std::max<uint64_t>(1, units_total / target_blocks);
        size_t pneed = 0; int blocks = 0;
        for (int k = 0; k < L.njobs; k++) {
            FKJobHost& h = jobs[j0 + k]; h.upw = upw; h.block0 = blocks;
            blocks += (h.nunits + upw - 1) / upw;
            if (h.nseg > 1) pneed += (size_t)h.nseg * T * h.m;
            L.job[k] = h;
        }
        if (pneed) {
            if (!gpu_ensure(G, G.dP, G.capP, pneed * 4)) return false;
            size_t o = 0;
            for (int k = 0; k < L.njobs; k++) if (L.job[k].nseg > 1) { L.job[k].P = G.dP + o * 4; o += (size_t)L.job[k].nseg * T * L.job[k].m; }
        }
        if (!blocks) continue;
        int TT = T; void* args[] = { &L, &TT, &G.dErr };
        if (!G.check(G.launch(G.fkp[esc ? 1 : 0], blocks, 1, 1, 288, 1, 1, 0, FM_SCOMP(G), args), "fkp launch")) return false;
        G.n_launch++;
        if (pneed) {
            void* ra[] = { &L, &TT };
            if (!G.check(G.launch(G.fk_red, std::max(1, G.sms * 2), (unsigned)L.njobs, 1, 256, 1, 1, 0, FM_SCOMP(G), ra), "reduce launch")) return false;
            G.n_launch++;
        }
    }
    return true;
}
// T <= 8: one fk launch; 8 < T: the prefill kernel per chunk of <= 64 tokens (FORMIC_FKP=0: chunks of 8 through the fk
// kernel, weights re-decoded per chunk). All paths keep the per-token T = 1 accumulation order.
static bool gpu_run_fk(GpuBackend& G, const std::vector<FKJobHost>& jobs, int T, bool esc, bool tc = false) {
    if (T > 8 && G.use_fkp && !tc) {
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int tt = std::min(64, T - t0);
            std::vector<FKJobHost> v(jobs);
            for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
            if (!(tt <= 8 ? gpu_launch_fk(G, v, tt, esc, false) : gpu_launch_fkp(G, v, tt, esc))) return false;
        }
        return true;
    }
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tt = std::min(8, T - t0);
        std::vector<FKJobHost> v(jobs);
        for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
        if (!gpu_launch_fk(G, v, tt, esc, tc)) return false;
    }
    return true;
}

// ---- F1X4 (kernel fx): whole matrix resident in fixed width; same units (tile of 32 rows x segment) and order as fk
static FXJobHost fxjob(const FVGpu& D, const FE8& M, CUdeviceptr X, int ldx, CUdeviceptr Y, int ldy) {
    FXJobHost h{};
    h.data = D.fxdata; h.exc = D.fxexc; h.excb = D.fxexcb; h.hs = D.hs; h.X = X; h.Y = Y;
    h.n = (int32_t)M.n; h.m = (int32_t)M.m; h.ldx = ldx; h.ldy = ldy; h.nseg = D.fx_nseg; h.sbk = D.fx_sbk; h.npairs = D.fx_npairs;
    if (D.fx3) { h.pad0 = 3; h.pad1 = D.fx3_rec0; return h; }          // F3 (fx3.inc): kernels of ink_f3.inc only
    h.pad0 = D.fx8 ? 1 : 0;                       // A8: FX8 job (kernel fx8); gpu_run_fx splits the list
    if (D.fx4s) { h.pad0 = 4; h.pad1 = D.fx3_rec0; }
    return h;
}
// prefill: 9 <= T <= 64 tokens per launch, kernel fxp (per-token operations of fx; partials [seg][T][m] -> fk_reduce)
static bool gpu_launch_fxp(GpuBackend& G, std::vector<FXJobHost>& jobs, int T, bool tc) {
    for (size_t j0 = 0; j0 < jobs.size(); j0 += 6) {
        FXLaunchHost L{}; L.njobs = (int32_t)std::min<size_t>(6, jobs.size() - j0);
        uint64_t units_total = 0; const int ng8 = (T + 7) / 8;
        for (int k = 0; k < L.njobs; k++) { FXJobHost& h = jobs[j0 + k]; h.nunits = ((h.m + 31) / 32) * h.nseg * ng8; units_total += h.nunits; }
        const uint64_t target_blocks = (uint64_t)std::max(1, G.sms) * 4;
        const int upw = (int)std::max<uint64_t>(1, units_total / (target_blocks * 8));
        size_t pneed = 0; int blocks = 0;
        for (int k = 0; k < L.njobs; k++) {
            FXJobHost& h = jobs[j0 + k]; h.upw = upw; h.block0 = blocks;
            blocks += (h.nunits + 8 * upw - 1) / (8 * upw);
            if (h.nseg > 1) pneed += (size_t)h.nseg * T * h.m;
            L.job[k] = h;
        }
        FKLaunchHost R{}; R.njobs = L.njobs;
        if (pneed) {
            if (!gpu_ensure(G, G.dP, G.capP, pneed * 4)) return false;
            size_t o = 0;
            for (int k = 0; k < L.njobs; k++) {
                FXJobHost& h = L.job[k];
                if (h.nseg > 1) { h.P = G.dP + o * 4; o += (size_t)h.nseg * T * h.m; }
                FKJobHost& r = R.job[k]; r.P = h.P; r.Y = h.Y; r.m = h.m; r.ldy = h.ldy; r.nseg = h.nseg; r.g0 = 0; r.ng = h.m / 8;
            }
        }
        if (!blocks) continue;
        int TT = T; void* args[] = { &L, &TT };
        if (!G.check(G.launch(G.fxp[tc ? 1 : 0], blocks, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "fxp launch")) return false;
        G.n_launch++;
        if (pneed) {
            void* ra[] = { &R, &TT };
            if (!G.check(G.launch(G.fk_red, std::max(1, G.sms * 2), (unsigned)R.njobs, 1, 256, 1, 1, 0, FM_SCOMP(G), ra), "reduce launch")) return false;
            G.n_launch++;
        }
    }
    return true;
}
// fw: true = session 8 kernels fw / fw8 (grid-stride over the units, grid = occupancy x SMs)
static bool gpu_launch_fx(GpuBackend& G, std::vector<FXJobHost>& jobs, int T, bool tc, bool w8 = false, bool fy = false, bool fw = false, bool fs = false) {
    for (size_t j0 = 0; j0 < jobs.size(); j0 += 6) {
        FXLaunchHost L{}; L.njobs = (int32_t)std::min<size_t>(6, jobs.size() - j0);
        uint64_t units_total = 0;
        for (int k = 0; k < L.njobs; k++) { FXJobHost& h = jobs[j0 + k]; h.nunits = ((h.m + 31) / 32) * h.nseg; units_total += h.nunits; }
        // session 8 (audit): blocks of 8 warps per SM in the grid (default 4; FORMIC_FX_BPS for measurements). The grid only
        // decides which warp processes which (tile, segment) unit: every unit computes the same values in the same order.
        static const int bps = [] { const char* e = getenv("FORMIC_FX_BPS"); const int v = e ? atoi(e) : 4; return v >= 1 && v <= 16 ? v : 4; }();
        const uint64_t target_blocks = (uint64_t)std::max(1, G.sms) * bps;
        const int upw = (int)std::max<uint64_t>(1, units_total / (target_blocks * 8));
        size_t pneed = 0; int blocks = 0;
        for (int k = 0; k < L.njobs; k++) {
            FXJobHost& h = jobs[j0 + k]; h.upw = upw; h.block0 = blocks;
            blocks += (h.nunits + 8 * upw - 1) / (8 * upw);
            if (h.nseg > 1) pneed += (size_t)h.nseg * T * h.m;
            L.job[k] = h;
        }
        if (fw) {                                     // session 8: every warp of an occupancy-sized grid strides over the units
            const int occ = fs ? G.fs_occ[T] : w8 ? G.fw8_occ[T] : G.fw_occ[tc ? 1 : 0][T];
            blocks = (int)std::min<uint64_t>((uint64_t)std::max(1, G.sms) * std::max(1, occ), (units_total + 7) / 8);
            for (int k = 0; k < L.njobs; k++) { L.job[k].upw = 1; L.job[k].block0 = 0; }
        }
        FKLaunchHost R{}; R.njobs = L.njobs;          // the ordered segment reduction reuses fk_reduce
        if (pneed) {
            if (!gpu_ensure(G, G.dP, G.capP, pneed * 4)) return false;
            size_t o = 0;
            for (int k = 0; k < L.njobs; k++) {
                FXJobHost& h = L.job[k];
                if (h.nseg > 1) { h.P = G.dP + o * 4; o += (size_t)h.nseg * T * h.m; }
                FKJobHost& r = R.job[k]; r.P = h.P; r.Y = h.Y; r.m = h.m; r.ldy = h.ldy; r.nseg = h.nseg; r.g0 = 0; r.ng = h.m / 8;
            }
        }
        if (G.defer)                                  // session 7: the consumer kernel reduces (same order as fk_reduce)
            for (int k = 0; k < L.njobs; k++) { const FXJobHost& h = L.job[k]; G.defer->push_back(RedInHost{ h.nseg > 1 ? h.P : 0ull, h.Y, h.nseg, h.m, h.ldy, T }); }
        if (!blocks) continue;
        void* args[] = { &L };
        CUfunction f = fs ? G.fs[T] : fw ? (w8 ? G.fw8[T] : G.fw[tc ? 1 : 0][T]) : fy ? G.fy[tc ? 1 : 0][T] : (w8 ? G.fx8[T] : G.fx[tc ? 1 : 0][T]);
        if (!G.check(G.launch(f, blocks, 1, 1, 256, 1, 1, 0, FM_SCOMP(G), args), "fx launch")) return false;
        G.n_launch++;
        if (pneed && !G.defer) {
            int TT = T; void* ra[] = { &R, &TT };
            if (!G.check(G.launch(G.fk_red, std::max(1, G.sms * 2), (unsigned)R.njobs, 1, 256, 1, 1, 0, FM_SCOMP(G), ra), "reduce launch")) return false;
            G.n_launch++;
        }
    }
    return true;
}
// session 7: tokens per fy launch (Tensor Cores: 16 = two mma per block; FFMA: 8, see tools/bench_s7.py)
static int fy_chunk(bool tc) { static const int f = [] { const char* e = getenv("FORMIC_FY_FFMA16"); return e && std::string(e) == "1" ? 16 : 8; }(); return tc ? 16 : f; }
// tokens per F1X4 launch with the kernel family in use (fw: 16 with Tensor Cores, 8 in FFMA; fy: fy_chunk; fx: 8)
static bool fw_ok(const GpuBackend& G, bool tc) { return G.use_fw && G.fw[tc ? 1 : 0][1]; }
static int fx_chunk(const GpuBackend& G, bool tc) { return fw_ok(G, tc) ? (tc ? 16 : 8) : (G.use_fy ? fy_chunk(tc) : 8); }
static bool gpu_run_fx(GpuBackend& G, const std::vector<FXJobHost>& jobs, int T, bool tc) {
    {   // F4S jobs: their own kernel, 8 tokens per launch
        std::vector<FXJobHost> js, jr; for (auto& h : jobs) (h.pad0 == 4 ? js : jr).push_back(h);
        if (!js.empty()) {
            for (int t0 = 0; t0 < T; t0 += 8) {
                std::vector<FXJobHost> v(js); for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
                if (!gpu_launch_fx(G, v, std::min(8, T - t0), false, false, false, true, true)) return false;
            }
            return jr.empty() ? true : gpu_run_fx(G, jr, T, tc);
        }
    }
    bool any8 = false, any4 = false;
    for (auto& h : jobs) { if (h.pad0) any8 = true; else any4 = true; }
    if (any8 && any4) {                                  // A8: FX8 and F1X4 jobs go to their own kernels
        std::vector<FXJobHost> j4, j8;
        for (auto& h : jobs) (h.pad0 ? j8 : j4).push_back(h);
        return gpu_run_fx(G, j4, T, tc) && gpu_run_fx(G, j8, T, tc);
    }
    if (any8 && tc) { G.err = "FX8 matrices have no Tensor-Core variant"; return false; }
    {   // session 8 (option 2): fw / fw8 (whole pairs, read-ahead, occupancy grid); a long prefill keeps fxp if enabled.
        // Measured on the RTX 2050 (tools/bench_s8.py): fw wins at T = 1 and 9..16 (TC), and in FFMA; Tensor Cores at
        // T = 2..8 are at parity with fx (78 registers -> 3 blocks per SM; a register cap spills) and FX8 at T = 1 is
        // slower: those keep fx / fx8 unless FORMIC_FW_TC8=1 (for a measurement on the target card).
        const int ck = any8 ? 8 : (tc ? 16 : 8);
        const bool skip = (any8 && T == 1) || (tc && T >= 2 && T <= 8 && !G.fw_tc8);
        if (fw_ok(G, tc) && G.fw8[1] && !skip && (T <= ck || !G.use_fxp || any8)) {
            for (int t0 = 0; t0 < T; t0 += ck) {
                const int tt = std::min(ck, T - t0);
                std::vector<FXJobHost> v(jobs);
                for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
                if (!gpu_launch_fx(G, v, tt, tc, any8, false, true)) return false;
            }
            return true;
        }
    }
    if (G.use_fy && !any8 && G.fy[tc ? 1 : 0][1]) {   // session 7: fy, up to 16 tokens per decode of the weights
        const int ck = fy_chunk(tc);                  // FFMA: 8 (measured slower at 16 on the RTX 2050: register pressure)
        for (int t0 = 0; t0 < T; t0 += ck) {
            const int tt = std::min(ck, T - t0);
            std::vector<FXJobHost> v(jobs);
            for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
            if (!gpu_launch_fx(G, v, tt, tc, false, true)) return false;
        }
        return true;
    }
    if (T > 8 && G.use_fxp && !any8 && G.fxp[tc ? 1 : 0]) {      // A9: prefill by chunks of <= 64 tokens, one weight read each
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int tt = std::min(64, T - t0);
            std::vector<FXJobHost> v(jobs);
            for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
            if (!(tt <= 8 ? gpu_launch_fx(G, v, tt, tc) : gpu_launch_fxp(G, v, tt, tc))) return false;
        }
        return true;
    }
    for (int t0 = 0; t0 < T; t0 += 8) {                 // T <= 8 per launch, per-token order as fk (prefill: chunks of 8)
        const int tt = std::min(8, T - t0);
        std::vector<FXJobHost> v(jobs);
        for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
        if (!gpu_launch_fx(G, v, tt, tc, any8)) return false;
    }
    return true;
}

// ---- FV3 (kernel f3)
static F3JobHost f3job(const FVGpu& D, const FE8& M, CUdeviceptr data, uint32_t r0, uint32_t nr, CUdeviceptr X, int ldx, CUdeviceptr Y, int ldy) {
    F3JobHost h{}; const FV3& F = *M.fv3;
    h.data = data; h.rowoff = D.f3rowoff; h.base = F.rowoff[r0]; h.vtab = D.f3vt; h.ksym = D.f3ks; h.kfc = D.f3kf; h.hs = D.hs; h.X = X; h.Y = Y;
    for (int t = 0; t < 8; t++) { h.lo[t] = t < 7 ? F.lo[t] : 0; h.esc[t] = t < 7 ? F.esc[t] : 0; }
    h.c_f0 = D.c3[0]; h.c_f1 = D.c3[1]; h.c_f2 = D.c3[2];
    h.n = (int32_t)M.n; h.m = (int32_t)M.m; h.ldx = ldx; h.ldy = ldy; h.r0 = (int32_t)r0; h.nr = (int32_t)nr;
    return h;
}
static bool gpu_launch_f3(GpuBackend& G, std::vector<F3JobHost>& jobs, int T, bool esc) {
    for (size_t j0 = 0; j0 < jobs.size(); j0 += 6) {
        F3LaunchHost L{}; L.njobs = (int32_t)std::min<size_t>(6, jobs.size() - j0);
        uint64_t units_total = 0;
        for (int k = 0; k < L.njobs; k++) { F3JobHost& h = jobs[j0 + k]; h.nunits = (h.nr + 31) / 32; units_total += h.nunits; }
        const int W = G.f3_warps;
        const uint64_t target_blocks = (uint64_t)std::max(1, G.sms) * std::max(1, (96 * 1024) / std::max(1, G.f3_smem)) * 2;
        const int upw = (int)std::max<uint64_t>(1, units_total / (target_blocks * W));
        int blocks = 0;
        for (int k = 0; k < L.njobs; k++) { F3JobHost& h = jobs[j0 + k]; h.upw = upw; h.block0 = blocks; blocks += (h.nunits + W * upw - 1) / (W * upw); L.job[k] = h; }
        if (!blocks) continue;
        void* args[] = { &L, &G.dErr };
        if (!G.check(G.launch(G.f3[esc ? 1 : 0][T], blocks, 1, 1, 32 * W, 1, 1, (unsigned)G.f3_smem, FM_SCOMP(G), args), "f3 launch")) return false;
        G.n_launch++;
    }
    return true;
}
static bool gpu_run_f3(GpuBackend& G, const std::vector<F3JobHost>& jobs, int T, bool esc) {
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tt = std::min(8, T - t0);
        std::vector<F3JobHost> v(jobs);
        for (auto& h : v) { h.X += (unsigned long long)t0 * h.ldx * 4; h.Y += (unsigned long long)t0 * h.ldy * 4; }
        if (!gpu_launch_f3(G, v, tt, esc)) return false;
    }
    return true;
}
// mode stream, FV3: the non-resident rows of M are copied by chunks of rows through the two staging buffers and computed
static bool gpu_f3_stream(GpuBackend& G, const FVGpu& D, const FE8& M, CUdeviceptr X, int ldx, CUdeviceptr Y, int ldy, int T, int& b) {
    const FV3& F = *M.fv3; CudaApi& a = G.api; uint32_t done = D.gpu_groups * 8;
    while (done < M.m) {
        const uint64_t base = F.rowoff[done]; uint32_t r1 = done;
        while (r1 < M.m && (uint64_t)(F.rowoff[r1 + 1] - base) * 4 + 64 <= G.capStage) r1++;
        if (r1 == done) { G.err = "staging buffer smaller than one FV3 row"; return false; }
        const size_t bytes = (size_t)(F.rowoff[r1] - base) * 4 + 64;
        a.cuStreamWaitEvent(G.s_copy, G.ev_done[b], 0);
        if (!G.check(a.cuMemcpyHtoDAsync(G.dStage[b], D.stream_src((const uint8_t*)F.data, base * 4), bytes, G.s_copy), "stream upload")) return false;
        a.cuEventRecord(G.ev_copied[b], G.s_copy);
        a.cuStreamWaitEvent(FM_SCOMP(G), G.ev_copied[b], 0);
        std::vector<F3JobHost> one{ f3job(D, M, G.dStage[b], done, r1 - done, X, ldx, Y, ldy) };
        if (!gpu_run_f3(G, one, T, F.has_esc)) return false;
        a.cuEventRecord(G.ev_done[b], FM_SCOMP(G));
        G.streamed_bytes += bytes; done = r1; b ^= 1;
    }
    return true;
}
// FV3 upload: tables, row offsets, half steps and the first `rows` rows (+ 64 bytes: the decoder may read 2 words ahead)
static bool gpu_upload_matrix_f3(GpuBackend& G, FVGpu& D, const FE8& M, uint32_t rows) {
    const FV3& F = *M.fv3; CudaApi& a = G.api;
    std::vector<uint32_t> vt((size_t)2 * 4096), kf((size_t)4 * 256, 0); std::vector<uint8_t> ks((size_t)4 * 4096);
    for (int s = 0; s < 4096; s++) { vt[s] = F.dec[1][s]; vt[4096 + s] = F.dec[2][s]; }
    for (int t = 0; t < 4; t++) {
        for (int s = 0; s < 4096; s++) ks[(size_t)t * 4096 + s] = F.csym[3 + t][s];
        for (uint32_t s = 0; s < F.nsym[3 + t] && s < 256; s++) kf[(size_t)t * 256 + s] = F.freq[3 + t][s] | (F.cum[3 + t][s] << 16);
    }
    for (int s = 0; s < 3; s++) D.c3[s] = s < (int)F.nsym[0] ? F.freq[0][s] : 0;
    rows = std::min(rows, M.m);
    bool ok = G.check(a.cuMemAlloc(&D.hs, (size_t)M.m * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.hs, M.half_step.data(), (size_t)M.m * 4), "copy")
           && G.check(a.cuMemAlloc(&D.f3rowoff, ((size_t)M.m + 1) * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.f3rowoff, F.rowoff, ((size_t)M.m + 1) * 4), "copy")
           && G.check(a.cuMemAlloc(&D.f3vt, vt.size() * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.f3vt, vt.data(), vt.size() * 4), "copy")
           && G.check(a.cuMemAlloc(&D.f3kf, kf.size() * 4), "alloc") && G.check(a.cuMemcpyHtoD(D.f3kf, kf.data(), kf.size() * 4), "copy")
           && G.check(a.cuMemAlloc(&D.f3ks, ks.size()), "alloc") && G.check(a.cuMemcpyHtoD(D.f3ks, ks.data(), ks.size()), "copy");
    if (!ok) return false;
    D.resident_bytes = (size_t)M.m * 8 + 4 + vt.size() * 4 + kf.size() * 4 + ks.size();
    if (rows) {
        const size_t bytes = (size_t)F.rowoff[rows] * 4 + 64;
        if (!G.check(a.cuMemAlloc(&D.f3data, bytes), "weights alloc (VRAM)") || !G.check(a.cuMemcpyHtoD(D.f3data, F.data, bytes), "weights upload")) return false;
        D.resident_bytes += bytes;
    }
    D.gpu_groups = rows / 8; D.f3 = true;
    return true;
}

static FVDevHost fvdev(const FVGpu& D, const FE8& M, CUdeviceptr data, uint32_t g0, uint32_t ng) {
    FVDevHost h{}; const FV& F = *M.fv;
    h.data = data; h.grpoff = D.grpoff; h.base = F.grpoff[g0]; h.sym = D.sym; h.fc = D.fc; h.hs = D.hs;
    for (int t = 0; t < 8; t++) { h.lo[t] = F.lo[t]; h.esc[t] = F.esc[t]; }
    h.n = (int32_t)M.n; h.g0 = (int32_t)g0; h.ng = (int32_t)ng;
    return h;
}
static bool gpu_launch(GpuBackend& G, const FVDevHost& h, CUdeviceptr X, int ldx, int T, CUdeviceptr Y, int ldy) {
    // T > 8 (prefill): chunks of <= 8 tokens (weights re-decoded per chunk; same per-token order as T <= 8)
    for (int t0 = 0; t0 < T; t0 += 8) {
        int tt = std::min(8, T - t0);
        CUdeviceptr Xp = X + (CUdeviceptr)t0 * ldx * 4, Yp = Y + (CUdeviceptr)t0 * ldy * 4;
        FVDevHost hh = h; void* args[] = { &hh, &Xp, &ldx, &Yp, &ldy, &G.dErr };
        unsigned threads = 128, blocks = (unsigned)(((size_t)h.ng * 8 + threads - 1) / threads);
        if (!blocks) continue;
        if (!G.check(G.launch(G.fn[tt], blocks, 1, 1, threads, 1, 1, 0, FM_SCOMP(G), args), "kernel launch")) return false;
        G.n_launch++;
    }
    return true;
}
