// metal_api.inc -- glue between the CUDA host code and the Metal backend (native/metal_backend.mm). Included at the END of
// formic_core.cpp on macOS builds with FORMIC_METAL (phase B, 2026-11-30), where every CUDA kernel source variable is
// visible: the generated table (msl_gen.inc) maps each of them to its MSL translation.
#include "msl_gen.inc"

extern "C" {
CUresult fmm_cuInit(unsigned); CUresult fmm_cuDeviceGetCount(int*); CUresult fmm_cuDeviceGet(CUdevice*, int);
CUresult fmm_cuDeviceGetName(char*, int, CUdevice); CUresult fmm_cuDeviceGetAttribute(int*, int, CUdevice);
CUresult fmm_cuDeviceTotalMem(size_t*, CUdevice); CUresult fmm_cuDevicePrimaryCtxRetain(CUcontext*, CUdevice);
CUresult fmm_cuCtxSetCurrent(CUcontext); CUresult fmm_cuMemGetInfo(size_t*, size_t*); CUresult fmm_cuMemAlloc(CUdeviceptr*, size_t);
CUresult fmm_cuMemFree(CUdeviceptr); CUresult fmm_cuMemAllocHost(void**, size_t); CUresult fmm_cuMemFreeHost(void*);
CUresult fmm_cuMemcpyHtoD(CUdeviceptr, const void*, size_t); CUresult fmm_cuMemcpyDtoH(void*, CUdeviceptr, size_t);
CUresult fmm_cuMemcpyDtoD(CUdeviceptr, CUdeviceptr, size_t); CUresult fmm_cuMemcpyHtoDAsync(CUdeviceptr, const void*, size_t, CUstream);
CUresult fmm_cuMemcpyDtoDAsync(CUdeviceptr, CUdeviceptr, size_t, CUstream); CUresult fmm_cuMemcpyDtoHAsync(void*, CUdeviceptr, size_t, CUstream);
CUresult fmm_cuMemsetD32(CUdeviceptr, unsigned, size_t); CUresult fmm_cuStreamCreate(CUstream*, unsigned);
CUresult fmm_cuStreamSynchronize(CUstream); CUresult fmm_cuStreamWaitEvent(CUstream, CUevent, unsigned);
CUresult fmm_cuEventCreate(CUevent*, unsigned); CUresult fmm_cuEventRecord(CUevent, CUstream);
CUresult fmm_cuEventElapsedTime(float*, CUevent, CUevent); CUresult fmm_cuEventSynchronize(CUevent);
CUresult fmm_cuModuleLoadData(CUmodule*, const void*); CUresult fmm_cuModuleGetFunction(CUfunction*, CUmodule, const char*);
CUresult fmm_cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
CUresult fmm_cuGetErrorString(CUresult, const char**); CUresult fmm_cuFuncGetAttribute(int*, int, CUfunction);
CUresult fmm_cuFuncSetAttribute(CUfunction, int, int); CUresult fmm_cuOccupancyMaxActiveBlocksPerMultiprocessor(int*, CUfunction, int, size_t);
CUresult fmm_cuStreamBeginCapture(CUstream, int); CUresult fmm_cuStreamEndCapture(CUstream, CUgraph*);
CUresult fmm_cuGraphInstantiateWithFlags(CUgraphExec*, CUgraph, unsigned long long); CUresult fmm_cuGraphLaunch(CUgraphExec, CUstream);
CUresult fmm_cuGraphExecDestroy(CUgraphExec); CUresult fmm_cuGraphDestroy(CUgraph);
int fmm_nvrtcCreateProgram(void**, const char*, const char*, int, const char* const*, const char* const*);
int fmm_nvrtcCompileProgram(void*, int, const char* const*); int fmm_nvrtcGetCUBINSize(void*, size_t*); int fmm_nvrtcGetCUBIN(void*, char*);
int fmm_nvrtcGetProgramLogSize(void*, size_t*); int fmm_nvrtcGetProgramLog(void*, char*); int fmm_nvrtcDestroyProgram(void**);
int fmm_nvrtcVersion(int*, int*);
int fmm_stats(double*, int); const char* fmm_device_name(); int fmm_prof_get(char*, int, int); double fmm_bench_read(double, int, int); int fmm_device_info(double*, int); double fmm_bench_alu(int); int fmm_settle();

// exact fragment substitution: every known CUDA kernel fragment in `src` is replaced by its MSL translation; the glue
// between fragments (typedefs, the stringified portable math, newlines) is valid MSL with the prelude
int fmm_translate(const char* src, char** out) {
    std::string s = src;
    int found = 0;
    for (const MslFragment& f : g_msl_fragments) {
        const std::string cu = *f.cuda;
        size_t p = s.find(cu);
        if (p == std::string::npos) continue;
        s.replace(p, cu.size(), f.msl); found++;
    }
    if (!found) { *out = strdup("Metal backend: no known CUDA kernel fragment in the source (msl_gen.inc out of date?)"); return 1; }
    if (s.find("__global__") != std::string::npos) {
        *out = strdup("Metal backend: untranslated CUDA kernel left in the source (rerun native/metal/cu2msl.py)"); return 1;
    }
    *out = strdup(s.c_str());
    return 0;
}
const char* fmm_prelude() { return MSL_PRELUDE; }
}

// Metal defaults of the host switches that cuda_init reads from the environment (an explicit value always wins), measured on
// the Apple M3 (journal, phase B M10): fw kernels for the F1X4 products (FORMIC_FW), Inkling message gates in 3 launches
// (FORMIC_INK_MSG3), F1 matrices at fixed width F1X4 where they fit in the unified-memory budget (FORMIC_F1X4=auto; the
// rANS FV2 decode is compute bound on the Apple GPU: full F1 0.6 -> ~5 tok/s on the M3). Every one is bit-identical to
// the default path; FORMIC_F1X4=0 (or --f1x4 0) keeps FV2.
static void metal_default_env() {
    setenv("FORMIC_FW", "1", 0);
    setenv("FORMIC_INK_MSG3", "1", 0);
    // Inkling fused kernels (each bit-identical, ink_fast.inc): measured together on the M3 at full GPU clock, in one process,
    // order alternated: 63.06 -> 61.31 ms of GPU per token (1139 -> 830 launches), same tokens (results/ink/ab_fast_auto_cold_M3.json)
    setenv("FORMIC_INK_MBAR", "1", 0); setenv("FORMIC_INK_ROUTE", "1", 0); setenv("FORMIC_INK_BARN", "1", 0);
    setenv("FORMIC_INK_PCF", "1", 0); setenv("FORMIC_INK_ATTN", "1", 0); setenv("FORMIC_INK_PAR", "1", 0);
    // Inkling expert kernel: a grid of one unit per SIMD-group (the hardware balances the units; same values): measured on
    // the M3 at full clock, ~60 -> ~57.8 ms / token (2 rounds, FORMIC_INK_FW_MULT 1 vs 4)
    setenv("FORMIC_INK_FW_MULT", "4", 0);
    setenv("FORMIC_F1X4", "auto", 0);
}
static bool metal_load(GpuBackend& G) {
    metal_default_env();
    CudaApi& a = G.api;
    a.cuInit = fmm_cuInit; a.cuDeviceGetCount = fmm_cuDeviceGetCount; a.cuDeviceGet = fmm_cuDeviceGet; a.cuDeviceGetName = fmm_cuDeviceGetName;
    a.cuDeviceGetAttribute = fmm_cuDeviceGetAttribute; a.cuDeviceTotalMem = fmm_cuDeviceTotalMem; a.cuDevicePrimaryCtxRetain = fmm_cuDevicePrimaryCtxRetain;
    a.cuCtxSetCurrent = fmm_cuCtxSetCurrent; a.cuMemGetInfo = fmm_cuMemGetInfo; a.cuMemAlloc = fmm_cuMemAlloc; a.cuMemFree = fmm_cuMemFree;
    a.cuMemAllocHost = fmm_cuMemAllocHost; a.cuMemFreeHost = fmm_cuMemFreeHost; a.cuMemcpyHtoD = fmm_cuMemcpyHtoD; a.cuMemcpyDtoH = fmm_cuMemcpyDtoH;
    a.cuMemcpyDtoD = fmm_cuMemcpyDtoD; a.cuMemcpyHtoDAsync = fmm_cuMemcpyHtoDAsync; a.cuMemcpyDtoDAsync = fmm_cuMemcpyDtoDAsync;
    a.cuMemcpyDtoHAsync = fmm_cuMemcpyDtoHAsync; a.cuMemsetD32 = fmm_cuMemsetD32; a.cuStreamCreate = fmm_cuStreamCreate;
    a.cuStreamSynchronize = fmm_cuStreamSynchronize; a.cuStreamWaitEvent = fmm_cuStreamWaitEvent; a.cuEventCreate = fmm_cuEventCreate;
    a.cuEventRecord = fmm_cuEventRecord; a.cuEventElapsedTime = fmm_cuEventElapsedTime; a.cuEventSynchronize = fmm_cuEventSynchronize;
    a.cuModuleLoadData = fmm_cuModuleLoadData; a.cuModuleGetFunction = fmm_cuModuleGetFunction; a.cuLaunchKernel = fmm_cuLaunchKernel;
    a.cuGetErrorString = fmm_cuGetErrorString; a.cuFuncGetAttribute = fmm_cuFuncGetAttribute; a.cuFuncSetAttribute = fmm_cuFuncSetAttribute;
    a.cuStreamBeginCapture = fmm_cuStreamBeginCapture; a.cuStreamEndCapture = fmm_cuStreamEndCapture;
    a.cuGraphInstantiateWithFlags = fmm_cuGraphInstantiateWithFlags; a.cuGraphLaunch = fmm_cuGraphLaunch;
    a.cuGraphExecDestroy = fmm_cuGraphExecDestroy; a.cuGraphDestroy = fmm_cuGraphDestroy;
    a.cuOccupancyMaxActiveBlocksPerMultiprocessor = fmm_cuOccupancyMaxActiveBlocksPerMultiprocessor;
    a.nvrtcCreateProgram = fmm_nvrtcCreateProgram; a.nvrtcCompileProgram = fmm_nvrtcCompileProgram; a.nvrtcGetCUBINSize = fmm_nvrtcGetCUBINSize;
    a.nvrtcGetCUBIN = fmm_nvrtcGetCUBIN; a.nvrtcGetProgramLogSize = fmm_nvrtcGetProgramLogSize; a.nvrtcGetProgramLog = fmm_nvrtcGetProgramLog;
    a.nvrtcDestroyProgram = fmm_nvrtcDestroyProgram; a.nvrtcVersion = fmm_nvrtcVersion;
    a.hcu = (void*)&g_msl_fragments; a.hrtc = (void*)&g_msl_fragments;
    return true;
}

// Metal backend information for Python (doctor, /health, results): dispatches, command buffers, syncs, wait time (s),
// allocated bytes, recommendedMaxWorkingSetSize, GPU cores, buffer regions, GPU busy time (s)
FM_API int fm_metal_stats(double* out, int n) { return fmm_stats(out, n); }
FM_API const char* fm_metal_device() { return fmm_device_name(); }
FM_API int fm_metal_prof_get(char* buf, int cap, int reset) { return fmm_prof_get(buf, cap, reset); }
FM_API double fm_metal_bench_read(double bytes, int groups, int reps) { return fmm_bench_read(bytes, groups, reps); }
FM_API const char* fm_metal_msl_hash() { return MSL_GEN_HASH; }
FM_API int fm_metal_available() { return 1; }
FM_API int fm_metal_device_info(double* out, int n) { return fmm_device_info(out, n); }
FM_API double fm_metal_bench_alu(int reps) { return fmm_bench_alu(reps); }
FM_API int fm_metal_settle() { return fmm_settle(); }
extern "C" int fmm_gemm_info(int*, int);
FM_API int fm_metal_gemm_info(int* out, int n) { return fmm_gemm_info(out, n); }
extern "C" int fmm_selftest(int*, int);
FM_API int fm_metal_selftest(int* out, int n) { return fmm_selftest(out, n); }      // doctor: matrix units checked now (a few seconds)
