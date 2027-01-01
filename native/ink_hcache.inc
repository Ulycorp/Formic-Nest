// ink_hcache.inc -- experts kept in host memory (cards too small for the experts and the context): a small cache of them in VRAM,
// run by the GPU itself inside the graph of the pass (Formic V1.5, 30 Dec 2026). After the choice of the experts of a layer, ink_hcp
// looks for the chosen ones that live in host memory: found in a slot, their use is noted; else they take the slots used the
// longest ago and ink_hcc copies them (whole PCIe width, instead of the few reads in flight of the expert kernel). The job templates of an
// expert are moved to its slot and back: the expert kernels do not change, nor the values. No room (more misses than slots): read from
// the host as before.
static const char* INK_HC_SRC = R"KERNEL(
struct HcX { FXJob o13; FXJob o2; unsigned long long host; FXJob* p13; FXJob* p2; int bytes, slot; };
struct HcS { int owner, stamp; };
struct HcC { unsigned long long src, dst; int bytes, pad; };
struct HcPlan { int n, clock, miss, hit; HcC c[128]; };
struct HcP { const int* sel; const int* hid; HcX* hx; HcS* slots; HcPlan* plan; unsigned long long mem; unsigned long long slotb; int nslot, n; };
__device__ __forceinline__ FXJob hc_move(FXJob j, unsigned long long d) {
    j.data = (const u32*)((unsigned long long)j.data + d); j.exc = (const u32*)((unsigned long long)j.exc + d); j.excb = (const u32*)((unsigned long long)j.excb + d); j.hs = (const float*)((unsigned long long)j.hs + d); return j; }
// called by every thread of a block (128 or more); sel: the expert chosen by this thread (tid < p.n)
__device__ __forceinline__ void hc_plan(const HcP& p, const int sel, int* hs, int* sl, int* ow, int* st, int& any) {
    const int tid = threadIdx.x;
    if (tid == 0) { any = 0; p.plan->n = 0; }
    __syncthreads();
    int h = -1; if (tid < p.n) h = p.hid[sel];
    if (tid < 128) hs[tid] = h; if (h >= 0) any = 1;
    __syncthreads();
    if (!any) return;
    if (tid < 128) sl[tid] = h >= 0 ? p.hx[h].slot : -1;
    if (tid < p.nslot) { const HcS s = p.slots[tid]; ow[tid] = s.owner; st[tid] = s.stamp; }
    __syncthreads();
    if (tid) return;
    const int clock = p.plan->clock + 1; p.plan->clock = clock; int m = 0, hit = 0;
    for (int k = 0; k < p.n; k++) if (hs[k] >= 0 && sl[k] >= 0) { if (st[sl[k]] != clock) { st[sl[k]] = clock; p.slots[sl[k]].stamp = clock; hit++; } }
    for (int k = 0; k < p.n; k++) if (hs[k] >= 0 && sl[k] < 0) {
        const int x = hs[k]; bool dup = false; for (int j = 0; j < k; j++) dup |= hs[j] == x;
        if (dup) continue;
        int b = -1; for (int j = 0; j < p.nslot; j++) if (st[j] != clock && (b < 0 || st[j] < st[b])) b = j;
        if (b < 0) break;
        if (ow[b] >= 0) { HcX& o = p.hx[ow[b]]; *o.p13 = o.o13; *o.p2 = o.o2; o.slot = -1; }
        HcX& e = p.hx[x]; const unsigned long long dst = p.mem + (unsigned long long)b * p.slotb, d = dst - e.host;
        *e.p13 = hc_move(e.o13, d); *e.p2 = hc_move(e.o2, d); e.slot = b; ow[b] = x; st[b] = clock; p.slots[b].owner = x; p.slots[b].stamp = clock;
        HcC& c = p.plan->c[m++]; c.src = e.host; c.dst = dst; c.bytes = e.bytes;
    }
    p.plan->n = m; p.plan->miss += m; p.plan->hit += hit;
}
extern "C" __global__ void __launch_bounds__(128) ink_hcp(HcP p) { __shared__ int hs[128], sl[128], ow[128], st[128], any; const int tid = threadIdx.x; hc_plan(p, tid < p.n ? p.sel[tid] : 0, hs, sl, ow, st, any); }
extern "C" __global__ void __launch_bounds__(256) ink_hcc(HcPlan* plan) {
    const int n = plan->n; if (!n) return;
    const int step = gridDim.x * 256;
    for (int k = 0; k < n; k++) {
        const HcC c = plan->c[k]; const uint4* s = (const uint4*)c.src; uint4* d = (uint4*)c.dst; const int w = c.bytes / 16;
        for (int i = blockIdx.x * 256 + threadIdx.x; i < w; i += 4 * step) {
            uint4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) if (i + u * step < w) v[u] = s[i + u * step];
#pragma unroll
            for (int u = 0; u < 4; u++) if (i + u * step < w) d[i + u * step] = v[u];
        }
    }
}
)KERNEL";
struct HcXH { FXJobHost o13, o2; unsigned long long host, p13, p2; int32_t bytes, slot; };
struct HcPH { CUdeviceptr sel, hid, hx, slots, plan; unsigned long long mem, slotb; int nslot, n; };
// Which experts stay in VRAM follows the conversation: the kernels count the uses of every expert, ink_adapt exchanges the coldest ones
// of the card with the hottest ones of the host memory (place for place, both ways by DMA) every few tokens. Counts of the
// text just read tell which experts it will need next (measured: 5 % of the calls outside the card -> 0.5 %).
struct XPlace { CUdeviceptr at = 0; size_t bytes = 0, cap = 0; bool vram = false; FXJobHost j13{}, j2{}; };
struct InkPl { CUdeviceptr at = 0; size_t cap = 0; };                 // a free place
struct InkAdapt { std::vector<XPlace> x; std::vector<double> score; std::vector<int32_t> last; void* spare = nullptr; size_t spare_cap = 0; int pending = 0; uint64_t rounds = 0, swaps = 0; double ms = 0;
                  size_t place = 0; std::vector<InkPl> vfree, hfree; uint64_t evicted = 0, filled = 0; };       // ink_flex.inc: places without expert, on the card and in host memory
