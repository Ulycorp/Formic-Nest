"""CUDA driver + NVRTC through ctypes: what the Muse engine needs of the card (no toolkit, no C++ build).

    dev = Device(0); m = dev.module(source, defines); f = m["kernel"]; dev.launch(f, blocks, threads, params)
A Graph records a list of launches once and replays them with one call."""
import ctypes as C, glob, hashlib, os, re, sys, tempfile
import numpy as np

u64 = C.c_uint64
FAST = ("-default-device", "--std=c++17", "--fmad=true", "--ftz=true", "--prec-div=false", "--prec-sqrt=false")


class CudaError(RuntimeError):
    pass


SMALL, CHUNK, PAGE = 4 << 20, 16 << 20, 2 << 20


class _Prop(C.Structure): _fields_ = [("type", C.c_int), ("handles", C.c_int), ("where", C.c_int), ("dev", C.c_int), ("win", C.c_void_p), ("flags", C.c_uint8 * 8)]
class _Access(C.Structure): _fields_ = [("where", C.c_int), ("dev", C.c_int), ("flags", C.c_int)]


class Region:
    """`parts` ranges of `size` bytes, one after the other, of which only the first pages have memory behind them: they grow and shrink without moving"""
    def __init__(self, d, size, parts=1):
        self.d = d; self.size = (int(size) + PAGE - 1) // PAGE * PAGE; self.parts = parts; self.pages = []; p = u64(); d.ck(d.cu.cuMemAddressReserve(C.byref(p), C.c_size_t(self.size * parts), C.c_size_t(0), u64(0), u64(0)), "addresses"); self.base = p.value; d.regions.add(self)

    def _map(self, a):
        d = self.d; h = u64(); d.ck(d.cu.cuMemCreate(C.byref(h), C.c_size_t(PAGE), C.byref(_Prop(1, 0, 1, d.dev.value)), u64(0)), "allocation of 2 MB")
        r = d.cu.cuMemMap(u64(a), C.c_size_t(PAGE), C.c_size_t(0), h, u64(0))
        if r: d.cu.cuMemRelease(h); d.ck(r, "mapping")
        d.ck(d.cu.cuMemSetAccess(u64(a), C.c_size_t(PAGE), C.byref(_Access(1, d.dev.value, 3)), C.c_size_t(1)), "mapping"); return a, h

    def to(self, n):
        """n bytes of each range"""
        k = min(-(-int(n) // PAGE), self.size // PAGE) * self.parts; d = self.d
        while len(self.pages) > k: a, h = self.pages.pop(); d.ck(d.cu.cuMemUnmap(u64(a), C.c_size_t(PAGE)), "unmapping"); d.cu.cuMemRelease(h)
        while len(self.pages) < k: i, p = divmod(len(self.pages), self.parts); self.pages.append(self._map(self.base + p * self.size + i * PAGE))

    def free(self):
        if self in self.d.regions: self.d.regions.discard(self); self.to(0); self.d.cu.cuMemAddressFree(u64(self.base), C.c_size_t(self.size * self.parts))


class Device:
    def __init__(self, index=0, limit=0):
        """limit: bytes of the card to stay under (0: all of it)"""
        self.limit = int(limit)
        self.cu = C.WinDLL("nvcuda.dll") if sys.platform == "win32" else C.CDLL("libcuda.so.1")
        self.rt = None; self.ck(self.cu.cuInit(0), "init"); d = C.c_int(); self.ck(self.cu.cuDeviceGet(C.byref(d), index), "device"); self.dev = d
        b = C.create_string_buffer(256); self.cu.cuDeviceGetName(b, 256, d); self.name = b.value.decode()
        self.sms, self.cc = self._attr(16), (self._attr(75), self._attr(76)); self.arch = "sm_%d%d" % self.cc
        self.tensor_cores = self.cc >= (8, 0) or self.cc == (7, 5) and bool(re.search(r"RTX|T4(?!\d)", self.name))      # (GTX 16 and T400 to T1200: same architecture as the RTX 20, without them)
        if 50 <= int(os.environ.get("FORMIC_CC_LIMIT") or 0) < self.cc[0] * 10 + self.cc[1]: self.cc = divmod(int(os.environ["FORMIC_CC_LIMIT"]), 10)     # tests: the choices made on an older card (75: RTX 20)
        c = C.c_void_p(); self.ck(self.cu.cuDevicePrimaryCtxRetain(C.byref(c), d), "context"); self.ctx = c; self.bind()
        if int(os.environ.get("FORMIC_SM_LIMIT") or 0) > 0: self._sm_limit(int(os.environ["FORMIC_SM_LIMIT"]))
        self.stream = self.new_stream(); self.live = {}; self.chunks = []; self.stage = []; self.hosts = set(); self.regions = set(); self.modules = []

    def _sm_limit(self, n):
        """measurements only: run on n multiprocessors of the card (a CUDA green context; see cuda_sm_limit in native/cuda_backend.inc)"""
        cu = self.cu; al, part, rest = (C.create_string_buffer(512) for _ in range(3)); g = C.c_uint(1); desc, gc, ctx = C.c_void_p(), C.c_void_p(), C.c_void_p()
        self.ck(cu.cuDeviceGetDevResource(self.dev, al, 1), "SM resource"); self.ck(cu.cuDevSmResourceSplitByCount(part, C.byref(g), al, rest, 0, n), "SM split")
        self.ck(cu.cuDevResourceGenerateDesc(C.byref(desc), part, 1), "SM descriptor"); self.ck(cu.cuGreenCtxCreate(C.byref(gc), desc, self.dev, 1), "green context")
        self.ck(cu.cuCtxFromGreenCtx(C.byref(ctx), gc), "green context"); self.ctx = ctx; self.bind(); self.sms = int.from_bytes(part.raw[96:100], "little") or n

    # -- errors, context
    def ck(self, r, what=""):
        if r:
            s = C.c_char_p()
            try: self.cu.cuGetErrorString(r, C.byref(s))
            except Exception: pass
            raise CudaError(f"CUDA error {r} ({(s.value or b'').decode()}) {what}")

    def _attr(self, k): v = C.c_int(); self.ck(self.cu.cuDeviceGetAttribute(C.byref(v), k, self.dev)); return v.value
    def bind(self): self.ck(self.cu.cuCtxSetCurrent(self.ctx), "context")
    def new_stream(self): s = C.c_void_p(); self.ck(self.cu.cuStreamCreate(C.byref(s), 0), "stream"); return s
    def memory(self):
        """free and total bytes, within the limit"""
        a, b = C.c_size_t(), C.c_size_t(); self.ck(self.cu.cuMemGetInfo_v2(C.byref(a), C.byref(b))); return (a.value, b.value) if not self.limit else (max(0, min(a.value, self.limit - (b.value - a.value))), min(b.value, self.limit))

    # -- memory
    def _raw(self, n): p = u64(); self.ck(self.cu.cuMemAlloc_v2(C.byref(p), C.c_size_t(n)), f"allocation of {n / 1e6:.1f} MB"); return p.value

    def alloc(self, n, zero=False):
        """the card gives memory by 2 MB: what is under 4 MB is cut in chunks of 16 MB (a few hundred MB saved over the matrices of a model)"""
        n = max(int(n) + 255 & ~255, 256); p = self._raw(n) if n > SMALL else self._small(n); self.live[p] = n
        if zero: self.ck(self.cu.cuMemsetD8_v2(u64(p), 0, C.c_size_t(n)))
        return p

    def _small(self, n):
        for h in [h for _, h in self.chunks] + [None]:
            if h is None: q = self._raw(CHUNK); h = [(q, CHUNK)]; self.chunks.append((q, h))
            i = next((i for i, (_, s) in enumerate(h) if s >= n), None)
            if i is None: continue
            p, s = h[i]; h[i:i + 1] = [(p + n, s - n)] if s > n else []; return p

    def arena(self, sizes):
        """addresses of buffers that live as long as the model, without holes between them"""
        out = []; i = 0
        while i < len(sizes):
            j = i + 1; n = sizes[i]
            while j < len(sizes) and n + sizes[j] <= 2 << 30: n += sizes[j]; j += 1
            p = self.alloc(n)
            for s in sizes[i:j]: assert s % 128 == 0; out.append(p); p += s
            i = j
        return out

    def free(self, p):
        n = self.live.pop(p, None)
        if n is None: return
        c = next((h for q, h in self.chunks if q <= p < q + CHUNK), None)
        if c is None: self.cu.cuMemFree_v2(u64(p)); return
        z = []
        for a, s in sorted(c + [(p, n)]):
            if z and z[-1][0] + z[-1][1] == a: z[-1] = z[-1][0], z[-1][1] + s
            else: z.append((a, s))
        c[:] = z
        if len(self.chunks) > 1 and c[0][1] == CHUNK: self.cu.cuMemFree_v2(u64(c[0][0])); self.chunks = [x for x in self.chunks if x[1] is not c]

    def host(self, n):
        """page-locked memory -> (address, numpy bytes)"""
        p = C.c_void_p(); self.ck(self.cu.cuMemAllocHost_v2(C.byref(p), C.c_size_t(int(n))), f"page-locked memory ({n / 1e6:.0f} MB)"); self.hosts.add(p.value)
        return p.value, np.ctypeslib.as_array((C.c_uint8 * int(n)).from_address(p.value))

    def free_host(self, p):
        if p in self.hosts: self.hosts.discard(p); self.cu.cuMemFreeHost(C.c_void_p(p))

    def close(self):
        """gives everything back: the memory of the card, the page-locked memory, the kernels (the context stays: the other engines of the process share it)"""
        self.bind(); self.cu.cuCtxSynchronize()
        for r in list(self.regions): r.free()
        for p in list(self.live): self.free(p)
        for q, _ in self.chunks: self.cu.cuMemFree_v2(u64(q))
        for p in list(self.hosts): self.free_host(p)
        for m in self.modules: self.cu.cuModuleUnload(m)
        self.chunks = []; self.stage = []; self.modules = []

    def put(self, dst, a, stream=None):
        """host array -> card, before the call returns"""
        a = np.ascontiguousarray(a)
        if a.nbytes: self.ck(self.cu.cuMemcpyHtoD_v2(u64(dst), a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)), "copy to the card")

    def put_async(self, dst, addr, n, stream=None): self.ck(self.cu.cuMemcpyHtoDAsync_v2(u64(dst), C.c_void_p(addr), C.c_size_t(int(n)), stream or self.stream), "copy to the card")
    def get_async(self, addr, src, n, stream=None): self.ck(self.cu.cuMemcpyDtoHAsync_v2(C.c_void_p(addr), u64(src), C.c_size_t(int(n)), stream or self.stream), "copy from the card")
    def put_big(self, dst, a, piece=8 << 20):
        """the same through two page-locked pieces: the driver would keep ~200 MB of the card for its own"""
        a = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
        if not self.stage: self.stage = [self.host(piece) + (self.event(),) for _ in range(2)]
        for i, o in enumerate(range(0, a.nbytes, piece)):
            p, h, e = self.stage[i % 2]; n = min(piece, a.nbytes - o)
            if i > 1: self.join(e)
            h[:n] = a[o:o + n]; self.put_async(dst + o, p, n); self.record(e)
        self.sync()

    def stage_free(self):
        for p, _, _ in self.stage: self.free_host(p)
        self.stage = []

    def buf(self, a): a = np.ascontiguousarray(a); p = self.alloc(a.nbytes); self.put(p, a); return p
    def get(self, src, shape, dt=np.float32):
        a = np.empty(shape, dt); self.ck(self.cu.cuMemcpyDtoH_v2(a.ctypes.data_as(C.c_void_p), u64(src), C.c_size_t(a.nbytes)), "copy from the card"); return a

    # -- kernels
    def _nvrtc(self):
        if self.rt is None:
            from .. import native as qn
            p = qn.nvrtc_path()
            if sys.platform == "win32":
                d = os.path.dirname(p)
                if d:
                    os.add_dll_directory(d); os.environ["PATH"] = d + ";" + os.environ["PATH"]
                    for b in glob.glob(os.path.join(d, "nvrtc-builtins*.dll")): C.WinDLL(b)
            self.rt = C.CDLL(p)
        return self.rt

    def module(self, src, opts=FAST):
        """compiled once per machine: the binary is kept in the temporary directory"""
        arch = f"--gpu-architecture={self.arch}"; opts = (*opts, "-DHALF=1") if self.cc < (8, 0) else tuple(opts)
        key = hashlib.sha256("\0".join((arch, *opts, src)).encode()).hexdigest()[:32]; d = os.path.join(tempfile.gettempdir(), "formic_muse"); f = os.path.join(d, key + ".cubin")
        try: code = open(f, "rb").read()
        except OSError: code = None
        if not code:
            r = self._nvrtc(); p = C.c_void_p(); r.nvrtcCreateProgram(C.byref(p), src.encode(), b"muse.cu", 0, None, None); o = [x.encode() for x in (arch, *opts)]
            rc = r.nvrtcCompileProgram(p, len(o), (C.c_char_p * len(o))(*o)); n = C.c_size_t()
            if rc:
                r.nvrtcGetProgramLogSize(p, C.byref(n)); lg = C.create_string_buffer(n.value + 1); r.nvrtcGetProgramLog(p, lg)
                raise CudaError("kernel compilation: " + "\n".join([x for x in lg.value.decode(errors="replace").splitlines() if "error" in x][:8]))
            r.nvrtcGetCUBINSize(p, C.byref(n)); b = C.create_string_buffer(n.value); r.nvrtcGetCUBIN(p, b); code = b.raw; r.nvrtcDestroyProgram(C.byref(p))
            try:
                os.makedirs(d, exist_ok=True); t = f + f".{os.getpid()}"; open(t, "wb").write(code); os.replace(t, f)
            except OSError: pass
        m = C.c_void_p(); self.ck(self.cu.cuModuleLoadData(C.byref(m), code), "module"); self.modules.append(m); return Module(self, m)

    def launch(self, f, blocks, threads, *args, stream=None, shared=0):
        a = (C.c_void_p * len(args))(*[C.cast(C.pointer(x), C.c_void_p) for x in args])
        self.ck(self.cu.cuLaunchKernel(f, int(blocks), 1, 1, int(threads), 1, 1, shared, stream or self.stream, a, None), "launch")

    def sync(self, stream=None): self.ck(self.cu.cuStreamSynchronize(stream or self.stream), "execution")

    def graph(self, fill, stream=None):
        s = stream or self.stream; self.ck(self.cu.cuStreamBeginCapture_v2(s, 2), "graph"); g = C.c_void_p()
        try: fill()
        except Exception: self.cu.cuStreamEndCapture(s, C.byref(g)); raise
        self.ck(self.cu.cuStreamEndCapture(s, C.byref(g)), "graph"); e = C.c_void_p(); self.ck(self.cu.cuGraphInstantiateWithFlags(C.byref(e), g, C.c_ulonglong(0)), "graph"); self.cu.cuGraphDestroy(g)
        return e

    def run(self, graph, stream=None): self.ck(self.cu.cuGraphLaunch(graph, stream or self.stream), "graph launch")
    def drop(self, graph): self.cu.cuGraphExecDestroy(graph)
    def event(self): e = C.c_void_p(); self.ck(self.cu.cuEventCreate(C.byref(e), 0)); return e
    def record(self, e, stream=None): self.ck(self.cu.cuEventRecord(e, stream or self.stream))
    def wait(self, e, stream): self.ck(self.cu.cuStreamWaitEvent(stream, e, 0))
    def flush(self, stream): self.cu.cuStreamQuery(stream)                  # Windows keeps the commands back until something asks for them
    def join(self, e): self.ck(self.cu.cuEventSynchronize(e), "execution")
    def ms(self, a, b): t = C.c_float(); self.ck(self.cu.cuEventElapsedTime(C.byref(t), a, b)); return t.value


class Module:
    def __init__(self, dev, m): self.dev = dev; self.m = m; self.f = {}
    def __getitem__(self, name):
        if name not in self.f: f = C.c_void_p(); self.dev.ck(self.dev.cu.cuModuleGetFunction(C.byref(f), self.m, name.encode()), name); self.f[name] = f
        return self.f[name]
    def attr(self, name, k): v = C.c_int(); self.dev.ck(self.dev.cu.cuFuncGetAttribute(C.byref(v), k, self[name])); return v.value


def struct(name, **fields):
    """struct("P", X=u64, n=c_int) -> ctypes structure class"""
    return type(name, (C.Structure,), {"_fields_": list(fields.items())})
