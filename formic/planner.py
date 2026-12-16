"""Hardware inspection and execution plan (RuntimePlanner, first realisation: static plan chosen at load).

Modes: `cpu` (compressed FE8 pages mapped from disk/RAM, fused decode+GEMV on CPU workers) is the only backend compiled
in this build. `gpu` (resident), `hybrid` (row partitions CPU/GPU) and `stream` (compressed pages streamed to the GPU)
need the CUDA backend, which is NOT built here: forcing them raises a clear error; `auto` resolves to `cpu` and says why.
"""
import ctypes, os, platform, shutil, subprocess, sys

MODES = ("auto", "cpu", "gpu", "hybrid", "stream")
CUDA_BACKEND_BUILT = True           # CUDA backend compiled in (Driver API + NVRTC loaded at runtime)


def _win_mem():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPhys, m.ullAvailPhys


def _sysctl(name):
    """macOS: value of a sysctl key as a string ('' when absent)."""
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _mac_mem():
    """macOS: (total, available). Available = free + inactive + speculative + purgeable pages (what the kernel can hand
    out without swapping), from vm_stat; an estimate, like MemAvailable on Linux."""
    try:
        tot = int(_sysctl("hw.memsize") or 0)
    except ValueError:
        tot = 0
    av = 0
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = 16384
        first = out.splitlines()[0] if out else ""
        if "page size of" in first:
            page = int(first.split("page size of")[1].split()[0])
        pages = {}
        for line in out.splitlines()[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    pages[k.strip()] = int(v.strip().rstrip("."))
                except ValueError:
                    pass
        av = page * sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    except Exception:
        pass
    return tot, av


def apple_chip():
    """macOS / Apple Silicon: chip name, performance / efficiency cores, GPU cores (system_profiler), unified memory.
    Empty dict elsewhere. The GPU working-set limit (recommendedMaxWorkingSetSize) needs Metal: reported by the Metal
    backend once it exists (plan J2)."""
    if sys.platform != "darwin":
        return {}
    d = dict(chip=_sysctl("machdep.cpu.brand_string") or platform.processor(), arch=platform.machine())
    for k, key in (("p_cores", "hw.perflevel0.physicalcpu"), ("e_cores", "hw.perflevel1.physicalcpu")):
        try:
            d[k] = int(_sysctl(key) or 0)
        except ValueError:
            d[k] = 0
    d["gpu_cores"] = 0
    try:
        out = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            if "Total Number of Cores" in line:
                d["gpu_cores"] = int(line.split(":")[1].strip()); break
    except Exception:
        pass
    d["unified_memory"] = _mac_mem()[0]
    return d


def memory():
    if sys.platform == "win32":
        return _win_mem()
    if sys.platform == "darwin":
        return _mac_mem()
    tot = av = 0
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1); v = int(v.split()[0]) * 1024
            if k == "MemTotal": tot = v
            elif k == "MemAvailable": av = v
    except OSError:
        pass
    cg = cgroup_memory()                                    # a container or a unit with a memory limit: that limit, not the host's memory
    if cg: tot = min(tot, cg[0]) if tot else cg[0]; av = min(av, cg[1]) if av else cg[1]
    return tot, av


def cgroup_memory():
    """(limit, bytes still available under it) of the tightest memory limit this process runs under -- a container
    (docker run -m, Kubernetes, a pod) or a systemd unit -- or None when there is none. /proc/meminfo shows the host's
    memory there: an engine that plans from it pins more than its limit and gets killed. File pages count as available."""
    def read(path):
        try: return open(path).read().strip()
        except OSError: return None
    best = None
    try:                                                    # cgroup v2: this process's group and its parents
        rel = next((l.split("::", 1)[1].strip() for l in open("/proc/self/cgroup") if l.startswith("0::")), "/")
    except OSError:
        rel = None
    if rel is not None and os.path.exists("/sys/fs/cgroup/cgroup.controllers"):
        parts = [x for x in rel.split("/") if x]
        for k in range(len(parts), -1, -1):
            d = os.path.join("/sys/fs/cgroup", *parts[:k]); lim = read(os.path.join(d, "memory.max"))
            if lim is None or lim == "max": continue
            cur = read(os.path.join(d, "memory.current")); files = 0
            for line in (read(os.path.join(d, "memory.stat")) or "").splitlines():
                a = line.split()
                if len(a) == 2 and a[0] in ("active_file", "inactive_file"): files += int(a[1])
            try: lim = int(lim); av = max(0, lim - max(0, int(cur or 0) - files))
            except ValueError: continue
            if best is None or lim < best[0]: best = (lim, av)
        return best
    lim = read("/sys/fs/cgroup/memory/memory.limit_in_bytes"); cur = read("/sys/fs/cgroup/memory/memory.usage_in_bytes")     # cgroup v1
    try:
        if lim and int(lim) < (1 << 60):
            # the file pages count as available here too: the usage of v1 includes the page cache, and once the model is read a
            # rented pod (vast.ai, 16 Dec.: limit 91.7 GB, usage 89.4 of which 84 GB of cache) showed 2.2 GB free -- every expert
            # of the cache tier then went "on demand" and the prompts were read pass by pass (90 tokens/s instead of 1 500)
            files = 0
            for line in (read("/sys/fs/cgroup/memory/memory.stat") or "").splitlines():
                a = line.split()
                if len(a) == 2 and a[0] in ("total_active_file", "total_inactive_file"): files += int(a[1])
            return int(lim), max(0, int(lim) - max(0, int(cur or 0) - files))
    except ValueError:
        pass
    return None


def usable_cpus():
    """CPUs this process may actually use (A4): affinity mask and cgroup CPU quota (rented containers often report the
    host's logical CPUs in os.cpu_count(), e.g. 256, while the quota may be a few cores)."""
    n = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            n = min(n, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    quota = None
    try:                                                    # cgroup v2: "<quota> <period>" or "max <period>"
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            quota = int(q) / int(p)
    except (OSError, ValueError):
        try:                                                # cgroup v1
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read()); p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0 and p > 0:
                quota = q / p
        except (OSError, ValueError):
            pass
    if quota:
        n = min(n, max(1, int(-(-quota // 1))))
    return max(1, n)


GPU_GRAPH_THREADS = 8      # A4: default CPU pool once the GPU graph does the work (embedding misses, small host jobs)


def process_peak_rss():
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]; fn.restype = ctypes.c_int
        fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return dict(peak_working_set=c.PeakWorkingSetSize, working_set=c.WorkingSetSize, private=c.PagefileUsage,
                    peak_private=c.PeakPagefileUsage, page_faults=c.PageFaultCount)
    import resource
    return dict(peak_working_set=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def cpu_info():
    name = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        avx2 = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))      # PF_AVX2_INSTRUCTIONS_AVAILABLE
        avx512 = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(41))    # PF_AVX512F_INSTRUCTIONS_AVAILABLE
    elif sys.platform == "darwin":
        ch = apple_chip()
        return dict(name=ch.get("chip", name), logical=os.cpu_count(), avx2=False, avx512f=False,
                    arm64=ch.get("arch") == "arm64", p_cores=ch.get("p_cores", 0), e_cores=ch.get("e_cores", 0))
    else:
        flags = ""
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name") and not name: name = line.split(":", 1)[1].strip()
                if line.startswith("flags"): flags = line; break
        except OSError:
            pass
        avx2 = " avx2 " in flags + " "; avx512 = " avx512f " in flags + " "
    return dict(name=name, logical=os.cpu_count(), avx2=avx2, avx512f=avx512,
                arm64=platform.machine().lower() in ("arm64", "aarch64"))


def gpu_info():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap,pcie.link.gen.current,pcie.link.width.current",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5:
            gpus.append(dict(name=p[0], vram_total_mib=int(p[1]), vram_used_mib=int(p[2]), driver=p[3], compute_cap=p[4],
                             pcie_gen=p[5] if len(p) > 5 else "?", pcie_width=p[6] if len(p) > 6 else "?"))
    return gpus


def os_info():
    rel = platform.release(); ver = platform.version()
    wsl = sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower()
    kind = "windows" if sys.platform == "win32" else ("wsl" if wsl else sys.platform)
    return dict(kind=kind, platform=platform.platform(), python=sys.version.split()[0])


def state_bytes(cfg, ctx):
    kv = ctx * sum(cfg.layer_is_attn[i] for i in range(cfg.n_layers)) * 2 * cfg.n_kv * cfg.head_dim * 2
    n_gdn = cfg.n_layers - sum(cfg.layer_is_attn[i] for i in range(cfg.n_layers))
    ssm = n_gdn * cfg.lin_nv * cfg.lin_dk * cfg.lin_dv * 4
    conv = n_gdn * (cfg.conv_k - 1) * (2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv) * 4
    return dict(kv_bf16=kv, gdn_fp32=ssm, conv=conv, total=kv + ssm + conv)


def make_plan(cfg, mode, ctx, fe8_text_bytes, threads, snapshot=True, active="cpu", gpu=None, reasons=None,
              graph=False, gpu_mem=None, gpu_state_bytes=0, fk=0):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose among {MODES}")
    gpus = gpu_info(); tot, avail = memory()
    reasons = list(reasons or [])
    st = state_bytes(cfg, ctx)
    scratch = 2 * st["gdn_fp32"] + st["conv"]           # transaction backup during a forward (+ chat snapshot if enabled)
    snap = st["total"] if snapshot else 0
    work = 64 * 4 * (cfg.inter * 2 + cfg.hidden * 6) + threads * 8 * cfg.inter * 2
    need_ram = fe8_text_bytes + st["total"] + scratch + snap + work
    notes = []
    if avail and need_ram > avail:
        notes.append(f"available RAM {avail/1e9:.1f} GB < {need_ram/1e9:.1f} GB needed for compressed weights + state: the OS will "
                     "re-read FE8 pages from disk during each pass (slower, exact).")
    if gpu:
        frac = gpu["resident_fraction"]
        gtxt = {"gpu": f"VRAM: all {int(gpu['matrices'])} FV2 matrices resident ({gpu['resident_bytes']/1e9:.2f} GB)",
                "hybrid": f"rows split per matrix: first {100*frac:.1f} % of the FV2 groups resident in VRAM ({gpu['resident_bytes']/1e9:.2f} GB) "
                          "computed on GPU, the other rows on the CPU workers concurrently",
                "stream": f"all projections on GPU: {100*frac:.1f} % of the groups resident ({gpu['resident_bytes']/1e9:.2f} GB), "
                          "the rest streamed compressed through 2 staging buffers each pass"}[active]
    vram = None
    if gpu and gpu_mem:
        vram = dict(gpu_mem, device_state_and_arena_reserved=gpu_state_bytes,
                    total_accounted=gpu_mem["resident_weights_tables_index"] + gpu_mem["graph_arena"] + gpu_state_bytes + gpu_mem["stream_staging"])
    return dict(mode_requested=mode, mode_active=active, ctx=ctx, threads=threads,
                gpu=dict(name=gpu["name"], cc=gpu["cc"] / 10, vram_total=gpu["total"], vram_free_after=gpu["free"],
                         resident_bytes=gpu["resident_bytes"], resident_fraction=gpu["resident_fraction"], graph_on_gpu=bool(graph),
                         resume_indexes=int(fk), vram=vram) if gpu else None,
                placement=dict(text_fe8=gtxt if gpu else "host RAM (memory-mapped, compressed, never densified)",
                               graph=("GPU (R0 v3: norms, attention, Gated DeltaNet, KV cache and states in VRAM); sampling on CPU"
                                      if graph else "CPU (norms, attention, Gated DeltaNet, sampling); projections as placed above"),
                               embed="host (row access, compressed)",
                               lm_head="as the other FV2 matrices" if gpu else "host (compressed)",
                               kv_gdn_state="VRAM (2 GDN buffers, transactional swap)" if graph else "host RAM",
                               vision="loaded on demand (CPU)", mtp="loaded only with --speculate mtp"),
                speculation="none (lookup/MTP not implemented)",
                memory=dict(fe8_text_bytes=fe8_text_bytes, state=st, forward_transaction_bytes=scratch, chat_snapshot_bytes=snap,
                            workspaces_bytes=work, estimated_total=need_ram, ram_total=tot, ram_available=avail),
                gpus=gpus, reasons=[r for r in reasons if r], notes=notes)


def format_plan(p):
    m = p["memory"]; g = lambda b: f"{b/1e9:.2f} GB"
    lines = [f"Active plan: mode {p['mode_active']} (asked: {p['mode_requested']}), context {p['ctx']} tokens, {p['threads']} CPU threads"]
    if p.get("threads_note"):
        lines.append(f"  threads: {p['threads_note']}")
    if p.get("gpu"):
        G = p["gpu"]; lines.append(f"  GPU: {G['name']} (cc {G['cc']:.1f}), VRAM {G['vram_total']/2**30:.2f} GiB, free after placement {G['vram_free_after']/2**30:.2f} GiB")
        lines.append(f"  graph: {p['placement']['graph']}; FV2-K index: {G.get('resume_indexes', 0)} segmented matrices")
        if p.get("tensor_cores"):
            lines.append(f"  Tensor Cores: {p['tensor_cores']}")
        if p.get("f1x4"):
            lines.append(f"  F1X4: {p['f1x4']}")
        if G.get("vram"):
            v = G["vram"]
            lines.append(f"  VRAM counted: weights+tables+index {v['resident_weights_tables_index']/1e9:.2f} GB (index {v['resume_index']/1e9:.3f}) + "
                         f"arena {v['graph_arena']/1e9:.3f} + state/reserve {v['device_state_and_arena_reserved']/1e9:.2f} + staging {v['stream_staging']/1e9:.3f} "
                         f"= {v['total_accounted']/1e9:.2f} GB")
    lines += [f"  text weights: {p['placement']['text_fe8']} (FE8 package {g(m['fe8_text_bytes'])})",
             f"  state: KV BF16 {g(m['state']['kv_bf16'])} + GDN FP32 {g(m['state']['gdn_fp32'])} + conv {g(m['state']['conv'])}"
             f"; transaction {g(m['forward_transaction_bytes'])}; chat snapshot {g(m['chat_snapshot_bytes'])}",
             f"  estimated memory {g(m['estimated_total'])}; RAM {g(m['ram_total'])}, available {g(m['ram_available'])}",
             f"  vision: {p['placement']['vision']}; MTP: {p['placement']['mtp']}; speculation: {p['speculation']}"]
    for r in p["reasons"]:
        lines.append("  auto: " + r)
    for n in p["notes"]:
        lines.append("  WARNING: " + n)
    return "\n".join(lines)
