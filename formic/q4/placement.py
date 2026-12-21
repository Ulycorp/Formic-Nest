"""Placement of the routed experts of Qwen4 (Formic V2) on machines that cannot hold every expert at fixed width in VRAM.

Three tiers per expert (see native/q4_gpu.inc, q4_gpu_place):
  0  fixed width in VRAM (F1X4, ~4.5 bits per weight): the fastest product;
  1  FV2 in VRAM (the 2.9 bits per weight of the package, decoded by the GPU during the product): slower, smaller;
  2  FV2 in page-locked host memory, read by the GPU over the bus at each use: no VRAM, the slowest. Not on unified memory.
  3  FV2 loaded on demand in a cache in VRAM (when the host cannot keep the experts page-locked either);
  4  F1XV in VRAM (3 or 4 bits per value, ~4.2 bits per weight, read directly like F1X4): as fast as F1X4 on the RTX 2050
     (0.22 against 0.24 ms for the experts of a layer) and 11 % smaller -- more experts in a direct format when VRAM is
     short (8 to 16 GB cards, Apple Silicon). At equal cost the planner keeps F1X4 when everything fits, F1XV otherwise.
  5  F1XV cached in VRAM: an F1XV copy in page-locked host memory, and a pool of VRAM slots managed by the card itself --
     an expert the routing selects is copied to a slot over the bus (once, then reused while it stays hot) without
     stopping the pass, and computed from VRAM like tier 4. For the cards that cannot hold every expert (12 to 16 GB):
     the experts used by the text at hand end up on the card, whatever the global counts say. Not on unified memory.
Every tier gives the same bits: a plan only changes the speed.

The plan minimises the expected cost of a token, sum over the experts of uses x cost[tier], under the VRAM budget; `uses` are
selection counts of a calibration run (the LUMEN pass of the package, or fm_q4_expert_counts of this engine)."""
import json
import numpy as np


def load_counts(path, n_layers, n_exp):
    """Expert selection counts [n_layers, n_exp] from the pass file of the package (results/pass_F14.json) or from a file
    written by save_counts."""
    d = json.load(open(path))
    if "coverage" in d: return np.array([d["coverage"][str(i)]["counts"] for i in range(n_layers)], np.float64)
    c = np.array(d["counts"], np.float64)
    if c.ndim == 2 and c.shape[0] > n_layers and c.shape[1] == n_exp: c = c[:n_layers]      # truncated graph (tests)
    if c.shape != (n_layers, n_exp): raise ValueError("counts of another model")
    return c


def save_counts(path, counts):
    json.dump(dict(counts=np.asarray(counts).tolist()), open(path, "w"))


TIERS = ("F1X4 in VRAM", "FV2 in VRAM", "FV2 in host memory", "on demand", "F1XV in VRAM", "F1XV cached in VRAM")


def plan_tiers(sizes, uses, vram_bytes, costs=(1.0, 4.0, 7.0, 1.0), unified=False, cached_rows=0, demand_rows=0):
    """sizes [R, E, 2 or 3]: bytes of each expert in F1X4 / as FV2 / in F1XV (0 = not offered; R = layers, + 1 row for the MTP
    block when loaded); uses [R or R - 1, E]: selection counts (a missing MTP row gets the mean of the layers); vram_bytes:
    VRAM left for the experts. costs: relative cost of one use of an expert in F1X4, in FV2 in VRAM, in FV2 on the host, and
    (4th value, optional) in F1XV, (5th, optional) cached in VRAM -- machine dependent, measured by `bench`. cached_rows: the
    first rows that may take tier 5 (0: none; the MTP row never does). demand_rows: the first rows that may take tier 3 (loaded on
    demand, no VRAM of its own: the cache it is loaded into is set aside by the caller; the MTP row never does: its drafts load
    nothing), at the cost costs[5] when given, else COST_DEMAND. Returns (tier [R, E] uint8 with the values of
    native/q4_gpu.inc: 0 F1X4, 1 FV2 in VRAM, 2 FV2 on the host, 3 on demand, 4 F1XV, 5 cached; summary)."""
    sizes = np.asarray(sizes, np.float64); R, E, nf = sizes.shape; u = np.asarray(uses, np.float64)
    if u.shape[0] == R - 1: u = np.concatenate([u, np.full((1, E), u.mean())])
    if u.shape != (R, E): raise ValueError("uses: bad shape")
    u = u / max(u.sum(), 1e-30) * R                               # uses per token and per layer, comparable to a size in bytes
    cxv = float(costs[3]) if len(costs) > 3 else 1.0
    xc = bool(cached_rows) and nf > 2 and not unified; od = bool(demand_rows)
    ids = [0, 1, 2] + ([4] if nf > 2 else []) + ([5] if xc else []) + ([3] if od else [])     # tier value of each option
    s = np.stack([sizes[:, :, 0], sizes[:, :, 1], np.zeros((R, E))] + ([sizes[:, :, 2]] if nf > 2 else []) + ([np.zeros((R, E))] if xc else [])
                 + ([np.zeros((R, E))] if od else []), -1)   # VRAM bytes of each option
    c = np.array([costs[0], costs[1], costs[2]] + ([cxv] if nf > 2 else []) + ([float(costs[4]) if len(costs) > 4 else COST_CACHED] if xc else [])
                 + ([float(costs[5]) if len(costs) > 5 else COST_DEMAND] if od else []), np.float64)
    bad = np.zeros(s.shape, bool)
    if unified: bad[:, :, 2] = True                                 # one memory: no host tier
    if nf > 2: bad[:, :, 3] = sizes[:, :, 2] <= 0                   # F1XV not offered for this expert
    if xc: bad[:, :, 4] = sizes[:, :, 2] <= 0; bad[int(cached_rows):, :, 4] = True
    if od: bad[int(demand_rows):, :, -1] = True                    # the MTP block: never on demand

    def choose(lam):
        obj = u[:, :, None] * c[None, None, :] + lam * s; obj[bad] = np.inf
        k = obj.argmin(-1); return k, float(np.take_along_axis(s, k[:, :, None], -1).sum())

    k, used = choose(0.0)
    if used > vram_bytes:
        lo, hi = 0.0, 1.0
        while choose(hi)[1] > vram_bytes:
            hi *= 4.0
            if hi > 1e30: raise ValueError("the experts do not fit: %.2f GB of VRAM for at least %.2f GB" % (vram_bytes / 1e9, choose(hi)[1] / 1e9))
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if choose(mid)[1] > vram_bytes: lo = mid
            else: hi = mid
        k, used = choose(hi)
    t = np.array(ids, np.uint8)[k]
    share = {TIERS[v]: float(u[t == v].sum() / u.sum()) for v in ids if (t == v).any()}
    return t, dict(experts={TIERS[v]: int((t == v).sum()) for v in ids if (t == v).any()}, share_of_uses=share, vram_experts=used,
                   cout_relatif=float(sum(float(u[t == v].sum() / u.sum()) * c[n] for n, v in enumerate(ids))))


def free_ram():
    """Memory the host can still give (bytes). FORMIC_Q4_FREE_RAM_GB overrides it (measurements: a smaller machine simulated)."""
    import os, sys
    if os.environ.get("FORMIC_Q4_FREE_RAM_GB"): return float(os.environ["FORMIC_Q4_FREE_RAM_GB"]) * 1e9
    try:
        if sys.platform == "win32":
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tot", "avail", "tp", "ap", "tv", "av", "ax")]
            st = MS(); st.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)); return float(st.avail)
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                av = float(ln.split()[1]) * 1024.0
                try:
                    from ..planner import cgroup_memory
                    cg = cgroup_memory()                      # memory limit of a container or a unit: the host's figure does not apply
                    if cg: av = min(av, float(cg[1]))
                except Exception: pass
                return av
    except Exception: pass
    try: return float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) * 0.5
    except Exception: return 8e9


def default_counts(cache=None):
    """Selection counts used when none is given: a file of the cache (expert_counts.json, measured on this machine's usage),
    else the counts of the LUMEN pass shipped with the engine for the package F14."""
    import os
    for p in ((os.path.join(cache, "expert_counts.json") if cache else None), os.path.join(os.path.dirname(os.path.abspath(__file__)), "expert_counts_F14.json")):
        if p and os.path.exists(p): return p
    return None


COST_DEMAND = 8.0      # relative cost of a use of an expert loaded on demand (tier 3) on a Mac: found in its cache most of the time, else
                       # copied from the package (memory, or the SSD) at a stop of the pass (estimate; formic tune --placement measures it)
COST_CACHED = 2.0      # relative cost of a use of a cached expert (tier 5): mostly found in VRAM, sometimes copied over the bus (estimate, to measure)
XC_SHARE = 0.5         # share of the VRAM left for the experts given to the cache of tier 5 (the rest: the most used experts, placed once).
                       # Measured on the full model (RTX 3090 limited to 11.3 GB, sampled + MTP, 5 texts, 2026-12-12): 0.2 -> 85 tokens/s,
                       # 0.35 -> 91.5, 0.5 -> 95, 0.7 -> 91, 0.9 -> 86; limited to 15.5 GB: 0.35 -> 108.5, 0.5 -> 109.4
XC_MIN_SLOTS = 320     # slots the cache tries to have at least: one layer of a prompt-reading block selects up to 256 experts

FX_MARGIN = 0.8e9      # VRAM left over before every expert goes on the card in F1X4 (plan 'auto', see make_plan)
HOST_BASE = 4.5e9      # host memory of a loaded engine before any expert is kept there (measured: 3.8 GB on the full model, 2026-12-11)


def host_allowance(free, host_share=0.6):
    """Host memory the experts left out of VRAM may take, page-locked: host_share of the free memory, and never more than
    three quarters of it minus what the engine itself needs. On a 16 GB machine the first rule alone (7 GB of 12 free) left
    nothing for the engine and the system: the load ended in swap (2026-12-11). 12 GB free -> 4.5 GB; 28 -> 16.5; 64 -> 38."""
    return max(0.0, min(host_share * free, 0.75 * free - HOST_BASE))


def plan_cached(sizes, uses, left, n_layers, costs, allow, xc_share=XC_SHARE):
    """Plan with a cache of tier 5: a pool of slots takes xc_share of the VRAM left for the experts (at least XC_MIN_SLOTS slots
    when it can, never less than 64), the planner places the most used experts in the rest (F1X4 / F1XV / FV2 in VRAM) and
    the others are cached (tier 5) -- an F1XV copy of each in page-locked host memory, at most `allow` bytes; past that the
    least used of them are loaded on demand (tier 3, with a small cache of its own). Returns (tier, summary) or None when
    the card cannot take a pool of 64 slots."""
    R, E = sizes.shape[0], sizes.shape[1]
    slot = float(sizes[:n_layers, :, 2].max()) * 1.02 + 256
    if left < 64 * slot * 1.5: return None
    cache = max(xc_share * left, min(XC_MIN_SLOTS * slot, 0.6 * left))
    t, summ = plan_tiers(sizes, uses, left - cache, costs=costs, cached_rows=n_layers)
    u = uses if uses.shape[0] == R else np.concatenate([uses, np.full((1, E), uses.mean())])
    host = float(sizes[:, :, 2][t == 5].sum() + sizes[:, :, 1][t == 2].sum()); od = 0.0
    if host > allow:                                                # the host cannot keep them all: the least used go on demand
        i5 = np.argwhere(t == 5); order = np.argsort(u[t == 5])
        for k in order:
            if host <= allow: break
            r, e = i5[k]; t[r, e] = 3; host -= sizes[r, e, 2]
        od = max(96 * float(sizes[:n_layers, :, 1].max()) * 1.05, 0.25 * cache); cache -= od
        if cache < 64 * slot: return None
    share = {TIERS[k]: float(u[t == k].sum() / u.sum()) for k in range(6) if (t == k).any()}
    n5 = int((t == 5).sum())
    return t, dict(plan="tiers + cache" + (" + on demand" if od else ""), experts={TIERS[k]: int((t == k).sum()) for k in range(6) if (t == k).any()},
                   share_of_uses=share, host_pinned_bytes=host, xc_bytes=float(min(cache, (n5 + 8) * slot)), od_bytes=od,
                   xc_slots=int(min(cache, (n5 + 8) * slot) // slot), vram_for_experts=left)


def make_plan(M, kind, counts=None, vram_bytes=None, reserve_bytes=0.7e9, costs=(1.0, 4.0, 7.0, 1.0), unified=None, fixed_share=0.0, host_share=0.6, xc_share=None):
    """Plan for an open Q4Model (cache attached). kind:
      'fx' (None: every expert in F1X4), 'fv2', 'host', 'demand', 'xv', 'cache' (every expert in that tier; xv = F1XV, cache =
      F1XV cached in VRAM, tier 5);
      'tiers': the planner over F1X4 / F1XV / FV2 in VRAM / FV2 on the host;
      'cached': the planner with a cache of tier 5 (plan_cached);
      'auto-demand': the hottest experts at fixed width in `fixed_share` of the VRAM left for the experts, the others loaded on demand;
      'auto': 'fx' when everything fits; on unified memory 'tiers'; else 'cached' (the experts left out of the static part
              are cached in VRAM from page-locked host memory, at most host_share of its free memory, the least used past
              that loaded on demand); 'auto-demand' when the card cannot even take the cache.
    vram_bytes: VRAM for the weights (default: free memory of the device minus reserve_bytes). xc_share: share of the VRAM left
    for the experts given to the cache (default XC_SHARE, or FORMIC_Q4_XC_SHARE). Returns (plan or None, summary)."""
    import os, sys
    rows = M.n_layers + (1 if M.mtp_on else 0); E = M.c["n_exp"]
    if unified is None: unified = sys.platform == "darwin"
    if xc_share is None: xc_share = float(os.environ.get("FORMIC_Q4_XC_SHARE", XC_SHARE))
    if kind in (None, "fx"): return None, dict(plan="fx")
    if kind in ("fv2", "host", "demand", "xv", "cache"):
        t = np.full((rows, E), dict(fv2=1, host=2, demand=3, xv=4, cache=5)[kind], np.uint8)
        if kind == "cache" and rows > M.n_layers: t[M.n_layers:] = 0             # the MTP block is never cached
        return t, dict(plan=kind)
    sizes, other = M.expert_bytes()
    if vram_bytes is None:
        M.gpu_init(); vram_bytes = M.gpu_info()["free"] - reserve_bytes
    left = vram_bytes - other; counts = counts or default_counts(getattr(M, "cache", None))
    uses = load_counts(counts, M.c["n_layers"], E)[:M.n_layers] if counts else np.ones((M.n_layers, E))
    if kind == "cached":
        r = plan_cached(sizes, uses, left, M.n_layers, costs, host_allowance(free_ram(), host_share), xc_share)
        if r is None: raise ValueError("the card cannot take a cache of 64 experts")
        r[1].update(other_matrices_bytes=other); return r
    if kind == "auto":
        # every expert in F1X4 only with FX_MARGIN to spare: the plan fills the card to the byte and what the prompt reading
        # allocates as it goes (graphs, indexer buffers) is not in the estimate -- an RTX 3090 at a context of 40 960 kept
        # 0.4 GB by this estimate, loaded at 24 058 MiB and ran out of memory at a 32K prompt (16 Dec.; 0.4 GB of margin was
        # not enough); the cache plan reads it at ~2 000 tokens/s
        if other + sizes[:, :, 0].sum() <= vram_bytes - FX_MARGIN: return None, dict(plan="fx", vram_poids=float(other + sizes[:, :, 0].sum()))
        if not unified and sizes.shape[2] > 2:
            # the cache even when nearly every expert would fit on the card: measured 2026-12-12 on an RTX 3090 at the context
            # 'fit' (117 760 positions), the plan without a cache left 207 experts (0.09 % of the uses of the calibration counts)
            # in host memory and wrote code at 112-113 tokens/s; the cache (28 % of the uses) at 124-128: a text does not use the
            # experts the calibration counts say, and the cache follows the text
            r = plan_cached(sizes, uses, left, M.n_layers, costs, host_allowance(free_ram(), host_share), xc_share)
            if r is not None: r[1].update(other_matrices_bytes=other); return r
        if unified:
            try: t, summ = plan_tiers(sizes, uses, left, costs=costs, unified=True)
            except ValueError:
                # a Mac whose GPU share cannot hold every expert even compressed (16 to 24 GB): the most used ones stay on the GPU in
                # the formats that fit, the others are loaded on demand -- from the package (memory, or the SSD when macOS evicted
                # its pages) into a cache on the GPU, at a stop of the pass after each routing. Never the MTP block's.
                return plan_unified_demand(M, sizes, uses, left, other, costs)
            summ.update(plan="tiers", other_matrices_bytes=other, vram_for_experts=left, host_pinned_bytes=0.0); return t, summ
        t, summ = plan_tiers(sizes, uses, left, costs=costs, unified=unified); host = float(sizes[:, :, 1][t == 2].sum()); allow = host_allowance(free_ram(), host_share)
        if host <= allow:
            summ.update(plan="tiers", other_matrices_bytes=other, vram_for_experts=left, host_pinned_bytes=host); return t, summ
        # the host cannot keep page-locked everything left out of VRAM: the most used of those experts stay in host memory, the
        # coldest ones are loaded on demand in a small cache taken on the VRAM of the experts
        slot = float(sizes[:M.n_layers, :, 1].max()) * 1.05; cache = max(96 * slot, 0.10 * max(left, 0.0))
        if left - cache > 0:
            t, summ = plan_tiers(sizes, uses, left - cache, costs=costs, unified=False)
            u = uses if uses.shape[0] == rows else np.concatenate([uses, np.full((1, E), uses.mean())])
            i2 = np.argwhere(t == 2); order = np.argsort(u[t == 2]); pinned = float(sizes[:, :, 1][t == 2].sum()); n3 = 0
            for k in order:                                           # least used first
                if pinned <= allow: break
                r, e = i2[k]
                if r >= M.n_layers: continue                          # MTP experts are not cached on demand
                t[r, e] = 3; pinned -= sizes[r, e, 1]; n3 += 1
            share = {TIERS[k]: float(u[t == k].sum() / u.sum()) for k in range(5) if (t == k).any()}
            return t, dict(plan="tiers + on demand", experts={TIERS[k]: int((t == k).sum()) for k in range(5) if (t == k).any()}, share_of_uses=share, host_pinned_bytes=pinned,
                           od_bytes=cache, other_matrices_bytes=other, vram_for_experts=left)
        kind = "auto-demand"
    if kind == "tiers":
        t, summ = plan_tiers(sizes, uses, left, costs=costs, unified=unified); summ.update(plan="tiers", other_matrices_bytes=other, vram_for_experts=left); return t, summ
    if kind == "unified-demand":
        return plan_unified_demand(M, sizes, uses, left, other, costs)
    if kind == "auto-demand":
        u = uses if uses.shape[0] == rows else np.concatenate([uses, np.full((1, E), uses.mean())])
        t = np.full((rows, E), 3, np.uint8); budget = max(0.0, left) * fixed_share; order = np.argsort(-u, axis=None); used = 0.0; n0 = 0
        if rows > M.n_layers:                                         # the MTP block first, at fixed width: its drafts never load anything
            t[M.n_layers:] = 0; used = float(sizes[M.n_layers:, :, 0].sum()); n0 = int(E * (rows - M.n_layers))
        for k in order:
            r, e = divmod(int(k), E)
            if r >= M.n_layers: continue
            if used + sizes[r, e, 0] > budget: break
            t[r, e] = 0; used += sizes[r, e, 0]; n0 += 1
        return t, dict(plan="on demand", fixed_experts=n0, vram_fixed=used, vram_cache=left - used, other_matrices_bytes=other)
    raise ValueError("unknown plan " + str(kind))


def plan_unified_demand(M, sizes, uses, left, other, costs, cache_share=None):
    """Mac (unified memory) whose GPU share cannot hold every expert: a cache for the experts loaded on demand is set aside
    (FORMIC_Q4_OD_SHARE of the memory left for the experts, 12 % by default, at least 96 experts), then the tiers planner places
    the experts over F1X4 / F1XV / FV2 on the GPU and 'on demand' in the rest (the MTP block always on the GPU)."""
    import os
    E = M.c["n_exp"]; slot = float(sizes[:M.n_layers, :, 1].max()) * 1.05
    share = float(os.environ.get("FORMIC_Q4_OD_SHARE", "0.12")) if cache_share is None else cache_share
    cache = max(96 * slot, share * max(left, 0.0)); budget = left - cache
    mtp = float(sizes[M.n_layers:, :, 1].sum()) if sizes.shape[0] > M.n_layers else 0.0
    if budget < mtp + slot:
        raise ValueError("the model does not fit: %.2f GB of GPU memory for the weights, at least %.2f GB needed (the matrices %.2f GB, a cache of "
                         "experts %.2f GB, the MTP block %.2f GB)" % ((left + other) / 1e9, (other + 96 * slot + mtp + slot) / 1e9, other / 1e9, 96 * slot / 1e9, mtp / 1e9))
    t, summ = plan_tiers(sizes, uses, budget, costs=costs, unified=True, demand_rows=M.n_layers)
    summ.update(plan="tiers + on demand", od_bytes=cache, other_matrices_bytes=other, vram_for_experts=left)
    return t, summ
