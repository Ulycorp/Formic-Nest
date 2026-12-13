"""Per-pass profile of the generation loop (R0 v3 / RTX 3090, task A0).

One row per pass (speculative pass with MTP, or one token of plain decoding). Host clocks (time.perf_counter) split the
pass into the Python / native calls made by Engine; the native profile counters (fm_prof_*) give, for the same pass, the
time blocked in GPU synchronisations, the CPU embedding, the lm_head + logits download, the device selection (top-k),
the number of kernel launches / synchronisations and the bytes moved between host and device.

Reading a row: wall = sum of the host parts + other_py. In a native call, the time NOT spent in gpu_sync_wait is host
work (kernel launches, embedding, RoPE tables, buffers): if it dominates, the pass is host-bound (launches, Python);
if gpu_sync_wait dominates, the GPU is the bottleneck. Profiling level 0 adds two clock reads per phase and two
fm_prof_get calls per pass (~0.1 ms): it does not change any result."""
import time

HOST_KEYS = ["sample_py", "draft_native", "draft_py", "tree_py", "verify_native", "accept_py", "commit_native"]
NATIVE_PHASES = ["embed", "lm_head", "mtp", "spec_commit", "gpu_sync_wait", "select", "forward", "launch_host"]
NATIVE_COUNTERS = ["launches", "syncs", "h2d_bytes", "d2h_bytes"]
LABELS = dict(sample_py="tirage Python", draft_native="brouillons (natif)", draft_py="brouillons (Python)", tree_py="arbre (Python)",
              verify_native="vérification (natif)", accept_py="acceptation (Python)", commit_native="commit (natif)",
              other_py="reste (Python)")


class PassProfiler:
    def __init__(self, model):
        self.m = model
        self.rows = []
        self.cur = None
        model.prof_reset()

    def _snap(self):
        p = self.m.prof_get()
        d = {k: p["phases"].get(k, 0.0) for k in NATIVE_PHASES}
        d.update({k: p["counters"].get(k, 0.0) for k in NATIVE_COUNTERS})
        return d

    def begin(self):
        self.cur = dict.fromkeys(HOST_KEYS, 0.0)
        self.cur["draft_steps"] = 0
        self.n0 = self._snap()
        self.t0 = time.perf_counter()

    def add(self, key, dt):
        if self.cur is not None:
            self.cur[key] += dt

    def step(self):
        if self.cur is not None:
            self.cur["draft_steps"] += 1

    def end(self, tokens, nodes=1):
        if self.cur is None:
            return
        wall = time.perf_counter() - self.t0
        n1 = self._snap()
        row = dict(self.cur, wall=wall, tokens=int(tokens), nodes=int(nodes))
        row["other_py"] = wall - sum(self.cur[k] for k in HOST_KEYS)
        for k in NATIVE_PHASES + NATIVE_COUNTERS:
            row["n_" + k] = n1[k] - self.n0[k]
        self.rows.append(row)
        self.cur = None

    def summary(self):
        """means per pass (seconds / counts) over the recorded passes, + totals"""
        R = self.rows
        if not R:
            return None
        n = len(R)
        keys = [k for k in R[0] if isinstance(R[0][k], (int, float))]
        mean = {k: sum(r[k] for r in R) / n for k in keys}
        tok = sum(r["tokens"] for r in R)
        return dict(passes=n, tokens=tok, tokens_per_pass=tok / n, mean=mean,
                    host_bound_share=(mean["wall"] - mean["n_gpu_sync_wait"]) / mean["wall"] if mean["wall"] > 0 else None)

    def line(self):
        s = self.summary()
        if not s:
            return "── profil par passe : aucune passe"
        m = s["mean"]; ms = lambda k: 1e3 * m[k]
        parts = " + ".join(f"{LABELS[k]} {ms(k):.1f}" for k in HOST_KEYS + ["other_py"] if m.get(k, 0) > 5e-5)
        return (f"── profil par passe ({s['passes']} passes, {s['tokens_per_pass']:.2f} tok/passe, {m['draft_steps']:.2f} pas de brouillon) : "
                f"{ms('wall'):.1f} ms = {parts} │ natif : attente GPU {ms('n_gpu_sync_wait'):.1f} ms, embedding CPU {ms('n_embed'):.2f} ms, "
                f"lm_head+logits {ms('n_lm_head'):.1f} ms, sélection GPU {ms('n_select'):.2f} ms, {m['n_launches']:.0f} lancements "
                f"({ms('n_launch_host'):.1f} ms hôte), "
                f"{m['n_syncs']:.1f} synchros, D→H {m['n_d2h_bytes'] / 1e6:.2f} Mo, H→D {m['n_h2d_bytes'] / 1e6:.2f} Mo │ "
                f"part hôte (hors attente GPU) {100 * (s['host_bound_share'] or 0):.0f} %")
