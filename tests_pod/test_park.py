"""Parking of decoding states (fm_q4_state_park / fm_q4_state_unpark): a conversation saved whole to host memory and put back
into another state must go on exactly as if it had never left its own state.

For each graph (GPU, and CPU with --cpu): two identical conversations are read and answered in states A and B (same tokens,
greedy); B is parked, scrambled (reset and fed other tokens), and its parked copy is put back into a THIRD state C of another
capacity (and, on the GPU, another reading block); then A, C and B (unparked again) read the same next turn and answer it.
Checks: the logits of a verification pass are bit-identical, the greedy answers with drafts are the same tokens, positions and
MTP entries match. Also measured: park / unpark time and size.

  synthetic package (any machine):  python -B tests_pod/test_park.py --synth /root/q4_synth/mid [--cpu]
  real package (pod):               python -B tests_pod/test_park.py --pkg <paquet> --cache <cache> [--n1 30000]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("FORMIC_Q4_READ_TC", "0")             # bit-for-bit checks: exact reading
from formic.q4 import native as q4n
from formic.q4.engine import run_generation


def open_synth(d, threads=0):
    from formic.q4.ple_table import PleTable
    from formic.q4.prepare import prepare
    cfg = os.path.join(d, "config.json"); core = os.path.join(d, "coeur"); mdir = os.path.join(d, "mtp"); cache = os.path.join(d, "cache")
    tc = json.load(open(cfg))["text_config"]
    if not os.path.exists(os.path.join(cache, "fv1", "fv1_report.json")):
        prepare(core, cache, cfg, threads=threads, mtp_dir=mdir, log=lambda *a: None)
    M = q4n.Q4Model(core, cache, cfg, threads=threads, mtp_dir=mdir); M.open_cache()
    T = PleTable(os.path.join(d, "table_ple"), dim=tc["ple_embed_dim"] // ((tc["ngram_size"] - 1) * tc["heads_per_ngram"]))
    if not os.path.exists(T.cache_path + ".json"): T.build_cache(threads=4, log=None)
    T.open(); M.ple_open(T)
    return M


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synth", default=None); ap.add_argument("--pkg", default=None); ap.add_argument("--cache", default=None)
    ap.add_argument("--cpu", action="store_true", help="also check the CPU graph (synthetic package only: the CPU graph of the real model is very slow)")
    ap.add_argument("--n1", type=int, default=3000, help="tokens of the first turn"); ap.add_argument("--n2", type=int, default=600, help="tokens of the next turn")
    ap.add_argument("--gen", type=int, default=24); ap.add_argument("--out", default=None)
    a = ap.parse_args(); res = {}; ok = True

    def check(name, cond, info=None):
        nonlocal ok; ok = ok and bool(cond); res[name] = dict(ok=bool(cond), info=info)
        print(("PASS " if cond else "FAIL ") + name, "" if info is None else json.dumps(info, default=str)[:300], flush=True)

    if a.synth:
        M = open_synth(a.synth); gpu_name = M.gpu_graph(); eng = None
    else:
        from formic.q4.engine import Q4Engine
        eng = Q4Engine(a.pkg, a.cache, gpu=True, ctx=max(8192, a.n1 + a.n2 + 4 * a.gen + 4096), side_ctx=0, log=lambda *x: None); M = eng.m; gpu_name = eng.device
    if not q4n.Q4State.can_park(): print("FAIL: the native library has no fm_q4_state_park"); return 1
    V = M.vocab; rng = np.random.default_rng(11)
    t1 = [int(x) for x in rng.integers(10, V - 10, a.n1)]; t2 = [int(x) for x in rng.integers(10, V - 10, a.n2)]; junk = [int(x) for x in rng.integers(10, V - 10, 700)]
    depth = 1 if M.mtp_on else 0
    gen = lambda S, toks: run_generation(M, S, toks, a.gen, 0.0, 1.0, 0, 0.0, 0, depth, set())

    def one(gpu, cap):
        M.gpu_enable(gpu); tag = "GPU" if gpu else "CPU"
        A = M.new_state(cap); B = M.new_state(cap); C = M.new_state(cap + 1024)
        if gpu: C.set_read_block(64)                           # another reading block than A and B
        oa, _, fa = gen(A, t1); ob, _, fb = gen(B, t1)
        check(f"{tag} : first turn identical in A and B", oa == ob and fa == fb, dict(tokens=oa[:6]))
        p0 = B.pos; m0 = B.mtp_n; t0 = time.perf_counter(); blob = B.park(); tp = time.perf_counter() - t0
        B.reset(); gen(B, junk)                                # B now holds another conversation
        t0 = time.perf_counter(); pc = C.unpark(blob); tu = time.perf_counter() - t0
        check(f"{tag} : unpark gives back position and MTP entries", pc == p0 and C.pos == p0 and C.mtp_n == m0, dict(pos=p0, mtp=m0, pos_c=C.pos, mtp_c=C.mtp_n))
        res[f"{tag}_park"] = dict(bytes=int(blob.nbytes), positions=p0, park_s=round(tp, 4), unpark_s=round(tu, 4), mb_per_kpos=round(blob.nbytes / 1e6 / max(1, p0) * 1000, 2))
        print(f"   {tag} park {blob.nbytes / 1e6:.1f} MB for {p0} positions: park {tp * 1e3:.0f} ms, unpark {tu * 1e3:.0f} ms", flush=True)
        # next turn: A (never parked), C (unparked into another state), B (unparked back into its own state after the scramble)
        B.unpark(blob)
        outs = {}
        for nm, S in (("A", A), ("C", C), ("B", B)): outs[nm] = gen(S, t2)
        check(f"{tag} : next turn, same answer in the never-parked state and the unparked ones",
              outs["A"][0] == outs["C"][0] == outs["B"][0] and outs["A"][2] == outs["C"][2] == outs["B"][2], dict(A=outs["A"][0][:8], C=outs["C"][0][:8], B=outs["B"][0][:8]))
        probe = [int(x) for x in rng.integers(10, V - 10, 3)]; lg = {}
        for nm, S in (("A", A), ("C", C), ("B", B)): lg[nm] = S.verify(probe); S.commit(0)
        same = all(np.array_equal(lg["A"].view(np.uint32), lg[k].view(np.uint32)) for k in ("C", "B"))
        check(f"{tag} : logits of a verification pass bit-identical after unpark", same, dict(argmax=[int(x) for x in lg["A"].argmax(-1)]))
        # a parked state that does not fit is refused (no silent truncation)
        D = M.new_state(max(16, p0 // 2))
        try: D.unpark(blob); refused = False
        except RuntimeError: refused = True
        check(f"{tag} : a state too small refuses the parked conversation", refused)
        for S in (A, B, C, D): S.close()

    one(True, a.n1 + a.n2 + 4 * a.gen + 1024)
    if a.cpu and a.synth: one(False, a.n1 + a.n2 + 4 * a.gen + 1024)
    M.gpu_enable(True)
    print("RESULT:", "all pass" if ok else "FAILURES", flush=True)
    if a.out: json.dump(dict(ok=ok, gpu=gpu_name, checks=res), open(a.out, "w"), indent=1, default=str)
    if eng is not None: eng.close()
    else: M.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
