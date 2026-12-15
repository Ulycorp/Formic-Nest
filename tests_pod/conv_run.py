"""Many conversations on one Formic V2 server (formic.api Engine + Q4Backend, in process, greedy, exact reading).

Conversations share a system prefix and grow turn by turn (prompt of turn t+1 = prompt of turn t + its answer + a new chunk);
their final lengths are spread from --min-len to --max-len. Two orders:
  alone        each conversation runs all its turns before the next one starts (the reference: a conversation never leaves
               its state between its turns);
  interleaved  round robin, one turn of each conversation in turn (what several agents do to one server).
Writes, per (conversation, turn): the answer tokens, the slot, the prefix mode, the tokens read, the times. conv_compare.py
then checks that the answers are the same token for token and reports what was read again.

  FORMIC_NATIVE_LIB=<lib> python -B tests_pod/conv_run.py --root <engine tree> --pkg <paquet> --cache <cache> --mode interleaved \
      --slots 2 --park-gb auto --out f.json
--root selects the engine tree imported (the base build or the new one), so the same scenario runs on both.
"""
import argparse, json, os, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--pkg", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--mode", choices=["alone", "interleaved"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--slots", default=None); ap.add_argument("--slot-ctx", type=int, default=None); ap.add_argument("--park-gb", default="auto")
    ap.add_argument("--park-dir", default=None); ap.add_argument("--ctx", type=int, default=40960)
    ap.add_argument("--convs", type=int, default=8); ap.add_argument("--turns", type=int, default=4); ap.add_argument("--sys", type=int, default=2000)
    ap.add_argument("--min-len", type=int, default=2000); ap.add_argument("--max-len", type=int, default=30000); ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--fast", action="store_true", help="the default (fast) prompt reading instead of the exact one")
    ap.add_argument("--layers", type=int, default=None, help="tests only: truncated graph"); ap.add_argument("--plan", default="auto"); ap.add_argument("--od-gb", type=float, default=0.0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.root))
    if not a.fast: os.environ["FORMIC_Q4_READ_TC"] = "0"                 # exact reading (comparable token for token); --fast: the default
    os.environ.setdefault("FORMIC_FX_CACHE", "1")
    import numpy as np
    from formic.api.engine import Engine
    from formic.api.backend_q4 import Q4Backend
    from formic.api.types import Request, Sampling
    import formic.api.backend_q4 as bq
    opts = dict(profile="off", layers=a.layers, plan=a.plan, od_gb=a.od_gb, side_ctx=a.slot_ctx, slots=None if a.slots in (None, "auto") else int(a.slots), slot_ctx=a.slot_ctx,
                park_gb=None if a.park_gb == "auto" else float(a.park_gb), park_dir=a.park_dir)
    t0 = time.time(); logs = []
    be = Q4Backend(a.pkg, a.cache, backend="auto", ctx_size=a.ctx, options=opts, log=logs.append)
    api = Engine.from_backend(be, log=logs.append, options=dict(profile="off")); load_s = time.time() - t0
    rng = np.random.default_rng(a.seed); system = [int(x) for x in rng.integers(1000, 100000, a.sys)]
    lens = [int(a.min_len + (a.max_len - a.min_len) * i / max(1, a.convs - 1)) for i in range(a.convs)]
    chunks = {i: [[int(x) for x in rng.integers(1000, 100000, max(8, (lens[i] - a.sys) // a.turns))] for _ in range(a.turns)] for i in range(a.convs)}
    tok = be.tok; asst = [tok.im_start] + list(tok._asst); end = [tok.im_end]     # every prompt ends with an assistant turn header
    body = {i: list(system) for i in range(a.convs)}; prompt = {}; res = []
    order = [(i, t) for i in range(a.convs) for t in range(a.turns)] if a.mode == "alone" else [(i, t) for t in range(a.turns) for i in range(a.convs)]
    t_all = time.time()
    for i, t in order:
        body[i] = body[i] + chunks[i][t]; prompt[i] = body[i] + asst
        r = Request(prompt_ids=list(prompt[i]), max_tokens=a.gen, sampling=Sampling(greedy=True), speculation="auto")
        t1 = time.time(); h = api.submit(r) if hasattr(api, "submit") else None
        if h is None: d = api.generate(r).data
        else:
            try: d = h.result().data
            except Exception:
                print("TRACE", (h.final.data.get("trace") if h.final is not None else None), flush=True); raise
        dt = time.time() - t1
        ans = [int(x) for x in d["token_ids"]]; st = d.get("stats") or {}
        res.append(dict(conv=i, turn=t, prompt_len=len(prompt[i]), answer=ans, slot=st.get("slot"), mode=st.get("prefix_mode"),
                        read=st.get("prefill_tokens"), prefill_s=round(st.get("prefill_s", 0.0), 3), wall_s=round(dt, 3)))
        print(f"conv {i} turn {t}: prompt {len(prompt[i])}, read {st.get('prefill_tokens')}, {st.get('prefix_mode')} in {st.get('slot')}, "
              f"{dt:.1f} s, answer {ans[:4]}", flush=True)
        body[i] = prompt[i] + ans + end                                        # the answer comes back in the next prompt
    info = be.info()
    json.dump(dict(mode=a.mode, root=os.path.abspath(a.root), lib=os.environ.get("FORMIC_NATIVE_LIB"), options=opts, load_s=load_s,
                   total_s=time.time() - t_all, results=res, info=info, has_parking=hasattr(bq, "Q4Parked")), open(a.out, "w"), indent=1, default=str)
    print(f"total {time.time() - t_all:.0f} s; tokens read {sum(x['read'] or 0 for x in res)}; {json.dumps(info.get('prefix_reuse'))}", flush=True)
    api.close()


if __name__ == "__main__":
    main()
