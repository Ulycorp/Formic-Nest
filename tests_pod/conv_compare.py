"""Compare runs of conv_run.py: the answers must be the same token for token (the reference first); prints what each run read.

  python -B tests_pod/conv_compare.py ref.json other.json [more.json ...]
"""
import json, sys


def main():
    runs = [json.load(open(p)) for p in sys.argv[1:]]; ref = runs[0]; ok = True
    key = lambda r: {(x["conv"], x["turn"]): x for x in r["results"]}
    R = key(ref)
    for p, r in zip(sys.argv[1:], runs):
        K = key(r); diff = [k for k in R if k not in K or K[k]["answer"] != R[k]["answer"]]
        read = sum(x["read"] or 0 for x in r["results"]); modes = {}
        for x in r["results"]: modes[x["mode"]] = modes.get(x["mode"], 0) + 1
        same = not diff
        ok = ok and same
        print(("SAME " if same else "DIFF ") + f"{p} ({r['mode']}, slots {r['options'].get('slots')}, park {r['options'].get('park_gb')}): "
              f"{len(r['results'])} answers, {len(diff)} different {sorted(diff)[:6]}; tokens read {read}; total {r['total_s']:.0f} s; modes {modes}; "
              f"parking {json.dumps((r.get('info') or {}).get('parking'))}", flush=True)
    print("RESULT:", "same answers everywhere" if ok else "DIFFERENT ANSWERS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
