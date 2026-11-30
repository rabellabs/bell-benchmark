#!/usr/bin/env python3
"""On turns where Bell did nothing in the Bell arm (no Bell attempt in that turn), is that arm slower than baseline?
If so, the cost is the load Bell's other attempts add (LLM and TTS requests), not the turn's own path.

  python3 hv_untouched.py runs.jsonl
"""
import json
import random
import statistics
import sys

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
by = {(r["arm"], r["rep"], r["sid"]): r for r in rows if "turns" in r}
sids = sorted({s for (_a, _r, s) in by})
diffs, n_touched, per_call = [], 0, {}
for s in sids:
    for rep in (1, 2):
        if ("base", rep, s) not in by or ("bell", rep, s) not in by:
            continue
        for ta, tb in zip(by[("base", rep, s)]["turns"], by[("bell", rep, s)]["turns"]):
            if ta["silence_ms"] is None or tb["silence_ms"] is None:
                continue
            if any(e["source"] == "bell" for e in tb["spec"]):
                n_touched += 1
                continue
            d = tb["silence_ms"] - ta["silence_ms"]
            diffs.append(d)
            per_call.setdefault(s, []).append(d)


def boot_median(calls, n=2000, seed=5):
    rnd, keys, out = random.Random(seed), list(calls), []
    for _ in range(n):
        v = [x for k in (rnd.choice(keys) for _ in keys) for x in calls[k]]
        out.append(statistics.median(v))
    out.sort()
    return [round(out[int(0.025 * n)]), round(out[int(0.975 * n) - 1])]


print(json.dumps({
    "turns_bell_untouched": len(diffs), "turns_bell_acted": n_touched,
    "median_diff_ms_bell_minus_base": round(statistics.median(diffs)), "median_diff_ci": boot_median(per_call),
    "mean_diff_ms": round(sum(diffs) / len(diffs)),
    "share_bell_slower": round(sum(d > 0 for d in diffs) / len(diffs), 3),
}, indent=1))
