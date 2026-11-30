#!/usr/bin/env python3
"""Read hv_bench.py's rows: Timbal's own clock (silence to first audio), its own counts (speculative started/discarded),
per arm and run; call-level resampled 95% intervals; extra LLM calls; turns later than baseline.

  python3 hv_read.py runs.jsonl > results.json
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    pos = q / 100 * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def boot(calls, stat, n=2000, seed=7):
    """95% interval of stat(list of turn values), resampling whole calls."""
    rnd = random.Random(seed)
    keys = list(calls)
    out = []
    for _ in range(n):
        vals = []
        for _k in keys:
            vals += calls[rnd.choice(keys)]
        if vals:
            out.append(stat(vals))
    out.sort()
    return [round(out[int(0.025 * len(out))]), round(out[int(0.975 * len(out)) - 1])]


def boot_diff(a_calls, b_calls, q, n=2000, seed=11):
    """95% interval of pct(b) - pct(a), the same calls resampled for both arms."""
    rnd = random.Random(seed)
    keys = [k for k in a_calls if k in b_calls]
    out = []
    for _ in range(n):
        pick = [rnd.choice(keys) for _ in keys]
        va = [x for k in pick for x in a_calls[k]]
        vb = [x for k in pick for x in b_calls[k]]
        if va and vb:
            out.append(pct(vb, q) - pct(va, q))
    out.sort()
    return [round(out[int(0.025 * len(out))]), round(out[int(0.975 * len(out)) - 1])]


def main():
    rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    failed = [r for r in rows if "failed" in r]
    rows = [r for r in rows if "failed" not in r]
    # only calls that completed in every arm and run, so every cell reads the same calls
    have = defaultdict(set)
    for r in rows:
        have[r["sid"]].add((r["arm"], r["rep"]))
    cells = sorted({(r["arm"], r["rep"]) for r in rows})
    sids = sorted(s for s, c in have.items() if c >= set(cells))
    by = {(r["arm"], r["rep"], r["sid"]): r for r in rows if r["sid"] in set(sids)}
    res = {"calls": len(sids), "failed_jobs": len(failed), "cells": {}}
    calls_of = {}
    for arm, rep in cells:
        calls, turns, replied, started, discarded, no_audio, errors = {}, 0, 0, 0, 0, 0, 0
        src = defaultdict(lambda: defaultdict(int))
        for s in sids:
            r = by[(arm, rep, s)]
            calls[s] = [t["silence_ms"] for t in r["turns"] if t["silence_ms"] is not None]
            for t in r["turns"]:
                turns += 1
                replied += t["replies"]
                started += t["spec_started"]
                discarded += t["spec_discarded"]
                no_audio += t["silence_ms"] is None
                for e in t.get("spec", []):
                    src[e["source"]][e["ev"]] += 1
            errors += len(r.get("errors") or [])
        allv = [x for v in calls.values() for x in v]
        calls_of[(arm, rep)] = calls
        res["cells"][f"{arm}_{rep}"] = {
            "turns": turns, "turns_timed": len(allv), "turns_no_audio": no_audio,
            "p50": round(pct(allv, 50)), "p50_ci": boot(calls, lambda v: pct(v, 50)),
            "p90": round(pct(allv, 90)), "p90_ci": boot(calls, lambda v: pct(v, 90)),
            "p95": round(pct(allv, 95)), "p95_ci": boot(calls, lambda v: pct(v, 95)),
            "mean": round(sum(allv) / len(allv)),
            "spec_started": started, "spec_discarded": discarded, "replies": replied,
            # every reply is one LLM call; every discarded attempt is one more (an upper bound: an attempt can be
            # cancelled before its request goes out)
            "llm_calls_per_turn": round((replied + discarded) / turns, 3),
            "by_source": {k: dict(v) for k, v in src.items()},
            "session_errors": errors,
        }
    reps = sorted({rep for _a, rep in cells})
    # pooled over the runs, and the difference with its interval
    for arm in ("base", "bell"):
        pooled = defaultdict(list)
        for rep in reps:
            for s, v in calls_of[(arm, rep)].items():
                pooled[s] += v
        calls_of[(arm, "all")] = pooled
        allv = [x for v in pooled.values() for x in v]
        res["cells"][f"{arm}_all"] = {"p50": round(pct(allv, 50)), "p50_ci": boot(pooled, lambda v: pct(v, 50)),
                                      "p90": round(pct(allv, 90)), "p90_ci": boot(pooled, lambda v: pct(v, 90)),
                                      "p95": round(pct(allv, 95)), "p95_ci": boot(pooled, lambda v: pct(v, 95)),
                                      "share_under_800ms": round(sum(x <= 800 for x in allv) / len(allv), 3),
                                      "mean": round(sum(allv) / len(allv)), "turns_timed": len(allv)}
    res["diff_bell_minus_base"] = {
        "p50": res["cells"]["bell_all"]["p50"] - res["cells"]["base_all"]["p50"],
        "p50_ci": boot_diff(calls_of[("base", "all")], calls_of[("bell", "all")], 50),
        "p90": res["cells"]["bell_all"]["p90"] - res["cells"]["base_all"]["p90"],
        "p90_ci": boot_diff(calls_of[("base", "all")], calls_of[("bell", "all")], 90),
        "p95": res["cells"]["bell_all"]["p95"] - res["cells"]["base_all"]["p95"],
        "p95_ci": boot_diff(calls_of[("base", "all")], calls_of[("bell", "all")], 95),
    }
    # call minutes: each run's wall time, per arm, and caller turns per minute of call
    for arm in ("base", "bell"):
        mins = sum(by[(arm, r, s)]["wall_secs"] for r in reps for s in sids) / 60
        nturns = sum(len(by[(arm, r, s)]["turns"]) for r in reps for s in sids)
        res["cells"][f"{arm}_all"]["call_minutes"] = round(mins, 1)
        res["cells"][f"{arm}_all"]["turns_per_call_minute"] = round(nturns / mins, 2)
    res["extra_llm_calls_per_turn"] = round(
        sum(res["cells"][f"bell_{r}"]["llm_calls_per_turn"] for r in reps) / len(reps)
        - sum(res["cells"][f"base_{r}"]["llm_calls_per_turn"] for r in reps) / len(reps), 3)
    # turns later (and sooner) than baseline in every run of both arms, as bench/table.py's later_turns() reads them
    later, sooner, read = [], [], 0
    for s in sids:
        nt = len(by[("base", reps[0], s)]["turns"])
        for i in range(nt):
            a = [by[("base", r, s)]["turns"][i]["silence_ms"] for r in reps]
            b = [by[("bell", r, s)]["turns"][i]["silence_ms"] for r in reps]
            if None in a + b:
                continue
            read += 1
            if min(b) > max(a):
                later.append({"sid": s, "k": by[("base", reps[0], s)]["turns"][i]["k"], "by_ms": round(min(b) - max(a))})
            if max(b) < min(a):
                sooner.append(round(min(a) - max(b)))
    later.sort(key=lambda x: x["by_ms"])
    sooner.sort()
    res["later_than_base_every_run"] = {"turns": len(later), "of": read,
                                        "median_ms": later[len(later) // 2]["by_ms"] if later else None, "list": later}
    res["sooner_than_base_every_run"] = {"turns": len(sooner), "of": read,
                                         "median_ms": sooner[len(sooner) // 2] if sooner else None}
    # the same rule between the two baseline runs: how often noise alone reads as "later"
    if len(reps) >= 2:
        n_noise = 0
        rd = 0
        for s in sids:
            for i in range(len(by[("base", reps[0], s)]["turns"])):
                a, b = by[("base", reps[0], s)]["turns"][i]["silence_ms"], by[("base", reps[1], s)]["turns"][i]["silence_ms"]
                if a is None or b is None:
                    continue
                rd += 1
                n_noise += (b > a)
        res["base_run2_later_than_run1"] = {"turns": n_noise, "of": rd}
    json.dump(res, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
