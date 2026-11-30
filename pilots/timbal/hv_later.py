#!/usr/bin/env python3
"""The turns later than baseline in every run (hv_read.py's list): each one's speculative timeline, both arms, and a
count of how the Bell arm's turn was decided.

  python3 hv_later.py runs.jsonl results.json [n_to_print]
"""
import collections
import json
import sys

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
by = {(r["arm"], r["rep"], r["sid"]): r for r in rows if "turns" in r}
later = json.load(open(sys.argv[2]))["later_than_base_every_run"]["list"]
show = int(sys.argv[3]) if len(sys.argv) > 3 else 12


def turn(arm, rep, sid, k):
    return next(x for x in by[(arm, rep, sid)]["turns"] if x["k"] == k)


def timeline(t):
    out = []
    for e in t["spec"]:
        s = f'{e["ev"]}:{e["source"]}@{e["ms"]:.0f}'
        if e["ev"] == "discard":
            s += f'({e.get("reason", "")})'
        out.append(s)
    return " | ".join(out)


for L in later[-show:]:
    for arm in ("base", "bell"):
        t = turn(arm, 1, L["sid"], L["k"])
        print(arm, L["sid"][:8], L["k"], t["silence_ms"], t["commit_ms"], timeline(t)[:500])
    print()

pat = collections.Counter()
for L in later:
    for rep in (1, 2):
        t = turn("bell", rep, L["sid"], L["k"])
        conf = [e["source"] for e in t["spec"] if e["ev"] == "confirm"]
        bell_disc = [e.get("reason") for e in t["spec"] if e["ev"] == "discard" and e["source"] == "bell"]
        pat[(conf[-1] if conf else "none", tuple(sorted(set(bell_disc))))] += 1
for k, v in pat.most_common():
    print(v, k)
