#!/usr/bin/env python3
"""Cut the Harper Valley test calls into caller turns, for feeding into Timbal's own voice session in real time.

A caller turn is every caller segment between two agent segments of the dataset's transcript. Its clip runs from 0.2 s
before its first word to the end of its last word (the dataset's word timings), so the silence Timbal's clock measures
starts where the caller stopped speaking. Audio: the dataset's caller channel, 8 kHz PCM16, resampled later by Timbal's
own resampler as its benchmark does. Writes <out>/clips/<sid>_<k>.pcm8k and <out>/calls.json (no audio is kept in git).

The Gridspace-Stanford Harper Valley dataset, CC BY 4.0: https://github.com/cricketclub/gridspace-stanford-harper-valley

  python3 hv_clips.py --hvb hvb --sids sids84.txt --out hv
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import wave

LEAD_S = 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hvb", required=True)
    ap.add_argument("--sids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hvb, out = pathlib.Path(a.hvb), pathlib.Path(a.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    calls, missing = [], []
    for sid in pathlib.Path(a.sids).read_text().split():
        wav, tr = hvb / f"data/audio/caller/{sid}.wav", hvb / f"data/transcript/{sid}.json"
        if not wav.exists() or not tr.exists():
            missing.append(sid)
            continue
        with wave.open(str(wav)) as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2, sid
            rate, pcm = w.getframerate(), w.readframes(w.getnframes())
        # A segment that is only a tag ("[noise]") is no one's words: left out.
        segs = sorted((s for s in json.loads(tr.read_text())
                       if re.sub(r"\[[^\]]*\]", "", s.get("human_transcript") or "").strip()), key=lambda s: s["offset_ms"])
        groups: list[list[dict]] = []
        prev_role = None
        for s in segs:
            if s["speaker_role"] == "caller":
                if prev_role != "caller":
                    groups.append([])
                groups[-1].append(s)
            prev_role = s["speaker_role"]
        turns = []
        for k, g in enumerate(groups):
            start = g[0]["offset_ms"] + (g[0]["word_offsets_ms"] or [0])[0]
            ends = [s["offset_ms"] + (s["word_offsets_ms"][-1] + s["word_durations_ms"][-1] if s["word_offsets_ms"] else s["duration_ms"]) for s in g]
            end = max(ends)
            a0 = max(0, int((start / 1000 - LEAD_S) * rate)) * 2
            a1 = min(len(pcm), int(end / 1000 * rate) * 2)
            if a1 - a0 < int(0.2 * rate) * 2:
                continue
            name = f"{sid}_{k}.pcm8k"
            (out / "clips" / name).write_bytes(pcm[a0:a1])
            turns.append({"k": k, "clip": name, "start_ms": start, "end_ms": end, "secs": round((a1 - a0) / 2 / rate, 3),
                          "text": " ".join(s.get("human_transcript") or s.get("transcript") or "" for s in g)})
        calls.append({"sid": sid, "rate": rate, "turns": turns})
    (out / "calls.json").write_text(json.dumps({"source": "gridspace-stanford-harper-valley@0bd721e (CC BY 4.0)",
                                                "lead_s": LEAD_S, "calls": calls, "missing": missing}, indent=1))
    n = sum(len(c["turns"]) for c in calls)
    print(f"HV_CLIPS_OK calls={len(calls)} turns={n} caller_secs={sum(t['secs'] for c in calls for t in c['turns']):.0f} missing={missing}")


if __name__ == "__main__":
    main()
