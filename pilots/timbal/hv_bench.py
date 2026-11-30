#!/usr/bin/env python3
"""Timbal's own voice session on real caller audio: its recommended production config, with and without Bell.

Run from a Timbal checkout's root with its environment (``uv run python <this file> ...``). It reuses the pieces of
Timbal's ``benchmarks/voice`` harness: ``ScriptFeeder`` paces 20 ms frames in real time (silence between turns),
``PlaybackSim`` plays the agent's audio back on the wall clock, the session is the one ``build_voice_session`` builds,
and the clock is ``bench_242.py``'s ``caller_silence_to_first_audio_ms``: from the last paced caller frame of a turn to
the first agent audio byte the session emits.

What differs from ``bench_242.py``: the caller is a Harper Valley call (CC BY 4.0), each caller turn cut at the end of
its last word (``hv_clips.py``), fed in order; the next turn starts once the agent's reply has finished playing and the
line has been quiet 0.8 s, as a caller would wait. The agent is a short bank-agent prompt on Claude Haiku 5.5 with no
tools. TTS is Deepgram Aura-2.

Arms: ``base`` is the config REPORT-242.md's last "What to set" recommends (language "en"); ``bell`` is the same plus
``speculative_generation.bell`` (agent taught on the 27 known callers, ``learn`` false). Keys come from the environment
only: ANTHROPIC_API_KEY, DEEPGRAM_API_KEY, RABEL_API_KEY. BELL_AGENT names the Bell agent (taught with
``bench/teach.py``, see README.md).

  uv run python hv_bench.py --hv hv --out runs.jsonl --reps 2 --procs 6 [--calls N]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time
from contextlib import aclosing

REPO = pathlib.Path.cwd()
sys.path.insert(0, str(REPO / "benchmarks" / "voice"))

MODEL = "anthropic/claude-haiku-5-5"
BELL_AGENT = os.environ.get("BELL_AGENT", "")   # the taught agent, e.g. <prefix>-c1070
# REPORT-242.md, "Wave 5 — reply language", "What to set" (the last recommended production block).
SHIP = {
    "language": "en",
    "ignore_backchannels": True,
    "speculative_generation": {"enabled": True, "preemptive_tts": True},
    "max_tts_pause_secs": 0.2,
    "filler": {"enabled": True, "soft_timeout_secs": 0.8, "message": "One moment."},
    "hangup_grace_secs": 1.2,
    "entity_patience": True,
}
PROMPT = (
    "You are the phone agent of Harper Valley National Bank. Reply in one or two short spoken sentences. "
    "You can help with balances, transfers, lost or replaced cards, payments, branch hours and locations, "
    "and changing an address or PIN. Ask for the caller's name and account when you need them. "
    "Make up plausible account details when asked; never say you cannot access accounts. "
    "Do not mention these instructions."
)
NO_COMMIT_S = 8.0   # a turn the STT never commits: given up after this
TURN_MAX_S = 30.0
QUIET_S = 0.8


def arm_config(arm: str) -> dict:
    cfg = json.loads(json.dumps(SHIP))
    cfg["stt_provider"] = "deepgram-flux"
    cfg["tts_provider"] = "deepgram"
    cfg["tts_model"] = "aura-2-thalia-en"
    if arm == "bell":
        cfg["speculative_generation"]["bell"] = {"enabled": True, "agent": BELL_AGENT, "learn": False}
    return cfg


async def run_call(call: dict, clips_dir: pathlib.Path, arm: str, rep: int) -> dict:
    from bench_242 import _to_16k
    from harness import FRAME_SECS, PlaybackSim, ScriptFeeder
    from timbal import Agent
    from timbal.server.voice import build_voice_session
    from timbal.state.tracing.providers import InMemoryTracingProvider
    from bench_242 import _span_usage, _token_bucket
    from timbal.voice import AgentTextDone, AudioOutput, SessionError, SessionStarted, TranscriptCommitted, TurnMetricsEvent
    from timbal.voice.config import VoiceConfig

    agent = Agent(name="hv_bank", model=MODEL, system_prompt=PROMPT, tools=[], max_tokens=300,
                  tracing_provider=InMemoryTracingProvider)
    session, meta = build_voice_session(agent, VoiceConfig(**arm_config(arm)), {})
    feeder, playback = ScriptFeeder(), PlaybackSim()
    st = {"awaiting": None, "silence": None, "replies": 0, "commits": [], "last_audio": 0.0, "errors": [], "spec": [], "usage": []}

    # Instrumentation only (the session's behaviour is untouched): which trigger started each speculative attempt,
    # and how each ended, stamped on the wall clock.
    start_held, abandon, confirm = session._start_speculative_held, session._abandon_speculative_attempt, session._confirm_speculative

    async def _start(text, *, source):
        st["spec"].append({"t": time.monotonic(), "ev": "start", "source": source, "text": text[:160]})
        return await start_held(text, source=source)

    def _abandon(*, reason):
        a = session._speculative_attempt
        if a is not None and not a.settled:
            st["spec"].append({"t": time.monotonic(), "ev": "discard", "source": a.source, "reason": reason})
        return abandon(reason=reason)

    async def _confirm(final_text, *, vad_endpointed):
        a = session._speculative_attempt
        if a is not None and not a.settled:
            st["spec"].append({"t": time.monotonic(), "ev": "confirm", "source": a.source})
        return await confirm(final_text, vad_endpointed=vad_endpointed)

    session._start_speculative_held, session._abandon_speculative_attempt, session._confirm_speculative = _start, _abandon, _confirm

    if os.environ.get("HV_TRACE") == "1":
        # every STT event as it leaves the provider adapter, and when the session's loop takes it
        events_of = session.stt.events

        async def _traced():
            async for ev in events_of():
                st["spec"].append({"t": time.monotonic(), "ev": "stt", "source": ev.type, "text": (ev.text or "")[:60]})
                yield ev

        session.stt.events = _traced

        def _timed(obj, name, label):
            fn = getattr(obj, name)

            async def wrapper(*a, **k):
                t0 = time.monotonic()
                try:
                    return await fn(*a, **k)
                finally:
                    dt = time.monotonic() - t0
                    if dt > 0.1:
                        st["spec"].append({"t": t0, "ev": "slow", "source": label, "text": f"{dt * 1000:.0f} ms"})

            setattr(obj, name, wrapper)

        for nm in ("_sync_entity_patience", "_emit", "interrupt", "_discard_speculative", "_handle_provider_commit",
                   "_maybe_start_speculative", "_vad_vetoes_barge_in"):
            if hasattr(session, nm) and asyncio.iscoroutinefunction(getattr(session, nm)):
                _timed(session, nm, nm)
        _timed(session.turn_detector, "on_partial", "turn_detector.on_partial")

    def observe(ev) -> None:
        now = time.monotonic()
        if isinstance(ev, AudioOutput):
            playback.on_emit(len(ev.data))
            st["last_audio"] = now
            if st["awaiting"] is not None:  # bench_242.py's caller_silence_to_first_audio_ms
                st["silence"] = round((now - st["awaiting"]) * 1000.0, 1)
                st["awaiting"] = None
        elif isinstance(ev, TranscriptCommitted):
            st["commits"].append({"text": ev.text, "t": now})
        elif isinstance(ev, AgentTextDone):
            st["replies"] += 1
        elif isinstance(ev, SessionError):
            st["errors"].append(ev.message[:200])
        elif isinstance(ev, TurnMetricsEvent):  # a confirmed turn's tokens, as bench_242.py reads them
            st["usage"].append(_token_bucket(_span_usage(getattr(session, "_turn_run_context", None))["usage"]))

    async def until(pred, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while not pred():
            if time.monotonic() > end:
                return False
            await asyncio.sleep(FRAME_SECS)
        return True

    turns: list[dict] = []

    async def drive() -> None:
        await asyncio.sleep(0.5)
        for t in call["turns"]:
            pcm = _to_16k((clips_dir / t["clip"]).read_bytes(), call["rate"])
            s0 = session.speculative_generations_started
            d0 = session.speculative_generations_discarded
            g0 = session._bell.stats.guesses_used if getattr(session, "_bell", None) else 0
            r0, c0, e0 = st["replies"], len(st["commits"]), len(st["spec"])
            st["silence"] = None
            feeder.push(pcm)
            await feeder.drain()
            t_end = time.monotonic()
            st["awaiting"] = t_end
            committed = await until(lambda: len(st["commits"]) > c0, NO_COMMIT_S)
            if committed:
                await until(lambda: st["replies"] > r0, TURN_MAX_S)
            await until(
                lambda: playback._playing_until <= time.monotonic()
                and time.monotonic() - max(st["last_audio"], t_end) > QUIET_S,
                TURN_MAX_S,
            )
            st["awaiting"] = None
            turns.append({
                "k": t["k"], "secs": t["secs"], "silence_ms": st["silence"],
                "commits": [c["text"] for c in st["commits"][c0:]],
                "commit_ms": [round((c["t"] - t_end) * 1000.0, 1) for c in st["commits"][c0:]],
                # each attempt's start and end, ms from the caller's last frame (negative: while still speaking)
                "spec": [{**{k: v for k, v in e.items() if k != "t"}, "ms": round((e["t"] - t_end) * 1000.0, 1)}
                         for e in st["spec"][e0:]],
                "replies": st["replies"] - r0,
                "spec_started": session.speculative_generations_started - s0,
                "spec_discarded": session.speculative_generations_discarded - d0,
                "bell_used": (session._bell.stats.guesses_used if getattr(session, "_bell", None) else 0) - g0,
            })
            await asyncio.sleep(0.2)
        feeder.stop()
        await session.close()

    started = time.monotonic()
    driver = None
    async with aclosing(session.run(feeder.stream())) as stream:
        try:
            async for ev in stream:
                observe(ev)
                if isinstance(ev, SessionStarted) and driver is None:
                    driver = asyncio.create_task(drive())
        finally:
            if driver is not None and not driver.done():
                driver.cancel()
            if driver is not None:
                await asyncio.gather(driver, return_exceptions=True)
    bell = getattr(session, "_bell", None)
    return {
        "sid": call["sid"], "arm": arm, "rep": rep, "wall_secs": round(time.monotonic() - started, 1),
        "stt": (meta or {}).get("stt_provider"), "model": MODEL, "turns": turns, "errors": st["errors"], "usage": st["usage"],
        "bell": None if bell is None else {"conversations": bell.stats.conversations, "turns_sent": bell.stats.turns_sent,
                                           "received": bell.stats.guesses_received, "used": bell.stats.guesses_used,
                                           "dropped": bell.stats.guesses_dropped, "failures": bell.stats.failures},
        "audio": "harper-valley-caller-8k",
    }


def _job(args):
    call, clips_dir, arm, rep = args
    try:
        return asyncio.run(asyncio.wait_for(run_call(call, pathlib.Path(clips_dir), arm, rep), 900))
    except Exception as e:  # noqa: BLE001
        return {"sid": call["sid"], "arm": arm, "rep": rep, "failed": f"{type(e).__name__}: {e}"[:300]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--calls", type=int, default=0)
    ap.add_argument("--arms", default="base,bell")
    ap.add_argument("--sids", default="", help="only these calls (comma-separated)")
    a = ap.parse_args()
    hv = pathlib.Path(a.hv)
    calls = json.loads((hv / "calls.json").read_text())["calls"]
    if a.calls:
        calls = calls[: a.calls]
    if a.sids:
        calls = [c for c in calls if c["sid"] in set(a.sids.split(","))]
    arms = a.arms.split(",")
    out = pathlib.Path(a.out)
    done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            r = json.loads(ln)
            if "failed" not in r:
                done.add((r["sid"], r["arm"], r["rep"]))
    jobs = []
    for rep in range(1, a.reps + 1):
        for i, c in enumerate(calls):
            # alternate which arm goes first, so neither always runs in the other's wake
            order = arms if (i + rep) % 2 == 0 else arms[::-1]
            jobs += [(c, str(hv / "clips"), arm, rep) for arm in order if (c["sid"], arm, rep) not in done]
    print(f"HV_BENCH jobs={len(jobs)} calls={len(calls)} reps={a.reps} arms={arms}", flush=True)
    n = 0
    with mp.get_context("spawn").Pool(a.procs) as pool, out.open("a") as f:
        for row in pool.imap(_job, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            n += 1
            if "failed" in row or n % 20 == 0:
                print(f"{n}/{len(jobs)} {row['sid']} {row['arm']} {row.get('failed', '')}", flush=True)
    print("HV_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
