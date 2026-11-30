# Pilot: Bell in Timbal's voice session

Bell as a third speculative-generation trigger in [Timbal](https://github.com/timbal-ai/timbal)'s cascaded voice pipeline
(STT, agent, TTS), measured on Timbal's own clock. Measured on 29 November 2026 against `timbal-ai/timbal` `main` at
`445c5571`.

## The result

With Bell, Timbal's agent started speaking **183 ms sooner at the median** and **469 ms sooner at p95**, for 0.55 more LLM
calls a turn.

| | Timbal's recommended config | The same, plus Bell | Bell minus baseline (95% interval) |
|---|---:|---:|---:|
| caller's silence to first agent audio, p50 | 1,327 ms | 1,144 ms | **−183 ms (−250 to −111)** |
| p90 | 3,242 ms | 2,692 ms | −550 ms (−811 to +49) |
| p95 | 4,090 ms | 3,621 ms | **−469 ms (−747 to −77)** |
| LLM calls a turn | 1.17 | 1.72 | +0.55 |
| speculative attempts started / discarded, per run | 439 / 69 | 643 / 268 | |
| of those, Bell's: started / confirmed | | 434 / 220 | |
| session errors | 0 | 0 | |

The p90 interval touches zero. Intervals resample whole calls (2,000 draws). Each arm ran twice; the p50 of each run was
1,336 and 1,310 ms without Bell, 1,144 and 1,144 ms with it. `results.json` holds every number.

With Bell on, Flux's own eager attempts fall from about 440 a run to 209: when Bell's guess already has the same text, the
eager attempt is not started again.

## What was measured

- **The clock** is Timbal's: `benchmarks/voice/bench_242.py`'s `caller_silence_to_first_audio_ms`, from the last caller
  audio frame of a turn to the first agent audio byte the session sends. The session is the one Timbal's
  `build_voice_session` builds. Timbal's `ScriptFeeder` paces the caller's audio in real time, 20 ms frames, and its
  `PlaybackSim` plays the agent's audio back on the wall clock.
- **The baseline** is the config Timbal recommends in `REPORT-242.md` (its last "What to set" block): speculative
  generation with preemptive TTS, Deepgram Flux (`flux-general-multi`) in, Deepgram Aura-2 (`aura-2-thalia-en`) out,
  `ignore_backchannels`, `max_tts_pause_secs` 0.2, the soft-timeout filler, `hangup_grace_secs` 1.2, `entity_patience`.
- **The LLM** is Claude Haiku 5.5 (`max_tokens` 300), with a short bank-agent prompt and no tools (`hv_bench.py`).
- **The Bell arm** is the same config plus `speculative_generation.bell`. Nothing else changes.
- **The calls**: 78 recorded calls, 368 caller turns, 150.5 minutes, paced in real time. The next turn starts once the
  agent's reply has finished playing and the line has been quiet for 0.8 s. Each call ran twice per arm, the arms
  interleaved and their order alternated.

## The calls, and how Bell was taught

The callers are from the [Gridspace-Stanford Harper Valley dataset](https://github.com/cricketclub/gridspace-stanford-harper-valley)
(CC BY 4.0): role-played calls to a bank, in English. The measured calls are up to 3 calls each from the dataset's 28 test
callers: the 79 calls in `sids84.txt`, of which 78 were played.

Bell's agent was taught 1,070 calls by 27 other callers of the same dataset, with `bench/teach.py` and the benchmark's
`teach_27.json` (see the repository's README). It never learned the measured callers, and learning was off while they were
measured. So the measured calls are the same kind of call as the taught ones, by different people.

## How much depends on learning

Bell learns from the calls an agent takes, so the gain depends on how much an agent's callers repeat themselves. In this
repository's LiveKit run, with many callers to one agent, it was 60 ms a turn after 12 calls taught, 150 ms after 48 and
172 ms after 1,070.

On a caller Bell had never learned (120 turns of our founder's own recorded speech, the same session and agent), the
median moved by −111 ms (−275 to −12), p90 and p95 did not improve, and it cost 1.06 more LLM calls a turn.

## The change to Timbal (`timbal_bell_trigger.patch`)

One commit on `445c5571`:

- `python/timbal/voice/bell.py` (new): the client of Rabel's API. It sends the STT's partials and each committed
  transcript, and turns Bell's guess into a speculative attempt.
- `python/timbal/voice/config.py`: `SpeculativeGeneration.bell`, **off by default**. With it off no Bell code runs.
- `python/timbal/voice/session.py`: a guess starts an attempt through the same `_maybe_start_speculative` as Timbal's other
  triggers, and is held and confirmed the same way.
- `python/tests/voice/test_bell.py` (new): 12 tests against a local fake API.

It **fails open**: with no key, the API unreachable or slower than 0.5 s, or a refused key, there are no guesses, the session
runs as it does without Bell, and one warning is logged per kind of failure. A guess never replaces a running Smart Turn or
Flux attempt. Bell's attempts have their own retry budget, and no guess starts while a barge-in is still stopping a reply.

Timbal's own test suite: 9,068 passed at `445c5571`, 9,080 with the change (the 12 new tests). Its perf gate
(`benchmarks/instructions/gate.py`) showed no case over +1%.

## Checks

`verification.json`, 16 calls each, one run:

| | p50 (95% interval) | errors |
|---|---:|---:|
| Timbal's untouched `445c5571` | 1,285 ms (1,181 to 1,398) | 0 |
| the patch, Bell off, run beside it | 1,377 ms (1,265 to 1,581) | 0 |
| the patch, Bell off, 25 minutes earlier | 1,249 ms (1,122 to 1,592) | 0 |
| the patch, Bell on with a bad key | 1,368 ms (1,255 to 1,492) | 0 |

All four overlap: with Bell off the patch reads as Timbal's own code, and a refused key reads as Bell off. Live providers
move from hour to hour, so only arms run side by side are compared.

The first full run found a defect: a guess that arrived while a barge-in's `interrupt()` was still stopping the reply could
stall the STT loop, and some committed transcripts were cut short (`results_run1_before_fix.json`). The rule that no guess
starts during an interrupt fixes it, with a regression test, and the whole measurement was run again on the fixed code.

## Rerun it

On a Linux machine with `uv` and Python 3.12, and this repository's data folder in `data/` (see the repository's README):

```bash
# 1. Timbal at the measured commit, with the patch
git clone https://github.com/timbal-ai/timbal && cd timbal
git checkout 445c5571 && git am ../bell-benchmark/pilots/timbal/timbal_bell_trigger.patch
uv sync --dev --all-extras
P=../bell-benchmark/pilots/timbal

# 2. The callers' audio, from the dataset's own repository (not stored here), cut into turns
git clone --filter=blob:none --no-checkout https://github.com/cricketclub/gridspace-stanford-harper-valley.git hvb
git -C hvb sparse-checkout set --no-cone $(for s in $(cat $P/sids84.txt); do echo data/audio/caller/$s.wav data/transcript/$s.json; done)
git -C hvb checkout 0bd721e877c4a85d8c13ff837e68661ea6200a98
python3 $P/hv_clips.py --hvb hvb --sids $P/sids84.txt --out hv

# 3. A Bell agent taught the 27 other callers (your own key and a prefix of your choice)
RABEL_API_KEY=... python3 ../bell-benchmark/bench/teach.py --teach ../bell-benchmark/data/teach_27.json \
  --prefix <prefix> --ns 1070 --out teach.json

# 4. Both arms, twice each, then the reads
ANTHROPIC_API_KEY=... DEEPGRAM_API_KEY=... RABEL_API_KEY=... BELL_AGENT=<prefix>-c1070 \
  uv run python $P/hv_bench.py --hv hv --out runs.jsonl --reps 2 --procs 6
python3 $P/hv_read.py runs.jsonl > results.json
python3 $P/hv_later.py runs.jsonl results.json      # turns later with Bell, with their timelines
python3 $P/hv_untouched.py runs.jsonl               # the turns where Bell sent nothing
```

`hv_bench.py` must run from Timbal's root, as above: it imports Timbal's `benchmarks/voice` harness. Keys come from the
environment only. `HV_TRACE=1` adds every STT event and any session step over 100 ms to each turn's record.

## Files

| file | what |
|---|---|
| `timbal_bell_trigger.patch` | the change to Timbal, one commit on `445c5571` |
| `hv_clips.py` | Harper Valley calls cut into caller turns |
| `hv_bench.py` | both arms in Timbal's own session, on Timbal's clock |
| `hv_read.py`, `hv_later.py`, `hv_untouched.py` | the reads: the table, the later turns, the turns Bell did not touch |
| `results.json` | the table's numbers |
| `results_run1_before_fix.json` | the first run, before the defect was fixed |
| `verification.json` | the checks above |
| `tokens.json` | the size of a confirmed LLM call (402 input and 101 output tokens on average) |
| `sids84.txt` | the measured calls |
| `tm_calls.py` | Taskmaster-1 dialogs as `try/try_bell.py` input, for a text read on other calls |

No audio and no call transcripts are kept here.

## Data

Bell receives only the words the STT has heard so far in each caller turn and the turn's final words, never audio. What it
keeps is described at https://rabellabs.com/api-privacy.

Credit: the Gridspace-Stanford Harper Valley dataset (CC BY 4.0); Taskmaster-1, Google Research (CC BY 4.0),
https://github.com/google-research-datasets/Taskmaster.
