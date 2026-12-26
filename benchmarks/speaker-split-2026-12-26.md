# Cutting Whisper segments by voice, 26 Dec 2026

`benchmarks/speaker_split_eval.py`: 28 fast two-voice exchanges built from
LibriSpeech (every pair of 8 voices, 12 turns each, each turn a 2-5 s cut of an
utterance, 0.2 s between turns, about 1.4 minutes each), transcribed by
faster-whisper `base.en` with word timestamps. Every word is scored against the
voice that was really speaking at its midpoint.

| speaker per | words on the right speaker | worst exchange | time per exchange |
|---|---|---|---|
| per segment (before) | 95.7% | 83.7% | 1.4 s |
| cut by voice (now) | 97.3% | 89.6% | 3.2 s |

Whisper made 63 segments that hold two voices; 17 were cut. No one-voice
segment was cut.

Why only 17: in half of the two-voice segments the quieter voice speaks for
0.5 s or less (quartiles 0.2 / 0.5 / 1.4 s). That's a word or two on the wrong
side of the turn, often where Whisper's own word timings blur the boundary, and
a 1.5 s window can't hear a voice that short. The cuts land on the top quarter,
where the second voice says a real sentence fragment. Catching the short spills
would need shorter windows, which make the voice prints noisier. I haven't tried
that, because with one dataset there's nothing to check a tuned value against.

Same run, same numbers, twice (the second from `--cache`). Settings tried: only
the shipped ones (SPLIT_MIN 3 s, WINDOW 1.5 s, HOP 0.5 s, RUN 2).

The extra time only applies when more than one speaker was found, and scales
with how much speech sits in segments of 3 s or more: here about 1.3 s per
minute of dense back-and-forth, on the same CPU-only machine as the table.

## Held out: real broadcast audio (same day, 22:50)

`benchmarks/speaker_voxconverse_words.py` on the VoxConverse test shard
(`dev-00003-of-00005`, the one the speaker floor was never tuned on): 14
recordings of 1 to 5 minutes with 1 to 4 speakers, 39 minutes in all, through
faster-whisper `base` with word timestamps. Words are scored against the
reference speaker at their midpoint; words in overlapping speech or outside
every reference turn are skipped. Nothing was changed after seeing these.

| speaker per | words on the right speaker | worst recording |
|---|---|---|
| per segment | 93.9% | 34.3% |
| cut by voice | 94.6% | 34.3% |

22 Whisper segments held two voices; 10 were cut, and no one-voice segment was.
The gain is smaller than on LibriSpeech. My guess, not measured: Whisper
already ends most broadcast segments at the turn, so fewer words sit on the
wrong side (22 mixed segments in 39 minutes, against 63 in the stitched set).
The worst recording is the known failure from the 24 Dec notes: two people
whose voices cluster as one, so no amount of cutting can separate them.
