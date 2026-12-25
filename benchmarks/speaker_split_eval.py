#!/usr/bin/env python3
"""Two voices inside one Whisper segment: does cutting by voice put words on the right speaker?

Whisper merges a quick exchange into one segment, and a speaker label per segment
then gives one person's words to the other. This builds fast back-and-forth
conversations from LibriSpeech (CC BY 4.0, sanchit-gandhi/librispeech_asr_dummy):
every pair of voices, 12 turns each, each turn a 2-5 s cut of an utterance with
0.2 s between turns. It runs faster-whisper with word timestamps and scores every
word against the voice that was really speaking at its midpoint, with and without
splitting segments by voice.

    uv run --no-project --with faster-whisper --with pyarrow benchmarks/speaker_split_eval.py [--cache FILE]

--cache keeps the transcripts, so changing the splitting doesn't mean running Whisper again.
"""

from __future__ import annotations

import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from speaker_eval import accuracy, load_voices, yi

GAP = np.zeros(3200, np.float32)  # 0.2 s


def exchange(voices, pair, turns: int, rng):
    audio, truth, t = [], [], 0.0
    for i in range(turns):
        for who in pair:
            utt = voices[who][i % len(voices[who])]
            clip = utt[: int(rng.uniform(2.0, 5.0) * 16000)]
            audio += [clip, GAP]
            truth.append((t, t + len(clip) / 16000, who))
            t += (len(clip) + len(GAP)) / 16000
    return np.concatenate(audio), truth


def who_spoke(truth, t):
    return min(truth, key=lambda s: 0 if s[0] <= t <= s[1] else min(abs(t - s[0]), abs(t - s[1])))[2]


def word_labels(cues, words):
    """Each word's speaker, by which cue (or piece of a cut cue) its midpoint falls in."""
    out = []
    for w in words:
        mid = (w[0] + w[1]) / 2
        c = min(cues, key=lambda c: 0 if c.start - 0.01 <= mid <= c.end + 0.01 else min(abs(mid - c.start), abs(mid - c.end)))
        out.append(c.speaker or "Speaker 1")
    return out


def transcribe_all():
    from faster_whisper import WhisperModel

    rng = np.random.default_rng(7)
    voices = load_voices()
    whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
    runs = []
    for pair in itertools.combinations(sorted(voices), 2):
        x, truth = exchange(voices, pair, 12, rng)
        segments, _ = whisper.transcribe(x, language="en", vad_filter=True, word_timestamps=True)
        spoken = [sg for sg in segments if sg.text.strip()]
        cues = [yi.Cue(round(sg.start, 2), round(sg.end, 2), sg.text.strip()) for sg in spoken]
        words = [[(w.start, w.end, w.word) for w in sg.words or []] for sg in spoken]
        runs.append((x, truth, cues, words))
    return runs


def main() -> int:
    cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else None
    if cache and cache.exists():
        runs = pickle.loads(cache.read_bytes())
    else:
        runs = transcribe_all()
        if cache:
            cache.write_bytes(pickle.dumps(runs))
    rows = {"per segment": [], "cut by voice": []}
    mixed = cut = wrong_cuts = 0
    seconds = {"per segment": 0.0, "cut by voice": 0.0}
    minority = []  # seconds of the less heard voice in each two-voice segment
    for x, truth, cues, words in runs:
        flat = [w for ws in words for w in ws]
        true = [who_spoke(truth, (w[0] + w[1]) / 2) for w in flat]
        for name, kw in (("per segment", {}), ("cut by voice", {"words": words})):
            t0 = time.perf_counter()
            out = yi.mark_speakers(cues, x, **kw)
            seconds[name] += time.perf_counter() - t0
            rows[name].append(accuracy(true, word_labels(out, flat)))
            if kw:
                pieces = {}
                for c in out:
                    src = next(i for i, s in enumerate(cues) if s.start - 0.01 <= c.start and c.end <= s.end + 0.01)
                    pieces[src] = pieces.get(src, 0) + 1
                for i, ws in enumerate(words):
                    voices_in = {who_spoke(truth, (w[0] + w[1]) / 2) for w in ws}
                    if len(voices_in) > 1:
                        per = {}
                        for w in ws:
                            v = who_spoke(truth, (w[0] + w[1]) / 2)
                            per[v] = per.get(v, 0) + w[1] - w[0]
                        minority.append(min(per.values()))
                    mixed += len(voices_in) > 1
                    cut += len(voices_in) > 1 and pieces.get(i, 1) > 1
                    wrong_cuts += len(voices_in) == 1 and pieces.get(i, 1) > 1
    pairs = len(runs)
    audio_min = np.mean([len(r[0]) for r in runs]) / 16000 / 60
    print(f"{pairs} two-voice exchanges, ~{audio_min:.1f} min each, faster-whisper base.en\n")
    print("| speaker per | words on the right speaker | worst exchange | time per exchange |")
    print("|---|---|---|---|")
    for name, acc in rows.items():
        print(f"| {name} | {np.mean(acc):.1%} | {min(acc):.1%} | {seconds[name] / pairs:.1f} s |")
    print(f"\nWhisper segments holding two voices: {mixed}; cut: {cut}. One-voice segments cut anyway: {wrong_cuts}.")
    q = np.percentile(minority, [25, 50, 75]) if minority else [0, 0, 0]
    print(f"The quieter voice in a two-voice segment speaks for {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} s (quartiles).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
