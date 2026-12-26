#!/usr/bin/env python3
"""Cutting Whisper segments by voice, on real broadcast audio.

The same VoxConverse recordings as speaker_voxconverse.py (diarizers-community/voxconverse,
CC BY 4.0: news, debates, talk shows with reference speaker turns), 1 to 4 speakers,
1 to 5 minutes. faster-whisper `base` transcribes with word timestamps; every word whose
midpoint sits inside exactly one reference turn is scored (words in overlapping speech or
outside every turn are skipped). Compares one speaker per Whisper segment with cutting
segments where the voice changes.

    uv run --no-project --with faster-whisper --with pyarrow benchmarks/speaker_voxconverse_words.py \\
        --shard dev-00003-of-00005 --cache /tmp/vox
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from speaker_eval import accuracy, yi
from speaker_split_eval import word_labels

DATASET = "diarizers-community/voxconverse"


def transcribe_shard(shard: str, cache: Path) -> list[tuple]:
    out = cache / f"{shard}-words.pkl"
    if out.exists():
        return pickle.loads(out.read_bytes())
    import pyarrow.parquet as pq
    from faster_whisper import WhisperModel
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, f"data/{shard}.parquet", repo_type="dataset", local_dir=cache)
    model = WhisperModel("base", device="cpu", compute_type="int8")
    runs = []
    for row in pq.read_table(path).to_pylist():
        length, voices = max(row["timestamps_end"]), len(set(row["speakers"]))
        if voices > 4 or not 60 <= length <= 5 * 60:
            continue
        pcm = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", "-", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
            input=row["audio"]["bytes"], capture_output=True, check=True,
        ).stdout  # fmt: skip
        x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        segments, _ = model.transcribe(x, vad_filter=True, word_timestamps=True)
        spoken = [sg for sg in segments if sg.text.strip()]
        cues = [yi.Cue(round(sg.start, 2), round(sg.end, 2), sg.text.strip()) for sg in spoken]
        words = [[(w.start, w.end, w.word) for w in sg.words or []] for sg in spoken]
        turns = list(zip(row["timestamps_start"], row["timestamps_end"], row["speakers"]))
        runs.append((x, turns, cues, words))
        print(f"  transcribed {len(runs)} ({length / 60:.1f} min, {voices} speakers)", file=sys.stderr)
    out.write_bytes(pickle.dumps(runs))
    return runs


def reference(turns, t):
    """The one speaker talking at t, or None in silence or overlap."""
    who = {s for a, b, s in turns if a <= t <= b}
    return who.pop() if len(who) == 1 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="dev-00003-of-00005")
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    runs = transcribe_shard(args.shard, args.cache)
    acc = {"per segment": [], "cut by voice": []}
    cut = wrong = mixed = 0
    for x, turns, cues, words in runs:
        flat = [w for ws in words for w in ws]
        truth = [reference(turns, (w[0] + w[1]) / 2) for w in flat]
        keep = [i for i, t in enumerate(truth) if t is not None]
        if not keep:
            continue
        for name, kw in (("per segment", {}), ("cut by voice", {"words": words})):
            out = yi.mark_speakers(cues, x, **kw)
            labels = word_labels(out, flat)
            acc[name].append(accuracy([truth[i] for i in keep], [labels[i] for i in keep]))
            if kw:
                for c, ws in zip(cues, words):
                    pieces = [o for o in out if c.start - 0.01 <= o.start and o.end <= c.end + 0.01]
                    voices = {reference(turns, (w[0] + w[1]) / 2) for w in ws} - {None}
                    mixed += len(voices) > 1
                    cut += len(pieces) > 1 and len(voices) > 1
                    wrong += len(pieces) > 1 and len(voices) == 1
    minutes = sum(len(r[0]) for r in runs) / 16000 / 60
    print(f"{len(acc['per segment'])} VoxConverse recordings ({args.shard}), {minutes:.0f} min, faster-whisper base\n")
    print("| speaker per | words on the right speaker | worst recording |")
    print("|---|---|---|")
    for name, a in acc.items():
        print(f"| {name} | {np.mean(a):.1%} | {min(a):.1%} |")
    print(f"\nWhisper segments holding two voices: {mixed}; cut: {cut}. One-voice segments cut anyway: {wrong}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
