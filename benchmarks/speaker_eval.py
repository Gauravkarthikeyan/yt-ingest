#!/usr/bin/env python3
"""Speaker turns on real voices: does yt-ingest count the speakers right?

Builds conversations out of LibriSpeech read speech (CC BY 4.0, the small
sanchit-gandhi/librispeech_asr_dummy set on Hugging Face: one speaker per
shard), with 0.4 s of silence between utterances, and runs mark_speakers on
the true utterance boundaries. So it measures the voice prints and the
clustering, not Whisper's segmentation.

    uv run --with faster-whisper --with pyarrow benchmarks/speaker_eval.py

For every speaker alone (12 utterances), every pair (6 each, taking turns) and
every fifth trio (6 each), it prints how often the number of speakers came out
right and how many segments went to the right speaker, plus the silhouette
margin that SPLIT_FLOOR sits in.
"""

from __future__ import annotations

import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

SCRIPT = Path(__file__).resolve().parent.parent / "skills" / "yt-ingest" / "scripts" / "yt_ingest.py"
spec = importlib.util.spec_from_file_location("yt_ingest", SCRIPT)
yi = importlib.util.module_from_spec(spec)
sys.modules["yt_ingest"] = yi
spec.loader.exec_module(yi)

DATASET = "sanchit-gandhi/librispeech_asr_dummy"
GAP = np.zeros(6400, np.float32)


def decode(flac: bytes) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "-", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
        input=flac, capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768


def load_voices(per_voice: int = 12) -> dict[str, list[np.ndarray]]:
    voices = {}
    for name in sorted(list_repo_files(DATASET, repo_type="dataset")):
        if name.endswith(".parquet"):
            rows = pq.read_table(hf_hub_download(DATASET, name, repo_type="dataset")).to_pylist()
            if len(rows) >= per_voice:
                voices[name.split("/")[1].split("-")[0]] = [decode(r["audio"]["bytes"]) for r in rows[:per_voice]]
    return voices


def conversation(voices, group, per):
    audio, cues, truth, t = [], [], [], 0.0
    for i in range(per):
        for who in group:
            a = voices[who][i]
            audio += [a, GAP]
            cues.append(yi.Cue(round(t, 2), round(t + len(a) / 16000, 2), "-"))
            truth.append(who)
            t += (len(a) + len(GAP)) / 16000
    return np.concatenate(audio), cues, truth


def accuracy(truth: list[str], labels: list[str]) -> float:
    """Share of segments on the right speaker, under the best matching of names."""
    names, found = sorted(set(truth)), sorted(set(labels))
    found += [None] * max(0, len(names) - len(found))
    matchings = (dict(zip(names, p)) for p in itertools.permutations(found, len(names)))
    best = max(sum(m[t] == lab for t, lab in zip(truth, labels)) for m in matchings)
    return best / len(truth)


def forced_split_score(session, x, cues) -> float:
    """The silhouette of the best split, with the one-speaker floor switched off."""
    vectors = []
    for c in cues:
        feats = yi.fbank(x[int(c.start * 16000) : int(c.end * 16000)])
        vectors.append(session.run(None, {"feats": (feats - feats.mean(axis=0))[None]})[0][0])
    e = np.array(vectors)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    floor, yi.SPLIT_FLOOR = yi.SPLIT_FLOOR, -1.0
    try:
        labels = np.array(yi.cluster_voices(e))
    finally:
        yi.SPLIT_FLOOR = floor
    return yi._silhouette(1 - e @ e.T, labels)


def main() -> int:
    import onnxruntime as ort

    voices = load_voices()
    names = sorted(voices)
    session = ort.InferenceSession(yi.speaker_model(), providers=["CPUExecutionProvider"])
    print(f"{len(names)} LibriSpeech voices, SPLIT_FLOOR {yi.SPLIT_FLOOR}\n")
    print("| voices | conversations | speaker count right | segments on the right speaker | split score |")
    print("|---|---|---|---|---|")
    sets = {1: [(n,) for n in names], 2: list(itertools.combinations(names, 2)), 3: list(itertools.combinations(names, 3))[::5]}
    for k, groups in sets.items():
        right, acc, scores = 0, [], []
        for g in groups:
            x, cues, truth = conversation(voices, g, 12 if k == 1 else 6)
            labels = [c.speaker or "Speaker 1" for c in yi.mark_speakers(cues, x)]
            right += len(set(labels)) == k
            acc.append(accuracy(truth, labels))
            scores.append(forced_split_score(session, x, cues))
        span = f"max {max(scores):.2f}" if k == 1 else f"min {min(scores):.2f}"
        print(f"| {k} | {len(groups)} | {right}/{len(groups)} | {np.mean(acc):.1%} | {span} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
