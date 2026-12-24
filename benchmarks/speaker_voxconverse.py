#!/usr/bin/env python3
"""Speaker turns on real broadcast audio: tune SPLIT_FLOOR on one VoxConverse shard, test on another.

VoxConverse (diarizers-community/voxconverse on Hugging Face, CC BY 4.0) is news, debates
and talk shows with reference speaker turns. This runs the whole pipeline: faster-whisper
`base` makes the segments, yt-ingest embeds and clusters them. Each Whisper segment is
scored against the reference speaker it overlaps most. Recordings with 1 to 4 speakers and
1 to 9 minutes long are used.

    uv run --with faster-whisper --with pyarrow benchmarks/speaker_voxconverse.py \\
        --tune dev-00004-of-00005 --test dev-00003-of-00005 --cache /tmp/vox

Each shard is a ~450 MB download. Whisper segments and decoded audio are cached in --cache,
so a second run only redoes the embeddings and the scoring.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent.parent / "skills" / "yt-ingest" / "scripts" / "yt_ingest.py"
spec = importlib.util.spec_from_file_location("yt_ingest", SCRIPT)
yi = importlib.util.module_from_spec(spec)
sys.modules["yt_ingest"] = yi
spec.loader.exec_module(yi)

DATASET = "diarizers-community/voxconverse"


def cache_shard(shard: str, cache: Path) -> list[Path]:
    """Whisper segments + reference turns per recording, as seg/<shard>-<n>.json next to the audio."""
    import pyarrow.parquet as pq
    from faster_whisper import WhisperModel
    from huggingface_hub import hf_hub_download

    seg = cache / "seg"
    seg.mkdir(parents=True, exist_ok=True)
    done = sorted(seg.glob(f"{shard}-*.json"))
    if (cache / f"{shard}.done").exists():
        return done
    path = hf_hub_download(DATASET, f"data/{shard}.parquet", repo_type="dataset", local_dir=cache)
    model = WhisperModel("base", device="cpu", compute_type="int8")
    for n, row in enumerate(pq.read_table(path).to_pylist()):
        out = seg / f"{shard}-{n}.json"
        length, voices = max(row["timestamps_end"]), len(set(row["speakers"]))
        if voices > 4 or not 60 <= length <= 9 * 60 or out.exists():
            continue
        pcm = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", "-", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
            input=row["audio"]["bytes"], capture_output=True, check=True,
        ).stdout  # fmt: skip
        audio = np.frombuffer(pcm, np.int16)
        np.save(out.with_suffix(".npy"), audio)
        segments, _ = model.transcribe(audio.astype(np.float32) / 32768, vad_filter=True)
        ref = list(zip(row["timestamps_start"], row["timestamps_end"], row["speakers"]))
        out.write_text(json.dumps({"segments": [[s.start, s.end] for s in segments if s.text.strip()], "ref": ref}))
    (cache / f"{shard}.done").touch()
    return sorted(seg.glob(f"{shard}-*.json"))


def score_recording(path: Path) -> dict:
    """The best split's labels and score, and the reference speaker of every segment."""
    data = json.loads(path.read_text())
    audio = np.load(path.with_suffix(".npy")).astype(np.float32) / 32768
    cues = [yi.Cue(round(a, 2), round(b, 2), "-") for a, b in data["segments"]]

    def reference(c):
        overlap = collections.Counter()
        for a, b, who in data["ref"]:
            overlap[who] += max(0.0, min(b, c.end) - max(a, c.start))
        who, seconds = overlap.most_common(1)[0]
        return who if seconds > 0 else None

    embedded, vectors = yi.voice_prints(cues, audio)
    labels, score = yi.best_split(vectors) if len(embedded) >= 3 else ([], 0.0)
    known = dict(zip(embedded, labels))
    guess = [known[min(known, key=lambda k: abs(k - i))] if known else 0 for i in range(len(cues))]
    keep = [(ref, g) for ref, g in zip(map(reference, cues), guess) if ref]
    return {"name": path.stem, "minutes": round(len(audio) / 16000 / 60, 1), "truth": [r for r, _ in keep],
            "split": [g for _, g in keep], "score": score}  # fmt: skip


def at_floor(rec: dict, floor: float) -> tuple[int, float]:
    """Speakers found and share of segments on the right one, at this floor."""
    labels = rec["split"] if rec["score"] > floor else [0] * len(rec["split"])
    names, found = sorted(set(rec["truth"])), sorted(set(labels))
    found += [None] * max(0, len(names) - len(found))
    matchings = (dict(zip(names, p)) for p in itertools.permutations(found, len(names)))
    best = max(sum(m[t] == g for t, g in zip(rec["truth"], labels)) for m in matchings)
    return len(set(labels)), best / max(1, len(labels))


def summary(recs: list[dict], floor: float) -> str:
    right = sum(at_floor(r, floor)[0] == len(set(r["truth"])) for r in recs)
    over = sum(at_floor(r, floor)[0] > len(set(r["truth"])) for r in recs)
    acc = np.mean([at_floor(r, floor)[1] for r in recs])
    return f"{right}/{len(recs)} counts right, {over} over-counted, {acc:.1%} of segments on the right speaker"


def tune(recs: list[dict]) -> float:
    """The middle of the widest run of floors that gets the most speaker counts right."""
    edges = sorted({0.0, 1.0, *(round(r["score"], 4) for r in recs)})
    mids = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    right = [sum(at_floor(r, f)[0] == len(set(r["truth"])) for r in recs) for f in mids]
    best = max(right)
    runs = [list(g) for k, g in itertools.groupby(zip(mids, right, edges, edges[1:]), key=lambda x: x[1] == best) if k]
    lo, hi = max(((run[0][2], run[-1][3]) for run in runs), key=lambda span: span[1] - span[0])
    return round((lo + hi) / 2, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tune", required=True, help="shard to pick the floor on, like dev-00004-of-00005")
    ap.add_argument("--test", required=True, help="shard to check it on")
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    sets = {name: [score_recording(p) for p in cache_shard(name, args.cache)] for name in (args.tune, args.test)}
    floor = tune(sets[args.tune])
    print(f"SPLIT_FLOOR now {yi.SPLIT_FLOOR}; tuned on {args.tune}: {floor}\n")
    for name, recs in sets.items():
        for f in sorted({yi.SPLIT_FLOOR, floor}):
            print(f"{name} at {f}: {summary(recs, f)}")
    print("\n| shard | recording | min | speakers | split score | found | segments right |")
    print("|---|---|---|---|---|---|---|")
    for name, recs in sets.items():
        for r in recs:
            found, acc = at_floor(r, floor)
            print(f"| {name[:9]} | {r['name'].rsplit('-', 1)[1]} | {r['minutes']} | {len(set(r['truth']))} "
                  f"| {r['score']:.2f} | {found} | {acc:.0%} |")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
