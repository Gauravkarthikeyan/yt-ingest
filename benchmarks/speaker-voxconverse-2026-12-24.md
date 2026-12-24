# Speaker turns on VoxConverse: floor tuned on one shard, tested on another, 24 Dec 2026

    uv run --with faster-whisper --with pyarrow benchmarks/speaker_voxconverse.py \
        --tune dev-00004-of-00005 --test dev-00003-of-00005 --cache /tmp/vox

[diarizers-community/voxconverse](https://huggingface.co/datasets/diarizers-community/voxconverse)
(CC BY 4.0) is news, debates and talk shows with reference speaker turns. The whole pipeline runs:
faster-whisper `base` segments, then yt-ingest's voice prints and clustering. Recordings with 1 to 4
speakers and 1 to 9 minutes long: 21 in shard 4 (tuning), 19 in shard 3 (never looked at while
choosing). Each Whisper segment is scored against the reference speaker it overlaps most.

| floor | shard 4 (tuning) | shard 3 (test) |
|---|---|---|
| 0.6 (the LibriSpeech pick, yesterday) | 13/21 counts right, 87.5% of segments | 8/19, 77.2% |
| 0.371 (best on shard 4) | 18/21, 97.9% | 15/19, 92.0% |
| **0.45 (shipped)** | **17/21, 96.1%** | **15/19, 92.0%** |

Nothing was over-counted at any of these floors: every miss is too few speakers.

Why 0.45 and not 0.371: the five solo recordings score 0.14 to 0.33, so 0.371 sits only 0.04 above
a real monologue, and inventing a speaker is the worse mistake. 0.45 costs one recording on shard 4
(a three-person file scoring 0.41) and nothing on shard 3. On LibriSpeech it splits one of the eight
solo readers (speaker 374, 0.58), whose utterances come from different recording sessions; see
[speaker-eval-2026-12-23.md](speaker-eval-2026-12-23.md).

Still wrong at 0.45: two shard-3 recordings with 3 and 4 speakers score 0.35 and come out as one
voice (46% and 28% of segments right), and some 4-speaker recordings lose a quiet speaker.

"Split score" below is what the floor is compared with: the silhouette of the best cut, strays
counting 0. "Found" is at 0.371, the tuned floor; at 0.45 anything scoring 0.45 or less is one speaker.

| shard | recording | min | speakers | split score | found | segments right |
|---|---|---|---|---|---|---|
| dev-00004 | 1 | 7.0 | 1 | 0.33 | 1 | 100% |
| dev-00004 | 13 | 2.3 | 3 | 0.58 | 3 | 100% |
| dev-00004 | 14 | 2.5 | 2 | 0.59 | 2 | 100% |
| dev-00004 | 16 | 2.7 | 2 | 0.64 | 2 | 100% |
| dev-00004 | 18 | 1.5 | 1 | 0.14 | 1 | 100% |
| dev-00004 | 19 | 3.0 | 2 | 0.53 | 2 | 98% |
| dev-00004 | 20 | 2.3 | 3 | 0.41 | 3 | 88% |
| dev-00004 | 22 | 1.5 | 1 | 0.15 | 1 | 100% |
| dev-00004 | 23 | 2.3 | 2 | 0.74 | 2 | 100% |
| dev-00004 | 25 | 6.4 | 2 | 0.57 | 2 | 98% |
| dev-00004 | 26 | 4.7 | 3 | 0.32 | 1 | 85% |
| dev-00004 | 29 | 2.9 | 4 | 0.64 | 2 | 95% |
| dev-00004 | 3 | 2.0 | 1 | 0.29 | 1 | 100% |
| dev-00004 | 31 | 3.5 | 2 | 0.83 | 2 | 100% |
| dev-00004 | 35 | 8.1 | 3 | 0.74 | 3 | 100% |
| dev-00004 | 38 | 4.7 | 3 | 0.74 | 3 | 100% |
| dev-00004 | 39 | 2.9 | 4 | 0.54 | 3 | 96% |
| dev-00004 | 41 | 6.3 | 3 | 0.60 | 3 | 100% |
| dev-00004 | 5 | 2.6 | 2 | 0.77 | 2 | 97% |
| dev-00004 | 7 | 4.3 | 4 | 0.67 | 4 | 100% |
| dev-00004 | 9 | 1.8 | 2 | 0.67 | 2 | 100% |
| dev-00003 | 0 | 1.3 | 2 | 0.56 | 2 | 100% |
| dev-00003 | 10 | 3.2 | 3 | 0.53 | 3 | 93% |
| dev-00003 | 11 | 3.8 | 3 | 0.52 | 3 | 91% |
| dev-00003 | 25 | 1.4 | 2 | 0.78 | 2 | 100% |
| dev-00003 | 26 | 4.3 | 2 | 0.67 | 2 | 100% |
| dev-00003 | 28 | 1.8 | 4 | 0.64 | 4 | 100% |
| dev-00003 | 30 | 6.5 | 3 | 0.62 | 2 | 96% |
| dev-00003 | 31 | 4.2 | 3 | 0.58 | 3 | 100% |
| dev-00003 | 32 | 5.4 | 4 | 0.81 | 3 | 97% |
| dev-00003 | 33 | 3.7 | 2 | 0.79 | 2 | 100% |
| dev-00003 | 34 | 1.2 | 1 | 0.14 | 1 | 100% |
| dev-00003 | 36 | 5.0 | 4 | 0.59 | 4 | 99% |
| dev-00003 | 38 | 1.2 | 3 | 0.68 | 3 | 100% |
| dev-00003 | 41 | 2.7 | 4 | 0.69 | 4 | 100% |
| dev-00003 | 5 | 6.3 | 3 | 0.35 | 1 | 46% |
| dev-00003 | 6 | 8.4 | 2 | 0.48 | 2 | 98% |
| dev-00003 | 7 | 4.9 | 3 | 0.58 | 3 | 99% |
| dev-00003 | 8 | 2.0 | 2 | 0.69 | 2 | 100% |
| dev-00003 | 9 | 2.9 | 4 | 0.35 | 1 | 28% |
