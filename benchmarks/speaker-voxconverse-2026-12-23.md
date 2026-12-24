# Speaker turns on real broadcast audio (VoxConverse), 23 Dec 2026

_Superseded by [speaker-voxconverse-2026-12-24.md](speaker-voxconverse-2026-12-24.md): the floor is now 0.45, tuned on this shard and tested on another._

The held-out check for `SPLIT_FLOOR` 0.6, which was picked on clean LibriSpeech
([speaker-eval-2026-12-23.md](speaker-eval-2026-12-23.md)). Here the whole pipeline runs: faster-whisper
`base` makes the segments, then `mark_speakers`. Audio: every recording with 1 to 4 speakers and 1 to 9
minutes long in `data/dev-00004-of-00005.parquet` of
[diarizers-community/voxconverse](https://huggingface.co/datasets/diarizers-community/voxconverse)
(CC BY 4.0): news, debates and talk shows from YouTube, with reference speaker turns. Each Whisper
segment is scored against the reference speaker it overlaps most; "speakers" counts the reference
speakers that overlap any segment. The script was a one-off and isn't committed yet.

| file | min | speakers | found | segments right | found with the floor off |
|---|---|---|---|---|---|
| 1 | 6.9 | 1 | 1 | 100% | 2 |
| 3 | 2.0 | 1 | 1 | 100% | 2 |
| 18 | 1.4 | 1 | 1 | 100% | 2 |
| 22 | 1.0 | 1 | 1 | 100% | 3 |
| 5 | 2.6 | 2 | 2 | 97% | 2 |
| 9 | 1.8 | 2 | 2 | 100% | 2 |
| 14 | 2.5 | 2 | **1** | 64% | 2 |
| 16 | 2.7 | 2 | 2 | 100% | 2 |
| 19 | 3.0 | 2 | **1** | 95% | 2 |
| 23 | 2.3 | 2 | 2 | 100% | 2 |
| 25 | 6.2 | 2 | **1** | 63% | 2 |
| 31 | 3.5 | 2 | 2 | 100% | 2 |
| 13 | 2.3 | 3 | **1** | 51% | 3 |
| 20 | 2.3 | 3 | **1** | 50% | 3 |
| 26 | 4.6 | 3 | **1** | 87% | 2 |
| 35 | 8.1 | 3 | 3 | 100% | 4 |
| 38 | 4.7 | 3 | 3 | 100% | 3 |
| 41 | 6.2 | 3 | 3 | 100% | 3 |
| 7 | 4.2 | 4 | 4 | 100% | 4 |
| 29 | 2.9 | 4 | **2** | 95% | 2 |
| 39 | 2.9 | 4 | **1** | 38% | 3 |

**13 of 21 right, 87.6% of segments on the right speaker on average.** Every miss is an under-count:
it never invented a speaker, but on 8 of 17 multi-speaker recordings it found too few, 7 of them
collapsed to one voice (no turns at all, which is what you got before this feature). With the floor
switched off the clustering itself finds the right count on 5 of those 8, but then every solo
recording gets split into 2 or 3. So the floor is doing its job on solo audio, and it's set too high
for broadcast audio, where two real voices score lower than they do on clean audiobooks.

Next: record the split scores per recording and tune the floor on one VoxConverse shard, then test
on another.

Also found here: Whisper can end its last segment after the audio ends. That segment's slice was
empty, onnxruntime rejected it, and the whole video lost its speaker turns. Fixed in a200bcd.
