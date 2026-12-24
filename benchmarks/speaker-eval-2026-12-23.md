# Speaker turns on real voices, 23 Dec 2026

`uv run --with faster-whisper --with pyarrow benchmarks/speaker_eval.py`, on the 4-core Linux
container I develop in (3 min 35 s).

Conversations built from LibriSpeech read speech ([sanchit-gandhi/librispeech_asr_dummy](https://huggingface.co/datasets/sanchit-gandhi/librispeech_asr_dummy),
CC BY 4.0): eight real speakers, utterances taking turns with 0.4 s of silence between them.
`mark_speakers` gets the true utterance boundaries, so this measures the voice prints and the
clustering, not Whisper's segmentation.

| voices | conversations | speaker count right | segments on the right speaker | split score |
|---|---|---|---|---|
| 1 | 8 | 7/8 | 94.8% | max 0.58 |
| 2 | 28 (every pair) | 28/28 | 100.0% | min 0.65 |
| 3 | 12 (every fifth trio) | 12/12 | 100.0% | min 0.69 |

Rerun on 24 Dec with `SPLIT_FLOOR` 0.45, the value tuned on real broadcast audio
([speaker-voxconverse-2026-12-24.md](speaker-voxconverse-2026-12-24.md)). On 23 Dec, at 0.6, the
solo row was 8/8. "Split score" is what the floor is compared with: the silhouette of the best cut,
strays counting 0 (on 23 Dec it was a plain silhouette, so the solo maximum then read 0.55). The
one solo reader split at 0.45 is speaker 374 (0.58), whose 12 utterances come from different
recording sessions. All other solo readers score 0.26 or less.

What this doesn't show, so don't read it as a diarization score:

- **The floor is no longer picked here.** It comes from VoxConverse now; this set only shows how
  clean read speech fares under it.
- **Clean read speech.** Studio-quality audiobook recordings, one person at a time, no music,
  no crosstalk, no phone line. Real podcasts and meetings are harder.
- **Whole utterances of 2 to 29 s.** Whisper's segments are often shorter, and a segment that
  holds two voices gets one speaker.
- A synthetic two-voice clip (espeak-ng, 12 turns) also comes out 12/12, with a split score of 0.62.
