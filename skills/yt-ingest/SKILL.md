---
name: yt-ingest
description: Watch a YouTube video (or any video URL or local file) in seconds instead of only reading its transcript. Pulls keyframes from a low-res copy, keeps the shot changes, lays them out as timestamped contact sheets and lines the captions up with each frame in one markdown file, with a frame-by-frame zoom for any time range. Use when the user shares a video link or file, or asks what happens, is shown, said or written on screen in a video, wants a video summarised, or needs code, slides, a UI, a diagram or a moment from a video.
license: MIT
compatibility: Needs python3 (3.9+) and ffmpeg. URLs also need yt-dlp, or uv so it can run through uvx. Needs network access for URLs.
metadata:
  version: "0.1.0"
  homepage: https://github.com/Gauravkarthikeyan/yt-ingest
---

# yt-ingest

Turns a video into something you can read and look at: `watch.md` (metadata, chapters and a
timeline of frames with what is said during each) plus contact sheets of 12 timestamped frames each.
A 10-minute video takes about 5 to 10 seconds, mostly the download.

## 1. Watch the whole video

Run the script that sits next to this file, from the user's project directory:

```bash
python3 <this-skill-dir>/scripts/yt_ingest.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

It prints where everything went, by default `./yt-ingest/<video-id>/`:

| File | What it is |
|---|---|
| `watch.md` | Read this first. Title, channel, chapters, then the timeline: `[4:05] frames/017_4-05.jpg` followed by what is said until the next frame |
| `sheets/sheet-NN.jpg` | 12 frames per image, timestamp in each top-left corner, read left to right, top to bottom |
| `frames/` | The same frames one by one, for a closer look at a single moment |
| `transcript.md` | The full transcript in 30-second paragraphs (only when the video has captions) |

## 2. Read it

1. Read `watch.md`.
2. Open every sheet with your image viewing tool. The sheets are the video: don't answer from
   the transcript alone when the question is about anything visual.
3. Open single files in `frames/` when a sheet is too small to read text or code.

Answer with timestamps (`at 4:05 ...`) so the user can jump straight there.

## 3. Zoom in when it matters

The first pass keeps about one frame per 15 seconds plus every shot change. For anything fast
or detailed (a UI interaction, a code edit, a goal, a step in a demo), zoom in on that range.
It decodes every frame in the range at up to 10 frames per second:

```bash
python3 <this-skill-dir>/scripts/yt_ingest.py URL --from 4:05 --to 4:20
```

It writes `zoom-<from>-<to>.md` and its own sheets next to `watch.md`, reusing the download.

## Options worth knowing

- `--hd` uses 720p frames instead of 360p. Use it for slides, code or small text on screen.
- `--frames N` sets how many frames the first pass keeps (default about duration / 15, between 12 and 72).
- `--transcript-only` skips the video entirely when only the words matter. It is much faster.
- `--lang de` picks a caption language (default: the video's own language).
- `--out DIR` changes the output folder, and `--clean` deletes the downloaded video afterwards.
- A local file works too: `yt_ingest.py talk.mp4`. A `talk.vtt` or `talk.srt` next to it is used as captions.

## When it fails

- **"Sign in to confirm you're not a bot"**: YouTube is blocking this machine. Retry with
  `--cookies-from-browser chrome` (or firefox, safari, edge), and ask the user which browser they
  are logged into if that fails. On a server, ask the user to download the video and pass the file instead.
- **ffmpeg or yt-dlp not found**: tell the user the install command the error prints. Don't install
  system packages yourself without asking.
- **No captions**: the timeline has frames only. Say so, and lean on the sheets.

Only download videos the user has the right to access. Don't use cookies on any machine but the user's own.
