<h1 align="center">yt-ingest</h1>

<p align="center"><a href="https://gauravkarthikeyan.github.io/yt-ingest/">gauravkarthikeyan.github.io/yt-ingest</a></p>

<p align="center"><b>Your coding agent can read a transcript. Now it can watch the video.</b></p>

<p align="center">
  <a href="https://github.com/Gauravkarthikeyan/yt-ingest/actions/workflows/ci.yml"><img alt="ci" src="https://github.com/Gauravkarthikeyan/yt-ingest/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-1d1d1b">
  <img alt="dependencies: ffmpeg + yt-dlp" src="https://img.shields.io/badge/deps-ffmpeg%20%2B%20yt--dlp-d2551e">
  <img alt="MIT" src="https://img.shields.io/badge/license-MIT-1d1d1b">
</p>

```bash
npx skills add Gauravkarthikeyan/yt-ingest
```

Then paste a link into Claude Code, Codex, Cursor, Gemini CLI or whatever you use and ask
what happens at the end. A 10-minute film is downloaded, decoded, picked and laid out in
**7.5 seconds** on a 4-core box, and most of that is the download.

![Twelve frames from Big Buck Bunny on one contact sheet, each with its timestamp in the corner](docs/sheet-example.jpg)

<sub>One of the four sheets yt-ingest made for <a href="https://peach.blender.org/">Big Buck Bunny</a> (9:56, © Blender Foundation, CC BY 3.0). An agent that sees these four images can retell the whole film.</sub>

## Why I built this

Every "YouTube skill" I tried did the same thing: grab the transcript and hand it to the model.
That works for a podcast. It's useless for the videos I actually send my agent: a conference talk
where the point is on the slide, a tutorial where the code is on screen and never read aloud,
a UI bug someone recorded, a game clip, a lecture with diagrams on the board. A transcript of
"so if you just do this here and then that" tells you nothing.

The obvious fix (decode the video, dump a frame every second) is slow and floods the context
window with 600 near-identical images. So I wanted something that watches like a person
skimming with the scrub bar: fast, mostly at the moments where something changes, and able
to slow down to frame-by-frame when it matters.

## What your agent gets

```
$ python3 yt_ingest.py https://archive.org/details/BigBuckBunny_124
Read yt-ingest/BigBuckBunny_124/watch.md
Then look at 4 sheet(s): yt-ingest/BigBuckBunny_124/sheets/sheet-01.jpg, ...
40 frames · captions: none · 9:56 of video
```

```
yt-ingest/<video-id>/
├── watch.md        title, channel, chapters, then the timeline below
├── sheets/         12 timestamped frames per image: this is what the agent looks at
├── frames/         the same frames one by one, for reading small text
├── transcript.md   the full transcript in 30-second paragraphs
└── info.json       metadata, cached so the next run skips the lookup
```

The timeline in `watch.md` pairs every frame with what is said until the next one, so the
model never has to line up words and pictures itself:

```markdown
**[0:00]** `frames/001_0-00.jpg` (sheet 1, #1)
> first the dark part

**[0:06]** `frames/002_0-06.jpg` (sheet 1, #2) · new shot
> now it turns orange

**[0:11]** `frames/003_0-11.jpg` (sheet 1, #3) · new shot
> and the test pattern
```

### Zoom: actual frame-by-frame

The first pass is a skim. When the agent needs to see exactly what happened (which button got
clicked, what changed in the code, who touched the ball last) it zooms in on a range and gets
every frame, up to 10 per second, from the download it already has:

```bash
python3 yt_ingest.py URL --from 5:30 --to 5:40
```

![Twelve frames 0.28 seconds apart showing a squirrel being knocked out of frame](docs/zoom-example.jpg)

<sub>Ten seconds of Big Buck Bunny at 0.28 s per frame. Total time for the zoom: 1.9 s.</sub>

## Install

You need **python3** (3.9+) and **ffmpeg**. For URLs you also need **yt-dlp**, or
[uv](https://docs.astral.sh/uv/) installed, in which case yt-ingest runs yt-dlp through `uvx`
without installing anything.

```bash
brew install ffmpeg yt-dlp           # macOS
sudo apt install ffmpeg && pipx install yt-dlp   # Debian, Ubuntu
winget install Gyan.FFmpeg yt-dlp.yt-dlp   # Windows
```

**Any agent** (Claude Code, Codex, Cursor, Gemini CLI, OpenCode, Copilot and the
[rest the skills CLI knows](https://github.com/vercel-labs/skills)):

```bash
npx skills add Gauravkarthikeyan/yt-ingest
```

**Claude Code plugin**, if you'd rather update it with `/plugin`:

```
/plugin marketplace add Gauravkarthikeyan/yt-ingest
/plugin install yt-ingest@yt-ingest
```

**By hand**: copy `skills/yt-ingest/` into your agent's skills folder (`~/.claude/skills/`,
`.agents/skills/`, ...). It's one Markdown file and one Python file.

**No agent at all**: it's a normal CLI.

```bash
curl -O https://raw.githubusercontent.com/Gauravkarthikeyan/yt-ingest/main/skills/yt-ingest/scripts/yt_ingest.py
python3 yt_ingest.py talk.mp4
```

## How it works

![Pipeline: yt-dlp fetches 360p video and captions, ffmpeg decodes only keyframes and scores each, the picker keeps shot changes and fills gaps, and the writer produces sheets and watch.md](docs/pipeline.svg)

**1. Fetch less.** yt-dlp asks for the smallest video-only stream at about 360p (H.264
when there's a choice, because it decodes fastest everywhere) with 8 parallel connections, while
a second thread pulls the captions. Human-written captions win over auto-captions, and for
auto-captions the `-orig` track wins over a machine translation. 360p is plenty to tell what's on
screen. For slides and code there's `--hd`.

**2. Decode almost nothing.** This is the trick the whole thing hangs on. Video codecs store a
full picture only every few seconds (a keyframe) and describe everything in between as changes.
`ffmpeg -skip_frame nokey` tells the decoder to throw away every non-keyframe before decoding it.
The same pass runs the `scene` filter on each keyframe it does decode and prints a score for how
different it is from the previous one, so a single ffmpeg call gives me every candidate frame as a
JPEG plus a "did the shot change" number for each.

On Big Buck Bunny that's 143 keyframes out of 14,315 frames. If a video has very few keyframes
(median gap over 6 s, which some encoders do), it falls back to decoding one frame every 2 seconds.

**3. Pick like an editor.** The budget is about one frame per 15 seconds, between 12 and 72. Shot
changes are taken first, strongest first, up to three quarters of the budget, never two closer
together than a minimum gap. The rest of the budget goes to the widest stretches of time nobody
has covered yet, so a 20-minute talking head still gets even coverage and a fast-cut trailer gets
its cuts.

**4. Lay out for a model, not a person.** Frames go 12 to a sheet (4 × 3, 480 × 270 cells,
timestamp burned into the corner) with one ffmpeg `xstack` call per sheet. Then `watch.md` is
written with the captions sliced to each frame's span and chapter headings where the video has them.

**Zoom** skips the keyframe trick and decodes every frame in the range, at a rate picked to give
roughly 36 frames (capped at 10 per second), with the same scene scores and sheets. If the full
video is already downloaded it seeks into it; if not, yt-dlp downloads only that section.

## Numbers

Measured on the 4-core Linux container I develop in, Big Buck Bunny from archive.org (9:56, 640 × 360
H.264, 14,315 frames). Run it on your own videos and send me the numbers.

| Step | Time |
|---|---|
| Metadata lookup | 0.9 s |
| Download (62 MB, includes audio on archive.org) | 4.6 s |
| Keyframe scan + scene scores | 1.2 s |
| 4 contact sheets | 0.9 s |
| **Total for the whole film** | **7.5 s** |
| Zoom on 10 s, 36 frames, video already local | 1.9 s |

The scan step against the obvious alternatives, same file, best of three:

| Approach | Time |
|---|---|
| Decode only keyframes + scene score (yt-ingest) | **1.05 s** |
| Decode every frame, keep 1 per second | 3.6 s |
| Decode every frame + scene detection | 3.5 s |

The gap grows with resolution and length, since the keyframe pass does a fixed amount of work per
keyframe and the full decode does it for every frame.

**Context cost.** With Anthropic's documented estimate of `width × height / 750` tokens per image,
a 1920 × 810 sheet is downscaled to about 1568 × 661 and costs around 1,400 tokens. Forty frames as
four sheets come to about 5,500 tokens; the same forty frames sent one by one at 640 × 360 would be
about 12,300. Other models price images differently, but the ratio holds roughly.

## Options

| Flag | What it does |
|---|---|
| `--from 4:05 --to 4:20` | zoom: every frame of that range |
| `--fps 5` | zoom: frames per second to decode (default: about 36 frames over the range, max 10/s) |
| `--frames 30` | how many frames the first pass keeps |
| `--hd` | 720p frames, for slides, code and small text |
| `--transcript-only` | captions and metadata, no video download |
| `--lang de` | caption language (default: the video's own) |
| `--cookies-from-browser chrome` | use your logged-in browser for videos that need it |
| `--out DIR`, `--clean` | where to write, and whether to delete the downloaded video after |

Local files work the same way: `yt_ingest.py lecture.mp4` picks up `lecture.vtt` or
`lecture.srt` next to it as captions. Anything yt-dlp supports works as a URL, not only YouTube.

## Honest limitations

- **YouTube blocks a lot of cloud IPs** with "Sign in to confirm you're not a bot". On your own
  machine it's fine. On a server, `--cookies-from-browser` or downloading the file yourself is the way
  around it, and yt-ingest prints exactly that when it happens. I can't fix this one in code.
- **No captions, no words.** If a video has no captions at all, you get frames only. Running
  Whisper on the audio is the next thing on the roadmap.
- **It skims.** About one frame per 15 seconds plus cuts means a two-second event in the middle of
  a static shot can fall between frames. That's what zoom is for, and SKILL.md tells the agent to use it.
- **Sound is invisible.** Music, tone of voice and sound effects don't make it into either the
  frames or the captions.
- Respect the rights on what you download. yt-ingest keeps everything local and doesn't upload anything.

## Roadmap

- [ ] Whisper fallback (whisper.cpp or faster-whisper, if installed) for videos without captions
- [ ] Read text on screen (OCR) into `watch.md`, so slides and code become searchable text
- [ ] Playlists and channels: one `watch.md` per video plus an index
- [ ] Smarter picking for screen recordings: perceptual diff instead of the scene score
- [ ] A Homebrew formula and a `pipx install yt-ingest`

## Development

```bash
python3 -m unittest discover -s tests -v   # generates its own test video with ffmpeg
ruff check . && ruff format --check .
claude plugin validate .
```

The tests build a 17-second video with two hard cuts and a caption file, watch it, and check that
the cuts were found, the captions landed on the right frames, and zoom returned frames exactly 0.2 s apart.

## License

MIT. Big Buck Bunny frames in `docs/` are © Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
