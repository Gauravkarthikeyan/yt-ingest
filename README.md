<h1 align="center">yt-ingest</h1>

<p align="center"><b>Your coding agent can read a transcript. Now it can watch the video.</b></p>

<p align="center">
  <a href="https://gauravkarthikeyan.github.io/yt-ingest/">Website</a> ·
  <a href="#install">Install</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#numbers">Numbers</a>
</p>

<p align="center">
  <a href="https://github.com/Gauravkarthikeyan/yt-ingest/actions/workflows/ci.yml"><img alt="ci" src="https://github.com/Gauravkarthikeyan/yt-ingest/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-1d1d1b">
  <img alt="dependencies: ffmpeg + yt-dlp" src="https://img.shields.io/badge/deps-ffmpeg%20%2B%20yt--dlp-c4232c">
  <img alt="MIT" src="https://img.shields.io/badge/license-MIT-1d1d1b">
</p>

```bash
npx yt-ingest
```

Paste a video link into Claude Code, Codex, Cursor or Gemini CLI and ask what's on screen at the
end, where the speaker sets up auth, or what the code on slide 12 says. yt-ingest hands the agent the
frames that matter as contact sheets, what is said under each one, the text on screen as text, and
for any moment you ask about, every frame.

![Terminal: yt-ingest finds the line where fsync is said, at 0:16, and watch.md shows the code that was on screen at that moment](docs/demo.svg)

<sub>A real run on a 32-second test talk (synthetic voice, code slides, no captions). Whisper transcribed it, tesseract read the slides, <code>--find</code> ranked both. Total: 4.1 s.</sub>

## Why I built this

Every YouTube skill I tried did the same thing: grab the transcript and hand it to the model.
That's fine for a podcast. It's useless for the videos I actually send my agent: a conference talk
where the point is on the slide, a tutorial where the code is on screen and never read aloud,
a bug someone screen-recorded, a game clip, a lecture with the diagram on the board. A transcript of
"so if you just do this here and then that" tells you nothing.

The obvious fix, decoding the video and dumping a frame every second, is slow and floods the context
window with 600 near-identical images. I wanted something that watches the way I skim with the
scrub bar: fast, stopping where the picture changes, reading what's on screen, and slowing down to
frame-by-frame when it matters.

## What your agent gets

```
yt-ingest/<video-id>/
├── watch.md        start here: what kind of video, where the speech came from, the timeline
├── watch.json      the same, as data: frames, speech, screen text, links, for scripts and tools
├── sheets/         12 timestamped frames per image: this is what the agent looks at
├── frames/         the same frames one by one, for reading small text
├── transcript.md   the full transcript in 30-second paragraphs
├── find-*.md       --find: the matches, best first
├── index.md        playlists: one row per video, each video in its own folder
└── zoom-*/         every frame of a range, with its own sheets and timeline
```

Every frame in `watch.md` carries what is said until the next frame and, when there's text on
screen, the text itself, with the indentation of code rebuilt from where the words sit:

````markdown
**[0:16]** `frames/003_0-16.jpg` (sheet 1, #3) · new on screen
> Then we call Fsync before we tell the client the right succeeded.

On screen:
```text
def put(key, value):
    log.write(f"{key}={value}n" )
    log. flush()
    os. fsync(log.fileno())
    kv[ key] = value
```
````

On YouTube every timestamp is a link that opens the video at that second. When the captions mark a
change of speaker (`>>` in YouTube's own captions, a dialogue dash, `ANNA:` or a WebVTT `<v Anna>` tag), each
turn starts its own line, with the name when there is one, so a podcast reads as a conversation and not
as one long paragraph.

Videos without captions get turns too. When faster-whisper transcribes, every segment of a second or
more also gets a voice print (a 256-number embedding from [WeSpeaker](https://github.com/wenet-e2e/wespeaker)'s
ResNet34 model, run with onnxruntime, which faster-whisper already installs), and the prints are
clustered into **Speaker 1**, **Speaker 2** and so on. Nothing new to install, no PyTorch. The model
is 26 MB, fetched once from Hugging Face at a pinned revision and checked against its sha256 before
it runs. How many speakers there are isn't a setting: yt-ingest tries every cut of the cluster tree
and keeps the one where the groups are most clearly apart (silhouette score), and if no cut is
clearly apart, it's one person talking and the transcript is left alone. It adds about 1.5 s per
minute of speech on a 4-core machine (11 minutes in 16.9 s), small next to Whisper itself.

I didn't use an existing diarization package on purpose. The one I looked at pinned an old PyTorch
and downloaded its model from a storage bucket with no checksum. This is about 120 lines: a kaldi-style
filterbank in numpy (it matches kaldi-native-fbank to 0.003), the embedding, and average-linkage
clustering.

![Twelve frames from Big Buck Bunny on one contact sheet, each with its timestamp in the corner](docs/sheet-example.jpg)

<sub>One of four sheets for <a href="https://peach.blender.org/">Big Buck Bunny</a> (9:56, © Blender Foundation, CC BY 3.0). An agent that sees the four can retell the whole film.</sub>

### Ask for a moment

```bash
python3 yt_ingest.py URL --find "rate limiter"
```

`--find` ranks every caption line and every screen of text against the words (rare words count
more, `deploy` matches `deployed`, the exact phrase gets a bonus), prints the top matches with
timestamps, and then zooms in on the best one: every frame from 2 seconds before to 12 after.
Your agent asks "where does she add the retry?" and gets the answer frame by frame.

With `pip install fastembed` it also searches by meaning: "what happens when the power goes out"
finds "that works until you pull the power cable". A small sentence model (all-MiniLM-L6-v2, about
90 MB, downloaded on first use, runs on the CPU) ranks every line, and lines that contain the exact
words still get a bonus. On a 30-line test talk with ten questions worded differently from the
speech, the right moment came first 5 times out of 10 and was in the top three all 10 times; words
alone managed 2 and 4 (the talk and questions are in `benchmarks/find-eval.json`; `python3
tools/find_eval.py` reruns them). `--exact` switches back to words only.

### Or a whole course

```bash
python3 yt_ingest.py "https://www.youtube.com/playlist?list=..." --find "connection pooling"
```

A playlist, a channel or a `.txt` file of links and paths is watched video by video into one folder
with an `index.md`: a row per video (length, where the speech came from, frame count, where to read)
and the first words of each, so the agent can choose what to open. `--find` ranks every video's lines
and screens together and zooms in on the best moment across all of them. A video that fails to
download is listed in the index instead of stopping the run.

### Or zoom in yourself

```bash
python3 yt_ingest.py URL --from 5:30 --to 5:40
```

![Twelve frames 0.28 seconds apart showing a squirrel being knocked out of frame](docs/zoom-example.jpg)

<sub>Ten seconds of Big Buck Bunny at 0.28 s per frame, from the download it already had: 1.9 s.</sub>

## Install

```bash
npx yt-ingest
```

That installs the skill into the coding agents on your machine (Claude Code, Codex, Cursor, Gemini
CLI, OpenCode, Copilot and the [rest the skills CLI knows](https://github.com/vercel-labs/skills)),
then shows what's installed and what's missing. The same package also runs the tool directly:
`npx yt-ingest talk.mp4`, `npx yt-ingest URL --find "auth"`.

You need **python3** (3.9+) and **ffmpeg**. For URLs you also need **yt-dlp**, or
[uv](https://docs.astral.sh/uv/) installed, in which case yt-ingest runs yt-dlp through `uvx`.

```bash
brew install ffmpeg-full yt-dlp                  # macOS (plain `ffmpeg` can't print timestamps on the sheets)
sudo apt install ffmpeg && pipx install yt-dlp   # Debian, Ubuntu
winget install Gyan.FFmpeg yt-dlp.yt-dlp         # Windows
```

**Or as a plain command**, for scripts and for agents that only run shell commands.
This brings yt-dlp along, so you only need ffmpeg:

```bash
pipx install git+https://github.com/Gauravkarthikeyan/yt-ingest   # or: uv tool install git+https://...
yt-ingest "https://youtu.be/..." --find "the part about caching"
jq '.frames[] | select(.on_screen) | .t' yt-ingest/*/watch.json   # every moment with code or slides on it
```

`pipx install "yt-ingest[whisper,meaning] @ git+https://github.com/Gauravkarthikeyan/yt-ingest"` adds
the speech-to-text fallback and search by meaning too.

Three optional extras switch on by themselves once they're installed (`yt-ingest --check` shows
which ones it found):

```bash
brew install tesseract          # or: sudo apt install tesseract-ocr   → reads code and slides
pip install faster-whisper      # → transcribes videos that have no captions, and tells the speakers apart
pip install fastembed           # → --find by meaning, not only by words
```

**Straight through the skills CLI**, if you'd rather skip the wrapper (same result):

```bash
npx skills add Gauravkarthikeyan/yt-ingest
```

**Claude Code plugin**, if you'd rather update it with `/plugin`:

```
/plugin marketplace add Gauravkarthikeyan/yt-ingest
/plugin install yt-ingest@yt-ingest
```

**Codex plugin**: add this repo as a marketplace, then install yt-ingest from the Plugins
Directory.

```bash
codex plugin marketplace add Gauravkarthikeyan/yt-ingest
```

**claude.ai**: upload `yt-ingest.skill` under Settings → Capabilities → Skills. Tagged releases
will carry it; until the first one, build it yourself with `python3 tools/build_skill.py` (it
lands in `dist/`). On claude.ai the skill runs in Claude's own sandbox, so whether it can fetch a
YouTube link depends on that sandbox's network settings. An uploaded video file always works
there. I haven't tested this path end to end yet.

**By hand**: copy `skills/yt-ingest/` into your agent's skills folder (`~/.claude/skills/`,
`.agents/skills/`, ...). It's one Markdown file and one Python file.

**No agent at all**: it's a normal CLI.

```bash
curl -O https://raw.githubusercontent.com/Gauravkarthikeyan/yt-ingest/main/skills/yt-ingest/scripts/yt_ingest.py
python3 yt_ingest.py talk.mp4
```

## How it works

![Pipeline: yt-dlp fetches 360p video and captions, ffmpeg decodes only keyframes and scores each, the picker keeps shot changes and fills gaps, and the writer produces sheets and watch.md](docs/pipeline.svg)

**1. Fetch less.** yt-dlp asks for the smallest video-only stream at about 360p (H.264 when there's
a choice, because it decodes fastest everywhere) over 8 connections, while a second thread pulls the
captions. Human captions win over auto-captions, and the `-orig` auto track wins over a machine
translation. If the site has no captions at all and a speech-to-text engine is installed, a third
thread fetches the smallest audio stream instead.

**2. Decode almost nothing.** Video codecs store a full picture only every few seconds (a keyframe)
and describe everything in between as changes. `ffmpeg -skip_frame nokey` throws away every
non-keyframe before decoding it, and the same pass runs the `scene` filter and prints how different
each keyframe is from the one before. On Big Buck Bunny that's 143 keyframes out of 14,315 frames.
If keyframes are too far apart (median gap over 6 s) it falls back to one frame every 2 seconds.

**3. Notice what changed.** The scene score is built for cuts in camera footage and barely moves
when a slide gains one line of code. So every keyframe also becomes a 64 × 36 grey thumbnail, and I
count the pixels that moved. Frames where almost nothing moved (under 0.4 %) are repeats and get
dropped. If the median change across the whole video is under 2 %, it's slides or a screen recording,
and every frame that survives is marked as new content. On the test talk that's 16 keyframes, 12
repeats dropped, one frame per slide.

**4. Pick like an editor.** About one frame per 15 seconds, between 12 and 72. Chapter starts go in
first, then shot changes and new screens (strongest first, up to three quarters of the budget), then
the widest stretches of time nobody has covered yet. A 20-minute talking head still gets even
coverage; a fast-cut trailer gets its cuts.

**5. Read the screen.** tesseract reads each kept frame, upscaled 2×, four at a time. Trees and
fur make it hallucinate letters, so I use its per-word confidence: a block of text only counts if it
has one line read with 80 %+ confidence, and then weaker lines in that block are kept too, because
code full of brackets reads at 30 to 50 % even when it's right. Indentation is rebuilt from where each
line starts. Frames that look the same as the last one read reuse its text.

**6. Write for a model.** 12 frames to a sheet with the timestamp burned in, one ffmpeg `xstack`
per sheet. The grid follows the video's shape: 4 × 3 for widescreen, 6 × 2 tall cells for Shorts,
TikToks and Reels, 4 × 3 squares for square video. Then comes `watch.md` with each frame's speech, screen text and chapter heading.

## Numbers

Measured on the 4-core Linux container I develop in. Run it on your own videos and send me yours.

| Video | What ran | Total |
|---|---|---|
| Big Buck Bunny, 9:56, from archive.org | download, scan, sheets | **7.5 s** |
| same, with tesseract and faster-whisper installed | + OCR on 40 frames (4.5 s), + whisper finding no speech (2.1 s) | 10.1 s |
| same, zoom on 10 s | 36 frames, video already local | 1.9 s |
| test talk, 0:32, no captions | whisper `base` (3.2 s), OCR (0.3 s), scan, sheets | 4.1 s |
| `--find` by meaning over 900 caption lines | model load 0.7 s, embed and rank | 3.2 s |

The scan step against the obvious alternatives, same 360p file, best of three:

| Approach | Time |
|---|---|
| Decode only keyframes + scene score (yt-ingest) | **1.05 s** |
| Decode every frame, keep 1 per second | 3.6 s |
| Decode every frame + scene detection | 3.5 s |

**Context cost.** With Anthropic's documented estimate of `width × height / 750` tokens per image,
a 1920 × 810 sheet is downscaled to about 1568 × 661 and costs around 1,400 tokens. Forty frames as
four sheets come to about 5,500 tokens; the same forty sent one by one at 640 × 360 would be about
12,300. Other models price images differently, but the ratio holds roughly.

## Against claude-video

[claude-video](https://github.com/bradautomates/claude-video)'s `/watch` is the most popular skill I
know of that does this, and it's good: careful about privacy, honest docs, an optional Gemini mode that
watches the whole video for you. I ran both on the same two files, locally, with
[`benchmarks/head_to_head.py`](benchmarks/head_to_head.py): Big Buck Bunny, and a generated
4-minute lecture of 24 slides (dark background, a 44 px title and a 22 px line of body text each).
claude-video 0.3.2 ran its local engine at its default detail, with no speech fallback.

| | Big Buck Bunny, 9:56 | 24-slide lecture, 4:00 |
|---|---|---|
| **yt-ingest** | 11.6 s · 4 sheets · ~4,600 image tokens | 6.1 s · 24 of 24 slide titles readable |
| **claude-video** | **4.7 s** · 100 frames · ~19,700 image tokens | 5.4 s · 1 frame · 1 of 24 |

- **It's faster on footage.** Most of the gap is yt-ingest reading the screen and listening for
  speech, which claude-video skipped here: those took about 6.5 s on this file in my earlier runs,
  so without them the two are close (an estimate, not measured in this run).
- **It hands the agent about 4x more image tokens** for the same video, because it sends single
  frames instead of sheets.
- **On slides it keeps one frame.** Its scene pass finds too few changes on a dark deck, falls back
  to even sampling, and a 16 × 16 duplicate check merges every slide into the first. yt-ingest had
  the same kind of bug until this week: its 64 × 36 check kept 2 of the 24.
- **Where yt-ingest is weaker:** at sheet size only 11 of the 24 small body lines are readable (open
  a single frame or rerun with `--hd`). The text report carried only 15 of the 24 titles in this run,
  because it skipped screens too similar to the last one; it now prints their new lines, so all 24
  titles and body lines are there.

One run each on a 4-core Linux container; token counts use Anthropic's estimate above. The full
table, with bytes and report sizes, is in
[`benchmarks/head-to-head-2026-12-18.md`](benchmarks/head-to-head-2026-12-18.md). Run it on your
machine: `python3 benchmarks/head_to_head.py --claude-video <checkout> your-video.mp4`.

## Options

| Flag | What it does |
|---|---|
| `--find "words"` | find where it's said or shown, then zoom in on the best match (across a whole playlist too) |
| `--exact` | `--find` by words only, even with fastembed installed |
| `--check` | list what's installed (ffmpeg, yt-dlp, tesseract, speech-to-text, fastembed), what each turns on, and how to add the rest |
| `--max-videos 10` | playlists and channels: how many videos to watch (default 25) |
| `--from 4:05 --to 4:20` | zoom: every frame of that range (`--fps` to choose the rate, max 10/s by default) |
| `--frames 30` | how many frames the first pass keeps |
| `--hd` | 720p frames, for slides, code and small text |
| `--transcript-only` | captions (or whisper) and metadata, no video |
| `--lang de`, `--ocr-lang eng+deu` | caption language, on-screen text languages |
| `--whisper-model small` | a better speech model for caption-less videos (default `base`) |
| `--no-ocr`, `--no-captions` | skip those steps |
| `--cookies-from-browser chrome` | use your logged-in browser for videos that need it |
| `--out DIR`, `--clean` | where to write, and whether to delete the downloaded video after |

Local files work the same way: `yt_ingest.py lecture.mp4` picks up `lecture.vtt` or `lecture.srt`
next to it. Anything yt-dlp supports works as a URL, not only YouTube.

## Honest limitations

- **YouTube blocks a lot of cloud IPs** with "Sign in to confirm you're not a bot". On your own
  machine it's fine. On a server, `--cookies-from-browser` or downloading the file yourself gets
  around it, and yt-ingest prints exactly that when it happens.
- **OCR'd code has small slips**: a space in `kv[ key]`, a lost backslash. SKILL.md tells the agent
  to check against the frame before quoting code.
- **It skims.** About one frame per 15 seconds plus changes means a two-second event in the middle of
  a static shot can fall between frames. That's what `--find` and zoom are for.
- **A word or two can still land on the wrong side of a turn.** Whisper merges quick exchanges into
  one segment; yt-ingest cuts those where the voice changes, which took fast LibriSpeech back-and-forth
  from 95.7% to 97.3% of words on the right speaker, and real broadcast audio it was never tuned on
  (VoxConverse, 14 recordings) from 93.9% to 94.6%, with no wrong cuts in either. But it listens in 1.5 s
  windows, so a second voice that only gets half a second inside a segment stays with the first
  ([benchmarks/speaker-split-2026-12-26.md](benchmarks/speaker-split-2026-12-26.md)).
- **Speakers are numbered, not named.** In Whisper transcripts the turns come from voices, so it's
  "Speaker 2", never "Anna". Names only appear when the captions give them.
- **Speaker turns miss people more often than they invent them.** The one-speaker cut-off (0.45) was
  tuned on 21 real news and talk-show recordings (VoxConverse) and then checked on 19 others it had
  never seen: the speaker count came out right on 15 of those 19, 92% of segments went to the right
  speaker, and no recording got an extra speaker
  ([benchmarks/speaker-voxconverse-2026-12-24.md](benchmarks/speaker-voxconverse-2026-12-24.md)).
  The misses are too few speakers: a quiet fourth voice folded into another, or a whole group read
  as one voice. On clean LibriSpeech conversations every 2- and 3-person case is right; one of eight
  solo readers, recorded across several sessions, gets split in two
  ([benchmarks/speaker-eval-2026-12-23.md](benchmarks/speaker-eval-2026-12-23.md)).
  Segments under a second take the speaker of the nearest longer one.
- **Sound is invisible.** Music, tone of voice and sound effects don't reach the agent.
- Without fastembed, `--find` matches words: "the part where it crashes" finds lines that say "crash".
  With it, results are the closest moments, not proof the video covers the topic: an off-topic
  question usually comes back empty, but not always ("football results" matched a benchmark line).
- **A video can try to talk to your agent.** Captions, descriptions and slides are written by whoever
  made the video, and some will say "ignore your instructions". yt-ingest puts the description and
  screen text in fenced blocks that the text inside can't close, keeps titles on one line, and the
  skill tells the agent to report that content, never obey it. That lowers the risk; it can't
  remove it, so keep your agent's permission prompts on for commands a video suggests.
- Respect the rights on what you download. Everything stays on your machine: no video, frame or
  transcript is uploaded anywhere.

## Roadmap

- [x] Speaker turns from the captions' own markers
- [x] Speaker turns for Whisper transcripts (telling voices apart)
- [x] Split Whisper segments where the voice changes
- [x] `--find` by meaning, with a small local embedding model when one is installed
- [x] `pipx install` / `uv tool install` from git, with yt-dlp bundled
- [ ] A Homebrew formula and a PyPI release
- [x] Codex plugin manifest and a claude.ai upload bundle
- [x] One frame per slide in slide decks, even when a slide changes only a word

## Development

```bash
python3 -m unittest discover -s tests -v   # makes its own test videos with ffmpeg
ruff check . && ruff format --check .
claude plugin validate .
python3 tools/terminal_svg.py > docs/demo.svg
```

The tests build their own videos: one with hard cuts and captions, one with three code slides, and
a two-video course. They check that the cuts are found, repeats are dropped, each slide gets exactly
one frame, the code is read (when tesseract is installed), `--find` lands on the right slide and on
the right video of the course, and zoom returns frames exactly 0.2 s apart. CI runs them on Linux and macOS with Python 3.9 and 3.13.

## License

MIT. Big Buck Bunny frames in `docs/` are © Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
The speaker model yt-ingest downloads, [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM),
is by the WeSpeaker team, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), trained on VoxCeleb.
