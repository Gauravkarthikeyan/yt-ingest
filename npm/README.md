# yt-ingest

Let your coding agent watch a video in seconds. yt-ingest turns a YouTube link (or any video URL
or local file) into timestamped contact sheets, captions lined up with each frame, the code and
slides read off the screen, and a search that lands on the right moment.

```bash
npx yt-ingest
```

installs the skill into the coding agents on your machine (Claude Code, Codex, Cursor, Gemini CLI,
OpenCode, Copilot and more, through the [skills CLI](https://github.com/vercel-labs/skills)) and
then shows what's installed. Flags after `install` go to the skills CLI:
`npx yt-ingest install -g -y`.

Run it directly too (needs python3 and ffmpeg):

```bash
npx yt-ingest "https://youtu.be/..." --find "where they set up auth"
npx yt-ingest talk.mp4
npx yt-ingest --check
```

Everything runs on your machine. Docs, benchmarks and how it works:
https://github.com/Gauravkarthikeyan/yt-ingest

MIT © Gaurav Karthik
