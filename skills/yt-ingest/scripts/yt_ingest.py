#!/usr/bin/env python3
"""yt-ingest: let an AI agent watch a video in seconds.

Instead of decoding every frame, it decodes only the keyframes of a low-res
copy, scores how much each one changed, keeps the moments that matter, lays
them out as timestamped contact sheets, and lines the captions up with them in
one markdown file. A second mode ("zoom") does true frame-by-frame on a range.

    yt-ingest URL                       # watch the whole video
    yt-ingest URL --from 4:10 --to 4:40 # frame by frame on half a minute
    yt-ingest ./talk.mp4                # local files work too

Needs ffmpeg/ffprobe. For URLs it also needs yt-dlp (found on PATH, as a
Python module, or run through `uvx`). Standard library only, Python 3.9+.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "0.1.0"
SHEET_COLS, SHEET_ROWS = 4, 3
CELL_W, CELL_H = 480, 270
SCENE_CUT = 0.25  # ffmpeg scene score above which a keyframe counts as a new shot


class IngestError(Exception):
    """A failure with a message written for the agent (and the human) to act on."""


# --------------------------------------------------------------------------- time


def parse_time(s: str) -> float:
    """'90', '1:30', '01:02:03.5' -> seconds."""
    parts = s.strip().split(":")
    if not parts or len(parts) > 3 or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise argparse.ArgumentTypeError(f"not a time: {s!r} (use 90, 1:30 or 1:02:03)")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def fmt_time(t: float, precise: bool = False) -> str:
    """Seconds -> '4:05', '1:02:03', or with precise=True '4:05.40'."""
    whole = int(t)
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    out = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    if precise:
        out += f".{int(round((t - whole) * 100)) % 100:02d}"
    return out


# --------------------------------------------------------------------- captions


@dataclass
class Cue:
    start: float
    end: float
    text: str


_TAG = re.compile(r"<[^>]+>")
_VTT_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})")


def _vtt_secs(m: re.Match) -> float:
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000


def parse_vtt(text: str) -> list[Cue]:
    """WebVTT or SRT. YouTube's auto-captions repeat each line as it scrolls;
    only text not already said in the previous cue is kept."""
    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            if "-->" in line:
                times = list(_VTT_TIME.finditer(line))
                if len(times) < 2:
                    break
                body = " ".join(html.unescape(_TAG.sub("", ln)).strip() for ln in lines[i + 1 :])
                body = re.sub(r"\s+", " ", body).strip()
                if body:
                    cues.append(Cue(_vtt_secs(times[0]), _vtt_secs(times[1]), body))
                break
    return _drop_rolling_repeats(cues)


def _drop_rolling_repeats(cues: list[Cue]) -> list[Cue]:
    out: list[Cue] = []
    prev = ""
    for c in cues:
        text = c.text
        if prev and text.startswith(prev):
            text = text[len(prev) :].strip()
        elif prev:
            # Rolling captions: the new cue starts with the tail of the previous one.
            words, pw = text.split(), prev.split()
            for k in range(min(len(words), len(pw)), 0, -1):
                if pw[-k:] == words[:k]:
                    text = " ".join(words[k:])
                    break
        prev = c.text
        if text:
            out.append(Cue(c.start, c.end, text))
    return out


def parse_json3(data: dict) -> list[Cue]:
    """YouTube's json3 caption format: events with word segments."""
    cues: list[Cue] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs or "tStartMs" not in ev:
            continue
        text = re.sub(r"\s+", " ", "".join(s.get("utf8", "") for s in segs)).strip()
        if text:
            start = ev["tStartMs"] / 1000
            cues.append(Cue(start, start + ev.get("dDurationMs", 0) / 1000, text))
    return cues


def load_captions(path: Path) -> list[Cue]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".json3":
        return parse_json3(json.loads(raw))
    return parse_vtt(raw)


# ----------------------------------------------------------------- frame choice


@dataclass
class Keyframe:
    t: float
    score: float
    path: Path


def auto_budget(duration: float) -> int:
    """About one frame per 15 s of video, between 12 and 72."""
    return max(12, min(72, round(duration / 15)))


def choose_frames(frames: list[Keyframe], budget: int, duration: float) -> list[Keyframe]:
    """Keep shot changes first (highest scene score), then fill the biggest gaps
    in time, so a talking head still gets even coverage and a slide deck gets
    every slide. Frames closer than `min_gap` to a kept one are skipped."""
    if len(frames) <= budget:
        return list(frames)
    span = max(duration, frames[-1].t - frames[0].t, 1.0)
    min_gap = max(1.0, span / (budget * 4))
    kept: list[Keyframe] = [frames[0]]

    def far_enough(f: Keyframe) -> bool:
        return all(abs(f.t - k.t) >= min_gap for k in kept)

    cuts = sorted((f for f in frames[1:] if f.score >= SCENE_CUT), key=lambda f: -f.score)
    for f in cuts:
        if len(kept) >= int(budget * 0.75):
            break
        if far_enough(f):
            kept.append(f)

    while len(kept) < budget:
        times = sorted(k.t for k in kept) + [frames[0].t + span]
        gaps = sorted(((b - a, a) for a, b in zip(times, times[1:])), reverse=True)
        added = False
        for width, start in gaps:
            if width < 2 * min_gap:
                break
            mid = start + width / 2
            best = min((f for f in frames if far_enough(f)), key=lambda f: abs(f.t - mid), default=None)
            if best is not None and abs(best.t - mid) < width / 2:
                kept.append(best)
                added = True
                break
        if not added:
            break
    return sorted(kept, key=lambda f: f.t)


# ------------------------------------------------------------------------ tools


def run(cmd: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def need(binary: str, hint: str) -> str:
    path = shutil.which(binary)
    if not path:
        raise IngestError(f"{binary} not found. {hint}")
    return path


FFMPEG_HINT = "Install ffmpeg: `brew install ffmpeg`, `sudo apt install ffmpeg`, or `winget install Gyan.FFmpeg`."


def ytdlp_cmd() -> list[str]:
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    try:
        import yt_dlp  # noqa: F401

        return [sys.executable, "-m", "yt_dlp"]
    except ImportError:
        pass
    if shutil.which("uvx"):
        return ["uvx", "yt-dlp"]
    raise IngestError(
        "yt-dlp not found. Install it with `pipx install yt-dlp`, `brew install yt-dlp` or `pip install -U yt-dlp` "
        "(or install uv, and yt-ingest will run it through `uvx`)."
    )


def ytdlp_base(args: argparse.Namespace) -> list[str]:
    cmd = ytdlp_cmd() + ["--no-playlist", "--no-warnings", "--quiet"]
    # YouTube now needs a JavaScript runtime. yt-dlp only tries deno by itself.
    if not shutil.which("deno") and shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    if args.cookies_from_browser:
        cmd += ["--cookies-from-browser", args.cookies_from_browser]
    if args.cookies:
        cmd += ["--cookies", str(args.cookies)]
    return cmd


def explain_ytdlp_failure(stderr: str) -> str:
    err = stderr.strip().splitlines()
    last = next((ln for ln in reversed(err) if ln.startswith("ERROR")), err[-1] if err else "unknown error")
    if "confirm you" in stderr and "bot" in stderr:
        return (
            f"{last}\nYouTube is refusing this machine (common on cloud and CI IPs). Try one of:\n"
            "  --cookies-from-browser chrome   (or firefox, safari, edge: uses your logged-in browser)\n"
            "  --cookies cookies.txt           (exported from a browser)\n"
            "  or download the video yourself and run yt-ingest on the file."
        )
    if "Private video" in stderr or "members-only" in stderr or "Sign in" in stderr:
        return f"{last}\nThis video needs a login: pass --cookies-from-browser <browser>."
    if "Unsupported URL" in stderr:
        return f"{last}\nyt-dlp doesn't support this site. Download the file and pass its path instead."
    return last


# ------------------------------------------------------------------- the source


@dataclass
class Source:
    id: str
    title: str
    url: str | None
    duration: float
    uploader: str = ""
    upload_date: str = ""
    description: str = ""
    chapters: list[dict] = field(default_factory=list)
    video: Path | None = None
    captions: list[Cue] = field(default_factory=list)
    caption_kind: str = ""  # "captions", "auto-captions", "sidecar" or ""
    video_offset: float = 0.0  # where the downloaded file starts (zoom downloads only a section)


def probe_duration(video: Path) -> float:
    ffprobe = need("ffprobe", FFMPEG_HINT)
    out = run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video)])
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise IngestError(f"ffprobe couldn't read {video}: {out.stderr.strip()[-300:]}") from None


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")[:60] or "video"


def local_source(path: Path) -> Source:
    if not path.is_file():
        raise IngestError(f"No such file: {path}")
    src = Source(id=slug(path.stem), title=path.stem, url=None, duration=probe_duration(path), video=path.resolve())
    for ext in (".json3", ".vtt", ".srt"):
        for side in sorted(path.parent.glob(f"{path.stem}*{ext}")):
            src.captions, src.caption_kind = load_captions(side), "sidecar"
            return src
    return src


def pick_caption_lang(info: dict, wanted: str | None) -> tuple[str, str] | None:
    """(language code, 'subtitles' | 'automatic_captions'), preferring human captions."""
    subs = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    auto = info.get("automatic_captions") or {}
    lang = wanted or info.get("language") or "en"
    base = lang.split("-")[0]

    def find(pool: dict, prefer_orig: bool = False) -> str | None:
        keys = list(pool)
        order = ([f"{lang}-orig", f"{base}-orig"] if prefer_orig else []) + [lang, base]
        order += [k for k in keys if k.split("-")[0] == base]
        return next((k for k in order if k in pool), None)

    if (k := find(subs)) is not None:
        return k, "subtitles"
    if (k := find(auto, prefer_orig=True)) is not None:
        return k, "automatic_captions"
    if subs:  # some human captions, just not in that language
        return next(iter(subs)), "subtitles"
    return None


def remote_source(
    url: str, work: Path, args: argparse.Namespace, *, want_video: bool, section: tuple[float, float] | None
) -> Source:
    info_path = work / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
    else:
        res = run(ytdlp_base(args) + ["--dump-single-json", "--skip-download", url], timeout=180)
        if res.returncode != 0 or not res.stdout.strip():
            raise IngestError(explain_ytdlp_failure(res.stderr))
        info = json.loads(res.stdout)
        info_path.write_text(json.dumps(info))
    src = Source(
        id=info.get("id") or slug(url),
        title=info.get("title") or url,
        url=info.get("webpage_url") or url,
        duration=float(info.get("duration") or 0),
        uploader=info.get("uploader") or info.get("channel") or "",
        upload_date=info.get("upload_date") or "",
        description=info.get("description") or "",
        chapters=info.get("chapters") or [],
    )

    def get_captions() -> None:
        if args.no_captions:
            return
        choice = pick_caption_lang(info, args.lang)
        if not choice:
            return
        lang, pool = choice
        existing = sorted(work.glob(f"captions.{lang}.*"))
        if not existing:
            flag = "--write-subs" if pool == "subtitles" else "--write-auto-subs"
            run(
                ytdlp_base(args)
                + [
                    "--load-info-json",
                    str(info_path),
                    "--skip-download",
                    flag,
                    "--sub-langs",
                    lang,
                    "--sub-format",
                    "json3/vtt/srt/best",
                    "-o",
                    str(work / "captions.%(ext)s"),
                ],
                timeout=180,
            )
            existing = sorted(work.glob(f"captions.{lang}.*"))
        if existing:
            src.captions = load_captions(existing[0])
            src.caption_kind = "captions" if pool == "subtitles" else "auto-captions"

    def get_video() -> None:
        if not want_video:
            return
        height = 720 if args.hd else 360
        name = f"video-{height}p" + (f"-{int(section[0])}-{int(section[1])}" if section else "")
        found = [p for p in work.glob(f"{name}.*") if p.suffix not in (".part", ".ytdl")]
        if found:
            src.video = found[0]
            return
        cmd = ytdlp_base(args) + [
            "--load-info-json",
            str(info_path),
            "-f",
            f"bv*[height<={height}]/b[height<={height}]/bv*/b",
            "-S",
            f"res:{height},vcodec:avc1,+size",
            "-N",
            "8",
            "--no-part",
            "-o",
            str(work / f"{name}.%(ext)s"),
        ]
        if section:
            cmd += ["--download-sections", f"*{section[0]:.2f}-{section[1]:.2f}", "--force-keyframes-at-cuts"]
        res = run(cmd, timeout=3600)
        found = [p for p in work.glob(f"{name}.*") if p.suffix not in (".part", ".ytdl")]
        if res.returncode != 0 or not found:
            raise IngestError("Couldn't download the video: " + explain_ytdlp_failure(res.stderr))
        src.video = found[0]

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for fut in [pool.submit(get_captions), pool.submit(get_video)]:
            fut.result()
    if not src.duration and src.video:
        src.duration = probe_duration(src.video)
    return src


# ----------------------------------------------------------------- frames, sheets


def scan_keyframes(video: Path, out: Path, *, width: int) -> list[Keyframe]:
    """One pass, keyframes only: every I-frame as a JPEG plus its scene score."""
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "scores.txt"
    vf = f"select='gte(scene\\,0)',metadata=print:file={_ff_path(scores)},scale={width}:-2"
    res = run(
        [
            need("ffmpeg", FFMPEG_HINT),
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "error",
            "-skip_frame",
            "nokey",
            "-i",
            str(video),
            "-an",
            "-sn",
            "-vf",
            vf,
            "-fps_mode",
            "vfr",
            "-q:v",
            "3",
            "-y",
            str(out / "%06d.jpg"),
        ]
    )
    if res.returncode != 0:
        raise IngestError(f"ffmpeg failed while scanning: {res.stderr.strip()[-400:]}")
    return _read_scores(scores, out)


def scan_dense(video: Path, out: Path, *, width: int, fps: float, start: float = 0, end: float | None = None) -> list[Keyframe]:
    """Every frame at `fps` (true frame-by-frame for zoom, and the fallback when
    keyframes are too sparse to see what happens between them)."""
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "scores.txt"
    vf = f"fps={fps},select='gte(scene\\,0)',metadata=print:file={_ff_path(scores)},scale={width}:-2"
    cmd = [need("ffmpeg", FFMPEG_HINT), "-hide_banner", "-nostats", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video)]
    if end is not None:
        cmd += ["-t", f"{max(end - start, 0.05):.3f}"]
    cmd += ["-an", "-sn", "-vf", vf, "-fps_mode", "vfr", "-q:v", "3", "-y", str(out / "%06d.jpg")]
    res = run(cmd)
    if res.returncode != 0:
        raise IngestError(f"ffmpeg failed while decoding: {res.stderr.strip()[-400:]}")
    frames = _read_scores(scores, out)
    for f in frames:  # -ss before -i resets timestamps to the range start
        f.t += start
    return frames


def _ff_path(p: Path) -> str:
    """A path inside an ffmpeg filter string: colons and backslashes escaped."""
    return str(p).replace("\\", "/").replace(":", "\\\\:").replace("'", "\\'")


def _read_scores(scores: Path, out: Path) -> list[Keyframe]:
    frames: list[Keyframe] = []
    t: float | None = None
    score = 0.0
    lines = scores.read_text().splitlines() if scores.exists() else []
    for line in lines + ["frame:end"]:
        if line.startswith("frame:"):
            if t is not None:
                frames.append(Keyframe(t, score, out / f"{len(frames) + 1:06d}.jpg"))
            m = re.search(r"pts_time:([-\d.e]+)", line)
            t, score = (float(m.group(1)) if m else None), 0.0
        elif line.startswith("lavfi.scene_score="):
            score = float(line.split("=", 1)[1])
    scores.unlink(missing_ok=True)
    return [f for f in frames if f.path.exists()]


def contact_sheets(frames: list[Keyframe], out: Path, *, precise: bool) -> list[Path]:
    """12 frames per image, each labelled with its timestamp."""
    out.mkdir(parents=True, exist_ok=True)
    per = SHEET_COLS * SHEET_ROWS
    sheets: list[Path] = []
    for n, i in enumerate(range(0, len(frames), per), start=1):
        group = frames[i : i + per]
        target = out / f"sheet-{n:02d}.jpg"
        if not _sheet(group, target, labels=True, precise=precise) and not _sheet(group, target, labels=False, precise=precise):
            raise IngestError(f"ffmpeg couldn't build {target.name}")
        sheets.append(target)
    return sheets


def _sheet(group: list[Keyframe], target: Path, *, labels: bool, precise: bool) -> bool:
    inputs: list[str] = []
    chains: list[str] = []
    rows = (len(group) + SHEET_COLS - 1) // SHEET_COLS
    for k, f in enumerate(group):
        inputs += ["-i", str(f.path)]
        chain = (
            f"[{k}:v]scale={CELL_W}:{CELL_H}:force_original_aspect_ratio=decrease,"
            f"pad={CELL_W}:{CELL_H}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
        if labels:
            label = fmt_time(f.t, precise).replace(":", "\\:")
            chain += f",drawtext=text='{label}':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
        chains.append(chain + f"[c{k}]")
    for k in range(len(group), rows * SHEET_COLS):  # blank cells on the last row
        chains.append(f"color=c=black:s={CELL_W}x{CELL_H}:d=1[c{k}]")
    cells = rows * SHEET_COLS
    layout = "|".join(f"{(k % SHEET_COLS) * CELL_W}_{(k // SHEET_COLS) * CELL_H}" for k in range(cells))
    graph = ";".join(chains) + ";" + "".join(f"[c{k}]" for k in range(cells)) + f"xstack=inputs={cells}:layout={layout}[out]"
    res = run(
        [
            need("ffmpeg", FFMPEG_HINT),
            "-hide_banner",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            "-y",
            str(target),
        ]
    )
    return res.returncode == 0 and target.exists()


# ------------------------------------------------------------------------- write


def text_between(cues: list[Cue], start: float, end: float) -> str:
    return " ".join(c.text for c in cues if start <= c.start < end).strip()


def write_report(
    src: Source, frames: list[Keyframe], sheets: list[Path], out: Path, *, zoom: tuple[float, float] | None, stats: dict
) -> Path:
    precise = zoom is not None
    per = SHEET_COLS * SHEET_ROWS
    lines = [f"# {src.title}", ""]
    meta = [
        m
        for m in [src.uploader, fmt_time(src.duration) if src.duration else "", _date(src.upload_date), src.url or str(src.video)]
        if m
    ]
    lines += [" · ".join(meta), ""]
    if zoom:
        lines += [
            f"**Zoomed in on {fmt_time(zoom[0], True)}–{fmt_time(zoom[1], True)}:** {len(frames)} frames, "
            f"every {stats['every']:.2f} s, in order.",
            "",
        ]
    else:
        lines += [
            f"**{len(frames)} moments** picked from {stats['scanned']} keyframes "
            f"({stats['cuts']} shot changes). Captions: {src.caption_kind or 'none'}.",
            "",
        ]
    lines += [
        "How to read this: open the sheets in `sheets/` first (12 frames each, timestamp in the top-left corner,",
        "left to right, top to bottom). The timeline below pairs each frame with what is said until the next one.",
        "For frame-by-frame detail on any range, run yt-ingest again with `--from` and `--to`.",
        "",
    ]
    if sheets:
        lines += ["## Sheets", ""]
        for n, s in enumerate(sheets):
            group = frames[n * per : (n + 1) * per]
            lines.append(f"- `sheets/{s.name}`: {fmt_time(group[0].t, precise)} to {fmt_time(group[-1].t, precise)}")
        lines.append("")
    if src.description and not zoom:
        desc = src.description.strip()
        lines += ["## Description", "", desc[:1200] + ("…" if len(desc) > 1200 else ""), ""]
    if src.chapters and not zoom:
        lines += ["## Chapters", ""] + [f"- {fmt_time(c.get('start_time', 0))} {c.get('title', '')}" for c in src.chapters] + [""]
    lines += ["## Timeline", ""]
    chapter_at = _chapter_lookup(src.chapters)
    last_chapter = None
    for i, f in enumerate(frames):
        end = frames[i + 1].t if i + 1 < len(frames) else (zoom[1] if zoom else max(src.duration, f.t) + 1)
        chapter = chapter_at(f.t)
        if chapter and chapter != last_chapter:
            lines += [f"### Chapter: {chapter}", ""]
            last_chapter = chapter
        sheet_no, cell = divmod(i, per)
        tag = " · new shot" if f.score >= SCENE_CUT and not zoom else ""
        lines.append(f"**[{fmt_time(f.t, precise)}]** `frames/{f.path.name}` (sheet {sheet_no + 1}, #{cell + 1}){tag}")
        # The first frame also owns anything said before it.
        said = text_between(src.captions, f.t if (i or zoom) else float("-inf"), end)
        if said:
            lines.append(f"> {said}")
        lines.append("")
    if src.captions and not frames:
        lines += ["(No frames: transcript only. See `transcript.md`.)", ""]
    lines += ["---", f"yt-ingest {VERSION} · " + " · ".join(f"{k} {v}" for k, v in stats["timings"].items())]
    report = out / ("watch.md" if not zoom else f"zoom-{_stamp(zoom[0])}-{_stamp(zoom[1])}.md")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if src.captions:
        (out / "transcript.md").write_text(_transcript(src), encoding="utf-8")
    return report


def _transcript(src: Source) -> str:
    """Paragraphs of about 30 s each, timestamped, for reading or grepping."""
    paras: list[str] = []
    cur: list[str] = []
    start = src.captions[0].start
    for c in src.captions:
        if cur and c.start - start >= 30:
            paras.append(f"**[{fmt_time(start)}]** " + " ".join(cur))
            cur, start = [], c.start
        cur.append(c.text)
    if cur:
        paras.append(f"**[{fmt_time(start)}]** " + " ".join(cur))
    return f"# Transcript: {src.title}\n\n" + "\n\n".join(paras) + "\n"


def _chapter_lookup(chapters: list[dict]):
    spans = sorted((float(c.get("start_time", 0)), float(c.get("end_time", 1e12)), c.get("title", "")) for c in chapters)
    return lambda t: next((title for s, e, title in spans if s <= t < e), None)


def _date(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}" if re.fullmatch(r"\d{8}", d or "") else ""


def _stamp(t: float) -> str:
    return fmt_time(t, True).replace(":", "-").replace(".", "_")


# -------------------------------------------------------------------------- main


@dataclass
class Result:
    report: Path
    source: Source
    frames: list[Keyframe]
    sheets: list[Path]


def ingest(args: argparse.Namespace) -> Result:
    t0 = time.perf_counter()
    timings: dict[str, str] = {}

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        timings[name] = f"{now - since:.1f}s"
        return now

    zoom = (args.start, args.end) if args.start is not None or args.end is not None else None
    is_file = Path(args.source).expanduser().exists()
    root = Path(args.out).expanduser()

    if is_file:
        src = local_source(Path(args.source).expanduser())
        work = root / src.id
        work.mkdir(parents=True, exist_ok=True)
    else:
        if not re.match(r"https?://", args.source):
            raise IngestError(f"Not a file and not a URL: {args.source}")
        work = root / ("pending-" + slug(args.source)[-24:])
        work.mkdir(parents=True, exist_ok=True)
        # Learn the id first so repeat runs reuse the same folder (and its download).
        try:
            src = remote_source(args.source, work, args, want_video=False, section=None)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        final = root / slug(src.id)
        if final != work:
            if final.exists():
                for p in work.iterdir():
                    if not (final / p.name).exists():
                        p.replace(final / p.name)
                shutil.rmtree(work, ignore_errors=True)
            else:
                work.replace(final)
            work = final

    if zoom:
        start = max(0.0, zoom[0] or 0.0)
        end = min(zoom[1] if zoom[1] is not None else src.duration or start + 30, src.duration or 1e12)
        if end <= start:
            raise IngestError(f"--to must be after --from (got {fmt_time(start)} to {fmt_time(end)}).")
        zoom = (start, end)

    t = lap("metadata", t0)
    if not is_file:
        full = sorted(work.glob(f"video-{720 if args.hd else 360}p.*"))
        if zoom and full:
            src.video = full[0]  # already have the whole thing: no download needed
            src = _with_captions(src, work)
        else:
            section = (max(0, zoom[0] - 1), zoom[1] + 1) if zoom else None
            src = remote_source(args.source, work, args, want_video=not args.transcript_only, section=section)
            if section:
                src.video_offset = section[0]
        t = lap("download", t)

    frames: list[Keyframe] = []
    sheets: list[Path] = []
    stats: dict = {"timings": timings, "scanned": 0, "cuts": 0, "every": 0.0}
    if not args.transcript_only and src.video:
        width = 1280 if args.hd else 640
        tmp = work / ".scan"
        shutil.rmtree(tmp, ignore_errors=True)
        if zoom:
            offset = src.video_offset
            span = zoom[1] - zoom[0]
            fps = args.fps or min(10.0, max(1.0, 36 / span))
            stats["every"] = 1 / fps
            frames = scan_dense(src.video, tmp, width=width, fps=fps, start=zoom[0] - offset, end=zoom[1] - offset)
            for f in frames:
                f.t += offset
            frames = frames[: args.frames or 96]
        else:
            frames = scan_keyframes(src.video, tmp, width=width)
            gaps = [b.t - a.t for a, b in zip(frames, frames[1:])]
            median_gap = sorted(gaps)[len(gaps) // 2] if gaps else 0
            if median_gap > 6 or len(frames) < 4:
                # Keyframes too far apart to trust: decode one frame every 2 s instead.
                shutil.rmtree(tmp, ignore_errors=True)
                frames = scan_dense(src.video, tmp, width=width, fps=0.5)
            stats["scanned"] = len(frames)
            stats["cuts"] = sum(1 for f in frames[1:] if f.score >= SCENE_CUT)
            frames = choose_frames(frames, args.frames or auto_budget(src.duration), src.duration)
        t = lap("frames", t)
        frames = _keep(frames, work / ("frames" if not zoom else f"zoom-{_stamp(zoom[0])}-{_stamp(zoom[1])}"), precise=bool(zoom))
        shutil.rmtree(tmp, ignore_errors=True)
        sheets_dir = work / ("sheets" if not zoom else f"zoom-{_stamp(zoom[0])}-{_stamp(zoom[1])}-sheets")
        if not args.no_sheets:
            shutil.rmtree(sheets_dir, ignore_errors=True)
            sheets = contact_sheets(frames, sheets_dir, precise=bool(zoom))
        t = lap("sheets", t)

    timings["total"] = f"{time.perf_counter() - t0:.1f}s"
    report = write_report(src, frames, sheets, work, zoom=zoom, stats=stats)
    if args.clean and not is_file:
        for p in work.glob("video-*"):
            p.unlink(missing_ok=True)
    return Result(report, src, frames, sheets)


def _with_captions(src: Source, work: Path) -> Source:
    caps = sorted(work.glob("captions.*"))
    if caps:
        src.captions = load_captions(caps[0])
        src.caption_kind = "captions"
    return src


def _keep(frames: list[Keyframe], dest: Path, *, precise: bool) -> list[Keyframe]:
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    kept = []
    for i, f in enumerate(frames, start=1):
        name = f"{i:03d}_{_stamp(f.t) if precise else fmt_time(f.t).replace(':', '-')}.jpg"
        f.path.replace(dest / name)
        kept.append(Keyframe(f.t, f.score, dest / name))
    return kept


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yt-ingest",
        description="Watch a video the fast way: keyframes, contact sheets and captions in one markdown file.",
    )
    p.add_argument("source", help="a YouTube (or any yt-dlp supported) URL, or a local video file")
    p.add_argument("--from", dest="start", type=parse_time, help="zoom: start of the range (90, 1:30, 1:02:03)")
    p.add_argument("--to", dest="end", type=parse_time, help="zoom: end of the range")
    p.add_argument("--fps", type=float, help="zoom: frames per second to decode (default: ~36 frames over the range, max 10/s)")
    p.add_argument("--frames", type=int, help="how many frames to keep (default: ~1 per 15 s, 12 to 72)")
    p.add_argument("--hd", action="store_true", help="720p frames instead of 360p: for slides, code and small text")
    p.add_argument("--lang", help="caption language (default: the video's own language, else en)")
    p.add_argument("--out", default="yt-ingest", help="output folder (default: ./yt-ingest)")
    p.add_argument("--transcript-only", action="store_true", help="captions and metadata only, no video download")
    p.add_argument("--no-captions", action="store_true", help="skip captions")
    p.add_argument("--no-sheets", action="store_true", help="skip contact sheets, keep single frames only")
    p.add_argument(
        "--cookies-from-browser", metavar="BROWSER", help="use a logged-in browser's cookies (chrome, firefox, safari, edge…)"
    )
    p.add_argument("--cookies", type=Path, help="a Netscape-format cookies.txt file")
    p.add_argument("--clean", action="store_true", help="delete the downloaded video afterwards (zoom will re-download)")
    p.add_argument("--version", action="version", version=f"yt-ingest {VERSION}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = ingest(args)
    except IngestError as e:
        print(f"yt-ingest: {e}", file=sys.stderr)
        return 1
    except subprocess.TimeoutExpired as e:
        print(f"yt-ingest: timed out running {e.cmd[0]}", file=sys.stderr)
        return 1
    print(f"Read {res.report}")
    if res.sheets:
        print(f"Then look at {len(res.sheets)} sheet(s): " + ", ".join(str(s) for s in res.sheets))
    dur = fmt_time(res.source.duration) if res.source.duration else "?"
    print(f"{len(res.frames)} frames · captions: {res.source.caption_kind or 'none'} · {dur} of video")
    return 0


if __name__ == "__main__":
    sys.exit(main())
