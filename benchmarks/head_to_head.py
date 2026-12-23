#!/usr/bin/env python3
"""yt-ingest vs claude-video's /watch, run locally on the same files.

What it measures is what an agent pays for: wall time, how many images it is
told to read, their estimated image tokens, the size of the text report, and
(on the generated lecture) how many slides are still readable in what it gets.

    python3 benchmarks/head_to_head.py --make-lecture lecture.mp4
    python3 benchmarks/head_to_head.py --claude-video ../claude-video bbb.mp4 lecture.mp4

claude-video runs as `--engine local --no-whisper` with HOME pointed at a
temporary folder, so it never reads your keys or uploads anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YT_INGEST = ROOT / "skills" / "yt-ingest" / "scripts" / "yt_ingest.py"

# One code word per slide, set large, and a smaller body line with a second code.
WORDS = (
    "KESTREL HARBOR VIOLET GRANITE MAPLE COBALT FALCON QUARTZ "
    "LANTERN MERIDIAN OSPREY PEBBLE RAVEN SAFFRON TUNDRA UMBER "
    "WILLOW ZEPHYR ANCHOR BRAMBLE CINDER DELTA EMBER FJORD"
).split()
SLIDE_SECONDS = 10
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def body_code(i: int) -> str:
    return f"amber{100 + i * 37}"


def make_lecture(out: Path) -> None:
    """24 slides of 10 s at 1280x720: a 44px title and a 22px body line each."""
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, word in enumerate(WORDS):
            title, body = Path(tmp, f"t{i}.txt"), Path(tmp, f"b{i}.txt")
            title.write_text(f"{i + 1:02d} {word}")
            body.write_text(f"Today we look at the {word.lower()} case, see note {body_code(i)} for details.")
            part = Path(tmp, f"s{i:02d}.mp4")
            draw = (
                f"drawtext=fontfile={FONT}:textfile={title}:x=80:y=120:fontsize=44:fontcolor=white,"
                f"drawtext=fontfile={FONT}:textfile={body}:x=80:y=300:fontsize=22:fontcolor=0xd0d4da"
            )
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                 f"color=c=0x1e2229:s=1280x720:d={SLIDE_SECONDS}:r=25", "-vf", draw,
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(part)],
                check=True,
            )  # fmt: skip
            parts.append(part)
        listing = Path(tmp, "list.txt")
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-c", "copy", str(out)],
            check=True,
        )  # fmt: skip


def image_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"]


def image_tokens(w: int, h: int) -> int:
    """Anthropic's published estimate: (w*h)/750 after fitting the long edge to 1568 px."""
    scale = min(1.0, 1568 / max(w, h))
    return round((w * scale) * (h * scale) / 750)


def ocr(path: Path) -> str:
    done = subprocess.run(["tesseract", str(path), "-", "--psm", "11"], capture_output=True, text=True)
    return done.stdout


def run_yt_ingest(video: Path, work: Path) -> tuple[list[Path], str]:
    out = work / "yt"
    subprocess.run([sys.executable, str(YT_INGEST), str(video), "--out", str(out)], capture_output=True, check=True)
    folder = next(p.parent for p in out.glob("*/watch.json"))
    sheets = [folder / s for s in json.loads((folder / "watch.json").read_text())["sheets"]]
    return sheets, (folder / "watch.md").read_text()


def run_claude_video(video: Path, work: Path, checkout: Path) -> tuple[list[Path], str]:
    home = work / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home)}
    env.pop("GEMINI_API_KEY", None)
    script = checkout / "skills" / "watch" / "scripts" / "watch.py"
    done = subprocess.run(
        [sys.executable, str(script), str(video), "--engine", "local", "--no-whisper", "--out-dir", str(work / "cv")],
        capture_output=True, text=True, check=True, env=env, cwd=home,
    )  # fmt: skip
    frames = [Path(m) for m in re.findall(r"^- `([^`]+\.jpg)` \(t=", done.stdout, re.M)]
    return frames, done.stdout


def measure(name: str, run, video: Path, lecture: bool) -> dict:
    work = Path(tempfile.mkdtemp(prefix=f"h2h-{name}-"))
    try:
        start = time.perf_counter()
        images, report = run(video, work)
        seconds = time.perf_counter() - start
        sizes = [image_size(p) for p in images]
        row = {
            "tool": name,
            "video": video.name,
            "seconds": round(seconds, 1),
            "images": len(images),
            "image_px": f"{sizes[0][0]}x{sizes[0][1]}" if sizes else "-",
            "image_kb": round(sum(p.stat().st_size for p in images) / 1024),
            "image_tokens": sum(image_tokens(w, h) for w, h in sizes),
            "report_tokens": round(len(report) / 4),
        }
        if lecture:
            seen = " ".join(ocr(p) for p in images).upper()
            row["titles_in_images"] = sum(w in seen for w in WORDS)
            row["body_in_images"] = sum(body_code(i).upper() in seen for i in range(len(WORDS)))
            text = report.upper()
            row["titles_in_text"] = sum(w in text for w in WORDS)
            row["body_in_text"] = sum(body_code(i).upper() in text for i in range(len(WORDS)))
        return row
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--claude-video", type=Path, help="path to a claude-video checkout")
    ap.add_argument("--make-lecture", type=Path, metavar="OUT", help="write the 24-slide test lecture and exit")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.make_lecture:
        make_lecture(args.make_lecture)
        return 0
    if not args.claude_video or not args.videos:
        ap.error("give --claude-video and at least one video")
    rows = []
    for video in (v.resolve() for v in args.videos):  # claude-video runs from a temporary HOME
        lecture = "lecture" in video.name
        rows.append(measure("yt-ingest", run_yt_ingest, video, lecture))
        rows.append(measure("claude-video", lambda v, w: run_claude_video(v, w, args.claude_video), video, lecture))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
