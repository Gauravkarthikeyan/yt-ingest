"""Render a terminal session as an animated SVG for the README (GitHub plays CSS
animations inside SVG images). The lines are pasted from a real run; this only
draws them: commands type out, output appears line by line, then it loops.

    python3 tools/terminal_svg.py > docs/demo.svg
"""

from __future__ import annotations

import html

W, LINE, PAD, FONT = 920, 21, 22, 13.5
CHAR = FONT * 0.6
TYPE_RATE = 0.035  # seconds per typed character
CYCLE = 18.0  # seconds before the loop starts again

SESSION: list[tuple[str, str]] = [
    ("cmd", 'python3 yt_ingest.py kv-talk.mp4 --find "fsync before the write"'),
    ("out", "Read yt-ingest/kv-talk/watch.md"),
    ("out", "Then look at 1 sheet(s): yt-ingest/kv-talk/sheets/sheet-01.jpg"),
    ("dim", "4 frames · speech: whisper (base, transcribed here) · 0:32 of video"),
    ("hit", "      0:16  said       Then we call Fsync before we tell the client the right succeeded."),
    ("dim", "      0:08  said       First we write every change to an append only log, so nothing is lo"),
    ("dim", "      0:24  said       Finally we deploy it with a single Docker command and run the bench"),
    ("out", "Best match, frame by frame: yt-ingest/kv-talk/zoom-0-14_02-0-28_02.md"),
    ("gap", ""),
    ("cmd", "grep -A10 '\\[0:16\\]' yt-ingest/kv-talk/watch.md"),
    ("out", "**[0:16]** `frames/003_0-16.jpg` (sheet 1, #3) · new on screen"),
    ("out", "> Then we call Fsync before we tell the client the right succeeded."),
    ("gap", ""),
    ("out", "On screen:"),
    ("dim", "```text"),
    ("code", "def put(key, value):"),
    ("code", '    log.write(f"{key}={value}n" )'),
    ("code", "    log. flush()"),
    ("hit", "    os. fsync(log.fileno())"),
    ("code", "    kv[ key] = value"),
    ("dim", "```"),
]

COLORS = {"out": "#e4e6e1", "dim": "#8d948f", "hit": "#ff7a5c", "code": "#c9e4c5", "cmd": "#e4e6e1", "gap": "#e4e6e1"}


def main() -> None:
    height = PAD * 2 + 30 + LINE * len(SESSION)
    css, rows = [], []
    t = 0.6
    for i, (kind, text) in enumerate(SESSION):
        y = PAD + 30 + LINE * (i + 1) - 6
        start = t
        if kind == "cmd":
            typed = TYPE_RATE * len(text)
            t += typed + 0.5
        else:
            t += 0.9 if kind == "gap" else 0.12
        on = start / CYCLE * 100
        css.append(f"@keyframes l{i}{{0%,{on:.2f}%{{opacity:0}}{on + 0.01:.2f}%,97%{{opacity:1}}100%{{opacity:0}}}}")
        css.append(f".l{i}{{opacity:0;animation:l{i} {CYCLE}s linear infinite}}")
        body = html.escape(text)
        if kind == "cmd":
            done = (start + TYPE_RATE * len(text)) / CYCLE * 100
            width = CHAR * (len(text) + 2) + 4
            n = len(text)
            css.append(
                f"@keyframes t{i}{{0%,{on:.2f}%{{width:0}}{done:.2f}%,100%{{width:{width:.0f}px}}}}"
                f".t{i}{{animation:t{i} {CYCLE}s steps({n}) infinite}}"
            )
            rows.append(
                f'<g class="l{i}"><clipPath id="c{i}"><rect class="t{i}" x="{PAD}" y="{y - 15}" width="0" height="20"/>'
                f'</clipPath><text x="{PAD}" y="{y}" clip-path="url(#c{i})"><tspan fill="#ff7a5c">$ </tspan>'
                f'<tspan fill="{COLORS[kind]}">{body}</tspan></text></g>'
            )
        else:
            rows.append(f'<text class="l{i}" x="{PAD}" y="{y}" fill="{COLORS[kind]}" xml:space="preserve">{body}</text>')
    print(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
        f'role="img" aria-label="Terminal: yt-ingest finds the moment fsync is said and shows the code on screen at 0:16">'
        f"<style>text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:{FONT}px;"
        f"white-space:pre}}{''.join(css)}"
        "@media (prefers-reduced-motion:reduce){g,text,rect{animation:none!important;opacity:1!important}"
        "rect{width:100%}}</style>"
        f'<rect width="{W}" height="{height}" rx="10" fill="#15181a"/>'
        f'<circle cx="{PAD + 6}" cy="{PAD + 4}" r="5.5" fill="#3a4043"/><circle cx="{PAD + 24}" cy="{PAD + 4}" r="5.5" '
        f'fill="#3a4043"/><circle cx="{PAD + 42}" cy="{PAD + 4}" r="5.5" fill="#3a4043"/>' + "".join(rows) + "</svg>"
    )


if __name__ == "__main__":
    main()
