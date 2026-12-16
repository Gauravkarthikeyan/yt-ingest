#!/usr/bin/env python3
"""Pack skills/yt-ingest into dist/yt-ingest.skill, the zip claude.ai takes as an upload.

The zip holds one top-level folder, yt-ingest/, with SKILL.md and scripts/ inside.
claude.ai caps an upload at 200 files; this one has two.

    python3 tools/build_skill.py            # -> dist/yt-ingest.skill
    python3 tools/build_skill.py --out x.skill
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "yt-ingest"
MAX_FILES = 200


def shipped(rel: Path) -> bool:
    """Leave out caches and build leftovers: hidden folders, __pycache__, *.egg-info."""
    return not any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info") for part in rel.parts)


def skill_files(src: Path = SKILL) -> list[Path]:
    return sorted(p for p in src.rglob("*") if p.is_file() and shipped(p.relative_to(src)) and p.suffix != ".pyc")


def build(out: Path, src: Path = SKILL) -> list[str]:
    files = skill_files(src)
    names = [f"{src.name}/{p.relative_to(src).as_posix()}" for p in files]
    if sum(n.endswith("/SKILL.md") for n in names) != 1 or f"{src.name}/SKILL.md" not in names:
        raise SystemExit(f"expected exactly one SKILL.md at the top of {src}")
    if len(names) > MAX_FILES:
        raise SystemExit(f"{len(names)} files, claude.ai takes at most {MAX_FILES}")
    front = re.match(r"---\n(.*?)\n---\n", (src / "SKILL.md").read_text(encoding="utf-8"), re.S)
    if not front or not re.search(r"^name: ", front.group(1), re.M) or not re.search(r"^description: ", front.group(1), re.M):
        raise SystemExit("SKILL.md needs front matter with a name and a description")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, name in zip(files, names):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))  # same bytes on every build
            info.external_attr = (0o755 if path.suffix == ".py" else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "yt-ingest.skill")
    args = ap.parse_args()
    names = build(args.out)
    print(f"built {args.out} ({len(names)} files, {args.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
