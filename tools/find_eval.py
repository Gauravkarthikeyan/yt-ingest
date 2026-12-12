"""How well does --find land on the right moment when the question is worded differently?

    python3 tools/find_eval.py            # words only, plus meaning if fastembed is installed

Prints, per mode, how often the right line comes first and how often it is in the top three.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "skills" / "yt-ingest" / "scripts"))
import yt_ingest as yi  # noqa: E402

EVAL = ROOT / "benchmarks" / "find-eval.json"


def score(embed=None) -> tuple[int, int, list[str]]:
    data = json.loads(EVAL.read_text())
    cues = [yi.Cue(i * 10.0, i * 10.0 + 9, line) for i, line in enumerate(data["lines"])]
    first = top3 = 0
    misses = []
    for item in data["questions"]:
        got = [int(h.t // 10) for h in yi.find_moments(item["q"], cues, [], limit=3, embed=embed)]
        first += bool(got) and got[0] in item["answers"]
        top3 += any(g in item["answers"] for g in got)
        if not got or got[0] not in item["answers"]:
            misses.append(item["q"])
    return first, top3, misses


def main() -> None:
    modes = [("words", None)]
    embed = yi._embedder()
    if embed:
        modes.append((f"meaning + words ({yi.MEANING_MODEL.split('/')[-1]})", embed))
    else:
        print("fastembed not installed: words only (pip install fastembed for the meaning row)\n")
    n = len(json.loads(EVAL.read_text())["questions"])
    print("| mode | first | top 3 |\n|---|---|---|")
    for name, fn in modes:
        first, top3, _ = score(fn)
        print(f"| {name} | {first}/{n} | {top3}/{n} |")


if __name__ == "__main__":
    main()
