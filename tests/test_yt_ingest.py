import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skills" / "yt-ingest" / "scripts" / "yt_ingest.py"

spec = importlib.util.spec_from_file_location("yt_ingest", SCRIPT)
yi = importlib.util.module_from_spec(spec)
sys.modules["yt_ingest"] = yi
spec.loader.exec_module(yi)

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class TimeTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(yi.parse_time("90"), 90)
        self.assertEqual(yi.parse_time("1:30"), 90)
        self.assertEqual(yi.parse_time("1:02:03.5"), 3723.5)

    def test_parse_rejects_garbage(self):
        for bad in ["", "1:2:3:4", "abc", "1:-2"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                yi.parse_time(bad)

    def test_format(self):
        self.assertEqual(yi.fmt_time(5), "0:05")
        self.assertEqual(yi.fmt_time(3723), "1:02:03")
        self.assertEqual(yi.fmt_time(65.4, precise=True), "1:05.40")


class CaptionTests(unittest.TestCase):
    def test_vtt_drops_rolling_repeats(self):
        # The shape of YouTube auto-captions: each cue repeats the previous line.
        vtt = """WEBVTT

00:00:00.000 --> 00:00:02.000
so today we are

00:00:02.000 --> 00:00:04.000
so today we are
going to build

00:00:04.000 --> 00:00:06.000
going to build
a <c>tiny</c> compiler
"""
        cues = yi.parse_vtt(vtt)
        self.assertEqual([c.text for c in cues], ["so today we are", "going to build", "a tiny compiler"])
        self.assertEqual(cues[2].start, 4.0)

    def test_srt(self):
        srt = "1\n00:00:01,500 --> 00:00:03,000\nHello &amp; welcome\n\n2\n00:01:00,000 --> 00:01:02,000\nBye\n"
        cues = yi.parse_vtt(srt)
        self.assertEqual([(c.start, c.text) for c in cues], [(1.5, "Hello & welcome"), (60.0, "Bye")])

    def test_json3(self):
        data = {
            "events": [
                {"tStartMs": 0, "dDurationMs": 1000},
                {"tStartMs": 1200, "dDurationMs": 800, "segs": [{"utf8": "hello"}, {"utf8": " world"}]},
                {"tStartMs": 2000, "segs": [{"utf8": "\n"}]},
            ]
        }
        cues = yi.parse_json3(data)
        self.assertEqual(len(cues), 1)
        self.assertEqual((cues[0].start, cues[0].end, cues[0].text), (1.2, 2.0, "hello world"))

    def test_caption_language_prefers_human_then_original_auto(self):
        info = {"language": "en", "subtitles": {}, "automatic_captions": {"en": [], "en-orig": [], "de": []}}
        self.assertEqual(yi.pick_caption_lang(info, None), ("en-orig", "automatic_captions"))
        info["subtitles"] = {"en-US": []}
        self.assertEqual(yi.pick_caption_lang(info, None), ("en-US", "subtitles"))
        self.assertEqual(yi.pick_caption_lang({"subtitles": {"live_chat": []}}, None), None)


def kf(t, score=0.0):
    return yi.Keyframe(t, score, Path(f"{t}.jpg"))


class ChooseFramesTests(unittest.TestCase):
    def test_keeps_everything_under_budget(self):
        frames = [kf(t) for t in range(0, 20, 2)]
        self.assertEqual(yi.choose_frames(frames, 12, 20), frames)

    def test_shot_changes_win_and_coverage_stays_even(self):
        frames = [kf(t) for t in range(0, 600, 2)]
        frames[100] = kf(200, 0.9)  # a hard cut
        frames[250] = kf(500, 0.6)
        picked = yi.choose_frames(frames, 20, 600)
        times = [f.t for f in picked]
        self.assertLessEqual(len(picked), 20)
        self.assertEqual(times, sorted(times))
        self.assertIn(0, times)
        self.assertIn(200, times)
        self.assertIn(500, times)
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertLess(max(gaps), 600 / 20 * 2.5)

    def test_budget_scales_with_duration(self):
        self.assertEqual(yi.auto_budget(30), 12)
        self.assertEqual(yi.auto_budget(600), 40)
        self.assertEqual(yi.auto_budget(4 * 3600), 72)


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class EndToEndTests(unittest.TestCase):
    """Builds a 17 s video with two hard cuts and a caption file, then watches it."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        video = cls.tmp / "demo.mp4"
        graph = (
            "color=c=0x223344:s=640x360:d=6:r=25[a];color=c=0xcc5500:s=640x360:d=5:r=25[b];"
            "testsrc2=s=640x360:d=6:r=25[c];[a][b][c]concat=n=3:v=1:a=0[v]"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-filter_complex",
                graph,
                "-map",
                "[v]",
                "-g",
                "50",
                "-pix_fmt",
                "yuv420p",
                "-y",
                str(video),
            ],
            check=True,
        )
        (cls.tmp / "demo.en.vtt").write_text(
            "WEBVTT\n\n00:00:00.500 --> 00:00:03.000\nfirst the dark part\n\n"
            "00:00:06.500 --> 00:00:09.000\nnow it turns orange\n\n00:00:12.000 --> 00:00:14.000\nand the test pattern\n"
        )
        cls.video = video

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def watch(self, *extra):
        out = self.tmp / "out"
        args = yi.build_parser().parse_args([str(self.video), "--out", str(out), *extra])
        return yi.ingest(args)

    def test_full_watch(self):
        res = self.watch()
        self.assertEqual(res.source.caption_kind, "sidecar")
        self.assertEqual(len(res.sheets), 1)
        self.assertTrue(all(f.path.exists() for f in res.frames))
        times = [f.t for f in res.frames]
        self.assertEqual(times[0], 0)
        self.assertTrue(any(abs(t - 6) < 0.5 for t in times), times)  # the cut to orange
        self.assertTrue(any(abs(t - 11) < 0.5 for t in times), times)  # the cut to the test pattern

        md = res.report.read_text()
        self.assertIn("new shot", md)
        self.assertIn("> first the dark part", md)
        self.assertIn("and the test pattern", md)
        self.assertTrue((res.report.parent / "transcript.md").exists())

    def test_zoom_is_frame_by_frame(self):
        res = self.watch("--from", "5", "--to", "7", "--fps", "5")
        times = [f.t for f in res.frames]
        self.assertEqual(len(times), 10)
        self.assertAlmostEqual(times[0], 5.0, places=1)
        self.assertTrue(all(abs((b - a) - 0.2) < 0.05 for a, b in zip(times, times[1:])), times)
        self.assertIn("Zoomed in on 0:05.00", res.report.read_text())

    def test_cli_errors_are_short(self):
        r = subprocess.run([sys.executable, str(SCRIPT), "not-a-thing"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("Not a file and not a URL", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class FailureMessageTests(unittest.TestCase):
    def test_bot_check_suggests_cookies(self):
        msg = yi.explain_ytdlp_failure("ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies")
        self.assertIn("--cookies-from-browser", msg)


if __name__ == "__main__":
    unittest.main()
