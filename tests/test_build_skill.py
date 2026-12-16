import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_skill", ROOT / "tools" / "build_skill.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


class BuildSkillTests(unittest.TestCase):
    def test_bundle_is_one_folder_with_the_skill_and_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "yt-ingest.skill"
            bs.build(out)
            with zipfile.ZipFile(out) as z:
                names = z.namelist()
                self.assertEqual(names, ["yt-ingest/SKILL.md", "yt-ingest/scripts/yt_ingest.py"])
                script = z.read("yt-ingest/scripts/yt_ingest.py")
            self.assertEqual(script, (ROOT / "skills/yt-ingest/scripts/yt_ingest.py").read_bytes())

    def test_same_bytes_every_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.skill", Path(tmp) / "b.skill"
            bs.build(a)
            bs.build(b)
            self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_refuses_a_folder_without_front_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "broken"
            src.mkdir()
            (src / "SKILL.md").write_text("no front matter here\n")
            with self.assertRaises(SystemExit):
                bs.build(Path(tmp) / "x.skill", src)


if __name__ == "__main__":
    unittest.main()
