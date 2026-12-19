import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = re.search(r'^VERSION = "(.+)"', (ROOT / "skills/yt-ingest/scripts/yt_ingest.py").read_text(), re.M).group(1)


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


class ManifestTests(unittest.TestCase):
    def test_versions_match_the_script(self):
        for path in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json", "npm/package.json"):
            with self.subTest(path=path):
                self.assertEqual(load(path)["version"], VERSION)

    def test_skill_front_matter_version_matches(self):
        front = (ROOT / "skills/yt-ingest/SKILL.md").read_text().split("---")[1]
        self.assertIn(f'version: "{VERSION}"', front)

    def test_codex_manifest_has_what_codex_requires(self):
        m = load(".codex-plugin/plugin.json")
        self.assertTrue(m["name"] and m["description"] and m["author"]["name"])
        self.assertEqual(m["skills"], "./skills/")
        self.assertTrue((ROOT / "skills/yt-ingest/SKILL.md").is_file())
        ui = m["interface"]
        self.assertLessEqual(len(ui["displayName"]), 30)
        self.assertLessEqual(len(ui["shortDescription"]), 30)
        self.assertLessEqual(len(ui["longDescription"]), 4000)
        for key in ("developerName", "category"):
            self.assertTrue(ui[key])
        self.assertIsInstance(ui["capabilities"], list)
        for key in ("composerIcon", "logo"):
            self.assertTrue((ROOT / ui[key]).is_file(), ui[key])

    def test_codex_marketplace_points_at_this_repo(self):
        entry = load(".agents/plugins/marketplace.json")["plugins"][0]
        self.assertEqual(entry["name"], "yt-ingest")
        self.assertEqual(entry["source"]["url"], "https://github.com/Gauravkarthikeyan/yt-ingest.git")


if __name__ == "__main__":
    unittest.main()
