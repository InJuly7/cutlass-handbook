import tempfile
import unittest
from pathlib import Path
import shutil
from tools.learning import sync


class Learning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("cute", "cutlass"):
            if Path(name).exists():
                shutil.copytree(name, self.root / name)
        shutil.copy("curriculum.json", self.root)
        sync(self.root, "progress")

    def test_roundtrip(self):
        for name, old, new in [
            ("cute/layout/README.md", "[ ]", "[x]"),
            ("LEARNING.md", "- ⬜", "- ✅"),
            ("cute/layout/int.cpp", "false", "true"),
        ]:
            page = self.root / name
            page.write_text(page.read_text().replace(old, new, 1))
            with self.assertRaises(ValueError):
                sync(self.root, "check")
            sync(self.root, "progress")
            sync(self.root, "check")
            self.assertIn("✅ [Int ·", (self.root / "LEARNING.md").read_text())
            sync(self.root, "reset", ["cute.layout.int"])
            self.assertNotIn("- ✅", (self.root / "LEARNING.md").read_text())

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            sync(self.root, "reset", ["missing"])

    def test_find_reads_live_metadata_without_sync(self):
        from tools.learning import find

        path = self.root / "cute/layout/int.cpp"
        path.write_text(path.read_text().replace("编译期整数", "DemoMarker"))
        results = list(find(self.root, "demomarker"))
        self.assertEqual(len(results), 1)
        self.assertIn("cute/layout/int.cpp", results[0])
        self.assertNotIn("DemoMarker", (self.root / "index.json").read_text())

    def test_layout_lookup_by_primitive(self):
        from tools.learning import find

        for api in ("make_shape", "make_stride", "make_layout", "size", "cosize"):
            results = list(find(self.root, api))
            self.assertEqual(len(results), 1)
            self.assertEqual(results, list(find(self.root, "cute::" + api)))
            self.assertIn(f"cute/layout/{api}.cpp", results[0])
            self.assertIn(f"`{api}`", (self.root / "cute/layout/README.md").read_text())
            self.assertIn(f"(cute/layout/{api}.cpp)", (self.root / "LEARNING.md").read_text())

    def test_course_is_independent_of_sources(self):
        import json

        self.assertFalse((self.root / "sources").exists())
        sync(self.root, "check")
        for demo in json.loads((self.root / "index.json").read_text()):
            self.assertNotIn("references", demo)
            self.assertNotIn("https://", str(demo))
            self.assertTrue(demo["primitives"])
            for name, meaning in demo["primitives"].items():
                self.assertIn(name, demo["title"])
                self.assertTrue(meaning.strip())

    def test_scenario_only_title_is_rejected(self):
        page = self.root / "cute/layout/cosize.cpp"
        page.write_text(page.read_text().replace("cosize · 偏移覆盖多少格", "padding"))
        with self.assertRaises(ValueError):
            sync(self.root, "index")
