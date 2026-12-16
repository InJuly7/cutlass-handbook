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
            ("cute/layout/transpose.cpp", "false", "true"),
        ]:
            page = self.root / name
            page.write_text(page.read_text().replace(old, new, 1))
            with self.assertRaises(ValueError):
                sync(self.root, "check")
            sync(self.root, "progress")
            sync(self.root, "check")
            self.assertIn("✅ [交换步长", (self.root / "LEARNING.md").read_text())
            sync(self.root, "reset", ["cute.layout.transpose"])
            self.assertNotIn("- ✅", (self.root / "LEARNING.md").read_text())

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            sync(self.root, "reset", ["missing"])

    def test_find_reads_live_metadata_without_sync(self):
        from tools.learning import find

        path = self.root / "cute/layout/transpose.cpp"
        path.write_text(path.read_text().replace("make_layout", "DemoMarker"))
        results = list(find(self.root, "demomarker"))
        self.assertEqual(len(results), 1)
        self.assertIn("cute/layout/transpose.cpp", results[0])
        self.assertNotIn("DemoMarker", (self.root / "index.json").read_text())
