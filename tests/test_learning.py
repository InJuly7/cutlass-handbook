import tempfile
import unittest
from pathlib import Path
import shutil
from tools.learning import check_lessons, find, sync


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
        path = self.root / "cute/layout/int.cpp"
        path.write_text(path.read_text().replace("编译期整数", "DemoMarker"))
        results = list(find(self.root, "demomarker"))
        self.assertEqual(len(results), 1)
        self.assertIn("cute/layout/int.cpp", results[0])
        self.assertNotIn("DemoMarker", (self.root / "index.json").read_text())

    def test_layout_lookup_by_primitive(self):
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
            self.assertEqual(len(demo["primitives"]), int(demo["lesson"] == "primitive"))
            for name, meaning in demo["primitives"].items():
                self.assertIn(name, demo["title"])
                self.assertTrue(meaning.strip())

    def test_scenario_only_title_is_rejected(self):
        page = self.root / "cute/layout/cosize.cpp"
        page.write_text(page.read_text().replace("cosize · 偏移覆盖多少格", "padding"))
        with self.assertRaises(ValueError):
            sync(self.root, "index")

    def test_line_budget_includes_metadata(self):
        page = self.root / "cute/layout/int.cpp"
        page.write_text(page.read_text() + "\n" * (100 - len(page.read_text().splitlines())))
        sync(self.root, "check")
        page.write_text(page.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "100 lines"):
            sync(self.root, "check")

    def test_combination_has_no_line_budget(self):
        page = self.root / "cute/atom/tiled_copy.cpp"
        page.write_text(page.read_text() + "\n" * 101)
        sync(self.root, "check")

    def test_missing_prior_primitive(self):
        for name in ("cute/layout/int.cpp", "cute/atom/tiled_copy.cpp"):
            page = self.root / name
            before = page.read_text()
            page.write_text(before + "void extra() { auto x = make_tiled_mma(); }\n")
            with self.assertRaisesRegex(ValueError, "missing prerequisites"):
                sync(self.root, "index")
            page.write_text(before)

    def test_warp_default(self):
        page = self.root / "cutlass/pipeline/pipeline_state.cu"
        page.write_text(page.read_text().replace("<<<1, 32>>>", "<<<1, 1>>>"))
        with self.assertRaisesRegex(ValueError, "warp"):
            sync(self.root, "index")

    def test_order_and_unique_owners(self):
        import json

        demos = json.loads((self.root / "index.json").read_text())
        tree = (self.root / "LEARNING.md").read_text()
        positions = []
        seen = set()
        for demo in demos:
            filename = demo["id"].replace(".", "/")
            positions.append(tree.index(f"]({filename}."))
            self.assertFalse(seen.intersection(demo["primitives"]) and not demo.get("continuation_of"))
            seen.update(demo["primitives"])
        self.assertEqual(positions, sorted(positions))

    def test_stride_function_and_type_are_distinct(self):
        self.assertIn("stride.cpp", next(find(self.root, "stride")))
        self.assertIn("stride_type.cpp", next(find(self.root, "Stride")))

    def test_continuation_requires_prior_lesson(self):
        first = dict(id="first", title="sample · A", lesson="primitive",
                     prerequisites=[], primitives={"sample": "A"})
        second = dict(first, id="second", title="sample · B")
        pair = [(first, "first.cpp", "sample();"), (second, "second.cpp", "sample();")]
        with self.assertRaises(ValueError):
            check_lessons(pair)
        second.update(continuation_of="first", prerequisites=["first"])
        check_lessons(pair)

    def test_instruction_variants_share_one_primitive(self):
        term = "MMA_64x248x32_F32E4M3E4M3_SS_TN"
        matches = list(find(self.root, term))
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches, list(find(self.root, "cute::SM90::GMMA::" + term)))
        self.assertIn("cute/arch/gmma_n8.cpp", matches[0])

        first = dict(id="first", title="OpA · A", lesson="primitive",
                     prerequisites=[], primitives={"OpA": "family"}, variants=["OpB"])
        second = dict(id="second", title="Other · B", lesson="primitive",
                      prerequisites=["first"], primitives={"Other": "other"})
        pair = [(first, "first.cpp", "OpA();"), (second, "second.cpp", "OpB(); Other();")]
        check_lessons(pair)
        second["prerequisites"] = []
        with self.assertRaisesRegex(ValueError, "missing prerequisites.*OpA"):
            check_lessons(pair)

    def test_warp_cooperation_requires_reason(self):
        meta = dict(id="first", title="sample · A", lesson="primitive",
                    prerequisites=[], primitives={"sample": "A"})
        demo = [(meta, "first.cu", "sample<<<1, 64>>>();")]
        with self.assertRaisesRegex(ValueError, "warp"):
            check_lessons(demo)
        meta["warp_reason"] = "两个 warp 分别生产和消费同一块共享数据."
        check_lessons(demo)

    def test_qualified_tile_type_has_its_own_entry(self):
        for term in ("Tile", "cute::Tile"):
            matches = list(find(self.root, term))
            self.assertEqual(len(matches), 1)
            self.assertIn("cute/tensor/tile.cpp", matches[0])

    def test_data_member_requires_prior_lesson(self):
        page = self.root / "cute/tensor/make_tensor.cpp"
        sync(self.root, "check")
        page.write_text(page.read_text().replace("view(1, 2) = 42;", "view.data()[5] = 42;"))
        with self.assertRaisesRegex(ValueError, "missing prerequisites.*data"):
            sync(self.root, "index")
