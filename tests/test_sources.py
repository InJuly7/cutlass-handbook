import json
import subprocess
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path
from tools.scan import newer, newer_only, scan, symbols


class Sources(unittest.TestCase):
    def test_scope(self):
        self.assertTrue(newer.search("examples/blackwell/kernel.cu"))
        self.assertTrue(newer.search("csrc/cute_sm12x_gemm/runner.h"))
        self.assertTrue(newer_only("foo.hpp", "using Arch = cutlass::arch::Sm100;"))
        self.assertFalse(
            newer_only("sm90.cuh", "#include <cute/arch/mma_sm100_desc.hpp>")
        )
        self.assertFalse(newer_only("dispatch.h", "case Sm90: case Sm100:"))

    def test_scan_stays_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "project"
            repo.mkdir()
            (repo / "demo.cu").write_text("auto x = cute::make_shape(3, 4);\n")
            replies = ["a" * 40, "https://example.org/project", "", "demo.cu"]
            from contextlib import chdir
            with chdir(root), patch.object(subprocess, "check_output",
                                           side_effect=[s.encode() for s in replies]):
                scan(repo, ".", [], "sample")
                self.assertFalse(Path("sources").exists())
                out = Path("codex-output/scan")
                self.assertIn("make_shape", (out / "sample.md").read_text())
                hit = json.loads((out / "sample.jsonl").read_text())
                self.assertEqual(hit[:2], ["demo.cu", 1])
                with self.assertRaises(ValueError):
                    scan(repo, ".", [], "../../outside")

    def test_unqualified_primitives(self):
        line = "auto view = group_modes<1, 3>(lane.retile_S(regs));"
        self.assertEqual(symbols.findall(line), ["group_modes", "retile_S"])
        self.assertEqual(symbols.findall("using T = Copy_Traits<SM80_CP_ASYNC_CACHEGLOBAL<U>>;"),
                         ["Copy_Traits", "SM80_CP_ASYNC_CACHEGLOBAL"])
        self.assertEqual(symbols.findall("print_tensor(x); int size = 2;"), ["print_tensor"])

    def test_tensor_access_and_slice(self):
        self.assertEqual(symbols.findall("using V = typename T::value_type;"), ["value_type"])
        self.assertEqual(symbols.findall("auto ptr = t(_, _, i).data();"), ["_", "_", "data"])
        self.assertEqual(symbols.findall("return t->data();"), ["data"])
        self.assertEqual(symbols.findall("int data[4]; int _offset;"), [])

    def test_pipeline_and_epilogue_calls_without_namespace(self):
        self.assertEqual(symbols.findall("pipe.producer_acquire(w); pipe.consumer_release(r);"),
                         ["producer_acquire", "consumer_release"])
        self.assertEqual(symbols.findall("auto [a,b] = tma_partition(atom, s, g);"),
                         ["tma_partition"])
        self.assertEqual(symbols.findall("using Node = Sm90ScalarReduction<Add, Atomic>;"),
                         ["Sm90ScalarReduction"])
