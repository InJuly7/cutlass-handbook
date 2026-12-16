import json
import re
import unittest
from pathlib import Path
from tools.scan import newer, newer_only


class Sources(unittest.TestCase):
    def test_scope(self):
        self.assertTrue(newer.search("examples/blackwell/kernel.cu"))
        self.assertTrue(newer.search("csrc/cute_sm12x_gemm/runner.h"))
        self.assertTrue(newer_only("foo.hpp", "using Arch = cutlass::arch::Sm100;"))
        self.assertFalse(
            newer_only("sm90.cuh", "#include <cute/arch/mma_sm100_desc.hpp>")
        )
        self.assertFalse(newer_only("dispatch.h", "case Sm90: case Sm100:"))

    def test_pins(self):
        pins = set()
        for page in Path("sources").glob("*.md"):
            text = page.read_text()
            repo, sha = re.search(
                r"https://github.com/([^/]+/[^/]+)/tree/([a-f0-9]{40})", text
            ).groups()
            pins.add((repo, sha))
            for link in re.findall(r"\]\((https://[^)]+/blob/[^)]+)\)", text):
                self.assertIn(f"/{repo}/blob/{sha}/", link)
                self.assertFalse(newer.search(link))
        used = set()
        for meta in json.loads(Path("index.json").read_text()):
            for url in meta["references"]:
                match = re.fullmatch(
                    r"https://github.com/([^/]+/[^/]+)/blob/([a-f0-9]{40})/(.+\.(?:cu|cuh|cpp|cc|h|hpp|inl|cxx))#L(\d+)-L(\d+)",
                    url,
                )
                self.assertIsNotNone(match, url)
                repo, sha, file, start, end = match.groups()
                self.assertFalse(newer.search(file))
                self.assertTrue(0 < int(start) <= int(end))
                used.add((repo, sha))
        self.assertEqual(pins, used)
