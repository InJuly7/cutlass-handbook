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
        refs = json.loads(Path("sources/references.json").read_text())
        ids = {m["id"] for m in json.loads(Path("index.json").read_text())}
        self.assertFalse(refs.keys() - ids)
        for urls in refs.values():
            for url in urls:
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

    def test_excerpt_links_and_lengths(self):
        index = json.loads(Path("index.json").read_text())
        for notice in Path("sources/notices").glob("*.txt"):
            page = (Path("sources") / (notice.stem + ".md")).read_text()
            base = re.search(r"https://github.com/[^)]+/tree/[a-f0-9]{40}", page)[0]
            base = base.replace("/tree/", "/blob/") + "/"
            refs = json.loads(Path("sources/references.json").read_text())
            expected = [u for m in index for u in refs.get(m["id"], []) if u.startswith(base)]
            blocks = re.findall(r"\]\((https://[^)]+)\)\n\n```cpp\n(.*?)\n```", page, re.S)
            self.assertTrue(expected)
            self.assertEqual([url for url, _ in blocks], expected)
            for url, code in blocks:
                start, end = map(int, url.split("#L")[1].split("-L"))
                self.assertEqual(len(code.splitlines()), end - start + 1)
                self.assertLessEqual(len(code.splitlines()), 10)

    def test_excerpt_limits(self):
        from tools.scan import excerpts

        meta = dict(id="cute.copy.demo", kind="host", section="cute/copy",
                    title="demo", knowledge_points=["copy"], prerequisites=[])
        src = {"kernel.cu": ["copy(a, b);"] * 11}
        for lines in ("0-L2", "3-L2", "1-L11", "11-L12"):
            urls = ["base/kernel.cu#L" + lines]
            with self.assertRaises(ValueError):
                excerpts([meta], "base/", src, {meta["id"]: urls})
        urls = ["base/kernel.cu#L2-L11"]
        rows = excerpts([meta], "base/", src, {meta["id"]: urls})
        self.assertEqual("\n".join(rows).count("copy(a, b);"), 10)
