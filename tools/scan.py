"""Scan tracked sources at HEAD. Keep complete matching lines local."""

import argparse
import collections
import json
import re
import subprocess
import textwrap
from pathlib import Path

# Mixed dispatch files can contain multiple generations. Filter symbols there too.
newer = re.compile(
    r"blackwell|rubin|sm_?1[0-9x][0-9x]|tcgen05|\bumma\b|\btmem\b|nvfp4|\bb[23]00\b|\bgb[23]00\b|cute_dsl|cutedsl",
    re.I,
)
supported = re.compile(
    r"sm_?[5-9]\d(?!\d)|hopper|ampere|volta|turing|ada_lovelace", re.I
)


def newer_only(path, text):
    return newer.search(text) and not supported.search(path + " " + text)


marker = re.compile(r"\b(?:cute|cutlass)(?:::|/|\.|\b)")
symbols = re.compile(
    r"\b(?:cute::|cutlass::)?(?:make_\w+|partition_\w+|retile_\w+|local_tile|local_partition|gemm|copy_if|tiled_divide|composition|coalesce|axpby|cp_async_\w+|warpgroup_\w+|GemmUniversal\w*|CollectiveBuilder|Pipeline\w*|Sm90EVT|Swizzle|TiledMMA|Copy_Atom|MMA_Atom|Numeric\w*Converter|Array|AlignedArray|TensorRef|RowMajor|ColumnMajor|FastDivmod|half_t|bfloat16_t|float_\w+_t)\b|\b(?:cutlass|cute)(?:::\w+)+"
)


def excerpts(index, base, sources, references):
    paths = {
        m["id"]: m["id"].replace(".", "/") + (".cu" if m["kind"] == "cuda" else ".cpp")
        for m in index
    }
    rows = []
    for m in index:
        urls = [url for url in references.get(m["id"], []) if url.startswith(base)]
        if not urls:
            continue
        path = paths[m["id"]]
        deps = ", ".join(f"[{d}](../{paths[d]})" for d in m["prerequisites"])
        rows += [
            f"### [{m['title']}](../{path})",
            "",
            f"先修 {deps or '无'} · [主题](../{m['section']}/README.md)",
            "",
            *["- " + point for point in m["knowledge_points"]],
            "",
            f"<details><summary>查看 {len(urls)} 段上游代码</summary>",
            "",
        ]
        for url in urls:
            file, lines = url[len(base):].split("#L")
            start, end = map(int, lines.split("-L"))
            if (
                file not in sources
                or not (1 <= start <= end <= len(sources[file]))
                or end - start >= 10
            ):
                raise ValueError(f"Expected 1-10 lines from a scanned file: {url}")
            code = textwrap.dedent("\n".join(sources[file][start - 1 : end]))
            rows += [f"[{Path(file).name}:L{lines}]({url})", "", "```cpp", code, "```", ""]
        rows += ["</details>", ""]
    if not rows:
        raise ValueError(f"No demo references match {base}")
    return rows


def scan(repo, scope, exclude, name):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args]).decode().strip()

    sha = git("rev-parse", "HEAD")
    remote = git("remote", "get-url", "origin").removesuffix(".git")
    if git("status", "--porcelain", "--untracked-files=no", "--", scope):
        raise ValueError("Scan a clean checkout to keep source links reproducible")
    base = f"{remote}/blob/{sha}/"
    hits = collections.defaultdict(dict)
    notice = Path("sources/notices") / (name + ".txt")
    sources = {}
    count = matched = 0
    out = Path("codex-output/scan")
    out.mkdir(parents=True, exist_ok=True)
    with (out / (name + ".jsonl")).open("w") as log:
        for file in git("ls-files", "--", scope).splitlines():
            if (
                Path(file).suffix
                not in {
                    ".cu",
                    ".cuh",
                    ".cpp",
                    ".cc",
                    ".h",
                    ".hpp",
                    ".inl",
                    ".cxx",
                }
                or file.startswith(tuple(exclude))
                or newer.search(file)
            ):
                continue
            path = repo / file
            if path.is_symlink() or not path.is_file():
                continue
            count += 1
            src = path.read_text(errors="replace")
            if src.startswith("version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"Fetch LFS source before scanning: {file}")
            if not marker.search(src) or newer_only(file, src):
                continue
            matched += 1
            if notice.exists():
                sources[file] = src.splitlines()
            for i, line in enumerate(src.splitlines(), 1):
                code = line.split("//")[0]
                if newer.search(code):
                    continue
                tokens = symbols.findall(code)
                if tokens or marker.search(code):
                    print(json.dumps([file, i, line], ensure_ascii=False), file=log)
                for token in tokens:
                    hits[token.split("::")[-1]].setdefault(file, i)
    rows = [
        f"# [{name}]({remote}/tree/{sha}" + (f"/{scope}" if scope != "." else "") + ")",
        "",
        f"扫描 {count} 个源码文件, 其中 {matched} 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.",
        "",
    ]
    if notice.exists():
        rows += [
            f"## [源码摘录与许可](notices/{notice.name})",
            "",
            "按学习顺序列出手册里的对应实验. 点击标题打开独立 demo, 展开查看原始调用. 同一接口的多个用法分别列出.",
            "",
            *excerpts(
                json.loads(Path("index.json").read_text()), base, sources,
                json.loads(Path("sources/references.json").read_text()),
            ),
            "## 高频候选",
            "",
        ]
    rows += [
        "| 符号 | 文件数 | 首处 |",
        "|---|---:|---|",
    ]
    for key, files in sorted(hits.items(), key=lambda pair: (-len(pair[1]), pair[0]))[
        :25
    ]:
        file, i = next(iter(files.items()))
        rows.append(
            f"| `{key}` | {len(files)} | [{Path(file).name}:{i}]({base}{file}#L{i}) |"
        )
    Path("sources").mkdir(exist_ok=True)
    Path(f"sources/{name}.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("name")
    p.add_argument("--scope", default=".")
    p.add_argument(
        "--exclude",
        action="append",
        default=["3rd/", "third_party/", "3rdparty/", "external/"],
    )
    a = p.parse_args()
    scan(a.repo, a.scope, a.exclude, a.name)
