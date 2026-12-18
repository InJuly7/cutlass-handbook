"""Scan tracked sources at HEAD. Keep complete matching lines local."""

import argparse
import collections
import json
import re
import subprocess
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
    r"\b(?:cute::|cutlass::)?(?:"
    r"make_\w+|partition_\w+|retile_\w+|local_tile|local_partition|group_modes|"
    r"get_slice|get_thread_slice|tile_to_shape|tile_size|gemm|copy_if|tiled_divide|"
    r"composition|coalesce|axpby|cp_async_\w+|warpgroup_\w+|GemmUniversal\w*|"
    r"CollectiveBuilder|Pipeline\w*|Sm90(?:EVT|ColBroadcast|ScalarReduction|TopologicalVisitor)|"
    r"producer_(?:acquire|get_barrier|tail)|consumer_(?:release|wait)|"
    r"tma_partition|prefetch_tma_descriptor|get_tma_descriptor|cluster_(?:sync|arrive_relaxed|wait)|"
    r"Swizzle|TiledMMA|Copy_Atom|MMA_Atom|"
    r"Copy_Traits|MMA_Traits|UniversalCopy|SM\d+_(?:CP_ASYNC|U\d+|\d+x)\w*|"
    r"Numeric\w*Converter|Array|AlignedArray|TensorRef|RowMajor|ColumnMajor|"
    r"MMA_64x\d+x\d+_\w*|"
    r"FastDivmod|half_t|bfloat16_t|float_\w+_t|Tensor|Tile|Shape|Stride|Int|"
    r"(?<=::)value_type|(?:(?<=\.)|(?<=->))data(?=\s*\()|_|"
    r"(?:size|cosize|get|copy|clear|print_tensor|print|min|max)(?=\s*[(<])"
    r")\b|\b(?:cutlass|cute)(?:::\w+)+"
)


def scan(repo, scope, exclude, name):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args]).decode().strip()

    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Expected a project name, not a path")
    sha = git("rev-parse", "HEAD")
    remote = git("remote", "get-url", "origin").removesuffix(".git")
    if git("status", "--porcelain", "--untracked-files=no", "--", scope):
        raise ValueError("Scan a clean checkout to keep source links reproducible")
    base = f"{remote}/blob/{sha}/"
    hits = collections.defaultdict(dict)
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
    (out / f"{name}.md").write_text("\n".join(rows) + "\n")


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
