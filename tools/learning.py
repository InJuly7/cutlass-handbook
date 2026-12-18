"""Synchronize demo metadata, topic pages and the learning tree."""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

META = re.compile(r"/\* demo-meta\s*(.*?)\s*\*/", re.S)


def read(path):
    return path.read_text() if path.exists() else ""


def find(root, term):
    exact, folded, related = [], [], []
    query = term.strip().removeprefix("cute::").removeprefix("cutlass::")
    query = re.sub(r"^(?:SM90::)?GMMA::(?=MMA_64x)", "", query)
    for section in json.loads((root / "curriculum.json").read_text()):
        for name in section["demos"]:
            path = Path(section["path"]) / name
            meta = json.loads(META.match(read(root / path))[1])
            definitions = meta["primitives"]
            points = meta["knowledge_points"]
            variants = meta.get("variants", [])
            fields = [meta["id"], meta["title"], *definitions, *definitions.values(), *points, *variants]
            names = [api.removeprefix("cute::").removeprefix("cutlass::") for api in [*definitions, *variants]]
            if any(query.casefold() in field.casefold() for field in fields):
                matches = related
                if query in names:
                    matches = exact
                elif query.casefold() in map(str.casefold, names):
                    matches = folded
                lines = [f"{key}  {value}" for key, value in definitions.items()]
                matches.append(f"{path}  {meta['title']}\n  " + "\n  ".join(lines + points))
    yield from exact or folded or related


def check_lessons(lessons):
    """Check declared concepts and direct spellings of catalogued APIs."""
    owners = {}
    closure = {}
    aliases = {}
    for meta, path, source in lessons:
        key = meta["id"]
        deps = meta["prerequisites"]
        known = set().union(*(closure[d] for d in deps))
        definitions = meta["primitives"]
        previous = meta.get("continuation_of")
        if meta["lesson"] == "primitive":
            if len(definitions) != 1 or len(source.splitlines()) > 100:
                raise ValueError(f"{path}: one primitive, at most 100 lines")
            name = next(iter(definitions))
            if name in aliases:
                raise ValueError(f"{path}: instruction variant already belongs to {aliases[name]}")
            if name in owners:
                if previous != owners[name] or previous not in deps:
                    raise ValueError(f"{path}: extend {owners[name]} first")
            elif previous is not None:
                raise ValueError(f"{path}: unknown continuation")
            owners[name] = key
            if previous and meta.get("variants"):
                raise ValueError(f"{path}: declare variants in the family introduction")
            for variant in meta.get("variants", []):
                if variant == name or variant in aliases or variant in owners:
                    raise ValueError(f"{path}: duplicate instruction variant {variant}")
                aliases[variant] = name
            known.add(name)
        elif meta["lesson"] == "combination":
            if definitions or previous or meta.get("variants") or len(known) < 2:
                raise ValueError(f"{path}: combinations require prior primitives")
            name = "组合"
        else:
            raise ValueError(f"{path}: unknown lesson type")
        if not meta["title"].startswith(name + " · "):
            raise ValueError(f"{path}: title must start with {name}")
        closure[key] = known

    # Match direct names only. Aliases and overloads still need manual review.
    names = "|".join(map(re.escape, sorted(set(owners) | set(aliases), key=len, reverse=True)))
    pattern = re.compile(r"\b(?:" + names + r")\b")
    for meta, path, source in lessons:
        code = META.sub("", source, count=1)
        code = re.sub(r'(?m)^#include.*|//.*|"(?:\\.|[^"\\])*"', "", code)
        code = re.sub(r"\bcutlass::gemm\b|\.(?:size|get)\(", "", code)
        used = {aliases.get(api, api) for api in pattern.findall(code)}
        # Only member calls refer to Tensor::data, not declarations like int data[4].
        if not re.search(r"(?:\.|->)\s*data\s*\(", code):
            used.discard("data")
        if not used.issuperset(meta["primitives"]):
            raise ValueError(f"{path}: example must use the declared primitive")
        missing = used - closure[meta["id"]]
        if missing:
            raise ValueError(f"{path}: missing prerequisites {sorted(missing)}")
        if meta["lesson"] == "combination" and len(used) < 2:
            raise ValueError(f"{path}: expected multiple learned primitives")
        for threads in re.findall(r"<<<[^,]+,\s*(\d+)\s*(?=,|>>>)", code):
            width = int(threads)
            if width < 32 or width % 32 or (width > 32 and not meta.get("warp_reason")):
                raise ValueError(f"{path}: use one warp or explain multi-warp cooperation")


def sync(root, action, targets=()):
    course = json.loads((root / "curriculum.json").read_text())
    cache = root / "codex-output/learning/progress.json"
    times = json.loads(read(cache) or "{}")
    tree = root / "LEARNING.md"
    seen = {}
    files = {}
    groups = {}
    pending = set(targets)
    lessons = []
    for section in course:
        folder = root / section["path"]
        page = folder / "README.md"
        entries = []
        for name in section["demos"]:
            path = folder / name
            src = path.read_text()
            match = META.match(src)
            if not match:
                raise ValueError(path)
            meta = json.loads(match[1])
            key = meta["id"]
            rel = path.relative_to(root).as_posix()
            if (
                key in seen
                or meta["section"] != section["path"]
                or key != os.path.splitext(rel)[0].replace("/", ".")
                or type(meta["learned"]) != bool
                or not isinstance(meta.get("primitives"), dict)
                or not all(k.strip() and v.strip() for k, v in meta["primitives"].items())
                or ("variants" in meta and (not isinstance(meta["variants"], list)
                    or not all(isinstance(v, str) and v.strip() for v in meta["variants"])))
                or "references" in meta
                or ("cuda_arch" in meta and (
                    meta["kind"] != "cuda"
                    or meta["cuda_arch"] != "sm_90a"
                ))
                or any(
                    flag in meta and (meta["kind"] != "cuda" or type(meta[flag]) is not bool)
                    for flag in ("compile_only", "cuda_rdc")
                )
                or "lesson" not in meta
                or not all(
                    meta[k]
                    for k in (
                        "title",
                        "standard",
                        "kind",
                        "knowledge_points",
                    )
                )
            ):
                raise ValueError(rel)
            if not set(meta["prerequisites"]).issubset(seen):
                raise ValueError(f"{rel}: prerequisites must precede this lesson")
            lessons.append((meta, path, src))
            deps = [seen[d] for d in meta["prerequisites"]]
            seen[key] = path
            reset = set(targets) & {key, rel, str(path)}
            pending.difference_update(reset)
            done = not reset and bool(
                meta["learned"]
                or re.search(
                    r"(?m)^- \[[xX]\] .*?\(" + re.escape(name) + r"\)", read(page)
                )
                or re.search(r"(?m)^\s*- ✅ .*?\(" + re.escape(rel) + r"\)", read(tree))
            )
            if done:
                times.setdefault(key, datetime.now().strftime("%m-%d %H:%M"))
            else:
                times.pop(key, None)
            meta["learned"] = done
            files[path] = (
                re.sub(
                    r'("learned"\s*:\s*)(true|false)',
                    lambda m: m[1] + str(done).lower(),
                    match[0],
                )
                + src[match.end() :]
            )
            entries.append((meta, path, deps))
        groups[section["path"]] = entries
        rows = [f"# {section['title']}", "", section["summary"], ""]
        for m, path, deps in entries:
            links = ", ".join(f"[{d.name}]({os.path.relpath(d, folder)})" for d in deps)

            rows += [
                f"- [{'x' if m['learned'] else ' '}] [{m['title']}]({path.name})",
                *[f"  - `{api}` {meaning}" for api, meaning in m["primitives"].items()],
                *(["  - 同一指令家族包含 " + str(len(m["variants"])) + " 个已归档变体，见 demo 元数据。"] if m.get("variants") else []),
                *["  - " + point for point in m["knowledge_points"]],
                *(["  - " + m["warp_reason"]] if m.get("warp_reason") else []),
                *([f"  - CUDA 目标架构 `{m['cuda_arch']}`"] if m.get("cuda_arch") else []),
                *(["  - 验证方式为编译生成 PTX."] if m.get("compile_only") else []),
                *(["  - NVCC 需要 `-rdc=true` 以链接设备变量."] if m.get("cuda_rdc") else []),
                "  - 先修 " + (links or "无"),
                "",
            ]
        files[page] = "\n".join(rows)
    check_lessons(lessons)
    actual = {
        p
        for top in ("cute", "cutlass")
        for ext in ("*.cpp", "*.cu")
        for p in (root / top).rglob(ext)
    }
    if pending or actual != set(seen.values()):
        raise ValueError((pending, actual.symmetric_difference(seen.values())))

    def count(entries):
        return f"{sum(m['learned'] for m, *_ in entries)}/{len(entries)}"

    rows = [
        "# 学习进度 " + count(sum(groups.values(), [])),
        "",
        "✅ 已学 · ⬜ 未学 · 点接口名看断言, 点主题说明看定义和先修.",
        "",
    ]
    for topic in course:
        section = topic["path"]
        entries = groups[section]
        rows += [
            f"<details><summary>{section} · {topic['title']} · {count(entries)}</summary>",
            "",
            f"[主题说明]({section}/README.md)",
            "",
        ]
        for m, path, _ in entries:
            icon = "✅" if m["learned"] else "⬜"
            stamp = times.get(m["id"], "")
            rows.append(
                f"- {icon} [{m['title']}]({path.relative_to(root)}) {stamp}".rstrip()
            )
        rows += ["", "</details>", ""]
    files[tree] = "\n".join(rows)
    files[root / "index.json"] = (
        json.dumps(
            [m for v in groups.values() for m, *_ in v], ensure_ascii=False, indent=2
        )
        + "\n"
    )
    changes = [p for p, data in files.items() if read(p) != data]
    if action == "check":
        if changes:
            raise ValueError(f"{changes}: run python3 tools/learning.py progress")
        return
    for p in changes:
        p.write_text(files[p])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(times, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["progress", "reset", "index", "check", "find"])
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.action == "find":
        if len(args.targets) != 1 or not args.targets[0].strip():
            parser.error("find requires one search term")
        for result in find(root, args.targets[0]):
            print(result)
    elif bool(args.targets) != (args.action == "reset"):
        parser.error("only reset takes one or more IDs or paths")
    else:
        sync(root, args.action, args.targets)
