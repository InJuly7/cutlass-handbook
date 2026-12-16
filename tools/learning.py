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
    for section in json.loads((root / "curriculum.json").read_text()):
        for name in section["demos"]:
            path = Path(section["path"]) / name
            meta = json.loads(META.match(read(root / path))[1])
            points = meta["knowledge_points"]
            fields = [meta["id"], meta["title"], *meta["tags"], *points]
            if any(term.casefold() in field.casefold() for field in fields):
                yield f"{path}  {meta['title']}\n  " + "\n  ".join(points)


def sync(root, action, targets=()):
    course = json.loads((root / "curriculum.json").read_text())
    cache = root / "codex-output/learning/progress.json"
    times = json.loads(read(cache) or "{}")
    tree = root / "LEARNING.md"
    seen = {}
    files = {}
    groups = {}
    pending = set(targets)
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
                or not all(
                    meta[k]
                    for k in (
                        "title",
                        "standard",
                        "kind",
                        "tags",
                        "knowledge_points",
                        "references",
                    )
                )
            ):
                raise ValueError(rel)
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
            refs = " ".join(
                f"[源码 {i}]({url})" for i, url in enumerate(m["references"], 1)
            )
            rows += [
                f"- [{'x' if m['learned'] else ' '}] [{m['title']}]({path.name})",
                *["  - " + point for point in m["knowledge_points"]],
                "  - 先修 " + (links or "无") + " · " + refs,
                "",
            ]
        files[page] = "\n".join(rows)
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
        "✅ 已学 · ⬜ 未学",
        "",
    ]
    for top in dict.fromkeys(k.split("/")[0] for k in groups):
        sections = {k: v for k, v in groups.items() if k.startswith(top + "/")}
        rows += [
            f"<details open><summary>{top} · {count(sum(sections.values(), []))}</summary>",
            "",
        ]
        for section, entries in sections.items():
            rows += [
                f"<details><summary>{section} · {count(entries)}</summary>",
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
        rows += ["</details>", ""]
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
