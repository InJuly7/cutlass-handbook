"""Synchronize demo metadata, topic pages and the learning tree."""

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

META = re.compile(r"/\* demo-meta\s*(.*?)\s*\*/", re.S)


def read(path):
    return path.read_text() if path.exists() else ""


def link_title(title):
    return title.replace("[", "&#91;").replace("]", "&#93;")


def read_learning_marks(tree, root):
    marks = {}
    # Accept legacy emoji marks when importing existing progress.
    mark = r"(\[[ xX]\]|\u2705|\u2b1c)"
    pattern = re.compile(
        rf"^\s*- (?:{mark} )?\[[^\]]+\]\(([^)]+)\)"
        rf"(?: {mark})?" r"(?: (\d{2}-\d{2} \d{2}:\d{2}))?\s*$"
    )
    for line in read(tree).splitlines():
        match = pattern.fullmatch(line)
        if not match or not (match[1] or match[3]):
            continue
        if match[1] and match[3]:
            raise ValueError(f"{tree}: repeated learning mark: {match[2]}")
        target = (tree.parent / match[2]).resolve().relative_to(root.resolve())
        ident = target.with_suffix("").as_posix().replace("/", ".")
        if ident in marks:
            raise ValueError(f"{tree}: repeated learning row: {match[2]}")
        marks[ident] = ((match[1] or match[3]).lower() in ("[x]", "\u2705"), match[4])
    return marks


def dependency_closure(keys, by_id):
    selected = set()

    def add(key):
        if key in selected:
            return
        if key not in by_id:
            raise ValueError(f"unknown project lesson: {key}")
        selected.add(key)
        for dependency in by_id[key][0]["prerequisites"]:
            add(dependency)

    for key in keys:
        add(key)
    return selected


def ordered_stages(lessons):
    """Pull prerequisites into earlier stages, preserving curriculum order."""
    by_id = {meta["id"]: (meta, path) for meta, path, _ in lessons}
    stages = [
        ("布局, 张量, 数值与编译期基础", {"cute/layout", "cute/tensor", "cutlass/numeric", "cute/util"}),
        ("线程复制与 warp 级乘加", {"cute/algorithm", "cute/atom"}),
        ("屏障, TMA, 流水线与 cluster", {"cute/arch", "cute/tma", "cutlass/pipeline", "cute/cluster"}),
        ("WGMMA, 设备调度与尾处理", {"cute/gmma", "cutlass/layout", "cutlass/runtime", "cutlass/epilogue", "cutlass/gemm"}),
        ("组合实验", set()),
    ]
    emitted = set()
    for title, sections in stages:
        keys = (key for key, (meta, _) in by_id.items()
                if not sections or (meta["section"] in sections and meta["lesson"] == "primitive"))
        selected = dependency_closure(keys, by_id) - emitted
        if not selected:
            continue
        entries = [entry for entry in by_id.values() if entry[0]["id"] in selected]
        for meta, _ in entries:
            if not set(meta["prerequisites"]).issubset(emitted):
                raise ValueError(f"{meta['id']}: prerequisites must precede lesson in sequence")
            emitted.add(meta["id"])
        yield title, entries
    if len(emitted) != len(lessons):
        raise ValueError("learning order must cover every demo")


def learning_order(root, lessons):
    """Render the complete sequence, including explicit prerequisite links."""
    by_id = {meta["id"]: (meta, path) for meta, path, _ in lessons}
    rows = ["# 完整学习顺序", "", f"共 {len(lessons)} 个 demo, 按先修关系排列.", "",
            "从第 1 项开始, 先修编号均指向前面的实验. 纯类型, 编译期布局与主机配置可用 C++ 验证, 设备操作在 H20 执行.",
            "学习状态和时间记录见 [LEARNING.md](LEARNING.md).", ""]
    positions = {}
    for title, entries in ordered_stages(lessons):
        rows += [f"## {title} ({len(entries)} 个)", ""]
        for meta, path in entries:
            number = len(positions) + 1
            links = ", ".join(
                f"[{positions[d]}]({by_id[d][1].relative_to(root)})"
                for d in meta["prerequisites"]
            ) or "无"
            kind = "CUDA" if meta["kind"] == "cuda" else "C++"
            rows.append(f"- {number:03d}. [{link_title(meta['title'])}]({path.relative_to(root)}) - {kind} - 先修 {links}")
            positions[meta["id"]] = number
        rows.append("")
    return "\n".join(rows)


def read_project_curriculum(root):
    projects = json.loads((root / "project_curriculum.json").read_text())
    if not isinstance(projects, list) or not projects:
        raise ValueError("project curriculum must contain project routes")
    paths = set()
    for project in projects:
        path = Path(project["path"])
        direct, practice = project["direct"], project["practice"]
        if (path.parent != Path("learning") or path.suffix != ".md" or path in paths
                or not project["title"].strip() or not project["summary"].strip()
                or not isinstance(direct, list) or not isinstance(practice, list)
                or not all(isinstance(key, str) and key.strip() for key in direct + practice)
                or not direct or len(set(direct)) != len(direct)
                or len(set(practice)) != len(practice) or set(direct) & set(practice)):
            raise ValueError(f"invalid project curriculum: {path}")
        paths.add(path)
    return projects


def project_pages(root, lessons, projects, times):
    by_id = {meta["id"]: (meta, path) for meta, path, _ in lessons}
    for project in projects:
        page = root / project["path"]
        direct, practice = set(project["direct"]), set(project["practice"])
        selected = dependency_closure(direct | practice, by_id)
        sequence = [entry for entry in lessons if entry[0]["id"] in selected]
        completed = sum(meta["learned"] for meta, _, _ in sequence)
        rows = [f"# {project['title']} - 学习进度 {completed}/{len(sequence)}", "",
                project["summary"], "",
                f"源码匹配 {len(direct)} - 必要先修 {len(selected - direct - practice)} - 代表实验 {len(practice)}.", "",
                "源码匹配包含项目对同类指令的包装; 必要先修取自 demo 元数据.",
                "按编号学习, 已学的共享 demo 可直接跳过. [x] 已学 - [ ] 未学, 完成时间格式 MM-DD HH:MM.",
                "修改勾选后运行 `python3 tools/learning.py progress`, 同步到 [总学习进度](../LEARNING.md).", ""]
        number = 0
        for title, entries in ordered_stages(sequence):
            done = sum(meta["learned"] for meta, _ in entries)
            rows += [f"## {title} ({done}/{len(entries)})", ""]
            for meta, path in entries:
                number += 1
                key = meta["id"]
                role = "源码接口" if key in direct else "代表实验" if key in practice else "先修"
                stamp = times.get(key, "")
                icon = "[x]" if meta["learned"] else "[ ]"
                link = os.path.relpath(path, page.parent)
                rows.append(f"- [{number:03d}. {link_title(meta['title'])} - {role}]({link}) {icon} {stamp}".rstrip())
            rows.append("")
        yield page, "\n".join(rows)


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
        if not meta["title"].startswith(name + " - "):
            raise ValueError(f"{path}: title must start with {name}")
        closure[key] = known

    # Match direct names and distinguish unambiguous public member spellings.
    names = "|".join(map(re.escape, sorted(set(owners) | set(aliases), key=len, reverse=True)))
    pattern = re.compile(r"\b(?:" + names + r")\b")
    member_names = defaultdict(list)
    for api in owners:
        parts = api.split("::")
        if len(parts) >= 2 and parts[-2][0].isupper():
            member_names[parts[-1]].append(api)
    ambiguous = {"size", "get", "shape", "stride", "data", "layout", "arrive", "init", "wait",
                 "begin", "value_type"}
    usage = {}

    def include_local_headers(path, source, visited):
        """Check handbook-side helper calls in the same prerequisite closure."""
        snippets = [source]
        for name in re.findall(r'^\s*#include\s+"([^"\n]+)"', source, re.M):
            header = Path(path).parent / name
            if header.is_file() and header.resolve() not in visited:
                visited.add(header.resolve())
                snippets.append(include_local_headers(header, read(header), visited))
        return "\n".join(snippets)

    for meta, path, source in lessons:
        code = include_local_headers(path, META.sub("", source, count=1), set())
        code = re.sub(r'(?m)^#include.*|//.*|"(?:\\.|[^"\\])*"', "", code)
        # These receivers have names shared with ordinary containers and other CuTe types.
        allocation_receivers = re.findall(r"\b(?:cutlass::)?DeviceAllocation(?:<[^>\n]+>)?\s+(\w+)\s*[({;]", code)
        tensor_receivers = re.findall(r"\b(?:auto|Tensor)\s+(\w+)\s*=\s*(?:cute::)?make_tensor(?:<[^>\n]+>)?\s*\(", code)
        engine_receivers = re.findall(r"\b(?:cute::)?ArrayEngine<[^>\n]+>\s+(\w+)\s*[({;]", code)
        receiver_members = set()
        for receivers, owner, members in (
            (allocation_receivers, "DeviceAllocation", {"get", "size", "reset"}),
            (tensor_receivers, "Tensor", {"size", "shape", "stride", "layout", "engine"}),
            (engine_receivers, "ArrayEngine", {"begin"}),
        ):
            for receiver in receivers:
                for name in re.findall(r"\b" + re.escape(receiver) + r"\s*\.\s*(\w+)\s*\(", code):
                    api = owner + "::" + name
                    if name in members and api in owners:
                        receiver_members.add(api)
        for receiver in tensor_receivers:
            if re.search(r"\b" + re.escape(receiver) + r"\s*\[", code):
                if "Tensor::operator[]" in owners:
                    receiver_members.add("Tensor::operator[]")
            if re.search(r"\b" + re.escape(receiver) + r"\s*\.\s*engine\(\)\s*\.\s*begin\(", code):
                if "ViewEngine::begin" in owners:
                    receiver_members.add("ViewEngine::begin")
        code = re.sub(r"\bcutlass::gemm\b|\.(?:size|get)\(", "", code)
        used = {aliases.get(api, api) for api in pattern.findall(code)} | receiver_members
        # The predefined _N constants are aliases of Int<N>.
        if "Int" in owners and re.search(r"\b_\d+\b", code):
            used.add("Int")
        # These free functions also have common local variable spellings.
        for api in ("thread", "depth"):
            if api in used and not re.search(r"\b" + api + r"\s*\(", code):
                used.discard(api)
        # Qualified engine types disambiguate the same nested member on Tensor.
        if "ViewEngine::value_type" in used and not re.search(
            r"(?<!ViewEngine)::value_type\b", code
        ):
            used.discard("value_type")
        for name in re.findall(r"(?:\.|->|::)\s*(\w+)", code):
            options = member_names.get(name, [])
            if len(options) == 1 and name not in ambiguous:
                used.add(options[0])
            for api in options:
                if re.search(r"\b" + re.escape(api) + r"\b", code):
                    used.add(api)
        # ClusterTransactionBarrier inherits these ClusterBarrier operations.
        barrier_names = {"ClusterBarrier", "ClusterTransactionBarrier"}
        barrier_names.update(re.findall(r"\busing\s+(\w+)\s*=\s*cutlass::arch::(?:ClusterBarrier|ClusterTransactionBarrier)\s*;", code))
        for name in re.findall(r"\b(?:" + "|".join(sorted(barrier_names)) + r")::(init|arrive|wait)\s*\(", code):
            api = "ClusterBarrier::" + name
            if api in owners:
                used.add(api)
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
        usage[meta["id"]] = sorted(used)
        for threads in re.findall(r"<<<[^,]+,\s*(\d+)\s*(?=,|>>>)", code):
            width = int(threads)
            if width < 32 or width % 32 or (width > 32 and not meta.get("warp_reason")):
                raise ValueError(f"{path}: use one warp or explain multi-warp cooperation")
    return usage


def sync(root, action, targets=()):
    course = json.loads((root / "curriculum.json").read_text())
    projects = read_project_curriculum(root)
    cache = root / "codex-output/learning/progress.json"
    times = json.loads(read(cache) or "{}")
    tree = root / "LEARNING.md"
    marks = {}
    for page in [tree, *(root / project["path"] for project in projects)]:
        for key, (marked, timestamp) in read_learning_marks(page, root).items():
            if marked:
                _, existing_stamp = marks.get(key, (False, None))
                marks[key] = (True, existing_stamp or timestamp)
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
                or meta["kind"] != ({".cpp": "host", ".cu": "cuda"}.get(path.suffix))
                or not isinstance(meta.get("prerequisites"), list)
                or len(meta["prerequisites"]) != len(set(meta["prerequisites"]))
                or not isinstance(meta.get("knowledge_points"), list)
                or not all(isinstance(point, str) and point.strip() for point in meta["knowledge_points"])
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
            marked, timestamp = marks.get(key, (False, None))
            done = not reset and bool(
                meta["learned"]
                or re.search(
                    r"(?m)^- \[[xX]\] .*?\(" + re.escape(name) + r"\)", read(page)
                )
                or marked
            )
            if done:
                times[key] = (timestamp if marked else None) or times.get(key) or datetime.now().astimezone().strftime("%m-%d %H:%M")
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
                f"- [{'x' if m['learned'] else ' '}] [{link_title(m['title'])}]({path.name})",
                *[f"  - `{api}` {meaning}" for api, meaning in m["primitives"].items()],
                *(["  - 同一指令家族包含 " + str(len(m["variants"])) + " 个已归档变体, 见 demo 元数据."] if m.get("variants") else []),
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
        f"已学习 {sum(m['learned'] for m, _, _ in lessons)} / {len(lessons)}, "
        f"未学习 {sum(not m['learned'] for m, _, _ in lessons)}.",
        "",
        "[完整学习顺序](LEARNING_ORDER.md) - [x] 已学 - [ ] 未学",
        "",
        "完成课程后将对应的 [ ] 改成 [x], 运行 `python3 tools/learning.py progress` "
        "同步并记录本机时区的完成时间, 格式 MM-DD HH:MM.",
        "",
        "## 按目标项目学习",
        "",
        *[f"- [{project['title']}]({project['path']})" for project in projects],
        "",
    ]
    for topic in course:
        section = topic["path"]
        entries = groups[section]
        rows += [
            f"<details><summary>{section} - {topic['title']} - {count(entries)}</summary>",
            "",
            f"[主题说明]({section}/README.md)",
            "",
        ]
        for m, path, _ in entries:
            icon = "[x]" if m["learned"] else "[ ]"
            stamp = times.get(m["id"], "")
            rows.append(
                f"- [{link_title(m['title'])}]({path.relative_to(root)}) {icon} {stamp}".rstrip()
            )
        rows += ["", "</details>", ""]
    files[tree] = "\n".join(rows)
    files[root / "LEARNING_ORDER.md"] = learning_order(root, lessons)
    files.update(project_pages(root, lessons, projects, times))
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
        p.parent.mkdir(parents=True, exist_ok=True)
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
