#!/usr/bin/env python3
"""Check the P0-E1-S2 baseline. Python 3.11+, no third-party modules."""
import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
# Independent of both the proposed Cargo.toml and Cargo.lock.
GIT = {
    "brush": ("ArthurBrussee/brush", "f0c682ccd370c4d1b7fa6ef60c02531587de82d2", "1.0.0"),
    "burn": ("tracel-ai/burn", "bb4d9ddd57e5c4905061d8fe3c25d84e9811613b", "0.23.0-pre.2"),
    "cubecl": ("ArthurBrussee/cubecl", "303a491e6901907e5310fb84fb67b42d287630fd", "0.12.0-pre.2"),
    "cubek": ("tracel-ai/cubek", "906b6a99290a901c70bf4f36e37492cd55b7bcf9", "0.4.0-pre.2"),
    "wgpu": ("ArthurBrussee/wgpu", "de4d137a5303486913156e094ccf68491fe745af", "30.0.1"),
}
CRATES = {
    "rfd": ("0.17.2", "20dafead71c16a34e1ff357ddefc8afc11e7d51d6d2b9fbd07eaa48e3e540220"),
    "winit": ("0.30.13", "a6755fa58a9f8350bd1e472d4c3fcc25f824ec358933bba33306d0b63df5978d"),
    "eframe": ("0.36.1", "2afc0cbcdb6896b7bfb1dbbebaf7b9af9635ff38fd01e89bdd0174c1717b1857"),
    "egui": ("0.36.1", "c977ac91dfaa651633fd9722e4ce9ccb32cda4c748b89a5cb57e504036e37c13"),
    "egui-wgpu": ("0.36.1", "2fc362cc6bc8c1d7169c9cb0e7741ff1e03063681373d6e55cc3b25fd21213f3"),
    "glam": ("0.33.12", "37bfe73dc8ec21f54d181e5a60554327ec3f1c600c455a75ccbfc65d2106a6c4"),
    "rusqlite": ("0.32.1", "7753b721174eb8ff87a9a0e799e2d7bc3749323e773db92e0984debb00019d6e"),
    "skrifa": ("0.44.0", "819ab7d62b1d3e72d9d9dea5650bac30424f9111364bb94928dbf5ecad1baa68"),
}
# P4-E2-S1 additions outside Brush's lock. Pin full identities, including
# hashbrown's version (other versions are still checked against Brush).
SQLITE = {
    ("rusqlite", CRATES["rusqlite"][0]): CRATES["rusqlite"][1],
    ("libsqlite3-sys", "0.30.1"): "2e99fb7a497b1e3339bc746195567ed8d3e24945ecd636e3619d20b9de9e9149",
    ("hashlink", "0.9.1"): "6ba4ff7128dee98c7dc9794b6a411377e1404dba1c97deb8d1a55297bd25d8af",
    ("hashbrown", "0.14.5"): "e5274423e17b7c9fc20b6e7e208532f9b19825d82dfd615708b70edd83df41f1",
    ("fallible-streaming-iterator", "0.1.9"): "7360491ce676a36bf9bb3c56c1aa791658183a54d2744120f27285738d90465a",
    ("vcpkg", "0.2.15"): "accd4ea62f7bb7a82fe23066fb0957d48ef677f6eeb8215f372f52e48bb32426",
}
# Additional registry packages beyond Brush and SQLite (pensieve-io's ZIP reader).
ZIP = {
    ("zip", "6.0.0"): "eb2a05c7c36fde6c09b08576c9f7fb4cda705990f73b58fe011abf7dfb24168b",
    ("derive_arbitrary", "1.4.2"): "1e567bd82dcff979e4b03460c307b3cdc9e96fde3d73bed1496d2bc75d9dd62a",
    ("zlib-rs", "0.6.10"): "7e4ed0bf7436019eef56a2c8f4a7a7b420b63852ef94040b93a82877682feb14",
    ("zopfli", "0.8.3"): "f05cd8797d63865425ff89b5c4a48804f35ba0ce8d125800027ad6017d2b5249",
}
DIALOG_PACKAGES = {"rfd", "rrfd", "native-dialog", "tinyfiledialogs", "nfd", "nfd2", "ashpd"}
RFD_TARGETS = {
    'cfg(any(target_os = "macos", target_os = "windows"))': set(),
    'cfg(target_os = "linux")': {"xdg-portal", "wayland"},
}
# The lock identities are unchanged. #203 activates rfd and pollster 0.4 by default;
# #294 promotes Apache-2.0 brush-loss (zero LPIPS/weights) to the default build.
LOCK_SHA = "f41144ad7a141d0135f0e93055d616331ca5b6ddd338a4bfdf44e03c1cfd1d47"
DEFAULT_SHA = "9dc20567bc52801a6579d54d3e028a73b1eee0ce8afc60b7d0890d1df30eaa8a"
TRAIN_FEATURE = "pensieve-brush/internal-training"
BRUSH_AUX = {"lpips", "rrfd", "colmap-reader"}
GPU_PATCH = {"wgpu", "wgpu-core", "wgpu-hal", "wgpu-types", "naga"}
CUBE_PATCH = {"cubecl"} | {"cubecl-" + suffix for suffix in (
    "common core cpp cpu cuda environment hip ir llvm macros macros-internal metal "
    "monitoring opt runtime server spirv std tile wgpu zspace"
).split()}
FEATURES = {
    "burn": {"wgpu", "cubecl", "autodiff", "fusion"},
    "burn-wgpu": {"exclusive-memory-only"},
    "cubecl": {"wgpu"},
    "eframe": {"wgpu", "wayland", "x11"},
    "glam": {"serde"},
    "wgpu": {"naga-ir"},
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_toml(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def family(name):
    if name in BRUSH_AUX:
        return "brush"
    prefix = name.split("-")[0]
    if name == "cubecl-hip-sys":  # separate registry binding
        return None
    if prefix == "naga":
        return "wgpu"
    return prefix if prefix in GIT else None


def check_pin(name, spec):
    repo, rev, _ = GIT[family(name)]
    require(isinstance(spec, dict) and spec.get("git") == "https://github.com/" + repo
            and spec.get("rev") == rev and not {"branch", "tag"} & spec.keys(),
            f"{name}: missing or incorrect git/rev")


def check_manifest(root):
    ws = root["workspace"]
    require(ws.get("lints", {}).get("rust", {}).get("unsafe_code") == "forbid", "unsafe_code must be forbidden")
    check_pin("burn", ws["metadata"]["burn"])
    deps = ws["dependencies"]
    # Same package identity as Brush. check_packages enforces the single
    # resolved commit across both the lockfile and Cargo's actual graph.
    require(deps.get("burn") == {"git": ws["metadata"]["burn"]["git"], "branch": "main",
                                 "version": "=" + GIT["burn"][2], "default-features": False},
            "burn: expected Brush source selector and exact version")
    for name, spec in deps.items():
        if name != "burn" and isinstance(spec, dict) and "git" in spec:
            require(re.fullmatch("[a-f0-9]{40}", spec.get("rev", "")) and not {"branch", "tag"} & spec.keys(),
                    f"{name}: missing git/rev")
    for name in ("brush-render", "brush-cube", "brush-serde", "brush-train", "brush-dataset", "brush-loss", "cubecl", "cubek"):
        check_pin(name, deps[name])
    require("rfd" not in deps, "rfd must be pinned locally in Studio")
    for name in (CRATES.keys() - {"rfd", "skrifa"}) | {"wgpu", "naga"}:
        version = CRATES[name][0] if name in CRATES else GIT["wgpu"][2]
        spec = deps[name]
        req = spec if isinstance(spec, str) else spec["version"]
        require(req == "=" + version, f"{name}: expected exact version ={version}")
    for source, names in [("crates-io", GPU_PATCH), ("https://github.com/tracel-ai/cubecl", CUBE_PATCH)]:
        patches = root["patch"][source]
        require(patches.keys() == names, f"{source}: patch set changed")
        for name, spec in patches.items():
            check_pin(name, spec)


def check_packages(packages, *, locked):
    counts = Counter(p["name"] for p in packages)
    sqlite = [(p["name"], p["version"]) for p in packages if (p["name"], p["version"]) in SQLITE]
    require(len(sqlite) == len(SQLITE) and set(sqlite) == SQLITE.keys(), "SQLite dependency drift")
    for name in (*CRATES, "wgpu", "naga", "brush-render", "brush-cube", "brush-loss", "brush-serde",
                 "burn", "burn-wgpu", "burn-cubecl", "cubecl", "cubecl-wgpu", "cubek"):
        require(counts[name] == 1, f"{name}: expected one package, found {counts[name]}")
    for p in packages:
        name, src = p["name"], p.get("source")
        pin = SQLITE.get((name, p["version"]))
        if pin:
            require(src == REGISTRY and (not locked or p.get("checksum") == pin),
                    f"{name}: SQLite source/checksum drift")
        kind = family(name)
        if name in CRATES:
            version, checksum = CRATES[name]
            require((src, p["version"]) == (REGISTRY, version), f"{name}: registry/version drift")
            if locked:
                require(p.get("checksum") == checksum, f"{name}: checksum drift")
        elif kind:
            repo, rev, version = GIT[kind]
            query = "branch=main" if kind == "burn" else "rev=" + rev
            expected = f"git+https://github.com/{repo}?{query}#{rev}"
            require((src, p["version"]) == (expected, version), f"{name}: source/version drift: {src}")
        elif src:
            require(src == REGISTRY, f"{name}: unexpected source: {src}")
        require(name != "lpips-convert", f"{name}: outside the validation build")


def key(p):
    return p["name"], p["version"], p.get("source") or "workspace"


def compare_brush(path, root, lock):
    """Read committed files only. Normalize branch vs rev, retaining the resolved commit."""
    rev = GIT["brush"][1]

    def upstream(filename):
        raw = subprocess.check_output(["git", "-C", path, "show", f"{rev}:{filename}"])
        return tomllib.loads(raw.decode())

    patches = upstream("Cargo.toml")["patch"]
    for source, entries in patches.items():
        ours = root["patch"][source]
        require(entries.keys() == ours.keys(), f"{source}: Brush patch set differs")
        for name, spec in entries.items():
            require(spec["git"] == ours[name]["git"], f"{name}: Brush patch URL differs")

    def identity(p):
        src = p.get("source", "")
        # Brush workspace members become git packages when imported here.
        if family(p["name"]) == "brush":
            src = ""
        return p["name"], p["version"], src.partition("?")[0], src.partition("#")[2], p.get("checksum")

    expected = {identity(p) for p in upstream("Cargo.lock")["package"]}
    external = [p for p in lock if p.get("source")]
    additions = {(name, version, REGISTRY, "", sha) for (name, version), sha in (SQLITE | ZIP).items()}
    actual = {identity(p) for p in external}
    require(len(actual) == len(external) == 836 + len(additions) and actual - expected == additions,
            f"drift from Brush lock plus SQLite/ZIP pins: {(actual - expected) ^ additions}")
    print(f"OK: {len(actual & expected)} packages match Brush {rev}, {len(additions)} SQLite/ZIP pins")


def digest(rows):
    return sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def check_workspace(members, nodes=None):
    """Cargo expands inheritance and aliases. Join declarations by path and resolution by ID.

    Take the union over targets and possible optional activations, including
    forwarding features outside the two builds. Keep dev separate per kind.
    """
    by_path = {Path(p["manifest_path"]).parent.resolve(): p for p in members.values()}
    graph = {p["name"]: {} for p in members.values()}
    dev, active, required = set(), set(), set()
    for pkg_id, package in members.items():
        left = package["name"]
        for dep in package["dependencies"]:
            if dep["name"] in DIALOG_PACKAGES:
                require(left == "pensieve-studio" and dep["name"] == "rfd",
                        f'forbidden dialog edge {left} -> {dep["name"]} alias={dep["rename"]} '
                        f'target={dep["target"]} optional={dep["optional"]} kind={dep["kind"] or "normal"}')
            if not dep.get("path"):
                continue
            target = by_path.get(Path(dep["path"]).resolve())
            require(target and target["name"] == dep["name"], f'{left}: unknown path {dep["path"]}')
            right = target["name"]
            kind = dep["kind"] or "normal"
            label = (f'{kind} alias={dep["rename"] or right} '
                     f'target={dep["target"] or "all"} optional={dep["optional"]}')
            edge = (left, right, kind, dep["target"])
            if not dep["optional"]:
                required.add(edge)
            if kind == "dev":
                dev.add(edge)
            else:
                graph[left].setdefault(right, []).append(label)
        if nodes is None:
            continue
        for dep in nodes[pkg_id]["deps"]:
            if dep["pkg"] not in members:
                continue
            right = members[dep["pkg"]]["name"]
            for entry in dep["dep_kinds"]:
                kind = entry["kind"] or "normal"
                active.add((left, right, kind, entry["target"]))
                if kind != "dev":
                    graph[left].setdefault(right, []).append(
                        f'resolved {kind} {dep["name"]} target={entry["target"] or "all"}')

    def describe(path):
        details = [f'{a} -> {b} ({", ".join(graph[a][b])})' for a, b in zip(path, path[1:])]
        return ' -> '.join(path) + ': ' + '; '.join(details)

    viewport = "pensieve-viewport"
    allowed = {"pensieve-gpu", "pensieve-scene"}
    seen = {viewport}
    pending = deque([[viewport]])
    while pending:
        path = pending.popleft()
        for dep in sorted(graph[path[-1]]):
            chain = path + [dep]
            if dep in {"pensieve-editor", "pensieve-project"}:
                raise ValueError("forbidden viewport production path " + describe(chain))
            if dep in {"pensieve-studio", "pensieve-ui", "pensieve-application", "pensieve-brush"}:
                raise ValueError("forbidden viewport production detour " + describe(chain))
            if dep not in seen:
                seen.add(dep)
                pending.append(chain)
    for dep in graph[viewport].keys() - allowed:
        raise ValueError("unexpected viewport production edge " + describe([viewport, dep]))
    require(graph[viewport].keys() == allowed, "viewport requires gpu and scene")
    if nodes is not None:
        require(required <= active, f"missing resolved workspace edges {required - active}")
        require(dev == {edge for edge in active if edge[2] == "dev"}, "workspace dev edges differ")

    done = set()

    def visit(name, path):
        if name in path:
            raise ValueError("production cycle " + describe(path + [name]))
        if name not in done:
            for dep in graph[name]:
                visit(dep, path + [name])
            done.add(name)

    for name in graph:
        visit(name, [])
    return sorted(seen - {viewport}), sorted(dev, key=str), sorted(active, key=str)


def check_dialogs(packages, nodes, training):
    """Follow real package IDs, including target-specific and build edges.

    In the training union only, UI already reaches rrfd through Brush. Audit
    the entire path to that backend, not just a first/shortest path. Never
    exempt Brush itself or allow viewport to reach a picker.
    """
    names = {i: p["name"] for i, p in packages.items()}
    edges = {i: {d["pkg"] for d in node["deps"]
                 if any(k["kind"] != "dev" for k in d["dep_kinds"])}
             for i, node in nodes.items()}
    members = {name: i for i, name in names.items() if not packages[i]["source"]}
    for i in members.values():
        for dep in packages[i]["dependencies"]:
            if dep["name"] in members and dep["kind"] != "dev":
                edges[i].add(members[dep["name"]])  # even inactive optional bridges
    rfd, = [i for i, name in names.items() if name == "rfd"]
    expected = {"xdg-portal", "pollster", "wayland", "wayland-client", "wayland-backend", "wayland-protocols"}
    if training:
        expected.add("default")  # rrfd's pre-existing default feature
    require(set(nodes[rfd]["features"]) == expected, "unreviewed rfd features")

    legacy = {
        "pensieve-ui": {"pensieve-application", "pensieve-editor", "pensieve-brush"},
        "pensieve-editor": {"pensieve-application", "pensieve-brush"},
        "pensieve-application": {"pensieve-brush"},
        "pensieve-brush": {"brush-train", "brush-dataset"},
        "brush-train": {"brush-dataset"},
        "brush-dataset": {"brush-vfs"},
        "brush-vfs": {"rrfd"},
        "rrfd": {"rfd"},
    } if training else {}
    # Keep a concrete suffix to the backend for diagnostics on indirect paths.
    services = {i: [i] for i, name in names.items() if name in DIALOG_PACKAGES or name == "pensieve-studio"}
    parents = {i: [] for i in nodes}
    for left, deps in edges.items():
        for right in deps:
            parents[right].append(left)
    pending = deque(services)
    while pending:
        right = pending.popleft()
        for left in parents[right]:
            if left not in services:
                services[left] = [left, *services[right]]
                pending.append(left)
    for root in ("pensieve-ui", "pensieve-viewport"):
        pending = deque([[members[root]]])
        visited = set()
        while pending:
            path = pending.popleft()
            left = path[-1]
            if left in visited or names[left] == "rfd":
                continue
            visited.add(left)
            for right in sorted(edges[left] & services.keys()):
                require(names[right] in legacy.get(names[left], ()),
                        "forbidden dialog path " + " -> ".join(names[i] for i in path + services[right]))
                pending.append(path + [right])


def check_graph(data, lock, *, training=True):
    packages = data["packages"]
    check_packages(packages, locked=False)
    actual, locked = Counter(map(key, packages)), Counter(map(key, lock))
    require(digest((*key(p), p.get("checksum")) for p in lock) == LOCK_SHA,
            "reviewed lock identity or checksum drift")
    external = [key(p) for p in packages if p["source"]]
    if training:
        require(actual == locked and len(external) == 846, "metadata differs from Cargo.lock")
    else:
        require(actual <= locked and len(external) == 810 and digest(external) == DEFAULT_SHA,
                "default metadata differs from reviewed lock")
        require(not any(p["name"] in {
            "lpips", "lpips-convert", "brush-train", "brush-dataset",
            "brush-vfs", "colmap-reader", "rrfd",
        } for p in packages),
            "training dependencies enabled by default")
    by_id = {p["id"]: p for p in packages}
    nodes = {node["id"]: node for node in data["resolve"]["nodes"]}
    members = data["workspace_members"]
    require(len(members) == 14, "expected 14 members")
    require({p["id"] for p in packages if not p["source"]} == set(members), "unexpected path dependency")
    require(nodes.keys() == by_id.keys(), "incomplete resolution")
    closure, dev, active = check_workspace({i: by_id[i] for i in members}, nodes)
    for pkg_id in members:
        p = by_id[pkg_id]
        manifest = read_toml(Path(p["manifest_path"]))
        require(manifest.get("lints", {}).get("workspace") is True, f'{p["name"]}: missing workspace lints')
        # Also cover renamed, optional, target-specific, build and dev dependencies.
        for dep in p["dependencies"]:
            name = dep["name"]
            if name == "skrifa":
                require(p["name"] == "pensieve-studio"
                        and dep.get("source") == REGISTRY
                        and dep.get("req") == "=" + CRATES[name][0]
                        and dep.get("target") is None
                        and dep.get("rename") is None
                        and dep.get("kind") is None
                        and dep.get("optional") is False
                        and dep.get("uses_default_features") is False
                        and dep.get("features") == ["std"],
                        f'{p["name"]}: unreviewed skrifa direct edge')
                continue
            if name in {"rusqlite", "libsqlite3-sys"}:
                require(p["name"] == "pensieve-project" and name == "rusqlite",
                        f'{p["name"]}: unexpected SQLite dependency')
            if family(name) == "brush" or "ArthurBrussee/brush" in (dep["source"] or ""):
                require(p["name"] == "pensieve-brush", f'{p["name"]}: direct Brush dependency')
            if name == "rfd":
                require(dep["source"] == REGISTRY and dep["req"] == "=" + CRATES[name][0]
                        and not (dep["rename"] or dep["kind"] or dep["optional"] or dep["uses_default_features"])
                        and set(dep["features"]) == RFD_TARGETS.get(dep["target"]), "unreviewed Studio rfd pin")
                continue
            if family(name) or name in CRATES:
                table = manifest["target"][dep["target"]] if dep["target"] else manifest
                section = (dep["kind"] + "-" if dep["kind"] else "") + "dependencies"
                spec = table[section][dep["rename"] or name]
                require(isinstance(spec, dict) and spec.get("workspace") is True,
                        f'{p["name"]}: {name} must inherit its workspace pin')

    ids = {p["name"]: p["id"] for p in packages}
    for pkg_id in members:
        name = by_id[pkg_id]["name"]
        require(sum(p["name"] == name for p in packages) == 1, f"ambiguous member {name}")
    studio = by_id[ids["pensieve-studio"]]
    require({d["target"] for d in studio["dependencies"] if d["name"] == "rfd"} == RFD_TARGETS.keys(),
            "missing Studio rfd platform")
    adapter = by_id[ids["pensieve-brush"]]
    require(adapter["features"] == {"internal-training": [
        "dep:brush-train", "dep:brush-dataset", "dep:burn", "pensieve-gpu/compute-limits"]},
        "training must be explicitly enabled")
    require(("internal-training" in nodes[adapter["id"]]["features"]) == training,
            "unexpected training feature resolution")
    for name in ("brush-train", "brush-dataset", "burn"):
        deps = [dep for dep in adapter["dependencies"] if dep["name"] == name]
        if name == "burn":
            # The adapter also uses Burn unconditionally for inference.
            base = [d for d in deps if d["target"] is None]
            require(len(base) == 1 and base[0]["kind"] is None and not base[0]["optional"],
                    "burn: inference guard missing")
            deps = [d for d in deps if d["target"] is not None]
        require(len(deps) == 1 and deps[0]["optional"] and deps[0]["kind"] is None
                and deps[0]["target"] == 'cfg(all(target_os = "macos", target_arch = "aarch64"))',
                f"{name}: optional target guard missing")
    if training:
        trainer = by_id[ids["brush-train"]]
        require(any(d["name"] == "lpips" and not d["optional"] and d["kind"] is None
                    for d in trainer["dependencies"]), "expected mandatory lpips")
    require(nodes[ids["rusqlite"]]["features"] == ["backup"] and
            set(nodes[ids["libsqlite3-sys"]]["features"]) ==
            {"default", "min_sqlite_version_3_14_0", "pkg-config", "vcpkg"},
            "unreviewed SQLite features")
    for name, expected in FEATURES.items():
        missing = expected.difference(nodes[ids[name]]["features"])
        require(not missing, f"{name}: missing features {missing}")

    # Require normal dependencies on both sides, even if the bridge test
    # independently introduces the same crates as dev-dependencies.
    for chain in (
        *(("pensieve-brush brush-train lpips", "pensieve-brush brush-dataset",
           "pensieve-brush burn") if training else ()),
        "pensieve-viewport pensieve-gpu",
        "pensieve-viewport pensieve-scene",
        "pensieve-project rusqlite libsqlite3-sys",
        "pensieve-brush brush-loss brush-cube",
        "pensieve-brush brush-serde serde-ply",
        "pensieve-brush brush-render burn cubecl cubecl-wgpu wgpu naga",
        "pensieve-brush brush-cube burn-wgpu cubecl",
        "brush-render burn-cubecl cubek cubecl",
        "pensieve-ui eframe egui-wgpu wgpu",
        "pensieve-gpu wgpu",
        "pensieve-gpu naga",
        "eframe egui",
        "pensieve-studio winit",
        "pensieve-studio rfd",
        "pensieve-studio skrifa",
        "egui-wgpu egui",
    ):
        names = chain.split()
        for left, right in zip(names, names[1:]):
            deps = nodes[ids[left]]["deps"]
            require(any(dep["pkg"] == ids[right] and any(k["kind"] is None for k in dep["dep_kinds"])
                        for dep in deps), f"missing edge {left} -> {right}")

    check_dialogs(by_id, nodes, training)
    print(f"OK: external={len(external)} identity_sha256={digest(external)} production DAG "
          f"viewport closure={closure} dev={len(dev)} resolved={len(active)}")
    # Normalize checkout-specific path IDs, preserving package identity and every resolved edge.
    return sorted((key(p), sorted(nodes[p["id"]]["features"]),
                   sorted(key(by_id[d]) for d in nodes[p["id"]]["dependencies"])) for p in packages)


def metadata(*, training=True):
    cmd = ["cargo", "metadata", "--locked", "--offline", "--format-version", "1"]
    if training:
        cmd.extend(["--features", TRAIN_FEATURE])
    print("+", *cmd, flush=True)
    return json.loads(subprocess.check_output(cmd, cwd=ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="save both raw graphs and normalized snapshots")
    parser.add_argument("--brush", type=Path, help="also compare with the pinned local Brush commit")
    args = parser.parse_args()
    root = read_toml(ROOT / "Cargo.toml")
    check_manifest(root)
    lock = read_toml(ROOT / "Cargo.lock")["package"]
    check_packages(lock, locked=True)
    if args.brush:
        compare_brush(args.brush, root, lock)
    # Report the offending declaration even if a new edge would prevent
    # resolution (for example, editor already depends on viewport).
    cmd = ["cargo", "metadata", "--no-deps", "--locked", "--offline", "--format-version", "1"]
    print("+", *cmd, flush=True)
    declarations = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    check_workspace({p["id"]: p for p in declarations["packages"]})
    default = []
    for i in (1, 2):
        graph = metadata(training=False)
        default.append(check_graph(graph, lock, training=False))
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"default-metadata-{i}.json").write_text(json.dumps(graph))
            (args.output / f"default-snapshot-{i}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in default[-1]))
    require(default[0] == default[1], "default graph drift between runs")
    print("OK: default metadata 824 packages (810 external), no training feature or dependencies")
    snapshots = []
    for i in (1, 2):
        data = metadata()
        snapshot = check_graph(data, lock)
        snapshots.append(snapshot)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"metadata-{i}.json").write_text(json.dumps(data))
            (args.output / f"snapshot-{i}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in snapshot))
    require(snapshots[0] == snapshots[1], "package, feature or edge drift between runs")
    print(f"OK: 14 members, {len(lock)} identical packages (846 external), one shared wgpu and naga")
    for (name, version, source), features, _ in snapshot:
        if name in {*CRATES, *GIT, "brush-cube", "brush-render", "burn-wgpu", "cubecl-wgpu", "naga"}:
            print(name, version, source, ",".join(features))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"dependency check failed: {error}")
