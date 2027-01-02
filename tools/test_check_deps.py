"""Negative controls for tools/check_deps.py. Never edit the developer's checkout."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import check_deps as guard


class DependencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = guard.read_toml(guard.ROOT / "Cargo.lock")["package"]
        cls.graph = guard.metadata()
        guard.check_packages(cls.lock, locked=True)
        guard.check_graph(cls.graph, cls.lock)

    def test_reviewed_identities(self):
        lock = copy.deepcopy(self.lock)
        next(p for p in lock if p["name"] == "zip")["checksum"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "reviewed lock"):
            guard.check_graph(self.graph, lock)
        graph = guard.metadata(training=False)
        # A same-size subset of the lock is insufficient.
        extra = next(p for p in self.graph["packages"] if p["name"] == "brush-vfs")
        index = next(i for i, p in enumerate(graph["packages"]) if p["name"] == "zip")
        graph["packages"][index] = extra
        with self.assertRaisesRegex(ValueError, "default metadata"):
            guard.check_graph(graph, self.lock, training=False)

    def test_registry_substitution(self):
        for name in ("wgpu", "wgpu-core", "naga", "brush-render", "brush-train"):
            lock = copy.deepcopy(self.lock)
            next(p for p in lock if p["name"] == name)["source"] = guard.REGISTRY
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name + ": source/version drift"):
                guard.check_packages(lock, locked=True)

    def test_floating_brush_and_patch(self):
        root = guard.read_toml(guard.ROOT / "Cargo.toml")
        for key, value in (("branch", "other"), ("version", "*"), ("default-features", True)):
            changed = copy.deepcopy(root)
            changed["workspace"]["dependencies"]["burn"][key] = value
            with self.assertRaisesRegex(ValueError, "burn: expected Brush"):
                guard.check_manifest(changed)
        for spec in [root["workspace"]["dependencies"]["brush-render"],
                     root["workspace"]["dependencies"]["brush-loss"],
                     root["workspace"]["dependencies"]["brush-serde"],
                     root["patch"]["crates-io"]["naga"]]:
            with self.subTest(git=spec["git"]), self.assertRaisesRegex(ValueError, "git/rev"):
                rev = spec.pop("rev")
                guard.check_manifest(root)
            spec["rev"] = rev

    def test_registry_checksum(self):
        for name in ("egui", "winit", "rfd"):
            lock = copy.deepcopy(self.lock)
            next(p for p in lock if p["name"] == name)["checksum"] = "0" * 64
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name + ": checksum drift"):
                guard.check_packages(lock, locked=True)

    def test_sqlite_pins_and_system_link(self):
        for key in guard.SQLITE:
            with self.subTest(package=key), self.assertRaisesRegex(ValueError, "SQLite source/checksum"):
                lock = copy.deepcopy(self.lock)
                next(p for p in lock if (p["name"], p["version"]) == key)["checksum"] = "0" * 64
                guard.check_packages(lock, locked=True)
        graph = copy.deepcopy(self.graph)
        package = next(p for p in graph["packages"] if p["name"] == "libsqlite3-sys")
        next(n for n in graph["resolve"]["nodes"] if n["id"] == package["id"])["features"].append("bundled")
        with self.assertRaisesRegex(ValueError, "unreviewed SQLite features"):
            guard.check_graph(graph, self.lock)

    def test_source_drift(self):
        for name in ["burn", "cubecl", "cubek", "brush-cube", "brush-serde", "brush-train", "lpips", "wgpu", "naga", "eframe"]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name + ": .*drift"):
                lock = copy.deepcopy(self.lock)
                package = next(p for p in lock if p["name"] == name)
                package["source"] = package["source"].split("#")[0] + "#" + "0" * 40
                guard.check_packages(lock, locked=True)

    def test_duplicate_version_or_source(self):
        for name in ("wgpu", "naga"):
            for key, value in [("version", "30.0.0"), ("source", guard.REGISTRY)]:
                with self.subTest(name=name, key=key), self.assertRaisesRegex(ValueError, name + ": expected one"):
                    duplicate = next(p for p in self.lock if p["name"] == name).copy()
                    duplicate[key] = value
                    guard.check_packages(self.lock + [duplicate], locked=True)

    def test_only_explicit_native_training(self):
        guard.check_graph(guard.metadata(training=False), self.lock, training=False)
        for package, dependency, optional in [("pensieve-brush", "brush-train", False),
                                               ("pensieve-brush", "brush-dataset", False),
                                               ("pensieve-brush", "burn", False),
                                               ("brush-train", "lpips", True)]:
            graph = copy.deepcopy(self.graph)
            owner = next(p for p in graph["packages"] if p["name"] == package)
            next(d for d in owner["dependencies"] if d["name"] == dependency
                 and (dependency != "burn" or d["target"]))["optional"] = optional
            with self.assertRaisesRegex(ValueError, "guard missing|mandatory lpips"):
                guard.check_graph(graph, self.lock)
        graph = copy.deepcopy(self.graph)
        adapter = next(p for p in graph["packages"] if p["name"] == "pensieve-brush")
        adapter["features"]["default"] = ["internal-training"]
        with self.assertRaisesRegex(ValueError, "explicitly enabled"):
            guard.check_graph(graph, self.lock)

    def test_renamed_sqlite_dependency(self):
        graph = copy.deepcopy(self.graph)
        core = next(p for p in graph["packages"] if p["name"] == "pensieve-core")
        core["dependencies"].append({"name": "rusqlite", "rename": "hidden", "source": guard.REGISTRY})
        with self.assertRaisesRegex(ValueError, "unexpected SQLite dependency"):
            guard.check_graph(graph, self.lock)

    def test_renamed_brush_dependency(self):
        graph = copy.deepcopy(self.graph)
        core = next(p for p in graph["packages"] if p["name"] == "pensieve-core")
        core["dependencies"].append({"name": "brush-render", "rename": "hidden", "source": None})
        with self.assertRaisesRegex(ValueError, "direct Brush"):
            guard.check_graph(graph, self.lock)

    def test_ply_reader_must_be_a_normal_adapter_dependency(self):
        for training in (False, True):
            for dep_name in ("brush-serde", "brush-loss"):
                graph = guard.metadata(training=training)
                ids = {p["name"]: p["id"] for p in graph["packages"]}
                node = next(n for n in graph["resolve"]["nodes"] if n["id"] == ids["pensieve-brush"])
                reader = next(dep for dep in node["deps"] if dep["pkg"] == ids[dep_name])
                reader["dep_kinds"] = [{"kind": "dev", "target": None}]
                with self.assertRaisesRegex(ValueError, f"missing edge pensieve-brush -> {dep_name}"):
                    guard.check_graph(graph, self.lock, training=training)

    def test_dialog_pin_and_transitive_edges(self):
        for field, value in (("req", "^0.17.2"), ("uses_default_features", True),
                             ("features", ["gtk3"]), ("optional", True)):
            graph = copy.deepcopy(self.graph)
            studio = next(p for p in graph["packages"] if p["name"] == "pensieve-studio")
            next(d for d in studio["dependencies"] if d["name"] == "rfd")[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unreviewed Studio rfd pin"):
                guard.check_graph(graph, self.lock)
        graph = copy.deepcopy(self.graph)
        ids = {p["name"]: p["id"] for p in graph["packages"]}
        nodes = {n["id"]: n for n in graph["resolve"]["nodes"]}
        nodes[ids["rfd"]]["features"].append("gtk3")
        with self.assertRaisesRegex(ValueError, "unreviewed rfd features"):
            guard.check_graph(graph, self.lock)
        nodes[ids["rfd"]]["features"].pop()
        # Exercise an external detour even when the legal training path exists.
        nodes[ids["egui"]]["deps"].append({
            "name": "alias", "pkg": ids["rfd"], "dep_kinds": [{"kind": "build", "target": "cfg(windows)"}]})
        with self.assertRaisesRegex(ValueError, "forbidden dialog path pensieve-ui -> .*egui -> rfd"):
            guard.check_graph(graph, self.lock)

    def test_disconnected_ui(self):
        graph = copy.deepcopy(self.graph)
        ids = {p["name"]: p["id"] for p in graph["packages"]}
        ui = next(n for n in graph["resolve"]["nodes"] if n["id"] == ids["egui-wgpu"])
        ui["deps"] = [dep for dep in ui["deps"] if dep["pkg"] != ids["wgpu"]]
        with self.assertRaisesRegex(ValueError, "missing edge egui-wgpu -> wgpu"):
            guard.check_graph(graph, self.lock)

    def test_feature_drift(self):
        graph = copy.deepcopy(self.graph)
        wgpu = next(p["id"] for p in graph["packages"] if p["name"] == "wgpu")
        node = next(n for n in graph["resolve"]["nodes"] if n["id"] == wgpu)
        node["features"].remove("naga-ir")
        with self.assertRaisesRegex(ValueError, "wgpu: missing features"):
            guard.check_graph(graph, self.lock)

    def test_skrifa_pin_is_symmetric_and_targetless(self):
        for field, value in (
            ("source", None),
            ("req", "^0.44.0"),
            ("uses_default_features", True),
            ("features", ["std", "variable-fonts"]),
            ("target", 'cfg(target_os = "windows")'),
        ):
            with self.subTest(field=field):
                graph = copy.deepcopy(self.graph)
                studio = next(p for p in graph["packages"] if p["name"] == "pensieve-studio")
                dependency = next(d for d in studio["dependencies"] if d["name"] == "skrifa")
                dependency[field] = value
                with self.assertRaisesRegex(ValueError, "unreviewed skrifa direct edge"):
                    guard.check_graph(graph, self.lock)



class WorkspaceTests(unittest.TestCase):
    """Resolve real Cargo declarations without the baseline's reverse edges.

    Each case is an isolated path-only workspace. Cargo must accept the input
    and its lock before the guard sees it. The normal production reverse
    edges from editor/project would otherwise mask violations as Cargo cycles.
    """
    BASE = {
        "viewport": 'pensieve-gpu = { path = "../gpu" }\npensieve-scene = { path = "../scene" }\n',
        "gpu": 'pensieve-scene = { path = "../scene" }\n',
        "scene": 'pensieve-core = { path = "../core" }\n',
        "core": "", "engine": "", "editor": "", "project": "",
        "studio": "", "ui": "", "application": "", "brush": "",
    }
    PROBE = """
import json, sys
from check_deps import check_workspace
data = json.load(sys.stdin)
try:
    print(check_workspace({p["id"]: p for p in data["packages"]},
                          {n["id"]: n for n in data["resolve"]["nodes"]}))
except ValueError as error:
    sys.exit(str(error))
"""

    def audit(self, case, changes, *expected, features=()):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "Cargo.toml").write_text(
                f'[workspace]\nresolver = "3"\nmembers = {json.dumps(list(self.BASE))}\n')
            for name, deps in self.BASE.items():
                path = root / name
                (path / "src").mkdir(parents=True)
                (path / "src/lib.rs").touch()
                (path / "Cargo.toml").write_text(
                    f'[package]\nname = "pensieve-{name}"\nversion = "0.1.0"\n'
                    f'[dependencies]\n{deps}{changes.get(name, "")}\n')
            subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=root, check=True)
            cmd = ["cargo", "metadata", "--offline", "--locked", "--format-version", "1", *features]
            raw = subprocess.check_output(cmd, cwd=root)
            data = json.loads(raw)
            if features:
                gpu = next(p["id"] for p in data["packages"] if p["name"] == "pensieve-gpu")
                node = next(n for n in data["resolve"]["nodes"] if n["id"] == gpu)
                self.assertIn("bridge", node["features"])
                self.assertTrue(any(d["name"] == "hidden" for d in node["deps"]))
            result = subprocess.run([sys.executable, "-B", "-c", self.PROBE], cwd=guard.ROOT / "tools",
                                    text=True, input=raw.decode(), capture_output=True)
            print(f"{case} cargo=0 guard={result.returncode} {result.stderr or result.stdout}", flush=True)
            self.assertEqual(result.returncode, int(bool(expected)), result.stderr)
            for token in expected:
                self.assertIn(token, result.stderr)

    def test_dev_and_mixed_kinds(self):
        dev = '[dev-dependencies]\npensieve-engine = { path = "../engine" }\n'
        self.audit("dev only", {"viewport": dev, "gpu": '[dev-dependencies]\npensieve-editor = { path = "../editor" }'})
        self.audit("dev and normal", {"viewport": 'pensieve-engine = { path = "../engine" }\n' + dev},
                   "unexpected viewport production edge pensieve-viewport -> pensieve-engine", "normal")
        self.audit("normal and dev allowed", {"viewport": '[dev-dependencies]\npensieve-gpu = { path = "../gpu" }'})

    def test_direct(self):
        editor = 'pensieve-editor = { path = "../editor" }'
        for case, section, declaration, reason in [
            ("normal", "", editor, "normal"),
            ("alias", "", 'hidden = { package = "pensieve-editor", path = "../editor" }', "alias=hidden"),
            ("target", "[target.'cfg(target_os = \"windows\")'.dependencies]\n",
             editor, 'target=cfg(target_os = "windows")'),
            ("build", "[build-dependencies]\n", editor, "build"),
        ]:
            with self.subTest(case=case):
                self.audit(case, {"viewport": section + declaration},
                           "forbidden viewport production path pensieve-viewport -> pensieve-editor", reason)

    def test_forwarded_optional(self):
        changes = {
            "viewport": '[features]\nactivate = ["pensieve-gpu/bridge"]',
            "gpu": 'hidden = { package = "pensieve-project", path = "../project", optional = true }\n'
                   '[features]\nbridge = ["dep:hidden"]',
        }
        for flags in ((), ("--features", "pensieve-viewport/activate")):
            self.audit(f"optional {flags}", changes, "pensieve-viewport -> pensieve-gpu -> pensieve-project",
                       "alias=hidden", "optional=True", features=flags)

    def test_production_cycle(self):
        graph = guard.metadata(training=False)
        members = {p["id"]: p for p in graph["packages"] if p["id"] in graph["workspace_members"]}
        core = next(p for p in members.values() if p["name"] == "pensieve-core")
        gpu = next(p for p in members.values() if p["name"] == "pensieve-gpu")
        core["dependencies"].append(next(d for d in gpu["dependencies"] if d["name"] == "pensieve-scene"))
        with self.assertRaisesRegex(ValueError, "production cycle"):
            guard.check_workspace(members)

    def test_transitive(self):
        for name in ("editor", "project", "studio", "ui", "application", "brush"):
            with self.subTest(name=name):
                changes = {"core": f'via = {{ package = "pensieve-{name}", path = "../{name}" }}'}
                if name not in {"editor", "project"}:
                    changes[name] = 'pensieve-project = { path = "../project" }'
                self.audit(f"indirect {name}", changes,
                           "forbidden viewport production",
                           f"pensieve-viewport -> pensieve-scene -> pensieve-core -> pensieve-{name}", "alias=via")


class CargoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
            shutil.copy(guard.ROOT / name, self.root)
        for name in ("apps", "crates"):
            shutil.copytree(guard.ROOT / name, self.root / name)

    def cargo(self, *args):
        cmd = ["cargo", *args, "--locked", "--offline", "--color", "never"]
        result = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)
        print("+", *cmd, "exit", result.returncode, result.stderr, flush=True)
        return result

    def test_dialog_boundaries(self):
        tools = self.root / "tools"
        tools.mkdir()
        script = shutil.copy(guard.ROOT / "tools/check_deps.py", tools)
        for name, kind, edge, reason in [
            ("ui", "dependencies", 'rfd = { version = "=0.17.2", default-features = false }',
             "forbidden dialog edge pensieve-ui -> rfd"),
            ("viewport", "dependencies",
             'hidden = { package = "rfd", version = "=0.17.2", optional = true, default-features = false }',
             "forbidden dialog edge pensieve-viewport -> rfd alias=hidden target=cfg(windows) optional=True"),
            ("gpu", "build-dependencies", 'bridge = { package = "rfd", version = "=0.17.2" }',
             "forbidden dialog edge pensieve-gpu -> rfd alias=bridge"),
            ("ui", "dev-dependencies", 'picker = { package = "rfd", version = "=0.17.2" }',
             "forbidden dialog edge pensieve-ui -> rfd alias=picker"),
            # A second path to the training-only rrfd, even if never enabled.
            ("ui", "dependencies",
             'facade = { package = "pensieve-project", path = "../pensieve-project", optional = true }',
             "forbidden dialog path pensieve-ui -> pensieve-project"),
        ]:
            with self.subTest(name=name, edge=edge):
                path = self.root / f"crates/pensieve-{name}/Cargo.toml"
                original = path.read_text()
                path.write_text(original + f"\n[target.'cfg(windows)'.{kind}]\n{edge}\n")
                subprocess.run(["cargo", "metadata", "--offline", "--format-version", "1"],
                               cwd=self.root, check=True, stdout=subprocess.DEVNULL)
                args = ["metadata", "--format-version", "1"]
                if "optional" in edge:
                    args.extend(["--features", f"pensieve-{name}/{edge.split()[0]}"])
                resolved = self.cargo(*args)
                self.assertEqual(resolved.returncode, 0, resolved.stderr)
                data = json.loads(resolved.stdout)
                owner = next(p["id"] for p in data["packages"] if p["name"] == "pensieve-" + name)
                node = next(n for n in data["resolve"]["nodes"] if n["id"] == owner)
                self.assertIn(edge.split()[0], {dep["name"] for dep in node["deps"]})
                result = subprocess.run([sys.executable, "-B", script], capture_output=True, text=True)
                print(f"{name} {kind} {edge} cargo=0 guard={result.returncode} {result.stderr}", flush=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(reason, result.stderr)
                path.write_text(original)
                shutil.copy(guard.ROOT / "Cargo.lock", self.root)

    def test_skrifa_only_studio_and_rejects_alias_target_optional_edges(self):
        tools = self.root / "tools"
        tools.mkdir(exist_ok=True)
        script = shutil.copy(guard.ROOT / "tools/check_deps.py", tools)
        for package in ("ui", "viewport"):
            path = self.root / f"crates/pensieve-{package}/Cargo.toml"
            original = path.read_text()
            for declaration in (
                'skrifa = { version = "=0.44.0", default-features = false, features = ["std"] }',
                'font_parser = { package = "skrifa", version = "=0.44.0", default-features = false, features = ["std"] }',
                'skrifa_optional = { package = "skrifa", version = "=0.44.0", optional = true, default-features = false, features = ["std"] }',
            ):
                with self.subTest(package=package, declaration=declaration):
                    path.write_text(original + f"\n[target.'cfg(windows)'.dependencies]\n{declaration}\n")
                    subprocess.run(["cargo", "metadata", "--offline", "--format-version", "1"],
                                   cwd=self.root, check=True, stdout=subprocess.DEVNULL)
                    result = subprocess.run([sys.executable, "-B", script], cwd=self.root,
                                            capture_output=True, text=True)
                    print(f"skrifa {package} {declaration} guard={result.returncode} {result.stderr}", flush=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("unreviewed skrifa direct edge", result.stderr)
                    path.write_text(original)

    def test_cli_controls(self):
        tools = self.root / "tools"
        tools.mkdir()
        script = shutil.copy(guard.ROOT / "tools/check_deps.py", tools)

        def run(case, expected):
            result = subprocess.run([sys.executable, "-B", script], capture_output=True, text=True)
            print(f"{case} exit={result.returncode} {result.stderr}", flush=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(expected, result.stderr)

        for name, old, new, reason in [
            ("Cargo.toml", 'unsafe_code = "forbid"', 'unsafe_code = "warn"', "unsafe_code must be forbidden"),
            ("crates/pensieve-core/Cargo.toml", "[lints]\nworkspace = true", "", "missing workspace lints"),
            ("Cargo.lock", guard.CRATES["egui"][1], "0" * 64, "egui: checksum drift"),
            ("Cargo.lock", "#" + guard.GIT["wgpu"][1], "#" + "0" * 40, "source/version drift"),
            ("Cargo.lock", "#" + guard.GIT["brush"][1], "#" + "0" * 40, "source/version drift"),
        ]:
            path = self.root / name
            original = path.read_text()
            path.write_text(original.replace(old, new))
            run(f"{name} {old}", reason)
            path.write_text(original)
        for family in ("wgpu", "brush"):
            repo, rev, _ = guard.GIT[family]
            source = f"git+https://github.com/{repo}?rev={rev}#{rev}"
            lock = self.root / "Cargo.lock"
            original = lock.read_text()
            lock.write_text(original.replace(source, guard.REGISTRY))
            run(f"registry substitution {family}", "source/version drift: " + guard.REGISTRY)
            lock.write_text(original)
        viewport = self.root / "crates/pensieve-viewport/Cargo.toml"
        with viewport.open("a") as out:
            out.write('\n[target.\'cfg(windows)\'.dependencies]\n'
                      'hidden = { package = "pensieve-core", path = "../pensieve-core" }\n')
        subprocess.run(["cargo", "metadata", "--offline", "--format-version", "1"], cwd=self.root,
                       check=True, stdout=subprocess.DEVNULL)
        self.assertEqual(self.cargo("metadata", "--format-version", "1").returncode, 0)
        run("CLI target alias", "unexpected viewport production edge pensieve-viewport -> pensieve-core")

    def test_missing_lock(self):
        lock = self.root / "Cargo.lock"
        lock.unlink()
        tools = self.root / "tools"
        tools.mkdir()
        script = shutil.copy(guard.ROOT / "tools/check_deps.py", tools)
        result = subprocess.run([sys.executable, script], capture_output=True, text=True)
        print("check_deps.py exit", result.returncode, result.stderr, flush=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cargo.lock", result.stderr)
        self.assertFalse(lock.exists())

    def test_stale_lock(self):
        root = self.root / "Cargo.toml"
        root.write_text(root.read_text().replace('version = "0.1.0"', 'version = "0.1.1"'))
        result = self.cargo("metadata", "--format-version", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--locked", result.stderr)

    def reject(self, code, diagnostic):
        args = ("check", "-p", "pensieve-core")
        self.assertEqual(self.cargo(*args).returncode, 0)
        with (self.root / "crates/pensieve-core/src/lib.rs").open("a") as src:
            src.write("\n" + code + "\n")
        result = self.cargo(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(diagnostic, result.stderr)

    def test_local_unsafe(self):
        self.reject("pub fn probe(p: *const u8) -> u8 { unsafe { *p } }", "usage of an `unsafe` block")

    def test_local_allow_without_unsafe(self):
        self.reject("#[allow(unsafe_code)] pub fn probe() {}", "E0453")


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
