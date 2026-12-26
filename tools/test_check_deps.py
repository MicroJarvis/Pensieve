"""Negative controls for tools/check_deps.py. Never edit the developer's checkout."""
import copy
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
        for name in ("egui", "winit"):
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
                                               ("pensieve-brush", "brush-loss", False),
                                               ("pensieve-brush", "burn", False),
                                               ("brush-train", "lpips", True)]:
            graph = copy.deepcopy(self.graph)
            owner = next(p for p in graph["packages"] if p["name"] == package)
            next(d for d in owner["dependencies"] if d["name"] == dependency)["optional"] = optional
            with self.assertRaisesRegex(ValueError, "guard missing|mandatory lpips"):
                guard.check_graph(graph, self.lock)
        graph = copy.deepcopy(self.graph)
        adapter = next(p for p in graph["packages"] if p["name"] == "pensieve-brush")
        adapter["features"]["default"] = ["internal-training"]
        with self.assertRaisesRegex(ValueError, "explicitly enabled"):
            guard.check_graph(graph, self.lock)

    def test_renamed_brush_dependency(self):
        graph = copy.deepcopy(self.graph)
        core = next(p for p in graph["packages"] if p["name"] == "pensieve-core")
        core["dependencies"].append({"name": "brush-render", "rename": "hidden", "source": None})
        with self.assertRaisesRegex(ValueError, "direct Brush"):
            guard.check_graph(graph, self.lock)

    def test_ply_reader_must_be_a_normal_adapter_dependency(self):
        for training in (False, True):
            graph = guard.metadata(training=training)
            ids = {p["name"]: p["id"] for p in graph["packages"]}
            node = next(n for n in graph["resolve"]["nodes"] if n["id"] == ids["pensieve-brush"])
            reader = next(dep for dep in node["deps"] if dep["pkg"] == ids["brush-serde"])
            reader["dep_kinds"] = [{"kind": "dev", "target": None}]
            with self.assertRaisesRegex(ValueError, "missing edge pensieve-brush -> brush-serde"):
                guard.check_graph(graph, self.lock, training=training)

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
    unittest.main(verbosity=2)
