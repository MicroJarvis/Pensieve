"""Positive and negative controls for P0-E1-S3. Never modify the real ledger or crates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import check_upstream as audit


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = audit.metadata()
        cls.lock = audit.read_toml(audit.ROOT / "Cargo.lock")["package"]
        audit.check_api(audit.check_boundary(cls.graph, cls.lock))

    def test_hidden_brush_declaration(self):
        graph = copy.deepcopy(self.graph)
        core = next(p for p in graph["packages"] if p["name"] == "pensieve-core")
        core["dependencies"].append({
            "name": "brush-render", "rename": "hidden", "source": None,
            "kind": "build", "target": "cfg(windows)", "optional": True,
        })
        with self.assertRaisesRegex(ValueError, "pensieve-core: direct Brush"):
            audit.check_boundary(graph, self.lock)

    def test_hidden_resolved_edge(self):
        graph = copy.deepcopy(self.graph)
        ids = {p["name"]: p["id"] for p in graph["packages"]}
        core = next(n for n in graph["resolve"]["nodes"] if n["id"] == ids["pensieve-core"])
        core["deps"].append({"name": "hidden", "pkg": ids["brush-cube"]})
        with self.assertRaisesRegex(ValueError, "direct Brush consumers.*pensieve-core"):
            audit.check_boundary(graph, self.lock)

    def test_renamed_packages_and_indirect_facade(self):
        for name in ("burn", "cubecl", "pensieve-brush"):
            graph = copy.deepcopy(self.graph)
            engine = next(p for p in graph["packages"] if p["name"] == "pensieve-engine")
            engine["dependencies"].append({
                "name": name, "rename": "hidden", "source": None, "kind": None, "target": None,
            })
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "dependency-free.*" + name):
                audit.check_boundary(graph, self.lock)

    def test_aliases_and_reexports(self):
        cases = {
            "burn": "use burn::tensor::Tensor as T; pub type Payload<B> = Option<T<B, 2>>;",
            "cubecl": "extern crate cubecl as compute; pub use compute::Device as D;",
            "brush_render": "mod detail { pub use brush_render::camera::*; } pub use detail::*;",
            "brush_cube": "pub trait Port { fn device(&self) -> brush_cube::MainDevice; }",
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lib.rs"
            source.write_text("mod domain { pub struct Frame; } pub use domain::Frame as Image;")
            audit.check_api(source)
            for name, code in cases.items():
                source.write_text(code)
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, r"error\[E04(33|63)\]") as error:
                        audit.check_api(source)
                    self.assertIn(f"`{name}`", str(error.exception))
                    print(error.exception, flush=True)


def sample_ledger():
    ledger = audit.read_toml(audit.LEDGER)
    ledger["patches"] = []
    previous = ledger["base"]
    for digit, scope, status in [
        ("1", "gpu-device-resource-interop", "merged"),
        ("2", "full-training-state-exact-resume", "submitted"),
        ("3", "editing-picking-visibility-aux-outputs", "pending"),
    ]:
        patch = dict(commit=digit * 40, rollback=previous, scope=scope, status=status,
                     summary=f"synthetic {scope} change")
        if status == "merged":
            patch["upstream_commit"] = "4" * 40
        ledger["patches"].append(patch)
        previous = patch["commit"]
    ledger["head"] = previous
    return ledger


class LedgerTests(unittest.TestCase):
    def test_all_three_scopes(self):
        audit.check_ledger(sample_ledger())

    def test_reject_outside_scope_at_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            for scope in ("remove-lpips-weights", "product-ui", "gpu-device-resource-interop-extra"):
                fixture = sample_ledger()
                fixture["patches"][1]["scope"] = scope
                patches = fixture.pop("patches")
                with path.open("w") as output:
                    for table in [fixture, *patches]:
                        if table is not fixture:
                            print("[[patches]]", file=output)
                        for key, value in table.items():
                            print(f"{key} = {json.dumps(value)}", file=output)
                cmd = [sys.executable, "-B", audit.__file__, "--ledger", str(path)]
                result = subprocess.run(cmd, text=True, capture_output=True)
                print("+", *cmd, "exit", result.returncode, result.stderr, flush=True)
                with self.subTest(scope=scope):
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("patch 2", result.stderr)
                    self.assertIn(f"out-of-scope patch '{scope}'", result.stderr)

    def test_ledger_integrity(self):
        for field, bad, reason in [
            ("base", "a" * 40, "baseline"),
            ("rollback", "b" * 40, "rollback"),
            ("head", "c" * 40, "head"),
        ]:
            ledger = sample_ledger()
            ledger[field] = bad
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                audit.check_ledger(ledger)
        for field, bad, reason in [
            ("commit", "short", "invalid commit"),
            ("rollback", "a" * 40, "rollback chain"),
            ("upstream_commit", "short", "invalid upstream_commit"),
            ("scope", ["product-ui"], "out-of-scope"),
            ("status", "unknown", "invalid upstream status"),
            ("extra", "other", "expected fields"),
        ]:
            ledger = sample_ledger()
            ledger["patches"][0][field] = bad
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                audit.check_ledger(ledger)


if __name__ == "__main__":
    unittest.main(verbosity=2)
