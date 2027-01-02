"""S4 controls. Change only temporary copies, never the workspace or upstream."""
import mmap
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import check_admission as gate


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.policy = gate.read_toml(gate.POLICY)

    def check(self):
        gate.check_policy(self.policy, "mock-11", "internal")

    def test_reviewed_sample_and_lock(self):
        self.check()
        lock = gate.read_toml(gate.ROOT / "Cargo.lock")
        gate.check_lock_names(lock["package"])

    def test_scoped_training_cannot_expand(self):
        gate.check_policy(self.policy, "synthetic-97", "internal-training")
        for purpose, sample in [("internal", "synthetic-97"), ("internal-training", "mock-11"),
                                ("internal-training", "garden.ply"), ("training", "synthetic-97")]:
            with self.subTest(purpose=purpose, sample=sample), self.assertRaises(ValueError):
                gate.check_policy(self.policy, sample, purpose)
        for key, value in [("scope", "training"), ("decision", "self"), ("bundle", True),
                           ("upstream_grant", True), ("load_weights", True), ("sha256", "0" * 64),
                           ("feature", "default"), ("sample", "garden"), ("brush", list(gate.BRUSH))]:
            policy = self.policy | {"validation": self.policy["validation"] | {key: value}}
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.check_policy(policy, "synthetic-97", "internal-training")

    def test_local_replay_only(self):
        gate.check_policy(self.policy, "synthetic-128", "internal-training")
        for purpose in ("internal", "bundle", "training"):
            with self.assertRaises(ValueError):
                gate.check_policy(self.policy, "synthetic-128", purpose)
        steps = self.policy["validation"]["steps"]
        for field, value in (("sha256", ""), ("sample", "garden"), ("source", "other"), ("bundle", True)):
            validation = self.policy["validation"] | {"steps": steps | {field: value}}
            with self.assertRaisesRegex(ValueError, "unreviewed training steps"):
                gate.check_policy(self.policy | {"validation": validation}, "synthetic-128", "internal-training")
        gate.check_policy(self.policy, "synthetic-105", "internal-training")
        for purpose in ("internal", "bundle", "training"):
            with self.assertRaises(ValueError):
                gate.check_policy(self.policy, "synthetic-105", purpose)
        for fixture in self.policy["validation"]["fixtures"]:
            changed = self.policy["validation"]["fixtures"] | {fixture: "0" * 64}
            validation = self.policy["validation"] | {"fixtures": changed}
            with self.assertRaisesRegex(ValueError, "unreviewed synthetic fixtures"):
                gate.check_policy(self.policy | {"validation": validation}, "synthetic-105", "internal-training")
        replay = self.policy["validation"]["replay"]
        for field, value in (("sha256", ""), ("sample", "garden"), ("source", "other"), ("bundle", True)):
            validation = self.policy["validation"] | {"replay": replay | {field: value}}
            with self.assertRaisesRegex(ValueError, "unreviewed replay"):
                gate.check_policy(self.policy | {"validation": validation}, "synthetic-105", "internal-training")

    def test_training_and_default_graphs_are_disjoint_in_scope(self):
        gate.check_names(gate.BRUSH)
        for name in ("brush-loss", "brush-serde", "brush-async", "brush-serde-macros", "brush-dataset"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Brush package set changed"):
                gate.check_names(gate.BRUSH ^ {name})
        gate.check_names(gate.TRAIN_BRUSH, training=True)
        with self.assertRaisesRegex(ValueError, "weight dependency"):
            gate.check_names(gate.TRAIN_BRUSH)
        for names in (gate.BRUSH, gate.TRAIN_BRUSH - {"lpips"}, gate.TRAIN_BRUSH | {"lpips-convert"}):
            with self.assertRaises(ValueError):
                gate.check_names(names, training=True)

    def test_internal_only(self):
        for purpose in ("bundle", "train", "unknown"):
            with self.subTest(purpose=purpose), self.assertRaisesRegex(ValueError, "denied"):
                gate.check_policy(self.policy, "mock-11", purpose)
        self.policy["sample"]["bundle"] = True
        with self.assertRaisesRegex(ValueError, "sample requires"):
            self.check()

    def test_target_and_scope(self):
        for field, value in [("target", "wasm32-unknown-unknown"), ("units", {"release": ""}),
                             ("brush", [*gate.BRUSH, "brush-train"])]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unreviewed"):
                gate.check_policy(self.policy | {field: value}, "mock-11", "internal")

    def test_exclusions_cannot_self_approve(self):
        for name, item in self.policy["excluded"].items():
            for purpose in ("internal", "bundle"):
                item[purpose] = True
                with self.subTest(name=name, purpose=purpose), self.assertRaisesRegex(ValueError, name):
                    self.check()
                item[purpose] = False

    def test_missing_or_changed_evidence(self):
        for field, value in [("basis", ""), ("basis", "public"), ("source", "garden.ply"),
                             ("sha256", "0" * 64), ("internal", "train")]:
            fixture = self.policy["sample"] | {field: value}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "sample"):
                gate.check_policy(self.policy | {"sample": fixture}, "mock-11", "internal")
        with self.assertRaisesRegex(ValueError, "license evidence"):
            list(gate.licenses([dict(name="fixture", source="git", license=None, license_file=None)]))

    def test_compiled_identity_not_alias(self):
        for name in gate.FORBIDDEN:
            artifact = dict(reason="compiler-artifact", package_id="id", features=[],
                            target=dict(name="renamed", kind=["lib"]), profile=dict(test=True),
                            filenames=["renamed.rlib"], executable=None)
            packages = {"id": dict(name=name, version="1.0.0")}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "weight dependency.*" + name):
                gate.compiled_units([artifact], packages)

    def test_reference_payload_detection(self):
        brush = next(p for p in gate.metadata()["packages"] if p["name"] == "brush-render")
        reference = Path(brush["manifest_path"]).parents[2] / gate.WEIGHT
        with self.assertRaisesRegex(ValueError, "invalid LPIPS"):
            gate.verify_payload(b"truncated")
        # Scan the original in place. Never write the reference into a fixture.
        with reference.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            with self.assertRaisesRegex(ValueError, "embedded LPIPS"):
                gate.check_artifact(reference, gate.verify_payload(raw))
            print(f"detected original {len(raw)} bytes {gate.digest(raw)}", flush=True)
        payload = b"synthetic unaligned marker"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anonymous.bin"
            path.write_bytes(b"no embedded weights")
            gate.check_artifact(path, payload)
            path.write_bytes(b"prefix" + payload + b"suffix")
            with self.assertRaisesRegex(ValueError, "embedded LPIPS"):
                gate.check_artifact(path, payload)

    def test_missing_test_executable(self):
        artifact = dict(reason="compiler-artifact", package_id="id", features=[],
                        target=dict(name="substitution", kind=["test"]), profile=dict(test=True),
                        filenames=["fixture.rmeta"], executable=None)
        packages = {"id": dict(name="pensieve-brush", version="0.1.0")}
        with self.assertRaisesRegex(ValueError, "missing test executable"):
            gate.compiled_units([artifact], packages, require_executables=True)

    def test_cli_preflight_fails_before_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("apps", "crates", "tests", "benchmarks", "tools", "docs"):
                shutil.copytree(gate.ROOT / folder, root / folder)
            for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
                shutil.copy(gate.ROOT / name, root / name)

            def denied(reason, *args):
                cmd = [sys.executable, "-B", "tools/check_admission.py", *args]
                result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
                print(*cmd, f"exit={result.returncode}", result.stderr.strip(), flush=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(reason, result.stderr)
                self.assertNotIn("+ cargo", result.stdout)

            denied("not cleared", "--sample", "garden.ply")
            denied("denied", "--purpose", "bundle")
            source = gate.POLICY.read_text()
            policy = root / "docs/build-admission.toml"
            policy.write_text(source.replace('basis = "project-inline-integers"', ""))
            denied("sample requires local provenance")
            policy.write_text(source)
            extra = root / "tests/datasets/unknown"
            extra.write_bytes(b"unreviewed fixture")
            denied("unreviewed workspace inputs or samples")
            extra.unlink()
            for name in sorted(gate.FORBIDDEN):
                with self.subTest(name=name):
                    (root / "Cargo.lock").write_text((gate.ROOT / "Cargo.lock").read_text()
                                                    + f'\n[[package]]\nname = "{name}"\nversion = "1.0.0"\n')
                    denied("weight dependency: ['" + name + "']")


if __name__ == "__main__":
    unittest.main(verbosity=2)
