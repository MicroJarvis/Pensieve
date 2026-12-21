import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate import (
    REVIEWED, canonical_runtime_config, checked_commit, compare_runtime_fields,
    json_safe, resolve_runtime_config, sha256_file, validate_first_step,
)

WORKSPACE = Path(__file__).resolve().parents[2]


class GenerateRuntimeComparisonTests(unittest.TestCase):
    def test_runtime_exports_are_independent_and_typed(self):
        fields = [
            {
                "field": "count",
                "default_source": {"json": "0"},
                "runtime_provenance": {
                    "cpp": {"consumer": "cpp"},
                    "rust": {"consumer": "rust"},
                },
            },
            {
                "field": "name",
                "default_source": {"json": '"default"'},
                "runtime_provenance": {
                    "cpp": {"consumer": "cpp"},
                    "rust": {"consumer": "rust"},
                },
            },
        ]
        cpp, cpp_extra = canonical_runtime_config(
            {"count": 1, "name": "cpp", "preset": "3dgs"}, {"count", "name"}, "cpp"
        )
        rust, rust_extra = canonical_runtime_config(
            {"count": 2, "name": "rust", "schema_version": 1}, {"count", "name"}, "rust"
        )
        self.assertEqual(cpp_extra, ["preset"])
        self.assertEqual(rust_extra, ["schema_version"])
        self.assertNotEqual(cpp, rust)
        comparison, summary = compare_runtime_fields(
            fields, cpp, rust, {"count": 0, "name": "default"}, "a" * 40
        )
        self.assertEqual(summary["fields"], 2)
        self.assertEqual(summary["missing_fields"], 0)
        self.assertEqual(summary["numeric_differences"], 1)
        self.assertEqual(comparison[0]["cpp_value"], 1)
        self.assertEqual(comparison[0]["rust_value"], 2)
        self.assertEqual(comparison[0]["reference_head"], "a" * 40)

    def test_nonfinite_runtime_values_have_valid_fixture_encoding(self):
        self.assertEqual(json_safe(float("inf")), "Infinity")
        self.assertEqual(json_safe(float("-inf")), "-Infinity")
        self.assertEqual(json_safe(float("nan")), "NaN")

    def test_checked_fixture_has_no_unresolved_runtime_differences(self):
        fixture = Path(__file__).parents[2] / "fixtures/ae0102/effective-config-comparison.json"
        comparison = json.loads(fixture.read_text())
        summary = comparison["summary"]
        self.assertEqual(summary["fields"], 251)
        self.assertEqual(summary["missing_fields"], 0)
        self.assertEqual(summary["type_mismatches"], 0)
        self.assertEqual(summary["value_differences"], 0)
        self.assertEqual(summary["semantic_differences"], 0)
        self.assertEqual(summary["raw_type_mismatches"], 7)
        self.assertEqual(summary["raw_value_differences"], 10)

    def test_preprocessing_requires_canonical_raw_values(self):
        values = json.loads((WORKSPACE / "fixtures/ae0102/effective-config-rust.json").read_text())
        defaults = {"warp_spherical_to_pinhole": True, "exif_orientation": "orient"}
        resolved, _ = resolve_runtime_config(values, "rust", WORKSPACE, {}, defaults)
        for key, expected in defaults.items():
            self.assertEqual(resolved[key], expected)
        for name, variants in [
            ("warp_spherical_to_pinhole", ["invalid", 0, None, True]),
            ("exif_orientation", ["apply", "orient", None, False]),
            ("output_dir_name", [True, "other"]),
            ("data", ["other", False]),
        ]:
            for raw in variants:
                with self.subTest(name=name, raw=raw), self.assertRaisesRegex(SystemExit, name):
                    resolve_runtime_config({**values, name: raw}, "rust", WORKSPACE, {}, defaults)

    def test_step_one_requires_typed_event_and_count(self):
        first = {"event": "StepCommitted", "step_index": 1, "splats": 136029}
        validate_first_step(first, 136029)
        for change in [{"event": "Started"}, {"step_index": 0}, {"step_index": True},
                       {"splats": 136028}, {"splats": 136029.0}]:
            with self.subTest(change=change), self.assertRaises(SystemExit):
                validate_first_step({**first, **change}, 136029)


@unittest.skipUnless(os.environ.get("AE0102_C16"), "requires archived CPU replay inputs")
class OfflineRegenerationTests(unittest.TestCase):
    def test_rebuild_and_failed_retries(self):
        archive = Path(os.environ["AE0102_C16"])
        capture = archive / "identity"
        launch = json.loads((capture / "launch.json").read_bytes())
        options = {
            "--dataset": archive / "truck", "--workspace": WORKSPACE,
            "--reference": os.environ["AE0102_REFERENCE"], "--step-run": os.environ["AE0102_STEP_RUN"],
            "--cpp-binary": archive / "release/spirula", "--rust-binary": WORKSPACE / "target/release/spirula",
            "--cpp-export": capture / "cpp/config.json", "--rust-export": capture / "report.txt",
            "--cpp-export-command": shlex.join(launch["cpp"]), "--rust-export-command": shlex.join(launch["rust"]),
        }

        def run(out, changes, error=None):
            command = [sys.executable, "-B", str(WORKSPACE / "tools/ae0102/generate.py"), "--out", str(out)]
            for option, value in {**options, **changes}.items():
                command.extend([option, str(value)])
            result = subprocess.run(command, capture_output=True, text=True)
            if error is None:
                self.assertEqual(result.returncode, 0, result.stderr)
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)

        def hashes(root):
            return {path.name: sha256_file(path) for path in root.iterdir()}

        with self.assertRaisesRegex(SystemExit, "tree mismatch"):
            checked_commit(WORKSPACE, REVIEWED, "0" * 40)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "ae0102"
            run(out, {})
            expected = hashes(WORKSPACE / "fixtures/ae0102")
            self.assertEqual(hashes(out), expected)
            original = options["--rust-export"].read_bytes().splitlines(keepends=True)
            altered = Path(temp) / "report.txt"
            for name, value, error in [
                ("warp_spherical_to_pinhole", "invalid", "canonical warp"),
                ("exif_orientation", "apply", "canonical exif"),
                ("apply_loss_for_mask", True, "unresolved effective-config"),
                ("apply_loss_for_mask", False, "Rust raw export SHA-256 mismatch"),
            ]:
                with self.subTest(name=name):
                    row = json.loads(original[0])
                    row[name] = value
                    altered.write_bytes((json.dumps(row) + "\n").encode() + b"".join(original[1:]))
                    run(out, {"--rust-export": altered}, error)
                    self.assertEqual(hashes(out), expected)
            for side, flag in [("rust", "--dataset"), ("cpp", "--data")]:
                command = launch[side].copy()
                command[command.index(flag) + 1] = temp
                run(out, {f"--{side}-export-command": shlex.join(command)}, "conflicts")
                duplicate = [*launch[side], flag, temp]
                run(out, {f"--{side}-export-command": shlex.join(duplicate)}, "exactly one")
                del command[command.index(flag):command.index(flag) + 2]
                run(out, {f"--{side}-export-command": shlex.join(command)}, "exactly one")
                wrong_binary = Path(temp) / side
                with wrong_binary.open("wb") as binary:
                    binary.truncate(options[f"--{side}-binary"].stat().st_size)
                run(out, {f"--{side}-binary": wrong_binary}, "build receipt")
            wrong_seed = launch["rust"].copy()
            wrong_seed[wrong_seed.index("--seed") + 1] = "43"
            run(out, {"--rust-export-command": shlex.join(wrong_seed)}, "recorded launch")
            run(out, {"--reference": WORKSPACE}, "reference HEAD mismatch")
            run(out, {}, "existing output preserved")
            fresh = Path(temp) / "fresh"
            run(fresh, {"--step-run": temp}, "train.stdout")
            self.assertFalse(fresh.exists())
            (Path(temp) / "train.stdout").write_bytes(b'{}')
            run(out, {"--step-run": temp}, "SHA-256 mismatch")
            self.assertEqual(hashes(out), expected)
            self.assertFalse(list(Path(temp).glob(".ae0102-*")))


if __name__ == "__main__":
    unittest.main()
