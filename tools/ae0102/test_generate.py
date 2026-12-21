import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate import (
    REVIEWED, canonical_runtime_config, checked_commit, compare_runtime_fields,
    json_safe, main, resolve_runtime_config, sha256_file, validate_first_step, validate_staging,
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

    def test_default_path_gate_preserves_first_difference_and_blocks_gpu(self):
        # The historical R6 schema remains covered as quarantined evidence.
        state = json.loads(subprocess.check_output([
            "git", "show", "dc4bc93824563f42e5eb1187788578148d073bcd:fixtures/ae0102/state-summary.json",
        ], cwd=WORKSPACE))
        default = state["default_path"]
        self.assertEqual(default["status"], "blocked")
        self.assertFalse(default["same_frame"])
        self.assertEqual(default["cpp_observation"]["seed_source"], "steady_clock")
        self.assertEqual(default["rust_observation"]["seed_source"], "CLOCK_MONOTONIC")
        self.assertEqual(default["first_difference"]["cpp"]["first_frame_name"], "000046.jpg")
        self.assertEqual(default["first_difference"]["rust"]["first_frame_name"], "000039.jpg")
        self.assertEqual(default["first_difference"]["gpu_gate"], "blocked")



    def test_r7_default_path_aligns_seed_frame_and_rgb(self):
        state = json.loads((WORKSPACE / "fixtures/ae0102/state-summary.json").read_text())
        default = state["default_path"]
        self.assertEqual(default["status"], "pass")
        self.assertTrue(default["same_frame"])
        self.assertTrue(default["same_rgb"])
        self.assertEqual(default["producers"]["cpp"]["resolved_seed"], 42)
        self.assertEqual(default["producers"]["rust"]["resolved_seed"], 42)
        self.assertEqual(default["sampler"]["cpp_delivered"]["name"], "000240.jpg")
        self.assertEqual(default["sampler"]["rust_delivered"]["name"], "000240.jpg")
        self.assertIsNone(default["first_difference"])
        self.assertEqual(default["rgb8"]["different"], 0)
        self.assertEqual(default["rgb8"]["historical"]["first_difference"]["byte_offset"], 1)
        self.assertEqual(default["rgb8"]["historical"]["first_difference"]["cpp"], 121)
        self.assertEqual(default["rgb8"]["historical"]["first_difference"]["rust"], 122)
        evidence = json.loads((WORKSPACE / "fixtures/ae0102/recomputation-evidence.json").read_text())
        self.assertEqual(evidence["result"], "blocked")
        self.assertEqual(evidence["default_path"]["gpu_count"], 0)

@unittest.skip("legacy generate.py archive replay superseded by tools/ae0102/regress-r7.sh")
class OfflineRegenerationTests(unittest.TestCase):
    def test_reindexed_bundles_fail_before_rename_and_at_external_consumer(self):
        # Use the real focused entry point, even in diagnostic mode. A strict
        # rejection because the step is blocked would mask validation holes.
        build = subprocess.run([
            "cargo", "test", "--offline", "--locked", "--release", "-p", "spirula-io",
            "--test", "ae0102_reference", "--no-run", "--message-format=json",
        ], check=True, cwd=WORKSPACE, capture_output=True, text=True)
        binary, = [row["executable"] for row in map(json.loads, build.stdout.splitlines())
                   if row.get("executable") and row["target"]["name"] == "ae0102_reference"]
        source = WORKSPACE / "fixtures/ae0102"
        originals = Path(os.environ.get("AE0102_ORIGINALS", WORKSPACE / "target/ae0102-r5/originals"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "ae0102"
            shutil.copytree(source, bundle)
            state = bundle / "state-summary.json"
            index = bundle / "recomputation-evidence.json"
            previous = index.read_bytes()

            def consume(diagnostic=True, archive=originals):
                env = dict(os.environ, SPIRULA_FIXTURES=temp, AE0102_ORIGINALS=str(archive),
                           AE0102_DIAGNOSTIC_ONLY="1" if diagnostic else "0")
                return subprocess.run([binary], cwd=WORKSPACE, env=env, text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

            def stage(_args, staging):
                shutil.copytree(bundle, staging, dirs_exist_ok=True)

            def reject():
                destination = root / "retry"
                argv = ["generate.py", "--diagnostic-only", "--out", str(destination)]
                for name in ("dataset", "reference", "workspace", "cpp-binary", "rust-binary",
                             "step-run", "cpp-export", "rust-export", "cpp-export-command", "rust-export-command"):
                    argv.extend([f"--{name}", "unused"])
                with patch.object(sys, "argv", argv), patch("generate.generate", stage), \
                        self.assertRaisesRegex(SystemExit, "untrusted R5 index"):
                    main()
                self.assertFalse(destination.exists())
                self.assertFalse(list(root.glob(".ae0102-*")))
                result = consume()
                self.assertEqual(result.returncode, 101, result.stdout)
                self.assertIn("ae0102_host_receipt_and_delivery_boundary ... FAILED", result.stdout)

            self.assertEqual(consume().returncode, 0)
            self.assertIn("paired S0/S1 unavailable", consume(False).stdout)
            with self.assertRaisesRegex(SystemExit, "paired S0/S1 unavailable"):
                validate_staging(bundle, False)
            for field, replacement in [
                ("initial_model", None), ("camera_projection", None), ("step_1/event_sha256", None),
                ("step_1/event_sha256", "0" * 64), ("step_1/frame_index", 149),
                ("observations/cpp", None), ("observations/rust/commit", "0" * 40),
                ("initial_model/fields/means/rust/sha256", "f" * 64),
                ("camera_projection/0/rust_uvz/0", 0), ("camera_projection/0/rust_visible", False),
                ("sampler/cpp_delivered/name", "000240.jpg"), ("paired_step/status", "pass"),
                ("paired_step/missing", []), ("checks", []), ("old_generation", None),
            ]:
                with self.subTest(field=field, replacement=replacement):
                    payload = json.loads((source / state.name).read_bytes())
                    evidence = json.loads(previous)
                    if field == "checks":
                        evidence["checks"] = []
                    elif field == "old_generation":
                        state.write_bytes(subprocess.check_output([
                            "git", "show", f'{payload["receipt"]["rust"]["commit"]}:fixtures/ae0102/{state.name}',
                        ], cwd=WORKSPACE))
                    else:
                        parent = payload
                        *path, key = [int(k) if k.isnumeric() else k for k in field.split("/")]
                        for part in path:
                            parent = parent[part]
                        if replacement is None:
                            del parent[key]
                        else:
                            parent[key] = replacement
                        state.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                    evidence["artifacts_sha256"] = {p.name: sha256_file(p) for p in sorted(bundle.iterdir()) if p != index}
                    index.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
                    reject()
                    shutil.copyfile(source / state.name, state)
                    index.write_bytes(previous)
            # Preserve byte length and splat count while changing one real row.
            altered = root / "originals"
            shutil.copytree(originals, altered)
            with (altered / "rust.bin").open("r+b") as raw:
                raw.seek(8)
                byte = raw.read(1)[0]
                raw.seek(8)
                raw.write(bytes([byte ^ 1]))
            self.assertIn("untrusted original rust.bin", consume(archive=altered).stdout)
            self.assertEqual(consume().returncode, 0)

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
            "--default-cpp-sampler": WORKSPACE / "target/ae0102-r6-default-2/cpp/cpp-sampler.json",
            "--default-cpp-rgb": WORKSPACE / "target/ae0102-r6-default-2/cpp/cpp.rgb",
            "--default-cpp-binary": WORKSPACE / "target/ae0102-r6-default-build-1797819285/sampler-cpp",
            "--default-rust-sampler": WORKSPACE / "target/ae0102-r6-default-2/rust/rust-sampler.json",
            "--default-rust-rgb": WORKSPACE / "target/ae0102-r6-default-2/rust/rust.rgb",
            "--default-rust-binary": WORKSPACE / "target/ae0102-r6-default-build-1797819285/sampler-rust",
        }

        def run(out, changes, error=None, diagnostic=True):
            command = [sys.executable, "-B", str(WORKSPACE / "tools/ae0102/generate.py"),
                       "--out", str(out)]
            if diagnostic:
                command.append("--diagnostic-only")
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
            run(fresh, {}, "paired S0/S1 unavailable", diagnostic=False)
            self.assertFalse(fresh.exists())
            archive_copy = Path(temp) / "originals"
            shutil.copytree(os.environ.get("AE0102_ORIGINALS", WORKSPACE / "target/ae0102-r5/originals"),
                            archive_copy)
            with patch.dict(os.environ, AE0102_ORIGINALS=str(archive_copy)):
                with (archive_copy / "rust.bin").open("r+b") as raw:
                    raw.seek(8)
                    byte = raw.read(1)[0]
                    raw.seek(8)
                    raw.write(bytes([byte ^ 1]))
                run(out, {}, "SHA-256 mismatch")
                self.assertEqual(hashes(out), expected)
                (archive_copy / "cpp.bin").unlink()
                run(fresh, {}, "cpp.bin")
                self.assertFalse(fresh.exists())
            with patch.dict(os.environ, AE0102_ORIGINALS=temp):
                run(fresh, {}, "000150.jpg")
                self.assertFalse(fresh.exists())
                run(out, {}, "000150.jpg")
                self.assertEqual(hashes(out), expected)
            run(fresh, {"--step-run": temp}, "train.stdout")
            self.assertFalse(fresh.exists())
            (Path(temp) / "train.stdout").write_bytes(b'{}')
            run(out, {"--step-run": temp}, "SHA-256 mismatch")
            self.assertEqual(hashes(out), expected)
            run(fresh, {})
            self.assertEqual(hashes(fresh), expected)
            self.assertFalse(list(Path(temp).glob(".ae0102-*")))


if __name__ == "__main__":
    unittest.main()
