#!/usr/bin/env python3
"""Exercise #120 through the actual CLI gates and the #118 Rust importer."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import check_pose_tools as gate
from check_deps import ROOT, read_toml


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.policy = read_toml(ROOT / "docs/build-admission.toml")
        self.rows = gate.check_review(self.policy)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, *args, reason=None, script=gate.__file__):
        result = subprocess.run([sys.executable, "-B", script, *args], cwd=self.root,
                                capture_output=True, text=True)
        print(*args, f"exit={result.returncode}", result.stderr.strip() or result.stdout.strip(),
              flush=True)
        self.assertEqual(result.returncode, 1 if reason else 0)
        self.assertNotIn("Traceback", result.stderr)
        if reason:
            self.assertIn(reason, result.stderr)
            self.assertEqual(result.stdout, "")
        return result.stdout

    def test_inventory_and_real_import(self):
        self.assertIn("15 reviewed entries", self.cli())
        for name, scope in (("Pensieve", "synthetic-v1"), ("image", "internal-raster")):
            self.assertIn(scope, self.cli("--component", name, "--action", "format"))
        cmd = ["cargo", "test", "--locked", "--offline", "-p", "pensieve-reconstruction",
               "admission", "--", "--nocapture"]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(*cmd, run.stdout, run.stderr, flush=True)
        self.assertEqual(run.returncode, 0)
        for case in ("admission_imports_reviewed_multicamera_result_with_all_solvers_disabled",
                     "admission_denies_before_discovery_launch_download_or_packaging",
                     "incomplete_or_self_approved_review_fails_closed"):
            self.assertIn(f"::{case} ... ok", run.stdout)

    def test_no_side_effects(self):
        manual = self.root / "manual tool"
        manual.write_text("#!/bin/sh\ntouch invoked\n")
        manual.chmod(0o700)
        with patch("subprocess.Popen") as launch, patch("socket.socket.connect") as connect, \
                patch.object(zipfile, "ZipFile") as archive, patch("shutil.copyfile") as stage:
            for name in sorted(gate.COMPONENTS):
                for action, path, reason in [
                    ("invoke", None, "no invocation grant"),
                    ("invoke", manual, "no invocation grant"),
                    ("bundle", None, "no redistribution grant"),
                    ("download", None, "no redistribution grant"),
                ]:
                    with self.subTest(name=name, action=action, path=path):
                        with self.assertRaisesRegex(ValueError, reason):
                            gate.authorize(self.rows, name, action, path)
            for spy in (launch, connect, archive, stage):
                spy.assert_not_called()
        print("15 components: process=0 network=0 archives=0 copies=0")
        for action, args, reason in [
            ("invoke", [], "no invocation grant (discovery)"),
            ("invoke", ["--path", manual], "no invocation grant (manual path)"),
            ("format", [], "no format grant"),
            ("bundle", [], "no redistribution grant"),
            ("download", [], "no redistribution grant"),
        ]:
            for component in ("COLMAP", "FFmpeg", "LoopMap"):
                self.cli("--component", component, "--action", action, *args, reason=reason)
        self.assertEqual(list(self.root.iterdir()), [manual])

    def test_mutations(self):
        for action in sorted(gate.ACTIONS):
            with self.assertRaises(ValueError):
                gate.research_review(action, bytes(32))
        file = self.root / "candidate.json"

        def reject(change, reason):
            entries = json.loads(gate.LEDGER.read_bytes())
            change(entries)
            file.write_text(json.dumps(entries))
            before = file.read_bytes()
            self.cli("--ledger", file, reason=reason)
            self.assertEqual(file.read_bytes(), before)

        for name in sorted(gate.LIBRARIES):
            self.assertEqual(gate.authorize(self.rows, name, "format"), "internal-raster")
            def downgrade(rows):
                entry = next(row for row in rows if row["component"] == name)
                entry["actions"]["format"] = "internal-headers"

            reject(downgrade, f"{name}.format: no verified grant")
        reject(lambda rows: rows.pop(2), "missing entries: ['LoopMap']")
        for action in ("invoke", "format"):
            reject(lambda rows: rows[2]["actions"].update({action: "approved"}),
                   f"LoopMap.{action}: no verified grant")
        reject(lambda rows: rows.append(rows[0]), "duplicate component COLMAP")
        reject(lambda rows: rows[0]["actions"].pop("invoke"), "incomplete action register")
        for field in ("version", "inputs", "runtime", "license", "evidence", "pending",
                      "reviewed", "reviewer"):
            reject(lambda rows: rows[0].pop(field), f"COLMAP: missing {field}")
        for action in sorted(gate.ACTIONS):
            reject(lambda rows: rows[0]["actions"].update({action: "approved"}),
                   f"COLMAP.{action}: no verified grant")
        reject(lambda rows: rows[0].update(evidence="https://example.invalid"),
               "unreviewed pose tool evidence")
        file.write_bytes(gate.LEDGER.read_bytes().replace(b'"invoke":', b'"invoke":"approved","invoke":', 1))
        self.cli("--ledger", file, reason="duplicate field invoke")
        file.write_bytes(gate.LEDGER.read_bytes().replace(b'"source":', b'"source":"duplicate","source":', 1))
        self.cli("--ledger", file, reason="duplicate field source")
        reject(lambda rows: rows[0]["actions"].update(invoke="denied"),
               "COLMAP.invoke: no verified grant")
        reject(lambda rows: rows[0].update(version="3.11.2"), "unreviewed pose tool evidence")

    def test_s4_and_e3_fail_before_build_or_archive(self):
        for folder in ("tools", "docs", "crates", "benchmarks"):
            shutil.copytree(ROOT / folder, self.root / folder)
        shutil.copyfile(ROOT / "Cargo.lock", self.root / "Cargo.lock")
        self.cli("--purpose", "internal", "--pose-tool", "FFmpeg",
                 reason="FFmpeg.bundle: no redistribution grant", script="tools/check_isolation.py")
        ledger = self.root / gate.LEDGER.relative_to(ROOT)
        entries = json.loads(ledger.read_bytes())
        entries[0]["actions"]["invoke"] = "approved"
        ledger.write_text(json.dumps(entries))
        for script, args in [
            ("check_admission", []), ("check_attribution", []),
            ("check_vgg_provenance", []), ("check_isolation", ["--purpose", "internal"]),
        ]:
            self.cli(*args, reason="COLMAP.invoke: no verified grant", script=f"tools/{script}.py")
        shutil.copyfile(gate.LEDGER, ledger)
        manifest = self.root / "crates/pensieve-io/Cargo.toml"
        reviewed = manifest.read_text()
        manifest.write_text(reviewed.replace('"tiff"', '"gif"'))
        self.cli(reason="pensieve-io: unreviewed image features", script="tools/check_pose_tools.py")
        manifest.write_text(reviewed.replace(', "webp"', ''))
        self.cli(reason="pensieve-io: unreviewed image features", script="tools/check_pose_tools.py")
        manifest.write_text(reviewed)
        manifest = self.root / "crates/pensieve-reconstruction/Cargo.toml"
        reviewed = manifest.read_text()
        manifest.write_text(reviewed.replace('"tiff"', '"tiff", "webp"'))
        self.cli(reason="pensieve-reconstruction: unreviewed image features",
                 script="tools/check_pose_tools.py")
        manifest.write_text(reviewed)
        texts = self.root / "docs/attribution/texts.jsonl"
        digest = self.rows["png"]["evidence_sha256"]
        texts.write_text("".join(line for line in texts.read_text().splitlines(keepends=True)
                                 if digest not in line))
        self.cli(reason="png: missing or altered license text", script="tools/check_admission.py")
        self.assertFalse((self.root / "target").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
