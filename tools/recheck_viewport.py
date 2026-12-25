"""Offline #114. Run in a source-only copy, no Git or previous target required."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from check_admission import TARGET, ROOT
from check_deps import require
from zero_copy_trace import commands


def run(out, name, *args, mode=None, cwd=ROOT, expected=0):
    env = os.environ.copy()
    env.pop("PENSIEVE_METAL", None)
    if mode:
        env["PENSIEVE_METAL"] = mode
    label = (f"PENSIEVE_METAL={mode} " if mode else "") + shlex.join(map(str, args))
    print(label, flush=True)
    with (out / "commands.txt").open("a") as script:
        print(f"cwd={cwd} {label}", file=script)
    path = out / (name + ".log")
    with path.open("wb") as log:
        result = subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                timeout=120 if mode else None)
    require(result.returncode == expected, f"exit {result.returncode}, expected {expected}: {path}")
    return path


def executable(manifest, target):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.startswith("{")]
    probe, = [Path(m["executable"]).resolve(strict=True) for m in rows
              if m.get("target", {}).get("name") == "metal" and m.get("executable")]
    require(probe.is_relative_to(target / TARGET / "debug"), "unexpected executable")
    return probe


def control_build(out, case):
    # No mutation switch in the application. Build a separate, default-only
    # negative control in a fresh source copy. Keep the diff for review.
    import difflib
    root = out / "control"
    root.mkdir()
    for directory in ("apps", "crates", "benchmarks"):
        shutil.copytree(ROOT / directory, root / directory)
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
        shutil.copy(ROOT / name, root / name)

    def edit(path, before, after):
        require(before != after, f"review {case} control injection in {path}")
        with (out / "control.diff").open("a") as changes:
            changes.writelines(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                                   path, path))
        (root / path).write_text(after)

    viewer = "crates/pensieve-brush/src/viewer.rs"
    before = (root / viewer).read_text()
    if case == "reupload":
        call = "model.encode(&self.device, request, image, gpu)"
        require(before.count(call) == 1, "review control injection site")
        after = before.replace(call, """let host = gpu.asset_store().get(asset).unwrap();
                    let p = host.points().parameters();
                    let data = [p.transforms(), p.sh(), p.opacity_logits()].map(|f| {
                        f.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>()
                    });
                    model.write(gpu.handles(), 0, data.each_ref().map(Vec::as_slice))?;
                    """ + call)
    else:
        # Trigger after publication, without a diagnostic readback. The
        # existing diagnostic function already holds the three GPU slices.
        test = "apps/studio/tests/metal/viewport.rs"
        original = (root / test).read_text()
        mark = "    let mut baseline = None;"
        require(original.count(mark) == 1, "review startup control injection")
        call = "    pensieve_brush::BrushViewer::check_parameters(native.app.viewer.gpu(), AssetId(1)).unwrap();\n"
        edit(test, original, original.replace(mark, call + mark))
        start = before.index("                let bytes = t.client.read_one")
        end = before.index("            }\n            Ok(gpu", start)
        after = before[:start] + """                let resource = t.client.get_resource::<WgpuServer<AutoCompiler>>(t.handle.clone())?;
                let slice = resource.resource();
                let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>();
                assert_eq!(bytes.len() as u64, slice.size);
                let mut stage = gpu.handles().queue().write_buffer_with(
                    &slice.buffer, slice.offset, BufferSize::new(slice.size).unwrap()
                ).unwrap();
                stage.copy_from_slice(&bytes);
""" + before[end:]
        if case == "staging-defer":
            start = after.index("        let index = gpu.handles().queue().submit([command]);")
            end = after.index("        Ok(())", start)
            after = after[:start] + "        drop(command);\n" + after[end:]
    edit(viewer, before, after)
    target = ROOT / "target/viewport-control"
    log = run(out, "control-build", "cargo", "test", "--workspace", "--offline", "--locked",
              "--target", TARGET, "--target-dir", target, "--no-run", "--test", "metal",
              "--message-format=json", cwd=root)
    return executable(log, target)


def capture(out, script, name, program):
    with program.open("rb") as binary:
        (out / (name + ".sha256")).write_text(hashlib.file_digest(binary, "sha256").hexdigest())
    run(out, name, "lldb", "-b", "-x", "-s", script, "--", program,
        mode="relay" if name == "relay" else "capture")


def capture_staging(out, script):
    for case in ("staging-submit", "staging-defer"):
        folder = out / case
        folder.mkdir()
        capture(out, script, case, control_build(folder, case))


def main():
    (ROOT / "target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="viewport-", dir=ROOT / "target"))
    print(out, flush=True)
    py = [sys.executable, "-B"]
    graph = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--offline", "--locked", "--format-version", "1"], cwd=ROOT))
    manifest, = [p["manifest_path"] for p in graph["packages"] if p["name"] == "brush-serde"]
    purpose = ["--purpose", "internal", "--sample", "mock-11"]
    run(out, "admission", *py, "tools/check_admission.py", *purpose)
    run(out, "isolation", *py, "tools/check_isolation.py", *purpose, "--brush", Path(manifest).parents[2])
    probe = executable(ROOT / "target/admission/cargo-test.jsonl", ROOT / "target")
    for case, marker in (("load", "PASS Studio slow read"), ("window", "PASS window"),
                         ("viewport", "PASS viewport viewport")):
        log = run(out, case, probe, mode=case)
        require(marker in log.read_text(), f"missing {case} evidence")
    script = out / "trace.lldb"
    script.write_text("\n".join(commands()) + "\n")
    for name in ("capture", "relay", "reupload"):
        capture(out, script, name, control_build(out, name) if name == "reupload" else probe)
    capture_staging(out, script)
    run(out, "audit", *py, "tools/check_viewport.py", out)
    run(out, "mutations", *py, "tools/test_check_viewport.py", out, "--staging")
    print((out / "audit.log").read_text())
    print((out / "mutations.log").read_text())
    print(out)


if __name__ == "__main__":
    main()
