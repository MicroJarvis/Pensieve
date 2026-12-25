"""Replay #115 on Apple Silicon. No Git metadata or previous build required."""
import sys
import tempfile
from pathlib import Path

from check_admission import ROOT, TARGET
from check_deps import require
from recheck_viewport import executable, run


def main():
    (ROOT / "target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="navigation-", dir=ROOT / "target"))
    print(out, flush=True)
    run(out, "admission", sys.executable, "-B", "tools/check_admission.py",
        "--purpose", "internal", "--sample", "mock-11")
    tests = run(out, "matrices", "cargo", "test", "--workspace", "--locked", "--offline",
                "--target", TARGET, "--lib", "navigation_", "--", "--nocapture", "--test-threads=1")
    evidence = tests.read_text()
    for case in ("dpi_trace", "empty_and_extreme_distance_recover", "interruptions_require_new_input"):
        require(f"navigation_{case} ..." in evidence, f"missing navigation test: {case}")
    require(evidence.count(" dpi=") == 45, "expected 15 stages at 1x, 2x and alternating scale")
    probe = executable(ROOT / "target/admission/cargo-test.jsonl", ROOT / "target")
    log = run(out, "metal", probe, mode="navigation").read_text()
    require("PASS viewport navigation" in log and "navigation frame=6 reverse=false changed=0" in log,
            "missing rendered navigation recovery")
    for line in log.splitlines():
        if line.startswith(("compare size=", "navigation frame=")):
            print(line)
    print("PASS #115 matrices, interruptions, extreme distances and Studio Metal", out)


if __name__ == "__main__":
    main()
