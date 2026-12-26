#!/usr/bin/env python3
"""Independent CLI controls. Only temporary text ledgers are changed."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from check_deps import require
import check_vgg_provenance as gate


def change(text, section, key, replacement):
    prefix, header, rest = text.partition(f"[{section}]\n")
    row, separator, tail = rest.partition("\n\n")
    field, = [line for line in row.splitlines() if line.startswith(key + " = ")]
    changed = row.replace(field, replacement(field) if callable(replacement) else replacement)
    require(header and changed != row, f"invalid mutation {section}.{key}")
    return prefix + header + changed + separator + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brush", type=Path, default=Path.home() / "Projects/brush")
    args = parser.parse_args()
    original = gate.LEDGER.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "candidate.toml"

        def run(text, reason=None, *flags):
            ledger.write_text(text, encoding="utf-8")
            cmd = [sys.executable, "-B", gate.__file__, "--brush", args.brush, "--ledger", ledger, *flags]
            result = subprocess.run(cmd, capture_output=True, text=True)
            require(ledger.read_text(encoding="utf-8") == text, "checker rewrote candidate")
            if reason:
                require(result.returncode == 1 and f"provenance denied: {reason}" in result.stderr,
                        f"expected {reason!r}, got {result}")
                print("exit=1", *flags, result.stderr.strip())
            else:
                require(result.returncode == 0, result.stderr)
                for token in (gate.REV, "brush-train -> lpips -> include_bytes!", "(absent) -> CastF16",
                              "29435648 bytes", gate.WEIGHT_SHA, "BLOCKED:"):
                    require(token in result.stdout, f"missing audit result {token}")
                print("exit=0", result.stdout)

        run(original)
        run(change(original, "local_exception", "replay", 'replay = "garden"'), "invalid local exception")
        run(change(original, "local_exception", "steps", 'steps = "garden"'), "invalid local exception")
        for key in ("bundle", "load_weights", "upstream_grant"):
            run(change(original, "local_exception", key, key + " = true"), "invalid local exception")
        for purpose in gate.PURPOSES:
            run(original, f"{purpose}: weight use denied", "--purpose", purpose)
        run(original, "bundle: weight use denied", "--release")
        run(change(original, "conversion", "bytes", "bytes = 29435647"), "conversion: bytes mismatch")
        run(change(original, "conversion", "sha256", 'sha256 = "' + '0' * 64 + '"'),
            "conversion: sha256 mismatch")
        run(change(original, "remapped", "artifact", 'artifact = "other.pth"'), "wrong conversion input")
        run(change(original, "references.oxford", "url", ""), "oxford: missing url")
        run(change(original, "lpips", "version", 'version = "0.1"'), "lpips: unverified input version")
        run(change(original, "vgg", "rights", 'rights = "Apache-2.0"'), "unreviewed change")
        for name in gate.ITEMS:
            for field in ("source", "rights", "reviewer", "decision"):
                run(change(original, name, field, ""), f"{name}: missing {field}")
            run(change(original, name, "reviewed_on", ""), f"{name}: missing or invalid reviewed_on")
            for purpose in gate.PURPOSES:
                scope = f"{name}.{purpose}"
                no_basis = change(original, name, purpose, lambda line: line.split(", basis")[0] + " }")
                run(no_basis, f"{scope}: missing basis")
                if (name, purpose) != ("code", "internal"):
                    forged = change(original, name, purpose, lambda line: line.replace("false", "true"))
                    run(forged, f"{scope}: no verified grant")
    print("OK: independent denials, original ledger and upstream untouched")


if __name__ == "__main__":
    main()
