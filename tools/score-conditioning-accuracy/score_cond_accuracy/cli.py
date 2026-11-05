"""CLI: dual strict-abs + primitive-contract reports."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .report import full_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="score-conditioning-accuracy",
        description=(
            "Offline primitive-contract-v1 checker. Reports BOTH fixed abs 2e-5 "
            "deltas and WGSL-derived per-primitive classification. Not a "
            "production gate."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check-holdout", help="Validate and classify a holdout fixture")
    check.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "fixtures" / "holdout-2560.json",
    )
    check.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.cmd == "check-holdout":
        report = full_report(args.fixture)
        text = json.dumps(report, indent=2)
        print(text)
        if args.json_out is not None:
            args.json_out.write_text(text + "\n")
        if not report.get("schema_ok"):
            return 2
        prim = report.get("primitive", {}).get("classifications_total", {})
        if prim.get("FAIL", 0) or prim.get("REJECT", 0):
            return 1
        # All-UNCLASSIFIED / incomplete must not look like a validated pass.
        # `ok` is false whenever classification is incomplete — exit nonzero.
        if (
            report.get("incomplete")
            or not report.get("all_classified_pass")
            or not report.get("ok")
        ):
            return 3
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
