"""Exercise evidence rejection against a fresh tools/recheck_navigation.py output directory."""
from pathlib import Path
import re
import sys

from check_deps import require
from recheck_navigation import verify


def main(folder):
    tests = (folder / "matrices.log").read_text()
    metal = (folder / "metal.log").read_text()
    verify(tests, metal)
    print("Accepted intact navigation logs")
    for name, pattern, replacement in [
        ("ignored", r"(navigation_interruptions_require_new_input \.\.\.) [^\n]+", r"\1 ignored"),
        ("failed", r"\nok\n", "\nFAILED\n"),
        ("summary", "3 passed; 0 failed", "2 passed; 1 failed"),
        ("short trace", r"\norbit dpi=1 .*", ""),
        ("wrong order", "orbit dpi=2", "pan dpi=2"),
        ("missing 2x", "dpi=2", "dpi=1"),
        ("nonfinite", r"view=\[\[1\.0", "view=[[NaN"),
        ("wrong view", r"view=\[\[1\.0", "view=[[99.0"),
        ("singular projection", r"projection=\[\[1\.0", "projection=[[0.0"),
        ("bad determinant", r"projection_det=\S+", "projection_det=0"),
        ("no pointer loss", "events=\\[PointerGone\\]", "events=[]"),
        ("no reverse", r"navigation frame=5 .*", ""),
        ("lost pixels", r"compare size=537x295 .*", ""),
        ("pixel error", r"max_abs=\[\d+,", "max_abs=[255,"),
        ("no change", r"reverse=true changed=\d+", "reverse=true changed=0"),
        ("bad recovery", r"frame=6 reverse=false changed=0", "frame=6 reverse=false changed=01234"),
        ("ghost", r"step=idle9 frame=\d+", "step=idle9 frame=9"),
        ("missed fresh key", r"step=rawFresh frame=\d+", "step=rawFresh frame=10"),
        ("stale pixels", r"step=rapid (.*) changed=\d+", r"step=rapid \1 changed=0"),
        ("wheel outside", r"step=wheelOut (.*) z=4", r"step=wheelOut \1 z=2"),
        ("no pinch", r"input scale=2 step=pinchIn .*", ""),
        ("only markers", r"(?s)\A.*PASS viewport navigation\n\Z",
         "PASS viewport navigation\nnavigation frame=6 reverse=false changed=0\n"),
    ]:
        a, b = (re.sub(pattern, replacement, log, count=1) for log in (tests, metal))
        require((a != tests) != (b != metal), f"ineffective mutation: {name}")
        try:
            verify(a, b)
        except ValueError as exc:
            print(f"Rejected {name}: {exc}")
        else:
            raise ValueError(f"accepted corrupt evidence: {name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
