"""Independent, bit-exact replay for the #129 synthetic-128 capture."""
import json
import math
import struct

from check_deps import require
from recheck_dataset import verify_tests

CASE = "full_step::refinement::tests::native_replacement"
CONTROLS = {
    "split": "InvalidSplit", "prune": "Deletion", "row": "MissingRow", "parent": "InvalidParent",
    "swap": "InvalidIdentity", "id": "DuplicateId", "target": "DuplicateTarget",
    "order": "Reorder", "before": "Version", "after": "Version", "asset": "Version",
    "child-as-survivor": "InvalidRole", "update": "InvalidRole", "reverse": "ReverseMap", "parameter": "Parameters",
    "child": "Parameters", "source": "InvalidSource",
}


def fp32(word):
    require(type(word) is int and 0 <= word < 2**32, "invalid FP32 bits")
    value, = struct.unpack("<f", struct.pack("<I", word))
    require(math.isfinite(value), "non-finite model")
    return value


def unpack(words):
    require(len(words) == 92, "wrong SH1 model size")
    for word in words:
        fp32(word)
    return [words[10*i:10*i+10] + words[40+12*i:52+12*i] + [words[88+i]] for i in range(4)]


def replay(record):
    before, after = record["before"], record["after"]
    a, b, c, d, e = range(2**32, 2**32+5)
    require(before["version"] == [129, 0, 1] and after["version"] == [129, 3, 5], "version")
    require(before["ids"] == [a, b, c, d] and before["issued"] == d and
            after["ids"] == [d, c, e, a] and after["issued"] == e, "identity")
    require(record["backward"] == before and record["forward"] == after, "Rust reconstruction")
    old, new, native = unpack(before["bits"]), unpack(after["bits"]), unpack(record["native"])
    order = [2, 1, 3, 0]
    require(record["order"] == order, "permutation")
    require(record["deleted"] == [dict(source=[1, b], transform=old[1][:10],
                                       sh=old[1][10:22], opacity=old[1][-1])], "pruned row")
    require(record["splits"] == [dict(parent=[2, c], retained=[1, c], child=[2, e], slots=[1, 3])],
            "split and append slots")
    require(len(record["rows"]) == 4, "missing row")
    reverse = [[] for _ in old]
    restored = [None] * 4
    deleted, = record["deleted"]
    restored[1] = deleted["transform"] + deleted["sh"] + [deleted["opacity"]]
    for dst, (src, role) in enumerate(zip([3, 2, 2, 0], ["Survivor", "UpdatedParent", "Child", "Survivor"])):
        r = record["rows"][dst]
        require(r["source"] == [src, before["ids"][src]] and r["target"] == [dst, after["ids"][dst]]
                and r["role"] == role, f"lineage {dst}")
        reverse[src].append(dst)
        delta = r["transform"] + [0]*12 + [r["opacity"]]
        require(len(delta) == 23 and [x ^ y for x, y in zip(old[src], delta)] == new[dst],
                f"event parameters {dst}")
        if role != "Child":
            restored[src] = [x ^ y for x, y in zip(new[dst], delta)]
        require(all(abs(fp32(x) - fp32(y)) <= 2e-4 for x, y in zip(new[dst], native[order[dst]])),
                f"untagged native model {dst}")
        require((old[src][:10] == new[dst][:10]) == (role == "Survivor"), f"parent update {dst}")
    require(reverse == record["reverse"] == [[3], [], [1, 2], [0]], "reverse")
    require(restored == old, "before model")
    # Parent moves toward -offset, child toward +offset. Swapping them in
    # both the native and captured model would leave the centroid unchanged.
    for axis in range(3):
        x, parent, child = map(fp32, (old[2][axis], new[1][axis], new[2][axis]))
        require(abs((parent + child) / 2 - x) < 1e-6 and parent < x < child, f"split axis {axis}")
    require(new[1][7:] == new[2][7:] and all(fp32(new[1][i]) < fp32(old[2][i]) for i in range(7, 10)),
            "split shrink")


def verify(names, result):
    prefix = f"\nrunning 1 test\ntest {CASE} ... REFINE129 "
    text = result.stdout.decode()
    require(CASE in names and text.startswith(prefix), "missing native refinement")
    line = text[len(prefix):].split("\n", 1)[0]
    body = ["REFINE129 " + line] + [
        f"REJECT129 {label} {reason} RESTORED" for label, reason in CONTROLS.items()
    ]
    # The Metal device emits diagnostics on stderr. Keep that file separately.
    verify_tests(names, {CASE: body}, result.returncode, result.stdout, b"")
    replay(json.loads(line))
