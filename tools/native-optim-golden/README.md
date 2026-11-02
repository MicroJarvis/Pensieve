# Native fp32 optimizer oracle

This offline observer calls the **original Vulkan backend** from pinned commit
`9a24f09927944a795e7ba1bd8243a625bf419479`. A full `git archive` is built in an
external directory. No reference algorithm, shader, capability check or barrier
is patched. The C++ observer supplies bounded tensors, invokes geometry, DC,
then SH/SB native kernels, and serializes f32 bits. It implements no optimizer.
Python/C++/MoltenVK here are offline evidence tools, never Rust runtime dependencies.

Set these environment variables to local tools from the capture profile:

- `SPIRULA_REFERENCE_REPO`: repository containing the pin (working tree untouched).
- `SLANGC`: Slang 2026.12.1 `slangc` executable.
- `MOLTENVK_DIR`: MoltenVK 1.4.2 macOS distribution directory.
- `NINJA`: Ninja executable.

The profile requires macOS, CMake, clang and Python 3.9 or newer.
Use a **new external** artifact root, outside both repositories:

```sh
python3 tools/native-optim-golden/build.py \
  --root "$TMPDIR/native-optim-capture" --out "$TMPDIR/native-optim.json"
python3 tools/native-optim-golden/audit.py "$TMPDIR/native-optim.json"
```

`--reuse` explicitly permits a previous artifact root. It verifies all 1,837
archived source files byte-for-byte against the pin, refuses extra files/links,
then reruns CMake configuration and the native build before recompiling/linking
the observer. Initial capture used a fresh archive/backend/shader build; reuse
is an incremental recapture, not an independent clean build claim.

The JSON includes archive/source/observer/script/tool/library/object/binary and
shader hashes, compile-command digest, CMake options, platform and actual native
device/pipeline logs. Each run gives MoltenVK a new process-local shader dump
directory; every observed SPIR-V must match a newly built shader module. The
raw generated Metal and SPIR-V stay in the artifact directory. Absolute build
paths/logs and large generated artifacts do not enter Git.

Compare recaptures by **case payload**, rather than requiring another compiler
or build directory to produce identical executable hashes:

```sh
python3 tools/native-optim-golden/audit.py fixtures/train-optim/native-fp32.json \
  --repeat "$TMPDIR/native-optim.json"
cargo test -p spirula-train --test native_optimizer_oracle -- --nocapture
```

The 17 cases cover geometry SAM on/off, separate plain/trust DC and SH/SB,
linear trust, scalar/per-splat bias steps, zero-grad, warm moments, rendered-only
regularization, SH0–4/SB0–8, three-update trajectories, isotropy, inactive capacity
and a 257-source partial workgroup. Full input/gradient/moment/output arrays,
radii, steps, visit counters and scores are included. Repeated per-splat-step
cases intentionally hold caller-provided steps fixed: this observes kernels,
not the Engine's step-increment schedule. Geometry's non-SH-quantized DC branch
is disabled, just as in native separate fp32 execution. `linear` does not imply
that the separate DC/SH trust kernel is enabled.

The current Apple/MoltenVK profile reads **post-update scale** for the SAM mean
moment and densification score, while retaining initial normalized WXYZ and
opacity. This differs from a superficial reading of the Slang local variables.
See [runtime evidence](../../docs/phase-5/native-optimizer-oracle.md). It is an
observed platform profile, not a claim about all Spirula backends or devices.

This is not Rust update acceptance. It does not cover nonfinite native inputs,
all threshold/tie cases, quantized/fused color/state variants, full loss/backward,
Engine scheduling, residency, cancellation, refinement, checkpoints, formal
PSNR or training wall time. None of the 17-case matches closes those gates.

For long numerical replay, pass `--trajectory-100`. Fifteen cases perform 100
updates; the controlled scale-LR pair remains at one update to isolate that
comparison. Per-splat steps stay caller-provided and fixed, while scalar step
advances; these are repeated kernel inputs, not Engine session scheduling.
The checked-in `native-fp32-100.json` is captured in this mode. The short fixture
was recaptured with the same observer/script identity and `trajectory_100=false`.
Rust implementation evidence and long-trajectory float-order failures/fixes are
recorded in [the update contract](../../docs/phase-5/native-fp32-update.md).

`--trajectory-steps N` (1..1000) captures intermediate endpoints with the same
original kernels and keeps the controlled scale-LR pair at one update. It is
mutually exclusive with `--trajectory-100`. The 29-update fixture reproduces a
host powf versus Metal powr bias-correction discrepancy: the active CPU
regression currently fails its unchanged gate. See the update contract; neither
100-update endpoints nor an earlier workspace pass establish this trajectory.
