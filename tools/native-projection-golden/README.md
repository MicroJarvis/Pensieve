# Original Vulkan projection normalization oracle

This offline observer calls the unmodified pinned `projection_3dgs_forward`
and `projection_3dgs_backward` launch APIs at commit
`9a24f09927944a795e7ba1bd8243a625bf419479`. It uploads five splats with identical
mean/log-scale/logit/DC and WXYZ scaled by 0.5, 1, 2, -2 and 3. It reads the
actual packed screen rows, world gradients and radii. No projection, derivative
or optimizer formula is implemented in the observer.

The build driver reuses the optimizer oracle's archive/build helpers. It
verifies all 1,837 archived source files before and after configure/build/run;
compiles the observer against the original backend, and checks observed runtime
SPIR-V hashes against the source build. A process-local MoltenVK shader dump
records the actual generated Metal. C++/Python/MoltenVK are offline evidence
tools and never Rust runtime dependencies.

The macOS profile requires CMake, clang, Python 3.9+, Slang 2026.12.1,
MoltenVK 1.4.2 and Ninja. Set `SPIRULA_REFERENCE_REPO`, `SLANGC`, `MOLTENVK_DIR`
and `NINJA` as described in [the optimizer observer](../native-optim-golden/README.md).
Use an external artifact root:

```sh
python3 tools/native-projection-golden/build.py \
  --root "$TMPDIR/native-projection-observation" --out recaptured.json
```

`--reuse` explicitly permits an existing verified optimizer/projection archive
root. It reconfigures/rebuilds before compiling the observer; it is not an
independent clean build claim. The JSON binds original source/archive,
observer/shared helper/driver, compiler/Slang/libraries/binary/objects,
compile-command and actual shader identities. Large raw artifacts stay outside
Git. Recaptures should compare `capture` tensor payloads separately from
build-path-dependent executable hashes.

The profile is pinhole, undistorted, SH0, separate fp32. It does not prove
other camera/primitive/quantized/fused paths, complete training or timings.
Rust converts native inverse-covariance adjoints to its covariance boundary
using the independent matrix identity `dC = -C^-T d(C^-1) C^-T`; it compares
world-space means, stored-WXYZ, scale-log and opacity-logit adjoints on CPU
and real GPU. Pixel/ray/conic/opacity upstreams are identical per source.

Before the correction, the Rust covariance failed the original projection
sample (16.87685 vs 56.43151). This oracle prevents internally consistent
finite differences from masking a wrong production parameterization. See
[the correction contract](../../docs/phase-5/projection-normalization.md).
