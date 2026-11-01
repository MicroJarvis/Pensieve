# Native fp32 view-color oracle

This offline adapter observes pinned commit `9a24f09927944a795e7ba1bd8243a625bf419479`.
It extracts the complete, unmodified production `_shv_forward` and
`_shv_dir_vjp` functions, plus `spherical_beta.slang`, with `git show`. Slang
compiles them freshly to host C++. The observer only supplies inputs, composes
the SH clamp followed by SB, and serializes forward/VJP results. It does not
link reference objects, patch the reference tree or become a Rust runtime dependency.

The fp32 component oracle is independent of the Rust/WGSL basis differentiation.
It does not prove native Vulkan codegen, camera/projection parity, quantization,
appearance, optimization, or complete training parity. The common upstream
harmonics code is derived from Nerfstudio/gsplat (Apache-2.0); see the pinned
`src/shaders/harmonics.slang` notice.

To reproduce, set `SPIRULA_REFERENCE_REPO` to a repository containing the pin,
and `SLANGC` to Slang 2026.12.1's `slangc` executable, then run:

```sh
python3 tools/view-color-golden/build.py > recaptured-view-colors.json
cmp recaptured-view-colors.json fixtures/render/view-colors.json
```

The recorded profile uses macOS clang, C++17, `-O3 -fno-fast-math`, and Slang's
CPU C++ target. The JSON records source, exact component seam, observer, driver
and Slang executable SHA-256 hashes and compiler versions. Another toolchain
must be a separate capture profile rather than silently overwriting this golden.

There are 244 cases: 240 stored/active SH0–4 × SB0/1/4/8 × four non-axis probes,
one SH0 zero-direction/exact-clamp probe, and three SB hemisphere/guard probes.
Each case holds 132 input and 129 output fp32 bit patterns. The output is
RGB3, DC adjoint3, unnormalized view-direction adjoint3, and 120 full-row
adjoints. Inactive SH cells, unused SB and the fixed observation tail are zero.

Predeclared mixed absolute/relative bounds are `4e-5 + 4e-5*abs(reference)` for
CPU and `8e-5 + 8e-5*abs(reference)` for WGSL, including guarded SB slopes.
These component tolerances neither relax final PSNR/time gates nor imply a
finite difference is the intended derivative at hard branches.
