# Original EvalMetrics image_psnr oracle

Offline observer for pin `9a24f09927944a795e7ba1bd8243a625bf419479`.
Compiles the unmodified archived `EvalMetrics.cpp` and calls
`spirula::image_psnr` on controlled f32 arrays. Scene averages mirror the
`TrainerCore.cpp` seam: sum `vector<float>` in `double`, then cast to `float`.

No Vulkan/MoltenVK. Function/data sections + dead strip drop unused SSIM/cc
symbols. Implements no densify/loss/sampler math. C++ remains offline evidence.

```sh
SPIRULA_REFERENCE_REPO=/path/to/pinned/spirula-studio \
python3 tools/native-eval-metrics-golden/build.py \
  --root "$TMPDIR/native-eval-metrics-observation" \
  --out /tmp/native-eval-metrics-oracle.json
```

`--reuse` re-verifies archived source bytes before rebuilding.

Capture roots must be outside both repositories and fresh by default. `--reuse`
requires this tool's ownership marker and re-verifies all archived source bytes.
Output parents must already exist; existing outputs need `--replace-output`.
Publication is atomic and failures preserve an existing output. Reference sources
and archived source trees cannot be output targets. No default machine-specific
reference checkout path is assumed; `--repo` is an alternative to the environment.

Run path/failure proofs with:

```sh
python3 -m unittest discover -s tools/native-eval-metrics-golden/tests -v
```
