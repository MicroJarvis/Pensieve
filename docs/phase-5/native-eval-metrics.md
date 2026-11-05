# S16.1 formal float evaluation metrics

P5-F02 remains current. This slice owns the shared **held-out / GT frame** float
RGB evaluator (`NativeEvalMetrics`); it does not own the sampler, model, training
RNG, loss, or gradient paths, does not run a complete training job, and does not
claim the PSNR/time target.

`evaluate_native_psnr` consumes caller-supplied same-ID prediction + GT HWC float
buffers. It validates ordered unique frame IDs, dimensions, finite pixels, image
and host budgets, and cancellation before publishing. Each image accumulates
squared f32 differences in `f64`, divides by `max(H×W×C, 1)`, and converts its
MSE to PSNR. The scene metric is the arithmetic mean of per-image PSNR values,
so images are never merged into one pixel-weighted MSE. Zero MSE is represented
as the JSON-safe string `"+Infinity"`.

Color correction, LPIPS, masks, PNG readback, and production worker wiring are
outside this contract. Formal held-out comparisons still require identical
dataset IDs, split, preprocessing, model endpoint, and paired reference runs
(S16.2+).

## Evidence

- Focused: `cargo test -p spirula-train --lib native_eval_metrics` → 5/5
- Fixture: `fixtures/train-optim/native-eval-metrics.json`
- Full verify: `cargo run -p spirula-xtask -- verify` → **8/8（192.2 s）**, tip `21f2053`
