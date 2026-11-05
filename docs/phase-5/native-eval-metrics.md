# S16.1 formal float evaluation metrics

P5-F02 remains current. This slice provides the common pre-quantization RGB
evaluator needed by the final paired benchmark; it does not run a complete
training job or claim the PSNR/time target.

`evaluate_native_psnr` validates ordered frame IDs, dimensions, finite HWC
float pixels, image and host budgets, and cancellation before publishing a
result. Each image accumulates squared f32 differences in `f64`, divides by
`max(H×W×C, 1)`, and converts its MSE to PSNR. The scene metric is the
arithmetic mean of per-image PSNR values, so images are never merged into one
pixel-weighted MSE. Zero MSE is represented as the JSON-safe string
`"+Infinity"`.

Color correction, LPIPS, masks, PNG readback, and production worker wiring are
outside this contract. Formal held-out comparisons still require identical
dataset IDs, split, preprocessing, model endpoint, and paired reference runs.
