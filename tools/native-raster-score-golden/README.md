# Original API densify accum_weight oracle

Offline observer for pin `9a24f09927944a795e7ba1bd8243a625bf419479`.
Calls unmodified `projection_3dgs_forward` → `do_intersect_tile_generic` →
`rasterize_to_pixels_3dgs_fwd` → `rasterize_to_pixels_3dgs_bwd` with planted
pixel score maps. Emits per-source `accum_weight` bit patterns for Max/Sum/Avg
plus ones/constant/rectangle maps. Also emits projected screen rows, final
transmittance and all 192 one-hot score-map original backward calls; these
localize contribution acceptance before aggregate reduction. Implements no
densify math itself. Original cutoff is 1/255, early-out is 1e-4 and backward
local reduction uses 8×8 pixels. The historical test used the wrong 1e-4 cutoff.

Reuse the macOS archive/build helper from
[native-optim-golden](../native-optim-golden/README.md):

```sh
python3 tools/native-raster-score-golden/build.py \
  --root "$TMPDIR/native-raster-score-observation" --out recaptured.json
```

C++/MoltenVK remain offline evidence only.
