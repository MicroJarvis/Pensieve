# S07.2 seam：pixel score → per-splat raster statistics

P5-F02 保持当前。本切片在既有 `NativeRenderer` / `NativeModelOwnerStep`
边界上接通 **参考像素 score map → 每源 raster 统计**（CPU 参考 + WGSL），
不关闭 S07/S12，不切换默认 densify/worker，不依赖未接受的 conditioning
候选，也不用 screen-gradient 范数冒充 densify score。

## 参考行为（pin `9a24f099…`）

| 位置 | 行为 |
|---|---|
| `EngineLoss.cpp` ≈907–921 | `compute_loss_map` 时把 `loss_map_buf` 作为 `accum_weight_map` 传入 raster bwd；`loss_map_accum_mode`→`DensifyAccumMode` |
| `Primitive.cuh:37–42` | `None/Max/Sum/Avg`；Avg 缓冲为平面 `[num\|den]`，`accum_lanes=2` |
| `RasterizationEval3DBwd_kernel.cuh:568–605` | 对每个贡献层 `w=alpha*T0`：Max→`max(aw, map[pix]*w)`；Sum/Avg→`aw+=map*w`，Avg 另 `den+=w`；可选 `max_weight=max(mw,w)` |
| `DensifyScoring.cu:349–361` | `densify_accum_finalize`：`den>0 ? num/den : 0` 写回 num 道 |
| `RasterizationBwd.cu:259` | map 指针空 → 强制 `None` |
| `accum_weight_map.cpp` / oracle | 原版 API ones/常数/矩形；Avg ones→1 |

## 算术与 oracle

| 路径 | 用途 |
|---|---|
| 原版 API capture | fixture / `native-raster-score-oracle.json` **逐 bit** 硬对照；含 archive/observer SHA |
| `ScoreArithmetic::DeviceF32` | f32 coverage **与** f32 num/den/max（与 WGSL/原版归约精度一致）；CPU↔GPU ≤2e-5；CPU 相对原版用 **实测绝对包络**（Sum ones ≤0.036301 等，顺序残差，非放宽 2e-5）。GPU 不对原版直接硬比（原子归约次序不确定） |
| `ScoreArithmetic::ReferenceF64` | 仅诊断（f64 coverage+lanes；Avg ones→1、常数线性）；**不**对原版宣称 parity |

Max WGSL 使用值域 `max(f32)` + CAS（非无符号 bit 序）；清零初值 0 与 C++
`fmaxf` 零初值一致——全负 map 保持 0；负/正混合不得选中负峰。

## 访问界与资源

- `tile_area_visit_bound = Σ tile.count · tile_size²`（= `pairs·tile_size²`）：
  内层探测上界，不是 `processed_layers`。
- Host 峰值含 Avg 平面车道与 decode scratch；预检失败 / cancel → current 零增量。
- 输出守恒：`processed_layers == Σ contributing_pixels`。

## 落点

- `NativeRenderer::{raster_score_cpu,raster_score_gpu}`；owner
  `consume_published_raw_raster_score_{cpu,gpu}` /
  `consume_diagnostic_raster_score_cpu`。
- `tools/native-raster-score-golden`；fixture
  `oracle_status=captured`，`arithmetic=original_api_f32`。

## 证据

- Focused Metal：`cargo test -p spirula-render --test native_raster_score`
  → 12/12（Apple M5 Max / Metal 4）。
- Full verify：`cargo run -p spirula-xtask -- verify` → **8/8（275.6 s）**，
  tip `85de3b4`（merge onto main）。
