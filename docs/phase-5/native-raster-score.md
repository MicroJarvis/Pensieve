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
| `accum_weight_map.cpp` | 原版 API：ones/常数/矩形 map 线性；Avg ones→覆盖源≈1；Max 与 `alpha*T` peak 一致 |

未接通本切片：quantized/fused、畸变、Eval3D 变体、learned score 渲染、
visit 计数生产消费、`densify_scale_score_by_renders`、world-grad 几何混合、
默认 worker densify 动作。这些保持显式拒绝或未接线。

支持子集：3dgs、非量化、非 fused、无畸变 pinhole、已保存的
`TrainingForwardState`（与现有 native forward Save 路径相同）。

## 数值与身份

- 贡献层判定与前向合成一致：`alpha>cutoff` 且 `next_T>early_out`；early-out
  终止层不计入。
- `w = alpha * T_before`。Score 只依赖 map 与可见度，不依赖像素参数梯度。
- **算术分离**：`ScoreArithmetic::ReferenceF64`（fixture/离散闸，对齐 CPU
  compositing/VJP）与 `DeviceF32`（打包阈值 + f32 coverage，对齐 WGSL）。
  CPU↔GPU 验收只在 `DeviceF32` 下对照；禁止混用同一闸。
- Map 身份：`PublishedRaw` 或 `DiagnosticProcessed{label}`；错长/非有限拒绝。
- 输出守恒：`processed_layers == Σ contributing_pixels`；Avg den≥0 有限；
  width/height 非零。
- **禁止**用 `RefinementStat.screen_gradient_abs` 充当 densify accum_weight。

## 访问界与资源

- `tile_area_visit_bound = Σ tile.count · tile_size²`（= `pairs·tile_size²`）。
  这是内层循环探测上界，不是 `processed_layers`；超预算在分配前拒绝。
- Host 峰值含 source 统计、Avg 平面 num/den、map、decode scratch；失败后
  retained 取实际 Vec capacity。GPU 预检失败 / cancel 要求 current_bytes 零增量。
- 多帧累加由调用方持有；Avg 需 finalize。

## 落点

- `spirula-render`：`raster_score` / `gpu_raster_score` / `raster-score.wgsl`；
  `NativeRenderer::{raster_score_cpu,raster_score_gpu}`。
- `spirula-train`：owner
  `consume_published_raw_raster_score_{cpu,gpu}` /
  `consume_diagnostic_raster_score_cpu` → `published_raster_score`；
  校验通过后才发布；失败保留旧值。
- 离线 oracle：`tools/native-raster-score-golden`（原版 API）。fixture
  `oracle_status=deferred_tool_ready` 直至独立环境完成 capture。
- fixture：`fixtures/train-optim/native-raster-score.json`（`arithmetic=reference_f64`）。
