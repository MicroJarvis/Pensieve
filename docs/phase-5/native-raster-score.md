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
| `ScoreArithmetic::DeviceF32` | f32 coverage、Sum/Avg 原版 8×8 局部归约、f32 num/den/max/finalize；CPU/GPU 均直接对原版统一 abs≤2e-5；没有按 case 拟合的包络 |
| `ScoreArithmetic::ReferenceF64` | 仅诊断（f64 coverage+lanes；Avg ones→1、常数线性）；**不**对原版宣称 parity |

Max WGSL 使用值域 `max(f32)` + CAS（非无符号 bit 序）；清零初值 0 与 C++
`fmaxf` 零初值一致——全负 map 保持 0；负/正混合不得选中负峰。

## 访问界与资源

- `tile_area_visit_bound = Σ tile.count · tile_size²`（= `pairs·tile_size²`）：
  内层探测上界，不是 `processed_layers`。
- Host 峰值含 Avg 平面车道与 decode scratch；预检失败 / cancel → current 零增量。
- 输出守恒：`processed_layers == Σ contributing_pixels`。

## 落点

- `NativeRenderer::{raster_score_cpu,raster_score_gpu}`；owner 现通过
  [步内绑定事务](native-owner-score-binding.md)自动消费同一 forward/loss 的 raw map。
  原手动 `consume_*` 签名保留但 deprecated/明确拒绝，不能把未绑定状态覆盖为 owner 发布。
- `tools/native-raster-score-golden`；fixture
  `oracle_status=captured`，`arithmetic=original_api_f32`。

## 证据

- Focused Metal：`cargo test -p spirula-render --test native_raster_score`
  → 12/12（Apple M5 Max / Metal 4）。
- Full verify：`cargo run -p spirula-xtask -- verify` → **8/8（275.6 s）**，
  tip `85de3b4`（merge onto main）。

## 阈值与归约修正（2026-11-05）

旧测试 recipe 的 `alpha_cutoff=1e-4` 与原版
`projection_utils.slang::ALPHA_THRESHOLD=1/255` 不同。此前把 Sum ones
约 0.0363 / Avg rect 约 0.001027 的偏差归因为原子顺序，证据不足，现撤回该归因。
原版 observer 对每个像素分别传入 one-hot score map，再调用原始 backward；
192×3 权重证明旧 recipe 多接受 20 个层，相同 cutoff 后接受集合完全一致。
修正后逐层最大差 1.7881393432617188e-7。

剩余 Sum ones 3.0517578125e-5 来自不同的 f32 归约结构：原版
`rasterize_bwd.slang` 的 `TILE_SIZE_DX/TILE_SIZE_DY=8`，每个源先对
64 像素按序累加，再向全局累加。原版 one-hot 权重按这一结构重放得到
52.92612075805664，与原始 Sum 相同。旧 Rust 是全图行优先连续累加。
现 CPU 与 WGSL 的 Sum/Avg 保留该 8×8 局部结构；Max 对有限输入在零初值下
与归约次序无关，GPU 保留逐像素并行路径，避免串行工作。小于 8 的诊断 bin 保留自己的块界，
partial edge pixels 不越界。WGSL 每块每源最多一次 CAS，并保留逐层/像素计数。
Avg finalize 的结果也舍入为 f32。`track_max_weight=false` 现在两端都不发布峰值。

- 保留原有 9 组原版数值；新 capture 添加 screen rows、transmittance 与
  192 次 one-hot 原版 API 输出，数值来自未修改的固定源码。
- 移除各 case 的实测绝对包络，恢复 CPU/GPU 直接对原版 abs≤2e-5。
- 专项 17/17（Apple M5 Max / Metal）：45 次 GPU 原版硬对比最大差
  7.62939453125e-6；20 个 cutoff mutant 被检出；bin 1/2/4/8/16/32、
  负值 Max、取消、OOM、submit failure、accepted timeout→settle→retry 通过。
- 161×119 / 65 源压力：192462 accepted layers；GPU payload 峰值 328520 B，
  上界 332584 B；返回 current=0。host bound Max/Sum 348694 B、Avg 349734 B；workgroup scratch 768 B
  在设备 limit 预检，另由 shader validation 校验。
  仅统计被 ledger 管理的 payload，不包含驱动/编译器私有内存。
- GPU pack 与颜色分配移到 host/device/dispatch 预算通过之后；新增边缘块 dispatch
  检查。已有 forward-state 验证使用其自有临时校验内存；不宣称整个调用零 host 分配。
- 最终 required-GPU 完整检查 **8/8（192.5 s）**，workspace tests 188.2 s；
  fixtures 100 / 8 formats；docs 75 features / 102 files / 626 links / 26 error codes。
  首轮 219.4 s 的记录仅作历史，最终结果覆盖 Max 修正、fallible scratch、
  workgroup limit 和 192 次 one-hot CPU+GPU 原版对照。
- 验收归档：`2026-11-05/native-raster-score-semantics-20261105T105118`，包含 source archive、原始 API
  可执行文件/构建记录、fixture、初始失败样本、最终 diff/日志与 AB/BA 计时。
  文档只关闭本次 cutoff/局部归约差异，P5-F02 保持当前。

### 同输入归约耗时（host debug + Metal）

161×119 / 65 源 / 192462 accepted layers，计时包含 `run_cancellable` 的
host pack、GPU dispatch、同步和 decode。每模式 11 次，首调用冷编译单列，
取后 10 次中位数；两版本按 AB/BA 交替 5 对，取 5 个中位数的中位数。
输入/阈值、硬件和编译 profile 相同，计时期间不运行其他 GPU 测试。

| 模式 | 旧实现 ms | 修正后 ms | 新/旧 |
|---|---:|---:|---:|
| Max | 4.007812 | 3.989041 | 0.9953 |
| Sum | 5.732875 | 4.434583 | 0.7735 |
| Avg | 6.510541 | 4.205396 | 0.6459 |

第一版把 Max 也串行化，独立复测为 3.954208→4.692667 ms（约 +18.7%）；
该回退已通过保留 Max 并行路径修正。失败样本和冷/热原始计时保留于验收归档。
这些是单个归约 API 的局部测量，不能外推为完整训练耗时达标。

本修正不关闭 S07/S12；[真实步的 raw 诊断绑定](native-owner-score-binding.md)另行
验收，经过 conditioning 的 step→refinement 消费和全训练质量/时间仍开放。
单个归约 kernel 的测量不能证明完整训练更快。
