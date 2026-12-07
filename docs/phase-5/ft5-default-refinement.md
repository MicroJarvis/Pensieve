# FT5 默认 refinement 的 B1 owner 切片

日期 2026-11-18。基于 Rust `2a27a1d`。本切片的入口为配置化 `spirula train`，
执行路径为 application bridge → `NativeTrainingWorker` → `NativeModelOwnerStep`。
适用范围为实际 batch size 1、预分配模型容量、FP32 或 q1 fused 请求。
全局功能状态沿用 [project-plan.md](../project-plan.md)。

## 参考行为

参考为 C++ `9a24f09927944a795e7ba1bd8243a625bf419479`。生产构建、输入、随机源
以及三轮默认 Truck 产物见 [FT0](ft0-direct-baseline.md)。

| 参考源码 | Rust 消费语义 |
|---|---|
| `src/engine/EngineTrainStep.cpp:303` | optimizer 完成后做 refinement。使用该步前向的 radius、loss-map 和 peak visibility，以及优化后的 opacity、访问计数和几何。 |
| `src/engine/EngineLoss.cpp:727`、`src/backend/vulkan/shaders/quantile.slang:171`、`densify.slang:1342` | 从原图中筛出有限正值，排除所有最大值后取较低秩分位数。`0 < q < 1` 时裁剪，启用中位数归一化时乘以中位数的倒数，最后施加 power。分位数和中位数均基于原图。 |
| `src/engine/EngineDensify.cpp:329`、`:348`、`:598` | screen clip 跟随 cadence。条件化后的 loss-map 进入 raster sum，跨步累积前施加 score power。loss-map raster score 已含可见性权重。增长步清空累积分和 oversize，peak visibility 跨增长步保留并衰减。 |
| `src/engine/EngineDensify.cpp:458`、`:491`、`:511` | 先 relocation，再按 f32 `growth_factor * count`、实际容量与剩余 split budget 决定新增量。按 seed `2*step`、`2*step+1+0x5bf03635`、`2*step+1` 依次处理 relocation、oversize、常规新增。 |
| `src/backend/vulkan/shaders/densify.slang:489`、`:581` | dead 由配置选择 opacity/peak visibility，另考虑未渲染步数及 log-scale floor。两半继承尺度分裂后的几何、颜色和缩放后的 peak weight。清零目标的 Adam moments/age 及两半访问计数。 |
| `src/shaders/densify.slang:45` | revised noise 按每步调度幅度、可见 radius、opacity 和旋转尺度扰动 mean，首次更新和增长结束后均可执行。 |

## 提交、预算与可观察性

启用 refinement 的步骤以可取消的副本暂存模型和 FP32 lifecycle。条件化 raster
结果只供内部 score owner 消费，旧诊断入口仍发布原始 raster score。候选在提交
前完成 split、score 迁移、optimizer identity 重绑定、容量检查及最终 cancel gate。
任一失败由现有 trace 协议撤回提交预准入，保留上一模型、生命周期、score 与 sampler。
`StepCommitted.splats` 记录提交后的活跃数，train owner 返回新增、relocation 和 dead 数。

候选的全容量模型、lifecycle、packed 状态和 score scratch 须在运行预算内预留。
分位数选择与输出复用一张 f32 图的容量。当前切片仍拒绝多视角 batch、
learned score、world-grad、点级 score 裁剪和非 revised growth/noise。
有限 world clip 的 Q1 准入和固定拓扑常驻路径见
[Q1 hard size clip](q1-resident-hard-size-clip.md)。
RGB FP32 的渐进分辨率及组合限制见 [M3](p5-f02-milestones.md#m3-默认-step-调度与采样s04-默认路径)。

## 集成与验证边界

- Bilateral grid、PPISP 和几何网格的每视角状态随同一训练步发布。分裂复制
  每高斯颜色，每视角状态保留原索引。
- q1 候选先按量化语义更新，再执行 refinement。发生分裂或重定位时按变更后的
  active count 重编码 SH 和 Adam，更新模型与优化器标识。CPU 回归核对取消
  时 packed Adam 保持原值，以及重试后新增行数和目标行零 moments。
- `CARGO_BUILD_JOBS=2` 的本地 CPU 验证通过。命令使用
  `cargo test --offline --target aarch64-apple-darwin`，目标为 `spirula-train` 的
  `configured_refinement`、`native_refinement_score`、`native_relocation_plan`、
  `long_axis_split_copies_appearance_and_moves_means`、`formal_native_admission`，
  共 20 个不同测试通过，同时编译 `spirula-application --lib`。
- 后续 `cargo test --offline -p spirula-train --lib configured_refinement` 通过 8/8。
  覆盖默认旁路位模式、重复最大值、全空及全最大值总体、裁剪→中位数归一化→
  power 的顺序、取消和 q1 owner 增长重试。期望值按固定 C++ 源码推导。
  power/fit 的既有严格绝对门差异仍开放。

## Metal 增长对照

固定 C++ 与 Rust 各先后运行两档，共四次，输入为同一个 64×48 COLMAP 小样本。
FP32 档关闭 appearance，q1 档打开 RGB appearance，Rust 显式 split。
两档两端均完成 4 步，保留每步 PLY，活跃数均为 `4 → 8 → 8 → 8`。
日志、配置和模型产物在集成工作树 `artifacts/ft5-growth-codex/`。

原尺寸 Truck 启用增长和 q1 时，初始默认预算因百万行预分配按
`1334659089 > 536870912` 字节拒绝。验证改用显式运行预算
`--memory-budget-mib 4096`，主机和设备各为 4 GiB，并记录各自上限。
该参数由 CLI 传入已有运行预算，不改变训练配置。真实 Metal 顺序执行两档。

| 配方 | 提交步数 | 结果 |
|---|---:|---|
| 默认增长调度，明确 RGB 与预处理覆写 | 2 | 完成 32 张留出图评估和最终 PLY，峰值 RSS 6039437312 字节 |
| 同上，提前触发增长并逐步保存 | 4 | Rust 和固定 C++ 每步活跃数均为 `136029 → 142830 → 149971 → 157469`，Rust 峰值 RSS 6093078528 字节 |

完整 FT8 的 30000 步质量和资源记录分别验收。上述短跑的 RSS 由
`/usr/bin/time -l` 报告，与受管主机、设备分项上限口径不同。

## 默认 owner 一次增长闭环

2026-12-07 起，默认 owner bridge 在完成配置化 refinement 的 formal admission
后启用 owner refinement，涵盖产物和诊断路径。CPU 路径因此消费同一 score、relocation、long-axis split、
optimizer/score 状态迁移和最终取消门。`StepCommitted.splats` 记录固定 tiny-colmap 输入的
`初始 → 2×初始` 一次增长，新增测试为
`default_owner_commits_one_configured_growth_with_artifacts`。

该闭环覆盖一次增长的 donor/destination 配对、状态迁移和事务失败后重试所依赖的
owner 提交流程，同时保留 Q1 packed、appearance 与 per-splat counter 的既有约束。
它不代表多轮 donor/RNG 配对、设备 refinement 或完整 P5-F03 验收，P5-F03 仍保持
未开始。
