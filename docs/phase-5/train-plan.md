# P5-F08：可执行 TrainPlan 与能力校验

P5-F08 的 owner 是 `spirula-train`。它建立了一个 host 侧业务计划边界：
`TrainPlanRequest` 接收 `TrainConfig`、保留的未知配置字段、`DatasetSummary`、
`GpuCapabilitySnapshot` 和 `PlanBudget`，`resolve_train_plan` 返回
`TrainPlan`。计划不持有数据集对象、文件句柄或 `wgpu` 类型。

## 解析契约

`TrainPlanRequest::from_loaded_config` 从 `LoadedTrainConfig` 复制 251 字段
配置和未知 root 字段。计划会展开当前配置的规范化 JSON，并把未知字段按名称
排序后纳入 digest；未知字段不会自动变成已实现的训练行为。

当前可执行字段明确限制为 `3dgs`、SH degree 0–3、正的迭代次数和评估间隔、
合法 train/validation split、正的 splat 上限和 batch size，以及
`none`/`ssim_blur_tolerant` loss。其他兼容字段仍保留在 config payload，待对应
训练功能实现后再接入。

**S01.1 / S01.2 补强（归属 P5-F02，不关闭 P5-F08）**：

- 解析次序：input → preset → quality/macros → 显式字段（`explicit_fields`）→
  准入 → resolved strategy（`TrainPlanRequest::materialize_strategy` /
  `expand_train_config`）。解析成功不等于可训练。
- `num_iterations` 只决定训练终止步数（`resolved.iterations` /
  `StepSchedule.total_steps`）。
- `max_steps` 只决定 LR / 调度时域（`resolved.max_steps` /
  `StepSchedule.lr_max_steps`）；缺省时回落到 `num_iterations`，**不再**覆盖
  终止步数。
- 计划 payload 含全部 251 字段 + `preset` 的 `field_consumers`（`executable` /
  `admission_resolved` / `planned` / `retained_compat`）并进入语义 digest。
- 生产路径（`run_gpu_dataset*` / `admit_train_plan`）先打开真实 `GpuContext`，用
  `GpuCapabilitySnapshot::from_device_report` 准入，并拒绝 `host_test`；
  `host_test()` 仅供单测。application 经 `train_capability_from_context` /
  `admit_train_plan` 取得同一窄快照，UI 不直接碰 GPU/IO。
- `TrainPlan::memory_breakdown()` 在分配前按同时存活的模型参数、SH、Adam、图像/
  监督、排序对、前向状态、下一次增长迁移和快照分别计数，使用 checked arithmetic
  产生 `host_peak_bytes` / `device_peak_bytes`。候选计划在这两个峰值分别超过用户
  `PlanBudget` 或设备 limit 时拒绝；64 候选/像素只是当前 render owner 的计划上界，
  实际 tile pair 仍由 render 阶段再次核算。该切片不把 `cap_max` 当作已经分配的数组，
  只按当前点数和一次增长迁移计入峰值。

**执行支持缺口（2026-11-01）**：上述范围是现有 plan resolver 的准入范围，
不是实际训练消费者的能力证明。当前训练仍强制 SH0、默认 L2/Adam，GPU step
未消费完整 schedule；因此 plan 承认 SH 1–3 或 perceptual loss 不代表它们已执行。
[完整复刻计划 S00–S04](spirula-3dgs-parity-plan.md) 要求逐字段 consumer/覆盖
账本、真实 GPU 能力和内容 digest，后续不允许静默 ignore。P5-F08 已完成只
保留原计划序列化/校验契约，新补强在当前 P5-F02 实施。

计划在解析前检查可执行数字的有限性、范围和组合关系；配置中的非有限值会被
拒绝，兼容格式定义的 `outlier_threshold` 与 `max_world_size` 正无穷哨兵保留。
资源估算使用 checked arithmetic，host/device 预算不足返回 `SP-INP-003`。
GPU 能力通过 `spirula-gpu::negotiate` 的窄类型检查，缺少 required limit 或
adapter 身份返回 `SP-GPU-001`；不支持的训练选项返回 `SP-INP-004`。

## 持久化与恢复

`TrainPlan::to_json` 输出 schema version 1、digest version
`sha256-canonical-json-v1`、规范化 payload 和 SHA-256 digest。
`TrainPlan::from_json` 验证 schema/digest 版本、payload digest、未知字段 JSON、
预算、resolved 选项、字段 consumer、资源估算和配置可读性；修改 payload 或版本会稳定失败。
缺少 `max_steps` 的旧 resolved 段会回落到 `iterations`；缺少 `field_consumers`
时完整性校验会拒绝。重新读取后再次 `to_json` 会得到相同的 digest 和规范化文本。

## 证据

`plan.rs` / `strategy.rs` headless 测试覆盖默认解析与 round-trip、quality/preset
展开、未知字段规范化、非有限/范围/组合拒绝、不支持选项、GPU 缺失与生产
`host_test` 拒绝、预算、`num_iterations`/`max_steps` 分离、字段 consumer 账本。
Focused：`cargo test -p spirula-train --test s01_strategy_admission`、
`cargo test -p spirula-application --test s01_admit_plan`（可加
`SPIRULA_REQUIRE_RENDER_GPU=1`）。本切片未推进 project-plan，未宣称完整
PSNR/耗时门禁；S01.3 与 S02–S04 仍开放。
