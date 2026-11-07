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

- 解析次序：defaults → preset → 显式字段（`explicit_fields`）→ quality/macros →
  准入 → resolved strategy（`TrainPlanRequest::materialize_strategy` /
  `expand_train_config`）。macro 不覆盖显式字段，因此显式字段优先级最高。
  修复前 preset 会覆盖用户值，例如 `centered-object` 把显式 `cap_max=1234`
  改为 `200000`；现在通过现有 251 字段 codec 恢复显式值，再展开 macro。
  除七个公开 preset，也覆盖参考 CLI 接受但列表隐藏的 `academic-baseline`。
  解析成功不等于可训练。
- `num_iterations` 只决定训练终止步数（`resolved.iterations` /
  `StepSchedule.total_steps`）。
- `max_steps` 只决定 LR / 调度时域（`resolved.max_steps` /
  `StepSchedule.lr_max_steps`）；缺省时回落到 `num_iterations`，**不再**覆盖
  终止步数。
- 计划 payload 含全部 251 字段 + `preset` 的 `field_consumers`（`executable` /
  `admission_resolved` / `planned` / `retained_compat`）并进入语义 digest。
- 生产训练路径 `run_gpu_dataset*` 先准备[内容身份](prepared-dataset.md)，再打开
  真实 `GpuContext`；它与 `admit_train_plan` 均用
  `GpuCapabilitySnapshot::from_device_report` 准入，并拒绝 `host_test`；
  `host_test()` 仅供单测。application 经 `train_capability_from_context` /
  `admit_train_plan` 取得同一窄快照，UI 不直接碰 GPU/IO。
- `TrainPlan::memory_breakdown()` 的新计划实现已接入
  [owner-based admission](owner-memory-admission.md)：按当前 f64 host 类型计数，
  复用 render source×tile/pair-cap 界限，并分开总 device 峰值与单 buffer limit。
  schema 6 的 `existing-sh0-gpu-loss-native-init-v4` 保留现有 SH0/f64 step
  payload 计费，并独立签名 native 初始化峰值/retained（与
  [native production init](native-production-init.md) /
  `admit_native_production_layout` 精确一致）；互斥路径不求和。
  **尚未满足完整 S01.3 的同时存活预算验收**。[GPU step 运行时修复](training-step-budgets.md)
  已接通 worker 剩余 host 预算及扣除存活资源后的 device 预算，复用 render
  preflight，计入实际 f64 参数/Adam、保存态及 update 临时数组。仍须扩展到
  loader/增长/编码快照生命周期；不只用估计式边界单测，另有实际 GPU 峰值
  和一步更新对照。
  旧 schema（含 schema 5）的估计只保留在兼容读取中，不作为新计划准入依据。

**执行支持缺口（2026-11-01）**：上述范围是现有 plan resolver 的准入范围，
不是实际训练消费者的能力证明。当前默认训练仍为 SH0/host Adam；已消费配置 RGB/YUV/L1/L2/SSIM
与 LR horizon；新 GPU step 已接入 staged GPU loss，完整 schedule/设备常驻仍开放；因此 plan 承认 SH 1–3 或 perceptual loss 不代表它们已执行。
[完整复刻计划 S00–S04](spirula-3dgs-parity-plan.md) 要求逐字段 consumer/覆盖
账本、真实 GPU 能力和内容 digest，后续不允许静默 ignore。P5-F08 已完成只
保留原计划序列化/校验契约，新补强在当前 P5-F02 实施。

计划在解析前检查可执行数字的有限性、范围和组合关系；配置中的非有限值会被
拒绝，参考定义的 `outlier_threshold`、`max_world_size` 与 `max_screen_size`
正无穷哨兵保留（最后一项由 `academic-baseline` 使用）；负无穷与 NaN 仍拒绝。
资源估算使用 checked arithmetic，host/device 预算不足返回 `SP-INP-003`。
GPU 能力通过 `spirula-gpu::negotiate` 的窄类型检查，缺少 required limit 或
adapter 身份返回 `SP-GPU-001`；不支持的训练选项返回 `SP-INP-004`。

## 持久化与恢复

`TrainPlan::to_json` 对新计划输出 schema version 6、digest version
`sha256-canonical-json-v1`、规范化 payload（含 `native_init`）和 SHA-256 digest。
`TrainPlan::from_json` 验证 schema/digest 版本、payload digest、未知字段 JSON、
预算、resolved 选项、字段 consumer、资源估算和配置可读性；修改 payload 或版本会稳定失败。
[兼容读取契约](train-plan-compatibility.md)覆盖三个历史 schema-1 writer 和 schema 2–5，保留
字段存在性、旧迭代语义、旧预算与原 digest；不补造 ledger 或静默迁移检查点。
不完整的新布局拒绝。`re_admit` 是显式的真实 GPU 重新准入，产生新版本和摘要，
不修改旧 plan/checkpoint。重新读取后 `to_json` 保持原规范化文本。

## 证据

`plan.rs` / `strategy.rs` headless 测试覆盖默认解析与 round-trip、quality/preset
展开、未知字段规范化、非有限/范围/组合拒绝、不支持选项、GPU 缺失与生产
`host_test` 拒绝、预算、`num_iterations`/`max_steps` 分离、字段 consumer 账本。
Focused：`cargo test -p spirula-train --test s01_strategy_admission`、
`cargo test -p spirula-application --test s01_admit_plan`（可加
`SPIRULA_REQUIRE_RENDER_GPU=1`）。本切片未推进 project-plan，未宣称完整
PSNR/耗时门禁；S01.3 与 S02–S04 仍开放。

### S01.1 配置优先级修复（2026-11-01）

[离线生成器](../../tools/strategy-golden/README.md) 直接调用固定 pin 的
`train_apply_preset` / `train_resolve_macros` / `train_config_json_pairs`；
使用 `git archive` 编译五个已提交的 header，不修改参考源码。
[golden](../../fixtures/config/strategy-expansion.json) 记录八个可达 preset
各自的默认和五字段显式覆盖结果，共 16 × 251 个字段；Rust codec 规范化后
逐字段一致。另有全部 251 字段显式覆盖、infinity 哨兵与 round-trip 回归。
这不是完整 macro/resume/GUI 编辑或训练执行验收。

验证：2026-11-01，macOS / Apple M5 Max / Metal，使用
`SPIRULA_REFERENCE_REPO` 指向干净的固定参考 checkout，并设置
`SPIRULA_REQUIRE_RENDER_GPU=1` 执行 `cargo run -p spirula-xtask -- verify`：
**8/8 通过，106.8 秒**（fixture、文档、策略、参考基线、fmt、check、workspace
tests、clippy、diff 均通过；train admission 集成测试 14/14）。
本修复不推进 P5-F02 状态，也未验收 PSNR 或完整训练耗时。

### S00.4 参考入口拒绝规则（2026-11-07）

[共同参考 guards](reference-config-admission.md)现已接入新计划准入。历史 plan
的解码/摘要仍保留原语义，实际 worker/native owner 启动前独立检查。
`academic-baseline` 的 preset 名可解析且展开保留 Infinity，但原版默认的
`dead_criterion=either` 与 revised 关闭组合被生产 guard 拒绝；旧文中的“接受”
仅适用于 preset 解析，不能推出执行准入。显式 `dead_criterion=opacity` 后，
plan 和原版共同 guard 均通过；该显式修复不改变原始 preset 默认值。
