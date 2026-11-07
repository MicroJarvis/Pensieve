# S03：生产/原生初始化消费者

P5-F02 保持当前。本切片提供 opt-in 的
`native_production_initialize` / `admit_native_production_layout`：在发布
`ReferenceSplatModel` 之前，把 `SeedLayout` 的 source/distinct/count/capacity、
`ColorBasis` 与颜色空间绑定到 `PreparedDataset` 与已签名 `TrainPlan` 身份，并
按布局事实准入初始化峰值与 retained 预算。

**不**切换默认 `TrainingWorker`，**不**改写历史 `run_gpu_dataset` 的
SH0/f64 `TrainableSplat` 路径，**不**把原生张量降级为 legacy splat。

## 入口与契约

- 契约标签：`native-production-init-v1`（`NATIVE_PRODUCTION_INIT_CONTRACT`）。
- Owner：`spirula-train::{admit_native_production_layout,native_production_initialize}`。
- 产出：`NativeProductionInitialized`（身份 + 六组 f32 SoA 模型）；模型契约仍为
  `reference-f32-soa-v2`。
- [`NativeModelOwnerStep::try_new`](native-model-owner-step.md) 在构造模型时消费
  本入口，使受限原生步看到真实的 cap/preallocate/basis 事实。
- Schema 6 计划额外签名 [`NativeInitPlanFacts`](owner-memory-admission.md)；
  `admit_native_production_layout` 与计划准入共用同一
  `ReferenceModelLayout` 事实，初始化峰值/retained 数值精确一致，且在大分配前计算。

## 准入规则

1. `plan` digest / loaded plan 校验；`dataset_id` 与 prepared digest 一致。
2. `plan.dataset.point_count` 必须等于 prepared 源点数；不得用裸 source 估算
   代替 cap/min_init/preallocate 结果。
3. 调用方 effective `TrainConfig` 与 `plan.config` 必须 `same_values`（含 SH/SB）。
4. `ReferenceModelLayout::for_points` 给出有效 count/capacity/basis；等 K 的
   SH2/SB0 与 SH0/SB4 保持不同身份。
5. `initialization_peak_bytes` 与 `storage_payload_bytes` 均不得超过 host 预算。
6. Schema 6 计划若携带 `native_init`，必须与本次布局/峰值/retained 逐字段相等。
7. 成功后保留完整 `features_sh` 行长与 inactive 正零；失败不发布模型，可换
   token/预算重试。

## 与计划预算的关系

- 默认 worker 的 SH0/f64 参数、双 moments、梯度、快照等仍由 schema 5/6 的
  step estimator 计费，写入 `host_peak_bytes`；`resolve_train_plan` 仍只按该
  step 峰值对 `PlanBudget.host_bytes` 做 **legacy 执行准入**，不把 native
  opt-in 预算拒绝写成 resolver 已完成。
- Schema 6 **签名** native 初始化布局/预算事实；`admit_native_production_layout`
  在大分配前同时校验 plan 与 caller 的 host 上限，并要求与签名事实精确一致。
  不与互斥的 legacy step 载荷相加，也不用 native retained 替换仍在运行的
  legacy 参数/moments。
- 本切片闭合的是计划/owner 布局与初始化预算事实一致性；native 全生命周期与
  专用执行准入仍开放，不宣称完整 S01.3。

## 明确未做

- 默认 `run_gpu_dataset` / `TrainingWorker` 迁移。
- random/seed-cloud/init-ply/add-points/resume 来源优先级（S03.2）。
- 完整 S01.3 同时存活账本（loader/增长/appearance/量化/编码快照等）。
- conditioning / appearance / quantization / UI。

## 验证（focused）

```sh
cargo fmt -p spirula-train -- --check
cargo check -p spirula-train
cargo test -p spirula-train --test native_production_init -- --nocapture
cargo test -p spirula-train --test native_plan_budget -- --nocapture
```

覆盖：正常 source below cap + 高阶 SH/SB + preallocate；source above cap；
preallocate=false；min_init 扩展；plan point_count 失配；等 K 基失配；
取消/预算失败后重试；owner 步消费同一布局事实；schema 6 计划与 owner 峰值/
retained 精确一致；legacy `model_parameter_bytes` 不被 native retained 替换；
`native_peak > step_peak` 下 plan/caller 精确与少一字节拒绝。

## Lead 独立门禁（本切片候选）

Lead 在候选 worktree 上独立执行（非 `aa87329` 历史记录、非 Cursor 自报首轮）：

```sh
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

- 退出码 **0**；**verify 9/9 通过，188.4 秒**（workspace tests 184.2s，fmt 0.6s，
  check 0.2s，clippy 0.3s，diff 0.0s）。
- fixtures **315** 文件 / **13** format checks；docs **75** features /
  **127** files / **842** links / **26** error codes；policy **9** members /
  **19** path edges；reference source identity **1837** 文件、固定
  `9a24f099…` 通过（源码身份，不认证 build/binary）。
- 相关 suite：`native_plan_budget` **5/5**、`native_production_init` **9/9**、
  `plan_compatibility` **11/11**、`owner_memory_admission` **7/7**、
  S01 admission **15/15**。
- 环境：`target`/`rustc` host `aarch64-apple-darwin`；`SPIRULA_REQUIRE_RENDER_GPU=1`。
- DSH job：`bash-9a403daea7524ab5`。

范围：schema 6 native-init 布局/预算事实一致性 + schema 5 `gpu-loss-v5` 真实
writer 兼容读取。本页不宣布完整 S01.3、S00 或 P5-F02 完成。
