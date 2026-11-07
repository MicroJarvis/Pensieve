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

## 准入规则

1. `plan` digest / loaded plan 校验；`dataset_id` 与 prepared digest 一致。
2. `plan.dataset.point_count` 必须等于 prepared 源点数；不得用裸 source 估算
   代替 cap/min_init/preallocate 结果。
3. 调用方 effective `TrainConfig` 与 `plan.config` 必须 `same_values`（含 SH/SB）。
4. `ReferenceModelLayout::for_points` 给出有效 count/capacity/basis；等 K 的
   SH2/SB0 与 SH0/SB4 保持不同身份。
5. `initialization_peak_bytes` 与 `storage_payload_bytes` 均不得超过 host 预算。
6. 成功后保留完整 `features_sh` 行长与 inactive 正零；失败不发布模型，可换
   token/预算重试。

## 明确未做

- 默认 `run_gpu_dataset` / `TrainingWorker` 迁移。
- random/seed-cloud/init-ply/add-points/resume 来源优先级（S03.2）。
- 完整 schema 级把 plan 估算改为 native retained 公式（仍属 S01.3 开放项）。
- conditioning / appearance / quantization / UI。

## 验证（focused）

```sh
cargo fmt -p spirula-train -- --check
cargo check -p spirula-train
cargo test -p spirula-train --test native_production_init -- --nocapture
```

覆盖：正常 source below cap + 高阶 SH/SB + preallocate；source above cap；
preallocate=false；min_init 扩展；plan point_count 失配；等 K 基失配；
取消/预算失败后重试；owner 步消费同一布局事实。
