# S08/S09：受限原生模型 owner 训练步适配器

后续 [同尺寸 split-batch](native-split-batch.md)扩展多图事务与完整来源事件；本页单图契约的未支持项以该扩展的明确准入为补充。
P5-F02 保持当前。本切片提供可被测试/窄 CLI 边界调用的
`NativeModelOwnerStep`：绑定 `PreparedDataset` 身份、`TrainPlan` digest、
`ReferenceSplatModel`、`NativeFp32StepLifecycle` 与 opt-in
`SamplerTraceBoundary`，对已加载的 prepared RGB 帧执行一步
forward → configured RGB/YUV/SSIM/多尺度 loss → backward → lifecycle pre-step GPU/CPU 更新。
FT3 由 `NativeTrainingWorker` 持有正式配置化训练的 owner 和步数上限。
显式检查点和 `--out` 路径继续使用历史 `GpuTrainingStep`。
参见 [FT3 原生训练 worker](ft3-native-training-worker.md)。

[异尺寸 uniform split-batch](native-heterogeneous-batch.md)扩展多尺寸 group/tail packing；
v4 保留同一事务、完整来源和 sampler profile，未改事件字段或 checkpoint 格式。

## 边界

- Owner：`spirula-train::NativeModelOwnerStep`（契约标签
  `native-model-owner-step-v4`）。
- 初始化经 [native-production-init](native-production-init.md) 绑定
  prepared/plan 身份与 SeedLayout 事实后再移交 `ReferenceSplatModel`；拒绝
  `primitive!=3dgs`、量化/fused、active progressive resolution、非 per-splat、身份失配、
  非 pinhole/缺 pose·intrinsics/退化未位姿序列。
  [FT2 默认调度](ft2-initialization-schedule.md)允许 resolution=false 时的默认
  `progressive_splat_budget=true`，与原版一致不解析其 dormant 文本、不降低
  预分配容量；实际 owner 的 growth cap 以真实模型 capacity 为上界。
  forward/update 共用组合后的 LR/SH/refinement/noise 调度，只在成功提交后
  推进 logical step。配置化 B1 路径的 FP32 refinement 接入及其验收边界见
  [FT5 owner 切片](ft5-default-refinement.md)。
- **Setup 主机准入**（`NativeOwnerSetupBounds`）：在 `try_new` 完成配置/身份/
  batch 校验之后、调用 `native_production_initialize` 之前，按
  `ReferenceModelLayout` / `SeedLayout` 做无分配分项预算。`for_layout` /
  `for_points` 仍只覆盖 model/optimizer/lifecycle/sampler/trace；正式、
  `try_new` 与 owner bridge 经 `with_prepared_input` /
  `with_plan_config_bytes` / scratch 扣除并入 IO prepared 输入与常驻
  plan/config/prepared-digest 拷贝（typed shell + String/Vec/UnknownField/
  FieldConsumerBinding/Option<String> capacity；公开
  `image_identity_bytes() -> u64` 不变）。临时 `plan_loaded` 在 setup/model
  初始化前 drop。`setup_peak = prepared_input + plan_config +
  max(init, simultaneous_without_live)`；`retained_step_owner_bytes` 与
  B1/split-batch/fixed-view 共用该 live 元数据。FT1 进一步准入
  plan.validate/digest、loader 元数据、parse/prepare 与步内阶段峰值，
  见[生命周期契约](owner-memory-admission.md#ft1-native-setup-admission)。
  计费限于可检查的受管 typed payload；Arc 控制块、opaque BTree 节点、
  allocator/RSS、线程栈和驱动内部存储不在契约内。appearance、
  growth、persistence 与默认 medium 执行仍待后续 FT 阶段。
- 在初始化模型、生命周期或 sampler 前，完整 251 字段有效配置必须与
  `plan.config` 同值；复用 `TrainConfig::same_values`，包括 optional 和浮点
  bits（区分正负零）。调用者传入 preset/macro 展开后的配置；owner 不重新
  展开，不允许用同一 plan digest 更换初始化、LR horizon、正则或颜色配置。
  既有 loss/sampler 专用错误保留，其余失配返回
  `IntegrityMismatch / plan.config`。这不是已支持所有字段的声明。
- **提交顺序**：`admit_commit_success`（可失败 sink 准入 + cancel）在 GPU/CPU
  update **之前**；update 成功后 `publish_commit_success` 仅推进 sampler/
  committed_step，无 sink I/O、无 cancel。sink OOM/oversized/cancel 不会启动
  update；update 失败则 `retract_commit_admit` 再 abort。生产路径不克隆
  full-capacity ages 快照。
- 成功发布后才推进 sampler cursor（及必要的 epoch 回绕）与 lifecycle
  ages/logical_step；cancel/OOM/submit/timeout/预算/非有限 loss 在提交前使
  model/ages/sampler/trace commit 不变。accepted timeout settle 后重试不加双龄、
  不双消费帧。
- 全容量 radii；host/device 预检计入 model/lifecycle/trace/forward/loss/
  target/grad/staging；成功或失败后 GPU accounted `current_bytes==0`。
- B1 loader **分阶段**主机账本：步前（epoch/issue/decode 前）仍预检
  `retained_step_owner_bytes + indexed_payload_bound_bytes`（默认
  `2*cache_cap + in_flight_cap`，含 decode 重叠包络）。同步 `next_batch`
  之后、进入 forward/loss/update 图之前，经 IO
  `quiescent_retained_payload_bytes` 确认无 queue/pending/in-flight，再只扣除
  **实际 cache capacity + Owned `LoadedRgbFrame.rgb` capacity** 一次。
  两阶段取各自峰值语义，不是把 decode 包络贯穿整图。前提：native owner
  独占调度且不调用 prefetch。B>1 / fixed-view 仍保守使用 indexed 包络。
  `retained_step_owner_bytes` 已含 prepared 输入；`indexed_payload_bound_bytes`
  包含 loader typed 元数据与 cache/decode 包络，不重复计
  `image_identity_bytes`。默认 loss 分配前若 cache 挤占计算预算，只淘汰
  quiescent、未被 pin 的 LRU RGB；以实际 drop 的 capacity 增加后续
  loss/score/backward/update 余量，owned RGB 与元数据继续计费。不提高预算，
  不含 appearance/growth 或进程 RSS。
- CPU 路径接受显式 device-bias；不声称纯 host Metal bit 身份。比较门限沿用
  FP32 更新门禁 `2e-5+3e-5*|ref|`。

[原生 uniform/B1](native-uniform-schedule.md)已替换此 opt-in owner 的旧 SplitMix
发号，要求非零 seed、CPU/no-validation issue profile；默认 DISK 等价仍未验收。

[Render-floor batch 推导](native-render-batch-policy.md)扩展 uniform profile 的
可见性分位数/cap 消费；只读预检在初始化前完成。

## M3.5 Deficit 采样快照

正式 FP32/B1 owner 在同步 issue-ordered 边界提供
`deficit_sampler_snapshot(max_snapshot_bytes, cancel)`。不透明快照复用 IO sampler
状态，保存 MT64、分组顺序和边界、批次端点、实际裁剪后的 epoch 与游标、提交步和
completion/consume 序号，以及 owner 已提交和已发布的两张 view stats 表（含留出视角）。
固定 C++ `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`src/data/DataManager.cpp:1996` 在阶段切换前先洗牌再截断。
`src/engine/EngineDataManager.cpp:333` 在每个正的 100 步边界发号前发布 stats。
因此快照保存实际排列及两张表，避免恢复时重建 epoch 或从已提交表推断已发布表。

捕获在分配前检查调用者的增量预算和 owner 的总主机预算。
`retained_host_bytes()` 给出每份快照的 typed payload 费用，调用者负责累加
同时持有的快照。捕获拒绝在途 trace、loader 工作或并发固定视角读取。
`restore_deficit_sampler_snapshot(snapshot, cancel)` 消耗快照，要求 prepared 输入、
plan、seed、trace profile 和已提交步匹配，并在替换前核验旧状态与快照
同时驻留的预算。拒绝时保留目标状态。成功时复用原 trace ring，从保存的序号
记录后续事件。调用者负责配对同提交边界的模型、优化器和其他训练状态。
P5-F05 负责落盘和新进程恢复。

## 仍开放

`spirula train` 默认 medium 执行、densify、checkpoint/resume、量化/fused、
S09 常驻设备、UI/默认 worker 切换、正式 PSNR/耗时门禁。cap32/SH1 诊断配置
不能表达默认 medium。FT1 的受限正式入口、分阶段预算与原尺寸 Truck
验收见[FT1 记录](ft1-input-split.md)，不关闭 P5-F02。

应用侧有界多步桥接见
[native-owner-session-bridge.md](../phase-6/native-owner-session-bridge.md)
（opt-in；不替换本适配器或默认 worker）。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-worker-owner-target`：

- `cargo fmt -p spirula-train -- --check`
- `cargo clippy -p spirula-train --all-targets -- -D warnings`
- `SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-train --test native_model_owner_step`

覆盖：prepared tiny-COLMAP 构造与拒绝；真实 GPU 一步 + CPU(device-bias)
对照；两步年龄/trace；cancel；OOM/submit/timeout→settle→retry；host/device
预算拒绝；injected commit-admit sink OOM 不启动 update。无适配器时 GPU 测试
跳过；`SPIRULA_REQUIRE_RENDER_GPU=1` 下必须失败。独立审查前不跑完整
`spirula-xtask verify`。

追加的 regularizer owner 回归覆盖同一初态的 B1 与同尺寸 B2：有效的
opacity/scale/quaternion/screen 配置会改变 optimizer moments，均保持相同的
frame IDs、full-capacity ages 和资源归零；B2 使用各视图 full-capacity
normalized radii 的 max 结果。当前仍是 opt-in owner 证据，默认 worker、量化/fused
路径和完整多阶段训练未切换。

## Raw raster 诊断事务

[步内绑定](native-owner-score-binding.md)复用真实 forward/loss 产生 Max/Sum/Avg raw 统计，
与模型更新一起提交；来源为更新前 model/frame/logical step。旧任意状态发布接口
保留但明确拒绝。未应用 conditioning，不能代替生产 refinement score。

## S01：完整有效配置绑定修复

参考 pin `9a24f099` 的 `TrainerCore.cpp::seed_splats`（230 起）和
`build_step_config`（555 起）使用同一有效 `TrainConfig`；既有
[seed oracle](../../tools/seed-golden/README.md)及
[schedule oracle](../../tools/native-step-schedule-golden/README.md)分别固定
初始化和调度字段的实际数值 consumer。Rust 的独立配置参数和签名 plan
是 Rust 的准入边界，不能由两个不同有效配置分别驱动。

旧代码只核对 primitive、loss 和采样字段；新回归在修改 `scale_init` 后
仍能用原计划成功构造，先实际复现失败。修复不增加序列化字段、估算公式、
GPU buffer 或运行时依赖，也不修改历史计划/检查点；相同有效配置的成功
路径和既有 typed error 保留。完整比较借用两个配置，不新增模型副本或
全量 JSON 编码。

回归覆盖 15 项初始化、容量/SH、LR/horizon/iterations、正则、颜色、optional、
signed-zero 与暂未消费字段的失配；覆盖 synthetic preset 原始输入拒绝而
materialized 配置接受。application 既有服务同样拒绝 LR 失配，只排放
Started→Failed(0)，没有 StepCommitted、没有第二终态。真实 GPU 原有正常更新、
失败后 settle/retry、跨 epoch 和 split-batch 测试继续运行。

2026-11-07 / macOS / Apple M5 Max / Metal：owner focused **18/18**、application
bridge **9/9**；固定参考 checkout、`SPIRULA_REQUIRE_RENDER_GPU=1` 下运行
`cargo run -p spirula-xtask -- verify`，最终 **8/8 通过（213.4 秒）**，workspace
tests 204.9 秒；110 fixtures / 8 formats、75 features / 109 docs / 696 links / 26
error codes。首轮 workspace tests 通过，但新增测试的复杂类型被 clippy 拒绝；
提取局部类型别名后，focused clippy 及上述完整复跑均通过。未放宽数值或失败门槛。
