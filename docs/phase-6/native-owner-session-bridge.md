# S21 先行：opt-in native owner session bridge

[Split-batch 扩展](../phase-5/native-split-batch.md)为 StepCommitted 增加有序 `frame_indices`，`frame_index` 保留为首张；既有 presentation 只显示首张，完整列表由 typed event/JSON-lines 携带。
P5-F02 保持当前。本切片在 `spirula-application` 增加窄的 opt-in 服务
`run_native_owner_bridge`（契约 `native-owner-session-bridge-v5`）：接受已准入
的 `TrainPlan` + `PreparedDataset` 身份 + 生效 `TrainConfig`，经 AD-P6-F07-01
打开 GPU，构造 `NativeModelOwnerStep`，合作地跑有界 `max_steps`，并排放类型化
Started / StepCommitted / Failed / Cancelled / Finished。

v5：`Started` 增加 `proj_bwd_optim_requested` / `proj_bwd_optim_executed` /
`proj_bwd_optim_note`（FT6：请求 fused=true 时仍执行显式 split，不改写生效配置）。
`SetupAdmitted` 含 level-1 packed 分项，以及 growth-disabled q1 的
`logical_cap_max` / `allocated_capacity` / `growth_disabled_q1_physical_fit`。
见 [ft6-quantization-fused.md](../phase-5/ft6-quantization-fused.md) 与
[native-quantization-storage.md](../phase-5/native-quantization-storage.md)。

**不**新建第二套 session 状态机，**不**替换默认 `TrainingWorker`，**不**声称
完整 eval/checkpoint/densify/SSIM 组合/量化/常驻闭环。CLI 窄入口见
[native-owner-cli-adapter.md](native-owner-cli-adapter.md)
（`train-native-owner`；历史 `train` 仍标 unavailable）。

[异尺寸 uniform 扩展](../phase-5/native-heterogeneous-batch.md)由同一 owner 消费；
v5 保持一个终态；`frame_indices` 包括所有尺寸片段。

[Render-floor batch](../phase-5/native-render-batch-policy.md)与 owner 共享 train 的
setup 查询，transcript 在分配前按实际 B 的完整来源界限预检。

## 边界

- Owner 服务：`spirula-application::native_owner_bridge`；训练语义仍在
  `spirula-train::NativeModelOwnerStep`（见
  [native-model-owner-step.md](../phase-5/native-model-owner-step.md)）。
- UI/CLI 不得直接碰 GPU/IO；后续只经本服务或既有 session mailbox。
- Progress（`StepCommitted`）仅在 owner 提交成功后排放；取消/失败后不再排放
  progress；终态事件恰好一次，由 application 拥有。
- Preflight：`max_steps > 0` 且 ≤ plan iterations；plan digest；prepared
  `dataset_id`；config.primitive 与 resolved 对齐；host/device budgets 下限。
- Cancel：启动前 cancel → 无 Started；Started 后 / 步边界 cancel →
  `Cancelled`；GPU 步内 cancel 遵循 owner 语义（未提交则 `steps_committed`
  不增加）。
- 成功步/eval 释放 GPU accounted payload；失败 accepted timeout 结束时尝试有界 settle
  后 teardown。注入测试回收为0，不承诺持续驱动失败时可同步归零。
- [终点留出诊断](../phase-5/native-endpoint-eval.md)增加可选 Evaluated，同一 owner
  最终提交后只读 eval；事件 retention 在初始化前预检，失败不发 Finished。

## 仍开放

完整 Slint 设计屏、checkpoint/resume、正式多帧 eval/PSNR、默认 worker 切换、S09 常驻
设备。正式 `CommandPayload`/`submit` 窄接线见
[native-owner-session-cmd.md](native-owner-session-cmd.md)；Presentation/UI
probe 见 [native-owner-ui-bridge.md](native-owner-ui-bridge.md)。不推进
P5-F02 / P6-F01。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-session-bridge-target`：

- `cargo fmt -p spirula-application -- --check`
- `cargo clippy -p spirula-application --all-targets -- -D warnings`
- `SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-application --test native_owner_bridge`

覆盖：CPU 生命周期事件序；真实 GPU 两步；启动前/步边界 cancel；身份/预算/
max_steps/unsupported 拒绝；终态唯一且无失败后 progress。独立审查前不跑完整
`spirula-xtask verify`。
