# P5-F01：训练 worker 与 step 调度

状态：**进行中**。独立 worktree 基线 `7f5e699`；owner `spirula-train`。

## 参考与边界

固定 C++ `9a24f099…` 的 `src/app/TrainerCore.cpp:1616-1660,1738-1863`
是 step loop、GPU 错误和 progress 的行为参考；`src/app/gui/TrainRunner.h`
记录线程生命周期和 step 边界的 pause/stop。Rust 保留零起始执行 step，
向用户报告已提交 update 数；application 仍是唯一 session owner。

`TrainingWorker::new` 消费已验证 TrainPlan、ParsedDataset 和有界 loader 配置。
`advance` 执行至多一步；`run` 在调用者现有线程循环，返回终态结果并以
`SyncSender::try_send` 发送可丢弃进度。没有新增 session/thread/channel
框架。`TrainingStep` 是 fake 与真实 GPU step 的共同边界；P5-F02 实现
loss/Adam 后使用此接口。此功能没有训练 CLI 命令，没有参数优化能力声明。

`WorkerEvent::training_progress` 把 train 进度映射到原有 application mailbox，
保留 owner 分配的 run ID 和调用者 command ID。原有 owner 检查迟到事件并
维护事件历史；scheduler 不处理 session 准入、Pause/Resume/Stop/Shutdown。
owner 可在每次 `advance` 之间暂停，取消 token 直接进入加载/执行路径。
完整训练命令入口仍按 P5-F07 / P6-F01 接入。

## 调度、提交与失败

- 实际 batch 大小显式指定，必须为正且不超过 plan 上限。末尾 batch 可以
  较短，不跨 epoch；继续复用 P3-F08 的 seed、shuffle 和可序列化 sampler。
- 在 sampler 副本上加载全部 batch；解码、取消或执行 `Err` 不提交游标。
  解码失败可修复文件、`retry_failed_frame` 后重试同一 batch。cache 的命中
  和预取状态可变化，但训练采样边界不变化。可选的
  [`SamplerTraceBoundary`](native-sampler-trace.md) 在同一 `SamplerState` 上分报
  issue/complete/consume/commit；默认 worker 路径不自动接入，DISK OOO 不得标成
  issue-order 等价。独立的
  [`NativeModelOwnerStep`](native-model-owner-step.md) 可在测试/窄 CLI 边界调用
  原生 model+lifecycle 一步，不替换本 worker。
- `TrainingStep::execute` 的 `Err` 要求模型/优化器未改变；`Ok` 仅在完整更新
  已提交后返回。晚到 cancel 不得把已提交更新变成 `Err`。scheduler 收到
  成功先提交 sampler/step，下一边界再观察 cancel；最后一步成功优先于晚到
  cancel。P5-F02 必须在模型发布前完成有限值和预算校验。
- 成功返回非有限 loss 或超过 splat cap 属于 kernel 违约，已确认的 step
  仍计数以免重复更新，但 worker 锁定失败并拒绝继续；不能用重试掩盖未知模型。
- evaluation 在间隔或最终 update 后给出 `evaluate_due`，实际评估由 P5-F04
  实现。LR、SH warmup 和优化器 schedule 属于 P5-F02，不在这里复制。
- 进度满队列或接收端断开只增加 dropped counter。最终进度由返回值保留，
  错误时可读 `latest` / `completed_steps`；没有强行发送 terminal 的阻塞路径。

P5-F02 的 `CpuTrainingStep` 与 `GpuTrainingStep` 在执行入口校验
`StepSchedule.step == AdamState.step`；迟到或重复的 schedule 返回 `InvalidState`
并在任何前向/更新前终止，避免 sampler 已提交到错误逻辑步。完整的 LR/SH warmup、
eval/save/refine 触发仍待 S04.1 的后续接入。生产构造器使用默认
`AdamOptions` 时，step 会从已签名 `TrainPlan.config` 解析 means/scales/quaternion/
opacity/DC 学习率，并按 `step/lr_max_steps` 与 final-LR 做几何调度；显式注入的
AdamOptions 仍是诊断/测试覆盖的固定选项。

## 校验和资源

入口校验 plan digest 和 typed resolved/config 一致性、数据集维度/点数/划分
数量、索引范围和重复。`eval_mode=all` 保留 C++ train/eval 共用帧的行为；
train/validation 不允许重叠。dataset ID 是 owner 提供的逻辑标识，本功能不
把摘要相同等同于文件内容相同；内容/恢复匹配由 P5-F05 负责。

batch RGB8、path 和 frame records + cache cap + decode in-flight cap + 两份
sampler indices + 4096 B 余量作为 worker payload 上界，并取至少
`frames.len()+4096` 以包含 split 验证 bitmap。聚合预检在创建 decode workers
之前完成；剩余 host 预算写入 StepSchedule，供 kernel 核算模型/Adam/梯度/
saved-forward。caller 移交的 plan/parsed metadata、codec 内部峰值、分配器和
OS RSS 不属于 payload 指标；不是全进程内存保证。P3-F08 的 decode 内部
限制和不可抢占说明保留。

## 证据

`SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-train --test worker
-- --nocapture` 覆盖 batch/epoch、采样重试、提交前后取消、最终步优先级、
满队列、断开、非法输入/预算/结果和真实 GPU 前向诊断。诊断使用相同
TrainingStep 接口消费实际加载 RGB8 和相机，执行 GPU forward 并比较 target，
**没有更新模型**。首个样本 Apple M5 Max / Metal，3 次图像投递、2 step，
host wall 98 ms，worker payload 上界 2120072 B，GPU accounted 峰值
199200 B，退出 current0；不是训练吞吐或收敛证据。

application 的 `training_progress_uses_existing_owner_and_late_run_filter`
验证真实 train progress 适配进入原有 owner，Stop 后旧 run 事件计入 stale
丢弃计数。完整唯一 verify 结果在收尾时记录。
