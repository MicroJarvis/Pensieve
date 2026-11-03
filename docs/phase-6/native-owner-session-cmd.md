# S21 先行：formal native owner CommandPayload / session adapter

P5-F02 保持当前。本切片把已验证的
[`NativeOwnerPresentation`](native-owner-ui-bridge.md) /
[`run_native_owner_bridge`](native-owner-session-bridge.md) 接到正式
`ApplicationService::submit` 邮箱（契约 `native-owner-session-cmd-v1`）。

**不**新建第二套 session 状态机，**不**替换默认 `TrainingWorker` / 历史
`train`，**不**声称 checkpoint/resume、densify、eval/PSNR、常驻 GPU 闭环或
完整 Slint 设计屏。也不关闭 P6-F01。

## 边界

- 命令：`CommandPayload::NativeOwnerStart { dataset_path, max_steps, seed,
  session_tag }` 与 `NativeOwnerStop`。路径与步数由 application 拥有；Slint
  仍不接收 `PathBuf` / `GpuContext` / `PreparedDataset`。
- 准入：经既有 `submit` 校验、命令历史字节上限、Idle|Ready 状态机、
  互斥 mutating 在途拒绝（`CommandInFlight`）。零步 / 空路径 / 空 tag 拒绝。
- 执行：复用 `NativeOwnerPresentation::configure`+`start`（GPU）或测试
  `start_cpu`；独立有界 forwarder 线程把 snapshot 映射为
  `WorkerEvent::{NativeOwnerStarted,NativeOwnerStep,Progress,RunTerminal}`，
  再进入既有 progress/result mailbox → `Event` / 终态。
- 事件：`Event::NativeOwnerStarted`（控制历史，契约 id =
  `native-owner-session-cmd-v1`）与 replaceable `Event::NativeOwnerStep`；
  终态恰好一次（Completed / Canceled / Failed）；terminal 后无 progress。
- Stop：`NativeOwnerStop` 在无活动 start 时 `InvalidState`；在途时合作
  `presentation.stop()` + sticky cancel（admission 早于 `start_work` 仍生效）；
  控制命令自终态，run 终态仍属 Start。通用 `Stop`/`Shutdown` 也会调用
  presentation stop。Pause/Resume 在 native owner 运行中拒绝
  （`UnimplementedOption`）。完整性细节见
  [native-owner-session-integrity.md](native-owner-session-integrity.md)。

## 仍开放

完整 P6-F01 业务集成、默认 worker 切换、checkpoint/resume、eval/PSNR、
S09 常驻、完整 Slint 导航/设计屏。基于 submit 的 UI session view-model 见
[native-owner-ui-session-model.md](native-owner-ui-session-model.md)。CLI
窄入口仍见 [native-owner-cli-adapter.md](native-owner-cli-adapter.md)。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-command-session-target`：

- `cargo fmt -p spirula-application -p spirula-cli -- --check`
- `cargo clippy -p spirula-application -p spirula-cli --all-targets -- -D warnings`
- `cargo test -p spirula-application --test native_owner_session_cmd`
- 可选：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-application --test native_owner_session_cmd optional_gpu`

覆盖：校验拒绝、并发 start、stop-before-start / stop-after-terminal /
重复 stop、CPU mailbox 生命周期与单终态、合作 cancel。独立审查前不跑完整
`spirula-xtask verify`。
