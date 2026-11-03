# S21/S22 先行：native owner Slint presentation bridge

P5-F02 保持当前。本切片把 opt-in
[`run_native_owner_bridge`](native-owner-session-bridge.md) 接到
application presentation 快照，并提供 headless-testable
`spirula-ui::NativeOwnerViewModel`。UI 只调用 presentation start/stop/snapshot；
不接触 `wgpu` / `GpuContext` / `PreparedDataset` / 文件系统路径。

**不**新建第二套 session 状态机，**不**替换默认 `TrainingWorker` 或既有
Slint 屏，**不**声称视觉抛光或 PSNR。正式 session `CommandPayload`/`submit`
窄接线见 [native-owner-session-cmd.md](native-owner-session-cmd.md)；基于
submit 的 UI session view-model 见
[native-owner-ui-session-model.md](native-owner-ui-session-model.md)（本 probe
仍可直接调 presentation；不关闭 P6-F01）。

## 边界

- Application：`NativeOwnerPresentation` 拥有 run lifecycle；映射
  Started / StepCommitted / Cancelled / Failed / Finished 到
  `NativeOwnerRunSnapshot`（run_id、session_tag、step/max、frame、epoch/cursor、
  loss、splats、active_sh、elapsed）。终态恰好一次；terminal 后忽略 progress。
- Start：`configure(NativeOwnerRunConfig)`（bin/test 持有 dataset path）→
  `start()` GPU，或测试 `start_cpu(request)`；拒绝未 configure、零步、空路径、
  并发 run。Stop：合作 cancel。
- UI：`NativeOwnerViewModel` 暴露 phase/status/progress 字符串与 start/stop
  回调；无 path 参数。历史 `training_preview` / presentation probe 不变。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-ui-bridge-target`：

- `cargo fmt -p spirula-application -p spirula-ui -- --check`
- `cargo clippy -p spirula-application -p spirula-ui --all-targets -- -D warnings`
- `SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-application --test native_owner_presentation`
- `cargo test -p spirula-ui native_owner`

覆盖：快照状态机与 terminal 后无 progress；configure/start/stop 拒绝；CPU
生命周期；UI 合成事件 roundtrip；可选 tiny-colmap GPU。独立审查前不跑完整
`spirula-xtask verify`。
