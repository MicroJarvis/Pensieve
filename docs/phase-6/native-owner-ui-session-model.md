# S21/S22 先行：native owner UI session view-model

P5-F02 保持当前。本切片把
[`NativeOwnerStart`/`Stop` submit 路径](native-owner-session-cmd.md) 接到
Slint 可用的 session view-model（契约 `native-owner-ui-session-model-v1`）。

**不**新建第二套 session/training 状态机，**不**替换默认 worker，**不**声称
完整设计屏 / checkpoint / densify / eval/PSNR / 常驻 GPU。也不关闭
P6-F01/P6-F03。既有 presentation probe
[`NativeOwnerViewModel`](native-owner-ui-bridge.md) 保留兼容。

## 边界

- Application：`NativeOwnerSessionModel` 持有 `Subscription` + 有界 view
  cache；host `configure(NativeOwnerHostConfig)` 拥有 dataset path；
  `start`/`stop` 只经 `ApplicationService::submit`；**不**调用
  `NativeOwnerPresentation::start`。
- `poll`/`refresh`：drain live events；seq gap 时用 **pre-gap cursor**
  `replay`（见 [native-owner-session-integrity.md](native-owner-session-integrity.md)）；
  事件按 session+command 归属；Started 与终态各一次；terminal 后忽略
  progress；不从 Step 伪造 Started。
- 通知 fanout：**满队列丢弃新事件**（非 drop-oldest）。
- UI：`NativeOwnerSessionViewModel` 暴露 phase/status/progress 与
  can_start/can_stop 等标量/`SharedString`；Slint 回调无 path；
  `configure_host` 仅 host/bin/test。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-ui-session-model-target`：

- `cargo fmt -p spirula-application -p spirula-ui -- --check`
- `cargo clippy -p spirula-application -p spirula-ui --all-targets -- -D warnings`
- `cargo test -p spirula-application --lib native_owner_session_model`
- `cargo test -p spirula-ui native_owner`

覆盖：未 configure / 零步 / stop-before-start；CPU mailbox 生命周期；并发
start；gap resync；UI 无 path/GPU 字段；可选
`SPIRULA_REQUIRE_RENDER_GPU=1`。独立审查前不跑完整 `spirula-xtask verify`。
