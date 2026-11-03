# S21/S22 先行：native owner session integrity repairs

P5-F02 保持当前。本切片修复 formal CommandPayload / UI session model 路径上的
真实完整性回归（契约仍为 `native-owner-session-cmd-v1` /
`native-owner-ui-session-model-v1`）。**不**新建第二套 SM，**不**关闭
P6-F01/P6-F03。

## 修复边界

1. **事件归属**：`NativeOwnerSessionModel` 只应用匹配
   `session_id` + `active_start` command（及可选 run_id）的
   Started/Step/Progress/Completed；不采纳 `snapshot.active_command`（可能是
   Preview/Probe）。`start` 重置全部 run 字段，仅保留 config / resync_count。
   运行中 `configure` 拒绝；路径/tag 在保留前做字节上限校验。
2. **gap 恢复**：发现 seq gap 时用 **pre-gap cursor** 做 `replay`，再对 live
   batch 去重；不在推进 cursor 后再 replay（否则丢失的 Started 不可恢复）。
   Watermark 只随 **已重放 control** 与 **已消费 live** 推进。Progress-only
   gap 允许对当前 env（可替换 Step/Progress，或 batch 内已持有的 control）
   应用并前进；**禁止**用分离的 `app.snapshot()` 抬高水位（replay∥snapshot
   非原子，会跳过未重放 control，并丢弃当前 batch 尚未应用的 owned Step）。
   不从 Step 伪造 Started。`command_result` Expired → Failed（terminal cache
   loss），不编造进度。
3. **通知队列**：`Notifier` 在 `try_send` Full 时 **丢弃新事件**（保留已排队
   的），不是 drop-oldest。慢消费者 + capacity 1/2 尾部全丢 NEW 时没有下一
   live 事件暴露 gap；progress-only 还可能把 `last_seq` 抬过 Started。
   `command_result` Ready **不得**直接 apply terminal：须先对
   `terminal.seq` 之前做有界 control 恢复（`recover_controls_before`），再
   apply。恢复 cursor 在 **本次 start 提交前** 冻结（`run_recover_cursor`），
   **禁止**从 seq 0 重放——否则先前 run 控件过期会 `ResyncRequired` 只剩
   terminals，把仍保留的当前 Started 当成已丢。boundary 自身过期时改为读取
   仍保留的 ring 条目并推进 recover cursor，勿把旧 run 过期当当前 Started
   过期。验收要求 `started_seen`；私有/独立 harness 在 worker 结束后一次
   poll；连续启动 + `control_history_capacity=8` 也须每次 Started。
4. **Sticky stop**：`NativeOwnerStop` 在 presentation 仍 Idle（`start_work`
   未跑）时设置 `pending_native_owner_stop` 并 `cancel.request`；`start_work`
   见 sticky 则直接 Canceled。验收必须为 `Cancelled`，不能用 `Finished`
   掩盖丢 stop。sticky / forwarder 的 `Canceled.reason` 取
   `cancel.reason().unwrap_or(User)`，保留首次取消原因（Shutdown 不得写成
   User）。Pause/Resume 在 native owner 运行中 `UnimplementedOption` 拒绝
   （避免 UI 显示 Paused 而训练仍继续）。
5. **生命周期**：session 持有 forwarder `JoinHandle`；终态后 join；Drop/
   Shutdown cancel + join + `presentation.close()`。去掉 600s 伪造终态。
   Presentation worker 只持 `Arc<Shared>`（不持 Presentation、不跑 Drop）。
   用 `external_handles` 计数外部 handle：临时 clone / forwarder 结束不得
   cancel 有效 run；**仅最后一次 external release** 才 `close`/cancel/join。
   clone-drop 回归须实际 `cancel.check` / 断言未取消（忽略 token 时误
   cancel 仍可能 Finished）。
   Snapshot 可能在 `active=false` 之前已是终态；forwarder 必须
   `await_worker_drained`（等 worker drained/join）后再发 session
   `RunTerminal`，否则立即 restart 会撞上仍 active 的 worker。独立
   presentation probe 兼容保留。

## 仍开放

完整设计屏、默认 worker 切换、真正 Pause、checkpoint/resume、eval/PSNR、
S09 常驻。Session 只读暴露 `native_owner_snapshot()`；standalone
`NativeOwnerPresentation` 仍可直接构造（兼容 / 单测），产品 UI 走 session
model / mailbox，不经可变 presentation handle 绕过 submit。

## 验证证据（2026-11-03）

`CARGO_TARGET_DIR=/private/tmp/spirula-native-session-integrity-target`：

- `cargo fmt -p spirula-application -- --check`
- `cargo clippy -p spirula-application --all-targets -- -D warnings`
- `cargo test -p spirula-application --lib native_owner`

独立审查在不调用私有测试 helper 的外部 harness 中先复现容量 1 漏 Started、
第二次启动受旧历史过期影响、Shutdown 原因被写成 User；修复后容量 1/2
各连续三次启动均恢复 Started，连续五次立即停止均 Canceled/Ready，
历史过期且终态保留时不伪造 Started，终态也过期时明确 Failed。

在 Apple M5 Max / Metal 上执行唯一完整入口，设置
`SPIRULA_REFERENCE_REPO` 指向固定参考 checkout、
`SPIRULA_REQUIRE_RENDER_GPU=1`：**8/8 通过，270.8s**。
fixtures 89 文件 / 8 格式，docs 75 功能 / 94 文件 / 584 链接 / 26 错误码；
reference baseline、fmt、check、workspace tests、clippy、diff 均通过。
application lib 38/38，native owner session command 9/9；UI 和真实 GPU
路径包含在 workspace tests 中。之前未修复的主分支集成门禁为 8/8、152.9s，
不能替代本次修复门禁。耗时是验证过程，不是训练性能基准。

本次仅修复会话完整性，P5-F02 继续为当前；未证明最终 PSNR/完整训练耗时目标。
