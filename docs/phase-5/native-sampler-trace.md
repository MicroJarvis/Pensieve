# S04.2：受限生产 sampler 发号/完成/消费/提交 trace

P5-F02 保持当前。本切片在既有 `spirula-io::SamplerState` 边界上记录并回放
**Issued / Completed / Consumed / CommittedSuccess**（及 Abort）四类事件，对照
固定 `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`DataManager::next_train_step`。它不是完整 deficit/group/progressive 会话对齐，
也不切换默认 `TrainingWorker`。

## 边界

- Owner：`spirula-io` 的 `SamplerTraceBoundary` + `BoundedSamplerTraceSink`；
  `spirula-train` 仅再导出，调用方显式接入。
- 成功提交才推进 `SamplerState` 游标与 `committed_step`；失败/取消/Abort 不推进。
- **Sink 原子性**：`issue` / `complete` / `consume` / `commit_success` / `abort`
  均先 `sink.push`（或等价准入）成功，再发布边界状态。sink 因超 budget /
  事件过大失败时，`sampler`、`committed_step`、`in_flight`、completion/consume
  集合与 sequence 均保持不变；`abort` 失败时 open step 仍保持 open，可重试。
- `completion_seq` / `consume_seq` 使用 `checked_add`；溢出拒绝，不静默回绕。
- `CompletionPolicy::IssueOrdered`：完成与消费跟随发号序（CPU sync materialize）。
- `CompletionPolicy::DiskReadyQueue`：允许对已发号帧乱序完成；消费跟随完成序。
  **不得**把 DISK OOO 标成 issue-order 参考等价；Rust 有序预取仍是显式增强。
- 准入拒绝未覆盖的 `deficit_sampling`、`has_resolution_stages`、`divisor<=0`。
- Trace sink 有事件槽与 host 字节上界；畸形 frame、重复 complete/commit、游标/
  epoch 失配在发布前拒绝。

## 原始对照

工具 [native-sampler-golden](../../tools/native-sampler-golden/README.md) 链接
pinned `csrc_portable` 对象，调用 exact `DataManager::next_train_step`：

- CPU `cache_images=cpu`、seed42、batch2：issue 序与 complete/consume 同序。
- DISK 同 seed/batch：同批 issued frames 上标注 ready-queue OOO complete/consume
  （`publish_if_done` 语义）；不是完整 EngineDataManager 会话观测。

有界 fixture：`fixtures/train-optim/native-sampler-trace.json`
（schema `spirula.native_sampler_trace.v1`）。大型 archive/binary 留在外部
oracle 根目录，不进 Git。本切片不需要 GPU，也不声称 PSNR/训练完成。

## 仍开放

完整 uniform/deficit/size-group/progressive 生产路径、默认 worker 切换、跨
epoch RNG 恢复、S04.3 reduction、正式质量/耗时门禁。不推进 P5-F02。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-sampler-target`：

- `cargo fmt -p spirula-io -p spirula-train -- --check`
- `cargo clippy -p spirula-io --all-targets -- -D warnings`
- `cargo test -p spirula-io --test native_sampler_trace`

覆盖：golden CPU commit 一次推进、DISK OOO、cancel、retry、malformed、bounded
sink、fixture provenance；sink OOM/oversized-event 下 commit/complete/consume/
abort 不半发布；completion/consume sequence overflow 拒绝。独立审查前不跑完整
`spirula-xtask verify`。
