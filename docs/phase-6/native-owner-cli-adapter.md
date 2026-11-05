# S21 先行：opt-in `train-native-owner` CLI adapter

P5-F02 保持当前。本切片在 `spirula-cli` 增加窄的 opt-in 命令
`train-native-owner`，经 application 的
[`run_native_owner_bridge_from_dataset`](native-owner-session-bridge.md)
加载/prepare COLMAP、准入 TrainPlan、跑有界 GPU owner 步，并把类型化
JSON lines 写到 stdout。

**不**替换历史 `train`（capabilities 仍标 `unavailable: train`），**不**在
CLI 内直接依赖 `spirula-io` / `spirula-gpu` / `spirula-train`，**不**声称
完整 eval/checkpoint/正式 session CommandPayload。受限 PSNR 入口见
[终点留出诊断](../phase-5/native-endpoint-eval.md)。

## 表面

```text
spirula train-native-owner --dataset <colmap-dir> --steps <n> [--seed <n>] [--eval-index <sorted-frame-index>]
```

- stdout：稳定 JSON lines — `Started` / `StepCommitted` / 可选 `Evaluated` /
  `Finished|Cancelled|Failed`（progress 仅在 owner 提交后）。
- stderr：失败时恰好一行 `error:`（既有 DomainError 呈现）。
- 退出码：0 Finished；1 Failed/域错误；2 usage（缺参/`--steps 0`）；130
  Cancelled / SIGINT。
- 拒绝：缺失路径、未位姿序列、非 3dgs / 量化/fused/split/progressive、
  身份/预算/步数越界（经 application/owner 契约）。

## 验证（focused）

私有 `CARGO_TARGET_DIR=/private/tmp/spirula-native-cli-adapter-target`：

- `cargo fmt -p spirula-application -p spirula-cli -- --check`
- `cargo clippy -p spirula-application -p spirula-cli --all-targets -- -D warnings`
- `SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-cli --test train_native_owner`

覆盖：tiny-colmap 两步 GPU e2e；畸形路径/零步；help/capabilities 列出
opt-in 且保留 `unavailable: train`。无适配器时 GPU 测试按既有
`SPIRULA_REQUIRE_RENDER_GPU` 策略跳过/失败。独立审查前不跑完整
`spirula-xtask verify`。
