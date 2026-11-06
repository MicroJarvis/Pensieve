# S09.1/S09.2：GPU 常驻优化器循环

P5-F02 保持当前。本切片在已有 `native-update` 上提供**可选**常驻 ping-pong
状态，使参数、梯度、Adam moments 与 per-splat counters 跨多次更新留在经校验的
GPU opaque handles 上。默认 [`TrainingWorker`] 路径、完整 forward/VJP 常驻、
conditioning、appearance、quantization 与 UI **未切换**。

## 入口与范围

- 契约：`native-resident-loop-v1`（`NATIVE_RESIDENT_LOOP_CONTRACT`）。
- Owner：`NativeResidentLoop::{bind,write_gradients,update,snapshot,restore,publish_to_host}`。
- 诊断入口：`resident_update_publish`（bind→1×update→publish）。
- Shader family 仍为 train 拥有的 `native-update/1/1`；gpu 只暴露 opaque
  `BufferHandle`/`DeviceHandle`/`ContextGeneration`，无 wgpu 外泄。
- 不引入第二套应用状态机；不改 `TrainingStep` 默认 Err 语义（本切片在
  resident owner 内实现 S09.2 可继续性）。

## 常驻语义

1. `bind`：预检身份/预算后把完整 pack 上传到两个 ping-pong slot，记 cold 时延与
   全量上传计数。
2. `update`：uniform 仅 128B；从 current→alternate dispatch，成功后交换 cursor；
   **不**自动 readback/commit。
3. `write_gradients`：仅覆盖每行 gradient 段；moments/params/counters 留在 GPU。
4. `publish_to_host` / `snapshot`：显式全量读回；`restore` 用于非可继续恢复。
5. Drop 两个 slot → `current_bytes` 回到基线（测试证明）。

## S09.2 失败与可继续性

| 边界 | 行为 |
|---|---|
| bind / 预检 / upload 提交前 | 可重试；host 与 resident 均未提交新状态 |
| `update` 在 `dispatch` 前失败 | 可重试（`continuable=true`） |
| `dispatch` 成功后 submit/wait 失败 | `continuable=false`；禁止假装 cursor 回滚足够；须 `snapshot`（或事先快照）+`restore` |
| 非可继续状态下的任何 update/write | `FailedPrecondition` |
| 取消 | `CancelToken` 在 bind/upload/dispatch/wait 边界检查 |

## 证据与门禁

- 1-step：resident publish ≡ staged `update_gpu` ≡ CPU（fixture 门限）。
- ≥2-step：同一梯度序列下，warm 步无全量 state 重传；publish ≡ 逐步 CPU。
- TransferStats：`full_state_uploads` / `gradient_uploads` / upload·readback·submit·wait。
- cold_bind_ms vs warm `wall_ms`。
- 资源：preflight peak；drop 后 `current_bytes→0`。
- 故障注入：OOM/submit/wait-timeout；post-write → restore 路径。

## 明确未支持

- 设备常驻 forward / RGB·SSIM loss / VJP（仍走既有 host/staged 路径）。
- 生产 worker 默认切换、完整 TrainPlan 准入、refinement、checkpoint 文件格式。
- 跨 context / 跨 generation 复用 handle。
- f64 host update（仅诊断，本切片不依赖）。
