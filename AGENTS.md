# Spirula Studio Agent 规范

这是仓库根目录的执行入口。启动先读本文件，再按任务读取
`docs/project-plan.md`、`docs/architecture.md`、`docs/agent/architecture-rules.md` 和
`docs/agent/feature-definition-of-done.md`。状态以 `docs/project-plan.md` 为准，版本以 `Cargo.toml` 为准。
`docs/research/workspace-architecture-blueprint.md` 仍是提案，未同步到现行文档的接口和 crate 不得自行采用。

## Workspace 与边界

当前 workspace 是 `spirula-core`、`spirula-io`、`spirula-gpu`、`spirula-render`、`spirula-train`、`spirula-application`、`spirula-cli`、`spirula-ui` 和 `spirula-xtask`。新增 crate 必须由任务要求并同步架构文档。

- `spirula-core` 维护 `DomainError`、`TrainConfig`、相机、数学和取消原语，使用 `nalgebra`，不依赖 UI、GPU、IO 或 OS。
- `spirula-io` 维护数据集、图像、PLY、checkpoint、fixture 和原子发布。`spirula-gpu` 独占 `wgpu`，维护 `GpuContext`、`ContextId`、`ContextGeneration`、资源和 readback。
- `spirula-render` 维护投影、排序、光栅、合成、前向状态、VJP 和 CPU 参考。`spirula-train` 维护 worker、优化、采样、评估、保存和恢复。
- `spirula-application` 的 `ApplicationService` 独占 session，负责命令、事件、快照和取消。CLI 与 Slint 只做适配。

依赖只能向下流动。`wgpu` 类型不得出现在其他 crate 的公开 API，也不引入直接 Vulkan/CUDA 路径。WGSL 与 kernel 按现行模块归属，GPU crate 只负责编译、缓存、资源和派发。GPU 资源必须按 context/generation 和 submission 完成状态管理。

## 红线与阻断

- 已锁定的 `pub struct`、`pub enum`、`pub trait`、`pub fn` 签名、字段语义、错误码和布局不得擅改。接口或借用检查阻断时，把任务编号、文件行号、错误、尝试和待决策写入根目录 `BLOCKERS.md`，立即停止，不改签名绕过。
- 不得删除、注释、跳过或放宽单元测试、fixture、C++ 差分断言和数值容差。C++ 只作固定行为 oracle，不进入 Rust 运行时或构建依赖。
- owner 独占 session、模型、优化器和 GPU encoder。提交未完成前不得复用 arena、frame、readback 或预算。容量检查必须先于 emission、optimizer、densify 和 checkpoint 状态发布。
- 热路径避免无必要的 `.clone()`、临时堆分配和锁竞争，优先复用缓冲区。`unsafe` 必须隔离并写明 `// SAFETY:` 不变量与依据。

## 训练执行红线

- 默认 `train --dataset` 必须按现行架构尝试 GPU Appearance、Loss/VJP 和设备常驻更新；
  CPU appearance、全图/全模型回读或 staged 全量交换不得静默回退。无法准入时返回稳定错误，
  或在逐步 telemetry 中记录明确的 `fallback_reason`。
- 普通 warm step 只允许回读标量和必要控制状态。模型、梯度、moments、raw RGB16 和前向
  中间状态由 GPU owner 按 context/generation 与 submission 完成状态管理；保存/评估/导出只读
  已提交 generation。
- 一个训练 worker 独占 step encoder，依赖工作应批量编码；容量预检先于 emission、更新、增长、
  量化和发布。未完成、取消、失败、超预算或设备丢失不得发布半步或复用未完成资源。
- 请求 fused 不等于实际 fused；必须报告真实 `split`/`fused` 执行模式及原因。C00 的计时必须
  同时记录 CPU encode、GPU timestamp/不可用原因、队列空闲、H2D/D2H、submit/wait/map、分配、
  常驻与峰值字节、fallback reason，且对齐固定 C++/Rust 输入、设备、backend 和计时端点。
- 现行执行契约见 `docs/architecture.md` 的 “Training execution contract” 和
  `docs/agent/architecture-rules.md` 的“训练数据流与默认路径/常驻、同步与计时”；研究提案
  不得自行引入新 crate、公开接口或资源模型。

## 任务与提交

每次只做根目录 `TASKS.md` 中第一个 `- [ ]` 任务。缺少任务清单时不得猜测任务。先记录 C++ 行为和成功标准，再完成契约、实现、入口、测试、fixture 与文档。完成前运行：

```text
cargo run -p spirula-xtask -- verify
```

门禁通过后才改为 `- [x]`，同步项目计划、phase README、能力矩阵和根 README，并独立执行 `git commit`：

```text
feat(<scope>): complete <TASK_ID>
```

同一问题连续修复超过 5 次仍未通过，写入 `BLOCKERS.md` 并退出。每个功能使用独立 worktree。提交前检查 `git diff --check`、`git status` 和变更边界，不执行 reset、强制推送、删除数据或删除 worktree，除非用户明确要求。
