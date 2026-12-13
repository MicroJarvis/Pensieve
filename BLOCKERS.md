# 开发阻断

## C07 · GPU 常驻 refinement 派发契约

2026-12-13，接口阻断已解除，Tengfei Jiang 在 g-rust-spirula#543 批准新增 C07 版本化 GPU 派发入口。基线 `a3eb30c`，工作树分支 `codex/c07-resident-refinement`。阶段实现已消除已测 Truck 含噪增长的整模回退，完整门禁 9/9 对应未冻结的阶段版本。逐源评分累计、抽样权重和供体选择仍由主机处理。

- 对照 `docs/phase-0/runtime-contracts.md` §6.4 和 `crates/spirula-gpu/src/pipeline.rs` 中的 `dispatch_native_weighted_sample`。该契约只准入 `native-weighted-sample/1/layout1` 的 `keys`、`histogram`、`prefix`、`scatter`。`keys` 消费预先填好的逐源权重与 mask。现有 `native_refinement_split` 则要求输入已验证的供体、目标与分裂 opacity。
- `crates/spirula-train/src/native_resident_window.rs` 在候选发布前将评分、半径、opacity 和增长元数据读回，随后调用 `accumulate_frame` 和 `refine_population`。沿用这些已准入的 GPU 入口，可以在设备上对预先计算的权重排序，仍缺少从设备候选生成抽样输入以及在分裂间更新常驻状态的入口。逐源主机生产这些输入无法满足 `TASKS.md` 的 C07 契约。
- 2026-12-13 · 已批准新增专用于 C07 的版本化 GPU 派发入口；该阻断已解除，继续实现与验证。，复用现有窄绑定校验、原加权排序与训练 owner 的单步事务。由 train 管理候选评分槽、权重与死亡掩码、紧凑配对和迁移，GPU 侧校验 family、版本、布局、上下文、代际和资源范围。保留旧入口、CPU 参考与 checkpoint 格式。普通步仅读验证状态，增长步允许读取计数与有界配对。最终候选需复验固定 seed 下的供体和目标槽、Q1、moments、步龄和回滚，并复跑 C07 专项、Truck/百万规模诊断和完整门禁。

在原工作树继续实现和验证。

## C08 · 训练显存跨步复用契约

2026-12-13，接口阻断已解除，Tengfei Jiang 在 g-rust-spirula#581 批准跨步复用入口。基线 `05eb0564cafa8f60a6eeff23a75d249e69e1bc7e`。Metal Truck 的第 3、4 步无 pipeline miss，但仍各有 121 次 GPU 账本分配，分别分配 397,707,228 和 403,983,716 B。基线命令、二进制摘要与原始计时见 `artifacts/c08-gpu-memory-lifetimes/`，固定参考和资源边界见 `docs/phase-5/c08-gpu-memory-lifetimes.md`。

- `docs/phase-0/runtime-contracts.md` §6.2–6.3 规定缓冲句柄释放后由提交持有，上传 staging 等提交完成，回读 staging 还须等映射或票据放弃。`crates/spirula-gpu/src/resource.rs` 的 `reclaim_buffer` 回收底层缓冲并退回预算，当前训练录制契约只覆盖命令录制，未提供跨步保留工作缓冲的入口。`native_resident_window.rs` 与 `native_training_worker.rs` 的步边界要求账本仅保留已发布的优化器资源。
- 只完善峰值估算无法消除普通步的大块分配。沿用当前资源规则复用活跃句柄也不足以衔接 render 和 train 的临时与传输缓冲。需要明确所有权、活跃长度、保留容量、归还条件和账本口径，按 `TASKS.md` 锁定接口条款暂停。
- 已批准的入口由 GPU 账本持有闲置缓冲并计入峰值预算。跨步仅复用同设备代际、已完成提交且旧持有者全部释放的完整缓冲。回读缓冲还须完成映射释放或票据放弃。以独立租用身份执行现有 alias、使用范围及提交检查。保留原缓冲入口的释放语义，保持公开模型布局和 checkpoint 格式。优先覆盖主要的投影、排序、反向和传输分配，再以 4 GiB 下新旧容量共存、故障恢复及真实 Metal 普通步分配计数验收。
