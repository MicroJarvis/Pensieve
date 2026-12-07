# P5-F02 并行开发与收敛计划

日期：2026-12-07

当前主线是 P5-F02。现有实现已经覆盖大量初始化、渲染、loss、梯度和 GPU 资源 seam，但默认训练入口尚未完成与固定 C++ 参考程序的完整策略对齐。后续工作按接口边界拆分，所有代理都从 main 的独立 worktree 开始，主线只接受通过统一门禁的提交。

## 收敛目标

- 默认 medium Truck 训练走正式入口，不依赖 test capability 或 opt-in owner。
- Rust 与固定 C++ 参考程序在初始化、采样、前向、loss、VJP、优化器、增长、评估和恢复上逐阶段可核对。
- 完成 P5-F02 后再关闭 P5-F03、P5-F04、P5-F05、P5-F06 和 P5-F07 的依赖链。
- 最终报告同时包含质量、耗时、显存、取消、失败恢复和新进程 resume 证据。

## 并行工作流

| 工作流 | 负责范围 | 依赖 | 合并前验收 |
|---|---|---|---|
| A 默认训练入口 | M2–M4 的默认配置、输入、采样、FP32 step 闭环 | M1 已完成 | 固定 C++ 对照、GPU verify、无 test capability |
| B checkpoint/resume | P5-F05 的 generation、manifest、RNG、sampler 和新进程恢复 | A 的稳定状态集 | 故障注入、旧格式读取、N+M 对照 |
| C refinement/growth | P5-F03 的 score、visit、relocation、split、量化和状态迁移 | A 的模型 owner 和 score 状态 | 固定随机输入、增长 cap、回滚和多轮压力 |
| D evaluation/performance | P5-F04 与统一质量/性能报告 | A 的默认训练输出 | held-out 隔离、PSNR、阶段耗时、显存和三场景报告 |
| E 审核与门禁 | 代码审查、冲突核对、文档一致性和完整 verify | A–D 的候选提交 | spirula-xtask verify、diff 审查和状态文档同步 |

## 依赖顺序

1. A 先关闭默认入口中的最小 FP32 闭环。D 可以并行建立评估协议，B 可以并行完成与训练状态无关的发布保护，C 可以并行完成纯数据结构和迁移 seam。
2. A 的模型 owner、sampler 和 step 状态稳定后，B 和 C 才能接入正式入口。
3. B、C 完成后，D 执行完整训练、评估、增长和恢复矩阵。
4. E 对每个候选 worktree 做 focused tests、完整 GPU verify、文档检查和冲突检查。没有验收证据的提交不进入 main。

## 统一边界

- 固定 C++ 参考提交、数据、有效配置、硬件和随机源，不用 Rust 结果反向放宽门禁。
- 代理只修改自己负责的 crate、测试和对应 phase 文档。
- 新增接口必须保留旧 fixture 和兼容读取路径。
- 训练质量、性能和恢复都要区分已实测、先行证据和未验证项。
- 任何代理发现参考行为尚未确定时，先记录差异和最小复现实验，不能用猜测补齐语义。

## 完成定义

- P5-F02 的 S00–S11 所有可达分支都有 consumer、golden 或明确 unsupported 证据。
- 默认 medium Truck 达到冻结的 C++ 质量门禁，并完成一次完整训练。
- checkpoint 能在新进程恢复优化器、采样器、RNG、refinement 和模型状态。
- 训练可安全停止、取消、重试和处理设备/资源失败。
- P5-F04 生成统一质量和性能报告，P5-F07 完成三场景端到端验收。
- 主计划、phase 文档、能力矩阵和根 README 与代码及 verify 结果一致。
