# Phase 1：Rust 基础层

Phase 1 已完成，目标是建立不依赖真实 GPU 的领域、持久化、session、CLI 和测量
骨架。功能状态以 [project-plan.md](../project-plan.md) 为准；跨阶段执行顺序和
统一验收协议见 [阶段执行计划](../phase-execution-plan.md)。

| 功能 | 技术方案 | 验收方法 | 状态 |
|---|---|---|---|
| P1-F01 | `spirula-core` 定义可匹配错误类别、稳定 ID、来源和用户信息 | 非法输入、错误映射和显示信息测试 | 已完成 |
| P1-F02 | 版本化配置、默认值、未知字段和兼容读取策略 | schema/默认/非法配置 fixture 与回读测试 | 已完成 |
| P1-F03 | 合作式取消 token、检查点、进度值和终态事件 | 重复取消、取消竞态和错误终态测试 | 已完成 |
| P1-F04 | 使用 `nalgebra` 实现数学、相机、场景和 splat 不变量 | 变换/投影与 Phase 0 golden 对照 | 已完成 |
| P1-F05 | 临时文件、原子替换、损坏检测和可复用 fixture harness | 中断写入、并发失败、重开和原文件完整性测试 | 已完成 |
| P1-F06 | 固定 workspace fmt/check/test/clippy 和 feature 组合 | `cargo run -p spirula-xtask -- verify` | 已完成 |
| P1-F07 | `spirula-application` 单一 owner、bounded mailbox、快照游标、run identity 和 fake worker | 满队列/慢订阅不阻塞；每个命令只有一个终态 | 已完成 |
| P1-F08 | 记录配置/fixture hash、环境、字节数、耗时和预算 | CPU 微型样本结果可生成、回读和解释 | 已完成 |
| P1-F09 | CLI 只做 command/event 展示，支持 help、capability、SIGINT 和退出码 | 子进程覆盖拒绝、取消、终态；未接入能力显式不可用 | 已完成 |

[T06 unsafe 审计](t06-unsafe-audit.md)将 `unsafe_code` 例外限制在已审计的
生产和测试 FFI，管道测试采用带所有权的标准库句柄。

## 出口条件

所有功能均有独立契约和测试；host-only workspace 检查通过；共享 session 和 CLI
骨架不声明真实渲染、训练或完整 UI 能力。后续功能必须复用这些错误、取消、事件和
测量接口，不能在 CLI 或 UI 中重新实现业务状态机。

## 证据

- [workspace-checks.md](workspace-checks.md)
- [cli.md](cli.md)
- [exit-report.md](exit-report.md)
- [../phase-execution-plan.md](../phase-execution-plan.md)
