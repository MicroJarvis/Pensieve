# Phase 9：跨平台、性能与发布

Phase 9 尚未开始。先建立同设备、同数据、同 recipe 的 correctness/time-to-quality
基线，再做 profile、缓存和发布优化。功能状态以 [project-plan.md](../project-plan.md)
为准；统一执行协议见 [阶段执行计划](../phase-execution-plan.md)。

| 功能 | 技术方案 | 验收方法 | 状态 |
|---|---|---|---|
| P9-F01 | 三平台 adapter/backend/limits/features 矩阵和 unsupported 证据 | macOS/Linux/Windows 实测或明确命令/环境/原因；不以构建成功代替设备通过 | 未开始 |
| P9-F02 | [S25/S26 正式配对](../phase-5/cpp-training-implementation-parity.md#4-性能和质量验收)，拆分质量、轨迹、耗时、CPU/GPU/IO/峰值/恢复 | 同机 Release 等工作量，Truck、bicycle、room 每场景至少三对；逐对及均值 Rust 端到端耗时不长于 C++，且通过质量门禁 | 未开始 |
| P9-F03 | profile 热点、shader/pipeline cache 和基线前后对照 | 先有 P9-F02 基线；优化没有未解释 correctness/性能回归 | 未开始 |
| P9-F04 | 三平台安装包、签名政策、版本/hash/能力/依赖/许可证清单 | 干净环境隔离安装后运行微型真实流程；未实测平台明确列出 | 未开始 |
| P9-F05 | 崩溃报告字段、隐私边界、平台差异、复现和回滚手册 | 报告可脱敏；问题可复现；差异和回滚步骤完整 | 未开始 |

## 阶段出口

发布清单、能力开关、性能环境和已知差异可以从干净 checkout 重建；任何未实测
平台、GPU 能力或外部依赖都必须在发布说明中显式标出。
