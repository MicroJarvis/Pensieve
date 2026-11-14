# Phase 7：编辑、网格与导出

Phase 7 尚未开始。功能状态以 [project-plan.md](../project-plan.md) 为准；本页先冻结
每个功能的技术方案和验收证据，实施时不得把导出脚本或临时 UI 状态当作持久化能力。
统一执行协议见 [阶段执行计划](../phase-execution-plan.md)。

| 功能 | 技术方案 | 验收方法 | 状态 |
|---|---|---|---|
| P7-F01 | 在 `spirula-core` 定义 selection/mask/region、版本化命令、undo 和持久化；UI 只提交命令 | 空选择、边界、失败回滚、取消、重开和版本 fixture | 未开始 |
| P7-F02 | 对选中 splat 生成稀疏 patch，应用场景变换并保留未选数据 | 重开后一致；未选数据不变；非法输入不改原文件 | 未开始 |
| P7-F03 | 在 `spirula-render`/`spirula-io` 实现有界 mesh 生成，带快照、进度、取消和空结果 | 微型 mesh golden；内存上限、取消、空结果和错误事件 | 未开始 |
| P7-F04 | 版本化 mesh reader/writer，hash/元数据和原子替换；验证 reference viewer round-trip | viewer 可读取；损坏/部分文件拒绝发布 | 未开始 |
| P7-F05 | application worker 负责图像/视频帧导出、进度、取消、重试和临时产物清理 | 输出可读/可播放；取消后无不可识别半成品 | 未开始 |
| P7-F06 | 打包 viewer 资源和场景索引，固定目录/URL 布局和资源 hash | 现有 viewer 打开导出目录；路径可复现 | 未开始 |
| P7-F07 | 统一编辑模型视图，支持分块 splat 写出和点数/坐标/尺度/SH 独立回读 | 原文件不变；round-trip、取消、预算和图像对照通过 | 未开始 |

## 阶段出口

编辑状态可重新打开；任意导出失败都可见、可重试且不会留下不可识别的半成品。
每个功能完成时必须补充对应 fixture、reference 行为记录、资源预算和 `verify` 结果。
