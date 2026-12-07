# S12.1：staged refinement score state

本切片把原版 `EngineDensify` 的逐步 score state 拆成可回滚的 train owner：
`NativeRefinementScoreState` 接受每源 raster score、可选 world-gradient score、
radius、opacity、max-weight 和 packed visits，执行 mean/max/geom 累积、oversize
累计、max-weight half-life、render visit scaling 与 opacity/max-weight/stale dead
判定。公式对齐 pinned `DensifyScoring.cu` 与 `Relocation.cu` 的已观察边界。

状态更新先 clone staging，逐源检查取消与 finite，再一次性发布；输入 shape、step、
blend、半衰期和阈值在分配前拒绝。`dead` 只返回判定，不修改模型、optimizer、
sampler 或容量；donor 抽样、relocation、split、全状态迁移和 growth transaction
仍由 S13 后续切片负责，当前仅由 owner 在 staged candidate 中消费 score lane。

2026-11-07 focused `cargo test -p spirula-train --test native_refinement_score`
通过 **3/3**：mean/max/geom 与 oversize、dead criterion/stale visit、取消及
事务不发布。当前证据是 CPU score-state seam，尚未宣称与真实生产 densify 轨迹或
GPU 常驻状态等价；P5-F03 状态继续为未开始。

2026-12-07，补齐 score state 到 split owner 的失败边界。`migrate_split` 现在在
修改累积分数、oversize 和 max-weight 前校验 lane 长度、源/目的索引、opacity
有限性，并为尾行扩容预留三条 lane，非法的非连续目的行不会 panic 或发布部分
状态。owner 仍以 model/lifecycle/score 的 staged candidate 一起提交，失败时
原始模型、Adam、visit、score 和量化 storage 都保持可重试。新增 focused 单测
`score_split_rejects_noncontiguous_destination_without_mutation`，并复跑
`native_refinement_score` 3/3 与 configured CPU growth rollback/retry 1/1。
同日 `cargo run -p spirula-xtask -- verify` 完成 **9/9，272.6s**（312 fixtures、
13 format checks；workspace tests、clippy 和 docs/policy checks 均通过）。
