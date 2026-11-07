# S12.1：staged refinement score state

本切片把原版 `EngineDensify` 的逐步 score state 拆成可回滚的 train owner：
`NativeRefinementScoreState` 接受每源 raster score、可选 world-gradient score、
radius、opacity、max-weight 和 packed visits，执行 mean/max/geom 累积、oversize
累计、max-weight half-life、render visit scaling 与 opacity/max-weight/stale dead
判定。公式对齐 pinned `DensifyScoring.cu` 与 `Relocation.cu` 的已观察边界。

状态更新先 clone staging，逐源检查取消与 finite，再一次性发布；输入 shape、step、
blend、半衰期和阈值在分配前拒绝。`dead` 只返回判定，不修改模型、optimizer、
sampler 或容量；donor 抽样、relocation、split、全状态迁移和 growth transaction
仍由 S13 后续切片负责。

2026-11-07 focused `cargo test -p spirula-train --test native_refinement_score`
通过 **3/3**：mean/max/geom 与 oversize、dead criterion/stale visit、取消及
事务不发布。当前证据是 CPU score-state seam，尚未宣称与真实生产 densify 轨迹或
GPU 常驻状态等价；P5-F03 状态继续为未开始。
