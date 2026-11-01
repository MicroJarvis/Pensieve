# P5-F05：训练快照与恢复基础

状态：**进行中**。`TrainingCheckpoint` 是单文件恢复基础，包含 schema/version、
resolved TrainPlan digest、完整 sampler JSON、full-source 参数和 Adam step/
一阶/二阶 moments。保存通过 `spirula-io::atomic::publish_bytes`，取消或写入
失败不会替换旧快照；加载先验证 schema、digest、数组长度、有限参数和可构造
的 Gaussian，再发布恢复对象。

当前 API 由 `spirula-train` 持有，不改变 application session 状态，也不把
checkpoint 写入 GPU。`TrainingWorker::resume_from_state` 已验证 sampler cursor
和 committed step 恢复，并拒绝与数据集 train split 不匹配的快照；generation
marker、多文件 durability、完整共享会话恢复验收和旧格式兼容仍待补齐。

早期 application/CLI/UI resume 入口已经存在，尚未完成完整参考策略状态恢复、
跨格式映射、新进程全策略对照和 generation 发布。
[复刻计划 S18–S20](spirula-3dgs-parity-plan.md) 列出 appearance/量化、per-splat
counter、refinement、CPU/GPU RNG、渐进/采样和内容身份等缺项。保留 schema1
读取，但不能把其加载成功提升为完整策略恢复；严格恢复缺关键状态须拒绝。

测试覆盖 atomic round-trip、plan digest 绑定、参数/moment 长度校验和 semantic
tampering rejection。完整训练恢复和新进程 `N+M` 对照属于 P5-F07。
