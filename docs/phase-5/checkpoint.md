# P5-F05：训练快照与恢复基础

状态：**进行中**。`TrainingCheckpoint` 是单文件恢复基础，包含 schema/version、
resolved TrainPlan digest、完整 sampler JSON、full-source 参数和 Adam step/
一阶/二阶 moments。新写入快照还带 committed `generation` 和 payload
`manifest_digest`，以及覆盖 plan/generation/manifest 的 `completion_marker`；保存通过 `spirula-io::atomic::publish_bytes`，取消或写入
失败不会替换旧快照；加载先验证 schema、digest、数组长度、有限参数和可构造
的 Gaussian，再发布恢复对象。
新写入快照还带 `state_contract=spirula-training-state-v1`。新进程在构造
worker 前拒绝未知状态契约，避免仅凭相同 schema 数字解释不同的训练状态；缺少
该字段的旧 schema-1 快照继续走兼容读取。
manifest 的 JSON 数值规范化会迭代到稳定表示，避免浮点序列化往返改变恢复摘要；
读取仍接受旧 schema-1 的既有摘要形式。发布元数据允许三字段齐备、仅省略
`completion_marker`，或三字段均省略的旧记录。其余字段缺失组合返回 `MalformedRecord`。

当前 API 由 `spirula-train` 持有，不改变 application session 状态，也不把
checkpoint 写入 GPU。读取在解析前以 `MAX_CHECKPOINT_BYTES`（512 MiB）限制文件
大小，并以 `MAX_CHECKPOINT_PARAMETERS`（1,000,000）和 resolved
`max_splats` 的较小值限制参数行数；sampler 的帧数必须与 resolved plan 的训练集
规模一致；超限或身份不一致在恢复状态发布前返回稳定错误，避免由不可信快照驱动
无界内存增长或错配帧序。保存也执行相同的参数上限和最终序列化大小检查。
`TrainingWorker::resume_from_state` 已验证 sampler cursor
和 committed step 恢复，并拒绝与数据集 train split 不匹配或与 seed/epoch
推导出的 canonical frame order 不一致的快照；这避免相同帧集合的篡改顺序在恢复后
改变训练轨迹。校验使用快照自己的 seed/epoch，因此旧 schema-1
读取时会从 payload 计算内存中的 manifest，generation/completion marker 已接入单文件发布（旧 schema-1 缺失 marker 时保持兼容读取），
多文件 durability、完整共享会话恢复验收和旧格式前向写入映射仍待补齐。
保存入口会在构造序列化 payload 和重新计算 manifest 前检查取消，已取消的快照不会
进入原子发布路径。发布时会持有与原子写入相同的 destination lease，在替换前读取
现有快照的 generation。新进程不能用更旧 generation 覆盖已提交快照，同一 generation
若 manifest 不同也会拒绝，失败保留原文件。旧 schema-1 文件没有 generation 时使用
其中 Adam 的 committed step 作为兼容保护依据；无效的现有发布记录会拒绝覆盖。

早期 application/CLI/UI resume 入口已经存在，尚未完成完整参考策略状态恢复、
跨格式映射和新进程全策略对照；单文件 generation 的单调发布保护已补齐。
[复刻计划 S18–S20](spirula-3dgs-parity-plan.md) 列出 appearance/量化、per-splat
counter、refinement、CPU/GPU RNG、渐进/采样和内容身份等缺项。保留 schema1
读取，但不能把其加载成功提升为完整策略恢复；严格恢复缺关键状态须拒绝。

测试覆盖 atomic round-trip、generation/manifest round-trip 与篡改、state contract
身份拒绝及失败后的快照保留、plan digest 绑定、
sampler 训练集规模与 canonical epoch order 绑定、参数/moment 长度校验、参数数量/文件大小上限和 semantic
tampering rejection；worker focused resume 测试同时保留旧 schema-1 的恢复路径。
最小状态契约测试以 CPU worker 执行 N=2 步、写入并重新加载单文件 checkpoint，
在新 worker 继续 M=2 步，并逐项核对 uninterrupted N+M 的参数、Adam moments/step
和 sampler。完整参考策略恢复、GPU/多进程和跨增长 N+M 对照仍属于 P5-F07。
