# P3-E1-S1 锁定编辑快照（#138）

[EditScheduler](../crates/pensieve-application/src/training_session/editing.rs) 独占一个 TrainingScheduler 和 TrainingSession。调用者只借用只读会话、AssetPoints 与 [TrainingRows](../crates/pensieve-engine/src/editing.rs)。训练回调必须持有本队列当前票据和本会话当前任务。通用的外部 StepOutcome 无法证明后端状态，故不开放该回调或 session_mut。

| 阶段 | 操作和边界 |
| --- | --- |
| Observing | 观察与预览。prepare_step 按派发配置借用当前模型并暂存优化结果。若已发起细化，结果携带等待完成的单次回调。 |
| PauseRequested | request_edit 只登记删除或重排意向，不接受旧帧上的行号。停止准入新步。finish_step 持有原任务和 GPU 票据直到优化、剪枝、分裂和重排全部提交。原训练写入与用户编辑分开。 |
| Paused | confirm_pause 检查两处在途槽已空，记录快照并安排 Edit 优先级票据。摄像机仍优先。 |
| Locked | acquire 重读快照，消费同一请求的票据，发放唯一租约。preview 为该租约创建新帧。validate_result 与 commit 检查当前租约、最新帧、摄像机和完整快照。 |
| Committed | 每把锁只提交一次。release 前仍禁止训练。提交前直接 release 即放弃，检测到取消会自动作废租约。输入错误保留锁供重试。 |
| Observing 或 Terminal | release 恢复运行，最后一步则正常结束。stop 使旧租约失效。取消待处理请求用 cancel_request。训练失败释放任务和后端。 |

首次请求摄像机前可直接预览。请求入队后，preview、validate_result 与 commit 均须等待最新摄像机票据成功完成。排队或渲染中返回 InFlight，渲染失败后返回 StaleFrame，保留锁和快照。重试须使用更大的序号，成功后重新调用 preview 获取新帧，旧帧始终失效。

快照含会话、已提交步、模型修订号、离线评测同口径的 FP32 参数 SHA-256、Adam 和统计代次、细化代次、完整 PointVersion、稳定点号高水位与行序 SHA-256。此端口每次模型提交以数据版本作修订号，以拓扑版本作细化代次。Adam 与统计行按一次整体发布分别递增。细化按已验事件的来源行重排，新增子行取后端默认初值。删除按当前版本 PointRef 解析，先准备保留行及侧表，再由 AssetPoints::compact 原子发布。取消检查的最后界限在进入场景提交之前。

该端口需要可提供成套参数、Adam 和统计行的后端。训练内核负责在 join 返回前完成所有设备写入。当前[回归](../crates/pensieve-application/tests/edit_snapshot.rs)使用主机夹具和受控线程，经过正式 Refinement、AssetPoints、会话和五级调度器。未在 Studio 接入 GPU 拾取或读取 Brush 私有优化器。原有固定拓扑和离线评测入口保留。
