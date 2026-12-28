# 从锁定编辑结果发起再训练（#162）

## 调用顺序

1. 在项目的专用 training 目录打开 `pensieve_application::retrain::RunStore`。目录持有单写锁。用项目分配的 `TrainingRunId`、`AssetId` 和独立的 `Schedule` 构造 `Destination`。首次训练调用 `create`，已有训练调用 `restore(id, step)`。步号 0 表示初始资产。
2. 以 #127 的 `TrainingSample` 和 `HostBatch<Camera>` 调用 `Run::step`。在需要编辑的已完成步调用 `save`。这会追加一份只写一次的检查点。训练器的驻留参数、矩与统计须与该文件逐字节一致才能进入编辑。
3. `Run::edit` 借用源训练器，`RunEdit::lock` 通过 #138 的暂停与取锁流程返回租约和帧。用 `edit.scheduler()`、租约、帧及目标实例绑定 `pensieve_editor::EditCommandHistory` 并执行修改。应用层通过只读的 `RetrainHistory` 端口访问编辑器，生产依赖保持单向。
4. 调用 `edit.branch(source_id, lease, &frame, &history, destination, &cancel)`。它复核来源和当前帧，在历史栈副本上求值，调用 #158 Bake，重读物理压缩结果。保留点的来源行和稳定 ID 以烘焙顺序记录。新资产拥有独立 ID 空间。取消、预算不足、空结果或路径冲突时丢弃暂存目录，可用原租约重试。成功后直接使用返回的 Run，或关闭后从步号 0 重开。
5. 新 Run 用同一训练和保存接口。旧历史和租约保持原状。可用 `verify_baseline(branch_id)` 核对封存的源版本，用 `resume_baseline(branch_id)` 从该步独立重建原训练器。恢复后保存会向源目录追加新步，原封存步仍可读取。每次训练的样本顺序由调用方提供。

## 存储与边界

- 每个 run-数字 目录就是一项记录。run.json 及其 SHA-256 绑定身份、点数、SH 系数数目、调度的二进制浮点位和初始资产摘要。源 Run 保存 asset.f32。新 Run 保存 bake 子目录和独立的 baseline.json。封存记录指向原位的不可覆盖检查点，同时绑定源记录、参数、点版本和稳定 ID 摘要。校验依赖这些原文件仍在项目中。
- 血缘中包含当前历史版本、游标和 SHA-256。输入包含文档和实例、交互代次、下一版本、选择、事务、含 redo 的命令元数据与已有差量编码、当前节点序列。烘焙元数据保留来源稳定 ID 和修改器。历史内容继续由原编辑会话拥有。
- step-数字.bin 以记录摘要和小端 u32 步号开头。随后按小端 FP32 保存模型、Adam 一阶和二阶矩，以及最大细化权重、累计可见度和最大屏幕半径，最后附加前文 SHA-256。模型和一阶矩形状分别为 [N,10]、[N,K,3]、[N]，二阶矩中 SH 为 [N,1,1]。每项增密统计为 [N]。新分支显式创建三个零张量。反传产生本步梯度，首次更新时以零历史惰性创建两组矩。位置学习率按完成步数指数插值，余下五项固定。
- 默认构建复用照片训练适配器、Brush 可微渲染和 #128 的设备 Adam。内部合成验证使用 brush-train 初始化、#128 的输入白名单和掩码损失，另以锁定版原生 SplatTrainer 对照首步。其私有状态不进入检查点。沿用本机合成验证和禁用 LPIPS 的限制，禁止分发含权重构建。
- 此版本支持固定拓扑。逐步保存和恢复覆盖参数、优化器、调度和增密统计。跨拓扑随机流、数据集游标、跨文件崩溃恢复与双端入口分别属于后续 P4 和 #163。SHA-256 用于检测数据变化。发布采用同文件系统暂存与无覆盖提交，未提供断电恢复保证。

## 独立测试

在 Apple Silicon macOS 执行 `RUST_TEST_THREADS=1 cargo test --offline --locked -p pensieve-application --test retrain_branch_metal -- --nocapture`。测试在一个进程注册一次 Metal，生成 #128 的 32×32 输入，逐行比较编辑结果，核对真实梯度与矩，验证故障重试、源目录和 GPU 读回、恢复轨迹及资源释放。
