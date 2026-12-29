# 训练检查点 v1 状态契约（#176）

本版冻结可读回的逻辑状态、提交屏障和装载前置校验。参数及上下文的文件编码、重建上传、目录原子发布和新进程 N+M 验收由 P4-E4-S2 至 S5 实现。PLY、烘焙资产、项目快照和 #162 的 step 文件都不能直接作为 v1 输入。

## 入口和范围

- Photo 使用 `PhotoTrainer::step_boundary`，传入 pipeline 中去掉末张留出图后的有序视图及固定速率。实际步沿用 RGB32F、黑背景、未加权 L1 和设备 Adam。预览 session 只在进程内有效。
- Fixed 使用 `FixedTrainer::step_boundary` 或 `Run::step_boundary`，按 `Prefetch` 的实际消费位置训练。默认路径使用 RGBA8、黑背景、RGB L1，有掩码时乘第四通道权重。再训练只从已核验的独立初始资产开始。Run 复核 run.json 和已封存的来源，由记录产生分支标识。新资产独立发号，旧父点不继承优化器。
- Internal 仅限本机 Apple Silicon Metal、synthetic-128、禁用 LPIPS 和权重加载。Fixed 的内部构建沿用白名单、掩码及 brush-loss。专用 `synthetic_split_boundary` 允许一次真实原生纯增长审计。常规 Run 固定拓扑。#180 增加显式的单次替换策略，见下文。原有 step、snapshot、checkpoint、save、restore_fixed 的用途和兼容性不变。
- 三条路径都只接收从步零开始、无待应用热调的独占租约。应用层 `TrainingSession` 的 pending_config、编辑租约、异步训练任务和外部排程没有进入这个范围。已有的任意样本序列、热调会话或不完整旧状态不能用当前步数猜测输入或调度。数据集所有者须从可信、不可变的实际资源提供指纹，裸适配器还要求调用方提供真实运行及资产标识。此层不对输入文件做身份认证。

## 字段表

[定义和自检](../crates/pensieve-engine/src/checkpoint/fields.rs)逐列锁定下表。40 项中 32 项必存、8 项可重建。All 和 Updated 适用于所有已提交步，Fixed 和 Shuffled 同时适用于 Fixed、Internal 与 Replacement，Photo 没有预取种子及三组统计，故必存 28 项。N 是当前行数，L 是训练集长度，K 是每色球谐系数数目。所有浮点值有限，形状须和底层连续存储长度一致，禁止归一化、量化或把负零折为正零。

| 字段 | 分类 | 范围 | 类型和约束 | 写入 | 读取 | 原因或重建规则 |
|---|---|---|---|---|---|---|
| `Version` | Persisted | All | u32=1 | C.Manifest | C.Contract.validate | Fix interpretation before reading blocks |
| `Engine` | Persisted | All | UTF8 nonempty | B.StepBoundary.bind | C.Contract.validate | Pin engine and optimizer revision |
| `Backend` | Persisted | All | UTF8 nonempty | B.StepBoundary.bind | C.Contract.validate | Match build, adapter and driver |
| `Dataset` | Persisted | All | SHA256[32] | C.Binding | C.Contract.validate | Bind ordered media, masks and calibration including holdout |
| `Branch` | Persisted | All | u64 run,asset + optional source run,step,digest | A.Run.step_boundary / C.Binding | C.Contract.validate | Bind independent namespace and baked lineage |
| `Split` | Persisted | All | u64[L], unique L>0 | D.Prefetch / L.train | B.StepBoundary.sample_at | Order affects every epoch |
| `Seed` | Persisted | Shuffled | u64 | C.sampling.Cursor | C.sampling.permutation | Epoch key, paired with position |
| `Cursor` | Persisted | All | u64=completed | D.Prefetch.next / L.train | B.StepBoundary.sample_at | First undelivered position, never the producer head |
| `Schedule` | Persisted | All | 7xf64 positive + u32 steps | F.FixedTrainer.schedule / L.train | E.Schedule.rates | Six initial rates and position end, constant for photo |
| `Path` | Persisted | All | enum Photo,Fixed,Internal,Replacement + optional split step | B.StepBoundary.bind | C.Contract.validate | Lock loss, mask semantics, refinement policy and sampler |
| `Degree` | Persisted | All | u32 0..4 | R.Splats.sh_degree | C.Contract.validate | Require K=(degree+1)^2 |
| `Dtype` | Persisted | All | enum F32 | O.checked | C.Contract.validate | No conversion or quantization |
| `InitialCount` | Persisted | All | u64>0 | B.StepBoundary.bind | C.Contract.validate | Initial topology constrains future point count |
| `Bounds` | Persisted | All | f64[2,3] finite ordered | P.BrushViewer.photo_trainer | P.PhotoTrainer.encode | Initial preview envelope survives parameter updates |
| `Step` | Persisted | All | u32 1..steps | F.FixedTrainer.advance / P.PhotoTrainer.step | E.Schedule.rates | Completed updates after all scheduled operations |
| `Generation` | Persisted | All | u64 topology,data | S.AssetPoints | C.Contract.validate | Detect stale rows and event progress |
| `Ids` | Persisted | All | u64[N] unique in issued range | S.AssetPoints.point_at | C.Contract.validate | Row order binds every tensor and moment |
| `LastIssued` | Persisted | All | u64 >= max ID | S.AssetPoints.last_issued | C.Contract.validate | Prevent reuse after retirement |
| `Transform` | Persisted | All | f32[N,10] | O.Adam.update | P.BrushViewer.photo_trainer | Raw XYZ, WXYZ, log-scale XYZ |
| `Sh` | Persisted | All | f32[N,K,3] | O.Adam.update | P.BrushViewer.photo_trainer | DC first, RGB inner |
| `Opacity` | Persisted | All | f32[N] | O.Adam.update | P.BrushViewer.photo_trainer | Raw logits before sigmoid |
| `MeanTransform` | Persisted | Updated | f32[N,10] | O.Moments.advance | O.Moments.apply | Signed transform history |
| `MeanSh` | Persisted | Updated | f32[N,K,3] | O.Moments.advance | O.Moments.apply | Signed color history |
| `MeanOpacity` | Persisted | Updated | f32[N] | O.Moments.advance | O.Moments.apply | Signed logit history |
| `VarianceTransform` | Persisted | Updated | f32[N,10]>=0 | O.Moments.advance | O.Moments.apply | Transform square history |
| `VarianceSh` | Persisted | Updated | f32[N,1,1]>=0 | O.Moments.advance | O.Moments.apply | Raster backward reduced square, broadcast over K and RGB |
| `VarianceOpacity` | Persisted | Updated | f32[N]>=0 | O.Moments.advance | O.Moments.apply | Logit square history |
| `Weight` | Persisted | Fixed | f32[N]>=0 | F.FixedTrainer.advance | F.BrushViewer.restore_fixed | Max refinement gradient since reset |
| `Visibility` | Persisted | Fixed | f32[N]>=0 | F.FixedTrainer.advance | F.BrushViewer.restore_fixed | Sum of observations since reset |
| `Radius` | Persisted | Fixed | f32[N]>=0 | F.FixedTrainer.advance | F.BrushViewer.restore_fixed | Max screen extent since reset |
| `AdamCount` | Persisted | Updated | u32=Step | O.Adam.update | B.StepBoundary.consistent | Check independent update count for all three groups including reset rows |
| `SplitParent` | Persisted | All | Option<u64> | B.split.advance | C.Contract.validate | Actual parent ID after split only, verify zeroed parent and child lanes |
| `Rates` | Reconstructible | All | f64[6] | E.Schedule.rates | O.Adam.update | Use Step-1 for last update, Step for next unless finished |
| `ScheduleProgress` | Reconstructible | All | u32 | F.FixedTrainer.advance / P.PhotoTrainer.step | E.Schedule.rates | Exactly Step, no pending configuration |
| `NextEvent` | Reconstructible | All | optional u32 | C.Contract.split_step | B.StepBoundary.advance | Split only if configured trigger exceeds Step |
| `EpochOrder` | Reconstructible | All | u64[L] | C.sampling.permutation / L.train | B.StepBoundary.sample_at | Shuffle Split from scratch with Seed and Cursor/L, identity for photo |
| `ShuffleState` | Reconstructible | Shuffled | u64 state,offset | C.sampling.permutation | D.produce | Recompute epoch, L-1 SplitMix draws, next index Cursor%L |
| `Prefetch` | Reconstructible | Shuffled | logical RGBA8[H,W,4] sequence | D.produce | D.Prefetch.next | Discard unread work and decode immutable views from Cursor |
| `Camera` | Reconstructible | All | per-view f32 pose,FOV,center | I.View.camera | K.RenderCamera.try_from | Rebuild from bound intrinsics, pose and clipping with pinned conversion |
| `Filter` | Reconstructible | All | Option<f32[N]> | P.BrushViewer.photo_trainer | R.bwd.render_splats | Default render mode, absent floor only, reject active filter |

### 源码索引

表中模块均以 `crates/pensieve-<包>/src` 为根。写入和读取列指向实际生产者和消费者。所有已提交字段由 B 的 capture 汇集，由 C 的 Contract.validate 检查。

- C 为 [engine/checkpoint.rs](../crates/pensieve-engine/src/checkpoint.rs)，采样函数见 [sampling.rs](../crates/pensieve-engine/src/checkpoint/sampling.rs)。E 为 [engine/retrain.rs](../crates/pensieve-engine/src/retrain.rs) 的 Checkpoint、Schedule、Plane 和 AdamState。三块参数由 [PackedGaussians](../crates/pensieve-engine/src/gaussians.rs) 保持布局。
- B 为 [brush/photo/fixed/boundary.rs](../crates/pensieve-brush/src/photo/fixed/boundary.rs) 及其 [split.rs](../crates/pensieve-brush/src/photo/fixed/boundary/split.rs)。F 为 [brush/photo/fixed.rs](../crates/pensieve-brush/src/photo/fixed.rs)，P 为 [brush/photo.rs](../crates/pensieve-brush/src/photo.rs)，O 为 [brush/adam.rs](../crates/pensieve-brush/src/adam.rs)。R 为锁定 Brush f0c682cc 的 brush-render/src/gaussian_splats.rs 和 bwd/burn_glue.rs。
- S 为 [scene/points.rs](../crates/pensieve-scene/src/points.rs)。A 为 [application/retrain.rs](../crates/pensieve-application/src/retrain.rs)，D 为 [application/dataset.rs](../crates/pensieve-application/src/dataset.rs)，L 为 [application/pipeline.rs](../crates/pensieve-application/src/pipeline.rs)。I 为 [io/dataset.rs](../crates/pensieve-io/src/dataset.rs)，K 为 [brush/camera.rs](../crates/pensieve-brush/src/camera.rs)。

## 边界与失效

1. 入口借用真实注册 GPU、训练器和采样器或只读视图切片，直到租约释放。屏障没有可复制的就绪凭证，也没有切换训练器或设置完成位的接口。步零仍允许 #162 读取初态，此时三组统计为设备零张量，Adam 三组均未创建。v1 抓取和恢复前置都拒绝步零。
2. begin_step 在收取样本前使上一屏障失效。核对流实际投递的 ID、种子和位置。步中包括已经消费但未完成更新的区间。读失败或失步的流不能继续抓取，须由所有者从上次提交的游标重新打开。
3. finish_step 或 audited_step 调用同一真实更新。三组梯度和约简平方全部就绪后才更新，Adam 独立计数只成功加一。细化统计的提交步、参数步、报告步、计划事件、采样位置和实际速率必须一致。第一个更新后六个矩缺一不可。诊断读回额外取各参数梯度、约简平方和适用的统计输入。
4. flush 解析 Burn 惰性表达式，校验参数、矩和适用统计共 9 或 12 个 Cube 张量的设备和服务，等待 client.sync_buffers 的全部句柄并调用同一 Handles.wait(None)。任何失败仍处于未刷空状态。仅轮询队列无法覆盖未提交的惰性表达式。
5. capture 仅在就绪时向临时拥有型 Snapshot 读回，完成后再验一次边界和全量契约。preflight 同样检查就绪状态，并按目标端不可变期望校验候选，允许检查同一运行的其他合法步。两者都只读，失败不替换状态或返回部分块。校验结果没有跨步写入权限。将来上传前必须在同一独占边界内重新校验。这里不实现装载写入或跨文件校验和。

## 精确重建与随机源

- 位置率按 E.Schedule.rates 用 f64 计算 `initial * (end/initial).powf(completed/steps)`，其余五项逐位取初值。上一步用 Step−1，下一步用 Step，末步后无下一速率。Adam 按相同列和频带映射到 f32，β 为 0.9 和 0.999，分母加 1e−15，每组共享同一偏差校正步。配置的七项顺序为位置、旋转、尺度、DC、其余 SH、透明度及末位置率。无独立可变学习率缓存。
- 固定和内部采样把 Cursor 除以 L 得 epoch，余数是下一个槽。每轮从有序 Split 开始，初态为 `Seed ^ epoch.wrapping_mul(0xd1342543de82ef95)`，逆序 Fisher–Yates 消费 L−1 个 SplitMix64 值，每次加 `0x9e3779b97f4a7c15` 后混合，取乘以 i+1 的 u128 高半。生产者和校验器共用同一函数。生产线程提前解码不改变消费位置。取消并 join 旧线程，丢弃未消费内容，从 Cursor 再开同一分区。容量和占用时序不影响逻辑顺序。Photo 由完成步模 L 顺序取样，不消费随机数。
- 相机由不可变的分辨率、内参、畸变、位姿、裁剪面以及 K 的固定转换重建。世界中心转 f32，方向转 f32 后归一化，按相机模型从焦距重算 FOV，主点除以尺寸。按 I.View.decode 和 BrushLoader 重做遮罩及透明像素处理。预览包围盒取初始化位置 ± 两倍最大轴半径的 f64 包络，训练后不能从当前位置倒推。所有已准入模型为 Default 且 min_scale 为空。启用 Mip 或已有滤波下限时拒收，不能用零向量替代。
- Fixed、Photo 和内部固定更新没有持续的 CPU/GPU 随机流。原生审计在触发步临时初始化 SplatTrainer，种子 128，实际前向和反向产生该视图的可见性及最大屏幕半径，随后将本次 Fixed 更新所得模型传入原生 refine。该临时训练器的私有优化器只用于满足原生操作前置条件。锁定版 train.rs 在背景噪声关闭时不抽背景色，仍执行一次 GPU 正态张量抽取，其位移权重为零。临时设备流在此次调用前重置，操作后没有下次消费。纯增长策略禁用高梯度抽样和透明度衰减，屏幕阈值 0.1、上限 N+1，无剪除才接受，故不依赖替换抽样或多父 HashSet 的遍历次序。
- 细化使用 [#129 实测标签](../crates/pensieve-brush/src/full_step/refinement.rs) 识别真实父行、追加和设备重排。纯增长只允许 synthetic-128 的四行 SH1 模型，追加一行后按槽 4、0、1、2、3 排列。父子矩按上游规则清零，幸存行逐项沿用来源矩，清空本轮三组统计，保持全局步数。临时模型检查完成才替换。固定拓扑沿用 S.AssetPoints.trained 从 1 发号和数据代次 Step。增密后的拓扑代次加二，数据代次加三，对应替换、追加、排列。后续每步只增加数据代次。保留父 ID 和真实高水位。
- 原生长生命周期 `training.rs`、`training/live.rs` 和原生 #129 终态探针没有 v1 入口。锁定上游 SplatTrainer 的 StdRng 同时供背景、替换及增长的 multinomial_sample 使用，实际消费量依赖剪除数和采样分支。Burn 随机流还供每步位置噪声使用。其推进状态、已消耗位置、私有矩、包围盒、累计统计、view_cams、滤波冻结进度及最高 SH 阶次没有完整导出接口。多父 HashSet 还可能产生不同追加次序。这些路径不能从种子或可见参数精确恢复。#128 的 full_step.Trainer 以初始化 median_size 和独立 TrainConfig 调速，同样不冒充 E.Schedule。开放这些路径前必须获得实际推进状态和消费位置，或验证等价的确定性重建。

## 兼容矩阵

| 条件组 | 接受条件 | 拒收类别 |
|---|---|---|
| 运行边界 | 已提交、游标一致且所有句柄已同步 | NotReady、InStep、OutOfSync、Unflushed、Synchronization、Readback |
| 标识 | v1、同引擎和后端构建、设备与驱动描述 | Version、Engine、Backend |
| 输入及来源 | 指纹和分区逐项相等、独立 run 和 asset、再训练来源步及封存摘要匹配 | Dataset、Branch |
| 更新配置 | 相同路径、速率、总步数、种子及细化计划，无活动滤波 | Configuration、Filter |
| 布局 | 初始与当前行数相符、阶次 0 至 4、三平面含约简形状、有限 FP32、合法包围盒 | Degree、Dimensions、Dtype、Bounds、Value(field) |
| 完整性 | 全部适用块各一次，禁止不适用字段，步号合法，矩计数和游标等于已完成步 | Missing(field)、Unexpected(field)、Step、AdamCount、Cursor |
| 身份与事件 | 行号、发号高水位、版本、父子与重置时点一致 | Identity、Generation、Refinement |

## 复验和确定性前提

`RUST_TEST_THREADS=1 cargo test --locked --offline -p pensieve-brush --test checkpoint_contract_metal -- --nocapture` 在 macOS 单进程注册一次 Metal。内部合成验证加 `--features internal-training`，Release 加 `--release`。固定同版代码、依赖、编译模式、设备、系统、相机和输入，不把 API 返回的空驱动字段视作系统版本证明。测试指纹依次覆盖序列化重建清单、逐视图解码 RGBA8、裁剪面两项 f64 及留出 ID 62 的 u64。实际应用须从其可信资源按同一约定重算指纹。

每个适用字段独立取 SHA-256。整数及原始 IEEE 浮点按小端、行优先，无填充、无舍入，字符串为 UTF-8 原字节，摘要为 32 字节。形状由字段及已校验元数据确定。Branch 顺序为 run、asset、u8 是否有来源、可选来源 run 和步号及记录摘要。Path 的 u8 为 Photo 0、Fixed 1、Internal 2，后接 u32 触发步。Dtype 的 F32 为 u8 0。无触发步或父号以保留的零编码。Backward0 至 3 为三块梯度及约简 SH 平方，4 至 6 为权重、可见性、半径输入。PAIR 给出两侧哈希、差异分量数、首个零基索引和最大绝对差。RAW 保留不同字段两侧的原始十六进制。测试逐字节比较，发生漂移仍报告全部行，首差必须出现在前向损失一致的真实反传输入，元数据或单图块对照漂移直接失败。

M5 Max 初测中，32×32 照片路径曾在样本 17 的第 3 步出现变换梯度差异，随后传播到 Adam 矩和参数。锁定 brush-render/src/bwd/render_bwd.rs 的 rasterize_bwd 启动 2×2 个工作组，kernels/rasterize_backwards.rs 的每个图块对同一点执行 FP32 原子加，累加顺序未固定。project_bwd 将其传到变换梯度。测得首次梯度最大绝对差约 1.1642e−10，首差步会变化。另用默认构建将同一合成公式按隔点采样缩至 16×16 并同比缩放内参，单图块对照未见漂移。该对照支持跨图块累加的定位，未独立观测设备原子提交顺序。屏障能防止跨步撕裂，不能规定内核内部加法次序。任何差异都排除该次逐位复现结论。多图块新进程精确续训仍需确定性归约或经验证的受限执行条件。

## 单次原生替换与跨进程对照（#180）

`checkpoint publish|resume … --replace STEP` 仅供 internal-training 的本机 synthetic-128 验证使用。与旧 `--split` 互斥。项目 Layout.path 和 PCTX 的 CONF 路径字节同步绑定 Replacement=3，触发前也须匹配。0、1、2 分别保留 Photo、Fixed 和 Internal 原编码。默认构建只能执行固定拓扑训练。原生长生命周期训练器仍在契约外。

主训练使用四行 SH1 合成初模，唯一变体是第二行初始 logit 为 −9。再训练从该初模的真实训练步通过编辑租约独立烘焙。CLI 用封存版本上传来源，RunStore 检查来源参数、点号、基线与映射，持有 LineageSource。项目工作流和记录必须相符。Run::with_replacement 消费该 Run，沿用封存调度并检查父运行初始模型，子模型第二行须仍低于 −6。旧 Run 保存入口不能拿到重排后的训练器。审计结束后释放来源，独立核对两个账本的活动量和预留量。

触发步先做真实优化器更新，关闭屏幕分裂、高梯度增长与透明度衰减，上限保持四行。Brush 对当前参数执行原生剪除，根据幸存点的透明度和可见性使用种子 128 的临时随机流补点。只接受一次剪除 ID 2 和一次分裂。临时随机流在本次操作内终止，无下一次消费。#129 标签识别幸存行和实际抽中的父行。压紧、原位更新、追加、设备排列后才发布。槽序为 [3,2,0,1]，行 ID 为 [5,4,1,3]，发号高水位为 5。触发后拓扑代次为 3，数据代次为已完成步加 4。父子六组矩清零，其他行按来源迁移，三组细化统计重置。

REFN 记录剪除数及策略参数。仅替换生效后在 PIDS 后增加 RETI，存唯一退役号的小端 u64。装载时用前后各四行历史、实测父 ID、幸存原行 [0,2,3] 与逆排列还原事件并核验。纯增长仍有五行后态，固定和纯增长均不带 RETI。缺块、混用策略、错误代次、退役号或行序均拒收。

`cargo test --workspace --offline --locked --test exact_resume_metal -- --test-threads=1 --nocapture` 通过 Python 3 标准库启动不同 CLI 进程。可加 `--features internal-training` 或 `--release`。环境变量 P180_OUTPUT 可指定不存在的树外存证目录。`--audit` 导出完整 PCTX 和实际更新输入，限小规模本机诊断，包含原始模型与训练状态。第 3、4、5 步分别覆盖触发前、刚重置和重新累积。核对磁盘块、恢复步、每个续步和第 8 步终态。内部构建另用不触发细化的同一步更新核验矩迁移。

负控仅在独立测试工程重封装第 4 步。先验证不一致的 RNG 状态被拒。再选首轮相同、次轮首样本不同的种子，按相同算法更新 RNGS 与 PERM，在独立绑定下恢复。另一组仅扰动 ID 1 的位置一阶矩。两组通过实际装载、发布与独立进程续训，沿用正例逐字段定位器，分别记录恢复时首差和首次后续样本或数值差异。单纯的完整性拒收不计作轨迹首差。
