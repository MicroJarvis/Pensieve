# Phase 5：训练与恢复

训练目标为固定 Spirula 版本的 **3dgs 策略完整复刻**。执行方案见
[spirula-3dgs-parity-plan.md](spirula-3dgs-parity-plan.md)：S00–S27 共 28 个内部
切片，含源码入口、模块/API、golden、失败语义、资源及最终覆盖门禁。
功能状态仍以主计划为准；内部 FT 切片不单独提升全局功能状态。

**2026-11-22 开发优先级**。首先完成默认 medium Q1 packed 状态与 Adam 常驻，其次减少 Q0 评分读回与同步，
再优化 Q0 光栅反向。固定输入的 Release 性能与质量复测串行执行，详见[优先开发任务](cpp-training-implementation-parity.md#优先开发任务)。

**2026-12-07 默认入口核对**。`spirula train --dataset` 在未指定历史 `--out`、`--checkpoint`
或 `--resume` 时进入 `run_configured_native_train`。该入口以实际 `GpuContext` 能力快照解析
带生产 GPU guard 的 `TrainPlan`，再由 `NativeTrainingWorker` 持有模型 owner、sampler 和
FP32/Q1 状态执行提交。历史参数仍保留在显式 `--out` 路径；`train-native-owner` 仅用于
受限诊断。CPU 与真实 GPU focused tests 均覆盖入口的计划/owner/提交边界。
`NativeTrainingWorker::try_new` 也在 owner 分配前重复执行同一计划、输入身份和预算预检，
因此直接调用 owner 构造器不会绕过默认入口的准入边界。

[T01 Q1 常驻准入](t01-q1-resident-admission.md)默认启用符合条件的 Q1 B1
步骤，保留显式 staged 对照。验收覆盖正式 CLI 提交、预算拒绝和调度回退。
[T02](t02-q1-resident-schedule.md)在常驻设备候选槽依次裁剪、添加 revised
MCMC 噪声并验证。含噪增长用例验证 staged 提交与随后恢复常驻，Truck
默认 medium 验证 72 步常驻和 32 张留出评估。
[T03](t03-q1-growth-and-host-memory.md)验证 Q1 增长重绑定、约束失败和百万活跃
高斯。设备常驻时只在需要主机消费者的边界物化完整参数与 Adam moments。
[T04](t04-q0-device-score-sync.md)将 Q0 设备评分和反向校验合并纳入
配置化入口的默认常驻路径，保留 refinement、deficit 和多帧的宿主评分。
[T05](t05-q0-raster-backward.md)复验 ballot、shuffle 和原光栅反向，
保留默认实现与两个候选诊断开关。
[C00](c00-step-baseline.md)归档默认 Truck 300 步计时、逐提交传输对账、
百万普通与噪声复跑和独立 Metal 时间线。Elon 的四项评审意见已修订并复验，
冻结构建的完整门禁为 9/9。
[C01](c01-rgb-buffers.md)让 host RGB 投影、校正和重放复用像素存储。
固定回放核对错误顺序、梯度、一步更新和摘要。最终构建通过三组 300 步
诊断与完整门禁，记录了投影分配计数和 owner 前后向耗时。
[C02](c02-gpu-appearance.md)验证 GPU 前向、Raw RGB16、pre-grid 保存与重放、
正式入口和五项生命周期故障。Elon 复审通过，完整门禁为 9/9。
[C03](c03-gpu-appearance-vjp.md)接入设备重放和 Appearance VJP，覆盖 Save/Replay、
Bilagrid 分块归约、二维派发边界和正式 owner 故障矩阵。Elon 复审通过。
[C04](c04-q1-device-chain.md)在默认 medium 的常驻入口接通 Save/Replay 设备梯度和增长评分。
工作树归档数值、传输和配对轨迹，Elon 独立复审通过。
[C05](c05-recording-contract.md)完成批量录制契约，覆盖容量准入、实际发射计数核验、
代际和布局拒绝、取消、提交与等待生命周期。Elon 在 #317 复审通过。
[C06](c06-batched-step.md)将常驻 Q1 步的提交、等待和映射从 7/7/10 降至
2/2/2，并在统一回读校验后发布。Elon 在 #451 复审通过，完整门禁 9/9。
代码见本切片的 `feat(train): complete C06` 提交。
[C07](c07-resident-refinement.md)将评分累计、供体抽样、增长和 MCMC 噪声留在设备，
通过跨 Q1 块迁移、回滚与百万固定拓扑诊断。Elon 在 #560 复审放行，
完整门禁 9/9。收尾门禁见验收记录中的 `c07-closeout-verify.log`。
变更归入 `feat(train): complete C07`，其上游基线为 `a3eb30c`，放行 Git 树为
`a12361b8c52c73244c2a73cedf585066b702f1db`。
[C08 显存生命周期](c08-gpu-memory-lifetimes.md)实现跨步缓冲复用、取整容量准入和增长迁移准备。
Elon 在 #640 独立复审放行，39 项专项通过。变更归入 `feat(train): complete C08`，
基线为 `05eb056`，放行 Git 树为 `56bbb2d6a7a5b326fc1a386c3675c6fbe334936e`。
收尾门禁见验收记录中的 `c08-closeout-verify.log`。
[C09 有界训练输入缓存](c09-bounded-input-cache.md)接入 B1 顺序预取、四槽设备缓存与
RGB8 设备 loss。Elon 在 #729 放行，20 项独立专项通过。变更归入 `feat(train): complete C09`，
基线为 `1ae3d5e`，放行 Git 树为 `4b0226f6ee65defa316de9381f34d1bb1c25b65f`。
真实 Metal 收尾门禁 9/9，1,853 项通过、0 失败、1 项既有忽略，日志为
`c09-closeout-verify.log`。C09 已提交为 `21fcdc6`。

[C10 融合更新对照](c10-fusion.md)已完成，Elon 在 #797 放行。冷步及评分窗口保持 split，
无评分读者的常驻 Q1 热步可在计时诊断中比较几何、颜色和双融合。默认值仍为 split。
整改版 Metal 门禁 9/9，1,858 项通过、0 失败、1 项既有忽略。

[C11 内核选型与训练复核](c11-kernels.md)已完成，Elon 在 #876 放行。基线为 `14afae8`，
放行树为 `cfda4900bb9b4b0cc02d85f3f4e82314991782fd`，独立提交，尚未合并。
M5 Max Metal 默认保留 64 线程。普通步 56.35 ms，未达 50 ms，回读 73,912 B。
真实 Metal verify 9/9，1,861 项通过、0 失败、1 项既有忽略。

[C12 默认入口对账](c12-path.md)已完成，Elon 在 #1036 放行。正常组和污染组各 34 步，
六对启动环境一致，逐步核对实际派发、回退、传输与同步。专项 373 项通过，真实 Metal verify 9/9。
[C13 默认 medium 设备链](c13-default-medium.md)已完成，Elon 在 #1134 放行。可准入的 Q1 热步自动在 GPU 执行
外观前向、Loss/SSIM、外观与光栅投影反向、模型更新及量化。冷步保留 Loss 主机桥接。第三轮 Release
在 M5 Max / Metal 上完成 48 次运行、5,632 步。第 102–201 步均值从 285.83 ms 降至 100.28 ms，
工作量分叉，仅作诊断。C13 热步回读 73,916 B。

[C14 外观更新](c14-appearance.md)第五轮已验收。GPU 在已准入的合批步消费
PPISP、双边网格梯度，计算全相机正则并更新 AdaGrad，与模型一起验证和发布。
颜色正则、微小邻差和 TV 溢出在 788 步中原有的 184 处参数超差均归零。原六项、702 例和第三轮反例通过。
九相机真实 VJP、抵消邻值、未采样相机和物化重绑均逐槽对比，非法输入拒绝后保留已提交快照。
含评分热步回读 152 B，普通步 148 B，外观梯度均为 0 B。正式 CLI 验证第 3 步保存后冷启动及再次绑定。
32 个进程共 4,424 步，默认第 102–201 步 65.34 → 54.12 ms，普通对照 55.49 → 43.98 ms。
独立轨迹工作量分叉，计时仅供诊断。真实 Metal verify 9/9，1,883 项通过、0 失败、1 项既有忽略。T07 暂停。

[C15 跨规模常驻与同步](c15-residency.md)第十一轮候选在 Metal 4 GiB 下完成默认外观、Q1 和百万行噪声验证。
瓦片区间按整数端点打包，排序容量按高水位复用，每份复用租约只清零一次。首次更新前核算发射、
两代共存与迁移工作区，按实际抽样数复核。初始和百万行固定规模热步上传至多 1,605,244 B，
回读至多 152 B，提交、等待和映射各 2 次。普通窗口均值 38.02 ms。
触发 refinement 的百万行无死亡噪声重绑为 4/4/4，全死零供体为 5/5/5，纯重定位为 6/6/6。
4 GiB 纯重定位在更新前拒绝，同一 worker 提额后可重试。满容量全死零噪声组在 4 GiB
完成六步并保存。全死加默认噪声在 6,005 MiB 完成重绑，有余量时在 8 GiB 完成两次追加。
百万行重定位的跨提交配对上界为 500,000，独立 1 和共享 0.75 在 6,011 MiB 均完成六步。
纯最大权重门槛 1 的全新 CLI 在 4 GiB 两次全死抽样、零配对，六步保存。
历史按步龄衰减后与本帧打包峰值取大。半衰期 20,000 按 2、3、4、6 步保存均完成，
包括再入首步与细化重合的情形。无历史的冷步按打包 logit 及 sigmoid 误差预检。
同一半衰期、门槛 0.999 时，4 GiB 两次抽样均无供体，六步保存。高初值、外部合法
大于 1 的权重和未知历史仍保留供体预算。第九轮按指数区间、设备误差和 FP32 格点核算。
负端两邻、旧 64 个与新增 5 个位型、固定透明度与三判据的有限窗口均在 4 GiB 完成六步。
短窗取本代已打包的 Adam 矩和步龄，保存再入重读冷包，真实分裂后撤销旧界。
第十轮逐步核偏差校正和噪声重绑后的尺度下界，分开核投影截止、光栅、权重历史与正评分，
按可活行与正分供体分别核算抽样控制和可发布配对。默认率三判据和不可见零率组在
4 GiB、单活行和零门槛无过期连续噪声在 6,005 MiB 完成六步及保存。
第十一轮复核世界裁剪和非零门槛下的连续噪声、分裂后供体数量、稀疏外部权重及有限步龄。
第十轮独审九组在原预算完成六步保存。收紧门槛的三项在 4 GiB 完成，其余六项在 6,005 MiB 完成。
98 个进程共 4,940 个提交步，97 份 PLY 通过有限性检查。verify 9/9，第十一轮按 e851 复判通过。

[C16.01 正式候选清单](c16-01-candidate.md)记录实际 Release、无覆盖环境、默认 medium 生效配置、
逐文件与逐帧校验、启动日志及隔离反例。首次返修补查大小写别名、辅助对象类型和错误重试，
Rust 在 Started 后零步取消。C16 后续分组与 3,000 步预检待执行。

[提交级执行任务书](spirula-3dgs-execution-tasks.md)将上述 28 个切片拆成 52 个
子任务，明确实现落点、接口/状态迁移、参考 golden、失败/资源测试与合并条件。
**2026-11-15 调整**：不再开发 Python 评测工具；直接编译、运行正常 Spirula
C++ 程序，先取得训练/评估/保存基线，再与 Rust 实际入口对照。任务书 §8 记录真实训练差异、
完整默认策略/增长/常驻、正式评估恢复/生命周期、全选项及最终三场景质量/耗时的验证依赖。
S00 保留对应证据要求，不把 observer/
typed/provenance 工具完善作为全局前置；已有文件与失败记录保留，不补记通过。
功能状态不变，未合并 worktree 的产物不提升本表状态。

**2026-11-17 第一里程碑**：开发顺序改按[第一里程碑 FT（默认 medium 第一次训练）](first-training-milestone.md)
推进，FT0–FT8；路线图见 [DEVELOPMENT-ROADMAP.md](DEVELOPMENT-ROADMAP.md)。
FT0 已取得[正常 C++ 原生构建、两步训练/保存/评估和随机源记录](ft0-direct-baseline.md)；
原始输入目录及样本已核验；完整三次运行均完成，平均 PSNR 25.395067，
带参考且要求真实 GPU 的完整 verify 已通过（9 checks，291.7 s）。
[质量门禁 v1](ft0-quality-gate.md)在 `bf62618` 冻结。FT0 的 7 项任务均已完成，合并提交为 `82b1546`。
FT1 的[契约与最终验收](ft1-input-split.md#缓存压力修复与最终验收)覆盖正式
`spirula train` 经 application 的配置化原生路由、真实设备能力、共同划分、
原图内参拟合、默认辅助输入缺席与 RGB8 header 准入，以及配置/解析/prepare/
plan/完整性检查/loader/步内阶段的受管载荷预算。
Cursor 实现并经独立审查修正。代码 tip 为 `432dc0c`，经快进进入 `main`。

最终 CLI 在 Apple M5 Max / Metal 上完成原尺寸 Truck **48 步、48 个不同帧**，
cap64/SH2、251 帧的 219/32 interval-8 划分，默认 `load_*=true`，
运行长度 48、LR horizon=30000。延长训练发现的第 37 步 cache 压力失败保留；
修复仅在 B1 loss 分配前按需求回收未被 pin 的 quiescent LRU RGB cache，
以实际释放 capacity 增加后续余量。三个 epoch 的 loader 周转与精确 credit
回归通过。主机/设备上限仍各为 **512 MiB**，不宣称 allocator/RSS、
opaque BTree 节点、Arc 控制块、线程栈或驱动内部存储的进程总量。

同一最终 CLI 两步复核通过：prepared 输入 `81127268`、plan/config
`47635`、owner setup `82298271`、外层配置 `2204` 字节，输入和计划摘要
保持不变；百万容量在 GPU/模型前以 **805162148 > 536870912** 分项拒绝。
无 config 的默认 medium 仍明确拒绝量化；受限入口不替代默认 medium、
留出集质量、增长、评估或导出验收。
`--steps` 只覆写 `num_iterations`，保留 `max_steps` LR horizon；
`--config`/`--eval-*`/`--seed` 在身份和计划前生效。
Formal guard 要求显式关闭尚无 consumer 的后续阶段功能；默认辅助字段在
数据集缺席/非活性证明后保留原值。历史 schema/digest、`train --out`
checkpoint/PNG 与 cap32/SH1 诊断保留。FT2 的默认初始化/调度验收见下文，
FT3 的正式训练 worker 迁移见下文。详见
[owner 契约](native-model-owner-step.md)与
[第一里程碑验收记录](first-training-milestone.md#5-验收记录)；
P5-F02 保持当前。

2026-11-22 的 [Q0 计时复测与 Q1 常驻裁剪](cpp-rust-training-comparison-20261122.md)
记录了 Truck 3,000 步配对、Q0 可见行屏幕梯度与 loss 摘要合并，以及带默认硬裁剪的
Q1 隔离测试。默认 Medium 的设备端增长评分、噪声与 fused 路径仍待接入。

FT1 **实现与验收已完成**：最终要求真实 GPU、固定参考与 Truck 的完整
`cargo run --offline -p spirula-xtask -- verify` **9/9、319.2 s**，
tests 302.8 s、clippy 8.1 s；日志和 SHA-256 见
[最终门禁](ft1-input-split.md#最终完整门禁与完成边界)。
文档收尾后复查 docs/fixtures/diff，未再改 Rust。当时内部下一执行点为 FT2，
全局唯一当前仍为 P5-F02；完整默认 medium 里程碑尚未关闭。

[FT2 参考初始化与默认调度](ft2-initialization-schedule.md)的默认路径**实现与验收
已完成**：Cursor 分两项实现，独立审查修正后，17 组实际 owner 初始化全部
tensor 最大绝对误差 0；两个 SH4 与 empty 明确拒绝。组合既有 LR/SH 与
refinement/noise 谓词，14 组实际 C++ 边界对照通过；默认 inactive budget
不降低预分配，实际 cap 受模型 capacity 限制，失败重试不推进调度。
最终正式 CLI 的 13 项真实 GPU 回归及 cap64/SH3 Truck 48 步/48 帧通过，
active SH 0→1→2→3；完整 verify **9/9、360.5 s**（test331.6 s、
clippy12.3 s），原始日志、源码/二进制哈希见契约。
FT2 的代码 tip 为 `545d21f`，经快进进入 `main`。
active progressive resolution 和完整 S03/S04 可选分支仍开放。

FT3 由 Cursor 实现正式 `spirula train` 的原生 worker 步进和留出帧诊断。
代码 tip 为 `1c3edc0`，经快进进入 `main`。
原尺寸 Truck 的 C++/Rust 4 步和 48 步对照均退出 0，末步 loss 下降，同一留出帧
PSNR 上升。完整真实 GPU verify 9/9 通过（395.7 s）。命令、指标与日志见
[FT3 验收](ft3-native-training-worker.md)。

FT7 的[留出评估和 PLY 产物切片](ft7-evaluation-artifacts.md)记录共同指标、
末步模型身份和周期产物契约。完整 Truck 质量验收与正式耗时对照仍待完成。

P5-F04 的[held-out 分段 telemetry 窄切片](p5-f04-eval-telemetry.md)已将 common
评估的 RGB8 读入、渲染/像素准备、指标计算 host 时长以及评估 host/GPU payload
bound 同步写入 `HeldOutEvaluated` 与 `metrics.json`。字段来自真实 owner endpoint，
bound 是准入上界，不是 RSS/VRAM 采样。颜色校正、C++ 配对质量、三场景归档和
完整 P5-F04 门禁仍待后续切片。

2026-11-18 在 `main` 上使用固定参考源码、原尺寸 Truck 和真实 GPU 复跑完整
`cargo run --offline -p spirula-xtask -- verify`，**9/9** 项通过，用时 **618.1 秒**。
日志 `artifacts/ft0-ft3-main-verify.log` 的 SHA-256 为
`7e58c0c65c6897f588a7c9442f0e7e7eace08d8dec698aeb93d7c3785d80aa8b`。

FT4 的 FP32 RGB appearance 已接入正式训练，通过原尺寸 Truck 4/48 步
和固定 C++ VJP 回放。留出帧 PSNR 从 6.49 升至 10.91 dB，主机、设备预算各
512 MiB。正式训练也已接通同尺寸 PNG16 深度和 RGB8 法线监督，Metal 上
完成了两种监督各自运行及共同运行时的网格开关检查。集成候选保留默认 q1 和
fused 请求，原尺寸 Truck 4/48 步均退出 0，留出帧 PSNR 从 8.69 升至
13.84 dB，固定 C++ 从 8.72 升至 13.28 dB。见
[全尺寸量化对照](ft4-native-appearance.md#全尺寸-truck-量化短程对照) 和
[geometry 对照](ft4-geometry-appearance.md)。

2026-11-22 的集成批次包含 FT4–FT7 训练切片、FT8 提速候选、旧检查点发布元数据读取保护
和留出图像完整性回归。在 Apple M5 Max / Metal 上使用固定参考源码和
`SPIRULA_REQUIRE_RENDER_GPU=1`，`cargo run --offline --locked -p spirula-xtask -- verify`
通过 **9/9** 项（635.1 秒）。验证源码树为 `5c9da4d163a8776c13d8b85b10d6c640ecad4747`。
日志 `artifacts/training-integration-xwqox_4q/retry-3/verify.log` 的 SHA-256 为
`17251b31e048ef6a7f475f24b438a03b9e6a46cb2284084ae298819371549809`。
P5-F02 保持当前，完整质量和端到端耗时门禁仍开放。

P5-F02 的 S00–S11 按 [内部里程碑 M1–M7](p5-f02-milestones.md) 关闭，每个里程碑
列出先行证据、剩余任务和验收标准。M1 已改为直接 C++ 对照基线，并作为 FT0
执行（[FT0 任务清单](M1-TASKS.md)）。下文各切片记录都是先行证据，不关闭里程碑。

[C++ 训练实现复刻与性能计划](cpp-training-implementation-parity.md)给出从 FT8
Release 诊断到设备常驻、原生 Q1/fused、增长与产物对齐的实施顺序。完整实现按
S00–S27 闭账，最终在 Truck、bicycle、room 同时验收质量和端到端耗时。

S00/S04 新增[实际采样与参考重复证据](sampling-order-evidence.md)：默认磁盘
预取按完成顺序消费，固定 seed 仍可能改变帧序；显式 CPU 缓存可用于受控
trace，但跨增长重复仍有状态/relocation 差异待定位。既有“乱序预取不改变
训练顺序”的要求不能冒充参考默认行为；完整策略和正式基准门禁保持不变。

S01.1 修复 preset 覆盖显式字段的问题，并纳入 CLI 实际可达的隐藏
`academic-baseline`。[配置 oracle](../../tools/strategy-golden/README.md)
覆盖 16 组 × 251 字段；[边界与验证](train-plan.md)明确区分配置展开、
实际训练消费和仍未验收的 S01.3 预算。S02.1 的
[prepared RGB8 身份链路](prepared-dataset.md)已接入生产训练/恢复，加载时验证并
解码同一份字节；辅助输入和完整预处理身份仍未验收。默认各向同性种子的 GPU
连续/恢复差异已记录，不能以本切片的非退化测试完成恢复轨迹验收。
[受控更新审计](isotropic-update-evidence.md)进一步复现无序列化时的差异，
定位近零 f32 VJP 残差被现有 Adam 放大的机制；S05/S08/S18 的门禁已细化。

S01.3 的[GPU step 预算修复](training-step-budgets.md)接通 worker 的剩余
host 预算及实际存活 GPU 资源扣减，复用 forward/backward owner 的 preflight，
覆盖拒绝、状态不变与恢复预算后重试。计划层估计式、初始化和增长预算仍开放。

S01 的[历史计划兼容修复](train-plan-compatibility.md)保留三个 schema-1 writer
和 schema 2–5 的 payload、摘要、迭代语义和匹配检查点；schema 5
(`gpu-loss-v5`) 由基线 `aa87329` 真实 writer 冻结。新计划使用 schema 6，真实 GPU
重新准入显式生成新摘要。完整 CLI 历史恢复和完整计划内存估算仍未验收。

S01.3 的[render owner 查询](render-resource-bounds.md)已接入
[schema-6 step+native-init memory admission](owner-memory-admission.md)：实际
f64 参数/Adam，source×tile/pair-cap 界限、阶段同时存活 payload 和单 buffer/总
GPU 峰值分离；schema 6 另独立签名
[native production init](native-production-init.md) 的峰值/retained 布局事实，
与 `admit_native_production_layout` 精确一致，且不与互斥的 legacy step 载荷相加。
历史 schema 1/2/3/4/5 保留原摘要。loader/解析数据、增长、appearance/量化和编码
快照等全生命周期预算仍未验收；不把现有 SH0 step + native init 范围冒充完整
S01.3 或完整训练内存准入。

本切片候选由 Lead 独立门禁（DSH `bash-9a403daea7524ab5`，非 `aa87329`
历史记录）：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`
退出码 0，**9/9 通过 / 188.4 秒**；fixtures 315/13 format；docs 75/127/842/26；
policy 9/19；reference source identity 1837 + pin `9a24f099…`（不认证
build/binary）。相关 suite：`native_plan_budget` 5/5、`native_production_init`
9/9、`plan_compatibility` 11/11、`owner_memory_admission` 7/7、S01 admission
15/15。host `aarch64-apple-darwin`。详见
[native-production-init](native-production-init.md)。不宣布完整 S01.3/S00/
P5-F02 完成。

S03 的[参考种子数值实现](seed-initialization.md)已有 20 组固定源码对照，
包含 KNN、cap/repeat/pick、RNG 和 SH0–4/SB 布局。生产模型/预算/颜色及
入口接入仍开放；它不关闭 S03 或 P5-F02。

S03 的[原生初始化模型 owner](initialized-model.md)保存完整 f32/WXYZ、SH/SB
及 inactive 容量，区分源数量/n/capacity 和 stored/active 颜色布局；移交不复制
张量。schema-3 真实 writer/checkpoint 已归档。生产仍使用旧 SH0/f64 step，
生产训练循环的新模型消费和版本化生命周期预算尚未接入。

S02/S03 的[共享 point→splat CPU 颜色转换](seed-color-conversion.md)已接入
初始化，覆盖六 gamut/五 transfer/线性编码的 3,600 对原生转换，模型 v2
保存目标颜色空间；完整 image/GT/HDR/GPU 颜色管线仍开放。

S05 的[原生颜色渲染消费](native-color-rendering.md)已将初始化 SoA 模型接入
真实 CPU/GPU SH0–4/SB0–8 合成和完整容量梯度，保留 raw WXYZ、暖启动布局、
保存身份和阶段资源界限。[原生投影归一化修正](projection-normalization.md)
以实际 Vulkan forward/backward 撤回此前 raw 旋转公式解释，保留存储值并
在投影处 normalize，VJP 回到存储参数。生产 native update、全生命周期新版本准入及完整
image/GT/HDR 颜色链仍开放；不提升 P5-F02 或最终质量/耗时/UI 出口状态。

S00/S08 的[原生 fp32 优化器 oracle](native-optimizer-oracle.md)已采集 17 组
真实 Vulkan/MoltenVK 更新，并以实际生成的 Metal 代码定位 SAM/score 的新尺度
读取时序。样本、原始 shader 身份和独立回归用于下一步 native owner 更新，
其后[原生 FP32 更新](native-fp32-update.md)已实现同一 f32 owner 的 CPU/GPU
参数/moment/visit/score 更新与联合渲染→反向→更新→新图像。Metal 轨迹的 CPU
参考显式接收实时设备 pow 系数，原始纯 host 第29步偏差保留为反例；短/29/100步
与200个prefix保持原误差门限。它不关闭生产准入、调度、GPU常驻或默认量化门禁。
FT6 的[默认 level-1 量化存储](native-quantization-storage.md)已落地 fused
SH16 / SH8·non-SH16 Adam packed consumer、owner 事务与窄 q1+B1+fused 准入；
growth-disabled q1 将物理行定为初始化 active（逻辑 `cap_max` 仍在配置/digest），
使原尺寸 Truck setup 落入 512 MiB；步进 Metal 证据与 densify 迁移仍开放。

S05/S08 的[normalized view radius](native-view-radius.md)从实际 CPU/GPU 投影
输出无量纲统计，按 full-capacity/source 顺序借用；原生 API 样本覆盖逐相机、
累积 max、clipped-AABB cull 和旧值保留。该输入用于后续 SAM/screen 消费，
不以像素半径替代，也不提升完整更新或 P5-F02 状态。

S11/FT6 的[参考 FP16 图像存储边界](native-image16.md)实现 host RTE packed RGB
（偶数像素尾、三 word 像素对）及 owner render→loss 选择缝；[fused 接受/报告](ft6-quantization-fused.md)
保持请求标志真实并以显式 split 执行。

S06 的[基础 RGB/YUV loss](native-rgb-loss.md)提供原生 scalar/map/全部 pixel
adjoint 对照，真实 CPU/GPU 执行并接到 native backward。它使用通道均值、
mask/saturation 规则，并记录原生零 MSE 的 NaN。[One-scale SSIM](native-ssim.md)
以 isolated `fused_ssim_inplace_vk` 为主契约（plain + blur-tolerant；
exact/black/all-mask/near-match 有限），CPU/GPU 与 render→backward 接线；组合
路径 NaN 仅作 RGB 旁证。[默认 L1+.2 blur SSIM](native-default-loss.md) 已由
owner 消费，绑定实际 plan/config 及自动尺度阈值，135 组原版尺度边界可核对。
[原生多尺度](native-multiscale.md)已接入 CPU/WGSL 金字塔与 native VJP fold
（独立 128 例 119 finite+9 reject；all-masked `N>1` 24 例最终有限清零）；
[原生 uniform/B1 发号](native-uniform-schedule.md)接入 opt-in owner 的持久 MT64/shape
group/epoch 事务；原版 CPU/no-validation 序列可逐项核对，DISK/deficit/完整 sampler
仍开放；required-GPU verify **8/8（202.1 s）**。
[同尺寸 split-batch owner](native-split-batch.md)新增真实逐图前后向、host f32 梯度
累积、最大 radii 和一次 optimizer/年龄提交；原版 B1/B2/B3 和异尺寸算子 goldens
可核对；同尺寸 B>1 另准入 raw LossFull Max/Sum/Avg DeviceF32 折叠与有序来源身份。
后续[异尺寸 uniform 调度与 owner](native-heterogeneous-batch.md)已接通 full chunks/
first-fit tail packing、CPU/GPU 更新与跨 epoch 失败重试；条件化/learned 评分、
GPU 常驻和完整策略仍开放；batch-score slice
最终候选完整 required-GPU verify **8/8（161.2 s）**通过；不代表最终质量/训练
耗时门禁或 P5-F02 完成。
[受限 raw score-map](native-score-map.md) 已接通 plain+BT dual-map、BT λ0 blur、
owner 只读发布；304 组 fixture 与独立 CPU/Metal 各 4,000 组固定门槛通过，旧评分驻留及首分配前预算有回归。
[pixel score→per-splat raster 统计](native-raster-score.md) 在 NativeRenderer/owner
边界接通 Max/Sum/Avg 消费（CPU+WGSL）；fixture 已换成原版 API capture 并逐 bit
硬对照；已修正旧测试的 alpha cutoff 错配（1e-4→原版 1/255），
DeviceF32/WGSL 按原版 8×8 局部 f32 归约；CPU/GPU 直接对原版统一 abs≤2e-5，
不再使用实测包络。[步内 raw raster 绑定](native-owner-score-binding.md)把真实
forward/loss 的评分连到 owner 事务，发布来源 model/frame/step、全 capacity 分数；
拒绝外部未绑定状态覆盖并计入旧/新评分存活预算。不关闭 S07/S12，
不用 screen-gradient 冒充 densify score。SCIELAB/FLIP、常驻归约与 default-worker
切换仍开放，P5-F02 不提升。
[已提交模型单留出帧评估](native-fixed-view-eval.md)已接通 prepared index→native
CPU/GPU forward→upstream clamp→PSNR，携带模型/帧/逻辑步身份且不改训练状态；
仅支持已声明的 RGB8/无 appearance 分支，不提前完成 S16/P5-F04。
[终点评估 application/CLI 入口](native-endpoint-eval.md)进一步接通同一 owner 的
最终提交→Evaluated→Finished，显式 `--eval-index` 先隔离训练帧；不关闭正式多帧
eval 或 UI 指标；required-GPU verify **8/8（235.5 s）**。
[正式 float 评估指标](native-eval-metrics.md) 已提供 held-out/GT 帧
`NativeEvalMetrics` 共同 CPU 口径：每图 double SSE→f32 PSNR，double 均值→f32；
原版数值 fixture、稀疏帧 ID、fallible 身份校验和逐 1024 像素取消已覆盖。
只消费调用方 float 对，不占有 sampler/model/RNG/loss/held-out renderer。
完整 held-out 配对和训练耗时门仍开放。
raw score-map 于 2026-11-03 required-GPU verify **8/8（261.3 s）**，fixtures 97；原生多尺度切片 required-GPU verify **8/8（319.8 s）**，fixtures 95 / docs 75 features；
完整验收、阶段传输成本与证据归档见多尺度契约。实现遵循[原版实际反向观察](native-multiscale-evidence.md)：部分 mask 与
单行/列的原版 VJP 和标量 FD 存在明确差异，不能自行替换池化伴随。

[评分图算术独立审计](score-conditioning-arithmetic-audit.md)记录未合并候选的
整数统计与后端算术差异、已知绝对门失败和下一步验证方案，不表示验收完成。
离线原语误差契约候选见
[score-conditioning-primitive-accuracy.md](score-conditioning-primitive-accuracy.md)
（`primitive-contract-v1`）；不表示 conditioning / P5-F02 验收完成。

S04/S08 的[原生步调度](native-step-schedule.md)把有效优化器字段 + frame_scale
+ logical step 解析为 `NativeFp32UpdateConfig`/active SH，并在真实 GPU
forward→RGB→backward→update 上消费；默认配置允许已接入的 Q1/fused 请求并记录显式
split 执行。无 lifecycle
时仍拒绝 per-splat；[pre-step 计数事务](native-step-counters.md)提供真实
full-capacity 年龄 owner 与调度准入。历史 `TrainingWorker` 只由显式旧参数路径消费，
P5-F02 的默认 medium 质量与完整策略门禁仍未关闭。

| 编号 | 功能点 | 契约 | 状态 |
|---|---|---|---|
| P5-F01 | 训练 worker 与 step 调度 | [training-worker.md](training-worker.md) | 已完成 |
| P5-F02 | 参考初始化、loss 与优化器 | [现状契约](loss-optimizer.md)；[S00–S11 方案](spirula-3dgs-parity-plan.md)；[里程碑 M1–M7](p5-f02-milestones.md) | 当前 |
| P5-F03 | refinement 与剪枝语义 | [S12–S15 实施方案](spirula-3dgs-parity-plan.md)；实现未开始 | 未开始 |
| P5-F04 | 参考评估与进度事件 | [S16–S17 实施方案](spirula-3dgs-parity-plan.md)；实现未开始 | 未开始 |
| P5-F05 | checkpoint 保存与 resume | [checkpoint.md](checkpoint.md) | 进行中 |
| P5-F06 | stop、cancel 与部分失败 | (not started) | 未开始 |
| P5-F07 | 训练端到端验收 | (not started) | 未开始 |
| P5-F08 | 可执行 TrainPlan 与能力校验 | [train-plan.md](train-plan.md) | 已完成 |

P5-F08 的代码位于 `spirula-train`，只负责把兼容配置、数据集摘要和
`spirula-gpu` 的窄能力快照解析为可执行计划。它不启动 worker、不读取文件、
不创建 GPU 资源，也不把 `wgpu` 类型暴露给业务层。P5-F01 至 P5-F07
仍按 [docs/project-plan.md](../project-plan.md) 的依赖顺序推进。

验收命令：

```text
cargo run -p spirula-xtask -- verify
```

P5-F08 合并提交和 verify 结果在该功能契约及主线提交记录中维护。

P5-F01 已完成：训练调度复用 P3-F08 的有界 RGB8 loader/sampler，fake 与
真实 GPU forward 诊断使用同一 step 接口，进度适配进入现有 application
owner。P5-F02 已有 CPU L2/Adam 和 GPU forward/VJP→host update，CLI train/resume
及 Slint 训练帧已有早期探针；完整参考配置、优化策略、refinement/eval、全状态
恢复和交互模型展示仍待实现。P5-F08 计划当前承认的范围不能替代执行支持。

S00 的 CLI→io 前置门禁已在 `648ab53` 修复；本机固定 `9a24f099` 新构建 binary
已核对版本/hash，但严格采集校验、账本与张量 oracle 尚未验收。接下来按
[首轮任务书](spirula-3dgs-parity-plan.md#52-首轮实现任务书与交付顺序) A–H 推进：
worktree/provenance→生产 API 观测→字段消费账本/重放→参考数值基线→生效计划/
真实预算→预处理→初始化→采样调度。正式 float PSNR/SSIM 口径见
[评估契约](spirula-3dgs-parity-plan.md#71-正式评估口径已核对的固定行为)。
原阶段代码 tip 和历史 verify 保留在各契约；它们不代表新复刻目标已通过。

S02.1 的只读 prepared dataset 身份契约见
[prepared-dataset.md](prepared-dataset.md)；它只绑定解析后的相机、点、split、变换和
引用图像内容，并接入既有 RGB8 loader/worker；不提前完成像素语义或参考流式 sampler。

S04.2 的受限发号/完成/消费/提交 trace 见
[native-sampler-trace.md](native-sampler-trace.md)；对照 pinned DataManager CPU 与
DISK ready-queue，不切换默认 worker，不关闭完整采样/progressive 门禁。

受限原生模型 owner 训练步适配器见
[native-model-owner-step.md](native-model-owner-step.md)；prepared 帧一步原生
forward/RGB/backward/lifecycle。默认配置化 `spirula train` 由
`NativeTrainingWorker` 消费该 owner；`TrainingWorker`/`GpuTrainingStep` 保留给显式历史
`--out` 与兼容 checkpoint 路径。
同一 owner 的 B1/B2 Metal 回归已确认 effective regularizer 配置和 full-capacity
max-radius 统计进入 optimizer；配置化默认入口消费该 owner，正式 medium 质量门禁仍开放。
[native-resident-loop.md](native-resident-loop.md)进一步提供 GPU-owned
FP32 参数/moments/counter ping-pong、warm 多步更新、显式 snapshot/restore 和
post-write failure 语义；forward/loss/VJP 常驻与默认 worker 的完整常驻门禁仍开放。
应用侧有界多步桥接见
[../phase-6/native-owner-session-bridge.md](../phase-6/native-owner-session-bridge.md)
（S21 先行；不新建 session SM）。

本次文档修改的验证记录统一见
[详细计划的验证记录](spirula-3dgs-parity-plan.md#9-本次文档变更的验证记录)。

2026-11-06，P5-F02 默认 loss 运行时预算补强（不提升功能状态）：
[loss 契约](loss-optimizer.md)与[owner 准入](owner-memory-admission.md)记录
caller 保留状态扣减、staging+graph 联合预检和转换取消检查。真实 Metal 测试
覆盖预算不足后的无发布/释放/重试，以及 L1/L2 配置两步参数/moments 差异。
在 macOS / Metal、固定参考 checkout、`SPIRULA_REQUIRE_RENDER_GPU=1` 下，
`cargo run -p spirula-xtask -- verify` **8/8 通过（195.2 秒）**。首轮因外部
`CARGO_TARGET_DIR` 与打包测试的固定路径不一致失败，改用 worktree 的标准
`target` 路径后全部通过；未修改无关打包代码。

2026-11-06，P5-F02 [计划格式兼容补强](train-plan-compatibility.md)：
新 writer 使用 schema 4，版本化配置损失与 typed snapshot 的预算；schema 3
按真实归档 writer 的公式、布局和 shader 长度冻结读取。旧精确 host 预算
600,998 字节回归与七组逐字段资源 golden 已加入。在 macOS / Metal、固定参考 checkout、`SPIRULA_REQUIRE_RENDER_GPU=1` 下，
`cargo run -p spirula-xtask -- verify` **8/8 通过（281.2 秒）**；归档 writer
重新生成的 **22/22** 个文件逐字节一致。

P5-F02 的[默认 worker GPU 损失](worker-gpu-loss.md)复用已有 WGSL
RGB/YUV、SSIM/BT 与多尺度 kernel；schema 5 准入 loss device scratch 和
单 buffer 上界，旧 schema 4 保留 CPU loss 与原摘要。成功前向后的 loss
cancel/OOM/submit/timeout 保留 model/Adam/sampler/进度，清理后可重试。
required-GPU 完整 verify **8/8 通过（281.6 秒）**，110 fixtures、75 features；
S09 常驻、完整策略仍开放。

S01 的[原生 owner 有效配置绑定](native-model-owner-step.md#s01完整有效配置绑定修复)
补齐全部 251 字段与 `plan.config` 的同值校验：初始化、LR、正则或颜色等独立
配置失配在初始化前拒绝，application 只产生 Failed(0)，不启动训练更新。
未更改 plan/checkpoint 格式或 P5-F02 状态；required-GPU 完整 verify
**8/8 通过（213.4 秒）**，owner **18/18**、application bridge **9/9**。

S04.2/S04.3 的[异尺寸 uniform split-batch](native-heterogeneous-batch.md)复用同一
native owner/bridge（v4）与每步一次 FP32 lifecycle 更新；原版 21 组多尺寸、80 组
libc++ 等长 fragment 排序及 heap fallback 为独立对照。旧 B1/同尺寸序列保留，
最大图 map 预留和 sampler 工作区预检已补齐；P5-F02 仍为当前。
最终 required-GPU verify **8/8（306.7 秒）**，111 fixtures；独立补记 docs 检查
75 features / 110 files / 710 links / 26 error codes。

S04.2 的[render-floor batch 推导](native-render-batch-policy.md)复用原版 seed/frustum
分位数与 cap 分支，native owner 实际消费，application transcript 同源预检。
P5-F02 仍为当前；完整策略/默认 worker、常驻、正式质量与耗时门禁仍开放。
最终 required-GPU 完整 verify **8/8（216.4 秒）**、112 fixtures；docs
75 features / 111 files / 720 links / 26 error codes。最初共享构建目录导致旧打包
测试找不到 binary，补任务临时 target 链接后 focused **2/2** 与完整复跑均通过；
提交前移除链接，不改变打包/产品算法。代码 tip 与合并对应本切片的 FF 提交。

S00.1 的[源码身份硬门](reference-source-identity.md)支持普通/linked worktree、
canonical root、固定 local origin 与全部 tracked blob/mode；baseline/shell/verify
及 render-floor observer 使用同一实现。坏参考不再仅警告；完整构建/二进制来源链
及 S00 其余条件保持开放，P5-F02 仍为当前。代码 tip/FF 合并对应本切片提交。
2026-11-07，最终代码 required-GPU 完整 verify **9/9（231.1 秒）**，112 fixtures；
docs 75 features / 112 files / 729 links / 26 error codes。两次 fresh observer 的
数值数组与原 fixture 精确相同；坏 pin/隐藏修改/Git 环境重定向的拒绝证据见契约。

S00.1 的[构建来源凭据](reference-build-identity.md)在独占 fresh CMake 树构建
production CLI，再只替换 entry object 链接既有 step-config observer；保留实际
objects/SPIR-V/embedding/compile/link/dependency 与 binary 身份，并提供只读
receipt 核对。S00 的 typed 生产张量、随机控制和 replay 等出口仍开放。
2026-11-07，fresh 构建 136 objects / 1,115 SPIR-V / 1 embedding TU，host observer
27 cases 与旧 fixture 精确相同；receipt 小回归 11/11、真实七类反例均通过。
required-GPU 完整 verify **9/9（428.8 秒）**，112 fixtures；最终 docs
75 features / 113 files / 738 links / 26 error codes。代码 tip/合并对应本切片 FF 提交。

S00.2 的[有界安全采集](safe-oracle-capture.md)通过构建 receipt 准入真实 host
observer，保存 raw/stdout/stderr，在同父目录独占 staging 校验后用既有 NOREPLACE
原语一次发布。失败保留原始证据，已有/并发目标不覆盖；S00.3–S00.7 和 P5-F02
完整训练出口仍开放。
2026-11-07：focused 10/10、CLI 3/3；两次真实采集与原始 build raw 逐字节相同，
真实并发发布单成功者及失败方保留完整同级 staging 均通过。required-GPU 完整
verify **9/9（435.8 秒）**，112 fixtures；docs 75 features / 114 files / 744 links /
26 error codes，代码 tip/合并对应本切片 FF 提交。

S00.3 的[严格 typed oracle manifest](typed-oracle-manifest.md)已接入普通 fixture
门禁和 seed/strategy/step consumers。bundle 保留原始配置与 host 观测，显式绑定
shape/stride/hash、source/valid/capacity 和五组 quality；读取前完成预算与路径
检查，读取时再次校验 hash。生产训练张量、会话随机流和 replay 仍开放，P5-F02
保持当前。

S00.3 严格 typed manifest 的代码 tip / FF 合并为 `255a18a`。
2026-11-07 required-GPU 完整 verify **9/9（444.0 秒）**：287 fixtures、9 format
checks；docs 75 features / 115 files / 747 links / 26 error codes。小型 fixture
已由 seed/step/五 quality 配置测试实际消费，S00 的生产张量/RNG/replay 仍开放。

S00.4/S01 的[共同训练入口 guards](reference-config-admission.md)通过固定生产对象
采集 63 个条件/控制/首错与 academic preset case，接入新 plan、默认 worker 和
native owner 的执行前检查。旧计划读取和摘要保留；academic 默认的非 opacity /
非 revised 组合遵循参考拒绝，显式 opacity 可通过本函数。该切片不是完整字段账本。
2026-11-07：63 个原版 case 两次 raw 逐字节一致（32 接受 / 31 拒绝）；guard
逐例回归、两项执行入口/兼容回归、strategy 15/15 与历史 plan 10/10 通过。
最终 required-GPU 完整 verify **9/9（452.4 秒）**，288 fixtures、9 format
checks；docs 75 features / 116 files / 755 links / 26 error codes。
代码 tip / FF 合并对应本切片提交；P5-F02 与完整 S00.4 出口保持开放。

S00.4 的[参考源码字段账本](reference-field-ledger.md)使用固定生产构建的真实参数
经 libclang 解析四个 host 单元：251 字段、2,337 个类型匹配引用、155 个外层
control；九个已审阅 Rust seam 文件另登记 294 个源码读取点，计划落点单列。
普通 fixtures/verify 核对源码范围/hash、全量归属与过时 consumer；有参考时再
核对六份实际源码。它是 source inventory，不提升动态分支覆盖或 S00.4 完成度；
GUI/LPIPS/下游 Engine 与全部激活正反例仍开放，P5-F02 保持当前。
2026-11-07：两次 libclang capture 逐字节一致，最终三文件 repackaging 逐字节
一致；existing destination/workspace 输出拒绝保留既有证据。focused 9/9，最终
required-GPU 完整 verify **9/9（252.1 秒）**，291 fixtures / 10 format checks；
docs 75 features / 117 files / 765 links / 26 error codes。代码 tip 与 FF 合并对应
本切片提交。完整 S00.4 和 P5-F02 仍开放。

S00.4 / S01 的[会话分辨率准入](reference-session-resolution.md)调用原版
`TrainerSession::check_config` 观测 91 个启用/关闭、自动/手工、整数/范围/排序
和 first-error case（61 接受 / 30 拒绝），Rust 在新 plan、worker 与 native
owner 初始化前共享条件检查。历史 schema/digest 可读；旧非法配置在执行时拒绝。
两次 raw 逐字节一致；字段账本重打包为 302 个词法读取。本切片不实现实际
progressive 执行，也不覆盖独立 budget parser，P5-F02 保持当前。

最终 required-GPU `verify` **9/9（355.6 秒）**，292 fixtures / 10 format
checks；docs 75 features / 118 files / 774 links / 26 error codes。首次完整
门禁 workspace test 通过（452.8 秒），随后 clippy 指出分隔字符 closure 的写法，
改为等价字符数组并重打包账本；以上最终门禁是修正后的验收结果。
代码 tip 与 FF 合并对应本切片提交；完整 S00.4 和 P5-F02 保持开放。

S00.5 / S00.6 的[生产阶段typed观测](production-stage-oracle.md)已调用真实
TrainerSession/Engine，保留原版执行顺序，三进程六步与两次4→5→6增长。
96 records / 1,242段含完整checkpoint，正常f32全部finite；Rust严格读取、
噪声重算和源码绑定进入普通fixtures/verify。最终同seed帧序相同、84通道存在
差异（bilateral grid max_abs约0.08）；不冻结为Rust容差。完整随机状态、默认
变体、逐阶段Rust重放与S00/P5-F02出口仍开放。代码tip与FF合并对应本切片提交。

2026-11-07 最终 required-GPU `cargo run -p spirula-xtask -- verify` **9/9，
489.4秒**（workspace tests451.2秒，clippy30.2秒）；308 fixtures / 11 format
checks；docs75 features / 119 files / 786 links / 26 error codes。首次门禁发现
广域JSON浮点特性破坏历史checkpoint摘要，撤回该依赖特性后，新报告精确解析和
历史恢复10/10均通过，再执行以上完整门禁。最终仅补文档验收记录与清单归档，
再次docs/fixtures/diff检查；COLMAP输入必需的末尾空observation行使用单路径
whitespace例外，原始字节保留。没有提升P5-F02或S00状态。

S00.5/S00.7 的[生产阶段边界重放](production-stage-oracle.md)已补齐真实会话的
Rust 初态与 optimizer consumer：initialized 的 2,832 个 f32 逐位一致，三进程六步
共18个 CPU-with-device-bias/GPU 更新边界通过既有门限；同时修正预分配容量下
plain-color Adam 的 allocated-row stride/step 语义。固定输入边界重放不等于完整
前向、loss、sampler、growth 或恢复轨迹，P5-F02保持当前。

S00.6的[真实生产采样后态](production-rng-state.md)复用原版会话与seed接缝，
只读导出MT19937-64标准stream全312字及持续group/schedule/issued/cursor。
36边界与现有Rust uniform sampler逐一对照，22,464个continuation输出、group/
epoch计划和实际帧一致；原版单元开关访问检查flag的control object逐字节相同。
保持production-stage-v1及所有旧checkpoint字节；不推进默认worker、完整随机源/
DISK动态覆盖或S00.7轨迹门禁。代码tip/FF合并对应本切片提交，P5-F02保持当前。

2026-11-07 最终 required-GPU `cargo run -p spirula-xtask -- verify` **9/9，
260.1秒**（workspace tests256.3秒）；309 fixtures / 12 format checks；docs
75 features / 120 files / 799 links / 26 error codes。首轮仅历史打包测试因
worktree临时target链接位置错误而找不到binary；修正本任务链接后专项2/2与
完整复跑均通过，未改打包代码。提交前移除该临时链接；本次最后只补验收记录，
再次检查docs/fixtures/diff。原始构建、两轮最终状态、拒绝与finite审计、门禁日志
以artifact ID `production-rng`及其hash清单归档；功能状态不提升。

S00.6/S00.7的[真实增长抽样重放](refinement-sampling.md)直接观察原版LAS-add与
内部原始sampler/sort，三进程各两次生产draw及五个operator probe。完整key/rank/
donor及资格计数保留在严格raw-text fixture；CPU独立重算2,385个key并通过冻结
operator门限，完整离散选择精确一致。两轮独立build/capture的21条对应记录
逐字节相同；rehashed且保持排序/donor的假key仍被数值重放检出。GPU/完整
refinement和其他随机源仍开放；代码tip/FF合并对应本切片提交，P5-F02保持当前。

2026-11-07 最终 required-GPU `cargo run -p spirula-xtask -- verify` **9/9，
552.3秒**（workspace tests502.7秒，clippy38.3秒）；310 fixtures / 13 format
checks；门禁时docs75 features / 121 files / 810 links / 26 error codes。
最后仅补验收记录及旧stage/RNG文档的交叉引用，再查docs **812 links**、fixtures
与diff；提交前移除本任务临时target链接。外部artifact ID `refinement-sampling`
保留原始构建、两轮最终采集、拒绝/finite/repeat记录、门禁日志和hash清单，
不推进P5-F02或S00出口。

S00/S13的[WGSL加权donor抽样](gpu-weighted-sampling.md)复用真实GPU context/
资源账本/窄ABI，实现hash/key及八轮完整稳定radix排序，无host排序回退。
原版21个draw的2,385个key满足原冻结门限，完整rank/eligible/donor精确一致；
65,537源压力的GPU账本峰值4,850,152B与预检相等、返回归零。staged draw的
预算、取消、OOM/submit/map/wait失败及settle/retry覆盖；完整模型迁移与默认
worker仍开放。代码tip/FF合并对应本切片提交，P5-F02不提升状态。

2026-11-07 最终 required-GPU `cargo run -p spirula-xtask -- verify` **9/9，
566.9秒**（workspace tests516.2秒，clippy39.6秒）；310 fixtures / 13 format
checks；docs75 features / 122 files / 824 links / 26 error codes。新增GPU专项6/6、
原CPU重放5/5与decode完整性单测均包含在门禁。最后只补本验收记录，再检查
docs/fixtures/diff；提交前移除本任务临时target链接。外部artifact ID
`gpu-weighted-sampling`保存源码/既有原版fixture身份、专项与完整日志、提交patch
和合入时用户改动保留证据；本次无新增native采集，P5-F02保持当前。

新增[S12.1 staged refinement score state](native-refinement-score.md)：CPU owner
已覆盖 mean/max/geom、oversize、max-weight half-life、visit scaling 和 dead
criterion/stale 判定，并以 staging 事务保证取消不发布。它仍未接 donor、relocation、
split 或 growth，P5-F03 保持未开始。

S13.1 新增[relocation decision plan](native-relocation-plan.md)：dead destination、
weighted live donor、max relocate、cap 和 split budget 已有 CPU staged seam；全状态
迁移与增长提交仍开放，P5-F03保持未开始。

S13.2 新增[optimizer state migration seam](native-state-migration.md)：relocation 的
full-capacity moments、bias step、visit 和 score 规则已 staged 验证；模型参数、SH/
量化状态、generation 发布与增长回滚仍开放，P5-F03保持未开始。

S13.2 新增[long-axis model split rows](native-model-split.md)：参数行的 longest-axis
几何、opacity、DC/SH 复制已按 pinned 公式 staged 验证；generation、量化 codec、
增长回滚和默认 worker 接入仍开放，P5-F03保持未开始。

2026-12-07，默认 owner bridge 在 formal admission 通过后启用 refinement，配置化
CPU bridge 新增一次增长固定测试，核对提交后的 splat 数量从
初始值增长到 2 倍。该测试仅覆盖默认 owner 的一次真实闭环，量化、appearance、
counter 约束及多轮增长验收继续沿用 FT5 边界，P5-F03保持未开始。
