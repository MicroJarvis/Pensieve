# P5-F02 内部里程碑与验收标准

日期：2026-11-08；2026-11-15 按用户决策把 M1 改为直接 C++ 对照基线（见第 5 节）。本文把 P5-F02（S00–S11）拆成七个可独立关闭的内部里程碑
M1–M7。M/S 编号只在 Phase 5 内部使用，不新增全局功能编号，75 个编号不变。
功能状态仍以 [project-plan.md](../project-plan.md) 为准；切片范围以
[复刻计划](spirula-3dgs-parity-plan.md) 为准；提交级子任务以
[执行任务书](spirula-3dgs-execution-tasks.md) 为准。本文只负责关闭条件。

**2026-11-17 调整**：开发顺序改由[第一里程碑 FT（默认 medium 第一次训练）](first-training-milestone.md)
决定。M1 并入 FT0；M2–M6 中主线需要的默认路径任务并入 FT1–FT6，以端到端质量门禁先行
验收。本文 M2-AC*–M7-AC* 的逐阶段严格验收仍是 P5-F02 的关闭条件，在 FT 之后继续闭账。

## 1. 为什么拆分

截至 2026-11-07，P5-F02 已合入大量受限切片：S00 身份/采集/manifest/账本，
S03 种子数值，S04 uniform/B1 发号与 split-batch，S05 原生颜色渲染，S06 默认
loss 与多尺度，S08 FP32 更新与步调度，S09 常驻优化器循环等。其中大部分是
opt-in 原生路径或独立 seam。默认 `TrainingWorker` 仍走历史 SH0/f64 host Adam
路径，S00 的随机控制与门禁冻结也没有关闭。每份契约都写着“仍开放”，但没有
一处说明还差什么才能关闭。

拆分要解决三件事：

1. 每个里程碑有明确的入口条件和可核验的出口，能单独宣布关闭；
2. 对照门禁（M1）由 C++ 重复运行的波动确定，先于数值对齐（M2 起）冻结，避免看到 Rust 结果后再定阈值；
3. 默认路径对齐（M2–M6）与可选分支闭账（M7）分开，避免二者互相拖延。

## 2. 里程碑总览

| 里程碑 | 范围 | S 子任务 | 前置 | 对应复刻计划检查点 | 状态 |
|---|---|---|---|---|---|
| M1 | 直接 C++ 对照基线：原生构建、真实训练/评估/保存产物、Rust 对应运行、随机性登记与门禁冻结 | S00 中直接运行可得的部分 | — | §6 检查点 A | 已完成 |
| M2 | 生效计划、输入与初始状态进入训练入口 | S01.1–S01.3、S02.1–S02.3、S03.1–S03.3 的默认路径部分 | M1 | §6 检查点 B 前半 | 进行中 |
| M3 | 默认 step 调度与采样 | S04.1–S04.3 的默认路径部分 | M1、M2 | §6 检查点 B 前半 | 进行中 |
| M4 | 默认 FP32 非 fused 固定数量闭环，并切换默认训练入口 | S05.1–S05.2、S06.1、S07.2、S08.1–S08.2 的默认路径部分 | M2、M3 | §6 检查点 B | 进行中 |
| M5 | 设备常驻与提交/失败契约 | S09.1–S09.2 | M4 | §6 检查点 B 补充 | 进行中 |
| M6 | 默认 appearance、量化与执行变体 | S10.1、S11.1–S11.2 的默认路径部分，S04.3 appearance beta | M4（M5 可并行） | §6 检查点 C 中属于 P5-F02 的部分 | 进行中 |
| M7 | S00–S11 可选分支闭账与 P5-F02 出口审计 | S01–S11 全部非默认可达分支 | M1–M6 | §6 检查点 E 中属于 P5-F02 的部分 | 进行中 |

“默认路径”指已有[字段账本](reference-field-ledger.md)与 C++ 有效配置记录中，benchmark 数据在固定参考默认 medium 配置下实际触发
的分支。只在其他 quality 或显式覆写下可达的分支都归 M7。M4 固定数量 recipe
中关闭的每一项（增长、噪声等）都必须逐项列出，并以 C++ 源码或直接运行证明是
参考允许的覆写。

状态列沿用主计划的五个状态词，但只记录里程碑进度，不进入
`spirula-xtask docs` 的功能表解析。M2–M7 标为“进行中”是因为已有实现或先行证据，
它们的关闭仍须等待前置里程碑关闭。

## 3. 里程碑关闭规则

1. **证据**：每条验收标准在本文第 5 节记录测试名或命令、fixture/artifact ID
   和结果。没有执行的项写明“未执行”，不能打勾。
2. **入口**：关闭必须由该里程碑声明的入口实际消费。M1 的入口是直接运行的 C++
   `spirula train 3dgs` 与 Rust 实际训练入口，以及 verify。M2、M3 的入口是 application/CLI `train-native-owner`，它是 M4.5 将要
   设为默认的路径；M4 起的入口是默认 `TrainingWorker`/CLI train。独立 seam、
   单元测试和未经上述入口的 opt-in 调用只算“先行证据”，不关闭条目。
3. **门禁**：数值比较一律使用 M1 冻结的门禁；逐阶段比较复用已有参考 fixture，
   端到端比较直接对照 C++ 产物。M1 关闭前的数值对照只算诊断。
   比较不依赖新增 Python 工具或通用 observer/重放平台（见
   [working-rules.md](../agent/working-rules.md)）。
4. **总门禁**：关闭时运行带参考的 required-GPU 完整 verify 并记录结果；focused
   tests 和历史 verify 不能替代。
5. **状态**：关闭 M1–M6 不改变 `project-plan.md` 的状态。M7 关闭时才把 P5-F02
   改为 `已完成`、把唯一的 `当前` 移到 P5-F03，并按 [AGENTS.md](../../AGENTS.md)
   收尾清单同步 phase README、能力矩阵和根 README。
6. **回退**：已关闭的里程碑在后续发现分歧（如 M4 发现初始化差异）时重新标为
   `进行中`，在第 5 节记录原因，不在后续里程碑里吸收或放宽。
7. **顺序**：自 2026-11-17 起按 [FT 阶段顺序](first-training-milestone.md#3-阶段与顺序)推进。
   P5-F03 默认 refinement（FT5）在 FT3 完成后开始，因为它需要消费 FT3 的评分图和状态
   布局；原“M4 关闭前暂停”的规则被取代。已合入的 S12.1/S13.1/S13.2 seam 保留，不回退。

## 4. 各里程碑任务与验收标准

### M1 直接 C++ 对照基线（S00）

2026-11-17 起 M1 作为 FT0 执行，任务清单见 [FT0 任务清单](M1-TASKS.md)（编号 M1.n 对应 FT0.n）；
本节验收标准不变。

目标：直接编译、运行固定提交的 Spirula C++ 生产程序，取得真实训练、评估和保存
产物；在同输入、同有效配置下运行 Rust 实际入口，得到第一份可核对的差异清单，
并用 C++ 重复运行的波动冻结对照门禁。M1 不要求 Rust 实现对齐，只要求比较依据完整。

先行证据（已合入，保留但不再扩展工具链）：[源码身份硬门](reference-source-identity.md)、
[fresh CMake 凭据](reference-build-identity.md)、[安全采集](safe-oracle-capture.md)、
[typed manifest](typed-oracle-manifest.md)、[共同准入 guards](reference-config-admission.md)、
[字段账本](reference-field-ledger.md)、[会话分辨率准入](reference-session-resolution.md)、
[生产阶段观测与边界重放](production-stage-oracle.md)、[生产采样后态](production-rng-state.md)、
[增长抽样重放](refinement-sampling.md)、[采样顺序证据](sampling-order-evidence.md)。

M1 任务清单见下表，完成证据见 [FT0 验收](ft0-direct-baseline.md)。

| 任务 | 内容 | 对应 |
|---|---|---|
| M1.1 | 按参考仓库原生方式（CMake/Ninja）编译固定提交的正常生产程序；登记源码提交、binary hash、构建命令/配置、编译器、硬件/后端 | S00.1 |
| M1.2 | 直接运行 C++ `spirula train 3dgs`（默认 medium）于 Truck：保存有效配置、命令、退出码、原始日志、模型、checkpoint 及现有评估输出；先短跑确认契约，再跑完整默认 | S00.2–S00.3 |
| M1.3 | 用同输入/split/预处理/步数运行 Rust 实际训练入口，产出模型与评估；Rust 不支持的选项逐项列出，不伪称工作量等价 | S00.5 |
| M1.4 | 依据 C++ 源码登记随机源（初始化 mt19937、DataManager mt19937_64、背景、GPU noise/refinement hash）及可否经 CLI/配置控制；不可控者如实登记对配对的影响 | S00.6 |
| M1.5 | 同命令重复运行 C++ ≥3 次，记录 loss 曲线、高斯数、评估指标的波动，作为噪声底 | S00.5/S00.6 |
| M1.6 | 依据 M1.5 噪声底冻结对照门禁表（指标、容差、理由），以 fixture/文档提交；Rust 结果出现后不得顺手放宽 | S00.7 |
| M1.7 | 汇总 M1.2/M1.3 的首份 C++/Rust 差异清单，逐项映射到 M2–M7 的任务 | S00.7 |

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M1-AC1 | 有参考时源码身份不符则 verify 失败；无参考时显式 skip（已有门禁保留） | verify 日志 |
| M1-AC2 | C++ 正常程序完整默认训练成功，产物和原始日志归档，两端版本/binary/配置可核对 | 运行记录 |
| M1-AC3 | Rust 实际入口在同输入上完成对应运行，不支持项有逐项清单 | 运行记录与清单 |
| M1-AC4 | 每个随机源有“可控/不可控”结论和对配对的影响说明 | 随机源登记 |
| M1-AC5 | 噪声底来自 ≥3 次 C++ 正常运行，不来自短跑或 PNG 相似 | 运行记录 |
| M1-AC6 | 门禁表提交后变更需单独审查 | 门禁 fixture 带 hash 或独立提交 |
| M1-AC7 | 差异清单每项有归属里程碑 | 清单检查 |

已冻结（不再作为 M1 出口，已有文件、fixture 与失败记录保留，不补记通过）：全部
observer/profile 构建凭据、字段账本扩展为分支账本、全 quality typed 张量包、
84 通道 observer 差异归因、通用 Rust oracle 重放 harness。若真实对照出现无法定位
的差异，只做最小 C++ 调试或只读观测，见 [working-rules.md](../agent/working-rules.md)。

非目标：Rust 实现对齐（M2 起）、可选分支实现（M7）、正式质量与耗时（P5-F07）。

### M2 生效计划、输入与初始状态（S01–S03 默认路径）

目标：训练入口用真实设备能力和全生命周期预算生成计划，输入与初始模型与
参考 golden 一致。

先行证据：[配置 oracle 与计划边界](train-plan.md)、[owner 有效配置绑定](native-model-owner-step.md)、
[计划兼容](train-plan-compatibility.md)、[render 资源查询](render-resource-bounds.md)、
[step 内存准入](owner-memory-admission.md)、[GPU step 预算](training-step-budgets.md)、
[prepared RGB8](prepared-dataset.md)、[种子数值](seed-initialization.md)、
[初始化模型 owner](initialized-model.md)、[颜色转换](seed-color-conversion.md)。

剩余任务：

| 任务 | 内容 | 对应 |
|---|---|---|
| M2.1 | 生产路径改用实际 context 能力快照，移除 `host_test` 替代值；训练终止步数与 LR 的 max_steps 时域分开 | S01.2 |
| M2.2 | 全生命周期预算：初始化、loader/解析数据、增长预留和快照纳入同时存活峰值，不先分配大数组 | S01.3 |
| M2.3 | 默认像素语义：只做 benchmark 数据实际经过的 EXIF/缩放取整/alpha/mask/色彩链；其他格式归 M7 | S02.2 |
| M2.4 | 有界流式输入：cache/解码/预取/上传共享预算，导出尺寸在训练前预检 | S02.3 |
| M2.5 | 训练入口改用参考初始化（替换统一 −1 scale/logit 和 identity rotation），并用精确空间索引 KNN 支持真实点云规模 | S03.1、S03.3 |
| M2.6 | 默认数据实际走到的初始化来源（seed cloud 或随机点）；其他来源和 resume 优先级归 M7 | S03.2 |

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M2-AC1 | 生产路径中不存在 `host_test` capability；缺 adapter、缺 limit、不支持字段、用户预算不足分别返回稳定错误码 | 代码检索加四类拒绝测试 |
| M2-AC2 | 原尺寸 Truck 准入要么通过，要么按分项字节给出拒绝诊断和可执行尺寸；失败时无部分训练状态 | 真实设备准入测试，缩图不计 |
| M2-AC3 | 修改相机、图像、split 或变换会改变数据 digest；只换目录不改变 | digest 测试 |
| M2-AC4 | 训练入口生成的初始模型（参数、有效数、容量、SH stride、RNG 后态）与已有参考初始化 golden 或 C++ 直接输出在冻结门禁内一致 | 对照测试，覆盖 0/1/重复点/超 cap/同色两种 all_same 分支 |
| M2-AC5 | KNN 在小样本上与穷举结果一致；benchmark 规模点云有内存和时间记录 | 对照与测量报告 |
| M2-AC6 | 损坏、取消、超预算不推进 sampler；导出尺寸不足在训练开始前报告 | 故障注入测试 |

2026-11-18，CPU 专项复核 `prepared_dataset` 11/11、
`ft2_native_initialization` 1/1、`seed_initialization` 13/13。
Truck 的 136029 个 COLMAP 点使用生产 KNN，预测工作载荷上界 1784761 字节，
借用的 f32 坐标另计 1632348 字节。两次 debug 测量耗时 2061 和 2067 ms。
采样期间 Metal 正式训练在运行，耗时用于登记工作量。小样本穷举和初始化 golden
均通过。正式入口现用 PLY writer 的精确大小公式在首步前检查输出容量，CPU
覆盖上限拒绝、实际文件大小和既有留出评估及保存流程。新增提交候选的完整 GPU
验证等待当前正式训练结束后执行。

同日补齐 M2-AC3 的活性几何输入身份。正式入口在生成计划前将深度与法线图的
帧索引和内容哈希纳入 prepared digest。训练 owner 核对接手的文件身份，之后在每次
读取时验证文件内容。无活性几何图的训练沿用已有 digest。`prepared_dataset` 12/12
通过，包括同字节长度的有效 PNG 替换和目录迁移。深度与法线 owner 的 CPU 测试
19/19 通过，包括在解码前拒绝同长度改写。

### M3 默认 step 调度与采样（S04 默认路径）

目标：默认 recipe 的每步 frame/slot/divisor/LR/SH/触发谓词与参考一致，
sampler 状态完整可表示。

先行证据：[原生步调度](native-step-schedule.md)、[pre-step 计数](native-step-counters.md)、
[uniform/B1 发号](native-uniform-schedule.md)、[sampler trace](native-sampler-trace.md)、
[同尺寸 split-batch](native-split-batch.md)、[异尺寸 uniform](native-heterogeneous-batch.md)、
[render-floor batch](native-render-batch-policy.md)。

剩余任务：

| 任务 | 内容 | 对应 |
|---|---|---|
| M3.1 | 完整 StepSchedule：divisor/cap、loss warmup、eval/save/refine/noise 触发点，调用生产 `densify_grows_at` 等谓词的语义 | S04.1 |
| M3.2 | 默认路径实际可达的 deficit、max_batch_per_epoch、渐进分辨率 setpoint/cap | S04.2 |
| M3.3 | DISK 完成顺序：在受控 profile 下复现，或作为 Rust 有序预取的显式差异登记 | S04.2 |
| M3.4 | 默认 reduction：split batch 梯度分母、正则注入阶段、统计 sum/max/avg 合并 | S04.3 |
| M3.5 | sampler/schedule 状态（RNG、group、游标、deficit、在途边界）完整内存往返表示，供 P5-F05 使用 | S04.2 |

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M3-AC1 | 受控 CPU profile 下，跨至少 2 个 epoch、SH 升级、warmup 结束和首次 refine 触发点前后一步，issued/consumed/committed trace 与已有参考 trace fixture 或 C++ 源码推导逐项相同；参考默认时钟采样不可控时如实登记 | trace 对照测试 |
| M3-AC2 | 每个调度谓词有 0/1/边界测试；max_steps 与终止步数不同的配置单独测试 | 单元测试 |
| M3-AC3 | 失败重试、取消和预取乱序不提前提交 sampler | 故障注入测试 |
| M3-AC4 | DISK 顺序差异有明确条目和影响说明，不写成参考等价 | 随机源/差异登记检查 |
| M3-AC5 | sampler 状态往返后，后续 N 步 trace 与未中断运行相同 | 往返测试 |

2026-11-18，生产 owner 提供 uniform 采样的有界内存快照。快照保存完整 MT64、
分组顺序和边界、批次端点、当前 epoch 排列与游标以及 trace 的提交数和事件序号。
捕获要求 trace 已结束本步事务。`cargo test --offline -p spirula-io --test native_uniform_schedule`
通过 7/7。B1 和异尺寸 B5 在事务中止后捕获，从 epoch 中段及耗尽边界恢复，
连续跨过两个 epoch 切换，后续 issued/completed/consumed/committed 事件逐项一致。
同时覆盖在途拒绝、预取消和预算差一字节。owner CPU 回归验证了提交状态与下一帧。

2026-11-19，M3.5 增加正式 FP32/B1 deficit owner 的有界内存往返。
从裁剪 epoch 第 1 个已消费项恢复，后续 11 步跨分辨率切换及下一次 epoch 回绕，
issued/completed/consumed/committed 后缀与连续训练逐项一致。第 100 步发布
stats 后取消并快照，恢复后保留两张表和中止前已发出的事件序号。拒绝路径
覆盖在途、预取消、跨 prepared 输入/plan/seed、错步及预算差一字节。
单作业 CPU 验证通过 IO `native_uniform_schedule`（7 项）和
`native_deficit_schedule`（4 项），以及 train `cpu_deficit_`（2 项）与
`cpu_progressive_deficit_cuts_a_shuffled_epoch_at_the_resolution_boundary`（1 项）。
契约见 [deficit 采样快照](native-model-owner-step.md#m35-deficit-采样快照)。
P5-F05 落盘、新进程恢复及 progressive+deficit 下一正式阶段的直接 C++ 对照仍待验收。

CPU owner 另跑 21 步 `seven_seed42`。issued、completed、consumed、committed
逐项匹配固定 C++ CPU/uniform 捕获的帧序和同步消费边界，覆盖 3 个 epoch。
`TrainerCore.cpp` 的 SH 升级与监督暖启动，以及 `EngineConfig.h` 的增长谓词
以相同逻辑步核对。该用例在逻辑步 14 提交首次实际增长，在第 21 次提交结束，
并保留 30000 步 LR 时域。覆盖范围为受控 CPU/uniform/B1。

正式 owner 从 prepared 输入取得 `train_frame_scale`，供学习率、正则和噪声调度使用。
`TrainerCore.cpp:1036` 和 `:1434` 规定启用自动尺度时沿用数据集尺度，关闭时
调度使用 1.0。CPU 回归覆盖尺度 2.5 对均值学习率和 MCMC 尺度正则的影响，
以及关闭自动尺度的路径。

B1、RGB FP32 路径接入渐进分辨率。固定 `src/data/ResolutionSchedule.h` 和
`TrainerCore.cpp:1400` 把自动或显式切换点对齐到最近的 epoch 边界，同一边界
取更细的分辨率。`DataManager.cpp::scale_batch` 将尺寸按除数向下取整，
至少保留一个像素，内参按实际横纵比例缩放；RGB 复用 IO 的 f64 面积加权。
预算覆盖原帧与缩放输出同时存活的峰值，issued 事件携带该步实际除数。
CPU owner 覆盖从半尺寸切换到全尺寸、边界取消后重试和实际 loss-map 尺寸。
CPU IO 覆盖奇数尺寸、精确预算和取消。渐进高斯上限支持自动等比例增长、
每阶段计数/比例/百分比，以及指定逻辑步的计数/百分比。自动和按阶段上限按
原始阶段计算再对齐，显式按步上限直接按逻辑步生效。训练回归覆盖早期上限
低于初始数量时保留已有点和后续增长。几何监督、appearance、q1 和多视图
组合仍待开发。

有界 deficit 调度器支持受控 CPU/B1、pinhole、无分辨率切换和外部提供的每视图
统计值。固定 C++ 的 DataManager 捕获为 51 个 frame 发号、5 个 epoch 切换，
Rust 逐项一致。测试覆盖取消、重试和内存快照恢复。正式 owner 的 FP32 B1 路径
从已有 raster VJP 结果筛选非零 opacity 梯度，并累加优化器更新前的 visit 低
16 位。提交后写入当前视图的统计，按 `EngineDataManager.cpp:333` 在逻辑步
100、200 等发号前发布完整表，下一 epoch 消费。101 步 CPU owner 回归覆盖
留出视图隔离、发布边界取消和重试。Metal 接入复用已有读回，真实设备测试待
FT8 结束后串行运行。B1 FP32 渐进组合同样使用固定 C++ `DataManager.cpp` 的
调度规则。先完整洗牌，再在下一分辨率切换步裁掉跨界的 epoch 尾部。CPU 回归
覆盖跨界舍弃、完整洗牌 RNG 计数、取消重试以及切换步按新 epoch 发号。该组合
仍需直接运行对照。参考压缩行序、超过 `2^24` 的 GPU 原子累加舍入、多视图组合
和 owner 状态落盘恢复仍待验收。

### M4 默认 FP32 非 fused 闭环与默认入口切换（S05–S08 默认路径）

目标：默认训练入口执行与参考一致的前向、loss、评分图、反向和更新，在固定
数量 recipe 上逐阶段通过 M1 门禁。这是复刻计划检查点 B，也是 P5-F03 的前置。

先行证据：[原生颜色渲染](native-color-rendering.md)、[投影归一化](projection-normalization.md)、
[RGB/YUV loss](native-rgb-loss.md)、[SSIM](native-ssim.md)、[默认 loss](native-default-loss.md)、
[多尺度](native-multiscale.md)、[worker GPU loss](worker-gpu-loss.md)、
[优化器 oracle](native-optimizer-oracle.md)、[FP32 更新](native-fp32-update.md)、
[view radius](native-view-radius.md)、[raw score-map](native-score-map.md)、
[raster score](native-raster-score.md)、[步内评分绑定](native-owner-score-binding.md)、
[owner 步适配器](native-model-owner-step.md)、[各向同性证据](isotropic-update-evidence.md)。

剩余任务：

| 任务 | 内容 | 对应 |
|---|---|---|
| M4.1 | 默认前后向：SH0–4 active schedule、clamp、viewdir→mean，以及 benchmark 数据实际使用的相机模型 | S05.1、S05.2 |
| M4.2 | 默认 loss（L1 + 0.2 blur-tolerant SSIM，自动多尺度）与 M1 golden 对照，含 mask/饱和规则 | S06.1 |
| M4.3 | 评分图 conditioning（clip/power/归一化），供 S12 消费；先处理[评分图算术审计](score-conditioning-arithmetic-audit.md)记录的绝对门失败 | S07.2 |
| M4.4 | 默认更新和正则：分组 LR、bias correction、per-splat birth、Riemannian quaternion、默认正则项、SAM/screen 多相机生产消费 | S08.1、S08.2 |
| M4.5 | 默认 `TrainingWorker` 与 CLI train 切换到原生 owner 路径；旧 SH0/f64 Adam 只保留历史 schema 读取；未实现的默认量化/appearance 显式报错或显式记录 FP32 覆写，不静默降级 | S05–S08 |

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M4-AC1 | 从默认入口启动的固定数量 tiny recipe，跨 SH 升级和至少一个 LR/正则变化点的 N 步内，forward/loss/map/VJP/moments/update 与已有参考 fixture 逐阶段在门禁内 | CPU 和真实 GPU 各一次 |
| M4-AC2 | 同配置固定数量短程训练与 C++ 直接运行对照，loss 曲线、模型统计和评估指标在 M1 冻结门禁内 | 两端运行记录 |
| M4-AC3 | 评分图 conditioning 输出与 golden 一致，可供 S12 直接消费 | fixture 测试 |
| M4-AC4 | 默认入口不再运行旧 SH0/L2/f64 Adam；旧 checkpoint 仍可读取 | 入口测试与历史恢复测试 |
| M4-AC5 | loss、反向、更新边界故障注入后，状态按当前 TrainingStep 契约处理 | 故障注入测试 |

2026-11-18，B1 训练 owner 增加像素 loss-map 分位数裁剪和中位数归一化。
选择统计量与输出共享已预算的单张 f32 图，处理结果进入现有 raster score，
原图仍供诊断。固定 C++ 源码推导的案例及启用两项后 q1 训练步取消和增长重试
通过 CPU 定向验证。默认 Truck 的 `q=1` 和归一化关闭继续沿用 power-only。
[FT5](ft5-default-refinement.md)记录了算法和验证范围。独立 C++/Metal 对照和
[评分图算术审计](score-conditioning-arithmetic-audit.md)中的 `2e-5` 严格门
仍是 M4.3 的待验收项。

非目标：设备常驻（M5）、appearance/量化（M6）、refinement（P5-F03）。

### M5 设备常驻与提交/失败契约（S09）

目标：forward→loss→VJP→optimizer 共享设备 buffer，默认入口每步没有全量 host
往返；原地更新后的失败有明确的可继续性语义。

先行证据：[常驻 FP32 优化器循环](native-resident-loop.md)、[worker GPU loss](worker-gpu-loss.md)。

按 [C++ 实现复刻计划](cpp-training-implementation-parity.md#2-实现差异与修改顺序)
验证生产入口的设备数据流，周期快照与控制统计单列。

剩余任务：

| 任务 | 内容 | 对应 |
|---|---|---|
| M5.1 | render 提供设备态前后向不透明句柄；loss→VJP→optimizer 共用 buffer；只读有界指标 | S09.1 |
| M5.2 | 更新 `TrainingStep` 可继续性契约：提交前失败可重试，原地写入后失败标记 run 不可继续并要求完整恢复；application 保持唯一终态 owner | S09.2 |
| M5.3 | 每步上传/读回/同步计数进入测量报告；cold/warm pipeline 分开 | S09.1 |

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M5-AC1 | 常驻与非常驻路径的一步及短轨迹在 M1 门禁内 | 对照测试 |
| M5-AC2 | 稳态只传未命中输入、小型参数和有界指标，无全量模型/梯度/moments 往返、逐 SH 块 host 等待和全模型重复哈希 | 计数断言 |
| M5-AC3 | 在每个 submit/wait/readback/update 边界注入故障，sampler 与模型不会错一帧；原地写入后失败的 run 不可继续 | 故障注入测试 |
| M5-AC4 | 失败后资源释放，下一个 run 可用 | 生命周期测试 |

2026-11-18，GPU `StepCommitted` 新增 `gpu_work`，记录本步已接纳的逻辑上传字节、
已映射的主机字节、提交数、成功等待和映射次数。pipeline cache 命中、未命中及成功构建
纳秒单独记录。采样点位于训练 step 调用边界，周期保存和留出评估有各自的计时记录。
计数描述资源 API 的逻辑工作量。CPU 事件的 `gpu_work` 为 `null`。GPU crate 的
35 项 synthetic 测试与应用 CPU 生命周期回归通过。真实 Metal 两步计数回归等待
当前正式训练结束后串行执行。

正式 FT8 的训练线程在 149971 高斯时做了 2 秒采样。687 个栈样本中有
168 个等待 sort/radix 提交完成，143 个在前向快照的 SHA-256 压缩上。
该采样用于定位瓶颈。排序候选依据已验证的 tile 总数省去恒零高位的 radix
轮次，保留全部深度位和原稳定次序。每轮三个通道共享相同的 uniform。
训练前向、反向和评分共享同一不可变请求的原 SHA-256 摘要。CPU 回归比较了
缓存和独立重算请求的梯度、模型标识和修改后拒绝语义。
反向和评分由各自入口校验前向缓冲。上层 native 入口只核对模型和相机身份，
省去重复的投影、排序和像素覆盖扫描。
真实 Metal 的 487500 对压力回归及 Truck 耗时对照待串行验证。
radix 候选将 digit-major 直方图的独占前缀分成 64 个连续区间。单个工作组
求各区间总和并传播起始偏移，保留原散射的输入顺序。两份 WGSL 通过 Naga
验证。已冻结改动前的压力测试程序，诊断结束后在同一 Metal 设备交替运行
三轮基线和候选，记录 `sort_sync_ns` 并比较输出和资源门禁。

2026-11-19，native owner 的 GPU 训练步接入 sort-only `forward_gpu_for_training`。
合成沿用原来的颜色、透射率和深度边界，在 early-out 后继续检查尾部候选的
`det/sigma/alpha`，通过原合成状态字报告错误。VJP 和 score 共用同一排序视图，
各自检查请求身份、排序结构和图像。公开 `forward_gpu` 仍交付完整覆盖对象。
将 `native.rs` 的 `TRAINING_SORT_ONLY` 设为 `false` 并重建即可回到完整覆盖路径。
外层准入仍用原有上界，步内按实际保存态容量计费。

5 项 CPU forward 回归与 owner 跨阶段 CPU 回归通过。保存态覆盖错请求、坏排序
索引和预算差一字节。合成 WGSL 通过 Naga 校验。两项 Metal 回归于 2026-11-19 串行通过。
`native_training_gpu_coverage_elision_matches_full_forward_and_reduces_work`
核对输出、VJP、score、实际保留容量和 GPU 计数，
`gpu_training_coverage_checks_numeric_tail_after_early_out` 核对尾部数值拒绝。
非空视图的 A/B 门限为少一次 submit、wait 和 map，少 `16 × 像素数` 的映射字节，
并减少至少 `32 × 像素数` 的 GPU 累计记账分配。整步峰值与耗时待实测。
历史回归日志和退出码存于 `artifacts/worktree-evidence-20261122/m5-coverage/`。
排序 v2 保留三缓冲绑定布局，并在工作组数超过设备单轴上限时按两维派发。
单轴 65535 的设备上，800 万对的 dispatch 为 `62500 × 2` 个工作组。
CPU 边界回归通过。Metal 回归读取折行前后与末尾的 key，覆盖超过 419 万对
时的连续索引。v1 调用继续使用单轴派发。

### M6 默认 appearance、量化与执行变体（S10、S11 默认路径）

目标：默认 medium 不关闭任何默认启用项即可对齐。[生产阶段观测](production-stage-oracle.md)
已确认受限会话中 bilateral grid / PPISP 处于启用状态；默认量化与执行变体以
字段账本和 C++ 有效配置记录为准。

[C++ 实现复刻计划](cpp-training-implementation-parity.md#2-实现差异与修改顺序)
要求 Truck medium 的正常训练入口执行原生 Q1 和实际 fused projection-backward–Adam。
有效 split 分支按 C++ 的批次和 face pass 规则验收。

剩余任务：

| 任务 | 内容 | 对应 |
|---|---|---|
| M6.1 | 默认启用的 appearance：初始化（含 EXIF exposure）、forward、VJP、update、eval bypass、per-camera/warp-slot 状态、独立 LR/warmup/优化器和正则 | S10.1 |
| M6.2 | 默认 quantization_level 下的图像、梯度、SH/非 SH optimizer state 编码，bounds、rounding、尾块和共享 word 写规则 | S11.1 |
| M6.3 | 默认执行变体（fused 或 split/packed，按账本）的顺序、counter 和 scratch 生命周期 | S11.2 |
| M6.4 | appearance beta 的子批次转换 | S04.3 |

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M6-AC1 | 默认 medium tiny recipe 不覆写 appearance 和量化，与 C++ 直接运行对照在 M1 门禁内 | CPU 和真实 GPU 对照 |
| M6-AC2 | 量化 codec 对相同 f32 输入精确一致，前处理误差与 codec 误差分开报告 | codec golden |
| M6-AC3 | appearance 与量化状态计入预算和快照；逐相机隔离测试通过 | 预算与隔离测试 |
| M6-AC4 | fused 与非 fused 各自对照 golden，不假设两者位级一致 | 双路径对照 |
| M6-AC5 | 没有原生 f16 的设备，除非证明打包方案等价，否则登记为该设备缺口 | 设备能力记录 |

M6 关闭后可以称“默认路径对齐（固定数量）”。这不是完整默认策略，因为
refinement 属于 P5-F03。

### M7 可选分支闭账与 P5-F02 出口审计

目标：账本中 S00–S11 范围内每一行可达分支都有实现和 golden；参考拒绝的行有
同类拒绝证据。

剩余任务按族拆分，每族可单独提交：

| 任务 | 内容 |
|---|---|
| M7.1 | 非默认像素语义：F16/F32/HDR、depth/normal 单位、畸变与 warp 相机 |
| M7.2 | 初始化来源：COLMAP seed_pointcloud、random never/auto/always、init-ply/add-points、relative scale、resume 优先级 |
| M7.3 | 渲染通道：expected/median depth、normal、distortion moments、可达 sb_lobes、mask tile skip |
| M7.4 | 监督与评分：s_cielab/FLIP、alpha/depth/normal 监督、SSIM full/cs/structure、edge/robust-edge、NMS |
| M7.5 | 非默认正则与 trust-region |
| M7.6 | 非默认 appearance 模式：背景模式、transfer/gamut、bilateral grid 的 affine/ppisp/loglinear |
| M7.7 | 其他量化等级与执行变体；offload 等参考拒绝项只复刻拒绝 |

M7.2 的 `relative_scale` 由正式入口在生成 prepared digest 前应用。固定
`TrainerCore.cpp:1029` 与 `:2031` 在视图矩阵构造前缩放种子点和训练或留出
相机的平移。实现沿用 f64 点坐标乘法和 f32 相机平移乘法。CPU 回归以 16
张相机和尺度 2.5 核对两种精度、14/2 划分和变换后的内容身份。

`auto_scale_poses=false` 在 `relative_scale` 之后将训练尺度设为 1，并将两个
归一化矩阵设为单位矩阵，跟随固定 `TrainerCore.cpp:1028` 和 `:1036`。准备数据
的内容身份包含这三项。`scene_center` 仍由 COLMAP 解析器对相机和点云应用
（`ColmapParser.cpp:831`）。`orientation_method` 与 `center_method` 在固定
`TrainerCore.cpp:917` 只触发警告，Rust 正式入口对这两个字段的非默认值报错。

COLMAP 的 `outlier_threshold` 支持有限正数，`+Infinity` 跳过筛选。固定
`ColmapParser.cpp:795` 先按路径排序，在缺图过滤后提取原始重建坐标中的 f64 相机中心。
`DatasetCommon.cpp:335` 用逐坐标中位数和最多八次带零距离修正的 Weiszfeld 迭代
求几何中位数。`DatasetCommon.cpp:585` 取到该中心的欧氏距离的中位数作为半径，
距离 `<= outlier_threshold * 半径` 的帧保留。半径为零时保留全部帧。
阈值是无量纲倍数。`ColmapParser.cpp:831` 用完整保留集计算场景中心和归一化，
再于 `:859` 选训练或留出子集。`TrainerCore.cpp:2011` 将同一阈值传给评估重解析。
Rust 正式入口为 train/eval 保留完整筛选后的集合，因此两侧使用同一中心与归一化。
配置回归以路径序 `[20, -2, -1, 0, 1]` 和阈值 `2` 核对边界值保留、
interval 索引重排、中心、训练尺度和 prepared digest。预算回归覆盖临时分配
超限和半径为零的分支。Nerfstudio 的参考过滤位于 `NerfstudioParser.cpp:495`，
Rust 的有限阈值能力限定为 COLMAP。

`seed_pointcloud` 在 COLMAP 解析时替换稀疏点，随后参与中心计算、相对缩放和
`random_init` 的选择。正式入口支持 `sparse` 和相对或绝对 XYZ+RGB PLY 路径。
CPU 回归核对配置到 prepared identity 及六类参数初始化中的 means 与 SH DC。
托管 dense 路径、自动 dense 发现及非 COLMAP seed 的覆盖范围见[字段账本](reference-field-ledger.md#m72-种子点云)。

随机种子源以 `TrainerCore.cpp:936` 和 `RandomPoints.cpp:32` 为参考。
`never` 要求输入点云，`auto` 仅为空点云生成，`always` 覆盖点云。生成发生在
`relative_scale` 之后，点数为默认容量乘以配置比例四舍五入且至少为 1。
参考使用固定种子 42 的 MT19937-64 和 Apple libc++ 分布。摄像机二阶矩的
主轴、离散 RGB 和结果点坐标分别核对。接近对角矩阵时保留参考坐标轴。
相机焦点采用固定 C++ 的 `1e-30` 行列式阈值，三相机近共线用例逐值吻合。
`nalgebra::Rotation2` 重现固定 C++ 的平面旋转顺序。回归覆盖稠密矩阵的主轴符号、
重特征值空间的轴序，以及四相机种子云的点坐标与 RGB。

`init_ply` 已进入正式入口的 SH 路径，支持 FP32 和一级量化。直接文件、目录的 `splat.ply`
和按参考顺序搜索的训练或检查点目录均按预算读取。Prepared digest 绑定参与
解码的文件内容。`TrainerCore.cpp:324` 的超容量路径按 opacity logit 降序选取，
包括 Apple libc++ 对同分行的顺序。CPU 测试用固定比较式的 8 组 C++ 行序
核对 1–8 行的容量和对应张量。`TrainerCore.cpp:413` 的 `init_ply_add_points`
以剩余容量初始化紧凑的点云尾部，覆盖六类张量、RNG 计数和预算差一字节。
保存的 PLY 用于模型初始化。优化器、采样器恢复和 `resume` 优先级归 P5-F05。
真实 Metal 的配置训练与保存回归待 FT8 结束后串行运行。

M7.6 的非黑常量背景已接入 FP32、非线性 Rec.709/sRGB 的训练与留出评估。
依据固定 C++ `EngineBackground.cpp` 和 `EngineForward.cpp`，显示颜色先转到
splat 工作空间，再按透射率混合。appearance 消费混合后的 RGB，反向沿用
compositor 的透射率伴随。CPU 回归用纯背景画面核对留出 PSNR 和训练 loss。
量化、RGBA 输入及其组合仍待相应验收。

FP32 单视图整图随机背景复用常量背景的合成和 VJP。固定
`TrainerCore.cpp:718` 按逻辑步计算随机权重，`background_noise.slang` 以
`block_px=0`、`bid=0` 生成整图统一的 RGB。Rust 复用相同的整数哈希和逐通道
色彩转换。留出评估沿用最近一次提交的背景，训练前使用灰色，对应
`EngineDataManager.cpp:553` 的 eval forward 和 `EngineBackground.cpp:193`
的背景参数。固定分辨率 RGB8 训练复用目标亮度采样，按 `EngineDataManager.cpp:260`
计算 `p = -log2(clamp(luma * 2^-exposure, 1/255, 1))`，再逐通道求 RGB 的
`p` 次幂。PPISP 曝光读取当前训练帧的已提交参数。留出 eval 沿用随机权重和种子，
训练的一次性亮度指数在 eval 中回到 1。常量背景的亮度匹配配置按固定 C++ 视为无效。
三项 CPU 回归通过，覆盖固定源码推导的随机 RGB、预热边界、弃置步骤后的评估，
以及非零 PPISP 曝光。`noise`、`pseudorandom` 和 SH 背景仍待实现。

FP32 单视图过曝正则在关闭 RGB PPISP 和双边网格时进入训练 VJP。
固定 `EngineLoss.cpp:849` 与 `pixel_wise.slang:60` 将
`2 * weight / (3 * width * height)` 乘以 `min(rgb, 0) + max(rgb - 1, 0)`，
增量注入工作 RGB 的伴随。常量背景启用时使用已经合成的 RGB，现有合成伴随将
该增量传至透射率。训练 loss 和评分图用原监督输出。两项 CPU 回归通过，分别
核对逐通道梯度和带常量背景的首步 Adam moments。量化和 RGB appearance 组合及
直接 C++/Metal 对照仍开放。

M7.4 的 `loss_luminance_normalization` 已接入单视图、固定分辨率的非线性
Rec.709/sRGB RGB8 训练。固定 C++ `EngineDataManager.cpp` 用与行宽互质的步长
采样参考图，按平均亮度缩放 RGB、YUV、SSIM 权重，再按生效 SSIM 权重计算
评分图。CPU 用例核对 64 灰阶和全黑地板值。正式 CPU owner 的首步 loss 按
60 灰阶推导的比例变化。多视图加权与渐进分辨率缓存待直接对照。

M7.1 接入显式图像色域、线性度与 transfer 的 RGB8 目标图，splat 继续采用
非线性 Rec.709/sRGB。固定 `EngineColorSpace.cpp::_engine_color_space_apply_to_gt`
在解码到线性光后乘 Rec.709 矩阵，再执行图像的输出曲线。训练、亮度采样和留出
评估共享转换，保留超出 1 的目标图值。准入按 `TrainerCore.cpp:135` 推导未指定的
splat 色域和线性度。CPU 回归核对线性灰阶的首步 loss 和留出 PSNR。DCI-P3 的
`[255, 128, 10]` 用固定 `ColorSpace.h` 的 sRGB 与 filmic 输出 RGB 和亮度核对。
线性 splat、非 RGB8 输入及直接 C++/Metal 端到端对照仍待验收。

M7.4 的基础评分支持 `loss_full_nms`、`ssim_full_nms`、`ssim_cs_nms` 和
`ssim_structure_nms`。固定 C++ `multi_scale_loss.slang:895` 和 `:937`
先用边界钳位的 Sobel 确定方向，再统计两侧严格大于当前像素的邻居数，
以 `1`、`falloff` 或 `falloff²` 乘评分。`PerPixelLoss.cpp:1309` 在每级
评分图完成后、向全分辨率折叠前执行此操作。Rust 用现有 RGB/SSIM 每级
输出在主机完成 NMS 及其评分图折叠，GPU 路径继续计算现有 objective、诊断
图和梯度。单尺度为临时掩码预留每像素一字节，多尺度还计入粗级评分副本。
生效的模式与 `[0, 1]` 内的 falloff 绑定 owner loss 指纹，训练方案的配置
摘要同时保留这两个字段。现有 owner 多视图评分仍限于基础 `loss_full`。
`loss_full_nms` 使用现有基础 RGB/SSIM 评分图，C++ 完整图中的额外监督项
仍需单独接线和验证。`CARGO_BUILD_JOBS=1 cargo test -p spirula-train --lib nms_ -- --test-threads=1`
通过 6 项 CPU 回归，覆盖原始邻域、边界、逐级 fold、预算差一字节、取消、
loss/伴随不变及模式身份。真实 GPU 与固定 C++ 运行对照仍待串行验收。
`edge_aware` 与 `robust_edge_aware` 已接入单尺度和多尺度 loss 评分图。各级在主机
按掩码生成 Canny 图后折叠，robust 模式的生效 quantile 绑定 loss 指纹。集成 worktree
共通过 13 项 edge/NMS CPU 回归及 train Clippy 检查。正式配置入口已接纳两种模式，
活性评分沿用 B1 限制，固定 C++/Metal 对照待串行验收。
验证命令和 cutoff 规则见 [M7.4 评分图](native-score-map.md#m74-评分图)。

M2.3/M7.4 已接入 FP32 单视图训练的 COLMAP 灰度 PNG 遮罩、alpha 监督和正则。
支持与 RGB 同尺寸的灰度图、`1×1` 广播，以及由同组 RGB 尺寸遮罩或缺失遮罩
确定目标尺寸的训练组。后一种情况允许小遮罩按最近邻放大，要求边界偏移为零。
正式配置入口的 CPU 回归核对了放大后的二值遮罩、同组缺失行的全有效回退，
以及关闭遮罩时的 prepared identity 变化。
固定 C++ `TrainerCore.cpp:513` 将 `apply_loss_for_mask` 用于 alpha 监督，
RGB/SSIM 始终使用存在的遮罩。`per_pixel_losses.slang:237`、`:415` 分别按背景、
前景和 RGB 有效像素归一化，正则权重按 `reg_warmup_length` 与 `alpha_reg_warmup`
调度。Rust 在 RGB 反传前加入对 `1-T` 的梯度，多尺度复用已有 RGB/遮罩金字塔，
按 `PerPixelLoss.cpp:1091` 对 `T` 做有效子像素池化，并以 `0.25^scale / levels`
折叠各级伴随。奇数尺寸的边缘只接收存在的粗级像素，粗级 alpha 伴随保留在
背景像素上。单尺度零 MSE 或全遮罩仍保留现有非有限 RGB 伴随拒绝。

单尺度深度与法线监督现在将遮罩与饱和判断合并，遵循
`per_pixel_losses.slang:190` 与 `:201` 的有效像素规则。
CPU 定向回归覆盖前景/背景归一化、正则预热、粗级伴随、正式 owner 中可选监督、
全遮罩几何伴随归零及遮罩内容被替换后的回滚。真实 Metal 的双尺度 loss 与
Adam moments 对照进入串行队列。`multi_scale_loss.slang:388` 将每像素的未归一化
alpha 项加入 `loss_full`，Rust 对每级计算该评分后再执行 NMS 和多尺度折叠。
单尺度、双尺度 CPU 回归通过。

M7.3 的训练 tile 裁剪按固定 `EngineTrainStep.cpp:173` 和
`intersect_tile.slang::tile_active_map` 的一像素边界计算活跃 tile。
两项生效 alpha 监督权重均为零时，CPU/GPU 的交集计数和写入由同一个位图过滤。
留出评估保留完整图像。CPU 回归覆盖交集顺序、边界和预算拒绝，Metal 交集对照
通过。固定 C++ 端到端轨迹对照待验收。

M7.6 已接入 FP32 单视图的 `noise` 和 `pseudorandom` 背景。固定 C++ 的
`EngineBackground.cpp:111` 用 `std::mt19937(step_seed)` 在有效 loss 层数间选取方格尺寸。
`background_noise.slang` 用步种子平移网格，分别采样连续色值和 RGB 立方体顶点。
训练在现有 RGB 缓冲内计算 `RGB + T × background`，并将透明度伴随加到 raster VJP。
留出渲染复用最近一次提交的步号。两个 CPU 回归覆盖采样和训练至留出指标，
真实 Metal 和固定 C++ 对照待验证。

验收标准：

| 编号 | 标准 | 核验方式 |
|---|---|---|
| M7-AC1 | 账本中 S00–S11 范围的每一行可达分支状态为“实现+golden”或“参考拒绝+拒绝证据”，无其他状态 | 账本 fixture 检查 |
| M7-AC2 | 每个默认关闭项有启用、关闭、边界测试；共享状态的组合有成对测试 | 测试清单 |
| M7-AC3 | 带参考的 required-GPU 完整 verify 通过，对应 C++ 直接运行对照记录齐全，并经独立审查 | 门禁日志与运行记录 |
| M7-AC4 | 同一提交中把 P5-F02 改为 `已完成`、P5-F03 改为 `当前`，并同步 phase README、能力矩阵和根 README | docs 检查 |

M7 关闭不代表 PSNR 或耗时目标达成；这两项由 P5-F07（S25）和 P9-F02（S26）验收。

## 5. 验收记录

| 日期 | 里程碑 | 事件 | 证据 |
|---|---|---|---|
| 2026-11-08 | M1–M7 | 建立拆分。先行证据按 2026-11-07 前已合入的契约文档登记，没有任何里程碑关闭 | 本文为纯文档变更；编写时工作环境无法执行 shell，`cargo run -p spirula-xtask -- docs` 未运行，需在提交前补跑 |
| 2026-11-14 | 全局 | 审查项目进展，确认 M1 为关键阻塞点。创建 [DEVELOPMENT-ROADMAP.md](DEVELOPMENT-ROADMAP.md) 详细开发计划 | 182 次提交（自 2026-11-01）；当时以 observer 差异归因、门禁冻结、重放 harness 为 P0（已被 11-15 调整取代） |
| 2026-11-17 | 全部 | 用户决策：设定第一里程碑 FT（默认 medium 第一次训练，跑通且质量接近 C++）。开发顺序改由 FT 决定；M1 并入 FT0；P5-F03 暂停规则改为 FT3 后开始 | 纯文档变更；没有里程碑关闭，功能状态不变 |
| 2026-11-15 | M1 | 用户决策：直接编译、运行 Spirula C++ 对比，不再开发 Python 评测工具。M1 改为直接 C++ 对照基线；observer/typed/provenance/重放工具任务冻结；M2–M7 门禁改为引用已有 fixture 与 C++ 直接产物 | 纯文档变更；没有里程碑关闭，功能状态不变 |

## 6. 当前进展与下一步

M1 随 [FT0](M1-TASKS.md) 完成。C++ 三轮直接训练和冻结门禁随 `82b1546` 合入 `main`，
详见 [FT0 验收](ft0-direct-baseline.md)。FT1–FT3 已合入，FT4–FT7 的集成候选已有短训与门禁证据。
FT8 的 30,000 步与最终质量验收尚待完成。当前优先收敛 M5/M6 的训练热路径，见[优先开发任务](cpp-training-implementation-parity.md#优先开发任务)。

历史 Truck SH0 诊断继续留档。默认 medium 验收使用 FT0 的冻结门禁。
