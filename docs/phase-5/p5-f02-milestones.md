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
| M6 | 默认 appearance、量化与执行变体 | S10.1、S11.1–S11.2 的默认路径部分，S04.3 appearance beta | M4（M5 可并行） | §6 检查点 C 中属于 P5-F02 的部分 | 未开始 |
| M7 | S00–S11 可选分支闭账与 P5-F02 出口审计 | S01–S11 全部非默认可达分支 | M1–M6 | §6 检查点 E 中属于 P5-F02 的部分 | 未开始 |

“默认路径”指已有[字段账本](reference-field-ledger.md)与 C++ 有效配置记录中，benchmark 数据在固定参考默认 medium 配置下实际触发
的分支。只在其他 quality 或显式覆写下可达的分支都归 M7。M4 固定数量 recipe
中关闭的每一项（增长、噪声等）都必须逐项列出，并以 C++ 源码或直接运行证明是
参考允许的覆写。

状态列沿用主计划的五个状态词，但只记录里程碑进度，不进入
`spirula-xtask docs` 的功能表解析。M2–M5 标为“进行中”是因为已有先行证据，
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
| M7.2 | 初始化来源：random never/auto/always、init-ply/add-points、relative scale、resume 优先级 |
| M7.3 | 渲染通道：expected/median depth、normal、distortion moments、可达 sb_lobes、mask tile skip |
| M7.4 | 监督与评分：s_cielab/FLIP、alpha/depth/normal 监督、SSIM full/cs/structure、edge/robust-edge、NMS |
| M7.5 | 非默认正则与 trust-region |
| M7.6 | 非默认 appearance 模式：背景模式、transfer/gamut、bilateral grid 的 affine/ppisp/loglinear |
| M7.7 | 其他量化等级与执行变体；offload 等参考拒绝项只复刻拒绝 |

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
