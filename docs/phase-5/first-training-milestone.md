# 第一里程碑 FT：默认 medium 第一次 3DGS 训练（主线）

日期：2026-11-17。本文按用户决策设定 Phase 5 的第一个里程碑，并据此调整开发顺序。
FT 是跨功能的交付目标，不新增全局功能编号，75 个编号和唯一 `当前`（P5-F02）不变。
功能状态仍以 [project-plan.md](../project-plan.md) 为准；比较规则见
[working-rules.md](../agent/working-rules.md)（直接运行 C++，不开发 Python 评测工具）。

## 1. 目标与验收

**目标**：用 Rust 实际训练入口，在 Truck 上按固定参考提交的**默认 medium** 配置完整
训练一次 3DGS，导出模型，在留出集上评估，质量与同配置 C++ 接近。

| 编号 | 验收标准 | 核验方式 |
|---|---|---|
| FT-AC1 | `spirula train` 以默认 medium 有效配置启动并跑完全部 30000 步，退出码 0；不静默降级或忽略任何默认启用项 | 运行命令、有效配置、日志 |
| FT-AC2 | 训练中高斯数量按默认 refinement 增长，增长次数和最终数量写入日志 | 日志与模型统计 |
| FT-AC3 | 导出最终模型 PLY，可由 `spirula-io` 读回，并可在参考程序中加载 | 读回测试与加载记录 |
| FT-AC4 | 留出集 PSNR/SSIM 按[主计划 §7.1](spirula-3dgs-parity-plan.md) 的共同指标定义计算（量化前 float、逐图 PSNR 算术平均） | 评估输出 |
| FT-AC5 | Rust PSNR/SSIM 满足先于 Rust 完整结果冻结的 [FT0 门禁 v1](ft0-quality-gate.md)，依据三轮 C++ 波动保留最多落后 1 dB / 0.002 的额度 | 两端运行记录及独立冻结提交 |
| FT-AC6 | 耗时、峰值显存/内存只记录不卡门禁 | 测量记录 |
| FT-AC7 | 带参考的完整 `cargo run -p spirula-xtask -- verify` 通过 | verify 日志 |

**共同评估划分**：C++ 默认 `eval_mode=all` 不留出图像。为得到留出集指标，两端同时只加
`--eval-mode interval --eval-interval 8` 这一项覆写，其余保持默认 medium，并在记录中写明。

**执行变体**：默认 `use_fused_proj_bwd_optim=true` 是 kernel 融合。Rust 可以用数学等价的
非融合路径执行，但必须接受该配置并在日志和差异清单中登记，不能报错拒绝或静默忽略。
`quantization_level=1` 改变优化器状态与图像的存储语义，FT 中必须实现。
完整复刻按 [C++ 实现复刻计划](cpp-training-implementation-parity.md)验收生产 Q1 布局和
实际 fused dispatch，并执行 S25/S26 的质量与耗时门槛。

**非目标**（FT 之后做）：新进程 resume、完整 Stop/Cancel/Pause 语义、Slint 模型视口、
非默认可选分支、bicycle/room、耗时门禁、逐阶段严格数值对齐（原 M2–M7 的严格验收）。

## 2. 默认 medium 需要的能力

固定提交默认 medium 的生效配置见
[`fixtures/oracle/seed-config-step-v1/quality/default.json`](../../fixtures/oracle/seed-config-step-v1/quality/default.json)。
与主线相关的默认值和 Rust 现状如下：

| 默认项 | 默认值 | Rust 现状 | 所在阶段 |
|---|---|---|---|
| SH | `sh_degree=3`，暖启动逐级激活 | FT2 正式原生入口真实 GPU 已验证 SH0→1→2→3；默认前后向/更新的配对诊断仍属 FT3 | FT2/FT3 |
| 量化 | `quantization_level=1` | 正式 Metal 路径支持 level-1 存储，已通过 Truck 短训 | FT6 |
| fused 执行 | `use_fused_proj_bwd_optim=true` | 已接受；显式 split 执行并在 Started 登记差异；生效配置不改写 | FT6 |
| 渐进高斯预算 | `progressive_splat_budget=true`，但默认 `progressive_resolution=false` | FT2 按原版接受 inactive 默认 flag，使用完整 cap/实际容量；非默认 active resolution 仍拒绝 | FT2 |
| appearance | `use_bilateral_grid=true`（含 geometry）、`use_ppisp=true` | 原生 worker 接入 RGB grid 和 PPISP，活性深度与法线网格通过 Metal 短训 | FT4 |
| refinement | `use_revised_densification=true`、`use_long_axis_split=true`、`dead_criterion=either`、`densify_loss_map_mode=auto`、`cap_max=1000000`、`refine_every=100` | [B1 owner](ft5-default-refinement.md)接入评分、relocation、split 和 q1 状态迁移。Truck 百万行以显式预算及提前触发调度通过双端短程增长对照 | FT5 |
| noise | `noise_lr=160` | [B1 owner](ft5-default-refinement.md)接入 revised noise | FT5 |
| 优化器 | per-splat bias correction、scale-agnostic mean、Riemannian 四元数 | 正式训练使用原生 worker 和 FP32 lifecycle 更新 | FT3 |
| loss | L1 + `ssim_lambda=0.2`，多尺度，饱和阈值 | 正式原生 worker 消费配置化 loss，Truck 对照覆盖短程端点趋势 | FT3 |
| 背景 | `background_mode=color` | 真实 GPU 短程对照覆盖默认黑色固定背景 | FT3 |
| 数据 | `load_masks/depths/normals=true`（文件不存在时按参考行为跳过）、`max_batch_per_epoch=800` | FT1 正式入口支持辅助缺席的 RGB8 输入；FT2 复用已接入的 batch policy 与 uniform/split-batch，Truck 219/32、B1；活性辅助输入仍拒绝 | FT1/FT2 |
| 保存 | `steps_per_save=2000`、只保留最新 | [周期和终态 PLY 产物](ft7-evaluation-artifacts.md)，完整 checkpoint 待后续 | FT7 |

FT0 用 C++ 直接运行时打印的有效配置复核本表；有遗漏时补入对应阶段，不在后续阶段临时放宽。

## 3. 阶段与顺序

| 阶段 | 内容 | 对应切片 | 前置 | 出口 |
|---|---|---|---|---|
| FT0 | 直接 C++ 对照基线：原生构建；Truck 默认 medium（加评估划分覆写）完整运行 ≥3 次；登记有效配置、随机源和噪声底；冻结 FT-AC5 门禁。细节见 [FT0 任务清单](M1-TASKS.md) | S00 | — | 门禁冻结；C++ 产物与日志归档 |
| FT1 | 训练入口与输入：`spirula train` 经 application 接入原生 owner；真实设备能力（去掉 `host_test`）；全生命周期预算使原尺寸 Truck 可准入；默认数据链 | S01–S02、S21 部分 | FT0 | 原尺寸 Truck 能启动训练，或给出分项字节的拒绝诊断 |
| FT2 | 初始化与默认调度：参考初始化接入入口；组合 StepSchedule（SH 暖启动、LR、refine/noise 触发点、warmup）；默认 inactive 渐进高斯预算及实际容量边界；`max_batch_per_epoch` | S03–S04 默认路径 | FT1 | 默认调度谓词有边界测试；初始模型与已有参考 golden 一致；非默认 active resolution 不在本出口内 |
| FT3 | 默认前后向与更新：SH3、默认 loss/背景、per-splat bias correction、scale-agnostic mean、Riemannian 四元数、默认正则；`TrainingWorker` 默认入口切到原生路径 | S05–S08、S09 部分 | FT2 | 早期诊断：两端都关闭 appearance/量化/refinement 的同覆写短程训练，loss 曲线和 PSNR 趋势一致 |
| FT4 | 默认 appearance：bilateral grid（含 geometry）与 PPISP 的初始化、前向、VJP、优化器和 eval bypass；先审查、合并 `cursor/p5-f02-*` 已有工作 | S10 | FT3 | 两端都只关闭 refinement 的短程对照趋势一致 |
| FT5 | 默认 refinement：loss-map 评分、revised densification、dead 判定、long-axis split、relocation、noise、cap、全状态迁移（含 appearance/量化状态）、增长原子提交 | S12–S15 默认路径 | FT3 | 高斯数量增长轨迹与 C++ 同量级 |
| FT6 | 默认执行变体：`quantization_level=1` 存储语义；接受 fused 配置并以等价非融合路径执行、登记差异 | S11 默认路径 | FT3 | 默认 medium 配置不再被准入拒绝 |
| FT7 | 评估与产物：留出集共同指标、最终 PLY 导出、按 `steps_per_save` 保存、进度/指标事件 | S16、S17、S18 部分 | FT1 | 评估与导出可独立测试 |
| FT8 | 第一次训练验收：Truck 默认 medium 完整运行，逐条核对 FT-AC1–AC7 | S23.1 | FT0–FT7 | 本文第 5 节登记证据 |

FT8 的 Metal 候选在提交 7,991 步后停于投影。失败行的中心深度为
`5.43e-8`，投影边界完全位于图像左侧，但计算 f32 协方差行列式时得到 `-inf`。
固定参考 `primitive_3dgs.slang` 以深度 `<= 0` 作为针孔相机的中心剔除条件，
并剔除与画布无交集的投影。Rust 候选先剔除已获得有限画外边界的高斯，再检查
可能可见的行列式。Metal 回归覆盖左右画外溢出、同深度可见点和画内溢出的显式报错。
定向投影及 C++ golden 对照 17 项通过。30,000 步和最终质量仍待实测。

并行关系：FT1→FT2→FT3 是主线，必须串行。FT3 完成后 FT4、FT5、FT6 可并行；FT7 在 FT1
之后可随时并行。FT5 依赖 FT3 的评分图与状态布局，取代原“P5-F03 新 seam 等 M4 关闭”的规则。

2026-11-18，FT0 冻结提交 `bf62618` 随 `82b1546` 合入 `main`。
[FT1](ft1-input-split.md)、[FT2](ft2-initialization-schedule.md)和
[FT3](ft3-native-training-worker.md)依次以 `432dc0c`、`545d21f`、`1c3edc0` 快进合入。
FT4–FT7 候选已通过集成短训和门禁。FT8 正式运行停在第 6,529 步，30,000 步与最终质量门禁仍待完成。
当前先做 Q1 常驻、Q0 评分常驻及同步合并、Q0 光栅反向优化，详见[优先开发任务](cpp-training-implementation-parity.md#优先开发任务)。
第 5 节保留各切片的历史验收记录，项目当前功能为 P5-F02。

## 4. 与原计划的关系

- 原 P5-F02 内部里程碑 M1（直接 C++ 对照基线）并入 FT0。
- 原 M2–M6 默认路径中、FT 主线需要的任务按上表并入 FT1–FT6，验收改为端到端的质量
  门禁；它们逐阶段严格对齐的验收（M2-AC*–M6-AC*）以及 M7 可选分支闭账在 FT 之后继续，
  作为 P5-F02 关闭条件不变，见 [P5-F02 里程碑](p5-f02-milestones.md)。
- FT 不改变任何全局功能状态。FT 的代码首次合入某个功能范围（如 P5-F03、P5-F04）时，
  该功能可按规则标为 `进行中`；只有满足其完整完成定义才标为 `已完成`。
- 每个阶段按 [migration-workflow](../agent/migration-workflow.md) 使用独立 worktree，
  合并前运行 verify。

## 5. 验收记录

| 日期 | 阶段 | 事件 | 证据 |
|---|---|---|---|
| 2026-11-17 | FT | 设定第一里程碑：默认 medium、跑通且质量接近 C++ | 纯文档变更；未运行训练，功能状态不变。提交前 `cargo run --offline -p spirula-xtask -- verify` 通过（9 checks，400.5s，参考源码身份 ok，build/binary 未认证） |
| 2026-11-17 | FT0 | 7/7 完成，用户授权后随本次独立提交冻结 FT0.6 门禁 | [构建、输入、三轮指标、随机源和差异证据](ft0-direct-baseline.md)：三轮均 30000 步、32 帧评估、退出码 0，终态 1000000 个高斯；均值 PSNR 25.395067、SSIM 0.896078。[门禁 v1](ft0-quality-gate.md)规定 PSNR≥24.395066666666665、SSIM≥0.8940783333333332。真实设备 Rust 在 step 前预算拒绝，CLI 不能表达 interval-8。带参考、要求真实 GPU 的完整 verify 通过（9 checks，291.7 s）；最后补文档后复查 docs/fixtures/diff。下一步 FT1；P5-F02 状态不提升。 |
| 2026-11-17 | FT1 部分 | 共同划分与原图尺寸拟合切片（未提交、未合入，未关闭 FT1） | [契约、回归和输入切片构建证据](ft1-input-split.md)：真实 GPU 完整 verify 9 checks / 280.3 s，Truck 精确 219/32 划分通过；输入切片构建在原尺寸输入上提交一步，退出 0，splats32。cap32/SH1 诊断入口不能表达默认 medium，不作为其质量证明。FT0 冻结于 `bf62618`；后续仍需完整生命周期预算和默认 `spirula train` 原生接入。P5-F02 保持当前。 |
| 2026-11-17 | FT1 部分 | 原生 owner **setup** 主机分项准入（未合入、未关闭 FT1） | `NativeOwnerSetupBounds`：在 `NativeModelOwnerStep::try_new` 分配 model/optimizer/sampler/trace 前做无分配分项峰值准入；去掉 1MiB/64KiB floor；构造后核对 capacity。覆盖 setup 同时段峰值，不是完整生命周期。cap32/SH1 仍不能表达 medium。剩余：步内全生命周期预算、`spirula train` 默认 medium 接入。P5-F02 保持当前。 |
| 2026-11-17 | FT1 部分 | 单图解码与训练图分阶段计费（未提交、未合入） | [失败复现、同命令两步成功与最终完整验证](ft1-input-split.md)：先补齐单图 loader 漏计，再按独占同步解码的真实生命周期，分别准入解码上界与训练阶段的 cache + owned RGB。未提高 512 MiB 上限；原尺寸 Truck 219/32 划分下两次提交，active SH 0→1，退出 0，3903 ms。最终真实 GPU verify 9/9、243.5 s；cap32/SH1 诊断不关闭默认 medium 或完整生命周期门禁。 |
| 2026-11-17 | FT1 部分 | 正式 `spirula train` 配置化原生入口 + setup 分项报告（未提交、未合入，未关闭 FT1） | 无 `--out`/`--checkpoint`/`--resume` 时 `train --dataset` 经 application `run_configured_native_train`：strategy 展开并保留 preset；`--steps` 只覆写 `num_iterations`，保留显式 `max_steps` LR horizon。Formal guard 要求显式关闭 noise/refine_every/steps_per_save/硬裁剪与无消费方 scene/init/ROI。默认 `load_masks/depths/normals=true` 可保留：IO `admit_absent_auxiliary_inputs` 按 pin 的 find_aux_file + TrainerCore 活性在 SetupAdmitted 前拒绝活性 sidecar / 非 COLMAP aux / 非 RGB8 header，权重为 0 的 depth 可跳过。不改写 effective 字段。`SPIRULA_TRUCK_DATASET` interval-8 核对 219/32。历史 `--out` 与诊断入口不变。FT2/FT3 边界不变；P5-F02 保持当前。 |
| 2026-11-17 | FT1 部分 | 正式入口独立 Truck 与完整门禁（未提交、未合入） | [实测与最终门禁](ft1-input-split.md#正式入口最终完整门禁)：真实 GPU cap64/SH2、运行两步且 LR horizon=30000，退出 0；默认 medium 明确拒绝量化，百万容量在模型分配前列出 required 724032624 / allowed 536870912 及各组件。初轮仅 clippy 两处测试初始化写法失败，Cursor 修正后完整 verify **9/9、258.3 s**；最终 binary 再跑两步通过，Finished.elapsed_ms=3762。未提高 512 MiB 预算，不关闭完整生命周期或默认 medium 门禁；P5-F02 保持当前。 |
| 2026-11-17 | FT1 部分 | 默认辅助输入缺席与源图检查（未提交、未合入） | Cursor 实现、独立审查修正后，IO 在 SetupAdmitted/GPU 前按参考发现活性 sidecar；无文件或零权重时保留 `load_*` 原值；formal 即使关闭 mask 仍检查源图 RGB8，避免遗漏 alpha。路径回退、Unix 文件名、短读和真实大 IDAT 的精确预算反例有回归。[独立验收](ft1-input-split.md#默认辅助输入缺席切片验收)：真实 GPU verify **9/9、277.6 s**；省略三个辅助字段、采用默认 true 的 cap64/SH2 Truck 两步退出 0，219/32 划分，SH 0→1，3605 ms。默认 medium 仍拒绝量化；512 MiB 上限、FT1/P5-F02 状态不变，下一项仍为 FT1 生命周期预算。 |
| 2026-11-17 | FT1 部分 | 常驻 TrainPlan/TrainConfig payload（未提交、未合入） | Cursor 实现、独立审查修正：[独立验收](ft1-input-split.md#常驻计划与配置切片独立验收)真实 GPU verify **9/9、320.1 s**；最终 CLI Truck 两步退出 0，计划/配置 `50321`、外层配置 `2204` 字节分别计费，owner setup `82300957`。百万容量在 GPU/模型前以初步峰值 `805162148 > 536870912` 拒绝。保留默认 load_* true、旧 schema/digest/worker；loader/parse/prepare 与 plan 校验瞬时峰值等生命周期账目仍开放，FT1/P5-F02 不关闭。 |
| 2026-11-17 | FT1 部分 | Prepared 输入载荷计入 setup/runtime（未提交、未合入） | IO checked capacity 载荷（BTree 仅占用条目；节点/Arc 控制块在契约外）；formal/try_new/bridge 在头部、batch 预检与模型前扣除 live 输入，所有 runtime 预算含该载荷，公开图像计费 API 不变。[独立验收](ft1-input-split.md#常驻输入切片独立验收)：真实 GPU verify **9/9、285.7 s**；最终 CLI cap64/SH2 Truck 两步退出 0，输入 `81127268`、setup 峰值 `82250636` 字节，百万容量拒绝 `805159892 > 536870912`。首轮格式/旧转录边界回归经 Cursor 修正；默认 medium 仍拒绝量化。完整生命周期与 FT1/P5-F02 仍开放。 |
| 2026-11-17 | FT1 | 已完成实现与验收（未提交、未合入） | [最终证据](ft1-input-split.md#缓存压力修复与最终验收)：Cursor 实现、独立审查修正正式原生入口、真实设备能力、共同 219/32 划分、原图拟合、默认辅助缺席及受管 typed payload 生命周期预算。保留第 37 步缓存压力失败，按实际释放容量回收未被 pin 的 quiescent LRU RGB；三 epoch 周转回归通过。最终 Metal Truck 48 步/48 帧、两步及百万容量/默认 medium 拒绝反例通过；完整真实 GPU verify **9/9、319.2 s**。512 MiB 主机/设备上限不变，allocator/RSS 等排除项见契约；默认 medium 质量/增长/量化/评估/保存仍属 FT2–FT8。下一项 FT2，P5-F02 保持当前。 |
| 2026-11-17 | FT2 | 已完成默认路径实现与验收（未提交、未合入） | [最终证据](ft2-initialization-schedule.md#最终完整门禁与完成边界)：Cursor 两项实现、独立审查修正；17 组实际 owner 初始 tensor 与 C++ golden 最大绝对误差 0，两个 SH4 与 empty 明确拒绝；组合 LR/SH/refinement/noise 谓词及实际容量 cap，14 组实际 C++ refinement 边界通过。默认 inactive budget=true 不改写、不减少预分配；真实 GPU CLI 13/13、原尺寸 Truck cap64/SH3 48 步/48 帧通过，active SH 0→1→2→3。完整真实 GPU verify **9/9、360.5 s**；512 MiB 上限不变。非默认 active resolution、完整 S03/S04、实际增长/noise、appearance、量化及最终质量/评估/导出仍开放。下一项 FT3，P5-F02 保持当前。 |
| 2026-11-18 | FT3 | 已完成实现与验收（待提交、合入） | 正式配置化训练经 `NativeTrainingWorker` 驱动 SH3、默认 loss 和 FP32 lifecycle。原尺寸 Truck 4 步与 48 步末步 loss 均下降，留出帧 PSNR 从 6.51 升至 10.52 dB（C++），从 6.49 升至 10.91 dB（Rust）。真实 GPU verify **9/9，395.7 秒**。详见 [FT3 验收](ft3-native-training-worker.md)。 |
| 2026-11-18 | FT0–FT3 | 合入 `main` | FT0 合并树与 `bf62618` 完全一致。FT1–FT3 合入树与各自验收工作树的快照完全一致，最终源码清单复核通过。FT1 集成复跑真实 Metal Truck 48 步，百万容量按分项 `805162148 > 536870912` 拒绝，完整 verify **9/9，271.3 秒**。 |
| 2026-11-18 | FT4 | 固定 C++ 短程基线已采集 | 两档配置各完成 4 步和 48 步真实 GPU 训练。默认数值档保留量化和融合，关闭 refinement 和 noise，留出帧 PSNR 为 9.30 → 12.35 dB。Rust 接入及双端验收待完成。见 [FT4 参考与基线](ft4-native-appearance.md)。 |
| 2026-11-18 | FT4 部分 | FP32 RGB appearance 接入与短程对照 | 默认 RGB grid 和 PPISP 接入原生训练，18 条 C++ 捕获前向与 VJP 回放通过。512 MiB 预算下 Truck 4/48 步完整退出，留出帧 PSNR 为 6.49 → 10.91 dB。活性 geometry 及默认量化和融合双端门禁仍开放。见 [FT4 实现与验收](ft4-native-appearance.md)。 |
| 2026-11-18 | FT4 部分 | FP32 深度和法线监督短程验收 | Cursor 将同尺寸、单尺度的深度和法线 GT 网格接入正式训练。真实 Metal 六组各提交 4 步，C++ 深度标量位模式定向复现。完整真实 GPU verify **9/9、402.4 s**。多尺度 geometry、median normal 和默认量化、融合双端对照仍开放。详见 [geometry 验收](ft4-geometry-appearance.md)。 |
| 2026-11-18 | FT4 / FT6 | 全尺寸 Truck q1 短程对照 | 集成候选与固定 C++ 均完成 4/48 步，保留 q1、fused 请求和 RGB appearance，关闭增长、noise 与周期保存。`000001.jpg` 的 PSNR 为 Rust 8.69 → 13.84 dB，C++ 8.72 → 13.28 dB。主机和设备预算各 512 MiB。完整真实 GPU verify **9/9，267.7 秒**。详见 [全尺寸量化对照](ft4-native-appearance.md#全尺寸-truck-量化短程对照)。 |
| 2026-11-18 | FT4 / FT6 | q1 活性几何和默认渐进标志复跑 | 修复 FP16 小值舍入和未激活渐进预算准入后，两档几何网格和 Truck 4/48 步通过。串行完整真实 GPU verify **9/9，528.2 秒**。见 [几何组合对照](ft4-geometry-appearance.md#q1-与活性几何监督)。 |
| 2026-11-18 | FT5 部分 | B1 q1 / FP32 增长对照 | 小样本两端均为 `4 → 8 → 8 → 8`。q1 取消与重试覆盖 packed 状态。原尺寸 Truck 百万行预分配超出当前 512 MiB 主机预算。见 [Metal 增长对照](ft5-default-refinement.md#metal-增长对照)。 |
| 2026-11-18 | FT7 | 全留出评估与模型产物验证 | 原尺寸 Truck 短训提交周期及终态 PLY，32 张留出图完成共同指标评估。Rust 原生读取器和固定 C++ 读取路径覆盖 full-SH。见 [Truck Metal 集成验证](ft7-evaluation-artifacts.md#truck-metal-集成验证)。 |
| 2026-11-18 | FT5 / FT6 | 原尺寸 Truck 百万行增长对照 | 显式主机、设备预算各 4 GiB。开启 q1、appearance、增长和 noise，提前触发增长后两端四步均为 `136029 → 142830 → 149971 → 157469`。另按默认增长调度完成 2 步和 32 帧评估。见 [Metal 增长对照](ft5-default-refinement.md#metal-增长对照)。 |
| 2026-11-18 | FT4–FT7 | 集成门禁通过 | 固定 C++ 参考与真实 Metal，`RUST_TEST_THREADS=1` 和 `CARGO_BUILD_JOBS=4`，完整 `verify` **9/9，556.3 秒**。原尺寸默认 medium 两步试跑退出 0，评估 32 帧，Rust 读回完整 SH3 PLY，峰值 RSS 6047465472 字节。 |
| 2026-11-18 | FT8 | 默认 medium 正式训练启动 | 19:09:59（UTC+08:00）启动 30000 步，Truck 的 255 个输入与 FT0 SHA-256 清单一致。seed 42、interval-8、主机及设备预算各 4 GiB，默认 fused 请求显式按 split 执行。`artifacts/ft8-truck-medium-codex-20261118/` 保存构建快照、验证和逐步日志。增长、正式质量、最终 PLY 双端读回与资源测量待终态核验。 |
| 2026-11-18 | FT8 | 正式训练首轮在第 60 步失败 | 19:15:14（UTC+08:00）退出 1，已提交 59 步，活跃高斯 136029。终态事件为 `SP-INP-003`（tile 范围或资源上限），耗时 314.70 秒，峰值 RSS 6209732608 字节。运行早于首次周期保存，输出目录无 PLY 或评估结果。原始日志保留，串行诊断复跑核对触发项。 |
| 2026-11-18 | FT8 | 默认调度复现 tile 交集上限 | 保留 30000 步时域的诊断构建在同一步拒绝 `1046086 > 1000000` 个 tile 交集。61 步缩短版完成了评估，但改变了学习率和正则时域。Rust 的默认本地交集上限独立于外层 4 GiB 预算。固定 C++ 先计数，再按实际交集数分配，索引受 int32 约束。 |
| 2026-11-18 | FT8 | 预算修复通过原失败点 | 分别按主机和设备预算相对默认值的较小整数倍扩大 native forward、sort、VJP 和评分的工作上限。两端各 4 GiB 时，上限为 800 万交集，操作按字节与设备能力继续预检。保持 30000 步调度的 Truck 回归提交 72 步后受控取消，专项预算和错误诊断回归通过。 |
| 2026-11-18 | FT8 | 修复版完整门禁通过并重启正式训练 | 真实 Metal、固定 C++ 和串行完整 `verify` 通过 9/9，耗时 553.4 秒。21:43:38（UTC+08:00）启动独立的 30000 步正式运行。构建快照及日志位于 `artifacts/ft8-truck-medium-codex-20261118/expanded-tile-budget/`。 |
| 2026-11-18 | FT8 | 修复版正式运行通过首次默认增长 | `truck.stdout.log` 的提交 600、601、602 对应 136029、142830、142830 个高斯。逻辑步 600 的默认增长已发布。 |
| 2026-11-19 | FT8 | 修复版正式运行遇到投影失败 | 00:03:20（UTC+08:00）退出 1。已提交 1492 / 30000 步，211021 个高斯。终态为 `SP-INP-003`，消息为 `GPU projection produced a nonfinite/invalid record`。耗时 8381.32 秒，峰值 RSS 6393724928 字节。首次计划保存为第 2000 次提交，输出目录为空。原始日志保留在 `expanded-tile-budget/`。 |
| 2026-11-19 | FT8 | 开始投影诊断并修正有限退化行为 | `projection-diagnostic-20261119/` 的诊断快照区分深度、投影几何与归一化半径失败，保留 30000 步调度。固定 C++ `primitive_3dgs.slang::projection_3dgs` 对有限的非正行列式清空 AABB，packed mask 剔除该行。Rust 原先中止批次。集成候选已改为剔除该行，保留非有限值错误。CPU 退化回归通过，Metal 回归和 Truck 失败分支待核实。 |
| 2026-11-19 | FT8 | 核对诊断复跑轨迹 | 前 344 步的帧序、epoch、游标、高斯数与 SH 阶数逐步一致。loss 在第 2 步出现约 `9.8e-7` 的差异，前 344 步最大绝对差为 `0.004029`。原失败在第 1493 次尝试，诊断继续采集投影数据。 |
| 2026-11-19 | FT8 | 将投影错误定位信息接入候选 | WGSL 复用现有投影记录区分相机深度、屏幕几何和归一化半径错误。主机错误包含源索引、阶段中间量、输入高斯与相机参数。Naga 校验和 CPU 有限秩退化回归通过。候选的 Metal 溢出与有限退化回归已排入串行队列。 |
| 2026-11-19 | FT8 | 诊断复跑越过原失败点并读回模型 | 诊断快照仍会拒绝有限非正行列式。本轮前 1492 次提交的帧序、epoch、游标、高斯数与 SH 阶数逐步一致，loss 最大绝对差为第 926 步的 `0.01723613741643204`。第 1493 步提交成功，原故障的具体投影分支仍未定位。第 1492 步 PLY 由 Rust 读回 `211021` 个高斯，每行 `45` 个高阶 SH 标量，文件 SHA-256 为 `53b7fde32b90ed38eec1ec63aab20fe0dc8e5088418a27de7f3aeb6a210d6364`。第 1501 步增长至 `221572` 个高斯。FT0 输入清单及其 255 个文件重新核验通过，日志为 `projection-diagnostic-20261119/truck-input-check.log`。 |
| 2026-11-19 | FT8 | 诊断完成并转入串行验收 | 02:29:56（UTC+08:00）在连续提交第 1508 步后受控取消，CLI 退出码 `130`，耗时 8488.93 秒，峰值 RSS 6423232512 字节。专项 Metal 回归、性能 A/B 和完整 `verify` 串行执行。正式 30000 步验收仍待运行。 |
| 2026-11-19 | FT8 | 修复候选门禁的回归夹具与证据 | 真实 Metal 的投影、遮罩 tile、排序、背景、deficit 和 PLY 用例通过。排序拒绝用例改用明确不受支持的 shader 版本。留出索引拒绝用例改用有效种子点云并核对目标错误。字段账本补齐 loss 与评分图的源码位置和 SHA-256。专项复验通过，首轮失败记录保留，完整 `verify` 再跑。 |
| 2026-11-22 | FT8 | 默认 medium 短跑通过并启动正式训练 | [Q1 活跃行与留出评估实测](native-resident-loop.md#默认-medium-的-q1-adam-只传输活跃行)。72 步短跑生成 PLY 和 32 张留出图指标。完整 Metal 门禁通过 9/9。255 个输入文件核验通过后，于 01:31:41（UTC+08:00）启动默认 medium 30000 步训练。正式结果由 `artifacts/ft8-formal-medium-20261122.lIHLov/` 记录。 |
| 2026-11-22 | FT8 | Q1 主机候选直接编码活跃块 | CPU 单测 12/12，活跃前缀和全容量输入的 packed bytes 与 bounds 逐位一致。Truck 尺寸的 CPU 夹具峰值 RSS 减少约 241 MB，构造中位耗时减少约 4 ms。正式 GPU 复测待设备释放。[量化候选实测](native-resident-loop.md#q1-主机候选直接编码活跃块) |
| 2026-11-22 | FT8 | 加速 Apple Silicon 的模型摘要 | 默认 medium 短时采样约 55% 的主线程样本落在软件 SHA-256。硬件版单次模型摘要约 464 → 132 ms，摘要逐字节一致。整步及留出质量待设备释放后复测。[模型摘要实测](native-resident-loop.md#apple-silicon-模型摘要使用硬件-sha-256) |
| 2026-11-22 | FT8 | 训练请求复用 optimizer 模型身份 | Q1 非常驻训练路径不再为每个 frame 重复扫描容量计算 SHA-256；23 项 owner 测试和缓存身份梯度回归通过。正式整步收益待硬件版短跑复测。[身份复用](native-resident-loop.md#训练渲染复用已验证模型身份) |
| 2026-11-22 | FT8 | Q1 pre-step 复用身份绑定 | 生命周期校验先核对 gradient/optimizer identity，再扫描 moments 与 counters，消除同一提交的重复模型摘要。`native_model_owner_step` 23 项、`native_step_counters` 10 项、Clippy 和格式检查通过。 |
| 2026-11-22 | FT8 | Rust/C++ 训练性能与质量对比 | 同一初始 PLY、medium、SH3、B1、202 步、1,000,000 高斯阶段剖析：Rust wall repeat 107.98 ms/步，C++ 13.63 ms/步；Rust GPU 40.3382 ms/步，C++ 11.2333 ms/步。Rust/C++ 留出 PSNR 差为 -0.005235 dB，但两端相机随机流独立，严格质量配对待补。[对比报告](cpp-rust-training-comparison-20261122.md) |
| 2026-11-22 | FT8 | 停止未完成正式训练 | 用户要求停止 30000 步正式运行；训练在第 6529 步、1,000,000 个高斯处终止，日志保留，未生成最终质量门禁，不作为完成证据。 |
| 2026-12-07 | FT1–FT3 | 默认入口收敛复核 | 当前 `spirula train --dataset` 无历史输出/恢复参数时经 `run_configured_native_train` 解析真实设备 `TrainPlan`，由 `NativeTrainingWorker` 持有模型 owner 并执行默认 step 提交；owner 构造器在分配模型前再次执行计划、输入身份和预算预检；`train-native-owner` 保留为受限诊断。`cargo test --offline -p spirula-train --test native_training_worker` 9/9，`cargo test --offline -p spirula-application --lib` 81/81。默认 medium 30,000 步最终质量与完整 verify 仍待完成。 |
| 2026-11-22 | FT8 | 16 px 宏分箱光栅前向共享加载 | Truck Q0 热步光栅前向 GPU 耗时降低 27–32%，84 项 Release Metal 回归及完整 `verify` 9/9 通过。Rust/C++ 无剖析热步分别为 45.75 / 14.62 ms。后台测试与 Rust A/B 墙钟样本重叠，整步提速待隔离确认。[对比报告](cpp-rust-training-comparison-20261122.md#16-px-宏分箱光栅前向共享加载) |
