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
| 量化 | `quantization_level=1` | 训练入口拒绝 | FT6 |
| fused 执行 | `use_fused_proj_bwd_optim=true` | 训练入口拒绝 | FT6 |
| 渐进高斯预算 | `progressive_splat_budget=true`，但默认 `progressive_resolution=false` | FT2 按原版接受 inactive 默认 flag，使用完整 cap/实际容量；非默认 active resolution 仍拒绝 | FT2 |
| appearance | `use_bilateral_grid=true`（含 geometry）、`use_ppisp=true` | 未合并的 `cursor/p5-f02-*` 分支有 loss/VJP/PPISP Adam 单步 | FT4 |
| refinement | `use_revised_densification=true`、`use_long_axis_split=true`、`dead_criterion=either`、`densify_loss_map_mode=auto`、`cap_max=1000000`、`refine_every=100` | 评分、relocation、split、状态迁移为独立模块，未接入训练 | FT5 |
| noise | `noise_lr=160` | 未实现 | FT5 |
| 优化器 | per-splat bias correction、scale-agnostic mean、Riemannian 四元数 | 正式训练使用原生 worker 和 FP32 lifecycle 更新 | FT3 |
| loss | L1 + `ssim_lambda=0.2`，多尺度，饱和阈值 | 正式原生 worker 消费配置化 loss，Truck 对照覆盖短程端点趋势 | FT3 |
| 背景 | `background_mode=color` | 真实 GPU 短程对照覆盖默认黑色固定背景 | FT3 |
| 数据 | `load_masks/depths/normals=true`（文件不存在时按参考行为跳过）、`max_batch_per_epoch=800` | FT1 正式入口支持辅助缺席的 RGB8 输入；FT2 复用已接入的 batch policy 与 uniform/split-batch，Truck 219/32、B1；活性辅助输入仍拒绝 | FT1/FT2 |
| 保存 | `steps_per_save=2000`、只保留最新 | checkpoint 写入器未接入 | FT7 |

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
