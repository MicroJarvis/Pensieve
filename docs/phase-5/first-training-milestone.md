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

**非目标**（FT 之后做）：新进程 resume、完整 Stop/Cancel/Pause 语义、Slint 模型视口、
非默认可选分支、bicycle/room、耗时门禁、逐阶段严格数值对齐（原 M2–M7 的严格验收）。

## 2. 默认 medium 需要的能力

固定提交默认 medium 的生效配置见
[`fixtures/oracle/seed-config-step-v1/quality/default.json`](../../fixtures/oracle/seed-config-step-v1/quality/default.json)。
与主线相关的默认值和 Rust 现状如下：

| 默认项 | 默认值 | Rust 现状 | 所在阶段 |
|---|---|---|---|
| SH | `sh_degree=3`，暖启动逐级激活 | 渲染器支持 SH0–4；训练入口未接入完整调度 | FT2/FT3 |
| 量化 | `quantization_level=1` | 训练入口拒绝 | FT6 |
| fused 执行 | `use_fused_proj_bwd_optim=true` | 训练入口拒绝 | FT6 |
| 渐进高斯预算 | `progressive_splat_budget=true` | 训练入口拒绝 | FT2 |
| appearance | `use_bilateral_grid=true`（含 geometry）、`use_ppisp=true` | 未合并的 `cursor/p5-f02-*` 分支有 loss/VJP/PPISP Adam 单步 | FT4 |
| refinement | `use_revised_densification=true`、`use_long_axis_split=true`、`dead_criterion=either`、`densify_loss_map_mode=auto`、`cap_max=1000000`、`refine_every=100` | 评分、relocation、split、状态迁移为独立模块，未接入训练 | FT5 |
| noise | `noise_lr=160` | 未实现 | FT5 |
| 优化器 | per-splat bias correction、scale-agnostic mean、Riemannian 四元数 | 部分在原生 owner 中；默认 worker 仍走旧 SH0/f64 Adam | FT3 |
| loss | L1 + `ssim_lambda=0.2`，多尺度，饱和阈值 | 原生 owner 已有默认 loss | FT3 |
| 背景 | `background_mode=color` | 待核对 | FT3 |
| 数据 | `load_masks/depths/normals=true`（文件不存在时按参考行为跳过）、`max_batch_per_epoch=800` | 部分 | FT1/FT2 |
| 保存 | `steps_per_save=2000`、只保留最新 | checkpoint 写入器未接入 | FT7 |

FT0 用 C++ 直接运行时打印的有效配置复核本表；有遗漏时补入对应阶段，不在后续阶段临时放宽。

## 3. 阶段与顺序

| 阶段 | 内容 | 对应切片 | 前置 | 出口 |
|---|---|---|---|---|
| FT0 | 直接 C++ 对照基线：原生构建；Truck 默认 medium（加评估划分覆写）完整运行 ≥3 次；登记有效配置、随机源和噪声底；冻结 FT-AC5 门禁。细节见 [FT0 任务清单](M1-TASKS.md) | S00 | — | 门禁冻结；C++ 产物与日志归档 |
| FT1 | 训练入口与输入：`spirula train` 经 application 接入原生 owner；真实设备能力（去掉 `host_test`）；全生命周期预算使原尺寸 Truck 可准入；默认数据链 | S01–S02、S21 部分 | FT0 | 原尺寸 Truck 能启动训练，或给出分项字节的拒绝诊断 |
| FT2 | 初始化与调度：参考初始化接入入口；完整 StepSchedule（SH 暖启动、LR、refine/noise 触发点、warmup）；渐进高斯预算；`max_batch_per_epoch` | S03–S04 | FT1 | 默认调度谓词有边界测试；初始模型与已有参考 golden 一致 |
| FT3 | 默认前后向与更新：SH3、默认 loss/背景、per-splat bias correction、scale-agnostic mean、Riemannian 四元数、默认正则；`TrainingWorker` 默认入口切到原生路径 | S05–S08、S09 部分 | FT2 | 早期诊断：两端都关闭 appearance/量化/refinement 的同覆写短程训练，loss 曲线和 PSNR 趋势一致 |
| FT4 | 默认 appearance：bilateral grid（含 geometry）与 PPISP 的初始化、前向、VJP、优化器和 eval bypass；先审查、合并 `cursor/p5-f02-*` 已有工作 | S10 | FT3 | 两端都只关闭 refinement 的短程对照趋势一致 |
| FT5 | 默认 refinement：loss-map 评分、revised densification、dead 判定、long-axis split、relocation、noise、cap、全状态迁移（含 appearance/量化状态）、增长原子提交 | S12–S15 默认路径 | FT3 | 高斯数量增长轨迹与 C++ 同量级 |
| FT6 | 默认执行变体：`quantization_level=1` 存储语义；接受 fused 配置并以等价非融合路径执行、登记差异 | S11 默认路径 | FT3 | 默认 medium 配置不再被准入拒绝 |
| FT7 | 评估与产物：留出集共同指标、最终 PLY 导出、按 `steps_per_save` 保存、进度/指标事件 | S16、S17、S18 部分 | FT1 | 评估与导出可独立测试 |
| FT8 | 第一次训练验收：Truck 默认 medium 完整运行，逐条核对 FT-AC1–AC7 | S23.1 | FT0–FT7 | 本文第 5 节登记证据 |

并行关系：FT1→FT2→FT3 是主线，必须串行。FT3 完成后 FT4、FT5、FT6 可并行；FT7 在 FT1
之后可随时并行。FT5 依赖 FT3 的评分图与状态布局，取代原“P5-F03 新 seam 等 M4 关闭”的规则。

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
