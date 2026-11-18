# Spirula 3DGS 训练完成开发路线图

日期：2026-11-14；2026-11-17 按第一里程碑 FT 重组。
目标：完成一次正确的 3DGS 训练，先按默认 medium 跑通并接近 C++ 质量，再严格对齐。
P5-F02 为 `当前` 功能。FT0 已冻结，FT1–FT3 已完成实现和验收，待提交和合入。
下一阶段为 FT4，FT5 与 FT6 可并行。执行顺序见 [第一里程碑 FT](first-training-milestone.md)。

## 执行摘要

- **第一里程碑 FT**：Rust 实际入口在 Truck 上以默认 medium 跑完 30000 步，高斯数量
  增长，导出 PLY，留出集 PSNR 与同配置 C++ 的差距在 FT0 冻结的门禁内（暂定 ≤1 dB）。
  分 FT0–FT8 九个阶段，预计 8–12 周。
- **FT 之后**：继续 [P5-F02 原 M2–M7](p5-f02-milestones.md) 的逐阶段严格对齐与可选分支闭账，
  然后是恢复、生命周期、UI 和三场景质量/耗时验收。完整 P5 预计 3–6 个月以上。
- **比较方式**：直接编译、运行固定提交的 C++ 程序，不开发 Python 评测工具，见
  [working-rules.md](../agent/working-rules.md)。
- **现有诊断值**（SH0/f64 旧路径，只作参考）：Rust 14.742 dB，旧参考 SH0 基线 16.925 dB；
  高斯数 Rust 固定 500，参考增长到 606。由 FT0 的正式运行替换。

## 1. FT 阶段

| 阶段 | 范围 | 前置 / 并行 |
|---|---|---|
| FT0 | 直接 C++ 对照基线，冻结质量门禁（[任务清单](M1-TASKS.md)） | — |
| FT1 | 已完成实现与验收、未提交/合入：[正式 `spirula train` 原生入口、真实设备能力、共同划分/原图拟合、默认辅助输入缺席与受管载荷生命周期预算](ft1-input-split.md)；原尺寸 Truck 48 步及最终真实 GPU verify 9/9（319.2 s），主机/设备各 512 MiB；默认 medium 后续功能仍明确拒绝 | FT0 |
| FT2 | 已完成默认路径实现与验收、未提交/合入：[实际 owner 初始化、组合 LR/SH/refine/noise 谓词、inactive 默认 budget 与实际容量 cap](ft2-initialization-schedule.md)，复用 batch policy；17 组初始 tensor 与 C++ golden 误差 0，SH3 Truck 48 帧通过，真实 GPU verify 9/9（360.5 s）；非默认 active resolution 仍拒绝 | FT1 |
| FT3 | 已完成。原生 worker 覆盖正式训练的 SH3、默认 loss 和 FP32 更新。Truck 同一留出帧的 PSNR 提升，完整 verify 9/9（395.7 s）。见 [FT3 验收](ft3-native-training-worker.md) | FT2 |
| FT4 | 默认 appearance（bilateral grid、PPISP） | FT3；与 FT5/FT6 并行 |
| FT5 | 默认 refinement 与 noise | FT3；与 FT4/FT6 并行 |
| FT6 | `quantization_level=1`；接受 fused 配置并以等价路径执行 | FT3；与 FT4/FT5 并行 |
| FT7 | 留出集评估、PLY 导出、定期保存、进度事件 | FT1 之后随时并行 |
| FT8 | Truck 默认 medium 完整运行验收 | FT0–FT7 |

各阶段内容、出口和默认能力表见[第一里程碑](first-training-milestone.md)。

## 2. 已有可复用的工作

- 原生 owner 已有：真实 GPU 前向、默认 loss（L1+SSIM 多尺度）、反向、FP32 Adam 更新、
  参考初始化、uniform 调度、单视角诊断评估。渲染器支持 SH0–4。
- 独立模块未接入训练：refinement 评分、relocation、long-axis split、状态迁移
  （FT5 使用）；checkpoint 写入器（FT7 使用）；`spirula-io` 的 PLY 读写（FT7 使用）。
- 未合并的 `cursor/p5-f02-*` 分支：appearance loss/VJP、PPISP Adam 单步，FT4 开始时
  先审查再决定合并。

## 3. FT 之后

| 范围 | 内容 |
|---|---|
| P5-F02 严格对齐 | 原 M2–M7 的逐阶段验收与全部可选分支闭账 |
| P5-F03 | 非默认 refinement 分支（MCMC、ROI 等）与增长压力测试 |
| P5-F04–F06 | 正式事件与测量、全状态 checkpoint 与新进程 resume、Stop/Cancel/Pause |
| P5-F07 / P9-F02 | Truck/bicycle/room 三场景质量不低于 C++、耗时不长于 C++ |
| P6 | Slint 模型视口与交互训练 |

## 4. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| C++ 默认时钟采样不可控 | 无法严格同 seed 配对 | FT0 如实登记，用 ≥3 次运行的波动定门禁，不放宽标准 |
| 默认 medium 容量及增长超出预算 | 后续默认策略无法准入 | FT1/FT2 已证明受限配置原尺寸 48 步与分项拒绝；默认 inactive budget 不降低预分配；FT5/FT6 继续准入增长/量化存储，不提高上限掩盖峰值 |
| appearance/量化工作量大 | FT4/FT6 拖长 | 与 FT5 并行；先审查已有 cursor 分支 |
| refinement 依赖评分图布局 | FT5 返工 | FT5 在 FT3 之后开始 |
| 质量差距超出门禁 | FT8 不通过 | 用 FT3/FT4 的同覆写短程对照提前定位差异 |
