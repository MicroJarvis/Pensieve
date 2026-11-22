# Spirula 3DGS 训练完成开发路线图

日期：2026-11-14，2026-11-22 更新执行顺序。
目标：完成一次正确的 3DGS 训练，先按默认 medium 跑通并接近 C++ 质量，再严格对齐。
P5-F02 为 `当前` 功能。FT0–FT3 已验收并进入 `main`。
FT4–FT7 在集成候选中已有短训及门禁证据，FT8 正式训练停在第 6,529 步。
当前先做 Q1 常驻、Q0 评分常驻及同步合并、Q0 光栅反向优化，详见[优先开发任务](cpp-training-implementation-parity.md#优先开发任务)。

## 执行摘要

- **第一里程碑 FT**：Rust 实际入口在 Truck 上以默认 medium 跑完 30000 步，高斯数量
  增长，导出 PLY，留出集 PSNR 和 SSIM 达到 FT0 的[冻结阈值](ft0-quality-gate.md)。
  分 FT0–FT8 九个阶段，预计 8–12 周。
- **FT 之后**：继续 [P5-F02 原 M2–M7](p5-f02-milestones.md) 的逐阶段严格对齐与可选分支闭账，
  然后是恢复、生命周期、UI 和三场景质量/耗时验收。完整 P5 预计 3–6 个月以上。
  [C++ 实现复刻计划](cpp-training-implementation-parity.md)规定生产实现的修改依赖和
  严格耗时门槛，候选开发可在 FT8 期间并行。
- **比较方式**：直接编译、运行固定提交的 C++ 程序，不开发 Python 评测工具，见
  [working-rules.md](../agent/working-rules.md)。
- **现有诊断值**（SH0/f64 旧路径，只作参考）：Rust 14.742 dB，旧参考 SH0 基线 16.925 dB；
  高斯数 Rust 固定 500，参考增长到 606。正式验收使用 FT0 的直接运行结果。

## 1. FT 阶段

| 阶段 | 范围 | 前置 / 并行 |
|---|---|---|
| FT0 | 已合入 `82b1546`。C++ 三次完整运行，冻结[质量门禁](ft0-quality-gate.md) | — |
| FT1 | 已合入 `432dc0c`。[正式原生入口与预算准入](ft1-input-split.md)复跑原尺寸 Truck 48 步及真实 GPU verify 9/9（271.3 s），主机/设备各 512 MiB | FT0 |
| FT2 | 已合入 `545d21f`。[默认初始化与调度](ft2-initialization-schedule.md)的 17 组实际 owner 初始 tensor 与 C++ golden 误差 0，SH3 Truck 48 帧通过，真实 GPU verify 9/9（360.5 s） | FT1 |
| FT3 | 已合入 `1c3edc0`。原生 worker 覆盖正式训练的 SH3、默认 loss 和 FP32 更新。Truck 同一留出帧的 PSNR 提升，完整 verify 9/9（395.7 s）。见 [FT3 验收](ft3-native-training-worker.md) | FT2 |
| FT4 | 默认 appearance（bilateral grid、PPISP） | FT3；与 FT5/FT6 并行 |
| FT5 | 默认 refinement 与 noise | FT3；与 FT4/FT6 并行 |
| FT6 | `quantization_level=1`；接受 fused 配置并以等价路径执行 | FT3；与 FT4/FT5 并行；切片 A（fused 接受/报告）见 [ft6-quantization-fused.md](ft6-quantization-fused.md) |
| FT7 | 留出集评估、PLY 导出、定期保存、进度事件 | FT1 之后随时并行 |
| FT8 | Truck 默认 medium 30,000 步及最终质量验收待完成 | FT0–FT7，当前优先实施性能任务 |

各阶段内容、出口和默认能力表见[第一里程碑](first-training-milestone.md)。

## 2. 已有可复用的工作

- 原生 owner 已有：真实 GPU 前向、默认 loss（L1+SSIM 多尺度）、反向、FP32 Adam 更新、
  参考初始化、uniform 调度、单视角诊断评估。渲染器支持 SH0–4。
- FT4–FT7 集成候选已短程验证 appearance、默认 refinement 与增长、Q1 存储路径、留出评估和 PLY 产物。
  设备常驻 Q1 与完整生命周期验收仍开放，细项见[第一里程碑](first-training-milestone.md)。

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
| Q1 逐步编解码与传输 | 正式运行耗时过长 | 先验证设备 packed codec 和候选槽发布，再复测默认 medium |
| 设备 refinement 依赖评分和量化布局 | 增长迁移可能破坏状态 | 利用常驻评分和 Q1 接口，验证增长前后状态、取消与恢复 |
| 质量差距超出门禁 | FT8 不通过 | 用 FT3/FT4 的同覆写短程对照提前定位差异 |
