# FT0 直接 C++ 对照基线任务清单

日期：2026-11-14；2026-11-15 按用户决策重写；2026-11-17 起作为
[第一里程碑 FT](first-training-milestone.md) 的 FT0 阶段（原 P5-F02 内部 M1 并入）。

目标：直接编译、运行固定提交的 Spirula C++ 程序，取得默认 medium 的真实训练基线，
冻结 FT-AC5 质量门禁。比较规则见 [working-rules.md](../agent/working-rules.md)。

对照配置：Truck，默认 medium，两端只加 `--eval-mode interval --eval-interval 8`。

不新增或扩展 Python 评测工具，也不建设通用 observer/重放平台。`tools/s00-oracle/`
下已有文件和 fixture 保留，不删除、不扩展。

## 状态概览

- 总体进度：7/7 完成；[直接构建与运行记录](ft0-direct-baseline.md)。
- 本次独立提交冻结 FT0.6 [门禁 v1](ft0-quality-gate.md)：PSNR 最多低 1 dB，
  SSIM 最多低 0.002；用户于 2026-11-17 明确授权提交，下一步 FT1。
  已核对官方 ZIP 目录全部 255 个文件的尺寸/CRC32 及首图 SHA-256；
  979×546 图像与 1957×1091 相机元数据的不一致在官方样本中同样存在。
- 三轮 C++ 均完成 30000 步、退出码 0，32 帧留出集平均 PSNR 25.395067、
  SSIM 0.896078；PSNR 极差 0.0936 dB；三轮高斯数均为 136029→1000000。
  沙箱内 verify 因 GPU 枚举失败，沙箱外复用共享 target 时打包测试查找路径不匹配；
  改用 worktree 默认 target 后，带参考且要求真实 GPU 的完整 verify 已通过：
  9 checks，291.7 s，退出码 0。FT0 随本次独立提交关闭，不提升 P5-F02 状态。
- 已有 Truck 诊断（Rust 14.742 dB、旧参考 SH0 基线 16.925 dB）只算诊断。

## 任务

### FT0.1 原生构建与身份登记

- 确认 `SPIRULA_REFERENCE_REPO` 指向固定提交 `9a24f09927944a795e7ba1bd8243a625bf419479`
  的干净 checkout（verify 的源码身份检查通过）。
- 按 [参考基线](../phase-0/reference-baseline.md) 的原生方式（CMake/Ninja）编译正常
  生产程序，不使用旧 observer binary。
- 登记：源码提交、binary sha256、构建命令与 CMake 配置、编译器、硬件/后端。

验收：构建命令、退出码和原始日志可核对；`spirula train --help` 可运行。

### FT0.2 C++ 默认训练、评估与保存

- 在 Truck 上直接运行 `spirula train 3dgs`（默认 medium + 评估划分覆写），记录有效配置，
  并用它复核[默认能力表](first-training-milestone.md#2-默认-medium-需要的能力)。
- 先短跑确认输入、输出和失败契约，再运行完整 30000 步。
- 归档：运行命令、退出码、原始日志、模型、checkpoint 和 C++ 现有评估输出。

验收：完整默认训练成功结束，产物与日志齐全。

### FT0.3 Rust 现状运行

- 用相同输入、split 和步数运行 Rust 现有入口（`train-native-owner`），记录被准入拒绝的
  默认项和能跑通的部分。
- 不支持项逐项列出，不伪称工作量等价。

验收：Rust 运行记录齐全，不支持项清单完整。

### FT0.4 随机源登记

依据 C++ 源码登记每个随机源及其可控性：

- 初始化 `mt19937(seed)`；
- DataManager `mt19937_64`（默认时钟种子）；
- 背景随机；
- GPU noise/refinement hash；
- DISK 完成顺序。

验收：每项有“可控/不可控”结论和对配对的影响说明；不能把同命令当作严格同 seed 配对。

### FT0.5 C++ 噪声底

- 同命令重复运行 C++ 至少 3 次（完整 30000 步）。
- 记录 loss 曲线、高斯数、留出集 PSNR/SSIM 及耗时的波动。

验收：噪声底来自正常程序完整运行，不来自短跑或 PNG 相似。

### FT0.6 冻结质量门禁

- 依据 FT0.5 的波动确定 FT-AC5 的 PSNR/SSIM 门禁（暂定 Rust 不低于 C++ 均值 1 dB 以上）
  及理由，以 fixture 或文档提交。
- 门禁先于 Rust 完整结果冻结；之后修改需要单独审查，不能在 Rust 失败后顺手放宽。

验收：门禁表已提交，修改需走独立提交。

### FT0.7 首份差异清单

- 汇总 FT0.2/FT0.3 的 C++/Rust 差异（准入、初始化、调度、loss、优化器、appearance、
  增长、量化、评估、保存等）。
- 每项映射到 FT1–FT7；不属于 FT 的归入 M2–M7 或之后的功能。

验收：每项差异都有归属阶段。

## 已冻结的旧任务

以下旧 M1 任务不再是出口条件，已有文件、fixture 和失败记录保留，不补记通过：

- 为全部 observer/profile 出具构建凭据；
- 把字段账本扩展为分支账本并生成测试；
- 采集全 quality 的 typed 生产张量包；
- 用 observer 采集归因 84 个通道差异；
- 用 Python 冻结门禁，以及实现通用 Rust oracle 重放 harness。

真实对照中出现无法定位的具体差异时，只做最小 C++ 调试或只读观测。

## FT0 关闭

- 运行 `cargo run -p spirula-xtask -- verify`（带参考），记录结果。
- 在 [FT 验收记录](first-training-milestone.md#5-验收记录)中登记 FT0.1–FT0.7 的证据。
- 关闭 FT0 不改变 `project-plan.md` 的功能状态。
