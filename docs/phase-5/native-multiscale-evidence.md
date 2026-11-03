# 原版多尺度 RGB 损失：标量与实际反向的独立观察

P5-F02 保持当前。本文是 S06 多尺度实现前的原版行为证据，约束生产 VJP 不得
替换为 masked-pool 严格伴随；不是训练质量/性能验收。Rust 实现与验收见
[native-multiscale.md](native-multiscale.md)。

## 方法与范围

固定 `9a24f09927944a795e7ba1bd8243a625bf419479`，在 Apple M5 Max /
MoltenVK 上调用原版 `compute_multi_scale_per_pixel_losses`。只开启 RGB L2
权重 1，SSIM 权重 0；上游 `RgbLoss=1`、诊断 `RgbPSNR=0`。原版参考树未修改。

观察器包含固定源码归档中的完整 `PerPixelLoss.cpp`，按原始 CMake compile
command 编译并链接对应原生 backend、i18n 和 MoltenVK 库。记录当前完整
梯度、map 和输入的 f32 bit pattern。标量直接通过 `DevicePool::lookup` 读取
本次 `PplTotalLosses`，不读取前一步异步显示值，也不重新实现损失公式。

每个 RGB 分量分别作 `±0.01f` 扰动，再调用原版完整 API；有限差分分母使用
实际可表示的 f32 正负扰动之差。实际运行导出的 SPIR-V 与原版构建模块哈希
一致，同时保留 Metal dump。十组 case 的标量、梯度和差分均有限。

## 实测

下表为全部分量的最大绝对差，比较对象是原版实际反向与原版当前标量的数值导数。

| 图像 / mask | 层数 | 最大绝对差 |
|---|---:|---:|
| 2×2，无 mask | 1 | 8.0094e-8 |
| 2×2，无 mask | 2 | 1.1362e-7 |
| 2×2，4 个子像素中 2 个有效 | 1 | 5.9605e-8 |
| 2×2，4 个子像素中 2 个有效 | 2 | 1.53333e-2 |
| 2×2，4 个子像素中 3 个有效 | 2 | 4.66669e-3 |
| 3×3，无 mask，奇数尾边 | 2 | 1.2573e-7 |
| 8×1，无 mask | 1 | 7.1712e-8 |
| 8×1，无 mask | 2 | 3.83347e-3 |
| 1×8，无 mask | 2 | 3.83333e-3 |
| 8×1，无 mask | 4 | 7.26899e-3 |

成对使用相同输入的单层、双层结果，以 `2 * 双层 - 单层` 隔离粗层贡献：
无 mask 2×2 的“实际反向 / 数值导数”比为 0.999994；2 个有效子像素的
2×2 为 0.5000002；8×1 为 0.4999919。比值仅用于定位机制，不是实现参数。

## 源码解释与实现约束

- `multi_scale_loss.slang::ms_downsample_masked_f` 按有效子像素数量平均；
  全部无效则回到 box mean。`ms_downsample_b` 按 4 个子像素中至少 2 个有效
  生成粗层 mask。
- `PerPixelLoss.cpp` 的 `upsample_grad` 使用
  `b = pow(0.25f, scale) / num_loss_scales`，再由 `ms_upsample_f` 按位置广播；
  最后 `ms_zero_masked_grad` 清零原始无效 RGB 像素。
- 单行/列的前向会重复 clamped 子像素；实际反向仍使用上述固定系数。
  这一执行顺序解释了部分 mask 和单行/列 case 的观测差异。

以复刻实际训练策略为目标时，Rust 需要对照原版 VJP golden 保留这条反向路径。
不能用自动微分得到的 masked mean 伴随替代它，也不能放宽现有数值门限来掩盖差异。
可严格求导的无 mask 普通样例仍保留独立 FD 检查；上述原版反向差异另行验证，
不能把任意 FD 失败归入例外。

本实验只对 RGB L2 及列出的样例作数值验证。虽然多尺度梯度折叠代码由其他
loss 共用，SSIM、组合损失及真实 owner 更新仍须各自采集和测试；不能从本表
推断其完整等价性。其他后端、量化、batch 多图、refinement 和完整训练尚未验证。

## 复现证据

归档包含 observer、编译/链接命令及对象、原版源码归档和库、实际运行 shader、
完整输入/输出/扰动和来源哈希。归档为 benchmark-results 根目录下的
`2026-11-03/native-multiscale-vjp-20261103T113217`：7 files / 95391752 B，
manifest SHA-256
`1a460e3fd4c3a768c32891cdd52c38c8b0c06532828b2b4d12ccf3b333fa285a`。
`native-observation.tar.gz` 含观察器可执行文件、object、原始库/源码归档及
实际运行 SPIR-V/Metal；旁边的 JSON 为完整 bit pattern 与分量诊断。
该证据用于[详细任务 S06.1](spirula-3dgs-execution-tasks.md)的下一步实现，
不改变功能状态或正式 PSNR/完整训练 wall time 的验收标准。

2026-11-03，本文及任务约束整合后，执行
`SPIRULA_REFERENCE_REPO=<pinned-reference-checkout> SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`：
**8/8，281.2 s**，完整 workspace tests 259.4 s；reference baseline、fmt、
check、clippy、diff 均通过。fixtures 90 files / 8 formats，docs 75 features /
96 files / 600 links / 26 error codes。随后显式设置 `SPIRULA_FIXTURES` 为当前
worktree 的 fixtures 目录，再次校验 90 项成功；最终只追加证据记录，并复查 docs/diff。

完整验证日志归档 `2026-11-03/native-multiscale-evidence-review-20261103T114049`：
4 files / 106119 B，manifest SHA-256
`c6afdec18924f47754185297d79de3df31591461248513b6b18cfb5e982869fe`。
这次没有 Rust 算法改动，门禁不代表已实现多尺度。
