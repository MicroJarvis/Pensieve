# S06：基础 RGB/YUV loss 与原生梯度

P5-F02 保持当前。本切片为新 f32 模型提供 RGB/YUV 基础监督的 CPU 数值参考、
真实 GPU pixel objective/VJP、归约和 renderer 接线。它不关闭完整 S06：SSIM、
blur-tolerant、多尺度、不同分辨率 mask、生产颜色/GT/appearance、计划和调度消费
仍待实现。历史 `rgb_loss`、SH0/f64 worker 和旧计划/恢复保持原路径，不能将此
函数通过表述为生产默认训练策略已经替换。

## 固定参考与数值

固定 `9a24f09927944a795e7ba1bd8243a625bf419479`：
`src/shaders/per_pixel_losses.slang` 的 RGB L1 是三通道绝对差的均值，RGB L2
是平方差的三通道均值；这与早期 Rust `rgb_loss` 的通道求和有因子 3 差异。
新路径不复用该错误归约假设，也不重签旧计划来悄悄改变历史训练。

原生 BT.601 使用矩阵行 `[.299,.587,.114]`、`[-.14713,-.28886,.436]`、
`[.615,-.51499,-.10001]`，两个 RGB 各自转换后取差；Y 支持 L1/L2，U/V 各
支持 L2，不再除以 3。加权后对有效像素归约，分母 `max(mask_count,1)`。
同分辨率 bool mask 为 false 的像素不参与颜色监督，且梯度为零。
`saturation_threshold>0` 且两幅图的每个通道均严格大于阈值时也剔除；等于
阈值保留，非正值关闭。此布尔 gate 不反传导数，RGB 本身不做 [0,1] clamp。
L1 零差采用原生中心子梯度 0。

`RgbL2` 训练诊断先把每像素 RGB MSE clamp 到 `[0,1]`，再对 mask 求均值和
`-10 log10`；它不是正式 held-out 的未量化 float PSNR 指标。基础 loss map
保存加权 raw pixel loss，尚未按 image mask 分母归一化；这是 `LossFull` 的
基础贡献，不包含其它监督/SSIM/refinement conditioning，不能冒充完整评分图。

### 观察到的原生非有限边界

[原始 API observer](../../tools/native-rgb-loss-golden/README.md)的全 mask 样本
和全黑完全匹配样本显示 loss/PSNR 为 0，但所有 RGB adjoint 为 NaN。
`per_pixel_losses_reduce_bwd` 即使 PSNR upstream 为零仍经过 log10 的导数
`upstream/(MSE*ln(10))`；零 MSE 产生非有限值。Vulkan `ppl_reduce_fwd` 的
finite guard 丢弃非有限 scalar，所以显示 0 不能证明反向健康。实际 runtime
Metal reduce-bwd 也直接含 `v_losses[1]/(raw[1]/denom)`，与该机制一致。
SSIM 训练权重虽然为零，参考 API 仍执行其显示诊断 kernel；不据此声明本切片
实现了 SSIM 训练项。两次独立原生进程的全部 16 组 capture bits 一致。

fixture 按原 bits 保留 NaN；Rust 在这种输入报告 `SP-INP-003`、field
`native_rgb_loss`，不发布 NaN，也不以有限零梯度输出冒称逐数值等价。这是明确
可观察的失败报告边界，与原生继续传播 NaN 有差别，完整策略/失败语义门禁仍开放。
训练正常路径若落入该边界必须向 worker/application 传播错误；不能自行跳步或
提交 sampler。未来任何零误差处理改变都需单独原生证据/显式策略，不扩大本次范围。

## API、GPU 和 owner

- `NativeRgbLossInput` 借用已解析工作空间中的 fp32 render/target、可选同尺寸
  mask、六项权重和 saturation。权重有限非负、颜色有限；尺寸/长度/预算在分配
  前验证。它不是新的 `TrainConfig` 支持模式，不能静默忽略 SSIM/其它配置。
- `native_rgb_loss_cpu` 用 nalgebra f64 矩阵/向量计算独立数值参考，系数按原 f32
  输入提升；`native_rgb_loss_gpu` 用 WGSL f32 独立计算每像素 loss/MSE/mask/梯度。
  GPU 不接收 CPU 算出的 loss 或梯度。
- GPU 当前上传/读回 per-pixel record，host 以 f64 汇总有效数、loss/MSE 并归一化
  adjoints。这是有界阶段实现，**不是 S09 常驻 device-loss 闭环**，不据此声称
  完整训练耗时通过。后续 GPU reduction 需保留本 oracle/CPU/误差证据。
- train 拥有 `native-rgb-loss.wgsl`；gpu 只允许 family/version/layout
  `native-rgb-loss/1/1` 的 `pixels`，uniform 16 B，三 buffer 绑定不变。输入
  header 64 B + 每像素 32 B（render3/target3/mask/pad）；输出每像素 24 B
  （raw loss/MSE/valid/gradient3）。workgroup 64，尾线程有界，不需 float atomic。
- 输出为 renderer 已接受的 full pixel `PixelGradient`，alpha/depth/median 为零。
  实际初始化模型→GPU forward→本 loss→native backward 的接线测试验证 L1/L2
  改变完整模型 DC 梯度，inactive capacity 保持零；不依赖未合并 optimizer 候选。

## 资源、失败和验证

N=`width*height`，输入 I=`64+32N`，输出 O=`24N`；最大 N 同时受 u32 word
寻址、显式 pixel cap、设备 dispatch/binding/buffer 限制约束。retained R=
`N*(sizeof(PixelGradient)+4)+512`，GPU bound=`2I+2O+4096`；host peak=
`2I+2O+R+16384+2*WGSL.len()`。借用图像/模型/其它 live owner 由 caller 扣除；
GPU preflight 另加 context 当前 bytes。这是 owned payload / tracked buffer与
staging，不是 driver VRAM 或进程 RSS。保留数组的实际 Vec capacity 也检查。

取消在准入、每 256 像素、dispatch/submit 前和最终发布前检查；未返回部分结果。
已有 pending work 原样拒绝，operation 仅清理自己的未提交命令。accepted timeout
按 context owner 契约保留，显式 settle 回收后可重试。测试覆盖 pixel/host/GPU
预算、外部 live owner/pending、NaN/权重/尺寸、有限输入 f32 overflow、scope OOM、
submit failure、timeout/reap/retry、readback schema 和取消不发布。

16 组原始 Vulkan API 样本绑定完整 source archive / observer / build helper /
实际库、编译和 runtime shader 身份，其中 14 组 finite 对照 scalar/map/全部
adjoints 门限 `2e-6+2e-6*abs(ref)`；另两组验证原生 NaN 与 Rust 的明确失败。
126 项独立 CPU forward 有限差分使用实际 f32 正负扰动距离，最大误差
`1.531414e-14`，门限 `2e-5`。

2026-11-02 Apple M5 Max / Metal：focused **5/5**；641×479 / 307,039 pixels、
263,176 valid 的 pressure GPU+host-reduction debug 实测 `162.25 ms`，梯度与
CPU 最大绝对差 `9.14619e-13`；tracked peak `34,388,528 B <= 34,392,592 B`，
释放后为零，host bound `50,374,370 B`。这不是 release 或完整训练性能验收。
完整命令 `SPIRULA_REFERENCE_REPO=<pinned checkout> SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- verify` 同机 **8/8 通过，220.1 秒**，workspace
测试 **200.9 秒**；fixtures **85 files / 8 formats**，docs **75 features /
82 files / 488 links / 26 errors**，policy、reference baseline、fmt/check/test/
clippy/diff 通过。此门禁仅验证本基础 loss 分支，不包含 CPU29 失败的 optimizer
候选。除文档追加结果外没有扩大验证后的代码范围。

本地不可覆盖证据 ID：`2026-11-02/native-rgb-loss-20261102T084221`，98 文件 /
294,380,701 B 已逐项复核长度与 SHA-256；包含原始 source/backend/
MoltenVK/runtime-shader、observer/编译/样本、独立重复、候选源码与完整门禁。
manifest SHA-256：

```text
b03c6801812d04cabd8146f0bbe90fdcd737d1b6565e733c4e0afdc0a7f4a06f
```

源码快照早于本指针；附带 Cursor pow 诊断属于独立未验收 optimizer 工作，
不把它的建议或失败归入本 loss 切片的已通过范围。
