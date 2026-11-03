# S06：原生 one-scale SSIM（plain + blur-tolerant）

P5-F02 保持当前。本切片为新 f32 模型提供**原始单尺度** SSIM 的 CPU
数值参考、真实 GPU objective/VJP、raw map，以及 initialized model → GPU
render → SSIM → native backward 接线。`blur_tolerance==0` 为 plain 路径；
`>0` 为 blur-tolerant（软最大 unblurred/blurred render vs sharp target）。
多尺度、CS/structure-only map、SCIELAB/FLIP、常驻 device-loss 仍开放。
默认 L1+.2 消费见 [native-default-loss.md](native-default-loss.md)。
历史 worker / SH0 路径保持不变。

## 固定参考与数值

固定 `9a24f09927944a795e7ba1bd8243a625bf419479`：
`fused_ssim.slang` / `FusedSSIM.cu` 与 Vulkan `fused_ssim_inplace_vk` 路径。

- 11×11 可分高斯，系数与原生 `kGauss` 一致；图像外零填充。
- `C1=(0.01)²`、`C2=(0.03)²`；full LCS：`(C·D)/(A·B)`。
- 同分辨率 bool mask：false 像素在窗口和中作 0，中心被遮时 scalar 计 1、梯度 0。
- `saturation_threshold>0` 且两图每通道均**严格大于**阈值时等同 mask；等于阈值保留。
- 有 mask/saturation 时用窗口覆盖率归一化 moments（`max(cov,1e-6)`）；无遮罩时
  不做覆盖率除法；CPU/GPU 与原生按下述容差核验。
- 训练目标 `value = loss_weight * (1 - mean_ssim)`；梯度对应原生
  `dL_dmap = -loss_weight`。
- raw map：`map_weight * (1 - per-pixel mean-channel SSIM)`；遮罩中心按 SSIM=1。
- `blur_tolerance>0`：半径 `min(6, ceil(3·tol))`，仅 blur render；归一化 mask
  质量；soft-max `kBtTemp=50`；Bᵀ 伴随。fixture
  `native-ssim-bt.json` 覆盖 tol∈{0,0.5,0.75,1.5,3.0}（含 1×97/97×1/
  49×25）。
- **不支持**：多尺度、CS/structure map mode、SCIELAB/FLIP。
- plain：moments→gather；BT：blur_h/v→embed→moments→gather(+blur)→blur_adj；
  均为 O(N·window)，不是 O(N·window²)。

### 契约边界（isolated vs composition）

官方 oracle 分两个 scope：

1. **isolated**（主契约）：直接调用归档 `PerPixelLoss.cpp` 中匿名命名空间的
   `fused_ssim_inplace_vk`。exact-match、全黑、全 mask、以及 near-match
   （显示 SSIM≈1 但有限梯度）全部有限；Rust 只拒绝**实际非有限**输出。
   不以 `mean_ssim ≥ 1−ε` 推断失败。
2. **full_composition**（旁证）：`compute_multi_scale_per_pixel_losses` 且 RGB
   权重为零。exact/black/all-mask 上的 NaN 来自 RGB 零 MSE 导数路径，**不是**
   SSIM 原语失败。

## API、GPU 和 owner

- 独立 `NativeSsimInput` / `native_ssim_cpu` / `native_ssim_gpu`；**不**扩展
  `NativeRgbLossInput` 去宣称未实现的监督项。
- 不是新的 `TrainConfig` 准入；不能静默把 `ssim_lambda` 接到此 API。
- train 拥有 `native-ssim.wgsl` 与 `native-ssim-bt.wgsl`；gpu 允许
  `native-ssim/1/1` 的 `moments|gather`（uniform 16 B）以及
  `native-ssim-bt/1/1` 的 multipass（uniform 64 B），三 buffer ABI。
- plain：输入 header 64 B + 每像素 32 B，scratch 20×f32；BT：每像素 12 u32
  workspace，scratch 32×f32；输出每像素 24 B。
- CPU 导数 scratch 为 **N** 个元素的三张图（非 padded `(w+10)(h+10)`）。
- GPU 阶段上传/读回后 host 归约；**不是 S09 常驻闭环**。

## 资源与失败

N=`width*height`；I=`64+32N`，O=`24N`，CPU scratch=`12N`，GPU scratch=`80N`；
retained=`N*(sizeof(PixelGradient)+4)+512`。host peak 含输入副本、输出、scratch、
shader 文本与 staging。GPU 入口要求未提交队列为空（外部 pending 拒绝并保留
计数）；host/GPU 预算、取消、scope OOM、submit failure、timeout→settle→retry
与 RGB loss 同契约。畸形 weight/mask 长度与非有限颜色在 validate 拒绝。

## 验证（focused）

2026-11-02 Apple M5 Max / Metal，独立target的focused检查：

- `cargo fmt -p spirula-train -p spirula-gpu -- --check`
- `cargo clippy -p spirula-train -p spirula-gpu --all-targets -- -D warnings`
- `cargo test -p spirula-train --test native_ssim`：**6/6**
  - 18 isolated 原始样本（含 exact/black/all-mask/near-match）CPU/GPU 有限对照
  - composition exact/black/all-mask NaN 旁证；near-match 显示 SSIM=1 且有限
  - CPU FD max err ≈ `1.7e-5`
  - 1×10000 N-scratch host 预算 + cancel
  - 161×119 masked pressure（CPU≈500ms，GPU≈30ms，peak 释放）
  - pending/host-budget/malformed/overflow/cancel-before-submit/OOM/submit/timeout
  - initialized model → GPU SSIM → native backward

独立审查后的基线为 `b366353`；共享helper与observer身份变化后，18组isolated
及18组composition重新实际采集，capture逐bit相同，仅更新provenance。修正
20-word scratch的u32寻址上限，有限性扫描/最终发布前补取消检查。最终完整
required-GPU门禁在本分支执行：`SPIRULA_REFERENCE_REPO=<pinned-reference>
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`，**8/8，237.9s**，
workspace tests 218.6s；fixtures 88 / 8 formats，docs 75 features / 84 files /
506 links / 26 error codes，reference baseline、fmt/check/test/clippy/diff 全部通过。

外部不可变证据归档 `2026-11-02/native-ssim-20261102T093630`：1174 files，
771622870 B；manifest SHA-256
`2ec3d524a8fa250d8583841ab1eafc63673af0f7996bc313798b4c0f49c1b91f`。
包含原生二进制/对象、归档源树、后端库/编译命令、实际运行 SPIR-V/Metal、
fixture、候选源码快照、独立反例与 focused/full 日志。fixture SHA-256
`a55467ea73967a7525e38520691bea9ffa27d3ea9f369434d89cac0b83452669`。

独立审查先重现并修复错误的SSIM近1拒绝谓词、混淆RGB零MSE与孤立SSIM、长窄图
预算和重复窗口计算；两份原生API观察保留该区别，不把修复前4项通过当作验收。
