# S07.2：受限 raw score-map

P5-F02 保持当前。本切片接通 plain / blur-tolerant SSIM 的
`{none, loss_full, ssim_full, ssim_cs, ssim_structure, auto→cs}`，由
`NativeModelOwnerStep` 只读发布提交后的 raw score。默认 power=2 的 conditioning、
SCIELAB/FLIP、edge/NMS、densify 消费、常驻归约及默认 worker 切换仍未完成。

## 参考与契约

参考固定为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
离线 observer 按原版编译参数包含未修改的 `PerPixelLoss.cpp`，调用原版 API；
原版源码、backend、运行时 SPIR-V 和 observer 有摘要及构建关联。
C++ 只用于离线取证，不是 Rust 运行时依赖。

- `PerPixelLoss.cpp:985`：SSIM map 权重为 `(LossFull || λ>0) ? λ : 1`。
- `PerPixelLoss.cpp:1250`：BT 在 λ=0 时仍使用 `1.5/2^scale` 模糊。
- 训练梯度使用 full LCS；map mode 只决定 raw score，不改变训练 VJP。
  诊断 `loss_map` 保留 RGB + λ 加权的 full LCS。
- 一次 SSIM 同时输出选定 map 和 full LCS，GPU 输出每像素 7 个 f32。
  GPU map 经实际 WGSL 产生，不在 GPU 入口调用 CPU 代替。
- 每层 raw map 按原版 `1/N` 上采样折叠。禁止折叠后重算全分辨率 map。
- `none` 不发布 raw buffer；`auto` 对当前 SSIM 家族显式解析为 CS。
- 仅成功 commit 发布新 map；预算失败、取消、OOM 保留旧 map、模型、
  lifecycle 和 sampler cursor。旧 map 的实际 capacity 在下一步预算中仍计入。
- raw score 的 mode/perceptual/weight/enabled 在执行前联合校验并绑定到 fingerprint；
  伪造身份或非有限权重在零 GPU 分配时拒绝。

## 数值计算与独立审查

Plain moments 按 `fused_ssim.slang:243–304` 水平对称 pair 后中心、再垂直同序；
BT moments 按 `:1360–1399` 水平 `-5..5`、再垂直同序。两者 coverage 都使用
原版 `ssim_mask_cov:162–184`。CPU `mul_add` / WGSL `fma` 显式记录固定原版
Metal 执行中的收缩点，避免低方差 structure 对微小方差差异的放大。
WGSL 模糊归一化的 reciprocal 使用一次 Newton residual 修正，恢复原版精度。
这是当前 Apple M5 Max / Metal 数值证据，不宣称所有后端逐 bit 相同。

审查曾发现 dual-map 覆盖了仍在反传使用的 scratch slot31 blur norm，使最大
梯度误差达到 0.250256；修复保留 slot31，并由已有 SSIM scalar 导出 full map。
随后交付版本仍有 CPU 97 / GPU 101 组超出固定门槛，未被接受。
通过原版实际中间缓冲定位运算顺序后修复，始终保持绝对误差门槛 `2e-5`。
没有拟合 expected tensor、输入特判、修改原版或放宽容差。

独立冻结矩阵共 4,000 组：plain/BT × λ{0,.2} × 五种形状（含 17×13 内窗）
× 五种 mask × 四层数 × 两种 saturation × 五种 map。

| 最新交付 worktree 实测 | 有限结果通过 | 原版非有限梯度的类型拒绝 | 超门槛 | 最大 map 误差 | 最大梯度误差 |
|---|---:|---:|---:|---:|---:|
| CPU | 3,540 | 460 | 0 | 1.248718e-5 | 7.541476e-8 |
| Metal WGSL | 3,540 | 460 | 0 | 6.437302e-6 | 1.940990e-7 |

独立原版 readback 另覆盖 10 组 17×13 输入；修复后 CPU/GPU 的 blurred、norm
及九组适用 coverage 全部逐 bit 匹配。该结果只描述这些中间样本。

## 资源与失败

单层在首个 RGB 分配前计算 RGB retained + SSIM peak + 双 map 的 host 界，
以及 caller current + max(RGB,SSIM) 的 GPU 界，受调用预算和 context limit 共同限制。
多层仍使用既有全图 preflight；map 双输出和折叠的驻留量加入阶段资源界。
四组预算反例修复前各额外分配 1,616 B 后才拒绝；修复后 allocated/peak 均零增量，
调用者已有的 64 B buffer 保持有效。owner 第二、第三步的旧 score 实际 capacity、
预算不足、取消、重试与发布回滚有真实 GPU 回归。

本实现沿用分阶段上传/读回，不代表 GPU 常驻训练或最终 wall time 验收。
原版部分全损失输入产生非有限 RGB 梯度时返回 `ValueOutOfRange`，不发布部分 map。

## 实现与验证

- owner：`spirula-train`，枚举/解析在 `native_score_map.rs`，loss 组合在
  `native_default_loss.rs` / `native_multiscale.rs`；GPU 调度仍限于既有窄接口。
- checked-in `native-score-map.json`：304 组，测试逐一检查全部 map 模式，
  包含 17×13 低方差 masked/saturated structure 回归；另保留 plain moment fixture。
- 相邻 RGB/SSIM/BT/multiscale/owner 测试验证旧梯度、预算、取消、submit、OOM、
  timeout→settle→retry 和压力路径。无关的旧 fixture 保留。
- 2026-11-03，Apple M5 Max / Metal：`SPIRULA_REQUIRE_RENDER_GPU=1`，
  指定当前 fixtures 与固定 reference，`cargo run -p spirula-xtask -- verify`
  **8/8（261.3 s）**，workspace tests **241.8 s**；fixtures **97 / 8 formats**，
  docs **75 features / 98 files / 613 links / 26 error codes**；reference、policy、
  fmt、check、test、clippy、diff 全部通过。
- 完整证据包 ID：`2026-11-03/native-score-map-20261103T144339`，含原版源码 archive、
  observer/backend/运行时 shader、独立矩阵、中间缓冲、修复前失败、最终源码与门禁日志；
  文件内容由包内 `manifest.json` 核对。不是最终质量/耗时 benchmark。

最终同数据集 held-out PSNR 和完整训练耗时目标仍未证明。
