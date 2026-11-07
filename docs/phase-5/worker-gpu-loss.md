# P5-F02 / S06：默认 worker 的 GPU 损失执行

P5-F02 保持当前。schema-5/6 计划下，`GpuTrainingStep` 的默认
`LossOptions` 现在执行 GPU forward → GPU RGB/YUV/SSIM/多尺度 loss → GPU
raster/parameter VJP → host Adam。CLI 与 application 的既有默认训练入口
通过同一 step 获得此行为，没有新增入口、配置项或运行时依赖。

## 参考与执行契约

复用已对照参考 pin `9a24f09927944a795e7ba1bd8243a625bf419479` 的
[默认组合](native-default-loss.md)、[SSIM](native-ssim.md)与
[多尺度金字塔/fold](native-multiscale.md)。权重来自已签名的
`TrainPlan.config`；实际帧尺寸决定有效层数。默认 L1+.2 BT、plain SSIM、
RGB/YUV 单项与多尺度使用既有 WGSL kernel，失败直接返回 typed error，
不静默回落 CPU。

`configured_image_loss` 继续共享 shape、权重解析、f64→f32 转换和 host
预算检查。GPU 分支在 staging 分配前预检 `current_bytes + graph_peak`，
传给 native graph 的 device 预算是包含 caller-live buffers 的总预算，
避免把“剩余预算”再次扣减。CPU reference 使用同一转换和 CPU composition。
显式非默认 `LossOptions` 仍保留 f64 L2/alpha/depth 诊断路径。

这仍是 staged 执行：forward image 读回 host，转换后再上传 loss；loss
梯度读回后重新上传 VJP；参数、moments 与 Adam 更新留在 host。沿用
[多尺度传输成本](native-multiscale.md#分阶段传输成本)，本切片不构成 S09
设备常驻、全量参考优化器或正式训练速度门禁。raw score map 仍未在此历史
worker 中接到 refinement。

## 预算、版本与恢复

新计划 schema 6 / `existing-sh0-gpu-loss-native-init-v4`（及历史 schema 5 /
`existing-sh0-gpu-loss-snapshot-v3`）的 device 峰值取 forward、loss 和
backward 峰值的最大值；这些调用完成 submission 后只保留 host 状态，因此
不相加。loss 的上界复用 RGB/SSIM 和 multiscale owner；单 buffer 上界包含
RGB 输入/输出、SSIM workspace/output/scratch 与 uniform。高分辨率 RGB/SSIM
缓冲覆盖更粗层及 pyramid/fold 的单个缓冲。max-buffer limit 与总 device
budget 分开准入，实际 owner 仍检查 storage binding/dispatch 限制。schema 6
另独立签名 native 初始化峰值/retained，不改写本默认 worker 的 step host 峰值。

执行语义按 schema 区分：

| Schema | Loss 执行 | 说明 |
|---|---|---|
| 1–4 | **CPU loss** | 保留各自历史 host/snapshot 估计与 ledger；`configured-v4` 归档 schema 4 |
| 5 | **GPU loss** | `existing-sh0-gpu-loss-snapshot-v3`；真实 writer 归档于 `gpu-loss-v5` |
| 6（当前） | **GPU loss** + 签名 `native_init` | step 计费与 schema 5 同路径；另签 native 初始化峰值/retained，不改写本默认 worker 的 step host 峰值 |

schema 1–5 均沿用历史读取路径与原 digest。加载历史 schema 1–4 计划时，即使
调用方使用 `GpuTrainingStep` 也不会改走 GPU loss；schema 5/6 计划则按上表走
GPU loss。显式 `re_admit` 创建新摘要，不重新绑定旧 checkpoint。

schema 5/6 的 ledger 更新已消费的 loss 字段和基础学习率/LR horizon 的实际
consumer；其余字段仍按原有状态登记，不把 admission 当作完整训练支持。
详见[计划兼容](train-plan-compatibility.md)。

## 失败与证据

loss 成功前只存在前向及损失临时状态。参数、Adam、worker sampler、最新
进度和 committed step 在整个 batch 成功后才推进。单尺度和三尺度均从已
成功提交一步的状态出发，在成功 GPU forward 后的真实 loss 边界测试取消、
OOM、submit failure 与 timeout。另覆盖双帧 batch 的第二帧 loss 失败：第一帧
已完成 VJP，仍不发布部分参数/moments 或前移采样游标。失败状态不变，timeout 等待 retained
submission 完成后可从同一步重试。注入字段只存在于 `cfg(test)`。

针对本接线的验收：

- 17×9 图像：RGB-only、plain SSIM、BT SSIM、三尺度 CPU/GPU scalar 与逐像素
  VJP 在固定绝对 `2e-5` 门内；沿用原生 kernel 的独立 golden 门槛。
- caller 保留 64 B buffer：graph 总预算少 1 B 在 staging/GPU 分配前拒绝，
  peak 不增长；精确预算执行成功，结束只保留 caller 的 64 B，释放后归零。
- 实际 worker 两步：默认、SSIM-off、三尺度的 loss/参数/moments 可区分；
  L1/L2 两步对照继续通过。
- schema 4 worker 保留旧 CPU-loss：相同 renderer 的新 worker 创建额外 loss
  pipelines，device peak 增长，结束后无 live allocation。
- 归档 schema 1/2/3/4 的原始文本、摘要、moments、采样游标、worker continuation
  和新设备重新准入均有回归；新计划拒绝旧的较小 device scratch 预算。

macOS / Apple M5 Max / Metal：65-source、17×9 实际更新的 host 准入
258,019 B、device 准入 81,208 B、最大 buffer 19,584 B；tracked GPU peak
52,760 B，结束 current 0 B。新 device 峰值高于旧的 render-only 准入，因此
必须通过新版本显式准入。归档 writer 的 26/26 文件重新生成后逐字节一致。
本候选在 macOS / Apple M5 Max / Metal 上运行
`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`，
**8/8 通过（281.6 秒）**：110 fixtures、75 features、109 docs、691 links，
包括 workspace fmt/check/test/clippy。P5-F02 及 S09 常驻仍未完成。
