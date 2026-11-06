# S06：默认 L1 + blur-tolerant SSIM（受限切片）

P5-F02 保持当前。本切片把 `NativeModelOwnerStep` 从硬编码 `rgb_l2=1` /
`saturation=-1` / 无 SSIM，改为消费与 pinned
`TrainerCore.cpp::build_loss_weights` 一致的默认系数：RGB L1→0.8、
`ssim_lambda=0.2`、`perceptual_loss=ssim_blur_tolerant`、
`kSsimBlurTolerance=1.5`。有效层数 >1 时走
[原生多尺度](native-multiscale.md)；SCIELAB/FLIP、量化/fused owner、常驻
device-loss 仍明确拒绝。历史 schema 继续保留 CPU-loss 执行；新 schema-5 的 SH0 worker 已接入
[staged GPU loss](worker-gpu-loss.md)。

## 权重解析

`resolve_native_default_loss_weights`：

- 六项 RGB/YUV：`max(0, ·)`，按总和归一化后乘 `(1 - ssim_lambda)`；总和为 0 则基座为 0。
- `w_ssim = ssim_lambda`；`blur_tolerance = 1.5` 当 perceptual 为 blur-tolerant
  （**与 λ 无关**，`PerPixelLoss.cpp:1250`），plain 为 0。λ=0 时训练 SSIM 梯度为 0，
  但 BT raw map 仍用 BT blur。
- 配置 `num_loss_scales` 允许 `0..=3`（API `1..=4`）；支持 `ssim` 与 `ssim_blur_tolerant`；其余
  感知模式按当前组合入口契约拒绝。
- fingerprint 交叉校验 admitted config（含 `loss_scale_min_pixels`）；变更则拒绝执行。
- `EngineLoss.cpp::engine_resolve_num_loss_scales` 会按实际帧尺寸覆盖显式尺度数。
  正阈值下，最短边低于阈值是 1 层，达到阈值时实际源码是
  `min(floor(log2(min_dim / threshold)) + 2, 4)`；头文件的 `+1` 注释与实现不符。
  默认阈值 1920，因此小 fixture 仍为单尺度；大图/显式多尺度进入
  [native-multiscale](native-multiscale.md)。
- 公开 CPU/GPU 组合入口在分配前检查有限、非负系数、lambda 范围及有效尺度；
  不会因为 `lambda > 0` 为假而跳过 NaN、负数或不支持的尺度。

## 组合与预算

`native_default_loss_{cpu,gpu}`：RGB/YUV 项 + 可选 blur-tolerant SSIM，标量/map/
`PixelGradient` 相加；不二次缩放归一化 map。零权重项不参与。exact/black 在
纯 RGB 零 MSE 路径上的 NaN 仍是 RGB 旁证，不归因于 SSIM 原语。

调用 SSIM 前从 host 预算扣除 RGB `retained_host_bytes`，并预检 SSIM
host/GPU peak。合并后按实际 `capacity` 重算 retained；发布前扫描梯度/map
有限性并在有界循环处检查 cancel。BT GPU 路径不回落 plain SSIM，也不在
CPU 上算 blur 再上传。

## Owner

`NativeModelOwnerStep` 在构造时解析权重，并把 **admitted `plan.config`**
经 `LoadedTrainConfig` 解析后的有效系数与 supplied `TrainConfig` 做
fingerprint 比对；不一致 → `IntegrityMismatch`（在任何 model/lifecycle
初始化之前）。步进中再次核对 fingerprint；生产路径**没有**可跳过该比对的
公开钩子。2+ 真实 GPU 步进与 CPU(device-bias) 对照；default vs 旧 L2 /
SSIM-off（匹配 plan+config）的参数/moment 更新差异见 integration 测试；
plain blur0 仅在 `cfg(test)` 单元模块内部行使。失败/取消的 loss 不推进
sampler/model/lifecycle/trace。
内部测试在成功 forward 后的实际 loss 调用处注入非法 lambda 和取消；从已有一次
成功更新的 owner 出发，完整模型、moments/ages/visits/scores、sampler 和已提交
trace 不变，随后重试只提交一次。注入点仅编译进 `cfg(test)`。

## 验证（focused）

独立 target `/private/tmp/spirula-native-default-loss-target`：

- `cargo test -p spirula-train --test native_default_loss --test native_ssim_bt`
- `cargo test -p spirula-train --test native_model_owner_step`
- observer：`tools/native-ssim-bt-golden/` → `fixtures/train-optim/native-ssim-bt.json`
  （checked-in composition；tol 含 3.0 / skinny / cross-tile）
- BT FD 绝对门 `2e-5`（eps=`1e-3`，**实际 f32 delta**，含 mask 分支）
- 641×479 实测 peak/time/release；宽行 delayed cancel（每 256 像素 x 循环）
- BT budget/cancel/OOM/submit/timeout→settle→retry
- Oracle：专用 root `/private/tmp/spirula-native-ssim-bt-oracle`（不改共享 optim-recapture）

独立审查补齐后的 focused：train lib 31/31、组合 4/4、owner 9/9、BT 8/8，
均在 `SPIRULA_REQUIRE_RENDER_GPU=1` 下执行。FD 最大误差：无 mask
`1.72812e-5`，有 mask `1.45392e-5`。641×479 masked 实测 CPU 11172 ms、
GPU 213.9 ms（debug 诊断，不是训练性能门），GPU peak 103165232 B，
上界 152295440 B，返回后 tracked current 0 B。

独立原版 26 cases × 5 blur tolerances 的 130 CPU / 130 Metal 输出在固定绝对
`2e-5` 门下通过：CPU scalar/gradient/map 最大误差为
`2.896e-7 / 9.127e-8 / 8.941e-6`，GPU 为
`2.625e-7 / 1.788e-7 / 9.477e-6`。公开配置错配、自动多尺度及四类非法组合参数
均有修复前后独立复现。40 万像素单行的延迟取消从约 1320 ms 降至不足 1 ms；
源码每 256 像素检查，测量值不作为易抖动的时间断言。

fixture 同时保存直接编译完整原版 `EngineLoss.cpp` 后调用的 135 组尺度边界；
observer、编译参数、object/binary/source 哈希均可核对，无提取改写的 C++ 公式。
自有参考构建目录完成 fresh build 后又执行独立 reuse 重采集，实际 runtime SPIR-V
与该构建模块匹配。

2026-11-03，在整合会话完整性修复 `86c8457` 后执行：

```sh
SPIRULA_REFERENCE_REPO=<pinned-reference-checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

Apple M5 Max / Metal，完整门禁 **8/8，262.7 s**；workspace tests 完整结束
（243.5 s），reference baseline、fmt/check/clippy/diff 全部通过。
fixtures 89 files / 8 formats；docs 75 features / 95 files / 595 links /
26 error codes。随后只补验证记录和证据指针，重新检查 docs/fixtures/diff。
不宣称完整质量/耗时达标；多尺度、完整评分图、appearance、量化和常驻训练仍开放。

最终证据归档 `2026-11-03/native-default-loss-20261103T112259`（benchmark-results
根目录下）：101 files / 447412570 B，manifest SHA-256
`bf056fedd91c80bd42c2b993e04531d21c56fc0c60cc4905a6fb380c3277b5a6`。
包含原版构建/源码归档、链接对象/库/观察器、实际 SPIR-V/Metal、候选源码、
独立原版尺度探针、数值/取消/配置反例与修复前后日志及完整门禁日志。
原版完整构建压缩在 `original-native-build.tar.gz`；manifest 可逐项复核。

后续[多尺度行为文档门禁](native-multiscale-evidence.md)在相同 Rust 算法代码上
完整通过 required-GPU verify 8/8（281.2 s），并显式绑定当前 worktree 的
fixtures 目录，90 项 manifest 校验全部成功。先前 89 项记录不单独作为新增
fixture 的验证证据；共享编译缓存中的 `CARGO_MANIFEST_DIR` 路径可能指向旧
worktree，后续验证需显式绑定 fixtures 并确认实际检查目录。
