# S04/S08：受限原生步调度 → FP32 更新

[同尺寸 split-batch](native-split-batch.md)新增带实际图数的独立 lifecycle resolver；本页旧 scalar/lifecycle API 的 split 拒绝行为保留。
P5-F02 保持当前（75 IDs）。本切片把**有效 TrainConfig 优化器字段**、实际模型的
工作颜色和存储 SH 容量、有限正 `train_frame_scale` 与从 0 起的 logical step，解析为
`NativeFp32UpdateConfig` 与 active SH，并在真实 GPU
forward(activeSH)→基础 RGB loss→backward→**已解析** update 路径上消费。它不是
完整 TrainConfig 准入、不是 sampler/progressive/worker/lifecycle，也不静默接纳
默认量化 / fused / per-splat birth。

## 原始对照

固定 `9a24f09927944a795e7ba1bd8243a625bf419479`。离线工具
[native-step-schedule-golden](../../tools/native-step-schedule-golden/README.md)
用 exact `compile_commands` + `-ffunction-sections/-fdata-sections` 编译归档
`TrainerCore.cpp`，`-dead_strip` 链接后直接调用
`spirula::build_step_config` / `scheduled_lr`（无参考源码改写、无算法抽取）。
源 includes/macros/prefix remap 到工具自己的完整 pin 归档；实际编译依赖文件
记录源树/生成头/SDK 的哈希，另记录 effective argv 和只读 compile database /
CMake cache 哈希。独立审查修复了初稿 include 仍读取旧归档的问题。
active-SH 的 uncapped 除法是参考 launch 规则的源公式旁证，非 build_step_config
返回字段；优化器数值直接来自实际函数返回值。

规则（与源一致）：

- `scheduled_lr`：仅当初末值均非零时做指数插值；可选 warmup 取
  `min(exp, lr * linear_ramp)`；`step/max(horizon,1)` 上截到 1。
- LR horizon = `max_steps.value_or(num_iterations)`；`num_iterations` 仍是 run 长度。
- means LR 仅在 `!use_scale_agnostic_mean` 时乘 `frame_scale`；scales 可有 final；
  其余 geometry/color LR 常量调度。
- `reg_t` 用 `num_iterations`；`(max(p,0)+1)*(1-reg_t)^max(p,0)`；opacity×decay；
  scale×decay/`frame_scale`。
- `eps_tr = 1e-6 * 0.01^(step/max(horizon,1))`（不截到 1）。
- color trust/linear 来自模型工作色线性，不臆造。
- 引擎 scalar Adam 使用 `logical_step+1`；无 lifecycle 时稳定拒绝 per-splat birth。
- `active_sh = min(stored, step/max(warmup_every,1))`；不改存储色容量。

## 运行时边界

- `resolve_native_step_schedule`：纯数学对照（含默认量化/fused/per-splat 标志）。
- `resolve_admitted_native_fp32_update(config, model, frame_scale, step, cancel)`：
  从实际模型读取颜色线性标记/SH，不接受调用方另传身份；仅接纳 `primitive=3dgs`、
  `quantization_level==0`、非 fused、非 per-splat、非 split_batch，并复用 kernel
  数值准入。纯数学结果不能单独绕过模型边界申请执行。
- `resolve_admitted_native_fp32_update_with_lifecycle`：在真实
  [`NativeFp32StepLifecycle`](native-step-counters.md) owner 上准入 per-splat；
  不能用诊断 kernel-ready ages 冒充。
- i32 域：`logical_step∈[0,MAX)`，`num_iterations`/`max_steps` 正且非 MAX；
  `train_frame_scale` 有限且 >0；存储 SH 限制 0–4。
- 生产默认 worker 仍走历史路径，直到单独预算的完整 lifecycle 门禁。

## 仍开放

sampler、progressive 分辨率、densify 调度、常驻设备、完整 TrainPlan/worker、
最终 PSNR/耗时。per-splat 事务计数见 [native-step-counters.md](native-step-counters.md)。

## 验证（focused）

2026-11-02 Apple Metal；私有
`CARGO_TARGET_DIR=/private/tmp/spirula-native-step-schedule-target`：

- `cargo fmt -p spirula-train -- --check`
- `cargo clippy -p spirula-train --all-targets -- -D warnings`
- 独立审查后的最终 focused 检查：**4/4**。
  - 原始 `build_step_config`/`scheduled_lr` 对照含 horizon/warmup/SAM/reg/eps；
    final fixture 扩为 27 组，包含零初值、warmup/horizon 精确边界及有效字段覆盖。
    源输出比较限制同号、同零/非零且 ≤4 f32 ULP；初稿 2e-5 绝对门禁会放过
    eps_tr 被错误清零，已保留该反例。
  - 畸形/取消/i32 域；默认量化/per-splat 解析但拒绝准入
  - 真实 2 步 GPU ×4 组：完整调度与冻结 means LR / SH / 正则衰减对照，
    均从同一初始化重新执行；分别改变实际 means / 高阶色系数 / opacity、scales，
    每步回收 GPU 资源。

最新基线 `4a1bb76` 包含已验收 SSIM；本分支执行
`SPIRULA_REFERENCE_REPO=<pinned-reference> SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- verify`：**8/8，208.5s**，workspace tests 195.0s。
fixtures 88 / 8 formats，docs 75 features / 85 files / 514 links / 26 error codes；
reference baseline、fmt/check/test/clippy/diff 全部通过。

外部证据归档 `2026-11-02/native-step-schedule-20261102T095434`：115 files，
48026161 B；manifest SHA-256
`cc634ec21a1240a329374053b132632b782441545877d7c04d09f2039b5a6e26`。
包含原始源树归档、实际对象/二进制/依赖文件与依赖内容、编译数据库/CMake cache、
fixture、候选源码快照、修正前代码、独立准入反例及 focused/full 日志。
fixture SHA-256 `f00e17b093b93f3641e64648e78483fb3b7a7e8998900616beca7ab22046fb75`。
初稿 3/3 被独立审查退回；非法 primitive、调用方颜色/SH 身份、旧归档 include
和过宽绝对误差比较均已修复，保留原始失败证据。
