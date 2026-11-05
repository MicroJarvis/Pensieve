# S07：训练步内绑定 raw raster 评分

P5-F02 保持当前。本切片把已验收的 raw map 与 raster 归约接入 opt-in
`NativeModelOwnerStep` 的真实 CPU/GPU 步。它只发布**未 conditioning 的诊断评分**；
不依赖未验收的 conditioning worktree，不完成 S07、S12 或默认训练策略。

## 参考与差异

固定源码 `9a24f09927944a795e7ba1bd8243a625bf419479`：

- `TrainerCore.cpp:500–504,578–579`：普通模式使用 max/sum/avg；learned-score
  强制 Avg。Rust 采用同一 selector；不因 selector 已实现而声称 learned ratio 已实现。
- `EngineLoss.cpp:907–921`：当前 forward/loss 的 map 进入当前 raster backward。
  不能把另一步或同尺寸另一相机的 map/state 拼在一起。
- `EngineTrainStep.cpp:361–376`：没有 map 时不累计；Max → f32 max；Sum/Avg →
  f32 add；Avg 折叠 **planar** num/den，整批后再除。同尺寸 split-batch owner
  现对 LossFull 走同一 DeviceF32 折叠并事务发布；仍不声称 fused/异尺寸/
  resident 或 conditioned 等价。`CpuRasterScore::accumulate_device_f32_frame` /
  `finalize_avg_f32` 是带校验/取消/失败不改写输出的 **staged/nonresident**
  车道 helper，不是带 model/step/ID 的聚合器。
- 归约本身沿用[原版 API golden](native-raster-score.md)：alpha cutoff 1/255、
  原版 8×8 f32 partials，CPU/GPU 对原版 abs≤2e-5。NativeRenderer 的 CPU
  score wrapper 现在显式选择 DeviceF32；底层 ReferenceF64 诊断接口保留。

参考会先做 clip/normalize/power 或 learned fit；本切片仍取
`NativeDefaultLossOutput::raw_score_map`。默认 power=2 **未应用**，结果不得传作
完整生产 densify 分数。最终 PSNR/全训练耗时要求不变。

## 生命周期与入口

`execute_cpu/execute_gpu` 在当前模型的 forward/loss 完成后、update 前，使用仍
存活的同一 `NativeRenderRequest` 和 `NativeForwardState` 生成评分。请求摘要验证
由 NativeRenderer 负责；调用者没有提供外部模型/帧/状态的入口。

只读 `published_raw_raster_score()` 返回不可由外部构造的 `NativeRawRasterScore`：

- 全 capacity 的 f32 scores；inactive 行为正零。
- Max/Sum/Avg、source model digest、零起始 source logical step、ordered
  `frame_indices`（首张兼容 `frame_index`）、可选 `map_source_frame`、active SH。
- source model 明确是**更新前**模型；成功返回时 owner.model 已是更新后模型。
  dataset/plan identity 继续由唯一 owner 绑定，不创建第二个 session 状态机。
  split-batch 在 update 前暂存折叠结果与 digest；epoch 耗尽时的 score 预算失败
  不得推进 sampler。
- 多图发布的 per-splat `scores()` 是全消费帧的 Max/Sum/Avg 折叠；单张二维 raw
  pixel map 不代表整批，只保留最后一张 map 且用 `map_source_frame()` 指明来源。
  评分 host fold 是 staged/nonresident；GPU 每帧 raster 统计仍真实执行并计入各自
  renderer 预算，但没有声称整批 lanes 留在 GPU。

评分先暂存。只有 lifecycle update 成功、sampler/trace commit 发布时才替换旧值。
每次成功都替换，包括 enabled→enabled；没有 raw map 时清除旧评分和 mode。
失败或取消保留模型、ages、sampler、旧 raw map 和旧 raster 分数。接受后超时
保留 GPU submit 的既有 pending 语义，settle 后才重试；不双消费帧或加龄。

历史 `consume_published_raw_raster_score_{cpu,gpu}` 和
`consume_diagnostic_raster_score_cpu` 保留签名、标记 deprecated，并返回 typed
UnimplementedOption，阻止未绑定状态覆盖 owner 的正式发布。仓库没有生产调用者。
独立诊断仍可直接使用 Cpu/GpuRasterScore；不会改变 owner。旧 fixture/reader 不变。

## 预算和失败

旧 raw map 和旧 raster vector 的实际 capacity 都计入 `retained_step_owner_bytes`，
并在下一步启动 GPU 工作前扣减。先前只计 raw map，漏掉 derived scores。

评分阶段从剩余预算扣除 saved forward、RGB/GT、loss 实际 retention；再预留
`capacity*4` 作为新发布 vector 的上界，余量传入 renderer 的 score preflight。
renderer 的全阶段保守 bounds 仍适用，不把重复保守扣减当作实际内存。
输出 decode 与新 vector 可以同时存活，预留覆盖这次重叠；decode 释放后只保留
新 vector。backward 和 update 的余量继续扣除新评分，旧评分在事务期间仍存活。

新 vector 使用 checked byte 运算、fallible reserve，并核对实际 capacity。
f64 诊断结果转 f32 时显式拒绝溢出，不发布 Infinity。转换每 256 行和发布前
检查取消。既有 renderer 验证/预算/取消边界继续适用；不宣称所有底层验证循环
都已有固定时延上界。payload 账本不包含 inline owner 元数据、allocator/驱动私有
内存、OS RSS 或借用数据。

## 验证记录

- 新/扩展 owner 单元测试 7/7，既有实际 owner 集成测试 11/11；Apple M5 Max / Metal。
- 真实 CPU 与 GPU 步在相同初始化模型/帧上产生 raw Max/Sum/Avg；最大绝对差分别
  1.1641532e-9 / 9.536743e-7 / 2.9802322e-8，沿用 abs≤2e-5。
- 检查 pre-update digest、来源步/帧/activeSH、inactive 正零、第二步替换及
  cfg(test) enabled→none 清除；旧未绑定入口拒绝且保留已有发布。
- 评分 dispatch 前注入 OOM/submit/accepted-timeout/cancel，验证两类旧发布及
  model/lifecycle/sampler/commit 均不变；settle→retry 只推进一次。
- 零/不足预算、f64→f32 overflow、取消与实际 retained capacity 回归通过。
- train/render 全 targets/features clippy 通过。完整 required-GPU verify **8/8（224.8 s）**；
  workspace tests 216.1 s；fixtures 100 / 8 formats；docs 75 features / 103 files /
  635 links / 26 error codes。命令：`SPIRULA_FIXTURES=<worktree>/fixtures
  SPIRULA_REFERENCE_REPO=<reference> SPIRULA_REQUIRE_RENDER_GPU=1
  cargo run -p spirula-xtask -- verify`。
- 证据归档：`2026-11-05/native-owner-raw-score-binding-20261105T113743`，包含代码快照、diff、参考源码片段、
  父级原版 API 归档摘要、专项/完整日志和经过 hash 验证的 manifest。

这证明的是受限 owner 的真实 raw score consumer，未证明经过 conditioning 的
refinement 决策、默认量化/fused/appearance、GPU 常驻或最终训练质量/时间。
