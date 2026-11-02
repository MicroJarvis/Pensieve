# S04/S08：受限 pre-step per-splat Adam 计数事务

P5-F02 保持当前。本切片补上 Engine 式 **full-capacity** 年龄：`age+1` 在
可失败 GPU submit/readback **之前**只作为候选写入 pack，与
model/moments/visits/scores/grad 在同一最终 commit 边界发布。它不是完整
densify 增长/重置（S13）、不是默认量化/fused，也不是 S09 常驻闭环。

## 与诊断构造的区别

- `NativeFp32Optimizer::new` / `from_parts`：kernel-ready 诊断；活动行 ages 已为
  1，padding 0；`update_*` **不**递增 counters。语义保持不变。
- `NativeFp32Optimizer::new_lifecycle_counters` / `from_lifecycle_parts` 与
  `NativeFp32StepLifecycle`：生产式生命周期；新鲜 ages 全容量 0，logical_step 0；
  允许活动行年龄为 0（新生）。任意 kernel-ready 元数据不能冒充本 owner。

## 事务边界

1. `candidate_pre_step_ages`：全容量 `checked_add(1)`，溢出在 dispatch 前拒绝。
2. lifecycle `update_cpu`/`update_gpu` 在任何 ages/pack/dispatch 前对
   `logical_step.checked_add(1)` 预检；`scalar_step` 与该已检查值比较。溢出时
   owner/model/moments 均不变（不能在 publish 后再 bump）。生产路径不复制完整
   moments/ages 做 fingerprint；事务性靠 preflight + commit，测试在外部取最小快照。
3. 候选 ages staging（`capacity * sizeof(i32)`）计入 `preflight_pre_step` 的
   `host_peak_bytes`，并计入 `NativeFp32StepLifecycle::retained_host_bytes`。
4. CPU/GPU `*_pre_step`：用候选 ages pack；失败/cancel/OOM/submit/accepted
   timeout 在发布前使所有 owner 不变；timeout settle 后重试不会双加龄。
5. `commit_with_steps(..., publish_steps=true)` 与模型/moments 同边界写入 ages。
6. 标量路径不得误老化不存在的 per-splat 流；`resolve_admitted_native_fp32_update`
   仍拒绝 per-splat；`resolve_admitted_native_fp32_update_with_lifecycle` 才准入。

## 原始对照

固定 `9a24f09927944a795e7ba1bd8243a625bf419479`。工具
[native-step-counters-golden](../../tools/native-step-counters-golden/README.md)
调用 **exact** `increment_int32_inplace` 再跑 `fused_optim_3dgs_geometry` /
`fused_adam_step`（EngineOptim 顺序），覆盖 ≥3 个 prefix、混合导入 ages 与
inactive 行。归档 1837 文件；共享 backend build 只读。Counter 决策 exact；
参数/moments 门限仍为 `2e-5+3e-5*|ref|`。

## 仍开放

sampler、默认量化/fused、densify 增长/重置、checkpoint 年龄、常驻设备、完整
TrainPlan/worker 切换、最终 PSNR/耗时。不推进 P5-F02。

## 验证（focused）

2026-11-02 Apple Metal；私有
`CARGO_TARGET_DIR=/private/tmp/spirula-native-step-counters-target`：

- `cargo fmt -p spirula-train -- --check`
- `cargo clippy -p spirula-train --all-targets -- -D warnings`
- `SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-train --test native_step_counters`

涵盖：oracle CPU(device bias)+GPU 三 prefix；调度 lifecycle 准入；≥3 步真实
forward→RGB→backward→pre-step；overflow/cancel/budget/OOM/submit/timeout→settle
重试；SH4/SB8 计数 staging 证据；诊断 `new` 回归。独立审查后的最终为
**9/9**，并补充了 logical-step overflow 预检、无 hidden fingerprint clone 和
candidate-age staging 预算回归。原生证据归档
`2026-11-02/native-step-counters-20261102T122328`：8 files，45496597 B；manifest
SHA-256 `d0c6f8b7b0e5a6a8d32b6dee9f61a95a22c3f8b00a2336a1d8a35e1f12c0a103`。
