# FT6：默认量化与 fused 执行变体（S11 默认路径）

日期：2026-11-18。归属 P5-F02 / S11；不改变全局功能状态。参考固定提交
`9a24f09927944a795e7ba1bd8243a625bf419479`（经 `SPIRULA_REFERENCE_REPO` 指向的
本地参考树核对源码身份）。

## 目标

默认 medium 的 `quantization_level=1` 与 `use_fused_proj_bwd_optim=true` 不再被
训练入口以「未实现」拒绝。FT 约定：fused 可接受并以**数学等价的显式非融合路径**
执行，且必须在日志/事件中登记差异；量化改变存储语义，必须真实实现。

## 参考行号（pin 9a24f099）

| 主题 | 位置 |
|---|---|
| level→bit 展开 | `TrainerCore.cpp:622–629`：`quantization_level==0` → 全 32；否则 `sh_optim_bits=8`、`sh_value_bits=16`、`non_sh_optim_bits=16`、`image_bits=16`；fused 原样拷贝 |
| 步进武装 fused / grad-quant | `EngineTrainStep.cpp:154–159` |
| fused 跳过 world-grad 缓冲 | `EngineLoss.cpp:24–49` |
| fused 只 stash `v_splats_s` | `EngineLoss.cpp:307–311` |
| 非 fused 跑 projection_*_backward | `EngineLoss.cpp:311+` |
| FPBO 入口 | `EngineOptim.cpp:342–552` `engine_fused_proj_bwd_optim_step` |
| 非 fused optim | `EngineOptim.cpp:549+` |
| split↔fused 冲突改写 | `EngineDataManager.cpp:109–155`（Rust **不**静默改写生效配置） |
| 线性 value codec | `Tensor.h:1569–1684` `QuantizedTensor`（`roundf`、endpoint-exact） |
| Adam 状态 codec | `Tensor.h` `QuantizedAdamState`（`g1g2_to_us` / log1p√g2） |
| Vulkan 镜像 | `backend/vulkan/shaders/optim_quant.slang` |

## 切片 A（已实现）：接受 fused=true 的工作 FP32

| 项 | 行为 |
|---|---|
| 准入 | `admit_native_model_owner_config` / 步调度允许 `use_fused_proj_bwd_optim=true`（仍要求 `quantization_level==0`） |
| 生效配置 | **不**把 fused 改写为 false；effective 保持请求值 |
| 执行 | 始终走既有 **explicit split**：projection VJP → lifecycle Adam（`explicit-split-projection-bwd-optim`） |
| 报告 | bridge 契约 `native-owner-session-bridge-v5`：`Started` 含 `proj_bwd_optim_requested` / `_executed` / `_note`；正式 route 报告 `ConfiguredNativeTrainReport.proj_bwd_optim` |
| 与 fused=false 对照 | 同实现 → 同 loss / 同预算与计数器；真实 GPU 测试覆盖 |
| 仍拒绝 | `quantization_level≠0`（q1 仍拒绝）、active progressive resolution、formal 的 appearance/noise/refine/save 等 |

**与参考差异**：参考 fused 使用 FPBO 内核并可能省略 3dgs world-grad 缓冲；Rust 显式物化 world-grad 并分两段执行。不声称与 FPBO 位级一致。

## 切片 B（本量化 worktree 已接线）：`quantization_level=1` 存储

量化 worktree 已用 **canonical fused FPBO** 布局（非 non-FPBO）接 owner：

- SH16 值 + SH8 / non-SH16 Adam packed；步间权威
- Owner 发布：从已校验 update readback 按 256-row tile 建 packed candidate，
  量化 SH 写回后与 model/identity/moments **同一边界**发布；cancel/失败可重试
- `image_bits=16` render→loss 边界已并入
- 窄准入：`q=1` + `fused=true` + 解析 B1；非 fused q1 仍拒绝；请求标志不改写
- 渐进调度复用 FT2 准入。`progressive_resolution=false` 时，
  保留默认 `progressive_splat_budget=true`，预算调度不触发。
- SetupAdmitted / step bounds 计入 packed retained/candidate/peak，并标明物理容量
  FP32 缓冲仍常驻；growth-disabled q1 另报 `logical_cap_max` /
  `allocated_capacity` / `growth_disabled_q1_physical_fit`
- Metal cap64/SH3 / steps=4（SH0→3）通过；SetupAdmitted 含 level1 packed
  retained/candidate/peak 与 `fp32_full_capacity_buffers_retained=true`
- **容量切片**：`refine_every=0` + q1 时物理行=初始化 active（Truck 136029），
  逻辑 `cap_max=1000000` 留在配置/digest；q0 / 增长开启仍按 preallocate→cap。
  详见 [native-quantization-storage](native-quantization-storage.md)

集成候选保留 q1、fused 请求和 RGB appearance，在主机和设备预算各 512 MiB
下完成全尺寸 Truck 4 步与 48 步。`Started` 继续记录实际显式 split 执行，
留出帧诊断与固定 C++ 参考的对照见
[全尺寸量化对照](ft4-native-appearance.md#全尺寸-truck-量化短程对照)。
q1 与活性深度和法线的同尺寸、单尺度组合见
[几何监督短程对照](ft4-geometry-appearance.md#q1-与活性几何监督)。

## 非目标（本 FT6 范围外）

- FT5 refinement / noise / densify 状态迁移
- FT7 checkpoint save / resume
- 真实 FPBO kernel 或与参考 fused 位级一致
- 新 framework / Python 评测工具

## 验证（切片 A）

Focused（offline Cargo）：

```bash
cargo test --offline -p spirula-train native_proj_bwd_optim --lib
cargo test --offline -p spirula-train --test native_model_owner_step --test native_training_worker --test native_step_schedule
cargo test --offline -p spirula-application --test native_owner_bridge fused
cargo test --offline -p spirula-application configured_native_train::tests::fused --lib
SPIRULA_REQUIRE_RENDER_GPU=1 cargo test --offline -p spirula-application --test native_owner_bridge real_gpu_fused
```

完整 verify（有时间时；路径由本机环境变量提供，不写入仓库）：

```bash
SPIRULA_REFERENCE_REPO=<local-reference-tree> \
SPIRULA_TRUCK_DATASET=<local-tandt-truck> \
SPIRULA_REQUIRE_RENDER_GPU=1 \
cargo run --offline -p spirula-xtask -- verify
```

### Metal Truck 4 步配对（seed 42）

诊断配置：`artifacts/fused-true.json` / `artifacts/fused-false.json`
（`quantization_level=0`，仅 `use_fused_proj_bwd_optim` 不同；cap64/SH3）。
命令形态与 FT3 一致：`spirula train --dataset "$SPIRULA_TRUCK_DATASET"
--config … --steps 4 --seed 42 --eval-mode interval --eval-interval 8`。

配对日志：

- fused=true：`artifacts/truck-fused-true.stdout.log`
- fused=false：`artifacts/truck-fused-false.stdout.log`

核对：`Started` 分别报告 `proj_bwd_optim_requested=fused|split`，二者
`proj_bwd_optim_executed=explicit-split-projection-bwd-optim`；四步
`frame_index` 同为 `[239,149,233,57]`；逐步 `|Δloss|` 最大
`6.925429707482778e-08`（≤ `7e-8`）。q1（`quantization_level=1`）仍被
native owner / step schedule 拒绝，本切片未放开。
