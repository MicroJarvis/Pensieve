# S11/FT6：默认 level-1 量化存储切片

P5-F02 保持当前。本切片只落地默认 `quantization_level=1` **fused** 路径的
canonical packed 存储 consumer（SH16 值、SH8 / non-SH16 Adam `u`/`log_s`）与
256-splat 块布局；**不**准入完整训练入口，也不静默用舍入后的 FP32 冒充 packed。

本 worktree 已并入 FP16 图像边界与 fused 接受/报告；窄路径只承认
`quantization_level=1` + `use_fused_proj_bwd_optim=true` + 解析后 B1，并保持
请求标志真实。q0 行为不变。

## C++ 契约（固定 `9a24f099`）

来源：`TrainerCore.cpp:622`、`docs/notes/sh-quant-layout.md`、`EngineOptim.cpp`
`_ensure_optim_state`、`EngineTrainStep.cpp:158`、`core/Tensor.h`
`QuantizedTensor` / `QuantizedAdamState`、`optim_quant.slang`、
`FusedProjectionBwdOptim_kernel.cuh` `_NonShQ`。

| 字段 | `quantization_level==0` | `quantization_level==1` |
|---|---|---|
| `sh_optim_bits` | 32 | 8 |
| `sh_value_bits` | 32 | 16 |
| `non_sh_optim_bits` | 32 | 16 |
| `image_bits` | 32 | 16 |

默认 fused（`use_fused_proj_bwd_optim=true`）时：

- **SH 值**：`QuantizedTensor<16,256>` FPBO 布局；`ceil(N/256)` 个 `float2`
  bounds；cell 数 `sh_fpbo_cells(N,K)=ceil(N/256)*256*((R+1)/2*2)`，
  `R=3*K`，`K=num_sh_buffer`（含 SB lobes）。尾块整块补齐；奇数 `R` 每 splat
  留一未用 cell。
- **SH Adam**：`QuantizedAdamState<8,256>` 同 FPBO cell 寻址；每块一个
  `float4` = `(u_min,u_max,log_s_min,log_s_max)`。
- **非 SH Adam**：每属性 `QuantizedAdamState<16,256>`；packed = `N*PRIMS`
  cells（means/scales/dc=3，quats=4，opacity=1）；bounds = `ceil(N/256)` 个
  `float4`；cell 基址 `PRIMS*gid`（非 transposed）。
- **梯度**：fused 下保持 **f32 瞬态**（`quantize_grad` 仅非 FPBO 且 level≠0）。
- **步间**：packed + bounds 为 canonical；decode 仅作有界瞬态，供既有 split
  算术；写回时块归约 bounds 再 encode。零初始化 `packed`/`bounds` 解码为
  `sqrt_g2=0` / 值 0。
- Codec：线性端点精确；Adam 侧 `u=g1/(sqrt(g2)+eps)`，
  `log_s=log1p(sqrt(g2)/eps)`，`eps=1e-15`；非有限 bounds 解码为 0。

非 fused 的 cell-block AoS、grad quant、image FP16 路径不在本切片实现。

## Rust 落点

- 契约与 sizing：`crates/spirula-train/src/native_quant_storage.rs`
- 由 `ReferenceModelLayout` 推导 retained / candidate / tile / peak 字节；
  SetupAdmitted 与 step host bounds 计入 packed retained、candidate、peak，并
  标明 **全容量 FP32 model/optimizer 缓冲仍常驻**（既有 split update 所需）。
- `admit_native_model_owner_config` / schedule 接受窄 q1+B1+fused；非 fused q1
  与其它 unsupported 变体仍精确拒绝。
- **Owner 发布边界**：从已校验的 native update readback 按 256 行 tile 构建
  packed candidate → 将量化 SH 写回 readback → 与 model / moments / identity /
  steps **同一发布**安装 candidate。pack/hydrate 失败或 cancel 时 live
  model/identity/moments/packed/sampler/trace/logical_step 不变，可重试。
  既有 q0 FP32 路径不改。

## 验收（本切片）

- 尾块 padding、256 块界、scale/端点编解码、精确拒绝文案、rollback、两步
  packed 状态、readback candidate cancel→retry 有 focused 测试。
- 图像边界与 fused 报告测试保留；窄 q1+fused formal 准入有回归；q0 owner
  步进回归。
- 无 Python；不提升 FT6 / P5-F02 状态。

## Metal 检查点（本机 Truck）

- cap64 / SH3 / q=1 / fused=true / steps=4：退出 0；`active_sh` 0→3；
  SetupAdmitted 含 `level1_packed_retained_bytes=50792`、
  `level1_packed_candidate_bytes=50792`、`level1_packed_peak_bytes=252112`、
  `fp32_full_capacity_buffers_retained=true`；步 loss
  `0.539369410540155` → `0.5685112422224248` → `0.6409990665916538` →
  `0.5792708375856159`（`artifacts/worktree-evidence-20261122/ft6-quantization/q1-fused-cap64.stdout.log`）。
- **原子 worktree 基线（物理=逻辑 cap 时）**：cap_max=200000 步内 host 堵塞
  `live owners 274124468 + loader overlap 268459564`；默认
  cap_max=1000000 setup 拒绝 `1286196036 > 536870912` 且
  `capacity=1000000`。两组拒绝日志同目录下分别为
  `q1-fused-cap-larger.stderr.log` 和 `q1-fused-cap-default.stderr.log`。

## 容量切片（本 worktree）：growth-disabled q1 物理行

对 **显式 `refine_every=0` + `quantization_level=1`** 的 B1 路径：

- **逻辑 cap**：用户 `cap_max` / `preallocate_splat_tensors` 仍写入生效配置与
  digest，不改写、不伪造。
- **物理行**：`SeedLayout.capacity == initialized count`（Truck 默认 medium
  为 136029）；不因 `preallocate_splat_tensors=true` 物化到 `cap_max`。
  level-1 FPBO 仍按 `ceil(N/256)` 块填充 cell 存储。
- **q0** 与 **growth-enabled q1**（`refine_every>0`）保持历史
  preallocate→cap 合同。
- SetupAdmitted / setup reject 文案增加 `logical_cap_max`、
  `allocated_capacity`、`growth_disabled_q1_physical_fit`。
- 离线证明：`NativeOwnerSetupBounds` Truck-scale
  （136029 / logical 1e6 / q1 / SH3 + 基线 prepared_input）在 512 MiB 内
  admit；同配置 q0 仍超预算。

不截断 active 行、不抬高 512 MiB、不引入假 capacity。

## 仍开放

1. densify 增长迁移下的 packed 重布局；默认 medium 全量关账（增长开启时仍
   预分配到逻辑 cap）。
2. 去掉步内物理容量 FP32 moment staging（目前为既有 update kernel 所需；
   packed 为步间权威；dual FP32+packed 峰值仍如实计入）。真实 Truck 步进若
   仍被 loader/update peak 堵塞，下一刀优先 tile/phase 或 streamed moment
   hydrate，而不是抬预算。
3. 真实 FPBO 内核位级一致（非目标）。
4. 本机 Metal 原尺寸 Truck q1+fused 步进/完整 verify（本切片先关 setup 物理
   准入；步进证据待实机复跑）。
