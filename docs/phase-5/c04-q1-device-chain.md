# C04 常驻 Q1 设备链整改

固定参考为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
`EngineLoss.cpp:726` 调整 loss map，`:907` 将它与像素梯度分别送入
Raster。`EngineOptim.cpp:549` 执行 split 更新，`:724` 更新量化 SH 值。
Appearance 沿用 C03 的 Raw RGB16 舍入、背景合成与 Save/Replay 语义。

预热后的 Q1 常驻入口可通过 `SPIRULA_GPU_Q1_CHAIN=1` 和
`SPIRULA_GPU_APPEARANCE_VJP=save|replay` 启用。Raster 保留未混合 RGB
和透射率。Appearance 在设备上舍入、混合背景并生成校正 RGB。Loss
按每像素 32 字节写入梯度。Appearance VJP 从前 3 个字取 RGB，写回
RGB 和 `dAlpha - dT`，保留深度和评分字段供 Raster 消费。Loss 只映射
16 字节 RGB 指标和可选的 16 字节 SSIM 指标。

默认 medium 启用增长评分时，Raster 直接读取 32 字节 Loss 行中的
评分字，执行默认平方调节，按可见性归约并跟踪最大可见性。设备缓冲
同时供反向消耗。现有宿主增长决策只接收逐高斯归约结果、半径和优化器
元数据。裁剪剔除的半径哨兵按参照路径解释为零。评分归一化、非平凡
分位裁剪、其它幂次、多尺度、掩码、alpha loss、逐像素背景和几何监督
沿用原入口。

## Metal 专项

| VJP 策略 | 关闭 C04 的常驻步 | 启用 C04 的常驻步 |
| --- | ---: | ---: |
| Save | 418,704 B | 74,144 B |
| Replay | 418,704 B | 74,144 B |

计量排除预热、测试探测和最终模型物化。固定 tiny-colmap 单步共用
一份预热后的常驻模型行和量化字节，复制外观参数及 AdaGrad 累积量、
增长评分状态、优化器及采样状态。先运行关闭开关的对照，再确认共用的
原始常驻槽仍逐字节一致，最后在同一帧运行设备链。检查 loss、外观
参数及累积量、评分、常驻参数及 moments、SH 与步龄。开关关闭时缺少
`appearance_import_loss`、`appearance_export_raster` 和
`pixel_loss_compact_metrics`。独立 65 像素夹具检查非零背景下的 RGB、
alpha 和参数梯度，以及深度与评分字节的保留。

恢复各向同性初始尺度并共用预热状态后，原公式的首个超差位置仍是
Save 的第一个四元数分量，`-0.29370052` 对 `-0.29390493`。单位旋转
不改变协方差的各向同性部分。投影 VJP 在求旋转梯度前去掉这项，
避免 FP32 大项抵消后由 Adam 放大残差。两种策略均通过原 `2e-5`
容差，尺度梯度仍使用完整协方差。独立 65 像素测试核对梯度字段。

正式入口分别注入正数不足预算、非空队列、取消、提交失败、等待超时和
映射超时。专项核对发布后的常驻行和量化缓冲、外观参数、优化器、采样及
提交步数保持一致，失败资源回收后同一步可成功重试。

```sh
export SPIRULA_FIXTURES="$PWD/fixtures"
export SPIRULA_REFERENCE_REPO=/private/tmp/spirula-ft0-baseline-20261117/artifacts/ft0-20261117/source
export CARGO_TARGET_DIR="$PWD/target/worktree-verify"
export CARGO_BUILD_TARGET=aarch64-apple-darwin CARGO_INCREMENTAL=0
export RUST_TEST_THREADS=1 SPIRULA_REQUIRE_RENDER_GPU=1
cargo test -p spirula-train --lib c04 -- --nocapture
cargo test -p spirula-render --test p4_f10_gpu_backward
cargo test -p spirula-train --test native_default_loss \
  --test native_resident_loop --test native_level1_codec
cargo run -p spirula-xtask -- verify
```

## Truck 默认 medium

冻结 Release 使用默认 medium、seed 42、4 GiB 和原尺寸 Truck。两种
策略的 4/48 步记录都从第 2 步起实际执行设备交接，评分始终开启。
该窗口常驻步回读从 84,971,048 降到 6,603,344 字节，仍高于 64 KiB
阶段目标。300 步也完成三组串行交替配对，另有一组阶段剖析运行。
各配对的首个 loss 差异均在第 2 步，归类为诊断数据。第 2 步的回读构成如下。

| 用途 | 字节 |
| --- | ---: |
| PPISP 参数梯度 | 36 |
| Bilagrid 参数梯度 | 73,728 |
| 逐高斯评分归约与统计 | 4,352,960 |
| 增长决策所需半径与更新元数据 | 2,176,464 |
| 投影、外观、Loss、Raster、Adam 和量化校验 | 156 |
| 合计 | 6,603,344 |

PPISP 的 9 个梯度和 Bilagrid 的 `16 × 16 × 8 × 9` 个梯度供现有宿主
AdaGrad 更新外观参数与累积量。设备执行逐像素 VJP 和梯度归约，宿主
在提交成功后发布外观更新。把外观优化器移到设备需要另行迁移参数与
累积量的生命周期。评分和半径读回供当前宿主增长决策使用。

```sh
export C04_RUN_DIR="$(mktemp -d "$PWD/artifacts/c04-truck.XXXXXX")"
export C04_BINARY="$C04_RUN_DIR/spirula-c04"
cp "$PWD/artifacts/c04-round2-final/spirula-c04" "$C04_BINARY"
export C04_SHA256="$(shasum -a 256 "$C04_BINARY" | cut -d ' ' -f 1)"
export TRUCK_DATASET=/Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck
bash tools/c04-q1-device-chain/run-truck.sh smoke
bash tools/c04-q1-device-chain/run-truck.sh paired
bash tools/c04-q1-device-chain/run-truck.sh profile
node tools/c04-q1-device-chain/summarize.mjs "$C04_RUN_DIR"
```

证据归档于 `artifacts/c04-round2-final/`。`.command` 同时记录设备链和
VJP 策略开关。`step-work.tsv` 记录逐步轨迹与传输，
`trajectory.tsv` 记录 loss、帧序和排序工作量的首差及最终模型摘要，
`timing.tsv` 分列训练、MCMC、增长、评估和保存，300 步计时关闭 profiler，
另跑阶段剖析。Elon 在项目群 #249 确认功能验收通过。独立复跑
25 项通过，归档 `verify` 9/9 通过，含 1,837 项通过与 1 项既有忽略。
三组配对从第 2 步出现 loss 差异，剖析记录的排序工作量也有差异，
计时仅作诊断。回读阶段目标继续跟踪。
