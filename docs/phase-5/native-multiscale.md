# S06：原生多尺度 RGB + blur-tolerant SSIM（受限切片）

P5-F02 保持当前。本切片在已验收的单尺度默认损失之上接入 pinned
`compute_multi_scale_per_pixel_losses` / `multi_scale_loss.slang` 的多尺度
金字塔与 native VJP fold。不声称 SCIELAB/FLIP、CS/structure/edge、量化/fused
owner、常驻 device-loss（S09）或正式 PSNR/wall-time 准入。旧 schema 保留原执行，新 schema-5 默认 worker 的
[GPU 接线](worker-gpu-loss.md)已消费该图。

## 配置与尺度解析

- 配置 `num_loss_scales` 允许 `0..=3`（API 层数 `1..=4`）。
- `loss_scale_min_pixels > 0` 时按原版
  `engine_resolve_num_loss_scales`：最短边低于阈值 → 1；否则
  `min(floor(log2(min_dim/threshold))+2, 4)`（头文件 +1 注释错误）。
- 尺度策略进入 loss fingerprint；plan.config 与 supplied TrainConfig 不一致 →
  `IntegrityMismatch`。Owner 在帧入口按实际分辨率校验有效层数。

## 金字塔与 fold

- 尺寸 `max(1, prev/2)`；子像素索引夹紧（skinny 重复）。
- 有 mask：RGB/GT 对有效子像素均值，全无效回退 box；mask 多数 ≥2/4。
- 每层复用既有 RGB + blur-tolerant SSIM（`tol / 2^scale`）。
- 梯度 fold：`a = 1/N`（仅第一粗层）否则 1；`b = pow(0.25,scale)/N`；
  map fold：`b = 1/N`（无 `.25^scale`）。最终仅在 `N>1` 时
  `zero_masked` 清零原始无效 RGB 梯度。
- **生产 VJP 不是 masked-pool 的严格伴随**；见
  [native-multiscale-evidence.md](native-multiscale-evidence.md)。不得替换为
  `1/unmasked` 转置或放宽 FD 门掩盖差异。
- 标量：RGB 各项按层平均；显示 SSIM 为 scale-0 诊断，不是完整目标。

## 全 mask / 零 MSE 生命周期

- 公开单尺度 RGB 仍对 zero-MSE/all-masked **严格拒绝**（非有限伴随）。
- **零 MSE 分类**使用生产 FP32 raw RGBL2（含 denormal flush-to-zero），与
  f64 解析梯度分开；禁止拟合 epsilon 或放宽 `2e-5`。tiny-residual：
  target `1e-15` 有限；`1e-20/1e-23/1e-25` raw 精确 0 → typed reject。
  PSNR reduce 的 `/mask_count` 同样使用 device f32/FTZ：2×2 仅 R 通道
  有 `2e-19` 或 `3e-19` 残差时，raw sum 仍为正 normal，但归一化后
  flush 为 0。修复前 CPU/GPU 各误接受这 2 例；固定 sparse fixture
  要求 CPU/GPU 都精确分类为 4 finite + 12 `ValueOutOfRange`。
- 多尺度内部每层允许原版 PSNR `0/0` 污染的 NaN 伴随，经真实 fold +
  `zero_masked` 后再做有限性发布：
  - all-masked 且 `N>1`：最终梯度全零且有限（原版 24/24）。
  - 部分有效粗层全 mask（如 mask1×levels2/3/4）：最终仍非有限 → typed reject
    （原版 9 例）。
- 禁止全局 NaN 白名单或跳过 GPU 图的 allmask 捷径。

## GPU

- WGSL `native-multiscale`：`downsample_box` / `downsample_masked` /
  `downsample_mask` / `upsample` / `zero_masked`；64-byte Params；
  ResourceLabel kebab（entry 可保留下划线）。
- **全图预检**：有限输入校验 + host/GPU 峰值（含 current/retained）在首次
  pyramid 分配/dispatch 之前完成；`budget_gpu=0` 与 NaN 输入不得抬升 peak。
- 真实 GPU downsample/upsample；允许 staged readback。预提交失败只
  `abandon_unsubmitted_pending` 本 pass 队列；pack/unpack 循环合作式取消。
- 大型 pyramid/fold/pack 数组使用 fallible reserve，逐像素转换、输出检查与
  最终发布间都有合作式取消；whole-graph host bound 同时覆盖 retained
  RGB/SSIM、scratch、fold 副本及 staging readback。未实现设备常驻复用。

### 分阶段传输成本

当前调用图静态计数（不是 driver profiler）：641×479、有 mask、默认
L1+.2 BTSSIM、完整诊断 map；不含 pipeline 编译和设备内部流量。

| API 层数 | submit / wait / readback 次数（各） | dispatch | upload 次数 | upload bytes | readback bytes |
|---|---:|---:|---:|---:|---:|
| 3 | 17 | 38 | 39 | 62,278,732 | 35,507,108 |
| 4 | 24 | 52 | 55 | 68,330,380 | 40,778,452 |

每个粗层包含 3 个 pyramid pass、2 个 seeded fold pass；每层 RGB 和 BTSSIM
分别提交，最终 mask 独立提交。这些开销属于 S09 待消除的 upload/readback
边界，不是正式训练速度证据。当前 `loss_map` 是 full-loss 诊断 map，
**不是**原版默认 `densify_loss_map_mode=auto` 的 SSIM CS refinement score。

## Owner

显式 `loss_scale_min_pixels=0` + `num_loss_scales≥1`，或低正阈值触发自动多尺度；
同一种子下 2+ GPU 步与单尺度在 loss/参数/moments 上可区分。默认小 fixture
（阈值 1920）仍为单尺度。loss 阶段 cancel/OOM/timeout 不推进 sampler/lifecycle。

## 验证（focused）

环境：Apple M5 Max / Metal，原版 MoltenVK，参考 pin
`9a24f09927944a795e7ba1bd8243a625bf419479`。required-GPU focused：

```sh
SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-train --lib \
  --test native_rgb_loss --test native_ssim --test native_ssim_bt \
  --test native_multiscale --test native_default_loss --test native_model_owner_step
```
- checked-in fixtures（`tools/native-multiscale-golden` 实编译；禁止 manager fallback）：
  - `native-multiscale-rgbl2.json`（10；CPU+GPU）
  - `native-multiscale-default.json` / `allmask.json`（160 → 143 finite + 17 reject）
  - `native-multiscale-underflow.json`（16；dense FP32 FTZ 4 finite + 12 reject）
  - `native-multiscale-sparse-underflow.json`（16；sparse whole-reduce `/N` FTZ：
    4 finite + 12 reject，其中 2 例 raw 为正 normal）
- Oracle `--link-backend` 只读身份：完整 PIN source 字节集、CMakeCache home、
  既有 `ssim-bt-build-manifest`（含 normalized compile_commands）、ar/SPIR-V；
  fixture provenance 记录实际 compile/link 命令与 slang digests。假 3 文件
  backend 拒绝。见 `tools/native-multiscale-golden/README.md`。
- 完整 relocated backend 正例与恢复正例均通过；在同一完整副本上单独
  篡改 library/SPIR-V/toolchain/compile flags，4/4 精确拒绝，未修改原参考。
- 独立 128 default 例：CPU/GPU 119 finite + 9 typed reject；32 allmask：
  24 exact-zero final gradients + 8 typed reject。GPU 最大梯度差
  `5.231e-6`、map 差 `1.701e-5`、RGB scalar 差 `2.981e-8`；门 `2e-5`。
- 641×479 masked levels 3/4：CPU 16,369/16,443 ms，GPU 950/1,031 ms
  （debug 分阶段诊断，非正式训练对比）；最大梯度差 `4.258e-11`、map 差
  `2.057e-6`，GPU tracked peak `103,165,232 B`，返回后 current `0`。
- 400000×1 in-flight 取消：CPU/GPU cancel 后 0/17 ms 返回；GPU current/pending
  回收为 0。upsample/zero_masked 故障、timeout settle/retry、multiscale owner
  两步及真实 post-forward loss 阶段回滚均有测试。
- 全图预算边界：plain/BT 在声明 host/GPU bound 恰好值可执行；减 1 B 在
  pyramid 分配前拒绝且 allocated counter 不增长。

2026-11-03 最终候选完整门禁：

```sh
SPIRULA_FIXTURES=<current-worktree>/fixtures \
SPIRULA_REFERENCE_REPO=<pinned-reference-checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

**8/8 通过，319.8 s**；workspace tests 完整结束（294.9 s），reference
baseline、fmt/check/clippy/diff 全部通过。fixtures **95 files / 8 formats**；
docs **75 features / 97 files / 609 links / 26 error codes**。最终 train focused
为 lib 39、default 4、owner 10、multiscale 14、RGB 5、plain SSIM 6、BT SSIM 8；
独立预算边界在最终完整门禁内再次执行。文档补验收记录后复查 docs/fixtures/diff。

证据归档：benchmark-results 根目录下
`2026-11-03/native-multiscale-20261103T133645`，逐文件 `MANIFEST.sha256`。
包含 pinned 完整源码及 backend 库/SPIR-V/compile flags、原版 observer
源码/object/binary/runtime Metal、独立数值/失败/预算/取消反例与修复日志、最终
候选源码和完整门禁日志。前四 fixture 的观察器是追加 sparse 模式前的快照；
其独立重采构建仍保留完全匹配的 object/binary，归档同时保存该旧快照和当前
第五 fixture 的源码/构建，避免将后续工具版本冒充历史 provenance。

S06 在其余可达损失与生产 default-worker 消费完成前不关闭。
