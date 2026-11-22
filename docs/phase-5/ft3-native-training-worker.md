# FT3 原生训练 worker 与短程对照

日期 2026-11-18。独立 worktree 继承 FT2 验收快照，Git HEAD 为 `bf62618`。
迁移范围和出口见[第一里程碑](first-training-milestone.md)。

## 执行契约

| 参考位置 | FT3 执行链 |
|---|---|
| `TrainerCore.cpp:555` 和 `:1617` | `NativeModelOwnerStep` 在同一个已提交逻辑步上解析 LR、正则和 active SH，再执行前向、RGB/L1 与多尺度 SSIM、VJP 和 FP32 lifecycle 更新 |
| `EngineOptim.cpp` 参数更新 | 复用 [FP32 更新](native-fp32-update.md)、[step counters](native-step-counters.md)、[调度](native-step-schedule.md) 的 per-splat 年龄、scale-agnostic mean 和 Riemannian 四元数路径 |
| `TrainerCore.cpp` 评估及 `src/app/cli/main.cpp:585` 训练进度 | 训练使用已绑定 split。可显式选择该 split 中的单个留出帧，在最后一次提交后评估预量化 float RGB PSNR |

`spirula train --dataset` 经 application bridge 创建 `NativeTrainingWorker`，worker
拥有一个 native model owner 和运行步数上限。sampler trace 是提交计数的唯一来源。
worker 在成功提交后返回 step 数据，application 发出 `StepCommitted`。
步前 device accounting 异常拒绝进入更新。步后设备清理异常由 bridge 在记录真实提交后
发出失败终态。应用层仍负责 GPU context、事件容量、终态、取消和已提交 GPU 工作的清理。
显式 `--out`、checkpoint/resume 继续使用历史 `TrainingWorker` 和旧产物格式。

配置化入口新增 `--diagnostic-eval-index`。参数指向全局帧索引，必须属于已有 eval split，
越界或训练帧在 `SetupAdmitted` 前拒绝。这个只读入口复用 [固定视角评估](native-endpoint-eval.md)
的颜色、preflight、预算、身份和失败契约，成功时在 `Finished` 前发出 `Evaluated`。
主机/设备预算仍各为 512 MiB，按 FT1 受管 typed payload 范围计费。

## 原尺寸 Truck

固定 C++ 参考为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
程序、构建配置和输入文件身份沿用 [FT0](ft0-direct-baseline.md)。
C++ binary SHA-256 为 `a9e37b19bcede86cc3ec2b412023f0dfa57577ac3f24f1ac3acb8312e70a0d4c`。
两端运行于 Apple M5 Max，C++ 使用 Vulkan/MoltenVK，Rust 使用 Metal。

两端对原尺寸 RGB8 Truck 使用 cap64、SH3、LR horizon 30000、训练 4 或 48 步，
scale_init 0.3、min_init_fraction 0、interval-8（219 train / 32 held-out）。
诊断关闭 appearance、quantization、fused、refinement/noise、硬屏幕裁剪、split-batch、
预处理 warp/EXIF、辅助输入和定期保存。参考 DataManager 的训练 seed 来自时钟，
磁盘读入完成顺序也可变化。Rust 固定采样 seed42。

```sh
"$CPP_BIN" train 3dgs --data "$TRUCK_ROOT" \
  --output-dir-prefix "$PWD/artifacts" --output-dir-name "ft3-cpp-truck${steps}-r2" \
  --disable-viewer true --eval-mode interval --eval-interval 8 \
  --num-iterations "$steps" --max-steps 30000 --steps-per-save 0 \
  --cap-max 64 --sh-degree 3 --min-init-fraction 0 --scale-init 0.3 \
  --quantization-level 0 --use-fused-proj-bwd-optim false \
  --use-bilateral-grid false --use-bilateral-grid-for-geometry false \
  --use-ppisp false --split-batch false --noise-lr 0 --noise-lr-final 0 \
  --refine-every 0 --max-screen-size-clip-hardness 1 \
  --exif-orientation none --warp-to-pinhole false --warp-spherical-to-pinhole false \
  --load-masks false --load-depths false --load-normals false \
  --image-color-gamut Rec.709 --image-color-is-linear false \
  --splat-color-gamut Rec.709 --splat-color-is-linear false \
  --eval-lpips false --save-eval-images true

target/debug/spirula train --dataset "$TRUCK_ROOT" \
  --config artifacts/ft3-truck-diagnostic-config.json \
  --steps "$steps" --seed 42 --eval-mode interval --eval-interval 8 \
  --diagnostic-eval-index 0
```

Rust 配置同上，SHA-256 为 `1b28f935c6cf6fa976719597012935bc58dea0bd0672224cb492adde0057ce8f`。
C++ 的 per-image 指标使用保存图的槽位编号。用 `magick compare
-metric RMSE` 将原始 `000001.jpg` 与 32 张 `eval-gt-*.png` 对比，4 步和 48 步的唯一
匹配分别为槽位 24 和 19，归一化 RMSE 为 0.001126，其余候选均 ≥0.2534。
指标来自原程序 `metrics.json` 与 Rust 的 float `Evaluated` 事件。PNG 只用于识别帧。

| 路径 | 4 步 `000001.jpg` PSNR | 48 步 `000001.jpg` PSNR | 两次运行的末步 RGB loss |
|---|---:|---:|---:|
| C++ | 6.51355 dB | 10.5209 dB | 0.4569 → 0.3574 |
| Rust | 6.49461 dB | 10.91491 dB | 0.57927 → 0.29519 |

四次运行均退出 0，stderr 为空。Rust 48 步的前后四步平均 loss 从 0.58204
降至 0.32534，48 次提交使用 48 个不同训练帧，active SH 从 0 升至 3。
两端 loss 和同一留出帧的 PSNR 方向一致。原版 CLI 对这些短跑只打印首末步 loss，
端点趋势来自不同采样序列。逐步同 RNG 对照与完整留出集指标属于后续门禁。

原始记录已归档至 `artifacts/worktree-evidence-20261122/ft3-training/artifacts/`。
`ft3-cpp-truck{4,48}-r2/` 保存有效配置、
评估图和指标，`-frame000001-match.log` 保存槽位核对。Rust 最终复跑日志与退出码为
`ft3-rust-truck{4,48}-final.{stdout.log,stderr.log,exit}`。预处理首次拒绝与初轮输出也留存。
最终 Rust binary SHA-256 为 `4dd3fee1f844deecf10c5de3372fe7b0b8d300821e27a63346deb1e6a12e7d9d`。

## 校验

Cursor 负责 worker 和诊断 CLI 两个切片。独立审查收回 worker 的可变 owner 访问，
保留提交事务后不可失败的步进契约，并修正真实 GPU 回归的有效数据和 NoAdapter 判据。
定向 bridge 14 项、worker 3 项通过。诊断 CLI 测试显式要求真实 GPU 后通过，
包括完整事件顺序、固定留出帧身份与有限 PSNR。

使用固定参考和 Truck，设置 `SPIRULA_REQUIRE_RENDER_GPU=1` 后运行
`cargo run --offline -p spirula-xtask -- verify`，9/9 通过（395.7 秒）。
退出码和日志保存在上述目录的 `ft3-final-verify.{exit,log}`。
日志 SHA-256 为 `fd915ca6e84b9effba872e3b52a22e8f53a56a005f5c5fd170127dcd16c65e8c`。
最终源码清单 `ft3-final-source-files.sha256` 的 SHA-256 为
`1c82fdf29b0659f5a40f2b4c64bde28f38cd0741766cfbbf93fd5af899a4849b`。

FT3 出口已完成，代码与文档随 `1c3edc0` 快进合入 `main`，与验收工作树快照一致。
FT4、FT5 和 FT6 可并行推进。FT6 的量化和 fused 配置支持是 FT4 完整短训对照的前置条件。
