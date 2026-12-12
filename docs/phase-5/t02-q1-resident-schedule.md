# T02 · Q1 常驻与默认调度

固定参考 `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`EngineTrainStep.cpp:262,306` 先运行 Adam，再进入 densification。
`EngineDensify.cpp:331,607` 在裁剪和增长之后向可见高斯添加 revised MCMC 噪声。
该噪声从模型属性派生随机数。增长的 donor 抽样继续沿用既有 step seed。

验收覆盖有噪声的 Q1 常驻步骤、硬裁剪、首次增长及随后重新准入。
按默认 medium 的 Truck 协议采集 72 步和 32 张留出评估的完整遥测。

常规 Q1 步骤在 codec 恢复 FP32 候选槽后执行硬裁剪和噪声，再验证坐标
有限性并发布。噪声只更新可见高斯的坐标，沿用量化槽和提交边界。含噪增长步
物化已提交模型，按 staged 顺序处理评分、裁剪、增长和噪声。成功提交后由下一步
按新布局重新准入。Q0 含噪步骤走既有 staged 路径。

## Metal 验证

固定参考通过 R 门禁。`native_training_schedule` 和 `native_training_worker`
分别通过 3 项和 9 项。设备 codec 固定用例覆盖裁剪后噪声、旋转和不可见行，
与 CPU 参考比较坐标。255→262 用例在 seed 42 下比较 staged 对照的帧顺序、
采样 RNG 消耗、步龄和增长结果，核对首次增长清空评分及下一步恢复常驻。

复跑使用 Apple M5 Max Metal、Release、默认 medium、Truck、seed 42、
4 GiB 主机和设备预算、3,000 步学习率时域和 interval-8 划分。
环境与 [T01](t01-q1-resident-admission.md#复现) 相同，配置沿用
[默认诊断](default-medium-diagnostic-20261207.md)，只改产物目录。

```sh
cargo build --release -p spirula-cli --bin spirula
"$CARGO_TARGET_DIR/release/spirula" train --dataset "$TRUCK_DATASET" \
  --steps 72 --seed 42 --config "$RUN_DIR/truck-config.json" \
  --eval-mode interval --eval-interval 8 --memory-budget-mib 4096
```

| 步骤 | 常驻优化器字节 | 上传字节 | 读回字节 | 提交 | 等待 | 映射 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 808,441,144 | 315,245,156 | 186,594,976 | 21 | 21 | 22 |
| 2–72（每步） | 808,441,144 | 77,244,188 | 69,930,300 | 8 | 8 | 10 |

72 个 `StepCommitted` 均报告 `resident_fallback_reason: null`，高斯数保持
136,029。训练耗时 28.960 秒，评估耗时 11.338 秒。32 张留出图平均
L1 0.13736479、PSNR 14.928793 dB、SSIM 0.5304076。第 72 步发布 PLY
及逐视角指标，进程退出码为 0。首次 refinement 由上述受控用例覆盖。
本次为短程诊断，整程质量与性能按 FT8 验收。

本地证据在 `artifacts/t02-q1-schedule/`，含配置、输入和二进制摘要、
逐步 JSONL、留出指标、PLY、验证日志以及已归档的 C++ 72 步对照摘要。

G 门禁通过 fmt、check、test、clippy 和 `spirula-xtask verify`。
整库测试 1,808 项通过，既有 refinement 精度 holdout 保持 ignored。
打包测试通过工作树内 `target/debug` 链接读取本次真实构建生成的二进制。
