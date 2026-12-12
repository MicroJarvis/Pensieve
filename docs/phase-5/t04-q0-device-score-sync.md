# T04 · Q0 设备评分与反向同步

在固定 C++ 参考 `9a24f09927944a795e7ba1bd8243a625bf419479` 中，
`EngineTrainStep.cpp` 将设备端前向结果传给 `engine_compute_loss_backward`。
`EngineLoss.cpp` 生成像素梯度和供 densification 使用的评分，
`src/backend/vulkan/kernels/PerPixelLoss.cpp` 派发设备损失计算。
Rust 沿用现有评分融合和候选发布状态校验。

在配置化 GPU 入口验证符合条件的 Q0 B1 热步默认启用候选。参考短跑要求在
同一输入下逐步核对提交、等待、映射和传输，再串行执行 Release 3,000 步
正反序 A/B。refinement、deficit、多帧及直接使用 owner 评分接口的调用
继续获得既有主机评分。

配置化产物入口明确声明它不消费主机评分。默认候选仅进入支持紧凑发布的
Q0 常驻路径，并检查 refinement 和 deficit。直接构造的训练 owner 保留
宿主诊断，显式 `SPIRULA_DEFER_RASTER_VALIDATION=0` 和
`SPIRULA_DEVICE_ONLY_SCORES=0` 可复现基线。`SPIRULA_DEFER_LOSS_SUMMARY`
在本次 A/B 中保持未设置，隔离光栅验证合并。

## 固定 Truck 对照

Apple M5 Max Metal，使用历史对照中的同一个百万高斯初始 PLY 和
`000127_train.jpg`、`000158_eval.jpg`，按文件名划分训练与留出。
两组共用同一 Release 二进制、seed 42、4 GiB 主机及设备预算和 3,000 步学习率
时域。使用 12 步短跑确认路径，再串行运行 A→B→B→A，各 3,000 步。
A 显式关闭两个候选开关，B 将开关留空。墙钟测量关闭 profiler，另跑 8 步采集
内核与同步剖析。`TRUCK_FIXED_DATASET` 指向固定双视角数据，
`RUN_DIR` 指向本地证据目录，`CONFIG` 由历史 Q0 配置覆写产物路径得到。

```sh
cargo build --release -p spirula-cli --bin spirula
/usr/bin/time -l "$SPIRULA_RELEASE_BIN" train --dataset "$TRUCK_FIXED_DATASET" \
  --config "$CONFIG" --steps 3000 --seed 42 --eval-mode filename --memory-budget-mib 4096
```

两种模式的短跑热步分别为 4/4/4 和 3/3/3 次提交、等待、映射，读回
6,405,520 和 267,384 字节，差值为 6,138,136 字节。热步上传均为
6,415,624 字节。短跑留出 PSNR 为 21.237280 和 21.242674 dB。

| 轮次 | 训练秒数 | 进程墙钟秒数 | 热步均值 / P95（ms） | 留出 PSNR / SSIM / L1 |
|---|---:|---:|---:|---:|
| 正序 A | 146.190 | 147.90 | 47.53 / 52 | 11.651754 / 0.5334519 / 0.1915752 |
| 正序 B | 134.667 | 136.42 | 43.65 / 50 | 12.270109 / 0.5436953 / 0.17941613 |
| 反序 B | 127.180 | 128.78 | 41.16 / 45 | 11.772893 / 0.53712434 / 0.18852727 |
| 反序 A | 144.915 | 146.48 | 47.10 / 51 | 11.841552 / 0.53709394 / 0.18778463 |

热步取第 2–3,000 步。两组顺序均复现短跑的同步与传输字节，B 的训练时间
分别少 7.9% 和 12.2%，因此保留默认候选。两轮留出 PSNR 差方向不同，
单视角诊断的长程轨迹存在波动，完整质量按 S25/S26 的正式配对验收。

独立剖析的第 7 步，A 的光栅反向 GPU 时间为 3.92 ms，光栅读回等待
7.10 ms，Adam 等待 12.81 ms。B 的光栅反向 GPU 时间为 4.07 ms，
光栅阶段独立等待消失，Adam 发布等待为 17.00 ms。

## 回归与归档

固定参考源码身份通过。`native_batch_score` 的 3 项和 `native_score_map`
的 8 项覆盖多帧评分、GPU/CPU 评分和梯度对照。一步更新用例在同一各向异性
初始模型上比较有无合并的 Metal 路径，核对损失、设备模型和 moments，并验证
取消后上次提交的行和评分逐字节保留。整库涵盖 refinement 与 deficit 的评分消费者。

本地证据在 `artifacts/t04-q0-score-sync/`，含启动命令、输入和二进制摘要、
四轮逐步事件与产物、独立剖析和门禁日志。C++ 二进制摘要取自固定参考的历史证据。

G 的 fmt、check、test、clippy 和 `spirula-xtask verify` 均通过。
`verify` 完成 9 项检查，整库通过 1,810 项，既有 refinement 精度用例保持 ignored。
