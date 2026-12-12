# T03 · Q1 增长与主机内存

固定 C++ 参考为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
`EngineDensify.cpp` 按 donor/destination 迁移几何、颜色、量化状态和步龄，
新槽的 Adam 状态从零开始。`Tensor.h` 与 `EngineOptim.cpp` 以 256 行块
保存 packed 值和 bounds，尾块沿用相同的编码。

验收比较同一 f32 输入产生的完整 packed 字节，验证 255→262→269 的布局和
计数迁移，并在失败后核对原设备发布。百万活跃高斯短跑区分实时 GPU 保留量、
逐步传输和进程峰值。常驻期间释放主机 FP32 参数和 moments，增长、回退和
保存时重新物化。

设备入口用已提交槽的 context、generation、模型身份和逻辑容量进行渲染。
旧的主机张量入口仍可使用。只有延迟发布的 Q1 窗口在提交后释放镜像。
物化先检查主机预算及设备读回预算。读回验证后才同时安装完整参数和 moments，
并按现行格式恢复 packed 状态。提交前拒绝或候选发布失败保留旧设备槽。

## Metal 验证

工作树运行固定参考身份检查。`native_level1_codec` 的 4 项比较覆盖相同 f32
输入的 packed 字节和 bounds，以及尾块和空槽。设备入口增长用例跨 255→262→269
两次重绑定，逐步比较 staged 对照的帧顺序、评分计数和步龄。两次重绑定均校对
完整 packed 数据。注入提交、增长预检和重绑定发布失败，并覆盖取消和物化预算拒绝。
最后一次物化与设备端 packed 字节逐字节一致。

百万高斯短跑沿用历史 Truck 的百万行 PLY 及 Q1/SH3/B1 固定拓扑配方。
使用原尺寸 Truck 的 `all` 划分、seed 42、4 步、30,000 步学习率时域和各
4 GiB 主机及设备预算。以 Release 在 Apple M5 Max Metal 上执行，配置只改
产物目录和保存步数。`TRUCK_DATASET` 指向 Truck，`RUN_DIR` 指向归档目录。

```sh
cargo build --release -p spirula-cli --bin spirula
env SPIRULA_GPU_STAGE_TIMING=1 /usr/bin/time -l "$SPIRULA_RELEASE_BIN" \
  train --dataset "$TRUCK_DATASET" --steps 4 --seed 42 \
  --config "$RUN_DIR/million-config.json" --eval-mode all --memory-budget-mib 4096
```

| 每步 | 活跃高斯 | GPU 常驻优化器 | 上传 | 读回 | 主机模型 | 主机优化器 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,000,000 | 2,888,883,312 B | 1,877,367,812 B | 1,040,260,532 B | 0 B | 12,000,512 B |
| 2–4 | 1,000,000 | 2,888,883,312 B | 54,900,072 B | 35,510,596 B | 0 B | 12,000,512 B |

主机优化器保留步龄、访问计数、评分及固定账本开销。设备 context 峰值计费
3,848,883,440 字节。进程最大 RSS 5,571,723,264 字节，峰值 memory footprint
8,918,979,336 字节，包含启动与退出期间的资源。四步均报告 `resident_fallback_reason: null`，
产出 `step-000000004.ply`，退出码为 0。
首步提交、等待和映射分别为 74、74、75 次，热步分别为 5、5、6 次。
准备输入计费 317,131,564 字节，包含不可变的初始化 PLY 源数据。

本地证据在 `artifacts/t03-q1-growth/`，含固定参考身份、原始事件和逐步设备计费、
输入与二进制摘要、配置、PLY 和门禁日志。

G 的 fmt、check、test、clippy 及 `spirula-xtask verify` 均通过，后者完成
9 项检查。训练库 315 项通过，整库 1,809 项通过。既有 refinement 精度
holdout 保持 ignored。
