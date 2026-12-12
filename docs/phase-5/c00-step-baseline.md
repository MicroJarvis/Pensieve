# C00 分阶段计时与传输基线

固定参照为 C++ `9a24f09927944a795e7ba1bd8243a625bf419479`。
`src/engine/EngineStepTiming.cpp` 在采样步内复用设备事件对，读取时等待最后
一个事件，然后加总已圈定的设备区间。设备无时间戳或加总为零返回 `-1`。
`src/engine/EngineTrainStep.cpp` 将 splat 前向、Adam 与 densify 分别圈定，
`src/engine/EngineLoss.cpp` 圈定 splat 反向。split batch 对每个子批执行
前向与反向，最后只执行一次更新与 densify。图像阶段与宿主同步仍计入整步墙钟。

验收使用真实 Metal、Release、Truck、默认 medium、seed 42 和 4 GiB，
记录固定输入和评估划分、实际帧序、设备、二进制摘要与高斯规模。
默认训练以同配置三轮重复 300 步，关闭剖析。另跑三轮开启探针以比较观测
开销，独立设备时间线用于核对设备活动与空闲。百万规模复用固定拓扑配方，
分别记录普通步与噪声步。每个提交步的逻辑传输和同步计数须与整步事件一致。
GPU pass 时长与 CPU 编码时长分别计量，时间戳缺失显式记录。分列普通、
噪声、增长、评估和保存样本，并报告包含这些成本的进程墙钟。

## 采集口径

配置化训练通过 `SPIRULA_GPU_STAGE_TIMING=1` 在 stderr 输出逐步诊断。
`step` 对应 JSONL 中的 `StepCommitted.step_index`。阶段行记录已提交的
compute pass 次数、CPU 编码时间和 GPU timestamp 时长。`submission_compute_span`
对每个含已捕获 compute pass 的提交累计首尾 pass 之间的设备时间，包含中间的
命令和间隔。主机 submit、wait 和 map 单独计时。具体调用点的细分时间包含于
这些操作，汇总时按层级读取。

`step_*` 是资源 API 的逻辑传输量与同步增量，可与同一步 `gpu_work` 对账。
`gpu-stage-detail` 以步号、采集序号和 Rust 提交序号关联每个 pass、CPU
编码耗时及 GPU 时间戳。上传按前次提交后接收的逻辑字节归属，回读和 map
归入产生 ticket 的提交，wait 归入被等待的提交。多个阶段共享一次提交时，
按阶段集合报告传输、等待和映射，避免对共享开销重复计数。
`ledger_*` 按资源预留和释放记账，区分本步峰值、步末存活字节和以字节·微秒
计量的存活积分。`context_peak_bytes` 为整个 context 的历史高水位。
物理设备带宽和真实队列空闲使用独立 Metal 时间线核对。账本度量覆盖显式管理的
设备资源与 staging；宿主模型和优化器保留量另列。

计算时间戳缺失的阶段显示 `unavailable`，CPU 阶段仍有记录。诊断解析使用
单独的提交和缓冲区，其时间归入 `timestamp_resolve`。观测成本以关闭与开启
诊断的整进程墙钟配对衡量。
现有光栅反向诊断会启用额外设备工作计数。生产整步墙钟采用关闭诊断的采样，
开启诊断的轨迹用于定位阶段和评估观测开销。

## 复现与核对

实测使用 Apple M5 Max / Metal，Rust `1.99.0`、Release、Truck 原图、seed
42 和 979×546。每次使用 4096 MiB 的主机和设备预算，默认 medium 的训练时域为
30,000 步，诊断分别停在 4、48 和 300 步，固定 interval-8 留出划分。
每次训练使用独立输出目录。

```sh
export SPIRULA_FIXTURES="$PWD/fixtures"
export CARGO_TARGET_DIR="$PWD/target/worktree-verify"
export RUST_TEST_THREADS=1
export SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- baseline --repo "$SPIRULA_REFERENCE_REPO"
cargo build --release -p spirula-cli --bin spirula
env SPIRULA_GPU_STAGE_TIMING=1 /usr/bin/time -l "$CARGO_TARGET_DIR/release/spirula" \
  train --dataset "$TRUCK_DATASET" --steps 300 --seed 42 --config "$DEFAULT_CONFIG" \
  --eval-mode interval --eval-interval 8 --memory-budget-mib 4096
```

基准 `8664bf2` 的三个关闭诊断样本在冻结后续 Release 前采集。
冻结构建的三组对照串行执行，第一、三组关闭 → 开启，第二组反序。
原始日志、逐次命令、配置、摘要和汇总在 C00 工作树的
`artifacts/c00-step-baseline/frozen/`。复现脚本在
[`tools/c00-baseline/`](../../tools/c00-baseline/)。

```sh
# 为基准和冻结版本分别设置 C00_BINARY、C00_SHA256。
# C00_RUN_DIR 指向独立归档目录，TRUCK_DATASET 指向已校验的 Truck。
bash tools/c00-baseline/run.sh baseline
# 此处切换到冻结版本。C00_MILLION_CONFIG 指向 T03 百万固定拓扑配置。
bash tools/c00-baseline/run.sh smoke
bash tools/c00-baseline/run.sh million
bash tools/c00-baseline/run.sh trace
bash tools/c00-baseline/run.sh paired
node tools/c00-baseline/summarize.mjs "$C00_RUN_DIR"
ruby tools/c00-baseline/metal.rb "$C00_RUN_DIR" > "$C00_RUN_DIR/metal-step-queue.tsv"
```

每轮在执行前后核对预期二进制 SHA-256。汇总脚本要求三轮、每轮 300 步以及
4/48 步和百万复跑齐备；缺少诊断行、工作量计数、时间戳或提交对账不通过。
比较逐步帧序、索引和生命周期标签，并报告第一处 loss、排序或光栅工作量
差异。工作量或轨迹变化时，将配对墙钟差标为诊断。

百万高斯短跑使用 [T03 配方](t03-q1-growth-and-host-memory.md) 的初始百万行
PLY、Q1、B1、配置化入口和固定拓扑，运行 4 步。普通步的 `noise_lr` 与
`noise_lr_final` 均为 `0`，噪声复跑分别为 `160` 和 `1.6`。归档配置
`million-normal.config.json` 与 `million-noise.config.json` 可直接用于
上述命令，将 `--steps 300` 换为 `--steps 4`，将 `--eval-mode interval
--eval-interval 8` 换为 `--eval-mode all`。两个变体访问相同帧
`111, 168, 175, 126`，SH 阶数从 0 过渡至 3，活跃数始终为 1,000,000。

### 独立 Metal 时间线

`Metal System Trace` 另以默认配置记录 4 步。`metal-step-queue.tsv` 使用前一步
诊断 resolve 完成到本步 resolve 提交之间的区间。冷步从首个有标签的提交开始。
计算设备 Idle 区间的交集，并独立计算训练进程 GPU 活动区间的并集。
`metal-submissions.tsv` 按相邻 Rust 提交的首个标签切分整步区间，逐提交列出
阶段集合、真实空闲及传输和同步计数，并与 `StepCommitted` 对账。

`metal-commands.tsv` 保留有阶段标签的 Metal command buffer 提交、完成和 ID。
`metal-stage-activity.tsv` 列出带标签的设备区间，以及前一已标记设备活动至
该区间开始之间实际记录的 Idle。底层未标记活动仍纳入整窗 GPU 活动统计。
`metal-resource-lifetimes.tsv` 记录资源 ID、大小、分配、释放和持续时间，
含诊断缓冲与底层延迟释放。Rust 账本只计显式管理的逻辑字节。原始 `.trace`
和导出的 XML 表一并归档。

冻结构建的 SHA-256 为
`36d0ab9e8770523aa35b99942b3f629cd7aab7fbc8a7093178156381bb38501a`。
4 步独立设备记录覆盖 45 次 Rust 提交、806 个有标签的 Metal command
buffer、925 条有标签设备活动和 840 条资源生命周期。第 2–4 步设备 Idle
分别为 359.17、332.89、335.99 ms。

| 第 2 步提交 | 阶段集合 | 上传 B | 回读 B | 提交 / 等待 / 映射 | 设备 Idle ms |
|---:|---|---:|---:|---:|---:|
| 1 | 投影、扫描、元数据 | 448 | 1,632,352 | 1 / 1 / 1 | 12.39 |
| 2 | tile 发射、排序、SH 与光栅前向 | 544,484 | 17,105,088 | 1 / 1 / 1 | 95.63 |
| 3 | RGB loss | 17,105,168 | 12,828,816 | 1 / 1 / 1 | 17.29 |
| 4 | SSIM loss | 25,657,696 | 14,966,952 | 1 / 1 / 1 | 165.87 |
| 5 | 光栅评分 | 2,138,156 | 4,352,960 | 1 / 1 / 1 | 9.95 |
| 6 | 光栅反向 | 17,105,104 | 8,705,920 | 1 / 1 / 1 | 8.42 |
| 7 | 投影反向 | 5,441,304 | 8,705,856 | 1 / 1 / 1 | 4.71 |
| 8 | Adam、SH 散射、编码与发布 | 9,251,828 | 1,632,356 | 1 / 1 / 3 | 44.92 |
| 整步 | 136,029 活跃高斯 | 77,244,188 | 69,930,300 | 8 / 8 / 10 | 359.17 |

百万高斯两个变体皆成功结束。第 2–4 步各上传 54,900,072 B，提交、等待和
映射为 5 / 5 / 6，每步常驻优化器 2,888,883,312 B。普通步和噪声步分别
回读 35,510,596 B 和 31,510,596 B，含启动和保存的墙钟为 5.61 s 和
5.31 s。这组针对百万活跃高斯的复现使用固定拓扑与相同输入，两个变体对应各自
调度，按独立诊断归档。

## 独立评审后复验

已处理 Elon 在项目群第 24 条评审指出的四项问题。设备时间戳增加缺失、逆序
和无有效周期的测试，并用同一冻结 SHA 重采。真实 Metal 固定回放核对前向像素、
投影半径、排序键与范围，以及反向贡献计数和既有梯度容差。17 个冻结 C++ Adam
捕获验证一步参数、moments、梯度、评分与访问计数，Q1 固定输入重验 packed 字节、
bounds 和尾块。探针额外记录的光栅工作计数在探针关闭时为零，已有贡献计数保持一致。

同一基准二进制关闭探针的三轮中，连续量首差均为第 2 步。第二轮相对第一轮
的最大 loss 绝对差为 0.00617726，第三轮为 0.00406223。冻结版本开启探针的
第二轮相对第一轮也在第 2 步首次出现工作量差，`sort_pairs` 为
673,893 → 673,890，光栅贡献层数为 21,809,272 → 21,809,231。
在 300 步中有 299 步的细分工作量不一致，两轮的帧序、活跃高斯及五项整步
传输和同步计数一致。光栅反向使用浮点原子累加，生产多步轨迹的差异与
固定输入回放结果分别记录。跨轨迹计时作为诊断观测，不用于宣称探针引入的
净加速或减速。

### 300 步基线

每轮 300 步均启用默认噪声，记录 0 个普通、0 个增长、1 次 32 张留出评估和
1 次最终保存。下表的热窗为第 102–201 步，每行 100 个样本。全步及各类别统计、
阶段时间和首处分歧分别保存在 `step-statistics.tsv`、`stage-statistics.tsv` 和
`run-comparison.tsv`。

| 构建与探针 | 轮次 | 平均 ms | P50 ms | P95 ms | P99 ms | 完整墙钟 s |
|---|---:|---:|---:|---:|---:|---:|
| 基准关闭 | 1 | 360.840 | 361 | 367 | 369 | 120.77 |
| 基准关闭 | 2 | 365.550 | 364 | 374 | 384 | 122.06 |
| 基准关闭 | 3 | 361.150 | 361 | 369 | 370 | 120.92 |
| 冻结构建关闭 | 1 | 362.810 | 362 | 371 | 375 | 121.41 |
| 冻结构建关闭 | 2 | 362.840 | 362 | 371 | 375 | 120.92 |
| 冻结构建关闭 | 3 | 358.570 | 358 | 367 | 373 | 120.17 |
| 冻结构建开启 | 1 | 362.260 | 362 | 371 | 376 | 122.38 |
| 冻结构建开启 | 2 | 361.340 | 361 | 370 | 372 | 122.13 |
| 冻结构建开启 | 3 | 362.440 | 362 | 371 | 374 | 122.43 |

三次开启探针的 `timestamp_resolve` 每步平均为 0.836、0.873、0.841 ms。
同轮进程墙钟差为 +0.97、+1.21、+2.26 s，包含观测成本和不同轨迹的工作量。
第三轮开启的日志使用同一冻结 SHA 在新目录复跑，输出目录冲突的错误独立归档。
严格汇总在缺少第三轮时退出 1，复跑后验证全部 900 个有探针的生产步的资源守恒
及阶段、提交和整步对账。三个关闭探针的基准样本和三个冻结构建关闭探针样本
均有 300 步的真实 GPU 提交、最终评估和保存记录。

验证使用工作树专属 `CARGO_TARGET_DIR`。现有 P4 打包测试固定从
`target/debug` 读取它刚构建的二进制。首次全库运行报告两次缺少二进制，
在本工作树建立 `target/debug → worktree-verify/debug` 后，两项打包测试
均通过。这个路径只影响构建产物定位。

最终门禁记录在 `g-verify.log`。固定参考校验、240 项 GPU/core 专项测试、
排序、光栅、前后向、Adam 和 Q1 固定回放均通过。完整
`cargo run -p spirula-xtask -- verify` 以真实 Metal 和固定参考执行，
9 项检查全部通过，用时 511.0 s。工作区测试通过 1,818 项，另有
1 项既有 ignored。
