# C12 默认入口对账（已完成）

Elon 在 #1036 放行基线 `c62cbc0` 上的冻结补丁
`246de573d18ea62835a23139a4233ba8bc40a3e47f1b076e3ceaa22e9ae4225d`。
#1023 的 `C12-r3.zip` 包含正常组、污染组、原始 XML 与复验脚本。两组各 34 步，
六对启动环境一致，10 张 Metal 表重算一致。专项 373 项通过，真实 Metal verify 9/9（476.1 秒）。
下文性能数据与 579.8 秒门禁记录来自初轮短跑。

基线 c62cbc0 同时包含 da8149d、5f03e1f 和 1d2af41。固定 C++ 9a24f099 的 EngineStepTiming.cpp:13–57 按 arm 的阶段记录设备事件，缺时间戳时返回的 0 代表不可用。EngineTrainStep.cpp:98–159 根据图像阶段、融合与量化条件派发。Rust 验收以已提交步的实际 CPU 分支、GPU pass 和提交记录为准。启动请求、优化器保留或空回退字段均不能证明全链常驻。旧日志、漏步、强制偏离、错账必须被识别。保留 C00 原断言、质量门槛、C10 探针准入及事件契约。

## 复现

使用固定 Truck 979×546，seed 42，interval 8，medium 默认 30,000 步时域，运行上限为 8 步，强制 staged 为 2 步。两端都保留噪声、评分和增长设置。命令运行在 C12 独立工作树，目标为 Apple M5 Max、Metal、macOS 27.2.1、Rust 1.99.0。这里只比较同一 Rust Release 的路径，不运行 C++ 配对或 T07。C++ 仅作源码 oracle，校验 1,837 个文件。

```sh
export CARGO_TARGET_DIR="$PWD/target" SPIRULA_FIXTURES="$PWD/fixtures"
export SPIRULA_REQUIRE_RENDER_GPU=1 WGPU_BACKEND=metal RUST_TEST_THREADS=1
export SPIRULA_REFERENCE_REPO="$HOME/Projects/spirula-reference-t01-9a24f099"
export TRUCK_DATASET="$(cd ../c07-resident-refinement/artifacts/c07-resident-refinement/tandt-truck && pwd)"
cargo run -p spirula-xtask -- baseline --repo "$SPIRULA_REFERENCE_REPO"
cargo build --release -p spirula-cli
export C00_BINARY="$CARGO_TARGET_DIR/release/spirula"
export C00_SHA256="$(shasum -a 256 "$C00_BINARY" | cut -d ' ' -f1)"
export C00_RUN_DIR="$PWD/artifacts/c12/replay"
bash tools/c00-baseline/run-path.sh
C00_RUN_DIR="$C00_RUN_DIR-dirty" SPIRULA_BATCH_RADIX_PASS=1 SPIRULA_GRID_VJP_SIDE=16 \
  SPIRULA_RESIDENT_MACRO_BINS=1 SPIRULA_COMPACT_RASTER_GRADIENTS=1 \
  SPIRULA_RASTER_VJP_SUBGROUP=1 SPIRULA_RASTER_VJP_SHUFFLE=1 \
  bash tools/c00-baseline/run-path.sh
for f in "$C00_RUN_DIR"/*.env.json; do cmp "$f" "$C00_RUN_DIR-dirty/${f##*/}"; done
node tools/c00-baseline/check-path.mjs "$C00_RUN_DIR" artifacts/c12/before/old
```

最后一条的可选第二参数指向基线 c62cbc0 的旧日志前缀。可在单独基线工作树设置同样的环境、重新计算基线 SHA 和新输出目录，执行 `bash tools/c00-baseline/run.sh one old 0 4 default` 生成。脚本对缺失逐步证据、损坏的存活量、等待、时间戳和回退冒充默认路径做反例。原 C00 summarize.mjs 保留旧配方的“期末只剩优化器”断言。新账本逐步要求期初等于上步期末，期初加分配减释放等于期末，期末等于优化器、目标缓存和空闲池三项之和。提交行的分配、释放、峰值是从步首到提交的累计快照，等待后的释放由下个边界或步末覆盖。

### 整改复验

第二轮故意注入排序、网格 VJP、宏分箱、紧凑梯度、光栅子组和 shuffle 残留。每组用 `env -i` 从空环境启动，只传入系统路径、HOME、TMPDIR、输入输出、二进制身份和该组所需开关。五个训练组及独立时间线分别在进入 run.sh 前从子进程环境导出 `*.env.json`，仅归档 SPIRULA_ 和 WGPU_ 变量，配套 `.command` 记录启动参数。检查器要求这六份环境与各自配方完全一致，缺失、额外或错值均拒绝。历史记录无环境快照，只能用历史检查器复核原有指标。开探针每步要求 histogram、prefix、prefix_blocks、scatter 各 12 次，拒绝合批 radix pass。关探针没有 pass 明细，按同配方同帧对照开探针的上传、回读、提交、等待、映射及 splat 数。固定 Truck 输入的首步及后续步回读字节分别为默认 186594980 / 68297956、设备链 201635728 / 73916、staged 282359388 / 281510028。该基准只适用于本次冻结配方。

检查每步实际阶段计时及完整回退原因，未走的 loss bridge 和 host 量化提交耗时应为零。检查器内置五个关探针反例，分别篡改设备链第二步回读、删除默认 loss 回退、删除设备链冷启动原因、替换 staged 优化器原因、删除默认前向耗时。任一反例未按预期拒绝即失败。

## 计时边界

正式 GPU CLI 在 stderr 每个已提交步输出一条 `train-path`，按 step 对齐原 v5 StepCommitted。关探针不申请时间戳查询，不新增 GPU 提交。前向和 VJP 根据 CPU 分支及已提交的 pass 判定。loss 的 host_bridge 表示 GPU 损失经主机交换，score 为光栅评分，update 为模型 Adam，外观优化器另列。CPU 外观时间是 owner 主机区间，GPU 分支上的主机区间不能替代设备时间。未观测、禁用和回退分开。实验融合请求和配置请求分开，实际派发以 projection_adam、color_adam_pack 或 split 更新为准。

开探针用 capture、submit、pass 关联明细。上传与回读为逻辑字节，编码耗时含主机暂存，不声称是 DMA 时长。submit、wait、map 各自只累加提交记录一次，阶段内包含的等待不再相加。GPU 时间戳缺失时不补零。compute_gap_ns 只表示相邻计算区间的间隔，真实设备空闲采用同一二进制独立录制的 Metal System Trace，按 C00 的窗口统计。capture_setup_ns 记录采集启动，finish_and_emit_ns 包含 resolve 与明细输出，不能重复加 resolve。探针另有一次提交、等待、映射及每个 pass 16 B 的读回，均在训练计数外。

## 冻结候选实测

Release SHA-256 为 `feb395e539e7e578b5a886ccd58fdd1effa5165bd0311b95c516c4a25401dcde`。证据目录为 `artifacts/c12/frozen`，检查日志和补丁在 `artifacts/c12/review`。5 组共 34 步，另录 4 步独立 Metal 时间线。输入摘要为 `4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`。前 8 帧依次为 239、149、233、57、113、147、169、138。各运行的配置、命令、事件与诊断同名前缀保存，设备链与 staged 环境开关见 run-path.sh 和 frozen.log。

|第 3–8 步，136,029 个高斯|默认|显式 Q1 + Save|
|---|---:|---:|
|关探针平均整步 ms|215.00|64.83|
|开探针平均整步 ms|217.83|63.00|
|开探针平均 resolve ms，整步外|0.812|0.580|
|每步提交 / 等待 / 映射|8 / 8 / 9|2 / 2 / 2|
|每步上传 / 回读 B|78,332,488 / 68,297,956|1,678,896 / 73,916|
|第 3 步优化器 / 目标缓存 / 空闲池 B|856,441,152 / 0 / 832,071,424|856,441,152 / 6,414,672 / 979,810,516|

默认关探针 CPU 外观前向 21.12 ms、VJP 85.21 ms、外观更新 6.79 ms，单计三项共占 52.6%。GPU Loss 含主机桥接，光栅评分、模型 Adam、Q1 codec 在设备。配置请求 fused，策略和实际均为 split。开探针默认 GPU 评分 14.74 ms、SSIM 3.83 ms、codec 2.40 ms。独立 Metal 第 3 步窗口 238.16 ms，进程设备活动 40.09 ms、设备空闲 189.64 ms。SSIM 提交窗口设备空闲 90.66 ms，覆盖后续 CPU 外观 VJP。其余时间可含其他进程活动。见 metal-summary.tsv、metal-submissions.tsv 和 metal-stage-activity.tsv。

显式链冷步仍经主机交换 Loss，热步 GPU 外观 VJP 均值 24.24 ms，参数梯度回读后 CPU 更新 6.62 ms（关探针），两条路径都没有全链常驻。强制关闭常驻的 2 步记录 resident_level1_disabled 和 CPU 量化提交。缺证的旧日志被拒绝。单次短跑只用于定位，未作整程、增长、画质或 C++ 性能验收。保持 T07 暂停。

真实 Metal 全仓两轮各 1,862 通过、0 失败，保留 configured_refinement_power_holdout_strict_abs_2e5 既有忽略。verify 共 9 项通过，耗时 579.8 s。
