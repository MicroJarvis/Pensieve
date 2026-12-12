# C02 GPU Appearance 前向

固定参考 `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`appearance_chain.slang` 先保存并解码 Raw RGB16，再混合背景，
按配置在显示编码前或后执行 PPISP。`EngineAppearance.cpp` 将
appearance 输出写回选定的图像格式。默认布局在其后采样 RGB
Bilagrid，像素坐标、亮度和参数槽分别决定三线性插值的位置。

C02 对照同一张固定图像的打包字节、首个错误、pre-grid 和校正
输出，并比较保留 pre-grid 与从 Raw RGB16 重新计算的受管字节数。
Raw RGB16 的最后消费者为 C03 的 appearance VJP，校正输出的最后
消费者为 C04 的 loss/SSIM，pre-grid 在保存策略下由 Bilagrid VJP
消费。PPISP 与网格参数在这些消费者完成前属于同一步快照。

## 缓冲与执行边界

`native-appearance-forward` v1/layout1 每次处理一帧。一条 GPU invocation
写一对像素，三个字依次存 `[R0,G0]`、`[B0,R1]`、`[G1,B1]`，
低半字在前。最后一个像素之后补正零。F32 转半精度以整数位运算
执行 ties-to-even。NaN、无穷及超出 65504 的有限值按全帧 RGB
通道索引归约。后续 diagnose dispatch 读取同一输入，给出错误类别
和原始 F32 位模式。任何状态错误会在发布校正像素前返回。

输出布局依次为 16 字节状态、可选 Raw RGB16、可选 F32 pre-grid、
F32 校正输出。参考半精度模式在 Raw RGB16 解码后混合背景，在
Bilagrid 前及校正输出处执行半精度舍入。中间、校正区以解码后的
F32 表示，使固定输入可以直接复用现有 CPU 数值对照。验证局部重放时，
GPU 从输出中的 Raw RGB16 重新计算 pre-grid。校正输出完成最后
一次读取后，其区间可由同尺寸的 pre-grid 复用。

本项的训练入口由 `SPIRULA_GPU_APPEARANCE_FORWARD=1` 启用。
入口把未混合的 RGB、透射率以及常量或逐像素背景直接写入上传暂存。
FP16 路径先保存并解码 Raw RGB16，然后混合背景，按 PPISP、pre-grid
舍入、Bilagrid、校正输出舍入的次序运行。FP32 路径保留 F32 中间量。
正式配置已准入非线性 Rec.709/sRGB，显示转换在该配置下为恒等。
非恒等的 sRGB 色彩矩阵和两种 PPISP 相对显示编码次序由固定回放验证。
关闭开关时沿用原入口。设备或暂存条件不满足时走 CPU，
GPU 峰值超预算及设备提交失败会向 owner 返回错误。

GPU 前向完成后把校正结果交回现有损失。CPU 反向重放按相同次序
重算 Raw RGB16、背景混合及 pre-grid，背景 VJP 将透射率梯度并回
渲染梯度。反向复用校正结果的 RGB 存储和目标缓冲。C03 接入设备
VJP，C04 接入设备光栅和损失消费者。

评审给出的固定输入 `raw=0.5002`、`T×bg=0.0002` 通过 owner 桥接
得到 `0.5`，并核对实际派发、pre-grid、首错原值、RGB/透射率梯度、
appearance 参数梯度和一步 AdaGrad。取消、GPU 超预算、设备丢失、
提交失败和等待超时均验证模型、优化器及采样游标无发布。等待超时
保留已提交资源，确认完成后回收，所有故障均可在恢复后重试。

固定 3×3 输入的两种 PPISP 次序中，回放 pre-grid 与保存数据逐位相同。
派发完成到提交前的资源账本分别记录 148,348 和 148,240 字节，
差额等于 9 像素的 F32 RGB 存储。979×546 的同布局差额为
6,414,408 字节，按 `width × height × 12` 计算。这个差额仅覆盖
appearance 中间量。输入、参数、Raw RGB16、校正输出和桥接暂存分别计费。

## 复验命令

在本项工作树中使用固定参考 checkout 和真实 Metal。开发门禁的缓存和
测试路径使用工作树内目录。

```sh
export SPIRULA_FIXTURES="$PWD/fixtures"
export CARGO_TARGET_DIR="$PWD/target/worktree-verify"
export CARGO_BUILD_TARGET=aarch64-apple-darwin CARGO_INCREMENTAL=0
export RUST_TEST_THREADS=1 SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- baseline --repo "$SPIRULA_REFERENCE_REPO"
cargo test -p spirula-train --lib device_appearance -- --nocapture
cargo test -p spirula-train --lib owner_c02 -- --nocapture
SPIRULA_GPU_APPEARANCE_FORWARD=1 cargo test -p spirula-train --lib owner_rgb_appearance
cargo test -p spirula-train --test native_default_appearance
cargo run -p spirula-xtask -- verify
```

Truck 配对使用固定 C01 和 C02 Release。`TRUCK_DATASET` 为固定的
Truck checkout，`C02_EVIDENCE` 为绝对输出目录。脚本校验每侧
二进制 SHA-256，并记录开关、运行顺序及每轮训练命令。

```sh
export C02_BASELINE_BINARY=/path/to/frozen/spirula-c01
export C02_BINARY=/path/to/frozen/spirula-c02
export C02_BASELINE_SHA256="$C01_SHA" C02_SHA256="$C02_SHA"
bash tools/c02-appearance/run-truck.sh all
```

真实 Metal 4 步和 48 步均通过。48 步各有一次 Appearance 提交、
一次等待和两次映射，每步上传 6,488,300 字节，回读 6,414,424 字节。
GPU 前向和诊断合计每步平均 0.135 ms，owner 外层前向平均 3.575 ms。
这些阶段数字来自开启探针的短跑。

| 轮次 | C01 热窗均值 ms | C02 热窗均值 ms | C01 墙钟 s | C02 墙钟 s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 231.310 | 214.910 | 81.85 | 76.57 |
| 2 | 235.820 | 215.120 | 82.68 | 76.29 |
| 3 | 232.220 | 214.890 | 81.62 | 76.45 |

使用 Apple M5 Max、默认 medium、seed 42 和 4 GiB，热窗为第
102–201 步。六轮均提交 300 步、评估同一组 32 张图并保存一次。
同轮帧序及活跃高斯数一致，跨构建 loss 从第 1 步起分歧，
基准重复从第 2 步起分歧。表中耗时仅供诊断。完整步、热窗分位数、
评估和保存耗时见 `artifacts/c02-gpu-appearance/review-final/truck-timing.tsv`，
轨迹差异见同目录下的 `truck-trajectory.tsv`。目录也归档了二进制、
候选源码补丁和新增文件的 SHA-256。训练默认继续用现有 CPU appearance。

固定输入还对照了纯 PPISP、纯网格和联合模式的 GPU 桥接输出。
对 CPU 与 GPU 前向分别应用同一 RGB 平方误差上游和现有 CPU VJP，
核对原始 RGB 梯度、参数梯度、一步 AdaGrad 后的参数和累积量。

固定参考源码身份检查和专项测试已通过。修订版 `verify` 通过
9 项检查（459.6 s），1,828 项测试通过，1 项既有忽略。完整日志
位于 `artifacts/c02-gpu-appearance/review-final/g-verify.log`。
Elon 于 2026-12-12 在项目群 #134 确认两项阻断关闭，复审放行。
