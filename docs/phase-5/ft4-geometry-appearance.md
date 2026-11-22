# FT4 活性 geometry appearance

参考版本为 `9a24f09927944a795e7ba1bd8243a625bf419479`。本切片继承
[FT4 RGB 路径](ft4-native-appearance.md)。

`TrainerCore.cpp:1482` 根据 sidecar、监督权重和有效学习率分别启用 depth 与
normal grid。默认 `(8,8,4)` 对应 `[L,H,W]=[4,8,8]`，两路都按训练 post
frame 分槽。`EngineBilagrid.cpp:226` 初始化 depth 双通道 grid 和逐帧标量，
normal 使用三通道 grid。两种校正都作用于 GT，先于 `EngineLoss` 计算监督损失。
3DGS 的预测法线来自渲染深度，`EngineLoss.cpp:567` 和 `:877` 分别执行
深度到法线的前向和反向传播。

无 warp 的 pinhole 深度输入以 PNG16 保存，零值表示缺失。
`EngineCommon.h:227` 将整数直接转换为浮点，`EngineSetup.cpp:165`
在输入采用轴向深度时将其转换为沿射线的距离。`EngineBilagrid.cpp`
按图像计算深度 grid 的标量并写入对应训练相机槽。grid 对修正后的 GT
计算梯度，预测侧梯度经渲染深度回传。`per_pixel_losses.slang:387`
使用有效像素上的 Pearson 统计量，方差乘积加 1 后再取平方根。

`DataManager.cpp` 分别确定 RGB、深度和法线的分组尺寸。参考在 GT
自身分辨率上应用网格，再由 loss 对齐采样。tiny 对照的三个平面均为
64×48，可直接比较同尺寸路径。`EngineCommon.h:209` 将 RGB8 法线
各通道转换为 `value / 127.5 - 1`，后续归一化由 loss 和网格处理。

先用 tiny COLMAP fixture 和现有 16 位深度、8 位法线图构造有效输入。用固定
C++ CLI 对照开关组合，再验证 Rust 的端到端训练、梯度与状态提交。

## C++ 真实 GPU 基线

使用 tiny COLMAP 的 64×48 图像和现有深度、法线 fixture，分别打开 depth
和 normal 监督。两路在 geometry grid 开或关的配置下各完成 4 步，
退出码均为 0。日志保存在 `artifacts/ft4-cpp-{depth,normal}-grid-{true,false}*`。

额外保存 depth 路径第 1 步和第 4 步的完整 C++ `state.tar`。两个检查点均含
`eng.bg.depth.grids.npy`、`eng.bg.depth.scalars.npy` 和
`eng.bg.depth.accum.npy`。第 1 步的 grid 与 accum 文件哈希相同，第 4 步
的两项均已改变，标量在这组输入保持相同。对照文件位于
`artifacts/ft4-cpp-depth-state-{1,4}/`。

法线路径第 4 步的 `state.tar` 保存于 `artifacts/ft4-cpp-normal-state-4/`，
包含 `eng.bg.normal.grids.npy` 和 `eng.bg.normal.accum.npy`。

直接读取检查点的 FP32 张量得到如下基线。

| C++ 张量 | 第 1 步非零项 | 第 4 步非零项 |
|---|---:|---:|
| 深度 grid | 0 / 512 | 512 / 512 |
| 深度 AdaGrad accumulator | 0 / 512 | 512 / 512 |
| 法线 grid | — | 735 / 768 |
| 法线 AdaGrad accumulator | — | 735 / 768 |

深度标量在两个检查点均为 `0.004653529264032841`。监督权重遵循
`TrainerCore.cpp:520` 的 `step > supervision_warmup`，因此要检查训练入口
对参考第一个迭代的步号映射。

## Rust 深度 Metal 初测

正式训练入口使用同一 tiny COLMAP fixture，FP32、cap32、SH1、seed 42。
启用与关闭深度 grid 均提交 4 步，进程退出码均为 0。

| Rust 深度 grid | 第 1 步总 loss | 第 4 步总 loss |
|---|---:|---:|
| 开 | 0.67669942 | 0.67223256 |
| 关 | 0.67759217 | 0.67258597 |

配置和日志在 `artifacts/ft4-rust-depth-grid-{true,false}.*`。
这组数字来自初版接线，用于证明端到端路径可运行。随后核对深度
监督 warmup、C++ 标量与更新、sidecar 预算和失败后重试。

## 深度修订复测

Cursor 补上了 PNG16 读取的大小和形状校验、sidecar 路径及临时载荷
计费，以及和训练步一起发布的逐帧标量。Rust 定向测试复现了 C++ 深度
标量的 FP32 位模式 `0x3b987ca2`。15 项深度单元测试和 1 项 CPU worker
测试通过，涉及无效输入、文件变化、网格暂存与回滚。

修订版在 Metal 上重复两档实验，各提交 4 步，退出码均为 0。末步总 loss
分别为 `0.67222617`（开网格）和 `0.67181242`（关网格）。完整事件见
`artifacts/ft4-rust-depth-repaired-grid-{true,false}.stdout.log`。

固定 C++ 在同时加载深度和法线时，geometry grid 的开关两档也各提交
4 步，退出码均为 0。日志见 `artifacts/ft4-cpp-depth-normal-grid-{true,false}*`。

## Rust 深度与法线训练

正式训练读取与渲染分辨率一致的 PNG16 深度和 RGB8 法线，支持无 warp
的 pinhole 3DGS、FP32 和单尺度损失。每种监督可单独使用，也可同时使用。
两路网格各自应用于 GT，其参数梯度和 AdaGrad 状态随训练步发布。
预期射线深度的梯度进入原有 raster VJP。深度和法线按各自的峰值准入，
每路完成网格 VJP 后释放临时平面，然后进入下一路或 RGB 反传。
第一步保留深度尺度，监督按参考 warmup 生效。

`fixtures/images/ft4_geometry_depth_64x48.png` 和
`fixtures/images/ft4_geometry_normal_64x48.png` 已纳入 fixture 清单。
同尺寸输入和定向回归可在干净检出时运行。多尺度 geometry、GT 异尺寸
采样和 median normal 仍待验收。

## Metal 最终短训

深度、法线和两种监督共同运行的三组配置，各在网格开关两档运行 4 步。
六次均使用 seed 42，提交 4 步并以退出码 0 结束。主机和设备预算各为
512 MiB。六次的首步总 loss 均为 `0.57669496`，与该步关闭监督的调度一致。

| 监督 | 网格开启的第 4 步总 loss | 网格关闭的第 4 步总 loss |
|---|---:|---:|
| 深度 | 0.67222618 | 0.67134921 |
| 法线 | 0.58448126 | 0.58455866 |
| 深度与法线 | 0.68448008 | 0.68438740 |

`artifacts/ft4-metal-final-*-grid-*` 保存了退出码和训练事件，
`artifacts/ft4-geometry-final-binary.sha256` 记录了运行的二进制。
C++ 控制台记录的是 RGB loss，Rust 表中使用包含监督项的总 loss。
端到端验收比较提交步数和活性路径，标量与梯度另由定向测试核对。

## q1 与活性几何监督

固定 C++ 和 Rust Metal 在同一 64×48 fixture 上启用 RGB appearance、深度与
法线监督、q1 和 fused 请求，分别跑几何网格开、关两档。四次均完成 4 步，
退出码均为 0。Rust 使用 seed 42，fused 请求执行显式 split。两端保持
`progressive_splat_budget=true`、`progressive_resolution=false`，预算调度不激活。

| 几何网格 | Rust 第 4 步总 loss | C++ 第 4 步 RGB loss |
|---|---:|---:|
| 开 | 0.68448457 | 0.5969 |
| 关 | 0.71376725 | 0.5969 |

两端记录不同的 loss 分量，本次依据为同一配置的执行覆盖。C++ 记录因 q1
和几何监督保持活性而补足全尺寸 Truck 缺失 sidecar 的组合。Rust 首次遇到
未激活渐进预算的准入误判，显式关闭该标志后在第 2 步遇到 FP16 小值拒绝。
修复复用 FT2 的准入规则，并按参考 `Half.h` 保留 binary16 次正规值与
带符号零舍入。参见 [FP16 存储](native-image16.md)。原始失败与复跑日志、
配置、二进制哈希在集成工作树 `artifacts/ft4-ft6-q1-geometry-codex/`。

## 完整门禁

设置 `SPIRULA_REQUIRE_RENDER_GPU=1`，使用固定 C++ 参考仓库和原尺寸 Truck，
执行 `cargo run --offline -p spirula-xtask -- verify`。最终通过 **9/9** 项，
耗时 **402.4 秒**。首轮仅格式检查失败，统一格式后完整复跑。日志为
`artifacts/ft4-geometry-final-verify.log`，源文件及 fixture 清单为
`artifacts/ft4-geometry-final-source-files.sha256`。
