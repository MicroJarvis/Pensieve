# P4-F07：训练前向状态与索引契约

状态：**已完成**。Owner：`spirula-render`。入口为 `CpuTrainingForward` 和
`GpuTrainingForward`，`TRAINING_FORWARD_CONTRACT_VERSION = 2`。初始 CPU
实现 tip `d76078e`；2026-10-31 验收补齐真实 GPU 保存路径与请求身份检查。

## 参考和执行路径

复用 P4-F03 至 P4-F05 的投影、tile、排序和合成约定。C++ 固定参考为
`9a24f099…`，`engine/EngineForward.cpp` 与
`kernels/raster/RasterizationEval3DFwd_kernel.cuh:145-322`。不实现 loss、
参数 VJP、优化器或 application worker。

CPU 训练前向与公开 CPU preview 完全一致；GPU 训练前向复用
`GpuCompositor` 的同一次真实 projection → scan → emission → radix →
composite 调用，保存该调用的中间结果，浮点图像与公开 GPU preview 完全一致。
GPU 阶段仍经 host readback 交接，返回时 GPU buffer/staging 已释放；这是
有界的正确性基线，尚不是 device-resident 训练路径。

## 状态和生命周期

`TrainingForwardState` 拥有中间结果和浮点图像，不复制调用者场景：

- 私有 SHA-256 digest 绑定相机、位姿、所有场景参数、模式和阈值；反向拒绝
  同数量但内容已变的请求，避免旧投影和新颜色混用。
- `visible_to_full` / `full_to_visible` 是投影候选到完整场景的映射，
  `NO_SOURCE` 表示被裁剪；“visible”不保证该 splat 最终贡献像素。
- `TileBins` / `SortedRaster` 仅在 `ForwardStatePolicy::Save` 保留。
- `CompositeImage` 保留浮点 RGB、T、alpha、expected/median depth。
- `ForwardStatePolicy::Recompute` 丢弃中间结果。再次运行相同 request/options
  可重算；`TrainingForwardState::recompute` 是 CPU Save 重算入口。
- `retained_host_bytes` 按实际 Vec capacity 核算；克隆重新核算新容量。
  `validate` 检查版本、尺寸、索引双射、映射/投影一致、阈值、有限像素、
  中间结构和保留字节计数。

沿用 `SplatSet` 的非空场景契约；零 splat 输入仍被领域入口拒绝。全量被裁剪
时，紧凑映射为空、全量映射全为 `NO_SOURCE`，GPU 合成 shader 写出背景。

## 资源和取消

执行前以 `N`、`P_upper=min(N*T,max_pairs)`、tile 数 `T` 和像素数 `M`
保守预检阶段峰值与最终状态。retained 上界包含双份 F03 Vec 增长余量、
F04 pairs/ranges/pixels、浮点图像和两份映射；Recompute 只计图像和映射。
整个调用的 `composite.max_host_bytes` 还包括阶段 scratch，不能只检查返回值。
预算不足在进入投影/排序/GPU 分配前拒绝；嵌套阶段预算保留映射开销。

`run_cancellable` 在入场、阶段交接与返回前检查取消；CPU 合成逐行检查。
CPU tile/sort 阶段本身不可抢占，GPU 已提交工作沿用有界 wait/owner 回收契约，
取消不发布部分状态。无额外持久化产物或后台队列。

## 验收证据（2026-10-31）

唯一完整门禁：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`。
GPU 测试必须在允许访问 Metal 的环境执行；本机沙箱内 `EnumerateEmpty`，
沙箱外设备诊断确认 Apple M5 Max / Metal、wgpu 30.0.1。

定位测试：`cargo test -p spirula-render --test p4_f07_training_forward -- --nocapture`。
真实 GPU 3/3：保存状态/CPU/preview 对照、全裁剪背景、取消和 host/state/GPU
预算拒绝后重试。CPU forward 4/4：映射、Save/Recompute、预算、克隆与元数据。

160×120、65 sources（64 candidates）、19200 pairs：retained **2009840 B**，
host 阶段上界 **3601944 B**，GPU 阶段上界 **1860544 B**，CPU f64 与 GPU
f32 最大绝对误差 **6.634630973501032e-7**（RGB/T/expected/median；容限
`2e-5`）；GPU preview 像素逐位相等。返回后 GPU current/pending 均为零，
Save 丢弃和 Recompute 均经测试。字节为 buffer/staging/Vec payload 记账，
不代表设备整体显存或进程 RSS；不作性能优化或训练吞吐声明。

完整门禁结果见 [Phase 4 README](README.md) 的验收补齐记录。
