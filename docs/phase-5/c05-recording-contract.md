# C05 批量录制契约

基线为已验收的 C04 提交 `b1273c1`。Tengfei Jiang 在项目群 #256 正式批准此契约。

## 现有边界

- 固定 C++ 参考 `VulkanRuntime.cpp:267` 在复用命令缓冲槽前等待其上次提交。`VulkanRuntime.cpp:313` 结束录制并将提交值与槽绑定，`VulkanRuntime.cpp:456` 单次同步传输保留提交与等待。Rust 继续通过自身资源账本执行这些生命周期约束。
- `spirula-render/src/native.rs:1262` 的正式设备前向入口在启动时拒绝非空未提交队列。`spirula-render/src/gpu_raster_vjp.rs:584` 已有 C04 的设备 loss 到光栅反向衔接条件，适用范围由该路径的现有条件限定。
- `spirula-gpu/src/pipeline.rs:1841` 的设备渲染派发按 family、shader 版本和绑定布局准入。`:2151` 校验资源所属 context 和 generation。`spirula-gpu/src/resource.rs:2089` 与 `:2257` 分别负责提交和等待。
- `spirula-render/src/gpu_tiles.rs` 的扫描与 emission 之间已有容量同步点。C05 保留这个同步点，直到后续切片证明可以在设备端先验证容量，再允许 emission 和下游写入。

## 已批准的入口边界

1. `spirula-gpu` 增加受限录制作用域，由已有训练 owner 从空的未提交队列开启，独占借用同一 `GpuContext`。作用域只接受已批准的窄调度操作，携带 context、generation 和资源角色信息。
2. `spirula-render` 增加采用该作用域的窄录制入口，复用现有 family、版本、布局和容量准入。旧前向入口及其空队列检查继续适用于现有调用方。C06 再将正式训练接到新入口。
3. 作用域的成功出口提交一次并交回受管提交句柄。等待、读取和状态发布继续由 owner 按资源完成状态依次执行。取消、录制失败和提交失败由 owner 清理相应资源，已提交资源由账本保留至完成。
4. 跨 context 或 generation、错 family 或布局、队列非空、容量不足及提交未完成均须有独立拒绝测试。容量拒绝测试同时核对 emission 与候选模型写入。`wgpu` 类型留在 `spirula-gpu`，现有公开签名和缓冲布局继续适用。

## C05 实现

`GpuContext::begin_training_recording` 从空队列取得独占借用，并要求已确认先前提交完成。`TrainingRecording` 当前只录制投影 tile 的块内 scan、块间前缀和与 emission，使用 `projection-tiles` v4/layout 2。录制前先检查管线来源、记录缓冲、代际、派发范围与峰值，再用同一 WGSL 模块中的独立入口核对每行计数。验证和发射使用同一记录缓冲与参数缓冲，并共用发射区间算法。验证提交仅回读计数，每源四字节，确认实际总数、调用方声明和输出容量后才分配输出并录制发射批次。`SubmittedTileEmission::wait` 在成功等待后才向调用者交出结果，超时仍可等待同一提交。

`NativeRenderer::forward_gpu_with_recorded_tile_emission` 是供后续集成的独立入口。投影元数据同步完成后分别检查 pair 数量、裁剪到图像边界的正向 raster 工作量，以及按完整宏块面积计算的反向访问上界。旧前向入口继续沿用原有录制与同步规则。C06 负责更大的整步合批和训练入口接入。

专项验证包括跨代、跨上下文、错管线布局、非空队列、输出容量与正数预算不足、录制后取消、提交失败、提交后的验证失败以及等待超时重试。真实 Metal 用例比较新旧入口图像和跨块发射顺序。另验证低报计数、网格宽度错配，以及 1×1 图像单宏块反向预算不足的拒绝路径，核对发射阶段、队列及模型缓冲字节。
