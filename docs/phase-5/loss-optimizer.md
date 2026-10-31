# P5-F02：loss 与 Adam 一步更新

状态：**进行中**。基线 `9ffb71f`，owner `spirula-train`。

`rgb_loss` 对每个输出像素计算 mean RGB L2，并可选加入 alpha、expected-depth
平方项，返回与 P4-F08 兼容的 `PixelGradient`。当前执行范围是 RGB L2 与可选
alpha/depth；SSIM、LPIPS、YUV 和其他参考损失仍需单独接入执行计划。

`AdamState` 为每个 full-source 参数保存 14 个一阶和二阶矩，执行 bias
correction、分组学习率和四元数归一化。更新先复制候选参数；梯度、选项、
取消和新参数检查通过后才发布参数和 step，失败不会发布部分参数。P5-F03
增长/剪枝必须迁移这些状态。

`CpuTrainingStep` 串联 RGB8 batch → CPU training forward → loss → CPU raster
VJP → CPU projection VJP → Adam，并复用 P5-F01 的 `TrainingStep` 边界。
`GpuTrainingStep` 已串联真实 GPU forward → GPU raster/parameter VJP → host
Adam；模型在步骤间通过现有资源边界重新上传，尚未做持久 device model buffer。
训练命令仍未接入 CLI。

`run_gpu_dataset` 已提供从 `ParsedDataset` 建立 TrainPlan、点云初始化、执行
GPU batch 训练并返回 portable 参数的入口；`render_gpu_parameters` 可用同一
参数重新生成 GPU `CompositeImage`，供 CLI/UI 接入。当前 API 仍不写 checkpoint，
也不持有 application session。

测试覆盖 loss 与 pixel VJP、Adam 首步和四元数归一化、非有限梯度、取消无发布，
以及微型数据集的一步 CPU 和真实 Metal GPU forward→loss→VJP→Adam 调度。
仍需完整 loss/schedule 支持、checkpoint 和 CLI 训练入口后才能完成。

最后一次唯一门禁：固定参考 checkout、Apple M5 Max / Metal、`wgpu 30.0.1`，
`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify` **8/8（81.8 s）**；
workspace tests、真实 GPU、隔离 CLI/package、fmt/check/clippy/diff 全部通过。
