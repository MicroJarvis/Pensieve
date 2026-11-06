# P5-F02：loss 与 Adam 一步更新

状态：**进行中**。基线 `9ffb71f`，owner `spirula-train`。

本页描述当前已有实现；完整参考策略的后续要求由
[复刻计划 S00–S11](spirula-3dgs-parity-plan.md) 定义。当前功能状态为主计划
唯一的 P5-F02。基础 loss/Adam 测试不能关闭新增的配置/初始化/策略覆盖门禁。

显式注入非默认 `LossOptions` 时，`rgb_loss` 对每个输出像素计算 mean RGB L2，
并可选加入 alpha、expected-depth 平方项，返回与 P4-F08 兼容的 `PixelGradient`。
生产 CPU/GPU step 使用默认 `LossOptions` 时，会从已签名 `TrainPlan.config` 解析
原生 RGB/YUV 与 L1/L2/SSIM 权重。新 schema-5 的 GPU step 经
[GPU loss 接线](worker-gpu-loss.md)生成 `PixelGradient`；CPU reference 与历史
schema 的 GPU step 保留有界 CPU composition。设备常驻及完整 alpha/geometry
监督仍未完成。损失调用预算先扣除模型、Adam、汇总梯度、request、saved forward
和 f64 target 的实际保留容量；默认损失在转换前联合预检两个 f32 staging buffer
与完整计算图，采用可失败的预留并每 4096 像素检查取消。显式诊断损失也检查
输出梯度预算。CPU forward 使用同一剩余预算，但 CPU backward/update 的完整
峰值门禁仍开放；不据此声明全进程内存上界。LPIPS 属于评估项，不因本页的 RGB loss 支持而被声明可用。

`AdamState` 为每个 full-source 参数保存 14 个一阶和二阶矩，执行 bias
correction、分组学习率和四元数归一化。更新先复制候选参数；梯度、选项、
取消和新参数检查通过后才发布参数和 step，失败不会发布部分参数。P5-F03
增长/剪枝必须迁移这些状态。

`CpuTrainingStep` 串联 RGB8 batch → CPU training forward → loss → CPU raster
VJP → CPU projection VJP → Adam，并复用 P5-F01 的 `TrainingStep` 边界。
`GpuTrainingStep` 已串联真实 GPU forward → GPU loss → GPU raster/parameter VJP → host
Adam；模型在步骤间通过现有资源边界重新上传，尚未做持久 device model buffer。
早期 CLI train/resume 已接入该路径；它不证明正式 eval、完整配置执行和
Spirula 策略对齐。CPU/GPU step 会在前向前拒绝与 Adam committed step 不一致的
`StepSchedule`；生产构造器使用默认 `AdamOptions` 时，会从已签名
`TrainPlan.config` 消费 means/scales/quaternion/opacity/DC 学习率，并按
`step/lr_max_steps` 与 final-LR 做几何调度。显式注入的 `AdamOptions` 仍保留为
诊断/测试覆盖。参考 Riemannian quaternion update、完整 SH warmup、正则、默认
量化和持久 device model buffer 待补齐。

`run_gpu_dataset` 已提供从 `ParsedDataset` 建立 TrainPlan、点云初始化、执行
GPU batch 训练并返回 portable 参数的入口；`render_gpu_parameters` 可用同一
参数重新生成 GPU `CompositeImage`，供 CLI/UI 接入。当前 API 仍不写 checkpoint，
也不持有 application session。

测试覆盖 loss 与 pixel VJP、Adam 首步和四元数归一化、非有限梯度、取消无发布，
以及微型数据集的一步 CPU 和真实 Metal GPU forward→loss→VJP→Adam 调度。
可见合成场景另验证 L1/L2 配置两步后的 loss、参数和 moments 均有差异；
真实 GPU forward 后的损失预算失败保持模型/Adam，释放全部 device allocation，
补足预算可从同一 step 重试。1×1 单元测试覆盖 staging+graph 精确预算及少 1 字节
拒绝、取消优先和非法输入形状。
单文件 checkpoint 和早期 CLI 入口已有；仍需按复刻计划补齐真实预算/初始化、
完整 loss/schedule/appearance/量化/GPU 常驻及逐阶段参考证据后才能完成。

以下是原实现的历史门禁，不是本次计划或新策略覆盖的验收：固定参考 checkout、
Apple M5 Max / Metal、`wgpu 30.0.1`，
`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify` **8/8（81.8 s）**；
workspace tests、真实 GPU、隔离 CLI/package、fmt/check/clippy/diff 全部通过。
