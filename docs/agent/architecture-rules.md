# 架构规则

## 依赖方向

```text
spirula-ui ───────┐
spirula-cli ──────┼──> application/session
                  │        ├──> spirula-gpu     (P6-F07 AD-P6-F07-01：呈现帧生产)
                  │        ├──> spirula-render  (P4-F06：headless preview facade)
                  │        ├──> spirula-io      (数据集 + preview request/PNG)
                  │        ├──> spirula-train ──> spirula-render ──> spirula-gpu
                  │        └──> spirula-core
```

P1-F07 提前新增 `spirula-application`，集中维护唯一应用 session、命令准入、
取消、快照和事件；P1-F09 提供最小 CLI，P6-F01 完善集成。P6-F07 允许
application → `spirula-gpu` 窄边（仅 presentation），禁止 application/UI 直接
依赖 `wgpu*`，禁止 UI → `spirula-gpu`。P4-F06 允许 application →
`spirula-render`（headless preview facade 拥有私有 GpuContext；非 presentation
边）与 application → `spirula-io`（preview request / PNG）。训练 worker 只维护
step 调度，UI 与 CLI 只负责适配入口。不得让 UI 直接编排训练、读写检查点或
创建 GPU 管线。

## crate 职责

- `spirula-core`：领域类型、ID、数学、错误契约和纯算法；不依赖 UI/GPU/OS。
- `spirula-io`：数据集、图像、场景、检查点和导出格式；负责兼容与原子写入。
- `spirula-gpu`：`wgpu` instance/adapter/device/queue、资源、错误和 readback。
- `spirula-render`：渲染场景、相机、排序、光栅化、合成、训练前向状态、VJP 和 CPU 参考。
- `spirula-train`：训练生命周期、优化、评估、保存、恢复和进度事件。
- `spirula-ui`：Slint 界面、view model、输入校验和事件绑定。
- `spirula-cli`：命令解析和 application/session 入口，不复制业务逻辑。

## GPU 规则

GPU 功能按 kernel family 迁移。每个 GPU 算法都要有可测试的 CPU 参考路径、
输入输出契约、误差容限、资源标签和错误报告。优先使用 WGSL；需要平台能力
时通过 `wgpu` feature/limit 探测，并提供清晰的不可用结果。GPU 测试应优先
支持 headless 执行。

## 训练数据流与默认路径

- CPU 只负责配置/能力/预算准入、采样与有限输入缓存、取消、保存/评估调度、
  事件发布和显式回退决策；GPU owner 负责模型、moments/counters、量化状态、
  appearance、前向状态、梯度、评分和已准入 refinement 状态。
- 默认 `train --dataset` 路径必须尝试 GPU Appearance → Loss/SSIM → VJP →
  Update/Quantize 的设备链，并在满足准入条件时保持设备常驻。CPU appearance、
  全图/全模型往返或 staged 全量更新不得静默发生；不能准入时必须返回稳定能力/预算
  错误或记录逐步 fallback reason。
- 普通 warm step 禁止回读完整渲染图、像素梯度、全量高斯梯度、moments 或完整模型。
  只允许标量、控制状态和已声明消费者所需的小型状态；保存/评估/导出必须读取已提交
  generation，而不是在阶段之间隐式同步。
- 请求 fused 只有实际执行 fused kernel family 才能报告为 fused；执行 split 必须报告
  `split` 和原因，不能以请求标志冒充执行模式。

## 常驻、同步与计时

- 一个训练 worker 独占一个逻辑 step 的 encoder；依赖 kernel 尽量批量编码，禁止按阶段
  例行 submit/wait/map。GPU 完成和验证后才能发布 `StepCommitted`、快照、评估或保存结果。
- 容量/预算预检先于 emission、optimizer、densify、quantization 和状态发布。增长或重绑
  保留旧 generation 至 submission 完成，并用 context/generation/submission 校验句柄。
  取消、失败、设备丢失和超预算不得发布半步或复用未完成资源。
- C00 warm-step 目标为 ≤3 submit、≤2 wait、≤2 map；最终工程目标为 1–2/≤1/≤1。
  目标未达成时不得在文档或日志中宣称常驻/整步编排已完成。
- 每步记录 CPU encode、GPU timestamp（或 unavailable 原因）、queue idle、H2D/D2H、
  submit/wait/map、分配、常驻/峰值字节、执行模式和 fallback reason。重叠等待不得重复计入；
  profiler 与墙钟运行分开，C++/Rust 必须固定输入、设备、backend、身份和计时端点。

## 运行时规则

session 使用有界命令通道、类型化事件、合作式取消和可观察状态转换。检查点
与导出使用临时文件加原子替换；恢复只能从完整检查点开始，失败时报告原因。
CLI 和 Slint 必须调用同一 session 服务。

公共 `wgpu` 类型只在 `spirula-gpu` 出现；使用经真实计算切片验证的窄类型封装，
带 context/generation 校验。Slint 呈现经 application 接口（host
`PresentedFrame` → Slint `Image`）；P6-F07 固定 readback→host 回退并记录
每帧复制字节/同步点；software renderer 不得宣称 wgpu surface present 已验证。

细分的梯度、资源、背压、可执行配置和 checkpoint 门禁见
[../development-gates.md](../development-gates.md)。事件序号允许合并/丢弃后的
缺口，慢消费者通过快照/游标重同步；取消控制与 GPU worker 不等待 UI。
