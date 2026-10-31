# P4-F07：训练前向状态与索引契约

状态：**已完成**。Owner：`spirula-render`。代码入口为
`CpuTrainingForward`，公开契约版本为
`TRAINING_FORWARD_CONTRACT_VERSION = 1`。

本功能固定训练前向的状态边界，不实现 loss、VJP、优化器或 application
worker。它复用 P4-F03 至 P4-F05 的 CPU reference 管线，因此后续反向路径
可以使用与预览相同的投影、tile、排序、覆盖和浮点合成结果。

## 状态布局

`TrainingForwardState` 不拥有调用者的 `RenderRequest` 或场景；它只拥有本次
前向生成的中间结果和浮点图像：

- `visible_to_full`：可见 splat 的紧凑索引到完整场景索引；
- `full_to_visible`：完整场景索引到紧凑索引，`NO_SOURCE` 表示被裁剪；
- `TileBins` 和 `SortedRaster`：仅在 `ForwardStatePolicy::Save` 下保留；
- `CompositeImage`：浮点 RGB、transmittance、alpha、expected depth 和 median depth；
- `retained_host_bytes`：按 Vec capacity 和元素布局核算的最终保留字节数。

`ForwardStatePolicy::Recompute` 只保留图像和索引元数据；调用
`TrainingForwardState::recompute` 或重新调用 `CpuTrainingForward::run` 可得到
保存中间状态。状态在构造和公开 `validate` 入口均检查版本、尺寸、索引双射、
中间 buffer 结构和预算。

## 验收

```text
cargo fmt --all -- --check
cargo test -p spirula-render forward -- --nocapture
cargo clippy -p spirula-render --all-targets --all-features -- -D warnings
```

覆盖项包括：

1. 训练前向浮点图像与公开 CPU preview compositor 完全一致；
2. 一个可见 splat 与一个相机后 splat 的 visible/full 映射；
3. Save/Recompute 生命周期和重算一致性；
4. 保留状态预算不足时的稳定拒绝。

GPU 前向 buffer 的保存与 GPU VJP 属于 P4-F08 至 P4-F10；本功能不把 CPU
reference 结果冒充 GPU 训练完成。
