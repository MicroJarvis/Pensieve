# P4-F08：光栅化与合成反向传播

状态：**已完成**。Owner：`spirula-render`。代码入口为
`CpuRasterVjp`，契约版本为 `RASTER_VJP_CONTRACT_VERSION = 1`。

本功能在 P4-F07 保存的 CPU 前向状态上执行 raster/compositing VJP。它复用
生产前向的硬 alpha cutoff、遮挡顺序和 early-out 行为；数值有限差分只作为
验证手段，不替换生产 VJP。

## 输入和输出

`CpuRasterVjp::run` 接收：

- 与 `TrainingForwardState` 相同的 `RenderRequest`；
- P4-F07 `ForwardStatePolicy::Save` 状态；
- 每个像素的 RGB、alpha 和 expected-depth 梯度；
- 有界的最终梯度 host budget。

输出是完整场景长度的 `RasterVjpOutput`。被裁剪的 splat 保留零梯度，
可见 splat 输出：

- SH0 线性颜色梯度；
- opacity 梯度；
- 屏幕位置梯度；
- 2D covariance `[xx, xy, yy]` 梯度；
- ray depth 梯度。

输出还记录处理像素、处理层、cutoff 跳过层和 early-out 像素数量，便于后续
资源与正确性对照。median-depth 梯度目前显式返回 `SP-INP-004`，避免把未验证
的离散/分段导数当作可用能力。

## 验收

```text
cargo fmt --all -- --check
cargo test -p spirula-render vjp -- --nocapture
cargo clippy -p spirula-render --all-targets --all-features -- -D warnings
```

测试覆盖：

1. 单层前向的颜色、opacity、位置和协方差梯度为有限值；
2. opacity 梯度与 logit 参数的中心有限差分一致；
3. median-depth 梯度、梯度长度和 host budget 的稳定拒绝。

GPU raster VJP、跨 tile 梯度归约和 full-index refinement 统计属于 P4-F09/P4-F10；
本功能不宣称训练 worker 或 GPU 训练已接入。
