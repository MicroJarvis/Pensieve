# P4-F08：光栅化与合成反向传播

状态：**已完成**。Owner：`spirula-render`。CPU reference 入口
`CpuRasterVjp`，`RASTER_VJP_CONTRACT_VERSION = 1`。初始 tip `4f524b4`；
2026-10-31 修正 expected-depth 导数并补齐数值和生产阈值验收。

## 参考、输入和输出

固定 C++ 参考 `9a24f099…` 的
`kernels/raster/RasterizationEval3DBwd_kernel.cuh:227-240,448-520`：
`D=C/max(1-T,1e-10)`，未夹取分母时 `dD/dT=+C/(1-T)^2`，
`dD/dC=1/max(1-T,1e-10)`。CPU reference 在分母夹取区域只传播分子导数。

`run` / `run_cancellable` 接收原始 `RenderRequest`、P4-F07 Save 状态、
每像素 RGB/alpha/expected-depth 梯度，以及调用的 `max_host_bytes`。
请求身份与状态校验在执行前完成。非有限梯度、不同相机/场景/阈值、错误长度、
损坏状态和预算不足稳定拒绝。median-depth 梯度显式返回 `SP-INP-004`。

输出为完整场景长度的 `RasterVjpOutput`，被裁剪源保留零梯度，其他源回传
线性颜色、opacity、屏幕位置、2D covariance `[xx,xy,yy]` 和 ray depth。
同时报告处理像素/层数、cutoff 跳过数、early-out 像素数、retained 字节与
call-owned host 峰值上界。source index 和有限输出有校验。

## 生产分支和资源

硬 cutoff 使用 `alpha <= cutoff` 排除，early-out 的终止层不贡献
RGB/T/expected-depth，alpha 原始值达到 `0.999` 时夹取导数为零。
未使用平滑阈值替代生产行为；排序和裁剪分支处不声称可微。

预检包含 dense gradients、颜色表、最大 tile 层数的可复用反向栈，以及
saved-state validation 的 pair bitmap；caller-owned request/state/pixel
梯度不重复记入调用预算。每像素复用同一个已定容 Vec，不随像素增加 scratch。
逐像素及每 256 个候选检查取消，取消返回错误，不发布部分梯度。

此处提供 CPU f64 参考；参数化投影链属于 P4-F09，真实 GPU 梯度聚合、
能力策略及整条 CPU/GPU 反向验收仍由 P4-F10 完成，尚未接入训练 worker。

## 数值验收（2026-10-31）

`cargo test -p spirula-render --lib vjp -- --nocapture`：9/9。

- 17×9、3 层不同深度/颜色、6 tiles，30 个投影参数分别中心差分；
  `eps=1e-5`，容限 `abs_error < 1e-6 + 2e-5*abs(reference)`。
  覆盖每个 source 的颜色3、opacity1、pixel2、covariance3、ray-depth1。
- 单层 expected-depth 的 opacity 导数为零；tiny weight 下保留分子导数。
- opacity/logit 链独立中心差分，`eps=1e-5`，绝对容限 `2e-5`。
- 生产 hard cutoff、相等 early-out、后方遮挡零贡献和 alpha clamp 两侧。
- 变更请求/损坏状态/非有限输入/取消/不足 scratch budget 的拒绝。

完整门禁及原始最大误差见 [Phase 4 README](README.md) 的验收补齐记录。
