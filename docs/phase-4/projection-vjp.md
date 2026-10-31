# P4-F09：投影与 SH 参数反向传播

状态：**已完成**。代码 tip `8cde820`。Owner：
`spirula-render`，`spirula-gpu` 只承载新的窄 dispatch 家族。前置验收修复
已合入 main，tip `01367cb`。公开入口 `CpuProjectionVjp` /
`GpuProjectionVjp`，`PARAMETER_VJP_CONTRACT_VERSION = 1`。

## 固定参考和可执行范围

参考固定 commit `9a24f099…`：

- `shaders/primitive_3dgs.slang:62-99,481-513`：透视协方差投影、Jacobian
  clamp、相机变换与 `normalize(quat)` / `exp(scale)`。
- `shaders/projection_utils.slang:72-123`：wxyz 四元数旋转和尺度协方差。
- `shaders/harmonics.slang:1056-1073`：SH 颜色加 0.5 后只做下限 clamp。

可执行范围与当前 render request 相同：3dgs、无畸变 pinhole、linear RGB、
SH0。更高 SH 次数/畸变/其他 primitive 显式 `SP-INP-004`，未扩大能力声明。
SH0 与 view direction 无关，其 viewdir→mean 导数为零；将来支持更高 SH
时必须另补方向链，不可沿用此处的零导数。

## 数学和接口

`CpuProjectionVjp::run(request, raster_gradients, options)` 消费任意投影空间
adjoint；调用方负责在匹配的 request 点串联 raster VJP。入场验证请求模式、
完整场景长度、尺寸、源索引和有限 adjoint。`run_cancellable` 增加取消 token。
GPU 对应入口增加 context 和显式 GPU budget，不会以 CPU 结果填充 GPU 输出。

输出 `ParameterVjpOutput` 按完整源顺序保存 `ParameterGradient`：
mean3、rotation wxyz4、scale_log3、opacity_logit1、dc3。被裁剪源由上游
传零 adjoint，此处输出全零。零梯度不改变索引。相机是常量，不优化位姿。

透视路径使用 `B=J*view*R*diag(exp(scale_log))`，`C=B*B' + 0.3I`。
packed covariance 的 xy 只有一个标量，矩阵 adjoint 的两个非对角元素各取
`g_xy/2`。`gB=2*gC*B`，继续传播至 J、相机位置、R 和 log-scale。
J 的边界与生产前向一致，未饱和区域传播完整位置依赖，饱和区域只传播深度
分母；恰在 kink 取零 clamp 导数，有限差分样本远离该边界。
ray depth 的位置导数单独累加，并经 view 转置回到世界坐标。

旋转在当前单位四元数上回传 normalize 导数 `(I-qq')*gq`；GPU 另除以
打包后四元数的模长。优化器须在每次更新后重新归一化。当前场景类型保存
单位四元数，不声称恢复原始导入四元数的任意模长。opacity 乘 sigmoid
导数，SH0 乘 `SH_C0` 并遵守颜色下限 clamp；极端饱和 logit 的链为零。
非有限/溢出的有效投影或梯度返回 `SP-INP-003`，不发布部分输出。

## GPU 边界、预算和失败语义

`GpuContext::dispatch_projection_vjp` 仅接受 `projection-vjp` v1、layout1、
`parameter_vjp` entry。沿用经过验证的 uniform16 + storage-read +
storage-read-write 三 buffer ABI；新增能力不暴露任何 `wgpu` 类型。
shader 位于 `crates/spirula-render/shaders/projection-vjp.wgsl`。
一个 invocation 处理一个完整源，不使用 atomics、subgroup 或 f16；无跨源
写竞争。设备浮点/FMA 差异仍按容差验证，不承诺跨设备逐位相等。

GPU 输入 `128+128N` B、输出 `64N` B。预检阶段峰值：
GPU `2*input + 2*output + 4096` B；host `2*input + output + retained + 4096 + 2*shader_source_bytes` B。
CPU reference 的 host 上界为 `retained+4096` B（固定 nalgebra 栈矩阵）。
输入 request/raster adjoint 属于 caller-owned，不重复计入；host/GPU 预算、
context 剩余预算、storage binding 和 dispatch limit 在打包/分配前检查。
场景、颜色和 adjoint 的 f32 overflow/非零 underflow 在 GPU 分配前拒绝。

取消在入场、打包、dispatch 前及 readback/解码期间检查；不发布部分梯度。
未提交错误只清理自身 pending；已有外部 pending 拒绝且保持不变。
已接受提交 timeout 返回 `SP-GPU-003`，context 保留 in-flight 资源，owner
须调用 `wait_retained_submissions` 完成回收后再重试，不能提前释放资源。
shader 每源显式写输出和 status，非有限结果稳定失败。无文件写入或后台任务。

## 数值和资源证据（2026-10-31）

入口定位：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-render
--test p4_f09_projection_vjp -- --nocapture`，**10/10** 通过。
真实设备 Apple M5 Max / Metal，wgpu 30.0.1。

17×9、3 个源（含一个 behind-camera）、旋转/平移后的相机、各向异性尺度、
非平凡四元数、混合 RGB/alpha/expected-depth 目标；每个源的 14 个存储参数
分别中心差分。相同测试另在 covariance Jacobian clamp 的两侧饱和区运行。

| 路径 | eps | 容差 | 最大绝对误差（普通 / 正侧 / 负侧） |
|---|---|---|---|
| CPU f64 | 1e-5 | `3e-6+3e-5*abs(reference)` | `7.991644053982616e-9 / 1.0651996840138622e-8 / 1.3805025567137363e-8` |
| GPU f32 | 1e-5（CPU f64 FD reference） | `2e-4+2e-4*abs(reference)` | `2.73824639407394e-6 / 6.317607585515361e-6 / 2.4147957446984947e-6` |

三源 retained 为 **616 B**，CPU host 上界 **4712 B**，GPU host 上界
**5928 B**，GPU accounted 上界 **5504 B**；1 次真实 dispatch。
同一次 warmed-context 样本 encode 0.397208 ms、submit/wait/map 0.734500 ms；
首次 pipeline 编译样本 encode 92.491375 ms。此为 wall-clock 样本与 payload
记账，不代表正式性能保证、GPU timestamp、设备整体 VRAM 或进程 RSS。

还覆盖 65 源的非 workgroup 整除顺序、SH0 clamp/viewdir、四元数径向零梯度、
饱和透明度、非有限/溢出场景、非法模式/尺寸/梯度、预算与取消、shader family
隔离、外部 pending 保留、已提交 timeout→wait→回收→重试、shader range
错误和 submit 失败重试。完成/已回收后 current/retained/pending 均归零。

尚未实现 GPU raster VJP 与跨 tile refinement 统计；P4-F10 须串联完整 GPU
前后向并验收，之后才能进入 P5-F02 的 loss/Adam 一步更新。

完整门禁 **8/8（90.1 s）**，见 [Phase 4 README](README.md)。

P4-F10 预算审计补计 WGSL source pack，三源 GPU host 上界由初始 5928 B
改为 **15216 B**；GPU/数值执行行为不变。
