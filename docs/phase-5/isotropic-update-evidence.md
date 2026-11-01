# S05/S08：各向同性种子的 VJP→更新敏感性证据

状态：P5-F02 仍为当前。该记录定位现有 Rust 路径的一个数值放大机制，不代表
参考实现已对齐，也不完成默认种子的训练/恢复验收。没有修改生产 shader、
Adam 参数、阈值或最终 PSNR/耗时目标。

## 受控实验

代码基线 `49fe870353033320a2b0eb8c4b78890e6ee5ecb9`，tracked diff 为空。
macOS 27.2 / Apple M5 Max / Metal，Rust 1.99.0。tiny-colmap 的四个种子保持
现有统一 log-scale `[-1,-1,-1]` 和 WXYZ identity rotation。诊断只调用现有
公开训练、渲染、检查点 API；无替代 kernel、CPU 梯度填入 GPU 或参考运行时。

1. 对同一 step-one 模型分别继续原 context、直接复制参数/moments/sampler
   到新 context、保存/读取后由生产入口在真实搬迁的数据上继续。
2. 固定一次真实 GPU forward 和 pixel loss gradient，多次运行 GPU raster VJP。
   对每份 raster 梯度，重复 GPU projection VJP，并用 CPU f64 projection VJP
   处理**相同的 GPU raster 梯度**。
3. 将这两份参数梯度分别交给相同初始 Adam 状态和相同现有默认 options。
   在首次更新前的精确各向同性状态和 step-one 状态各做四次。

归档样本结果：

| 对照 | 实测最大绝对差 | 含义 |
|---|---|---|
| 不经序列化的新 context 继续 vs 原 context | quaternion `7.6305e-4`，其它组 ≤ `1.77e-10` | 大差异不要求经过检查点序列化 |
| 保存/恢复继续 vs 原 context | quaternion `5.0296e-4`，其它组 ≤ `1.77e-10` | 默认种子恢复轨迹仍未通过 |
| 初始各向同性、相同 raster 的 GPU vs CPU 投影旋转梯度 | GPU 可为 `±1.4901161e-8`；CPU 约 `2.78e-17` | f32 投影算术在应接近零的旋转方向留下残差 |
| 同一份 raster 输入重复 GPU projection | 8/8 对逐元素完全相同 | 此阶段无随机状态或并行归并；输入变化在上游 |
| 初始梯度经同一 Adam 后的 GPU/CPU projection 路径 | quaternion `5.98412e-4`；其它组 ≤ `7.78e-16` | 单独的较小 VJP 绝对误差不能保证一步更新接近 |
| step-one 参数写/读 | 参数 ≤ `2.22e-16`；参数及 moments 非完全相等 | lossless 状态 round-trip 还须单独解决；不是大差异的必要条件 |

不同采集的数值会变化；本表是一个归档样本，不是新的通用容差。诊断程序退出
0 表示采集完成及身份/恢复入口断言成立，**不表示默认轨迹等价通过**。

## 放大机制与参考边界

精确各向同性协方差 `R (s² I) Rᵀ = s² I`，理想旋转导数为零。当前
`projection-vjp.wgsl` 经 f32 矩阵乘法和四元数切向投影计算该导数；CPU f64
对相同 raster 输入给出接近零的结果。上游 raster 使用已公开的 f32 CAS
归并策略，其输入顺序误差会改变后续的近零抵消结果。

现有 Rust 首步 Adam 对某个分量的更新幅度为
`lr * g / (abs(g) + epsilon)`。将实测 `g=1.4901161e-8`、当前
`rotation_lr=1e-3`、`epsilon=1e-8` 代入即得约 `5.98412e-4`，与实测吻合。
因此已经定位到 VJP 近零残差与现有优化器组合的放大机制；不据此声称所有
多步误差、所有设备或原生参考的数值差异均已解释。

固定参考 `9a24f099` 的 `src/shaders/projection_utils.slang` 区分单位四元数
的旋转矩阵函数和调用者归一化语义；
`src/backend/vulkan/shaders/optim_geometry.slang` 在加入 data/reg gradient 后、
更新 moments 前做切空间投影，再归一化更新结果；同目录 `optim_quant.slang`
声明 `kAdamEps=1e-15`。当前 Rust 的投影 VJP、host Adam 及常数不是这套完整
执行图。不能只换 epsilon、增加经验截断或把残差清零就宣称参考等价。

## 接下来必须实施的门禁

- S05/S08 联合检查 raw/tangent gradient 的表示和投影阶段、moments、delta、
  new-value；覆盖各向同性、近各向同性、各向异性、identity/随机 WXYZ、
  零/极小/普通梯度，以及实际 LR/epsilon/正则组合。CPU 理想不变性和原生参考
  重复分布分别报告；不要求原生 f32 天然位级确定或绝对零更新。
- 在固定 pixel gradient、固定 raster gradient 和完整 backward 三层分别重复，
  保存归并策略、输入张量、原生及 Rust 重复误差、更新放大和短程轨迹。
  依据原生实测冻结各阶段门禁；单个宽松 VJP 阈值不能关闭组合更新门禁。
- S18 先核对每个参数/moment/counter/RNG 的存储与读取是否精确保留要求的位，
  然后验证新进程继续。保留 schema1 reader；不能无迁移证明地改变全局 JSON
  数字读取、重签旧计划摘要或把“读成功”提升为 lossless 恢复。
- 对应参考初始化、梯度表示和优化器对齐后重跑默认种子失败样本；完整
  [复刻计划](spirula-3dgs-parity-plan.md) 的质量/时间/恢复要求保持不变。

## 可核对的归档

本地 benchmark 结果集中的不可变采集 ID：
`2026-11-02/isotropic-update-audit-20261102T011334`。
`manifest.json` SHA-256：
`24e487e1bf37cecbf4c91c6f6fef954cdcc1b50fcc981cf23169429a0f46b465`。
归档含诊断调用者源码/Cargo.lock、命令、代码 tip/工具链/适配器、原始日志、
实际 tiny 输入、step-one plan/checkpoint、原始 f64 参数位和 shader 副本。
大产物不进入 Git。其环境变量要求真实 GPU，所有本次采集进程已经退出。

本记录及计划修改的验证：

```sh
SPIRULA_REFERENCE_REPO=<clean pinned reference checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

2026-11-02 同机 **8/8 通过，128.0 秒**；文档一致性为 75 features、
74 files、406 links、26 error codes。另独立复算归档中 17 个文件的长度与
SHA-256 全部一致，原始参数 payload 为 4×14×f64。工作区门禁验证现有代码
与文档一致，未将诊断采集成功改称参考训练或默认恢复等价通过。
