# S00/S08：原生 fp32 优化器与实际 shader 读写时序

状态：P5-F02 仍为当前。这里固定原生优化器数值输入/输出及 Apple 平台执行证据，
本页记录更新实现前的 oracle；其后的 [Rust FP32 更新](native-fp32-update.md)
已有受限数值验收，但不提升 S08/S09/S11 或完整训练质量/耗时的验收状态。
基线为 `bc1a569`；[原生模型渲染](native-color-rendering.md)已能消费初始化 owner，
生产训练仍使用旧 SH0/f64 host Adam。

## 原始实现采集

[离线工具](../../tools/native-optim-golden/README.md)从固定
`9a24f09927944a795e7ba1bd8243a625bf419479` 的完整 `git archive` 新建源码树，
实际完成 Release Vulkan backend、i18n 和全部 shader 构建。observer 只上传数据、
调用原生 `fused_optim_3dgs_geometry`、独立 DC 和 SH/SB kernel、同步及读回；
没有复制优化算法，没有修改原仓库、生成 shader、barrier 或能力检查。

采集设备为 Apple M5 Max，MoltenVK 1.4.2 / Metal，Slang 2026.12.1，clang
Release `-O3`。运行日志实际选中 geometry 的 `.int8` module；这里该 module 与
普通、`.noint64` 和组合变体的字节相同，且非 SH 状态量化/梯度量化均关闭。
`.int8` 名称不能被解释为本组已经覆盖量化策略。

[固定样本](../../fixtures/train-optim/native-fp32.json)包括 17 组：SAM、颜色
trust、linear、独立 scalar/per-splat step、zero-grad、warm moments、
rendered-only 正则、SH0–4/SB0–8、三步更新、各向同性、capacity padding，以及
257 个源的非整 workgroup。59,844 个输出参数/梯度/moment 浮点值均有限；
padding 保持正零。另保留全部输入/radii/step/visit/score。
两次相同环境下的完整 native case payload 逐 bit 相同，不据此断言跨设备、
完整训练或任何其它配置天然确定。重复 per-splat-step 样本保持传入 step 数组，
不冒充 Engine 的逐步 counter 调度。

## 尺度学习率改变位置动量：原因已定位

`sam_lr_scale_zero` 与 `sam_lr_scale_large` 的输入、梯度、moments、radii、
steps 和 visits 完全相同，配置只将 `lr_scales` 从 0 改为 0.5；SAM 开启。
同一步输出的位置一阶矩和 score 都发生变化。

Slang 在入口先创建局部 `scale`，后写回 `p.scales`，SAM/score 看起来引用旧
局部值。fresh SPIR-V 也保留初始 load 的 SSA 引用；只检查源码或 SPIR-V 会漏掉
最终执行阶段。通过进程局部 `MVK_CONFIG_SHADER_DUMP_DIR` 取得**实际 MoltenVK
转换的 Metal 代码**，观察到 scale 写回后，score/SAM 表达式重新读取
`entryPointParams.pp->scales[...]`，而 quaternion 仍使用入口 normalize 的
`_650`，opacity 因子仍使用初始 sigmoid 的 `_1093`。没有改系统设置。

实测 runtime geometry SPIR-V SHA-256 与 fresh build module 完全相同：

```text
159b2157cb0c35d94e20f25c88a210187b67ae95074ddedb7b04d412bfeaccc4
```

因此本样本并非旧 shader 文件或错选 module 导致。原生实际生成的 Metal
在该设备/工具链路径中将旧 load 表达式重新物化为更新后的缓冲区读取；不把
这个观测扩展为其它 Vulkan/CUDA 设备的同一行为，也不据此修改参考源码。

使用固定 native 输出做独立 f64 几何重建，比较同一组 mean m1/score：

| 读取假设 | mean m1 最大绝对误差 | score 最大绝对误差 |
|---|---:|---:|
| 旧 scale / 旧 normalized quat / 旧 opacity | 8.04517e-4 | 3.55217e-3 |
| **新 scale / 旧 normalized quat / 旧 opacity** | **2.89289e-10** | **3.97137e-10** |
| 新 scale / 新 quat / 旧 opacity | 1.59109e-6 | 3.97137e-10 |
| 新 scale / 旧 normalized quat / 新 opacity | 4.22593e-6 | 3.97137e-10 |

这个重建只区别读写时序，不实现完整原生优化器。Rust 回归使用 nalgebra
独立复算；Python 审计另拒绝其它读取假设。两者不替代后续 Rust 参数/moments
和短程轨迹的 native 对照。上述误差是观测值，不是放宽后的训练容差。

## 下一实现的明确约束

1. 同一 `ReferenceSplatModel` 的完整 f32 SoA 必须实际接收更新，随后通过同一
   owner 渲染变化的图像；不能把初始 seed 留在独立 sidecar，也不能转回旧
   SH0/f64 Adam。更新前后的模型/梯度/saved-state 身份必须一致。
2. 建立明确的参考执行 profile。Apple/MoltenVK 数值对照使用已观测的新 scale /
   旧 normalized WXYZ / 旧 opacity 时序，score 同样使用新 scale；其它设备的
   时序须以其实际 runtime capture 验证，不能将源码注释强行当作所有平台契约。
3. Geometry 固定 beta1=.9、beta2=.999、epsilon=1e-15；正则 host 除以 N，
   screen-size hinge 读取旧 m2 denominator，quat 数据/正则梯度先切向投影，
   再更新 moment 并归一化新 quat。渲染继续保留 raw WXYZ 语义。
4. 独立 DC 在 geometry 后运行，SH/SB 在 DC 后运行。trust 读取已更新 opacity /
   DC；SB 独立 LR 且绕过 SH 正则/trust。plain 和 trust 的正则/步数归约按
   实际 launcher 区分；`linear` 不等价于显式开启独立 trust kernel。
5. CPU 数值 reference、真实 WGSL 更新、padding/full color moments、visit/score、
   资源 preflight、取消/失败不提交、相同 owner 的渲染→反向→更新→再渲染联合
   验证后，才能验收该更新切片。默认量化策略、全生命周期新版本准入和生产
   worker 切换继续单独验收；schema-3 既有 payload 与摘要不得静默重签。
6. [各向同性敏感性](isotropic-update-evidence.md)仍未关闭。此处的非零受控数据
   梯度不能证明默认 seed 的近零旋转 VJP→更新或完整新进程恢复已经一致。

## 验证与归档

针对本工具的运行命令、范围和参数在其 README。Rust 固定样本回归：

```sh
cargo test -p spirula-train --test native_optimizer_oracle -- --nocapture
SPIRULA_REFERENCE_REPO=<pinned reference checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

当前已运行：两次从完整 pin 归档构建的原生 17 组真实 GPU case 完全一致；
独立采集审计通过；Rust 工具身份、形状/有限值/零梯度/visit/padding 与
SAM 时序回归 3/3 通过。

2026-11-02 同机 required-GPU 完整门禁 **8/8 通过，160.3 秒**；workspace test
146.0 秒。fixtures 为 82 files / 8 format checks，文档为 75 features /
79 files / 457 links / 26 error codes；reference baseline、fmt/check/test/clippy/
diff 全部通过。此门禁验证现有 Rust workspace，没有把离线 native 样本回归
计为尚未实现的 Rust GPU optimizer 数值验收。

不可变本地证据 ID：
`2026-11-02/native-optim-runtime-20261102T041919`；manifest 记录 35 个文件、
285,296,808 字节（不含 manifest 自身）。
`manifest.json` SHA-256：

```text
6a6daa535b2b809cd38201d3b54931477a7d7a2fde039f17207d82b4b1e69b4f
```

归档含完整 pin source archive、fresh build 日志/编译命令/库、observer 源码与
object/binary、两次完整 case payload、实际 MoltenVK Metal/SPIR-V、独立复算、
Rust 回归与完整门禁日志。两次实际 shader dump 哈希也完全相同。Git 中仅保留
小型工具、1,041,972 字节张量 fixture、manifest 和测试；大构建产物留在归档。

## 后续 capture 刷新

FP32 更新实现补充 100 次 kernel 轨迹后，observer/build script 增加显式
`--trajectory-100`，短样本也按新工具重新采集，以保持 provenance hash 可复核。
当前 fixture 大小和 SHA-256 见 manifest；短/100 步样本及新增 29 步样本
均由同一版工具采集，独立记录 `trajectory_100` 与 `trajectory_steps`。
上文 1,041,972 B 及不可变归档仍指原始采集，不回写历史证据。
当前 fixture/hash 以 manifest 为准；失败轨迹与修复结果见
[原生 FP32 更新契约](native-fp32-update.md)。
