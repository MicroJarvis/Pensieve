# P5-F02 / S05：原生模型颜色接入真实渲染

本切片把初始化模型的六个 f32 SoA 张量接到现有 CPU/GPU 投影、tile、排序、
合成、raster VJP 与参数 VJP owner。SH0–4、SB0–8 及暖启动 stored/active
分离实际进入像素和梯度，不先转换成旧 `TrainableSplat` 丢掉高阶颜色。
当前仍是 **P5-F02 当前**；本切片不关闭整个 S05、生产训练或质量/耗时门禁。

## 数据、所有权与语义

- `spirula-core::ReferenceModelTensors` 是六数组的只读借用；train 保留原路径
  re-export 和唯一 `ReferenceSplatModel` owner，render 不反向依赖 train。
- `NativeRenderRequest` 接收原始张量、n、stored/active basis、目标颜色元数据、
  相机与阈值。边界检查全部容量行的长度/有限值、活动非零 WXYZ 和 inactive
  positive-zero；原始调用者须提供正确的布局元数据。train 接入测试直接使用
  model owner 的 layout/tensors，不改标签。
- 每个视角生成有界、不可变的几何/颜色适配快照。均值/尺度/DC 临时转为旧几何
  owner 所需 f64，raw WXYZ 另存以保留模型参数；实际投影先 normalize，VJP
  包含 normalization 回到原存储值。此前 raw 数学分支的解释已由
  [原生投影入口回归](projection-normalization.md)证明错误并修正。
  活动 WXYZ 须有可归一化的 f32 norm；极小平方下溢/溢出输入在准入拒绝。
- 先投影/排序，只对存在有效投影的行执行颜色；被剔除行输出及梯度为零。
  CPU/GPU 都复用既有合成与 raster owners，GPU 无 CPU 排序/颜色/VJP 回填。
  GPU 颜色每行一个 invocation，输出包括完整存储行梯度。
- SH 按活动阶数求值，先 `max(raw_SH+0.5,0)`；VJP 在 `raw_SH>=−0.5` 保留。
  SB 在 SH clamp **之后**相加，使用原始上游梯度，位置始终在全部 stored SH
  之后。降低活动阶数不会移动 SB 或激活未使用 SH 梯度。
- SB 使用参考 softplus、球轴与 `max(dot,0)^(4exp(beta))`；hemisphere 严格
  `dot>0`。当指数小于 1 时，仅方向/角度的 VJP 使用 log(d) 下限
  `−6.9077553`，前向权重与 beta 梯度不采用该截断。
- 方向由 f32 view R/t 得到 `mean+Rᵀt`；SH/SB normalization VJP 返回均值，
  再与几何均值梯度相加。输出六个 full-capacity f32 梯度数组；inactive 行、
  inactive SH 及未使用单元保持正零。输入模型张量/地址不变。
- 私有 saved state 的 SHA-256 绑定全部容量参数、stored/active basis、颜色
  空间、相机和阈值；同 n 但颜色/几何/相机变化会拒绝 backward。当前原生
  入口要求 Save；Recompute 尚未接入，拒绝而不退回旧 SH0。

这里的 RGB 是存储空间中的数值；不把 gamut/transfer 元数据当作已经完成
image/GT/显示转换。没有新增相机梯度、量化行、mip/3dgut 或畸变相机能力。

## 独立参考与数值门禁

固定 pin 为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
[离线 observer](../../tools/view-color-golden/README.md)新鲜编译完整原始
`_shv_forward`、`_shv_dir_vjp` 和 `spherical_beta.slang`，不改参考算法、
不链接现有 object，不成为 Rust 运行时依赖。SHA-256 与编译器 profile 写在
`fixtures/render/view-colors.json`，fixture 受 manifest 约束；两次新鲜采集
逐字节一致。

244 个 case 包括全部 stored/active SH 组合、SB0/1/4/8、非轴向方向、负 RGB、
SH clamp、SH0 零方向、SB hemisphere 和小于 1 的边缘斜率。每个 case 独立
提供 132 个输入及 129 个输出的 f32 bits。它证明原生生产 **组件**的语义，
不是完整原生 Vulkan 投影/渲染或 optimizer 的等价证明。

预先固定 CPU `4e-5+4e-5×abs(reference)`、GPU
`8e-5+8e-5×abs(reference)`，不按失败样本扩容差。CPU 最大绝对误差
`4.7684e-7`，Metal GPU `1.9074e-6`。134 个模型参数（mean3/raw-WXYZ4/
scale3/opacity1/DC3/SH+SB120）的完整图像 objective 检查：

- CPU forward FD 步长 `0.002`，界限 `0.00015+0.003×abs(FD)`，最大误差
  `9.0386e-6`。
- 非平凡相机姿态的真实 GPU forward FD 步长 `0.003`，界限
  `0.00015+0.004×abs(FD)`，最大误差 `1.6899e-5`。
- GPU 完整反向对同一 saved projection 的 CPU 反向，覆盖 SH0–4、SB、
  活动阶数 0/max、非单位 raw WXYZ、culled→full mapping；最大误差
  `8.9407e-8`，界限 `3e-5+3e-4×abs(CPU)`。

FD 只覆盖平滑分支；硬 clamp/hemisphere/guard 的导数约定由原生组件 oracle
核对，不用跨分支 FD 替换参考规则。

## 资源、取消与失败

`NativeRenderBounds` 从真实旧 render owner 的 shape bounds 派生；新入口
在适配/颜色/结果分配之前检查全局预算，tile pair cap 同时受 sort cap 限制。
backward 使用 saved forward 的 caps 推导界限，调用者不能通过缩小新 caps
少算旧 saved buffers。保留的 forward/snapshot 及新梯度都算入 backward。

令 `N=n`、`C=capacity`、`K=stored row_floats`：

- 快照 bound：`N*(sizeof(GaussianSplat)+40)+4096`，包含 raw WXYZ 与 RGB。
- 梯度 payload：`4*C*(14+K)`，六个实际容量数组。
- 颜色 GPU 输入 `I=528N`、输出 `O=516N`，GPU peak `2I+2O+4096`。
- 颜色 host peak `max(I,2O)+2*WGSL.len()+8192`：upload 后释放 packed，随后
  readback+decoded；upload staging 计入 GPU peak。descriptor Vec 单独按真实
  sizeof 计入 native orchestration；与 packed 重叠时按
  `max(descriptors+packed, 颜色 host)`。
- native forward host 取 `max(旧 forward peak+快照, 快照+after-sort retained+
  max(descriptors+packed, 颜色 host))`。backward 仅对 view-color 按源序分块
  （默认每块 ≤16384 行）复用同一 `GpuViewColor`/`cpu_colors`，光栅结果保持
  存活；scratch 阶段 max 为 raster /（raster+projection）/（pose+geometry）/
  （满容量梯度+raster+分块颜色 workspace）。已持有 forward 的 backward/score
  只对增量 peak 或 score 自身预算准入。GPU 采用释放后各阶段的最大值。

这些是 owned payload/accounted GPU bounds，不是 RSS/驱动显存。借入原模型、
像素梯度输入、allocator metadata 不在本 owner 内；生产接入必须把它们与
优化器、loader、增长/快照的同时存活状态纳入新的生命周期准入版本。
**原 schema-3 / `existing-sh0-step-payload-v1` 公式、摘要和 checkpoint 未改变。**

支持分段检查取消；失败不发布部分 state/gradient。GPU 各阶段提交/readback
后释放，accepted timeout 由 context 保留至 settle，再重试；不误清理调用者
的 unsubmitted queue。覆盖预算拒绝、输入身份、非法/非有限值、取消、OOM、
submit failure、accepted timeout→settle→retry 和资源归零。

33 个 SH4/SB8 splat 的 80×60 高重叠检查记录全部源梯度、padding、三次 CAS
运行误差及 forward/backward wall time，属于诊断，包含上传/readback和首次
pipeline 准备，不作为最终训练时间对比。完整记录见下节最终验证。

## 验证与剩余工作

2026-11-02，Apple M5 Max / Metal / Rust 1.99.0：

- focused render **9/9**；真实初始化 owner→GPU 图像/完整颜色梯度 **1/1**。
  此为原接入版本的历史门禁；其极小 raw 四元数合法性解释已撤回，实际投影
  归一化的修正与新门禁见[修正契约](projection-normalization.md)。
- 完整命令 `SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`，
  同时指定 `SPIRULA_REFERENCE_REPO` 为固定 pin checkout；最终 **8/8 通过，
  128.7 秒**，完整 workspace test **122.7 秒**。fixtures **81 files / 8 format
  checks**；docs **75 features / 78 files / 446 links / 26 error codes**；policy、
  reference baseline、fmt/check、完整 test、clippy 和 diff 全部通过。证据写回后的
  docs 单独复核为 **448 links**，其余计数不变。
- 最终 33-splat SH4/SB8、80×60、2,640 pairs 压力样本：forward **98.6 ms**，
  三次 backward **64.1 / 17.6 / 18.9 ms**；全部源/参数对 CPU 最大绝对误差
  **2.6227e-6**，固定界限 `0.002+0.002×abs(CPU)`。
  accounted GPU 实测 peak **401,696 B** ≤ bound **405,760 B**；forward host
  bound **832,952 B**，含 saved state 的 backward host bound **1,024,214 B**，
  梯度 payload **19,296 B**。每次结束 GPU accounted current **0**，inactive
  padding 保持正零；这些耗时不是与 Spirula 的最终训练性能比较。
- 参考 checkout 的 tracked sources 未改动；原有用户文件保持原样。历史 schema-3
  plan/checkpoint fixture 和旧 SH0 API 回归随完整 gate 通过。native bounds 不改变
  已冻结的计划 payload，不能用于冒充尚未完成的生产生命周期准入。

本切片是 native model 的真实渲染消费。生产 `run_gpu_dataset` 仍使用旧 uniform
seed、SH0/f64 host loss/Adam；下一步必须在版本化预算之上接入同一个 native
owner 的更新/结果，再进入常驻 GPU loss/optimizer。原生完整投影变体、所有
相机梯度、量化/appearance、采样/RNG、refinement、完整 checkpoint/恢复和
UI 模型共享仍开放。各向同性近零梯度放大问题继续按
[受控审计](isotropic-update-evidence.md)处理，不靠 epsilon/clipping/放宽门禁
关闭。相同数据集的正式 PSNR/完整训练 wall time 与 UI 出口均未验收。
