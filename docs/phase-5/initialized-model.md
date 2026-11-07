# S03：初始化模型的数量、颜色基和所有权契约

P5-F02 仍为当前。本切片提供 `ReferenceSplatModel` 的可执行 CPU 初始化入口和
只读原生张量视图，供后续 reference renderer/optimizer 共用；**尚未替换生产
`run_gpu_dataset` 的 SH0/f64 参数**。opt-in 的计划/数据集绑定消费者见
[native-production-init.md](native-production-init.md)。它不完成 S03、S05、
完整预算或 checkpoint。

## 源码与布局

事实来源是固定 `9a24f099` 的 `src/core/ColorBasis.h`、
`src/app/TrainerCore.cpp::seed_splats` 和 Vulkan
`src/backend/vulkan/kernels/KernelCommon.h::color_spec`。原生布局为六组 f32
SoA：means float3、WXYZ quaternion float4、log-scale float3、logit opacity、
DC float3、higher-color float3 cells。完整存储行先放高阶 SH，再放每个 SB lobe
的两个 float3；DC 单独存储。

`spirula-core::ColorBasis` 保存 SH degree 0–4 和 SB lobes 0–8，字段私有，
构造时检查上限。仅记录 K 不足以识别布局：**SH2/SB0 与 SH0/SB4 的 K 都是
8**。在真实旧 Rust `0cfb101` 上独立运行 `SeedLayout::for_points`，两个布局
比较相等；新增的 basis 身份使它们不同，并拒绝把一种 seed 交给另一种配置。
这里修复的是结构身份，不能据此宣称绑定了完整输入内容或生效配置摘要。

`ColorBasis::activate_sh(requested)` 返回 `ActiveColorBasis`，匹配原生
`color_spec`：活动 SH degree 限于已存储的 degree，负请求归零；SB lobes、
存储行长及 SB first cell 不随 SH 活动 degree 缩短。此 API 不接管 warmup
时间表，也不把当前 SH0 renderer 提升为高阶执行支持。

## 模型 owner 与移交

当前模型内存契约标签为 `reference-f32-soa-v2`；
[颜色转换切片](seed-color-conversion.md)为布局新增明确的目标颜色空间，防止
同形状 DC 数据被重标注。最初 v1 的张量存储保持不变，尚无持久化文件需要
静默迁移。这是新原生参数 owner 的标签，
**不是 TrainPlan 或 checkpoint 的版本**。

- `ReferenceModelLayout::for_points` 无分配查询 source_count、distinct_count、
  count、capacity、明确的 ColorBasis、存储 payload 和初始化峰值。它复用
  [SeedLayout 的计数和预算](seed-initialization.md)，不复制 cap/min_init 规则。
- `ReferenceSplatModel::initialize` 复用已经核对的 CPU initializer。
  `try_from_seed` 可以移交已有初始化结果：六个 Vec 都原地转移所有权，
  不复制为 `TrainableSplat`，不丢弃高阶/SB/inactive 容量。
- `layout()` 只返回不可改写的结构事实，`tensors()` 借用完整容量范围的
  f32 arrays。所有四元数保留原始 **WXYZ** bits，不经过 f64 UnitQuaternion
  的再次归一化。生产 forward/VJP 仍需按参考 shader 接入并数值验证。
- 移交边界重新推导 expected layout，核对六个长度、每个值的有限性、活动行
  非零 quaternion、inactive 行的正零 bits；SH/SB basis 必须与配置一致。
  初始化结果的公开字段不被当作可信布局。
- `color_space()` 返回目标 gamut/linear/transfer，移交时必须与 seed 的注释
  一致。源 point 声明可以转换到目标空间，不再被要求与目标相同。
- `initialization_rng_draws()` 保留现有初始化 draw 数。它不是完整 MT 状态，
  不能替代随机流、session sampler 或 checkpoint 的恢复状态。

该模型目前只有初始化和只读访问。没有加入未经验证的更新/增长接口，也没有
让旧训练结果或 checkpoint 携带一份更新后已过期的 seed 副本。下一步需要让
reference forward/VJP/update、result、snapshot 与 viewport 采用同一 owner。

## 资源、取消与失败

`storage_payload_bytes = capacity × (14 + 3K) × sizeof(f32)`；初始化峰值沿用
seed/KNN owner 的预检。移交阶段不分配张量或验证位图，按六个 Vec 的**实际
capacity**重新计费，在扫描前检查 retained budget。额外 reserve 的容量不能
借 length 混过预算；失败不发布模型。扫描每 1,024 行以及入口/返回处检查取消。
每行至多 134 个 f32（SH4+8 SB），不包含不受约束的 per-row 分配。

这些数字是张量 payload，排除借入的解析点云、对象/allocator 元数据、进程
RSS、GPU 缓冲和完整训练生命周期。它们**没有接入 schema 3 的历史估算式**。
在改变 signed plan 前，必须先实现使用 n/capacity 的消费路径，明确转换/Adam/
render/loader/快照同时存活阶段，再引入新计划版本；不能重写旧摘要来宣称
初始化或完整训练已获预算准入。

## 兼容与回滚

本次从 `git archive 0cfb101` 的真实 Rust writer 新增
`fixtures/train-plan/step-v3`：两份 schema-3 plan 及匹配的非零 Adam/采样
checkpoint。[离线生成器](../../tools/train-plan-compat/README.md)和
[兼容测试](train-plan-compatibility.md)现在覆盖七个 writer family（含
schema 5 `gpu-loss-v5`）。
当前 writer 已改为 schema 6（GPU loss/snapshot + native-init 预算）；旧 schema 1/2/3/4/5 的公式、canonical bytes、digest、
stop/LR horizons 与 checkpoint 关联不变。没有自动迁移或重新绑定 checkpoint。
回滚本切片无需改写已有文件；新 native 模型的持久化格式仍由后续切片定义。

## 证据与验收边界

[原生 observer](../../tools/seed-golden/README.md)现在还从归档的
`KernelCommon.h` 逐字提取 `ColorSpec` struct 与 `color_spec` inline function，
单独编译观测；没有手抄对应算法、修改原生源树或链接 Vulkan runtime。
fixture 记录原文件和提取 seam 的 SHA-256。新混合 SH4+8 SB、预分配样本使
总数达到 **20 组（19 组完整输出）**，共 **3,578 个 f32**、**140 个活动
颜色布局描述**。原有 19 组的所有已有字段/数值保持不变。

真实原生数组先逐值对照，再移交模型；测试核对六个 allocation pointer
均未改变，证明移交没有转换/丢失 raw quaternion 或完整颜色状态。另覆盖
等 K 的错 basis、伪造计数、六组错长度、NaN、零活动 quaternion、inactive
非零/负零、实际多余 capacity 的预算拒绝、失败后重试和已取消入口。
source→repeat、超 cap、preallocate 开关通过既有原生样本验证。

最初 v1 切片的 2026-11-02 / Apple M5 Max / Metal / aarch64-apple-darwin 验证
如下；v2 与颜色转换的当前验证记录见[后续切片](seed-color-conversion.md)：

- required-GPU focused：初始化/模型 **11/11**、兼容 **8/8** 通过；3,578 个
  原生 f32 实测最大绝对误差 **0**，140 个活动布局描述一致。原先数值门禁
  `2e-6` 未放宽，零误差只报告本捕获 profile，不外推跨平台位级相等。
- 从 pin 再次新鲜编译原生 observer，fixture 逐字节一致；五个历史 Rust
  writer 从各自 `git archive` 重建，全部 **20 个 plan/checkpoint 文件**逐字节一致。
- `SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`，并指定
  pin 上的参考 checkout：最终 **8/8 通过，91.0 秒**。fixtures 79 files /
  8 format checks，docs 75 features / 76 files / 427 links / 26 error codes；
  policy、reference baseline、fmt/check、完整 workspace test、clippy、diff
  全部通过。首轮只在 fixture README 清单 hash/长度未同步处失败，已修正后
  完整重跑，不把首轮余下代码检查通过当作完整 gate 通过。

本切片没有新增 GPU 模型消费路径；required-GPU 结果覆盖既有 renderer/step
及 live plan re-admission，不能证明新模型已经执行 GPU 训练。

P5-F02 状态保持当前，默认各向同性更新
的[组合数值问题](isotropic-update-evidence.md)、完整 SH/SB renderer/optimizer、
新计划准入、其它初始化来源、完整 image/GT/GPU 颜色和新模型持久化均未关闭。最终同数据集
PSNR/完整 wall time 以及 UI 模型可视化目标不因这组契约测试而降低。


后续 [native render consumer](native-color-rendering.md) 已通过 core 的
`ReferenceModelTensors` 只读借用（train 保留 re-export），实际接入 CPU/GPU
SH0–4/SB0–8 合成与完整容量梯度，输入 owner 不变。旧生产训练循环仍未改用
这个 owner；native update、版本化全生命周期预算及持久化/视口统一消费待完成。
