# S02/S03：参考 point→splat 颜色转换

P5-F02 仍为当前。共享 CPU 颜色算法已接入 `initialize_seed_points` 和
`ReferenceSplatModel::initialize`，不再只允许 point/splat 的 resolved 空间相同。
生产 `run_gpu_dataset` 仍使用旧统一初始化；本切片不完成 HDR 图像加载、GPU
display/VJP、参考优化器或最终 PSNR/耗时验收。

## 固定行为与实现入口

事实来源为 `9a24f099` 的 `src/core/ColorSpace.h`、
`src/app/TrainerCore.cpp::resolve_color`、`PointToSplat` 和 `seed_splats`。
旧 Rust 初始化会对合法的不同 tone curve 返回 `UnimplementedOption`，新增
原生 fixture 驱动的集成测试在接线前已实际复现该拒绝。

`spirula-core::TrainingColorSpaces::resolve` 分别解析 image、point、splat
的三个维度：gamut、storage linear flag、output transfer。空/`none` 的 image
维度推断为 Rec.709/非线性/sRGB；point 与 splat 的每个未声明维度各自继承
image。显式 Rec.709 会覆盖非 Rec.709 image gamut，而不是再次继承。
未知声明在数组分配前返回带准确 field 的 `ValueOutOfRange`。

`ColorGamut` 包含 Rec.709、ACES2065-1、ACEScg、Rec.2020、AdobeRGB、DCI-P3；
`ColorTransfer` 包含 srgb、srgb-clamped、aces、filmic、uncharted2。
`WorkingColorSpace` 用这两个 enum 加 linear flag 记录值的意义。
矩阵、向量、乘法和逆矩阵统一使用 nalgebra；固定色域矩阵保留原生 f32
常量表，非线性 tone curve 的闭式算法按参考实现，没有重写通用矩阵算法。

`PointToSplatTransform` 为一个初始化批次预计算两个 3×3 矩阵，单点路径是：

1. 三维空间声明完全相同则直接返回原值，保留 bits。
2. point 存储为非线性时，先 `srgb_to_linear`；这一步不由 output transfer 决定。
3. point gamut → Rec.709。
4. **仅当 output transfer 不同**，执行 point tone encode → splat tone decode。
5. Rec.709 → splat gamut，使用目标 gamut 矩阵的逆。
6. splat 存储为非线性时，再 `linear_to_srgb`。

原生相同曲线的 round-trip 必须跳过，尤其是 clipped 曲线。测试用同一
srgb-clamped/ACES/filmic/uncharted2 曲线加存储编码变化，证明负值和大于 1
的 HDR 结果仍保留；没有在 RGB8 初始化 API 中加入额外 clamp/quantize。
随机灰点颜色也先按原生 RNG 生成完整 RGB，再转换为 splat 空间，最后转 DC；
转换不抽取随机数，jitter、quaternion 和后续 SB RNG 顺序不变。

## 非有限值与模型身份

RGB 输入或最终输出非有限时，checked transform 返回 `ValueOutOfRange`。
极大但有限的输入也可能使 tone 分式/逆曲线溢出，不能伪造为有效白色。
开发时增加的检查实际发现 `f32::min/max` 会吞掉 NaN：一次溢出的 ACES
转换错误返回 `[1,1,1]`。原生 C++ `std::min/max` 在 unordered/equal 比较中
保留第一个操作数；实现现以相同的显式比较保留 NaN，交由操作边界拒绝。
四组原生 overflow 输出按 u32 bits 单独存档，并测试 Rust 返回类型化错误；
它们不是普通 JSON 数字 NaN，也没有修改兼容 JSON 读取器的非有限值策略。

新模型契约为 **`reference-f32-soa-v2`**：`SeedLayout.splat_color_space` 和
`ReferenceModelLayout::color_space()` 保留存储值的目标 gamut/linear/transfer。
同长度/同 SH/SB 的张量不能换一种目标空间重新标注；`try_from_seed` 会拒绝
gamut、linear、transfer 任一不匹配。源 point 空间只是初始化输入，目标空间
决定初始化后模型值的意义。该布局依然不冒充完整配置/内容摘要的认证。

v1 是前一切片尚未持久化/接入 GPU 的无颜色注释 owner；v2 没有偷偷重解释
已有 checkpoint。原有 TrainPlan schema 1/2/3、digest 与历史 SH0 checkpoint
格式均未变化。完整 native 模型 writer/reader 和显式迁移仍由后续切片实现。

## 资源与原生 oracle

颜色声明解析在成功路径不分配；矩阵/向量和每行临时量都在栈上。两个矩阵
每次初始化只计算一次，无 per-row Vec、无额外模型数组。seed/KNN 的现有
payload 公式及预算检查保持不变；颜色循环每 1,024 行检查取消，失败不发布
部分模型，借入点云/配置不变。额外颜色元数据不计作张量 payload，完整训练
生命周期仍需新版本准入，不能将当前 schema-3 估算式改成另一套语义。

[离线 observer](../../tools/seed-golden/README.md)的 `colors` 模式从 pin 新鲜
编译 `TrainerCore.cpp`，直接调用真实 `resolve_color` 和 `seed_splats`；还逐字
提取原生 `PointToSplat` class 观测任意 float RGB，不手抄转换公式、不链接
现有 object 或 GPU runtime、不改参考树。fixture 记录 source/tree/compiler/
libc++、ColorSpace header 与 class seam 的 SHA-256。

`fixtures/train-init/seed-colors.json` 包含：

- 六个 gamut × 两种存储编码 × 五个 transfer，共 **60** 种空间和 **3,600** 对转换。
- 每对八个 negative/阈值/饱和/HDR RGB，共 **86,400** 个 RGB 输出；另有
  真实 `seed_splats` 的 **10,800** 个 DC 输出。所有组合的非颜色几何/RNG
  与独立捕获的基准精确一致。
- **20** 组随机灰云，包含 1→4 repeat、容量 8、预分配、SH2+2 SB，完整
  **8,000** 个原生 f32 参数及 inactive padding；不只保存输出颜色摘要。
- **64** 组逐维 fallback/显式覆盖的真实 resolved 声明，以及 **4** 组溢出结果。

预先设定 RGB 门禁 `2e-5 + 2e-5×abs(reference)`；DC 门禁考虑 SH_C0 除法，
为 `8e-5 + 2e-5×abs(reference)`。这不是最终 PSNR 的替代目标。
原有 3,578 个 identity 初始化数值继续使用原来的 `2e-6` 门禁，没有放宽。
不宣称 nalgebra f32 inverse/运算次序与原生手写 f32 逆矩阵逐 bit 相等。

## 验证记录与剩余工作

2026-11-02 / Apple M5 Max / Metal / macOS clang/libc++ profile：

- core 颜色测试 **4/4**、train 颜色接入 **3/3**、既有 seed/model **11/11**、
  计划兼容 **8/8** 通过；compatibility suite 强制真实 GPU re-admission。
- RGB 最大绝对误差 **3.3951e-4**（含 HDR 输出），最大误差/预设混合界限
  比值 **0.6442**；seed DC 最大绝对误差 **1.0491e-5**，随机灰云 DC
  **5.7221e-6**。矩阵/曲线 f32 误差在预设界限内，不宣称颜色位级一致。
- 原有 20 组 fixture 的 **3,578** 个 f32 初始化输出实测最大误差仍为 **0**；
  seed fixture 从 pin 重新编译采集也逐字节一致。颜色 fixture 两次独立新鲜
  编译采集逐字节一致，含最终四组 overflow 原生观测。
- 完整命令：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`，
  同时指定 `SPIRULA_REFERENCE_REPO` 为固定 pin checkout；**8/8 通过，149.2 秒**。
  fixtures 80 files / 8 format checks；docs 75 features / 77 files / 437 links /
  26 error codes；policy、reference baseline、fmt/check、完整 workspace test、
  clippy 和 diff 全部通过。workspace test 138.7 秒，包含打包并发发布检查。

本切片新增的是 CPU 颜色消费；required-GPU gate 覆盖现有 GPU renderer/step，
不代表新模型的 GPU 颜色管线已经执行。

初始化入口之外，完整 image/GT/HDR/GPU
颜色处理及 VJP、native 模型前后向/更新、版本化全生命周期预算、其它 seed
来源和 result/checkpoint/viewport 的统一消费仍开放。默认各向同性组合更新
问题仍按[受控审计](isotropic-update-evidence.md)处理，不以 epsilon 调整或
容差放宽关闭。S02/S03/P5-F02 与最终同数据集质量/完整 wall time 门禁不升级。


后续 [native render consumer](native-color-rendering.md) 已实际消费初始化模型的
SH/SB 颜色并返回 CPU/GPU 梯度；上面的验证记录仍属于本 CPU 初始化切片。
完整 image/GT/appearance 颜色链、native optimizer 和生产生命周期准入仍开放。
