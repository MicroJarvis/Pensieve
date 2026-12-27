# SOG 读写契约

Pensieve 的 SOG 适配器支持 PlayCanvas Spatially Ordered Gaussians 规范 v2 和 v3。读取接受标准的 bundled ZIP `.sog` 和包含 `meta.json` 的 unbundled 目录。写入固定为 bundled SOG v3，写入后的 ZIP 由 `tools/recheck_sog.py` 以独立实现重新检查，Rust 读回测试只作为第二层检查。

## 坐标、单位和量化

位置沿用 3DGS PLY 文件坐标系，单位是输入模型的 scene units。不会隐式换轴或换单位。位置使用标准 symmetric-log 变换 `sign(p) * log(1 + abs(p))`，两个 8-bit RGB WebP 合成每轴 16-bit 值。Pensieve 接受并写出绝对位置不超过 `1_000_000` scene units。每轴输出范围是本模型该轴的 log-domain 最小值和最大值。相同范围的轴写入零码点。

`PackedGaussians` 中的 `log_scale` 直接作为 SOG scale codebook 的 log-domain 值。SOG 读回后保持 `log_scale`，不把尺度误当成线性全尺寸。log-scale 阈值固定为 `[-20, 20]`，对应有限的线性尺度。

旋转在 `PackedGaussians` 中按 `[w, x, y, z]` 读取并归一化。v3 使用标准 24-bit exponential map，v2 使用标准 26-bit smallest-three。v3 的旋转最大误差约 1.2°，v2 的重读测试冻结在 1.2° 以内。

## 颜色、SH 和 opacity

DC 和 AC SH 保持 `PackedGaussians` 的 point-major、coefficient-major、RGB 顺序。SOG codebook 的 SH 值是 gamma-space 系数，DC 使用 `0.5 + coefficient * SH_C0`，其中 `SH_C0 = 0.28209479177387814`。支持 SH0 到 SH4，也就是系数数量 1、4、9、16、25。v2 读取和写入只允许到 SH3，v3 允许到 SH4。所有 SH 值的绝对值阈值是 64。

opacity 使用 `PackedGaussians` 的 logit。v2 的 A 通道是 `[0, 1]` 线性 opacity，v3 的 A 通道是 `(byte / 204)^2`，标准上限是 1.5625。读取零值和大于等于 1 的值时，使用有限的 `[-32, 32]` logit 饱和值，避免把非法非有限值引入引擎。当前模型不能表达超过 1 的额外质量，v3 外部文件含有这种值时会保留为饱和 opacity，并由报告承担这项量化损失。

## 不支持字段

当前适配器拒绝 `blind`，因为 Pensieve 的 `PackedGaussians` 没有逐点 blind 字段表，静默丢弃会破坏调用者预期。`model` 只作为读取报告中的标准提示保留，参数本体仍按普通 Gaussian 解码。`extras` 和 `comments` 只被忽略。未识别的未来可选顶层字段不影响读取。

损坏 ZIP、重复或不安全文件名、缺少元数据或引用文件、截断 ZIP/WebP、非 lossless WebP、非法版本、元数据非有限值、维度不一致、越界计数、非法 quaternion mode、错误 SH label、越界 codebook 以及非有限模型值都拒绝。原子写入先使用同目录 `create_new` 临时文件，只有成功创建后才取得清理守卫。临时文件碰撞保留已有文件，取消或写失败保留原目标并清理本次已创建的临时文件。

## 固定验收阈值

| 版本 | 位置 | 旋转 | 尺度 | SH/opacity | 渲染抽样 |
| --- | --- | --- | --- | --- | --- |
| v2 | 每轴不超过该轴 16-bit 量化步长加 `1e-5` scene units | 1.2° | log-scale `0.5` 量化步长 | SH `0.5` 系数单位，opacity `1/255` | DC 线性值 `0.02`，alpha `0.01` |
| v3 | 每轴不超过该轴 16-bit 量化步长加 `1e-5` scene units | 1.2° | log-scale `0.5` 量化步长 | SH `0.5` 系数单位，opacity `0.012` | DC 线性值 `0.02`，alpha `0.012` |

这些阈值用于本地复验和证据包。SOG 是量化交付格式，不能作为精确训练 checkpoint 或优化器状态恢复输入。
