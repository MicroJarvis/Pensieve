# SOG 读写契约

Pensieve 的 SOG 适配器支持 PlayCanvas Spatially Ordered Gaussians 规范 v2 和 v3。读取接受标准的 bundled ZIP `.sog` 和包含 `meta.json` 的 unbundled 目录。写入为单卷、无二次压缩的 bundled ZIP，默认 v3，可通过 `SogWriteOptions` 选择 v2。读取同时接受 Stored 和 Deflate，ZIP 条目数须小于 65,535，写入后的 ZIP 由 `tools/recheck_sog.py` 以独立实现重新检查，Rust 读回测试只作为第二层检查。

## 坐标、单位和量化

位置沿用 3DGS PLY 文件坐标系，单位是输入模型的 scene units。不会隐式换轴或换单位。位置使用标准 symmetric-log 变换 `sign(p) * log(1 + abs(p))`，两个 8-bit RGB WebP 合成每轴 16-bit 值。Pensieve 接受并写出绝对位置不超过 `1_000_000` scene units。每轴输出范围是本模型该轴的 log-domain 最小值和最大值。相同范围的轴写入零码点。

`PackedGaussians` 中的 `log_scale` 直接作为 SOG scale codebook 的 log-domain 值。SOG 读回后保持 `log_scale`，不把尺度误当成线性全尺寸。log-scale 阈值固定为 `[-20, 20]`，对应有限的线性尺度。

旋转在 `PackedGaussians` 中按 `[w, x, y, z]` 读取并归一化。v3 使用标准 24-bit exponential map，v2 使用标准 26-bit smallest-three。先选绝对值最大的分量，再在该分量为负时将四元数整体取反，确保解码端可用非负平方根恢复省略分量。v3 的旋转最大误差约 1.2°，v2 的重读测试冻结在 1.2° 以内。

## 颜色、SH 和 opacity

`PackedGaussians`、3DGS PLY 的 `f_dc_0..2` 和 SOG 的 `sh0.codebook` 使用同一原始 DC 系数单位。读入直接查表，写出直接量化系数。颜色只在求外观时计算。线性外观代理先求 `s = 0.5 + f_dc / sqrt(4π)`，再按 sRGB 传递函数求 `s / 12.92`（`s <= 0.04045`）或 `((s + 0.055) / 1.055)^2.4`。两端各自求值后逐通道比较。

每个点按原序映射到纹理行优先的像素。`PackedGaussians` 按点、系数、RGB 存放。设每点有 K 个系数，通道 c 和高阶索引 j 从零开始，PlayCanvas 的 `f_rest_(c*(K-1)+j)` 对应主机的 `sh[1+j][c]`。支持 SH0 到 SH4，也就是系数数量 1、4、9、16、25。v2 读取和写入只允许到 SH3，v3 允许到 SH4。SOG 码本中 DC 和 AC 系数的绝对值阈值是 64。

opacity 使用 `PackedGaussians` 的 logit。v2 的 A 通道是 `[0, 1]` 线性 opacity，v3 的 A 通道是 `(byte / 204)^2`，标准上限是 1.5625。读取零值和大于等于 1 的值时，使用有限的 `[-32, 32]` logit 饱和值，避免把非法非有限值引入引擎。当前模型不能表达超过 1 的额外质量，v3 外部文件含有这种值时会保留为饱和 opacity，并由报告承担这项量化损失。

## 不支持字段

当前适配器拒绝 `blind`，因为 Pensieve 的 `PackedGaussians` 没有逐点 blind 字段表，静默丢弃会破坏调用者预期。`model` 只作为读取报告中的标准提示保留，参数本体仍按普通 Gaussian 解码。`extras` 和 `comments` 只被忽略。未识别的未来可选顶层字段不影响读取。

损坏 ZIP、重复或不安全文件名、缺少元数据或引用文件、截断 ZIP/WebP、非 lossless WebP、非法版本、元数据非有限值、维度不一致、越界计数、非法 quaternion mode、错误 SH label、越界 codebook 以及非有限模型值都拒绝。原子写入先使用同目录 `create_new` 临时文件，只有成功创建后才取得清理守卫。临时文件碰撞保留已有文件，取消或写失败保留原目标并清理本次已创建的临时文件。

## 固定验收阈值

| 版本 | 位置 | 旋转 | 尺度 | SH/opacity | 渲染抽样 |
| --- | --- | --- | --- | --- | --- |
| v2 | 每轴不超过该轴 16-bit 量化步长加 `1e-5` scene units | 1.2° | log-scale 绝对误差 `0.5` | 原始 DC、AC 各 `0.5`，opacity `1/255` | DC 线性值 `0.02`，alpha `0.01` |
| v3 | 每轴不超过该轴 16-bit 量化步长加 `1e-5` scene units | 1.2° | log-scale 绝对误差 `0.5` | 原始 DC、AC 各 `0.5`，opacity `0.012` | DC 线性值 `0.02`，alpha `0.012` |

这些阈值用于本地复验和证据包。SOG 是量化交付格式，不能作为精确训练 checkpoint 或优化器状态恢复输入。

## 独立复验

仓库根目录运行 `bash tools/recheck_sog.sh`。需要已缓存锁定的 Cargo 依赖、Python 3.10+、支持 WebP 的 Pillow、Bash、lsof 和 shasum。脚本以自身路径定位仓库，每次在系统临时目录创建独立目录，打印路径，记录 HEAD、命令、退出码、工具版本、输入摘要、负控结果及 SHA256SUMS。脚本使用本地 `origin/main` 比较提交范围，不改动 Git 引用。

- `crates/pensieve-io/tests/fixtures/sog` 保存 PlayCanvas toy-cat v2（23,261 点，来源 `https://developer.playcanvas.com/assets/toy-cat.sog`）和独立生成的 PlayCanvas v2、v3 各 257 点夹具。后两者使用 `@playcanvas/splat-transform` 3.13.1 的 `writeSog` 和 `playcanvas` 2.25.0 生成。复验直接读取仓内夹具。若需再生成，将 `generate.mjs` 复制到空目录，在该目录运行 `npm pack @playcanvas/splat-transform@3.13.1`、`tar xzf playcanvas-splat-transform-3.13.1.tgz`、`npm install --ignore-scripts playcanvas@2.25.0` 和 `node generate.mjs`。
- 固定的 `upstream-v2.sog` 和 `upstream-v3.sog` 由同版本 PlayCanvas `writeSog` 以 PLY 坐标、128 个顺序索引、调色板大小 128、3 轮迭代生成。Rust 测试按已知输入公式逐点核对位置顺序、原始 DC 和全部 45 个 AC，首点 DC 为 `[-0.875, -0.625, -0.375]`。反向测试直接提取写出包的 WebP 标签和码本，对照 261 点原始系数及线性外观，首点输入为 `[0.35, 0.47, 0.59]`。
- 测试以 257 点旋转扫描加上 W、X、Y、Z 各自为负且绝对值最大的四个点作为输入，写出两版各 261 点。独立读器使用 zipfile、Pillow 和规范公式解码，对导出的原始 FP32 参数逐点比较。外部双版本夹具则逐点对比 Rust 与 Python 解码。旋转误差为 `2 acos(|dot(normalize(q1), normalize(q2))|)` 转成角度。每轴位置限值为 `exp(max(|min|, |max|)) * expm1((max-min)/65535) + 1e-5`，min、max 取自 log 域。DC、AC 和 alpha 是外观代理量，不包含 GPU 逐像素渲染。v2 取更严格的 `1/255` alpha 界限。
- `tools/recheck_sog.py --prepare DIR` 从外部 v2 生成 25 个损坏包。Python 与 Rust 分别验证拒收。独立检查单个包可运行 `python3 tools/recheck_sog.py FILE.sog`。双版本对比、Debug 和 Release、workspace 双模式测试、Clippy 以及临时文件检查均由上述脚本串行执行。

默认复验使用仓内固定夹具和独立 Python 读器。以下命令从任意净树根目录运行，另用 PlayCanvas 原生 `readSog` 在 Debug 和 Release 下交叉检查两版 128 点官方输入与 261 点新输出。需要 Node.js、npm 和对应的包缓存或网络。

```bash
set -e
deps=$(mktemp -d)
npm install --prefix "$deps" --ignore-scripts --no-audit --no-fund @playcanvas/splat-transform@3.13.1 playcanvas@2.25.0
SOG_PLAYCANVAS_MODULE="$deps/node_modules/@playcanvas/splat-transform/dist/index.mjs" bash tools/recheck_sog.sh
```
