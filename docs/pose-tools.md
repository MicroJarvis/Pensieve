# P2-E1-S3 位姿工具与解码准入（#120）

2026-12-26 更新。事项 265 仅针对 [#125 固定的个人本机离线研究任务](loopmap.md)分别有条件放行调用和同次结果处理。通用入口、任意历史导入、自动下载和分发继续拒绝。2026-12-27 仅对三个固定作业各自封存的同次输入、回执和 NPZ 另行授权离线转换核验，原记录只读，未开放训练或新的调用。以下为 #120 初审记录。

2026-12-25（上海），Codex 按[架构 §7、§10](architecture.md)及[共用核验协议第 4 条](story-points.md)完成技术核查。**三种求解器和 FFmpeg 均停用。禁止自动获取工具或权重，禁止随包。** 仅放行内部验证所需的图像头检查、测试夹具生成、[#119 自建媒体预处理](media.md)和 #118 自建结果导入。独立复核、实际二进制审核与发布授权仍待完成。

[机器台账](../crates/pensieve-reconstruction/src/pose-tools.json)逐项列出核查人、日期、来源、文本版本、输入、主要运行依赖、许可、证据及 SHA-256、缺口和四项动作。外部项目版本标识所读的书面材料，具体可执行文件、构建和依赖版本均待核。库版本以 Cargo.lock 为准。pending 表示依据未齐，denied 表示本次策略明确禁用，两者都不能执行。库的 invoke 表示启动外部程序，进程内用途仅按 format 的限定范围核准。

| 对象 | 本机调用 invoke | 格式或已有结果 format | 自动下载 download | 二进制随包 bundle |
| --- | --- | --- | --- | --- |
| COLMAP、GLOMAP、FFmpeg（逐项） | 待核 | 真实数据和原生格式待核 | 禁止 | 待核 |
| LoopMap（#125 更新） | personal-offline-125 | same-job-npz-125 | 禁止 | 待核 |
| 锁内十个图像与压缩组件（逐项） | 禁止 | internal-raster | 禁止 | 待核 |
| Pensieve v1 | 禁止 | synthetic-v1 | 禁止 | 待核 |

## 上游依据与限制

- **COLMAP 3.11.1** 的 [COPYING.txt](https://github.com/colmap/colmap/blob/3.11.1/COPYING.txt) 在 BSD 三条款下允许使用与有条件再分发，代码和二进制均需按对应条款保留声明、条件与免责，禁止未经许可的背书。该文本明确区分依赖。核对了[命令行](https://github.com/colmap/colmap/blob/3.11.1/doc/cli.rst)、[依赖查找](https://github.com/colmap/colmap/blob/3.11.1/cmake/FindDependencies.cmake)和[模型格式](https://github.com/colmap/colmap/blob/3.11.1/doc/format.rst)。照片、特征与匹配库进入映射，稀疏模型含相机、图像与三维点。实际构建的 FreeImage、Ceres、SQLite、可选 Qt/CUDA 等、捆绑声明及照片和模型权利待核。文本和二进制格式适配留给后续故事。
- **GLOMAP** 按独立仓库归档提交 `99806d0869f802fad218516a2e027793e7ca687d` 核对。[LICENSE](https://github.com/colmap/glomap/blob/99806d0869f802fad218516a2e027793e7ca687d/LICENSE) 为 BSD 三条款，同样要求保留声明、条件与免责并限制背书。[README](https://github.com/colmap/glomap/blob/99806d0869f802fad218516a2e027793e7ca687d/README.md) 指明输入为 COLMAP 数据库和图像目录，输出为 COLMAP 稀疏重建。COLMAP 与 PoseLib 可由构建过程拉取，本次未运行。归档独立版本与迁入 COLMAP 的 global mapper 需要各自核查，数据库与结果权利另核。
- **LoopMap** 的同名候选为 facebookresearch/loopmap `551a64e4ec9ec6f1b6e22516589888ed719cee05`。按 [README](https://github.com/facebookresearch/loopmap/blob/551a64e4ec9ec6f1b6e22516589888ed719cee05/README.md) 和 [pyproject.toml](https://github.com/facebookresearch/loopmap/blob/551a64e4ec9ec6f1b6e22516589888ed719cee05/pyproject.toml)，候选接受多视图图像或视频，依赖 Python、PyTorch、Pillow、OpenCV 和预训练检查点，位姿方向为相机到世界，尺度不定。[FAIR Noncommercial Research License v1](https://github.com/facebookresearch/loopmap/blob/551a64e4ec9ec6f1b6e22516589888ed719cee05/LICENSE) §1.b.i 将研究材料及输出、结果限定在非商业研究，§1.b.ii 约束分发和协议副本。转换成其他格式也不能据此放行商业用途。项目所指实现、版本、实际接口、用途、AUP、权重权利和依赖均待核。未接受协议、获取检查点或运行，不能用自建样本替代 S8 真实验收。
- **FFmpeg n7.1** 的 [LICENSE.md](https://github.com/FFmpeg/FFmpeg/blob/n7.1/LICENSE.md) 说明组合基线为 LGPL-2.1-or-later，启用 GPL 部分会改变许可，version3 选项也会改变适用版本，nonfree 构建不可再分发。按[命令行文档](https://github.com/FFmpeg/FFmpeg/blob/n7.1/doc/ffmpeg.texi)核对容器解复用、流选择、解码与过滤。实际配置、外部编解码器、硬件库、来源、源码和声明义务、专利与媒体权利待核。未取帧或探测版本。

## 进程内图像路径

[重建](../crates/pensieve-reconstruction/Cargo.toml)与 [IO](../crates/pensieve-io/Cargo.toml) 均锁定 image =0.25.10 并关闭默认特性。重建清单精确请求 png、jpeg、tiff，IO 清单另请求 webp 用于 SOG 无损纹理。Cargo 可在同一构建中合并特性。门禁分别核对两个清单，IO 的扩展不扩大重建输入或外部工具权限。逐个核对锁内发布包的 Cargo 声明和原件。每项 evidence 链接到该版源码包中的 MIT 文本，摘要对应 [E3 署名清单](attribution/packages.jsonl) 中的材料，原文由 [texts.jsonl](attribution/texts.jsonl) 按摘要索引。选用 MIT 作为本次内部依据，复制时须保留版权及许可声明。未批准含这些库的成品发行，也未引入上游测试图。

| 精确发布包 | 代码许可选项 | 所在路径 |
| --- | --- | --- |
| image 0.25.10、png 0.18.1 | MIT 或 Apache-2.0 | 格式、尺寸、像素、EXIF 方向，合成照片、帧和 Mask 的写入与复核 |
| image-webp 0.2.4 | MIT 或 Apache-2.0 | IO 的 SOG 无损 WebP 读写，双份许可原文见 E3 清单 |
| tiff 0.11.3、fax 0.2.7 | MIT | TIFF 目录、方向、首图像素及 CCITT 依赖 |
| zune-jpeg 0.5.15、zune-core 0.5.3 | MIT、Apache-2.0 或 Zlib | JPEG 头、EXIF、字节与像素解码，TIFF 也依赖 JPEG |
| weezl 0.1.12、fdeflate 0.3.7、flate2 1.1.9 | MIT 或 Apache-2.0 | TIFF LZW、PNG DEFLATE 和共享压缩流 |
| miniz_oxide 0.8.9 | MIT、Zlib 或 Apache-2.0 | flate2 的 Rust 后端及 PNG 依赖 |

#119 逐项核对本地 .crate 与锁内 checksum、Cargo 声明及 MIT 原文摘要。核对 image 0.25.10 的 src/metadata.rs、src/codecs/png.rs、src/codecs/jpeg/decoder.rs 和 src/codecs/tiff.rs 对方向和像素的处理。internal-raster 限内部头部检查和自建夹具的编码、方向读取及像素解码。序列端口读取自建帧及显式给定的时间戳，无容器解析或外部工具。其他算术、色彩和校验等传递包沿用 E3 与 S4 的版本、特性、文本和构建单元复核。新增来源、格式、解码工具和真实数据需另核。

## 调用边界与复验

[admission::authorize](../crates/pensieve-reconstruction/src/admission.rs) 只读内嵌台账。S4 任务适配器必须在查找、版本探测或启动前检查 `Action::Invoke(None)` 或 `Action::Invoke(Some(path))`。拒绝含组件、原请求和原因。Bundle 和 Download 都因缺再分发批准而拒绝。增加本机调用需要核对具体提供方、制品版本和摘要、平台、构建选项、依赖、权重及使用范围。下载还需获取渠道及下载许可，随包还需分发许可、适用声明、源码义务及实际包复查。各项单独复审，修改一个状态无法启用工具。

[重建契约](reconstruction.md)中的 Source 仅描述来历。低层构造、解析与替换负责结构校验，调用方负责数据权利。受审入口 `admission::import_reviewed` 只接收 #118 的原始 fixture.json 字节，调用真实 `Reconstruction::from_json` 校验后再次核对三张原图与一张 Mask 的空白 PNG 字节。使用受信、隔离、验证期间不变的根目录。JSON 的 COLMAP 标签用于合成契约测试，无求解器产出。新增数据需另核来源、指纹、图像和结果权利。

```sh
python3 -B tools/check_pose_tools.py
python3 -B tools/test_check_pose_tools.py
cargo tree --locked --offline -p pensieve-reconstruction -e normal
cargo test --locked --offline -p pensieve-reconstruction admission
```

可选的 `--references DIR` 复核四份外部许可原文。文件名从台账 evidence 去除 GitHub 域名和路径中的 `blob/`，再将路径分隔符改为短横线。核验器只读本地文本。上述控制独立验证实际导入、同源篡改、同尺寸 Mask 替换、缺件、手工路径、下载、随包、缺项、重复和自批。以下命令应退出 1，均在探测、网络、构建或打包之前拒绝。

```sh
python3 -B tools/check_pose_tools.py --component COLMAP --action invoke --path '/manual path/colmap'
python3 -B tools/check_pose_tools.py --component GLOMAP --action download
python3 -B tools/check_isolation.py --purpose internal --pose-tool FFmpeg
```

[S4](build-admission.md) 固定台账摘要并复核内嵌输入。[E3 署名](attribution.md)、[权重](vgg-provenance.md)与[隔离](payload-isolation.md)共用该前检。隔离测试的临时归档仍限原有两份程序和六份署名材料。检查未覆盖任意第三方构建或未来安装器。
