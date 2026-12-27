# P2-E1-S1 统一重建契约 v1（#118）

后续 [#120 位姿工具准入](pose-tools.md) 增加 `admission::authorize` 和 `admission::import_reviewed`。通用外部调用停用，受审导入仅用于本页的项目自建原始夹具。[#125 个人离线研究](loopmap.md)有独立的调用和同次结果限制。直接使用下述结构校验 API 时仍须独立确认数据权利。已准入的 LoopMap 输入由 `pensieve_io::loopmap::import` 返回同一 v1 重建和过滤前统计。已过滤的目标不占关键点索引，无目标的点不发布，其他点 ID 可以不连续。详见[质量门禁与复验](loopmap.md#质量判定与局部过滤)。

[架构 §7](architecture.md#7-相机位姿与重建前端) 的公共边界是 `pensieve_reconstruction::Reconstruction`。适配器构造可编辑的 `Manifest`，交给 `Reconstruction::new` 或用 `from_json` 从字节读取，两条路径都显式传入数据集根目录和尺度策略。两者校验通过后才发布只读快照。`replace_from_json` 先准备完整候选，任何错误均保留旧快照。文件由调用方持有，磁盘内容可能在检查后变化，可在使用前重新调用 `manifest().validate`。

## 字段与不变量

[完整样例](../crates/pensieve-reconstruction/src/fixture.json) 固定线格式。紧凑 UTF-8 JSON 按结构体字段顺序输出，表和轨迹保留输入顺序，引用按各表独立的 u64 ID 解析。使用支持完整 u64 的读取器。浮点数均为有限 f64，解析启用 float_roundtrip。相同输入重新编码须逐字节一致。不同表顺序、空白或浮点文本写法无需产生与原文件完全相同的文本。

| 字段 | v1 规则 |
| --- | --- |
| version、source、source_version | 整数版本 1，来源为 COLMAP、GLOMAP、LoopMap 或带非空名称的 External。来源版本为非空字符串。来源只标识数据来历，不表示获准运行或分发任何工具。 |
| world_frame、scale | 世界和相机均为右手系，单位姿态时 +X 右、+Y 下、+Z 前。MetersPerUnit 指每世界单位的米数，须有限且为正。Unknown 明确保留未知尺度。RequireMetric 报 Scale(Unknown)，只有 AllowUnknown 可接收未知尺度，非法数值始终拒绝。 |
| images | 至少一帧。original 和可选 mask 各含相对路径、宽、高，按原始栅格像素计。路径须落在根目录内并指向普通文件。核对文件头、元数据、标定与 Mask 尺寸，不重采样。keypoints 使用原图左上角为原点的半开区间，像素中心加 0.5。 |
| cameras、frames | 每图恰好一个映射，每台相机至少一次引用。标定可复用，位姿属于帧。按 [#113](camera.md) 的 Intrinsics::from_colmap 校验 SIMPLE_PINHOLE、PINHOLE、OPENCV 与畸变。Pose::from_colmap 解释 Hamilton WXYZ，列向量从世界到相机，Pc = R Pw + t。保存原四元数，构造数学位姿时归一化。 |
| points | 可为空。逐点保存同世界单位的 xyz、RGB8、非负像素误差与非空轨迹。观测按 image_id 引用图像，keypoint_index 从零索引该图的 keypoints。单条轨迹不能重复访问同一图，同一关键点只能归属于一个点。 |

`Diagnostic` 包含 `Code` 与从零编号的字段路径。例如长度为 1 的关键点表仅允许索引 0，索引 1 在 `points[0].observations[1].keypoint_index` 报 `KeypointOutOfBounds`。相机错误保留 #113 的 CameraError。JSON 结构和语法错误附行、列与原因。未来布局只要提供可读的整数版本，优先返回 UnsupportedVersion。

## 复验与范围

```sh
cargo test --locked --offline -p pensieve-reconstruction --target aarch64-apple-darwin -- --nocapture --test-threads=1
```

夹具在独立临时目录生成三张 PNG 和一张 Mask。80×60 针孔由两帧复用，128×96 OPENCV 另有一帧。图像、相机、映射均刻意错序，含超过 2^53 的点 ID、带符号零及非单位四元数。绕 Z 轴正转 90° 后加 (0,0,0.25)，(1,0,5) 应到 (0,1,5.25)，逐轴绝对误差上限 1e-14 世界单位。字段和重编码比较不设误差容限。负控逐次从有效状态出发，检查错误和快照。

本阶段只验证原图与 Mask 的路径和头部尺寸（开启 PNG、JPEG、TIFF），未完整解码像素、处理 EXIF、校验重投影质量或运行求解器。方向和缩放映射见 [#119](media.md)，外部工具授权见 [#120](pose-tools.md)，三表读取、双向引用核对和完整解码见 [#122](colmap-import.md)。未接入训练和权重。
