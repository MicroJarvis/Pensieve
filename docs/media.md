# P2-E1-S2 照片与视频帧预处理（#119）

[架构 §7](architecture.md#7-相机位姿与重建前端) 的前端使用 [io::media](../crates/pensieve-io/src/media.rs) 读取自建夹具，[reconstruction::preprocess](../crates/pensieve-reconstruction/src/preprocess.rs) 处理像素与相机几何。原文件与 [v1 契约](reconstruction.md) 保持不变。真实媒体、外部解码器、容器、求解器、下载、训练和分发均未放行，详见 [#120](pose-tools.md)。

## 输入与索引

- 调用方提供隔离且不变的本地夹具文件和原始栅格标定。用 `Calibration::intrinsics()` 从 #118 取得标定。每个 `Batch::photo` 可各自指定相机，单次 `Batch::video` 共用一份标定。输出尺寸按校正方向后的宽高指定，省略时保留校正后的尺寸。
- `VideoDecoder::Sequence` 只接受给定的静帧序列。媒体路径是源标识，每帧另给文件、可选 Mask、严格递增的 u64 源帧号和非递减的 i64 微秒时间戳，可有间隙或负时间起点。没有按帧率推算时间。外部请求在查找、读媒体或运行前通过 `Action::Invoke` 拒绝，手动路径同样适用。
- `Selection::Frames` 按请求顺序提取，允许重复，缺帧报错。`EveryNth(n)` 从首个源帧号开始按差值是 n 的倍数筛选。`EveryMicros(t)` 选首帧及距上个已选时间至少 t 微秒的首个后继帧。间隔须非零。空选择报错，跳过的帧只检查时间线，不读像素。
- `Batch::frames()` 用零基处理索引查找结果。每个 `ProcessedFrame` 含 RGBA8 图、可选灰度 Mask、双向映射与可序列化的 `FrameIndex`。索引保留媒体路径、帧文件、Mask 路径、源帧号和时间、处理索引、方向、原始与输出尺寸。照片帧号与时间为空。用 UTF-8 路径导出 JSON，读取方须保持整数精度。索引与原始标定合用可重建变换。写文件和工程持久化由上层负责。
- 发生错误时整次追加回滚。`MediaError` 包含原因、媒体路径、适用的源帧号和具体出错文件。拒绝未授权调用时另保留组件及请求。序列输出驻留内存，长序列应分批。单个文件上限 256 MiB，输入及输出各限 64 Mi 像素，另遵循解码库分配限制。没有总批次内存预算。

## 几何与格式

PNG、JPEG、TIFF 通过文件内容识别，显式限定这三种格式，读取静态首图并按锁内 image 的方向接口解释 EXIF 或 TIFF Orientation。无可识别方向时库默认 1。PNG 和 JPEG 还要求标准 IEND 或 EOI 在文件末尾。解码器允许的部分异常、附属元数据损坏和多页文件完整性超出检查范围。Mask 使用解码为 L8 的单通道原始栅格，长宽必须与校正前图像一致，忽略其独立方向标签。图像和 Mask 共用一次整数最近邻查表，保留离散标签。没有色彩管理、抗锯齿过滤或高位深输出。

按 [#113](camera.md) 左上角原点，像素中心为索引加 0.5。EXIF 5–8 先交换两轴，再按方向反射。连续坐标水平镜像取 W−u，竖直取 H−v。按输出与校正尺寸之比逐轴缩放。主点同样变换，焦距仅交换和缩放。逆采样对处理图中心除以缩放再向下取整，恰在边界时取校正坐标较大的像素，最后反射整数索引并还原轴顺序。

对原图观测用 `to_processed`，对处理图观测用 `to_source`。三维点先按原始位姿求相机点，再用 `camera_point` 交换和反射 X、Y，保持 Z，配合 `processed()` 内参投影。反射无法用右手系旋转四元数表达。OPENCV 径向系数保持原值，切向向量 (p2,p1) 与相机点的横纵分量同变换。

## 复验

```sh
python3 -B tools/check_pose_tools.py
python3 -B tools/test_check_pose_tools.py
cargo test --locked --offline -p pensieve-io -- --nocapture --test-threads=1
```

[测试](../crates/pensieve-io/src/media/tests.rs) 运行时自建 12×8 PNG，RGB 编入列、行与帧标识，Mask 写入原像素序号。以手写方向表和整数逆映射检查每个输出像素及 Mask，要求零差异。用非中心、非方像素、含切向畸变的 OPENCV 标定及旋转平移位姿，经 #113 Frustum 对照可见点和原图像素中心的射线。逐点输出投影对照及双向映射的欧氏误差按帧取最大，阈值 1e-9 px。另验 JPEG 方向、TIFF 默认方向、不等时距与稀疏帧号、索引 JSON 往返、失败定位及外部请求拒绝。
