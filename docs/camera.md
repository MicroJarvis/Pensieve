# P1-E2-S3 相机数学（#113）

## 坐标与裁剪

`pensieve_scene::camera` 用锁定的 glam 0.33.12 和双精度列向量。Project 的 Camera 节点可以先占位，再用 `set_camera` 绑定已校验的内外参及裁剪面。删除节点时一并移除标定。位姿使用绝对世界坐标，分组不施加额外的实例变换。

- 世界和相机均为右手系。相机 +X 向右、+Y 向下、+Z 向前，单位姿态下与世界轴重合。世界点、平移、相机深度、裁剪距离共用一个场景长度单位。未标定尺度的重建保持原尺度，不推断米制。
- [COLMAP images.txt](https://colmap.github.io/format.html#images-txt) 的 Hamilton 四元数顺序为 WXYZ，`Pose::from_colmap` 转成 glam XYZW 并归一化。外参从世界到相机，`Pc = R Pw + t`。相机中心 `C = -Rᵀt`，反变换 `Pw = C + Rᵀ Pc`。零四元数、非有限值与无法归一化的输入均报错。
- `Frustum::project` 先按轴向深度 `Z = Pc.z` 剔除。要求 `0 < near ≤ Z ≤ far` 且 `near < far`，裁剪面有限。光心与后方、近面前、远面后分别报告 `BehindCamera`、`BeforeNear`、`BeyondFar`。单位射线上的距离通常不等于 Z。
- 旋转和平移会让理论上在面上的点在双精度变换后偏离数个末位。`Pose::view_point` 对有限正深度按变换操作数的最大绝对值取 16 倍 f64 机器精度的舍入范围，并以 `Z·sqrt(ε)` 和裁剪跨度的 1/4 为上限。在该范围内将 Z 归到对应面，投影、包含判定和 NDC 深度共用此值。Z 仅变号或原样传递时不调整。调用者直接提供给逆投影的深度仍严格判定。
- 归一化坐标 `x=X/Z, y=Y/Z`。无畸变时直接使用。OpenCV 取 `s=x²+y², d=1+k1·s+k2·s²`，`xd=x·d+2·p1·x·y+p2·(s+2x²)`，`yd=y·d+p1·(s+2y²)+2·p2·x·y`。
- 零偏斜内参按物理像素计，`u=fx·xd+cx, v=fy·yd+cy`，允许非方形像素和偏心裁切。左上角为原点，索引 (i,j) 的中心为 (i+0.5,j+0.5)。COLMAP 的主点直接使用。若外部标定以整数为像素中心，应先给主点与观测各加 0.5 一次。屏幕 NDC 为 `(2u/W-1, 1-2v/H, (1-near/Z)/(1-near/far))`，Y 向上、深度近 0 远 1。
- 视锥使用畸变后的半开区间 `[0,W) × [0,H)`，左右和上下分别判定。畸变使侧边弯曲，`contains` 与投影共用同一判定。点判定不代表有面积的高斯覆盖。反投影接受像素与 Z。射线从 C 出发，世界方向取 `normalize(Rᵀ(x,y,1))`。
- 为防止镜头折返后重新入画，OpenCV 路径要求从光轴到半径 r 的圆盘上雅可比正定。取 `1+3k1·t+5k2·t²` 在 `0≤t≤r²` 上的最小值，扣除切向扰动上界 `6r·hypot(p1,p2)`。下界非正时保守拒绝，可能缩小强畸变镜头的可用区。逆畸变从光轴做至多 32 轮阻尼 Newton，每轮最多 24 次试步，像素残差 ≤1e-9 才接受。无法反解时显式报错。

## 模型交集

核对 [COLMAP 3.12.6 sensor/models.h](https://github.com/colmap/colmap/blob/3.12.6/src/colmap/sensor/models.h) 与 Brush `f0c682ccd370c4d1b7fa6ef60c02531587de82d2` 的 `crates/colmap-reader/src/lib.rs`、`brush-dataset/src/formats/colmap.rs`、`brush-render/src/camera.rs` 和 `kernels/camera_model`。此处只处理已解析的参数，无数据集读取依赖。

| COLMAP 标识与参数 | 该版 Brush 导入路径 | 本次支持 |
| --- | --- | --- |
| SIMPLE_PINHOLE，f cx cy | Pinhole | 两轴用 f |
| PINHOLE，fx fy cx cy | Pinhole | 无畸变 |
| OPENCV，fx fy cx cy k1 k2 p1 p2 | RadialTangential8 | k3 到 k6 全零 |
| SIMPLE_RADIAL、RADIAL、FULL_OPENCV | RadialTangential8 | 拒绝这些输入标识，不截断额外系数 |
| SIMPLE_RADIAL_FISHEYE、RADIAL_FISHEYE、OPENCV_FISHEYE | KannalaBrandt4 | 拒绝 |
| THIN_PRISM_FISHEYE | ThinPrismFisheye | 拒绝 |
| FOV | 警告后按针孔 | 拒绝 |
| RAD_TAN_THIN_PRISM_FISHEYE 或未知名称 | 固定版读取器未列出 | 拒绝 |

独立畸变记录只接受 `NONE`（0 个系数）和 `OPENCV`（4 个系数）。相机及畸变名称大小写敏感，数量必须完全一致。适配器只公开 `RenderCamera` 和本地错误。Brush 使用相机到世界的旋转与中心、弧度视场角、`center_uv=(cx/W,cy/H)`。按模型调用上游 `focal_to_fov`，再经上游 `focal` 和 `center` 复核。主点欧氏误差或相对焦距误差乘对应画幅超过 0.01 px 时拒绝，避免 RT8 固定点反算失效。FP32 位姿在大世界坐标下可能丢失精度，样本容差不外推到任意尺度。

Brush 相机本身无近远面，适配器单独保存。该版 `render.rs` 与 `kernels/project_forward.rs` 对高斯另有 Z 上限 1e10，针孔有 Z 下限 0.01，RT8 使用对角视场角加余量的角度判定。不能用它们替代视口裁剪。`kernels/rasterize.rs` 采样像素索引加 0.5。

## FP32 外参精度检查

转换前以整台相机的可见范围估算最坏像素误差。回读上游标定只能验证相机参数，无法覆盖 FP32 世界点取整、矩阵求逆和乘加时的消减误差。长焦、近裁剪面很近且有平移时，极小的位置误差就能超过半像素。

1. 用画幅四角距主点的最大归一化半径和 Brown–Conrady 位移下界包住可见光线。若某半径的最小径向投影已越过画幅，或该半径已超出视口接受的单调区，则可停止扩大圆盘。
2. 以真实 Z 为单位，写成 `Pw/Z = C/Z + Rᵀ(x,y,1)`。把 Brush 实际 `world_to_local` 的 FP32 矩阵提升到双精度，与场景逆变换相乘，用偏离单位变换的量界定系统误差。常数项在 near 处最大。按每行非零项数另计世界点转 FP32、点积和加平移的舍入。
3. 分别估计横向与深度误差，经过透视除法、畸变雅可比上界和焦距换算为像素，再计入标定回读及镜头运算余量。预算超过 0.5 px、找不到有效界或中间量可能溢出时返回 `CameraConversionError::ViewPrecisionLoss`。该检查可能拒绝某些单个点能准确投影的相机。CPU 双精度视口仍可使用原相机，适配器不擅自改变裁剪面或镜头。

## 离线复验

在内部验证主机运行以下命令，固定输入见 [reference.json](../crates/pensieve-brush/src/camera/reference.json)。文件只包含自建数值。保留原 6 组 27 点，新增针孔和 OPENCV 各 2 点，均为窄视角、旋转平移、Z=0.13、离轴的交叉样本。裁剪区间 [0.125,128]，有效点必须全部入画。参考值独立按有理数代入上述公式，转为双精度存储。旋转分别用恒等、绕 Y 轴正转 90° 的 (Z,Y,−X) 和循环置换 (Z,X,Y)，再加文件中的 t。宽窄针孔水平视场约 179.05° 和 0.92°。

```sh
cargo test --locked --offline --workspace --target aarch64-apple-darwin --lib -- --test-threads=1 --nocapture
```

逐点输出视口、逆投影往返、适配后回读标定的投影与参考之差。macOS 另用真实 Brush `world_to_local`、`build_pinhole_params` 和 Metal 上的 `camera_model::project` 计算投影，同时与独立参考及视口比较。每项为二维欧氏像素距离，单点上限 0.5 px。GPU 测试每次通过同一设备的 12 B 计账张量传入相机点并读回诊断值，不执行整帧渲染或训练。另用 17×9 个像素、三个深度复验畸变逆投影。非 macOS 仅执行 CPU 对照。
