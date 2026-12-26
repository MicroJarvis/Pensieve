# P2-E1-S5 已有重建导入（#122）

`pensieve_io::colmap::read` 接受三表目录、数据集根目录、Mask 策略、调用方声明的来源版本、尺度和尺度策略。成功返回 [v1 只读重建](reconstruction.md)。例如自建夹具可用以下调用。

```rust
use pensieve_io::colmap::{Masks, read};
use pensieve_reconstruction::{Scale, ScalePolicy};

let result = read(&root.join("sparse/0"), root, Masks::Required,
                  "synthetic-122", Scale::Unknown, ScalePolicy::AllowUnknown)?;
let manifest = result.manifest();
```

## 数据边界

- 依据 COLMAP 3.11.1 的[格式说明](https://github.com/colmap/colmap/blob/3.11.1/doc/format.rst)及[字段定义](https://github.com/colmap/colmap/blob/3.11.1/scripts/python/read_write_model.py)，在 Rust 内独立解析小端 `cameras.bin`、`images.bin`、`points3D.bin`。三表均须存在且为普通文件。只接受契约支持的 0 SIMPLE_PINHOLE、1 PINHOLE、4 OPENCV。保留原参数、Hamilton WXYZ、世界到相机的平移、图像名、原像素坐标、表序及轨迹顺序。文件没有来源版本或米制换算字段。调用方应据实传入，未知尺度须显式放行。
- 原图为 `images/<name>`。必选 Mask 为 `masks/<name>.png`，例如 `masks/sub/a.png.png`。允许子目录，名称限 4096 字节内 UTF-8 相对路径，拒绝重复名称、路径穿越和反斜线。无 Mask 的整组数据须显式传 `Masks::None`。未提供混合或自定义命名表。复用 [#119 解码器](media.md)逐张解码并释放，Mask 为原始轴向 L8。保留原尺寸，不应用 EXIF 或重采样。调用方需保证受信的输入目录在导入期间不变。
- 三表按剩余字节约束记录数，拒绝截断和尾随内容。表错报文件名及读到的字节位置，媒体错报相对路径，契约错报字段路径。图像关键点的全 1 点 ID 表示未匹配，保留其坐标和索引。`Reconstruction::new_with_point_links` 先按 v1 核验唯一 ID、相机、位姿、文件头、轨迹和索引，再按每条观测消去完全相符的反向引用。缺项、错指或残留均拒收。v1 允许空点表，此时所有关键点均须未匹配。没有对场景几何作重投影质量判定。
- 本入口负责结构转换，调用方负责输入授权。实测仅用项目自建二进制和 PNG。没有运行、下载或捆绑求解器，未改变 [#120 台账与受审入口](pose-tools.md)，未授权真实第三方结果、接入训练或对外发布。

## 复验

```sh
python3 -B tools/recheck_colmap.py
cargo test --workspace --offline --locked --target aarch64-apple-darwin --lib -- colmap::tests point_links
```

专项在 `target/122/colmap-*` 生成新数据。Python 标准库直接写表，按独立预期核对探针返回的完整 JSON 和重建出的每个反向引用。三台相机、四张图、六个关键点、两个点及五条观测包含共享相机、乱序 ID、负零、非单位四元数、未匹配项和每次变化的高位 u64 点 ID。探针链接 Cargo 本次报告的库，运行时 PATH 指向空目录。两组正控分别有全量 Mask 和无 Mask。负控要求退出码 2、空标准输出和精确诊断，另对实际采集做缺项、伪造、截断、类别与退出码错配测试。Rust 测试枚举小模型三张表的全部不完整前缀。

完整回归按以下顺序逐条执行。已有脚本会重建同一路径的程序。需要本机 macOS、Metal 窗口会话、LLDB、锁定的 Rust 工具链和离线缓存。

```sh
python3 -B tools/recheck_headless.py
python3 -B tools/recheck_scene.py
python3 -B tools/recheck_navigation.py
python3 -B tools/test_recheck_navigation.py "上一步输出目录"
python3 -B tools/recheck_viewport.py
python3 -B benchmarks/zero_copy.py --purpose internal-training --regression
cargo fmt --all --check
rustfmt --edition 2024 --check tools/colmap_probe.rs
git diff --check f94a86b9f7f064d2fd66a7d1124b110331c6a6aa HEAD
```

最后一项仅限 Git 树。零拷贝回归逐个执行默认和 internal-training 的七组门禁、负控、全工作区全目标检查、测试、Clippy 和文档测试。默认禁用 brush-train、lpips 及已知权重。事项 173 内部仅限本机合成验证，`lpips_loss_weight=0.0`，禁止含权重产物外发、打包、安装和再分发。
