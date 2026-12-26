# P1-E3-S4 无头查看（#117）

## 命令

使用默认构建和本地普通 3DGS PLY。在仓库根目录执行，路径使用 UTF-8。示例要求 `home.png` 和 `orbit.png` 尚不存在。

```sh
cargo build --offline --locked --target aarch64-apple-darwin -p pensieve-cli
cli=target/aarch64-apple-darwin/debug/pensieve-cli
"$cli" inspect model.ply
"$cli" render model.ply --camera 0 0 0 --size 537 295 --output home.png
"$cli" render model.ply --camera 180 0 0 --size 537 295 --output orbit.png
```

命令按上面的顺序解析参数。`--camera` 的三个有限数分别是绕世界 Y 轴的角度（−360 到 360 度）、绕局部 X 轴的角度（−90 到 90 度）、相对 Home 的缩放档数（−12 到 12）。正一档使眼距减半。全零对应桌面 Home，180 0 0 对应向右拖动一个视口短边。相机采用[桌面自由视角](free-camera.md)的中心针孔和裁剪规则。仅支持围绕默认中心旋转和缩放。宽高为物理像素，每边 1 到 8192，乘积至多 16,777,216，另受设备和分配预算限制。

每次启动处理一个文件。`inspect` 和 `render` 都需要 GPU，均无窗口、表面和 UI 事件循环。本轮实测范围为 Apple Silicon macOS Metal。输出为无叠加层的黑底 RGB8 PNG。目标必须以 .png 结尾，父目录必须已存在。编码到同目录临时文件，写完并同步后通过 `persist_noclobber` 发布。已有普通文件、目录及符号链接都拒绝替换。正常错误返回时删除临时文件。进程被强杀或断电时可能残留临时文件。

## 自动化协议

stdout 恰好一行 JSON。stderr 有底层设备和加载跟踪，自动化只需读 stdout 和退出码。成功返回 0，字段如下。

| 字段 | 含义 |
| --- | --- |
| schema、status、command、input | 版本 1、ok、命令和传入路径 |
| points、bounds.min、bounds.max | 点数及中心坐标的 XYZ 包围盒。相机拟合另计两倍最大标准差 |
| metadata | name 文件名、asset 资产 ID、topology 和 data 版本、sh_count 每通道系数数、bytes 常驻参数字节数 |
| camera、image | 仅 render 返回。三个相机参数与图像的 format、width、height、path |

失败返回 1，输出 `schema`、`status="error"`、`code` 和可读的 `message`。代码包括 `usage`、`camera`、`size`、`load`（含设备初始化和解析）、`render`（含文件输出）及 `internal`。错误文字可含本机路径和操作系统信息。

相机错误均使用 `camera`。解析失败时消息包含无法解析的原参数，如 `invalid camera value A`。非有限数和越界值分别提示有限数要求和允许范围，并回显实际输入的三个参数。

[CLI](../apps/cli/src/main.rs) 只依赖 application 和 serde_json。[应用服务](../crates/pensieve-application/src/headless.rs) 复用 Studio 的 Load、BrushPly、Viewer.import、selected_asset 及 ModelRequest。通过条件变量等待发布，成功后按选中实例读取元数据。桌面和离线导出调用相同的 [Brush 编码](../crates/pensieve-brush/src/viewer.rs)，共享排序、投影和混合。导出单独创建可复制附件和暂存缓冲，等待提交和映射完成后移除行填充，保留预乘 RGB 作为黑底合成值。桌面双槽仍禁止复制。已有的每进程一次注册限制也适用于 Headless.open。

## 复验

使用 Rust 1.100.0、离线 Cargo 缓存、Python 3.11 和 Pillow（本机 13.0.0）、LLDB 与 Metal。专项使用 Studio 的离屏 UI，视口回归另需可用的桌面窗口会话。以下命令同样可在无 Git 的纯源码副本里运行。

```sh
python3 -B tools/recheck_headless.py
python3 -B tools/recheck_scene.py
python3 -B tools/recheck_navigation.py
python3 -B tools/recheck_viewport.py
python3 -B benchmarks/zero_copy.py --purpose internal-training --regression
cargo fmt --all -- --check
```

工作树另跑 `git diff --check ff588065fa067232d574ab3ebfc69a7f6bf3499d`。zero_copy 回归包含两种构建的七组门禁和正负控、全工作区全目标离线锁定 check、test、clippy -D warnings 和文档测试。保留 LLDB 探针的源码行号。默认构建禁入 brush-train、lpips、已知权重。事项 173 只允许 internal-training 在本机验证合成数据，`lpips_loss_weight=0.0`，不加载权重，含权重产物禁止外发、打包、安装及再分发。

[专项](../tools/recheck_headless.py) 重新准入后独立构建 CLI，检查依赖树和二进制。每次生成 `target/117/headless-<随机标识>`，保存同一个合成 PLY、[Studio 探针](../apps/studio/tests/metal/viewport.rs) 第 5 和第 6 帧实际 egui 合成区域、两张 PNG 及 logs 下的进程记录、双通道输出、退出码、摘要与指标。第 5 帧经鼠标拖动反转，第 6 帧经 Home 复位。两帧都要求与实测相机一致、5 点完全相等、537×295 个像素每通道绝对差至多 2/255。实测 M5 Max 两帧 RGB 最大差均为 0。另由 #114 的解析参考核对 Studio。参考帧摘要针对本机设备与驱动，换设备须独立复核。

[对照](../tools/test_recheck_headless.py) 基于当次进程记录变异，检查空跑、截断、跨轮、额外字段、类型、退出码、上传与采样、伪造图像及最后一像素差值 2 和 3 的边界。失败命令还比对输出目录前后状态，核对输入文件和已存在图像保持原样。只接受当前运行产生的数据，信任本地源码及工具链，不证明物理屏幕显示或其他平台一致性。

两个视角都逐块检查 PNG 长度、边界和 CRC，要求唯一的零长度 IEND 紧接文件末尾。直接解析 IHDR，要求 537×295、位深 8、颜色类型 2，压缩、滤波和隔行字段均为 0。连续 IDAT 共用一个 zlib 解压器，每行包含一个滤波字节和 537×3 个样本字节，合计 475540 字节。限量解压时只多留一个字节检测超限，检查每行滤波类型、精确长度、Adler-32 和流结束，不接受截断、尾随数据或额外流。通过后再解码比较像素。

相机反例逐一比对完整消息，交叉替换非有限、越界和解析错误。Studio 与 CLI 的三段上传必须依序为 200、60、20 字节，每段的偏移加长度不得超过该记录的缓冲容量。整套检查通过后才写入 `logs/metrics.jsonl` 和输出 PASS。
