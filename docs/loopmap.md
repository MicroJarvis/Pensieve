# P2-E1-S8 LoopMap 个人离线研究（#125）

2026-12-26。事项 265 的两项许可只覆盖取得人本人、同一台 Mac、固定自建静帧的个人非商业学术研究。[台账](pose-tools.md)分别登记调用和同次作业结果处理。任何一项缺失均不得启动这条端到端路径。通用发现、指定外部程序、任意已有结果、历史作业、其他后端、训练、商业、下载、外发、安装、打包和再分发均不在范围内。没有 COLMAP 求解或失败回退。

## 独立复验

在本机已有 Rust、Python 3.11、NumPy 1.26.4 和离线 Cargo 缓存条件下执行以下控制。无需受限材料。

```sh
python3 -B tools/check_pose_tools.py
python3 -B tools/test_check_pose_tools.py
python3 -B tools/recheck_loopmap.py
cargo test --locked --offline --target aarch64-apple-darwin -p pensieve-application --lib external::tests:: -- --nocapture --test-threads=1
python3 -B tools/recheck_colmap.py
```

[专项](../tools/recheck_loopmap.py)用自建三视图解析场景直接生成 NPZ。不同尺寸、文件顺序、两种旋转、非等焦距、多深度与两套尺度覆盖转换。[独立对照](../tools/test_recheck_loopmap.py)手写相机、四元数、像素、点、颜色及双向索引预期，逐字段核对类型和值，要求全部正负控齐全且失败阶段和原因准确。包括伪造证据、单观测、目标偏移、错误深度、非刚体、零基线、缺件、空结果、对象数组、越限、错误指纹、跨作业及无权操作。五视图解析对照另验固定计划摘要、可见性、逐条投影与证据篡改。受审静帧计划只在内存复核。专项结果在 `target/125/R2/geometry-*`。这些测试不能证明真实求解质量。

[五视图门限测试](../tools/test_loopmap_research.py)使用单独的纯色图和解析平面，走同一个 Python validate、Rust convert 和规范化候选核对。测试构建才有 research-control，使用与个人任务相同的单项门限，输出标记为合成。每例保留 464 条跨视图观测。中位数用全部目标的平移偏差，P95 只偏移末帧，最大值只改变一条轨迹的深度，相对差只改变一个目标观测的深度。

| 指标 | 下侧 | 等号 | 上侧 | 上侧拒绝位置 |
| --- | ---: | ---: | ---: | --- |
| 中位数，px | 2.5 | 3 | 3.5 | Python 聚合 |
| P95，px | 7.5 | 8 | 8.5 | Python 聚合 |
| 最大单项，px | 11.5 | 12 | 12.5 | Python 和 Rust |
| 相对空间差 | 0.24609375 | 0.25 | 0.25390625 | Python 和 Rust |

核对 quality.json、逐项 verdict.json 和 conversion.log，所有失败必须零候选。另有六种候选篡改及写入中断控制。正式 CLI 的 `--cancel-control` 仅运行内置隔离测试，用空权限字节，无法指定程序或输入。专项等进程树就绪后向 Python 父进程发送 SIGINT，核对退出 130、组内进程消失与工作区清理。整套成功标记在最后输出。

## 身份、调用与隔离

本机只读核查 facebookresearch/loopmap 的 `551a64e4ec9ec6f1b6e22516589888ed719cee05`。版本来自 `loopmap/_version.py` 的 1.0.0。入口和参数据 `pyproject.toml`、`loopmap/cli/infer.py` 与 `loopmap/cli/_arguments.py`。该命令没有通用的 `--version` 或 `--input` 协议。固定本机检查点、图像目录及 NPZ 输出，使用 `--device cpu --steps 8 --long-side 384 --resize-policy strict --num-gpus 1 --accelerate off --memory-efficient off`。受审安装使用 CPython 3.12.9、torch 2.16.0 和 facebook/loopmap@62fda961 对应的检查点。指纹见[内嵌监督程序](../crates/pensieve-application/src/external/loopmap.py)。无自动安装逻辑。

仅获准本人在原机私有环境可用 `python3 -B tools/loopmap_research.py --personal-offline` 创建新作业。无外部路径参数。缺本地权限、环境不符或质量超限均失败。不要把本地权限材料、图像、命令日志、模型或输出复制到其他树或共享证据。只共享脱敏结论。

1. [驱动](../tools/loopmap_research.py)核对本机和用户绑定、台账摘要及两项权限，建立随机私有作业。按文件名字典序准备 5 张 384×256 程序生成的 RGB 静帧，固定逐帧尺寸、摘要和 116 条轨迹。输入为只读文件。核对安装指纹和实机隔离效果。
2. [#121 执行器](external-jobs.md)的专用入口再次核对两项授权、监督解释器，清空环境，执行内嵌程序。核对源码、许可、解释器、运行库、依赖、权重、参数及输入清单指纹。沙箱禁止联网，按路径限制文件数据读取，只允许写入私有暂存及空设备。可信本机环境及检查期间不变的安装是前提。生命周期共用 600 秒预算、取消令牌、进程组回收和暂存析构。超时、取消和异常退出由自建进程实测。
3. Python 和独立会话内的 Rust 监督进程通过管道维持任务生命周期。终端中断或父进程退出关闭管道，Rust 取消令牌触发进程组回收。Rust 在私有输出管道中返回启动记录长度、启动记录与 NPZ 各自及拼接后的 SHA-256。启动记录位于模型可写区外，包含作业号、输入计划、模型和运行指纹、参数与环境。Python 重验处理权限、输入、摘要、启动记录及暂存清理后才解析。私有记录供同一次核验，禁止作为通用导入途径。NPZ 内嵌照片，全程按原图保护。仅独立验收和 Rust 转换同时通过才同步私有临时文件并原子创建候选，已有目标不得覆盖。保留本次干净源码 HEAD，不修改项目存储。

## 输出与几何

[解析器](../tools/loopmap_npz.py)限制压缩包和累计解压各 20 MiB，中央目录 4096 字节，每个数组头最多 4096 字节。仅接受 7 个确定名称的 DEFLATE、NPY v1、C 顺序成员，按预定类型与形状读取缓冲区，禁用对象与 pickle。下表的 N、H、W 来自已核对的计划。

| 字段 | 类型和形状 | 核验 |
| --- | --- | --- |
| frames | 固定宽 Unicode，N | 与计划同名同序 |
| images | f32，N×3×H×W | RGB 逐值一致 |
| intrinsics | f32，N×3×3 | 正焦距、零倾斜、中心和齐次行 |
| camera_to_world | f32，N×4×4 | 首帧单位、正交、右手系及齐次行 |
| depth | f32，N×H×W | 正轴向 Z 深度 |
| points | f32，N×H×W×3 | 世界坐标，逐像素与反投影交叉核对 |
| refinement_steps | i64 标量 | 8 |

依据 `loopmap/inference.py` 的 ImageTransform 和 load_image_sequence、`loopmap/utils/camera.py` 的射线构造，输入按 EXIF 转正、首图长边比例缩放、逐轴按 16 像素半入取整并双三次重采样。受审帧均为正向且网格等大。原生整数像素中心转换到原图左上角为原点的契约时，观测和主点均先加 0.5，再逐轴乘原尺寸与网格尺寸之比。焦距只乘比例。深度按整数行列直接取样。每帧独立 PINHOLE，世界到相机为 R 转置和负的 R 转置乘相机中心，四元数按 WXYZ。保留 LoopMap 来源、版本和未知尺度，要求公制的入口拒收。[转换器](../tools/loopmap_probe.rs)复用 [#122](colmap-import.md) 的双向引用和原图解码检查及 [v1 契约](reconstruction.md)。

原生输出无稀疏轨迹。[静帧计划](../tools/loopmap_stills.py)在求解前由三层独立纹理及已知运动确定对应，查验各视图 9×9 邻域和遮挡。[几何对照](../tools/loopmap_truth.py)按解析平面深度和相机基线复核源目标可见性与轨迹。第一条计算路径固定第 0 帧世界点，以线性方程投到其余 4 帧。另一条从轴向深度、逆内参和姿态转置独立计算，另验整体七倍缩放。全部 464 项都参与，单观测自投影不计入跨视图指标。像素误差中位数上限 3、P95 上限 8、单项上限 12，锚点与目标世界点间距除以锚点在目标相机的 Z 上限 0.25。超限整组拒收，禁止剔点重算。仅凭固定自建静帧无法推断自然场景、其他尺寸、其他设备或重复运行的质量。
