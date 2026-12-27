# 照片训练与无窗批处理（#137）

Studio 和 CLI 都调用 [Pipeline::run](../crates/pensieve-application/src/pipeline.rs)。两入口按相同顺序选择本机求解器。启动前请确认安装来源可信并已获相应用途许可。无窗训练仍需要可用的 wgpu 计算设备。本专项在 macOS Metal 上验证。

## 输入与启动

作业文件 `job.json` 示例

```json
{
  "photos": "/data/set-a",
  "output_dir": "/data/run-a",
  "steps": 1000,
  "export_path": "models/scene.ply",
  "cancel_file": "/data/stop-a"
}
```

- `photos` 指向 2 至 64 张 JPEG、PNG 或 TIFF 的目录。仅处理顶层常规文件。按文件名排序，EXIF 转正，长边缩放为 384，短边取最近的 16 像素倍数。各图网格必须一致。相邻照片应有视差和重叠。
- `steps` 为 1 至 100000000 的整数。每项使用单独的 `output_dir`。可省略 `export_path`，空值或空字符串也取 `model.ply`。相对导出路径以输出目录为基准，其他相对路径以进程工作目录为基准。桌面和命令行跨目录复用时建议填绝对路径。作业只接受具名 JSON 对象，位置数组、标量、重复或未知字段会报错。
- `cancel_file` 可省略。指定时，创建该文件会取消该项，已有文件也会触发取消。重跑前先移走该文件。

在 Studio 拖入目录或单作业 JSON，也可以在 **Train photos** 中输入照片目录、输出目录、步数、PLY 路径、SOG 路径和 SOG 版本。点击 **Solve and train**。预览帧与步号、损失、耗时一同提交。**Pause** 和 **Resume** 在步边界生效。**Stop** 保留已完成的步并继续评测和发布，在首步提交前点击时会先完成首步。**Cancel** 放弃当前作业。成功或停止后，主视口直接选中同一版本的 GPU 资产。左键拖动环绕，右键或中键拖动平移，滚轮缩放。结果栏显示评测与自动保存路径。可编辑另存路径并点击 **Export PLY** 或 **Export SOG** 保存该步的副本，SOG 默认使用 v3 并要求 `.sog` 后缀。

批文件 `batch.json` 示例

```json
{
  "jobs": [
    {"photos": "/data/set-a", "output_dir": "/data/run-1", "steps": 1000},
    {"photos": "/data/missing", "output_dir": "/data/run-2", "steps": 1000},
    {"photos": "/data/set-b", "output_dir": "/data/run-3", "steps": 500}
  ]
}
```

```sh
cargo build --offline --locked --release -p pensieve-cli -p pensieve-studio
target/release/pensieve-cli run --config job.json
target/release/pensieve-cli batch --config batch.json
target/release/pensieve-cli inspect /data/run-a/models/scene.ply
target/release/pensieve-cli render /data/run-a/models/scene.ply --camera 23 12 1 --size 640 360 --output preview.png
```

stdout 只有一行 JSON，跟踪和子进程日志进入 stderr。作业按顺序执行，队列摘要的 `jobs` 按零基 `index` 列出状态、阶段、原因、输入、实际步数、版本、指标、归档和导出路径。退出码 0 表示全成功，1 表示含失败，2 表示有取消且无失败。配置文件限 16 MiB，批队列限 1 至 4096 个作业。语法损坏、批外层结构错误、空队列或超过整批资源上限时，在任何作业开始前返回单条错误和退出码 1。

[配置解析器](../crates/pensieve-application/src/pipeline/config.rs) 使用借用的 RawValue 按 JSON 词法边界保留每项原文，再逐条解码。即使某项含有 `1e400`、135 层嵌套、位置数组或重复字段，其余作业仍按索引执行。配置拒收发生在访问照片、创建输出或启动求解器之前。成功报告的路径来自校验后的作业配置。求解失败、取消、写入冲突也只影响该项。

## 求解器与交接

- 没有注入外部求解器时，Studio 和 CLI 优先读取 `PENSIEVE_LOOPMAP_HOME` 指定的绝对安装目录。只有该变量未设置时才自动探测 `~/Projects/loopmap-local`。显式指定的相对、空或无效路径会报错，不回退到默认目录。默认目录不存在时会提示设置变量。安装目录下须有 `.venv/bin/python`、`repo/loopmap` 和 `model.safetensors`。使用 [离线适配器](../crates/pensieve-application/src/pipeline/loopmap_local.py) 调用 LoopMapper，CPU 固定八次求精，按邻帧投影和深度一致性生成稀疏轨迹。不会下载模型。自动发现仅判断路径和文件是否存在。[#125 个人研究](loopmap.md)的原许可和历史产物不适用于照片训练。
- 可以通过 `PENSIEVE_LOOPMAP_SOLVER` 选择可信可执行文件的绝对路径，优先于上述安装。程序以清空的环境运行，参数依次为私有 PNG 目录和待创建的 samples.json 路径，须正常退出并生成至多 16 MiB 的常规文件。Unix 进程组受取消和 1200 秒超时监督。外部程序能读取交给它的图像，请只选择可信代码。作业 JSON 无法指定命令。Rust 集成可注入 [Solver](../crates/pensieve-application/src/pipeline/solver.rs)。
- 样本格式见[解析器](../crates/pensieve-reconstruction/src/loopmap.rs)和[独立立体求解示例](../tools/recheck_pipeline.py)。`grid` 为宽高，`views` 按 000.png 起依次给出 name、size、camera_to_world 和 intrinsics，首帧为单位位姿。每条 `tracks` 包含至少两个不同视图的观测，各含零基 view、整数中心 pixel、世界坐标 xyz 与 RGB 字节 rgb。
- 检查输入摘要、相机、正深度、跨视图基线和重投影、观测链接、锚点颜色后，自动确认当前 Wizard 修订并只交付一次。旧样例入口仍拒绝训练。

## 模型与归档

照片路径采用固定点数的 SH0 高斯、Brush 可微渲染、RGB L1 和 Adam。末张参与几何求解，优化器仅按顺序循环其余视图。末张用于 offline_eval 的 PSNR 和 SSIM，未验证权重的 LPIPS 在结果中给出不可用原因。训练结束后按实际步号发布，评测前后核验参数和版本。输出目录的 `evaluation.json` 包含作业配置、检查摘要和评测快照，分享前请检查路径信息。

评测归档、PLY 和 SOG 分别在目标目录暂存，均禁止覆盖。任一模型发布失败会撤回本次新建的归档和本次已发布模型，Studio 保留内存模型供另存。多个文件分开提交，进程突然断电时无法保证跨文件事务。SOG 使用 `pensieve-io::sog` 的 v2/v3 编解码，CLI 的 `inspect` 与 `render` 也接受 `.sog` 输入。

## 双版专项

需要离线 Cargo 缓存、Metal、Python 3.11 或更高版本、NumPy 和 Pillow。请使用新目录。

```sh
out=$(mktemp -d)
python3 -B tools/recheck_pipeline.py debug "$out/debug"
python3 -B tools/recheck_pipeline.py release "$out/release"
```

专项生成有视差的三张照片，注入独立立体求解器，另在临时 HOME 中以解析数组替代模型推理，验证两端默认探测、显式覆盖、错误路径和安装缺失提示。批隔离回归逐一核对首末项输入路径、资产编号、步号、PLY 和评测归档，包括位置数组试图抢占末项输出目录的情形。覆盖无窗 Studio 真正的 Metal 画面、交互与训练控制，CLI 单项和混合队列、双入口数值容差、独立二进制解析、inspect 和 render。Metal 并行归约及等深排序可能有微小差异，同会话另存按字节比较。验证未使用私人权重，不能据此判断真实 LoopMap 求解质量。
