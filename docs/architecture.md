# Pensieve 架构设计文档

> 基于 Elon 提出的全新 3DGS 桌面软件架构方案整理，统一采用 **Pensieve** 项目命名（基准参考本地 Brush `f0c682cc` 源码审阅与 Truck 30,000 步摸底实测）。

## 1. 总体架构与核心原则

Pensieve 采用 **Rust + Brush + wgpu + egui** 技术路线，定位为以编辑器为核心的跨平台专业级 3DGS 桌面软件。整体采用模块化单体架构（Modular Monolith），单进程、多线程、统一 GPU 设备，以 Rust Cargo Workspace 管理全部模块。

```mermaid
flowchart TB
    subgraph UI["表现层 · Presentation"]
        Desktop["桌面编辑器"]
        Viewport["3D 视口"]
        Inspector["属性面板"]
        Timeline["时间轴"]
        CLI["CLI / 自动化"]
    end

    subgraph APP["应用层 · Application"]
        Project["项目管理"]
        Training["训练任务管理"]
        Editing["编辑命令系统"]
        History["Undo / Redo"]
        Jobs["后台任务调度"]
    end

    subgraph DOMAIN["领域层 · Domain"]
        Scene["场景树"]
        Asset["资产管理"]
        Camera["相机与位姿"]
        Modifier["非破坏性修改器"]
        Selection["选择集"]
    end

    subgraph ENGINE["引擎适配层 · Engine"]
        Trainer["Training Engine"]
        Renderer["Render Engine"]
        EditorGPU["GPU 编辑算子"]
        Runtime["GPU Runtime"]
    end

    subgraph BRUSH["Brush 后端"]
        BT["brush-train"]
        BR["brush-render"]
        BL["brush-loss"]
        BD["brush-dataset"]
        BS["brush-serde"]
    end

    subgraph GPU["计算基础设施"]
        Burn["Burn / CubeCL"]
        WGPU["wgpu"]
        HW["Metal / Vulkan / DX12"]
    end

    UI --> APP
    APP --> DOMAIN
    DOMAIN --> ENGINE
    Trainer --> BT
    Renderer --> BR
    BT --> BL
    BT --> BD
    BR --> BS
    EditorGPU --> Runtime
    BRUSH --> Burn
    Burn --> WGPU
    Runtime --> WGPU
    WGPU --> HW
```

核心设计原则如下。

- Brush 负责底层 3DGS 训练与可微高斯光栅化计算。
- Pensieve 自主掌控场景管理、非破坏性编辑系统、项目工程文件、训练工作流与用户交互。
- 训练、渲染与编辑共用一套资产和场景模型。
- 所有 GPU 资源由统一运行时协调分配与回收。
- UI 与底层训练及张量实现彻底解耦。
- 全部核心能力均支持无界面 CLI 调用与自动化批处理。

## 2. 技术选型

| 技术领域 | 选型 | 理由 |
|---|---|---|
| 开发语言 | Rust | 内存安全、高性能与跨平台能力 |
| 桌面 UI | `egui` + `eframe` | 适合多面板编辑器、视口嵌入与 GPU 纹理共享 |
| 图形接口 | `wgpu` | 与 Brush 计算后端统一，覆盖 Metal / Vulkan / DX12 |
| 训练引擎 | `brush-train` | 直接复用 3DGS 训练、优化器与增密算法 |
| 渲染引擎 | `brush-render` | 直接复用可微高斯光栅化与畸变相机模型 |
| 张量计算 | Burn + CubeCL | 沿用 Brush 现有技术栈 |
| 数学库 | `glam` | 与 Brush 统一，消除数学类型转换摩擦 |
| GPU 编辑算子 | WGSL / CubeCL | 支撑高性能拾取、选择、裁剪与批量属性修改 |
| 异步任务 | Tokio | 文件 I/O、网络与后台异步调度 |
| CPU 并行 | Rayon | 数据转换与批量预处理 |
| 项目元数据 | SQLite | 事务一致性、索引与版本管理 |
| 模型存储 | 分块二进制文件 | 支撑大规模资产与增量保存 |
| 数据交换 | PLY / SOG | 兼容外部 3DGS 工具链与交付生态 |
| 相机位姿前端 | COLMAP / GLOMAP / LoopMap 适配器 | 独立于训练引擎，可按场景插拔 |

`egui-wgpu` 支持直接注册原生 GPU 纹理，`eframe` 可访问底层 `wgpu` 渲染状态，为训练输出直达编辑器 3D 视口提供良好的零拷贝集成基础。

## 3. 代码仓库组织

```text
Pensieve/
├── Cargo.toml
├── Cargo.lock
├── docs/
│   └── architecture.md
│
├── apps/
│   ├── studio/                  桌面编辑器应用
│   └── cli/                     无头运行与批处理 CLI
│
├── crates/
│   ├── pensieve-core/           基础类型、配置、错误与取消契约
│   ├── pensieve-scene/          场景树与资产/实例模型
│   ├── pensieve-project/        工程文件与版本管理
│   ├── pensieve-application/    应用服务、会话与后台任务调度
│   │
│   ├── pensieve-engine/         引擎抽象接口
│   ├── pensieve-brush/          Brush 后端适配层（唯一直接依赖 Brush）
│   ├── pensieve-gpu/            统一 GPU 设备、预算与资源管理
│   │
│   ├── pensieve-editor/         编辑命令、选择集与非破坏性修改器
│   ├── pensieve-viewport/       视口渲染、拾取与辅助绘制
│   ├── pensieve-io/             模型与数据集导入导出
│   ├── pensieve-reconstruction/ 相机位姿与稀疏重建前端适配
│   │
│   └── pensieve-ui/             UI 面板与交互组件
│
├── tests/
│   ├── datasets/
│   ├── rendering/
│   ├── training/
│   └── editing/
│
├── benchmarks/
└── tools/
```

`pensieve-engine` 与 `pensieve-brush` 之间的隔离边界是仓库解耦的核心。整个 workspace 中只有 `pensieve-brush` 直接依赖 Brush 的训练、渲染与张量结构，其他业务 crate 仅通过 `pensieve-engine` 定义的接口交互，将上游升级或算法演进的影响限制在适配层内。初期仅实现 Brush 单后端，避免过早引入复杂的动态插件系统。

## 4. 统一场景数据模型

编辑软件需要同时管理多模型、相机、选择集、编辑历史与场景组合，工程层级组织如下。

```text
Project
├── Datasets
│   ├── Dataset_01
│   └── Dataset_02
├── Assets
│   ├── Truck.gs
│   ├── Building.gs
│   └── Tree.gs
├── Scene
│   ├── Environment
│   │   ├── Building
│   │   └── Trees
│   ├── Vehicle
│   │   └── Truck
│   ├── Cameras
│   └── CropVolumes
├── Training Runs
│   ├── Run_001
│   └── Run_002
└── Animations
    └── CameraPath_01
```

### 4.1 资产与实例分离

当场景中复用同一高斯资产（例如放置 20 棵相同的树）时，底层只存储一份高斯资产，各场景节点仅持有各自的变换矩阵、可见性与实例属性。资产由资源管理器统一持有，节点通过资产 ID 引用；最终渲染时对所有可见实例统一执行深度排序与透明度合成，保证多模型间的正确遮挡关系。

```mermaid
flowchart LR
    A["Tree 高斯资产"] --> B["实例 1"]
    A --> C["实例 2"]
    A --> D["实例 3"]
    A --> E["实例 20"]

    B --> F["场景合成"]
    C --> F
    D --> F
    E --> F
```

### 4.2 高斯数据布局与稳定身份

训练核心参数沿用 Brush 原生连续张量布局，编辑属性独立存放以避免污染训练模型。

| 属性 | 数据布局 | 类型 |
|---|---|---|
| Position | `[N, 3]`（物理合并于 `[N, 10]`） | FP32 |
| Rotation | `[N, 4]`（物理合并于 `[N, 10]`） | FP32 |
| Log Scale | `[N, 3]`（物理合并于 `[N, 10]`） | FP32 |
| SH Coefficients | `[N, K, 3]` | FP32 |
| Opacity Logit | `[N]` | FP32 |
| Selection Mask | 位图 | `u32` |
| Visibility Mask | 位图 | `u32` |
| Stable ID | `[N]` | `u64` 或双 `u32` |

#### P1-E1-S3 连续参数与位图（#109）

[引擎参数](../crates/pensieve-engine/src/gaussians.rs)由三段独立、行主序、无填充的 FP32 数组组成。点 `i` 的变换从 `10*i` 起依次为位置 XYZ、四元数 **WXYZ**、对数尺度 XYZ。高斯旋转的实部在前，和场景实例 `LocalTransform::from_trs` 的 XYZW 顺序不同。第 `j` 项 SH 的 RGB 从 `3*(i*K+j)` 起，DC 在首项，`K=(degree+1)²`，支持锁定版 Brush 的 1、4、9、16、25。透明度保存原始 logit。构造时核对三段长度及乘法溢出，布局转换保留位模式，不做四元数归一化、尺度指数化、颜色换算或 sigmoid。

[适配层](../crates/pensieve-brush/src/splats.rs)的 `SplatFields` 对应 Brush `f0c682c` 的 `gaussian_splats.rs` 中 `Splats::from_raw` 前五个参数。按行合并或拆出前三项，SH 和 logit 数组直接移交。主机端支持 N=0，三段和两张位图均为空，保留 K。空模型不提交给按 N 做除法的上游构造器。转换仅用于主机数据交换，不给训练或逐帧显示增加回读。

[场景侧表](../crates/pensieve-scene/src/masks.rs)按当前点序分别保存选择和可见标志，各占 `4*ceil(N/32)` 字节。点 `i` 对应字 `i/32` 从低位数起的第 `i%32` 位。初始全未选、全可见。导入拒绝字数不符及未用高位非零的输入。批量设置先验证全部索引，重复下标幂等。截断只保留两表共同前缀，禁止扩展。侧表无参数写入口，点序变化后调用方须同步更新映射。下标只在该版本内有效。

#### P1-E1-S4 稳定点身份（#110）

[AssetPoints](../crates/pensieve-scene/src/points.rs) 在主机端为一个资产持有一份连续参数、两张位图、按行排列的 `StablePointId(u64)` 数组和 ID 到当前行的哈希表。与项目元数据分开持有，多个实例共享同一份表。资产所有者须为新资产分配独立的 `AssetId`，不得重建同名表重置计数器。构造时传入已发出的最大号，通常为零。新增点从下一号连续分配，删除不回退，允许发出 `u64::MAX`，整批超限则拒绝。

点键由资产 ID 和稳定点 ID 组成。`PointRef` 携带含资产 ID、拓扑版本和数据版本的 `PointVersion`。两个版本从零开始。追加、删除、交换或重排改变点序时两者各加一。同序同形状替换参数或改变位图只增加数据版本。空追加、原序保留、原位交换和重复设置同一位不增加版本。版本溢出拒绝提交。按行取引用、按引用查行和写操作都校验资产和两项版本。跨版使用须显式在原资产的新版本按 ID 重查，已删除的 ID 无映射。

`permute` 要求完整排列，`compact` 只保留指定行。输入均按输出顺序列出互异的旧行号。先构造新映射、位图和三段参数，成功后整体替换。`swap` 原地同步交换，`append` 先检查批量分配范围和容量，新点默认未选、可见。参数搬移保持 FP32 位模式。训练分裂、父子继承和持久化另见[共用协议](story-points.md#p2-至-p4-身份事务与精确性)。

#### P1-E2-S1 PLY 资产（#111）

装配端给 [PlyAssets](../crates/pensieve-io/src/ply.rs) 传入 [BrushPly](../crates/pensieve-brush/src/ply.rs)。I/O 只依赖本地接口和主机参数。适配器用锁定的 `brush_serde::import::load_splat_from_ply` 读取每批，禁用抽样，经 `SplatFields` 转入 #109 的三块连续数组。整个过程不创建设备或张量。

```rust
use pensieve_brush::BrushPly;
use pensieve_io::ply::{Import, PlyAssets};
use pensieve_scene::AssetId;

// bytes、more、replacement 分别是三个完整 PLY 文件的字节切片。
let mut assets = PlyAssets::default();
let v = assets.import(Import::New(AssetId(7)), bytes, &BrushPly)?;
let v = assets.import(Import::Append(v), more, &BrushPly)?;
let v = assets.import(Import::Reimport(v), replacement, &BrushPly)?;
```

[输入约定](../crates/pensieve-io/src/ply/parse.rs)限 PLY 1.0 的 `binary_little_endian` 与 `ascii`。头部最多 64 KiB，首两行依次是 `ply` 和 `format` 声明，接受 LF 或 CRLF。允许 `comment` 与 `obj_info`，忽略元数据（含 vertical axis）。只接收一个 `vertex` 元素，点数为正 u32，属性按名称匹配，允许乱序。仅支持有限的 `float` 或 `float32` 标量。拒绝大端、压缩、面或其他元素、列表、量化、双精度、RGB 替代色、重复列与未知列。ASCII 每点一行，末行可无换行，仅允许空白尾部。小端每标量四字节，严格到文件末尾。

| 属性 | 导入规则 |
|---|---|
| `x y z` | 原样保留文件坐标、手性和单位，不交换轴或翻转符号 |
| `rot_0..3` | WXYZ，保留非单位四元数 |
| `scale_0..2` | XYZ 对数尺度，不取指数 |
| `opacity` | 激活前 logit，不做 sigmoid |
| `f_dc_0..2` | 首个 RGB 系数，不转颜色空间 |
| `f_rest_0..` | 从零连续，允许 0、9、24、45、72 项，分别对应 SH0–4。文件按通道分组，通道 c、第 j 项（1 ≤ j < K）取下标 `c*(K-1)+j-1`，内存按系数交错 RGB |
| `nx ny nz` | 各自可选，验证有限性后丢弃 |

除法线和按阶数确定的高阶项外均必需。每批最多 4096 点，先校验再重建小端批次头，避免上游补默认值、覆盖颜色或按未经核实的总数分配。错误 `PlyError::Input` 给出问题类别、字段、从零开始的文件字节和数据顶点编号。头部和 ASCII 另带从一开始的行号。缺列定位到 `end_header`，二进制截断定位到不完整字段起点，尾部定位到首个非法字节。若一整个高阶带被删到另一个合法阶数，单凭文件无法推断原阶数。

一个项目持有一份集合。新资产拒绝重复的调用方 ID。追加要求相同 K，保留原点和位图。重导入可换 K，退役全部旧号。两者校验快照并从原高水位继续发号，成功后拓扑和数据版本各加一。新点未选且可见，尾位清零。整份输入通过尾部校验才提交，坏批次、陈旧版本或发号失败均保留原状态。本故事接收内存中的完整文件并暂存完整新模型，后台 I/O、取消和上传见 P1-E2-S2。

#### P2-E4-S2 PLY 导出（#135）

导出使用 `AssetPoints::snapshot_at` 克隆一致的 `PointSnapshot`，再由 [BrushViewer](../crates/pensieve-brush/src/viewer.rs) 通过锁定版 `brush_serde::splat_to_ply` 生成标准二进制小端 PLY。`PlyExportOptions` 明确写入目标单位比例、带符号竖直轴和右手世界轴约定。头部还写入资产及快照代次、格式版本和外部字段损失声明。稳定点 ID、编辑侧表、优化器状态和增密拓扑历史不会进入 PLY，文件不能作为精确续训输入。

导出先检查快照、单位和有限参数，再在目标目录写唯一临时文件。每个写入块和发布前均检查 `Cancellation`，同步后用同目录重命名原子替换。取消、序列化失败、路径失败或替换失败都会清理临时文件并保留已有目标。`BrushPly` 重新读入导出文件，核对点数、位置、SH 系数和透明度，四元数按 Brush 导出器约定归一化。详见[PLY 导出契约](export-ply.md)。

#### P1-E2-S2 后台加载与取消（#112）

在 [Studio](../apps/studio/src/app.rs) 窗口拖入普通 PLY 文件，用 Esc 或 Cancel 取消。终态后按 R 或 Reopen 以新资产 ID 重开。此入口只添加新模型，已有模型保持原样。场景实例和渲染接线见 [P1-E3-S1](single-model-viewport.md)。应用持有注册设备的 `asset_store()` 和 [Load](../crates/pensieve-application/src/loading.rs)，装配时传入 `BrushPly`。每帧只查 `progress()`，可见阶段、已读字节、转换和上传点数、背压及终态。并行转换与上传可能重叠。

1. 工作线程运行 Tokio，先按元数据预留文件额度。带缓冲读取有上限的头部并复用 #111 校验，再预留转换、常驻模型及 GPU 额度。读完声明长度后检查 EOF。读取期间增长或截断会失败，不检测等长并发改写。按 64 KiB 读取，正常使用零间隔。内存中保留整份输入至转换完成。
2. `Batches::pair` 定位两段最多各 4096 点的窗口。Rayon 并行校验和解码，按原序送入容量 2 的同步通道。消费失败先断开接收端，再等待生产者退出。文件尾错误也会撤销已上传的批次。
3. [PendingUpload](../crates/pensieve-gpu/src/assets/upload.rs) 逐批写入同一未发表的 GPU 缓冲。按全模型的变换、SH、logit 三段计算偏移，每批一次提交。完成回调持有目标和临时额度。工作线程等本批完成再继续，等待失败时由在途回调继续保管额度至完成。只有所有行成功后才用 `AssetPoints::fresh` 建立稳定 ID 和位图。
4. 取消和进入 Finalizing 共用进度锁。取消赢则丢弃暂存，进入 Finalizing 后取消返回 false。最终插入在 #104 资产表锁内复核 ID 唯一性，主机点表和设备缓冲共用一个条目。可以用 `AssetStore::get` 获取稳定只读视图。最后一份读者引用释放时回收 CPU 额度。放弃任务句柄会请求取消，确认回收时应保留句柄并等待 result。运行中的文件系统调用、单批解码、索引构建和已提交 GPU 工作在安全点结束。

`register_with_budgets` 允许分别配置两本账。默认 CPU 和 GPU 各 4 GiB。沿用 #104 逻辑字节口径。每点参数 S = 4 × (11 + 3K)，N 点、B = min(N, 4096)。CPU 常驻计 N × (S + 64) + 8 × ceil(N / 32)，含 ID 和反向索引估算及双位图。临时计文件长度 + 65536 + B × (3S + 8 × (S + 12))，覆盖队列、消费批和两路解码的逻辑工作量。GPU 同时准入 (N + B) × S，发布后只留 N × S。物理 RSS、驱动池和框架开销另计。独立复验见[准入说明](build-admission.md)。

#### P1-E3-S1 单模型视口（#114）

Studio 为 #112 的同一资产表装配 Brush 存储。后台批次直接写入常驻的变换、SH 和 logit 三段，发布后由 [Viewer](../crates/pensieve-application/src/viewer.rs) 建立活动实例。[ModelRequest](../crates/pensieve-viewport/src/model.rs) 携带可见资产和物理尺寸，隐藏走清屏，方向标记只在 UI 叠加。[BrushViewer](../crates/pensieve-brush/src/viewer.rs) 使用 #113 相机和真实 Brush 投影，在 #99 双缓冲上绘制。每次 egui 采样均由提交完成回调持有读租约。操作、附加计费、参考画面和传输复验见[单模型视口](single-model-viewport.md)。

#### P1-E3-S2 自由视角导航（#115）

[导航控制](free-camera.md)由 UI 按逻辑点处理输入，viewport 按包围盒与物理画幅生成 #113 相机。Studio 将视角随 ModelRequest 交给 Brush，非默认视角追加深度裁剪和索引排序。常驻参数、双缓冲和提交完成租约沿用 #114。

#### P1-E3-S3 场景树与属性联动（#116）

[Studio](../apps/studio/src/app.rs) 把每次成功导入的实例加入同一个会话场景。[Viewer](../crates/pensieve-application/src/viewer.rs) 维护选中节点、预览实例与分组开关。[场景面板](../crates/pensieve-ui/src/scene.rs) 按 Project 前序展示实例和分组，属性区从同一选择和已发布资产取值。模型保持自身开关，预览请求还检查每一级父组。操作、单模型范围与 Metal 证据见[场景树复验](scene-inspector.md)。

## 5. 训练与实时渲染协同

[#128 完整训练步](full-training-step.md)在 #127 主机批次与 #110 稳定身份之间加入零依赖 TrainingStep 端口。适配器使用锁定的 Brush 初始化、可微渲染、损失和反传，持有逐步受检的 Adam 张量。仅在内部本机合成验证中开放，独立原生 SplatTrainer 负责对照。固定拓扑期间只推进资产数据版本。

[#129 增密拓扑](refinement-topology.md)在原生细化和设备重排时携带来源行标记。engine 交付带版本的两个实际模型、幸存与删除、父点更新与子点追加、重排和双向行映射，支持从任一端逐位重放。沿用 #128 的本机合成准入。

```mermaid
flowchart TB
    UI["UI 主线程"] -->|相机与操作请求| Scheduler
    IO["数据加载线程"] -->|有界预取| Scheduler

    subgraph Runtime["GPU Runtime"]
        Scheduler["任务调度器"]
        Train["Brush 训练步骤"]
        Model["GPU 常驻高斯模型"]
        Render["Brush 视口渲染"]
        Edit["GPU 编辑算子"]
        Texture["双缓冲视口纹理"]

        Scheduler --> Train
        Scheduler --> Render
        Scheduler --> Edit
        Train --> Model
        Edit --> Model
        Model --> Render
        Render --> Texture
    end

    Texture -->|最新完成帧| UI
    Train -->|训练指标| UI
```

### 5.1 单设备管理

整个应用共享同一个 `wgpu::Adapter`、`wgpu::Device`、`wgpu::Queue` 与 GPU 资源管理器，训练、视口渲染、GPU 编辑与 UI 绘制共用设备，目标是让高斯模型常驻 GPU，避免每帧完整的 GPU-CPU 往返搬运。Brush 与 `egui` 的同设备纹理互操作（依赖来源、缓冲区生命周期、提交顺序与像素格式）列为 P0 首项验证内容。

### 5.2 任务优先级与首版交互目标

| 任务 | 优先级 | 调度策略 |
|---|---|---|
| 鼠标交互与视口响应 | 最高 | 优先响应最新相机请求 |
| 选择与编辑反馈 | 高 | 训练步间及时执行 |
| 模型训练 | 中 | 利用剩余 GPU 时间片 |
| 模型保存 | 中低 | 分批异步落盘 |
| 离线评测与 LOD 生成 | 低 | 后台空闲执行 |

用户旋转视角时训练主动让出 GPU 时间，操作停止后恢复满吞吐。第一版设计目标（待实机标定）包括独立浏览视口 60 FPS、训练期间交互视口 30 FPS、训练遥测刷新 5–10 Hz、GPU 预览仅保留最新一帧、大模型禁止逐帧完整 CPU 回读。

## 6. 编辑系统

非破坏性编辑系统是 Pensieve 的核心自主研发资产。

### 6.1 非破坏性修改器栈

```text
原始 Gaussian Asset
       │
       ▼
  Transform                 平移、旋转、缩放
       │
       ▼
  Crop Volume               空间裁剪体
       │
       ▼
  Visibility Mask           隐藏与逻辑删除
       │
       ▼
  Noise Removal             浮空噪点清理
       │
       ▼
  Color Correction          颜色校正
       │
       ▼
  Opacity Adjustment        透明度调整
       │
       ▼
  Evaluated Scene           最终求值与显示结果
```

用户可随时调整修改器参数、开关修改器、重排顺序、回退原始模型，或将修改结果烘焙为新资产。清理天空、地面与噪点在编辑期仅生成可见性掩码，导出或烘焙时再执行物理压缩与删除。

### 6.2 选择工具

| 工具 | 实现方式 |
|---|---|
| 单点选择 | 屏幕空间贡献度拾取 |
| 矩形选择 | 投影坐标范围判断 |
| 套索选择 | GPU 多边形包含判断 |
| 笔刷选择 | 屏幕空间半径判断 |
| 球形选择 | 世界空间距离判断 |
| Box 选择 | 世界空间包围盒判断 |
| 按颜色选择 | 颜色相似度过滤 |
| 按透明度选择 | 属性阈值过滤 |
| 离群点选择 | 空间邻域统计 |

针对 3DGS 的半透明多层混合特性，拾取需在 Brush 之外提供专用计算通道，支持仅选当前可见高斯、穿透选择投影区域全部高斯以及按像素贡献度选择主体高斯。

### 6.3 增量撤销与重做（Command Pattern）

百万点 SH3 模型仅基础浮点参数约 225 MiB，全量快照式撤销会导致内存迅速膨胀。系统采用增量命令记录，百万点单个位图仅占约 122 KiB。

| 操作类型 | 撤销记录内容 |
|---|---|
| 移动模型 | 变更前后变换矩阵 |
| 删除或隐藏高斯 | 受影响 ID 或位图差量 |
| 颜色调整 | 受影响点的原始属性 |
| 空间裁剪 | 裁剪体参数 |
| 透明度调整 | 参数或局部差量 |
| 合并模型 | 资产版本引用 |

### 6.4 训练与编辑的模式边界

| 模式 | 行为 |
|---|---|
| 训练模式 | 实时观察、调整训练参数与查看中间结果 |
| 编辑模式 | 锁定模型快照，执行选择、裁剪、修改与 Undo/Redo |
| 再训练模式 | 基于编辑后的模型创建新训练分支继续优化 |

第一版将结构性编辑安排在训练暂停并取得一致快照后执行，避免增删移动高斯时与 Adam 状态、增密统计和训练历史产生竞态；后续再扩展局部冻结与区域约束再训练。

## 7. 相机位姿与重建前端

位姿求解独立于训练引擎，通过统一重建数据接口适配多种算法前端。

```mermaid
flowchart LR
    A["照片 / 视频序列"] --> B["图像预处理"]

    B --> C["COLMAP"]
    B --> D["GLOMAP"]
    B --> E["LoopMap"]
    B --> F["其他位姿算法"]

    C --> G["统一重建数据"]
    D --> G
    E --> G
    F --> G

    G --> H["相机与点云检查"]
    H --> I["Brush 训练"]
    I --> J["3DGS 编辑器"]
```

统一重建数据契约包含原始分辨率图像、相机内参及畸变参数、相机外参、稀疏点云、Mask、世界坐标系与尺度约定、图像与相机映射关系以及数据来源和版本。

## 8. 项目文件与断点恢复

Pensieve 采用目录式工程格式（`.pensieve/`），元数据与资产分层存储并通过原子提交落盘，保证崩溃后仍可恢复至上一完整工程状态。

```text
SceneName.pensieve/
├── project.json
├── project.db
├── datasets/
│   ├── cameras.bin
│   ├── images.bin
│   └── points3D.bin
├── assets/
│   ├── model_001/
│   └── model_002/
├── scenes/
│   └── main.json
├── training/
│   └── run_001/
│       ├── config.json
│       ├── metrics.db
│       ├── checkpoint_10000/
│       └── checkpoint_20000/
├── history/
├── cache/
└── exports/
```

| 持久化类型 | 用途 |
|---|---|
| Project（`.pensieve`） | 完整场景树、编辑历史、资产与工作流状态 |
| Checkpoint | 可精确恢复的训练快照 |
| PLY / SOG | 对外交换与成果交付格式，SOG 读写契约见 [docs/sog.md](sog.md) |

本地 Brush `f0c682cc` 的 `export_checkpoint` 仅导出 PLY，因此 Pensieve 需自主建设完整断点恢复能力，持久化高斯参数、Adam 一阶矩与二阶矩、当前训练步数、学习率调度状态、增密与裁剪统计、随机数状态、数据采样顺序以及引擎版本与训练配置。

## 9. 显存与性能架构

以 100 万个 SH3 高斯为例，按 Brush 内存布局静态估算核心常驻数据如下。

| 数据项 | 预计占用 |
|---|---:|
| 高斯基础参数 | 225 MiB |
| 稠密梯度 | 225 MiB |
| Adam 一阶矩 | 225 MiB |
| Adam 二阶矩（Brush 约简布局） | 46 MiB |
| 编辑选择位图 | 0.12 MiB |
| 核心合计 | **约 721 MiB** |

实际峰值还包含投影、排序、光栅化交叠数组、训练图像、增密临时分配、视口纹理与 GPU 内存池（此前 M5 Max Truck 30,000 步默认 159 万点摸底测得图形内存峰值约 5299 MiB），因此须从立项即纳入全局预算控制。

| 预算档位 | GPU 预算目标 | 高斯点数初始上限 |
|---|---:|---:|
| Lite | 2 GiB | 50 万 |
| Standard | 4 GiB | 100 万 |
| Pro | 8 GiB | 300 万 |
| Custom | 用户指定 | 动态计算 |

大场景后续演进方向包括空间分块、多级 LOD、视锥剔除、GPU 分块加载、后台资产流式读取与编辑区域局部更新。

## 10. Brush 引入与合规策略

采用 **固定 Git commit 依赖 + 小规模维护分支 + 独立适配层（`pensieve-brush`）** 模式，在根工作区统一锁定 Brush、Burn、CubeCL、cubek 与 `wgpu`/`naga` 的依赖来源。上游补丁严格收敛在三类需求，全部产品逻辑保留在 Pensieve 自身仓库。

1. GPU 设备与底层资源互操作访问接口。
2. 完整训练状态的序列化保存与精确断点恢复。
3. 编辑系统所需的拾取、可见性掩码与辅助渲染输出。

Brush 采用 Apache-2.0 协议，分发时需保留许可与适用归属声明并标注修改，同时单独核查 `lpips` crate 内嵌约 28 MiB VGG 权重及其他传递依赖的许可合规性。

## 11. 分阶段开发路线（MVP）

单桌面平台单人初估 22–33 人周（位姿求解通过外部工具接入，暂不含高级动画、大场景流式加载与 AI 编辑）。

| 阶段 | 核心交付内容 | 预计投入 |
|---|---|---:|
| P0 技术验证 | Brush 嵌入、同设备 GPU 共享、视口纹理互操作、资源与百万点帧率实测、`lpips` 许可核查 | 2–3 人周 |
| P1 模型查看器 | PLY 加载、自由视角相机控制、场景树基础框架 | 3–4 人周 |
| P2 训练工作台 | 数据加载、训练调度、实时预览、评测与导出 | 4–6 人周 |
| P3 基础编辑器 | 选择、裁剪、删除、变换与增量 Undo/Redo | 5–8 人周 |
| P4 工程系统 | 多资产管理、`.pensieve` 保存、自动保存与精确断点恢复 | 4–6 人周 |
| P5 产品化 | 显存预算控制、性能优化、稳定性测试与安装包 | 4–6 人周 |
| **合计** | **可用的 Pensieve 桌面 MVP** | **22–33 人周** |

## 12. 研发投入分配与端到端工作流

| 研发方向 | 建议投入比例 |
|---|---:|
| 编辑系统与交互体验 | 30% |
| 场景管理与工程文件 | 20% |
| GPU 渲染与性能优化 | 20% |
| 训练工作流与 Brush 适配 | 15% |
| 数据导入、位姿与格式兼容 | 10% |
| 自动化与扩展接口 | 5% |

端到端产品工作流串联为 **导入照片 → 求解相机位姿 → 训练 3DGS → 实时观察 → 清理噪点 → 裁剪与编辑 → 多模型组合 → 相机动画 → 导出交付**。第一项落地的工程验证为 P0，跑通 Brush 与 `egui` 编辑器视口的同设备 GPU 集成，并实测百万点交互性能与显存预算。
