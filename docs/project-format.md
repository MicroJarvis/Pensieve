# P4-E2-S1 工程版本与索引（#167）

本约定落实[架构 §8](architecture.md#8-项目文件与断点恢复)中的目录与元数据。此前项目模块为空，v1 是本任务定义的最小兼容输入，v2 是唯一新建格式。工程 ID 由调用方分配。空工程只创建以下条目，后续故事再写场景、数据集、资产块及运行记录。

```text
Scene.pensieve/
  project.json
  project.db
  datasets/
  assets/
  scenes/
  training/
  history/
  cache/
  exports/
```

## 双向核对

根入口是 UTF-8 JSON 对象，示例如下。

```json
{"format_version":2,"project_id":"scene-42","name":"庭院","revision":0}
```

`project_id` 和 `name` 均为非空白文本，不作为文件路径。修订号为非负有符号 64 位整数，新建或从 v1 迁入时为 0。SQLite 单文件索引使用回滚日志模式。独立读取需同时核验 `PRAGMA user_version` 与 JSON 的整数版本，再核验完整字段和 `PRAGMA quick_check`。v2 有且仅有一行工程元数据，列顺序如下。

```sql
PRAGMA user_version = 2;
CREATE TABLE project (
  singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
  project_id TEXT NOT NULL,
  name TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0)
);
```

v1 的两个版本标记均为 1，JSON 和表均无 revision，其余列同上。未知版本返回 UnsupportedVersion，支持范围内的标记冲突返回 VersionMismatch。缺件、非法 JSON、未知字段、非独立数据库、残留日志、行数或字段冲突均拒绝。读取不创建文件，不恢复日志，不修补任何一侧。数据库连接和驱动错误类型只在模块内部使用。

读取和修改临时数据库前均核对 sqlite_master。project 必须是对应版本的真实表，按上面的建表语句核对类型、主键、非空、默认值及 CHECK 条件。允许 SQL 关键字大小写与空白差异，列名、列顺序和约束写法固定。拒绝同列视图、缺失约束、其他建表形式及绑定到 project 的触发器。其他表可保留。

## 写者和发布

- `Project::create(path, project_id, name)` 与 `Project::restore(backup, destination)` 仅向不存在的目标发布，父目录必须已存在。禁止嵌套工程。根及必需条目必须为真实目录和普通文件，复制时遇链接或特殊文件即退出。
- `Project::open(path)` 不自动升级。写者句柄持有根目录的非阻塞排他锁，第二个写者收到 Busy。释放句柄或进程退出时由系统解锁。加锁后核对设备号与 inode，防止等待者拿到已交换的旧目录。协作写者须使用同一协议，禁止绕过锁直接改文件。
- 重叠工程返回 Overlap。创建、打开、恢复在暂存前解析实际父目录，从父目录到文件系统根逐层持有共享锁，即使目标尚不存在也受保护。共享锁与父工程的排他锁互斥，兄弟工程可并行。锁随句柄保留，发布前再次核对每层目录的设备号和 inode。交换期间新旧根都持有排他锁，因此最后一次检查之后也不能通过本接口写入其子树。
- 祖先与后代使用同一识别规则。保留 `.pensieve` 目录、文件系统将其认作同一目录的别名、临时目录前缀 `.pensieve-stage-` 以及同时包含 project.json 和 project.db 的目录。打开和更新前检查后代，复制及发布前复核。遇到既有嵌套时拒绝操作，先将工程分别保存到互不包含的位置。目录扫描不跟随符号链接。
- `metadata()` 返回只读快照。`rename(name)` 在 v2 更新显示名并将修订加一，溢出拒绝。每次编辑或迁移前重新检查锁与两份元数据，发布前再次复验原工程。已打开的句柄不能覆盖后来出现的新版。
- 新建、恢复与更新均在同一父目录准备临时树。复制包括隐藏文件、空目录及非索引内容，副本不共享可写文件。先提交临时 SQLite 事务，关闭连接并同步文件，再写入并同步 JSON。重新读取临时树核对元数据并同步目录。发布新目录使用 NOREPLACE。更新时持有新旧两把锁，以 EXCHANGE 一次性交换整个目录，随后同步父目录再清理旧树。中途失败只丢弃未发布临时树。交换已完成但父目录同步报错时，返回 PublishedSyncFailed，保留旧树并使句柄指向新版本。调用方应重开并核对修订后再决定是否重试。
- `migrate()` 在 v1 上首先将完整工程复制、刷盘、重开核对并以独立的同级 `pensieve-stage-随机值.v1-backup.pensieve` 发布，父目录同步成功后才准备另一份工作副本。在副本中 ALTER TABLE 添加修订列，保留其他表。成功返回备份路径。失败时已经完成的备份仍可用，重试生成新路径，v2 重试返回 None。恢复时用 `Project::restore` 将备份复制到新路径，可直接核对旧版内容，再按需升级。不要在备份本身上执行升级。孤立的隐藏临时树不作为工程或备份选择。

## 运行与限制

仅在本机 aarch64-apple-darwin 验证。需要本地文件系统支持目录锁、同步和原子交换。需要可读的祖先目录，每层常驻一个描述符，打开时遍历后代目录。锁只约束使用同一协议的写者，外部程序直接移动目录或改写内容不受此锁保护。Linux 使用相同 rustix 接口，未实机验证，其他平台拒绝操作。复制保证工程目录结构和普通文件内容，未承诺 ACL、扩展属性或链接拓扑。迁移峰值可能需要额外两份工程容量，普通元数据编辑也会复制整树。此步骤未实现 P4-E3 的增量代次、回收、掉电实测或跨网络存储恢复。

使用已缓存的 [SQLite 依赖](dependencies.md) 与系统 SQLite 开发库。无需 SQLite 命令行。执行 `cargo test --locked --offline -p pensieve-project -- --nocapture` 可复验空工程、真实库行值、迁移、备份失败、提交后注入失败、重试与恢复、未知版本、目录切换前后多线程及独立进程竞争。夹具只含自建文本和字节，子进程仅运行本包锁探针。

## P4-E2-S2 数据集与运行记录（#168）

v2 沿用上述根索引。目录名就是记录索引，根修订号仍由工程元数据编辑维护。调用
`Project::open` 后按需使用 `dataset_ids()`、`run_ids()` 枚举和
`dataset(id)`、`run(id)` 分别加载。空工程无需创建任何附加文件。ID 是 1 至
255 字节的 ASCII 字母、数字、连字符或下划线。磁盘 ID 必须与记录一致。

- `save_dataset(id, &model, root, sampling)` 接受 P2 的 `Reconstruction`。
  `datasets/<id>/` 保存 [COLMAP 3.11 三表](colmap-import.md)和 `dataset.json`。
  三表保留原始精度、观测顺序和未匹配标记。写入图像名时只剥离一个
  `images/` 前缀。索引保存三表摘要、来源、原始尺度、帧序、图像缩放、
  训练与验证集、按训练样本序号排列的训练图像 ID、外部根绝对路径及每张
  图像和可选 Mask 的相对路径与 SHA-256。拆分完整且互斥，映射是训练集的排列。
- `missing_media()` 逐项返回数据集、ImageId、图像或 Mask、完整路径和原因。
  离线时仍可读 `Dataset::manifest()`。调用
  `reconnect_dataset(id, new_root, renamed)` 可将整组文件迁往新根；
  空映射保留相对路径，改名项用 `(ImageId, MediaKind)` 指定新相对路径。
  重连只调整外部定位，保留原始 COLMAP 名称。所有候选都须在根内且逐字节匹配。
  `Dataset::reconstruction()` 再核验指纹、尺寸、解码和 Mask 类型。
  调用方负责授权，并保证外部文件在检查和使用期间稳定。
- `save_run(&run)` 在 `training/runs/<id>/` 一次保存完整快照。`config.json`
  记录数据集、尺度、分辨率、采样映射、初始样本、最大步号、六种学习率、
  分支和可选父 Run。父记录须存在，禁止循环和改写既有 Run 的来源。
  被引用的数据集调整来源或拆分需使用新 ID，媒体迁移可直接重连。
  `metrics.db` 的 snapshot 表绑定配置文件 SHA-256，metrics 和 evaluations
  各自按步号递增，允许跳步和跨表同一步。训练从 1 计数，评估可含第 0 步。
  实数采用 SQLite REAL，要求有限。点数不超过有符号 64 位上限，时间戳为非负毫秒。
- 写入沿用工程排他锁，在同级暂存目录准备目标记录，保留记录内其他普通文件。
  事务提交、关闭、同步和重读比对后原子发布。首次连同 runs 目录发布。
  其他记录不复制。失败时按上文区分发布前拒收和 PublishedSyncFailed。
  只保证单条记录原子性。文件摘要用于检测误配，不提供防伪签名。

在 macOS 上用 `RUST_TEST_THREADS=1 cargo test -p pensieve-project --test datasets_runs_io --offline --locked -- --nocapture`
复验。测试使用系统 lsof 检查夹具文件描述符释放。

## P4-E2-S3 高斯资产块（#169）

v2 工程使用 `Project::gaussian_versions()` 枚举版本键，按需调用
`gaussian_asset(version)` 获取校验完成的索引和可继续编辑的 `AssetPoints`。
`save_gaussian_asset(&points, lineage, chunk_size)` 以当前快照发布一个新版本。
首存可传默认来源。同一资产后续保存须传上次保存的 `parent_version`，数据代次递增，
拓扑代次不得回退。另开资产命名空间可引用旧版本为父版，例如重导入或烘焙。
`sources` 分别记录精确来源版本和若干（目标稳定 ID，来源稳定 ID）对。
允许一源多子，每个目标至多有一个直接来源。同资产幸存点沿用原号，分裂点引用
直接父号。未列出的点不声明额外来源。加载单个版本以它作为新编辑会话的起点，
已发布历史可按版本分别读取。未保存的中间事件和撤销栈不在此格式中。

每个 `assets/gaussian-资产号-拓扑代次-数据代次/` 自成不可变目录索引，
沿用工程写锁和记录暂存、刷盘、复读、原子发布协议，保留相同的发布后同步错误语义。
`manifest.sha256` 是 `manifest.json` 原始字节的 64 位小写十六进制摘要。
清单格式 1 记录版本、来源、含退役号的分配高水位、下一号（耗尽时为 null）、
总行数、SH 阶数、每块行数、脏块序号及顺序块表。空资产没有块。
每项记录原始拥有版本、文件名、从零起的首行、行数、字节数和整个文件的 SHA-256。
块名只能是零起十进制序号加 `.bin`。除尾块外必须满块。与父版同序号且编码
摘要相同的块直接沿用原表项，脏块只写入新目录。读取检查来源闭包及跨版身份，
不会依清单中的任意相对路径寻址。摘要用于检测损坏，不提供来源认证。

块内使用小端。36 字节头依次为 ASCII `PNSVGAUS`、格式号 u32、首行与行数
两个 u64、SH 阶数和每通道系数数目两个 u32。阶数 0 至 4，系数数目为阶数加一
的平方。行按以下顺序连续存储，无填充。

- 稳定 ID 与同资产父 ID 各 u64，父为零代表无父。掩码 u8 的低两位依次为可见和选中。
- FP32 原始位模式依次为 XYZ、WXYZ、三轴对数尺度、DC 在前的所有 SH RGB 三元组、透明度 logit。
- 局部属性 i64、实例覆盖数 u64，随后为对应数量的节点号 u64 和属性 i64。

增量只减少写入量，仍需扫描编码当前快照，校验时读取传递依赖的各版数据。
与其他记录一样，约定写者遵守工程锁，外部程序不得在操作中移动或改写目录。
跨记录代次发布、孤块回收和掉电恢复另行处理。

专项复验可运行 `RUST_TEST_THREADS=1 cargo test --locked --offline -p pensieve-project --test chunked_gaussian_assets -- --nocapture`
和 `cargo test --locked --offline -p pensieve-project --lib chunked_gaussian_rollback -- --nocapture`。

## P4-E2-S4 场景、工作流和分支历史（#170）

### 入口与发布

`Project::open_workspace(path)` 在持有工程锁时返回工程与可选的
`Workspace`。普通 `open` 执行相同检查，需要在已有句柄上重新读取时用
`load_scene()`。旧 v2 没有场景索引且两个文件均不存在时返回 None。
v1 仍须迁移后才能编辑。新建空工程的目录结构不变。

`save_scene(&document, &workflow)` 将以下三项和递增的根修订号一起发布。

- `scenes/main.json` 格式 1 保存工程 ID、工作流、初始场景 root 与游标所在的 current。
- `history/commands.json` 格式 1 保存 timeline。两个文件都用紧凑 UTF-8 JSON，字段顺序及缺省省略规则由对应的 Rust 类型规定。读回要求再编码逐字节相等。
- `project.db` 的 `CREATE TABLE scene_snapshot (scene BLOB NOT NULL, history BLOB NOT NULL)` 有且仅有一行，两个字段分别是上述文件的 SHA-256 原始字节。摘要用于检测误配和损坏，不提供真实性认证。

沿用 #167 的同级整树暂存、同步、双锁交换和 PublishedSyncFailed 语义。
在暂存副本写入文件和事务，检查两份摘要，从未改变的工程目录解析原有记录和资产，
验证所有分支和当前场景，并核对调用方同版资产的实际内容。交换前失败保留旧版本。
打开不创建缺件。文件路径是常量，资产只用 #169 的版本键，工作流只用 #168 的记录 ID。
拒绝链接指向的场景、历史、资产和记录。仍要求外部写者遵守工程锁。

### 编辑与历史

`pensieve_editor::document::Document::new(scene, points)` 以不可变资产版本为输入。
节点数组保持用户顺序，父组须在子节点之前。每个节点记录本地 TRS、可见性与锁，
`live().world(id)` 返回父子矩阵乘积、继承显隐与锁。实例的 tint、opacity、
有序修改器栈、栈版本、整体开关、各节点开关和作用域、当前选区及命名选集独立。
同一版本的多个实例共用求值源。相机按 COLMAP 模型、原始参数、WXYZ 位姿和裁剪面重建。
动画允许重复访问相机，活动相机必须已标定。场景图由 pensieve-scene 校验，
求值继续使用 ModifierEvaluator，既不排序修改器也不保存中间求值结果。

`select` 和 `modify` 对独立文档各提交一个命令。已有 GPU 编辑器用 `bind`
在新租约中恢复当前实例的连续命令段与位图，完成一次交互后用 `record` 提交其真实
SpatialDelta，包括已合并的手势和可重做部分。切换实例或合并时由文档导航，
新租约不继续上次交互的合并键。每次交互提交后重新绑定。历史以 0 为根，
记录号从 1 递增，parent 必须更小。tips 按分支创建顺序保存叶子，
branch 是选中分支的零起索引，cursor 是该路径上的记录号。撤销后编辑保留原叶并
分配新分支，`checkout(branch, cursor)` 只能定位到对应路径。挂载时逐边验证来源、
稳定 ID、矩阵、掩码行号、属性变化和逆向重放，再与 current 对照。

#166 的 `MergeHistory::execute` 成功后可用 `record_merge(&viewer)` 捕获合并边。
也可以用 `merge` 附加已有的合并版本。记录只保存按节点号升序的输入版本和输出节点信息。
按可见点、稳定 ID、原深度键和实例烘焙规则重建 MergeMap，核对输出及 #169
`AssetLineage.sources` 中各版的（新 ID，来源 ID）映射。发布工程前应先保存这些
不可变版本。文档的 `references()` 分别统计实例和所有分支的命令引用，单命令按版本
去重。内存 `collect()` 只释放无引用项。挂载时的 `Workspace.protected` 包含依赖闭包，
`lineage_pins` 另计每个依赖版本的来源引用和再训练基线。此处不删除磁盘块。

### 工作流与派生物

Workflow 保存阶段、数据集与活动 Run。Workspace.runs 按活动 Run 到祖先的顺序
返回完整 #168 记录。对于 #162 再训练，用编辑器的 `branch_lineage` 在 RunStore
持锁期间核验原记录及检查点，取出 Baseline 和 Lineage，写入 Workflow.retrain。
该绑定使用十进制的 #168 子、父 Run ID，父检查点须另存为 #169 版本。冷读核对父子关系、
步号、封存摘要、参数、稳定 ID 和来源行映射。冷读不依赖外部训练目录，不恢复优化器，
也不重新认证外部源文件。一般 #168 Run 仍可使用原有字符串 ID。

v2 允许缺少 `cache/`、`exports/`。存在时它们必须为真实目录，仍遵循 #167 的
嵌套工程限制。打开、求值和撤销均不读取其中的文件作为状态。
`rebuild_scene_cache()` 从已发布场景重新求值，原子替换 `cache/draw.json`
中的有序绘制列表（实例、版本、世界矩阵、可见点数）。`exports/` 只供对外交付使用。

在 macOS 用下列命令串联两个独立测试程序。传递目录只存自建的小样本与命令，
不得放进工程。第一次 Metal 实跑产生真实的编辑、合并与再训练输入，工程专项执行
冷重开，第二次 Metal 实跑将磁盘结果重新绑定并对照。Release 在各命令加入 `--release`。

```sh
export RUST_TEST_THREADS=1
transfer=$(mktemp -d)
PENSIEVE_SCENE_WRITE="$transfer" cargo test --workspace --offline --locked --test scene_history_metal -- --nocapture
PENSIEVE_SCENE_WRITE="$transfer" cargo test --workspace --offline --locked --test scene_workflow_history -- --nocapture
PENSIEVE_SCENE_READ="$transfer" cargo test --workspace --offline --locked --test scene_history_metal -- --nocapture
cargo test --workspace --offline --locked --lib scene_exchange_rollback -- --nocapture
```

## P4-E3-S1 冻结保存代次（#171）

### 保存会话

调用 `Project::into_save_session(document, workflow)` 移交 v2 写锁及当前编辑状态。
会话接受尚未发布的场景，初始视为脏。通过 `edit()` 修改文档和工作流，
`rename` 提交显示名，`queue_run` 替换完整 Run，`queue_asset` 按依赖顺序
登记新的不可变 `Arc<AssetPoints>`。场景及各历史边继续按版本引用资产，
不会自动重定向已有实例。每次取得可变编辑权都增加修订，即使没有实质改动
或撤销又重做。调用方可用 `is_dirty`、`dirty_assets` 和 `dirty_runs` 观察待存状态。

初始化时在写锁内固定数据集、Run、资产版本和文件摘要。数据集保留三表及
dataset.json，外部媒体可离线。会话内不调整媒体位置，重连仍用 #168 入口。
每次登记资产时复用 #169 编码器计算逐块摘要和脏块，后台按同一规则重算并比对。
未登记的资产版本若被文档引用，校验失败。每个版本只需登记一次。

`start(batch, observer)` 取得递增代号，并将共享的只读文档、工作流、资产和 Run
快照交给后台线程。前台第一次再次编辑文档时按需复制。代号写入新代的
project.json 与 project.db 的 revision，从原工程和同级已有代次的最大值继续。
同会话失败和取消可跳号。若关闭会话，只保留成功落盘的代号。
同一工程在 `finish()` 之前再次开始返回 Busy。后台每累计 batch 个工作单元
以及末批报告一次 Progress。单元为一份编目文件、一个块、一次记录写入或最终
场景索引事务。`new_block_bytes` 只统计新写入的高斯数据。回调在写线程执行，
应及时返回，可返回 false 取消。前台也可调用 `cancel()`，在工作单元之间生效。
正在执行的事务、校验或回调可延迟取消。末次检查后成功完成的结果仍有效。
退出会话时请求取消并等待线程退出。

应用层和存储层用回调衔接，保持 #170 的依赖方向。上层持有两个 crate 时可用

```rust,ignore
let (monitor, observer) = pensieve_application::save_generation::SaveMonitor::channel();
let generation = session.start(16, observer)?;
// 在事件循环中取最近一次进度，用户中止时调用 monitor.cancel()。
let progress = monitor.take_progress();
if session.is_finished() {
    let receipt = session.finish()?;
    assert_eq!(receipt.progress.generation, generation);
}
```

成功回收结果时只确认已冻结的修订、资产队列前缀和对应 Run。后续同块修改有新的
版本键，后续覆盖的 Run 有新的修订，两者均保留。取消和错误不确认任何变更。
重试继续使用最近的成功代或原工程。工程根始终保持原发布版本。

### 独立校验

会话在私有临时目录用 SQLite 在线备份建立工作索引，保留工程元数据和扩展表，
移除旧场景与旧代清单。写连接开启 WAL。触发时提交代号，用另一个只读连接
执行 BEGIN 并实际读取工程行以固定快照。后台只从这条读事务在线备份，
在独立暂存位置切换目标库为 DELETE 模式，关闭目标后仅移动其主文件。
在同一事务中写入 #170 场景和历史摘要及以下表。

```sql
CREATE TABLE generation_files(path TEXT PRIMARY KEY NOT NULL, sha256 BLOB NOT NULL)
```

每行绑定一份相对路径文件和 32 字节 SHA-256，覆盖除 project.db 自身外的全部文件。
project.db 的 SHA-256 在 Generation 回执中。暂存完成后复核全表、所有数据库的
integrity_check、#168 记录、全部 #169 块及依赖闭包、#170 场景与各历史分支。
使用 `pensieve_project::save_generation::verify(path, receipt.database_sha256)`
只读校验原代或完整独立副本。文件摘要用于检错，不提供签名认证。

对 `Scene.pensieve`，验证通过的目录只以不覆盖方式落到同级
`Scene.pensieve.generations/<代号>.pensieve`。保留 #167 读取入口，
封存代拒绝旧接口原地写入，可以作为新会话输入。仅高斯块使用同文件系统硬链接，
写者须遵守 #167 锁和 #169 不可变约定。实测或交付副本应逐文件复制，避免改写
共享 inode。缓存、导出、外部媒体及其他扩展附件不纳入本代。登记资产需扫描编码，
验证仍读取所有块，写入省量不代表常数时间或恒定内存。此处不切换正式发布点，
不处理断电恢复、孤代回收或长期日志管理。

在 macOS 运行以下专项，Release 另加 `--release`。前一项使用前后台栅栏和两个
独立只读子进程，不要求 GPU 或外部数据。后一项验证应用层进度合并和取消隔离。

```sh
RUST_TEST_THREADS=1 cargo test --workspace --locked --offline --test freeze_generation -- --test-threads=1 --nocapture
RUST_TEST_THREADS=1 cargo test --workspace --locked --offline --test save_monitor -- --test-threads=1 --nocapture
```

## P4-E3-S2 唯一发布点（#172）

### 入口与兼容

根目录的 `project.json` 是唯一入口。没有发布过代次的工程继续使用 #167 的
v1/v2 清单与根 SQLite 配对。第一次发布以单次 rename 将此文件替换为指针。
v2 仍是代内格式。指针使用紧凑 UTF-8 JSON，字段按下列顺序编码，拒绝多余字段、
重复字段、非规范字节、未知协议或校验失败。

| 字段 | 内容 |
| --- | --- |
| publication | 整数 1 |
| project_id | 与目标工程相同的非空 ID |
| current | 按序含 generation（正 i64）和 database_sha256（32 字节整数数组）的对象 |
| previous | 单键对象。Snapshot 的值是上一已发布目标，代号严格更小。首次使用 Legacy，值是保留的旧工程目录名 `legacy-<随机字母数字>.pensieve` |
| checksum | 以上四个字段的值按序组成紧凑 JSON 数组，以 serde_json 编码后计算 SHA-256，表示为 32 字节整数数组 |

对 `Scene.pensieve`，仅由代号生成同级 `Scene.pensieve.generations/<代号>.pensieve`。
首次发布在该容器另存可独立打开的旧工程完整副本。旧工程的其他根文件仍保留供
已有读者使用。后续保留所有代，包括未发布的冻结结果，故不能以最大目录号推算
当前或前代。复制或移动已发布工程须同时保留同名代次容器。恢复、回退提示及
回收留给 #173。旧软件无法识别新指针。摘要用于检错，不防止外部伪造或重放。

`Project::open` 和 `open_workspace` 继续独占逻辑工程写锁。并发读取用
`Project::open_read_only` 或 `open_workspace_read_only`，可在保存期间调用。
这些入口打开一次根清单，固定相应代目录并核对目录身份。读取代内清单时不递归解析
指针。缺失、损坏、越界、代号不符或引用校验失败均报错，不扫描旧根文件拼接状态。
平铺工程读者还持有原清单共享锁，#167–170 的原地编辑路径需取得清单排他锁。
只读句柄不可开启保存会话。已发布工程的编辑需从逻辑工程开启新会话，禁止直接
修改封存代或把该代自身变成指针。

### 发布顺序与结果

```rust,ignore
let generation = session.start(16, observer)?;
let receipt = session.finish()?;
assert_eq!(generation, receipt.progress.generation);
session.publish(&receipt)?;
```

`finish` 和 `is_dirty` 仍只表示 #171 的冻结结果及其后的编辑。需另行等待
`publish` 成功才可报告持久发布。只接受本会话最近成功冻结的原回执，代号须大于
当前代。保存线程未回收时拒绝发布。可用 `publish_with` 在各 PublishStep 操作前
同步观察，返回 `io::ErrorKind::Interrupted` 请求取消。回调不得改动工程或暂存树。

1. 继承 #167 的祖先锁、目录身份检查和根写锁。检查暂存、代次容器、目标、入口、
   临时指针及父目录的设备和卷。拒绝非预期链接，macOS 的 /var、/tmp 和 /etc
   仅允许对应的 /private 系统映射。在真实根目录以两个私有文件试替换，并预检
   目录同步和写权限。只接受本地 APFS 或 Linux ext 系列、XFS、Btrfs 且支持所用
   锁、原子改名和同步操作的卷。仅在本机 macOS APFS 实测。
2. 重开候选代，核验工程 ID、修订、独立回滚模式 SQLite、无日志旁件、
   integrity_check、数据库与清单摘要、文件全集、数据集与 Run、全部高斯块
   和来源、场景与分支历史。只有不可变高斯块允许共享硬链接。写者只新建脏块，
   不原地改写共享内容。所有写者须遵守锁协议，外部绕过锁直接改写不受保障。
3. 对候选代全部文件（含共享块）逐个 sync_all，再自底向上同步所有目录、
   代次容器及其父目录。在工程根新建临时指针，写完 sync_all。最后复核入口、
   目录身份和候选摘要，在同目录一次 rename 覆盖根清单，随即 sync_all 工程根。
   任何替换前取消或错误均保留旧发布点，修正问题后可用同一回执重试。
4. rename 成功即对新打开者可见。此后 RootSync 失败返回 PublishedSyncFailed，
   新代已经生效，掉电持久性未知。会话禁止再次开始保存或覆盖入口。关闭后重开
   核对当前代和上一代再决定后续操作。此处未做断电、网络卷或跨平台持久性认证。

专项可用 `cargo test --workspace --test atomic_publish -- --test-threads=1 --nocapture`
复验，Release 在双横线前加入 `--release`。测试包括真实文件故障、替换前各同步点
注入、替换后同步错误注入，以及多线程和独立进程跨首存与连续切换读回。

## P4-E3-S3 启动恢复与安全回收（#173）

### 只读启动与选择

业务层在打开逻辑根目录前调用 `Project::startup(path)`，检查
`pensieve_project::save_generation::Startup`。检查只打开原有文件和目录，
使用描述符上的协作锁。SQLite 在只读连接之前检查文件头和旁件，既不恢复日志，
也不创建锁文件、WAL、SHM、缓存或暂存。依次独立挂载当前代和保留上代，
复用 #172 的全量检查，包括每个 SQLite 的 integrity_check、索引、文件全集、
文件摘要、所有高斯版本与块、数据集、Run、场景和分支重放。

- `Ready` 返回当前元数据、可选上代元数据或具体的 `previous_error`。
  `interrupted` 是带归属凭据的残留路径，发现时检查写锁，忙时返回 Busy。
  此列表仅供展示。正常编辑仍从 `Project::open_workspace` 开始，读者仍用
  `open_workspace_read_only`。这些入口同样检查两代，当前代完整即可打开，
  句柄的 `previous_error()` 暴露上代异常。打开不会替用户回退或清理。
- `Fallback(choice)` 包含损坏原因、原上代目录和完整 Metadata。用户拒绝时
  直接丢弃。仅在用户选择后调用 `choice.apply()`。取得原根排他锁后重读现场，
  核对目录和文件身份、入口原字节（包括缺失）、凭据、损坏树和候选摘要。
  在指针切换前再次复验。沿用 #172 的卷探测、文件和目录同步、临时指针同步、
  同目录原子替换及根同步，入口缺失时用 NOREPLACE。成功后重新打开逻辑根。
- `ReadOnly` 包含当前与上代的诊断。双代损坏、共享块损坏、无可信上代时，
  不挂载损坏版本，也不拼接残件。路径不可信、权限或锁冲突也可直接返回 Err。
  原样保存工程及代次容器供人工处理。没有有效当前和保留上代时拒绝回收。

### 发布凭据与兼容

唯一发布点仍是根 project.json。平铺 v1/v2 与 #172 的 publication 1 仍可读。
旧入口完整时按其 previous 核验。旧协议从未持久化独立发布凭据，若入口已经丢失
或不可解析，则无法知道哪些冻结结果真正发布过，此时拒绝猜测。首次成功使用
新协议发布后，移动工程时应连同隐藏文件和同名代次容器一起移动。

新指针沿用 #172 字段顺序，publication 为 2，在 checksum 前增加 recovery。
校验对象为紧凑 JSON 数组 `[[publication, project_id, current, previous], recovery]`。
recovery 依次记录代号高水位 high_water、可空的 legacy 和 retired。
legacy 是旧副本名和目录摘要构成的二元组。摘要为有序相对目录名列表与按相对
路径排序的文件 SHA-256 映射组成的 JSON 数组的 SHA-256。retired 只记录已经
退出两代保留范围的已发布快照目标，后续发布移除已经清理的条目。首次平铺备份
沿用 Legacy 名称，保留所有旧文件，按平铺协议校验并绑定上述摘要。

回退后 previous 为 null，不把损坏代当成上代。回退到首存前的 Legacy 时，
current.generation 为保留值 0，database_sha256 绑定整个 Legacy 副本，
真实修订取自该副本。下一次发布重新保留它作为上代。新会话同时考虑已发布
高水位和磁盘上匹配工程身份的冻结代，并跳过所有已占用路径。回退不覆盖旧目录。

切换前使旧凭据失效并同步根。入口替换并同步根后才同步写入
`.pensieve-confirmed`，内容为 ASCII `PENSIEVE-CONFIRMED-1`、换行、规范指针
字节和前述内容的 32 字节 SHA-256。凭据只用于入口损坏时查找其 previous，
不能自动打开其中的 current。掉电窗口可能没有凭据，此时完整入口仍可用。
提交后同步或确认失败返回 PublishedSyncFailed，应关闭重开。缓存的发布凭据、
自校验和归属标记都用于检错，无签名或抗恶意重写、重放保证。

### 显式清理

关闭保存会话后调用 `Project::collect_garbage(path)`，返回 `Collection`。
不接收调用方指定的删除路径。写者独占根目录，读者对固定代清单持共享锁，
清理时还要独占待删除目录、代内清单和临时文件。先核验两代及凭据、同卷、
写权限、目录身份、链接和全部候选，最后再次比对树清单、inode 和文件摘要。
拒绝路径穿越、别名、符号链接、未知代名、伪造暂存、外部硬链接、锁冲突和
变动的计划。预检失败零删除。只在约定的本地卷与全员遵守锁协议时使用。

- 两代的 Workspace.protected 覆盖多实例、全部历史分支、游标前后的命令、
  #166 合并输入与输出、undo/redo、再训练检查点和来源闭包。数据集、Run
  和父链连同所有封存资产清单都是根，即使版本暂时没有场景引用。按实际
  chunk.owner 定位块。retained_blocks 按两代各自去重后的块路径计数，
  protected_versions 按两代编辑和训练引用闭包的并集计数。
- 纯冻结结果没有退休记录，完整验证后保留。仅删除已退出保留范围且验证完整的
  发布树及旧副本。只解除旧路径，不改写跨代硬链接。封存代多出块同样属于清单
  不符。loose_blocks 仅覆盖原平铺 assets 中清单与保留版本相同、在清单范围
  之外且两代均未引用、单链接、规范编号且能按 #169 解码的块。
- .live- 与 .writing- 私有暂存通过 .owner 绑定工程 ID、名称、本目录和容器
  的设备号及 inode，同时检查内部布局。.pointer- 临时入口名绑定工程 ID 和
  文件身份。旧的无标记暂存无法安全归属，留给人工处理。批量回收不承诺一次
  事务，目录先同卷改名至绑定身份的 .purge- 路径并同步，再按计划逐项删除。
  异常中断后可重试。磁盘故障、绕过协作锁的操作和真实掉电未作保证。

在 macOS 运行 `cargo test --workspace --test startup_recovery -- --test-threads=1 --nocapture`。
Release 在双横线前加 `--release`。测试只破坏私有临时夹具，子进程在真实冻结、
指针写入期间退出，另启进程对照回退、重新保存和回收后的工作流及编辑历史。
