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
