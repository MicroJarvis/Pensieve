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
