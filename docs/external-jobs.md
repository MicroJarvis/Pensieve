# P2-E1-S4 外部任务生命周期（#121）

[#125 的受限本机任务](loopmap.md)单独使用 `Job::loopmap_research`，复用此执行器。固定协议在执行前验证专用权限与指纹，使用沙箱。下文的通用发现及版本探测均不会用于该路径。

[架构 §7](architecture.md)把位姿求解和训练引擎分开。调用方在后台线程用 [application::external::run](../crates/pensieve-application/src/external.rs) 同步运行一次任务，传入共享的 `Cancellation` 和非阻塞事件接收函数。未选前端传 `None`，返回 `Ok(None)`，已有结果仍走 [#120 受审导入](pose-tools.md)。选定后不会回退到其他工具。

## 调用边界

[重建前端枚举](../crates/pensieve-reconstruction/src/external.rs)只对应 COLMAP、GLOMAP、LoopMap 和 FFmpeg。自动查找和手动路径一律先调用 `admission::authorize`，台账 SHA-256 与构建策略一致才解析。当前四种工具均在 Admission 阶段返回 Denied，保留组件、原始请求、原因。拒绝前不读取 PATH、不访问用户路径、不创建工作目录、不探测版本、不启动进程。没有下载或打包入口。

[执行器](../crates/pensieve-application/src/external/process.rs)只在 Unix 编译，其他平台在准入后返回 UnsupportedPlatform。以下协议仅用项目自建程序验证。S6–S8 仍须独立审查二进制身份、版本、参数、依赖、输入输出和使用权，本故事不宣称任何真实前端已适配。

- 仅搜索绝对 PATH 目录，手动路径不回退。固定规范化的可执行文件和输入路径。每次创建权限 0700 的独立临时根，探测和运行分目录，用 argv 传入 `--version` 或 `--input <路径> --output <工作目录内路径>`。关闭 stdin，清空继承环境，不使用 shell。
- 探测取 stdout 首个非空完整行，必须退出成功。两阶段分别转发 stdout、stderr，按 CR 或 LF 分行，超长行每 8192 字节分段，非 UTF-8 替换显示。运行阶段 stdout 的 `progress=N` 只接受递增的 1–99，回收进程组并核实非空普通文件后才回报 100。调用方应快速转发事件，耗时回调或阻塞文件系统会延迟超时检查。
- 发现、探测和执行共用单调时钟预算。每轮各读一次非阻塞管道，回调后再次检查取消和超时。每次启动各用独立进程组，异常时整组 KILL。父进程先退也检查同组后代，非零保留退出码或信号，零退出却留下后代报 Descendants。
- 清理单独限时两秒。即使首次发信号时遇到短暂 EPERM，仍用 `try_wait` 回收直接子进程并复查进程组。确认退出且组查询返回 ESRCH 后保留任务原结果。到期仍无法确认才报 Cleanup，析构不重启计时。仅覆盖同组后代，主动创建新会话或脱离进程组的程序不在此保证内。工作目录隔离不提供系统沙箱。
- 仅成功返回持有临时目录的 Candidate，释放后清理。路径不能充当格式或入库许可，后续仍须受审解析和验证。运行器没有项目或重建存储写接口，失败时临时结果随目录丢弃。项目持久化留给 P4。

## 复验

在 aarch64-apple-darwin 上运行 `cargo test --locked --offline --workspace --all-targets --all-features`。测试需要系统 /usr/bin/perl，运行时从[自建源码](../crates/pensieve-application/src/external/fixture.pl)创建临时可执行文件。仅单元测试构建可构造该夹具，查找限定在夹具私有目录，两次启动前各核对路径、文件类型和字节。真实前端若越过准入进入发现阶段，测试直接失败。

[控制用例](../crates/pensieve-application/src/external/tests.rs)验证空格、字面量参数、日志背压、进度、缺件、版本异常和符号链接。父、子、孙进程通过私有管道确认就绪，分别覆盖父进程先退且后代持有或关闭输出、超时和主动取消。返回后逐个检查 PID 和进程组均不存在。用 #118 已审 JSON 模拟未完成任务先写出的有效字节，断言提交次数、已有重建对象和项目入口不变，成功对照才执行一次受审导入和测试入口替换。
