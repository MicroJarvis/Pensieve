# T06 · Rust unsafe 审计

以 workspace 默认拒绝 `unsafe_code` 为基线。保留平台接口所需的最小
FFI 例外。测试文件描述符使用带所有权的标准库类型，临时文件名使用编码字节
识别 ASCII 后缀。验证现有 Windows 发布、SIGINT、stdout 标志与超时回归。

## 例外范围

| 文件 | 生产 | 测试 | 不变量 |
|---|---:|---:|---|
| `spirula-io/src/atomic.rs` | 2 | 0 | Windows 系统 ABI，UTF-16 输入的 NUL 终止与生命周期 |
| `spirula-cli/src/signals.rs` | 2 | 0 | 进程生命周期内的 C 回调，第二次 SIGINT 用信号安全的系统调用 |
| `spirula-cli/src/present.rs` | 2 | 1 | stdout 借用描述符、写入字节长度、`pollfd` 数量与只读 F_GETFL |
| `spirula-application/src/disk_log.rs` | 0 | 1 | 测试 FIFO 的 NUL 终止路径与 mode |
| `spirula-cli/tests/cli_subprocess.rs` | 0 | 2 | 未回收子进程的正 PID、管道写端所有权与只读 F_GETFL |
| `spirula-cli/tests/p4_f06_review.rs` | 0 | 1 | 只向该测试拥有的子进程发送 SIGINT |

全工作区编译继续拒绝 `unsafe_code`。`spirula-xtask policy` 扫描成员源码，
按文件分别限制生产和测试例外数量，拒绝全 crate 豁免、跨出测试模块的例外
和缺少紧邻 `// SAFETY:` 的块。词法扫描跳过字符串与注释，编译器检查保留。

原子发布沿用 Windows `MoveFileExW` 标志并立即读取失败状态。
SIGINT 处理和管道只读标志探测保持原有预期。macOS 门禁执行 Unix 路径，
Windows ABI 与路径处理由源码核对，本轮没有 Windows 运行时结果。

`spirula-xtask policy`、四个 crate 的 821 项专项和 G 门禁通过。工作区
通过 1,814 项，既有 refinement 精度用例保持 ignored。`verify` 通过 9 项检查。
本地日志在 `artifacts/t06-unsafe-audit/`。
