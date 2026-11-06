# S00.1：参考源码身份硬门禁

P5-F02 保持当前。本切片修复 S00 中已登记的 `.git` 文件误拒绝和 verify 只警告
问题，交付**源码身份层**及真实 observer consumer；S00.1 的完整源码→CMake→
对象/shader→程序来源链、S00.2–S00.7 仍开放，不把本层称为完整 oracle 验收。

后续[构建来源凭据](reference-build-identity.md)为初始 production CLI/host observer
profile 增加 fresh CMake/object/shader/link/binary 核对；本文的 source-only API
仍只承诺源码身份，不从新凭据推断完整 S00 生产张量或重放通过。

## 身份和入口

固定参考沿用 [基线事实源](../phase-0/reference-baseline.md)：
`9a24f09927944a795e7ba1bd8243a625bf419479`，origin 必须是
`https://github.com/harry7557558/spirula-studio.git`。

```sh
cargo run -p spirula-xtask -- baseline --repo <reference-root> --json
bash tools/reference-baseline.sh check
SPIRULA_REFERENCE_REPO=<reference-root> cargo run -p spirula-xtask -- verify
```

`spirula-xtask::check_reference_source` 是唯一源码检查实现；shell `check`、
xtask `baseline`、`verify` 与既有
[render-floor observer](../../tools/native-render-batch-golden/README.md)复用它。
JSON 为 `spirula.reference_source.v1 / scope=source_only`，带 canonical root/
gitdir、commit、tree、origin、tracked 文件数/字节数和检查范围。合法 linked
worktree 与普通 checkout 具有相同 tree/字节身份；根别名先规范化，嵌套目录、
bare/missing checkout、错 pin、缺失/多个/错误 origin 都拒绝。origin 用 local
config 的 NUL 分隔原始值精确比较，不把尾部换行或重复 URL 修剪成合法值。

## 检查实际内容

- 核对 index 的每个 stage/mode/blob/path 与固定 HEAD tree 相等，包括新增、
  删除、冲突和 staged 修改，不依赖 `git status` 的摘要。
- 每个 tracked regular file 的长度、root 内 canonical path、原始 Git blob hash
  必须匹配；Unix 另核对 Git 的 owner executable 位。拒绝 tracked symlink/目录穿越/文件缺失，
  不借 Git clean/smudge filter、assume-unchanged 或 skip-worktree 隐藏实际修改。
- Git 命令去除 repository/index/object/config-overlay 环境重定向，禁用 replace
  objects 和 optional locks。只读 source/index/config，不执行参考程序，不联网。
- Git 输出最多 8 MiB，单 blob 128 MiB，总 tracked payload 512 MiB；长度和总量
  在实际 hash 前预检。32-path argv 分组避免 shell quoting 和单命令长度问题，
  hash 交给 Git，不把全部源文件读入 Rust 内存；Git 内部 buffer/mmap、allocator
  和 RSS 另计，不把此预检当作 S00.2 的流式采集验收。固定 pin 实际
  **1,837 files / 41,743,985 B**，tree
  `f051b7b06f0447c26b823a73591024b94fe43a88`。
- 结束前再次核对 HEAD/origin/index；这是有界的时间点检查，不是文件树锁。
  observer 在 fresh archive/build/run 后再次调用，并保留前后身份记录。

Untracked build/log 文件不属于 pinned source，继续排除。这里没有证明某个
untracked object、生成 header 或旧 binary 来自 pin：这些必须由后续 build
receipt 约束，不能从 source-only JSON 或旧程序自报版本推断。

## 失败如何影响 verify

显式 `SPIRULA_REFERENCE_REPO` 缺失/错误，或自动发现的默认路径存在但不合法，
现在使 verify 非零退出，且不继续执行 Cargo/GPU workspace 命令；不再 warning
后打印成功。有参考时此硬门计入总数（当前 **9 项**）。仅在没有显式路径且
默认 checkout 不存在时，保留纯 Rust 开发的显式 skip（**8 项**）；该结果明确
标为 parity unverified。普通 Rust 数值测试仍只读 checked-in fixtures，不新增
C++ 运行时依赖。shell `capture` 保留历史诊断语义：可以记录失败并警告，
不把该目录变成有效来源证明；安全原子采集/发布仍属 S00.2。

## 实际 consumer 和回归

render-floor builder 在采集前后调用同一 JSON 门禁，拒绝 skip/错误 pin；完整
source identity 记录在外置 capture，portable fixture provenance 去除机器路径。
之后的 fresh archive、exact TU、policy slice、编译器/命令/二进制 hash 仍独立
保留；没有替换参考算法或修改 capture 数值。

2026-11-07 / macOS / Apple M5 Max：旧脚本在真实固定 pin 的 `.git` 文件 worktree
上退出 2；新脚本通过。worktree/构建根均含空格。另一实际反例对
`TrainerCore.cpp` 作等长单字节修改并设置 assume-unchanged，Git tracked status
为空；新 verify 在 workspace 执行前拒绝 `tracked bytes differ from pin`，随后
恢复原始字节与 index flag，原参考主检出未修改。

单元覆盖普通 checkout/worktree/根别名、错根/pin/origin/重复和带换行 URL、
index/隐藏内容修改、symlink、Unix mode 与显式/默认 missing 分支；CLI 回归
证明错误不会降为 skip/warning，且 Git 环境不能重定向检查。本提交只推进 S00
的源码层，不推进全局状态。

focused source **5/5**、CLI **3/3**、xtask all-target/all-feature clippy 通过。
另向错误检出注入真实合法参考的 `GIT_DIR/GIT_WORK_TREE/GIT_INDEX_FILE`，仍在
requested HEAD 检查处拒绝；正常检查前后真实参考 index 的 SHA-256 不变。
两次 fresh captures 的 9 datasets / 108 policies / 93 point decisions 与原 fixture
逐项精确相同，仅更新来源元数据；完整 source-only 身份只保存于外部证据。


自查将 Unix executable 判断收紧为 Git 的 `S_IXUSR`，增加只有 other-execute
位而 owner 不可执行的反例；gitdir 也规范化为 canonical path。最终完整门禁
覆盖这两个收尾修正，不继承修正前运行中的测试结果。

2026-11-07 在上述最终代码上运行 `cargo run -p spirula-xtask -- verify`，
设置 `SPIRULA_REQUIRE_RENDER_GPU=1`，并显式指定已校验的固定参考 worktree、
本切片 fixtures 与共享 Cargo target：**9/9，通过，231.1 秒**。112 fixtures、
docs（75 features / 112 files / 729 links / 26 error codes）、policy、fmt、check、
workspace tests、clippy 和 diff 均通过。环境为 macOS arm64 / Apple M5 Max /
Metal。测试结束后仅补验证记录与证据索引，再执行 docs 和 diff 检查。

外置 artifact ID 为 `reference-source-identity-20261107T013551`；
`manifest.json` SHA-256 为
`39fba208bd4188a6b354548970ac3cd6e9fbb46cdf378e6d68a37f659e2c96d0`，
**3,729/3,729 文件**逐项长度和 SHA-256 校验通过。保留两次完整采集、身份记录、
拒绝反例、最终 verify 日志及基于 `a876507` 的候选文件覆盖层；候选文档快照含
最终门禁结果，早于本段证据指针的添加，避免 manifest 自引用。
