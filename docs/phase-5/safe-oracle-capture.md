# S00.2：有界采集与 no-replace 发布

P5-F02 保持当前。本切片把安全采集接到已有真实 production host step-config
observer，不复制参考算法。它交付 S00.2 的实际采集/发布路径；typed 生产张量、
完整 oracle manifest、随机流和 replay 仍按 S00.3–S00.7 验收。

## 入口与来源

```sh
cargo run -p spirula-xtask -- oracle-capture --build '<admitted-build-bundle>' \
  --out '<existing-external-parent>/capture with spaces'
cargo run -p spirula-xtask -- oracle-check --capture '<external-parent>/capture with spaces'
```

owner 为 `spirula-xtask::oracle`，开发工具不进入应用 runtime。普通 verify 和
Rust 测试不调用 Python/C++。显式采集使用[构建凭据](reference-build-identity.md)
的只读 checker，在 observer 前后核对完整源码/对象/shader/link/binary/依赖。
只执行 receipt 中固定的 `observer`，raw stdout 必须与 receipt 中原始
`capture.json` 的字节长度/hash 完全相同，并能解析为含 27 cases 的 JSON。
这不是训练张量 typed schema 或 GPU 执行证明。

## 发布事务

- 目标父目录必须已存在，拒绝 `..`、调用方 symlink 父目录及任何已有目标 entry
  （包括 dangling symlink）。仅规范化 macOS `/tmp`、`/var` 系统路径别名。
  目标需在构建 bundle 和 Rust workspace 外。
- 在同一个 canonical 父目录用独占 mkdir 创建 0700 staging，所有文件以
  `create_new` 创建。保留 build receipt、前后 admission stdout/stderr、observer
  raw stdout/stderr，文件完整 sync 后生成 manifest。
- 校验固定完整文件集合、schema/pin、每文件长度/hash、receipt→binary/raw
  对应关系和两次 admission，再复核一次，以一个 NOREPLACE rename 发布整个
  staging。复用既有 package 发布原语；package 的校验、失败清理及 API 不变。
- 目标在提交前出现或并发发布时只有一个成功；其他进程的目标不覆盖、不删除，
  staging 不会被嵌进目标。成功 rename 后不再进行可失败的工作。这里保证可见性
  原子提交，不额外声称 parent fsync 的断电耐久性或 hostile-filesystem 锁定。
- 失败/取消/超时/非零退出保留独占 staging 中已采集的有界原始字节，错误给出
  该目录；不发布部分结果，不把缺 manifest 的目录当作完成。失败目录不自动
  删除，不删除已有目标。调用方中断进程时也只留下 unpublished staging。

## 资源与进程

stdout/stderr 非阻塞轮流读取，每轮各最多 64 KiB，直接写文件并检查预算；不让
慢/满 stderr 阻塞 stdout。observer stdout 上限 8 MiB、stderr 1 MiB；单次
admission stdout 64 KiB、stderr 1 MiB，build receipt 16 MiB、manifest 256 KiB。
读取 JSON 或大文件 hash 前检查长度；SHA-256 以 64 KiB 块流式处理，累计使用
checked arithmetic。JSON 解析内存另计，限额不是 compiler/GPU/RSS 预算。

observer 最多 30 秒、每次 admission 最多 180 秒；合作式 AtomicBool 取消在
2 ms polling loop 检查。工具移除 Git/Python/动态 loader 环境覆盖，argv 保留
空格和元字符，不经 shell。每个子进程使用独立 process group，取消/超时/读取
或写入失败会 kill group 并 wait 直接子进程，避免子进程持有 pipe 造成无限等待。
macOS/Linux 使用现有 rustix safe API，无新增 unsafe 或 crate；其他平台明确拒绝。

## 检查的边界

`spirula.oracle_capture.v1` 是小型文件 artifact manifest，保存完整来源 receipt，
checker identity、实际 executable、固定文件集合和运行预算。`oracle-check` 不
启动参考程序，可独立核对采集文件完整性；完整 build 环境复核由采集前后 admission
负责。此 manifest 不是 S00.3 的 dtype/endian/shape/stride/SH/有效数/容量协议，
也不能从本 host profile 推断完整训练已通过。

## 验证

针对性 Rust 测试覆盖完整发布/篡改/多余文件/空 inventory、既有与 dangling
目标、symlink 父目录、提交时目标出现、双发布者、截断/失败/超限 raw、取消、
admission 失败、staging symlink/字节变动、timeout/stderr 超限、运行中取消/
process-group 回收、写失败、独占文件与 hash 预算。CLI 测试验证早拒绝与错误参数；
测试使用小型 shell fixture，普通门禁不执行 C++。

2026-11-07 / macOS arm64 / Apple M5 Max：Rust focused **10/10**、CLI **3/3**
通过，xtask all-target/all-feature clippy 通过。两次真实采集的 raw stdout 与
前一切片 production bundle 的原始输出逐字节相同：35,954 B，SHA-256
`9810e4f800d731ae6fc1b5bf71f1c0eaec101a74d640a4dae695e5e6cdf682b0`，
27 cases；采集前后完整 receipt 准入均成功。

真实两个进程并发采集同一目标：一个退出 0，另一个在 NOREPLACE 提交处退出 1；
成功目标和失败方同级 staging 的 `oracle-check` 都通过，目标内无嵌套 staging。
另验证已有目标字节完全不变，截断一个 raw 字节使 check 失败，恢复后通过。
最终 required-GPU 完整 `cargo run -p spirula-xtask -- verify` **9/9，通过，
435.8 秒**；显式指定固定参考 worktree、本切片 fixtures、共享 Cargo target 和
`SPIRULA_REQUIRE_RENDER_GPU=1`。112 fixtures、docs、policy、fmt、check、workspace
tests（401.3 秒）、all-target/all-feature clippy（27.4 秒）和 diff 均通过，
包含既有 package 原子发布/并发/目标保护回归。最后只补本记录和证据指针，再跑
docs（75 features / 114 files / 744 links / 26 error codes）和 diff。临时 target
链接仅用于已有打包测试路径，提交前移除。代码 tip/合并对应本切片 FF 提交；
不提升全局功能状态。

外置 artifact ID：`safe-oracle-capture-20261107T022001`，`manifest.json`
SHA-256：`685f112facce2e9948714088d90292d801fe4907ef47dc91ed5686b01f1ac590`。
**58/58 文件**逐项长度/hash 校验通过：两次独立 capture、真实竞争成功/失败
目录、拒绝反例/最终 verify 日志及基于 `3fac3da` 的候选文件覆盖层。每个 capture
保留完整 build receipt；原始 1 GiB 构建 bundle 引用前一切片 artifact，不重复
复制。候选文档含终态结果，早于此指针追加，避免 manifest 自引用。
