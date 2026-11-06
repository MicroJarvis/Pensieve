# S00.1：fresh CMake 构建来源凭据

本切片归属 P5-F02，衔接[源码硬门](reference-source-identity.md)，提供可实际
重建/核对的 production CLI 与 host observer 构建来源链。S00 仍开放；本工具
不证明生产 GPU 张量健康、随机流控制、typed replay 或最终质量/耗时通过。

## 构建和消费

[离线工具](../../tools/s00-oracle/README.md)的 `reference_build.py build` 先用共享
Rust 门禁验证固定 `9a24f09927944a795e7ba1bd8243a625bf419479`，再在不存在的
外部 bundle 中创建独立共享 clone、规范化 origin、checkout 固定 pin。原参考
checkout 不修改；新副本 tracked 内容在构建前后分别检查。不复用旧 CMake
cache/object/shader/binary，不复制生产训练算法，不增加 Rust 运行时依赖。

初始实测 profile 为 macOS arm64 Release、headless Vulkan、static MoltenVK、
显式 OpenMP，关闭 GUI/SAM/SfM/backend tests。直接使用 pin 的 CMake 配置和
`spirula` target；不运行会改写 tracked generated headers 的 dev codegen，源码门
同时验证 committed generated headers。此 profile 不覆盖所有 CMake 可选分支。

复用既有 `native-step-schedule-golden/main.cpp`。从实际 Ninja CLI link rule 中
只将 `Main.cpp.o` 替换为 observer entry object，其他 TrainerCore/engine/库/
shader 对象全部沿用同一次生产构建。observer 使用 production Main 的编译参数，
增添依赖输出；其 27 组 step-config 原始输出必须与旧 fixture 精确相同。

## 路径空格和显式 alias

真实反例：以带空格的 canonical source 根直接配置成功，但 pin 的 shader
discover 在依赖文本中拆开路径，Ninja 将 `bundle` 当作缺失输入，在编译前失败。
失败日志保留；不修改 C++ 算法或生成脚本。工具在独占临时目录创建无空格
source alias，指向同一 canonical owned checkout，CMake 使用 alias。receipt
分别记录 alias 与 canonical root，check 必须证明二者仍对应同一源码；alias
被移除或转指即拒绝。bundle 可有空格，编译/link 参数始终是 argv，不使用 shell。

## receipt 与拒绝条件

`spirula.reference_build.v1` 保留：源码身份、CMake cache/recipe、compile database、
实际对象集合、Ninja commands/deps/inputs、全部 SPIR-V 与 embedding TU、observer
源码/对象/链接、实际 CLI/observer hash、工具版本、CLI version 和原始 capture。
普通哈希不能独自证明来源：这里以独占 fresh build、成功生产 target、固定源码、
编译输入映射及实际链接规则为来源依据，哈希负责后续完整性核对。

实际生成的每个 production object 必须有 compile-db source/output 映射；未构建
的测试项不能当成已执行。`spirv_tool` 的 try_compile 子构建独立保留。只允许 pin
中两个无 stamp 的 lint 节点缺少文件，其他缺失编译/链接输入均拒绝。外部 Ninja、
CMake package、compiler/linker、Slang package、MoltenVK 和 libomp 在构建前后
核对；compiler 的实际 include 闭包与 Ninja 显式 link inputs 绑定 SDK 和声明包，
未声明外部输入拒绝。系统 framework/runtime 以 OS/SDK 身份记录，不声称 hash
整个操作系统映像。

`check --root ... [--binary ...]` 不启动参考程序，核对 canonical root/alias、
source gate、CMake source root/profile、实际对象与 shader 集合、生产 link 与
entry 替换、全部 bundle inventory 和工具/依赖字节。缺 receipt、错源根/编译源、
残留或缺失对象、缺 shader、同长替换对象/程序、不同选中 binary、变动的依赖
均失败。receipt 在完整构建/运行核对后才创建，但不是 S00.2 的安全原子发布协议。

读取 JSON 前检查 16 MiB 限制；每文件最多 2 GiB，每 inventory 最多 8 GiB；
hash 使用 1 MiB 块。构建器/链接器内存与 RSS 不包含在此描述中。receipt 以受信
builder 和保留的记录为根，不是签名或 hostile-machine attestation；检查不锁树。
生成 shader 的 provenance 不等于该 observer 实际运行 GPU shader。

## 验证

11 个小型 receipt 回归覆盖正常 alias/空格、argv 元字符、错误源码与 binary、
cache/compile source、同长对象/binary 修改、缺 shader/多余对象、外部依赖、
symlink/alias 转指、空/缺 receipt、错误 link、预算与 stamp-less lint 例外。
测试不调用 C++/GPU；显式执行，普通 Rust verify 不新增 Python 依赖。

2026-11-07 / macOS arm64 / Apple M5 Max：最终脚本从新目录构建成功，生成
**136 个实际 production objects、1,115 个 SPIR-V、1 个 embedding TU**；CLI
版本为 `2026.10.16 (9a24f09)`，host observer 的 **27 cases** 与旧 fixture 精确
相同。最终构建保留的 driver 与提交候选逐字节相同。

最终 receipt 为 2,734,076 B，SHA-256
`c067cf9e3ee01b78c35a5831478fc17b11971be4c585a7f4c1ee5b63bf56d161`；
owned inventory 3,149 文件 / 1,062,457,809 B，external package/tool inventory
7,804 文件 / 398,227,948 B，实际 consumed external 1,098 文件 / 26,037,582 B。
CLI hash 为 `c5ecaa2061b2db1e20d7786ebe967fa6c268dc73651084499c93ba729815c147`，
observer hash 为 `6dbd2fc8052751156103f51ae7a3d00c4b42c01b374f063fb7d4f5c6807a3b54`。

小型 receipt 回归 **11/11** 通过。对真实最终 bundle 另做七类反例：错选 binary、
同长修改 observer、同长修改 TrainerCore 对象、缺 shader、错 cache source root、
残留 object、缺 receipt，全部拒绝；每项恢复原字节后完整 check 再通过。

在本切片独立 worktree 执行 `cargo run -p spirula-xtask -- verify`，显式设置
`SPIRULA_REQUIRE_RENDER_GPU=1`、固定参考 worktree、本切片 fixtures 和共享
Cargo target：**9/9，通过，428.8 秒**。112 fixtures、docs、policy、fmt、check、
workspace tests（388.8 秒）、all-target/all-feature clippy（26.2 秒）和 diff
通过。最终仅补文档记录和索引，再次 docs（75 features / 113 files / 738 links /
26 error codes）和 diff 检查。临时 target 链接仅满足已有打包测试路径，提交前
移除。代码 tip 和合并对应本切片 FF 提交。P5-F02 保持当前，S00.2–S00.7 与后续
训练出口保持开放。

外置 artifact ID：`reference-build-identity-20261107T020149`。
`manifest.json` SHA-256：
`8060ea5fb2806f74b2c4a344c9a49313aa4b6c279182bec8ddf9a0fa437b928d`。
**3,203/3,203 文件**长度与 SHA-256 逐项通过，含 fresh bundle、全部构建/采集/
拒绝/最终 verify 日志、直接空格路径失败证据及基于 `7611da6` 的候选覆盖层。
外部包/SDK 按 receipt 引用和核对，不复制进此 manifest；source alias 需要随本机
bundle 保留。候选文档含终态门禁结果，早于本段指针添加，避免 manifest 自引用。
