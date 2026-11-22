# S00.4：参考字段与源码读取账本

本切片建立**固定 headless Vulkan host 构建的源码盘点**。它不把源代码命中、
plan 的 `retained_compat` 标签或 251 个字段的数量当作完整运行分支覆盖率。
P5-F02 仍为当前，S00.4 的完整动态激活/下游映射仍开放。

## 交付物与事实来源

- [ledger.json](../../fixtures/oracle/field-ledger-v1/ledger.json)：按 pinned
  `SS_CONFIG_FIELDS` 顺序列出 251 行；每行保存原声明/默认表达式、五 quality
  完整配置值、16 个既有 preset/override 观测索引、分阶段参考读取 ID、已审阅
  Rust 文件的源码读取 ID、明确的计划 owner/slice/目标和未关闭项。
- [reference-ast.json](../../fixtures/oracle/field-ledger-v1/reference-ast.json)：
  2,337 个按类型确认的 `TrainConfig` member expression、155 个外层 control
  节点和六份固定源文件快照；公共 inline 头文件的相同表达式跨 translation unit
  去重，每条仍列出实际出现的编译单元。
- [目标归属表](../../tools/s00-oracle/field-ledger-groups.json)：29 个行为族，
  覆盖且仅覆盖这 251 个字段。它是计划归属，**不是已有 consumer 的声明**。
- [REFERENCE-LICENSE.txt](../../fixtures/oracle/field-ledger-v1/REFERENCE-LICENSE.txt)：
  固定参考的 GPL-3.0 许可原文。快照仅作离线审核证据，不编译/链接进 Rust 产品。

[离线 scanner](../../tools/s00-oracle/field_ledger.py)通过系统 libclang C API，
按 fresh CMake receipt 中的真实 compile command 解析实际链接的四个生产单元：
`TrainerCore.cpp`、`app/cli/main.cpp`、`checkpoint/Resume.cpp` 和
`checkpoint/SplatMerge.cpp`。每个 `MemberRefExpr` 的 referenced cursor 必须是
semantic parent 为 `TrainConfig` 的 `FieldDecl`，不是同名字段的文本匹配；任何
error/fatal AST diagnostic 都终止采集。它在前后重新验证基础构建 receipt，
不修改 C++ 源码或实际 build，正常 Rust 门禁也不运行 C++/Python。

## 记录含义与边界

源码读取分为六组，完整保留原表达式、父表达式范围、所属函数和外层控制节点：

| 阶段 | 读取数 | 证明的事实 |
|---|---:|---|
| preset expansion | 104 | 预设中对具体字段的引用/赋值 |
| macro expansion | 31 | quality/robustness 等宏中的具体引用 |
| codec / CLI registration | 1,255 | 读取、写回、CLI 赋值/choices 与 help 注册，不等于训练消费 |
| admission | 38 | common pure guard 与 session check 的源码条件，动态证据另见 [63-case guard](reference-config-admission.md) |
| resume merge | 436 | checkpoint 配置恢复/合并的成员引用 |
| host behavior | 473 | 上述四个单元内非注册/展开/准入的具体行为表达式 |

外层 control 保存 AST kind、完整源码范围/hash、header 和当前子节点 ordinal。
这能核对引用位于哪个 if/loop/switch/conditional 的哪个 AST child，**不推断**
该 child 一定被执行或字段一定影响最终梯度。三元表达式、内层调用和阶段外状态
仍需后续逐项运行观测；不得把 155 个 control 节点换称 155 个已验证执行分支。

Rust 一侧的 318 个读取点来自九个已审阅 seam 文件，保留函数、行、原文本、
profile 和既有 fixture/契约。这里是词法源码读取索引，**不具备 Rust 编译器的
类型/可达性证明**；它不声称宏间接转发、其它字段 consumer 或 GPU kernel 已
全部覆盖。计划落点单独记录；没有已登记读取点时为空数组，不能用一个通用
`config_payload_retained` 替代实际 consumer。

五个字段在本 profile 中只有 codec/resume 引用，没有其它直接类型成员读取：
`lpips_checkpoints`、`depth_unit_scale_factor`、`normal_reg_warmup`、`opacity_decay`、
`scale_decay`。其中 `EvalLpips.cpp` 在该构建未链接，存在其它构建的真实 reader，
不能推广为所有参考构建都忽略该字段。`suppress_initial_scales` 和
`use_long_axis_split` 有预设赋值，但没有直接 host 行为读取，也按实际情况保存。
完整 no-direct-host-read 行还包含仅通过展开或准入消费的字段；这不是删除字段
或默认拒绝字段的依据。

本次没有覆盖 GUI 编译单元、未链接的 LPIPS 路径、字符串/宏动态分派后的调用
以及 host 配置映射到 EngineConfig 后的下游 consumer。普通记录显式标为
`source-indexed-runtime-coverage-open` 或 `no-direct-host-read-in-profile`，均不
表示该功能已经完成。S00.4 后续须把默认关闭项的合法激活、所有拒绝谓词、
映射结构/引擎/后端消费和实际动态证据继续加入；S00.5–S00.7 仍独立开放。

## M7.2 种子点云

`seed_pointcloud` 的 COLMAP 正式入口已接通。固定参考
`TrainerCore.cpp:964`、`ColmapParser.cpp:823` 和 `DatasetCommon.cpp:28`
先选择替换点云再计算场景中心。Rust 将空值和 `sparse` 交给原生稀疏重建，
将数据集相对或绝对路径交给受预算约束的 XYZ+RGB PLY reader。后续中心、
`relative_scale` 和 `random_init` 决定实际传入 prepared identity 和模型初始化的点集。

CPU 回归从正式配置 materialization 进入同一输入准备函数，核对相对与绝对路径、
显式稀疏、点均值中心、缩放、模型 means/SH DC，以及同长度颜色替换后的 prepared digest。
入口在 GPU 打开前拒绝托管 `dense/roma.ply` 和 `dense/generations/<generation>/roma.ply`。
`Generation.h:194` 的 dense 清单校验、`current.json` 解析和自动发现仍开放，
非 COLMAP 的 seed 路径也仍开放。机器账本的该字段保留 `source-indexed-runtime-coverage-open`。

## 实际 gate 与拒绝证据

`spirula-xtask::field_ledger::check_field_ledger` 已接 `xtask fixtures` 和普通
`verify` 的 fixture 阶段，包含在第十项 format check。它核对：

- 固定 schema/pin、宏/AST/catalog 的相同字段集合与顺序；所有 reference/Rust
  read 都必须且只能归属对应字段一次，stage 与具体函数一致。
- raw AST、scanner/repackager、目标归属表、源码快照与 Rust 源文件的 hash；
  原声明/表达式/父表达式/condition 的位置、UTF-8 范围、行和原始文本。
- 所有 control、translation-unit、Rust evidence、计划路径、五 quality 和
  16 个既有 preset 观测引用；缺字段、重复 ID、交叉字段或阶段归属失败。
- 有已通过源码身份硬门的本地参考时，把六份快照与其实际文件逐字节 hash
  核对；无参考时只验证提交的来源记录，不声称重新认证当前参考源码。

新 reader 的单文件预算为 4 MiB，当前 raw AST 约 1.27 MiB、ledger 约 528 KiB。
这是离线审核工具的输入上限，不是训练或 libclang 的峰值内存估计。scanner 的
源文件单项上限 2 MiB、AST 深度上限 512；外部输出树独占创建，失败保留证据。

9 个 focused Rust 测试包括：完整归属；缺失/交换字段；交叉 field/stage；重新
hash 后篡改源码范围/文本/control/ID；过时 Rust 文件/generator；质量/预设
观测缺失；以及自洽快照与另一个实际参考文件不一致时的独立拒绝。另覆盖
测试注入声明后的生产读取、测试模块排除、独立 fixture 根和超预算拒绝。

## 复现

```sh
python3 -B tools/s00-oracle/field_ledger.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --out '<existing-external-parent>/new capture with spaces' \
  --libclang '<system-toolchain>/usr/lib/libclang.dylib'
python3 -B tools/s00-oracle/repackage_field_ledger.py \
  --capture '<external-capture>/capture.json' \
  --out '<new-empty-directory>'
cargo test -p spirula-xtask --test field_ledger
cargo run -p spirula-xtask -- fixtures
cargo run -p spirula-xtask -- verify
```

`SPIRULA_FIXTURES` 指定的 fixture 根与 workspace 源码根分别传入检查器；
自定义 oracle 文件同样接受完整语义检查。

更新 Rust consumer 后应显式重跑 repackager，并审阅新增/移除的源码读取记录；
fixture 不自动接受漂移。更新固定 C++ 参考时必须重新走源码/构建身份门禁和
AST 采集，不能只调整这些 hash。

## 2026-11-07 验证记录

外部 artifact ID：`field-ledger-ast`（日期目录 2026-11-07）。`final capture with
spaces` 与 `repeat capture with spaces` 各保留 raw capture、真实 argv、系统
libclang/hash/version、基础构建 receipt 身份及诊断；raw capture 逐字节一致，
重打包后的三文件也逐字节一致。已有输出目录拒绝且其两个文件 hash 不变，仓库
内输出路径在采集前拒绝。早期失败目录保留，未用于最终 fixture。

- 原始 AST capture SHA-256：`ea913ecede7654ba5813beb02fba3f0f7f0bd7f92f4a0774179132ff5c5f5691`。
- 提交的 compact AST SHA-256：`0d46470e943d9bead415f497a78b5be5939c2bbda557f0d701210d5345bf7e45`。
- 最终 ledger SHA-256：`8e82c241f39c1f023437308e2a219828f6426a7b36a50aa7d7839e23117b0dd5`。

focused **9/9**；最终 required-GPU verify **9/9（252.1 秒）**，291 fixtures /
10 format checks；docs 75 features / 117 files / 765 links / 26 error codes。
第一次完整 verify 亦通过（473.1 秒），但源码索引复核后发现首个测试注入声明
造成过早截断，修正为测试模块边界并增加生产读取/自定义 fixture 根回归后，
以最后这次完整门禁作为最终证据。未提升 S00.4 或任何全局功能状态。

后续[会话分辨率准入](reference-session-resolution.md)增加六个源码读取并重打包
ledger，增至 302 个。M7.2 集成时刷新初始化和准入源码索引，增至 318 个，
固定参考 AST 未变。上述 294 个/原始 ledger hash 与 verify 属于首次账本交付
的历史证据。当前字节/hash 以 fixture manifest 为准。
