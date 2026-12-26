# P0-E3-S3 隔离未获授权的载荷（#103）

2026-12-25，基线 `65144b7c6f5cca2ea2416043da973133c5a09602`。依据[架构 §10](architecture.md#10-brush-引入与合规策略)、[共用协议 1–3](story-points.md#p0-依赖与授权)和[上游边界](upstream.md)。仅对 aarch64-apple-darwin 的内部验证组合做技术核查，未获得新的权利授权。

## 用途与决定

[配置](build-admission.toml)的 isolation 表与[核验器](../tools/check_isolation.py)共同限定用途。每次先复核 S4 适用范围和 [VGG 台账、固定 Git 对象及源码链](vgg-provenance.md)，只有两项内部组合能进入[署名材料逐项核验](attribution.md)、S4 构建前检查与实际构建。拒绝用途在编译和打包前退出 1。未知用途也不放行。

| --purpose | 当前决定 | 依据及解除条件 |
| --- | --- | --- |
| internal | 仅允许无权重验证 | 默认特性，dev 链接，Brush 仅 async、cube、render、scan、serde、serde-macros、sort 七包。只做内部设备与适配验证和临时 ZIP 复核。S4 mock-11 仅用于替换测试，[#111](build-admission.md) 用项目内生成的 PLY。任何输入、单元或目的变更须重新评估 |
| internal-training | 事项 173 仅准本机合成验证 | 须显式指定 `--contains-weights`，样本限 `synthetic-97`、[#105](yield-scheduling.md) 的 `synthetic-105` 或 [#128](full-training-step.md) 的 `synthetic-128`。按 [#97 重放](build-admission.md#重放-97)核两树、四组实际单元及训练测试程序完整载荷阳性，不生成归档，不安装 |
| training | 其余训练阻断，零损失权重也不放行 | 当前 brush-train 强依赖 lpips。须有上游支持的无此依赖和载荷的训练路径、明确获准的替代物或完整用途授权，并补合规样例，复审依赖和产物后回归基础训练 |
| external | 即使无权重也阻断 | S4 bundle=false。[S1 待补材料](attribution.md#发布仍缺的证据)、许可选择、项目和 SDK 等义务需按实际分发范围补核。商业用途另核适用权限 |
| installer | 即使无权重也阻断 | 同时满足外发条件及具体安装器、随包资源和实际安装结果复核后再审。模拟 ZIP 不取得分发资格 |

含权重输入须声明 `--contains-weights`。VGG 骨干、LPIPS 校准头、重映射输入与转换输出均无已核实的内部使用、商用或随包授权。须逐项关联版本、原件摘要、许可原件、派生转换记录、用途和复核决定。未声明也会检查实际图、产物和包。授权缺失时不能以代码的 Apache-2.0 声明替代。

固定 Brush `f0c682ccd370c4d1b7fa6ef60c02531587de82d2` 的 crates/brush-train/Cargo.toml 第 16 行是必选路径依赖。train.rs 第 182–183 行只按运行时损失权重决定是否加载，crates/lpips/src/lib.rs 第 154 行在编译时以 include_bytes! 引用 BPK。没有可选特性开关。未修改上游，去权重补丁超出三类维护范围，须另行裁决。默认路径仍不运行训练。#97 的特性开关只控制 Pensieve 是否引入上游训练器。

## 本机构建和查询

在仓库根目录使用 S4 的 Rust/Cargo 1.100.0、Python 3.11+、Git、macOS 命令行工具 clang 和 otool、完整的离线 Cargo 缓存及含固定对象的 Brush 仓库。以下命令预期均成功。以本次退出码为准，任何一步失败立即停。

```sh
set -e
python3 -B tools/check_admission.py --purpose internal --sample mock-11
python3 -B tools/check_isolation.py --purpose internal --brush "$HOME/Projects/brush"
python3 -B tools/test_check_isolation.py
cargo test --workspace --locked --offline --target aarch64-apple-darwin validation_capabilities -- --nocapture
```

[适配器](../crates/pensieve-brush/src/lib.rs)提供 `pensieve_brush::capabilities()`。查询无需设备或数据，默认返回 lpips 和 training 两个 Result，各自的 Err 带可直接显示的中文禁用原因。上面的测试打印并断言提示。默认构建和未挂接后端的训练端口返回 Unavailable(Train)。显式内部构建仅训练项可用，LPIPS 提示含权重但禁止加载。CLI 仍为占位程序。

- 内部命令核对 S4 的锁、主机、边界、来源、样例、许可证和工作区输入。相对基线仅 crates/pensieve-brush/src/lib.rs 改变了输入指纹。两次 cargo tree 用 normal,build 和 normal,build,dev 边，核包名、层级与特性快照。随后执行 `cargo build --message-format=json --locked --offline --workspace --target aarch64-apple-darwin`。实际编译单元和特性须与 S4 check 摘要一致。检查包 ID 对应的真实名称和全部 Cargo 报告文件，拒绝 brush-train、lpips 及 lpips-convert。
- 比对[原件](vgg-provenance.toml)的长度 29,435,648 和 SHA-256 `ff80f1f56a24c6021d1e82b9957f92ee9a28d1b2fef4198e8ad1eedfbb93c252`。按完整连续字节和从偏移 4096、14717824、29431552 各取 64 字节的内存视图扫描，任一命中即拒绝。逐一核两份 arm64 Mach-O 的有文件内容的节，包括常量与资源，另查整文件以覆盖跨节、未对齐与尾部数据。只读原件，不落盘保存特征或载荷。
- 临时 DEFLATE ZIP 仅收已查的 Studio、CLI 和六份 S1 材料。扫描归档原始字节，核成员集、类型、长度、逐个解压内容和 SHA-256，再在新目录复扫安装文件、节与摘要。临时包和安装目录自动删除。target/admission 留输入和两棵树，target/isolation 留 cargo-build.jsonl、units-build.jsonl、artifacts.jsonl（路径、长度、SHA-256 和节范围）、archive.jsonl 和 installed.jsonl（包及成员或安装文件的相对路径、长度和 SHA-256）。
- [控制套件](../tools/test_check_isolation.py)对缓存原件只读原位检出完整字节和三个片段。独立子进程核对洁净样本成功和各类拒绝的退出码、原因。合成样本包括未获准的具名权重包、含 lpips 的树、特性偏移、真实 Mach-O 的 `__DATA,__fixture` 节、非对齐连续标记、压缩成员、解包后污染、额外文件与符号链接。分别验证无权重训练请求、外发、安装包和声明含权重时的用途拒绝。
- 仅覆盖受信工具链、缓存和本次构建。无法排除未命中特征的拆分、重编码、未知权重或嵌套容器。未核其他目标、正式安装器或实际发布内容。另按 [S4](build-admission.md)、[署名](attribution.md)与 [VGG](vgg-provenance.md) 回归各自控制与拒绝路径。
