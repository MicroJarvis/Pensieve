# P0-E3-S1 依赖、署名与发布阻断（#101）

2026-12-25，基线 `9437a703abf1dba867061106cf72943f7d578ead`。按[架构 §10](architecture.md#10-brush-引入与合规策略)、[共用验收协议](story-points.md#共用验收协议与本地依据)、[锁源](dependencies.md)与[维护边界](upstream.md)盘点。**所有目标均禁止发布。** [S4](build-admission.md) 限定内部检查和指定样本。不得以清单核验成功替代构建或随包授权。

## 原生选择器内部再准入（#203）

对照 `8de1ce4`，仅新增 Studio 指向锁内 rfd 的边。归属候选只有 Studio 的清单摘要和依赖列表、六个外部包的目标记录改变。下表含一个仅在未过滤默认解析中改变特性的 web-sys。逐包复核 crates.io 归档 SHA-256、清单、许可及 NOTICE，均未发现新增独立 NOTICE。完整校验值、声明及原文索引见 [packages.jsonl](attribution/packages.jsonl) 和 [texts.jsonl](attribution/texts.jsonl)。

| 包 | Cargo 许可声明 | 复核材料与特性变化 |
| --- | --- | --- |
| rfd 0.17.2 | MIT | 根 LICENSE 为 Bartłomiej Maryńczak 2022，另保留 XDG 的 window_identifier/LICENSE（Bilal Elmoussaoui 2020），均须附版权、许可与免责。三端进入默认树，具体特性见[依赖复验](dependencies.md) |
| pollster 0.4.0 | Apache-2.0/MIT | 归档 LICENSE-APACHE、LICENSE-MIT，保留两份。Linux 默认树新增，无特性 |
| dispatch2 0.3.1 | Zlib OR Apache-2.0 OR MIT | macOS 增 default、libc、std。归档未附独立许可，按归档 VCS 提交 `8852b424193ca41602281b3d7540d7c8ed51e49a` 核对 objc2 根 LICENSE.md |
| objc2-app-kit 0.3.2 | Zlib OR Apache-2.0 OR MIT | macOS 增 NSAlert、NSOpenPanel、NSPanel、NSRunningApplication、NSSavePanel、block2。归档未附独立许可，核对 objc2 提交 `7b1abfd750a2cacaea71d6a56ecfb83cb7de560b` 的 LICENSE.md |
| objc2-core-foundation 0.3.2 | Zlib OR Apache-2.0 OR MIT | macOS 增 CFBase，归档未附独立许可，按与 objc2-app-kit 相同的 VCS 提交核对 LICENSE.md |
| windows-sys 0.61.2 | MIT OR Apache-2.0 | 归档 license-mit、license-apache-2.0，Windows 增 Win32_UI_Shell_Common |
| web-sys 0.3.107 | MIT OR Apache-2.0 | 归档 LICENSE-MIT、LICENSE-APACHE。跨目标默认解析增 FileReader、HtmlAnchorElement、HtmlButtonElement、UserActivation，三端实际树未变 |

三份 objc2 许可依据均取自固定补充材料，文本 SHA-256 为 `7f976f7e9cb2d87df7230606feb932c3f21ac0e664045a775b600046ff850c54`。本次未改变条款选择、文本、Brush 源或训练例外。macOS 训练树已有 rrfd → rfd，特性组不变。工作区输入从 386 到 388 项，仅 Studio 清单、模块导出、选择器和专项测试有差异。仍限内部核验，所有目标禁止发行。

## 内部再准入（事项 530）

从 `77a791f` 的 174 项工作区输入追到 `1194c25` 的 379 项，保留 103 项，变更 70 项，新增 206 项，删除旧路径下的 full_step/adam.rs。最终输入只再改变 Studio 的 Metal 视口测试。原有 856 包的身份与校验值不变。以下新增包均来自 `bff5f2f` 的 SOG 支持。逐包核对 Cargo.lock、独立 ZIP 校验值、crates.io 归档和解压原文，保留可选条款。完整摘要和路径在 [packages.jsonl](attribution/packages.jsonl)，按摘要查 [texts.jsonl](attribution/texts.jsonl)。

| 包 | SPDX | 归档内归属与材料 |
| --- | --- | --- |
| derive_arbitrary 1.4.2 | MIT OR Apache-2.0 | LICENSE-MIT 含 Manish Goregaokar 2019 版权，另存 LICENSE-APACHE。仅在全局解析中出现 |
| zip 6.0.0 | MIT | LICENSE 含 Mathijs van de Nes 2014 版权 |
| zlib-rs 0.6.10 | Zlib | LICENSE 含 Trifecta Tech Foundation 2024 声明，保留来源和修改标识要求 |
| zopfli 0.8.3 | Apache-2.0 | COPYING 含 Google Inc. 2011 版权，CONTRIBUTORS 保留原 C 实现作者和 Rust 移植署名 |

已锁定的 image-webp 0.2.4（MIT OR Apache-2.0）进入默认构建。核对 image-rs/image-webp 提交 `08b57d473c90148dd4b37a075df365afc3dfcc2b` 对应归档内的 LICENSE-MIT、LICENSE-APACHE 和清单。IO 用于 SOG 的无损 WebP，不扩展姿态工具调用、下载、数据或发布权限。

本地合成验证的 full_step.rs 与三项夹具沿用原范围。#137 在 `48c9be0` 共享 Adam 与 tests.rs 的故障注入函数，修订版 `18b912f` 通过独审。#162 在 `1a70ced` 共享 RGB 损失和 synthetic.rs 的尺寸、配置与解包。#176 在 `49ea591` 共享模型和种子并提取 refinement.rs 的 trace，原入口仍用第 1 步。三项均经实现验收、独审及合入，无新增第三方源码或上游授权。

## P1-E2-S2 后台加载补录（#112）

相对 #111 仍锁定 856 包。application 直接使用 Tokio 1.54.1、Rayon 1.12.0，gpu 直接使用 bytemuck 1.25.2。对照独立导出的归属清单，仅 application、gpu、studio 的清单与边，以及 rayon、rayon-core、crossbeam-deque 的目标记录变化。后三包均为 MIT OR Apache-2.0。原文、义务、来源和权重决定未变。三平台默认 metadata / normal+build / 含 dev 分别为 macOS 658 / 511 / 511、Linux 667 / 532 / 532、Windows 642 / 510 / 510。本机内部组合仍为 698 / 563 / 563。

## P1-E2-S1 PLY 解析补录（#111）

相对 #110，锁内仍为 856 包。默认新增解析 brush-serde、brush-serde-macros、brush-async 和 serde-ply（Apache-2.0），以及 async-fn-stream、tokio-stream（MIT）。pollster 改为适配层普通依赖。更新两份本地清单及其依赖边、12 个外部包的目标记录和 Brush 归属、变更说明。三平台默认 metadata / normal+build / 含 dev 分别为 macOS 658 / 508 / 508、Linux 667 / 529 / 529、Windows 642 / 507 / 507。本机内部组合为 698 / 563 / 563。独立导出复核未改许可原文、义务、来源、权重决定和上游代码。

## P0-E4-S2 重放补录（#105）

对照 #100，macOS 上 pensieve-brush 新增 pensieve-application 本地测试依赖，供私有合成重放测试调用调度器。独立导出复核只有 pensieve-brush 的清单摘要和本地依赖列表变化，外部包、许可和目标特性不变。含权重构建限[事项 173 本机合成验证](build-admission.md)。

## P0-E2-S3 原生纹理补录（#98）

对照 #97，只变更四个本地包的清单摘要和五条依赖边。viewport 引入 gpu 和锁内 wgpu，ui 引入 viewport，studio 引入 ui。brush 把 viewport 从测试依赖移入正常依赖，并在测试中引入 ui。三平台和内部特性的外部包、特性、许可文本及义务均无变化。

## P0-E2-S2 本机训练补录（#97）

相对 #167 的 811 包，显式特性多解析 10 个 Brush 仓库包和 35 个 registry 包。45 个新增包均逐项核对来源、声明和专属材料。两份本机原缺的 wasm-streams 归档 0.5.0 和 0.6.0 按固定 Brush 锁内 SHA-256 补入 Cargo 缓存，各有 Apache-2.0 与 MIT 文本，仅参与跨目标解析。ball-tree 0.5.2 的归档缺 LICENSE，按 .cargo_vcs_info.json 提交 `483255d896457d0cd9b8520eb088adf1246a9ec1` 补 Grant Slatton 的 MIT 原文，摘要 `05af51db83e03781ada04d47a3a7966b0499e1320e4a19db4552a692fd54cd7a`。材料归入离线输入和去重清单。colmap-reader 是上游 Rust 库，本次未调用外部工具或导入外部数据。lpips 的 Apache-2.0 记录仅覆盖代码，事项 173 的构建例外和权重用途另见 [VGG 台账](vgg-provenance.md)。

## P4-E2-S1 工程索引补录（#167）

以 #121 为基线，新增六份 registry 记录并复核本地 project 清单及 pkg-config 目标变化。rusqlite 0.32.1、libsqlite3-sys 0.30.1 采用 MIT。hashlink 0.9.1、hashbrown 0.14.5、fallible-streaming-iterator 0.1.9、vcpkg 0.2.15 保留 MIT 与 Apache-2.0 可选原文。内部复验按 MIT 保留版权与许可，归档及文本摘要见下方清单。libsqlite3-sys 归档另含 sqlcipher/LICENSE，特性关闭。仅链接主机提供的 SQLite，不打包数据库引擎，系统库及 SDK 发行条件仍需独立核验。

## 离线复核

在根目录用 Python 3.11+、Rust/Cargo 1.100.0、S4 主机及两种受审组合。需要 S2 完整 Cargo 缓存，保留 .crate 归档、解压目录和 Git 检出及其对象。复核不联网，不依赖先前生成的 target 文件。

```sh
python3 -B tools/check_attribution.py
python3 -B tools/test_check_attribution.py
```

现有清单和控制套件均应退出 0。套件逐个移除 846 条外部记录进行覆盖检查，另用独立临时副本验证删改候选文件、依赖字段、目标特性、条款和文本的实际退出码与拒绝原因，并核对核验前后所有候选文件摘要。

发布流水线在任何打包或上传前必须单独执行下列命令并在非零时停止。当前应退出 1，先检查所有材料，再报告 S4 的 bundle=false 和分发依据缺失。该命令不会打包或上传。

```sh
python3 -B tools/check_attribution.py --release
```

核验器不调用导出器，只读候选目录，检查完整文件集合、逐字段内容、原件和字节摘要。两者共享受信的 Cargo、源材料读取和义务规则。可用 --candidate DIR 指向独立副本。缺材料、缓存异常、锁或台账变化、未知包、重复行、未识别条款或任何比对失败都不能放行。不要在核验前自动刷新待核目录。更新时先单独导出到全新目录，再审阅差异，保留前后快照，人工决定是否替换。导出器拒绝已存在的目录。

```sh
set -e
mkdir -p target
review=$(mktemp -d target/attribution.XXXXXX)
python3 -B tools/generate_attribution.py --output "$review/candidate"
python3 -B tools/check_attribution.py --candidate "$review/candidate"
diff -ru docs/attribution "$review/candidate"
```

## 目标和覆盖范围

[架构 §2](architecture.md)列出 Metal、Vulkan 和 DX12，[P5-E4-S3 至 S5](story-points.md)分别计划 macOS、Linux 和 Windows。首发平台、架构及发行许可仍待决定。这里采用 S4 唯一获准主机和两个明确选定的 x86_64 桌面审计样本。后两者只解析，不构建或宣称支持。其他三元组、特性、编译配置、工具链和具体安装内容均未准入。

| Rust 目标 | 依据 | 过滤 metadata | normal + build | 再含 dev |
| --- | --- | ---: | ---: | ---: |
| aarch64-apple-darwin | S4 内部 Metal 主机 | 662 | 516 | 516 |
| aarch64-apple-darwin/internal-training | #97 本机合成验证 | 701 | 566 | 566 |
| x86_64-unknown-linux-gnu | Vulkan 候选 | 672 | 538 | 538 |
| x86_64-pc-windows-msvc | DX12 候选 | 646 | 515 | 515 |

- [packages.jsonl](attribution/packages.jsonl)逐行对应整个 Cargo.lock 和未过滤的 cargo metadata --locked --offline --format-version 1 --features pensieve-brush/internal-training。860 包含 14 本地、756 crates.io、90 Git，合计 3139 条解析依赖边。按名称、版本和原始来源核对，保留 registry 索引与归档 SHA-256、Git URL、选择器和完整提交。本锁中 name@version 唯一，冲突即拒绝，dependencies 以此键回指。manifest 为检出根、归档或本地相对路径并附摘要。
- features 是跨平台解析全集。targets 以三元组为键，metadata 来自同一命令加 --filter-platform。每个目标另跑 cargo tree --workspace --locked --offline --target TRIPLE --edges EDGES --prefix none --format '{p}|{f}'。normal,build 和 normal,build,dev 分别存去重的特性组，同包多种编译组合分开保留。空组 [[]] 表示入树且没有特性，缺键表示不在对应解析中。三个默认目标的含 dev 树并集 592 包。内部特性单独解析，仅将相对 macOS 默认值有变化的目标记录存入 aarch64-apple-darwin/internal-training，缺该键沿用 macOS 记录。其余包仍保留全局解析和许可义务。--all-targets 覆盖 Cargo 构建目标，不能代替跨平台解析。
- 按 S4 四组实际编译记录逐包比较，主机默认 516 包、内部验证 566 包及其特性组相符。过滤 metadata 可能包含实际未启用的传递包和特性。tree 包括主机上的构建依赖和过程宏，不证明每项均链接进安装包。最终须另核实际制品、源码和安装载荷。

## 取证与义务

1. Brush 1.0.0 固定在 [f0c682ccd370c4d1b7fa6ef60c02531587de82d2](https://github.com/ArthurBrussee/brush/tree/f0c682ccd370c4d1b7fa6ef60c02531587de82d2)。[完整 Apache-2.0](attribution/Brush-LICENSE)逐字保留上游 LICENSE 和附录，SHA-256 为 cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30。全树无独立 NOTICE。[归属](attribution/Brush-ATTRIBUTION)由 Pensieve 汇集，保留 README 的致谢、Google 项目免责声明、排序及渲染出处。按 §4 保留适用声明，复核引用实现与第三方权利，不据致谢推断素材授权。
2. [改动标识](attribution/Brush-CHANGES)与[台账](brush-maintenance.toml)一致。逐文件对照 Git，两组合计 14 个 Brush 包共 102 文件无改动。Pensieve 在本仓锁定 wgpu/naga 与 CubeCL 补丁来源、Burn 提交，增加隔离适配和设备共享。将来修改上游文件须逐文件显著标记、更新归属与台账再复验。默认排除 brush-train、lpips，两个组合均排除 lpips-convert。缓存可能含未准权重，禁止打包缓存，样例、训练、转换和分发继续受限。
3. cargo_license 保留原始表达式。唯一无该字段的外部包 cfg_block 0.1.1 在 LICENSE 中有 Trevor Gross 的版权与 Apache-2.0 声明。license 是核对后的标识。terms 及 obligations 指向[条款与义务](attribution/terms.jsonl)，覆盖全部 19 种标识和例外。保留括号、AND 的累计义务、WITH 的例外范围、OR 及旧式斜线的可选关系，尚未替发布者选择分支。通用署名与修改记录是项目审查要求，具体法律条件以原文为准。
4. materials 以归档内路径、Git 根相对路径或固定 URL 关联 [texts.jsonl](attribution/texts.jsonl) 的 sha256。504 份去重文本包括许可、声明、专利、作者、源码头和标准条款。以 text.encode(encoding) 复原原字节，rav1e 的 PATENTS 用 cp1252。#L 标记含端点的行段。authors 仅为 Cargo 作者字段，不能替代版权声明。归档先验锁内 SHA-256，再对照所读文件。Git 核 HEAD、对象、清单、根及包内许可文件，含真实符号链接。保留 Burn NOTICES.md、CubeCL NOTICE.md 等整份原文，逐条适用性待核。
5. 671 个 registry 包有归档内材料。另按 .cargo_vcs_info.json 的干净提交和 repository 补查上游根文件，80 包匹配，其中 78 包仅此途径补到材料。[离线输入](../tools/attribution_sources.jsonl)每行是固定 URL 和 UTF-8 原文，含 53 份上游材料与 [SPDX v3.29.0](https://github.com/spdx/license-list-data/tree/31ba1a50e5397e00a304dbadc76531740e89ee48/text) 的 19 份标准文本，整体摘要固定在工具内。复查可逐 URL 取原始字节比对。仓库级证据、标准模板、单个文件或声明都不能单独证明逐包权利齐全。

## 发布仍缺的证据

- 846 个外部包全部关联条款，839 包另有来源特定材料。assoc 0.1.3、dispatch 0.2.0、genawaiter 和 genawaiter-macro 0.99.1、pack1 1.1.0、simd_helpers 0.1.0、utf8-chars 3.0.7 缺包专属材料。buildid、void、zune-inflate 及两项 winapi 架构包只找到说明或源码头。补核权利人、许可原文、署名和文件级条件后再审。
- 重点复核 buildid 的 MPL 与 constparse.rs 改编许可、objc2 系列 Apple SDK 派生条件、epaint_default_fonts 各字体及保留名、Wayland 嵌套协议、ring 等第三方代码。文件名扫描覆盖常见 LICENSE、COPYING、NOTICE、AUTHORS、版权与专利文件和已识别的例外，不能排除未命名的嵌入内容或其他源码头。需结合实际发行物核对授权、必要声明、修改记录、源码提供和目标许可选择。
- 清单仅覆盖锁定的 Rust 包及所列材料。项目本身的发行条款、系统 SDK、工具、数据与权重、二进制资源及解包结果仍需分别取证。按 P0-E3-S2、S3 与 P5-E4-S1 继续处理，缺证据即阻断。

## UI-P1-A3 双语界面字体回退（#202）

相对基线 `84035030504e0850cd032af5478d3f7b8ba2d23d`，仅在 `pensieve-studio` 直接使用锁内 `skrifa 0.44.0`。来源为 crates.io registry，校验和为 `819ab7d62b1d3e72d9d9dea5650bac30424f9111364bb94928dbf5ecad1baa68`，Cargo 许可声明为 `MIT OR Apache-2.0`，SPDX 选择保持原声明。Studio 关闭默认特性并启用 `std`，完整解析树因既有 `epaint` 传递边还会出现 `autohint_shaping`，没有新增版本或包身份。

归属复核沿用锁内 `skrifa-0.44.0` 的 `LICENSE-APACHE` 与 `LICENSE-MIT` 原件。两份原件已经存在于 `texts.jsonl`，本事项仅更新 `packages.jsonl` 对 Studio 直接边的依赖摘要，没有改写许可原文或新增包。字体仅从受信系统路径读取，不复制进项目或安装包，也不通过网络取得。`pensieve-ui` 和 `pensieve-viewport` 的生产声明守卫拒绝直接边、别名、target、optional 与 build 变体。
