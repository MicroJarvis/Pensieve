# C16.01 · FT8 正式候选清单

2026-12-18，事项 64/65，常规 1 SP。核对拆分计划 `3e5398a82339e99d71966e38bc32f0e2242412b4`
第 134 行、[任务队列](../../TASKS.md)、[FT0 v1](ft0-quality-gate.md) 和
[完整协议](default-medium-diagnostic-20261207.md)。本次锁定两端启动身份。
C16 分组、3,000 步独立预检及 T07 整程各自待验收。

## 程序与源码

测量工作树 `ROOT=/Users/tfjiang/Projects/rust-spirula/.worktrees/c16-01-candidate`，
分支 `sukie91/c16-01-candidate`。下文 `A=$ROOT/artifacts/c16-01` 为首轮归档，
`B=$ROOT/artifacts/c16-01-r2` 为首次返修归档。
[构建凭据](c16-01/build.txt)含工具指纹、源码树、依赖清单及日志摘要。

| 程序 | 源码提交、树 | 实际启动文件、SHA-256 |
| --- | --- | --- |
| Rust 0.1.0 | `4ac93a3f289d3230dcde94f99ae922abbbc37a0d`，`53c538e7f95119770b48c4d28d8a29261ebdac68` | `$ROOT/target/release/spirula`，`8fa1b2fcc67ac2fd09e69d61ed61e33312ef1be5b0d9533a92633da15d94b3cf` |
| C++ 2026.10.16 (9a24f09) | `9a24f09927944a795e7ba1bd8243a625bf419479`，`f051b7b06f0447c26b823a73591024b94fe43a88` | `$A/release/spirula`，`80b95e3c70d7482bb1fd9e373cccad6a96c28e22eed813c2c57412e990d469bc` |

两棵源码构建前均干净，Rust 的 `target` 与 CMake 输出目录均从空开始。Rust 的
`spirula.d` 共 227 条依赖路径均在本树。C++ 从固定本地 checkout 独立克隆，保留原上游 URL。
R 对实际构建源码核过 1,837 个文件共 41,743,985 B。241 条编译记录中，240 条来自该源码，
另一条来自本次 1,115 份 SPIR-V 的 `spirv_tool embed` 输出（构建日志第 1196 个动作）。
两端归档副本 `$A/bin/{rust,cpp}/spirula` 均逐字节对照实际启动路径。FT0 原生产
`a9e37b19bcede86cc3ec2b412023f0dfa57577ac3f24f1ac3acb8312e70a0d4c`
是三轮质量基线的历史标识，本轮按 TASKS 的 12 月 12 日规则登记两端实测 Release。

首轮候选 `afafddbdfd80355c2522a1e85af0cd4563fcdb42` 是返修父版。
从实测 C15 源核 `git diff --exit-code 4ac93a3f289d3230dcde94f99ae922abbbc37a0d HEAD -- Cargo.toml Cargo.lock crates fixtures tools/xtask`
及 `git rev-parse HEAD:crates` 的 `1f48f23bdea2147c7f1347d382276fd5afb9256a`。
本机 `$B/delivery.md` 记录最终提交、树、空 target 复建与推送回读，`$B/identity.log`
核对两端工具、构建参数和归档副本。首轮 417 项含指向 Git 文件的相对路径，
`$B/integrity.sh` 仅将这些路径映射到 `$B/parent` 中的父版快照。
任何构建、有效策略或输入变更从 C16.01 重验。

### 构建复验

Apple M5 Max 64 GiB，macOS 27.3 (26C62)，Rust Metal，参考 Vulkan 经静态 MoltenVK 1.4.2。
从干净候选根执行。构建进程环境只传 HOME、PATH、LC_ALL、RUSTUP_TOOLCHAIN、CARGO_TARGET_DIR。
复验固定程序可直接使用归档副本并比对两个摘要。异址重建需另记实际摘要，清单严格匹配本次二进制。

```bash
A="$PWD/artifacts/c16-01"
export CARGO_TARGET_DIR="$PWD/target"
export RUSTUP_TOOLCHAIN=1.99.0-aarch64-apple-darwin
export LC_ALL=C
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
mkdir -p "$A"
git clone --no-hardlinks "$HOME/Projects/spirula-reference-t01-9a24f099" "$A/cpp"
git -C "$A/cpp" remote set-url origin https://github.com/harry7557558/spirula-studio.git
SDK="$HOME/Projects/spirula-studio/build"
NINJA="$HOME/.cache/uv/archive-v0/DCu61NGd9iH_db9JKU9Wk/bin/ninja"
cmake -S "$A/cpp" -B "$A/release" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF -DSS_BUILD_SFM=OFF -DSS_BUILD_SAM=OFF \
  -DSS_FONT_CJK=none -DSS_MOLTENVK_DIR="$SDK/MoltenVK-1.4.2-macos" \
  -DSS_SLANGC="$SDK/slang-2026.12.1-macos-aarch64/bin/slangc" \
  -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DOpenMP_ROOT=/opt/homebrew/opt/libomp
cmake --build "$A/release" --target spirula --verbose -j 14
cargo build --locked --release -p spirula-cli --bin spirula
shasum -a 256 "$A/release/spirula" "$CARGO_TARGET_DIR/release/spirula"
export SPIRULA_REFERENCE_REPO="$A/cpp"
cargo run -p spirula-xtask -- baseline --repo "$A/cpp" --json
```

## Truck 与划分

旧 `2026-11-01/source/manifest.json` 已缺失。FT0 v1 记载的原 JSON 摘要为
`231b309f7e981788b5f3d526bf559f8b6c4d3f201bfecad0a5d1027bf259c5d4`。
沿用 [C07 恢复来源](c07-resident-refinement.md) 和 C15 第十一轮保留输入。
独立期望取自以下三份早于本候选的记录，原路径与校验回执归档于 `$A/trust`。

- 主仓 `artifacts/ft8-formal-medium-20261122.lIHLov` 有原 manifest 校验成功记录和逐文件表。
- 主仓 `artifacts/ft8-default-medium-protocol-20261208` 的绝对路径表摘要为
  `ad286e1ef9f0bfdd39ecc69005f53e8a66939006e566a9744a3a4c93fbf95fa4`。仅剥去旧数据根前缀。
- T07 工作树 `artifacts/t07-ft8-release/{ft0-input-manifest,input-split}.sha256`
  分别固定原 JSON 和预检目录的逐文件及留出名称摘要，manifest 差异日志为空。

三者按相对路径逐字节相同，独立于本次实测副本。三份历史表指向同一数据源，
原 JSON 字节、元数据和各表的完整生成链仍缺失，存在共同来源错误的可能。
[逐文件表](../../tools/c16-01/truck.sha256)
SHA-256 为 `5992f35724777d9bde5bb64bad092a5d8625db7b5036f228b103b254803f63c8`。
原件与隔离副本分别校验 255/255，详情见 `$A/logs/verify-input.log`。
251 张 JPEG 均用原字节，979×546。COLMAP 相机 1957×1091，加载按 JPEG 尺寸拟合。
另核 `sparse/0` 内 cameras.bin、images.bin、points3D.bin、project.ini。

[帧表](../../tools/c16-01/frames.tsv)按 train 后 eval 排列，列依次为组、全局零基索引、
COLMAP image_id、camera_id、basename、宽、高。参考 `ColmapParser.cpp:795`
按路径排序，`DatasetCommon.cpp:207` 按零基索引余 0 留出。固定 images.bin 共 251 条，
image_id 等于索引加一，camera_id 均为 1。核对每组顺序、首尾、互斥与全集，见下表。
名称摘要按 UTF-8 每行一个 basename，含末尾 LF。联合帧表摘要为
`67ab81e93bd0f5e9b78ef0f6175276b2d258b842a960fed7159c4369940ab4f6`。

| 组 | 数量、首尾 ID | 名称 SHA-256 | TSV 行 SHA-256 |
| --- | --- | --- | --- |
| train | 219，2 至 251 | `f1154380cd6154621fea546422fe30e93b08d68c3c82acc7fd1568ba307804fc` | `e95277fb4e5fc379ea19a3edf3dd67cc6333b111242dd845c37ebd6b583fe800` |
| eval | 32，1 至 249，间隔 8 | `bede9218fd3291b7fedf622429bbb8fd0324d6868866c897ef4b1bd14c4a631e` | `ca0b5578f8ca45a49436d6a74e95936102a639cf78ee56ff6245b416889ea739` |

逐个十进制 image_id 含末尾 LF 的 SHA-256 分别为训练
`8b1259c334fe58df2306efed7c304eb3b59ad9f9071184f5d2d71c48c616ce81` 和留出
`ea547414e175c76cb1ae5c5d0cd9f29da3f07276f0bfe1a8d054f0e54ef1d1dd`。
返修时复查 C15 输入和本树 Truck，各 187,282,181 B、255/255，逐行复核 251 条唯一 ID、
组内顺序、互斥和全集。两表与独审按源数据独算的 `inputs/computed.{sha256,tsv}` 一致。

## 正式入口与配置

`TrainerCore.cpp:556,604,663` 以训练时域计算学习率、正则与增长边界，
`EngineTrainStep.cpp:344` 消费逐步背景种子。正式命令保留全时域，
以独立新目录 `RUN` 为输出前缀。以下两条仅列启动参数，当前子项用下文限于启动的复验命令。

```bash
SPIRULA_TRUCK_DATASET="$A/truck"
FT8_CONFIG="$RUN/config.json"
env -i HOME="$HOME" PATH=/usr/bin:/bin LC_ALL=C "$CARGO_TARGET_DIR/release/spirula" train \
  --dataset "$SPIRULA_TRUCK_DATASET" --config "$FT8_CONFIG" --steps 30000 --seed 42 \
  --eval-mode interval --eval-interval 8 --memory-budget-mib 4096
env -i HOME="$HOME" PATH=/usr/bin:/bin LC_ALL=C "$A/release/spirula" train 3dgs \
  --data "$SPIRULA_TRUCK_DATASET" --num-iterations 30000 --max-steps 30000 --steps-per-save 2000 \
  --eval-mode interval --eval-interval 8 --disable-viewer true --output-dir-prefix "$RUN" --output-dir-name cpp
```

两端均以空环境起步，只传以上三项。Rust 主机、设备预算各 4,294,967,296 B。
`SPIRULA_REQUIRE_RENDER_GPU=1` 用于测试门禁。正式 Rust 入口按
`configured_native_train.rs` 直接开真实 GPU。固定 C++ 沿用默认随机源，DataManager 时钟和
DISK 完成顺序见 [FT0](ft0-direct-baseline.md)。本次仅核启动身份。

按 [质量默认值](../../fixtures/oracle/seed-config-step-v1/quality/default.json)
SHA-256 `ef74610b284558b5c1f5a06f7f67edcb9671afb929c1c14722e3d7bc41304147`
逐项核两端各 252 个字段。下表列全部差异，正无穷两项按同一值读取，
原始配置保留写出格式。其余均与 fixture 一致，包括 medium、30000 轮、2000 步保存、
百万上限、SH3、Q1、PPISP、双边网格、噪声 160→1.6、refine_start_iter=500、
refine_every=100、fused 请求和 save_full_checkpoint=false。

| 字段 | Rust | C++ |
| --- | --- | --- |
| output_dir_prefix / name | RUN / rust | RUN / cpp |
| disable_viewer、eval_mode、max_steps | true、interval、30000 | true、interval、30000 |
| data | null，由 CLI 单独传入路径 | Truck 绝对路径 |
| 顶层标记 | schema_version=1，外层 preset=3dgs | preset=3dgs |
| image / splat 的 color_gamut、color_is_linear | Rec.709、false | 各 null |
| exif_orientation、warp_spherical_to_pinhole | none、false，按输入默认值检查 | orient、true |
| apply_loss_for_mask、roi_region | null、null | false、off |

## 复验与失败语义

在本树根目录执行，`A` 沿用上文。新环境先将已核对原件复制为 `$A/truck`。
本机来源是相邻 C15 树的 `artifacts/c15-r11/minimal/inputs/tandt-truck`。
复验另选空闲的新目录名。

```bash
B="$PWD/artifacts/c16-01-r2"
mkdir -p "$B"
export RUSTUP_TOOLCHAIN=1.99.0-aarch64-apple-darwin
bash tools/c16-01/check.sh init "$B/recheck"
bash tools/c16-01/check.sh check "$B/recheck"
bash tools/c16-01/cases.sh
bash tools/c16-01/guard-cases.sh
bash tools/c16-01/probe-cases.sh
bash tools/c16-01/startup.sh "$B/recheck-start"
```

[外部准入](../../tools/c16-01/check.sh)按每行一个参数固定实际路径、环境、输出位置和配置字节。
使用前另核完整 Git SHA。每次受控启动都先执行 init，两端正式子进程各在启动前再执行 check。
单独直接调用通用 CLI 会绕过 FT0 清单。核验与执行分时进行，操作者须从核验开始到退出
独占程序、配置、清单、数据和输出路径，包括指向同一 inode 的其他硬链接名。
两个 GPU 脚本及工作区门禁串行执行。重试使用新的独立 RUN。

[隔离反例](../../tools/c16-01/cases.sh)在新副本注入故障。首次替换把 000002.jpg 写到
000001.jpg 的位置，文件名和总数均保持。缺帧、增帧、同尺寸单字节漂移、元数据和分组错位、
命令邻值、配置、开关与二进制损坏均覆盖。[实测逐例表](c16-01/checks.tsv)中
`$CASES=$A/cases.UIcGtvEY`，每项日志为该目录下的同名 .log。7 个正例退出 0，
57 个反例在启动前退出 2，训练目录均未创建。原件、隔离正例、恢复及再次核验均通过。
返修在 `$B/locked64` 下独立镜像复跑原脚本，`locked64.log` 核对 64 项前四列逐字相同。

[启动复验](../../tools/c16-01/startup.sh)对实际 PID 读取可执行路径。Rust
[只读检查](../../tools/c16-01/probe.rs)链接本轮唯一一组 Release rlib，
复用 CLI 参数解析与 application 正式请求，在 Started 取消，读取有效配置。
再用相同 loader 重开，校对 PreparedDataset 摘要与有序帧表，最后比对正式 CLI 的 Started。
C++ 正常日志只报告数量，单独以原程序内置 `SS_DUMP_CAMERAS` 导出 219 个训练路径，
按全表有序补集复核 32 个留出。该观测在引擎初始化前退出，正式命令独立执行。

[实测日志](c16-01/run.txt)对应 `RUN=$A/accepted`，2026-12-18 22:56:10–22:56:13 +0800。
Rust PID 68271，SetupAdmitted → Started → Cancelled，SIGINT 退出 130，提交 0 步。
prepared_digest 为 `4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`，
与 [FT1](ft1-input-split.md) 一致。此输出目录的 plan_digest 为
`123724251819b935542d092ff7e55df3a2524ec5796487eaa6ec3513c05cfa26`。
更换目录会改变配置及计划摘要，每次均在同一目录内比较两份 Started。
C++ PID 68365，219 台训练相机、136,029 点，在写出配置和创建场景变换文件时主动发 SIGTERM，
退出 143。两端配置逐字段相符，启动复验脚本退出 0。原始记录见
`$A/logs/accepted.log`、`$RUN/{effective.txt,cpp/config.json,probe.jsonl,rust.stdout,cpp.stdout,cameras.json}`。

## 首次返修 · 独审事项 67 e891

### 写前检查与失败重试

父版仅比较路径拼写。隔离卷上 `truck` 与 `TRUCK` 的设备号和 inode 同为
`16777232:141540282`，`init` 与 `startup.sh` 各自在拒绝前写了 5 份文件。
`$B/red.log` 和 `$B/red/{init,startup}*.{paths,sha256}` 记录 255 → 260、重试 2、
移出新增目录后 255 和复查 0。原路径的子目录反例保持 255。

两个入口共用写前检查。先从最近存在的父目录解开物理路径，向上逐级按设备号和 inode
比较输入根。已有 RUN 再沿输入祖先反查。要求父目录已存在、路径为物理绝对路径，
只允许创建单层新 RUN。输入、程序、基准表全部匹配后才 mkdir。
[路径与对象回归](../../tools/c16-01/guard-cases.sh)在 `$B/guards.0mWQ26yj` 验证 98 例，
36 个 0、62 个 2。13 组路径覆盖同目录、上级、原拼写、大小写、深层、缺父目录、
符号链接和点段。两入口各 13 次拒绝后，`logs/*.dirs`、`*.paths`、`*.sha256`
与进入前相同，26 次立即复查均为 0，独立同前缀兄弟目录也通过。
另用私有 PATH 使第五份文件复制失败，退出 2 后保留四份诊断文件。
复查缺表、原地重建均为 2，新目录重试为 0。

### 辅助对象与原生错误

父版只核普通文件。额外空目录 `masks/000002.png` 令外检返回 0，随后探针
`unwrap` 以 101 退出，见 `$B/red/bad-mask/probe.jsonl`。
`auxiliary_admit.rs:494–546,1043–1054` 与固定 `DatasetCommon.cpp:264–282`
按存在性查找。按 `prepared_colmap_masks.rs:228–279` 同时检查训练及留出。
`ColmapParser.cpp:941–950` 查三类对象，外检按 251 个真实名称在
`masks/depths/normals` 探测原名加扩展、主名加扩展和主名加 `_mask/_depth/_normal.png`。
六种扩展拼写按文件系统实际查找。medium 三项 load 均开启，深度监督权重为 0，
法线权重为 0.01，发现路径与启用监督分别判断。FT0 要求三类均无候选对象。
同理拒绝会影响 C++ 自动选取数据集的 `transforms.json` 与触发编辑标记的
`sparse/0/*.orig` 五个指定路径。空父目录及无匹配名称的空目录通过。
命中目录或额外文件时，受控入口在探针之前以 2 拒绝。非普通输入含 FIFO 先按类型拒绝。

[探针回归](../../tools/c16-01/probe-cases.sh)见 `$B/probe.JV8uCw7z`，11 项符合预期。
四个训练及留出掩码目录在单独调用时返回 `SP-INP-003` 和实际对象路径。
全部缺图、缺配置、损坏 JSON 与未知参数分别保留 `SP-IO-001`、`SP-IO-001`、
`SP-FMT-002` 与 `SP-INP-002`。均在 SetupAdmitted 前退出 1。
正常空父目录和恢复后两次零步取消，退出 0，报告与事件逐字节相同。
另测零步取消后报告管道中断，返回 1 和原始 Broken pipe，恢复输出后复查为 0
且内容一致，见 `$B/partial.log`。

首轮附加测试 `$B/probe.U4CCuj8x/missing-image.*` 发现缺单图时原生
`colmap/load.rs:407–424` 跳过该帧，250 帧仍能 Started，重开同一副本也可取得相同摘要。
本次探针将 Started 另与 FT1 的固定摘要比较。缺单图的外检先返回 2，单独调用探针时
先完成零步取消，再以 1 报摘要漂移，报告为空。直接调用通用 CLI 的对照见
`$B/native-final/results.tsv`。缺图、替换训练帧或仅给 project.ini 追加 LF，
外检均为 2，原生 Rust 均可启动，前两项 prepared_digest 改变，最后一项仍与原版相同。
换帧后 C++ 也可写出启动文件。两端退出 130/143 是主动停止。
掩码空目录、零字节掩码文件和 1 MiB 预算的原生 Rust 均在准入事件前退出 1。

### 链接、帧表和异址构建

普通文件硬链接按字节验。隔离图片与配置链接数各为 2，内容相符均返回 0，
经另一硬链接名修改配置后返回 2。输入和 RUN 准备文件的符号链接、悬空 RUN
以及两个训练输出名的悬空链接均返回 2。工具帧表仅在生成 RUN 时使用，
改动该表后旧 RUN 完整快照复查为 0，新 init 在创建目录前返回 2。
恢复工具表后新 init 为 0，改动新 RUN 帧表后复查为 2，恢复为 0。

`$B/lockedx/results.tsv` 复跑独审 39 例，另加硬链接配置被改写及异址 C++，
共 11 个 0、30 个 2。按目录归一后 C++ 编译数据库与原 241 条相同，生成着色器源码一致。
异址新编译的 C++ 为 `0e28515665896121d5d2a076287b170fa8807c0e84b78e342cc8664bfc90dde4`，
Rust 为 `797adcc28789057e3ad0bd5ea8839cb8f8f874c15808f224ca1f2178acc02130`。
二者替换到隔离启动路径后均返回 2。见 `rebuild-cpp.log`、`counter-setup-lockedx.log`
及 `lockedx/logs/{rebuilt-other,fresh-unaligned-cpp}.log`。独审曾定位到
`CrashLog.cpp:239` 的构建时间常量，重链差异及 Rust 异址差异仍未完全归因。

### 返修启动与逐例记录

[实测对照](c16-01/repair.tsv)依次取自上述 guards、lockedx、probe、
native-final 的 results.tsv。每个套件按 case 名索引原始日志。
[零步日志](c16-01/repair-run.txt)对应 2026-12-18 23:56:20–23:56:23 +0800，
`$B/accepted`。Rust PID 37812，主机及设备各 4 GiB，setup_peak_bytes
1,334,712,742 是准入上界。Started 匹配正式命令、准备摘要和分组，取消时 0 提交。
C++ PID 37905，仅生成 config.json 与 scene_transform.json，轮询精度仅能定位到启动文件出现，
日志无已记录训练步。两端各 252 项匹配。另在父环境注入 Q1、GPU appearance、常驻、
fusion、backend 和相机导出覆盖，`$B/injected.log` 核实正式子进程仍以三项环境启动，
有效配置、输入和帧表复验通过，指定的旁路文件未出现。

## 开发门禁

固定参考、真实设备、专属 target 和 Truck 必选。使用上文工具链，依次执行。

```bash
export SPIRULA_FIXTURES="$PWD/fixtures" SPIRULA_REFERENCE_REPO="$A/cpp"
export SPIRULA_TRUCK_DATASET="$A/truck" SPIRULA_REQUIRE_RENDER_GPU=1 RUST_TEST_THREADS=1
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$PWD/target"
cargo run -p spirula-xtask -- baseline --repo "$SPIRULA_REFERENCE_REPO" --json
cargo test -p spirula-cli --test train_configured_native
cargo test -p spirula-render --test p4_f10_gpu_backward
cargo fmt --all -- --check
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run -p spirula-xtask -- verify
cargo run -p spirula-xtask -- docs
git diff --check
```

两专项分别 23/23、7/7。fmt、check、Clippy 退出 0。工作区 1,916 项通过，0 失败，
1 项既有忽略 `configured_refinement_power_holdout_strict_abs_2e5`。verify 9/9，477.7 秒，
含 317 个 fixture、13 项格式检查、9 个 crate、19 条依赖边和同数量工作区复跑。详见
`$A/logs/g-{baseline,cli,render,fmt,check,workspace,clippy,verify,docs}.log`。

返修 R、专项及 G 见 `$B/gates.sh`、`$B/gates/times.tsv`、`$B/gates/*.log`。
23:40:08–23:54:18 串行 850 秒，专项 23/23、7/7。全仓与 verify 内部复跑各
1,916 通过、0 失败、1 既有忽略，verify 9/9，内部 413.0 秒。门禁后新增的
单图缺失检查仅涉及独立探针，按上文重跑离线脚本与实机启动，提交前再核 docs 和差异。

## 架构与限制

现有九个 crate 的责任、公开 API、错误码、训练数据流及依赖边由工作区策略检查覆盖。
只读检查依次经 CLI、application、IO。交付范围为外部清单、校验、反例和证据。
本轮只执行零步身份核验，Started 报告 fused 请求与显式 split 计划。逐步实派发、
回读、资源预算、发布、增长和保存再入由 C16 后续子项核销。后端、随机源和计时端点
的差异只用于诊断。保留 FT0 标准与 C++ 跳过 LPIPS 的限制。

事项 6 按 e851/e861 复判通过原版 C15。保留原八组及四类保守预留，
包括短窗高门槛全死双槽、满容低门槛连续噪声配对、满容大配额纯重定位、
共享追加潜在迁移。原额 21 点拒绝，提额后 21/21 保存。两版严格留出各 114/1536 差
1 ULP、自由轨迹分叉、跨暂停计时与长程覆盖限制继续登记。
