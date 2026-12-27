# P0-E1-S4 验证构建准入

## P2-E3-S3 训练预览（#133）

主线 `5b00990e` 有 164 项输入，加入[训练预览](live-training.md)和无窗回放后为 170 项。沿用锁与双配置依赖树。核对 #132 新增的 application scheduling 测试单元，更新两套 all、test、clippy 摘要。training.rs 引入同设备预览模块，#105 和裁决夹具补全五级调度枚举分支，计时及输入协议不变。更新对应源码指纹，保留原有本机合成验证与分发边界。

## P2-E1-S9 重建检查与交接（#126）

合并 `4bc76c2b` 后，共 162 项构建输入。保留主线的位姿台账、细化夹具及训练会话，沿用 #126 的锁、署名和双配置依赖树。向导仅接收 #125 解析三视图的固定合成文件，禁止个人研究作业进入交接，不增加真实调用、训练或分发权限。

合并 `d7ca7e45` 后，共 153 项构建输入。原生窗口回放在两种主题中分别核对自建 v1 与三表入口的回执。锁和署名保留 #126 的 application 与 #128 的 brush 依赖，更新锁、输入及双配置依赖树摘要。编译单元清单和本机合成验证范围不变。

合并主线 `85dddb62` 后，共 148 项构建输入。保留 #127 的 engine 普通依赖和 #126 的 sha2、serde_json，按合并后的清单更新双配置依赖树、输入和 application 署名摘要。

相对 `f14076c9`，向导采用不透明主题背景和分列相机标注，原生回放检查两种主题的根视口文字对比及图 7 标注边界。143 项构建输入中仅三份 Rust 文件变化。

相对 `4369330f`，测试加入跨实例身份、绘制几何和原生 Studio 窗口回放。构建输入从 142 项增至 143 项，仅更新 inputs_sha256。依赖、编译单元和许可边界不变。

相对 `d7f99dc62d474fec7479633180b14e4e65e9754a`，137 个构建输入增加至 142 个。Studio、UI、viewport、application 接入[夹具检查和单次交接](reconstruction-handoff.md)。application 直接使用已锁定的 sha2 和测试用 serde_json。更新锁、输入、两种配置的普通与含 dev 的树及 application 署名记录。未增加外部包、编译单元、前端或训练授权。事项 173 仅限既定本机合成验证。

## P2-E1-S8 本机研究控制（#125）

2026-12-27 合并 #129 后以主线 151 项为基准，保留 #125 的监督与取消模块，新增重建和 IO 两个 LoopMap 模块，共 155 项。复用公共数据视图作本机读取，更新 inputs_sha256。保留主线锁、依赖和细化夹具指纹，沿用本分支位姿台账，不增加训练或分发授权。

R2 在首轮 138 项上新增私有管道取消控制 owner.rs，修改执行器 tests.rs 加入真实父进程中断与进程组回收测试，共 139 项。只更新构建输入摘要。独立专项验证五视图质量门限和候选写入，未扩大事项 265 或 173 的准入范围。

相对 `9b79aec93d18bea9e22a3e46b32ce5cd95e14c75`，137 项增至 138 项。复核应用任务入口、进程控制、内嵌离线校验、隔离夹具与测试，IO 共享数据校验及重建前端、准入和台账。更新 inputs_sha256 及 pose_tools_sha256。锁、依赖图、编译单元、默认构建的权重排除与事项 173 内部合成限定不变。事项 265 的[个人离线研究](loopmap.md)单独授权，禁止将其输入或输出用于训练、打包、发布或再分发。

## P2-E2-S3 增密拓扑事件（#129）

相对 `d7ca7e45285257dd25a6fb00484c60bfef01e4cd`，[逐行回放](refinement-topology.md)新增 engine 事件、Brush 原生细化与两组测试。工作区输入由 147 项增至 151 项。更新步骤入口与共享测试摘要，新增细化适配器和专项测试两项指纹。固定 synthetic-128 的输入公式、样本白名单、上游、清单、锁、依赖树、编译单元和许可范围不变。未开放新的数据入口。

## P2-E2-S2 完整训练步（#128）

相对 `85dddb62463f81c0593ebac16be224915ce83275`，[完整训练步](full-training-step.md)新增主机训练契约、内部适配器和自建 synthetic-128。默认普通树不变，含 dev 的两棵树增加适配器到 image、tempfile 和 reconstruction 的测试边。内部两棵树增加适配器到既有 brush-loss 和 Burn 的可选边。锁只改变 pensieve-brush 的五条边，无新增外部包。保留事项 173 和 265 限制，无权重加载及分发授权。

## P2-E2-S1 有界数据加载（#127）

相对 `9b79aec93d18bea9e22a3e46b32ce5cd95e14c75`，构建输入从 137 增至 141 项。新增应用层划分与预取、应用测试、IO 视图解码、Brush 主机批次适配，另更新三个模块入口。只更新 inputs_sha256。工作区清单、锁、编译单元、训练端口和许可范围保持不变。[专项复验](bounded-data-loading.md) 仅用本地生成的合成数据，未改变事项 173 和 265 的限制。

复审基线 `182976df066e0c215e0819c6c72684a594386b0f`。新增 engine 主机加载契约，输入从 141 项增至 142 项。application 对本地 engine 的 macOS 测试依赖改为普通依赖。双配置普通树各新增这一条边，含 dev 的树中这一条边相应移位。[署名记录](attribution/packages.jsonl) 仅更新 application 的清单摘要。锁、外部依赖、编译单元、训练入口和许可范围不变。

## P2-E1-S5 已有重建导入（#122）

相对 `f94a86b9f7f064d2fd66a7d1124b110331c6a6aa`，135 个构建输入增加至 137 个。新增 IO 三表读取与截断测试，修改 IO 模块声明和内部解码可见性、重建双向引用校验、诊断和测试。只更新 inputs_sha256。工作区依赖、锁、编译单元、位姿工具台账和训练限制保持不变。[专项复验](colmap-import.md)使用独立的本地探针与自建数据，未启用外部格式授权或工具调用。

## P1-E3-S4 无头查看（#117）

复审相对 `dfb5e26b36c62e0f4600ed262086fb858afb2d49`，135 个构建输入中仅 `apps/cli/src/main.rs` 的相机错误消息变化。更新 inputs_sha256。锁文件、依赖树、编译单元和训练限制不变。

相对 `ff588065fa067232d574ab3ebfc69a7f6bf3499d`，工作区输入从 134 增至 135 项。CLI 新增 application 和 serde_json，application 将已锁定的 image、pollster、wgpu 和 pensieve-brush 用于默认服务。更新锁、输入、两种构建的普通树和含 dev 的树，以及[归属清单](attribution/packages.jsonl)中两个本地包的记录。外部依赖、编译单元摘要、训练样本和许可范围不变。[专项和回归](headless-viewer.md)覆盖同场景同相机对照、错误路径和事项 173 本机合成限制。

## P1-E3-S3 场景树与属性联动（#116）

相对 `6fc41df44759bd4e2e6eab1e21c033d84c53799b`，工作区输入从 132 增至 134 项，新增 UI 面板与 Studio Metal 场景回放。锁文件、默认及内部两种构建的普通树与含 dev 的树仅增加 pensieve-ui → pensieve-application 本地依赖。[归属清单](attribution/packages.jsonl) 仅更新 UI 的直接依赖与清单摘要。外部包、解析特性、编译单元、上游源码、样本和许可边界不变。[复验命令](scene-inspector.md) 涵盖默认及事项 173 本机合成验证。

## P1-E3-S2 自由视角导航（#115）

相对 `cb4ac62ac29682944cca2f76717991a4cd6b1b02`，macOS Studio 直接使用 eframe 已锁定的 winit 0.30.13 接收原生重复按键标记。工作区输入由 131 项增至 132 项。仅增加 Studio → winit 依赖边，禁用其默认特性，显式核验版本、来源、校验和与 Apache-2.0 声明。核对锁、工作区输入、双构建普通树与含 dev 的树及[归属清单](attribution/packages.jsonl)中 Studio 的清单摘要和直接依赖。外部包、解析特性、编译单元、许可总表、训练与分发限制均未改变。macOS 原生入口使用 create_native，仍由同一个 Studio 工厂独占 Existing 和渲染器校验。

首版与第二版相对 `0c76ca1951ef1657111ad8fb208fbbaec003c894`，工作区输入从 127 项增至 131 项。相对首版 `f2002eb6b21e5cc2c3bf5de0388e184a728ae74f`，本次修改 UI 和 Studio 输入及测试，新增一份双 DPI 合成图回放，输入从 130 项增至 131 项。变更限视口、UI、Studio、Brush 适配器和合成测试。只更新 inputs_sha256，锁、清单、两种构建的依赖树与编译单元、上游源码和样本策略保持不变。见[操作、限制和复验命令](free-camera.md)。

## P1-E3-S1 单模型视口（#114）

相对 `45a4f3ca0583f941e1160d573ed0b903f8cfb223`，更新工作区输入、锁摘要、默认和内部的普通树及含 dev 的树。[归属清单](attribution/packages.jsonl)仅变更 application 和 Studio 两项本地清单摘要及它们对 viewport 的直接依赖。外部包、特性、编译单元、Brush 修订、训练样本和许可边界保持原样。默认禁止 brush-train、lpips 及已知权重。含权重路径仅限事项 173 本机合成验证，`lpips_loss_weight=0.0`，禁止加载权重、外发、打包、安装和再分发。[复验命令与证据](single-model-viewport.md)区分仅默认构建的视口诊断、独立负控和显式双构建回归。

## P1-E2-S2 后台加载与取消（#112）

基线 `d27c600a3c8f2e0caf9950ef899805d3c1839bd2`。复核[后台加载协议](architecture.md#p1-e2-s2-后台加载与取消112)、锁、工作区、两组普通与含 dev 的树、[归属](attribution.md)和实际编译单元。默认 check、all、test、clippy 分别为 616、635、634、635。新增单元仅来自 rayon、rayon-core 和 crossbeam-deque。内部四组摘要不变。默认禁止 brush-train、lpips 和已知权重。internal-training 仅限事项 173 本机合成验证，`lpips_loss_weight=0.0`，禁止加载权重、外发、打包、安装及再分发。

在下述主机、Rust 工具链和离线缓存下运行。需要 macOS 窗口会话和 Metal。脚本从自身路径定位根目录和锁定的 Brush 检出，支持无 Git、无旧 target 的源码副本。两组日志分别位于 `target/ply/default` 和 `target/ply/internal-training`。省略 `--full` 保留准入、隔离、#111 和 #112 专项测试。

```sh
python3 -B tools/recheck_ply.py --full
python3 -B tools/recheck_ply.py --full --internal-training
git diff --check d27c600a3c8f2e0caf9950ef899805d3c1839bd2
```

最后一条仅用于 Git 工作树。[窗口探针](../apps/studio/tests/metal/loading.rs) 走 Studio 原生装配和加载入口，用本机合成文件、egui 输入注入和真实窗口尺寸请求。限速每 100 ms 读一块。慢读期间至少观察 8 个字节进度，记录主线程查询耗时、循环间隔、尺寸变化、Esc 取消及 R 重开。遮挡状态另记，不据此判断屏幕呈现性能。[阶段测试](../crates/pensieve-application/src/loading/tests.rs) 覆盖真实文件截断、坏尾行、在途提交后注入故障、队列满、取消与提交竞态、重复 ID、两种超额和同路径重开。[Metal 读回](../crates/pensieve-gpu/src/assets/metal.rs) 用独立暂存核对两批三段的设备字节。

## P1-E2-S1 PLY 解析（#111）

相对 `7e628fdaa6d776a1e772bbb889da866c29d09ed8`，复核 [PLY 契约](architecture.md#p1-e2-s1-ply-资产111)、[自建参考输入及负控](../crates/pensieve-brush/src/ply/tests.rs) 和场景重导入。更新工作区输入、锁、两组普通及含 dev 的树、默认单元和[归属](attribution.md)。默认 check、all、test、clippy 依次为 611、630、629、630 单元。内部四组单元摘要未变。默认仍禁入 brush-train、lpips 及已知权重。内部构建仅限事项 173 本机合成验证，`lpips_loss_weight=0.0`，不加载权重，禁止外发、打包、安装和再分发。参考文件在测试内按公式生成，无外部样例，不进入训练。

复验使用下方固定主机、工具链及离线缓存。脚本从自身路径定位工作区，从锁定的 Cargo 元数据定位 Brush。普通源码副本可直接运行，无需原工作树、Git 工作区或历史 target。两组分别写入 `target/ply/default` 和 `target/ply/internal-training`。省略 `--full` 仅执行准入、隔离和专项对照。完整模式另执行七组检查的全部正负控、全工作区全目标检查、测试、Clippy、文档测试和格式检查。

```sh
python3 -B tools/recheck_ply.py --full
python3 -B tools/recheck_ply.py --full --internal-training
git diff --check 7e628fdaa6d776a1e772bbb889da866c29d09ed8
```

最后一条只用于 Git 工作树。每种编码都用同一份原始文件直接调用 Brush，独立对照点数、所有通道及系数、XYZ、WXYZ、对数尺度、logit、位图与点号。负控覆盖缺列、属性类型、非有限数、截断、跨批次坏行、异常尾部和原子提交。

## P1-E1-S4 稳定点身份（#110）

基线 `39d920c4166f813093b7ce1711116facf9ca645b`。复核[稳定点身份](architecture.md#p1-e1-s4-稳定点身份110)、引擎行操作、双位图和[逐 ID 对照](../crates/pensieve-scene/src/points/tests.rs)。更新工作区输入与锁摘要。两种构建各自的普通树和含 dev 的树仅新增 scene → engine 本地依赖，同步[署名记录](attribution/packages.jsonl)。外部包、特性、编译单元、训练源码和样本不变。默认构建禁入 brush-train、lpips 和已知权重。内部特性仅限事项 173 的本机合成验证，`lpips_loss_weight=0.0`，禁止外发、打包、安装与再分发。

按下方两组准入和隔离流程通过后，可在对应配置复验。固定种子 110，逐轮核对全部存活 ID、参数位模式、两张位图和尾位，并验证退役、错误版本、跨资产与溢出拒绝。

```sh
cargo test --workspace --offline --locked --target aarch64-apple-darwin \
  --lib -- points::tests gaussians::tests masks::tests splats::tests --nocapture
cargo test --workspace --offline --locked --target aarch64-apple-darwin \
  --target-dir target/internal-training --features pensieve-brush/internal-training \
  --lib -- points::tests gaussians::tests masks::tests splats::tests --nocapture
```

## P1-E1-S3 连续布局与编辑侧表（#109）

基线 `425d0202672ca7d1803701f780cf83018e789d1f`。复核 engine、brush、scene 的[参数与位图契约](architecture.md#p1-e1-s3-连续参数与位图109)、三个模块入口和自建测试，更新工作区输入摘要。锁、依赖、两种构建的树与单元、#97 训练源码和全部既有样本保持不变。事项 173 的本机合成范围不变，LPIPS 禁用，含权重构建禁止外发、打包、安装与再分发。

按下方准入和隔离步骤通过后，可在对应配置重放专项测试。主机端用独立列参考和布尔数组检查每次编辑。macOS 测试在独立进程将合成参数交给真实 `Splats::from_raw`，逐位核对三块张量，并在 Metal 调用 `read_quat_unorm` 验证四个分量。仅在已有 `SHADER_INT64` 的内部构建额外核对 Burn 切片访问器。测试只读写合成数据，不执行训练步骤。

```sh
cargo test --workspace --offline --locked --target aarch64-apple-darwin \
  --lib -- splats::tests masks::tests gaussians::tests --nocapture
cargo test --workspace --offline --locked --target aarch64-apple-darwin \
  --target-dir target/internal-training --features pensieve-brush/internal-training \
  --lib -- splats::tests masks::tests gaussians::tests --nocapture
```

## P0-E4-S3 Studio 实机裁决（#106）

基线 `0e183cb114b3aa93b685287abf4d74c9717b7816`。沿用事项 173 的本机合成许可边界及 [#105](yield-scheduling.md) 数据。`synthetic-97` 的 32² 梯度目标与相机移入 training/synthetic.rs，`synthetic-105` 的模型、训练及轨迹移入 benchmarks/million.rs。两者逐文件锁定，原 #97 对外引擎仍只接受一步。锁文件与[署名清单](attribution/packages.jsonl)只多一条本地测试对已锁定 objc2-foundation 0.3.2 的依赖，读取 NSProcessInfo 单调时间。两棵带 dev 的树都只多这条边。外部包、特性、普通树、默认单元及内部 check 单元未变。内部 all、test、clippy 各多一个私有 verdict 测试单元，分别为 693、692、693。核对方法见[复验记录](p0-verdict.md)。

仅在显式 internal-training、Apple Silicon Metal 调试测试中运行同一百万点合成输入。静态轮固定规模，另用同一输入做一次增密诊断。程序均令 lpips_loss_weight=0.0。准入分别确认 pensieve_brush 与 verdict 两个测试程序确实含完整 BPK，默认构建仍禁入训练器、lpips 和已知权重。未取得权重权利或新用途许可，禁止加载、转换、对外打包、安装和再分发。Swift 仅是本机系统框架的窗口录像工具，只接收本次测试进程的画面。

## P0-E4-S2 百万点重放（#105）

基线 `b6c4976ae176c9b064b73b328f1866534cad344e`。事项 173 的本机合成验证在 #105 使用固定 `synthetic-105`，复用 #97 项目内生成的 32×32 目标与相机，新增本地生成的百万点 SH3、种子 105 和多步训练。仅 macOS arm64 的 Metal 调试测试进程可显式重放。见[输入、步骤、限制与重放命令](yield-scheduling.md)。原 `synthetic-97` 引擎只允许一步的限制保留。两者均禁用 LPIPS，禁止加载权重、外部输入、外发、打包、安装及再分发含权重构建。

[清单](build-admission.toml)单列重放源码摘要。核对工作区输入、锁文件、[本地测试依赖](attribution.md)、两组含 dev 的树与 [VGG 本机例外](vgg-provenance.toml)。外部依赖、非 dev 树、编译单元和既有样本摘要均未改变。下方各节保留其阶段记录。

## P0-E2-S5 零拷贝证据（#100）

基线 `c10eb3fe7187a0b192d64308267a9a71a57fc0b7`。复核 Brush 测试日志、两项测试入口、benchmarks 捕获与 tests/rendering 删改套件，更新输入摘要。锁、特性、依赖、编译单元、训练源码和固定样本沿用 #99。按[复核协议](zero-copy.md)隔离默认色卡和事项 173 明确允许的本机合成训练。含权重程序禁止外发、打包、安装与再分发。

## P0-E2-S4 双缓冲（#99）

基线 `6beabca8bc52aca0d15a326ba83b535b5fd3b3b1`。复核 gpu 队列提交、viewport 两槽状态和实机测试、Brush 预览编码与训练输出、UI 注册及采样、合成测试与[重放协议](double-buffer.md)。更新工作区输入和 training.rs 摘要。#97 固定样本、相机、种子、模型、训练步数及禁用 LPIPS 的配置保持不变。只按事项 173 本机合成验证。锁、依赖边、树和编译单元摘要沿用 #98。含权重构建禁止外发、打包、安装和再分发。

## P0-E2-S3 原生纹理显示（#98）

基线 `1b8511e38c0a954679a556386ac6486340ed71ae`。复核[显示路径、诊断样本与实际中转对照](direct-texture.md)、[本地新增依赖边](attribution.md)、工作区输入、锁、两组树和四组编译单元。两组包数及编译单元摘要沿用 #97。training.rs 更新渲染接口及输出，固定训练样本、种子、训练配置和授权范围沿用事项 173。默认构建允许本机检查自建色卡，内部训练构建仍只用 synthetic-97。下方 #97 旧版的逐帧图像缓冲现在仅由测试在显示采集前生成参考。模型传输核验另查 LLDB 命中总数和六帧完成顺序。

## P0-E2-S2 本机合成训练验证（#97）

2026-12-25，基线 `2e326cf2f6739684918229882ba87bf6885819a4`。本节与 [validation 表](build-admission.toml)记录事项 173（e3241、e3262）及 [#97 群主确认](https://github.com/MicroJarvis/Pensieve/issues/97#issuecomment-8051222362)的唯一例外。下文各节保留原阶段判断。**仅本机 Apple Silicon macOS、Metal、显式特性、固定合成样本和隔离的开发构建可执行一步训练。** 内部裁定允许编译并在该验证中使用含 BPK 的程序。权重本身的[上游使用依据](vgg-provenance.md)仍未核实，禁止加载 LPIPS、转换、外部样本、真实位姿工具调用、外发、安装与再分发。不得提交或复制含载荷的产物。

| 构建 | 输入与约束 | macOS 两树各自包数 | check / all / test / clippy 单元 |
| --- | --- | ---: | --- |
| 默认 | 沿用 #167，训练不可用，无 LPIPS 载荷 | 500 | 603 / 622 / 621 / 622 |
| `pensieve-brush/internal-training` | 仅 `synthetic-97`，原生 brush-train 强依赖 lpips | 563 | 673 / 692 / 691 / 692 |

默认两树和四组编译单元摘要与 #167 一致。锁和[署名](attribution.md)覆盖两组并集。默认编译物须通过[完整载荷与片段扫描](payload-isolation.md)。内部特性使用独立 `target/internal-training`，验收测试程序须能检出完整 29,435,648 B 作为阳性对照。全特性构建也会启用训练，超出默认验证范围。Cargo 特性用于编译选择，不能代替准入脚本或对产物的访问控制。

### 重放 #97

先按下方离线重放及 E3 文档执行默认检查。使用 Rust 1.100.0、Python 3.11+，已校验的 Cargo 缓存及固定 Brush Git 对象。在工作区根执行，任一失败即停。两种用途输出原始编译日志与快照至 `target/admission` 和 `target/admission-training`。载荷扫描仅记录身份、命中位置和结论。

```sh
set -e
python3 -B tools/check_isolation.py --purpose internal
python3 -B tools/check_admission.py --purpose internal-training --sample synthetic-97
python3 -B tools/check_isolation.py --purpose internal-training --sample synthetic-97 --contains-weights
cargo test --workspace --locked --offline --target aarch64-apple-darwin \
  --target-dir target/internal-training --features pensieve-brush/internal-training \
  --lib training::probe::native_training -- --exact --nocapture
```

[样本与训练](../crates/pensieve-brush/src/training.rs)由本项目直接构造，源文件 SHA-256 固定在 validation 表。四个 SH0 高斯、单位旋转、对数尺度 −1.9、透明度 logit 0.5、32×32 目标像素为 (8x, 8y, 64, 255)，中心针孔相机双向视场角各 1 rad。训练种子 97，关闭背景与均值噪声、SSIM 和 LPIPS。每次挂接只接受一个指定样本和一个训练步。检查训练前渲染、未知样本、重复训练、错误修订和错误尺寸的拒绝结果。

[Metal 探针](../crates/pensieve-brush/src/training/probe.rs)独立测试进程复用 #96 的 Existing 设备，保持真实 eframe 渲染器存活。仅此特性请求适配器报告的计算限额和受支持的子组、时间戳、浮点及整数能力。投影核已实测需 12 个存储绑定，默认 8 个不足。核查仅一次设备请求、各阶段同一组对象及 CubeCL 服务。检查 loss 有限且大于零、4 个可见点、56 项 FP32 参数有限且至少一个 SH 系数变化超过 1e-6。固定 revision 1 重绘六帧，每帧重新分派并完成提交。取实际栅格输入的三项 CubeCL 分配 ID 和 wgpu Buffer、偏移、长度，首次观察三项，逐帧集合增量为零且逐项相同。这些标识用于核对常驻身份。模型写入和创建次数另按下方协议测量。

仅在测试中回读一步前后参数、首帧 4096 个 FP32 分量及首帧像素和对 SH 的梯度 L1 范数。要求像素有限且在 [0, 1.0001] 内，红通道极差大于 0.1，alpha 大于 0.01 的像素数在 1–1023 之间，梯度范数有限且大于零。后续帧仅观察分配与执行信息。上游仍有光栅计数回读。输出驻留 GPU 缓冲，仅保留最新帧，尚未进行 S3 的同纹理写入、注册或 S5 零拷贝验收。

### 复核模型写入和创建（事项 192）

先完成上述隔离门禁，复用其核验的同一内部测试程序。以下命令仅适用本机 arm64、固定 Rust 和 wgpu、未优化调试构建与 Apple LLDB 2103。将 `shasum` 输出的 SHA-256 与隔离门禁的 `full BPK` 阳性记录核对。一致后才运行后续命令。测试子进程标志只用于让 LLDB 直接观察这个独立进程。

```sh
set -e
out=target/admission-training
probe=$(python3 -c 'import json, pathlib, sys
p, = [pathlib.Path(m["executable"]).resolve() for m in map(json.loads, open(sys.argv[1]))
      if m.get("target", {}).get("name") == "pensieve_brush" and m.get("executable")]
assert p.is_relative_to(pathlib.Path("target/internal-training").resolve())
print(p)' "$out/cargo-test.jsonl")
shasum -a 256 "$probe"
PENSIEVE_NATIVE_TRAINING_CHILD=1 lldb -b -x -s tools/model_transfers.lldb -- "$probe" \
  --exact training::probe::native_training --nocapture > "$out/transfers.log" 2>&1
python3 -B tools/check_model_transfers.py "$out/transfers.log" > "$out/transfers.jsonl"
```

[LLDB 脚本](../tools/model_transfers.lldb)在 wgpu-core Global 函数入口读取目标，按固定版本 RawId 的低 32 位索引和高 32 位代号解码。直接写取 x2、x3、x5。暂存写取验证时的 x2、x3、x4，与提交的 x2、x3 逐笔配对，只计提交。缓冲拷贝取 x4、x5、x6、x7，单独计数。创建入口总数与 wgpu 成功创建日志核对，按返回的 BufferId 归属到模型所在物理缓冲。写入按目标 BufferId 和字节区间相交计次，只累计相交字节。常驻缓冲没有 MAP_WRITE。此法针对本路径的队列写入和显式缓冲拷贝，不测着色器内部写入、驱动分配、总线流量或全部 CubeCL 子分配。

[检查器](../tools/check_model_transfers.py)输出逐阶段增量。阶段 0 回溯初始化至训练结束，按最终三片地址统计历史命中，不能据此还原初始化全部张量的上传量。阶段 1–6 各覆盖一次实际重绘直至等待完成，模型上传、新建和拷贝均须为零，其他目标另列。阶段 7、8 分别直接和经暂存区原地重传三片相同参数，每次 224 B。阶段 9 在新临时缓冲写同样的 224 B，阶段 10 从它拷回三片，阶段 11 仅在首片偏移 4 处重传 4 B。阶段 12 结束采集。任一断点、配对、对照或日志校验失败均不能采信零增长。常规 cargo test 单独通过只说明样本及对照执行成功。

## P4-E2-S1 工程版本与索引（#167）

相对 #121 `32dfe8c23333aae6405fa26d5515646c80605de8`，复核[目录协议与夹具](project-format.md)、六个[新增依赖](attribution.md)、工作区输入、锁、许可、两棵树与四组单元。aarch64-apple-darwin 两树各 500 包，check、all、test、clippy 分别为 603、622、621、622 单元。新增六包及主机上的 pkg-config，libsqlite3-sys 含构建脚本。仅允许内部合成工程和本包测试进程核验。无外部工具、权重、自动下载、随包或发行授权。

## P2-E1-S4 外部任务生命周期（#121）

相对 #119 `0b49e93fe199f27b80298db696d37764601a3074`，复核[任务边界与夹具](external-jobs.md)、工作区输入、锁、两棵树及四组单元。application 增加 reconstruction、tempfile、Unix 下的 rustix 和仅测试用的 image，reconstruction 用 sha2 固定 #120 原始台账。全部沿用锁内版本，805 包不变。三目标解析树均新增 sha2、digest、block-buffer，crypto-common 0.1.7 增加 std。署名清单复核这四条特性记录和两条本地记录。

指定目标 aarch64-apple-darwin 共 493 包，check、all、test、clippy 分别为 595、614、613、614 单元。仅内部运行自建进程夹具及已审合成输入，四个真实工具及手动路径均无调用许可。下载、外发及随包仍关闭。

## P2-E1-S2 内部媒体预处理（#119）

相对 #120 `6364338a88e6a77afdbd5aa0262fb3524d9ced79`，复核 [IO 与重建代码及夹具](media.md)、[解码台账](pose-tools.md)、输入、锁和两棵树。IO 引用 reconstruction、scene、image、serde，测试另用 viewport、glam、serde_json 和 tempfile。reconstruction 直用 glam。仅新增九条本地发起的边，更新两条本地署名记录。外部包、特性集合、四组编译单元摘要和 #118 受审导入范围不变。授权限进程内自建静帧与 Mask 的编解码和方向处理，外部执行、下载与分发仍关闭。

## P2-E1-S3 位姿与解码授权（#120）

相对 #118 `51b4bbd7d1b916097984e1259732d426380c2395`，复核 reconstruction 的入口、准入模块、内嵌台账、文件校验和测试共五份输入。更新 inputs_sha256，另以 pose_tools_sha256 固定[核验范围与证据](pose-tools.md)。未修改锁、依赖、特性、两棵树、编译单元或署名包。仅内部复验 #118 自建多相机 JSON、空白 PNG 及其拒绝对照。外部工具、模型、权重、下载与发行均未获准。

预检在运行 Cargo 或创建临时包之前核对四类动作、锁内库与 E3 材料，署名、权重溯源、隔离三项沿用同一入口。先运行 `python3 -B tools/check_pose_tools.py` 和 `python3 -B tools/test_check_pose_tools.py`，再按下文及 E3 文档复验。

## P2-E1-S1 统一重建契约（#118）

相对 `544e80089320def98fe1cf0f9136fe2092960df8`，复核根清单、scene 与 reconstruction 清单、源码及[自建夹具](reconstruction.md)。锁文件只增加六条本地发起的边。scene 使用 serde，reconstruction 使用 scene、serde、serde_json、image 和仅限测试的 tempfile。重新核对两棵树和四组编译单元，主机 image 增加 jpeg，serde_json 增加 float_roundtrip。前者核对原图尺寸，后者保持 f64 精确往返。外部包版本、来源、代码许可清单、Brush 边界和准入用途不变。

署名清单同步两份本地记录及九份依赖记录。Linux 和 Windows 的解析树纳入 TIFF 与 JPEG 路径，两者仍只解析。内部夹具只使用自建 JSON 和运行时生成的临时 PNG。没有执行外部位姿工具、训练、加载模型权重或授予发布许可。

## P1-E2-S3 相机数学（#113）

从 `37810804a023aef1d56eb8d471614be884305782` 追加 Metal FP32 中间量范围与次正规数归零检查。复核 pensieve-brush 的相机转换和测试两份输入，新增自建二次幂边界样本。仅更新工作区输入摘要，锁文件、依赖、编译单元、署名及准入范围不变。

从 `0a95dd3773fd83e09cbb2cabc7db9e26c653f83b` 追加外参精度检查、裁剪面舍入修复、4 个自建离轴点及回归断言。复核 scene、viewport、brush 的 6 份变更输入。仅更新工作区输入摘要，锁文件、依赖、编译单元、署名及准入范围不变。

相对 `ea80f20c20fc118a0c30c9db3cd82521b50c64bc`，viewport 引用 scene 和锁内 glam，brush 引用 scene，测试另引用 viewport。复核两个清单、源码、[自建相机数值与误差协议](camera.md)、锁和两棵树，更新输入摘要与两个本地包的署名记录。外部包、特性、四组编译单元摘要和准入用途不变。仅内部检查，未引入上游训练器、权重或外部样例。

## P1-E1-S2 资产与实例（#108）

相对 `a05857ea63b0fca0f70b6badf07c021e867b57c0`，锁文件增加 `pensieve-gpu → pensieve-scene` 和 `pensieve-scene → glam`。macOS 的 gpu 单测显式启用锁内 wgpu 的 metal 特性，工作区已合并该特性。复核两个清单、源码、测试、锁与两棵树，同步两个本地包的署名记录。外部包、四组编译单元和准入范围不变。

在 macOS 运行 `cargo test --locked --offline -p pensieve-gpu shared_parameters_on_metal -- --nocapture`。使用自建的 14 个 FP32 数值及测试用着色器，不读模型或权重。单场景 20 个实例和双场景各 10 个实例均只创建一个 56 B 参数缓冲。每次诊断回读另计临时 56 B，比较后立即归还。无回读的退出对照单独核对总创建次数。

每个在管 Project 对应一个 SceneId。实例和训练记录按 AssetId 持有引用，隐藏保留引用，图外快照和资产元数据不占用 GPU。上传和后续使用均由同一队列提交，每次完成回调持有同一受管分配。最后引用移除时若仍有待完成工作，禁止重用该 ID。设备轮询或等待后调用 `Gpu::collect_assets` 回收已完成项。测试日志中的零超时等待只有返回 Timeout 时才表明采样时 GPU 尚未完成。回调计数记录尚未收到的完成确认。

## P1-E1-S1 项目对象图（#107）

相对 `9a0d6ca7b9c3b18f4f7f12e869cf0f264497a33a`，两棵树和锁文件只新增本地依赖 `pensieve-scene → pensieve-core`。工作区输入变化限两个库的 ID、对象图、测试和 scene 清单。同步 scene 的署名记录。四组编译单元、外部包、特性及准入范围不变。

运行 `cargo test --locked --offline -p pensieve-scene` 复核自建内存场景和编译期反例。训练任务只记录数据集与资产的关联，相机路径只记录节点顺序。没有训练、外部数据集或权重输入。

## P0-E4-S1 受管分配验证（#104）

二审修复从 8d0d217f32b7cce204b40b88622e6ef015e282ed 追加。移除接受裸缓冲的公开入口，预览着色器原样迁入适配器。macOS 测试新增一条指向已锁定 log 0.4.34 的边，用于记录 wgpu-core 的创建和提交事件。更新工作区输入、锁、含 dev 的树和 pensieve-brush 署名记录，普通依赖树及四组编译单元不变。

相对 fdf14588f40fe2cce1d9569b51794a8878b2182b，gpu 使用锁内 pollster 收取原生 wgpu 错误作用域结果。pensieve-brush 仅在 macOS 测试中使用锁内 pollster 和 objc2-metal 0.3.2 等待设备、读取 Metal 计数。三条边均指向已有包。复核工作区输入、锁和两棵树的差异，同步两个本地包的署名清单。外部包、解析特性、四组编译单元摘要和准入范围不变。

[分配基准](allocation-ledger.md)复用工作区测试程序。输入仅为自建整数与按固定尺寸清零的缓冲区。未引入训练器、模型、权重或外部样例。以下各节保留历史口径。

## P0-E3-S3 无权重验证（#103）

[用途矩阵与离线复验](payload-isolation.md)增加同一组默认 check 单元的内部 dev 链接和临时解包核验。工作区输入摘要只因 pensieve-brush 能力查询及测试更新。锁、树、单元、样例与排除项不变。训练、外发和安装包仍被阻断。以下为先前阶段记录。

## P0-E2-S1 同设备复验（#96）

基线 `98348f1ca9eaafbdb4cfd7e13f5455bccd4eb443`。以下检查仍限内部工作区，沿用 S4 的主机、工具链和默认特性。未增加获准样例，`mock-11` 仍仅用于替换测试。Studio 的设备自检直接对整数常量 11 求平方，精确预期为 121。它不读样本文件，不加载权重，不训练模型。未放行发布或分发。

相对下文 S4 历史记录，锁文件只变动两个本地包的边。Studio 引用 eframe 和三个项目库，用 pollster 等待设备创建，测试另用 log。适配器引用 gpu，并通过 serde_json 解码 Brush 未重导出的 Burn 类型标签。三项 registry 库已在原锁与许可清单中。gpu 显式请求原已合并的 wgsl。外部编译单元和特性不变，新增单元均来自 Studio 库、二进制和 Metal 测试。清单只更新锁、工作区输入、两棵树及四组编译摘要。指定目标 check、all、test、clippy 四组分别为 592/666、611/685、610/1096、611/685（单元/文件）。

先执行下文离线重放。在 macOS 上，普通 `cargo test` 自动执行四种替换回归。无窗口测试用 eframe 的测试 Frame，使用真实 Metal、egui-wgpu Renderer、Studio 及其绘制回调。其他平台跳过 Metal 测试。在有图形会话的 Mac 上，从已扫描的 test 产物分进程运行下列 `run_native` 实机检查，保留标准错误和退出码。

```sh
set -e
python3 -B tools/check_admission.py --purpose internal --sample mock-11
probe=$(python3 -c 'import json
p, = [m["executable"] for m in map(json.loads, open("target/admission/cargo-test.jsonl")) if m.get("target", {}).get("name") == "metal" and m.get("executable")]
print(p)')
for mode in positive device queue foreign-device foreign-queue all; do
  PENSIEVE_METAL="$mode" "$probe" > "target/metal-$mode.log" 2>&1
done
```

1. 正控只允许一次设备请求。核对 `trusted request`、`eframe RenderState Existing`、登记、导入、计算、预览和 UI 日志的 binding 及三个对象标签。CubeCL 导入 Existing，核对服务与 Burn 张量。整数核计算后只回读 4 字节验值，预览直接绑定同一分配，等到画完才释放借用。egui 使用同一 3×5 RGBA8 预览视图，等待实际绘制通道的完成回调。
2. 在 wgpu-core 原始日志中分别追踪 dispatch、draw、用户纹理绑定和 draw_indexed 后的成功提交序号。若窗口持续 Occluded，仍检查原生 Painter 的 prepare，再在同一 Renderer 上用绑定中的句柄向离屏附件实绘，记录 `present=false`。检查交换链呈现需让窗口可见并确认没有走离屏路径。
3. `device`、`queue` 在原适配器上申请第二对，`foreign-device`、`foreign-queue` 在另一 Metal Instance 申请第一对，断言后者的局部 ID 与原组相等。每次单换一个借用，分别在普通调用、二层回调待处理、回调内跨设备轮询后重入三种情况下验证。实际 Renderer::update_buffers 先用合法组准备 uniform，去掉 mesh，只保留 Studio 生成的 Completion。断言拒绝字段和合法组恢复。测试用候选 Device 的 Wait(None) 读取锁定版 wgpu-core 的 `last_successful_submission_index`，登记前后、prepare 后均须为 0。只在原组设置测试回调，因为在新候选队列注册完成回调本身就会提交零缓冲初始化。
4. `all` 和 macOS 默认回归还要在慢完成回调未释放、另一线程持续轮询时完成 2000 次合法克隆验证和等量错配拒绝。常规文档测试验证无法改写设备或队列字段。

### 归属与信任边界

锁定版 wgpu 的 `wgpu/src/backend/wgpu_core.rs` 第 750–753 行中，Adapter、Device、Queue 只按实例内 ID 判等。项目在 `pensieve_gpu::Source` 内创建 Instance 与 Adapter，`open` 将同一次请求返回的 Device 与 Queue 连同来源封入私有分配。公开的 Handles 只能整组克隆。登记器只接收该凭证，验证使用 `Arc::ptr_eq`，合法副本重复登记返回 `AlreadyRegistered`，其他绑定返回 `DifferentBinding`。借用检查只接受该分配中两个固定字段的引用。单独克隆出的裸包装不携带凭证。日志哈希只用于定位。

Studio 只公开 `run()`。私有启动函数在调用 eframe 前覆盖 WgpuSetup 为整组 Existing，在 eframe 的创建闭包内取回 Renderer 并登记同一个凭证，再供 Burn/CubeCL 导入。RenderState 字段比较仅作诊断，不从可修改的状态反推凭证。无公开的裸句柄、RenderState 或自定义创建闭包导入入口。

原生 egui-wgpu Painter 内部另持有 RenderState 的副本。创建闭包将已有凭证放入该 Renderer 的私有回调资源。启动帧的私有 PinPainter 只记录这个封闭 Painter 持有的两个包装字段位置，不创建 GPU 凭证。后续 Completion::prepare 先验证 Renderer 凭证，再要求两处借用同时来自该 Painter 或同时来自不可变绑定。位置只在同一 Renderer 生命周期内比较，不解引用地址。该方案依赖锁定版 Painter 私有字段在运行期间固定且不被替换，移动会拒绝，升级需复测。启动作业、Renderer 和应用构造器均不对外开放。身份判断不安装队列回调、不轮询、不等待 GPU，不依赖投递线程或完成顺序。绘制完成回调和提交等待只用于资源生命周期与验收。

## S4 原始记录（#95）

2026-12-25 按[共用验收协议](story-points.md#共用验收协议与本地依据)核对 #95，基线为 Pensieve `3c570706a36bb0c31dec68f6d0f801e6133261ba`。本次沿用 S2 锁和 S3 骨架。**仅放行下表内部检查及项目内直接构造的整数夹具。真实训练、外部样例、权重加载和随包分发均暂停。** [结构化清单](build-admission.toml)中的 false 表示本次无准入决定，不判断权利人是否永久禁止。项目内部测试任务与代码许可提供本次依据，未取得额外书面许可。独立审核按提交另记。

## 可运行范围

Rust/Cargo 1.100.0，macOS 27.3，主机与目标 `aarch64-apple-darwin`。仅整个 workspace 的开发/测试配置，沿用清单默认特性，无额外 feature、编译参数、数据路径或 URL。以下为明确指定目标时的实测。每组 490 个包（名称与版本），四个 Brush 库的实际特性均为空。

| 组合 | 依赖边 | 编译单元 / 输出文件 | 内部用途 |
| --- | --- | ---: | --- |
| check | normal、build | 591 / 665 | 仅编译检查 |
| check --all-targets | 加 dev | 608 / 682 | 含工作区测试目标 |
| test --no-run 后 test | 加 dev | 606 / 1091 | 先查含 17 个测试可执行文件的产物，再跑 7 项测试和文档测试 |
| clippy --all-targets -- -D warnings | 加 dev | 608 / 682 | 严格静态检查 |

本机另复验省略 `--target` 的 S2/S3 命令。原生 test 构建为 590 单元 / 1059 文件，其余计数同表。原生与指定目标的单元去重后相同，四组另扫均未检出原载荷。复验准入请固定表中目标。跨平台 metadata 的特性并集不代表本机编译。例如 CubeCL 此处启用 wgpu、stdlib、tile、exclusive-memory-only 等，未启用 cpu、cuda、hip。Burn 启用 autodiff、burn-optim、cubecl、extension、fusion、ir、optim、std、wgpu。wgpu 自身启用 metal，Brush 未启用 metal 或 debug-validation。

## 代码与数据分别取证

[依赖锁源表](dependencies.md#来源及特性)列出各项精确版本和提交。根 Cargo.lock 共 811 包，14 个本地包均继承 unsafe_code forbid。审计把 797 个外部包的名称、版本、来源和 Cargo 许可声明逐包写入 licenses.jsonl。无 SPDX 字段的 cfg_block 0.1.1 以其 LICENSE 内的 Apache-2.0 声明及文件摘要核对。下面的使用范围只适用于上表，所有项均不放行随包分发。

| 对象与来源 | 内部依据与边界 | 随包前缺项 |
| --- | --- | --- |
| ArthurBrussee/brush 1.0.0 @ `f0c682ccd370c4d1b7fa6ef60c02531587de82d2` | 根 LICENSE、Cargo.toml:33 及四个包各自的 license.workspace，Apache-2.0 §2。仅编译和接口测试，逐文件比对四包 48 个文件 | §4 许可副本、适用归属、修改标识与 NOTICE 审核。该提交未见独立 NOTICE |
| tracel-ai/burn、ArthurBrussee/cubecl、tracel-ai/cubek | 各自 Cargo 声明及根 LICENSE-MIT、LICENSE-APACHE，MIT 或 Apache-2.0，限计算栈编译与类型验证 | 按选用条款保留声明、许可并复核各传递包 |
| ArthurBrussee/wgpu 的 wgpu、naga | Cargo 声明及根 LICENSE.MIT、LICENSE.APACHE，MIT 或 Apache-2.0，限图形与着色器类型验证 | 同上，含补丁和目标特有依赖 |
| crates.io 的 glam、egui、eframe、egui-wgpu | 锁校验值及各包 Cargo 声明均对照 S2，MIT 或 Apache-2.0，限数学与 UI 桥接测试。glam 另附双许可文本 | UI 包需补齐适用文本，epaint_default_fonts 还列 OFL-1.1 与 Ubuntu-font-1.0，禁止按单一代码许可概括 |

### 分清两条路径

逐项许可、候选来源、缺口和权重拒绝测试见 [P0-E3-S2 权重溯源](vgg-provenance.md)。

- Pensieve 的 crates/pensieve-brush/Cargo.toml 和 Cargo.lock:5382、666–726 中，唯一入口 pensieve-brush 直连 brush-cube 和 brush-render。后者再到 brush-cube、brush-scan、brush-sort，sort 又到 scan 和 cube，scan 到 cube。四包代码、两棵树、编译记录均无 brush-train、lpips、lpips-convert。Cargo 缓存包含上游整仓及权重，不能据缓存目录判断链接内容，也不得打包该目录。
- 下列路径相对上述 Brush 提交。其**自身** Cargo.lock:1419、5987 及 crates/brush-train/Cargo.toml:16 显示普通非可选依赖 lpips。crates/brush-train/src/config.rs:104–105 默认 0.0，crates/brush-train/src/train.rs:183 只在正值时调用 load_vgg_lpips。crates/lpips/src/lib.rs:154 用 `include_bytes!("../burn_mapped.bpk")` 编译期纳入数据。把损失设为零或关默认特性均不能作为剔除证据。
- crates/lpips/burn_mapped.bpk 实测 **29,435,648 字节**，SHA-256 `ff80f1f56a24c6021d1e82b9957f92ee9a28d1b2fef4198e8ad1eedfbb93c252`。crates/lpips/src/lib.rs:116、129 分别定义 VGG blocks 与 LPIPS heads。crates/lpips-convert/src/main.rs:21–28 指向 `./lpips_vgg_remapped.pth`、CastF16 和 `./burn_mapped.bpk`。该提交未见输入文件，无法重建来源链。两类参数各自的原件、版本、授权与转换权限均待核。Apache-2.0 代码声明无法单独证明其使用、派生或再分发许可。只读比对摘要与检查载荷，禁止转换、加载或训练。

### 样例范围

| 输入 | 来源、依据与决定 |
| --- | --- |
| mock-11 | S3 [substitution.rs](../crates/pensieve-brush/tests/substitution.rs) 内直接构造 TrainingSample(11)、3×5 请求和模拟设备 7，无图片、模型或第三方数据。仅本项目替换测试，检查修订 11/22、帧 26/37 和过期请求。其余用例只涉及类型、路径字符串、取消和错误。真实后端仍返回 Unavailable |
| Brush 合成参考 | crates/brush-bench-test/test_cases 下 README.md、generate_reference.py:80–90 说明 gSplat 参考与 tiny/basic/mix 三例种子 14/3/6。未核实三个 safetensors 对应生成记录和使用范围，全部拒绝 |
| Brush 公开测试文件 | crates/lpips/src/lib.rs:171–172 引用 apple.png、pear.png。apps/brush-c/tests/integration.rs:46、133 引用 test_dataset 的 init.ply、train/r_0.png、transforms.json。引用关系未提供独立数据权利证据，均拒绝 |
| 公开演示 | Brush CHANGELOG.md:265、267 分列 garden.ply 参考场景与 mushroom_centered.ply 拍摄描述。未见获准版本、文件指纹、验证或再分发授权。均未下载，拒绝使用 |

工作区 tests/datasets 只有占位文件。没有获准的训练小样本。外部、用户指定、本机已有或新增合成样例一律先暂停，须登记来源、指纹、生成输入、权利原件、验证和再分发范围、日期及审核决定再复验。P0-E2-S2 需另获无未准权重依赖的计算路径与合规样例，回归基础训练。优先使用上游支持的裁切方案，去权重维护补丁超出[三类范围](upstream.md)，须另行裁决。无依据时维持阻塞。

## 离线重放

使用已缓存的 S2 依赖、完整 Brush Git 检出缓存和 Python 3.11+。在干净工作树执行，任一步失败立即停。不得读取上轮成功输出替代本轮退出码。

```sh
set -e
rustc -vV
cargo -V
brush="$HOME/Projects/brush"
rev=f0c682ccd370c4d1b7fa6ef60c02531587de82d2
git -C "$brush" ls-tree -rl "$rev" -- crates/lpips crates/brush-bench-test/test_cases apps/brush-c/tests/data
git -C "$brush" show "${rev}:crates/lpips/burn_mapped.bpk" | shasum -a 256
git -C "$brush" grep -nE 'lpips|include_bytes!|CastF16' "$rev" -- crates/brush-train/Cargo.toml crates/brush-train/src/train.rs crates/lpips/src/lib.rs crates/lpips-convert/src/main.rs
python3 -B tools/check_deps.py --brush "$HOME/Projects/brush" --output target/deps
cmp target/deps/snapshot-1.jsonl target/deps/snapshot-2.jsonl
python3 -B tools/test_check_deps.py
python3 -B tools/check_upstream.py
python3 -B tools/test_check_upstream.py
python3 -B tools/check_admission.py --purpose internal --sample mock-11
python3 -B tools/test_check_admission.py
cargo test --workspace --locked --offline --target aarch64-apple-darwin
cargo fmt --all -- --check
git diff --check 3c570706a36bb0c31dec68f6d0f801e6133261ba HEAD
```

- 正控和控制套件应退出 0。准入脚本固定 --locked --offline --workspace 和目标，实际执行表中四组编译，test 仅到 --no-run。另按 [S3 复验](upstream.md#离线复验)执行原生门禁。未知用途、样例或证据缺失均拒绝。可单独以 `--purpose bundle` 或 `--sample garden.ply` 验证退出 1。控制套件还在临时副本注入缺失依据、额外样例和三个禁用包，并检查别名、目标漂移、缺失制品。原载荷阳性检查直接只读扫描现有缓存原件。另用合成标记验证带前后缀的非对齐匹配，临时样本随测试删除。
- target/admission 保存 inputs 和 brush 的逐文件 SHA-256、licenses、两份 tree、原始 cargo JSONL 与 units 快照。清单锁定根清单、工具链、apps、crates、tests、benchmarks 和本地 .cargo 输入（忽略 .DS_Store）。tree 仅替换工作树绝对路径为 $ROOT。units 逐条取 Cargo 实际包名、版本、目标类型与名称、测试标志及排序后的特性，保留重复编译单元。JSONL 按行内容对应的元组排序，使用 Python 标准 json.dumps 和 LF。变更后先对照旧快照和依据再评审摘要，禁止自动采纳新值。
- 以受信的工具链、Cargo 配置、缓存和未改动的复验环境为前提。扫描 Cargo 报告的文件全段，包括资源区，检查完整连续原载荷。无法由此排除压缩、重编码、拆分或未知权重。未生成安装包。逐目标发布义务、二进制与安装包解包复核留给 P0-E3，任何含未准依赖或载荷的组合仍暂停。
