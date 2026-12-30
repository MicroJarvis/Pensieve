# P0-E1-S2 依赖复验

以 [共用验收协议](story-points.md#共用验收协议与本地依据) 和 [架构 §3](architecture.md#3-代码仓库组织) 为准。使用 rustup 的 Rust 1.100.0（含 rustfmt、Clippy）、Edition 2024、Cargo resolver 3 和 Python 3.11+ 标准库。首次在有网络的环境执行 `cargo fetch --locked` 缓存 Git 和 registry 源，审计脚本离线运行。根 `Cargo.lock` 必须随源码提交，日常检查使用 `--locked`。

## 来源及特性

| 依赖 | 固定来源及版本 | 本次选择 |
| --- | --- | --- |
| Brush | ArthurBrussee/brush 1.0.0 @ `f0c682ccd370c4d1b7fa6ef60c02531587de82d2` | 只有 pensieve-brush 直接使用 brush-cube、brush-render、brush-serde，#97 显式内部特性另引入 brush-train、brush-dataset，未启用 metal 或 debug-validation |
| Burn | tracel-ai/burn 0.23.0-pre.2 @ `bb4d9ddd57e5c4905061d8fe3c25d84e9811613b` | Brush 传递开启 std、optim、extension、cubecl、fusion、wgpu、autodiff，burn-wgpu 启用 exclusive-memory-only |
| CubeCL | ArthurBrussee/cubecl 0.12.0-pre.2 @ `303a491e6901907e5310fb84fb67b42d287630fd` | 直接依赖关闭默认特性，开启 wgpu，根补丁替换 tracel-ai/cubecl 的 22 个包 |
| cubek | tracel-ai/cubek 0.4.0-pre.2 @ `906b6a99290a901c70bf4f36e37492cd55b7bcf9` | 直接依赖关闭默认特性，内核特性由 Burn 合并 |
| wgpu、naga | ArthurBrussee/wgpu 30.0.1 @ `de4d137a5303486913156e094ccf68491fe745af` | 根替换 crates.io 的 wgpu、wgpu-core、wgpu-hal、wgpu-types、naga。wgpu 直接关闭默认特性并开启 naga-ir，naga 保留默认 |
| egui、eframe、egui-wgpu | crates.io 0.36.1 | egui 保留默认，eframe 关闭默认并开启 wgpu、wayland、x11，egui-wgpu 直接关闭默认 |
| glam | crates.io 0.33.12 | 默认及 serde |
| zip | crates.io 6.0.0 | pensieve-io 关闭默认特性，仅请求 deflate，解析到 flate2、zlib-rs 和 zopfli |
| image | crates.io 0.25.10 | IO 的 SOG 纹理额外启用 webp，见[图像路径](pose-tools.md#进程内图像路径) |
| rusqlite | crates.io 0.32.1 | 仅 pensieve-project 直接使用，关闭默认特性，经 libsqlite3-sys 0.30.1 链接系统库 |

[工程索引](project-format.md)使用本机 Cargo 预置的六个新增归档及稀疏索引，详情见[署名补录](attribution.md)。本机缓存为 rsproxy.cn 的 crates.io 替代源，逐项按锁内 registry SHA-256 核验。缺缓存即离线失败。libsqlite3-sys 启用 min_sqlite_version_3_14_0、pkg-config、vcpkg，使用本机开发库及链接器。macOS 实测系统 SQLite 3.54.0。禁用 bundled、SQLCipher 和扩展加载，不运行外部数据库命令或自动下载。

Brush 在清单中以 `branch = "main"` 引用 Burn。Cargo 拒绝同一 Git 地址的自补丁，额外的 `rev` 依赖会产生不同的包身份。保留唯一来源，在根 `[workspace.metadata.burn]` 记录完整提交，由锁文件固定全部 Burn 包，脚本逐包核验 URL、版本和实际提交。[#128](full-training-step.md) 仅在适配器内部训练特性中直接使用同一来源的 Burn 张量和 brush-loss。根清单的 Burn 声明限定相同分支、精确版本和关闭默认特性。Cargo 自身不执行 metadata 中的约束。勿删除锁文件重新解析或绕过脚本升级。上游 wgpu、CubeCL 的分支选择器已在根补丁换成锁中完整 rev。

表中直接设置与合并结果分开记录。eframe 等传递依赖可重新启用 wgpu 和 egui-wgpu 默认特性。脚本输出跨目标解析的特性全集，当前主机的实际特性见下方 cargo tree。S1 基线 `96fdb7308d0aff668680ace3d8cf291807f53d82` 只有 14 个本地包。S2 引入 791 个外部包，包含 4 个 Brush 包。未接入 brush-train、lpips 或权重。S2 只验证依赖与类型，不作训练、运行时设备身份、授权或发布结论。

[#97 本机验证](build-admission.md#重放-97)保持 Burn 唯一传递来源，增加与上表相同提交的两个可选 Brush 依赖。仅 macOS arm64 指定组合启用，依赖链含原生必选 lpips。新增包、缓存和许可文本见[署名补录](attribution.md)。编译验证需要独立的目标目录，默认产物及其树不含训练特性。

## Studio 原生选择器（#203）

相对 `8de1ce4`，锁仅新增 Studio → rfd 一条依赖记录。860 个包的名称、版本、来源和校验值不变。跨目标默认解析由 821 包增至 823 包，新增锁内 rfd 0.17.2、pollster 0.4.0。后者仅供 Linux 的 XDG 后端使用，Studio 自用的 pollster 仍为 1.0.1。训练解析仍为 860 包。[归属核对](attribution.md)记录目标差异与许可依据。

- 仅 `apps/studio` 按桌面目标直接精确锁定 rfd，两处声明均关闭默认特性。默认生产树中 macOS 和 Windows 的 rfd 无特性，Linux 仅显式请求 xdg-portal 与 wayland，由此带入 pollster、wayland-backend、wayland-client、wayland-protocols。无 gtk3 或 common-controls-v6。Linux 运行仍依赖可用的会话 D-Bus、libdbus 和桌面 Portal，rfd 的 Zenity 回退也可能不可用。三端特性解析不能证明真机选取可用。
- 默认 UI 和 viewport 的生产闭包均不含 rfd。macOS arm64 内部训练下，UI 经 pensieve-brush、brush-dataset、brush-vfs、rrfd 已可到达 rfd，rrfd 合并开启 default。守卫逐边限制这条既有链及其已有上游路径，检查 normal、build、条件和可选工作区桥接，单独拒收含 dev 在内的跨层选择器直边。viewport 工作区生产直边仍只有 gpu 和 scene。用 `python3 -B tools/test_check_deps.py CargoTests.test_dialog_boundaries` 在临时副本复核禁边。
- 仅在活动的 eframe UI 帧中发起请求。macOS 从活窗口重新取句柄，经 winit 主线程检查后创建 AsyncFileDialog 并调用选择方法，沿用运行中的 NSApplication 和父窗口。等待 future 与回传在工作线程进行。关闭或覆盖撤销结果接收，rfd 没有原生撤窗接口。Windows 和 Linux 可能把后端失败和取消合并为 None，保留不确定提示，可提供粘贴或拖放。选择器只转交 rfd 返回的原始路径，调用方另验扩展名、权限、覆盖确认和文档代次。

## 在干净检出中复验

```sh
git status --porcelain
rustc -Vv
cargo -V
python3 tools/check_deps.py --brush "$HOME/Projects/brush" --output target/deps
cmp target/deps/snapshot-1.jsonl target/deps/snapshot-2.jsonl
python3 -B tools/test_check_deps.py
cargo tree --locked --workspace --edges normal --invert wgpu
cargo tree --locked --workspace --edges normal --invert naga
cargo tree --locked --workspace --format '{p} {f}' > target/deps/features.txt
cargo fmt --all -- --check
cargo check --locked --workspace
cargo check --locked --workspace --all-targets
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
git diff --check 96fdb7308d0aff668680ace3d8cf291807f53d82 HEAD
git status --porcelain
```

- `--brush` 只通过 git show 读取指定提交的两份文件，逐项对照补丁和共 836 个上游外部包，差集必须恰为独立固定的六个 SQLite 相关包及四个 ZIP 相关包。允许上游工作区成员成为 Git 包、分支选择器改为同一提交的 rev。无本地 Brush 时可省略该选项，仍检查独立基线和原四项和 SQLite、ZIP 的十项 registry 校验值。
- 默认及 `--features pensieve-brush/internal-training` 分别两次执行 `cargo metadata --locked --offline --format-version 1`，应分别对应锁内子集及全集，归一化检出路径后逐包比较名称、版本、来源、特性和依赖边。默认 823 包，内部特性 860 包，两组各有一个 wgpu 和一个 naga。默认快照带 default- 前缀。保留原始 JSON 和 JSONL 快照，升级前后分别指定输出目录并比较快照与 features.txt。
- 正常依赖路径从 pensieve-ui 经 eframe、egui-wgpu，以及从 pensieve-brush 经 Brush、Burn、CubeCL 进入同一 wgpu 和 naga。egui 由前两个 UI 包共享。常规编译检查 UI 入口、着色器 IR、Brush 设备与相机类型。shared_types 集成测试编译从 RenderState 到 WgpuSetup 的字段赋值，检查纹理视图和 Module 类型，无需初始化设备。
- 负控在内存副本中注入 rev 缺失、源或校验值漂移、wgpu/naga 重复版本和同版本不同源、跨层改名依赖、断边和特性缺失。在临时工作区验证缺锁和过期锁，并分别向已能编译的 pensieve-core 注入局部 unsafe 块和只含 allow(unsafe_code) 的函数。预期前者被 forbid 拒绝，后者报 E0453。测试命令仅在所有预期拒绝均成立时返回 0。

## UI-P1-A3 字体解析边界（#202）

Studio 唯一新增直接依赖是 `skrifa = 0.44.0`，使用 `default-features = false` 与 `features = ["std"]`。`Cargo.lock` 中已有同源同版本记录，直接边不引入新的外部包或版本漂移。`skrifa` 的完整解析特性可能合并既有 `epaint` 的 `autohint_shaping`，这属于现有 eframe/egui 字体闭包，不是 pensieve-ui 或 pensieve-viewport 的新增边。

`tools/check_deps.py` 逐项核验来源、精确版本、默认特性关闭、`std` 特性和 Studio 归属。负控把 `skrifa` 注入 UI 与 viewport 的普通、别名、target、optional 声明时，Cargo 能解析但守卫必须返回非零。三平台解析只记录 feature tree 和闭包事实，不宣称 Linux 或 Windows 真机字体结果。
