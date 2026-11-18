# FT0：直接 C++ 构建与运行记录

日期：2026-11-17。关联 [FT0 任务](M1-TASKS.md)和
[第一里程碑](first-training-milestone.md)。FT0 随本次独立提交关闭，P5-F02 保持当前。

## 1. 构建身份

独立 worktree 基于 Rust `2dd81fb`，本地证据目录为
`artifacts/ft0-20261117/`，不纳入 Git。参考源码通过本地 clone 放在该目录
的 `source/` 中；未修改原参考仓库，也未使用 observer 或离线转发 binary。

| 项目 | 实际值 |
|---|---|
| C++ commit | `9a24f09927944a795e7ba1bd8243a625bf419479` |
| source tree | `f051b7b06f0447c26b823a73591024b94fe43a88` |
| 源码身份 | 原 checkout 与实际构建 clone 均通过 `spirula-xtask baseline --json`；1837 个 tracked 文件，41743985 字节；构建后 tracked status 干净 |
| C++ version | `2026.10.16 (9a24f09)` |
| C++ binary SHA-256 | `a9e37b19bcede86cc3ec2b412023f0dfa57577ac3f24f1ac3acb8312e70a0d4c` |
| Rust binary SHA-256 | `49720d1ea507b2f082ba7d2ff0ce6631101bca937bd1a451c2aadadee82dcaeb` |
| OS / CPU / GPU | macOS 27.2.1（26B131）；Apple M5 Max，18 CPU / 40 GPU cores，64 GiB 统一内存 |
| 编译器 / CMake | Apple Clang 21.0.0（clang-2100.4.1.1）；CMake 4.3.0 |
| 后端 | 原生 Vulkan，静态 MoltenVK 1.4.2；Slang 2026.12.1 |

构建使用参考项目原生脚本；`SLANGC`、`MOLTENVK`、`NINJA` 指向本机已有工具，
不复制旧对象或 SPIR-V：

```sh
bash build_develop.bash \
  -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF \
  -DSS_BUILD_SFM=OFF -DSS_BUILD_SAM=OFF -DSS_FONT_CJK=none \
  -DSS_MOLTENVK_DIR="$MOLTENVK" -DSS_SLANGC="$SLANGC" \
  -DCMAKE_MAKE_PROGRAM="$NINJA"
```

首次配置因 Ninja 不在 PATH 失败；显式指定已安装 Ninja 后，沙箱内 `sysctl`
受限导致脚本只能单线程构建。停止该次构建后，在沙箱外由同一脚本续编，退出码 0。
全部编译命令保留在 `build-native.log`；配置保留在 `source/build/CMakeCache.txt`。
`cpp-version.log`、`cpp-help.log`、`binaries.sha256`、`source-status.log`、
`source-identity.json` 和 `build-source-identity.json` 保留原始身份结果。

`spirula train --help` 退出码 0。关闭 SFM、SAM、GUI 不改变 3dgs 训练配置；
本构建缺少推理层，因此原程序明确跳过 LPIPS。FT 要求的原生 PSNR/SSIM 仍执行，
不能据此声称已覆盖最终计划中的可达 LPIPS 分支。

## 2. 输入及运行配方

当前输入为已有 `tandt-truck` 镜像，来源 manifest 声明其为 Hugging Face
`alexmkwizu/gaussian_training_datasets` 重打包，而非官方原始归档。
全部 255 个已登记文件（251 张图像及 COLMAP 文件）已重新计算 SHA-256，
与原 manifest 一致；manifest 本身 SHA-256 为
`231b309f7e981788b5f3d526bf559f8b6c4d3f201bfecad0a5d1027bf259c5d4`。
结果保留在 `input-check.json`。

C++ 实际报告 JPEG 为 979×546，而 COLMAP 相机为 1957×1091，按 JPEG 尺寸训练；
interval-8 划分得到 219 train / 32 held-out，初始 136029 个高斯。
官方 `tandt_db.zip` 的 Truck 首张图像独立下载后也是 979×546，SHA-256
`38063d904ed164b1e32193ab9b087b939e0a873767582e52162672f5d25beb56`
与本地相同；全部 255 个文件的未压缩长度及 CRC32 均与官方 ZIP central directory
一致。证据为 `official-first-image-check.json`、
`official-directory-input-check.json` 和下载的原始 ZIP 目录、首个文件条目。
因此不能把该尺寸不一致归因于镜像额外缩图；本轮使用现有文件的原字节，不执行缩图。
上述核验不冒充已下载完整官方归档并逐文件比较其 SHA-256；本地输入身份由重新核验的
255 个 SHA-256 固定。Rust 对元数据尺寸与真实图像尺寸的处理仍需在 FT1 明确。

运行配方如下；`TRUCK` 为输入目录，`EVIDENCE` 为证据目录：

```sh
/usr/bin/time -l source/build/spirula train 3dgs \
  --data "$TRUCK" --eval-mode interval --eval-interval 8 \
  --output-dir-prefix "$EVIDENCE" --output-dir-name cpp-full-1 \
  --disable-viewer true
```

训练数值配置仅覆写共同评估划分。输出目录和 `disable_viewer=true` 为进程管理参数；
后者避免默认网页 viewer 在训练、评估完成后永久等待，不改变训练规则。
三次运行顺序执行，分别使用 `cpp-full-1`、`cpp-full-2`、`cpp-full-3`，各 30000 步；
进程的终态以各自 `.exit` 文件和原始日志为准，启动成功不算完成。

原程序的 `config.json` 保留生效配置，共 252 个键（含 `preset`）。
对照默认 fixture，除输入/输出、viewer 和 eval 覆写外，
`apply_loss_for_mask=null` 在无 mask 数据上解析为 `false`，
`roi_region=null` 解析为 `"off"`，其余训练字段一致。
参考 writer 把两个正无穷字段写为裸 `Infinity`，因此该文件不能直接用严格 JSON
解析器读取；原始文件保留，不重写为另一份“参考配置”。

## 3. 已完成的运行及未完成门禁

| 项目 | 证据及边界 |
|---|---|
| C++ 2 步 smoke | 退出码 0；训练 7.56948 s；136029 个高斯；原生评估 32 帧，avg PSNR 8.87088、avg SSIM 0.330979；仅验证链路，不是质量基线 |
| C++ 保存 | `cpp-smoke/step-000000002.ckpt/{splat.ply,state.tar}`、`config.json`、`scene_transform.json`、`metrics.json`；保持默认 `save_full_checkpoint=false`，不称作完整 optimizer resume |
| C++ 第一次完整运行 | 退出码 0，30000 步；训练 638.967 s，进程 wall time 640.95 s；32 帧 avg PSNR 25.4280、avg SSIM 0.896326、avg L1 0.0347995；终态高斯数 1000000 |
| C++ 完整重复 | 三轮均完成 30000 步并退出 0；全部终态高斯数 1000000，均评估 32 帧；噪声底见下表，FT-AC5 随本次独立提交冻结 |
| Rust 实际入口 | 当前源码 `cargo build --offline -p spirula-cli --bin spirula` 退出码 0；`train-native-owner --dataset "$TRUCK" --steps 30000` 真实设备下退出码 1，尚未开始训练 |
| Rust 准入错误 | `estimated device peak 1076087944 exceeds budget 1073741824`；见 `rust-truck-native.stderr.log`；是预算估计拒绝，不是实测峰值、OOM 或算子数值失败 |
| Rust 共同划分尝试 | 同入口增加 `--eval-mode interval --eval-interval 8`，退出码 2，`unknown train-native-owner flag '--eval-mode'`；见 `rust-shared-split.stderr.log`；不能静默换成仅一个 held-out index |

沙箱内 Rust 首次尝试 `NoAdapter`；已在沙箱外重新运行得到上述真实设备预算错误，
不能把沙箱结果当作目标机器没有 GPU。当前训练未开始，也未产生可与 C++ 配对的
Rust loss/评估结果。FT0.3 的运行拒绝、CLI 不可表达项及差异清单已登记，
不等于 Rust 默认 medium 已具备可运行能力。

首轮模型位于 `cpp-full-1/step-000030000.ckpt/{splat.ply,state.tar}`。
PLY header 为 `binary_little_endian 1.0`、999674 vertices，与训练中的 1000000
个有效槽位不同；固定参考 `src/engine/EngineCheckpoint.cpp:270` 在导出时过滤
NaN/Inf、低 opacity 和 dead scale，不能把 PLY 行数直接当作训练高斯数。
此处尚未用 Rust 读回 PLY，不关闭 FT-AC3。

首轮完整产物和已完成身份/输入/拒绝证据的大小、SHA-256 记录在
`completed-evidence-1.sha256.json`；该 manifest 的 SHA-256 为
`46706bfbd8df355e1cd0442595c246c68c92df909e9f24696fc7f5fe6e78c43d`。
该首轮 manifest 不含当时尚在增长的第二、三轮日志。第一轮与 host verify 有 CPU
负载重叠，耗时仅记录，不作为最终无额外负载的正式性能比较。

三次正常程序的完整重复结果如下，取自各自原始 `metrics.json`：

| 运行 | avg PSNR（dB） | avg SSIM | avg L1 | 训练时间（s） |
|---|---|---|---|---|
| 1 | 25.4280 | 0.896326 | 0.0347995 | 638.967 |
| 2 | 25.4228 | 0.895900 | 0.0347231 | 650.015 |
| 3 | 25.3344 | 0.896009 | 0.0353122 | 659.983 |
| 算术平均 | 25.395067 | 0.896078 | 0.0349449 | 649.655 |
| 最大值−最小值 | 0.0936 | 0.000426 | 0.0005891 | 21.016 |

这三次不声称同 seed 配对，随机控制限制仍按第 4 节登记。所有完整运行的原始日志、
退出码、生效配置、指标、变换和最终模型/state 产物均已写入
`completed-three-runs.sha256.json`；该 manifest 的 SHA-256 为
`69883b2ec6ef79540b8705a4d6d3b1c63bfa87fd5138fe4d9ebcfc88268bcfc1`。
FT0.5 的完整重复已完成，FT0.6 门禁随本次独立提交冻结，不能把 C++ 均值直接当作
Rust 已达到的质量结果。
[门禁 v1](ft0-quality-gate.md)固定了输入/划分身份和
PSNR≥24.395066666666665、SSIM≥0.8940783333333332 的共同质量条件。

## 4. 随机源登记（FT0.4）

下列位置均相对固定 C++ 源码；保留默认行为，不通过修改源码设置额外 seed。

| 随机源 | 来源和控制方式 | 配对影响 |
|---|---|---|
| 初始化 | `src/app/TrainerCore.cpp:230`，`seed_splats` 内固定 `std::mt19937(42)`；PLY 初始化另有同值 RNG | 在相同输入、遍历和构建环境下初始化随机流可控；不等于全会话可重放 |
| DataManager | `src/data/DataManager.cpp:1198`，非零 `DataManagerConfig::seed` 可控；默认 0 使用 `steady_clock`；`TrainerCore.cpp:1378` 的生产 setup 未指定 seed | 默认 CLI 没有统一 sampler seed；同命令三次是重复实验，不能称为同 seed 配对 |
| 背景 | `src/app/TrainerCore.cpp:719`，随机背景分支使用逻辑 step 的低 31 位；`src/backend/vulkan/shaders/background_noise.slang:38` 进一步混合像素及 batch 身份 | 默认 medium 的 `background_mode=color` 不走随机背景分支；可选分支仅有源码登记，不算执行覆盖 |
| refinement 抽样 | `src/engine/EngineDensify.cpp:498` 起，relocation 使用 `2*step`，新增使用 `2*step+1`；oversize split 另加固定偏移；`src/backend/vulkan/shaders/densify.slang:431` 等按 seed/block/thread hash | 给定相同步、输入分数与 GPU 布局可控制抽样键；分数/排序差异仍可能改变离散决策 |
| GPU noise | `src/shaders/densify.slang:24`、`:45`，`randn3` 的输入由 mean/log-scale/quat/opacity 构造；`src/backend/vulkan/kernels/Densify.cpp:684` 调用 revised 路径 | 没有独立 CLI noise seed；依赖当前模型浮点状态，模型差异会改变后续伪随机扰动 |
| DISK 完成顺序 | `src/data/DataManager.cpp:2372`，最后一个 decode worker 完成后直接发布 step；`:2470` 消费 ready queue | 调度 RNG 固定仍不能固定磁盘完成顺序；默认实验中不可控，不修改生产执行顺序消除它 |

与已有[采样顺序证据](sampling-order-evidence.md)一致：初始化 seed、采样发号、
解码完成和实际提交是不同概念。未做逐帧观测的正常程序不能补记为严格轨迹一致。

## 5. 差异到开发阶段的映射

本表把已核实的源码边界与运行拒绝对应起来，不将尚未发生的 Rust 完整运行
当作数值差异证据。Rust 接缝为
`crates/spirula-application/src/native_owner_bridge.rs::native_owner_cli_config`。

| 差异 | 当前证据 | 归属 |
|---|---|---|
| 默认入口及输入/预算 | `train-native-owner` 为 opt-in；原尺寸元数据下的估计超出固定 1 GiB 预算；CLI 拒绝 interval-8 参数，仅支持单个显式 `eval-index` | FT1，FT7 |
| 初始化及调度 | CLI 固定 cap32（默认 1000000）、SH1（3）、scale_init=.3（.35）、min_init_fraction=0（.1），关闭 split_batch（默认 true）和 progressive_splat_budget（true）；额外固定 max_steps=请求步数（默认 null）；完整默认 medium 不能由该 CLI 表达 | FT2 |
| 默认更新链 | native owner 已有 fp32、默认 loss 及 per-splat 功能先行实现；历史 `train` 尚未切换，当前预算拒绝发生在 step 之前 | FT3 |
| appearance | 既有分支需先审查、接入生产训练与 eval bypass；本轮没有 Rust 执行证据 | FT4 |
| 增长/noise | C++ 默认运行已实际增长；Rust 默认 refinement 未接入生产循环 | FT5 |
| 量化/fused | native CLI 固定 quantization=0、fused=false；不能表达默认 quantization=1/fused=true | FT6 |
| 评估、保存与产物 | C++ smoke 原生评估及 PLY/state 产物已产生；native CLI 不能提供默认完整留出集和定期保存 | FT7 |

首份差异清单完成 FT0.7；带参考、要求真实 GPU 的完整 `verify` 已通过，
FT0.6 随本次独立提交冻结质量门禁。

## 6. 验证记录

本切片仅更新 Phase 5 证据文档，未修改 Rust 或参考源码。

`SPIRULA_REFERENCE_REPO=<pinned checkout> cargo run --offline -p spirula-xtask -- verify`
首次在沙箱内退出 1；fixture、docs、policy、reference identity、fmt、check、
clippy 和 diff 通过，workspace test 在
`native_owner_presentation::gpu_tiny_colmap_through_presentation_when_available`
失败，原因为沙箱内无 adapter（`SP-GPU-001`），不是测试通过或正式 GPU 不可用证据。
原始日志为 `verify.log`、`verify.exit`。

三次参考运行退出后，在沙箱外以同一入口加 `SPIRULA_REQUIRE_RENDER_GPU=1`
重跑完整验证，避免与基线竞争 GPU。结果为退出 1，日志为 `verify-native.log`：
打包测试 `p4_f06_review` 的两个 case 报 `built binary missing`。
本次复用外部 `CARGO_TARGET_DIR`，但该旧测试的 `bins()` 固定读取
`<workspace>/target/debug`，与实际构建输出目录不同；不是训练数值失败。

移除 `CARGO_TARGET_DIR` 覆写，以 worktree 默认 target 目录再次运行完整入口：

```sh
env -u CARGO_TARGET_DIR \
  SPIRULA_REFERENCE_REPO="$REFERENCE" SPIRULA_REQUIRE_RENDER_GPU=1 \
  cargo run --offline -p spirula-xtask -- verify
```

退出码 **0**，**9 checks / 291.7 s**。310 fixtures / 13 format checks，
docs 75 features / 139 files / 975 links / 26 error codes；workspace policy、
参考源码身份、fmt、check、test、clippy 和 diff 均通过。源码身份验证不认证
参考 binary；其直接构建记录与 SHA-256 另见第 1 节。
未修改测试或生产代码规避检查。

原始日志为 `verify-local-target.log`，SHA-256
`33a56e3b776006c542ff4b21885890a6e4c63b082f8e5efbb4a4f8b5dadefa34`；
`verify-local-target.exit` 为 `0`。最后仅补充本验收结果及门禁链接，
再运行 docs、fixtures 和 `git diff --check` 核对最终文档。
用户于 2026-11-17 明确授权提交，FT0 随本次独立提交关闭；P5-F02 仍为当前功能。
