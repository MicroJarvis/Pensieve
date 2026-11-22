# FT1：原生训练输入、共同划分与 owner 预算

日期：2026-11-17。基于 FT0 冻结提交 `bf62618`，Rust 代码由 Cursor Agent
实现并按审查意见修正。本切片仍在独立 worktree，未提交、未合入；
**FT1 实现与验收已完成**，内部下一项为 FT2，P5-F02 保持当前。
阶段范围见[第一里程碑](first-training-milestone.md)。下文按开发顺序保留历史
切片及当时开放事项，当前结论以末节[最终验收](#缓存压力修复与最终验收)为准。

## 契约与实现

- CLI `train-native-owner` 接受 `--eval-mode` 和 `--eval-interval`，保留历史
  `--eval-index`；两组参数互斥，非法组合在开始训练前拒绝。
- application 的 `prepare_native_owner_dataset` 复用 IO 的 COLMAP 划分，
  先划分再生成 `PreparedDataset` 身份和 TrainPlan。interval 模式保留全部帧，
  训练只消费 train 索引；留出帧保留供后续评估，本切片不执行完整留出集评估。
- COLMAP emit 探测原图头，按宽高各自的比例缩放帧内参及 redistort source；
  原始 cameras 表保留重建元数据，不改写图像。Truck 的帧为 979×546，
  重建相机仍为 1957×1091。参考行为和输入身份见[FT0 基线](ft0-direct-baseline.md)。
- 探测缓冲区在扩容前检查预算，读取间检查取消；单帧临时容量计入 `ParseMem`，
  探测结束后释放。预算不足与实际损坏分别报 `ValueOutOfRange`、`MalformedRecord`。
  这只覆盖探测缓冲区，不宣称完整原生训练生命周期的内存预算已经闭账。
- 图像任一轴大于重建元数据时显式报 `UnimplementedOption`；参考会缩放解码像素，
  当前有界 RGB 路径尚未接入该重采样。未引入 divisor、EXIF 旋转或缩图选项。

代码入口为 `crates/spirula-application/src/native_owner_bridge.rs`、
`crates/spirula-io/src/colmap/load.rs`、`crates/spirula-io/src/image_probe.rs`
和 `crates/spirula-io/src/camera_resolution.rs`；CLI 只作参数和事件适配。

## 输入切片验证

以下完整入口使用 worktree 默认 target，要求真实 GPU，且显式启用 Truck 检查：

```sh
env -u CARGO_TARGET_DIR \
  SPIRULA_REFERENCE_REPO="$REFERENCE" SPIRULA_REQUIRE_RENDER_GPU=1 \
  SPIRULA_TRUCK_DATASET="$TRUCK" \
  cargo run --offline -p spirula-xtask -- verify
```

退出码 **0**，**9 checks / 280.3 s**，其中 workspace test 259.0 s；
310 fixtures / 13 format checks，参考源码身份、docs、policy、fmt、check、
test、clippy 和 diff 全部通过。原始日志为 `artifacts/ft1-verify.log`，
SHA-256 `0b27342a68de03fabbf8e608bb8736022258f5c5e8c41bb52a453667246cf3e0`。

新增回归覆盖非等比内参缩放、实际 application 准备接缝、不同划分的身份变化、
取消、伪 JPEG 头、跨块头部增长、预算不足与真实截断的区别、带大尾部 PNG 的临时预算。
Truck 实测检查全部 251 帧、219 train / 32 held-out，以及
`000001.jpg`、`000009.jpg`、……、`000249.jpg` 的完整留出列表和训练集排除。
外部数据只通过可选环境变量提供；显式提供无效目录会失败。
历史 checkpoint、单帧评估、CLI 和 UI 回归也包含在完整门禁内。

## 输入切片构建的真实 GPU 诊断

完整验证后重新构建 CLI，再运行：

```sh
target/debug/spirula train-native-owner --dataset "$TRUCK" --steps 1 \
  --eval-mode interval --eval-interval 8
```

退出码 **0**；事件为 `Started(mode=Gpu)`、一次 `StepCommitted`、`Finished`。
提交帧索引 239，loss `0.5469152294658836`，splats 32，active SH 0，
`Finished.elapsed_ms=2093`。未提高既有预算。
该入口固定 SH1/cap32、无量化、非融合和非渐进配置，不能表达默认 medium；
此结果仅证明原尺寸输入可进入实际训练并提交一步，不是质量或性能验收。

输入切片 binary SHA-256：
`0f65130b7263a49ce031e345057163519b802e0435055011f6de9fa821d0afc0`。
标准输出为 `artifacts/truck-step-final.stdout.log`，SHA-256
`65aa60f2e3713969b302dc7eb67e42a2a03f1efb77d506a5de94ad709ae72441`；
同名前缀的 `.stderr.log` 为空，`.exit` 为 `0`。
Prepared digest 为 `c10c8f1e0ec152d1d5b3a7c535c47f4ae138f9309feb4792786e60f77ba11973`。

该输入切片最后仅补验收文档和交叉链接，再检查 docs、fixtures 和 `git diff --check`。
当时后续 FT1 仍需完整生命周期分项预算和 `spirula train` 原生接入；
默认初始化、调度、更新、appearance、增长、量化和正式产物按 FT2–FT7 继续。

## Owner 初始化与单图阶段预算

本次继续由 Cursor 实现 `NativeOwnerSetupBounds`，在实际
`NativeModelOwnerStep::try_new` 分配模型、optimizer、sampler 和 trace 前，
按 source/distinct/count/capacity、完整 SH/SB 行宽核算。初始化峰值与
同时存活的常驻载荷分开取最大值；去掉原有 1 MiB / 64 KiB 子预算下限，
拒绝时列出组件字节与允许上限，构造后核对实际容量。
这不改写 schema 1–5 的计划摘要、checkpoint 或历史 SH0 worker。

Trace sink 改为可失败的预分配，并按实际 deque 容量计费；事件中的 Vec 和
String 按 capacity 计费，单个过大事件在驱逐旧事件前拒绝。
原有 4 MiB trace 上限保留，也不得超过 owner 剩余预算。

单图路径原先漏计 loader。补入默认 256 MiB 的
`2 × cache_byte_cap + in_flight_decode_byte_cap` 上界后，实际 Truck
两步命令在 step 0 以 `whole loss graph host peak exceeds budget` 拒绝。
该次失败的原始文件保留在 `artifacts/truck-owner-two-steps.*`，退出码 1；
上节旧单步记录早于此项修复，不能作为完整阶段预算的证明。

最终按实际生命周期分阶段计费：发号、解码前仍预留完整 loader 上界；
同步解码返回后，IO 检查 queued、pending、in-flight 全部为空，训练图只扣除
仍存活的缓存 capacity 与独立 RGB 副本 capacity。原生 owner 私有持有 loader、
独占发号且不调用 prefetch，保证此快照之后没有新解码任务。
未清空时显式拒绝，未删除缓存计费，也未降低 loader 上限。
多图和固定视角路径继续使用其原有保守上界。
Loss 图准入错误现在包含 required/allowed 字节、尺寸及相关组件。

新增回归覆盖 setup 精确上限与少 1 字节、大容量预分配、SH/容量、取消、
trace spare capacity、拒绝前保留旧事件、单图解码前拒绝及跨 epoch 重试、
IO 非空队列/在途拒绝，以及实际缓存与 RGB 副本的 CPU/GPU consumer。
未使用依赖线程完成时机的 pending 测试；非空状态在私有单元边界确定性构造。
主机和设备 owner 上限仍各为 512 MiB；这些数值是受管载荷预算，不是 RSS 实测。

## 阶段预算修复后的 Truck 两步

重新构建 CLI 后，运行与失败记录完全相同的命令：

```sh
target/debug/spirula train-native-owner --dataset "$TRUCK" --steps 2 \
  --eval-mode interval --eval-interval 8
```

真实 GPU 退出码 **0**，stderr 为空，两个 `StepCommitted` 后出现一次 `Finished`，
总耗时 `3903 ms`；输入为原有 979×546 JPEG，划分仍为 219/32。

| step | frame index | loss | splats | active SH |
|---|---|---|---|---|
| 1 | 239 | 0.5469152294658836 | 32 | 0 |
| 2 | 149 | 0.5655861745322904 | 32 | 1 |

日志为 `artifacts/truck-owner-staged-two-steps.stdout.log`，
SHA-256 `e179873aaba0bf72ba622d30117b79a856871136e23960138f6f22926ee10240`；
同名前缀 `.stderr.log` 为空，`.exit` 为 `0`。
Binary SHA-256 为
`fe30e881680ef658a87f32ee760978f677167d3f32e1595aa8fbd71f335dca28`。
成功与失败两次使用同一 Prepared digest
`c10c8f1e0ec152d1d5b3a7c535c47f4ae138f9309feb4792786e60f77ba11973`、
同一 Plan digest
`31826be1ec614ace28af39c1649a8f46926927d3b1d912925564fe455f72c7af`。

## 最终完整验证

阶段预算修复及两步实测后，使用本页输入切片验证中的完整命令再次运行
`cargo run --offline -p spirula-xtask -- verify`，显式指定固定参考源码、
`SPIRULA_REQUIRE_RENDER_GPU=1`、`SPIRULA_TRUCK_DATASET`，并移除
`CARGO_TARGET_DIR` 覆写。退出码 **0**，**9 checks / 243.5 s**；
workspace tests **234.7 s**，clippy **3.3 s**。
310 fixtures / 13 format checks，75 features / 141 files / 995 links /
26 error codes，以及 reference、policy、fmt、check、test、clippy、diff 全部通过。
原始日志为 `artifacts/ft1-owner-stage-verify.log`，SHA-256
`7ddfdb536ae78f647d07d9a9ff9620c73ba56982bd3f155434bf51cd96d155c7`；
同名前缀 `.exit` 为 `0`。完整门禁后再次核对 CLI SHA-256，与上述两步实测相同。
最后仅补此验证记录并整理重复文档行，复查 docs、fixtures 和 `git diff --check`；
未再修改 Rust。主 checkout 与固定 C++ 参考的 tracked source 均未修改，
FT0 两份冻结契约也未修改。

此结果仍是 cap32/SH1 两步诊断，不能替代默认 medium 30000 步、正式评估或
质量/性能门禁。

## 正式 `spirula train` 配置化原生入口（本切片）

- **路由**：无 `--out` / `--checkpoint` / `--resume` 时，`spirula train --dataset …`
  进入 application `run_configured_native_train`（NativeModelOwnerStep/bridge）。
  带 `--out` 的历史 checkpoint/PNG 路径不变；`train-native-owner` 仍是显式
  有界诊断（cap32/SH1），不是正式 medium 入口；诊断 prepare 仍从
  `ColmapLoadConfig::default()` 叠加 eval 选项，不改其 `scene_center=none` 等默认。
- **配置**：默认 `TrainConfig` + `expand_train_config(..., "3dgs")`；`--config`
  经 IO `load_train_config` / `LoadedTrainConfig` 保留显式字段与 unknown 策略。
  `--steps` / `--eval-mode` / `--eval-interval` 在 expand 前写入显式字段；
  `--seed` 在构造 loader 前生效，**seed 0 拒绝**；eval 覆写组合在 formal config
  admit 之前校验。
  **`--eval-interval` 可单独给出**：若 CLI 未带 `--eval-mode`，则要求 config 展开后
  `eval_mode=interval`（CLI 与 application 一致）；若 CLI 同时给出 `--eval-mode`，
  必须是 `interval`。
- **Load 映射**：`ColmapLoadConfig::try_from_train_config` 在 PreparedDataset 身份前
  映射 `image_dir` / `colmap_recon_dir` / split fraction / validation /
  eval / `data_format` / `scene_center(+threshold)` 等；非默认且无消费方的
  管线变换由 formal guard 拒绝，不静默忽略。
- **Run length vs LR horizon**：提交步数 = `num_iterations` /
  `TrainPlan.resolved.iterations`。`max_steps` 是 LR 时间域
  （`native_step_schedule`：`unwrap_or(num_iterations)`）。CLI `--steps` 只覆写
  `num_iterations`，不静默改写已显式配置的 `max_steps`。诊断路径不变。
- **Formal 可执行配置守卫**（`admit_formal_configured_native_train`，对照 pin
  `9a24f099…`）：拒绝 appearance/非黑 background/颜色元数据推断；
  要求 `noise_lr=noise_lr_final=0`（MCMC 从 logical step0 起，与 refine_start 无关）；
  要求 `refine_every=0`（revised/long_axis 不能冒充关闭 densify）；
  要求 `steps_per_save=0`（终态 checkpoint 在短程也会触发）；
  要求 `max_world_size=+∞` 且 `max_screen_size_clip_hardness<=1`（硬裁剪至 FT5；
  软 `max_screen_size` penalty 仍可保留）。另拒绝无消费方的非默认
  orientation/center/auto_scale/outlier 与 resume/partition/ROI。
  `init_ply` 和 COLMAP `seed_pointcloud` 的后续准入见 [M7.2](p5-f02-milestones.md)。
  **`load_masks`/`load_depths`/`load_normals` 默认可为 true**：配置层不静默改写；
  数据集相关缺席由 IO `admit_absent_auxiliary_inputs` 在 SetupAdmitted/GPU 前判定。
- **Aux 缺席准入（IO，对照同一 pin）**：
  - 辅助相对名不是 `LoadedFrame.name`。`ColmapParser` 用
    `relative_under(resolved_path, image_dir)`，失败再
    `relative_under(resolved_path, dataset_dir)`（例如 COLMAP 名
    `images/nested/frame.jpg` 经 dataset-dir 回退解析后，sidecar 为
    `masks/nested/frame.png`）。点分量做 lexical 规范化；不安全/不可表示名显式拒绝。
    相对名保持平台路径语义（Unix 上 `\` 是字面文件名字符，不得改写成 `/`）。
  - `find_aux_file`：对已确认存在的 `mask_dir`/`depth_dir`/`normal_dir`，按
    `.png/.PNG/.jpg/.JPG/.jpeg/.JPEG` 顺序检查 `rel+ext`、`parent/stem+ext`，
    最后 `parent/stem_<tag>.png`；首个存在路径胜出，候选间可取消，不预分配 13
    条路径向量。缺目录/缺文件为普通缺席；不可读元数据为可见 IO 错误。
  - `TrainerCore` 活性：`has_mask=(文件或 alpha)&&load_masks`；
    `has_depth=文件&&load_depths&&depth_supervision_weight>0`；
    `has_normal=文件&&load_normals&&(normal_supervision_weight>0||median_normal_supervision_weight>0)`。
    本切片对 **出现的活性 sidecar 显式拒绝**（带 field/path），不解码、不合成白 mask。
    深度在权重为 0 时可按 C++ 跳过；默认 `normal_supervision_weight=0.01`，故
    存在 normal 文件时拒绝。非 COLMAP（如 Nerfstudio `mask_path`）需要检查
    mask 或正权重 depth/normal 时拒绝，不得仅凭标准目录缺席冒充。
  - **源图 RGB8 证明**（formal 必做，即使 `load_masks=false`）：`background_mode=color`
    时 C++ `set_alpha_config` 仍配置 `composite_alpha`，与 `load_masks` 无关；B1
    `LoadedRgbFrame` **没有** fixed-eval `IndexedRgbFrame::is_native_rgb8` 校验。
    因此 formal 在 SetupAdmitted 前对每帧做有界、可取消、仅计 **顺序复用的 live
    header scratch**（不是全部路径元数据或全生命周期/RSS）的 JPEG/PNG **header**
    证明（JPEG SOF precision=8 + 3 组件结构；PNG IHDR 8-bit RGB，遇 IDAT
    **chunk header** 即结束扫描，不要求读完 IDAT、不解码像素；底层分块读取可能
    在边界处多带入一个至多 64 KiB 块的字节，实际容量仍受预算约束。
    过早 IEND/截断为 Malformed，预算不足为 ValueOutOfRange）。
    alpha/palette+tRNS/其它格式保守拒绝，**不是**精确
    `probe_alpha_masks`。此源图证明为 formal-only 保守门；诊断/legacy 路径不变。
- **Setup 事件**：成功时经同一 `on_event` 回调在**最终** setup admission
  （含实测 plan/config，且在 GPU capability / plan 构造之后）发唯一
  `SetupAdmitted`（`NativeOwnerSetupBounds` 分项、`plan_config_bytes`、
  `outer_config_bytes` 与 allowed host/device），再 `Started`/步事件。百万
  容量等仍可在 GPU 前的 input+config 初拒阶段失败且不发该事件。这不是全
  生命周期预检；步内峰值等仍未覆盖。
- **Truck**：可选环境变量统一为 `SPIRULA_TRUCK_DATASET`；设了但路径非法必须失败。
  application prepare 回归核对 interval-8 的 219/32 与 identity 差。JPEG RGB8
  Truck 可在默认 `load_*=true` 下走缺席准入（完整 GPU/Truck 由 Codex 复跑）。
- **诚实边界**：本切片不关闭 FT1。仍缺完整步内生命周期分项使原尺寸 Truck
  在默认 medium 可准入；FT2 管初始化/调度，FT3 管默认 `TrainingWorker` 迁移与
  默认算法覆盖。P5-F02 保持当前。

完整生命周期、默认 medium 可执行性与后续 FT2–FT7 继续开放，FT1 / P5-F02 未关闭。

## 正式入口独立 Truck 验证

Cursor 完成编码和审查修正后，独立重新构建 CLI：

```sh
env -u CARGO_TARGET_DIR cargo build --offline -p spirula-cli --bin spirula
target/debug/spirula train --dataset "$TRUCK" \
  --config artifacts/truck-formal-entry-config.json --steps 2 --seed 42 \
  --eval-mode interval --eval-interval 8
```

真实 GPU 退出码 **0**，stderr 为空；顺序为 `SetupAdmitted`、`Started(mode=Gpu)`、
两个 `StepCommitted`、一个 `Finished`，`Finished.elapsed_ms=3712`（owner bridge，
不含 application 输入准备与 plan/GPU 首次准入时间）。这次通过正式
`train` 配置入口，配置为 **cap64 / SH2 / num_iterations=2 / max_steps=30000**，
保留了独立 LR 时间域，未调用固定 cap32/SH1 的诊断配置。
appearance、量化、fused、progressive、warp、noise、refinement、硬裁剪与保存均按
本页准入契约显式关闭；当时配置还将 `load_masks/depths/normals` 显式设为 false。
后续切片允许在数据集缺席证明后保留默认 `load_*=true`（见上方 Aux 缺席准入），
不使本条历史 Truck 记录失效。这不是默认 medium 质量比较。
加载采用有效配置的 scene/split，不能把本次不同 Prepared digest 的 loss 与旧诊断作等价对照。

| step | frame index | loss | splats | active SH |
|---|---|---|---|---|
| 1 | 239 | 0.5393694250784759 | 64 | 0 |
| 2 | 149 | 0.5685112276631964 | 64 | 1 |

`SetupAdmitted.setup_peak_bytes=1123368`，host/device 允许值仍各为
`536870912`；仅说明 setup，不代表完整生命周期。
Plan digest 为 `9e2a239fbcfd1059bf826cd9a7fa7bbcdbbb505202cd2c0df92cf599e0f715be`，
Prepared digest 为 `4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`。
日志为 `artifacts/truck-formal-entry-two-steps.{stdout.log,stderr.log,exit}`。
stdout SHA-256 为
`ccbb0c15fc90990b9a7638084006f3bd810a3964055e04a827d3da95037c7172`；
配置 SHA-256 为
`29fde7707333aa6470a9062ad8f0ebd1059bfd7f52af40865ed4bbdd120ddd68`；
binary SHA-256 为
`9cbf050c2e212005d615a571cecc92fe6473dff8458f2713f3c9cfe869bb32b4`。

另执行两种拒绝验证，均在 `Started` 前退出 **1**，stdout 为空，stderr 仅一条错误：

- 不带 `--config` 的相同正式命令保留默认 medium，报告
  `native model owner rejects quantized optim in this slice`（`SP-INP-004`）。
  原始日志为 `artifacts/truck-formal-medium-rejection.*`；stderr SHA-256 为
  `4c081d39efc1bf29b26944259ff21ea7cb4cce9b5c0591eaaa18821d73a55fbf`。
- 以 `artifacts/truck-formal-entry-budget-config.json` 显式选择 SH3、
  cap1000000 预分配，其余仍为受限可执行设置。实际源点/初始化点数
  `136029`，capacity `1000000`；模型分配前 setup 拒绝：
  required **724032624**、allowed **536870912**（`SP-GPU-004`）。
  分项为 model retained `236000000`、optimizer `484000512`、
  lifecycle staging `4000000`、lifecycle retained `488000576`、
  sampler peak `17584`、trace sink `14464`、init peak `238881185`。
  peak 仍按不相交阶段取 max。原始日志为
  `artifacts/truck-formal-budget-rejection.*`，stderr SHA-256 为
  `a3ca63c3e2b6b01ec119523b35c26286e4b0b3ca99f710f58ee71fed723dc067`。
  未提高预算，未实际分配百万容量模型；这也不是完整生命周期闭账。

## 正式入口最终完整门禁

使用本页完整命令（固定参考、真实 GPU 必需、显式 Truck、worktree 默认 target）
运行 `cargo run --offline -p spirula-xtask -- verify`。首轮 workspace tests
全部通过（255.7 s），但 clippy 拒绝新增 IO 测试的两处
`field_reassign_with_default`；失败日志保留在
`artifacts/ft1-formal-entry-verify.log`，未记为通过。Cursor 仅将两处测试改为
struct 初始化，未改运行时逻辑或放宽 lint，然后复跑完整入口。

最终退出码 **0**，**9 checks / 258.3 s**；workspace tests **253.4 s**，
clippy **0.3 s**。310 fixtures / 13 format checks，75 features / 141 docs /
995 links / 26 error codes，以及 policy、固定参考源码身份、fmt、check、test、
clippy、diff 全部通过。测试明确覆盖真实 GPU 正式训练两步、运行长度与 LR
时间域、preset 来源、Truck 219/32 及历史 PNG/checkpoint 路径。
最终日志为 `artifacts/ft1-formal-entry-final-verify.log`，SHA-256 为
`0fc1be3015802e2a985768cb1012e4e6b5d42fbb16e12555fa865a5612e18417`；
同名前缀 `.exit` 为 `0`。

门禁生成的最终 CLI SHA-256 为
`71c939874383694c951681f3f9dac6fa85bf26ca1393d5e2db3e8f9b5c98b394`。
使用最终 binary 再执行上节相同配置与两步命令，退出 **0**、stderr 为空，
两个提交后恰好一个 Finished，`Finished.elapsed_ms=3762`。
step1 loss `0.5393694250784759`、step2 loss `0.5685112150694307`；
frame、splats64、active SH 0→1 与 Plan/Prepared digest 均与上节相同。
两轮第二步 loss 的微小变化保留原值，不宣称严格确定性或质量对齐。
最终实测日志为 `artifacts/truck-formal-entry-final-two-steps.*`，
stdout SHA-256 为
`07af07580eb481bebd9631cd061a1117f21a2c935cdec0146e20634a2f86fe02`。
最终 binary 也复跑默认 medium 与百万容量拒绝，结果、组件字节及 stderr
SHA-256 与上节相同，分别保存在
`artifacts/truck-formal-medium-final-rejection.*` 和
`artifacts/truck-formal-budget-final-rejection.*`。

门禁和最终实测后只补验收文档，复查 docs、fixtures 与 diff；Rust 未再修改。
代码仍在独立 worktree，未提交、未合入。完整生命周期、默认输入管线与默认
medium 消费仍未完成，FT1 与 P5-F02 不关闭；默认 30000 步、评估、PLY、
质量与性能结论均未提升。

## 默认辅助输入缺席切片验收

本次 Rust 编码及两轮审查修正均由 Cursor 完成；Codex 独立执行本节门禁与实测。
覆盖 absent/empty 目录、候选优先级、定制目录、嵌套名、dataset-dir 回退、
点分量、Unix 字面反斜杠、活性 normal/mask、零权重 depth、非 COLMAP、
关闭 mask 后的 RGBA 拒绝、取消、短读、顺序复用 scratch、JPEG 位深/组件、
PNG tRNS/过早 IEND/截断。真实可解码的 256×256 RGB PNG 的首个 IDAT 大于
4 KiB；仅给到 IDAT 头结束位置的字节预算可通过，少 1 字节拒绝。
没有用伪造 CRC 的大尾部样本替代该反例。

完整门禁使用本页开头同一命令，保留
`SPIRULA_REFERENCE_REPO`、`SPIRULA_REQUIRE_RENDER_GPU=1` 和
`SPIRULA_TRUCK_DATASET`，并取消 `CARGO_TARGET_DIR` 覆写。
结果为退出 **0，9/9，277.6 s**，其中 workspace test **265.6 s**、
clippy **4.8 s**。310 fixtures / 13 formats、75 features / 141 docs /
996 links、参考源码身份和所有 workspace 检查均通过。
日志 `artifacts/ft1-absent-aux-final-verify.log` 的 SHA-256 为
`0cb4173641877c228d0db0c948d6ab43fe596b79590a542c38b131000180770f`。
Cursor focused 检查另有 IO 21、application 14、CLI 11 项通过，不替代完整门禁。

最终 CLI 经 `cargo build --offline -p spirula-cli --bin spirula` 构建，退出 0；
binary SHA-256 为
`29d6d983a36ed9a3ab7757ac0d242ec107251204c0419790fcc8131c0456ab33`。
使用 `artifacts/truck-formal-absent-aux-config.json`，**省略三个 `load_*`
字段，采用其默认 true**；其余限制与前一条 cap64/SH2 配方相同，
显式关闭 appearance、量化、fused、progressive、warp、noise、refinement 和保存。
因此这仍是受限输入链证明，不是默认 medium：

```sh
target/debug/spirula train --dataset "$TRUCK" \
  --config artifacts/truck-formal-absent-aux-config.json \
  --steps 2 --seed 42 --eval-mode interval --eval-interval 8
```

退出 **0**，stderr 为空；SetupAdmitted → Started(Gpu) → 两次提交 → Finished。
输入仍为 979×546、219 train / 32 held-out；splats64，active SH 0→1。
step1/frame239 loss 为 `0.5393694250784759`，
step2/frame149 loss 为 `0.5685112400359653`；
`Finished.elapsed_ms=3605` 仅覆盖 bridge 时间，不作为完整进程耗时或性能验收。
setup peak 1123368 bytes，host/device 上限仍各 536870912 bytes。
Prepared digest 保持
`4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`；
Plan digest 随默认辅助开关保留为 true 变为
`e2e6b97a58f69f8f9f868750bf928002c3f42588251920f1b041b88f95b0cb5c`。
原始实测为 `artifacts/truck-formal-absent-aux-two-steps.*`，
stdout SHA-256 为
`4337de08a4575c13f62f7aee4a4bbebaa99872fcd69a8d0040e74fcc0d136455`。
配置 SHA-256 为
`7f8679e502ed1a787e61a59f94c9b9219cd40a9843b16645ee652bdc43f9c4f1`。

同一 binary 不传 config 再跑默认 medium，仍在 SetupAdmitted/Started 前
以 `SP-INP-004: rejects quantized optim` 退出 **1**，stdout 为空；
原始文件为 `artifacts/truck-formal-medium-absent-aux-rejection.*`。
这项拒绝保留默认配置，未悄悄改用诊断设置。

门禁和实测后仅补验收文档，Rust 未再修改；docs（998 links）、fixtures 和
`git diff --check` 复查通过。完整生命周期预算、其它默认输入分支及 FT2–FT7
仍开放；代码未提交、未合入，FT1 与 P5-F02 不关闭。

## Prepared 输入载荷计入 setup / runtime（未关闭 FT1）

本切片只闭合 `NativeModelOwnerStep` setup 与 runtime 对 **已保留 prepared
输入** 的漏计，不是通用 reservation 框架，也不是完整生命周期 / FT1 关闭。

- IO：`PreparedDataset` / `ParsedDataset::retained_owned_payload_bytes` 用
  **checked** 算术计 typed shell 一次 + String/PathBuf/Vec capacity 与嵌套
  observations/tracks/camera params。`PreparedDataset` 的 `Arc<Vec<FrameContent>>`
  另计 **Vec shell 一次** + element backing；Arc 控制块在契约外。公开
  `image_identity_bytes() -> u64` 保持历史语义；native 账本用 crate-private
  checked 路径。BTreeMap 只计占用 key/value；节点/未用槽/RSS 在契约外。
- Formal / `try_new` / **owner bridge**：prepared 输入在 aux header、
  `resolve_native_train_batch_size`（含 bridge 内 batch 预检）与模型分配前从
  scratch 扣除，**不**从 `request.budgets` 全局扣减（构造器仍计入）。单独超预算
  在 Started 前拒绝。Setup 峰值仍为
  `input + max(init, simultaneous_without_input)`；`retained_step_owner_bytes`
  含该载荷。
- 仍诚实留在账外：plan/config、loader 元数据、parse/prepare 瞬时峰值、
  application 外层副本、allocator、Arc 控制块、BTree 节点、步内
  render/loss/update、appearance/growth/persistence。512 MiB、aux 缺席、
  strict formal、legacy CLI / 历史 schema 不变。P5-F02 当前，FT1 开放。

### Cursor focused 检查（兼容性修正后）

`set -euo pipefail`；`env -u CARGO_TARGET_DIR` + `--offline`：

| 范围 | 退出码 / 结果 |
|---|---|
| `spirula-io --lib prepared_payload` | 0 / 12 |
| `spirula-train --test native_owner_setup_bounds` | 0 / 6 |
| `spirula-train --test prepared_training` | 0 / 3（公开 `image_identity_bytes` 恢复） |
| `spirula-application --lib prepared_input` / `retained_input_plus_header` | 0 |
| `spirula-application --test native_owner_bridge prepared_input_over_budget` | 0 |
| clippy `-D warnings` io/train/application | 0 |

以上为 Cursor 定向检查；Codex 的独立完整门禁与最终 CLI 实测如下。

## 常驻输入切片独立验收

2026-11-17，Rust 编码、审查修正和格式整理由 Cursor 完成，Codex 独立执行
本节验证。代码仍基于 `bf62618` 的未提交 worktree；C++ 参考 pin、
FT0 冻结基线与主工作区未改动。

首轮完整 verify 退出 **1**：fmt 未统一，且旧的九步转录边界测试在新输入
准入处提前拒绝。原始日志保留为 `artifacts/ft1-retained-input-first-verify.log`。
Cursor 将该测试改为 512 步的**转录预检**，先证明 input 与 B3 scratch 可容纳、
错误的 B1 转录大小可容纳，再检查 B3 正确大小少一字节时在 `events` 拒绝，
且事件数为零；此测试不执行 512 步训练。桥接套件 13/13 通过。独立 all-targets
clippy 随后指出一处测试中的乘一表达式，原始日志
`artifacts/ft1-retained-input-bridge-clippy.log` 保留，Cursor 简化后检查通过。

最终沿用本文要求真实 GPU、指定参考与 Truck 的完整 verify 命令，退出 **0**：
**9/9、285.7 s**，其中 workspace test **275.5 s**、clippy **4.9 s**；
310 fixtures / 13 formats、75 features / 141 docs / 999 links、workspace policy、
参考身份、fmt/check/test/clippy/diff 全部通过。完整日志为
`artifacts/ft1-retained-input-final-verify.log`，SHA-256：
`5a0ea6298aead984070c0d854b43aa94f1dfb1e5f78e267b0973b16b15a2121b`。
新增回归包含逐类 spare capacity 的精确字节增量、共享读取者、
取消、setup 等额/少一字节、固定视图输入驻留、头部 scratch 与输入共同超限、
bridge 在 Started 前拒绝、状态不变及恢复预算后的重试。

完整门禁后显式构建最终 CLI：

```sh
env -u CARGO_TARGET_DIR -u CARGO_BUILD_TARGET \
  cargo build --offline -p spirula-cli --bin spirula
target/debug/spirula train --dataset "$TRUCK" \
  --config artifacts/truck-formal-absent-aux-config.json \
  --steps 2 --seed 42 --eval-mode interval --eval-interval 8
```

CLI SHA-256 为
`64d3214cdda275b2e69bf182e0faef5cec4d3b889c91f77344bad88b85f0da7a`。
沿用上一切片省略三个 `load_*` 字段、保留默认 true 的 cap64/SH2 配置，
配置 SHA-256 仍为
`7f8679e502ed1a787e61a59f94c9b9219cd40a9843b16645ee652bdc43f9c4f1`。
实际退出 **0**、stderr 为空，SetupAdmitted → Started(Gpu) → 两次提交 →
Finished；Finished 的 **3891 ms** 仅为 bridge 时段，不含配置、输入与计划准备。

| Setup 项 | 字节 |
|---|---:|
| prepared input | 81127268 |
| model initialization peak | 1123368 |
| model retained | 9728 |
| optimizer retained | 20736 |
| lifecycle retained（含 optimizer） | 21056 |
| sampler peak | 17584 |
| trace sink | 14464 |
| setup peak：input + max(init, simultaneous_without_input) | 82250636 |
| allowed host / device（各自） | 536870912 |

输入仍为原尺寸 979×546、251 帧、219 train / 32 held-out。step1 取 frame239，
loss `0.5393694250784759`、splats64、SH0；step2 取 frame149，
loss `0.5685112476212546`、splats64、SH1。Prepared digest 仍为
`4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`，
Plan digest 仍为
`e2e6b97a58f69f8f9f868750bf928002c3f42588251920f1b041b88f95b0cb5c`。
保留实际浮点输出，不宣称跨次运行的位级确定性。原始文件为
`artifacts/truck-formal-retained-input-two-steps.*`，stdout SHA-256：
`7939406895dbfc6d62a3313a6d55a950bd83f1c873bbc8a84016c6cd0f40ecac`。

同一 CLI 复跑 `artifacts/truck-formal-entry-budget-config.json` 的百万容量
FP32/SH3 配置，在 SetupAdmitted / GPU / 模型分配前退出 **1**，stdout 为空：
原 setup `724032624` 加输入 `81127268`，现需 **805159892**，允许
**536870912**。拒绝仍列出 init/model/optimizer/lifecycle/sampler/trace 与
source/distinct/count/capacity 分项；日志
`artifacts/truck-formal-retained-input-budget-rejection.*`，stderr SHA-256：
`584980a4b6b45299a1e709dfe37c90be0a439bd0122bb3f130ea9bbf5fb1d85d`。
该配置 SHA-256：
`a5ddca6f35294a1bee8d9668847c1b7c400785344094b3435250fbcd2df82dad`。

同一 CLI 不传 config 的默认 medium 仍在输入/GPU/模型工作前以
`rejects quantized optim` 退出 **1**、stdout 为空，日志
`artifacts/truck-formal-medium-retained-input-rejection.*`，stderr SHA-256：
`40cf46cb145f73fef6e350e8b0e68b732ee6b20b51ba02b398560ddd36cf3321`。

本轮未提高 host/device 上限，未削掉存活输入以通过预算。门禁与实测后只同步
验收文档，Rust 未再修改。剩余 plan/config、loader 元数据、解析/prepare 临时
峰值与其它生命周期账目继续开放；FT1 / P5-F02 不关闭，默认 medium 的
30000 步、质量、评估与导出验收未提升。

补验收文档后复查 docs（1000 links）、fixtures（310 文件 / 13 formats）与
`git diff --check` 均通过；最终 CLI hash 不变。原始复查日志分别为
`artifacts/ft1-retained-input-final-docs.log` 与
`artifacts/ft1-retained-input-final-fixtures.log`。

## 常驻 TrainPlan / TrainConfig payload（未关闭 FT1）

本切片只把 owner 常驻 `TrainPlan` / `TrainConfig` / `prepared_digest` 拷贝与
formal 外层 `effective_config` 副本纳入 setup/runtime/bridge 预算，不是通用
reservation 框架，也不是完整生命周期 / FT1 关闭。

- **字节公式（typed payload，非 allocator/RSS）**：
  - `TrainConfig`：`size_of::<TrainConfig>()` + 全部 String 字段 **capacity**
    （53 项显式借用目录与 `TRAIN_CONFIG_FIELDS` String 行对齐）。
  - `TrainPlan`：typed shell 一次 + `digest_version`/`config`/`digest`/
    dataset_id/resolved 字符串/gpu 字符串 capacity + `UnknownField` Vec
    backing（element shell × capacity + name/raw capacity）+
    `FieldConsumerBinding` Vec backing（含 `Option<String>` resolved）。
  - Formal **pre-plan material**（aux header / batch scratch 期间仍存活）：
    `size_of::<MaterializedConfig>() - size_of::<TrainConfig>()`（preset
    `String` 与 `Vec<UnknownField>` 两个 inline header）+ `TrainConfig`
    payload（shell 只计一次）+ `unknown_fields_backing` + `preset.capacity`。
  - Owner live 元数据：
    `plan_config = plan_payload + owner_config_clone_payload +
    prepared_digest.capacity`（对 `effective.clone()` 的实际 clone 容量计费，
    不用 source spare 代替）。
  - Setup：`setup_peak = prepared_input + plan_config +
    max(raw_init, raw_simultaneous)`；compose 顺序无关。`for_layout`/
    `for_points`/`with_prepared_input` 零元数据调用保持兼容。
  - Runtime：`retained_step_owner_bytes` 含同一 `plan_config`；B1 /
    split-batch / fixed-view 经同一方法。
- **生命周期**：prepare 后保存 Copy budgets/seed 并 `drop(request)`（释放
  dataset/config_path/eval_mode 等）。`try_new` 在 model/sampler 前 drop 临时
  `plan_loaded`；plan.validate/digest 瞬时峰值仍明确未覆盖。bridge 在
  Started/batch 预检前扣除 live prepared+plan_config，transcript 独立扣减。
- **Formal 两阶段**：GPU 前用 input+pre-plan material+setup 初拒（百万容量仍
  提前拒绝）；unknown/preset **move** 进 plan 请求后释放。真实 capability 与
  plan 构造后按实测 owner clone / outer `effective` 做完整 setup admission，
  再发**唯一** `SetupAdmitted`（含 `plan_config_bytes` /
  `outer_config_bytes`），随后 bridge/model。外层 `effective_config` 在
  bridge 期间独立从 available host 扣除一次。aux/unsupported 拒绝顺序不弱化。
- **仍在账外**：loader 任务/容器元数据、parse/prepare 瞬时峰值、
  plan.validate/digest spike、allocator/RSS、Arc/BTree 节点、步内
  render/loss/update、appearance/growth/persistence。512 MiB、legacy
  schema/checkpoint/worker 路径不变。P5-F02 当前，FT1 开放。

Cursor focused 检查日志：`artifacts/cursor-ft1-retained-plan-checks.log`、
`artifacts/cursor-ft1-retained-plan-review-checks.log`、
`artifacts/cursor-ft1-retained-plan-final-checks.log`（完整 GPU verify / Truck
由独立审核执行后记录）。

## 常驻计划与配置切片独立验收

2026-11-17，Cursor 完成 Rust 编码和审查修正；Codex 独立执行本节验证。
代码基于 `bf62618`，仍未提交、未合入。历史 `plan.rs`、`worker.rs` 和
`tests/prepared_training.rs` 无新增差异；schema、digest 和旧入口语义保留。
定向检查保留首轮编译/测试/clippy 失败及修复证据，最终定向套件与
all-targets clippy 均通过。独立审查补齐了 compose 顺序、实际 clone 容量、
request/unknown/preset 生命周期、material inline headers，以及在所有
live material 已可容纳时仍因 header scratch 差一字节而提前拒绝的反例。

最终完整门禁（`REFERENCE_ROOT` 为固定 pin 的本机参考 checkout，
`TRUCK_ROOT` 为 FT0 使用的归档 Truck 数据根）：

```sh
env -u CARGO_TARGET_DIR \
  SPIRULA_REFERENCE_REPO="$REFERENCE_ROOT" \
  SPIRULA_REQUIRE_RENDER_GPU=1 \
  SPIRULA_TRUCK_DATASET="$TRUCK_ROOT" \
  cargo run --offline -p spirula-xtask -- verify
```

退出 **0**，**9/9、320.1 s**；workspace tests 304.1 s、clippy 7.6 s。
310 fixtures / 13 formats、75 features / 141 docs / 1000 links；真实 GPU
为必需条件。参考源码身份为 `9a24f09927944a795e7ba1bd8243a625bf419479`，
本次 verify 的 build/binary 认证仍按原输出标为未认证；不替代 FT0 冻结证据。
日志 `artifacts/ft1-retained-plan-final-verify.log`，SHA-256：
`50247d03ab35b2a91539d18c79ae17b4ee7f78d06c5eebd3f3055a8e91c44f54`。

以 `env -u CARGO_TARGET_DIR -u CARGO_BUILD_TARGET cargo build --offline
-p spirula-cli --bin spirula` 确认最终 CLI，退出 0；binary SHA-256：
`dc5ad9d34d3ef8fba067aa9041f4584bc6f40d8c568e342351e2c8cd5e9282d6`。
正式入口复跑：

```sh
target/debug/spirula train \
  --dataset "$TRUCK_ROOT" \
  --config artifacts/truck-formal-absent-aux-config.json \
  --steps 2 --seed 42 --eval-mode interval --eval-interval 8
```

退出 **0**、stderr 为空；SetupAdmitted → Started(Gpu) → 两次 commit →
Finished。原尺寸 979×546、251 帧、219 train / 32 held-out；cap64/SH2，
LR horizon=30000，三个辅助输入字段省略并保留默认 true。配置 SHA-256：
`7f8679e502ed1a787e61a59f94c9b9219cd40a9843b16645ee652bdc43f9c4f1`。

| SetupAdmitted 分项 | 字节 |
|---|---:|
| prepared input | 81127268 |
| owner plan/config/prepared-digest | 50321 |
| outer effective_config（独立扣除） | 2204 |
| model initialization peak | 1123368 |
| model / optimizer / lifecycle retained | 9728 / 20736 / 21056 |
| sampler peak / trace sink | 17584 / 14464 |
| owner setup peak | 82300957 |
| owner setup + outer config | 82303161 |
| allowed host / device（各自） | 536870912 |

step1 frame239、loss `0.5393694250784759`、SH0；step2 frame149、
loss `0.5685112160532064`、SH1；splats64。Finished.elapsed_ms=`3923` 仅为
bridge 时间，不是端到端耗时。保持实际浮点输出，不宣称跨次位级确定性。
Prepared digest 仍为
`4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`，
Plan digest 仍为
`e2e6b97a58f69f8f9f868750bf928002c3f42588251920f1b041b88f95b0cb5c`。
日志 `artifacts/truck-formal-retained-plan-two-steps.*`，stdout SHA-256：
`a84b721278519ebc263d9dc24518d2d8d75c5a13952158952fd13ddfcedafdbe`。

同一 CLI 的百万容量 FP32/SH3 配置
`artifacts/truck-formal-entry-budget-config.json`（SHA-256：
`a5ddca6f35294a1bee8d9668847c1b7c400785344094b3435250fbcd2df82dad`）
在 SetupAdmitted / GPU / 模型前退出 **1**，stdout 为空。
初步 setup 峰值 **805162148 > 536870912**，其中 input=`81127268`、
pre-plan material=`2256`；此时未构造真实 plan，不能把该下界称为完整
plan/runtime 峰值。保留 init/model/optimizer/lifecycle/sampler/trace 与
source/count/capacity 的分项诊断；stderr SHA-256：
`d6298a6a2ed8aa0871e392b82d2ea4c442e267ca0e053154109db34e51fad87d`，
日志 `artifacts/truck-formal-retained-plan-budget-rejection.*`。

不传 config 的默认 medium 仍在输入/GPU/模型前以
`rejects quantized optim` 退出 **1**，stdout 为空；日志
`artifacts/truck-formal-medium-retained-plan-rejection.*`，stderr SHA-256：
`40cf46cb145f73fef6e350e8b0e68b732ee6b20b51ba02b398560ddd36cf3321`。

未提高预算；两步受限配置不提升默认 medium 的训练/质量/评估/导出验收，
P5-F02 保持当前。

## 生命周期预算实现

Cursor 完成主要实现后，经独立审查修正以下路径。主机/设备上限仍各为
`536870912` 字节；计费是受管 typed payload 上界，不是 allocator/RSS 实测，
不包含 opaque BTree 节点、Arc 控制块、线程栈及驱动内部存储。
完整分阶段契约见 [owner memory admission](owner-memory-admission.md)。

| 路径 | 分配前准入与容量控制 |
|---|---|
| 配置文件/JSON | `load_train_config_budgeted_cancel` 在同一文件 handle 上读取 metadata，按准入长度精确 reserve，逐块取消检查并读取额外一字节拒绝增长。`train_config_document_parse_bound_bytes` 无分配扫描，涵盖树、source、默认/用户字符串双份、root slots、seen keys；实际 String/Vec 使用 exact reserve |
| 配置提取/输出 | `into_training_parts_budgeted` 先释放 source/baseline，按输入 entries capacity、移动的 unknown capacity、输出 Vec 和显式键计费；canonical 输出先计数再 exact reserve。Unicode 按 UTF-8 字节、浮点含最小 subnormal、向量含三个 `i32::MIN`；数值 fragment 使用固定栈格式化 |
| CLI/strategy | 默认构造、CLI 覆写/显式键在分配前准入；dataset path 移动而非复制。`strategy_budgeted` 复用原 preset/macros，按字段 codec 恢复 explicit 值，逐阶段准入副本与解析 scratch；原 `strategy.rs` 与 field-ledger fixture 字节保持不变 |
| COLMAP | `ParseMem` + `read_table_then_retain` 让上一张表的 retained 载荷与当前 raw file 重叠计费；raw file exact reserve 并核对 capacity |
| Prepare | `PreparedDataset::prepare_budgeted` 在扫描前计入 parsed 输入、frame-content backing 与实际 64 KiB hash scratch；外层 material/path/load-config 先扣除，parsed 输入只计一次 |
| Plan | canonical 输出先准入再生成临时文本，用无分配 JSON bound 扫描其验证峰值，再准入 resolver 的实际类型、consumer 静态字面量/已解析文本、能力目录、配置/unknown 副本。Digest streaming 只需排序索引 backing 与 64 字节 hex，不构造整份 `Value` 树 |
| 完整性检查 | formal 在 SetupAdmitted 前准入；owner 在验证前扣除 prepared 输入与 plan/config。小 fixture 的解析峰值可高于 model setup，startup 预算取两阶段最大值；保留独立 setup 精确/少一字节分项测试与实际 constructor startup 精确/少一字节测试 |
| Loader | 私有 BTree 按 occupied typed entries 计费，不扩展旧 COLMAP `BTREE_ENTRY_OVERHEAD`。上界涵盖全部帧最小 RGB、cache turnover、pending/failure/history、exact deque/worker backing、`Inner`/loader typed shell 与返回路径 |
| Step/trace | 解码前预留 cache/in-flight envelope；独占同步 B1 返回后按 quiescent cache + owned RGB/path 与训练图同时计费。Trace workspace 的 ID Vec、占用 map/set、in-flight/pending shell 与 sink 分开计费 |

回归覆盖精确/少一字节、overflow、取消、大字符串、嵌套/指数/转义键、
非法 JSON 的历史错误消息，以及确定性的配置文件增长。八种 preset 的 bounded
展开与历史实现逐值一致。未增加 Python 评测工具，未改写历史 schema/digest 或
默认 `TrainingWorker`；未引入 FT2–FT7 的调度、appearance、增长、量化或保存。

补文档后的 docs/fixtures 复查日志为
`artifacts/ft1-retained-plan-final-docs.log` /
`artifacts/ft1-retained-plan-final-fixtures.log`。

## 缓存压力修复前的独立门禁与正式入口

以下记录当轮生命周期修正后的完整门禁及两步通过证据。随后延长到 48 步，
在第 37 步暴露 cache 与计算阶段的动态预算竞争；本轮证据不能关闭该缺口。
代码仍基于 FT0 `bf62618` 的独立 worktree，未提交、未合入；没有新的合并提交。
环境为 macOS 27.2.1（26B131）、rustc 1.99.0
（b940084d7，2026-09-28）、Apple M5 Max / Metal，wgpu 30.0.1。
真实设备报告为 `artifacts/ft1-final-gpu-diagnose.log`，枚举一个适配器并选中
Apple M5 Max；未使用 `host_test` 或主机替代 GPU。

### 完整门禁

在外部设置固定参考目录 `CPP_ROOT` 和原始 Truck 目录 `TRUCK_ROOT` 后执行：

```sh
env -u CARGO_TARGET_DIR \
  SPIRULA_REFERENCE_REPO="$CPP_ROOT" \
  SPIRULA_REQUIRE_RENDER_GPU=1 \
  SPIRULA_TRUCK_DATASET="$TRUCK_ROOT" \
  cargo run --offline -p spirula-xtask -- verify
```

退出 **0**，**9/9、334.1 s**，workspace tests **317.8 s**、clippy **10.2 s**；
310 fixtures / 13 formats、75 features / 141 docs / 1002 links。
参考源码身份为 `9a24f09927944a795e7ba1bd8243a625bf419479`，1837 个 tracked
文件；本次 verify 的参考 build/binary 认证仍按输出标为未认证，C++ 正式构建与
三轮完整训练证据沿用 FT0。本切片不新增 C++ 或 Python 评测工具。

本轮日志 `artifacts/ft1-final-lifecycle-verify-r3.log`，SHA-256：
`237e15846ad9d6157aaf1ecf04313bd2d603b710bb3e8d318525566c6ea00c6d`；
同名前缀 `.exit` 为 `0`。先前失败日志原样保留：
`ft1-final-lifecycle-verify.log` 为旧 source-ledger 哈希和桥接诊断顺序失败；
`ft1-final-lifecycle-verify-r2.log` 为新解析阶段超过旧小 fixture 模型 setup
预算的四项边界失败。修正生产扣减/检查顺序，保留原策略文件，并分别验证
model setup 与整个 startup 边界后通过本轮门禁，没有放宽预算或删除失败证明。

### 本轮 CLI 与两步

独立执行：

```sh
env -u CARGO_TARGET_DIR -u CARGO_BUILD_TARGET \
  cargo build --offline -p spirula-cli --bin spirula
target/debug/spirula train --dataset "$TRUCK_ROOT" \
  --config artifacts/truck-formal-absent-aux-config.json \
  --steps 2 --seed 42 --eval-mode interval --eval-interval 8
```

构建/运行均退出 **0**。Binary SHA-256：
`aaf5d78b3c5572b7b3817b2601487ef86a472099391237e3a914b09ded4c88c1`。
源码文件哈希清单 `artifacts/ft1-final-r3-source-files.sha256` 的 SHA-256 为
`ebe12b7760aa6848388c3d177bfc704044a6542a58579febea64eebb5e0136aa`。
构建日志为 `artifacts/ft1-final-lifecycle-cli-build-r3.log`。

输入为原有 979×546 JPEG、251 帧、219 train / 32 held-out。配置仍为 cap64 /
SH2，LR horizon=30000；省略的三个 `load_*` 字段保留默认 true。
配置 SHA-256：
`7f8679e502ed1a787e61a59f94c9b9219cd40a9843b16645ee652bdc43f9c4f1`。
Prepared digest 仍为
`4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`；
两步 Plan digest 仍为
`e2e6b97a58f69f8f9f868750bf928002c3f42588251920f1b041b88f95b0cb5c`，
与历史相同配置的摘要保持一致。

| SetupAdmitted 分项 | 字节 |
|---|---:|
| prepared input | 81127268 |
| owner plan/config/prepared-digest | 47635 |
| outer effective_config（独立扣除） | 2204 |
| model initialization peak | 1123368 |
| model / optimizer / lifecycle retained | 9728 / 20736 / 21056 |
| sampler peak / trace sink | 17584 / 14464 |
| owner setup peak | 82298271 |
| owner setup + outer config | 82300475 |
| allowed host / device（各自） | 536870912 |

精确预留 canonical 输出后，plan/config 的实际容量较上轮下降 2686 字节，
未改变 canonical 字节、计划摘要或配置。事件为 SetupAdmitted → Started(Gpu) →
两次 StepCommitted → Finished；step1 frame239、loss `0.5393694250784759`、
SH0；step2 frame149、loss `0.5685112427154401`、SH1；splats64。
Finished.elapsed_ms=`3836` 是 bridge 时间，不是端到端或性能门禁。
日志 `artifacts/truck-ft1-final-two-steps.*`，stderr 为空，stdout SHA-256：
`427ef9d905f4e96897a21ba1b68db6b88031dd6210703b1da1fe98ccf6dedd4c`。

### 48 步压力复现（未通过）

使用同一 binary、输入、配置、seed 与 interval-8，只把 `--steps` 改为 `48`。
前 **36 次提交**成功且消费 36 个不同原图；第 37 步前向返回后，cache 增长
使默认 loss 图的 host remainder 变为 `334740146`，小于所需 `335746332`。
随后发出 `Failed(after_steps=36, code=SP-GPU-004)`，退出 **1**，
没有 `Finished`。这证明短跑与全量回归尚未覆盖长程 cache 压力。

失败日志原样保留在 `artifacts/truck-ft1-final-forty-eight-steps.*`，
stdout SHA-256：
`a4104b3aec8a6ce3f99c5221cdbd73d44995ad5e282043b63e9067a1d38c0d8e`。
后续修复在 loss 分配前按阶段需求回收可丢弃、未被外部 pin 的 LRU RGB cache；
保留 metadata、owned RGB 和剩余 cache 的计费，只以实际释放容量增加余量，
不提高 512 MiB 上限或改写有效配置。

## 缓存压力修复与最终验收

Cursor 实现 `trim_quiescent_cache_to_retained_payload` 与 B1 loss 阶段回收，
独立审查补齐取消/错误传播、checked 字节算术、有限 LRU 扫描及实际 drop 后
计费。只有 queue/pending/in-flight 全空时允许 trim，跳过被外部 pin 的 Arc；
metadata/deque backing 不回收、不抵扣，目标未达到时报告实际字节拒绝。
CPU/GPU 默认 loss 在分配前计算 `loss_live + loss_peak`，只在可回收 cache
覆盖缺口时淘汰 LRU；以实际释放容量更新后续 loss/score/backward/update
的 host remainder。split-batch 保留原保守包络，未改变 sampler、loss 或配置。

定向回归 **5 个 quiescent 单测、11 个 bounded-loader 集成测试、1 个 B1
credit 单测全部通过**，workspace all-targets/all-features Clippy 通过。
覆盖 busy/cancel/pinned 拒绝、精确释放、owned RGB 内容及 schedule 不变；
9 张别名帧、三个 epoch 的集成测试重复消费并跨 cache 周转。
日志为 `artifacts/ft1-cache-trim-unit-tests.log`、
`artifacts/ft1-cache-turnover-regressions.log`、
`artifacts/ft1-cache-credit-regression.log` 和
`artifacts/ft1-cache-fixed-clippy.log`。

### 原尺寸 Truck 48 步

同一原始输入、配置、seed 与 interval-8，重新构建后执行：

```sh
target/debug/spirula train --dataset "$TRUCK_ROOT" \
  --config artifacts/truck-formal-absent-aux-config.json \
  --steps 48 --seed 42 --eval-mode interval --eval-interval 8
```

退出 **0**，stderr 为空，**48 个 StepCommitted、48 个不同帧、一次 Finished**，
全部 loss 有限，splats 始终为 64；第 48 步 frame15、loss
`0.29552301863021924`、active SH2。Finished.elapsed_ms=`95354`，只记录
bridge 耗时，不作为质量或性能门禁。默认 cache 64 MiB 最多容纳 41 张该尺寸
RGB，因此 48 步既越过原第 37 步失败点，也覆盖累计输入超过 cache 容量的压力；
精确淘汰与采样不变由上述定向回归核对，CLI 不新增 cache 观测事件。

日志 `artifacts/truck-ft1-cache-fixed-48.*`；stdout SHA-256：
`2687b02345eb5ee93078b487ee16dfe46c0f20d0f7aebcf70dac037cea3e2076`。
Prepared digest 仍为
`4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`，
48 步 Plan digest 仍为
`6802852268511aa63393061b90d92370b125587201648a166407b887583f6de6`，
与失败构建的相同命令一致。48 步 setup 的 plan/config 比两步多 2 字节
（`47637`），owner setup 为 `82298273`；输入和其它分项不变。

最终 CLI SHA-256：
`cc66da65c68dc9e1487f4d84547fa1f7fe3f473ce5b40702511a105f88c3e244`；
构建日志 `artifacts/ft1-cache-fixed-cli-build.log`。
源码清单 `artifacts/ft1-final-r4-source-files.sha256` 的 SHA-256：
`a9cf63a44b84118daff54a86bcb1d40fa72f5bef7a10f032cabce92924b9cbe1`。
该清单包含 tracked 与未跟踪的 Rust/tool/Cargo 源文件，文档不参与。

同一最终 binary 再跑 `--steps 2` 退出 **0**，stderr 为空，两个 commit 后
一次 Finished。两步 setup 各分项与缓存修复前记录一致（owner setup
`82298271`、plan/config `47635`、outer config `2204`）；
Prepared/Plan digest 也保持一致。step1 frame239、loss
`0.5393694250784759`、SH0；step2 frame149、loss `0.5685112407478139`、
SH1。Finished.elapsed_ms=`3911`，不要求跨次浮点位级或耗时一致。
日志 `artifacts/truck-ft1-final-r4-two-steps.*`，stdout SHA-256：
`875df5e06d9a9ad2f86d5ce48d6c3ce1d67cc5eeca761b0c8903b55a65bef8ed`。

### 最终构建拒绝反例

同一 binary 重跑百万容量 FP32 配置与无 config 的默认 medium，两者均退出
**1**，stdout 均为空。百万容量在 GPU/模型前列出
**805162148 > 536870912**（prepared input=`81127268`、
pre-plan material=`2256`），仍保留 source/count/capacity 与各 owner 分项；
默认 medium 在输入/GPU/模型前报
`native model owner rejects quantized optim in this slice`。
日志分别为 `artifacts/truck-ft1-final-r4-capacity-rejection.*`、
`artifacts/truck-ft1-final-r4-medium-rejection.*`；stderr SHA-256 分别为
`d6298a6a2ed8aa0871e392b82d2ea4c442e267ca0e053154109db34e51fad87d`、
`40cf46cb145f73fef6e350e8b0e68b732ee6b20b51ba02b398560ddd36cf3321`。
这证明受限配置的准入和拒绝边界，没有把默认 medium 的后续能力标为完成。

### 最终完整门禁与完成边界

缓存修复与 48 步通过后，使用本页同一完整门禁命令，显式要求真实 GPU、
固定参考源码和原始 Truck，移除 `CARGO_TARGET_DIR` 覆写后独立运行：
`cargo run --offline -p spirula-xtask -- verify`。退出 **0**，
**9/9、319.2 s**，workspace tests **302.8 s**、clippy **8.1 s**。
310 fixtures / 13 formats、75 features / 141 docs / 1006 links；
reference、policy、fmt、check、test、clippy 和 diff 全部通过。
源码参考仍为 `9a24f09927944a795e7ba1bd8243a625bf419479`、1837 文件；
verify 只认证参考源码，C++ 构建及完整训练沿用 FT0 冻结证据。

日志 `artifacts/ft1-final-lifecycle-verify-r4.log`，SHA-256：
`19512dedd931db86d4718f0e32016a2e5562961f5c047cfa5d8379359b5d3e52`；
同名前缀 `.exit` 为 `0`。最终源码清单逐项核验通过，CLI 哈希与 48 步、
两步和拒绝反例一致；完整门禁后仅同步文档，不再修改 Rust。

FT1 的正式原生入口、真实设备能力、共同划分、可执行默认数据子集与受管
typed payload 生命周期预算完成；48 步原尺寸训练及明确分项拒绝满足出口。
主机/设备仍各 512 MiB，范围与排除项按本页契约，不声称进程/RSS 峰值。
后续 FT2 接入完整参考初始化/调度、渐进预算与 `max_batch_per_epoch`；
FT3–FT7 完成其余默认策略、增长、量化、评估和保存，FT8 才验收默认 medium
30000 步及质量。代码在 `432dc0c` 快进进入 `main`，P5-F02 全局状态保持当前。
集成复跑完成全部 48 步，百万容量继续按 `805162148 > 536870912` 分项拒绝。
真实 GPU 完整 `verify` 共 9 项通过，用时 271.3 秒。日志为
`artifacts/ft1-integration-{truck48.stdout,capacity.stderr,verify}.log`。

收尾同步 project-plan、phase README、根 README、路线图、第一里程碑和能力
矩阵后，`xtask docs` 通过（75 features / 141 files / 1013 links /
26 error codes），`xtask fixtures` 通过（310 files / 13 formats），
`git diff --check` 通过。日志为 `artifacts/ft1-final-r4-docs.log`、
`artifacts/ft1-final-r4-fixtures.log`、`artifacts/ft1-final-r4-diff-check.log`。
主 checkout 保持干净，FT0 两份冻结契约、历史 strategy reader 与 fixtures
均未修改。

## 默认 Truck 输入元数据补充

参考 `9a24f09927944a795e7ba1bd8243a625bf419479` 的 `ImageFile.cpp`
仅从 EXR/TIFF 读取颜色声明。JPEG 按 `TrainerCore.cpp::resolve_color` 使用
Rec.709、非线性 sRGB，未设置的 splat 颜色继承图像。`DatasetCommon.cpp`
在全部 JPEG orientation 为 1 时返回空数组，`PostSplit.cpp` 的
`warp_spherical_to_pinhole` 对 pinhole 不触发。

配置化入口只在实际 COLMAP 输入证明成立后使用等价配置。颜色回退限于 JPEG，
EXIF `orient` 只接收没有 EXIF APP1 的 JPEG，球面 warp 默认项只接收
pinhole。元数据检查使用与 `PreparedDataset` 内容摘要一致的 JPEG 字节，
并在 GPU 准入前完成。显式颜色、RGB8 源文件验证及活性预处理拒绝继续生效。

固定 C++ EXIF 解析器检查 251 张 Truck JPEG，EXIF APP1 和非 identity
orientation 均为 0。Rust CPU 专项通过 Truck 219/32 划分、JPEG/RGB8
准入、活性 EXIF、球面相机及内容变化拒绝。配置化入口的默认 medium
配置 guard 专项通过。

### M2.3 COLMAP EXIF `apply` CPU 切片

固定版本 `9a24f09927944a795e7ba1bd8243a625bf419479` 在
`src/data/parsers/DatasetCommon.cpp:45` 只对 JPEG 文件名读取 orientation。
`src/data/parsers/ColmapParser.cpp:847` 的 `orient` 用于归一化计算，`apply`
记录每帧顺时针圈数。`ColmapParser.cpp:916` 和 `DatasetCommon.cpp:638`
用转后探测尺寸匹配重建相机，按对应轴比例缩放焦距和主点。
`ColmapParser.cpp:938` 保留 c2w。`src/data/DataManager.cpp:377`
和 `:420` 用圈数转 RGB，忽略镜像，然后按相机尺寸决定是否 resize。

配置化入口接收无畸变 pinhole 的原生 RGB8 JPEG，要求固定分辨率、旋转后尺寸
等于 COLMAP 相机声明尺寸。这一档的内参和 c2w 保持原值，输入前置阶段绑定已验
哈希的编码文件、相机元数据和旋转计划。执行配置将已消费的 `apply` 记为
`none`，配置报告保留 `apply`。训练取样与留出评估在同一个 prepared RGB
解码边界使用该计划。
逐图元数据峰值计入编码长度和 64 KiB 校验 scratch。非零圈的解码预留另外计入
一个完整 RGB8 目标缓冲，返回与缓存预算仍只计一份 RGB8。

转后尺寸不同的组合继续拒绝。存储 `3×2` JPEG 的 tag 5 将像素转成 `2×3`。
若相机仍声明 `3×2`，C++ 会将结果 resize 为 `2×2`，并以 `2/3` 缩放
`fx` 和 `cx`。当前 CPU 切片要求这张图的相机声明为 `2×3`。
存在 Exif 子 IFD 或重复 Orientation 条目时也拒绝，因为 C++ 的递归与后续条目
可能覆盖 IFD0 先读到的值（`src/sfm/core/Exif.h:225`）。
有源 mask、开启的 depth/normal supervision、渐进分辨率、非 JPEG 和非无畸变
pinhole 也不在准入范围。需要应用到场景归一化的非 identity `orient`
仍由现有准入拒绝。

`colmap_exif_apply` CPU 回归使用非方形 tag 5 JPEG，逐像素验证只旋转，
核对 train/eval、原始内参和 c2w、身份摘要与同长度文件替换拒绝，并分别验证
元数据和解码预算的精确边界。`configured_colmap_exif_apply` 验证真实配置化入口
在 GPU setup 前拒绝非 JPEG 和渐进分辨率。GPU 与全量 verify 未执行。

### M2.3 COLMAP 固定分辨率 CPU 切片

固定 C++ `9a24f09927944a795e7ba1bd8243a625bf419479` 在
`src/app/TrainerCore.cpp:989` 和 `:2016` 向训练和留出解析传递同一个
`train_resolution_divisor` 与 `downscale_rounding_mode`。`TrainConfig.h:168`
声明除数为 `float`，`TrainConfigJson.h:41` 与 `src/data/JsonField.h:51`
按字段类型读取显式覆盖，
`src/data/parsers/DatasetCommon.cpp:658` 将该值转为 `double` 后直接相除。
固定 C++ 的 JSON CPU 检查保留了显式 `2.5` 和 `ceil`。每轴先取相机声明尺寸和探测尺寸的较小值，再独立
执行 `floor`、`ceil` 或正数半值向上 `round`，最后保证至少为 1 像素。
`:674` 使用整数结果与原相机声明尺寸的实际比例缩放每轴焦距和主点。
`src/data/DataManager.cpp:272`、`:311` 和 `:420` 对缩小的 RGB8 使用
按覆盖面积加权的盒式平均，逐通道舍入到最近整数。

配置化 Rust 路径接收声明尺寸与源尺寸完全一致的 COLMAP `PINHOLE` 或
`SIMPLE_PINHOLE` RGB8 JPEG/PNG。保留原始分割、相机 ID 和位姿，为所有
已选择帧准备相机和 RGB 缩放计划，报告保留原配置除数。`0` 和 `1` 走原路径，
固定缩放接收有限 `>1`，其余值保持拒绝。需要额外相机尺寸拟合的输入、
EXIF `apply`、渐进分辨率及开启的 depth/normal supervision 继续拒绝，
活动 mask 仍走现有准入门。固定 C++ 会先做 EXIF 像素旋转再缩放
（`DataManager.cpp:422`），当前入口显式拒绝该组合。

`colmap_fixed_resolution` 回归覆盖 `5×3 / 2` 的 floor 结果 `2×1`、实际内参
比例 `2/5` 和 `1/3`，以及训练与留出相同的面积滤波结果。用固定 C++
`DataManager.cpp:230` 的原始 CPU 模板运行同一组输入，输出 `[8, 10, 11, 32, 10, 11]`。
Rust 回归还覆盖 JPEG、分数除数、三种取整、最小 `1×1`、文件替换拒绝及预算边界。
冷解码预留编码长度、
源 RGB8 与 64 KiB 校验 scratch 的较大值，再加发生缩放时的目标 RGB8。
缓存只计输出 RGB8。I/O 定向回归通过。应用回归
`configured_colmap_fixed_resolution_consumes_fraction_and_rejects_exif_apply`
在 `CARGO_BUILD_JOBS=1` 的定向 CPU 测试中通过，覆盖显式 `2.5` 的配置消费、
prepared RGB 读取和 EXIF `apply` 组合在 GPU 设置前的拒绝。
