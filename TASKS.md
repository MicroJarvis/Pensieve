# Spirula 开发任务队列

本轮覆盖 P5 训练、P6 共享入口和 P9-F02 配对回归。状态以 `docs/project-plan.md` 为准。
遵循 `AGENTS.md`、`docs/architecture.md`、`docs/agent/architecture-rules.md` 和
`docs/agent/feature-definition-of-done.md`。保留现有九个 crate、公开契约、CPU 参考、fixture 与差分容差。
架构蓝图仍是提案，不预设新 crate、trait 或资源模型。

**C15 第十一轮按 e851 复判通过，C16.01 候选清单待同版独审。** T07 暂停。后续顺序为 C16 → T07 → T08–T32。
这里的 P0–P8 仅指[计算架构提案](docs/research/rust-training-compute-architecture.md)第十章的优先级。
本清单安排验证顺序，未批准新接口，也未改变项目阶段。

T01–T06 的勾选来自训练分支的连续提交 `5973a89`、`46d4ddd`、`98f7aad`、`427ce3e`、`9756b22`、`235b7e3`。
C00–C11 沿用训练分支 `da8149d` 的专项记录。主线 `5f03e1f` 包含训练执行契约和新版 `AGENTS.md`，
该版本的队列仍从 C00 开始。执行 C12 前在独立工作树核对 `git merge-base --is-ancestor da8149d HEAD`
和 `git merge-base --is-ancestor 5f03e1f HEAD`，确认本清单、两边的架构增补、C11 代码及证据共存。
等价移植须逐项核对差异和验证记录。不要在缺少实现的分支补勾。

## 执行与门禁

1. 在独立 worktree 确认本版 `AGENTS.md` 和 `TASKS.md` 均存在。每轮只执行首个未勾选项。
   先核对 C++ 行为、现有实现和历史证据，再补缺口。已有实现满足要求时提交复验或回归证据即可。
   V01 独立跟踪，不参与主线选取。真实 GPU 测试和基准串行运行。
2. Rust 路径相对仓库根，花括号列出同目录文件。C++ 路径相对固定提交
   `9a24f09927944a795e7ba1bd8243a625bf419479`，仅作行为对照，禁止接入 Rust 构建或运行时。
3. 每项在当前 worktree 根目录准备下方环境，执行所列专项命令和 **G**。
   标有 **R** 的任务在同一 shell 先运行 R，再运行专项和 G。
   检查参考身份、实际 GPU、测试数量。跳过必要检查、零用例或缺少必需环境均保留未完成状态。
   按任务归档命令、提交、两端 binary SHA-256、有效配置、设备/backend、输入与划分摘要、seed、日志和产物。
4. 锁定接口或借用检查阻断时立即写 `BLOCKERS.md` 并停止。同一问题连续修复超过 5 次仍失败也照此处理。
   门禁通过后才勾选，同步项目计划、phase README、能力矩阵和根 README。复核
   `cargo run -p spirula-xtask -- docs`、`git diff --check` 和 `git status`，独立提交 `feat(<scope>): complete <TASK_ID>`。

**工作树环境**　部分测试将 `CARGO_MANIFEST_DIR` 编入二进制。使用本工作树专属 `target`，避免命中旧工作树的 fixture 路径。
`tools/xtask/tests/p4_f06_review.rs` 内部构建后固定从 `target/debug` 取包，另设子目录会使干净工作树缺少二进制。

```sh
export SPIRULA_FIXTURES="$PWD/fixtures"
export CARGO_TARGET_DIR="$PWD/target"
export RUST_TEST_THREADS=1
```

**R · 固定参考与真实设备**　指定固定提交的干净 checkout。邻库 HEAD 不匹配时使用独立副本。
源码检查不认证 binary，直接配对另核对构建身份。

```sh
export SPIRULA_REFERENCE_REPO="${SPIRULA_REFERENCE_REPO:?请指定固定参考 checkout}"
export SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- baseline --repo "$SPIRULA_REFERENCE_REPO"
```

**G · 每项必跑**

```sh
cargo fmt --all -- --check
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo run -p spirula-xtask -- verify
```

**失败边界**　容量预检先于写入和发布。提交前取消或可恢复拒绝不推进 sampler、模型和步龄。
只有确认旧状态完整才允许重试。不可回滚的原地写入后失败必须终止本次运行。设备丢失后重建 context，
按恢复契约启动新运行。提交完成前不得复用资源或归还预算。

## 第一阶段 · 默认训练路径与 FT8

按 `docs/phase-5/cpp-training-implementation-parity.md` 的优先级执行。T04、T05 先跑短程，再固定 Truck Q0 输入，
关闭 profiler，串行执行 Release 正反序各 3,000 步 A/B。记录总耗时、热步均值与 P95、同步及传输、
留出 PSNR/SSIM/L1。独立采集内核剖析，按整步收益决定是否采用候选。

- [x] **T01: 打通默认 medium 的 Q1 常驻准入**
  - 目标与路径　`crates/spirula-application/src/{configured_native_train,native_owner_bridge}.rs`、`crates/spirula-train/src/{native_model_owner_step,native_resident_window,native_quant_storage}.rs`。
  - C++ 参考　`src/core/Tensor.h` 的量化布局、`src/engine/EngineOptim.cpp` 的设备更新。
  - 验收　复用 packed SH、moments 和设备梯度。未设置 `SPIRULA_RESIDENT_LEVEL1` 时，正式入口中满足 B1、预算、发布和调度条件的步骤实际常驻，`gpu_work.retained_optimizer_device_bytes > 0`。用受控样例验证准入、预算拒绝和 staged 对照，记录默认调度每步回退原因。R + `cargo test -p spirula-train --test native_level1_codec --test native_resident_loop`、`cargo test -p spirula-cli --test train_configured_native` + G。

- [x] **T02: 衔接 Q1 常驻和默认噪声、裁剪与 refinement**
  - 目标与路径　`crates/spirula-train/src/{native_training_schedule,native_model_owner_step,native_owner_refinement,native_resident_window,native_training_worker}.rs`。
  - C++ 参考　`src/engine/EngineTrainStep.cpp`、`src/engine/EngineDensify.cpp` 的调度与更新顺序。
  - 验收　不关闭默认功能。覆盖噪声切换、硬裁剪与首次 refinement 前后，核对模型、评分、RNG、步龄和恢复常驻的时点。按 `docs/phase-5/default-medium-diagnostic-20261207.md` 复跑 72 步和 32 张评估，逐步核对常驻字节、`resident_fallback_reason`、提交、等待和映射。全程 staged 或逐步全量往返不通过。R + `cargo test -p spirula-train --test native_training_schedule --test native_training_worker` + G。

- [x] **T03: 验证 Q1 跨增长重绑定与回滚**
  - 目标与路径　`crates/spirula-train/src/{native_model_owner_step,native_resident_window,gpu_level1_codec,gpu_native_update}.rs`、`crates/spirula-gpu/src/resource.rs`。
  - C++ 参考　`src/core/Tensor.h`、`src/engine/EngineDensify.cpp`、`src/engine/EngineOptim.cpp` 的槽迁移与分块更新。
  - 验收　复用 255→262→269 回归，在真实 GPU 上至少跨两次增长并验证扩容重绑。相同 f32 输入的 packed 字节、bounds、尾块和空槽精确一致，步龄随槽迁移。注入预检、提交与发布失败。补百万高斯短诊断、峰值和传输记录，稳态不保留多余全量 host FP32 镜像。R + `cargo test -p spirula-train --lib` + G。

- [x] **T04: 验证 Q0 设备评分和反向同步合并**
  - 目标与路径　`crates/spirula-train/src/{native_model_owner_step,native_resident_window,gpu_rgb_loss,gpu_ssim_loss}.rs`、`crates/spirula-render/src/{gpu_raster_score,gpu_raster_vjp}.rs`。
  - C++ 参考　`src/engine/EngineLoss.cpp`、`src/engine/EngineTrainStep.cpp`、`src/backend/vulkan/kernels/PerPixelLoss.cpp`。
  - 验收　复用 `SPIRULA_DEVICE_ONLY_SCORES` 和 `SPIRULA_DEFER_RASTER_VALIDATION` 候选，验证默认准入。无主机消费者的基线热步以提交、等待、映射各 4→3 次和少读回约 6.14 MB 为目标。覆盖 refinement、deficit、多帧评分及取消，核对评分、梯度与一步更新。执行 Q0 A/B。R + `cargo test -p spirula-train --test native_batch_score --test native_score_map` + G。

- [x] **T05: 按整步收益选择 Q0 光栅反向实现**
  - 目标与路径　`crates/spirula-render/src/{gpu_raster_vjp,gpu_projection_vjp}.rs`、`crates/spirula-render/shaders/{raster-vjp.wgsl,raster-vjp-subgroup.inc.wgsl}`。
  - C++ 参考　`src/kernels/raster/RasterizationEval3DBwd_kernel.cuh`、`src/backend/vulkan/kernels/IntersectTile.cpp`。
  - 验收　复测已有 ballot、shuffle 与基线，核对设备能力、候选顺序、梯度和评分。覆盖 8/16 px、空 tile、同深度、早停和尾组。执行 Q0 A/B，若无稳定整步收益，保留原实现并归档结果。R + `cargo test -p spirula-render --test p4_f10_gpu_backward` + G。

- [x] **T06: 审计生产与测试中的 unsafe**
  - 目标与路径　`crates/spirula-io/src/atomic.rs`、`crates/spirula-cli/src/{signals,present}.rs`、`crates/spirula-cli/tests/{cli_subprocess,p4_f06_review}.rs`、`crates/spirula-application/src/disk_log.rs`、`tools/xtask/src/policy.rs`。
  - C++ 参考　无直接对照。以 Rust 平台 API 契约及已有 Windows、SIGINT、fd/poll、子进程测试为准。
  - 验收　扫描全 workspace，隔离 FFI 与非 FFI unsafe，每块紧邻 `// SAFETY:` 说明指针、句柄、生命周期或线程不变量。限定生产和测试白名单并覆盖 policy 负例。`cargo run -p spirula-xtask -- policy`、`cargo test -p spirula-xtask -p spirula-io -p spirula-cli -p spirula-application` + G。

### 计算架构 · T07 重跑前的串行任务

**共同验收**　每项依赖上一项，首项依赖 T06。执行 R、各项专项命令及 G。先记录固定参考行为，
再用同一组输入对比改动前后。以下文件名按所属 crate 的 `src/` 定位。专项命令是回归入口，
新增路径须有直接覆盖的测试、fixture 和正式入口证据，不能仅凭旧测试通过勾选。

- 数值按提案 §11.2 分层核对。每轮优化回放固定捕获，对照 CPU、GPU 的前向、VJP、参数梯度和一步更新，
  跑默认 medium 4、48、300 步轨迹，登记首个分歧。沿用现有容差，离散决策、索引、计数器及同输入打包字节精确一致。
  涉及增长时追加百万高斯、重定位和随机流；涉及所有权时注入取消、超预算、设备丢失及提交失败。
  整程由 T07 验收，完整 checkpoint 新进程对照由 T18–T21 验收，最终在 T32 复核 C00–C16 全部证据。
- 测量按 §11.3 固定 Apple M5 Max、Truck、Release、默认 medium、seed 42、4 GiB、构建身份、输入、
  分辨率、帧序、区间与高斯规模。每组至少重复三次，串行交替，计时关闭 profiler，剖析另跑。
  分列普通、MCMC、增长、评估、保存步的样本数、均值、P50/P95/P99，另报包含全部成本的墙钟。
  帧序或工作量不一致时仅作诊断。无稳定整步收益的可选优化保留基线，归档负结果与选择理由。

| 普通步指标 | 历史诊断 | 阶段目标 | 最终工程目标 |
|---|---|---|---|
| 初始 136,029 个高斯 | 101→201 平均 413.38 ms | 同窗口均值 ≤ 50 ms | ≤ 同条件 C++ |
| 上传 | 第 201 步 77.24 MB | ≤ 8 MB | 缓存命中仅小型参数 |
| 回读（初始 / 百万） | 69.93 / 228.90 MB | 均 ≤ 64 KB | 均 ≤ 4 KB |
| 提交 / 等待 / 映射 | 8 / 8 / 10 | ≤ 3 / ≤ 2 / ≤ 2 | 1–2 / ≤ 1 / ≤ 1 |

另查普通步完整图像和梯度回读、模型物化、大块临时分配、热路径 pipeline 重建，以及 MCMC 触发的整模回退，目标均为零。
上表沿用提案 §7、§11 的工程目标。普通热步同步按 `docs/architecture.md` 的 “Training execution contract”
核验。传输分方向报告逻辑字节，核实内容和消费者，低于字节目标也不能回读梯度。缺测或未解释回归不通过。
50 ms 和最终工程目标单列差距，不改变 FT-AC1–7。正式性能配对留给 T30。

- [x] **C00 · P0 建立分阶段计时与传输基线**
  - 对照 `EngineStepTiming.cpp`、`EngineTrainStep.cpp`，在 gpu `timing.rs`、train `native_training_worker.rs` 与 application `native_train_artifacts.rs` 对齐步号、阶段和提交。
  - 验收　按投影至更新逐段记录 GPU timestamp、CPU 编码、队列空闲、上传/回读、提交/等待/映射、分配、峰值与存活期。对账整步计数，时间戳不可用时标明并补独立设备时间线。归档 300 步基线和百万普通/噪声步复现命令，核对观测开销。`cargo test -p spirula-gpu -p spirula-core`。
  - 结果　[计时与传输基线](docs/phase-5/c00-step-baseline.md)归档冻结构建、三组 300 步、百万普通与噪声复跑、Metal 阶段和提交时间线及评审处理。R、专项测试和 G 均通过。

- [x] **C01 · P1 消除 RGB 热路径重复分配**
  - 对照 `EngineAppearance.cpp`，检查 train `native_model_owner_step.rs` 的 RGB 检查、展平和重建。复用缓冲，仅出错时格式化，保留 digest。
  - 验收　合法像素循环无字符串分配，无重复全帧创建或收缩。核对首个非法通道、原值、错误码和 FP16 边界，比较分配次数与 CPU 耗时。`cargo test -p spirula-train --test native_default_appearance`。
  - 结果　[RGB 缓冲复用](docs/phase-5/c01-rgb-buffers.md)归档三项评审修订、固定回放、最终 Release 4/48/300 步和 owner 分段计时。R、专项测试和 G 均通过。

- [x] **C02 · P2 实现 GPU Appearance 前向**
  - 与 C03–C04 一起定义内部数据交接和最后消费者。对照 `appearance_chain.slang` 和 train `native_default_appearance.rs`，按参考顺序处理背景、颜色空间、PPISP、Bilagrid 和舍入。
  - 验收　Raw RGB16 每两像素三个 `u32`，奇数尾部补零，设备报告首个非法索引、类别和原值。逐阶段对齐参数索引及输出，比较保存 pre-grid 与设备局部重放的峰值。`cargo test -p spirula-train --test native_default_appearance`。
  - 结果　[GPU Appearance 前向](docs/phase-5/c02-gpu-appearance.md)归档整改、两种 pre-grid 策略、五项生命周期故障和真实 Metal 配对。R、专项、G 与 Elon 复审均通过。

- [x] **C03 · P2 验证设备重放和 Appearance VJP**
  - 对照 `EngineAppearance.cpp`、`appearance_chain.slang` 与 train `fixed_appearance_vjp.rs`。PPISP 分组再全局归约，比较 Bilagrid 分块与受控原子累加。
  - 验收　两种预算策略都从设备 Raw RGB16 获取所需状态，无 CPU 全帧重建。分别差分输入、参数梯度与 appearance 更新，单列归约顺序误差。`cargo test -p spirula-train --lib --test native_default_appearance`。
  - 结果　[设备重放与 Appearance VJP](docs/phase-5/c03-gpu-appearance-vjp.md)归档 Save/Replay、二维折叠派发、65,535/65,536 组边界、故障矩阵和三组 Truck 配对。完整 verify 9/9，Elon 复审通过。

- [x] **C04 · P3 贯通默认 Q1 设备链**
  - 对照 `EngineLoss.cpp`、`EngineOptim.cpp`，在 train `native_model_owner_step.rs`、`gpu_ssim_loss.rs` 和 render `gpu_raster_vjp.rs` 串起 Raster → Appearance → Loss/SSIM → Appearance VJP → Raster/Projection VJP → split 更新与量化。
  - 验收　正式入口同时启用 Q1 和 appearance。核对窗口边界、权重、mask、正则、已准入监督、评分图、SH、moments 和步龄。梯度与评分直接交给设备消费者，普通步只读标量和必要状态。`cargo test -p spirula-train --test native_default_loss --test native_resident_loop --test native_level1_codec`。
  - 结果　[C04 验收证据](docs/phase-5/c04-q1-device-chain.md)记录常驻 Save/Replay 专项、回读量、Truck 配对和 Elon 独立复审结论。

- [x] **C05 · P4 审查批量录制契约**
  - 对照 `VulkanRuntime.cpp`，在 gpu 与 render `native.rs` 核对 encoder owner、窄句柄、family/version/layout、context/generation 和失败传播。先取得新入口正式批准，保留旧入口 pending queue 必须为空的检查。
  - 验收　验证跨代、错布局、非空队列、容量不足和未完成提交的拒绝路径。容量失败必须同时阻止 emission 和后续模型写入，无法安全设备准入时保留必要同步。`cargo test -p spirula-gpu -p spirula-render --lib`。
  - 结果　[C05 批量录制契约](docs/phase-5/c05-recording-contract.md)完成两轮整改，Elon 在 #317 复审通过。补丁和完整门禁证据归档于 `artifacts/c05-review-fix/`。

- [x] **C06 · P4 整步批量编码与统一回读**
  - 按 `EngineTrainStep.cpp` 在 train `native_training_worker.rs` 串行编码单步，合并状态、错误与指标回读。投影、scan、稳定排序、光栅及反向按依赖消费设备缓冲。
  - 验收　逐项对账同步目标。GPU 完成后校验通过才提交状态并发布 `StepCommitted`。保存、评估、取消和故障不得观察半步，禁止多步并发写模型。`cargo test -p spirula-train --test native_training_worker`。
  - 结果　[C06 验收证据](docs/phase-5/c06-batched-step.md)记录 Elon #451 独立复审、Truck 固定输入、合批故障回滚和完整门禁 9/9。

- [x] **C07 · P5 消除 MCMC 与增长的整模回退**
  - 对照 `EngineDensify.cpp`、`EngineOptim.cpp`，在 train `native_owner_refinement.rs`、`native_resident_window.rs` 常驻评分、权重、供体、重定位、噪声和优化器。必要时 CPU 只提供已验证的随机输入或小型采样结果。
  - 验收　复用 T02/T03，覆盖两次增长、百万高斯与第 10,001 步同类噪声。核对 RNG、槽位、Q1、moments、计数器和换代回滚，`requires_mcmc_noise` 整模回退为零。`cargo test -p spirula-train --lib --test refinement_sampling --test native_training_schedule`。
  - 结果　[C07 验收证据](docs/phase-5/c07-resident-refinement.md)记录设备评分回滚、独立 Q1 迁移对照、Truck 三次增长零回退、百万固定拓扑噪声和 Elon #560 复审放行。

- [x] **C08 · P6 按生命周期规划显存**
  - 对照 `Tensor.h`、`EngineForward.cpp`，在 train `plan_transient.rs`、gpu `resource.rs` 分开常驻、前向保留、临时和传输资源。比较内部 SoA 紧凑与对齐布局，分离有效数量与容量，保持公开布局和 checkpoint 不变。
  - 验收　4 GiB 下核算新旧容量与迁移共存峰值，超限写前拒绝。仅复用已证明无冲突且契约允许的空间，跨提交等完成，映射另等释放。普通步无大块分配和 pipeline 重建。`cargo test -p spirula-gpu --test resource_lifecycle_synthetic`、`cargo test -p spirula-render --test training_resource_bounds`。
  - 结果　[C08 验收证据](docs/phase-5/c08-gpu-memory-lifetimes.md)记录固定拓扑暖步零分配、三次增长后的普通步最大单笔小于 1 MiB、临界预算拒绝和 Elon #640 复审放行。

- [x] **C09 · P6 接入有界输入缓存**
  - 对照 `TrainerCore.cpp`，由 io 解码紧凑像素，train worker 按预算预取、替换 GPU 目标图像并在设备转换颜色。
  - 验收　覆盖命中、未命中、驱逐、低预算及取消。核对消费顺序、RNG、目标像素和上传字节，按 C00 协议汇总阶段目标。`cargo test -p spirula-train --test native_training_worker`。
  - 结果　[C09 验收证据](docs/phase-5/c09-bounded-input-cache.md)记录 Metal 颜色精度、设备丢失与重建、Truck 普通步上传减少 74.13% 和 Elon #729 复审放行。

- [x] **C10 · P7 对照 split 验证融合更新**
  - 对照 `FusedProjectionBwdOptim.cpp`，在 render `gpu_projection_vjp.rs`、train `gpu_native_update.rs` 比较投影反向与几何更新、颜色更新与量化融合。
  - 验收　仅在梯度聚合、多视图累积和正则就绪且旧参数无读者时准入。对照 C04 的 split 路径，记录实际执行模式、梯度、更新、带宽、占用率和整步收益。`cargo test -p spirula-train --test native_fp32_update --test native_level1_codec`。
  - 结果　[C10 验收证据](docs/phase-5/c10-fusion.md)记录四模式 Metal 对照、评分窗口回退和 Elon #797 复审放行。保留 split 默认。

- [x] **C11 · P8 按设备实测选择 kernel 并复核整链**
  - 沿用 T05 的 C++ 参考与 render 测试，按时间线选择瓶颈，比较 8×8/16×16、共享内存、归约和访存策略。能力不足时验证回退。
  - 验收　复核稳定排序、同深度、空 tile、尾组、早停及 VJP。以默认 medium 重测 C00 全表及故障矩阵，归档选型、残余差距和 T07 候选构建身份。`cargo test -p spirula-render --test p4_f10_gpu_backward`、`cargo test -p spirula-cli --test train_configured_native`。
  - 结果　[C11 验收证据](docs/phase-5/c11-kernels.md)记录 Metal 选核、全表对账和 Elon #876 放行。默认保留 64 线程，普通步 56.35 ms，未达 50 ms。

### 默认入口整改与 T07 启动条件

2026-12-14，`da8149d` 的 T07 在第 3,600 步受控取消，退出码 130。保留原工作树
`artifacts/ft8/first3000.jsonl`、摘要及第 2,000 步 PLY。前 3,000 个提交步 `elapsed_ms` 均值 637.68 ms，
优化器常驻字节均为正，`resident_fallback_reason` 全为 null，仍有 2,975 步提交/等待/映射为 8/8/9。
第 2–2,901 步双向合计 507,405,677,536 B。旧表 8/8/10 属于另一轮。

[C11 记录](docs/phase-5/c11-kernels.md)的 56.35 ms 来自显式设备链且关闭噪声和增长。
默认 medium 前 300 步全为噪声步，本次 T07 第一次增长在第 601 步。下列各项沿用共同验收、R、专项和 G。
默认组用下方 FT8 正式 CLI，保留学习率时域、噪声、增长、外观和 Q1。清除路径覆盖开关并归档实际环境，
尤其是 `SPIRULA_GPU_Q1_CHAIN`、`SPIRULA_GPU_APPEARANCE_FORWARD`、`SPIRULA_GPU_APPEARANCE_VJP`、
`SPIRULA_GPU_FUSION` 和常驻覆盖。关探针计墙钟，另开 `SPIRULA_GPU_STAGE_TIMING=1` 核对派发。
显式 Save/Replay、CPU、staged 和关闭默认功能的组单列，不抵扣默认入口验收。

- [x] **C12 · 对账默认 CLI 的阶段、路径与回退**
  - 结果　[C12 验收证据](docs/phase-5/c12-path.md)记录默认与显式设备链的逐步对账、环境隔离和 Elon #1036 放行。
  - 对照 `EngineStepTiming.cpp`、`EngineTrainStep.cpp`。复用 gpu `timing.rs`、application
    `native_owner_bridge.rs`、`native_train_artifacts.rs` 和 [C00 账本](docs/phase-5/c00-step-baseline.md)。
  - 验收　关探针仍能逐步核实外观前向及 VJP、Loss、评分、更新和量化的实际位置、常驻范围、融合请求与
    实际派发、回退阶段和稳定原因。区分 split、几何融合、颜色融合、双融合和未观测。按步号关联诊断，
    保持锁定事件兼容。用旧日志和强制回退验证能识别
    缺证或偏差。仅有 `Started`、优化器常驻字节或空回退原因不能通过路径检查。
  - 逐提交核对整步 H2D/D2H、submit/wait/map 次数与耗时、CPU 编码、GPU 时间戳、队列空闲、分配和峰值。
    共享等待只记一次，探针额外提交和开销单列，缺时间戳注明原因并附独立设备时间线。
    保留 `tools/c00-baseline/summarize.mjs` 的旧配方断言，补可复现的设备链账本检查，
    分列优化器、目标缓存和空闲池，核对期初加分配减释放等于期末。
    `cargo test -p spirula-gpu -p spirula-application`、`cargo test -p spirula-cli --test train_configured_native`。

- [x] **C13 · 让默认 medium 自动选择 GPU 外观和 Q1 设备链**
  - 结果　[C13 验收记录](docs/phase-5/c13-default-medium.md)见 #1133、#1134。第 102–201 步基线 285.83 ms、默认 100.28 ms，工作量分叉，仅作诊断。热步回读 73,916 B，外观梯度回读和 CPU 更新留给 C14。
  - 对照 `EngineAppearance.cpp`、`EngineLoss.cpp`。核对 train `native_model_owner_step.rs` 的
    `appearance_vjp_policy`、`q1_chain_enabled`、`device_appearance_loss` 和 worker 合批准入。
  - 验收　新增开启 PPISP 和双边网格的无开关 CLI 回归，保留既有关闭外观的 Q1 用例。满足准入时热步实际执行
    Raster → GPU Appearance → Loss/SSIM → Appearance VJP → Raster/Projection VJP → 更新和量化。
    按预算验证 Save/Replay，与显式设备链对照数值、帧序和工作量。覆盖冷启动、能力缺失、低预算和不支持组合，
    按契约拒绝或记录允许的回退。已准入默认热步 CPU 外观前反向次数为零。
    `cargo test -p spirula-cli --test train_configured_native`、`cargo test -p spirula-train --lib --test native_default_appearance --test native_default_loss`。

- [x] **C14 · 消除外观更新的参数梯度回读**
  - 结果　[C14 复核记录](docs/phase-5/c14-appearance.md)覆盖逐相机梯度、正则、AdaGrad、回滚和保存再入。
    第五轮保留 PPISP 颜色矩阵和网格有符号邻差的次正规结果，按整格 TV 求和后的有限性决定跳过。
    788 步的颜色、网格邻差、TV 溢出参数超差从 96、24、64 降至零，正式 owner 物化、原六项、
    702 例、九相机真实 VJP、216 步抵消、高曝光和原始均值、首包与入口复验通过。
    Metal 默认合批热步外观梯度回读 0 B，含评分总回读 73,916 → 152 B，普通对照 73,912 → 148 B，均为 2/2/2。verify 9/9。
  - 对照 `EngineAppearance.cpp`、`EngineOptim.cpp`。从 train `gpu_appearance_forward.rs` 的
    `PendingAppearance::prepare`、`native_resident_window.rs` 的合并回读追到 `native_default_appearance.rs`。
  - 验收　拆解 C11 普通步 73,912 B 的每项用途。PPISP、双边网格的梯度、正则和优化器累积量由设备消费，
    随模型共同验证和发布。普通热步仅回读标量与必要控制状态，完整图像、梯度、模型、moments 往返均为零。
    逐相机对照梯度、一步更新和保存后再入，注入校验失败及取消，确认候选未发布。
    `cargo test -p spirula-train --lib --test native_default_appearance --test native_resident_loop --test native_level1_codec`。

- [x] **C15 · 跨增长、噪声和百万规模验证常驻与同步**
  - 结果　[C15 验收记录](docs/phase-5/c15-residency.md)覆盖 98 个进程、4,940 个已提交步。
    默认外观与 Q1 下，初始和百万行普通、噪声热步分别回读 148、152 B，均为 2/2/2。
    普通第 102–201 步均值 38.02 ms。4 GiB 下初始规模增长与重定位通过，百万行零噪声
    纯重定位在 28 B 投影校验后、更新前拒绝。满百万行独立 1 和共享 0.75 两组在
    6,010 MiB 写前拒绝，6,011 MiB 完成六步及保存。零噪声下 opacity、either 和纯
    max_weight 门槛 1 的新 CLI 在 4 GiB 全死时均执行抽样与复位，六步保存。
    全死加默认噪声在 6,005 MiB 重绑，8 GiB 可追加两次。按实际打包权重与历史衰减预检，
    长半衰期 20,000 在 4 GiB 分别按 2、3、4、6 步保存，均完成六步。
    冷步无历史时按实际打包的 logit 计算 sigmoid 上界。门槛 0.999 时在 4 GiB 完成两次
    零供体抽样与六步保存。第九轮按设备误差、FP32 可表示值及本代 Adam 矩和步龄收紧写前界。
    负端两邻、旧 64 及新增 5 个位型、固定透明度和三种判据的短窗均在 4 GiB 完成六步。
    高初值对照在 4 GiB 写前拒绝，8 GiB 真实重定位两次。第十轮按实际步龄核 Adam 偏差校正，
    区分投影截止、权重历史和正评分，分别核算抽样控制区与保留配对。4 GiB 下默认率三种
    判据与不可见输入、6,005 MiB 下单活行与零门槛连续噪声均六步保存。
    第十一轮按有限世界裁剪和非零门槛推进存活界，按冷包与评分历史计可能供体，
    以真实分裂的两侧新值和步龄更新配对界。第十轮独审退回的九组均在原预算六步保存，
    6,005 MiB 下 20,034 个高值行余 4 B，多一行则写前拒绝。verify 9/9。
  - 对照 `EngineDensify.cpp`、`EngineTrainStep.cpp`、`Tensor.h`。复核 train `native_training_worker.rs`、
    `native_owner_refinement.rs`、`native_resident_window.rs` 和 gpu `resource.rs`。
  - 验收　单列普通、噪声、增长与保存后再入。覆盖至少两次增长、重定位、缓存命中与驱逐，新增保留默认外观
    和 Q1 的百万活跃行样本，旧版无外观百万配方仅作对照。初始和百万普通热步逐步满足 ≤3 提交、≤2 等待、
    ≤2 映射。无增长、无保存的默认噪声热步也要逐步查 CPU 外观、梯度回读和同步，禁止用普通步零样本放行。
    按上表核对上传、回读和分配，追查排序容量高水位。噪声和增长不得导致整模回退。
  - 先核对新旧代共存预算及发射容量，再更新。注入超预算、提交失败、取消和设备丢失，验证未完成资源不复用、
    无半步可见、仅完整旧状态可重试。`cargo test -p spirula-train --lib --test native_training_worker --test native_training_schedule`、
    `cargo test -p spirula-gpu --test resource_lifecycle_synthetic`。

- [ ] **C16 · 用 T07 候选二进制复核正式入口**
  - [C16.01 正式候选清单](docs/phase-5/c16-01-candidate.md)已核两端 Release、配置、原尺寸 Truck 及有序划分。
    首次返修在写前排除物理路径重叠及异常辅助对象，核原 64 项及[返修对照](docs/phase-5/c16-01/repair.tsv)，
    verify 9/9，待同版复审。后续分组、账本、预检、异常复验与 T07 准入包待验收。
  - 对照 `TrainerCore.cpp`、`EngineTrainStep.cpp`。固定同一 Release SHA-256、FT0 输入和划分，按 C12
    对账无开关 4/48/300 步与 C15 分组。短程只筛查路径和数值。通过后按下方 `--steps 30000` 从零独立预检，
    收到第 3,000 个 `StepCommitted` 后受控取消并确认终态，只统计前 3,000 个连续提交步。
    `native_training_schedule.rs` 和 `native_step_schedule.rs` 用运行长度计算噪声、增长边界和正则，
    只保留 `max_steps` 而缩短 `--steps` 会改变调度。复核增长、SH 切换、第 2,000 步保存和下一步。
    保留第 102–201 步和第 2–2,901 步统计，逐步耗时、周期保存和含取消排空的进程墙钟分报。
  - 验收　C13–C15 的路径、回读、同步及发布断言均有非空样本。逐步查请求、真实派发和原因，
    允许有等价证据的 split。缺证、静默回退、违规回读、普通热步同步超限或未解释数值回归时暂停长跑，
    定位首个异常步并在当前项修复。构建、有效策略或输入变化后重验。后端、随机源、帧序、工作量或
    计时边界未对齐时只报诊断。`cargo test -p spirula-cli --test train_configured_native`、`cargo test -p spirula-render --test p4_f10_gpu_backward`。

### FT8 整程验收

2026-12-12，固定 C++ 已完成 30,000 步。Rust 在 11,139 步受控取消（退出码 130），其中 106 步发生 MCMC 回退。
保留 `.worktrees/t07-ft8-default-medium/artifacts/t07-ft8-release/` 日志和采样。72 步预检、300 步采样和中断记录均不能抵扣整程。
按当日已确认的身份规则，固定源码 C++ 与候选 Rust 分别构建 Release 并登记实际 SHA-256，保留 FT0 v1 输入、划分与阈值。
C16 通过后使用同一候选和无开关环境，从第 0 步独立重跑，禁止拼接预检或旧轨迹。
沿用 C12 逐步记录和 C16 异常判据，保存、评估只读已提交状态。FT-AC6 保持耗时与峰值只记录。

- [ ] **T07: 完成 FT8 默认 medium 首次整程训练**
  - 目标与路径　`crates/spirula-application/src/{configured_native_train,native_owner_bridge,native_train_artifacts}.rs`、`crates/spirula-train/src/{native_training_worker,native_eval_metrics}.rs`、`docs/phase-5/first-training-milestone.md`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/app/EvalMetrics.cpp`、`src/checkpoint/SplatPly.cpp`。
  - 验收　逐条满足 FT-AC1–7。按 `docs/phase-5/ft0-quality-gate.md` 核对输入、binary 和 219/32 帧身份。执行下方 FT8 命令，退出码 0 且收到 Finished。记录真实增长、SH3、appearance、Q1、噪声、每 2,000 步保存和峰值。最终 PLY 由 Rust 读回且固定参考程序加载。量化前 float 逐图算术平均 `avg_psnr ≥ 24.395066666666665 dB` 且 `avg_ssim ≥ 0.8940783333333332`，禁止用 `cc_*` 或 PNG 替代。登记等价 split 的实际路径。R + `cargo test -p spirula-cli --test train_configured_native` + G。仅关闭 FT8。

按 `docs/phase-5/default-medium-diagnostic-20261207.md` 的完整协议准备独立输出目录和 `FT8_CONFIG`，
保留默认 medium、`max_steps=30000`、`steps_per_save=2000`，`SPIRULA_TRUCK_DATASET` 指向已核验的原尺寸输入。
整程启动前核对 C16 二进制摘要，摘要不一致先重验。预检与整程使用独立输出目录。

```sh
cargo build --release -p spirula-cli --bin spirula
"$CARGO_TARGET_DIR/release/spirula" train --dataset "${SPIRULA_TRUCK_DATASET:?}" \
  --config "${FT8_CONFIG:?}" --steps 30000 --seed 42 \
  --eval-mode interval --eval-interval 8 --memory-budget-mib 4096
```

## 第二阶段 · P5-F02 严格验收

M1 沿用 FT0。T09–T14 按 `docs/phase-5/p5-f02-milestones.md` 的全部对应 AC 逐条登记证据。
已有实现复验后沿用。仅在 M7 通过后关闭 P5-F02。
T12 复核 C14–C15 的状态与故障矩阵，T13 用 C12–C13 的实际派发记录核验默认入口。
两项保留完整 M5/M6 门禁，T07 的等价 split 不能替代 fused golden。

- [ ] **T08: 保持契约拆分 Native 训练 owner**
  - 目标与路径　`crates/spirula-train/src/{lib,native_model_owner_step}.rs`。保留原模块门面和导出，按职责提取私有子模块。后续任务中的原路径包括其子模块。
  - C++ 参考　`src/engine/EngineTrainStep.cpp`、`src/engine/EngineState.cpp` 仅供定位职责。行为基线为拆分前 Rust。
  - 验收　只移动实现，按 forward、loss、backward、optim、refine、telemetry 分离，单文件以约 2,000 行为目标。公开签名、可见性、`NativeEvalTelemetry`、错误与回滚不变。对照前后测试清单和 Truck 48 步轨迹。R + `cargo test -p spirula-train -p spirula-application` + G。

- [ ] **T09: M2 生效配置、输入身份和初始化**
  - 目标与路径　`crates/spirula-train/src/{plan,formal_native_admission,native_production_init,seed_knn}.rs`、`crates/spirula-io/src/{prepared,prepared_payload}.rs`、`crates/spirula-application/src/configured_native_train.rs`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/engine/EngineSetup.cpp`、`src/data/parsers/ColmapParser.cpp`、`src/data/RandomPoints.cpp`。
  - 验收　M2-AC1–6。实测 adapter、limit、字段和预算拒绝，原尺寸 Truck 分项计费。内容变化影响 digest，移动目录不影响。核对初始参数、容量、SH stride、RNG 后态与 KNN 穷举，覆盖 0/1、重复点、同色、超限和取消。R + `cargo test -p spirula-train --test native_production_init --test native_plan_budget` + G。

- [ ] **T10: M3 调度、采样与 RNG 轨迹**
  - 目标与路径　`crates/spirula-io/src/{sampler_trace,native_uniform_schedule}.rs`、`crates/spirula-train/src/{native_training_schedule,native_step_schedule,native_training_worker,seed_rng}.rs`。
  - C++ 参考　`src/data/DataManager.cpp`、`src/engine/EngineDataManager.cpp`、`src/engine/EngineTrainStep.cpp`。
  - 验收　M3-AC1–5。受控轨迹跨至少两个 epoch、SH 升级、warmup 和首次 refine，逐项核对 issued/consumed/committed。区分 LR 时域与终止步，覆盖 0/1、预取乱序、取消、重试与 sampler 往返。登记时钟随机源和 DISK 顺序差异。R + `cargo test -p spirula-io --test native_sampler_trace`、`cargo test -p spirula-train --test native_step_schedule` + G。

- [ ] **T11: M4 默认入口 FP32 前后向与更新**
  - 目标与路径　`crates/spirula-train/src/{native_model_owner_step,native_default_loss,native_score_map,native_update}.rs`、`crates/spirula-render/src/{forward,gpu_raster_vjp,gpu_projection_vjp}.rs`。
  - C++ 参考　`src/engine/EngineForward.cpp`、`src/engine/EngineLoss.cpp`、`src/engine/EngineOptim.cpp`。
  - 验收　M4-AC1–5。固定数量 tiny recipe 跨 SH 和 LR/正则变化，在 CPU 与真实 GPU 分阶段比对 forward、loss、评分图、VJP、moments、update 和短轨迹。注入故障，确认默认入口未走历史 SH0/L2 路径且旧格式可读。R + `cargo test -p spirula-train --test native_fp32_update --test native_optimizer_oracle` + G。

- [ ] **T12: M5 常驻生命周期与故障注入**
  - 目标与路径　`crates/spirula-train/src/{native_resident_window,native_resident_loop,native_model_owner_step,native_training_worker}.rs`、`crates/spirula-gpu/src/{context,resource,pipeline}.rs`。
  - C++ 参考　`src/engine/EngineTrainStep.cpp`、`src/engine/EngineState.cpp` 的状态边界。GPU 生存期遵循 Rust 契约。
  - 验收　M5-AC1–4。常驻和 staged 的一步与短轨迹满足冻结容差。计数断言排除全量模型、梯度、moments 往返、逐块等待与重复全模型哈希。逐一注入 submit/wait/readback/update 失败，验证提交边界及释放后新运行可用。R + `cargo test -p spirula-train --test native_resident_loop --test native_training_worker` + G。

- [ ] **T13: M6 默认 appearance、Q1 与融合更新**
  - 目标与路径　`crates/spirula-train/src/{native_default_appearance,native_appearance_optim,native_quant_storage,gpu_level1_codec,native_proj_bwd_optim,gpu_native_update}.rs`。
  - C++ 参考　`src/engine/EngineAppearance.cpp`、`src/engine/EngineOptim.cpp` 的 FPBO、`src/core/Tensor.h`。
  - 验收　M6-AC1–5。默认 tiny medium 直接对照，核对逐相机隔离、预算和快照。相同 f32 输入精确核验 codec，分报前处理误差。确认实际执行的 fused 与 split 各自通过 golden，禁止把 split 记为 FPBO。缺 f16 时证明等价或保留缺口。R + `cargo test -p spirula-train --test native_default_appearance --test native_level1_codec --test native_optimizer_oracle` + G。

- [ ] **T14: M7 可选分支验收与 P5-F02 关闭**
  - 目标与路径　`crates/spirula-core/src/{config,config_bind}.rs`、`crates/spirula-train/src/{formal_native_admission,plan,native_model_owner_step}.rs`、`tools/xtask/src/field_ledger.rs`、`docs/project-plan.md`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/engine/EngineSetup.cpp`、`src/engine/EngineLoss.cpp`、`src/engine/EngineOptim.cpp` 的 S00–S11 分支。
  - 验收　M7-AC1–4。逐字段核对真实消费者与 golden 或参考拒绝证据，覆盖开、关、边界及共享状态组合。缺项保持未完成。M1–M7 证据经独立审查后，在同一提交将 P5-F02 标为已完成、P5-F03 标为当前。R + `cargo run -p spirula-xtask -- fixtures`、`cargo test -p spirula-train --test reference_admission` + G。

## 第三阶段 · 精化、评估、恢复与 P5 出口

按 `docs/phase-5/spirula-3dgs-execution-tasks.md` 核对 S12–S25、S27 的训练范围。
T18–T21 依次确定状态、发布、入口和跨进程行为。保留历史 `TrainingCheckpoint`、schema 1 reader 和历史 CLI 的拒绝语义。

- [ ] **T15: P5-F03 完成 refinement、重定位与剪枝验收**
  - 目标与路径　`crates/spirula-train/src/{native_owner_refinement,native_refinement_score,native_relocation_plan,native_model_owner_step}.rs`、`crates/spirula-render/src/gpu_raster_score.rs`。
  - C++ 参考　`src/engine/EngineDensify.cpp`、`src/engine/EngineTrainStep.cpp`、`src/engine/EngineOptim.cpp`。
  - 验收　固定随机输入核对评分、donor/dst、触发步、dead criterion、长轴 split、重定位与删除。验证生产 RNG、ROI、MCMC、cap、多轮增长和压力下 Q1/appearance/Adam/统计迁移，发布前失败保留旧状态。R + `cargo test -p spirula-train --test native_refinement_score --test native_relocation_plan --test refinement_sampling` + G。

- [ ] **T16: P5-F04 固定视角评估与事件一致性**
  - 目标与路径　`crates/spirula-train/src/{native_eval_metrics,native_common_metrics}.rs`、`crates/spirula-application/src/{native_train_artifacts,native_owner_bridge,native_endpoint_eval_tests}.rs`。
  - C++ 参考　`src/app/TrainerCore.cpp` 的固定视角评估与 `src/app/EvalMetrics.cpp`。
  - 验收　复用现有 `cc_*` 和 telemetry。按 ID 独立复算逐图 PSNR/SSIM/L1 和颜色校正，检出错序、色彩误配、空集合及非有限值。`metrics.json` 与 `HeldOutEvaluated` 绑定同一已提交 step 和模型摘要。留出集不消耗训练 RNG，慢订阅者不阻塞 owner，分报 GPU/host/IO。R + `cargo test -p spirula-application --lib` + G。

- [ ] **T17: 核对 loader、sampler 和 GPU 完成顺序**
  - 目标与路径　`crates/spirula-io/src/{bounded_loader,sampler_trace}.rs`、`crates/spirula-train/src/{worker,native_training_worker,native_model_owner_step}.rs`、`crates/spirula-gpu/src/resource.rs`。
  - C++ 参考　`src/data/DataManager.cpp`、`src/engine/EngineDataManager.cpp` 的预取和消费顺序。
  - 验收　用现有 trace 和 `SubmissionHandle` 核对 issue、complete、consume、commit 与 GPU 完成点。覆盖在途解码、缓存、readback 预算、取消、乱序、排空重建和旧 generation 拒绝。明确快照时必须保存或排空的状态。R + `cargo test -p spirula-io --test bounded_loader --test native_sampler_trace`、`cargo test -p spirula-train --test native_training_worker` + G。

- [ ] **T18: 定义 Native 完整状态与恢复等级**
  - 目标与路径　`crates/spirula-train/src/{checkpoint,native_model_owner_step,native_quant_storage,native_training_schedule}.rs`、`crates/spirula-io/src/{checkpoint,sampler_trace}.rs`。
  - C++ 参考　`src/core/CheckpointIO.h`、`src/engine/EngineCheckpoint.cpp`、`src/checkpoint/Resume.cpp`、`src/checkpoint/SplatPly.cpp`。
  - 验收　train 定义同一提交点的模型、Q1、appearance、全部 optimizer、步龄、RNG、采样、调度、评分、refinement、延迟 prior、数据和计划身份。逐字段核验 C++ 实存内容及可表达的双向映射。区分模型导入、容差恢复与可重放恢复，缺状态拒绝严格恢复，禁止用初始 seed 补造。R + `cargo test -p spirula-train -p spirula-io checkpoint` + G。

- [ ] **T19: 原子发布完整 checkpoint generation**
  - 目标与路径　`crates/spirula-io/src/{atomic,checkpoint}.rs`、`crates/spirula-train/src/checkpoint.rs`。
  - C++ 参考　`src/app/TrainerCore.cpp` 的保存调度、`src/engine/EngineCheckpoint.cpp` 和 `src/checkpoint/Resume.cpp` 的读写边界。
  - 验收　按 T18 写 staging、校验 hash、manifest 和完成标记后原子切换指针。对每个写入、fsync、替换边界注入失败，验证损坏、并发保存与半目录拒绝。替换前指针不变，替换后目录同步失败须报告持久性不确定，旧完整版本仍可恢复。R + `cargo test -p spirula-io --test checkpoint_metadata`、`cargo test -p spirula-io --lib` + G。

- [ ] **T20: 接入正式 Native 保存与恢复入口**
  - 目标与路径　`crates/spirula-train/src/{formal_native_admission,native_training_worker,checkpoint}.rs`、`crates/spirula-application/src/{configured_native_train,native_owner_bridge,native_train_artifacts}.rs`、`crates/spirula-cli/src/{args,run}.rs`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/engine/EngineCheckpoint.cpp`、`src/checkpoint/Resume.cpp`。
  - 验收　为具有完整能力的正式入口接通安全点保存、加载和准入。现有 `--out/--checkpoint/--resume` 属历史入口，保留混用拒绝、未支持配置和缺状态负例。若需改变锁定契约或放宽拒绝测试，按阻断规则停止。证明正式 Q1 路径实际发布并恢复 T19 产物。R + `cargo test -p spirula-cli --test train_configured_native`、`cargo test -p spirula-train --lib` + G。

- [ ] **T21: P5-F05 新进程恢复对照**
  - 目标与路径　`crates/spirula-cli/tests/train_configured_native.rs`、`crates/spirula-application/tests/training_checkpoint.rs`、`crates/spirula-train/src/{checkpoint,native_training_worker}.rs`。
  - C++ 参考　`src/checkpoint/Resume.cpp`、`src/engine/EngineCheckpoint.cpp` 的兼容范围。完整重放基线取 Rust 连续运行。
  - 验收　固定 LR 时域，比较连续 N+M 与 N 步保存、退出、新进程恢复 M 步。跨 epoch、warmup、SH、分辨率和增长，验证 Q1、appearance、模型、optimizer、RNG、sampler、步龄、refinement 和指标。按恢复等级判定，另测终止步数与时域变更、内容错配及损坏拒绝。R + `cargo test -p spirula-cli --test train_configured_native`、`cargo test -p spirula-application --test training_checkpoint` + G。

- [ ] **T22: P5-F06 停止、取消和部分失败**
  - 目标与路径　`crates/spirula-train/src/{worker,native_training_worker}.rs`、`crates/spirula-application/src/{session,command,event,native_owner_bridge}.rs`。
  - C++ 参考　`src/app/TrainerCore.cpp` 的 stop/save 和 `src/app/gui/GuiApp.cpp` 的控制入口。
  - 验收　覆盖 Stop、Cancel、Pause、Resume、save-on-stop、解码重试、超时、发散和设备丢失。每个已接受命令恰有一个终态。逐阶段注入故障，记录取消延迟和可继续性，验证旧 checkpoint 完整、资源释放及下一运行可用。R + `cargo test -p spirula-application --test session_lifecycle`、`cargo test -p spirula-train --test native_training_worker` + G。

- [ ] **T23: P5-F07 三场景训练和隔离包验收**
  - 目标与路径　`crates/spirula-cli/tests/train_configured_native.rs`、`crates/spirula-application/src/{configured_native_train,native_train_artifacts}.rs`、`tools/xtask/src/main.rs`、`docs/phase-5/`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/app/EvalMetrics.cpp`、`src/checkpoint/Resume.cpp`。
  - 验收　tiny 到完整 Truck、bicycle、room，核对 S23–S25、S27 的训练范围。覆盖默认与所有可达选项组合、至少两次真实增长、周期产物、取消、损坏及资源故障。隔离无源码包完成训练、评估、保存和新进程恢复。执行第五阶段配对协议的 S25 质量门禁，保留同工作量计时供 T30 复核。R + `cargo run -p spirula-xtask -- package-check --package "${PACKAGE_DIR:?}"` + G。

## 第四阶段 · P6 共享业务入口

沿用 P6-F07 的呈现验证。P6-F02–06 按 P6-F01 的服务契约接入，不增加 CLI/UI 到 IO、GPU 的直接依赖。

- [ ] **T24: P6-F01 统一 ApplicationService 会话**
  - 目标与路径　`crates/spirula-application/src/{session,command,event,worker,configured_native_train,native_owner_bridge}.rs`、`crates/spirula-cli/src/run.rs`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/app/webviewer/RenderWorker.cpp` 的业务控制与工作线程边界。
  - 验收　沿 configured train 到 bridge 的现有流程核对所有权，加载、训练、恢复、评估、预览、导出经同一服务。保留有界队列、独立 Stop/Shutdown、快照重同步、迟到事件拒绝和单一 session。R + `cargo test -p spirula-application --test native_owner_session_cmd --test session_lifecycle` + G。

- [ ] **T25: P6-F02 补齐 CLI 命令与文本事件**
  - 目标与路径　`crates/spirula-cli/src/{args,run,present,signals}.rs`、`crates/spirula-cli/tests/{cli_subprocess,train_configured_native}.rs`。
  - C++ 参考　`src/app/cli/main.cpp`、`src/app/TrainerCore.cpp` 的参数与训练入口。
  - 验收　经 T24 覆盖加载、训练、停止、恢复、评估、导出。help、capability、输入与生效配置、选项冲突、事件、SIGINT 和退出码一致。子进程与隔离包验证完整命令链。R + `cargo test -p spirula-cli --test cli_subprocess --test train_configured_native` + G。

- [ ] **T26: P6-F03 接入 Slint 窗口、导航和配置**
  - 目标与路径　`crates/spirula-ui/src/{lib,native_owner_session_view,native_owner_view}.rs`、`crates/spirula-application/src/presentation.rs`。
  - C++ 参考　`src/app/gui/GuiApp.cpp`、`src/app/gui/ConfigUI.cpp` 的导航、校验与错误展示。
  - 验收　UI 按 capability 展示配置，未实现选项不可启动。分别测试 view model 与真实窗口，覆盖日志、校验、错误、缩放和关闭。记录每帧复制、延迟和释放。R + `cargo test -p spirula-ui`、`cargo test -p spirula-application --test presentation_path` + G。

- [ ] **T27: P6-F04 共享数据集加载与预览**
  - 目标与路径　`crates/spirula-ui/src/{lib,native_owner_session_view}.rs`、`crates/spirula-application/src/{dataset_ops,preview_ops,session}.rs`。
  - C++ 参考　`src/app/gui/DatasetPlan.cpp`、`src/app/gui/GuiApp.cpp`、`src/app/webviewer/RenderWorker.cpp`。
  - 验收　从 UI 选择 P3 fixture，经共享 session 加载，核对相机、场景摘要和 P4 预览。损坏、取消及切换数据集时无旧帧串入，UI 不直接读文件或创建 GPU 管线。R + `cargo test -p spirula-application --test dataset_load_e2e --test presentation_path` + G。

- [ ] **T28: P6-F05 训练控制与交互式模型视口**
  - 目标与路径　`crates/spirula-ui/src/{native_owner_session_view,native_owner_view}.rs`、`crates/spirula-application/src/{native_owner_presentation,native_owner_session_model,training_presentation}.rs`。
  - C++ 参考　`src/app/gui/GuiApp.cpp`、`src/app/webviewer/RenderWorker.cpp` 的视角切换与训练交互。
  - 验收　真实训练中用已提交 3D 模型交互，支持观察相机及 train/eval 视角、启动、停止、取消、保存、恢复和评估。快照 step 与指标一致，交互不推进 sampler。实测慢窗口、断开、重开和刷新预算，单帧探针或终态 PNG 不足以通过。R + `cargo test -p spirula-application --test native_owner_presentation --test training_presentation`、`cargo test -p spirula-ui` + G。

- [ ] **T29: P6-F06 CLI 与 Slint 共享事件验收**
  - 目标与路径　`crates/spirula-application/tests/{native_owner_session_cmd,session_lifecycle}.rs`、`crates/spirula-cli/tests/train_configured_native.rs`、`crates/spirula-ui/src/native_owner_session_view.rs`。
  - C++ 参考　`src/app/cli/main.cpp` 和 `src/app/gui/GuiApp.cpp` 的同类操作。以 Rust 共享服务事件为两端对照基准。
  - 验收　同一 fixture、配置与操作序列对照命令、状态、指标、错误、恢复结果和输出。覆盖断开、慢消费者、事件合并后快照重同步与 session 失败。R + `cargo test -p spirula-application -p spirula-cli -p spirula-ui` + G。

## 第五阶段 · 正式配对与全量回归

T30 按 C12 口径归档各场景实际路径、阶段耗时和回退，T31 复核 C15 资源边界。
T32 同时核对 C00–C16 的证据与交付构建，保留无开关正式入口回归。

**S25/S26 正式配对协议**　按 `docs/phase-5/cpp-training-implementation-parity.md` 第 4 节执行。
Truck、bicycle、room 各至少 3 组同 seed 配对。固定数据 hash、划分、预处理、完整步数、配置及保存/评估工作量。
核实随机源与异步顺序，未受控运行仅作诊断。同机 Release 串行交替，cold/warm 分报。逐场景、逐对及均值均须满足
S25 的 `PSNR_Rust − PSNR_C++ ≥ 0 dB`，并在 S26 同时满足 `T_Rust / T_C++ ≤ 1`。禁止跨场景抵消或挑最快一次。
质量取共同评估器的量化前 float 输出，附报 SSIM、L1、可达 LPIPS 和增长轨迹。计时从进程启动至等价产物发布、
GPU 排空且进程退出。FT0 容差仅适用于 FT8。

- [ ] **T30: P9-F02 正式质量与端到端性能配对**
  - 目标与路径　`crates/spirula-core/src/perf.rs`、`crates/spirula-gpu/src/timing.rs`、`crates/spirula-application/src/native_train_artifacts.rs`、`docs/phase-9/`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/app/EvalMetrics.cpp`、`src/engine/EngineStepTiming.cpp`。
  - 验收　核验 T23 的源码、binary、输入和工作量身份，仅复用完全匹配的配对，缺失或变化时重跑。逐场景同时满足 S25/S26，归档每对原始数据、均值、阶段分布和峰值。R + `cargo test -p spirula-core -p spirula-gpu` + G。

- [ ] **T31: 审计训练和预览的资源生命周期**
  - 目标与路径　`crates/spirula-gpu/src/{resource,diagnostics,pipeline}.rs`、`crates/spirula-train/src/{plan_transient,native_resident_window}.rs`、`crates/spirula-application/src/training_presentation.rs`。
  - C++ 参考　`src/engine/EngineState.cpp`、`src/engine/EngineStepTiming.cpp`、`src/app/webviewer/RenderWorker.cpp`。
  - 验收　依现行预算核对热路径分配、锁竞争、host/GPU 计费、readback、缓存回收、资源代际及关闭后释放。区分计费字节与实测显存。第 100–200 步及 10 Hz × 1,000 次预览的吞吐损失可作诊断，提案中的 8% 暂不作硬门禁。R + `cargo test -p spirula-gpu --test resource_lifecycle_synthetic`、`cargo test -p spirula-render --test training_resource_bounds` + G。

- [ ] **T32: 跨模块集成与全量回归**
  - 目标与路径　九个 workspace 成员的正式入口、`tools/xtask/src/main.rs`、`docs/project-plan.md`、相关 phase README、能力矩阵和 `README.md`。
  - C++ 参考　`src/app/TrainerCore.cpp`、`src/app/EvalMetrics.cpp`、`src/engine/EngineCheckpoint.cpp`、`src/checkpoint/Resume.cpp`、`src/app/gui/GuiApp.cpp`。
  - 验收　干净 checkout 复核 T01–T31 证据与候选版本，变更影响的结果重跑。完成 S27 范围内 oracle 回放、真实 GPU、CLI/UI 同场景、隔离包训练→评估→保存→新进程恢复和失败回归，核对退出码、metrics schema 与产物清单。R + `cargo run -p spirula-xtask -- oracle-check --capture "${CAPTURE_DIR:?}"`、`cargo run -p spirula-xtask -- package-check --package "${PACKAGE_DIR:?}"` + G。逐项列出范围外未关闭能力，不代签 V01 或整个项目发布。

## 独立环境验证 · 不进入串行队列

**V01 · P2-F08 真实 wgpu surface present**　状态单独维护在 `docs/project-plan.md`，与训练和业务主线并行，
仅在具备窗口条件的独立验证工作中执行。保留 Phase 2 出口要求。

- 目标与路径　`crates/spirula-gpu/src/{context,present,smoke}.rs`、`crates/spirula-gpu/src/bin/spirula_gpu_smoke.rs`。
- C++ 参考　`src/backend/vulkan/VulkanRuntime.cpp`、`src/app/gui/GuiApp.cpp` 的窗口行为，Rust 继续使用 `wgpu`。
- 验收　R + `cargo run -p spirula-gpu --bin spirula-gpu-smoke -- --surface` + G。验证 capability、format、mode、
  current texture、present 及 surface/device loss。分别保留像素、提交和 Layer C 真实可见性证据。
  当前 smoke 若仅返回 unsupported，按平台记录命令、环境和原因，保持 P2-F08 未完成。readback 和 software paint 均不得替代。
