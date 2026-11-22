# Spirula 3DGS 训练策略完整复刻计划

日期：2026-11-01。本文是后续实现方案，**不代表这些能力已实现或通过验收**。
功能状态唯一来源为 [project-plan.md](../project-plan.md)，当前仍为 **P5-F02**。
参考身份以 [reference-baseline.md](../phase-0/reference-baseline.md) 为准。

提交级实现顺序、模块/状态方案、逐任务测试和合并条件见
[执行任务书](spirula-3dgs-execution-tasks.md)。该任务书沿用 S00–S27，补充严格
oracle、生产采样随机控制、初始化边界与 GPU 原地更新失败契约；未合并的工作
不计入主线进度。本文定义范围/出口，任务书定义下一步如何实施。

[C++ 训练实现复刻与性能计划](cpp-training-implementation-parity.md)补充实际
kernel、设备布局、数据流和同步边界的对照，规定生产候选的集成顺序和正式性能配对。

## 1. 目标、范围和完成定义

**2026-11-15 执行调整**：参考评测直接编译、运行固定版本的 Spirula C++
生产程序；不再新增或扩展 Python 评测工具。先做真实 C++/Rust 训练对照，再按
差异修复生产能力，继续默认策略、增长、评估恢复和完整验收。§5.2 A–H 与
S00 保留为证据/覆盖清单，不再要求先建完 observer/typed/provenance 平台；
工具历史待办冻结、已有文件与证据保留，未通过的验收不升级为通过。以
[任务书 §8](spirula-3dgs-execution-tasks.md#8-开始顺序验收包和风险处理)及
[项目规则](../agent/working-rules.md)为准，数值、随机性、质量与性能要求不降低。
2026-11-17 起先完成[第一里程碑 FT](first-training-milestone.md)（默认 medium 第一次训练），
本计划的完整覆盖与严格门禁随后闭账。

完整复刻固定提交 `9a24f09927944a795e7ba1bd8243a625bf419479` 中
`spirula train 3dgs` 的生效训练行为，保留 Rust / Slint / wgpu / WGSL。
目标包含 Spirula 的实际策略，不限于原始 3DGS 论文的 clone/split/prune。

“100%”分三层，必须分别报告，不能互相替代：

1. **策略覆盖**：primitive=3dgs 可达的训练选项、默认值、预设展开、分支和顺序
   都有 owner、实现和测试。兼容读取、默认关闭、显式 unsupported 不算实现；
   任何参考可执行分支仍不支持时，不能宣布完整复刻。
2. **行为和数值**：同数据、配置、初始状态及随机输入，逐阶段比较前向、loss/VJP、
   optimizer、refinement 和恢复轨迹。离散决策一致，连续量满足预先固定的门禁。
   CPU f64 oracle、参考 f32 和 WGSL f32 分开评价，不能仅看最终 PSNR。
3. **产品闭环**：加载→训练→正式测试集评估→保存→新进程恢复→UI 真实模型展示；
   CLI/UI 共用 application/session，资源不足可解释，失败不发布半状态。

跨编译器随机分布实现、浮点原子归约、FMA/超越函数、不同 GPU 后端不能直接
承诺逐 bit 相同。随机数算法/序列与离散行为仍是复刻对象；固定随机输入的算子
测试不能替代生产 RNG。跨设备数值门禁未通过则该设备保留差异，不降低总体目标。
性能另设门禁，不能用性能通过或画面相似替代策略覆盖。最终交付还必须同时满足
**同数据集、同策略的 held-out PSNR 不低于 Spirula，训练耗时不长于 Spirula**；
数值容差不是允许降低这两个产品目标的额度。

范围包括默认 medium，以及 low/high/ultra 和用户覆写后仍走 3dgs 的实际分支：
SH/可达颜色基、背景、色彩/曝光校正、mask、辅助几何监督、相机/warp、采样、
渐进分辨率/预算、量化、fused/split 执行变体、offload 等选项的准入/拒绝语义、
ROI 权重和恢复。先默认后可选，
最后统一关门；SH0/L2 只作为中间检查点。参考自身的 stub/非法组合按原行为测试，
不因配置名字发明新算法。SfM/深度/法线模型生成、视频解码、网格和其它 primitive
训练不在本目标；消费已有位姿/点云/辅助图及其训练效果在范围内。

## 2. 当前事实与必须先关闭的缺口

Rust 已有真实 GPU 前向/VJP、有界 worker、host RGB L2/Adam、单文件参数/Adam/
sampler 快照，以及早期 CLI train/resume 和 Slint 训练帧探针。训练仍固定初始
log-scale=-1、opacity-logit=-1、identity quaternion 和 SH0；`run_gpu_dataset`
仍使用默认 LossOptions 与 host_test GPU capability，但 CPU/GPU step 已校验
`StepSchedule.step` 并在生产默认 AdamOptions 下消费 plan 中的基础分组学习率与
final-LR。没有完整参考 loss/schedule、refinement 或正式 eval。
P5-F01/P5-F08 已完成只表示原契约，不代表新的策略覆盖已经通过。

2026-11-01 Truck 诊断：14 train / 2 eval、320×180、初始 500 高斯，1,000 步
Rust 14.742 dB，旧参考 SH0 基线 16.925 dB，约束配置 15.069 dB。参考基线增长
到 606 高斯，Rust 保持 500。此数据仅定位问题，不是本计划的验收阈值。
曾复现完整输入估算 8,638,509,392 B 被 1 GiB 预算拒绝、原尺寸 tile 资源错误和
979×546 PNG 超过 480,000 像素限制。缩小输入不算解决这些阻碍。

2026-11-14 项目进展审查：182 次提交（自 2026-11-01），M1–M7 无里程碑关闭。
关键阻塞为 **M1.5**（84 通道差异未归因）、**M1.6**（数值门禁未冻结）、
**M1.7**（重放 harness 未实现）。详细开发计划见
[DEVELOPMENT-ROADMAP.md](DEVELOPMENT-ROADMAP.md) 和 [M1-TASKS.md](M1-TASKS.md)。
预计 M1 需 2 周（至 2026-11-28），M1–M7 全部完成需 3-6 个月。上述阻塞已由 2026-11-15
（直接 C++ 对照，旧工具任务冻结）和 2026-11-17（[第一里程碑 FT](first-training-milestone.md)）
调整取代。

本次计划初验复现主线 `dfb99ce` 既有依赖违规：`spirula-cli` normal dependency
包含 `spirula-io`，`src/run.rs` 直接编码/发布训练 PNG，导致 workspace policy
失败。前置修复 `648ab53` 已把编码/发布移入 application 并恢复 policy；未放宽
架构 allowlist。该修复仅关闭 S00 的依赖前置，不完成 oracle 或策略覆盖。
独立 smoke 还确认现有 resume 将 `--steps` 1→2 视为 plan digest 不匹配；同预算
恢复可加载/导出但未证明继续新增 step。help/capabilities 仍有 train unavailable
旧文案，分别留给 S18–S21，不能把现有命令存在算作完整恢复与配置执行。

**参考身份必须先一致**：旧跑分二进制报告 `2026.9.24 (6b70e20)`，固定源码是
`9a24f099`。例如固定 TrainConfig 的 scale_init 默认为 0.35，seeding 对空值的
fallback 才是 0.5。不能拿旧二进制的帮助、默认值和输出替代新 oracle。
大型数据和产物不提交 Git；用不可变来源、hash、命令、小型 golden 建立证据，
不提交机器专属绝对路径。

本次复核已在干净的固定提交 worktree 上确认新构建程序报告
`2026.10.16 (9a24f09)`，本机 Release Vulkan/MoltenVK 构建的 SHA-256 为
`9fcd759833cca549af689b8cc2696103028d91f242d499e23ea99380d400f275`。
这只是一个已核验的本机构建样本，不要求其它工具链产出相同 binary hash，也不
等于 oracle 张量或 S00 已验收。构建命令、工具链和依赖 hash 必须随采集 manifest
归档。原计划记录的 `.git` 目录误判及 baseline 只警告问题，现由
[源码身份硬门](reference-source-identity.md)修复；有参考时 verify 增加真实源码硬门，
并有 [fresh CMake 凭据](reference-build-identity.md)核对初始 CLI/host observer
profile 的 build/shader/object/binary 来源链；完整生产张量/RNG/replay 仍待验收，
不能从 workspace verify 推断完整 S00 已通过。

## 3. 参考入口和差异账本

下表路径相对固定 C++ checkout；行号仅帮助定位，以提交和符号为准。

| 行为族 | 参考入口 | Rust owner / 主要位置 |
|---|---|---|
| 配置/quality/覆盖次序 | `src/config/TrainConfig.h`、CLI 配置合并 | core 兼容配置；train `plan.rs`；application 准入 |
| 数据/变换/随机点 | `src/data/parsers/DatasetCommon.cpp`、`ColmapParser.cpp`、`RandomPoints.cpp`、`PostSplit.cpp` | io 数据准备；core 相机/变换 |
| KNN/PLY 初始高斯 | `src/app/TrainerCore.cpp:230-425`，seed_splats / seed_splats_from_ply | train 初始化；io PLY；nalgebra |
| batch/采样/渐进 | `src/data/DataManager.cpp`、`src/engine/EngineDataManager.cpp`、TrainerCore setup | io loader/sampler；train worker/schedule |
| 步配置与训练次序 | `src/app/TrainerCore.cpp:510-733`，build_step_config；`src/engine/EngineTrainStep.cpp` | train step/strategy；application session |
| 前后向/appearance | `src/engine/EngineForward.cpp`、`src/engine/EngineColorSpace.cpp`、`src/engine/EngineBilagrid.cpp`、`src/engine/EnginePpisp.cpp` | render 前向/VJP；train appearance 状态 |
| loss/误差图 | `src/engine/EngineLoss.cpp`、`src/backend/vulkan/shaders/multi_scale_loss.slang`、`src/kernels/loss/*` | train CPU/WGSL loss；render 辅助通道 |
| 更新/参数正则 | `src/engine/EngineOptim.cpp`、`src/backend/vulkan/shaders/{optim_geometry,optim_color,optimizer,optim_quant}.slang` | train optimizer；gpu 窄 dispatch |
| revised/MCMC/noise/ROI | `src/engine/EngineDensify.cpp`、`src/engine/EngineConfig.h`、`src/kernels/densify/*`、`src/backend/vulkan/shaders/densify.slang` | train refinement；render 统计 |
| eval/停止/恢复 | `src/app/TrainerCore.cpp` eval/train/save/restore、`src/engine/EngineCheckpoint.cpp`、`src/checkpoint/Resume.cpp` | train 生命周期；io 格式/原子发布 |

S00 生成字段/分支账本，每条记录包含：reference commit、字段/分支、默认值来源、
preset/quality/CLI 覆写、触发条件、轨迹影响、Rust consumer、feature/slice、
fixture/golden、验证结果和已知差异。盘点实际宏及展开结果后确定条目数，不把
旧的 251 字段兼容读取数量当作参考全量范围。
每个接受的训练字段必须有真实 consumer，静默 ignore 是失败。参考注释/帮助/
默认声明与实际执行有冲突时，用固定 oracle 的可观测行为核验并单列差异；
不能在复刻途中悄悄“修正”参考算法。必须的 Rust 安全增强保留，但要明确其
触发条件、错误差异和对正常训练轨迹无影响的证据。
默认关闭项用单项激活测试，组合按共享状态/互斥/消费链做成对和边界测试，另跑
全部默认路径；不能只测几组 preset 声称完全覆盖。

### 3.1 已核对的范围边界

固定提交 `TrainerCore.cpp::train_config_unsupported` 的实际准入优先于配置名和
底层 kernel 是否存在。以下是已核对的边界，完整账本还须补其它校验及调用链。

| 配置或组合 | 固定参考行为 | Rust 实现任务 |
|---|---|---|
| `use_bvh=true`、`use_camera_optimizer=true`、`deblur_training_images=true` | 训练入口拒绝 | 保存拒绝 fixture；不另行开发这些算法作为本目标前置 |
| 非空 `optimizer_offload`、`cache_images=gpu`、`train_frame!=points` | 训练入口拒绝 | 兼容读取后执行准入拒绝；不静默回退 |
| `quantization_level` 不为 0 或 1 | 拒绝 | 0/1 各走真实生产分支；其它值边界测试 |
| `dead_criterion!=opacity` 且关闭 revised | 拒绝 | revised/MCMC 组合测试；不能单独激活无效组合 |
| learned score 与 revised/loss map/world-gradient/power 不兼容 | 拒绝 | 把完整谓词记入账本，逐条件反例及合法正例 |
| `sb_lobes>0` | Vulkan backend 可达，非 Vulkan 拒绝；另有范围校验 | 记录后端能力；不能因默认 0 排除其实现范围 |

直接盘点 `SS_CONFIG_FIELDS` 宏得到 **251 个唯一字段**，与旧 Rust catalog 数量一致。
这只证明字段集合可比对；分支数、消费覆盖率和实现完成率均不得由 251 推算。
primitive 的文字搜索、生成文件中的注释命中也不构成执行分支证据。

## 4. 接口和模块方案

以下是建议位置，尚非已经存在的 API；复用现有边界，不另造训练引擎/配置系统。

- 扩展现有 TrainPlan 的版本化 payload：生效策略、字段 consumer、reference
  identity、数据内容/相机/划分/预处理 digest、数值模式及必需能力；保留旧 schema
  读取。StepSchedule 由纯函数从 plan + committed step + 参考 epoch 状态导出，
  step 必须实际消费；配置承认与执行支持分开。
- 按切片需要，从 `spirula-train/src/optimization.rs` 分出 initialization、schedule、
  loss、optimizer、refinement 模块；只做任务需要的提取，保留 run_gpu_dataset /
  render_gpu_parameters 兼容入口。
- train 拥有参数、Adam、appearance、采样/增长状态和 loss/optimizer/refinement
  WGSL；render 拥有投影/排序/合成/VJP WGSL；gpu 拥有不透明资源及 family/version/
  layout/context 校验。训练 shader 目录是本计划新增的所有权约定，规则见
  [runtime-contracts.md](../phase-0/runtime-contracts.md)，不开放任意 shader 绕过校验。
- 扩展 render 设备态前向/反向接口，loss→VJP→optimizer 共用不透明 buffer；保留
  host readback/f64 oracle 作诊断。CPU f64 Adam 不作为参考生产更新的最终替代。
- application 统一准入/训练/恢复/eval/事件和已提交模型快照；UI/CLI 不直接 IO/GPU。
  视口只读快照，改变观察相机不得改变训练 sampler/RNG。

### 4.1 状态载荷和执行契约

| 边界（建议名称） | 输入→输出 | 必须保持的不变量 |
|---|---|---|
| resolve strategy | loaded config + prepared dataset summary + actual capability + budget → 扩展的 TrainPlan | 每个生效字段有 consumer；保留输入/展开值/身份；不创建大张量 |
| initialize training state | plan + prepared points/cameras/PLY + RNG → model/optimizer/appearance/refinement/sampler 初态 | 所有数组相同 full-source 身份；dtype/SH stride/容量/随机流可核对 |
| schedule step | plan + committed step/epoch + sampler/deficit → 候选 batch/slot/divisor/StepSchedule | 不提前提交 sampler；执行者不能自行重算另一份 LR/SH/触发规则 |
| execute step | device state + bounded batch + StepSchedule → 新 generation + 有来源 step 的指标/统计 | data gradient、正则、更新、refine/noise 顺序与参考相同；安全失败边界明确 |
| snapshot/evaluate/save | committed generation + plan/dataset identity → 有界只读快照/指标/完整 generation | 不消耗训练随机流；不读取正在更新的半模型 |

建议运行态分为只读 Plan、可持久化 LogicalState（采样/计数/RNG/阶段）及
DeviceTrainingState（模型/梯度/Adam/appearance/refinement）。checkpoint 是
两类状态在同一提交边界的表示；不能只序列化 DeviceTrainingState 的均值和颜色。
具体 Rust 类型沿用或扩展现有结构，不为上述每个表行创建通用抽象框架。

参考非 fused 的逻辑顺序为：准备候选 batch/step config→前向及 appearance→
loss/评分图→appearance/raster/projection backward→splat/background/grid/PPISP
更新→refinement/每步噪声→发布 committed generation/采样游标/事件。
fused 路径在反向内嵌更新，须单独导出 golden；不能机械套用非 fused 的清零/更新
时序。原地更新之后失败需转不可继续状态并恢复，禁止假装可以只回滚采样游标。

两个易错的参考规则必须有小型独立 golden：

- `scheduled_lr` 在初末值非零且 final 存在时采用
  `lr * (final/lr)^min(step/max(max_steps,1),1)`；存在 warmup 时，再取与
  `lr * min(step/max(warmup,1),1)` 的较小值。缺 final、零值、边界与有效配置
  校验分别测试，不能把所有 LR 一概线性衰减或把 max_steps 当成终止步数。
- split batch 的数据梯度按参考聚合后统一归一化，参数正则在相应更新阶段加入；
  每子批次重复添加正则再平均可能不等价。每步一次 EMA 在子批次中的衰减需按
  参考转换（如 beta^(1/B)），评分统计按各自 max/sum/avg 规则合并。split 与
  fused 的有效/拒绝组合按 build_step_config 和实际 engine 分支共同核验。

## 5. 详细切片

S00–S27 为本文内部工作项，不是新增全局 feature ID，不改变 75 个编号。
除静态参考盘点外，后续切片以其实际依赖的已验收产物为输入，不先写占位 API
再宣称覆盖。下面的文件落点是任务定位建议，实施前检查现有结构并优先复用。
每个切片独立提交/worktree、可回滚。当前保持 P5-F02；先行验证不提前提升其它
功能状态。owner 是原功能责任归属，跨层改动仍须遵守架构。

### 5.1 提交级交付与优先落点

每个 S 项可拆成 CPU/reference、WGSL/device、application/入口三个顺序提交，
但只有三者适用部分全部通过才关闭该 S 项。先记录参考和 oracle，再写 CPU 与
独立导数测试，再接 GPU/生产路径，最后作真实配置/故障/资源验收。不得只合入
一份函数测试就把整个切片标完成，也不要求无需求的层都增加代码。

| 切片 | 优先落点（相对 workspace） | 提交级产物 |
|---|---|---|
| S00–S01 | `fixtures/` 小型 oracle；`tools/xtask` 既有检查；`spirula-train/src/plan.rs`；application | 字段/分支账本、身份 manifest、版本化 effective plan 与逐字段消费测试 |
| S02–S04 | `spirula-io` loader/sampler；train 从 `optimization.rs` 提取所需 initialization/schedule | prepared dataset digest、初态/抽样/触发 golden、预算与失败/恢复测试 |
| S05 | `spirula-render/src/` 既有 forward/VJP 与 shaders；`spirula-gpu` 窄 family | 完整通道/SH/相机 CPU/GPU 对照；保存态和布局版本兼容 |
| S06–S08 | `spirula-train/src/` loss/optimizer；`spirula-train/shaders/` | loss/map/gradient 与 moments/delta golden，分组 LR/正则/四元数逐步测试 |
| S09–S11 | train state/shaders；render device handles；gpu validated dispatch | 常驻资源生命周期、复制/同步计数、appearance/量化/fused 路径证据 |
| S12–S15 | train refinement/shaders；render 统计；gpu resource boundary | 分数→采样→迁移→提交黄金轨迹，增长失败/取消/峰值报告 |
| S16–S20 | train eval/checkpoint/worker；io schema/原子写入；application | 正式 metrics manifest、全状态 schema、新进程恢复和故障矩阵 |
| S21–S22 | application session/presentation；CLI adapter；Slint view model | 共享命令/事件及真实交互模型视口，隔离包和 UI 验收 |
| S23–S27 | fixtures 小报告；离线 benchmark runner；phase evidence docs | 多场景配对原始结果、覆盖审计、重放命令与结论；大型产物留外部 |

参考清单建议以版本化小 JSON 保存，键至少为 `reference_commit / behavior_id /
config_field / trigger / expected / rust_consumer / owner_feature / slice /
fixture / evidence / difference`；未确定默认值填待核验并阻止该条关闭，不能写成
猜测常量。benchmark manifest 至少绑定两端 commit/binary hash/build flags、
硬件/backend/driver、数据/相机/split/预处理 hash、resolved config/seed、计时
端点/缓存/重复次序、metrics 原值与产物 hash。不要把计划中的这些字段名描述为
当前已支持的生产 schema。

### 5.2 首轮实现任务书与交付顺序

以下仍归属 S00–S04，不增加全局功能编号。按 2026-11-15 调整，它们是证据/
落点清单，不是全部工具完成后才能开发的串行顺序；直接 C++ 运行优先，
必要证据随对应训练功能核验。B/C/D 不再授权新增 Python 评测工具。

| 顺序 | 具体实现与边界 | 必交产物及验收 |
|---|---|---|
| A：S00 身份校验 | 修复 `tools/reference-baseline.sh` 的 normal checkout/worktree 识别；验证规范化根目录、固定 commit、允许的 origin 和 tracked cleanliness。独立核对实际执行 binary 的版本/hash/构建来源 | 正常 repo/worktree 正例；错误 commit/origin、脏 tracked file、非仓库/仓库子目录、错 binary 反例均失败。不能只改路径指向旧 binary |
| B：S00 观测器 | 离线 adapter 链接固定 reference 的生产对象/API，调用 preset/resolve、seed、step config 和 engine；不复制公式、不修改训练算法 | observer 源码/编译参数/hash、输入 recipe、原始输出、退出码；只读采集的生产行为证据 |
| C：S00 账本与重放 | 对每个字段记录默认/预设/显式覆盖、准入、实际 consumer/条件、owner/切片及 fixture。Rust harness 严格校验小 golden manifest 后重放 | 251 字段集合一致且无遗漏；每个行为分支独立记录；缺张量/错长度/hash/次序/身份不得继续。普通测试不启动 C++ 构建 |
| D：S00 数值基线 | 默认及 low/medium/high/ultra 配置，tiny 初始化/step，以及代表性 forward/loss/VJP/moments/update/refine 实测；重复参考样本冻结逐算子门禁 | 原始与规范化配置、输入和输出张量、RNG 状态/随机输入、重复误差报告。仅 host config dump 不关闭 S00 |
| E：S01 生效计划 | 在现有 `plan.rs` 上接真实 GPU capability，保存 input→resolved→consumer 映射和预算项；生产 step 消费同一 plan | 每个轨迹字段改变要么改变实际执行，要么在准入拒绝；分别测支持范围、设备限制与用户预算；无 `host_test` 生产替代 |
| F：S02 数据准备 | 复用 io loader，生成稳定 image/camera/split/transform/监督通道 digest；各阶段共享有界预算 | 逐像素/逐相机 oracle；GT 与相机变换匹配；损坏/取消/超预算不提交 sampler；导出上限训练前诊断 |
| G：S03 初始化 | 在 train 增加初始化模块，复用 io 读取点/PLY；先精确小样本 KNN，再实现可扩展搜索；输出模型及 RNG 后态 | 不足邻居/重复点/cap/随机补点 golden；所有参数、SH stride、optimizer 初态可比；替换均匀 scale/logit/rotation 的现有生产 seed |
| H：S04 调度落地 | 将 step schedule/采样与参考 epoch 状态接入现有 worker；执行者消费 batch/SH/divisor/LR/触发谓词 | 至少跨 epoch、SH/warmup/refine 前后一步的 trace；失败重试/预取乱序和恢复一致；不再忽略 `_schedule` |

S00 采集和读取还必须明确以下细节，以免 golden 自身改变参考行为：

- 命名 quality 的 resolved config 保持完整默认；tiny recipe 若关闭预分配或降低
  splat cap，只作用于该 recipe，逐项列出 override，不能改写默认质量配置。
- 保存 reference 原始配置字节。其 `JsonField.h::emit(float)` 使用 `Infinity` /
  `-Infinity` 扩展字面量；严格 JSON manifest 另用明确的带类型 sentinel 表示。
  只允许字段白名单及可往返转换；不能把 `inf`、NaN、null 或截断常量互相替代。
- 每个张量包含 dtype、endianness、shape、stride/order、单位、字节数和 hash；
  先以 checked arithmetic 验证 shape×dtype/stride，检测短读写。四元数次序以
  生产存储为准，附旋转矩阵样例；元数据不得同时宣称不同次序。
- tiny 点云输入也持久化内容/hash，记录 compiler/标准库/RNG 算法与状态；
  固定 seed 不能替代固定 draw，也不能证明跨语言随机分布实现相同。
- 触发 trace 调用生产 `densify_grows_at` 等谓词，覆盖边界前/当步/后一步。
  `refine_start+refine_every` 不一定是首个 refine，不能用推算标签冒充观测。
- 原生 `engine_train_parity` 使用人工配置、固定 bin/tile 且关闭增长，不能冒充
  TrainerSession 默认采样、初始化或增长。该人工配置还可能通过每步 size clip
  产生非有限 scale；必须先审计原始张量与 recipe。PASS 或忽略非有限值的比较
  不能使其成为健康更新 golden，详见[执行任务书 §2.1](spirula-3dgs-execution-tasks.md#21-已核对必须落实的参考陷阱)。
- `seed_splats` 的固定 seed 不控制 DataManager 的时钟采样 seed；同命令重复
  不能直接算作同 seed 配对。S00 必须先验收生产随机控制接缝和 frame trace，
  正式质量/速度测试不得用回放 batch 替代完整生产采样工作量。
- A–D 是同一 S00 的证据链；某一步验证通过不提升 P5-F02 状态。量化/appearance/
  refinement 的完整分支仍在所属切片补齐并于 S24 关账，S00 不宣称已全部覆盖。

### 第一组：固定参考、输入和初始化

**S00 — oracle 身份与覆盖账本（P5-F02，沿用 P0-F01 基线）**

- 先修复已知 CLI→io 门禁（P6-F02 早期入口修正）：PNG 编码/原子发布由
  application 编排其 io 依赖，CLI 只传路径/选项和展示结果，移除 normal io
  dependency 并同步 lockfile。保留既有参数/输出/取消语义；子进程输出 golden、
  policy 和完整 verify 恢复通过，不能新增 CLI→io 例外。这不提前完成 P6-F02。
- 从干净 9a24f099 按参考构建入口重建离线程序，记录源码、工具链/backend、编译
  参数、binary hash/version、完整配置和数据 hash。使用既有 parity/test API；
  必要的观测适配器独立且带 hash，不改算法，不引入 Rust 运行时 C++/CUDA 依赖。
- 导出默认 3dgs/各 quality 的 config、初始张量、step config、batch/随机输入、
  前向/梯度/moments/更新/refinement 状态；golden 有 dtype/shape/单位/次序/version。
  Rust 自己生成的结果不能是唯一 oracle。
- 验收：身份不符即失败；训练字段无未归属项。缺构建依赖可先静态盘点，但 S00
  不通过，不能发布新的训练对齐结论。

**S01 — 生效策略和真实预算（P5-F02，补强 P5-F08）**

- 按参考次序展开 preset/quality/显式覆盖，建立所有训练字段 consumer。替换
  host_test capability，使用实际 context 的窄能力值；设备限制、用户预算与估算
  上界分开。核算参数/SH/Adam/量化/前后向/sort/暂存/增长/快照的同时存活峰值。
- 大分配/上传在准入之后；未支持项报稳定字段错误，不回退 L2/SH0。默认预算
  不可无条件覆盖用户设置，也不以设备总内存冒充可分配显存。
- 验收：轨迹字段改变会改变计划或被拒绝；真实设备、超预算、Truck 失败有分项
  估算/限制/字段和可执行尺寸诊断；失败无部分训练状态。

**S02 — 输入与预处理对齐（P5-F02，复用 P3）**

- 对齐解码尺寸与 metadata 的缩放、EXIF、mask/alpha、深度/法线、位深、色域/
  transfer、rounding、split、center/train-frame/relative_scale/outlier/ROI，
  以及 warp 后 slot→原相机映射；不能对畸变相机强制用零畸变 pinhole。
- loader 按参考需求支持有界 F16/F32/辅助通道，不统一压 RGB8；cache/预取/上传
  共用字节预算。训练导出独立声明受预算限制的能力，与 decode 一致预检，保留
  既有预览安全上限，不简单删除限制。
- 验收：尺寸不匹配/方向/色彩/mask/深度单位逐像素 golden，变换后的射线/点/
  监督一致；损坏/取消不推进采样；训练通过后不能才发现 PNG 尺寸不可导出。

**S03 — KNN/点云/随机/PLY 初始化（P5-F02）**

- 对齐 cap/min_init_fraction 的取点、重复和 jitter；4-NN 的距离定义、自身排除、
  重复点/不足邻居按 oracle；log-scale 使用生效 scale_init×参考距离+epsilon，
  opacity 用参考 logit，随机 quaternion、RGB→DC、全同色随机化一致。
- 支持无点云 never/auto/always 的分布/中心/spread，seed cloud、init-ply/
  add-points、relative-scale 与 resume 优先级；公共数学用 nalgebra。先小型精确
  KNN oracle，再做可扩展精确搜索，不无证据地改近似 KNN。
- 验收：0/1/少量/重复/稠密点、cap/扩充/同色；同随机输入逐参数 golden；
  实际大点云的内存/时间有证据。

S03 的[参考种子数值切片](seed-initialization.md)已具备可复算实现，
但训练入口、真实初始化数量/capacity 的预算和共享颜色基模型尚未采用；
不能据 CPU seed golden 提前完成生产初始化或质量/耗时门禁。

### 第二组：采样、渲染、loss 和优化器

**S04 — step 配置与采样（P5-F02，补强 P5-F01）**

- 对齐 uniform/deficit、尺寸 group 抽样、batch/split_batch、max_batch_per_epoch、
  epoch/渐进分辨率 setpoint/渐进 cap；保存 CPU/GPU RNG、group/游标/deficit 状态，
  不只保存 seed。记录每步 frame/slot/divisor，并区分发号/完成/消费/提交顺序。
  固定参考 DISK 路径按解码完成队列消费，seed 相同仍可能改变帧序；CPU 路径
  的受控结果不能外推。Rust 既有有序预取若作为增强须显式记差异，不能静默
  宣称参考 DISK 等价。源码与跨 epoch/增长实测见
  [采样顺序证据](sampling-order-evidence.md)。
- 初始化 mt19937(42) 与 DataManager mt19937_64 分流核验；后者配置 seed=0
  时使用 steady_clock，TrainerSession setup 没有赋非零 seed。依赖 S00 的实际
  生产控制接缝，不虚构 CLI seed 参数；受控训练、固定 draw 重放和未控重复分报。
  仅固定该 seed 也不足以关闭全会话重放：CPU 同帧序的千步参考重复仍出现不同
  relocation 事件；保留首个分歧并逐阶段定位，不把长程差异直接变成算子容差。
- 明确零起始 step、显示步数、Adam counter、SH/warmup/save/eval/refine 边界；
  max_steps 的 LR 时域不能混作训练终止步数。不能以同 seed 的 Rust StdRng
  替代参考 RNG/分布。batch reduction 与 loss 分母按参考，不默认平均即相同。
- 验收：0/1、各触发点前后一步、跨 epoch、混尺寸/预取乱序、失败重试和恢复。

**S05 — 3dgs 前后向完整范围（P5-F02，补强 P4）**

- 扩展 SH 1–4/VJP（固定 ColorBasis 和原生 seed degree-4 布局已确认）、viewdir→mean、颜色 clamp 分支、active SH 和最大 buffer stride；
  sb_lobes 等颜色基若在 3dgs 可达则纳入，否则保存参考拒绝证据。补实际相机/
  畸变或 warp 路径，不能把 P3 解析相机成功当作训练支持。
- 对齐 covariance/filter、footprint/椭圆 tile 拒绝、depth key/ties、cutoff/
  early-out、expected/median/法线/畸变 moments、mask tile skip 及导数，分别证明
  packed/unpacked、bin/tile 自适应搜索的可达行为和状态；BVH 保留参考入口
  拒绝证据，不增加 BVH 算法任务。不外推已有 SH0/pinhole 的完成范围。
- 验收：中间 buffer/VJP/逐参数 FD、硬阈值两侧、空可见/高重叠/大 footprint，
  每个新通道都有独立参考输出。补各向同性/近各向同性的 CPU 理想不变性、
  原生/Rust 重复误差和 VJP→更新组合验收，依据[敏感性证据](isotropic-update-evidence.md)
  区分固定 pixel、固定 raster 与完整 backward 的误差来源。

**S06 — RGB/YUV/SSIM 基础 loss（P5-F02）**

- 按 build_loss_weights 实现 RGB L1/L2、Y L1/L2、U/V L2 和混合权重归一化；
  对齐通道/像素/mask/batch reduction、L1 零点、饱和和亮度归一化。
- 实现 SSIM 与默认 ssim_blur_tolerant：窗口、padding、尺度、常数、score→loss、
  解析导数、多尺度下采样和最小像素规则；先 CPU oracle 后 WGSL。
- 默认 `TrainingStep` 已通过有界 CPU loss composition 消费已签名 plan 的原生
  权重和 SSIM 配置；显式 `LossOptions` 仍保留旧 RGB L2 诊断路径。GPU-native
  loss kernel、完整 alpha/geometry 监督和感知替代仍属于未关闭范围。
- 验收：scalar/pixel gradient 对照及 FD；黑图/常量/边缘/单像素/全 mask；
  配置选择器真正切换执行实现，不将现有 alpha/depth 平方项冒充参考监督。

**S07 — 感知/几何监督与评分图（P5-F02）**

- 补 s_cielab/FLIP、多尺度、alpha 上下界、depth/normal/畸变/mean-median 等参考
  实际支持项和 warmup；缺辅助输入和无效组合按参考处理。
- 分清训练梯度、诊断和 densify 评分图；实现 loss_full、SSIM full/cs/structure、
  edge/robust-edge、感知图及 NMS、clip quantile/power/normalization，输出各
  max/sum/avg 需要的统计，不用当前绝对屏幕梯度替代参考误差图。
- 验收：每项 scalar/gradient/map golden，关闭项无梯度；median/normal 缺输出时
  先完成 S05 的通道/VJP，不用占位零值绕过验收。

**S08 — 参考更新和参数正则（P5-F02）**

- 对齐分组 LR/指数衰减/warmup、train-frame/scale-agnostic mean、bias correction/
  per-splat birth step、beta/epsilon、grad_scale、未渲染项和非有限输入处理。
  GPU 未写 buffer 的故障仍须失败，数值 self-heal 不能掩盖 dispatch 错误。
- quaternion 按切空间投影/Riemannian update，普通 Adam 后 normalize 不算等价；
  对齐 opacity/scale decay、shape/erank/quat/DC/SH/screen/world size 正则、
  reg_rendered_only、时间衰减及颜色 trust-region。
- 验收：逐参数 data/reg gradient、m1/m2/counter/delta/new-value golden；零/
  微小梯度、不可见/新生/非有限参数；触发边界和 100 步轨迹。记录 raw/tangent
  梯度表示和实际切向投影阶段，单算子 VJP 容差不能代替零/近零方向的组合
  delta/new-value 门禁；不按 Rust 当前噪声增大 epsilon 或新增经验截断。
- [原生 fp32 runtime oracle](native-optimizer-oracle.md)已定位 Apple/MoltenVK 的
  SAM mean m1/score 读取更新后 scale、入口 normalized quat/opacity；实现和数值
  对照须显式绑定执行 profile。不能只据 Slang/SPIR-V 的旧局部值推断实际设备
  读写时序，也不把该设备观测推广为其它 backend 已验证行为。

**S09 — 设备常驻闭环（P5-F02）**

- GPU-owned 参数/梯度/moments/counter 与设备态前后向；loss→VJP→optimizer
  共用 buffer，无逐阶段全量 host 往返；只读有界指标、显式快照和 checkpoint。
- 窄化 train kernel families/version/layout，继承 context/generation、submit/
  timeout/OOM 契约。取消在安全边界生效；原地 GPU 更新后出错必须使该 run 不可
  继续，并从完整状态恢复，不能宣称没有实际实现的回滚。
- 同步迁移当前 `worker.rs::TrainingStep` 的“任何 Err 不改状态”约定：明确
  提交前可重试失败与原地写入后不可继续失败，application 统一终态与恢复，
  不在升级设备常驻时保留无法兑现的无条件原子性承诺。
- 验收：CPU/WGSL 一步/多步、故障/释放/快照一致性，每步上传/读回/同步计数，
  cold/warm pipeline 分开测。

**S10 — appearance 全链（P5-F02）**

- 以 EngineTrainStep 实际次序实现 constant/noise/pseudorandom/random/SH 背景、
  transfer/gamut、PPISP、bilateral grid affine/ppisp/loglinear、geometry 校正。
  包含 EXIF exposure 初始化、per-camera/warp-slot 状态、TV/颜色偏移/PPISP 正则、
  Adam/AdaGrad 与独立 warmup/LR，不能只关默认开关声明默认策略通过。
- 初始化/前向/VJP/更新/eval bypass 成套迁移，状态进入预算/快照/恢复；UI 显示
  和评估/导出遵循各自参考色彩链，不把工作色空间直接当显示编码。
- 验收：每相机隔离、开关/顺序、线性/HDR/饱和/色域、梯度/单步状态和共享快照。

**S11 — 量化与执行变体（P5-F02）**

- 先参考 FP32 非 fused，再补默认 quantization_level 的图像、梯度、非 SH/SH
  optimizer state、SH value，block bounds/rounding/饱和与实际 4/8/16/32-bit
  组合；不支持组合按参考拒绝。缺原生 f16 可用经证明等价的位打包，未证明时
  该设备仍不满足完整覆盖，不能静默改变生产算法。
- 补 fused projection-bwd-optim、split/packed 的更新时序和生命周期；
  非空 offload 在固定参考入口被拒绝，只复刻准入错误，不开发 offload 更新路径。
  counter 每步只增一次，量化 bounds 在增长/复制/清零/恢复保持一致。
- 验收：codec/尾块/共享 word 写 golden、量化误差、参考量化一步状态，各融合
  路径分别对照；不得假定 fused/nonfused 天然逐 bit 相同。

### 第三组：Spirula 实际 refinement

**S12 — 累积评分与死亡判据（P5-F03）**

- 接入 alpha×T、loss-map/world-gradient、render visit、radii/oversize、max-weight
  half-life/rebase；当前绝对屏幕梯度不是完整参考评分。实现 mean/max/median/geom、
  blend/power/clip、learned score 状态/延迟、split_weight_by_renders。
  learned score 按 `_learned_score_step` 的阻尼 Richardson–Lucy 更新、ratio map、
  Avg 权重和一步延迟 prior 读回实现；不是凭名字另接一个神经网络打分器。
- 对齐 opacity/max_weight/either、dead_after_epochs→steps、rendered/never-rendered
  与阈值、半衰期缩放、清空时机，不能只根据当前帧可见性判 dead。
- 验收：跨 tile/相机/step 的统计 oracle、触发点/重置、零权重/长时间未访问，
  learned prior 异步延迟的可控状态 fixture。

**S13 — revised relocation/长轴分裂/增长（P5-F03）**

- 对齐 donor 加权采样、dead→relocation、长轴/位移/尺度/opacity 公式、split k
  调度、growth target/cap、max_split_fraction 和 relocation 先消耗 split 预算。
  oversize 先抽、普通 score 后抽及新槽 score 清零严格依参考顺序。
- 参数/DC/SH、m1/m2、per-splat counter、visit/max_weight/score、量化和 src/dst
  同步迁移；参考保留/清零/继承的每类状态单独核对，不能统一重置 Adam。
- 验收：固定 draw 下 donor/dst/count 精确相同，连续张量在容差内；单 donor
  多次复制、cap 满、零分数、全 dead、增长预检失败不发布半迁移。

**S14 — MCMC 旧分支、每步噪声、ROI（P5-F03）**

- 实现 revised=false 的 relocation/add，revised/MCMC 各自噪声/衰减/协方差依赖/
  RNG/hash/step 流；不能只在 refine 触发步加噪声，也不能自行假设停止增长后
  就没有噪声，范围以实际调用链为准。
- 补 screen/world-size clip、ROI/region 权重/opacity fade 对 donor 采样的影响；
  消费已有 region 即可，不扩成完整编辑 UI。
- 验收：固定随机输入的迁移/noise golden，生产 RNG 序列和重复统计检验；
  ROI 边界/极小 opacity/refine start-stop/零新增但仍有噪声。

**S15 — 状态发布与压力（P5-F03）**

- 重映射/增长作为提交边界，维护 scratch/capacity/快照 generation；参考重定位
  而非删点的分支保留真实数量语义，不擅自添加论文式 pruning。
- 验收：首次 refine、至少两次增长、cap/渐进 cap、量化 block 跨界、all-dead/
  empty 参考行为、取消/OOM/device lost；对照 num_dead/relocated/added 和状态轨迹。

### 第四组：评估、恢复与产品接入

**S16 — 正式 eval 与共同指标（P5-F04）**

- 固定 train/eval/validation ID，渲染与 GT 关联不依赖异步输出编号；复刻参考
  L1/PSNR/SSIM、颜色校正版及拟合规则。LPIPS 的可选入口若可达，固定权重/版本/
  预处理；参考本身不可用的配置保留对应行为，不能冒充已计算。
- 最终主 PSNR 定义在 S00 冻结：共同评估器对两端同 ID 的 held-out 渲染使用
  相同色彩/动态范围和 MSE→dB 聚合。未校正 PSNR 与颜色拟合后指标分别列出，
  不在看到结果后更换主指标，也不在测试集上调参或选择最佳 checkpoint。
  已核对的参考公式和 padding 见第 7.1 节；正式验收消费量化前 float 图像，
  PNG 图像只承担展示及另外标明的诊断。
- 输出 metrics/config/manifest，分清 sampled train loss、训练图和 held-out。
  增加 eval frame/split 入口，替代临时 checkpoint 适配器；eval 不消耗训练 RNG。
- 验收：单图/空 eval/错序/尺寸/色彩误配、评估前后训练状态一致。P5-F02 可先行
  做只读固定视角诊断，正式 eval 状态仍由 P5-F04 验收。

**S17 — 进度、快照与测量（P5-F04）**

- 发布 committed step、actual SH/divisor、ran/next splat count、loss 分项、
  train/eval/save CPU 时间、可用 GPU timestamp、readback/sync 和可核算峰值。
  异步指标带来源 step/延迟，不把旧 loss 无标记地对应新模型。
- UI latest-model 使用有界只读快照和独立频率；eval/save 一致快照计入预算，
  慢消费者不得阻塞训练或无限堆积。
- 验收：满队列/迟到事件/慢 UI、暂停时钟、取消延迟和持续压力下资源稳定。

**S18 — 全状态 schema 与兼容（P5-F05）**

- 包含模型/active SH、optimizer/量化/appearance、global/per-splat step、LR/schedule、
  CPU/GPU RNG、group/deficit sampler/预取承诺边界、score/learned prior/visit/
  max-weight、渐进阶段、数据内容/相机/划分/strategy/能力 digest、reference 身份。
- 核验参考 checkpoint 实际保存的每个状态：可映射则兼容读取，未保存的隐藏
  状态不能伪造。区分模型重启/容差恢复/可重放恢复；严格恢复缺关键状态即拒绝。
  保留 Rust schema1 reader，但不能自动提升为完整参考训练策略恢复。
- 验收：reference→Rust 状态、Rust 兼容导出→reference 可表达部分；明确格式
  无法容纳的状态，不以静默缺省值代替。先对参数/moments/counter/RNG 做所需
  位保留的 writer/reader 对照，区分现有 JSON 近似读回与 lossless 状态；
  保留旧摘要/reader，不通过无迁移证明的全局浮点解析变化重签历史计划。

**S19 — 原子发布与新进程恢复（P5-F05）**

- 按 generation/manifest/hash/completion-marker/原子指针发布；安全 step 边界
  排空或保存在途预取/GPU 状态，io 管持久化、train 管训练语义。
- 验收：N+M 与 N→保存→退出→恢复→M，跨 SH/warmup/epoch/refine/分辨率切换，
  覆盖 FP32/默认量化/appearance；各写入边界注入故障、损坏，保留旧完整版本。
  同机/跨 GPU 允许的恢复级别分开，不声称未证明的跨设备位级一致。

**S20 — stop/cancel/异常（P5-F06）**

- 明确 Stop 的安全边界/save-on-stop、Cancel、Pause/Resume、数据解码重试、
  timeout/device lost、发散和不可重试错误；对齐可观察语义，保留原子发布等
  Rust 安全增强，增强点单独列账。
- 验收：加载/前向/loss/更新/refine/eval/save 注入故障，单终态、退出码、取消后
  checkpoint 可读、下次训练资源可回收；不可把部分更新继续用于训练。

**S21 — 共享服务与 CLI（P5-F07；P6-F01/P6-F02）**

- 现有一次性 training presentation 探针接入 application 服务；同一 plan 驱动
  start/stop/resume/eval/export。支持 config/覆写、split/尺寸/预算/seed/输出策略，
  导出输入和 resolved config；help/capabilities 对应真实支持项。
- 保持旧 train/resume 参数兼容或明确迁移信息；CLI 不新增 io/render/gpu 依赖，
  无源码训练包能跑加载/训练/eval/保存/新进程恢复。
- 验收：子进程冲突/非法组合/中断/恢复，CLI/application 的状态/错误/结果一致；
  P6 完整完成仍需其余集成门禁，不因早期命令存在而提前标记。
- **先行证据（不关闭 S21/S22/P6-F01/P6-F02）**：[opt-in native owner session
  bridge](../phase-6/native-owner-session-bridge.md) 可在 application 内跑有界
  `NativeModelOwnerStep` 并排放类型化进度/终态；窄 CLI
  [`train-native-owner`](../phase-6/native-owner-cli-adapter.md) 经该服务输出
  JSON lines；[presentation/UI probe](../phase-6/native-owner-ui-bridge.md)
  暴露 start/stop/snapshot（无 GPU/IO 类型进 Slint）；窄
  [`NativeOwnerStart`/`Stop` CommandPayload](../phase-6/native-owner-session-cmd.md)
  经既有 `submit` 邮箱接线；[UI session view-model](../phase-6/native-owner-ui-session-model.md)
  经 subscribe/poll 消费该路径。默认 worker 与完整 help/设计屏仍待。

**S22 — Slint 真实训练可视化（P6-F03–P6-F06）**

- 数据目录/相机摘要、配置/资源预检、start/stop/resume/eval/指标经 application。
  显示已提交的 3D 高斯模型，可交互观察相机并选择训练/测试视角；一次训练结束
  PNG 或 host-frame 探针不算完成。
- 快照带 version/step，视口尺寸/刷新频率有预算；独立视口不改变训练 RNG；
  沿用既定呈现路径，不把 readback 展示当 P2-F08 surface present 通过。
- 验收：UI/CLI 同配置状态/指标/保存结果一致，训练中交互/慢窗口/关闭/恢复，
  真实可见性和每帧复制/同步/延迟证据。

### 第五组：范围收口、质量和性能

**S23 — 默认策略端到端（P5-F07）**

- 使用固定源码 oracle 的默认 3dgs medium，保留实际默认选项；核验初始化、
  loss/参数/moments、首次 refine、跨 warmup/增长、eval/resume。
- tiny→完整 Truck；短跑未触发的默认项不算覆盖。通过后仅称默认路径对齐，
  可选分支未完成时不宣布 100%。

**S24 — 全部可选分支和组合（P5-F07）**

- 逐行关闭账本：quality、HDR/线性、perception、warp/畸变/混尺寸、随机/PLY、
  mask/辅助监督、background/校正、deficit、渐进预算、revised/MCMC/ROI/learned
  score、量化/fused 和 resume 适配；offload 等参考 stub/拒绝分支保存相同证据。
- 验收：每个可达字段有启用/关闭/边界和相关组合测试，无静默 ignore、无未归属
  项，不以默认关闭或仅保留兼容字段豁免有效分支。

**S25 — 多数据集质量与轨迹（P5-F07；P9-F02 汇总）**

- 基准集首选完整 Tanks & Temples Truck、Mip-NeRF 360 bicycle（室外）和
  room（室内）；来源/许可/容量先核验，不能获取时只在跑分前登记替代场景及
  理由。固定来源/hash/split、
  参考默认训练步数、相同分辨率/SH/quality/预算。镜像尺寸变化进入 manifest，
  不与官方未修改输入混称；小图诊断不替代完整场景。
- 每场景至少三次同 seed 配对运行，记录短程状态、最终 held-out PSNR/SSIM/L1/
  可达 LPIPS、增长曲线/事件；区分随机重放与生产运行。每场景的配对 PSNR 差
  `PSNR_Rust - PSNR_Spirula >= 0`，配对均值也须非负，不能跨场景抵消下降。
  配方与主 checkpoint 选择在训练前冻结，不用 held-out 指标反复挑参数。
  reference 自身重复提供噪声底；存在未解释波动或置信不足时增加重复并定位，
  不能改为允许 -0.1 dB 后宣布达标。

**S26 — 性能/资源（P9-F02；P5 各切片持续测量）**

- 同机 release、同策略/质量/尺寸/seed/高斯预算，预热且区分 cold/warm，至少
  三次；测 time-to-quality、step 分布、分阶段 CPU/GPU、IO/保存、同步和峰值。
  不用估算当显存实测，不对 debug 与 release 发布速度倍率。
- 主计时是 CLI 进程启动→数据准备/初始化→完整训练→同等最终 eval/产物发布→
  GPU 排空后退出的 wall time；同步报告纯训练 wall time，编译/数据下载不计入。
  两端相同 eval/save 频率、产物和缓存状态，不能只在 Rust 端剔除初始化、读回
  或保存；若参考需要单独 eval，外部 runner 以相同端点合计。
- 每场景至少三次同 seed 配对、交替执行，禁止两端并发争 GPU；使用同一设备
  和正常生产后端，不人为选择较慢的参考路径。每对及均值均要求
  `T_Rust / T_Spirula <= 1.0`，同时通过 S25 的 PSNR 要求；cold/warm 分别报告，
  不用 warm Rust 对 cold Spirula。热降频/后台负载异常可按预先固定规则重测，
  不挑最快单次。策略未对齐时只能报告诊断速度。
- 优化必须重跑相关 golden/质量门禁；性能通过不豁免策略或数值缺项。

**S27 — 最终复核与声明（P5-F07；P6-F06/P9-F02）**

- 导出策略覆盖、provenance、数值/RNG/恢复/资源/性能/UI 证据清单；差异要么
  修复，要么明确未达到目标，不能带有效未实现项宣布完整复刻。
- 唯一 verify + 离线 oracle replay + 真实 GPU + 产品 E2E 全部适用门禁通过才关门。
  upstream 更新是新的基线迁移，不能自动继承旧的完整复刻声明。

## 6. 依赖、顺序与阶段出口

技术依赖：S00→S01→S02→S03→S04→S05→S06→S08→S09。
S07 在所需 render 通道完成后接入，S10/S11 完成默认 appearance/数值路径；
具体补充依赖为 S05→S10、S06/S05 辅助通道→S07、S08/S09/S10→S11；
实现量化/融合前先取得对应非融合状态 golden，评分进入 S12 前须消费 S07 真实图。
关闭 P5-F02 前 S00–S11 均需相应证据。之后 S12→S13→S14→S15，refinement
必须先具备真实评分消费者，不能用 L2 梯度或另一算法的统计替代。
S16 的只读固定视角诊断/状态导出可在 P5-F02 先行，正式 P5-F04 验收不提前。

后续 S16/S17→S18/S19→S20→S21/S22→S23/S24/S25→S27；S26 持续记录。
每个全局功能仍独立 worktree/提交/完整门禁后再推进状态；上述技术依赖不授权
未经用户要求的多 agent 并行开发。P2-F08 独立，不用训练对齐关闭其出口。

| 检查点 | 必须可核验的结果 | 不足时处理 |
|---|---|---|
| A：参考固定 | 从固定源码构建的程序、配置、数据和张量 golden | 先解决 oracle，不宣布数值对齐 |
| B：固定数量 | 输入/初始化/采样/前后向/loss/更新逐项对照 | 定位首个分歧，不靠增加步数掩盖 |
| C：完整策略 | 默认 appearance/量化、revised/MCMC/noise、全部状态迁移 | 保持对应功能未完成 |
| D：产品闭环 | 正式 eval、新进程恢复、CLI/UI 真实模型展示 | 探针不替代完整功能 |
| E：完整范围 | 全可达字段/分支、组合、数据集和设备报告无缺项 | 有缺项就不使用 100% 完成声明 |
| F：质量与速度 | 每场景同 seed 配对 PSNR 差及均值 ≥ 0，完整耗时比及均值 ≤ 1.0 | 任一未达标，继续定位/开发，不以近似对齐关闭目标 |

## 7. 对照测试和数值门禁

按“输入→初始化→schedule/batch→forward→loss/map→raster/projection VJP→
regularizer→optimizer→refine/noise→eval/resume”保存首个分歧，不只打印最终图。
每次报告 raw error、absolute/relative tolerance、归一化方法、seed/draw、
硬阈值分支、dtype、设备/backend、时间/峰值与 artifact hash。

以下是**待 S00 用 reference 重复样本校准并冻结的候选门禁**，不是已经通过的
数值结论。PSNR/耗时硬目标不在可放宽的候选值之内。S00 必须把最终每算子/
通道阈值、理由及异常样本提交，再开始 Rust
对齐；不能在看到 Rust 失败后只放宽阈值。量纲大的坐标/梯度按固定场景尺度
归一化，同时保留原始误差，不能用单一全局误差掩盖某类参数失配。

| 层级 | 比较内容与候选标准 |
|---|---|
| 配置/离散 | 默认展开、触发步、batch ID/slot、RNG 原始序列、固定 draw 的 donor/dst/count、schema/hash 必须精确一致 |
| 编码 | 相同 f32 输入的量化 codec/rounding/布局 golden 精确匹配；浮点前处理误差与 codec 本身分开 |
| CPU 数学/导数 | 远离硬边界的光滑算子 f64 参考初值 atol=1e-8/rtol=1e-6；独立 FD；硬阈值两侧另测 |
| 参考 f32 ↔ WGSL | 归一化连续量初值 atol=1e-5/rtol=1e-3；逐参数 m1/m2/delta 检查，CAS 高重叠单列上界与重复误差 |
| 随机 refinement | 固定 draw 的离散决策精确；生产 RNG 单独序列/分布测试；原子次序引起临界决策差异必须定位，不能以最终分数接近直接豁免 |
| 最终 held-out | PSNR 是硬目标：每场景至少三次同 seed 配对，差值及均值 ≥ 0 dB；SSIM/L1 候选行为偏差为 abs(SSIM)≤0.002、abs(L1)≤0.002（RGB [0,1]），先以 oracle 冻结；报告各次/方差，不跨场景抵消回归 |
| 完整训练耗时 | 按 S26 相同端点计时：每场景配对耗时比及均值 ≤ 1.0，同时满足 PSNR 硬目标；纯训练、cold/warm、time-to-quality 作附加诊断 |
| 恢复 | 同机可控重放的离散状态精确；连续状态使用已冻结算子/多步门禁；完整增长/appearance/量化恢复必须覆盖 |

若 reference 自身波动超过候选值，先复现/控制随机源和执行配置，校准有证据的
门禁或记录暂不能验收；不以任意宽容差证明 100%。最终图像质量通过也不能
替代算子、梯度、随机、事件和覆盖账本。

### 7.1 正式评估口径：已核对的固定行为

以固定提交的 `EvalMetrics.h/.cpp`、`TrainerCore.cpp::score_view` 和 eval 聚合
为依据，下列口径已核对，不再作为可任意选择的候选标准；实现及对照验收仍待 S16。

| 项目 | 必须复刻的计算和验证 |
|---|---|
| 输入 | eval 生产色彩链输出的量化前 float GT/pred，HWC，对应同一 frame ID、H/W/C；`data_range=1`。不得读回 PNG 后替代，也不额外修改 clamp/transfer |
| 单图 PSNR | 逐元素差转 double，累加平方后除以 `max(H×W×C,1)`，再 `10×log10(1/MSE)`，返回 float；MSE≤0 返回正无穷，须有明确存储方式 |
| 场景主 PSNR | 每图 PSNR 返回值先按参考聚合到 double 求和，再取图像数的算术平均并返回 float。不能先合并所有像素 MSE 再转 dB；不同尺寸不得暗改图像权重 |
| L1 | double 累加逐元素绝对差，按元素数平均，返回 float；保存逐图值和 `avg_l1` |
| SSIM | 11×11 Gaussian，sigma=1.5，K1=0.01/K2=0.03，reflect pad=5，逐通道/full H×W map 平均；尺寸小于 11 的参考错误行为另测，不改成 valid crop |
| 颜色校正 | `cc_*` 是独立指标，按参考二次展开/最小二乘/饱和筛选迭代；不能用 `cc_psnr` 替代主 `psnr` |
| LPIPS | 参考在 LPIPS 分支量化到 8 bit，与主 PSNR 路径区分；模型/权重/预处理和不可用状态独立记录 |

共同评估器须先读取相同 float fixture 对照 reference metrics，覆盖相同图、不同
误差分布、不同尺寸、边界和错 ID；再消费两端真实 held-out 输出。旧 8-bit PNG
PSNR/valid-crop SSIM 数字保留诊断标签，不能与正式指标合并成一条质量曲线。

### 7.2 切片审查包与停止条件

每次交付至少带以下可审查结果，文件名可随现有工具调整，不先引入通用平台：

1. **任务与差异**：S 编号、全局 owner、输入依赖、改动模块和参考符号；账本中
   本次关闭及仍缺证据的行，区分计划承认与生产 consumer。
2. **可重放 recipe**：两端 commit/binary/build/backend、数据/config/hash、seed/
   RNG、执行命令、退出码和 artifact 索引；未执行的项写明，不能把 skip 当通过。
3. **逐阶段结果**：输入与输出张量/离散 trace、首个分歧、逐通道原始误差和预先
   冻结的阈值；f64 FD、reference f32 和真实 WGSL 各自有证据。
4. **生命周期结果**：预算/同时存活峰值、取消及失败注入、状态提交/释放、恢复
   前提；GPU 不可用时保留未验收，不能从 CPU pass 外推。
5. **合并条件**：focused tests、唯一完整 verify、适用真实 GPU/E2E 全通过，
   文档与代码一致，独立审查后合并；只有所属全局功能的全部条款通过才推进状态。

本次计划文档交付的停止条件是上述方案和入口同步、文档检查与完整 verify 的
实际结果已记录；它不代表 S00–S27 实现完成。后续实现应从 A 的严格身份链开始，
不在 oracle 未验收时直接调 loss/学习率追赶旧跑分。

## 8. 文档、运行入口和当前下一步

每个切片交付契约/实现/API/fixtures/CPU+真实 GPU/失败路径/资源证据。更新
主计划、Phase 5 索引、能力矩阵、README；新 shader/状态 schema 同步架构与
runtime 契约。旧 fixture/reader 在证明替代之前保留，跨格式恢复能力不夸大。

执行分工按已授权方式推进：Cursor 在独立 worktree 实现；Codex 拆任务、固定
验收输入、独立检查 diff/原始日志/产物并复跑关键验证。每份任务书必须包含
基线、允许改动的模块、参考行为、API/状态迁移、边界与失败测试、资源及完成
条件。实现者停在可审查结果，不自行推进全局状态；审查发现首个分歧即返回
具体修正任务。分工不改变唯一 verify、真实 GPU 和最终质量/速度门禁，也不
授权额外多 agent 并发或绕过权限。

唯一完整本地门禁：

```sh
SPIRULA_REFERENCE_REPO=/path/to/pinned-spirula \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

后续离线 oracle/数据集训练/replay 命令由 S00/S23–S25 固化并归档；**它们尚未
实现为 xtask 子命令**，现有 verify 通过不等于本计划的对齐门禁通过。
普通 Rust 测试读取已提交小 golden，不隐式编译/调用 C++。真实 GPU 缺失的 skip
不能当 GPU 通过，原始日志/return code 与未执行项必须写明。

下一次实现继续 **S00**：CLI 输出依赖前置已由 `648ab53` 修复，本机固定源码
binary 身份已核对；从第 5.2 节 A–D 完成严格 provenance 校验和可重放 oracle，
再依次执行 E–H 的真实计划/预处理/初始化/调度。P5-F02 保持当前；
本次只是计划更新，不改变任何实现完成状态，也不宣布训练里程碑完成。
实际提交采用[任务书](spirula-3dgs-execution-tasks.md)中的子任务：S00.1–S00.7
先验收身份/采集/typed manifest，再完成健康生产张量、随机控制及门禁冻结；
其后按六批依赖顺序推进。没有 S00 的可重放依据，不以旧 Truck 跑分调参替代。

2026-11-08 更新：上段“下一次实现继续 S00”写于 2026-11-01。此后 S00–S09 已合入
多项受限切片，但都未关闭。P5-F02 范围现按 [内部里程碑 M1–M7](p5-f02-milestones.md)
收敛，下一步是关闭 M1（参考基线闭环）。2026-11-17 起下一步改为
[FT0 直接 C++ 对照基线](M1-TASKS.md)，见[第一里程碑 FT](first-training-milestone.md)。

2026-11-22 更新。FT0 参考基线已冻结，当前优先推进默认 medium Q1 常驻、Q0 评分常驻及同步合并、
Q0 光栅反向优化，详见[优先开发任务](cpp-training-implementation-parity.md#优先开发任务)。

## 9. 本次文档变更的验证记录

本次计划提交仅修改文档，不改 Rust/Cargo/WGSL，实现状态不提升；前置代码
修复单独提交为 `648ab53`。

- 文档检查通过：`cargo run -p spirula-xtask -- docs`；75 features，66 Markdown
  files，343 links，26 error codes；`cargo test -p spirula-xtask --test docs`
  通过。切片内容/依赖与修改后的链接均已复查。
- 切片/状态检查通过：S00–S27 唯一连续，28 个切片；75 个全局 ID 保持不变，
  唯一当前仍是 P5-F02；`git diff --check` 通过。
- **修复前初验**完整执行了上文 required-GPU verify：fixtures、docs、reference baseline、fmt、
  check、clippy、diff 通过；**policy 和 workspace test 未通过**。错误是
  `architecture boundary violation: spirula-cli → spirula-io (normal)`；
  `tools/xtask/tests/policy.rs::workspace_policy_matches_live_manifests` 同样失败。
  测试在此失败终止，后续未运行部分不宣称通过。
- 在未修改文档的原主线 `dfb99ce` 运行 `cargo run -p spirula-xtask -- policy`
  得到同一错误，确认该违规不是文档引入。复现日志文件名为
  `spirula-training-parity-plan-verify.log`；不把本机日志绝对路径提交到仓库。
- S00 前置修复 `648ab53` 由 Cursor 实现，经独立 diff 审查、两轮真实 GPU
  verify 8/8（155.8 s、102.7 s）、PNG/CLI 8 个 focused tests 及独立 train/
  同 plan resume smoke；证据范围见 [training-preview.md](../phase-6/training-preview.md)。
  本文档提交只改计划，不提升任何训练功能状态。
- 最终组合工作树在 Apple M5 Max / Metal 上重新执行 required-GPU 完整
  verify：**8/8（92.8 s）**，fixtures/docs/policy/reference/fmt/check/
  workspace tests/clippy/diff 通过；日志 `spirula-training-parity-plan-final-verify.log`。
  已确认入口编译于本工作树、文档数为 66（343 links）；共享缓存一度使入口
  指向旧树，该次结果不计作文档验收，强制重编译后才记录本次通过。
  完整策略的数值/GPU/产品/质量和速度验收仍待各切片执行，不从本次
  workspace verify 或历史测试结果继承。

### 9.1 源码复核与任务书补充验证（2026-11-01）

本次仅更新主计划、本文、Phase 5 README、能力矩阵和根 README，共五份文档；
没有实现新算法，也不提升任何功能状态。

- 从固定提交独立核对 `train_config_unsupported`、`densify_grows_at`、
  `JsonField.h` 与 eval 计算/聚合，补入第 3.1、5.2、7.1、7.2 节；本机新构建
  `--version`/SHA-256、HEAD 和 tracked cleanliness 已重新核对。观测器和完整
  张量证据仍待 S00 验收，不能从这次源码复核继承通过结论。
- `cargo run -p spirula-xtask -- docs` 通过：75 features、66 files、345 links、
  26 error codes；独立检查 S00–S27 连续共 28 个切片，唯一当前仍为 P5-F02。
- 在本次独立 worktree 运行第 8 节命令（`SPIRULA_REQUIRE_RENDER_GPU=1`，
  reference 指向干净的固定提交 worktree）：完整 verify **8/8，168.2 s**，
  fixtures/docs/policy/fmt/check/workspace tests/clippy/diff 通过。
  编译入口日志确认来自本次 worktree；日志文件为 `artifacts/plan-audit/verify.log`。
- 同次日志包含 `reference baseline: warning (not a verify failure)`：主线脚本
  把合法 worktree 的 `.git` 文件误判为缺少 checkout。这是已知 S00 前置缺口，
  此次不修改脚本或弱化门禁；**verify 通过不包含严格 reference provenance 验收**。
- `git diff --check` 通过；本次不以 workspace/GPU 历史测试代替完整策略、正式
  数据集质量/速度、新进程恢复或 UI 交互的后续验收。

### 9.2 提交级实现任务书验证（2026-11-01）

本次在 `31a3627` 上新增执行任务书并同步五份入口/计划文档，共六份 Markdown。
将 28 个 S 切片分解为 52 个唯一子任务，补入实际采样随机源、健康生产 oracle、
初始化边界和 worker 原地更新失败契约；未修改 Rust/Cargo/WGSL，不提升状态。

- 独立脚本核对 52 个子任务 ID 无重复，S00–S27 全覆盖；全局 ID 仍为 75 个，
  唯一当前仍为 P5-F02。参考源码 HEAD 与 tracked cleanliness 已核对，源码中
  的 seed/KNN/all_same/每步 size clip 和现有 Rust consumer 已逐项复查。
- 在本次独立 worktree 运行第 8 节完整命令，reference 指向干净固定提交
  worktree，设置 `SPIRULA_REQUIRE_RENDER_GPU=1`：**verify 8/8，143.1 s**。
  fixtures/docs/policy/fmt/check/workspace tests/clippy/diff 通过；入口和编译
  日志确认来自本次工作树。原始日志为 `artifacts/execution-plan/verify.log`。
- 同次仍有 `reference baseline: warning (not a verify failure)`：主线脚本
  对 `.git` 文件的已知误判尚待 S00.1 修复。这里的 verify 通过不包含严格
  provenance、健康训练张量或完整策略的对照验收；没有弱化该缺口。
- 收尾后重新运行 docs 与 `git diff --check`：文档检查通过，75 features、
  67 files、354 links、26 error codes；本次只完成计划文档交付，后续实现
  从 S00.1–S00.7 开始验收。

### 9.3 生产采样证据修订（2026-11-01）

在 `666c7fc` 上以独立 worktree 修订七份 Markdown，新增
[生产采样与参考重复证据](sampling-order-evidence.md)，纠正默认 DISK 消费顺序
假设，补充初始化源点数/有效数/容量的独立校验与合法 repeat/cap 正例。
28 个切片、52 个子任务、75 个全局编号和唯一当前 P5-F02 均保持不变。

- 两组外部证据的 61/61、45/45 文件长度/hash 独立校验通过；固定源码的 HEAD、
  tracked cleanliness 和相关生产调用链重新核对。证据只代表小场景参考诊断。
- Apple M5 Max / Metal 上设置 `SPIRULA_REQUIRE_RENDER_GPU=1` 运行第 8 节命令：
  **完整 verify 8/8，115.7 s**；命令、日志和环境见证据文档第 6 节。
- 主线 baseline 脚本识别 `.git` 文件的既有警告仍保留；严格 provenance 和全策略
  对齐尚未验收。没有修改参考算法、放宽最终质量/耗时目标或提升功能完成状态。
