# S00 / S04：生产采样与参考重复差异

日期：2026-11-01。参考固定在 `9a24f09927944a795e7ba1bd8243a625bf419479`。
本文记录独立参考实验，纠正计划中未经验证的顺序假设；不完成 S00、S04 或
P5-F02，也不提供 Rust 最终质量/性能通过结论。

## 1. 源码事实与控制接缝

参考路径均相对固定 checkout：

| 位置 | 实际行为 |
|---|---|
| `src/app/TrainerCore.cpp::seed_splats` | 初始化使用 mt19937(42) |
| `src/data/DataManager.h::DataManagerConfig` | 独立 sampler seed 默认 0 |
| `src/data/DataManager.cpp` 构造器 | seed=0 时取 steady_clock，再初始化 mt19937_64；非零 seed 可以控制该随机流 |
| `TrainerSession::setup_engine` | 构造 DataManagerConfig 时不赋非零 seed |
| `DataManagerImpl::next_step_cpu` | 取 scheduled step，再同步 materialize |
| `DataManagerImpl::publish_if_done` | DISK 下某 step 的最后一个解码 worker 完成后，直接推入 ready queue |
| `DataManagerImpl::next_train_step` | DISK 下消费 ready queue，没有按 issued step 重排的阶段 |

因此必须区分**抽样发号、解码完成、实际消费、模型提交**四种顺序。
“固定 seed”不等于“默认磁盘路径实际消费顺序固定”。调度与验证采样还共用
DataManager 的 RNG，完整分支审计不能只看独立 CPU 构造器的短 trace。

实验使用离线转发适配器：按实际 CMake 编译参数，将原始
EngineDataManager.cpp 的 setup/managed-step 两个符号重命名，再由 wrapper
调用原实现。setup 的 23 个参数全部转发，仅在显式环境控制下设置 cfg.seed；
managed-step 后只读相机 slot 和 splat/refinement 计数。其余生产 CLI、
TrainerSession 和 engine 原对象保留；固定源码 tracked status 前后均为空。
编译/link 参数、adapter/source/binary hash 已归档。

这是可行性实验，尚不是仓库已接入的生产控制 API；wrapper 也控制了后续 eval
的 setup，记录中保留这一点，不冒充未修改的默认评估。观测读回会影响耗时，
也可能影响异步完成时序，不能用本实验的 wall time 发布速度结论。

## 2. 两步实验：seed 与缓存路径

输入为派生 Truck 320×180、14 train / 2 held-out、500 初始点、cap512、2 步；
保留其余 medium 的 appearance/量化/fused。全部为独立进程，顺序执行。

| 路径 | seed42 第一次实际 slot | seed42 第二次 | seed7 对照 |
|---|---|---|---|
| 默认 `cache_images=disk` | 7 → 3 | 3 → 7 | 5 → 9 |
| 显式 `cache_images=cpu` | 3 → 7 | 3 → 7 | 5 → 9 |

六次退出码均为 0，原始 checkpoint 各 29 张量，所有浮点值 finite。
CPU 配对帧序一致，但 world.means 最大绝对差约 5.72e−6，world.scales 约
2.13e−4；DISK 对应约 0.064 和 0.386。后者不能当作相同输入下的算子误差。
这些是直接 f32 参数差异；量化整数 code 的变化不能称为解码后的 moment 误差。

## 3. 跨 epoch 与增长：同帧序仍不足以证明状态重放

进一步以显式 CPU 缓存、seed42、cap1024 各运行 1,000 步：两次保留默认量化/
fused，另两次显式设 quantization_level=0、use_fused_proj_bwd_optim=false。
这仍是小场景受控诊断，不能替代完整场景/完整默认训练。

两组配对的全部 1,000 步 slot 序列分别一致，splat count 轨迹也一致：

| step（零起始） | count | added |
|---|---|---|
| 初始 | 500 | — |
| 600 | 525 | 25 |
| 700 | 551 | 26 |
| 800 | 578 | 27 |
| 900 | 606 | 28 |

但 dead/relocated 事件并非全部相同：默认配对首次观测差异在 step800，FP32/
nonfused 在 step700。各次原始 checkpoint 所有浮点值 finite，默认各 29 张量，
FP32 各 26 张量。旧 CLI metrics 的诊断 avg_psnr 分别为 17.4136 / 17.3863、
17.4059 / 17.4068；它们不是共同 float 评估器的正式验收结果。

此实验尚未定位首次参数/score/RNG 状态分歧，不能归因于量化单一因素，也不能
声称所有随机源已控制。下一步须在实际生产边界保存 score/threshold/donor/
moments 等状态，区分输入差异、连续量累积和离散决策。固定输入的 refinement
operator 决策仍须精确匹配；不能因长程参考自己有差异而忽略算子错误。

## 4. 对实施与正式比较的约束

- 修订 S00.6/S04：记录发号/完成/消费顺序及缓存/worker/预取配置，测试 CPU
  与 DISK 两条实际路径；单独 CPU DataManager fixture 不证明全会话控制。
  仓库内有界对照见 [native-sampler-trace.md](native-sampler-trace.md)
  （`fixtures/train-optim/native-sampler-trace.json`）；仍非全会话 Engine 观测。
- 保留 Rust 现有有序预取，不把它静默改称参考 DISK 等价。若作为确定性增强，
  明确差异及开关；完整覆盖仍须处理实际参考分支，不能默认豁免。
- 受控同轨迹诊断可以显式选参考支持的 CPU 缓存，但须列出覆写、等工作量与
  两端预算；不能通过单端串行化 worker 或替换 sampler 人为拖慢参考。
- 正式配方在观察 Rust 跑分前固定，两端保持同样缓存/策略/端点。默认 DISK
  分支的消费语义及随机控制仍待验收；不因 CPU 诊断成功宣布完整默认对齐。
- 正式 PSNR 与耗时硬目标保持不变；上述差异不是可放宽额度，也不是完整
  同机/跨设备恢复轨迹的证明。S00–S27 仍按原范围关闭。

## 5. 原始证据索引

大型数据、二进制和日志留在外部 benchmark 归档，不进入 Git；以下为可移植
artifact ID，需通过各自 manifest 校验，不能仅信本文摘要。

| artifact ID | manifest SHA-256 | 内容 |
|---|---|---|
| `s00-session-seed-seam-20261101T174938` | `ab8987b24299fa479137c20fdb0ce84f0ec14d886c647eb104c89cd0e3eee523` | 61 文件；编译/转发适配器、六次两步 CLI、raw state/trace/比较 |
| `s00-session-growth-seam-20261101T180140` | `b57c7ec5d9f5a48c45fb597cb77b337fbd23ef0ab43b9be1456c1fa199678122` | 45 文件；四次千步、全部 trace、raw state、事件与参数差异 |

首组 binary SHA-256 为 `eb85cbe038c8794b98e9d8c8607bba3c7eb0c3e67ff026c91c3700a354890b89`；
增长组增加只读计数记录后为 `4c6777658cdcdc6250972505ed72120d493e80b7fac52c92f105a6c1c0bc32de`。
两者报告同一固定参考版本，但必须区分 adapter 构建身份。归档包含实验脚本和
精确命令；这些脚本目前不在本仓库，不声称已有 xtask 重跑子命令。

## 6. 本次计划修订的验证

本次以 `666c7fc` 为基线，在独立 worktree 修改七份 Markdown；未修改生产代码、
参考算法或功能完成状态。新增采样证据，修订 S00/S02/S03/S04 的验收条件并同步
主计划、执行任务书、Phase 5 索引、能力矩阵和根 README。

- 独立复核固定源码 HEAD、tracked cleanliness、初始化数量规则和 DISK ready
  queue 调用链；逐文件校验上表两个归档的长度与 SHA-256，61/61、45/45 通过。
- 结构检查通过：75 个全局功能、唯一当前 P5-F02；S00–S27 连续共 28 个切片，
  52 个提交级子任务唯一且完整覆盖。合法 repeat/cap/preallocate 被明确列入正例，
  不把源点数等于高斯数当作 manifest 校验前提。
- 在 macOS 27.2 arm64、Apple M5 Max / Metal 上运行主计划第 8 节的完整命令，
  reference 指向干净的固定提交 worktree，设置 `SPIRULA_REQUIRE_RENDER_GPU=1`：
  **verify 8/8，115.7 s**，fixtures/docs/policy/fmt/check/workspace tests/clippy/diff
  通过。日志 `artifacts/sampling-order-audit/verify.log` 确认入口来自本次 worktree。
  单独 `spirula-gpu-diagnose --device` 也成功打开/关闭 wgpu 30.0.1 Metal context；
  日志 `artifacts/sampling-order-audit/gpu-diagnose.log`，不把设备探测称为完整训练。
- 同次 verify 仍有 `reference baseline: warning (not a verify failure)`：主线脚本
  把合法 worktree 的 `.git` 文件误判为缺少 checkout。严格 provenance 尚未通过
  S00.1 验收；本次不修改脚本、不从 workspace verify 继承 oracle 通过结论。
- 验证结果写入后复跑文档检查及 `git diff --check`；完整策略/默认 DISK 可控
  重放/正式质量与耗时/完整恢复/UI 模型展示仍待所属任务验收。
