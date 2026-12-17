# 阶段执行计划与验收矩阵

更新时间：2026-11-08。本文把 [`project-plan.md`](project-plan.md) 的功能编号
转换成可执行的阶段计划；功能状态仍只以 `project-plan.md` 为准。这里不重新定义
功能编号，也不把已经存在的局部探针当作完整功能。

## 当前基线

2026-12-17 补充[按队列阶段汇总的估点](story-points.md#阶段汇总)。[开发队列](../TASKS.md)
的五个执行阶段共 27 个父项，另列独立 V01 和 P7–P9 的 19 个储备父项。按
[项目计划](project-plan.md)逐项核实前置，P8 先执行 P8-F07，P9-F02 复核 T30 的同版结果。
派工用[子项明细](story-points.md#派工明细)，阶段出口仍逐条核验下列矩阵与对应 phase 文档。

- 75 个功能点：43 个 `已完成`、30 个 `未开始`、1 个 `当前`、1 个 `进行中`。
- 当前开发点是 **P5-F02**，已拆为内部里程碑 M1–M7，见
  [P5-F02 里程碑](phase-5/p5-f02-milestones.md)；**P5-F05** 正在进行；**P2-F08**
  尚未开始（2026-10-27 新增），仍是 Phase 2 出口的唯一未满足条件。
- P6-F07 已提前完成，但只证明 readback 到 Slint 的显示路径和释放行为，不证明
  `wgpu` surface 的真实窗口可见性。
- 训练入口已经能跑通有限的 SH0/L2 小样本，但完整 3dgs 策略、生产采样控制、
  完整 checkpoint 恢复和 UI/CLI 闭环仍未验收；这些局部结果只作为 P5-F02 的
  诊断证据。
- 唯一总门禁是：

  ```bash
  cargo run -p spirula-xtask -- verify
  ```

  当前工作区的基线门禁已通过；后续每个功能都必须重新运行并把结果写入所属
  phase 文档。

## 每个功能的共同执行协议

1. **盘点**：固定 C++ 入口、输入/输出格式、正常/错误/取消行为和现有 fixture；
   对迁移类功能同时写出兼容读取、前向写入、回滚和部分失败处理。
2. **契约**：先定义 crate 归属、窄 API、状态/事件、资源预算、数值容差和非目标；
   UI 不直接访问 GPU/IO，`wgpu` 类型不越过 `spirula-gpu`。
3. **实现**：在独立 worktree 完成一个功能编号的最小垂直切片，复用已有 seam；
   不把探针、oracle 或测试脚本直接当作生产能力。
4. **验收**：先跑 focused fixture 和 headless 测试，再跑 workspace verify；记录
   命令、环境、输出摘要、已知限制和回滚方式。
5. **入账**：只有代码、测试、文档和状态同步完成后，才把该编号标为 `已完成`；
   状态变更必须在同一提交中更新能力矩阵、phase README 和根 README（若受影响）。

## Phase 0：基线与架构（已完成）

技术方案：以固定 C++ commit、子系统清单、能力矩阵、最小 fixture 和运行时契约
作为不可变输入；`spirula-xtask verify` 统一执行 fixture、文档和 workspace 检查。

| 功能 | 技术落点 | 验收方法 |
|---|---|---|
| P0-F01–F02 | 固定参考仓库/工具链并记录入口、调用链、格式、错误和取消路径 | 参考基线和子系统清单可从干净 checkout 重放；记录缺失依赖的具体原因 |
| P0-F03 | 用能力矩阵绑定参考源码、owner crate、验证方式和状态 | 每项能力都有来源、输入/输出、兼容假设和验证证据 |
| P0-F04 | 建立相机、数据集、场景、splat、checkpoint 和微型渲染 fixtures | manifest 中记录尺寸、hash、版本；读写和 golden 对照可重复 |
| P0-F05 | 固化错误、事件、session、取消、GPU 边界和版本策略 | 后续 crate 只使用契约中的稳定字段；非法输入和终止状态有测试 |
| P0-F06 | 以 xtask 聚合检查 | `cargo run -p spirula-xtask -- verify` 在干净工作区通过 |

出口：所有 P0 功能有文档记录，后续阶段可以直接引用 fixture 和契约。

## Phase 1：Rust 基础层（已完成）

技术方案：`spirula-core` 只放领域类型和纯算法，`spirula-io` 负责原子持久化，
`spirula-application` 作为唯一 session owner，CLI 仅作展示层；测量结果包含配置/
fixture hash、环境、字节数和阶段耗时。

| 功能 | 技术落点 | 验收方法 |
|---|---|---|
| P1-F01–F04 | 稳定错误 ID、版本化配置、合作式取消/进度、nalgebra 数学/相机/场景不变量 | 非法输入、重复取消、边界投影和 P0 golden 测试通过 |
| P1-F05 | 临时文件 + fsync/原子替换 + 损坏恢复 fixture | 中断写入、并发失败和重开测试证明原文件不被破坏 |
| P1-F06 | 固定 fmt/check/test/clippy 与 feature 组合 | workspace 检查命令在干净 checkout 可复现 |
| P1-F07 | 有界命令 mailbox、快照游标、run identity、迟到事件隔离和 fake worker | 满队列/慢订阅不阻塞 worker；每个已接收命令只有一个终态 |
| P1-F08 | 版本化资源/性能记录，区分分配字节与系统峰值 | CPU 微型样本可生成、回读并解释预算 |
| P1-F09 | CLI help/capability、退出码、SIGINT 和共享 command/event 映射 | 子进程测试覆盖拒绝、取消、错误；未接入能力明确显示不可用 |

出口：headless session 和 CLI 骨架可用；真实渲染、训练、完整 UI 明确留给后续阶段。

## Phase 2：wgpu 基础层（P2-F08 未开始，出口未关闭）

技术方案：`spirula-gpu` 封装 adapter/device/resource/pipeline/readback；能力协商区分
required 与 optional；surface 验收必须分为像素正确、`Queue::present` 调用和真实窗口
可见性三层，不能用 readback 或 software paint 替代 Layer C。

| 功能 | 技术落点 | 验收方法 |
|---|---|---|
| P2-F01–F02 | adapter 能力记录、device generation、owner 控制的生命周期和 device-lost | 支持/不支持设备都有稳定结果；旧 generation handle 被拒绝 |
| P2-F03–F04 | 带标签和预算的 buffer/texture/readback，以及 WGSL layout/pipeline key | round-trip、超预算、跨 context、编译错误位置和缓存失效可测 |
| P2-F05–F06 | error scope、typed device lost、无窗口 compute smoke；surface 只做诚实 unsupported gate | 真实设备 smoke 通过或记录命令/环境/原因；不得伪造 present 成功 |
| P2-F07 | 隔离目录可运行的最小 CLI 包 | 包内 help/capability/微型 GPU smoke 可执行，硬件缺失明确记录 |
| P2-F08 | 最小真实窗口、`get_capabilities` 协商、current texture 状态机、present 和 Layer C 证据 | 已知图案在真实窗口重复可见，或支持平台合成器反馈可核对；否则保持 `未开始` 并记录平台 unsupported |

出口：P2-F08 的 Layer C 证据归档后才关闭 Phase 2；P6-F07 的 readback 路径不改变该条件。

## Phase 3：数据与场景兼容（已完成）

技术方案：所有格式读取先做版本/长度/元数据校验，再转成 core 类型；写入采用
临时文件和原子替换；数据加载、缓存和预取有在途字节预算、取消和可重建采样状态。

| 功能 | 技术落点 | 验收方法 |
|---|---|---|
| P3-F01–F02 | 相机投影/坐标和 EXIF/mask 规范化，参考不存在的模型显式返回 unsupported | camera golden、旋转/缺失/非法元数据 fixture 通过 |
| P3-F03–F04 | COLMAP、Nerfstudio、Metashape 适配器和差异记录 | 文字/二进制、版本差异、缺字段和 round-trip 测试通过 |
| P3-F05–F06 | 场景变换/区域和版本化 splat 布局、校验、兼容读取 | 未选数据不变；空场景/极值/非法输入和 golden 通过 |
| P3-F07 | checkpoint header/schema/块 hash 读取；模型文件不得冒充完整 resume | 旧格式、缺块、损坏和恢复前提错误稳定 |
| P3-F08 | 有界解码、packed cache、预取排空/重建和取消 | 高分辨率/缓存满/取消样本不越预算，采样顺序可重建 |

出口：参考 fixtures 可加载，格式差异和非法输入行为有记录；训练 checkpoint 的
完整恢复仍归 P5-F05。

## Phase 4：渲染管线（已完成）

技术方案：CPU reference 与 GPU WGSL 分开实现；前向、反向、排序、tile/bin、合成、
深度和 readback 逐层验收；GPU 资源只通过 `spirula-gpu` 窄接口使用。

| 功能 | 技术落点 | 验收方法 |
|---|---|---|
| P4-F01–F03 | renderer 场景/相机接口、splat upload/bind、投影与 tile/bin | fixture 下索引、tile 边界、资源预算和 CPU 对照通过 |
| P4-F04–F06 | 稳定排序、光栅化、合成/深度、readback/预览输出 | known-pattern 像素 golden、空/极值/取消、readback 预算通过 |
| P4-F07–F08 | 训练前向状态/索引和反向梯度协议 | 梯度索引、失败回滚、CPU VJP 与 GPU 容差对照通过 |
| P4-F09–F10 | 投影/SH VJP、raster VJP、梯度聚合和数值门禁 | 单算子和端到端微型 fixture 分开报告，不能以编译成功代替实测 |

出口：真实预览和反向数值门禁可复现；训练策略和生命周期不提前归入 Phase 4。

## Phase 5：3dgs 训练策略（P5-F02 当前，P5-F05 进行中）

技术方案：按 `docs/phase-5/spirula-3dgs-parity-plan.md` 的 S00–S27 执行，先锁定
参考身份、生产 API、字段/分支账本、采样随机流和 typed golden，再接入初始化、调度、
完整更新、refinement、评估和恢复。P5-F02 的 S00–S11 按
[内部里程碑 M1–M7](phase-5/p5-f02-milestones.md) 关闭。所有 checkpoint 写入都要有 schema、plan digest、
generation marker、原子替换和有界读取；恢复失败必须不改变现有状态。

| 功能 | 技术方案 | 验收方法 |
|---|---|---|
| P5-F01 | 已完成的有界训练 worker 与 step 调度；新对齐补强（S04 调度/采样）随 P5-F02 的 M3 实施，不扩大本编号状态 | 原契约保持；补强证据记入 P5-F02 里程碑 |
| P5-F02 | S00–S11，按内部里程碑 M1–M7 执行：参考基线闭环→生效计划/输入/初始状态→默认调度采样→默认 FP32 闭环与默认入口切换→设备常驻→默认 appearance/量化→可选分支闭账 | 各里程碑验收标准见 [P5-F02 里程碑](phase-5/p5-f02-milestones.md)；M7 关闭时本编号才改为 `已完成` |
| P5-F03 | S12–S15：累积评分与死亡判据、revised relocation/长轴分裂/增长、MCMC/噪声/ROI、状态发布与压力 | 固定 draw 的 donor/dst/count 精确一致；生产 RNG；至少两次增长；预检/发布/取消失败不发布半迁移 |
| P5-F04 | S16–S17：正式 held-out eval、共同指标（量化前 float、逐图 PSNR 平均、reflect/full-map SSIM）、进度/快照/测量 | eval 不消耗训练 RNG；指标独立复算；错序/色彩误配检出；慢 UI 不阻塞训练 |
| P5-F05 | S18–S19：全状态 schema、参考兼容映射、generation/manifest/marker 原子发布、新进程恢复 | N+M 与 N→保存→退出→恢复→M 对照；截断/超大/缺块/错 digest 拒绝且不污染内存；保留旧完整版本 |
| P5-F06 | S20：Stop/Cancel/Pause/Resume、save-on-stop、解码重试、timeout/device lost/发散 | 各阶段故障注入后单终态；取消后 checkpoint 可读；部分更新不继续用于训练 |
| P5-F07 | S21/S23–S25/S27：共享训练服务与 CLI、默认策略端到端、全部可选分支、多数据集质量、最终审计 | 覆盖账本无缺项；每场景同 seed 配对 PSNR 差及均值 ≥ 0；耗时按 S26 口径由 P9-F02 汇总；不以单项 PSNR 替代 |
| P5-F08 | 保持已完成的可执行计划/配置契约；S01 补强随 P5-F02 的 M2 实施，不扩大状态 | `verify`、计划 schema、字段拒绝/默认行为和文档链接一致 |

出口：P5-F02 的 M1–M7 全部关闭后才进入 P5-F03 的完整实现；PNG 探针、固定视角
诊断、oracle PASS、opt-in 路径和单一小样本不能关闭任何里程碑或 P5-F02/P5-F05。

## Phase 6：CLI 与 Slint 应用壳（P6-F07 已完成）

技术方案：application/session 是唯一业务 owner；CLI 和 Slint 只映射命令、快照和事件。
显示路径沿用已验证的 readback/host frame 接口，不向 UI 暴露 `wgpu`。

| 功能 | 技术方案 | 验收方法 |
|---|---|---|
| P6-F01 | 接入加载/训练/恢复/eval 服务，保留背压、取消、迟到事件隔离 | 真实服务的失败、订阅恢复和重复命令测试通过 |
| P6-F02 | CLI 对齐 resolved config/capability、事件文本、退出码和共享服务 | 子进程覆盖命令拒绝、取消、终态和配置一致性 |
| P6-F03 | Slint 窗口/导航/验证反馈，只接 application presentation | UI 不直接 IO/GPU；未实现能力不可启动；尺寸变化/关闭释放有记录 |
| P6-F04 | 通过共享 session 加载 P3 fixture，展示相机/场景摘要和预览 | 同一 fixture 的加载状态、错误和预览稳定 |
| P6-F05 | start/stop/resume/eval、训练相机和交互模型视图、快照指标 | 训练中视图、step、指标、取消和失败可见；单帧 PNG 不算完成 |
| P6-F06 | 同一 fixture 对比 CLI/UI 命令、事件、状态、恢复结果 | 两入口输出/错误/终态一致，断连可恢复 |
| P6-F07 | 已完成的 host frame 显示探针和复制/同步/释放测量 | 尺寸变化、关闭释放、每帧成本记录通过；不宣称零复制或 surface present |

出口：P6-F01–F06 通过后才把真实训练/导出接入完整 UI；P2-F08 仍独立验收。

## Phase 7：编辑、网格与导出（未开始）

技术方案：编辑状态使用可版本化的 core 命令和稀疏 patch；导出经 `spirula-io` 原子
写出并携带 schema/hash/元数据；长任务使用 application 的取消、进度和部分产物清理。

| 功能 | 技术方案 | 验收方法 |
|---|---|---|
| P7-F01 | selection/mask/region 数据结构、命令、undo 和持久化 | 边界、空选择、失败回滚、重开和版本字段 fixture |
| P7-F02 | 选中 splat 的变换和稀疏 patch，未选数据保持字节/语义不变 | 重开后变换一致；未选数据对照、非法输入不改原文件 |
| P7-F03 | 有界 mesh 生成器，输入快照、进度、取消和空结果 | 小样本 mesh golden；内存上限、取消和空结果有稳定事件 |
| P7-F04 | 版本化 mesh reader/writer、hash、原子替换和 reference viewer round-trip | viewer 可读、校验失败拒绝、部分文件不发布 |
| P7-F05 | image/video export worker，按帧进度、取消/重试和临时产物清理 | 输出可播放/可读；取消后无不可识别半成品 |
| P7-F06 | viewer 资源、场景索引和固定文件布局 | 现有 viewer 打开导出目录；资源 hash 和路径可复现 |
| P7-F07 | 统一编辑模型视图、分块 splat 导出和独立字段回读 | 点数/坐标/尺度/SH round-trip；原文件不变、取消和预算有证据 |

出口：任一编辑或导出失败都可见、可重试且不留下不可识别成品。

## Phase 8：辅助管线（未开始）

技术方案：所有外部工具、模型和 codec 通过 P8-F07 的锁定/进程适配层运行，固定
source/target/url/hash/version/help/license；安全解压、安装锁、回滚、日志上限和
进程树取消先于具体算法适配。缺依赖必须返回 capability unavailable。

| 功能 | 技术方案 | 验收方法 |
|---|---|---|
| P8-F07 | 外部包校验、离线安装/回滚、进程树取消、有界日志和能力探测 | 伪工具覆盖路径穿越、损坏包、安装失败、超时、取消和重试；真实工具按平台单独记录 |
| P8-F01 | SfM adapter 复用 P3 数据类型，隔离工作目录和产物验证 | 成功/失败/超时/重启集成测试；未通过格式校验的产物不发布 |
| P8-F02 | 稠密重建 adapter，声明模型/许可证/设备/平台前置 | 最小样本可复现；缺模型/设备时稳定 unavailable |
| P8-F03 | 深度/法线模型加载，设备和精度能力检查 | 输出尺寸/格式/NaN 检查；能力缺失可诊断 |
| P8-F04 | 分割/特征匹配模型和结果 schema，保留 license/version | 空结果、重试、版本迁移和结果格式测试通过 |
| P8-F05 | codec 探测、时间戳/方向保留、帧序、损坏处理和取消 | 进程终止、部分文件清理、帧序和资源预算可测 |
| P8-F06 | 模型下载/缓存、hash/version 校验、取消和迁移 | 缓存命中/失效、下载失败清理和版本迁移 fixture |

出口：每条辅助管线都有隔离测试、能力矩阵和明确失败信息；没有模型或 codec 时
不能误报为已完成。

## Phase 9：跨平台、性能与发布（未开始）

技术方案：先固定同设备、同数据、同 recipe 的 correctness/time-to-quality 基线，
再做 profile 和缓存优化；发布包从最小 CLI 包扩展，清单包含版本/hash/能力/依赖/
许可证/已知差异，崩溃报告遵守隐私边界。

| 功能 | 技术方案 | 验收方法 |
|---|---|---|
| P9-F01 | 三平台 adapter/backend/limits/features 矩阵和 unsupported 记录 | macOS/Linux/Windows 的实机或明确不可用证据；不把构建成功当设备通过 |
| P9-F02 | release 同策略多次预热基线，拆分质量、轨迹、耗时、CPU/GPU/IO/峰值/恢复 | 同环境可复现；算子对照与端到端 time-to-quality 分开；每个回归有解释 |
| P9-F03 | profile 热点、shader/pipeline cache 和基线前后对照 | 先有 P9-F02 基线；优化无未解释 correctness/性能回归 |
| P9-F04 | 三平台安装包、签名政策、版本/hash/能力/依赖/许可证清单 | 干净环境隔离安装后跑微型真实流程；未实测平台明确列出 |
| P9-F05 | 崩溃字段/隐私边界、平台差异、复现和回滚手册 | 报告可脱敏、问题可复现、差异和回滚步骤完整 |

出口：发布清单、能力开关、性能环境和已知差异能从干净 checkout 重建。

## 下一步执行队列

1. 按[第一里程碑 FT（默认 medium 第一次训练）](phase-5/first-training-milestone.md)
   推进：先做 **FT0** 直接 C++ 对照基线（原生构建、Truck 默认 medium 完整运行 ≥3 次、
   冻结质量门禁），不开发 Python 评测工具。FT0 门禁冻结前的数值对照只算诊断。
2. FT1→FT2→FT3 串行：训练入口与输入、初始化与调度、默认前后向与更新。FT3 把默认
   训练入口切换到原生 owner 路径，是当前最大的结构风险：在此之前，各 opt-in seam
   都不能计为生产能力。
3. FT3 之后 FT4（appearance）、FT5（P5-F03 默认 refinement）、FT6（量化/执行变体）
   并行，FT7（评估与产物）在 FT1 后随时并行；已合入的 S12.1/S13.1/S13.2 seam 保留。
   FT 验收后继续 P5-F02 原 M2–M7 的严格对齐。
4. **P5-F05** 保持 `进行中`，在 P5-F02 的 M6 确定完整状态集之前，只推进与状态集
   无关的发布/读取保护（文件大小/块数上限、generation marker、原子发布、
   有界读取）；全状态 schema（S18）在状态集确定后实施，避免返工。
5. **P2-F08** 独立于训练主线，可随时排入：收集真实窗口 Layer C 证据，或按平台
   记录 unsupported（不关闭 Phase 2 出口）。它在 2026-10-27 新增，越晚验证，
   P6-F03 的显示假设越可能返工。
6. P5-F02 关闭后按 P5-F03 → P5-F04 → P5-F05/P5-F06 → P5-F07 推进，再进入
   P6-F01–F06；P6-F07 作为已完成的显示 seam 复用。
7. P7、P8、P9 严格按依赖推进；每个阶段开始前先把本文件对应任务拆成独立
   worktree 和 feature 契约，结束后更新本文件、phase README、能力矩阵和根 README。

任何阶段都不以“脚本能运行”“底层 shader 存在”“单个 PNG 输出”或“测试用例存在”
作为完成依据；完成必须同时满足对应功能的技术方案、验收证据、兼容/失败语义和总门禁。
