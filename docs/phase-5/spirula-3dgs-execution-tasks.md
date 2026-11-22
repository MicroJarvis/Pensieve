# Spirula 3DGS 复刻：提交级实现任务书

日期：2026-11-01；Rust 基线：`31a3627`；参考：
`9a24f09927944a795e7ba1bd8243a625bf419479`。
这是[完整策略计划](spirula-3dgs-parity-plan.md)的执行分解，**不是完成报告**。
S 编号沿用该计划，不新增全局 feature；唯一当前仍是 P5-F02。
28 个切片进一步分为 52 个提交级子任务，按六批依赖顺序实施。
未合并 worktree 的实现和采集结果须独立验收，不计入主线能力。
P5-F02 范围内（S00–S11）的子任务按 [内部里程碑 M1–M7](p5-f02-milestones.md)
分组关闭；本文定义子任务内容，里程碑文档定义关闭顺序和验收标准。

## 1. 实施规则和交付单位

目标是参考实际可达的 `primitive=3dgs` 策略全部覆盖，包括预设、单项覆盖和
合法组合；参考拒绝的组合复刻拒绝。完整范围及正式 PSNR/耗时目标沿用主计划，
不以 SH0/L2、短跑、PNG 相似或若干 kernel 通过代替。

每个下列子任务交付一个可审查提交，必要时拆成多个连续提交。实现采用独立
worktree，复用现有服务；只有所属全局功能的全部门禁通过才推进其状态。
提交至少包含：参考符号/输入、实现及生产 consumer、正常/边界/失败测试、
资源/取消证据及文档。纯观测或 CPU 参考可以先合并，但不据此关闭 GPU 切片。
下文模块、函数和状态名为**建议方案**；现有 API 能承载时直接扩展，不建第二套
配置、调度器或应用状态机。普通 Rust 测试读取提交的小 golden，不依赖 C++ 运行时。

工作从当前代码的实际缺口开始：`optimization.rs::run_gpu_dataset` 已在打开真实
context 后读取能力快照，并保留显式 `max_steps`；它仍采用统一 scale/logit/
rotation 初态。CPU/GPU execute 已消费 `StepSchedule` 的 committed-step 校验，
生产默认 LossOptions/AdamOptions 读取已签名 `TrainPlan.config` 的组合损失、
基础分组学习率与 final-LR；schema 5 计入 GPU 配置损失与 typed snapshot 预算。
完整参考初始化、SH warmup、loss schedule、正则、量化和持久 device model
buffer 仍未接入默认 worker。
`worker.rs::TrainingStep` 目前要求任何 Err 都不改变参数。后续原地 GPU 更新
不能沿用这个无条件保证，必须在 S09 明确失败后的可继续性。

## 2. 第一批：S00，先建立有效的比较依据

归属 P5-F02；落点为既有 `tools/reference-baseline.sh`、`tools/xtask`、
离线 `tools/s00-oracle/` 和小型 `fixtures/oracle/`。部分目录在当前主线尚不存在。
下面每项都须有自动拒绝反例，不能只保存一次成功日志。

| 子任务 | 详细实现 | 验收与依赖 |
|---|---|---|
| S00.1 源码→构建→程序身份 | 支持普通 checkout 和 `.git` 为文件的 worktree；规范化根、固定 HEAD/origin、tracked cleanliness。记录 CMake 源根/配置、编译器/依赖/flags、实际对象/生成 shader/observer/执行 binary 的 hash 与版本关联 | 错根/commit/origin、脏源码、旧 binary、残留对象或缓存源根、缺构建来源均拒绝；自报 hash 相等不能替代来源核对；[源码硬门](reference-source-identity.md)已接入 verify/实际 observer；[fresh CMake 凭据](reference-build-identity.md)绑定初始 CLI/host observer profile 的对象/shader/link/binary，完整 oracle consumer 的生产张量仍待后续子任务 |
| S00.2 安全采集与发布 | observer 链接固定生产 API；不复制算法。构建参数保留带空格路径；独占临时文件；输出在同父目录 staging，完整校验后以既有 no-replace 原语一次发布；按预算流式 hash | 已存在目标/并发创建目标/中途失败均不覆盖、不把 staging 嵌进目标；路径空格、符号链接逃逸、截断、写失败、超限均测试；保留原始输出；[host observer 安全采集](safe-oracle-capture.md)接入前后完整 receipt 准入、有界 raw/stdout/stderr 和同父 NOREPLACE 发布；typed 生产张量仍待后续子任务 |
| S00.3 严格 typed manifest | schema/version、完整必需文件清单、输入引用、dtype/endian/shape/stride/有效数量/容量/SH 布局/hash；预算和 checked arithmetic 在读取/分配前校验。源点数、初始化有效数、预分配容量分别绑定生效 cap/min_init/pick，不能假设三者相等。区分正常 JSON、参考允许的 Infinity 和普通同名字符串 | 空清单、漏质量预设/输入/step 文件、重复 ID、错长度/hash、越界路径、超预算、NaN、错误 Infinity 位置/符号必须失败；合法 repeat/cap/preallocate 正例必须通过；不得全局替换文本 |
| S00.4 字段与执行分支账本 | 从固定宏核对 251 字段集合；每条映射声明→展开/覆盖→准入→实际调用条件/consumer→Rust owner/切片/fixture。一个字段可对应多条分支 | 无遗漏、无泛化 consumer 占位；默认关闭项有合法启用正例，拒绝谓词有逐条件反例；字段数不当作分支覆盖率 |
| S00.5 健康生产张量 | 通过 TrainerSession/Engine 生产接口采集输入、前向、loss/maps、gradients、moments、更新和 refinement；尽量在实际阶段边界只读观察，避免重写执行顺序 | 保存有类型的小型张量及可重放输入，而非仅外部目录指针；重复采集提供误差底；正常张量全部 finite，预期异常按 case/segment 指定 |
| S00.6 随机源控制 | 列出初始化、DataManager、背景、GPU noise/refinement 的 RNG 算法/状态/分布/抽取顺序。用生产 DataManagerConfig 的非零 seed 接缝或可证明等价的受控启动方式，不改采样政策 | 记录实际 seed、batch/frame/slot trace 与状态后态；证明接缝只控制随机源，不替换预处理/分组/deficit/执行路径；禁止假设现有 CLI 已有 sampler seed 参数；[受限生产后态](production-rng-state.md)已核对36个CPU/uniform/B1会话边界的完整MT continuation/group/schedule，其他源和分支仍开放 |
| S00.7 重放与门禁冻结 | 独立 Rust harness 先验证 manifest 再逐阶段比较；同参考重复至少两次建立各通道噪声底，冻结阈值和硬分支规则；正式指标使用主计划 §7.1 | 必须有篡改/缺段/交换次序导致失败的测试；不能只验证产物 hash；记录原始误差和首个分歧；Rust 失败后不得直接放宽阈值 |

受限[真实growth抽样](refinement-sampling.md)已把S00.6的权重/hash-key/排序/donor
接到S00.7独立CPU算子重放，21个draw中2,385个key满足预先固定门限，完整rank/
eligible/selected精确一致；这不关闭其他随机源、relocation配对或完整轨迹门禁。

### 2.1 已核对、必须落实的参考陷阱

- `TrainerCore.cpp::seed_splats` 使用 mt19937(42)，但 `DataManagerConfig.seed`
  默认为 0，`DataManager.cpp` 此时取 steady_clock 后初始化 mt19937_64。
  TrainerSession 的 setup 当前不向该配置赋 seed。因此同初始化、同 CLI 命令
  不能声称同 batch 序列；S00.6 验收前，所有配对轨迹只作诊断。
- 原生 `src/backend/tests/engine/engine_train_parity.cpp` 的人工 step 配置
  不代表默认 TrainerSession。默认构造的 DensifyConfig.max_world_size 为 0，
  EngineDensify 的每步 clip 与 shader 中 log(max_scale3d) 可使该 recipe 的
  scale 变为负无穷；关闭增长并不自动关闭 clip。必须检查原始张量，不从其
  PASS 推断健康一步更新；该情况单列负例，不修改 pinned 算法或过滤异常后
  充当正常 golden，也不推断默认训练本身有同一故障。
- 生产 checkpoint 的原始状态与 PLY 导出分开检查；导出器可能筛除无效/死亡项。
  只检查 PLY finite 不足以证明 optimizer/scale 等内部状态健康。

S00 的出口是完整身份链、真实账本、健康 typed 张量、随机 trace、严格重放和
冻结门禁全部可复现。外部大型产物用可移植 artifact ID、hash 和生成命令登记，
不提交机器专属绝对目录；默认配置 dump、checkpoint 指针或历史 verify 不足以关闭。
账本分别记录参考的实际 consumer、Rust 已存在的 consumer 和拟实现落点；
后两者不能混称。S00 关闭证明比较依据和缺口清单完整，不要求提前完成 S01–S27，
也不能把仍待实现的 Rust 消费路径标成已有代码。
新增实际会话证据见[采样顺序与重复差异](sampling-order-evidence.md)：非零 seed
并不固定默认 DISK 的实际帧序；CPU 同帧序的长程状态也非天然相同。S00.6
必须区分这些来源，不能从独立 sampler 构造器测试继承全会话结论。

## 3. 第二批：S01–S04，计划、数据、初始化和调度

此批仍归属 P5-F02，并补强 P5-F08/P5-F01 的既有契约。

| 子任务 | 实现落点与接口/状态方案 | 可验证结果 |
|---|---|---|
| S01.1 生效策略 | 扩展 train `plan.rs`：input config→preset/quality/macros→显式覆写→准入→resolved strategy；记录每个字段的实际 consumer 和语义 digest | 与 S00 配置 golden 一致；逐字段改变真实执行或明确拒绝；解析成功不等于可训练 |
| S01.2 真设备准入 | application 取得 context 窄能力快照，train 据此生成计划；移除生产 `host_test` 替代值。训练结束步数与 LR 的 max_steps 时域分开 | 没有 adapter/缺 limit/不支持字段/用户预算不足分别报稳定原因；测试 num_iterations 与 max_steps 不同的情况 |
| S01.3 同时存活预算 | 模型/最大 SH/Adam/量化/图像及监督/sort pairs/前后向保存态/增长迁移/快照按生命周期列账；候选 plan 不先分配大数组 | 精确边界和超限拒绝，原尺寸 Truck 的瓶颈可定位；不无条件抬用户预算或把机器总内存当显存 |
| S02.1 prepared dataset | io 复用解析/变换/loader，绑定 image/camera/split/transform/warp-slot/辅助输入内容 hash，train 消费只读准备结果 | 同一内容换目录仍能核对身份；修改相机/图像/split 必须改变 digest；相机和点/监督处在同一坐标系。[RGB8 生产绑定证据](prepared-dataset.md)已具备，辅助输入/warp/完整像素语义仍开放 |
| S02.2 像素语义 | 对齐 EXIF/缩放取整、alpha/mask、色域/transfer、F16/F32/HDR、depth/normal 单位及畸变/warp，不将输入统一压成 RGB8 | 方向/饱和/边界/混尺寸/缺监督的逐像素与射线 golden；resize 后 GT 与内参一致 |
| S02.3 有界流式输入 | cache、解码、预取、上传共享预算；输出尺寸/导出能力在开始前预检；失败不误报已提交 sampler | 区分参考 CPU/磁盘完成顺序与 Rust 有序增强；记录发号和实际消费 trace；损坏/超预算/取消/慢上传释放；保留预览上限的明确边界 |
| S03.1 精确 seed CPU | 按需要从 `optimization.rs` 提取 initialization；复用 io 点/PLY；实现参考 cap/pick、KNN、repeat/jitter、quaternion、opacity、DC/SH 及 RNG 后态 | [原生 seed 数值实现](seed-initialization.md)已有独立 fixture，生产接入仍开放；所有参数/有效数/容量/填充/SH stride 对照 S00；覆盖单点扩成多高斯、超 cap 抽取和预分配开关；替换生产统一 -1 scale/logit 和 identity rotation |
| S03.2 扩展初始来源 | random never/auto/always、seed cloud、init-ply/add-points、relative scale、resume 优先级各有参考分支 | 空/单点/重复/超 cap、同色/不同色、PLY SH 不匹配测试；读取点云与初始化高斯 PLY 不混用 |
| S03.3 可扩展 KNN | 小数据穷举作独立 oracle，再以精确空间索引实现大点云；使用 nalgebra 的通用数学结构 | 与小样本结果一致；远离群点/退化重复点压力报告内存和时间；不用无证明的近似搜索 |
| S04.1 调度纯函数 | [受限原生步调度](native-step-schedule.md)已把 TrainConfig 优化器字段+frame_scale+step→LR/reg/eps/activeSH，并对接 FP32 update；[pre-step 计数](native-step-counters.md)在真实 lifecycle owner 上准入 per-splat；尚缺完整 worker StepSchedule（divisor/cap/loss warmup/eval/save/refine/noise）与生产执行者切换 | 已有 build_step_config/scheduled_lr 原始对照与 ≥2 步 GPU 消费、lifecycle≥3 步；其余触发点前后一步及 max_steps 边界仍待；禁止 GPU execute 丢弃 schedule |
| S04.2 生产 sampler | io sampler 实现 uniform/deficit、尺寸 group/batch/split、epoch/budget；发号/完成/实际消费与成功提交分报；保留完整 RNG/游标/deficit/在途边界 | **部分**：[native-sampler-trace](native-sampler-trace.md) + `SamplerTraceBoundary` 已分报 issued/completed/consumed/committed（CPU issue-order 与 DISK ready-queue OOO fixture）；cancel/retry/malformed/bounded sink 覆盖；[原生 uniform/B1 发号](native-uniform-schedule.md)已消费 CPU/no-validation 的 MT64/group/epoch；[同尺寸 split-batch](native-split-batch.md)已接真实多图消费与中间短尾；[异尺寸 uniform](native-heterogeneous-batch.md)已消费 first-fit tail packing 与多尺寸 worker 步；[render-floor batch](native-render-batch-policy.md)已消费 seed/frustum quantile 与 cap 分支并共享 application 来源预算；默认 worker 未切换；完整 DISK/deficit/条件化评分/progressive/会话 RNG 仍开放；仅保存 seed 不算恢复 |
| S04.3 reduction 次序 | 根据实际 engine 分支实现 split batch 梯度分母、正则注入、beta 的子批次转换和统计 sum/max/avg 规则 | **部分**：[同尺寸 split-batch](native-split-batch.md)已有原版梯度/radii/moments/年龄与一次更新对照（host f32 累积）；同尺寸 LossFull Max/Sum/Avg DeviceF32 折叠与事务发布已接入 owner，并以24组 live CPU/真实GPU原版重放验证（仍非 conditioned/learned）；[异尺寸 uniform owner](native-heterogeneous-batch.md)已接调度/实际图消费；appearance beta、DISK/deficit 及常驻仍待完成；不假设简单平均等价 |

初始化还必须固定这些已核对细节：KNN 排除自身行、保留不同源行的重复坐标，
在 repeat 扩充前对选中源行求邻居；n≤1 返回距离 0.01，否则 k=min(4,n−1)。
距离为 f32 平方距离、double 累加后开方再转 f32，scale=log(scale_init×d+1e−8)。
重复项 jitter 消耗随机数先于 quaternion。参考 `all_same` 把每个 RGB 分量
与首点的单个 R 值比较：均匀灰云与均匀红云会走不同分支。必须保存两者 fixture，
不将注释“全同色”自行解释成常见的 RGB 向量比较。

## 4. 第三批：S05–S11，完整可微更新闭环

每项先参考→CPU/独立 FD→WGSL→真实训练 consumer，不能停在独立函数。
P5-F02 只有 S00–S11 的全部适用条款通过才可关闭。

| 子任务 | 实现方案 | 验收与状态影响 |
|---|---|---|
| S05.1 颜色基/相机 | render 扩展 SH1–4（固定 ColorBasis/原生 seed 已确认 degree 4 布局）、viewdir→mean VJP、active/max stride、clamp；实现可达 sb_lobes 和实际畸变/warp 路径 | 每基/参数 CPU/参考/GPU 前后向；无效组合保留参考拒绝；不能从现有 SH0/pinhole 外推 |
| S05.2 辅助通道/光栅 | covariance/filter、tile 拒绝/排序 ties、cutoff/early-out、expected/median depth、normal/distortion、mask tile skip；每通道保存态/VJP 同步 | 非光滑分支两侧、全遮挡/全裁剪/高重叠/大 footprint；保存态 identity、版本、峰值及取消；各向同性/近各向同性的 VJP→optimizer 组合门禁见[实测](isotropic-update-evidence.md) |
| S06.1 基础 loss | [基础 RGB/YUV](native-rgb-loss.md)与[one-scale SSIM](native-ssim.md)有原始 API 对照/CPU/GPU；[默认 L1+.2 blur-tolerant owner](native-default-loss.md)已消费真实系数并校验 plan/config 身份、实际帧有效尺度；原版 Engine 自动阈值可覆盖显式层数（实现是阈值处 +2）。[原生多尺度](native-multiscale.md)已接入 CPU/WGSL 金字塔与 native VJP fold（含 all-masked `N>1` 最终有限清零、全图预检、checked-in 128/32/10/16/16 fixtures、owner 两步与 cancel/OOM/timeout 回滚）；默认 worker 已在默认 `LossOptions` 下消费该配置组合，已补齐损失联合预算预检、真实 GPU 预算失败/重试及 L1/L2 两步参数/moments ablation；[默认 worker staged GPU loss](worker-gpu-loss.md)已接通并保留旧 schema 执行；设备常驻、完整感知替代和 alpha/geometry 监督仍开放 | scalar、逐像素 gradient、FD，黑图/常量/小尺寸/全 mask/near-match；实际 config 两步参数/moment ablation、loss 失败回滚；多尺度对照原版 masked pooling 与实际上采样 VJP，不能擅自替换为另一种池化伴随 |
| S07.1 辅助监督 | s_cielab/FLIP、alpha/depth/normal/mean-median/distortion 与 warmup，依赖 S05 的真实通道 | scalar/VJP/map golden；缺输入/关闭项与参考一致，无占位零梯度 |
| S07.2 评分图 | 区分训练梯度和 refine score；loss_full、SSIM full/cs/structure、edge/robust-edge、NMS/clip/power/归一化，输出所需 sum/max/avg | 对照完整图和统计；后续 S12 消费真实输出，不以屏幕绝对梯度替代 |
| S08.1 参数更新 | [受限 FP32 更新候选](native-fp32-update.md)已有同 owner 与短/29/100 步、200prefix对照，CPU显式接收设备pow系数，纯host差异保留；[步调度](native-step-schedule.md)已解析 scalar LR/reg/SH；[pre-step 计数](native-step-counters.md)提供 Engine 序 full-capacity 年龄事务；[原生 owner 步适配器](native-model-owner-step.md)把 prepared 帧接到 forward/RGB/backward/lifecycle（默认 worker 未切换）。量化/fused/densify 增长重置仍开放。optimizer 模块：分组 LR/bias correction/per-splat birth step/grad_scale、Riemannian quaternion、mean 尺度修正 | 逐参数 data gradient/m1/m2/counter/delta/new-value；零/微小/不可见/新生点、100 步轨迹；[实际投影 normalize 证据](projection-normalization.md)保留 raw 存储但包含归一化 VJP；raw/tangent 表示与投影阶段、VJP 残差→delta 放大须组合对照，不能仅验单算子绝对误差 |
| S08.2 正则/trust-region | 在参考规定阶段加入 opacity/scale/shape/erank/quat/DC/SH/screen/world-size 正则、时间衰减及 reg_rendered_only；[native view-radius](native-view-radius.md)提供投影统计；受限更新已做同 owner SAM/screen 对照，生产多相机累积/消费仍开放 | 单项与组合 gradient/一步状态；不以 Adam 后 normalize 替代参考切空间更新；SAM/screen 使用原生无量纲 radius，覆盖多相机 max/首相机清零/culled 旧值保留，不能替换为像素 footprint |
| S09.1 常驻设备状态 | train 拥有模型/梯度/moments/counter，render 提供不透明设备前后向句柄，gpu 限定 family/version/layout/context；loss→VJP→optim 共享 buffer | 无每阶段全量 host 往返；每步上传/读回/同步及峰值报告；f64 host update 只保留诊断用途 |
| S09.2 提交/失败契约 | 更新 TrainingStep 的可继续性约定：提交前失败可重试，原地更新后失败标记 run 不可继续并要求完整恢复；application 保持唯一终态 owner | 在每个 GPU submit/wait/readback/update 边界注入故障；sampler 与模型不会错一帧；禁止只回滚游标继续 |
| S10.1 appearance 状态 | 背景模式、transfer/gamut、PPISP、bilateral grid affine/ppisp/loglinear、EXIF exposure/per-camera/warp-slot；初始化/forward/VJP/update/eval bypass 成套实现 | 独立 LR/warmup/Adam或AdaGrad/TV 等正则，全部计入预算与快照；逐相机隔离、饱和/HDR golden |
| S11.1 编码与量化 | 非 fused FP32 先验收；再实现参考实际 4/8/16/32-bit 图像/梯度/SH/optimizer 编码，bounds、rounding、尾块、共享 word 写规则。[图像 FP16 存储边界](native-image16.md)已提供 host RTE pack/unpack、偶数像素尾块与 owner render→loss 选择缝（q=1 准入仍关）；梯度/SH/optimizer 编码另任务 | codec 精确一致与前处理误差分报；f16 不可用时仅允许已证明等价的打包方案；无静默 FP32 替代 |
| S11.2 执行变体 | fused projection-bwd-optim、split/packed 的顺序/counter/scratch 生命周期按生产分支接入；offload 等参考拒绝项不另造算法 | 每路径对应 golden；counter 一步一次；fused 与非 fused 分别验收，不要求它们天然位级一致 |

此批允许先得到“固定点数、FP32、非 fused 的受控对齐”检查点，随后必须完成
默认 appearance/量化及合法变体。中间检查点不更名为完整默认策略。

S06 多尺度的[独立原版观察](native-multiscale-evidence.md)已确认部分 masked /
单行列样例的实际反向与标量 FD 不同；实现需分别对照原版 VJP 与可严格求导样例，
不改写参考策略，不扩大误差门限。该观察已由受限 CPU/WGSL 多尺度 consumer 消费，完整感知分支与常驻训练仍开放。

S07 的[步内 raw raster consumer](native-owner-score-binding.md)已将当前 forward/loss
与 pre-update model/frame/logical step 绑定并事务发布；conditioning、refinement 消费
及默认 worker 路径仍开放，不以诊断 raw score 完成 S07。

## 5. 第四批：S12–S15，完整 refinement

归属 P5-F03，依赖 S07 实际评分图、S08/S11 实际状态布局及 S09 提交边界。

| 子任务 | 详细实现 | 验收 |
|---|---|---|
| S12.1 评分与死亡 | train refinement 消费 alpha×T、loss/world-gradient、visit/radii/max-weight；half-life/rebase、mean/max/median/geom、clip/blend/power、dead epochs→steps | 跨帧/step/tile oracle；从未访问、零权重、半衰期/清空/判死边界；不按当前帧可见性直接判 dead |
| S12.2 learned score | 按生产阻尼 Richardson–Lucy、ratio map、Avg 权重、一步延迟 prior 实现；恢复包含延迟与 pending 来源 step | 固定图/状态更新 trace；与 revised/评分选择的互斥谓词测试；不另接神经打分模型 |
| S13.1 revised 决策 | donor 加权抽样、dead relocation、长轴分裂、split k/growth target/cap/max_split_fraction，oversize 优先且 relocation 先占预算 | 固定 draw 的 donor/dst/count 精确一致；单 donor 多次复制、cap 满、全 dead/零 score |
| S13.2 全状态迁移 | means/quats/scales/opacity/DC/SH、各 m1/m2/counter、量化 bounds、score/visit/max-weight 按 src/dst 同步映射 | 逐数组证明保留/继承/清零规则；不能全部重置 Adam；迁移前后布局和身份一致 |
| S14.1 MCMC/noise/ROI | 实现 revised=false 分支与两套实际 noise 流、每步 size clip、ROI/region/fade 对采样权重影响 | 不只在 refine 步加 noise；零新增/停止增长后行为、ROI 边界/极小 opacity、RNG 序列 golden |
| S15.1 原子提交/压力 | 新容量与 scratch 同时预检；增长后发布 generation；失败保留旧完整状态或使 run 不可继续，二者据实际算法明确 | 至少两次增长、渐进 cap/量化块边界；OOM/取消/device lost、快照在途；num_dead/relocated/added 与轨迹对照 |

refinement 完成后才宣称完整默认训练策略候选。参考的 relocation 不擅自改成
论文式 clone/split/prune；每类状态的迁移公式由 oracle 决定。

S13.1的[staged WGSL donor抽样](gpu-weighted-sampling.md)已实现真实GPU
hash/key与完整稳定排序，对原版21 draw的离散序/eligible/selected精确一致，
预算与故障恢复另有证据；未接score生命周期、split/迁移或默认worker，不关闭S13。

## 6. 第五批：S16–S22，评估、恢复和真实产品入口

| 子任务 | 详细实现与 owner | 验收 |
|---|---|---|
| S16.1 共同指标 | train eval 消费同 ID float HWC GT/pred，按主计划 §7.1 的 double 累加、逐图 PSNR 算术平均及 reflect/full-map SSIM；cc_* 独列 | 相同/错序/混尺寸/空集/饱和/Infinity case；不回读 PNG 充当正式指标；LPIPS 模型与不可用语义单列 |
| S16.2 eval 快照 | [受限同步 fixed-view consumer](native-fixed-view-eval.md)已有真实 prepared 帧/模型身份与只读状态证据，[application/CLI endpoint](native-endpoint-eval.md)已有显式留出和同 owner 终点来源，尚不完成正式 eval。 对 committed generation 正式 held-out 渲染，固定 eval 色彩链及 checkpoint 选择；不消费训练 RNG | eval 前后训练逻辑/随机状态一致；暂停/并发读快照的预算和来源 step 明确 |
| S17.1 事件/测量 | train 发布实际 SH/divisor/count/loss 分项及 CPU/GPU/IO/复制/同步指标，application 汇入既有有界事件和 latest model | 慢 UI/队列满/迟到事件；指标与模型 step 可关联，训练不被阻塞，不无限留快照 |
| S18.1 全状态 schema | train 定义语义，io 原子存储；参数/appearance/量化/optimizer/采样和 RNG/调度/评分/延迟 prior/数据与计划 identity 同 generation | 保留 schema1 reader，明确模型导入、容差恢复、可重放恢复等级；缺关键状态严格恢复拒绝 |
| S18.2 参考兼容 | 逐项审计参考 checkpoint 实际保存字段；只映射确实存在的状态。原生 checkpoint 不含 sampler RNG/epoch 等隐藏状态时登记限制并验证 | reference→Rust/可表达导出→reference；不凭初始 seed 补造当前 RNG，不把参数加载称完整续训 |
| S19.1 新进程恢复 | generation/manifest/hash/completion marker 发布；N+M 对照 N→保存→退出→恢复→M，按语义区分终止步数调整与 LR 时域变更 | 跨 SH/warmup/epoch/分辨率/refine、默认量化/appearance；独立进程命令可重放；不得要求旧单一 digest 掩盖所有兼容决策 |
| S19.2 写入故障 | io staging/原子指针，训练在安全提交边界排空或保存预取/在途状态 | 各写边界失败、损坏、并发保存，保留旧完整版本；半目录不能恢复 |
| S20.1 生命周期 | application 统一 stop/cancel/pause/resume、save-on-stop、发散/timeout/device lost/解码重试；训练报告提交前后错误级别 | 加载至保存每阶段注入故障；一个终态、明确可继续性、取消延迟、释放后下一 run 可用 |
| S21.1 共享 CLI | application 接 plan/start/stop/resume/eval/export，CLI 仅参数/展示；修复 help/capabilities 旧文案，导出 input/resolved config | 兼容参数/冲突/退出码/SIGINT；隔离无源码包训练→eval→保存→新进程恢复；不新增 CLI→io/GPU 边 |
| S22.1 Slint 模型视口 | UI 只经 session/presentation；读 committed 3D 高斯模型，支持观察相机与 train/eval 视角、配置/资源预检/指标/恢复 | 训练中交互不改变 sampler；慢窗口/关闭/恢复，真实可见性及每帧复制/延迟；静态 PNG 或训练帧探针不够 |

参考 checkpoint 恢复本身不等价于可重放恢复时，Rust 保留兼容模式并提供完整
Rust 状态；增强点显式记录。P2-F08 surface present 仍独立验收，不被本任务关闭。

## 7. 第六批：S23–S27，覆盖审计及质量/耗时验收

| 子任务 | 执行方案 | 通过条件 |
|---|---|---|
| S23.1 默认端到端 | tiny→完整 Truck，采用固定参考默认 medium，实际跨越 warmup、首次 refine、至少两次增长、eval/save/resume | 默认全部触发项的阶段状态/事件对齐；短跑没触发的规则仍未验收 |
| S24.1 可选项闭账 | 按账本逐字段/分支启用/关闭/边界及状态共享组合测试；覆盖预设、随机/PLY、HDR、相机/监督、deficit、ROI、MCMC、量化/fused | 所有可达项有实际 consumer 与参考执行证据，无静默忽略；参考拒绝项有同类拒绝证据 |
| S25.1 正式质量 | Truck、bicycle、room 固定不可变输入/许可/hash/split/预处理/完整步数/配置，量化前 float 输出交共同评估器 | 每场景至少 3 次受控同 seed 配对，逐对及均值 PSNR 差≥0；SSIM/L1/可达 LPIPS/增长轨迹附报，不跨场景抵消 |
| S26.1 等工作量耗时 | 同机 release/正常生产后端、同保存/eval/产物；顺序交替运行两端，cold/warm 分开；主端点为进程启动至等价产物发布/GPU 排空后退出 | 每对及均值 T_Rust/T_Spirula≤1，且同时满足质量；纯训练时间/阶段分布/峰值另报；不并发争 GPU、不挑最快单次 |
| S27.1 最终审计 | 汇总账本/数值/RNG/恢复/预算/失败/UI/基准原始证据，运行唯一 verify、oracle replay 和产品 E2E | 无有效未实现项；任一质量/速度或覆盖门禁不足则保留未完成，不使用“100% 已复刻”声明 |

正式跑分前必须关闭 S00.6 的随机控制问题。固定 draw 的 operator replay、受控
生产训练和原生未控 CLI 重复分别报告；替换 sampler 或回放预计算 batch 的速度
不能代表完整生产速度。若使用观测/启动接缝，须验证两端等工作量和计时开销，
将初始化/数据准备仍计入主端点；不能给参考独加读回/调试观察负担。
原生时钟采样的补充重复可报告分布，但不伪称同 seed 配对正式通过。

## 8. 开始顺序、验收包和风险处理

**2026-11-15 用户决策：直接运行 Spirula C++ 对比，不再开发 Python 评测工具。**
本节取代原“先完成全部 S00 工具再开发训练”的顺序；上文 S00–S27 仍为覆盖/
证据清单，不是工具平台建设的串行前置。规则见[working-rules.md](../agent/working-rules.md)。

首次训练按[第一里程碑 FT](first-training-milestone.md)验收。FT0 基线已冻结，下表保留后续取证、
产品实现与验收依赖。当前开发顺序为 Q1 常驻、Q0 评分与同步、Q0 光栅反向，详见
[C++ 性能复刻任务表](cpp-training-implementation-parity.md#优先开发任务)。
S09.2 继续核对剩余身份校验边界，S26.1 按同 seed、同工作量正式配对。

| 原优先级 | 验收依赖 | 可核验出口 |
|---|---|---|
| P0 | 核对固定版本的 C++ checkout，直接用原生构建方式编译正常生产程序；登记两端 binary、构建、硬件、输入/split/预处理与有效配置 | 保存实际命令、退出码和原始日志；不新增 Python builder/issuer/repackager，不把旧 observer binary 当正常程序 |
| P0 | 直接运行 C++ `3dgs` 训练及现有评估/保存能力，再运行 Rust 实际入口的对应受控任务 | 两端都产生真实模型和可核对结果；先短跑确认契约和失败，再扩至完整默认；不支持项逐项列出，不伪称工作量等价 |
| P1 | 按真实对照差异修复 S01–S11 的生产 consumer：输入/初始化/调度→forward/loss/VJP→optimizer/appearance/量化/常驻 | 复用既有 fixture 与 Rust 测试，只有具体差异才用最小 C++ 调试；不建设替代通用工具平台 |
| P1 | S12–S15：评分→增长决策→全状态原子迁移，重验增长前后恢复 | 真实生产统计、参数/moments/counters 同步迁移；资源/取消失败完整；对应 reference 证据随切片取得 |
| P1 | S16–S22：正式 held-out eval、保存/新进程恢复、Stop/Cancel/Pause/Resume 及共享产品入口 | 固定 horizon 的连续与分段训练对照；单终态、写入失败与数据损坏测试；既有通过项不重复实现 |
| P2 | S23–S27：默认及全可达选项覆盖，Truck/bicycle/room 每场景至少三次正式配对 | 质量与完整耗时同时达标，随机控制不足明确登记，不跨场景抵消、不降低门禁 |

既有 Python 工具、未完成的 provenance/typed-reader 工具链扩展及纯工具反例
建设冻结，保留文件/失败记录/兼容读取器，不删除也不补记通过。原版程序能
直接提供证据的任务不再等待工具闭环；缺少必要的数值或随机性证据时只阻止
对应等价声明，不阻止独立训练功能开发。75 个功能状态、52 子任务编号不变。

本次为规则/计划文档调整，未运行 C++/Rust 训练，也未运行完整 `verify`。
独立文档检查 `cargo run --offline -p spirula-xtask -- docs` 通过（75 features、
137 files、933 links、26 error codes），`git diff --check` 通过；功能表行未改。

性能从 S01 持续记录，S09/S11 是重点优化接缝；先取得同工作量 baseline/profile，
再优化常驻、pipeline、分配和同步，优化后重跑对应数值/质量门禁。
不能等最终慢跑才发现逐阶段读回成本，也不能先牺牲策略换速度。

| 关键风险 | 处理与停止条件 |
|---|---|
| 参考 binary/observer 陈旧或 golden 不健康 | S00 拒绝采集/重放；保留原始失败，不让后续算子对齐错误输出 |
| 标准库随机分布、原子归约及阈值差异 | RNG 原始序列/分布抽取与离散决策分测；记录编译器/stdlib；固定 draw 仅作定位，生产轨迹必须另过 |
| WGSL 精度/能力不能覆盖默认量化或合法分支 | 用真实设备证明等价编码/算法；未证明保留该设备缺口，不静默换策略 |
| 大场景同时存活内存/增长峰值超预算 | 准入按分项生命周期诊断；采用等价流式/复用/分批方案并复验，不能以缩图诊断替代完整场景出口 |
| 原地更新失败或 checkpoint 缺隐藏状态 | run 不可继续/严格恢复拒绝；区分兼容加载与完整恢复，不伪造回滚/随机状态 |
| 质量达标但速度不足，或反之 | 对照首个数值/决策分歧和 profile，继续相应切片；两项均达标前不关闭目标 |

每个验收包使用可移植路径，至少交付：任务 ID/owner/依赖、diff、reference 符号、
input/resolved config、版本与 hash、输入/输出 typed 张量或 trace、阈值/误差、
失败/资源测试、命令/退出码/环境、未执行项，以及当前差异。大产物外存但须可
定位并校验；小型 golden 与索引提交 Git。独立复跑 focused tests 后运行：

```sh
SPIRULA_REFERENCE_REPO=/path/to/pinned-spirula \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

历史 verify、环境 skip、未合并工作树和仅编译成功均不能继承为本次验收。
本任务书新增的分解并不表示这些 proposed API、fixture 或 runner 已存在；
文档变更本身的验证结果记录在[主计划验证章节](spirula-3dgs-parity-plan.md#9-本次文档变更的验证记录)。

S07.2 的[受限 raw score-map](native-score-map.md)实现 plain/BT raw 模式、逐层折叠和提交发布；conditioning/edge/NMS/正式 refine 消费仍开放。独立 CPU/Metal 各 4,000 组数值门槛通过，不代表完整 S07.2 完成。
未合并 conditioning 的整数/算术独立结果和后续契约审查步骤见
[评分图算术审计](score-conditioning-arithmetic-audit.md)；已知绝对门失败不计入通过项。
