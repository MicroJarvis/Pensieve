# Native homogeneous split-batch owner

后续 [异尺寸 uniform 扩展](native-heterogeneous-batch.md)已接通多尺寸 group/tail packing
和实际 owner 消费；本文记录 v3 同尺寸切片及原始门禁。当前 owner/bridge 为 v4。

P5-F02 / S04.2–S04.3 的受限切片；P5-F02 保持 `当前`。此处未完成全部
sampler、refinement、默认训练策略、UI 或最终 PSNR/完整训练耗时门禁。

## 参考行为与准入

固定参考 `9a24f09927944a795e7ba1bd8243a625bf419479`：

- `TrainerCore.cpp:1361`：`B=max(1,int(max(N/max(max_batch_per_epoch,1),1)+.5))`。
  `min_renders_per_refine` 的可见性扩展另有 consumer，此切片只允许显式 0。
- `DataManager.cpp:1875–1991`：group shuffle 后形成完整 chunk 和尾 chunk，
  最后 shuffle **step**。尾 batch 可以出现在 epoch 中间，不能按 flatten 后的
  固定 B 再切块。此实现保留持久 MT19937-64/libc++ shuffle，跨 epoch 事务暂存。
- `EngineTrainStep.cpp:388–547`：逐图 forward/loss/backward，数据梯度相加、
  radii 取 max，原版返回的 loss 字典用 f32 顺序求和再除实际 B；最后只执行一次 optimizer。
  optimizer 的 `grad_scale=1/B` 在添加 regularizer 前作用于数据梯度。
- `EngineOptim.cpp:562`：整个 capacity 的年龄只在该次更新前增加一次。
  `zero_grad` 在最终更新消费梯度，不把每张图当成一个训练 step。

真实 owner 准入 **uniform、同尺寸、split_batch=true、FP32、非 fused** 的多图
batch；raw score 可为 `densify_loss_map_mode=none`，或未 conditioning 的
`loss_full` + Max/Sum/Avg DeviceF32 折叠。B1 行为兼容，split=true/B1 也可执行。
不同尺寸 B>1、unsplit B>1、deficit、render-quantile batch 扩展、渐进调度及
conditioned/learned raster score 折叠明确拒绝。原来的单图 raw map 入口保留。
Avg 必须对 planar num/den 顺序 f32 累加后再一次 finalize；不能用均值分数的
均值代替。

原版分数观察使用[offline oracle](../../tools/native-batch-score-golden/README.md)
和固定 fixture `train-optim/native-batch-score.json`。24 个 LossFull Max/Sum/Avg
用例在原始 EngineTrainStep 优化器调用之前读取 lane；wrapper 随后转发原优化器。
覆盖 B1 相机偏移、B2/B3、异质算子边界和被完全剔除的第二视图。CPU 与真实 GPU
owner 重放 live forward/loss/raster-score/backward/update；raw lane 对原版绝对误差
不超过 `2e-5`，并沿用既有参数/梯度/moment 门槛。

## 入口、事务与身份

- `NativeUniformSchedule::from_dataset_with_batch` 和 `next_batch_count` 保留
  batch 边界；旧 `from_dataset` / `SamplerState` 的 B1/旧 JSON 语义保留。
- `NativeModelOwnerStep::execute_cpu/execute_gpu` 逐图加载、完成、消费；每图
  使用同一更新前模型的真实 forward/loss/backward。`NativeSplitBatchGradients`
  校验模型身份/shape/finite，按 f32 顺序累加和取最大 radii。
- `resolve_admitted_native_split_batch_update` 必须提供实际消费图数（包括短尾），
  与生命周期一起准入。旧 scalar/lifecycle resolver 仍拒绝没有图数的 split 配置。
- 图像或第二张图的 loss/backward 失败，整批丢弃；sampler/RNG/模型/moments/
  年龄/commit cursor 与既有 raw map/score 发布不更新。超时后先 settle retained
  submission，再同序重试。score 模式/折叠预算准入必须在任何投机性 epoch roll
  **之前**完成；耗尽 epoch 时低预算失败不得改写 sampler。DeviceF32 折叠、
  capacity pad、pre-update model digest 与全部来源 ID 的 fallible 工作在
  lifecycle update / trace publish **之前**完成；发布后仅做不可失败的赋值。
  保留至多一张最终 raw pixel map，并用 `map_source_frame` 标明来源图。
- 训练 owner 契约 `native-model-owner-step-v3`，application bridge 契约
  `native-owner-session-bridge-v3`。`frame_indices` 按实际消费次序列出全部来源，
  旧 `frame_index` 明确为第一张。JSON-lines 输出也包含全部来源；事件把已分配
  的 ID Vec 移入 transcript，不在模型提交后分配来源列表。
- 可通过既有 `NativeOwnerBridgeRequest` 提交生效配置，application 执行 owner。
  现有 CLI 便利配置仍是 B1；没有把该诊断默认配置替换成完整 batch 策略。
  UI presentation 兼容读取首张图进度；没有新增 UI batch 配置入口。

## 资源与算法边界

逐图串行处理，任意时刻只保留一张解码图和一组 forward/loss/backward 临时资源。
GPU 每图资源在该阶段返回前释放；梯度 **读回后在 host f32 累加**，再上传唯一
optimizer。它不是 GPU 常驻梯度链，不能据此宣称完整训练加速或耗时达标。

B>1 schedule 保守 payload 峰值为 `144*N+128` 字节（B1 仍为 `80*N+64`），
包含 group/epoch/边界/事务副本。owner 在首图前扣除 live model/lifecycle/sink、
schedule workspace、loader cache/decode/pinned 上界和 `512*B` 的新增 trace/ID
metadata 余量。每张图再次扣除已累计的六类 gradient Vec 和 radii 的实际 capacity；
在任何全分辨率 float 副本之前，另预留 target/render RGB 的 `24*W*H` 字节和
`4*capacity` 的 radii，并做 allocation-free forward graph 预检。转换和 radii
使用 fallible exact reserve 与分段取消检查；
最终 update 再扣除其调用方仍持有的输入。application 在启动前按
`max_steps*B*sizeof(usize)` 为 transcript 的所有来源 ID 预留空间。

账本是明确的 owned payload / GPU resource accounting；不包含 allocator 元数据、
驱动/编译器内存或进程 RSS。旧 stage 已有的独立预算/失败检查继续有效。

## 原版 oracle 与验证

离线工具 [native-batch-golden](../../tools/native-batch-golden/README.md) 编译固定
archive 内的真实 DataManager.cpp / EngineTrainStep.cpp；只重定向后者的 optimizer
调用符号到只读观察 wrapper，再转发原版 optimizer。原版算法与源仓库未修改。
输出处于 **post-optimizer / pre-densify** 边界，不冒充完整训练后态。

- `native-batch-schedule.json`：12 组 N1/2/5/7/14/313 × B2/3，各 3 epoch。
  全部 step 的有序 ID 和实际图数直接与原版比较，覆盖中间短尾与 MT twist。
- `native-split-batch.json`：B1/B2/B3 同尺寸和 B2 异尺寸，N3/SH1/非单位 quat/
  各向异性/纹理 RGB8。CPU 和真实 GPU 分别对原版全参数梯度、最大 radii、
  更新参数、m1/m2、年龄/visits/清零梯度验证。
  原版 EngineLoss 的显示 RGB loss 使用 static AsyncReadout 的上一轮结果；
  oracle 另存异步显示值，不将它冒充当前 batch 的 objective golden。owner 的
  `loss_value` 是当前图 objective 的 f32 均值，显示时序完全复刻仍开放。
  异尺寸是算子级参考，**不表示 production scheduler/owner 已准入异尺寸 batch**。
- 固定连续量门槛沿用 `abs(error)<=2e-5+3e-5*abs(reference)`；年龄、visits、
  batch ID/边界及 grad_scale bits 为精确比较。B1 原版 zero_grad=false，
  B>1 为 true；算子测试分别按原版标志核对残留/清零梯度。owner 的暂存梯度
  最终丢弃，不跨 step 复用。没有放宽既有数值门槛。
- 原版观察的 source archive、compile/link 命令、所有重用 object 哈希、binary/
  library、libc++ shuffle headers 和实际 runtime SPV/MSL 哈希可归档；runtime SPV
  必须属于该 archived build。重用 backend/object 的完整来源仍继承已有 S00
  provenance 门禁，未仅凭此 helper 关闭更广的来源验收。

本轮同时修复 GPU view-radius 的合法边界误拒绝：相机在支撑球内时原公式为
`radius/radius=1`，Metal reciprocal lowering 曾给 `1.0000001`，触发 `[0,1]`
校验。WGSL 在 `distance<=world_radius` 的解析分支直接返回 1；其余公式和非法值
检查保留。保留实际失败记录，并增加 256 个半径变化、同一球内边界的 CPU/GPU
回归。解析返回 1 只允许有限正 world radius；另有小焦距/大尺度的真实 GPU
反例证明，若不加此条件会错误接纳溢出的支撑半径。该反例修复前失败、修复后拒绝，
不通过 clamp 隐藏非有限值。既有原版 radius fixture 的 source9 独立覆盖正常球内分支。

验证环境：Apple M5 Max / Metal、wgpu 30.0.1、aarch64-apple-darwin。

- LossFull DeviceF32 Max/Sum/Avg 折叠：CPU/真实 GPU owner 单测覆盖 pre-update
  identity、`frame_indices` / `map_source_frame`、第二视角
  submit/OOM/timeout/cancel 与 commit-admit 失败保留旧发布后同批重试、耗尽
  epoch 的 score 预算预检不推进 sampler；helper 校验目的地有限、带 host budget
  的 scratch、分段检查取消并拒绝负 den / 错版本 / 非 f32 payload，失败不改写输出。
  新增 CPU owner 同初态、同 split batch 的 score-none / score-enabled 一步对照：模型参数、
  两组 Adam moments 与 loss 精确相同，per-splat ages 和 sampler 精确相同；真实 GPU
  forward/loss/raster-score/backward/update 另由 24-case 原版重放覆盖。
  `tests/native_batch_score.rs` 复用生产 oracle harness：对 fixture
  `train-optim/native-batch-score.json`（24 cases + tool hash）跑 **live**
  forward/loss/raster_score/backward/update（CPU+实际 GPU），用
  `accumulate_device_f32_frame`/`finalize_avg_f32` 折叠，raw 车道 abs≤2e-5，
  并保留原版梯度/radii/参数/m1/m2/年龄/visits/清零梯度混合门槛与 Avg-of-averages
  反例（含 culled/asymmetric）。
- score-none / score-enabled owner 更新差异的独立核对在 CPU 上比较同初态同 batch，
  loss/模型/moments 精确相同，年龄/采样状态相同。一次探索性 GPU 跨执行比较中，
  两模式 loss 相同，但单个模型参数差约 `3.09e-4`、超出混合门槛；后续三次 GPU
  执行探针则观测到 score-none/score-none 最大参数差 `1.64e-3`，而该轮 none/scored
  参数差为零。当前证据无法把前一次差异归因于评分分支，故不以不同 GPU 执行间的
  直接差分作验收；GPU score-enabled 的逐 case 前后向/更新仍由固定原版 oracle 覆盖。
  未来性能/质量配对验收需要跨重复运行报告这种执行间波动，不能把单轮配对当成确定性证明。
- 原版数值对照与错误输入 **3/3**；固定混合门槛不变。
- IO **3/3**：原生 B1 旧序列和 B>1 **870 steps / 2,052 IDs** 精确匹配。
- 实际 GPU owner **14/14**，application bridge **8/8**；第二张图的
  OOM/submit/timeout/cancel、首分配前预算与整批 retry 单测通过。
- 64×48/cap32 的 B1 与 B33 accounted GPU peak 均为 **1,056,896 B**，返回
  current=0；冷执行样本 256.2 / 1162.4 ms 包含管线创建、上传和读回，
  **不是完整训练性能比较**。后续完整门禁再次通过相同峰值断言。
- 球内 256 source 回归和 world-radius overflow 反例在真实 GPU 上通过；
  overflow 反例在无 finite-positive guard 的候选实现中实际失败，保留日志。
- 前一 homogeneous split-batch score-none 基线 required-GPU `verify` **8/8，175.5 s**，workspace tests **173.2 s**；
  fixtures **103 files / 8 formats**，docs **75 features / 107 files / 670 links /
  26 error codes**。加入 LossFull Max/Sum/Avg 后，候选 required-GPU `verify`
  **8/8，157.6 s**，workspace tests **155.7 s**，fixtures **104 files / 8 format
  checks**，docs **75 features / 107 files / 671 links / 26 error codes**；policy/fmt/
  check/test/clippy/diff 全通过。最终使用 CPU score-toggle 确定性对照、保留 GPU
  原版 live oracle 并记录跨执行 GPU 差异后，最新 required-GPU `verify` **8/8，161.2 s**，
  workspace tests **159.3 s**；fixtures/docs/policy 数量相同，fmt/check/clippy/diff 全
  通过。日志位于 worktree 外
  `/private/tmp/spirula-native-batch-scorefold-verify-final-r11.log`。中间 GPU 配对探针
  门禁为 **157.4 s**，日志 `/private/tmp/spirula-native-batch-scorefold-verify-final-r8.log`；
  早期 clippy 告警与修复另见同目录 `*-verify-final.log`、`*-clippy-r2.log`、`*-clippy-r3.log`。

```sh
SPIRULA_FIXTURES=/private/tmp/spirula-native-batch-scorefold/fixtures \
SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

本地不可变证据目录 `2026-11-05/native-split-batch-20261105T053833`（benchmark-results，仓库外）
保存原版源 archive/对象/flags/runtime SPV/MSL、重用库、fixture、候选源码、成功和失败
日志及逐文件 SHA-256 manifest。该门禁未替代最终三场景配对训练验收。
最终门禁结果对应最终候选 tip；如提交后代码或文档发生变化，须在合并 tip 再跑。
