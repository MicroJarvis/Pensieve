# Native homogeneous split-batch owner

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

真实 owner 只新准入 **uniform、同尺寸、split_batch=true、FP32、非 fused、
`densify_loss_map_mode=none`** 的多图 batch。B1 行为兼容，split=true/B1 也可执行。
不同尺寸 B>1、unsplit B>1、deficit、render-quantile batch 扩展、渐进调度及
多图 raw/conditioned raster score 折叠明确拒绝。原来的单图 raw map 入口保留。
不能用均值分数的均值代替 Avg 的 numerator/denominator 累积。

## 入口、事务与身份

- `NativeUniformSchedule::from_dataset_with_batch` 和 `next_batch_count` 保留
  batch 边界；旧 `from_dataset` / `SamplerState` 的 B1/旧 JSON 语义保留。
- `NativeModelOwnerStep::execute_cpu/execute_gpu` 逐图加载、完成、消费；每图
  使用同一更新前模型的真实 forward/loss/backward。`NativeSplitBatchGradients`
  校验模型身份/shape/finite，按 f32 顺序累加和取最大 radii。
- `resolve_admitted_native_split_batch_update` 必须提供实际消费图数（包括短尾），
  与生命周期一起准入。旧 scalar/lifecycle resolver 仍拒绝没有图数的 split 配置。
- 图像或第二张图的 loss/backward 失败，整批丢弃；sampler/RNG/模型/moments/
  年龄/commit cursor 不发布。超时后先 settle retained submission，再同序重试。
  commit event admission 先于唯一的 model/lifecycle publication；发布后无可失败工作。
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

- 原版数值对照与错误输入 **3/3**；固定混合门槛不变。
- IO **3/3**：原生 B1 旧序列和 B>1 **870 steps / 2,052 IDs** 精确匹配。
- 实际 GPU owner **14/14**，application bridge **8/8**；第二张图的
  OOM/submit/timeout/cancel、首分配前预算与整批 retry 单测通过。
- 64×48/cap32 的 B1 与 B33 accounted GPU peak 均为 **1,056,896 B**，返回
  current=0；冷执行样本 256.2 / 1162.4 ms 包含管线创建、上传和读回，
  **不是完整训练性能比较**。后续完整门禁再次通过相同峰值断言。
- 球内 256 source 回归和 world-radius overflow 反例在真实 GPU 上通过；
  overflow 反例在无 finite-positive guard 的候选实现中实际失败，保留日志。
- 完整 required-GPU `verify` **8/8，175.5 s**，workspace tests **173.2 s**；
  fixtures **103 files / 8 formats**，docs **75 features / 107 files / 670 links /
  26 error codes**，policy/fmt/check/test/clippy/diff 全通过。
  早期轮次 254.8 s / 207.7 s 与后续 clippy 失败日志也保留；验收以最终冻结版本为准。

```sh
SPIRULA_FIXTURES=<worktree>/fixtures \
SPIRULA_REFERENCE_REPO=<pinned-reference-checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

本地不可变证据目录 `2026-11-05/native-split-batch-20261105T053833`（benchmark-results，仓库外）
保存原版源 archive/对象/flags/runtime SPV/MSL、重用库、fixture、候选源码、成功和失败
日志及逐文件 SHA-256 manifest。该门禁未替代最终三场景配对训练验收。
