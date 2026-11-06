# S04.2：原生 uniform/B1 发号顺序接入

后续 [同尺寸 split-batch](native-split-batch.md)扩展 B>1 chunk/短尾消费；本页记录原 B1 切片及 v2 历史验收，当前 owner/bridge 已升级 v4；[异尺寸 tail packing](native-heterogeneous-batch.md)
另有真实生产调度对照。
P5-F02 保持当前。本切片替换 opt-in NativeModelOwnerStep 的旧 SplitMix epoch
shuffle，使用固定参考 Apple libc++ 的 MT19937-64 与 DataManager uniform/B1
schedule。默认 TrainingWorker、既有 BoundedDatasetLoader::new_sampler、
SamplerState v1 reader/shuffle/JSON 都保留，不据此关闭完整 sampler 或默认策略。

[Render-floor batch 推导](native-render-batch-policy.md)后续接通相机/seed 分位数与
实际 B；下文 min-renders 拒绝描述保留为原 B1 切片历史边界。

## 原版行为

Pin `9a24f09927944a795e7ba1bd8243a625bf419479`：

- `DataManager.cpp:1198–1215`：非零 config seed 初始化 mt19937_64；构造各
  train shape group 后，IndexGroup::rewind 先 shuffle 一次，再 build 首轮计划。
- `:1347+`：group 为 tuple 的 std::map 顺序，同组保留 train indices 原顺序。
  本切片限定 undistorted/non-fitted/non-warp pinhole，key 简化成 (W,H)。
- `:1875–1991`：每轮再次 shuffle 各组，uniform 每图一次，B1 每图一个 step，
  最后 shuffle 全局 steps。后续 epoch 从上轮已洗牌的 group 和持续 RNG 状态继续；
  不能按 seed XOR epoch 重建，更不能只洗牌一次。
- `:2047–2075`：CPU next_train_step 取 schedule 后同步 materialize；本次 oracle
  不调用 validation fetch，因此没有 validation 抽取插入共享 RNG。
- `TrainerCore.cpp:1361+` 的 `max(1, int(max(N/max(max_batch_per_epoch,1),1)+.5))`
  用于 B1 准入；min_renders_per_refine 的额外推导尚未实现，显式拒绝。
- Apple libc++ shuffle 为从前向后的交换，uniform_int 用低位掩码和 rejection，
  不是模运算或 Rust rand 的 shuffle。标准 MT 输出与 STL 抽取次序分开核对。

离线 [native-uniform-golden](../../tools/native-uniform-golden/README.md)重新编译
exact 原版 DataManager.cpp，调用生产 next_train_step；fixture 含7case、1320个
consumed indices 与1000个原生 RNG 输出，不改写参考算法。

## 实现与事务

IO 的 NativeUniformSchedule 保存 full MT state/cursor/draw count、持续 group
order/offsets/epoch；构造返回一个供既有 loader/trace 使用的 SamplerState epoch
view。它保持源 train order；拒绝重复/空/越界、畸变/warp、未知形状及 seed0。
参考 seed0 使用时钟，此受控 profile 要求显式非零 seed，CLI 默认42保留。

NativeModelOwnerStep 真正消费该 view，shape 分组和多 epoch 都进入训练生产
forward/loss/backward/update；uniform/B1 以外的 view_sampling、batch expansion、
progressive、split 仍明确拒绝，plan/config 采样字段失配提前 IntegrityMismatch。

跨 epoch 先 fallibly 构造候选 MT/group/view；原 owner 不变。issue/load/trace/
update 失败恢复旧 view，丢弃候选；成功 commit 后才替换 MT/group 后态。
普通步不重新洗牌/推进 RNG；成功 cursor 一次推进。epoch/draw overflow 拒绝。
copy/shuffle/rejection 每256操作检查取消；排序前后检查，排序调用内部不可抢占。

Owner step 标签升级 `native-model-owner-step-v2`，bridge 标签升级
`native-owner-session-bridge-v2`，以区别旧诊断采样语义。事件字段形状保留；
旧 synthetic v1 事件仍可呈现。旧 checkpoint reader 不修改。**epoch view 的 v1
JSON 单独不能恢复 native sampler**；完整 native checkpoint 尚未实现，不能借
旧 JSON 填造 MT/group 后态。

## 资源与限制

N 为 train frames；在分配前检查 i32 数量和 checked payload bound `80*N+64`。
该保守上界覆盖构造排序 records、group/offset/view、owner rollback view、跨轮
候选和 loader probe 的同时存活 Vec payload，owner 在现有 model/lifecycle/
trace/score 峰值之外预留；各 reserve fallible 并核对真实 capacity。
实际 retained group/offset/view 可从容量复核，不计入已释放的 records。

不含借用 dataset metadata、inline MT312words/struct、allocator/排序栈/decoder/
驱动私有内存，不是 RSS。旧 loader 独立 sampler 及旧 worker 的预算/顺序未改。

Rust decode 仍有界且按 issue order 交付，**不是默认 DISK 行为复刻**。DISK 的
completion-order/validation RNG、deficit、B>1/remainders、progressive、全会话
RNG 和新进程恢复仍待做。固定 CPU/no-validation profile 通过不代表这些分支通过。

## 验证

- IO原版7case逐 index/epoch精确匹配；1000个标准 MT64 outputs逐字相同，覆盖多次 twist。
- exact/one-byte-short预算、预取消、重复indices、畸变、seed0拒绝；next-epoch
  speculative budget/cancel之后 RNG/draw/view 不变，两次准备产生相同后态。
- 真实 GPU owner21步跨3epoch，各步帧匹配原版7图/seed42序列；在第8和第15步
  注入 submit failure，再重试命中同一预期帧，logical commit只增加一次；GPU current=0。
- owner专项12/12，IO专项2/2和RNG单测1/1；io/train all-target/all-feature clippy通过。
- 独立后验 holdout：未参与实现的 seed123456789/999、非连续倒序 train indices、
  11/67图、多分辨率组，额外434个消费索引与原版 exact CPU 调用全匹配。
- 完整 required-GPU verify 首轮发现3个旧测试：2处隐式seed0构造，1处漏计新
  sampler workspace。显式配置seed42并加入容量项后，原有7项score回滚回归通过；
  没有放宽浮点/离散门槛。最终 required-GPU verify **8/8（202.1 s）**，workspace tests196.7s；
  fixtures101/8formats，docs75features/106files/659links/26errorcodes。
  命令：`SPIRULA_FIXTURES=<worktree>/fixtures SPIRULA_REFERENCE_REPO=<reference>
  SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`。
- 最终 observer 只修正文案与构建根路径保护后重采，capture全部数组与原采逐项相同；
  仅 provenance/manifest刷新，之后 fixtures/docs独立检查通过，生产算术未改。
- 10万帧/3组 metadata压力：payload bound8,000,064B，group/view retained2,400,008B，
  旧/新状态共存4,000,040B；每帧下一epoch恰好出现一次。debug构造116.6ms、下一轮
  13.4ms，仅作该样本调度诊断，不是训练wall-time或release优化结果。
- artifact：`2026-11-05/native-uniform-schedule-20261105T045200`，包含 exact 原版
  源码/对象/observer及命令、fixture、候选代码、初次失败/修复/完整日志、独立
  稀疏holdout和压力结果、manifest。

不修改任何浮点容差，不关闭各向同性轨迹、conditioning严格门、默认量化/
appearance/refinement、GPU常驻、正式多场景PSNR/完整wall-time及UI目标。
