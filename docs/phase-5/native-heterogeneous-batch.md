# S04.2/S04.3：原生异尺寸 uniform split-batch

P5-F02 保持当前。本切片让已有 native owner 实际消费固定参考的
多尺寸 group / full chunks / remainder packing / shuffled steps，并保持每步一次
FP32 lifecycle 更新、完整来源 ID、失败后同序重试及有界资源。默认历史 worker、
DISK completion-order、deficit、warp、appearance、quantization 和设备常驻不在本切片中切换。

## 参考与验收条件

固定参考 `9a24f09927944a795e7ba1bd8243a625bf419479`：
`DataManager.cpp:1875–1991` 先 shuffle 各尺寸组；同组完整 B 张片段直接成步；
非 warp 的尾片段按长度降序（Apple libc++ 非 arithmetic sort）排序，以 first-fit
装入不超过 B 张的 bin；每个 bin 中片段和片段内图序保留；所有 full/bin steps
最后共同 shuffle。各 epoch 使用持续 MT64 和已洗牌 group 后态。
同长度片段没有 group-ID tie-break，不能自行改成稳定排序。

既有 [异尺寸算子 golden](native-split-batch.md)固定 EngineTrainStep 的梯度 sum、
normalized radii max、实际图数 1/B、一次年龄递增及 optimizer 后态。
此处接通真实 IO schedule 与 native owner 消费：

- 新离线 observer 调用未经改写的 CPU DataManager，无 validation draw；多 epoch
  的有序 sub-batch/完整图 ID 与 Rust 精确一致，包括 24/128 sort 边界和同长 tails。
- 既有 B1/同尺寸 B>1 序列不变；新旧 sampler 的 epoch view 均不冒充完整 native resume。
- 每图使用实际尺寸的 forward/loss/VJP；loss 有效尺度按各图尺寸解析；一批只提交一次。
- score 保留最终图 map 及完整 ID；预算预留最大图，不假定首图最大。
- 第二尺寸的 load/loss/update 失败及跨 epoch 重试不改变已提交模型/moments/年龄/
  sampler/RNG/旧 score；CPU/真实 GPU、精确预算边界与压力释放均有证明。

## 实现与预算

IO 保留 B1 和同尺寸 B>1 的既有快路径；多尺寸分支复用同一 group/RNG owner，
用 flat linked fragments、step 数组与 step permutation 表示装箱，没有每个
sub-batch 一个独立 Vec 的分配。所有 reserve fallible 并核对实际 capacity；
FFD 扫描和拷贝每 256 项、排序扫描/移动每 256 操作检查取消。排序的 ninther、
equal-left/right partition、incomplete insertion 和 heap fallback 按捕获的 libc++
非 arithmetic profile 保留；不把 Rust 的等长不稳定排序顺序当作参考顺序。
该 private 模块保留 LLVM 归属和完整 license，没有新增公开通用排序 API。

B1 payload 界限仍为 `80*N+64`；B>1 workspace 改为 `224*N+256`，覆盖旧/候选
persistent group、offsets、step ends、epoch view/rollback、piece/step/remainder/
bin/permutation 和 flatten/output 同时存活的 owned payload（每数组最多 N 项）。
64-bit 上 Piece 32 B、Step 24 B、remainder 16 B；主要临时数组界限 120N，
加旧/候选及 epoch views 后仍在上述界限内。inline MT、Vec headers、allocator/
排序栈/driver/decoder 私有内存不计作 payload，不是 RSS 保证。绑定和下一 epoch
都在分配前检查此界限；这是 v4 native owner 运行时准入，不改历史 TrainPlan 的
SH0 估算式或任何 checkpoint 字节。

train 继续逐图使用实际尺寸 forward/loss/backward，f32 sum/max 和一次最终
optimizer 沿用已验收实现。score fold 的 map 预留取整个 train split 的最大
像素数，带分段取消检查；旧已发布 map 继续另计 retained bytes。成功前的任何
失败都丢弃 batch/候选 epoch，保留旧 model/lifecycle/sampler/score。
owner / application bridge 标签为 `native-model-owner-step-v4` /
`native-owner-session-bridge-v4`，事件布局不变；现有 NativeOwnerBridgeRequest
即可提交本 profile，无新增入口或 UI 状态机。CLI 便利诊断配置仍为 B1。

## 数值、失败与采集证据

[离线 observer](../../tools/native-heterogeneous-schedule-golden/README.md)两次
独立 fresh-source/object/binary capture 的全部数组一致：21 组、三 epoch 共
**4,149 steps / 13,860 IDs**；80 组排序及 forced heap fallback 全部精确匹配。
源 pin/树、compiler、libc++ sort/heap/shuffle headers、compile/link argv、库和
binary hashes 保留；重用 portable archive 及每个 member 都对照旧 provenance
的 SHA-256，原 DataManager object 被新鲜编译 object 替换。来源仍继承归档
backend 对象的更广编译假设，不独立关闭 S00 全来源门禁。

- IO 保留原 B1/同尺寸序列；新多尺寸逐 step 次序、短尾和 epoch/RNG 事务对照。
  精确预算成功、少 1 B 拒绝；下一 epoch 的取消/预算失败不推进 live RNG。
  排序在第 513 个操作发起 test-only cancel，第 768 个检查返回，确认排序已进行
  且响应不超过 256 操作；没有基于墙钟调度的测试假设。
- CPU owner：同初态、同多尺寸批次、三 epoch，score-none/max/sum/avg 的 loss、
  模型、Adam/lifecycle、sampler 精确相同。评分不改写训练更新。
- Metal owner：同四种模式共 **36 次提交 / 24 个异尺寸 step**，源 IDs 与原版一致，
  每步年龄及 committed cursor 只前进一次。测试图将同一 width group 的 height
  设为 6/8/12/16：group key 顺序/成员数不变，同时实际消费两个尺寸轴。
  每次成功或 settle 后 GPU current=0，tracked peak **49,408 B**。
- 对 24 个异尺寸 step 的第二 shape 片段逐一注入 submit/OOM/timeout/cancel，
  共 **96 次失败**；第一 shape 已完成 VJP，仍保留模型/moments/采样/旧发布。
  另覆盖已提交一步后第二尺寸文件损坏，以及全部视图 adjoints 完成后最终
  update 的四种故障；恢复文件/settle 后同一批次重试，旧状态不混入新提交。
- default L1+.2 BT 的实际尺寸自动层数覆盖 1/2 两种；CPU/GPU 同初态首步
  scalar 绝对 `2e-5` 门内，再运行真实第二步。未改既有原版梯度/更新数值门槛；
  原版异尺寸算子 golden 继续覆盖 summed gradients/radii/moments/年龄和更新。
- 20,000 帧 / 129 groups / B64：payload 界限 **4,480,256 B**，旧/新 owner +
  两个 epoch views retained **806,216 B**；每 epoch 每帧恰好一次。debug 冷构造
  约 **26.7 ms**、下一轮 **2.1 ms**，仅为该 metadata 样本，不代表训练 wall time。
- application 真实 GPU 三 epoch：每个 StepCommitted 的完整来源等于原版，
  Finished 仅一次，未产生部分批次进度。

2026-11-07 / macOS / Apple M5 Max / Metal，固定参考 checkout，命令：

```sh
SPIRULA_FIXTURES=<worktree>/fixtures SPIRULA_REFERENCE_REPO=<pinned-checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

最终候选 **8/8 通过（306.7 秒）**，workspace tests **301.9 秒**；111 fixtures /
8 formats，文档补记后独立检查 **75 features / 110 docs / 710 links / 26 error codes**。
首轮 **8/8（380.4 秒）**后，自查将 permutation 构造也改为每 256 项检查取消，
再运行上述完整门禁；数值和离散顺序未变。focused owner **4/4**、bridge
**10/10**、IO schedule **6/6**、sort **2/2**。P5-F02 及完整策略保持未完成。

外置证据归档：`native-heterogeneous-batch-20261107T003404`，manifest SHA-256
`643558957c894122838c901fff121d7198ec697198cdec61048cd8449c4a9ecb`；共 13,019 个文件 /
226,017,116 B，逐项 SHA-256 与长度校验通过。归档中的候选契约
快照先于本段归档指针补记；生产/测试/observer 源与最终 verify 候选一致。
