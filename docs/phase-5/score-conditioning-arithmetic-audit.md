# S07.2：评分图算术差异的独立审计

日期：2026-11-03。参考固定为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
这是未合并 conditioning 候选的诊断记录，**不是该切片、S07.2 或 P5-F02 的完成声明**。
当前功能、75 个功能编号及 52 个执行任务均保持不变。

## 已确认的原因和边界

原版 Vulkan `densify.slang:1346–1355` 在 clip、inverse median 后执行 fit 除法，
或 `pow(max(v,0),power)`。本机 MoltenVK 生成的 MSL 使用 `powr`；wgpu 30.0.1
的 Naga MSL writer 将 WGSL `pow` 映射为 `pow`。两条后端链的浮点结果存在差异。

独立 observer 调用未改动的原版 API，并将运行时 SPIR-V 摘要与固定构建核对。
Rust 外部探针保存候选 shader/host 快照，直接读回 WGSL 统计区；没有用 CPU
统计结果替换 GPU 执行，也没有修改 registry、参考源码或产品运行时。

| 检查 | 独立结果 | 可得出的结论 |
|---|---|---|
| CPU selected / inverse | 2,880 项位模式比较全一致 | 当前样本的 CPU 统计实现符合参考 |
| GPU selected | 1,440 项位模式比较全一致 | 当前样本未发现总体、排除最大值、rank 或 radix 分歧 |
| GPU inverse | 1,440 项中 20 项相差 1 ULP | integer selection 一致不代表后续除法位模式一致 |
| 绝对门超限的输出位置 | 12,511 个位置，15 种不同标量组合 | 重复像素不能当成 12,511 种独立原因 |
| 上述位置进入 power / fit 前的输入 | 原版 / GPU 位模式全部一致 | 已观察的超限定位到后续算术，而非分位数或处理顺序 |
| 原版两阶段 normalize→fit 与原版单次完整调用 | 两个实际反例全部输出一致 | 当前 fit 反例可用单独除法调用继续调查 |

例如 `x=22.5, power=2`，原版为 `506.2500305175781`（`0x43fd2001`），
CPU host 为 `506.25`，WGSL 为 `506.2497863769531`（`0x43fd1ff9`）。原版本身
也没有得到数学平方的精确 f32 值。把 WGSL 改成 `exp2(power*log2(x))` 没有改善
该样本；将 fit 常量改为运行时参数或显式 reciprocal，也没有统一消除差异。
这些临时探针没有作为生产修复合入。

原有逐图绝对门 `2e-5` 的失败仍保留：GPU initial 8、options 33、boundary 5；
CPU boundary 5。不能将这些项归为“64 ULP 内”或“相对误差小于 1e-4”后计为
通过；不能在名为 parity 的测试中丢弃失败计数。固定回归应继续明确报告。

## 后端算术规范可解释什么

[WGSL 浮点精度规范](https://www.w3.org/TR/WGSL/#floating-point-accuracy)分别规定：

- `pow(x,y)` 精度继承 `exp2(y*log2(x))` 的求值。
- f32 `log2` 在 `[0.5,2]` 内绝对误差至多 `2^-21`，其它正输入为 3 ULP。
- f32 `exp2(z)` 为 `(3+2*abs(z))` ULP。
- 分母绝对值在 `[2^-126,2^126]` 内的 f32 除法为 2.5 ULP。
- “correctly rounded”允许相邻可表示值的向上或向下舍入；WGSL 不固定舍入模式。

因此一个对所有幅值统一使用的小绝对门，不能从这些规范直接推出。
但“符合 WGSL 的算术精度”也不能推出“原版训练轨迹等价”，更不能代替最终
held-out PSNR、训练耗时或离散 refinement 决策的对照。

外部 100 位 Decimal 诊断按照输入逐项传播上述算术界限，未使用观测误差拟合
常数。15 种标量组合的原版和候选输出均落在计算区间内。这只是有限正常值域
的解释性诊断：Decimal 超越函数不是形式化实数区间库，尚未建立可用于完成
门禁的独立、保守、有界且可移植实现。FTZ、零、非有限输出、极端分母和
分支选择必须各自验证，不能获得一项全局浮点豁免。

## 下一步的明确实现与审查顺序

1. 保留固定绝对门和失败原始数据；先修复所有预算、shape、取消、事务和
   干净 recapture 问题。这些是实现错误，不能归入后端浮点差异。
2. 若提出专门的算术契约，先记录版本、适用表达式/输入域、逐项误差推导、
   超出适用域时的拒绝/未认证语义。整数总体、rank、选择值、处理顺序和
   分支保持精确比较；不修改原有其它算子门禁。
3. 在该候选契约冻结后采集新的独立原版样本，比较 CPU、原版及 GPU，另外
   用错误输入/顺序/选择值/原语的 mutant 确认会失败。不能在同一批失败上
   调整阈值直到变绿。所有已知绝对门差异继续单独报告。
4. 同一原生 owner 中验证 processed score 的实际 raster/refinement 消费。
   当前候选只发布 raw / processed 两图，尚不等于原版 `accum_weight_map`
   已进入 backward，也不证明离散增长/选择一致。
5. 若输入域、原语误差或离散决策门仍不通过，保留进行中。最终同数据集
   PSNR 不低于原版、完整训练墙钟时间不长于原版的目标不变。

## 新采集、取消回归和压力证据

新版离线采集工具已在全新外部目录构建固定源码，再次采集 options 288、
classic 288、boundary 48 和 isolated power 6 组。所有 capture 与原来的
数组逐项一致；boundary 包含 960 次分位数、384 次 conditioning 调用。
1,837 个归档源码文件核验通过，13 份运行时 SPIR-V 与构建模块匹配，并记录
13 份实际 MSL。首次工具错误地只生成 24 个简化边界样本，独立审查已补回
完整样本，失败和修复记录均保留。

在误差推导固定后，另采集 2,560 个新标量：2,048 个正输入 power 与 512 个
fit。没有以此调整生产数学或误差常数。原版、CPU、GPU 均落在前述诊断区间；
但原有绝对门依然有 CPU 135、GPU 466 个输出位置超限，GPU / 原版 power
最大相差 76 ULP。因此按已见样本设置 64 ULP 豁免也不能推广到新输入。
这批诊断仍不是原版轨迹等价或可合并的数值门禁。

CPU 最终提交已在候选中改为保留旧前缀的交换与失败回滚，原取消反例现在
改写元素数为 0。逐一触发各个可观察回调位置的回归通过；另外修复了 nth
selection 大于 pivot 时只移动右边界，导致取消计数停止推进的问题。
CPU 局部测试 13/13，实际 GPU focused 12/12（严格数值测试另列 2 个 ignored），
owner raw / processed OOM 回滚 1/1。显式运行严格数值测试时 **2/2 仍失败**，
不能把 focused 的绿色结果称为该切片验收。

实际 Metal 冷 pipeline 压力：640×480 power-only GPU accounted peak
3,688,712 B；normalize+clip+fit 为 6,148,160 B；B3×8193 两次分位数为
303,340 B。各样本均未超过各自预检值，返回后 current=0；CPU/GPU 最大差
分别为 `5.96e-8`、0、`2.38e-7`。一次冷执行约 63.8 / 80.4 / 45.7 ms，
包含构建 pipeline 和读回，不能当成常驻训练性能或正式墙钟基准。

这些追加证据归档于
`2026-11-03/score-conditioning-clean-proof-20261103T163412`：
3,137 文件、1,143,379,326 B，manifest SHA-256：
`3cb3a4479a90ff99b6617b2c71741083128b6bb2597017d66bd0546cec6111ef`。
包含干净参考源码/构建/库、完整 recapture、独立新样本、取消失败与修复、
压力、严格失败和下面文档验证的原始日志。候选实现仍未合并。

## 不可变证据与复现范围

证据包 ID：`2026-11-03/score-conditioning-arithmetic-audit-20261103T161758`。
68 文件，242,378,227 B；manifest SHA-256：
`79ee9a68f82ae5905176d9d6cf86755ccb9b39ae5e249fc9f2022d2adacfb34b`。

包含原版 fit / 分阶段 observer、编译链接与运行时 shader 摘要、候选统计区
快照和外部 Rust 探针、逐项失败/证书诊断、WGSL 规范抓取及摘要。引用的
边界/options/pow 父证据包随 scope 元数据记录。外部探针保留当时路径作为
历史 provenance，不能冒充干净 checkout 的产品采集入口。

同包也保留资源和取消反例。预算三个反例与 shape 三个反例已在独立复测中
全部分配前拒绝；取消发生在 CPU 最终拷贝时曾导致 3,840/4,096 元素已修改，
候选需要带回滚的提交边界。以上均为未合并 worktree 观察。

本审计只改文档。2026-11-03 在 Apple M5 Max / Metal、aarch64-apple-darwin
运行 `SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`，
参考及 fixture 指向本次验证的固定 checkout：**8/8，370.4 s**；workspace tests
339.4 s，fixtures 97 / 8 formats，docs 75 features / 99 files / 615 links /
26 error codes。reference baseline、policy、fmt、check、test、clippy、diff
均通过。该门禁覆盖主线代码和本审计文档，**不包含未合并 conditioning 的
实现验收**，也不会关闭其绝对数值差异。

## 离线原语契约候选（后续）

独立 worktree 中的离线检查器与 holdout 见
[score-conditioning-primitive-accuracy.md](score-conditioning-primitive-accuracy.md)
与 `tools/score-conditioning-accuracy/`。它报告原语包络分类，同时保留绝对门
证据；在独立审查冻结前不改生产测试。

## 2026-11-19 M4.3 生产 CPU 路径复查

当前训练用 `native_owner_refinement.rs` 的 `condition_map` 生成 raster 消费的评分图。
固定原版 Vulkan `quantile.slang:39–46` 以整数位选择正有限元素，包含次正规数。
`quantile.slang:159–184,210–214` 的半最大值与倒数，以及 `densify.slang:1342–1355`
的裁剪比较和归一化，使用浮点运算。历史 Metal 捕获显示这些运算将次正规操作数
视为零（FTZ）。裁剪比较相等时仍存回原像素位。例如，只有一个 `0x00000002`
像素的行，clip-only 输出为 `0x00000002`，加 median normalize 后为 NaN，
再应用 `power=2` 的非负下限和幂运算后为 `+0`。

生产 CPU 路径现在以整数位筛选 quantile 总体，并在相应浮点操作处实现 FTZ。
两条定向回归都在改动前失败，改动后与四条现有 conditioning 测试一同通过。
以归档 Git 对象 `5c70010` 中的 `fixtures/train-optim/native-score-conditioning-boundary.json`
复核 384 次调用、3,981,888 个输出位置。非有限分类或无穷符号不符为 0，
`power=1` 有限结果位差为 0，有限结果逐位置 `2e-5` 超限仍有 19,779 项。
其中包含本审计记录的 `22.5^2` 反例在重复像素处的超限。
这些结果由小型 CPU 测试程序从当前 Rust 源码提取并使用已有的依赖产物取得。

当前生产 `powf` 在同一个独立 holdout 的 1,536 个正指数样本中仍有 114 项超限，
其中默认 `power=2` 为 11/128。显式严格测试如下，当前预期失败。

```sh
CARGO_BUILD_JOBS=1 cargo test -p spirula-train --lib \
  configured_refinement_power_holdout_strict_abs_2e5 -- --ignored
```

M4-AC3 仍待验收。剩余差异包含进入 power 前输入位相同的正常数样本。
固定源码的 `pow` 表达式与已有捕获不足以确定可移植的 CPU 实现来重现
MoltenVK/Metal `powr` 的舍入结果。此轮复核覆盖生产 CPU 的无 fit 分支。
