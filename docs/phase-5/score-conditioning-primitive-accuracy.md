# S07.2：离线原语误差契约（primitive-contract-v1）

日期：2026-11-03。基线文档提交 `8d5735b`。  
这是**离线**审查工件，**不是** conditioning 切片、S07.2 或 P5-F02 的完成声明。
当前功能编号与执行任务不变；生产数学与绝对门 `2e-5` **未改**。

实现入口：[`tools/score-conditioning-accuracy/`](../../tools/score-conditioning-accuracy/)。
背景算术审计见 [score-conditioning-arithmetic-audit.md](score-conditioning-arithmetic-audit.md)。

## 证明范围与前提

- 仅覆盖正正规有限标量上的 `power` / `fit` 结果是否落入 WGSL 推导包络，
  或命中 `power==1` 同位 / `power==0 → 1` 精确分支。
- 前提：进入原语前的输入位与离散分支/顺序已另行证明一致；本检查器**不**
  认证分位数 rank、clip 分支或 FTZ 策略。
- 未知策略分歧不能用原语包络“盖过去”。

## 明确排除

次正规 / 零 / 负 / 非有限 / 溢出，以及结果或中间 log/乘积/exp 区间离开正正规
有限域（含 min-normal 平方的跨零包络）→ `UNCLASSIFIED` 或 `REJECT`，**永不**
`PASS`。经验 64ULP / rel1e-4 豁免已被拒绝。

## 与绝对门的关系

CLI 同时报告：

1. 固定 `abs 2e-5` 的 native↔CPU/GPU 计数；
2. 逐原语分类。

原语 `PASS` **不会**抹掉绝对门失败。生产侧 classic 8 / options 33 / boundary 5
等已知失败仍单独保留。

## Holdout

`tools/score-conditioning-accuracy/fixtures/holdout-2560.json`：独立于首轮包络
推导之后采集的 2560 点。**实际 LCG 种子** `0x51eeda12`（=1374607890）；原外部
capture JSON 误标 `raw_capture_reported_seed=1374603794`，作为不可变元数据保留，
**不改点数组**，并以 LCG 重放核对输入位。权威字段为 `power_bits` 与各后端
`*_in_bits`（包络前硬相等）。未用该样本拟合误差常数。

## 下一步门

独立审查冻结本契约与准入域之前，**不**改生产 conditioning 测试。后续才考虑
集成到候选验收；即便冻结，也不等于完成 densify 消费或最终 PSNR/耗时门。
