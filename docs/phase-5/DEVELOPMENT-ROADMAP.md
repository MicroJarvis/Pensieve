# Spirula 3DGS 训练完成开发路线图

日期：2026-11-14  
目标：完成一次正确的 3DGS 训练  
当前状态：P5-F02 进行中，无里程碑关闭

## 执行摘要

**关键结论**：距离能正确完成一次 3DGS 训练，还需完成 M1-M7 七个里程碑，预计 3-6 个月工作量。

**当前阻塞点**：
1. **M1 参考基线未关闭** - 无法冻结数值门禁
2. **M4 生产路径未切换** - 仍在用临时 SH0/f64 host Adam
3. **P5-F03 refinement 未开始** - 无法增长高斯数量

**关键指标对比**（Truck 数据集，1000 步）：
- Rust 当前：14.742 dB
- 参考目标：16.925 dB
- 高斯数量：Rust 500（固定）vs 参考 606（增长后）

## 1. 里程碑状态总览

| 里程碑 | 范围 | 状态 | 剩余任务数 | 阻塞因素 |
|-------|------|------|-----------|----------|
| **M1** | 参考基线闭环 | 进行中 | 7/7 | 84 通道差异未归因 |
| **M2** | 生效计划与输入 | 进行中 | 6/6 | 依赖 M1 |
| **M3** | 默认调度与采样 | 进行中 | 5/5 | 依赖 M1、M2 |
| **M4** | FP32 闭环与切换 | 进行中 | 5/5 | 依赖 M2、M3 |
| **M5** | 设备常驻 | 进行中 | 3/3 | 依赖 M4 |
| **M6** | appearance/量化 | 未开始 | 4/4 | 依赖 M4、M5 |
| **M7** | 可选分支闭账 | 未开始 | 7/7 | 依赖 M1-M6 |

## 2. 关键路径分析

### 2.1 必须立即完成（1-2 周）

**M1.5：定位 84 个通道差异**  
**优先级：P0（阻塞所有后续数值验证）**

问题：同 seed、同帧序下，最终输出仍有 84 个通道不一致（包含 bilateral grid ~0.08 差异）

归因方向：
- [ ] 随机源：初始化 mt19937、DataManager mt19937_64、背景、GPU noise/refinement hash
- [ ] 原子归约：GPU f32 原子加在不同编译器/设备下的结果顺序
- [ ] 未受控状态：DISK 完成顺序、预取队列状态

**行动**：补充 [production-stage-oracle.md](production-stage-oracle.md) § "差异归因"章节

---

**M1.6：冻结数值门禁表**  
**优先级：P0（M1 出口条件）**

要求：
- [ ] 用参考重复采集（≥2 次）建立噪声底
- [ ] 逐算子/通道给出 atol/rtol 和理由
- [ ] 提交为 `fixtures/oracle/numerical-gates-v1.json`
- [ ] 加入 verify 自动检查，篡改时失败

**行动**：创建 `tools/s00-oracle/freeze_gates.py`

---

**M1.7：Rust 重放 harness**  
**优先级：P0（M1 出口条件）**

要求：
- [ ] 读取 typed manifest
- [ ] 逐阶段比较（forward/loss/map/VJP/moments/update）
- [ ] 篡改/缺段/换序/错身份四类反例必须失败
- [ ] 报告首个分歧段

**行动**：实现 `crates/spirula-train/tests/oracle_replay.rs`

### 2.2 M1 其他任务（并行进行）

**M1.1：完整构建凭据**
- 当前：只覆盖初始 CLI/host observer
- 需要：覆盖 oracle 实际使用的全部 observer/profile

**M1.2：分支账本**
- 当前：`tools/s00-oracle/field-ledger-groups.json` 已有 251 字段
- 需要：每行加入触发条件、Rust owner、里程碑和 fixture

**M1.3：健康生产张量**
- 当前：`fixtures/oracle/production-stage-v1/` 已有 B1/6 步张量
- 需要：覆盖 low/medium/high/ultra 四个预设

**M1.4：随机源控制**
- 当前：`fixtures/oracle/production-rng-v1.json` 已有受限 CPU/uniform/B1 后态
- 需要：登记全部 4 个随机源（mt19937, mt19937_64, 背景, GPU hash）

### 2.3 M2-M6 关键缺口（M1 关闭后）

**M2：生效计划与输入**
- **M2.1**：移除 `host_test` 替代值，改用真实 context 能力
- **M2.5**：切换到参考初始化（替换统一 -1 scale/logit）
- **M2.6**：实现默认初始化来源（seed cloud 或随机点）

**M3：调度与采样**
- **M3.1**：完整 StepSchedule（divisor/cap、loss warmup、eval/save/refine/noise）
- **M3.5**：sampler 状态完整表示（供 P5-F05 持久化）

**M4：FP32 闭环（最关键）**
- **M4.1**：SH1-4 active schedule、viewdir→mean VJP
- **M4.2**：默认 loss（L1 + 0.2 SSIM）对照 M1 golden
- **M4.3**：评分图 conditioning（供 P5-F03 使用）
- **M4.4**：默认更新（分组 LR、Riemannian quaternion）
- **M4.5**：**切换默认 TrainingWorker** ← 这是里程碑！

**M5：设备常驻**
- **M5.1**：forward→loss→VJP→optimizer 共享 buffer
- **M5.2**：原地更新失败契约
- **M5.3**：每步传输计数进入报告

**M6：appearance/量化**
- **M6.1**：bilateral grid/PPISP（production-stage-v1 已确认启用）
- **M6.2**：默认 quantization_level 编码
- **M6.3**：默认执行变体（fused 或 split）
- **M6.4**：appearance beta 子批次转换

## 3. 分支开发策略

### 3.1 当前 worktree 策略

每个里程碑使用独立 Git worktree：

```bash
# M1 基线
git worktree add ../spirula-m1-baseline -b feature/m1-baseline

# M4 FP32 闭环
git worktree add ../spirula-m4-fp32-loop -b feature/m4-fp32-loop
```

**合并顺序**：M1 → M2 → M3 → M4 → M5 → M6 → M7

### 3.2 P5-F03 refinement 暂停策略

已合入的 seam 保留：
- S12.1: `native_refinement_score.rs` - 评分累积与 dead 判定
- S13.1: `native_relocation_plan.rs` - dead destination 与 weighted donor
- S13.2: `native_state_migration.rs` - moments/step 清零
- S13.2: `native_model_split.rs` - 长轴 donor 参数迁移

**在 M4 关闭前暂停新 seam**，原因：
- refinement 必须消费 M4 的真实评分图和状态布局
- 提前实现会在布局变化时返工

## 4. 执行时间表（预估）

| 周数 | 里程碑 | 关键交付 |
|------|--------|----------|
| 1-2 | M1 | 冻结数值门禁，oracle 重放通过 |
| 3-4 | M2 | 真实初始化，原尺寸 Truck 准入 |
| 5-6 | M3 | 完整调度，sampler 状态可持久化 |
| 7-9 | M4 | **FP32 闭环，切换默认 worker** |
| 10-11 | M5 | 设备常驻，无每步 host 往返 |
| 12-13 | M6 | appearance/量化，默认路径对齐 |
| 14-16 | M7 | 可选分支闭账，P5-F02 完成 |

**关键检查点**：
- 第 2 周末：M1 必须关闭，否则重新评估 oracle 采集
- 第 9 周末：M4 必须关闭，否则重新评估架构方案
- 第 16 周末：P5-F02 必须完成，否则 P5-F03 无法开始

## 5. 后续阶段概览（M7 之后）

### 5.1 P5-F03：refinement（S12-S15）

预计 4-6 周：
- S12：评分与 dead 判定（消费 M4 评分图）
- S13：revised 决策与全状态迁移
- S14：MCMC/noise/ROI
- S15：原子提交与增长压力测试

**出口**：Rust 高斯数量能增长到参考水平（如 Truck 606）

### 5.2 P5-F04-F06：evaluation/恢复/CLI/UI（S16-S22）

预计 6-8 周：
- S16：held-out PSNR/SSIM 评估
- S18-S19：全状态 checkpoint 与新进程恢复
- S21：共享 CLI（修复 help/capabilities）
- S22：Slint 模型视口（真实 3D 高斯展示）

**出口**：CLI train → eval → save → 新进程 resume 完整闭环

### 5.3 P5-F07：正式质量与耗时（S25-S26）

预计 2-4 周：
- S25：Truck/bicycle/room 三场景 PSNR ≥ 参考
- S26：同工作量耗时 ≤ 参考

**硬目标**：
- 每场景逐对 PSNR 差 ≥ 0
- 均值 T_Rust / T_Spirula ≤ 1

## 6. 风险与缓解

| 风险 | 影响 | 概率 | 缓解措施 |
|------|------|------|----------|
| 84 通道差异无法归因 | M1 无法关闭 | 中 | 保留差异账本，放宽部分通道门禁 |
| DISK 完成顺序不可控 | 无法同 seed 对照 | 高 | 接受有序预取为显式增强 |
| 真实设备 OOM | 原尺寸 Truck 不可训练 | 中 | 流式/分批方案，先缩图诊断 |
| appearance 数值差异大 | M6 无法对齐 | 低 | bilateral grid 已有 0.08 容差 |
| 质量达标但速度慢 | S26 不通过 | 中 | 逐阶段 profile，优化常驻路径 |

## 7. 下一步行动（本周）

### 7.1 立即开始（今天）

```bash
# 1. 创建 M1 工作分支
cd /Users/tfjiang/Projects/rust-spirula
git worktree add ../spirula-m1-baseline -b feature/m1-baseline
cd ../spirula-m1-baseline

# 2. 补充差异归因
vim docs/phase-5/production-stage-oracle.md
# 添加 § "差异归因" 章节

# 3. 实现冻结门禁脚本
touch tools/s00-oracle/freeze_gates.py
chmod +x tools/s00-oracle/freeze_gates.py
```

### 7.2 本周任务清单

- [ ] **M1.5**：完成 84 通道差异归因（3 天）
- [ ] **M1.6**：冻结数值门禁表并提交 fixture（2 天）
- [ ] **M1.7**：实现 Rust oracle 重放 harness（2 天）
- [ ] **M1 验收**：运行完整 verify，记录 M1 关闭证据（1 天）

### 7.3 下周任务清单

- [ ] **M2.1**：移除 `host_test`，改用真实能力快照（2 天）
- [ ] **M2.5**：接入参考初始化（3 天）
- [ ] **M2 验收**：初始模型与 M1 golden 对照（1 天）

## 8. 成功标准

### 8.1 M1 关闭标准

- [ ] M1-AC1: 源码/构建不符则 verify 失败（4 类反例）
- [ ] M1-AC2: 251 字段全部有 owner/里程碑，账本无待核验行
- [ ] M1-AC3: 每个 quality 有严格 typed 张量，f32 全部 finite
- [ ] M1-AC4: 每个随机源有后态或登记为不可控
- [ ] M1-AC5: 84 通道都有归因结论
- [ ] M1-AC6: 冻结阈值表提交，变更需单独审查
- [ ] M1-AC7: 篡改/缺段/换序/错身份使重放失败

### 8.2 P5-F02 完成标准（M7 关闭）

- [ ] S00-S11 全部子任务验收通过
- [ ] 账本中每个可达分支有实现 + golden
- [ ] 参考拒绝项有同类拒绝证据
- [ ] required-GPU 完整 verify 8/8 通过
- [ ] 同步更新 project-plan.md、phase README、能力矩阵、根 README

### 8.3 最终目标（P5-F07）

**能正确完成一次 3DGS 训练**：
- [ ] 加载 COLMAP 数据集
- [ ] 初始化高斯
- [ ] 训练 30,000 步（默认配置）
- [ ] refinement 增长高斯数量
- [ ] held-out PSNR ≥ 参考
- [ ] 训练耗时 ≤ 参考
- [ ] 保存 checkpoint
- [ ] 新进程恢复并继续训练
- [ ] Slint UI 展示训练中的 3D 高斯模型

---

**维护说明**：本文档每周五更新，记录里程碑进展和风险变化。
