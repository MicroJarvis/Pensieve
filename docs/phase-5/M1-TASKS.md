# M1 参考基线闭环任务清单

日期：2026-11-14  
目标：建立可重放、可防篡改的参考基线，并冻结逐算子门禁

## 状态概览

- **总体进度**：0/7 完成
- **阻塞点**：M1.5 的 84 个通道差异未归因
- **预计完成**：2 周（2026-11-28）

## 任务详细状态

### ⚠️ M1.5 定位 84 个通道差异 [P0]

**状态**：未完成  
**阻塞**：M1.6、M1.7  
**预计**：3 天

**问题描述**：
- 同 seed (`mt19937(42)`)、同帧序，最终输出仍有 84 个通道不一致
- bilateral grid 约 0.08 差异
- 其他通道差异来源未知

**归因方向**：
- [ ] **随机源**
  - [ ] 初始化 mt19937(42) - 已控制
  - [ ] DataManager mt19937_64 - 默认为 clock seed（未控制）
  - [ ] 背景随机 - 未确认
  - [ ] GPU noise/refinement hash - 未确认
- [ ] **原子归约**
  - [ ] GPU f32 原子加的结果顺序（设备/编译器相关）
  - [ ] 梯度聚合 u32 CAS 的执行顺序
- [ ] **未受控状态**
  - [ ] DISK 完成队列顺序 - 已确认可变
  - [ ] 预取队列状态
  - [ ] 设备调度顺序

**行动**：
```bash
# 1. 补充差异归因章节
vim docs/phase-5/production-stage-oracle.md
# 添加新章节：§ 差异归因

# 2. 重新采集多次运行
cd tools/s00-oracle
./capture_production_stage.sh --seed 42 --repeat 5

# 3. 分析差异分布
python3 analyze_variance.py production-stage-v1/*.bin

# 4. 逐源关闭测试
# - 固定 DataManager seed
# - 确认 GPU hash 来源
# - 测量原子归约差异
```

**验收标准**：
- [ ] 84 个通道都有明确归因（随机源/归约/不可控）
- [ ] 归因结论写入 `production-stage-oracle.md` § 差异归因
- [ ] 不可控来源登记到账本并说明影响
- [ ] M1-AC5 通过

---

### ⚠️ M1.6 冻结数值门禁表 [P0]

**状态**：未开始  
**依赖**：M1.5  
**预计**：2 天

**目标**：用参考重复采集的噪声底，冻结逐算子/通道的 atol/rtol

**行动**：
```bash
# 1. 实现冻结脚本
cat > tools/s00-oracle/freeze_gates.py << 'EOF'
#!/usr/bin/env python3
"""
从重复采集结果计算噪声底，生成数值门禁表
"""
import numpy as np
import json
from pathlib import Path

def compute_noise_floor(runs):
    """计算多次运行的标准差"""
    # runs: list of dict, each contains tensors
    pass

def generate_gates(noise_floor, safety_factor=3.0):
    """生成 atol/rtol 表"""
    pass

if __name__ == "__main__":
    # 读取 S00.5 的多次采集
    # 计算每个算子/通道的噪声底
    # 应用安全系数
    # 输出 JSON
    pass
EOF

chmod +x tools/s00-oracle/freeze_gates.py

# 2. 执行冻结
python3 tools/s00-oracle/freeze_gates.py \
    --input fixtures/oracle/production-stage-v1/ \
    --repeat 3 \
    --safety-factor 3.0 \
    --output fixtures/oracle/numerical-gates-v1.json

# 3. 验证格式
python3 tools/s00-oracle/validate_gates.py \
    fixtures/oracle/numerical-gates-v1.json
```

**格式示例**：
```json
{
  "schema_version": 1,
  "frozen_date": "2026-11-14",
  "safety_factor": 3.0,
  "gates": {
    "forward/projected_means": {
      "atol": 1e-5,
      "rtol": 1e-6,
      "reason": "CPU f64 vs GPU f32 projection"
    },
    "loss/ssim": {
      "atol": 1e-4,
      "rtol": 1e-5,
      "reason": "Pooling order + f32 accumulation"
    },
    "backward/grad_means": {
      "atol": 1e-4,
      "rtol": 1e-4,
      "reason": "Atomic CAS aggregation order"
    }
  }
}
```

**验收标准**：
- [ ] 覆盖全部 S00.5 采集的算子/通道
- [ ] 每条有 atol/rtol 和理由
- [ ] 提交到 `fixtures/oracle/numerical-gates-v1.json`
- [ ] 加入 `fixtures/manifest.json` 并记录 hash
- [ ] M1-AC6 通过

---

### ⚠️ M1.7 Rust 重放 harness [P0]

**状态**：未开始  
**依赖**：M1.6  
**预计**：2 天

**目标**：实现 Rust 端 oracle 重放，在篡改/缺段/换序时失败

**行动**：
```bash
# 1. 创建测试文件
cat > crates/spirula-train/tests/oracle_replay.rs << 'EOF'
//! Oracle replay tests: verify Rust implementation against reference golden
use spirula_train::*;
use std::path::Path;

#[test]
fn test_replay_production_stage_medium() {
    let manifest_path = Path::new("fixtures/oracle/production-stage-v1/manifest.json");
    let gates_path = Path::new("fixtures/oracle/numerical-gates-v1.json");
    
    let result = replay_oracle_production_stage(manifest_path, gates_path);
    
    // Should pass with no divergence
    assert!(result.is_ok());
    assert!(result.unwrap().divergences.is_empty());
}

#[test]
fn test_replay_tampered_manifest() {
    // 篡改 manifest 中的 hash
    // 应该失败
}

#[test]
fn test_replay_missing_tensor() {
    // 缺少一个张量文件
    // 应该失败
}

#[test]
fn test_replay_swapped_tensors() {
    // 交换两个张量的顺序
    // 应该失败并报告首个分歧
}

#[test]
fn test_replay_wrong_identity() {
    // 使用错误的 commit/build identity
    // 应该失败
}
EOF

# 2. 实现重放函数
vim crates/spirula-train/src/oracle_replay.rs

# 3. 运行测试
cargo test --package spirula-train oracle_replay
```

**实现要点**：
- 读取 typed manifest
- 验证身份（commit/build/config hash）
- 逐阶段比较：init → forward → loss → vjp → moments → update
- 使用 M1.6 冻结的门禁
- 报告首个分歧（阶段/张量/索引/预期/实际/diff）

**验收标准**：
- [ ] 正常 medium 配置重放通过
- [ ] 4 类反例（篡改/缺段/换序/错身份）全部失败
- [ ] 失败时报告首个分歧段
- [ ] M1-AC7 通过

---

### ⏸️ M1.1 完整构建凭据 [P1]

**状态**：部分完成  
**当前**：只覆盖初始 CLI/host observer  
**需要**：覆盖 oracle 实际使用的全部 observer/profile

**行动**：
```bash
# 1. 列出实际使用的 observer
grep -r "observer" tools/s00-oracle/*.py

# 2. 为每个 observer 生成构建凭据
./tools/reference-baseline.sh --build-receipt all-observers

# 3. 验证凭据完整性
python3 tools/s00-oracle/validate_build_receipts.py
```

**验收标准**：
- [ ] 每个实际使用的 observer 有构建凭据
- [ ] 凭据包含：源码 hash、CMake 配置、编译器版本、依赖版本
- [ ] M1-AC1 部分通过（构建维度）

---

### ⏸️ M1.2 分支账本扩展 [P1]

**状态**：部分完成  
**当前**：`field-ledger-groups.json` 有 251 字段  
**需要**：每行加入触发条件、Rust owner、里程碑、fixture

**行动**：
```bash
# 1. 扩展账本格式
vim tools/s00-oracle/field_ledger.py
# 添加字段：trigger_condition, rust_owner, milestone, fixture_id

# 2. 补充触发条件
# 每个字段标注：always/quality=high/preset=ultra/explicit_flag

# 3. 补充 Rust owner
# 每个字段标注：spirula-core/spirula-train/spirula-render/...

# 4. 补充里程碑
# 每个字段标注：M1/M2/.../M7/out-of-scope

# 5. 生成测试用例
python3 tools/s00-oracle/generate_branch_tests.py \
    --ledger fixtures/oracle/field-ledger-v1/ledger.json \
    --output crates/spirula-train/tests/branch_coverage.rs
```

**验收标准**：
- [ ] 251 字段全部有完整元数据
- [ ] 默认关闭项有启用正例
- [ ] 拒绝谓词有反例
- [ ] 账本检查纳入 verify
- [ ] M1-AC2 通过

---

### ⏸️ M1.3 健康生产张量（全 quality）[P1]

**状态**：部分完成  
**当前**：只有 medium 的 B1/6 步张量  
**需要**：覆盖 low/high/ultra 四个预设

**行动**：
```bash
# 1. 采集 low 预设
./tools/s00-oracle/capture_production_stage.sh \
    --quality low \
    --output fixtures/oracle/production-stage-low-v1/

# 2. 采集 high 预设
./tools/s00-oracle/capture_production_stage.sh \
    --quality high \
    --output fixtures/oracle/production-stage-high-v1/

# 3. 采集 ultra 预设
./tools/s00-oracle/capture_production_stage.sh \
    --quality ultra \
    --output fixtures/oracle/production-stage-ultra-v1/

# 4. 验证全部 finite
python3 tools/s00-oracle/validate_tensors.py \
    fixtures/oracle/production-stage-*-v1/
```

**验收标准**：
- [ ] low/medium/high/ultra 四个预设都有张量包
- [ ] 正常 f32 张量全部 finite
- [ ] 预期异常按 case 指定（如 dead splat 的 log_scale = -inf）
- [ ] M1-AC3 通过

---

### ⏸️ M1.4 随机源登记 [P1]

**状态**：部分完成  
**当前**：`production-rng-v1.json` 只有 CPU/uniform/B1  
**需要**：登记全部 4 个随机源

**行动**：
```bash
# 1. 列出全部随机源
# - 初始化：mt19937(seed=42) ✓
# - DataManager：mt19937_64(seed from clock) ✗
# - 背景：？
# - GPU refinement：hash-based ？

# 2. 为每个源生成后态 manifest
vim tools/s00-oracle/capture_all_rng_states.sh

# 3. 不可控源登记到账本
# 说明：DataManager 默认 clock seed，影响 batch 顺序
```

**验收标准**：
- [ ] 4 个随机源都有后态或登记为不可控
- [ ] 不可控源说明对配对的影响
- [ ] M1-AC4 通过

---

## M1 验收总门禁

当全部 7 个任务完成后，运行：

```bash
# 1. 完整 verify（带参考）
SPIRULA_REFERENCE_REPO=../spirula-studio \
SPIRULA_REQUIRE_RENDER_GPU=1 \
cargo run -p spirula-xtask -- verify

# 2. Oracle 重放
cargo test --package spirula-train --test oracle_replay -- --nocapture

# 3. 记录 M1 关闭证据
./tools/xtask/record_milestone.sh M1 \
    --verify-log verify-m1-$(date +%Y%m%d).log \
    --replay-log replay-m1-$(date +%Y%m%d).log
```

**M1 关闭标准**：
- [ ] M1-AC1: 源码/构建不符则失败
- [ ] M1-AC2: 251 字段全部有 owner/里程碑
- [ ] M1-AC3: 每个 quality 有严格 typed 张量
- [ ] M1-AC4: 每个随机源有后态或登记
- [ ] M1-AC5: 84 通道都有归因
- [ ] M1-AC6: 冻结阈值表已提交
- [ ] M1-AC7: 4 类反例使重放失败

**关闭后更新**：
- [ ] `p5-f02-milestones.md` § 5 验收记录
- [ ] `DEVELOPMENT-ROADMAP.md` 里程碑状态
- [ ] 开始 M2 任务

---

**每日站会检查项**：
- 昨天完成了什么？
- 今天计划做什么？
- 遇到什么阻塞？

**风险**：
- M1.5 可能发现根本性架构问题（如无法控制 DISK 顺序）
- M1.6 噪声底可能大于预期，导致门禁过松
- M1.7 重放可能发现 Rust 实现与参考根本不同
