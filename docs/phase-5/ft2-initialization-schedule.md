# FT2：参考初始化与默认步调度

日期：2026-11-17。FT1 验收后的独立 worktree，继承其未提交代码快照；
FT1 原 worktree 与主 checkout 保留不动。本切片默认路径的实现与验收已完成，尚未提交/合入，
P5-F02 保持唯一全局当前。范围见[第一里程碑](first-training-milestone.md)。

## 参考行为与范围

参考 pin `9a24f09927944a795e7ba1bd8243a625bf419479`。复用 FT0 已编译、
运行的原生程序与已冻结初始化/优化器/采样 golden，不修改参考源码或新增
Python 评测工具。以下是实现前核对的实际源码行为：

| 来源 | 约束 |
|---|---|
| `TrainerCore.cpp:230` `seed_splats` | 初始化 RNG 固定 42；与 DataManager 的采样 seed 分离。超 cap 洗牌后截断；不足 floor 时 modulo 重复并抖动；KNN 只用 distinct 点；保留 WXYZ、SH/SB 行宽及正零 padding |
| `TrainerCore.cpp:1361` | `B=max(1,int(max(N/max(max_batch_per_epoch,1),1)+0.5))`，另有 min-renders floor。已有 native batch policy/sampler/owner 消费该值，不再创建第二套采样器 |
| `TrainerCore.cpp:555` `build_step_config` | LR 时间域为 `max_steps.value_or(num_iterations)`；运行长度及正则衰减时间域为 `num_iterations`；保留既有 `scheduled_lr` 的指数/零值/warmup 行为 |
| `TrainerCore.cpp:1617` | `active_sh=min(stored_sh,step/max(sh_degree_warmup_every,1))`；logical step 从 0 起，不能按提交后的 step 提前暖启动 |
| `EngineConfig.h:287` `densify_grows_at` | `refine_every>0 && step>refine_start_iter && step%refine_every==0 && step<max(refine_stop_iter,num_iterations-refine_stop_num_iter)`；start 严格大于、stop 严格小于 |
| `EngineDensify.cpp:205`、`:608` | ongoing 使用相同 stop 边界。noise 仅要求初末 LR 同时正，与 refine cadence/start/stop 无关；进度 `(step+0.5)/num_iterations`，revised 使用比例 1，其它使用 train-frame scale |
| `EngineDensify.cpp:128` | max-weight 跟踪在 revised、dead criterion 非 opacity、refine_every>0 且 ongoing 时开启；不等待首个 refinement 触发 |
| `TrainerCore.cpp:1436`、`ResolutionSchedule.h` | budget 仅在 `progressive_resolution && progressive_splat_budget` 时解析、绑定 epoch 并生效；默认 resolution=false、budget=true，budget 文本不解析，仍使用完整配置 cap 和实际预分配容量 |

本次接通默认策略所需的调度事实，复用已有初始化、LR/SH 和 batch policy，
补齐实际 owner 初始化与原版 tensor 的比较。Formal 入口继续拒绝尚无消费方
的 active growth/noise、appearance、量化、保存。active progressive resolution
属于非默认分支，缺少重采样/epoch 切换 consumer 时仍在分配前明确拒绝；
不得把默认的 inactive budget flag 当作已执行渐进分辨率，也不得借此减少
默认预分配或掩盖超限。

## 验收条件

- 实际 `NativeModelOwnerStep` 初始化的全部参数、颜色行、padding 和布局与
  既有 C++ golden 比较，使用原有 `2e-6` 门限；不以另一份 Rust 输出作 expected。
- 正式入口保留默认 inactive `progressive_splat_budget=true`，不改写配置；
  原 false-flag 配方、schema、canonical 字节、digest 与诊断入口继续可用。
- 共享调度进入实际 owner 的 update/commit 路径，验证 start/cadence/stop、
  noise、SH、LR horizon 与取消/失败重试；只在提交成功后推进 logical step。
- `max_batch_per_epoch` 复用原 batch policy 和 uniform/split-batch 证据；
  FT1 的主机/设备各 512 MiB 受管 typed payload 预算与排除项保持不变。
- 原尺寸 Truck 使用默认 inactive budget flag 完成真实 GPU 短程训练；
  固定参考、要求真实 GPU 和 Truck 的完整 `xtask verify` 通过后才完成 FT2。

## 实现与验证

Cursor 分两项并行实现调度与初始化/CLI 回归，独立审查修正交付：

- `native_training_schedule.rs` 组合已有 `NativeStepSchedule`，不复制 LR/SH/
  正则公式；同时解析 refinement ongoing/grows、weight tracking、缩放后的
  MCMC noise 与默认完整 growth cap。纯 resolver 的运行长度必须与有效配置
  一致，LR horizon 仍独立。所有新增计算无动态分配。
- Owner 的 forward 使用实际模型/lifecycle 查询下一步调度，update 继续经
  原有 scalar/lifecycle/split admission 后组合调度。没有额外的持久化调度
  缓存；失败重试查询同一个 committed logical step，不引入新内存账目。
  实际 owner 的 growth cap 还与模型真实 allocation 取最小值，覆盖
  `preallocate_splat_tensors=false`，不能把配置 cap 当作已分配容量。
- progressive admission 接受 inactive 默认 flag，并保留原配置和完整
  preallocation；formal 仍拒绝 active noise/refinement 等缺失 consumer。
- 新 owner 初始化测试遍历既有 20 组原版 seed 数据：17 组有效模型核对
  全部初始 tensor、count/capacity 及正零 padding；原版 empty 在 owner 层
  以 `InvalidArgument/points` 拒绝；两个 SH4 组仍由现有 TrainPlan 的
  `ValueOutOfRange/sh_degree` 拒绝，不扩展 SH3 之外的计划能力。
  Loader 使用 seed17，以区别原版初始化固定 seed42。

### 原版 refinement 边界核验

首次定向测试暴露了两个错误的预期：cadence=100 时 start500 之后的501
仍不触发；尾部大于短跑长度时，负 tail 差值仍与显式 stop 取最大值，不能
简单判为减法溢出。生产公式没有为测试放宽。

为核对这些具体差异，编译一个仅直接调用固定参考
`EngineConfig.h::densify_grows_at/densify_cap_at` 的临时只读调试入口，
不复制算法、不修改参考源码、不扩展 observer 平台：

```sh
clang++ -std=c++20 -O2 -DSS_BACKEND_VULKAN=1 -I "$CPP_ROOT/src" \
  -MD -MF artifacts/ft2-reference-refine-probe.d \
  artifacts/ft2-reference-refine-probe.cpp \
  -o artifacts/ft2-reference-refine-probe
artifacts/ft2-reference-refine-probe \
  > artifacts/ft2-reference-refine-boundaries.jsonl
```

两条命令退出 0。14 组输出覆盖 start/cadence、两种 stop 来源与 period0；
默认配置 step500/501 均不增长、600 增长、27400 增长、27500 不增长，
无 active growth caps 时始终返回 cap1000000。Rust 对应测试使用这些实际
C++ 返回值作为固定预期；不重新生成或改写历史 fixture。
原始 JSONL SHA-256：
`ee23742220453d564981b65c99edb3555b054ce88d529019a23186fcce0b58fa`；
调试入口与 binary SHA-256 分别为
`3df2eeb97a9279bc61ee76d494598af92f2968317f49f3c1597ba11a95d45aa6`、
`f5a4d793f04e21bbd6c761c3246085fcf122cd568867a356ae51bb81c0fb8ef2`，
实际 header/source 哈希另存 `artifacts/ft2-reference-refine.sha256`。
此调试入口不是训练或质量基准，C++ 正式训练证据沿用 FT0。

### 最终验收

Cursor 调度与初始化/CLI 两项任务均退出 0；独立编译、审查与修正后，
最终定向结果如下。保留首轮失败日志，不覆盖或补记为通过：

| 验证 | 结果 | 原始记录（worktree 的 `artifacts/`） |
|---|---|---|
| 新调度单元测试 | 13/13 | `ft2-final-schedule-tests-r2.log` |
| 实际 owner 初始化 | 17 组有效模型全部 tensor 的最大绝对误差 **0**；另明确拒绝两个 SH4 和一个 empty | `ft2-final-owner-golden-r2.log` |
| 初始化及集成回归 | 34 项通过，含实际 owner、setup、production init、调度、颜色及 seed | `ft2-init-integration-tests-r2.log` |
| owner 失败重试 | 1/1，失败不推进下一步调度 | `ft2-final-owner-retry.log` |
| formal admission | 9/9 | `ft2-formal-admission-tests.log` |
| workspace clippy | all targets/features 通过 | `ft2-final-clippy.log` |
| 正式 CLI 真实 GPU | 13/13，含默认 budget、旧 false 配方与 active resolution 拒绝 | `ft2-configured-cli-gpu-tests.log` |

最终二进制构建退出 0（`ft2-final-cli-build-r2.log`），SHA-256：
`350be511a8f60d50a601243e0ffd1d377df3031420a6e901b76b451c86f0fc06`。
完整 Rust/工具源码清单 `ft2-final-source-files.sha256` 的 SHA-256：
`a8aa3e1e87232c04b81ce8555397bc69bf299ce96645de2a931a1e2688b0cd38`；
实际 owner golden 日志 SHA-256：
`3446cde9c29d175ca6c75c188510fc54de2d509c99246729a274c73d6d2c1e58`。

### 原尺寸 Truck：默认 inactive budget 与 SH3

在 Apple M5 Max / Metal 使用最终 CLI 顺序运行：

```sh
target/debug/spirula train --dataset "$TRUCK_ROOT" \
  --config artifacts/truck-ft2-default-budget-config.json \
  --steps 48 --seed 42 --eval-mode interval --eval-interval 8
```

配置省略 `progressive_splat_budget` 和三个 `load_*` 字段，保留默认 true；
resolution=false，cap64、SH3、scale_init0.3、min_init_fraction0，
显式关闭尚未支持的 noise/refinement/appearance/量化/fused/save。
`--steps 48` 只改变运行长度，显式 LR horizon=30000。
这仍是受限配置的短程训练，不作为默认 medium、质量或性能验收。

退出 0、stderr 0 字节、48 次提交覆盖 48 个不同原尺寸 979×546 帧，
全部 loss 有限，前四次 active SH 为 0/1/2/3，随后保持 3。
输入 251 帧，interval-8 划分为 219 train / 32 held-out。
最后 frame15、loss `0.2951832304071698`、splats64；
`Finished.steps_committed=48`，桥接耗时 `94733 ms`（不作性能门禁）。
原始记录为 `truck-ft2-default-budget-48.{stdout.log,stderr.log,exit}`；
stdout SHA-256：
`e56000d2e61ef79c200372f384b0398487f9ad6b4166b8b9a12482e27c76241d`。
配置 SHA-256：
`379dc71b548546a8a4f37fb9a12f6229c10f1b88bbfd451a944eb563108f0311`。

Started 的 prepared digest 为
`4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7`，
plan digest 为
`9e7c1dad2769041fd7145297aac4ae979dbc61ab544ecd08b013849eb78b5c62`。
SetupAdmitted：主机/设备各 `536870912` 字节，setup peak `82303648`，
prepared input `81127268`、plan/config `47636`、outer config `2204`、
initialization peak `1128744`、model `15104`、optimizer `31488`、
lifecycle `31808`、sampler `17584`、trace `14464` 字节。
未增加调度持久化载荷，FT1 的受管 payload 范围及排除项不变。

同一最终 CLI 的百万容量反例仍在 GPU/模型前按分项预算拒绝：
`805162148 > 536870912`；无 config 的默认 medium 仍明确拒绝量化。
两者均退出 1、stdout 0 字节；原始记录分别为
`ft2-million-cap-refusal.*` 和 `ft2-default-medium-refusal.*`。

### 最终完整门禁与完成边界

独立执行的最终门禁命令：

```sh
env -u CARGO_TARGET_DIR \
  SPIRULA_REFERENCE_REPO="$CPP_ROOT" \
  SPIRULA_REQUIRE_RENDER_GPU=1 \
  SPIRULA_TRUCK_DATASET="$TRUCK_ROOT" \
  cargo run --offline -p spirula-xtask -- verify
```

退出 0，**9/9 checks、360.5 s**；test `331.6 s`、clippy `12.3 s`。
fixtures `310 files / 13 format checks`；文档 `75 features / 142 files /
1017 links / 26 error codes`；workspace policy、fmt、check、test、clippy、
diff 全部通过。参考源码身份核验 `1837 files`、pin
`9a24f09927944a795e7ba1bd8243a625bf419479`；verify 中的 source gate
不认证 C++ build/binary，实际 C++ 生产程序身份与运行仍见 FT0 证据。
原始日志与退出码为 `artifacts/ft2-final-verify.{log,exit}`，
日志 SHA-256：
`1f405025d4c43168bc92c1a604d731a1bf1e1363c81f7235e0c0550b1e31eff2`。

完成文档同步后单独复查 `xtask docs`（75 features、142 files、1024 links、
26 error codes）、`xtask fixtures`（310 files、13 format checks）、
`git diff --check` 与最终源码 SHA-256 清单均通过；原始结果为
`ft2-final-docs.log`、`ft2-final-fixtures.log`、
`ft2-final-docs-fixtures-source.exit=0`。FT1 原 worktree 的冻结源码清单
复查也退出 0（`ft2-preserved-ft1-source-check.*`）；收尾未修改 Rust。

FT2 的默认初始化与调度出口已满足，内部下一项 FT3：默认前后向/更新、
`TrainingWorker` 原生迁移与两端同覆写早期诊断。非默认 active progressive
resolution、完整 S03/S04 可选分支、实际 growth/noise、appearance、量化、
完整 medium 30000 步、正式评估与导出仍待后续阶段，P5-F02 保持唯一当前。
代码 tip 仍为 FT0 `bf62618` 上继承 FT1 的未提交快照，没有 FT2 提交或合并 ID；
本切片独立 worktree 保留，主 checkout 与 FT1 原 worktree 未改动。
