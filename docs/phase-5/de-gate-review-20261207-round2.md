# P5-F02–P5-F05 第二轮路径化缺口审查（2026-12-07）

## 范围与结论

审查基线为提交 72ebaf4（当前 worktree 的最新 main）。阅读了 P5-F02 里程碑、P5-F03/P5-F04/P5-F05 计划、并行开发计划，以及对应的 owner、refinement、评估和 checkpoint 实现。没有发现应通过修改业务语义来放宽门禁的回归。全局状态应继续保持 P5-F02 为“当前”、P5-F03/P5-F04 为“未开始”、P5-F05 为“进行中”。

现有路径证明了若干局部契约，但还不能关闭后续功能。上一轮评估报告已记录正式多帧评估、颜色校正和三场景证据缺口。本轮补充 P5-F03 的生产增长接线和 P5-F05 的完整状态恢复缺口。

复查时完整 verify 首轮在 rustc 1.100 的 clippy 阶段发现 spirula-core/src/distortion_fit.rs 两个 needless_range_loop。已将两个固定长度数组循环改为 enumerate 迭代，保持计算顺序和取消检查不变，随后完整 verify 重新通过 9/9。

## 路径化发现

1. **P5-F03 的增长实现仍是受限 owner 路径。** crates/spirula-train/src/native_model_owner_step.rs:1516-1535 只有显式 enable_configured_refinement 才激活 refinement，native_owner_refinement.rs:320-505 在 staged CPU 路径完成 score、relocation 和 split，native_model_owner_step.rs:2918-2962 才把候选状态发布回 owner。formal_native_admission.rs:58-68 仍限制 active refinement 为单 view batch，且 native_model_owner_step.rs:1681 明确将 raw score 诊断和完整 refinement consumer 分开。当前测试覆盖局部 donor/destination、score 和回滚不变量，尚没有固定 C++ 多轮 donor、触发计数、生产 RNG、量化状态迁移和默认 worker 的配对证据。

2. **P5-F04 的产物只有指标 seam，缺正式质量与资源账本。** crates/spirula-application/src/native_train_artifacts.rs:18-65 只发布 L1、PSNR、SSIM、训练/评估总时长和逐图数组。native_owner_bridge.rs:280-294 的 endpoint 也只携带两个 bound 字段，没有 cc_* 颜色校正、render/metric/IO 分项、实际 host/GPU peak 或可复算的正式快照来源。endpoint_eval_tests 的 7 项通过证明了 held-out 隔离、同一 committed model 复算和失败终态，不能替代同 split 的 C++ TrainerCore::evaluate 配对或三场景质量/耗时门禁。

3. **P5-F05 的 generation 仍借用 Adam step，快照没有完整策略状态。** crates/spirula-train/src/checkpoint.rs:26-58 将 generation 定义为 Adam committed step，payload_value（约 370-380 行）只编码 sampler、参数和 Adam。refinement score/visit、per-splat counter、appearance、量化存储、渐进调度和完整 RNG 没有进入该 payload。当前 generation/manifest/marker 测试只能证明单文件发布的单调性、篡改拒绝和旧 schema 读取，不能证明新进程 N+M 轨迹恢复。

## 下一批最值得做的三个任务

### 1. 先完成 P5-F04 正式评估与 telemetry

沿用 NativeTrainArtifacts 的逐图结果，增加参考 cc_* 口径、来源 step/model digest、render/metric/IO 分项和实际 host/GPU 峰值，随后用固定 Truck、bicycle、room split 与 C++ TrainerCore::evaluate 做同模型配对。先运行现有回归，再执行完整门禁：

    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test -p spirula-application --lib endpoint_eval_tests -- --nocapture
    SPIRULA_FIXTURES="$PWD/fixtures" SPIRULA_REFERENCE_REPO="$REFERENCE" SPIRULA_REQUIRE_RENDER_GPU=1 \
      RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo run -p spirula-xtask -- verify

### 2. 接通 P5-F03 默认 worker 的多轮增长

把固定 C++ donor/destination、触发步、dead/oversize、RNG 和 quantized relocation 记录成 golden，验证多轮增长后的模型、Adam、score/visit 与取消重试的事务边界，再接入默认 spirula train --dataset。建议先运行：

    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test -p spirula-train --lib native_owner_refinement -- --nocapture
    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test -p spirula-application --lib native_owner_bridge -- --nocapture

### 3. 扩展 P5-F05 为完整新进程恢复

把 refinement/appearance/quantized/per-splat/RNG/progressive sampler 纳入版本化 checkpoint，generation 改为独立模型提交代号，并覆盖保存边界故障注入、旧格式读取和 N+M 连续轨迹。现有单文件保护先保持不变，执行：

    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test -p spirula-train --lib checkpoint -- --nocapture
    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test -p spirula-train --lib worker -- --nocapture

## 当前复查结果

- native_owner_refinement：10 passed，1 ignored（已有 Metal powf 差异 fixture）。
- checkpoint：10 passed。
- application endpoint_eval_tests：7 passed。
- 本报告不提升任何功能状态，也不把单帧 fixed-view、单文件 checkpoint 或局部 refinement 测试写成正式验收。

