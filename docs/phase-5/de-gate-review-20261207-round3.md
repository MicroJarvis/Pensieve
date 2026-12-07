# P5-F02–P5-F05 第三轮总审查（2026-12-07）

## 审查基线与结论

本轮基线为 `b892855`（`fix(eval): preserve common view callback compatibility`）。该提交只调整 common-view 评估回调的兼容签名，未改变训练或评估语义。`docs/project-plan.md`、`docs/phase-5/README.md`、能力矩阵和并行开发计划的功能状态一致：P5-F02 为“当前”，P5-F03/P5-F04 为“未开始”，P5-F05 为“进行中”。

当前门禁没有发现需要放宽验收条件的回归。最新主线在 Rust 1.100、固定参考 checkout 和真实 GPU 条件下通过完整 `verify` 9/9。该结果证明工作树可构建和测试，不代表 P5-F02 的完整策略对齐或后续功能关闭。

## 可核对证据

- `RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin SPIRULA_REFERENCE_REPO=/Users/tfjiang/Projects/spirula-studio SPIRULA_REQUIRE_RENDER_GPU=1 cargo run --locked -p spirula-xtask -- verify`：fixtures 312、文档 75 features/160 files/1136 links、workspace tests 通过（312 train 单元测试通过，1 项已记录为 ignored）、clippy 通过，diff 通过，9/9，271.8 秒。参考源码身份通过，build/binary 仍按门禁输出标为未认证。
- `RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test --locked -p spirula-train --lib native_model_owner_step -- --nocapture`：65 passed，0 failed。
- `RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo test --locked -p spirula-application --lib`：81 passed，0 failed。
- 当前 `Cargo.toml` 的 workspace `rust-version = 1.99` 与锁定依赖相容。Rust 1.99 的 workspace check 和 all-target/all-feature clippy 通过，完整九项 verify 本轮仍以 Rust 1.100 证据为准。工具链复核见 [工具链与门禁审查](toolchain-gate-review-20261207.md)。

## 剩余关闭条件

1. **P5-F02** 仍缺 S00–S11 的所有可达分支 consumer、逐阶段 C++ 对照和默认 medium Truck 30,000 步质量/耗时关门。已有初始化、loss、VJP、FP32 更新、局部 sampler/refinement 和 GPU 资源 seam 不能代替完整正式入口策略对齐。
2. **P5-F03** 仍是未开始。已有 staged score、relocation、split 和事务回滚测试没有接入默认 worker 的多轮增长，也没有固定 C++ donor/destination、触发计数、生产 RNG、量化状态迁移的配对证据。
3. **P5-F04** 仍是未开始。fixed-view endpoint 和逐图指标 seam 已有回归，但还缺 C++ 同 split 正式评估、颜色校正 `cc_*`、render/metric/IO 分项、实际 host/GPU 峰值和 Truck/bicycle/room 质量与耗时报告。
4. **P5-F05** 仍是进行中。当前 generation/manifest/marker 与旧 schema 读取保护有效，快照尚未覆盖 refinement、appearance、量化、per-splat counter、完整 RNG、渐进采样状态，也没有新进程 N+M 连续轨迹证据。

后续实现应继续按并行计划的 A→B/C→D→E 依赖推进，先补生产 consumer 和固定 C++ 证据，再更新功能状态。
