# 默认 medium 受控对照诊断（2026-12-07）

本记录只用于定位当前 run_configured_native_train 的默认路径差异，不构成 FT-AC1–AC7 或完整训练质量门禁。运行主机为 Apple M5 Max Metal，数据为固定 Truck 源 /Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck。

## 实际命令

先在本 worktree 构建当前入口：

    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo build --locked --release -p spirula-cli --bin spirula

随后使用 medium 配置、seed 42、interval-8 留出集、72 步和 4 GiB 主机/设备预算运行：

    SPIRULA_REQUIRE_RENDER_GPU=1 target/release/spirula train --dataset /Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck --steps 72 --seed 42 --config /Users/tfjiang/Projects/rust-spirula/artifacts/ft8-default-medium-diagnostic-20261207/config-horizon-3000.json --eval-mode interval --eval-interval 8 --memory-budget-mib 4096

配置文件仅把 quality 设为 medium，将 max_steps 保持为 3000、steps_per_save 设为 72，并指定输出目录。该命令退出码为 0，完整 JSONL 与 stderr 保存在 artifacts/ft8-default-medium-diagnostic-20261207/。

固定 C++ 参考使用同一数据、seed 42、interval-8、max_steps=3000 学习率时域和 72 个实际迭代，命令与产物保存在 artifacts/ft8-q1-resident-noise-20261122.79gcgO/cpp-medium-72/。

## 观测结果

| 项目 | 当前 Rust 配置化入口 | 固定 C++ 参考 |
|---|---:|---:|
| 退出/提交 | 0 / 72 | 0 / 72 |
| 初始/最终高斯 | 136029 / 136029 | 136029 / 136029 |
| 平均 L1 | 0.13737425 | 0.137287 |
| 平均 PSNR | 14.927928 dB | 14.928916 dB |
| 平均 SSIM | 0.5303988 | 0.528944 |
| 训练耗时 | 102.251 s | 1.7607 s |

Rust 的 SetupAdmitted 已计算 level-1 packed 预算（level1_packed_retained_bytes 为 240441656，allocated_capacity 为 1000000），但每个 StepCommitted 都报告 retained_optimizer_device_bytes=0。第 2 步上传/读回分别为 314395708/281509956 字节，并有 20 次提交和等待。也就是说当前入口落入 staged host/device 往返路径。

代码中的选择条件位于 crates/spirula-train/src/native_model_owner_step.rs 的 can_execute_resident_gpu。level-1 量化只有在 SPIRULA_RESIDENT_LEVEL1=1、设备预算适配且调度不需要 staged refinement 时才允许 resident。bridge 只在有产物的 GPU 路径启用 residency，并默认启用 deferred optimizer publication，见 crates/spirula-application/src/native_owner_bridge.rs。

作为对照，已有受控 Rust resident 运行（同一 Truck、medium、seed 42，300 步）每个稳态步骤约上传 1.6 MB、读回 67 KB，retained_optimizer_device_bytes 约 459 MB，产物位于 artifacts/ft8-q1-resident-noise-20261122.79gcgO/q1-standalone-sh-subgroup-300.OnoIDH/candidate-a/。当前入口即使显式设置 SPIRULA_RESIDENT_LEVEL1=1 及已有 resident 评分开关，72 步复跑仍保持 20 次提交/等待和零 retained bytes，说明该入口尚未把默认 medium 的 resident Q1 条件闭合到可执行路径。

## 结论与未验证项

已定位的明确差异是默认配置化入口在 q1 预算已准入时仍执行 staged 路径，导致每步约 300 MB 级上传/读回，而留出 PSNR 仍与 C++ 相差约 0.001 dB。该诊断没有长跑 30000 步，没有验证增长、最终 PLY 双端读回或 FT0 质量阈值，也没有把差异登记为完整训练门禁。下一步应在保持同一 C++ 配置和参考环境的前提下，补齐 resident 条件的入口判定与默认 refinement/noise 调度交接，再进行 30000 步配对。
