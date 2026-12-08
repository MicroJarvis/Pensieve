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

## 运行协议复核（2026-12-08）

本协议固定以下身份，后续完整验收不得替换其中任一项。

| 项目 | 固定值 |
|---|---|
| 数据 | /Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck，255 个文件；输入 manifest SHA-256 为 231b309f7e981788b5f3d526bf559f8b6c4d3f201bfecad0a5d1027bf259c5d4 |
| 参考 C++ | commit 9a24f09927944a795e7ba1bd8243a625bf419479，version 2026.10.16 (9a24f09)，binary SHA-256 为 a9e37b19bcede86cc3ec2b412023f0dfa57577ac3f24f1ac3acb8312e70a0d4c |
| Rust | worktree commit 3338c76f10b42b69761513fd52b081486af7ebf0，release binary SHA-256 为 2db2ca88ac3f59c3abd9fbc211925b0b96f2e6df4b46bf7a9fdb4584c22228e0 |
| 设备 | macOS 27.2.1，Apple M5 Max，64 GiB 统一内存，Metal；主机和设备预算均 4 GiB |
| 随机源与划分 | seed 42，eval-mode=interval，eval-interval=8，32 张留出图 |
| 生效 medium | fixtures/oracle/seed-config-step-v1/quality/default.json 的训练字段，Rust 外层配置只覆写数据、输出、viewer、评估划分和步数 |

完整验收应生成一份只含外层覆写的配置，保留 quality=medium、max_steps=30000 和 steps_per_save=2000，然后执行：

    RUN_DIR=/Users/tfjiang/Projects/rust-spirula/artifacts/ft8-default-medium-acceptance-20261208
    SPIRULA_REQUIRE_RENDER_GPU=1 target/release/spirula train --dataset /Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck --steps 30000 --seed 42 --config "$RUN_DIR/config-medium-30000.json" --eval-mode interval --eval-interval 8 --memory-budget-mib 4096

命令和环境写入 command.zsh、environment.txt，stdout/stderr 分开保存。每个 StepCommitted 记录 loss、active SH、高斯数量和 gpu_work，最终应有终态 PLY、32 张留出评估和 Finished 事件。默认 save_full_checkpoint=false，因此协议预期的模型产物是周期及终态 PLY，不把不存在的 optimizer checkpoint 记为完成证据。

参考程序使用 FT0 冻结的同一 C++ binary 和同一数据，除 num-iterations=30000、max-steps=30000、steps-per-save=2000 外只覆写 interval-8、关闭 viewer 和输出目录。三轮完整结果及质量门禁见 FT0 直接基线。

## 最小复现复核结果

2026-12-08 在本 worktree 按上述身份重跑了 72 步最小复现。构建命令退出码为 0，短跑产物保存在 /Users/tfjiang/Projects/rust-spirula/artifacts/ft8-default-medium-protocol-20261208/，配置 SHA-256 为 81c49f5f8454f8802fed025dfff316ff1fa9b3c4e7f423f3cae655f84d11c9b6。

本次复核的 Rust 72 步退出码为 0，最终 PLY SHA-256 为 c2a48067cf1aa8662d15613fa2ed011d0fd7b6f786ff54af3fec47021db59fa5。事件中的 72 步平均单步 1303.58 ms（范围 1188–1407 ms），训练耗时 95.737 s，评估耗时 5.448 s。平均指标为 L1 0.13737744、PSNR 14.927521 dB、SSIM 0.53041786，高斯数保持 136029。C++ 72 步对照的平均指标为 L1 0.137287、PSNR 14.9289 dB、SSIM 0.528944。

Rust 的 SetupAdmitted 预算遥测为 host peak bound 1,989,371,892 字节、GPU peak bound 497,031,336 字节。配置化入口仍报告每步 20 次提交、20 次等待、21 次 readback map，平均上传 318,357,320 字节、读回 285,471,568 字节，retained_optimizer_device_bytes 为 0。按无增长的 72 步测得训练时间外推，30000 步至少需要约 10.86 h，加一次评估约 11.08 h；500 步后的 refinement 尚未计入，长跑预计只会更慢。

## 长跑处置

本轮不启动 30000 步验收。最小复现已经证明阻塞点是默认配置化入口未闭合 resident Q1 条件，而不是数据、设备准入、指标或 PLY 导出失败。此次记录不宣称 FT-AC1–AC7 完成，下一次长跑必须从相同协议重新记录退出码、增长轨迹、阶段 telemetry、资源峰值和最终产物。
