# T01 · 默认 medium Q1 常驻准入

固定 C++ 参考为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
`src/core/Tensor.h` 分开维护 packed 数据与 bounds，`src/engine/EngineOptim.cpp`
以 256 高斯块组织 SH 编码，并把设备梯度及 Adam moments 交给设备内核更新。
Rust 沿用已验证的 level-1 codec、设备优化器和提交槽。

配置化 GPU 训练在 B1、设备预算、延迟发布和调度均允许时提交常驻 Q1 步骤。
验收检查 `gpu_work.retained_optimizer_device_bytes > 0`，并用同一输入对照
显式 staged 运行与预算拒绝。仍需 staged 的调度步骤记录既有回退原因。

## 复现

在独立工作树设置 `SPIRULA_FIXTURES="$PWD/fixtures"`、
`CARGO_TARGET_DIR="$PWD/target/worktree-verify"`、`RUST_TEST_THREADS=1` 和
`SPIRULA_REQUIRE_RENDER_GPU=1`。将 `SPIRULA_REFERENCE_REPO` 指向上述提交的干净工作树。
删除环境中的 `SPIRULA_RESIDENT_LEVEL1` 和 `SPIRULA_RESIDENT_DENSE_PUBLICATION` 覆写。
在同一 shell 串行执行：

```sh
cargo run -p spirula-xtask -- baseline --repo "$SPIRULA_REFERENCE_REPO"
cargo test -p spirula-train --test native_level1_codec --test native_resident_loop
cargo test -p spirula-train --lib gpu_resident_refinement_rebinds_twice_across_q1_blocks -- --nocapture
cargo test -p spirula-cli --test train_configured_native -- --nocapture
```

CLI 对照使用 `fixtures/datasets/tiny-colmap`、seed 42、一个训练帧、两步、
medium/Q1、B1、4 个物理槽和 512 MiB 主机及设备预算。测试分别启动未设置开关
和 `SPIRULA_RESIDENT_LEVEL1=0` 的正式入口。Apple M5 Max Metal 上两边都提交
两步，常驻组每步保留 56,080 字节，staged 组每步保留 0 字节。预算回归断言
冷启动设备预算拒绝发生在分配和步龄推进之前，并覆盖常驻 refinement 预检拒绝后
由 staged 路径提交同一步的情形。

## Truck 默认调度短跑

沿用 [默认 medium 诊断](default-medium-diagnostic-20261207.md)中的 Truck 和
medium 配置。seed 42、学习率时域 3,000 步、interval-8 划分为 219 个训练视角
和 32 个评估视角，主机与设备预算各为 4 GiB，短跑 4 步并保存 PLY。
`TRUCK_DATASET` 指向固定 Truck 数据，`RUN_DIR` 指向归档目录，配置文件沿用
原诊断字段并将产物目录和保存步数改为本次短跑设置。

```sh
"$CARGO_TARGET_DIR/debug/spirula" train --dataset "$TRUCK_DATASET" \
  --steps 4 --seed 42 --config "$RUN_DIR/truck-config.json" \
  --eval-mode interval --eval-interval 8 --memory-budget-mib 4096
```

| 提交步 | 帧索引 | 常驻优化器字节 | 回退原因 |
|---:|---:|---:|---|
| 1 | 239 | 0 | `requires_mcmc_noise` |
| 2 | 149 | 0 | `requires_mcmc_noise` |
| 3 | 233 | 0 | `requires_mcmc_noise` |
| 4 | 57 | 0 | `requires_mcmc_noise` |

默认 Truck 步骤启用了 MCMC 噪声，因而继续使用 staged 路径。默认调度与
常驻路径的衔接由 T02 验收。此短跑使用 debug 二进制采集准入遥测，四步提交
并保存 `step-000000004.ply` 后，在终点评估阶段发出 SIGINT，退出码为 130。
本次未生成 32 张视角的终点评估结果。

本地证据目录为 `artifacts/t01-q1-admission/`，包含测试和事件日志、配置、
输入 SHA-256 清单、平台信息与 PLY。Truck 清单覆盖 `images` 和 `sparse` 的
255 个文件。`Started` 事件记录了生效计划与已准备输入的 digest。
固定 C++ 源码身份通过 R 门禁，目录另附 FT0 历史 C++ 二进制摘要。

## 工作区门禁

2026-12-12 确认 T01 采用 `TASKS.md` 的 R、专项测试和 G。fmt、check、test、
clippy 与 `spirula-xtask verify` 的日志归档于同一目录。
工作区打包测试从 `target/debug` 查找二进制。在本工作树的忽略目录中将该路径
链接到 `worktree-verify/aarch64-apple-darwin/debug`，供打包测试读取同一次
构建生成的程序。

`spirula-xtask verify` 通过 9 项检查。工作区测试通过 1,808 项，现有的
`configured_refinement_power_holdout_strict_abs_2e5` 仍按基线标为 ignored。
