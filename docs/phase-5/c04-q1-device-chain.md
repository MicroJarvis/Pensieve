# C04 默认 Q1 设备链

C04 将默认 appearance 的设备前向与设备 VJP 接入现有 resident Raster、
RGB loss/SSIM、Raster/Projection VJP 和 split 更新路径。入口由
`SPIRULA_GPU_Q1_CHAIN=1` 与 `SPIRULA_GPU_APPEARANCE_VJP=save|replay`
显式启用，未启用时继续使用此前的路径。

设备 Raster 输出保持在 GPU，appearance 输出交给 GPU RGB loss 和 SSIM。
设备 loss 产生的像素梯度直接复制到 appearance VJP 的设备输入，随后
appearance 梯度继续交给设备 Raster/Projection VJP 和 Q1 split 更新。
宿主只读取标量 loss、必要评分状态和提交后的生命周期摘要。

正式入口回归覆盖默认 loss 权重、SSIM、mask/窗口边界、Raw score、
SH、moments、步龄和 split update。单步测试核对 C02 CPU 路径与 C04
设备链的 loss、RGB/透射率梯度、appearance 参数及模型一步更新。
阶段时间线实际包含 `raster_forward`、`rgb_loss`、`ssim_loss`、
`appearance_backward`、`raster_backward` 和 `adam_update`。

## 复验命令

```sh
export SPIRULA_FIXTURES="$PWD/fixtures"
export CARGO_TARGET_DIR="$PWD/target/worktree-verify"
export CARGO_BUILD_TARGET=aarch64-apple-darwin CARGO_INCREMENTAL=0
export RUST_TEST_THREADS=1 SPIRULA_REQUIRE_RENDER_GPU=1
export SPIRULA_GPU_Q1_CHAIN=1 SPIRULA_GPU_APPEARANCE_VJP=replay
cargo test -p spirula-train --lib owner_c04 -- --nocapture
cargo test -p spirula-train --test native_default_loss \
  --test native_resident_loop --test native_level1_codec
cargo run -p spirula-xtask -- verify
```

Save 与 Replay 共享同一设备 loss/更新接入，C03 已分别核对其反向
策略。C04 本轮正式入口使用 Replay，并核对提交、等待、回读、取消、
超预算与设备失败后的 owner publication 保持原子。
