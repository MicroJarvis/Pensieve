# FT6 / S11：参考 FP16 图像存储边界

P5-F02 保持 `当前`。本切片只实现参考 medium 路径上 **raster/appearance → loss**
之间的 IEEE binary16 RGB 存储语义与 native render→loss 接线。q1 训练、
fused 请求和 SH/optimizer 编码的准入见 [FT6](ft6-quantization-fused.md)。

固定 Spirula C++ 参考提交为
`9a24f09927944a795e7ba1bd8243a625bf419479`。

## 观察到的参考行为（medium / q=1）

| 阶段 | 位置 | 行为 |
|---|---|---|
| 位深映射 | `TrainerCore.cpp:622–627` | `quantization_level==0 → image_bits=32`；否则 `image_bits=16`（同映射还设置 SH/non-SH optim bits，本切片不实现） |
| 步前武装 | `EngineTrainStep.cpp:106–111` | `image_fmt_pending = F16` 当且仅当 `image_bits==16 && appearance.allow`；`appearance.allow` 在 `color_shift_reg_weight<=0` 时为真。bilagrid 读 F16 输出时可设 `transient_pending` |
| Forward 消费 | `EngineForward.cpp:179–180` | 读取并清零 `image_fmt_pending`；默认回落 F32 |
| 缓冲长度 | `PixelFormat.h:26–30` | F16 将 **总像素数** 补成偶数：`pixels += pixels & 1`；字节 = `pixels*channels*2`。无按行补齐 |
| Vulkan 写入 | `rgb_format.slang:47–64` | 每个全局像素对写 3 个 `u32`：`[r0,g0][b0,r1][g1,b1]`；奇数尾像素伴侣写零 half |
| 舍入 | `nn/core/Half.h` / CUDA `__float2half` | 主机 RTE；WGSL `pack2x16float` 对非精确有限值允许相邻两码之一（W3C WGSL），本切片不宣称通用 GPU RTE |
| Loss 消费 | `EngineLoss` / `multi_scale_loss` / `PixelPtr` | 按 `rgb_fmt` 解码后以 float 计算；金字塔在 F16 路径上也可保持 F16 |
| 评估口径 | 主计划 §7.1 | 正式 PSNR 仍用量化前 float；本存储边界是训练图路径 |

参考 `docs/notes/vram-high-res.md`：q=1 时 raster 之后的全分辨率图（appearance /
bilagrid / loss 金字塔的 render/ref 级）存 F16；梯度、透射率、畸变读的 raw
render 等保持 F32。color-shift 正则打开时保持 F32 阶段图。

## Rust 实现边界

- Owner：`spirula-train`（`native_image16.rs`）。不新增 `wgpu*` 暴露；无共享
  WGSL pack helper 可复用时，本切片使用已锁定的 `half 2.7.1` RTE 主机编解码。
- API：`resolve_native_image_bits` / `resolve_native_image_storage(_from_config)`、
  `pack_rgb_image16` / `unpack_rgb_image16`、`prepare_render_rgb_for_native_loss`。
- 生产接线：`NativeModelOwnerStep` 在 `frame_render_rgb` 之后、默认 loss 之前
  调用 `prepare_owner_render_rgb_for_loss`。`quantization_level=1` 且
  `color_shift_reg_weight<=0` 时选择 `Fp16Packed`；否则保持 `Fp32`。
- pack 接受绝对值不超过 65504 的有限输入。按参考 `Half.h::float_to_half`
  保留可舍入到次正规数的值，低于舍入阈值的值变为带符号零。
- 资源：分配前计算 `packed_bytes=6*(N+(N&1))`、decoded bridge、host peak；
  预算不足或取消不发布部分结果。CPU pack→decode 是计入峰值的瞬时投影，
  **不是** GPU 常驻 F16 缓冲声称。

## 相对参考的偏差与未闭合项

| 项 | 状态 |
|---|---|
| 主机 RTE 与 C++ `float_to_half` / `__float2half` | `half 2.7.1`，定向测试覆盖 normal、subnormal 和带符号零 |
| GPU `pack2x16float` 通用 RTE | 未宣称；无本切片 GPU writer |
| Appearance / bilagrid / 多尺度金字塔 in-place F16 | 未实现；仅 render→loss 投影 |
| SH value/optim、non-SH optim、grad quant、fused | 其他任务 |
| `quantization_level=1` 正式准入与短程训练 | 见 [FT6](ft6-quantization-fused.md) |
| 完整 C++ packed/loss runtime golden | 开放；原 `pixel_format_parity` 为源码契约旁证 |

## 验证

```text
cargo test --offline -p spirula-train --test native_image16 -- --test-threads=1
cargo clippy --offline -p spirula-train --test native_image16 -- -D warnings
cargo test --offline -p spirula-xtask --test docs -- --test-threads=1
```

本 worktree 实测：`native_image16` **4/4**；clippy `-D warnings` 通过；docs
一致性通过。未跑完整 workspace verify（本切片不关闭 FT6/P5-F02）。无 commit。

覆盖：medium 选择器、exact/odd-tail 布局、域/预算/取消、exact 投影与既有
f32 loss 位级一致、nonexact 触发可分辨存储差且落在参考存储门内。
