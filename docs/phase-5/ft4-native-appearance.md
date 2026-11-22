# FT4 原生 appearance

参考版本为 `9a24f09927944a795e7ba1bd8243a625bf419479`。FT4 工作区继承
[FT3 验收快照](ft3-native-training-worker.md)。

## 参考行为

- `src/config/TrainConfig.h:317` 默认启用 RGB bilateral grid、geometry bilateral
  grid 和 PPISP。RGB grid 为 `ppisp`，尺寸为 `(16,16,8)`，PPISP 为
  `no_crf_no_vig`。两者默认用 AdaGrad，学习率分别为 0.04 和 0.1。
- `src/app/TrainerCore.cpp:1469` 按 post camera 索引分配状态。Depth 和 normal
  grid 各自要求对应输入、正的监督权重和正的学习率。Truck RGB 输入不触发这两个分支。
- `src/engine/EngineLoss.cpp:802` 在参考颜色链上反向执行校正。几何校正在 GT
  侧。已有 `cursor/p5-f02-fixed-appearance-vjp` 覆盖 RGB PPISP → RGB grid 的固定
  cotangent。`cursor/p5-f02-ppisp-optimizer` 覆盖 exposure Adam 单步。
- `src/engine/EngineBilagrid.cpp:186` 为 `ppisp` grid 零初始化 9 个通道。
  `src/app/TrainerCore.cpp:678` 给默认 AdaGrad 直接传入学习率，并给 RGB grid
  传入 TV 权重 10。`src/engine/EngineBilagrid.cpp:796` 用 batch 梯度与 TV 梯度
  更新 grid。PPISP 的正则和更新入口在 `src/engine/EnginePpisp.cpp:173`。
- `src/engine/EngineDataManager.cpp:552` 的留出帧评估直接渲染 splats，绕过
  按训练帧保存的 appearance 校正。`metrics.json` 的 `psnr` 比较 float RGB，
  `cc_psnr` 另计根据目标图拟合的颜色校正结果。

## C++ Truck 短程基线

2026-11-18 在 Apple M5 Max 使用固定 C++ binary，经 Vulkan/MoltenVK 跑完四
次训练，退出码均为 0，stderr 为空。二进制 SHA-256 和输入沿用
[FT0 证据](ft0-direct-baseline.md)。使用 Truck 原尺寸图像与 interval-8，
219 个训练帧和 32 个留出帧。

FP32 诊断档复用 [FT3 C++ 配方](ft3-native-training-worker.md#原尺寸-truck)，
将 `--use-bilateral-grid`、`--use-bilateral-grid-for-geometry` 和
`--use-ppisp` 设为 `true`。该档保留 cap64、SH3、LR horizon 30000、
FP32、非 fused，以及 FT3 的其余诊断覆写。

默认数值档保留 cap1000000、`quantization_level=1` 和 fused。命令如下，
`steps` 分别为 4 和 48。`max_steps` 未指定，参考学习率 horizon 随步数变化。

```sh
"$CPP_BIN" train 3dgs --data "$TRUCK_ROOT" \
  --output-dir-prefix "$PWD/artifacts" \
  --output-dir-name "ft4-cpp-truck${steps}-default-no-refine" \
  --disable-viewer true --eval-mode interval --eval-interval 8 \
  --num-iterations "$steps" --steps-per-save 0 \
  --refine-every 0 --noise-lr 0 --noise-lr-final 0 \
  --eval-lpips false --save-eval-images true
```

| C++ 配置 | `000001.jpg` PSNR（4 步 → 48 步） | 32 帧平均 PSNR | 末步 RGB loss |
|---|---:|---:|---:|
| FP32 诊断，默认 RGB appearance | 6.49495 → 10.7519 dB | 5.92183 → 10.3316 dB | 0.5243 → 0.3578 |
| 默认数值，关闭 refinement 和 noise | 9.30015 → 12.35 dB | 8.98906 → 11.9049 dB | 0.3496 → 0.2576 |

用 `magick compare -metric RMSE` 将 `000001.jpg` 与每次运行保存的
`eval-gt-*.png` 比较。FP32 的匹配槽位依次为 29 和 26，默认数值档为 12 和 17。
四次匹配的归一化 RMSE 均为 0.00112565，其余候选均 ≥0.253427。表中 PSNR
取 float `metrics.json`。C++ 两个端点来自独立采样序列。

原始日志、有效配置、评估图、退出码及帧匹配记录在 FT4 worktree 的
`artifacts/ft4-cpp-truck{4,48}-{rgb-fp32-metal,default-no-refine}*`。
首次沙箱运行在 `vkCreateInstance` 返回 `VK_ERROR_INCOMPATIBLE_DRIVER`，日志在
`artifacts/ft4-cpp-truck4-rgb-fp32.stderr.log`。

## Rust 实现与验收进度

Cursor 在 FT3 快照上将 FP32 RGB appearance 接入 `NativeModelOwnerStep`。
原生训练按训练帧分配状态，同一个 COLMAP 相机的不同照片分别使用自己的
数据梯度。PPISP 曝光和颜色均值正则以及 grid 的 TV 正则作用于整个表。
训练先计算 RGB 校正，再计算 loss，VJP 按逆序将 cotangent 传回渲染。
优化器在 splat lifecycle 更新前准备正则梯度，更新成功后发布 appearance 状态。
CPU 回归覆盖更新前取消、状态保持和同帧重试。留出帧评估直接渲染已提交的 splats。

现有固定 C++ 捕获的 18 条记录通过前向和 VJP 回放。pre-grid RGB 的最大
绝对误差为 `4.470348e-8`，四项 VJP 输出的最大绝对误差为 `1.862645e-9`。
回放阈值为 `2e-5 + 3e-5 × |ref|`。该捕获保存 pre-grid 前向和四项
VJP，post-grid 前向的证据由训练链路对照补充。回放命令和结果在
`artifacts/ft4-cpp-replay/` 与 `artifacts/ft4-cpp-replay.log`。

## Rust Truck FP32 对照

```sh
cargo build --offline --release -p spirula-cli --bin spirula
target/release/spirula train --dataset "$TRUCK_ROOT" \
  --config artifacts/ft4-truck-rgb-fp32.json --steps "$steps" --seed 42 \
  --eval-mode interval --eval-interval 8 --diagnostic-eval-index 0
```

与 C++ FP32 诊断档使用共同图像、划分、工作色空间、cap64、SH3 和 30000 步
学习率 horizon。保留默认 RGB appearance 和评分图，使用 FP32 非 fused 路径。
4 步和 48 步均退出 0，stderr 为空。48 步实际提交 48 个不同训练帧。

| 配置 | `000001.jpg` PSNR（4 步 → 48 步） | 末步 RGB loss |
|---|---:|---:|
| 固定 C++ FP32 | 6.49495 → 10.7519 dB | 0.5243 → 0.3578 |
| Rust FP32 Metal | 6.49429 → 10.91383 dB | 0.57929 → 0.29522 |

Rust 48 步的前后四步平均 loss 从 0.58338 降至 0.32705。两个实现使用独立
采样序列。Rust 的 RGB appearance 计算在主机执行，训练渲染、loss 和 splat
更新使用 GPU。

主机和设备预算各为 536870912 字节。Rust 48 步运行的 setup 峰值上界为
259136368 字节，留出帧评估的主机和设备峰值上界为 499786568 和 51748080
字节。前向结束后释放原始 RGB 与 pre-grid RGB，VJP 前重新生成。
各阶段独立计入同时存活的缓冲区，缓存回收只按实际释放容量增加预算。

运行记录为 `artifacts/ft4-rust-truck{4,48}-rgb-fp32-ledger*`，构建与配置哈希
为 `artifacts/ft4-rgb-ledger-release.sha256`。早期预算失败的原始记录为
`artifacts/ft4-rust-truck4-rgb-fp32-{budget,phase}*` 和
`artifacts/ft4-rust-truck48-rgb-fp32-remat*`。

## 全尺寸 Truck 量化短程对照

2026-11-18，Rust Metal 和固定 C++ 参考程序分别跑完 4 步与 48 步，
四次均退出 0。两端使用 979×546 的 Truck、219/32 的 interval-8 划分、
136029 个初始高斯和 30000 步学习率 horizon。保持 q1、fused 请求、
RGB bilateral grid 和 PPISP，关闭增长、noise 与周期保存。Rust 使用 seed 42，
两端训练采样序列独立。Truck 缺少 depth/normal sidecar，这两条监督路径在本次
对照中未激活。

| 实现 | `000001.jpg` PSNR（4 步 → 48 步） | 末步日志 loss（4 步 → 48 步） |
|---|---:|---:|
| Rust Metal | 8.69122 → 13.83986 dB | `loss` 0.41309 → 0.23986 |
| 固定 C++ | 8.71911 → 13.28140 dB | `rgb_loss` 0.3348 → 0.2298 |

Rust `Started` 记录 fused 请求和实际显式 split 执行。主机和设备预算各为
536870912 字节。48 步末的留出帧评估峰值上界为主机 487022343 字节、
设备 284032648 字节。颜色反传按最多 16384 个活跃行分块，单独计入全物理
容量的梯度与仍存活的评分图。SSIM 预算取 CPU 与 GPU 各自的主机峰值上界。
前向准入按实际回收的 quiescent loader 缓存计入可用空间。

```sh
cargo build --offline --release -p spirula-cli
SPIRULA_REQUIRE_RENDER_GPU=1 target/release/spirula train \
  --dataset "$TRUCK_ROOT" --config artifacts/ft4-ft6-truck-q1-fused-appearance.json \
  --steps "$steps" --seed 42 --eval-mode interval --eval-interval 8 \
  --diagnostic-eval-index 0
```

Rust 日志与退出码见集成工作树 `artifacts/ft4-ft6-full-truck/truck{4,48}-codex-final.*`，
构建与输入哈希见同目录 `codex-reclaim.sha256`。早期失败证据保存在
`truck48-isolated.*`（第 29 步 loss 准入）和 `truck48-ssimfix.*`（第 23 步前向准入）。
C++ 数据来自对照工作树 `artifacts/independent-cpp-matched-v2/` 的实际训练和浮点
`metrics.json`。用 `000001.jpg` 匹配导出的 `eval-gt` 后，4 步和 48 步分别取槽位
17 和 0，匹配的归一化 RMSE 均为 0.00112565。

最终 `cargo run --offline -p spirula-xtask -- verify` 在要求真实 GPU 并指定固定
C++ 参考树与 Truck 数据集时通过 **9/9，267.7 秒**。日志与退出码见
`artifacts/ft4-ft6-full-truck/verify-codex-final-gate.{log,exit}`。

修复 FP16 小值舍入及 q1 准入后，保留默认 `progressive_splat_budget=true`，
真实 Metal 复跑 Truck 4/48 步均退出 0，单帧 PSNR 为 8.69123 → 13.84180 dB。
两次与[活性几何监督对照](ft4-geometry-appearance.md#q1-与活性几何监督)顺序执行。
日志与配置见 `artifacts/ft4-ft6-q1-geometry-codex/`。
同一候选带固定参考与 Truck 输入串行运行完整真实 GPU `verify`，通过
**9/9，528.2 秒**。结果在同目录 `verify.{log,exit}`。

## 完成边界

同尺寸、单尺度的 depth/normal 监督与网格后续接入了正式训练。
证据见 [geometry 验收](ft4-geometry-appearance.md)。全尺寸 q1 对照覆盖
单留出帧与关闭增长的短程训练。正式留出集评估、导出和 30000 步质量门禁
见 [第一里程碑](first-training-milestone.md)。
