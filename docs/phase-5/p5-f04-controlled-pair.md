# P5-F04 受控同 split/model 配对证据

日期：2026-12-07

这份记录收口一个可在当前 Apple M5 Max 上执行的最小质量配对。它验证
held-out 来源、模型文件绑定以及 C++ 评估入口的可复现性，不关闭 P5-F04
正式质量门禁。

## 固定输入

| 项目 | 值 |
|---|---|
| 数据集 | `/Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck` |
| 划分 | `interval`, `eval_interval=8`，219 train / 32 held-out |
| held-out 顺序 | `000001.jpg, 000009.jpg, ..., 000249.jpg`，Rust `frame_index` 为 `0, 8, ..., 248` |
| Rust 模型 | `.../ft8-q1-resident-noise-20261122.79gcgO/q1-packed-reseed/medium-3000/truck-medium/step-000003000.ply` |
| 模型 SHA-256 | `9ffb97b0ef2d6ad885b7fd1ebea4bc87dfd642815a263f11e23bb79abb29742f` |
| Rust 产物 | `.../medium-3000/truck-medium/metrics.json`，`steps_committed=3000`，`num_eval_images=32` |
| Rust model digest | `da1395f5faa04414804c726fca6266a4ebe4479b25f9cde8c25609677da60ead` |
| C++ 参考提交 | `9a24f09927944a795e7ba1bd8243a625bf419479` |
| C++ binary SHA-256 | `758dd0c02dabc1788fda8f0934844876d0b6515f25026c55842ef3cfc2a046d3` |

Rust 的 32 个视图来自已有受控训练产物。C++ 运行把同一个 PLY 作为
`--init-ply`，使用 `--num-iterations 0`，因此只执行初始化和最终 eval，
不会修改输入模型。C++ 输出的 `config.json` 记录了数据集、`interval=8`、
`num_iterations=0` 和精确的 `init_ply` 路径。

## 可复现命令

以下命令在 2026-12-07 的固定参考二进制上退出 0。ROOT 目录中的
`cpp-full.stdout.log`、`cpp-full.stderr.log`、`cpp-full.exit` 和
`cpp-same-model-full/metrics.json` 是本次运行产物。

```sh
ROOT=/Users/tfjiang/Projects/rust-spirula/artifacts/p5-f04-controlled-pair-20261207
DATA=/Users/tfjiang/Projects/spirula-benchmark-results/2026-11-01/source/tandt-truck
MODEL=/Users/tfjiang/Projects/rust-spirula/artifacts/ft8-q1-resident-noise-20261122.79gcgO/q1-packed-reseed/medium-3000/truck-medium/step-000003000.ply
/Users/tfjiang/Projects/spirula-studio/build/spirula train 3dgs \
  --data "$DATA" --eval-mode interval --eval-interval 8 \
  --disable-viewer true --num-iterations 0 \
  --output-dir-prefix "$ROOT" --output-dir-name cpp-same-model-full \
  --quality medium --init-ply "$MODEL" --init-ply-add-points false \
  --refine-every 0 --noise-lr 0 --noise-lr-final 0 --sh-degree 3 \
  --scene-center none --train-resolution-divisor 1 \
  --load-masks false --load-depths false --load-normals false \
  --max-screen-size-clip-hardness 1 --max-screen-size-penalty 0 \
  --split-batch false --background-mode color --background-color 0 0 0 \
  --cache-images cpu
```

C++ 的评估实现位于 `src/app/TrainerCore.cpp:1994-2354`。它重新解析
`split=eval`，按同一 `eval_mode` / `eval_interval` 生成留出集，逐视图运行
`engine_eval_forward`，并把 raw 与 colour-corrected 指标分别写入
`metrics.json`。本配对只比较 raw `l1`、`psnr`、`ssim`。`cc_*` 只作为参考
额外输出，不能与当前 Rust common telemetry 混用。

## 结果

| 指标 | Rust held-out telemetry | C++ 同 PLY eval | C++ - Rust |
|---|---:|---:|---:|
| `avg_l1` | 0.041993137 | 0.0419262 | -0.000066937 |
| `avg_psnr` | 23.688381 dB | 23.6941 dB | +0.005719 dB |
| `avg_ssim` | 0.8378843 | 0.838592 | +0.0007077 |
| 视图数 | 32 | 32 | 0 |

C++ 额外输出 `avg_cc_l1=0.0385995`、`avg_cc_psnr=24.0375`、
`avg_cc_ssim=0.837949`、`engine_vram=232.894 MB`。这些字段来自 C++
colour correction 和自身的设备采样，不能当作 Rust 的实测 GPU 峰值。

平均值接近不代表逐视图一致。本次按数组位置对齐后，raw 指标最大绝对差为
`l1=0.016881046`、`psnr=3.677568 dB`、`ssim=0.05607936`。这说明当前
配对足以证明同 split、同模型和来源绑定路径真实可执行，仍不足以证明渲染
数值等价或质量通过。

## 受控协议与边界

1. 在训练前冻结数据集根、图像排序、`eval_mode`、`eval_interval`、模型 PLY
   的 SHA-256、Rust metrics 产物和 C++ binary/reference commit。
2. 先核对 Rust metrics 的 `num_eval_images`、`frame_index` 集合和
   `model_digest`。再用同一个 PLY 启动 C++，只允许 `num_iterations=0`。
3. 读取两端的 raw per-view 数组和平均值。颜色校正指标单独保存，不能覆盖
   raw 质量结论。任何视图数、顺序、图像 ID 或模型 hash 不一致都标记为
   invalid pair。
4. 将 `training_elapsed`、`eval_elapsed`、阶段 telemetry 和 C++ 的
   `training_time` / `engine_vram` 分开记录。它们不构成跨实现 wall-clock
   或实际峰值内存门禁。

## 未验证项

- 这是一份 Truck 单模型、32 视图的受控配对。Truck 完整训练、bicycle、room
  和每场景三次同 seed 配对仍未执行。
- Rust metrics 来自 2026-11-22 的已保存训练产物，C++ eval 使用当前固定
  reference binary。当前 Rust 1.100 默认 medium 训练结果尚未用同一 PLY
  重新执行该协议。
- C++ `metrics.json` 不携带 image ID。当前协议依赖其固定 interval 解析顺序，
  因此正式门禁仍需在评估产物中显式发布并校验 image ID/name。
- 当前 common telemetry 的 bound 字段是准入上界，不是 allocator RSS 或
  驱动 VRAM 峰值。三场景资源峰值和完整 wall-clock 仍待 P5-F07。

因此本记录不改变 `docs/project-plan.md` 中 P5-F04 / P5-F07 的状态，也不把
单帧或单模型 telemetry 解释成完整质量门禁。
