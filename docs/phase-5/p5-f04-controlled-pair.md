# P5-F04 受控同 split/model 配对证据

日期：2026-12-07

2026-12-08 复核发现，下文 12-07 所用的二进制（SHA-256 `758dd0c0…`）
自报 `2026.9.24 (6b70e20)`。表中的 C++ commit 是当时的源码 checkout 身份。
此外，参考评估槽位顺序与 Rust 留出集索引顺序不同。保留原始记录供诊断。
后附 [12-08 逐图配对](#2026-12-08逐图配对与测量)给出重新核验的结果。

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

## 2026-12-08：逐图配对与测量

Rust 基线 `8fc2316` 加评估 diff。在 Apple M5 Max / macOS 27.2.1（26B131）
用 Metal 训练 Truck 两步（FP32、cap 64、SH3、seed 42），从第 2 步已提交 owner
保存 PLY 并评估 interval-8 的 32 帧。输入是 [FT0](ft0-direct-baseline.md)
核验过的 Truck 镜像。实际训练帧索引是 239、149，留出帧是 0、8、…、248。

| 身份 | 记录 |
|---|---|
| Rust release binary | `373ca0004027ab55e7b5151b2583ba4b22531dc8a2d042f94b41f35fa2d0e4ed` |
| Rust step 2 模型 digest | `5318965ee32ef110553ad4a8c5f0ba1194827d28c5e7d39ae9619e75163be5ad`，与保存事件相同 |
| PLY SHA-256 | `bc0ff69eb4f63a911c0e20b1b86929195bf38f4b931c57f82bc1cf559eb5d386` |
| Prepared / plan digest | `4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7` / `dc4314da71e77735411ed4593c00f13484487f715687ad58e6ceb4f6ca7c1934` |
| C++ binary | `2026.10.16 (9a24f09)`，`eb85cbe038c8794b98e9d8c8607bba3c7eb0c3e67ff026c91c3700a354890b89`，Vulkan/MoltenVK |

C++ 复用同一个 PLY，执行 0 步。归档的 C++ 二进制含已记录的采样 seed 转发接缝，
沿用其生产评估代码，未设置转发 seed。本次未重建 FT0 的无接缝二进制，
时长仅作诊断。FT0 的历史无接缝二进制 SHA-256 为
`a9e37b19bcede86cc3ec2b412023f0dfa57577ac3f24f1ac3acb8312e70a0d4c`。
构建身份见 [采样证据](sampling-order-evidence.md#5-原始证据索引)和 [FT0](ft0-direct-baseline.md)。

参考程序按实际评估顺序写入指标数组。使用 `eval-gt-*.png` 对照原始 JPEG 的
32×32 灰度缩略图，32 个槽位与 Rust `image_id` 一一匹配，其中 31 个位置不同。
已匹配 RMSE 最大 0.000893，第二候选 RMSE 最小 0.162386。
PNG 仅用于核对图像身份，指标取自各自量化前 float 路径的 `metrics.json`。

| 指标 | Rust Metal | 固定 C++ | 按 ID 配对的最大绝对差 |
|---|---:|---:|---:|
| `avg_l1` | 0.45202398 | 0.451609 | 0.00046032 |
| `avg_psnr` | 5.818058 | 5.82413 | 0.008297 |
| `avg_ssim` | 0.16279715 | 0.163119 | 0.00045743 |
| `avg_cc_l1` | 0.16723914 | 0.167251 | 0.0017729 |
| `avg_cc_psnr` | 13.455147 | 13.4538 | 0.0510135 |
| `avg_cc_ssim` | 0.46596834 | 0.466467 | 0.00083536 |

独立算术核对直接编译固定源码的 `EvalMetrics.cpp`。
13×17 RGB 用例覆盖有饱和通道的拟合和退化回退，三个 `cc_*` 指标的 f32 bits 均相等。
Rust 使用参考的五轮二次色彩校正、逐输出通道饱和筛选和相对 Cholesky 阈值。

### 数值向量的来源与复算

在干净的 C++ 源码 `9a24f09927944a795e7ba1bd8243a625bf419479` 上直接编译
`src/app/EvalMetrics.cpp`。编译器为 Apple Clang 21.0.0（`clang-2100.4.1.1`，
`arm64-apple-darwin27.2.0`）。

| 文件 | SHA-256 |
|---|---|
| `src/app/EvalMetrics.cpp` | `e724212c9d63a8df5719bfe6c9f8bf5cc5dfaf78e5adcbd5530d4e839a2d94a6` |
| `src/app/EvalMetrics.h` | `e3194765df3ca35d6529791577b65cdcf624fecc928df5455f85bd5b73bec5c0` |
| 以下 `cc-oracle.cpp` | `a736b6e8bc3a40b4044237e1494877591cb7f9ea8ceadac7ac5e2b1fbb5f1528` |

将下段保存为 `$EVIDENCE/cc-oracle.cpp`，保留最后一个换行符。
三个向量按 13×17×3 HWC 顺序生成。饱和向量的条件按代码中的先后顺序应用。

```cpp
#include "app/EvalMetrics.h"
#include <array>
#include <bit>
#include <cstdio>
#include <vector>

int main() {
    constexpr int width = 13, height = 17, channels = 3;
    constexpr int count = width * height * channels;
    for (int variant = 0; variant < 3; ++variant) {
        std::vector<float> pred(count), gt(count);
        for (int i = 0; i < count; ++i) {
            pred[i] = ((i * 17 + 3) % 53) / 52.0f;
            gt[i]   = ((i *  7 + 11) % 37) / 36.0f;
            if (variant == 1 && i % 17 == 0) pred[i] = 0.0f;
            if (variant == 1 && i % 19 == 0) gt[i] = 1.0f;
            if (variant == 1 && i % 31 == 1) pred[i] = 1.0f;
            if (variant == 2) pred[i] = std::array{0.25f, 0.5f, 0.75f}[i % 3];
        }
        auto cc = spirula::color_correct(pred.data(), gt.data(), width * height, channels);
        for (float value : {spirula::image_l1(cc.data(), gt.data(), count),
                            spirula::image_psnr(cc.data(), gt.data(), count),
                            spirula::image_ssim(cc.data(), gt.data(), height, width, channels)})
            std::printf("0x%08x %.9g ", std::bit_cast<unsigned>(value), value);
        std::puts("");
    }
}
```

```sh
git -C "$REFERENCE" rev-parse HEAD
git -C "$REFERENCE" status --short --untracked-files=no
shasum -a 256 "$REFERENCE/src/app/EvalMetrics.cpp" \
  "$REFERENCE/src/app/EvalMetrics.h" "$EVIDENCE/cc-oracle.cpp"
clang++ -std=c++20 -O2 -ffp-contract=off -I "$REFERENCE/src" \
  "$EVIDENCE/cc-oracle.cpp" "$REFERENCE/src/app/EvalMetrics.cpp" -o "$EVIDENCE/cc-oracle"
"$EVIDENCE/cc-oracle" | tee "$EVIDENCE/cc-oracle.log"
```

该命令使用串行归约（无 OpenMP）并关闭浮点乘加收缩。输出列依次为
`cc_l1`、`cc_psnr`、`cc_ssim` 的 f32 位模式。

| 输入 | cc_l1 | cc_psnr | cc_ssim |
|---|---|---|---|
| 基础非对称 | `0x3eac8b63` | `0x40f5fa48` | `0x3c31e880` |
| 饱和通道 | `0x3e8554b9` | `0x41205ae4` | `0x3dd8f2ad` |
| 退化通道 | `0x3e97aea8` | `0x410e5885` | `0x3c176d5d` |

Rust 的 `corrected_metrics_match_pinned_cpp_with_saturation_and_singular_channels`
逐位比较后两行，`ft7_common_metrics_match_pinned_cpp_on_asymmetric_image`
核对第一组的 raw 指标值。

### 逐图配对复算

配对使用 ImageMagick 7.1.2-18 Q16-HDRI aarch64 和 Node.js v25.8.1。
读取 C++ 的 `eval-gt-NNNNN.png` 作为槽位身份线索。每个缩略图与 Rust 留出集
全部 JPEG 缩略图计算归一化灰度 RMSE。原有匹配条件要求最佳 RMSE ≤0.01、次佳
与最佳的差 ≥0.02，以及 32 个槽位与 32 个唯一图像 ID 一一对应。
将下段保存为 `$EVIDENCE/compare-frames.mjs`。

```javascript
import { readFileSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

const [evidence, data, cppDirectory = 'cpp-truck-model-step2-images'] = process.argv.slice(2);
const cppRoot = resolve(evidence, cppDirectory);
const rust = JSON.parse(readFileSync(resolve(evidence, 'rust-truck-step2/metrics.json')));
const cpp = JSON.parse(readFileSync(resolve(cppRoot, 'metrics.json')));
const thumb = path => execFileSync('magick', [path, '-resize', '32x32!', '-colorspace', 'gray', '-depth', '8', 'gray:-']);
const distance = (left, right) => Math.sqrt(left.reduce((sum, byte, index) => sum + (byte - right[index]) ** 2, 0) / left.length) / 255;
const inputs = rust.per_view.map(view => ({ ...view, bytes: thumb(resolve(data, 'images', view.frame_id)) }));
const mapping = readdirSync(cppRoot).filter(file => /^eval-gt-\d+\.png$/.test(file)).sort().map(file => {
  const bytes = thumb(resolve(cppRoot, file));
  const [first, second] = inputs.map(view => ({ view, error: distance(view.bytes, bytes) })).sort((left, right) => left.error - right.error);
  if (first.error > 0.01 || second.error - first.error < 0.02) throw Error('ambiguous ' + file);
  const { frame_index, image_id, frame_id } = first.view;
  return { slot: +file.match(/\d+/)[0], frame_index, image_id, frame_id, rmse: first.error, second_rmse: second.error };
});
if (mapping.length !== 32 || new Set(mapping.map(view => view.image_id)).size !== 32) throw Error('split mismatch');
const metrics = Object.fromEntries(['l1', 'psnr', 'ssim', 'cc_l1', 'cc_psnr', 'cc_ssim'].map(key => [key, {
  cpp: cpp["avg_" + key], rust: rust["avg_" + key],
  max_abs_per_id: Math.max(...mapping.map(view => Math.abs(cpp[key][view.slot] - rust.per_view.find(row => row.image_id === view.image_id)[key]))),
}]));
console.log(JSON.stringify({ mapping, metrics }, null, 2));
```

```sh
node "$EVIDENCE/compare-frames.mjs" "$EVIDENCE" "$DATA" cpp-pinned-model-step2-images \
  > "$EVIDENCE/frame-mapping-pinned.json"
shasum -a 256 "$EVIDENCE/compare-frames.mjs" "$EVIDENCE/frame-mapping-pinned.json"
```

存档脚本 SHA-256 为 `0fc6ad2566ef59e04109cf6e253a0cc1a52b9a65670c9b54540e2968d35853a2`。
本次固定输出的映射 JSON SHA-256 为
`7a40111bca619c980b56b0786cde439d4f6a6d89b5ad7be3ceeffc181fc5f416`。
复跑时以重新匹配的映射为准，C++ 槽位可随加载顺序变化。

下表差值为 `C++ - Rust`，以两个 `metrics.json` 的保存值相减后保留八位小数。
所有数值差异按原值登记，平均主 PSNR 的 Rust − C++ 为 −0.006072 dB。

| C++ 槽位 | Rust frame_index | image_id | frame_id | L1 | PSNR | SSIM | cc_l1 | cc_psnr | cc_ssim |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 128 | 129 | 000129.jpg | -0.00043994 | 0.00582520 | 0.00026504 | -0.00091262 | 0.03880500 | 0.00042907 |
| 1 | 56 | 57 | 000057.jpg | -0.00043810 | 0.00594200 | 0.00024447 | -0.00010011 | 0.00052100 | 0.00039778 |
| 2 | 120 | 121 | 000121.jpg | -0.00042836 | 0.00548300 | 0.00024413 | -0.00010499 | 0.00095900 | 0.00056988 |
| 3 | 200 | 201 | 000201.jpg | -0.00043235 | 0.00580630 | 0.00028077 | -0.00053426 | 0.01727600 | 0.00044076 |
| 4 | 48 | 49 | 000049.jpg | -0.00041077 | 0.00592900 | 0.00026429 | -0.00000766 | 0.00125500 | 0.00054336 |
| 5 | 64 | 65 | 000065.jpg | -0.00042380 | 0.00554750 | 0.00024976 | -0.00007025 | 0.00066200 | 0.00053310 |
| 6 | 160 | 161 | 000161.jpg | -0.00040840 | 0.00531240 | 0.00025136 | -0.00003905 | -0.00110900 | 0.00083536 |
| 7 | 8 | 9 | 000009.jpg | -0.00044158 | 0.00714060 | 0.00033573 | 0.00023046 | -0.01207400 | 0.00020700 |
| 8 | 184 | 185 | 000185.jpg | -0.00040350 | 0.00637750 | 0.00036776 | 0.00028534 | -0.02235500 | 0.00077344 |
| 9 | 208 | 209 | 000209.jpg | -0.00043134 | 0.00829700 | 0.00034217 | 0.00001745 | -0.00054700 | 0.00053175 |
| 10 | 112 | 113 | 000113.jpg | -0.00042450 | 0.00569100 | 0.00029522 | 0.00003745 | 0.00289600 | 0.00045042 |
| 11 | 144 | 145 | 000145.jpg | -0.00040828 | 0.00719650 | 0.00037800 | -0.00002152 | 0.00075100 | 0.00045393 |
| 12 | 176 | 177 | 000177.jpg | -0.00039163 | 0.00593630 | 0.00034895 | -0.00023285 | 0.01219700 | 0.00060770 |
| 13 | 136 | 137 | 000137.jpg | -0.00046032 | 0.00679000 | 0.00027953 | -0.00015745 | 0.01246900 | 0.00081458 |
| 14 | 0 | 1 | 000001.jpg | -0.00043044 | 0.00664160 | 0.00032178 | 0.00024765 | -0.00258800 | 0.00071688 |
| 15 | 224 | 225 | 000225.jpg | -0.00043243 | 0.00612100 | 0.00028468 | -0.00002704 | -0.00044300 | 0.00042800 |
| 16 | 104 | 105 | 000105.jpg | -0.00038988 | 0.00469700 | 0.00025837 | -0.00000423 | 0.00049600 | 0.00043645 |
| 17 | 232 | 233 | 000233.jpg | -0.00043950 | 0.00507260 | 0.00022139 | -0.00028949 | 0.00420800 | 0.00026095 |
| 18 | 72 | 73 | 000073.jpg | -0.00037057 | 0.00607100 | 0.00043282 | 0.00012938 | -0.00719600 | 0.00081680 |
| 19 | 248 | 249 | 000249.jpg | -0.00040150 | 0.00499800 | 0.00026005 | -0.00009265 | 0.00012600 | 0.00065174 |
| 20 | 168 | 169 | 000169.jpg | -0.00037598 | 0.00668700 | 0.00045743 | 0.00003265 | 0.00509700 | 0.00064615 |
| 21 | 240 | 241 | 000241.jpg | -0.00039574 | 0.00567000 | 0.00033100 | -0.00011992 | -0.00069900 | 0.00068088 |
| 22 | 80 | 81 | 000081.jpg | -0.00038523 | 0.00478940 | 0.00025578 | 0.00004371 | -0.00350100 | 0.00022765 |
| 23 | 152 | 153 | 000153.jpg | -0.00041485 | 0.00539840 | 0.00037157 | -0.00015137 | -0.00400400 | 0.00071330 |
| 24 | 192 | 193 | 000193.jpg | -0.00039625 | 0.00682970 | 0.00043192 | -0.00001635 | -0.00015200 | 0.00080490 |
| 25 | 24 | 25 | 000025.jpg | -0.00038192 | 0.00602500 | 0.00032013 | 0.00007197 | -0.00571200 | 0.00074057 |
| 26 | 96 | 97 | 000097.jpg | -0.00040742 | 0.00582900 | 0.00035624 | 0.00010634 | -0.00512500 | 0.00026630 |
| 27 | 40 | 41 | 000041.jpg | -0.00043573 | 0.00691930 | 0.00029026 | 0.00005955 | -0.00152800 | 0.00049790 |
| 28 | 32 | 33 | 000033.jpg | -0.00040536 | 0.00599300 | 0.00034530 | 0.00017130 | -0.01126700 | 0.00017174 |
| 29 | 16 | 17 | 000017.jpg | -0.00044754 | 0.00784800 | 0.00032975 | 0.00001157 | -0.00228000 | 0.00034473 |
| 30 | 216 | 217 | 000217.jpg | -0.00042830 | 0.00602930 | 0.00044452 | 0.00005841 | -0.00822050 | 0.00005103 |
| 31 | 88 | 89 | 000089.jpg | -0.00038885 | 0.00550550 | 0.00042989 | 0.00177290 | -0.05101350 | -0.00009770 |

### 提交步字段

- `logical_step` 来自训练 owner 的 `NativeFp32StepLifecycle`。它记录已提交模型的
  逻辑训练位置，为非负 `i32`。fresh owner 从 0 开始，首次更新成功后为 1。
- `steps_committed` 为同一 owner 的采样 trace 提交计数 `u64`。
  worker 用该字段判断终点并编号产物。失败或取消在提交前发生时，两个字段均保持上次提交值。
- 本次从 fresh owner 开始，保存和评估均绑定逻辑步 2、trace 提交计数 2。
  C++ 的 0 步是 PLY 加载后的本次训练步数，PLY 的 Rust 来源仍是已提交步 2。
  训练阶段使用的最后一个零基步索引为 1。恢复时须核对采样 trace 和生命周期
  分别保存的提交位置，两者在当前同一模型边界上应一致。

### 资源测量来源

- Rust 汇总 loader 调用 114.854 ms、渲染与回读及浮点像素准备 491.928 ms、
  指标 3995.802 ms，指标临时 Vec 容量峰值 6,845,168 B，交付解码 RGB8
  51,315,264 B。RGB8 payload 表示 loader 交付量，物理磁盘读取量待测。
- GPU ledger 记录 eval 期间上传 51,798,352 B、读回 598,863,184 B、160 次提交。
  `eval_accounted_peak_bytes` 仅在 eval 期间刷新 context ledger 的历史峰值时
  填写，值为 eval 后观察到的**绝对** context ledger high-water。只比较前后峰值
  是否上升。`allocated_bytes` 单独记录 eval 期间账本累计分配字节的增量。
  此处没有评估专属的独立峰值，也没有驱动 VRAM 读数。
  本次 context high-water 前后均为 246,085,240 B，所以值为 `null`。
  使用全新 Metal context 的回归测得 ledger 峰值并验证资源释放。
- Rust host/GPU 准入上界为 184,302,200 / 51,748,080 B。独立运行进程的
  `/usr/bin/time -lp` 最大 RSS 为 Rust 483,278,848 B、C++ 1,058,078,720 B。
  RSS 包含整个进程。Metal 驱动的 eval 专属物理占用待测。

### 评估结果与发布预算

上述 Truck 记录的 host 数值来自逐帧 owner 上界。当前 `HeldOutEvaluated`
保留原有 JSON 字段，并增加以下主机侧核算字段。

| 字段 | 核算范围 |
|---|---|
| `host_view_peak_bound_bytes` | owner 逐帧渲染与评分的最大 host 上界，与旧汇总值范围一致。逐帧的 `host_peak_bound_bytes` 沿用同一口径。 |
| `host_result_bound_bytes` | 结果向量、各视图拥有的名称，以及 `metrics.json` 路径的容量上界。桥接层已预留事件本体和保存产物空间。 |
| `host_publish_peak_bound_bytes` | owner 和静止 loader 的保留 payload、结果容量以及序列化 JSON 所需的缓冲上界。atomic publisher 借用该缓冲写出。 |
| 顶层 `host_peak_bound_bytes` | 逐帧 owner 上界加结果容量、发布上界两者中的最大值。 |

评估入口在分配结果前校验结果容量，再把剩余预算交给 owner。评分结束后先用相同
的 JSON 格式化逻辑计数，检验发布阶段的上界后再分配缓冲并原子替换文件。
记账范围为对应阶段的有效载荷，文件系统路径与原子发布内部元数据、分配器开销、
以及外部回调自己保留的副本处于该范围之外。预算拒绝保留已有文件内容。

### 复跑短测

`EVIDENCE` 指向本 worktree 的 `artifacts/p5-f04-20261208/`，`DATA` 指向已核验的 Truck。
`CPP` 指向采样接缝归档的 `q1-matched-first-launch-300.XGCBPc/cpp-a/spirula`。
`FT3_CONFIG` 为 FT3 的 `ft3-truck-diagnostic-config.json`。

```sh
mkdir -p "$EVIDENCE"
jq --arg out "$EVIDENCE" '. + {output_dir_prefix:$out,
  output_dir_name:"rust-truck-step2",steps_per_save:2,cache_images:"cpu",
  eval_lpips:false,disable_viewer:true,apply_loss_for_mask:false,scene_center:"none"}' \
  "$FT3_CONFIG" > "$EVIDENCE/rust-config.json"
cargo build --offline --release -p spirula-cli --bin spirula
/usr/bin/time -lp target/release/spirula train --dataset "$DATA" \
  --config "$EVIDENCE/rust-config.json" --steps 2 --seed 42 \
  --eval-mode interval --eval-interval 8 --memory-budget-mib 4096 \
  > "$EVIDENCE/rust.stdout.jsonl" 2> "$EVIDENCE/rust.stderr.log"
MODEL="$EVIDENCE/rust-truck-step2/step-000000002.ply"
"$CPP" --version
shasum -a 256 "$CPP" target/release/spirula "$MODEL" "$EVIDENCE/rust-config.json"
/usr/bin/time -lp "$CPP" train 3dgs --data "$DATA" --quality medium \
  --eval-mode interval --eval-interval 8 --disable-viewer true --num-iterations 0 \
  --output-dir-prefix "$EVIDENCE" --output-dir-name cpp-pinned-model-step2-images \
  --init-ply "$MODEL" --init-ply-add-points false --refine-every 0 \
  --noise-lr 0 --noise-lr-final 0 --sh-degree 3 --scene-center none \
  --train-resolution-divisor 1 --load-masks false --load-depths false --load-normals false \
  --max-screen-size-clip-hardness 1 --max-screen-size-penalty 0 --split-batch false \
  --background-mode color --background-color 0 0 0 --cache-images cpu \
  --exif-orientation none --warp-to-pinhole false --warp-spherical-to-pinhole false \
  --image-color-gamut Rec.709 --image-color-is-linear false \
  --splat-color-gamut Rec.709 --splat-color-is-linear false --use-bilateral-grid false \
  --use-bilateral-grid-for-geometry false --use-ppisp false --quantization-level 0 \
  --eval-lpips false --save-eval-images true \
  > "$EVIDENCE/cpp-pinned.stdout.log" 2> "$EVIDENCE/cpp-pinned.stderr.log"
```

原始日志、退出码（两端均为 0）、`cc-oracle.cpp` 及 `frame-mapping-pinned.json`
保存在此目录。源文件和模型用记录的 SHA-256 复核。

### Rust 1.100 验证

从本文提取 C++ 和 JavaScript 代码后复算。三组向量输出与原始 oracle 输出逐字节一致，
32 项槽位映射、缩略图误差与逐图差值汇总也与归档映射 JSON 完全相同。

```sh
export RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin
export SPIRULA_REQUIRE_RENDER_GPU=1
export SPIRULA_FIXTURES="$PWD/fixtures"
export SPIRULA_REFERENCE_REPO="$REFERENCE"
unset CARGO_TARGET_DIR
cargo fmt --all -- --check
cargo test --offline -p spirula-train --lib native_common_metrics -- --nocapture
cargo test --offline -p spirula-train --lib native_eval_metrics -- --nocapture
cargo test --offline -p spirula-application --lib endpoint_eval_tests -- --nocapture
cargo run --offline -p spirula-xtask -- verify
```

Rust 1.100.0 格式检查通过，common metrics、PSNR、endpoint 分别通过 2、12、12 项。
完整 `verify` 通过 9 项检查，用时 253.2 s。上述命令均退出 0，日志为
`rust-1.100-focused.log` 和 `rust-1.100-verify.log`。
先前使用共享 target 的两个打包测试曾失败，默认 target 的完整复跑已覆盖两项。
该次失败和先前的定向复跑分别记录在 `verify.log` 和 `package-rerun.log`。

### 三场景重复配对协议

| 场景 | 可用输入与复测前置条件 |
|---|---|
| Tanks & Temples Truck | 现有 Truck 镜像、251 帧与 219/32 interval-8 划分。复用 FT0 的来源记录及 255 个文件的 SHA-256。当前短测为原 JPEG 尺寸 979×546。 |
| Mip-NeRF 360 bicycle | 本次工作区尚无冻结输入。取得完整室外场景并记录归档来源和许可，按共同配置预检 COLMAP/图像目录、真实尺寸与 train/eval IDs，核验两端都支持有效预处理。 |
| Mip-NeRF 360 room | 本次工作区尚无冻结输入。同样核验室内场景完整性、相机和图像目录、源文件散列、图像解码及共同切分，再分别锁定有效配置和预算。 |

正式计时需要两端可验证的生产 release 构建、同机及目标 GPU 后端、足够的主机／GPU
内存与产物空间。跨实现的有效配置、训练步数与 LR horizon、评估与保存频率需要等价。
每场景在开跑前冻结三组配对 seed，并证明两端生产路径实际消费的随机种子和输入顺序；
C++ 的时间 seed 和异步加载顺序尚需补齐控制证据。短测用的 seed 转发归档保留为诊断构建。
正式运行使用独立的新输出目录，顺序执行。无额外 PNG、调试回读等活动的正式墙钟
从进程启动到保存、评估和 GPU 排空后退出。单独执行槽位身份核验并保存其结果。

1. 为 Truck、Mip-NeRF 360 bicycle、room 分别冻结输入来源、许可、逐文件
   SHA-256、相机与预处理、分辨率、eval 成员的 ID/名称、有效配置、随机控制、
   步数、保存与评估频率。Truck 可复用 FT0 输入清单，bicycle 和 room 仍需准入。
2. 每场景先做一次同 PLY、零步 C++ 的 eval 对照。按 image ID 验证同一 split、
   committed step 和导出的模型 hash。用参考 GT 文件核查 C++ 槽位映射；任何缺图、
   重图、颜色链不一致或无法唯一映射都标记为无效。
3. 按 [S25/S26](spirula-3dgs-execution-tasks.md#7-第六批s23s27覆盖审计及质量耗时验收)
   每场景预排至少三组同 seed、等工作量的正式 release 配对。同机交替顺序执行，
   记录冷暖缓存、生产态端点、原始日志、退出码、输入/二进制/产物 hashes。
   随机控制缺失时单独登记该次证据，不计入同 seed 样本。
4. 每组留存 float raw 与 `cc_*` 逐图指标，并独立复算场景均值。保留每组主 PSNR、
   端到端 wall time、分段时长、RSS、测量来源、GPU ledger 与预算上界。
   分场景按原门禁验收逐对及均值，三场景完整重复与默认工作量仍待执行。
