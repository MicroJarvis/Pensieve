# S16：已提交原生模型的单留出帧只读评估

P5-F02 保持当前。本切片将 prepared held-out 帧、当前 committed 原生模型、
CPU/真实 GPU forward 和已验收 PSNR 算术接成一个同步只读入口。
它是明确受限的 fixed-view 诊断，不完成 S16/P5-F04，不切换默认 worker，
不声称默认训练策略、正式场景质量或完整训练耗时已达标。

## 固定参考行为

Pin `9a24f09927944a795e7ba1bd8243a625bf419479`：

| 原版入口 | 行为与 Rust 对应 |
|---|---|
| `TrainerCore.cpp:2234,2244` | eval 使用配置的完整 SH degree，调用 eval forward；不使用当前训练 warmup degree |
| `EngineDataManager.cpp:552–578` | 安装一份 eval batch，仅 forward，不更新梯度/optimizer |
| `EngineForward.cpp:475–486` | background、颜色编码和受 flags 控制的 appearance 仍属于真实 forward 链；不能仅因读取了参数就忽略 |
| `TrainerCore.cpp:2269` | 只在指标上游把 prediction clamp 到 [0,1]；不 clamp GT |
| `rgb_format.slang:33` | U8 RGB→float 用 `/255.0f` |
| `EvalMetrics.cpp:68`、`TrainerCore.cpp:2320+` | double SSE/MSE→逐图 f32 PSNR，逐图等权 double 平均→f32；沿用[指标 oracle](native-eval-metrics.md) |

新增 consumer 没有修改参考源码或引入参考运行时。已有 NativeRenderer/颜色基函数
及原版 metric golden 提供各 seam 数值证据；新增测试验证真实 owner 消费，不能
替代完整原版 eval/默认 appearance 的端到端 golden。

## 已实现的输入与入口

`NativeModelOwnerStep::{fixed_view_bounds,evaluate_fixed_view_cpu,evaluate_fixed_view_gpu}`
接受 dataset index，**不接受外部 prediction/GT/model 配对**：

- 必须位于 owner 绑定数据的 eval split，且不在 train split；拒绝空/越界/重叠。
- 借用当前 committed model，不克隆完整参数或 moments，不推进 sampler/trace/ages，
  不调用训练 loss/backward/update。同步借用期间 Rust 所有权阻止可变训练。
- 当前仅 admitted undistorted pinhole、full stored SH/SB、明确非线性 Rec.709/sRGB
  image==splat、黑色固定背景、无 appearance/auxiliary/warp/rescale。
  要求 `image_color_gamut=Rec.709`、`image_color_is_linear=false`，防止把未实现的
  文件颜色推断当作已消费；原版 `TrainerCore.cpp:1010+` 会从 EXR/TIFF 采纳声明。
- PPISP、bilateral grid/geometry grid、mask/depth/normal、EXIF orient/apply、
  warp/deblur、非单位分辨率及其它背景明确拒绝。不是默默执行不同的配置。
- IO 对同一 verified encoded buffer 解码，记录 decoder 的 native RGB8 输出类型。
  由灰度、RGBA、16-bit/float 转来的 RGB8 不进入本 eval。该标识不是所有 codec 与
  C++ decoder 的逐像素 parity 证明；JPEG/文件元数据完整一致性仍是输入阶段门禁。
- prediction 转成 f32 前后均要求有限，然后 clamp；NaN/Infinity 不通过 min/max
  被隐藏。GT 为已验证 RGB8 `/255`，不回读 PNG 计算指标、不量化 prediction。

返回 `NativeFixedViewEval` 包含 dataset prepared digest、plan digest、model identity、
logical step、trace committed step、frame index/image ID、camera、完整 SH degree、
checked metrics 和 payload bounds。来源属于当前已提交模型，区别于 raw raster
诊断的 pre-update source。成功前检查取消，失败不发布半个结果。

## Indexed IO 与生命周期

`BoundedDatasetLoader::read_indexed` 复用现有 prepared cache/decode 队列，
不创建或改变训练 sampler。返回 `IndexedRgbFrame` 的 Arc 共享只读 RGB8，
避免 cache→返回图像的全量复制。元数据仍从不可变 prepared dataset 读取。

索引、RGB 上界、单帧 decode reservation 在排队前检查。新增检查修复 eval 帧
单独大于 in-flight cap 时可能一直当 backpressure 等待的问题。cache 按实际 Vec
capacity 计数；共享返回图在 eviction 后仍归调用者持有。历史 `next/next_batch`
接口保留 owned Vec，复制改成 fallible reserve 与每 64 KiB 取消检查。

同 owner 只有一个同步 eval reader：try-lock operation guard 拒绝并发 eval，
不增加 application session 状态机。它使单个 pinned image 的预算假设成立。
公开 indexed IO 若同时保留多帧，调用者必须另外计入每份 eviction 后仍存活的 pin；
不能把单帧 bound 当作任意数量 caller retention 的上界。

prepared cache 命中返回已验证的原始内容；文件稍后变化不会改写已有 cache。
cache miss 会再次核对 hash/长度，变更返回 IntegrityMismatch。这是已有
[prepared identity](prepared-dataset.md) 语义，不是实时文件监视或文件系统锁。

## 资源与故障

令 C 为 loader cache cap、D 为 in-flight decode cap、P 为像素数、F 为
NativeRenderBounds.forward_host_peak、R 为 retained forward bound、M 为单图
metric preflight、I 为复制 identity strings 字节、O 为现有 owner payload：

- indexed loader bound `L=2*C+D`：cache、最多一份 evicted pin、正在解码数据。
- float pred+GT=`24*P`；操作峰值 `E=max(F,R+24*P+M+I)`。
- 总 host admission `O+L+E`；O 包含 model、lifecycle、trace、旧 raw/raster scores。
- GPU bound 复用 NativeRenderBounds，dispatch 前按 caller 与 owner cap 的较小值
  检查。CPU 不分配 GPU；仍提供 renderer 的 hypothetical shape bound。
- decode 完成后使用实际 forward、Vec/String capacity 核对剩余预算。所有新增大
  payload reserve fallible；不在运行后上调准入上界。returned retention 只统计
  metrics/ID Vec/String，不把已释放的 forward/float images 算成驻留结果。

账本不含借用的 parsed scene/immutable metadata、inline structs、Arc control blocks、
queue/map bookkeeping、decoder/allocator/driver 私有内存、worker 栈或 OS RSS。
loader D 使用已有 encoded+max(decoded,64 KiB) payload reservation；不伪称整个
图像库内部无额外分配。此处是明确的 payload 预算，不是进程 RSS 上界。

新转换每 1024 pixels、identity/hash/renderer 的既有 chunk 边界和返回前检查取消。
native decoding 调用内部仍不是可抢占的。OOM/submit/accepted timeout 沿用 GPU
pending ownership；settle 后重试。eval 成功/失败不改变 model、moments、ages、
sampler 顺序/cursor/epoch、trace commit 或 raw/raster score 发布。

## 验证与限制

- 实际 prepared train+2 held-out（不同 image bytes/ID/camera）→真实 owner step→
  CPU/GPU eval；当前 7/7 训练侧专项、9/9 IO 测试通过。
- CPU/GPU PSNR 当前样本逐位相同；更新后 model digest、source step、frame/camera
  与结果绑定。改写尚未 cache 的 held-out encoded bytes 明确 IntegrityMismatch。
- 非零 higher-SH 测试区分 eval full degree 与训练 active degree0。
- exact / one-byte-short host、GPU budget；invalid/train-only index；并发 reader；
  颜色/appearance/metadata 路径拒绝；shape/nonfinite/clamp；逐转换 checkpoint cancel。
- 真实 GPU OOM/submit/accepted timeout→settle→retry，owner 完整状态逐次不变；
  每次成功释放 accounted resources。
- 161×119 / 65 sources：host bound 8,093,096 B；GPU bound 1,907,408 B；
  新 eval context accounted peak 1,239,696 B，return current=0；CPU/GPU PSNR delta0。
  冷调用 42.27 ms，包含编译、host pack、同步/readback，**不是训练性能基准**。
- 独立非退化受控模型继续一步，param/m1/m2 已观察差最大 3.5762787e-7，未放宽
  原有 `2e-5+3e-5*abs(reference)`。每个 owner 的 eval 前后状态比较为精确不变。
- 初始各向同性双 GPU run 对照失败（quaternion 约 7.78e-4），失败日志保留；它
  与此前[退化轨迹审计](isotropic-update-evidence.md)一致，但本切片没有新增实验
  证明每一项根因。也不以非退化测试关闭默认种子的跨运行/恢复轨迹门禁。
- fmt、train/io 全 targets/features clippy 通过。完整 required-GPU verify **8/8（231.3 s）**；
  workspace tests 221.9 s；fixtures 100 / 8 formats；docs 75 features / 104 files /
  643 links / 26 error codes。命令：`SPIRULA_FIXTURES=<worktree>/fixtures
  SPIRULA_REFERENCE_REPO=<reference> SPIRULA_REQUIRE_RENDER_GPU=1
  cargo run -p spirula-xtask -- verify`。最后新增的输入拒绝回归另行纳入 7/7 focused
  重跑；没有在完整检查后修改生产行为。
- 证据归档：`2026-11-05/native-fixed-view-eval-20261105T120642`，保存固定源码片段、候选代码/diff、
  专项/完整日志、各向同性失败与受控非退化结果、父级原版数值证据摘要及 manifest。

仍需：reference 同帧完整 eval golden、appearance/颜色/codec 输入 parity、多帧
正式指标与 endpoint 选择、应用/CLI consumer、默认 worker/full training，以及
Truck/bicycle/room 至少三次配对的 PSNR 和完整 wall time 验收。
