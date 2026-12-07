# S16/S21 先行：原生 owner 终点留出评估

P5-F02 保持当前。这条窄路径把[已提交模型只读评估](native-fixed-view-eval.md)
接入现有 application owner loop 和 opt-in CLI；不完成 S16/P5-F04 或完整训练策略。

## 参考行为与边界

固定参考 pin `9a24f09927944a795e7ba1bd8243a625bf419479`：
`TrainerCore.cpp:2234,2244,2269,2320+` 的完整 SH eval forward、指标上游 clamp、
逐图 f32 PSNR 和场景 double 平均规则沿用下层已验收 consumer；
`EngineDataManager.cpp:552–578` 的 eval batch 不执行训练更新。
本次不修改参考、不引入参考运行时，也不新增数值算法或容差。

- `run_native_owner_bridge_with_eval` 接受已准入 request 和一个 eval index，
  初始化 owner 一次，在首步前调用 `fixed_view_bounds`，最终提交后对同一 owner eval。
- `run_native_owner_bridge_from_dataset_with_eval` 经现有 COLMAP loader，先从
  train/validation 删除选中帧并将 eval split 设为该帧，然后 prepare、生成 plan。
  index 是加载器按文件名排序后的零基帧索引，不是 COLMAP image ID。
- FT1 共同划分：`NativeOwnerDatasetOptions` / CLI `--eval-mode` + 可选
  `--eval-interval` 复用 IO `ColmapLoadConfig` 的 interval/fraction/filename 规则，
  在 PreparedDataset 身份与 TrainPlan 准入之前生效；与 `--eval-index` 互斥。
  `interval` 使用 `split=all` 保留留出帧于 prepared 数据集，训练只消费 train 索引。
  不得用单帧 `--eval-index` 冒充 interval-8。
- FT1 原图尺寸：COLMAP emit 用流式 header probe（计入单帧临时 `ParseMem` 后释放）
  拟合帧 W/H 与轴内参。仅当探测尺寸各轴 ≤ 重建元数据时采纳探测尺寸；任一轴更大
  时返回 `UnimplementedOption`（C++ 会 clamp 后再缩放解码像素，原生 RGB loader
  不重采样且拒绝 reserved/decoded 不一致）。不提供 divisor/downscale 表面。
- CLI 诊断：`spirula train-native-owner --dataset <colmap-dir> --steps <n>
  [--eval-index <index> | --eval-mode all|fraction|interval|filename [--eval-interval <n>]]
  [--seed <n>]`。无这些选项的既有入口和函数签名保留。
- CLI 正式入口：`spirula train --dataset <colmap-dir> [--config <json>]
  [--steps <n>] [--seed <n>]
  [--eval-mode all|fraction|interval|filename [--eval-interval <n>]]`
  （无 `--out`/`--checkpoint`/`--resume`）。走配置化原生路由；默认 medium 当前
  在分配前拒绝未实现字段，不冒充可跑通。历史 `train --out` 不变。
- 诊断 config（仅 `train-native-owner` / `--eval-index` 路径）明确采用已支持的非线性 Rec.709 RGB8、黑背景、无 appearance/
  auxiliary/warp/EXIF 操作；保留原 CLI 的 cap32、SH1、FP32/nonfused 和非渐进
  限制。该诊断入口不能表达默认 medium；正式 `train` 也不再把历史 schema5 SH0
  估计器当作 native 生命周期上界。
  FT1 输入切片的[契约与入口记录](ft1-input-split.md)仍在未合入 worktree；
  FT0 冻结于 `bf62618`。此处显式留出规则不是参考默认 split/cache 策略等价证明。
  原始无位姿图片不获支持。
- UI/session mailbox 仍走既有无 eval 请求，snapshot 不存储本次指标；不另建 session
  状态机，不新增 CLI→IO/GPU/train 依赖。UI eval 和正式多帧/多场景评估仍开放。

## 事件、终态和输出

成功：`Started → N×StepCommitted → Evaluated → Finished`。评估发生在实际最后
一个 committed model 上，full SH 不受训练 active SH warmup 限制。
`Evaluated` 包含 prepared/plan/model digest、logical/committed step、frame index、
image ID/name、相机尺寸/内参/列主序旋转/平移、PSNR、两段耗时和 payload bounds。
不含预测或 GT 像素。正无穷 PSNR 编码为 JSON 字符串 `"+Infinity"`；其它指标为
有限 JSON 数值。digest 是来源身份，不把模型参数复制进事件。

common held-out 产物的 `HeldOutEvaluated` 和 `metrics.json` 现在附带每视图及聚合
的 `io_elapsed_ns`、`render_elapsed_ns`、`metric_elapsed_ns`，并附带
`host_peak_bound_bytes` 与 `gpu_peak_bound_bytes`。三个 elapsed 字段是 owner 侧
的墙钟分段，分别覆盖 RGB8 读取、渲染/像素准备和 L1/PSNR/SSIM 计算。bound
字段来自评估前置准入，表达允许的 host/GPU payload 上界，不等同于 allocator RSS
或驱动 VRAM 峰值。聚合 elapsed 对留出帧求和，资源 bound 取最大值。

请求评估失败或取消时只发一个 Failed/Cancelled，不先发 Finished，不发布失败的
metric；首步前的不支持/索引/预算拒绝没有 StepCommitted。metric callback 中请求
取消时允许先有 Evaluated，随后 Cancelled。预启动错误可直接返回 DomainError。

CLI 使用既有有界 OutputSink：enqueue 失败请求 cancel，最终检查 flush/shutdown/
drops；输出失败返回 WriteFailed/exit1。SIGINT 优先返回130。正常输出恰好一个
终态；断管/满队列可能只有部分 JSON lines，不能保证终态送达，也不补造第二个
Failed。任意 application callback 由调用方保证响应；该同步 API 不承诺任意用户
callback 都非阻塞。JSON serialization 和 sink queue 有各自所有权，不计进 owner
payload budget。

## 预算与释放

运行前对 `max_steps+3` 个 inline event slots 做 checked/fallible exact reserve，
再加 Started identity String payload，从 owner host cap 扣除；超预算在 Started 前拒绝。
Evaluated 的 metrics/identity retention 已包含在下层 fixed-view bound 中，且之后不再
执行训练步。enum inline 存储避免单独 Box 分配。该 payload 预算不含外部借用的
request、错误诊断文本/源链、callback、JSON、OS/allocator/driver 私有内存，不是 RSS。

成功步与 eval 释放自己的 GPU payload；失败的 accepted timeout 可保留 submission。
bridge 结束时在自有 context 上尝试最多30s settle，再 teardown，保留原始终态错误。
不能把驱动持续超时情况下的 teardown 称为已观察到的同步归零；测试的注入 timeout
在 settle 后 accounted current=0。初始化/CPU/IO/同步的时间包含在 bridge training
计时内，路径加载/plan 不在其中；这不是用于最终 wall-time 对比的计时口径。

## 验证

- application endpoint 专项 7/7：CPU 同 committed state 独立下层复算，指标/模型
  digest 完全相同；真实 GPU source binding；尚未 cache 的 held-out 文件变化；
  invalid/train/out-of-range index、取消和 transcript budget；eval 阶段真实 GPU
  submit/OOM/accepted timeout，无成功 metric/Finished，settle 后 current=0。
- 原桥接兼容 7/7；CLI 专项 5/5：正常 opt-in 两步、留出/来源字段、非法参数/单帧
  拒绝、帮助和旧 unavailable 声明。成功输出全部用 JSON parser 检查。
- common held-out 事件和 `metrics.json` 的分段计时、host/GPU bound 字段由 endpoint
  测试检查为正值，并验证聚合结果与每视图字段同时发布。
- 曾发现 fixture 的 `held.png` 排在 `train.png` 前，导致测试误以为 index1 是 held；
  改为显式 `a-train.png`/`z-held.png`，并检查 image ID/name，未改生产排序规则。
- application/CLI all-target/all-feature clippy 通过。
- 完整 required-GPU verify **8/8（235.5 s）**，workspace tests 225.1 s；
  fixtures 100 / 8 formats；docs 75 features / 105 files / 652 links / 26 error codes。
  命令：`SPIRULA_FIXTURES=<worktree>/fixtures SPIRULA_REFERENCE_REPO=<reference>
  SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`。
- 独立真实子进程逐行 JSON 解析：正常2步 exit0，选中 `z-held.png`/imageID2；
  断管 exit1/WriteFailed；stdout 不消费造成背压后 exit1/WriteFailed（只收到107个
  committed 事件，无 metric）；首个 committed 后 SIGINT→Cancelled/exit130。
  这4种输出路径均有原始 stdout/stderr。不同 run 的模型/PSNR 不作逐位等同声明。
- 证据 artifact：`2026-11-05/native-endpoint-eval-20261105T043200`，包括候选 diff/
  新文件、参考源码、专项/完整日志、独立脚本/数据/JSON 输出及 manifest。

原版默认 appearance、颜色/codec 完整等价、多帧正式指标、默认量化/fused、
refinement、checkpoint/恢复、UI metric，以及 Truck/bicycle/room 三次配对的
最终 PSNR 和完整 wall time 仍未完成。

## FT3 配置化入口

正式 `spirula train` 可用 `--diagnostic-eval-index` 评估已有划分中的单个留出帧。
参数和 Truck 对照见 [FT3 原生训练 worker](ft3-native-training-worker.md)。
