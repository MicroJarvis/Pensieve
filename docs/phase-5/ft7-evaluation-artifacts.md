# FT7 留出评估与模型产物

## 参考证据

固定参考 `9a24f09927944a795e7ba1bd8243a625bf419479`。FT0 的 [Truck 原生运行](ft0-direct-baseline.md)
输出 32 帧共同划分的 `metrics.json`、`step-000030000.ckpt/splat.ply` 和 `state.tar`。
`TrainerCore.cpp::train` 在下一次更新前按已完成步数保存，`steps_per_save=0`
关闭保存，负值仅终态，正值周期及终态。`TrainerCore.cpp::evaluate` 使用完整 SH、夹紧
预测 RGB 后按图计算指标。`EvalMetrics.cpp` 使用 double 累加和 float 输出。SSIM 是
11×11、σ=1.5 的 separable reflect Gaussian，按图和通道平均，保留边界输出。
`SplatPly.cpp::splat_ply_put_rest` 将存储的系数优先 RGB 转为通道优先。

## Rust 配置化入口

`spirula train` 使用已准入的 `split.eval` 原顺序逐帧评估末步提交模型。评估使用全量
已存储 SH、预测 clamp 和解码 RGB8 GT，复用只读的 indexed decode/render。训练 sampler
只消费 `split.train`。评估包含未做颜色校正的 L1/PSNR/SSIM，场景平均是逐图 float
结果的 double 算术平均再转 float。发布路径是 `metrics.json` 和同内容的
`HeldOutEvaluated` 事件。结果绑定 `steps_committed` 和 `model_digest`。
`--diagnostic-eval-index` 保留单帧 PSNR 诊断语义。空留出集跳过评估。

`output_dir_prefix` 与 `output_dir_name` 选择新运行目录。空名称使用数据集名、Unix 纳秒
和进程 ID，已有目录会拒绝。`steps_per_save` 按参考节奏写入 `step-NNNNNNNNN.ply`，
`ArtifactSaved` 记录提交步数、模型 digest、路径及保存耗时。最终步只写一次。
开启 PLY 保存时，入口在首步前使用写入器的同一文件大小公式检查 512 MiB
文件上限。启用 refinement 时按已分配容量预检，否则按当前活跃数量预检。
`save_only_latest_checkpoint=true` 在新 PLY 发布后清理本次运行前一份 PLY。
`StepCommitted` 提供训练进度，`HeldOutEvaluated` 分别报告训练和评估耗时，训练计时扣除
周期保存。指标结果按帧保留，不保留预测或 GT 图像。SSIM scratch 为 11 行五通道
double moments。PLY 流式写入临时文件并原子发布，保留所有已提交的有效模型行。

## 范围与验收

本切片的 PLY 具有参考 full-SH 布局且保留 Rust 活动行。参考完整 checkpoint 另有
低 opacity / dead scale 导出筛选和 `state.tar`。Rust 当前提供模型产物，完整
checkpoint、恢复、SB 导出、评估图片和颜色校正指标继续开放。
`spirula-io` 的原生 PLY 读取入口保留全阶 SH，SH3 写入、读回和再次写入
有逐字节回归测试。固定 pin 的生产 `read_splat_ply` 在 CPU 独立探针中
读取 Rust 生成的 SH3 PLY，精确还原 45 个系数。

## Truck Metal 集成验证

2026-11-18 在原尺寸 Truck 上启用 q1、RGB appearance、interval-8 全留出集、
`steps_per_save=2`，关闭增长与 noise，顺序完成 4 步训练。第 2 和第 4 步
均发布 PLY。32 张评估图平均 PSNR 8.356455 dB，SSIM 0.30480456。最终
PLY 的事件和 `metrics.json` 指向同一步与同一模型摘要。

固定 C++ CLI 用 `--init-ply` 读取 Rust 第 4 步导出的 PLY，实际初始化
136029 行且无点云回填，完成 1 步并退出 0。配置、二进制摘要和原始日志见
`artifacts/worktree-evidence-20261122/ft7-truck-codex/`。完整 30000 步质量门禁由 FT8 验收。

参考数值 fixture 直接编译固定 pin 的 `src/app/EvalMetrics.cpp`，输入 13×17 RGB，
展平 channel 索引 `i` 后使用 `((i*17+3)%53)/52.0f` 和
`((i*7+11)%37)/36.0f`。原生输出 L1 `0.337000936`、PSNR `7.68680191`、
SSIM `0.010858655`。Rust CPU 专项覆盖对应数值、SH 排布、发布失败时旧文件完整性、
留出划分、跨两次提交的产物来源及最终文件与评估 digest 一致性。

`CARGO_BUILD_JOBS=2 cargo test --offline --target aarch64-apple-darwin -p spirula-io
-p spirula-train -p spirula-application --lib ft7_` 的 3 个 CPU 专项测试通过。
