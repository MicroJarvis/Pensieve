# P5-F04 窄切片：held-out 评估分段 telemetry

## 范围

本切片把现有 common held-out owner endpoint 的阶段来源写入真实产物。它覆盖
RGB8 读入、渲染与像素准备、L1/PSNR/SSIM 计算三个 host 墙钟分段，并发布每视图
与聚合值。每次评估同时发布评估前置计算出的 host/GPU payload bound。训练仍只
消费 `split.train`，评估仍在最后一个 committed model 上只读消费 `split.eval`。

本切片没有实现颜色校正指标、allocator/RSS 或驱动 VRAM 采样、C++ 完整质量配对、
三场景归档，也没有改变 P5-F04 或 P5-F07 的状态。`*_peak_bound_bytes` 的字段名
明确表示准入上界。

当前设备上可执行的最小同 split/model 配对和边界记录见
[受控配对证据](p5-f04-controlled-pair.md)。该配对只把已有 Rust PLY 交给 C++
做 0 步 eval，平均 raw 指标用于来源核对，不能替代正式质量门禁。

## 代码与输出

- `spirula-train::NativeEvalTelemetry` 在 owner 内按阶段采集纳秒级 host 时长，并
  绑定当前 view 的 `NativeFixedViewBounds`。
- `spirula-application::HeldOutEvaluation` 将 per-view telemetry 聚合为
  `io_elapsed_ns`、`render_elapsed_ns`、`metric_elapsed_ns`、
  `host_peak_bound_bytes` 和 `gpu_peak_bound_bytes`。同一 JSON 行写入事件和
  `metrics.json`，避免事件与磁盘产物出现不同来源。
- 现有训练隔离、模型 digest、取消与失败语义不变。

## 验证

`cargo test -p spirula-application --lib endpoint_eval_tests -- --nocapture`
通过 7/7。多帧 CPU common eval 测试解析事件和 `metrics.json`，检查每视图字段、
聚合求和/最大值以及正值。该测试同时保留 held-out 不训练、同 committed state
独立复算、篡改拒绝、取消和 GPU 失败回收覆盖。

`cargo check -p spirula-application -p spirula-train` 通过。完整 workspace verify
仍由主线收口，本切片不把预估 bound 当作实际三场景资源峰值。
