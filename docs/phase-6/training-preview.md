# 训练结果到 Slint 展示的首条路径

这是第一个 milestone 的早期垂直切片，建立在 P5-F02 的真实 GPU 训练 API
之上。`spirula-application::produce_training_frame_once` 负责加载 COLMAP
数据集、运行配置的 GPU steps，并把最终 `CompositeImage` 转成 `PresentedFrame`。
application 只向 UI 暴露 host RGBA8、尺寸和复制/同步证据。

`spirula-ui` 的 `spirula-training-preview` 二进制在后台线程调用该 application
入口，将 `PresentedFrame` 通过既有 `image_from_presented_frame` 转成 Slint
`Image`，然后设置窗口属性。UI 不解析数据集、不创建 GPU pipeline，也不持有
`GpuContext`。命令行参数为 `<colmap-dataset> [steps] [batch-size] [checkpoint-path] [resume]`，默认 1/1；普通模式传入 checkpoint path 会在训练完成后原子保存恢复快照，末尾增加 `resume` 会从该快照恢复并重新生成 UI 帧。训练命令、
暂停/停止、checkpoint 和连续进度仍待后续接入。

Metal 证据：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p
spirula-application --test training_presentation -- --nocapture`，tiny COLMAP
fixture 1 step 通过；返回 RGBA8 长度与尺寸一致，包含 `training-step` 同步点。
`cargo check -p spirula-ui --bin spirula-training-preview` 通过。该证据证明
加载→GPU step→最终 host frame→Slint Image 的数据路径，不宣称真实 wgpu
surface present。

CLI 同一入口：

```sh
spirula train --dataset <colmap-dir> --steps 10 --batch-size 1 \
  --out result.png --checkpoint train.json
spirula train --dataset <colmap-dir> --steps 10 --batch-size 1 \
  --out resumed.png --checkpoint train.json --resume
```

CLI 使用 application training bridge 和同一 checkpoint 格式；不会复制训练
算法。训练 PNG 的 RGBA→RGB8 编码与原子发布由 application 编排其
`spirula-io` 依赖（`produce_training_png_*` / `publish_training_frame_png`）；
CLI 只传 dataset/steps/batch/output/checkpoint/resume 并展示返回的元数据，
不持有 `spirula-io` normal dependency。UI 仍走既有 `produce_training_frame_*`
host 帧路径。tiny COLMAP 的真实 Metal smoke 已生成 `64×48` RGB PNG，并成功
执行 resume 输出。

2026-11-01 S00 前置边界修正：CLI 移除 normal `spirula-io` 依赖；application
在分配 RGB staging 前检查尺寸、精确 RGBA 长度、预算与取消，并复用既有
PNG 原子发布。PNG 边界回归 6/6、CLI 输出回归 2/2；Apple M5 Max / Metal，
`SPIRULA_REFERENCE_REPO` 固定参考且 `SPIRULA_REQUIRE_RENDER_GPU=1` 的完整
verify 两轮通过，分别 8/8（155.8 s、102.7 s）。审查后的注释/测试计时清理
另经上述 8 个 focused tests、clippy 和 diff 检查通过。

独立 CLI smoke：1 步训练保存、新进程同 plan 恢复均输出 64×48 RGB8 PNG；
将 `--steps` 从 1 改为 2 的恢复被现有 plan digest 拒绝，未生成 PNG。
这只验证现有输出委托/拒绝语义，不证明 N+M 连续训练恢复。help/capabilities
仍有旧的 train unavailable 文案，完整配置/生命周期与文案同步留在 P6-F02。
P5-F02 保持当前，未提前完成 P5/P6 功能。
