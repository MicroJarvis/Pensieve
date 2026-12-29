# P4-E1-S2 多实例视口与拾取（#165）

Studio 普通视口、Click 模式和 Headless 导出使用 `Viewer::viewport_request`。单个默认实例保留原驻留快速路径。比较资产版本、矩形、套索、笔刷和世界工具仍使用 `Viewer::request` 隔离活动节点。单模型契约见 [#114](single-model-viewport.md) 和 [#140](picking.md)。

## 场景帧

1. 用 `Viewer::scene_request` 冻结有效节点，包含层级组开关和各实例状态。即使活动节点不可见，其他可见节点仍参与。直接使用 Project 时，`ModelRequest::from_instances` 接收已按组开关过滤的节点遍历，检查实例显隐并拒绝重复 ID。
2. 按节点调用 `with_instance_evaluated`，可为同源实例绑定不同的求值发布。请求相等性按发布 Arc 身份判断。使用 `with_camera` 指定标定相机，或使用 `with_navigation` 按可见世界空间高斯包围盒取景。
3. `BrushViewer::render`、`render_selection` 和 `export_rgb` 使用同一路径。用已完成帧的请求和 `render_selection` 返回的相机构造 `PickQuery`，传给 `BrushViewer::pick_scene`，再用 `pensieve_viewport::picking::select` 选择模式。相机不匹配或求值源过期时拒绝。Studio 点击使用所有可见节点计算遮挡，只把活动实例的命中写进其锁定选集。
4. 空帧清为透明，拾取返回空像素。查询保留 #140 的区域和 Top-K 预算，画面没有 K 上限。

## 精度与资源

先求值修改器，再对中心和完整协方差应用实例仿射（包括反射），仅原始和求值后都可见的行参与。使用世界中心的相机轴向深度，f64 裁剪，转为命中表报告的 f32 后由近到远排序。等深按 SceneNodeId 和 StablePointId 各自升序。实例遍历下标、资产 ID、上传行号与提交次序不参与比较。

Brush 分别投影各实例，按全局排名散写九通道投影，RGB 和不透明度乘以实例覆盖值。源参数驻留按资产共享。写时复制仅替换改动的字段，局部投影、索引和散写排名随命令完成释放。全局投影每点 36 B，显示的 16×16 分区各保存每 32 点一个 u32 覆盖字，按排名从低位到高位扫描。超出设备缓冲绑定上限或账本预算会拒绝该帧。

显示和拾取共用 WGSL 椭圆包围盒与像素中心取样。令 a 为不透明度乘高斯权重后上限 0.999 的值。低于 1/255 不覆盖。T 从 1 开始，每层贡献 T×a，后续透射率为 T×(1−a)。后续透射率 ≤ 1e−4 时该层及更远层不计入颜色。场景帧用 FP32 累积预乘颜色，最后一次量化至 RGBA8Unorm。VisibleFrontmost 取贡献达到 1/255 的首个有效层，DepthFiltered 取达到阈值的最大有效贡献，AllProjected 保留覆盖层（含被遮挡层，受 K 限制）。

## 无窗验收

在 Apple Silicon Metal 运行 `cargo test --offline --locked -p pensieve-brush --test unified_depth_sort_metal -- --nocapture`，再加 `--release` 重跑。测试读取显示附件并核对导出，用独立 f64 投影与合成对照全帧和重叠区，另比较两种逐模型错误合成、交换节点顺序、镜像实例、同源身份、修改器与释放账本。该合成小场景用于正确性验收，未测百万点性能。
