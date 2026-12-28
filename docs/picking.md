# P3-E1-S2 局部拾取通道（#139）

## 调用边界

1. 对每个参与遮挡的资产取得 [编辑锁和最新预览帧](edit-snapshot.md)。使用 `EditScheduler::pick_instance` 绑定租约、帧和可见节点。多个节点可以引用同一份资产。调用方提供与当前单模型视口一致的世界坐标点表，场景层级变换求值留给 P4。
2. 把当前 `ModelRequest::camera` 的结果传给 `PickQuery::new`。矩形左上角和宽高以物理像素计。光心、相机姿态、近远面和分辨率沿用整幅视口。单点查询的宽高为 1×1。
3. 调用 [application::picking::pick](../crates/pensieve-application/src/picking.rs)。返回值暂存所有来源的完整 EditFrame。接收时调用 `EditPicks::accept`，按原次序提交当前来源和查询。若期间已释放借用，则需重新验证各租约并获取来源。任何一个来源更换帧、资产、节点或快照，或查询发生变化，都不能接收旧结果。写入仍走 #138 的 commit 校验。

## 数据路径

[Brush 适配层](../crates/pensieve-brush/src/viewer/picking.rs) 从同一份 AssetPoints 借用稳定 ID、参数和可见性。先跳过不可见行，再按视空间 Z 裁切、排序。颜色绘制从远到近，同深度按行号升序。拾取反转整个顺序，多实例同深度按节点号、行号降序。与主渲染共用 Model::project 及 Brush project_visible，按查询创建临时投影，独立于颜色附件。当前锁定会话提供主机点表，排序和紧凑参数上传每次查询各执行一次。

[WGSL](../crates/pensieve-gpu/src/picking.wgsl) 对每 32 个投影行写一个候选字。椭圆包围盒采用 viewer.wgsl 的 `ceil(sqrt(2 ln(255 α) diag(Q⁻¹))) + 1`，中心在屏幕外的高斯也可能覆盖查询。第二次派发只处理矩形内的像素中心，按位序遍历候选。单点 alpha 上限 0.999，低于 1/255 则跳过。与 Brush rasterize 一致，若更新后的透射率不超过 1e-4，在写入该点之前结束。每个非空槽存资产、实例、稳定点号（各 64 位）、相机 Z、入射透射率 T 和贡献 Tα。槽按深度顺序保留前 K 个，供后续选择模式使用。

每次查询最多 4096 像素，每像素 1 至 64 槽。映射字节数为宽 × 高 × K × 36，超过 RGBA8 整帧的 1/16 则拒绝查询。无可投影行直接返回零读回。结果按矩形行优先排列，不映射投影、候选位图或颜色纹理。[无窗 Metal 回归](../crates/pensieve-application/tests/picking.rs) 用独立的双精度针孔投影、协方差与合成逐像素核对，绝对误差上限 3e-6。
