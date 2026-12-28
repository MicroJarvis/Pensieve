# P3-E1-S3 拾取模式（#140）

## 调用边界

1. 对每个参与遮挡的资产取得[编辑锁和最新预览帧](edit-snapshot.md)。使用 `EditScheduler::pick_instance` 绑定租约、帧和可见节点。多个节点可以引用同一份资产。调用方提供与当前单模型视口一致的世界坐标点表，场景层级变换求值留给 P4。
2. 把当前 `ModelRequest::camera` 的结果传给 `PickQuery::new`。矩形左上角和宽高以物理像素计。光心、相机姿态、近远面和分辨率沿用整幅视口。单点查询的宽高为 1×1。
3. 调用 [application::picking::pick](../crates/pensieve-application/src/picking.rs)。返回值暂存所有来源的完整 `EditFrame`。接收时调用 `EditPicks::accept` 或 `EditPicks::accept_mode`，按原次序提交当前来源和查询。查询、节点、编辑帧、快照点版本或点表版本有任何变化都会拒收旧结果。写入仍走 #138 的 commit 校验。

`pensieve-editor::selection` 只转发 `pensieve-viewport` 的选择契约。修改器求值器保持独立边界，不参与 GPU 拾取资源或快照校验。

## 三种模式

模式由 `PickingMode` 表示，返回 `PickSelection`。`points` 是按查询矩形行优先去重后的稳定点身份，`per_pixel` 保留每个像素的选择结果。

- `VisibleOnly` 逐像素扫描最近候选，返回第一个满足 `contribution >= VISIBLE_CONTRIBUTION_THRESHOLD` 的点。阈值是公开常量 `1.0 / 255.0`，边界通过，严格小于边界的贡献被排除。透射率截断后的点贡献低于该阈值，也会被排除。
- `Through` 返回投影区域内的全部命中候选，包含位于完全遮挡点之后的候选。隐藏点在投影前就被排除，快照或锁版本失配在 GPU 派发前和接收时均拒收。单像素最多返回 `Region::slots` 个槽位，当前上限是 64。超过上限的候选不进入结果。
- `Dominant` 只考虑达到同一阈值的候选，按单像素 `contribution` 降序选择主体。贡献并列时依次按相机深度更近、实例 ID 升序、stable_id 升序选择。它可以选择深度更远的点。

GPU 槽位自身按深度升序排列。深度并列时按实例 ID 升序、stable_id 升序排列。模式比较和结果去重都使用确定性顺序。

## 数据路径与读回限制

[Brush 适配层](../crates/pensieve-brush/src/viewer/picking.rs) 从同一份 `AssetPoints` 借用稳定 ID、参数和可见性。先跳过不可见行，再按视空间 Z 裁切和排序。投影和合成使用与主渲染相同的局部 WGSL 通道，独立于颜色附件。每个候选保存资产、实例、稳定点号、相机 Z、入射透射率 T 和贡献 Tα。

[WGSL](../crates/pensieve-gpu/src/picking.wgsl) 对每 32 个投影行写一个候选字，第二次派发只处理查询矩形内的像素中心。椭圆支持、单点 alpha 下限 `1 / 255` 和 alpha 上限 `0.999` 与 Brush rasterize 一致。局部合成仍计算透射率，但保留槽位上限内的全部候选，让 Through 能穿过完全遮挡点。模式在局部读回后应用公开阈值。

每次查询最多 4096 像素，每像素 1 至 64 槽。映射字节数固定为 `width × height × slots × 36`，并且不得超过 RGBA8 整帧的 1/16。无可投影行只返回零读回。结果按矩形行优先排列，不映射投影、候选位图或颜色纹理，严禁整帧读回。

[无窗 Metal 回归](../crates/pensieve-application/tests/picking.rs) 使用独立的双精度针孔投影、协方差与合成逐像素核对。测试覆盖前薄后厚、完全遮挡、正逆输入顺序、同贡献并列、空背景、单点和矩形查询、隐藏点、阈值边界、快照或锁版本失配、槽位上限和读回体积。
