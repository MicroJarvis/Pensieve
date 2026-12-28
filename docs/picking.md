# P3-E1-S3 拾取模式（#140）

## 调用边界

1. 对每个参与遮挡的资产取得[编辑锁和最新预览帧](edit-snapshot.md)。使用 `EditScheduler::pick_instance` 绑定租约、帧和可见节点。多个节点可以引用同一份资产。调用方提供与当前单模型视口一致的世界坐标点表，场景层级变换求值留给 P4。
2. 把当前 `ModelRequest::camera` 的结果传给 `PickQuery::new`。矩形左上角和宽高以物理像素计。光心、相机姿态、近远面和分辨率沿用整幅视口。单点查询的宽高为 1×1。
3. 调用 [application::picking::pick](../crates/pensieve-application/src/picking.rs)。返回值暂存所有来源的完整 `EditFrame`。接收时调用 `EditPicks::accept` 或 `EditPicks::accept_mode`，按原次序提交当前来源和查询。查询、节点、编辑帧、快照点版本或点表版本有任何变化都会拒收旧结果。写入仍走 #138 的 commit 校验。

`pensieve-editor::selection` 保留 `pensieve-viewport` 的选择契约。修改器求值器保持独立边界，不参与 GPU 拾取资源或快照校验。

## 实例选择与高亮（#141）

1. 在编辑会话中持有 [SelectionSet](../crates/pensieve-editor/src/selection.rs)。每次取得最新锁定帧后，对每个参与实例调用一次 `sync`。实例键沿用 `SceneNodeId`。换帧时只保留同一会话、同一资产中仍存活的稳定 ID，重新按当前行号打包。选择不改变共享资产的编辑侧表，子点也不会继承父点或复用行的实例选择。
2. [SelectionPanel](../crates/pensieve-ui/src/selection.rs) 的 `accept` 接收原始 `EditPicks`、查询和当前锁定来源。`apply_picks` 先用 #140 的 `accept_mode` 校验全部来源。运算范围是查询涉及的实例，未命中按空集处理，范围外实例不变。手工操作用 `apply` 传带完整版本的 `PointRef`。面板的 `show` 显示当前实例的数量，清空只作用于该实例。
3. [计算通道](../crates/pensieve-gpu/src/selection.wgsl) 对每个实例独立生成候选位图，每字 32 行，最低位对应首行。原子累加有效位的置位数，只回读 4 字节核对计数。所有候选成功后一起发布，任一失败保留原集。`read_words` 和 `published` 只用于诊断，当前锁内通过 `selected` 取稳定 ID。
4. 在 `DoubleBuffer::render` 的编码闭包中调用 `SelectionSet::render` 可绘制独立点中心预览。已有颜色附件可用 `overlay=true` 在原画面上叠加高亮。按实例局部变换及视锥投影，跳过隐藏行，[顶点着色器](../crates/pensieve-gpu/src/selection/highlight.wgsl) 直接读取原始行的 GPU 选择位。#140 的输入仍是世界坐标点表，调用方负责拾取与显示坐标一致。

在 macOS 运行 `cargo test -p pensieve-ui --test selection_metal --offline --locked -- --nocapture`，另在 `--` 前加 `--release` 复验优化构建。该测试断言真实 Metal 后端、逐字及逐位结果、独立实例、清空前后完整 RGBA、失败原子性与账本归零。

## 三种模式

[选择函数](../crates/pensieve-viewport/src/picking.rs)在同一张局部命中表上逐像素独立决策。`PickSelection.per_pixel` 保留行优先结果和空像素，`points` 按首次出现顺序对（资产、实例、stable_id）去重。各模式都只看到每像素前 K 个有效投影命中，K 由查询指定，范围为 1 至 64。超过 K 时不会再读取后方候选。近远面裁剪使用 f64 相机 Z。通过裁剪后只转换一次，槽位排序和命中表共用同一份 f32 深度 `Identity.depth`。槽位顺序为该深度升序、实例 ID 升序、stable_id 升序，与提交实例的先后无关。

- `VisibleOnly` 返回最近的可见点，每像素至多一个。
- `Through`（`XRay`）返回槽位内的所有投影命中。前景遮挡、透射率或贡献下溢到零都不会提前结束。隐藏行、未覆盖像素的点和空槽均排除。
- `Dominant`（`ByContribution`）在可见点中按单像素贡献降序取一个。贡献相等时，依次比较同一 f32 深度升序、实例 ID 升序、stable_id 升序。比较使用实际读回的 f32，不做近似并列。

可见点要同时满足两个条件。首先，按 Brush 规则，若更新后的透射率 `next_T = T × (1 − α) <= 1e-4`，则从当前点开始（含当前点）都标为 `Hit.occluded`，两个可见模式均排除。其次，公开阈值 `VISIBLE_CONTRIBUTION_THRESHOLD = 1.0f32 / 255.0` 作用于贡献 `C = T × α`。若 `C < 阈值` 则排除，`C >= 阈值` 则通过贡献检查。截断点即使贡献达标也不会被选中。

## 数据路径与读回限制

[Brush 适配层](../crates/pensieve-brush/src/viewer/picking.rs) 从同一份 `AssetPoints` 借用稳定 ID、参数和可见性。投影前跳过隐藏行，按视空间 Z 裁切和排序。与主渲染共用 Brush 投影，独立的[拾取 WGSL](../crates/pensieve-gpu/src/picking.wgsl) 每 32 个投影行写一个候选字，第二次派发只处理查询矩形内的像素中心。单点 α 上限为 0.999，α 低于 1/255 不占槽。通过支持范围检查后，即使已达遮挡截止也继续写槽，直至 K 个或遍历结束。

每槽保存资产、实例、稳定点号（各 64 位）、相机 Z、入射透射率 T 和原始贡献 C。T 和 C 均非负，在线路格式中各用一个 u32 存储，最高位分别记录占用和遮挡，低 31 位保留 f32 的指数和尾数。每像素的有效槽连续写入，预先清零的未写槽占用位为 0。[解码器](../crates/pensieve-gpu/src/picking.rs) 只在占用位为 0 时结束，去掉两个标志后恢复数值。

每次查询最多 4096 像素。映射字节数为 `width × height × K × 36`，超过 RGBA8 整帧的 1/16 则拒绝。无可投影行时读回 0 字节。只映射局部命中表，禁止整帧读回。

## 无窗 Metal 复验

在有锁定依赖缓存的 macOS 上运行 `bash tools/reverify_picking_modes.sh /path/to/clean/worktree`。可选第二参数指定已有的树外输出父目录。脚本每次新建临时子目录，归档副本按相邻的 `REVISION` 校验提交。命令和退出码见 `commands.tsv`。

[逐像素 f64 参考](../crates/pensieve-application/tests/picking.rs)核对 ID、遮挡、T 和 C，浮点绝对误差上限 3e-6。[模式夹具](../crates/pensieve-application/tests/picking/modes.rs)使用 640×480 相机，中心像素 (317,234)，稳定 ID 从 `0x5_0000_0000 + 1` 起，退休后缀 2，逆序压缩行。以下点号只列后缀，测试还核对资产与实例。

| 情形 | 输入与预期 |
| --- | --- |
| 前薄后厚 | 隐藏最近的 4，前点 3 的 α 为 0.1，后点 1 的 α 为 0.8。可见、穿透、主体分别得到 [3]、[3,1]、[1]。K=4 的 1×1 和 3×3 查询分别读取 144 和 1296 字节。 |
| 透射截止 | 依次输入 0.99、0.9999、0.8。第二点贡献超过阈值且触发截止，穿透得到 [1,3,4]，其余模式仅 [1]。 |
| 深层遮挡 | 22、66、67 行中隐藏 6，余下有效行数为 20、64、65。输入 0.9999，其中 22、67 行夹具的第 13 个有效点改为 0.004。K=64 时都读 2304 字节，穿透保留 20、64、64 个点，两种可见模式仅 [1]。 |
| 并列 | 0.2 与 0.25 在中心产生相等的 0.2 贡献。正逆提交分别验证深度优先和同深度较小实例优先，同实例同深度取 1。 |
| 深度舍入并列 | 世界 Y 依次为 1.5 和它的下一个 f32。相机 Z 为 2 和 2 + 2⁻²³，读回深度均为 2。将较小 ID 放在较远点，输入 α 分别为 0.25、0.2，按 ID 排序后贡献均为 0.2。跨实例穿透顺序为 [LEFT, RIGHT]，同实例为 [1, 3]，两个可见模式均取首项。每次读回 144 字节。 |
| 贡献边界 | 以阈值的前一个 f32 计算 logit，Metal sigmoid 回读恰等于阈值。前点 α=0.5、后点输入 2/255 时，后点实际贡献比阈值低一个 f32 间隔。两种情况逐位等值断言，另隔离后点验证可见模式均返回空。 |
| 背景与失效 | 2×2 空背景读 576 字节，全隐藏读零字节，三模式均为空。释放后重新加锁、提交删除再加锁均逐模式拒收旧结果，另检查失效租约和篡改的快照。 |
