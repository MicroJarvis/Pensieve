# PLY 导出契约（P2-E4-S2，#135）

`BrushViewer::export_asset` 和 `BrushViewer::export_ply` 接受一个已发布版本的只读 `PointSnapshot`，再通过锁定版本的 `brush_serde::splat_to_ply` 写出标准 PLY。`AssetPoints::snapshot_at` 在导出前克隆完整快照，因此导出期间不会观察后续编辑、训练提交或增密事件。

## 坐标与单位

`PlyExportOptions::units_per_meter` 是目标文件中的单位数与源模型一米的比值。该比例同时作用于位置和高斯尺度。`up_axis` 使用显式有符号轴，默认值是 `-Z`。`world_frame` 默认是右手系、X 向右、Y 向下、Z 向前。导出头部保存格式版本、单位、轴向、资产 ID 和快照的拓扑与数据代次。

## 有意丢失的状态

PLY 顶点只携带 Brush 参数。头部会声明外部字段损失，包括稳定点 ID、编辑侧表、优化器状态和增密拓扑历史。PLY 因此不能作为精确续训输入，导出接口把 `exact training resume` 标记为 `forbidden`，`validate_for_exact_training_resume` 会拒收该误用。导出的文件可用于标准 PLY 读入和渲染初始化，不能恢复项目身份、编辑映射或优化器轨迹。

## 原子发布与取消

导出先在目标目录创建唯一临时文件，按块检查 `Cancellation`，写完后 `sync_all`，最后用同目录 `rename` 发布。取消、编码失败、路径失败或替换失败都会删除临时文件，已有目标保持原样。目标目录必须已经存在，导出不会创建父目录，也不会留下未完成的 PLY。

## 验收边界

单树测试使用已有 `BrushPly` 解析器重新读入导出文件，核对点数、位置、SH 系数和透明度。一阶 SH 使用 K=4，每通道 4 个系数，每点包含 3 个 DC 和 9 个 rest 系数。四阶 SH 使用 K=25。Brush 导出会按上游约定归一化四元数，测试不把这项派生变化当作参数续训保证。格式级精度由二进制小端 FP32 保持，单位缩放产生的浮点结果按 FP32 格式容差比较。
