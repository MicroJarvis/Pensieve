# P4-E1-S3 合并模型和撤销（#166）

## 编辑入口

为一个 Viewer 保留一个 `pensieve_editor::MergeHistory::new(&viewer)`。在求值前用 `viewer.merge_target(node)` 记录参与者的资产版本、换版代次、实例状态与父组。每个实例调用 `EditCommandHistory::merge_input`，传入对应的已发布编辑会话、租约、预览帧、目标和显示用的求值 Arc。用 `history.execute(&mut viewer, &brush, fresh_asset_id, &inputs)` 提交。提交期间借用会话和编辑器，调用方可在提交后释放锁。单实例修改器历史由原有编辑器按节点管理，撤销时将其当前求值重新绑定到恢复的节点，避免在合并资产上二次应用。

合并需要至少两个不同的可见实例。组仅控制层级和显隐。按节点 ID、源稳定 ID 升序收集原始掩码和求值结果均可见的点。空结果、过期输入或已用资产 ID 拒绝。复用交付烘焙的 gather 和有限值验证、#165 的仿射协方差分解、颜色及透明度修改器的 SH 和 logit 算法。按场景渲染约定保留世界空间方向基，低阶 SH 向最高阶补零。实例 tint 与 opacity 写入参数，浮点舍入可能产生量化差异。新实例放在 Models 根组下，使用单位变换和默认外观。原分组、未参与实例及所有源参数保持原样。

## 版本和重放

- `Origin::Merge` 记录按资产去重的全部来源版本。通过 `viewer.resolve(version)` 的 `merge_map()` 查询每个新 ID 的 `source` 和来源三元组的 `merged`。普通上传最多使用前 u32::MAX 个编号。Viewer 在此范围之上单调发号，撤销、分支剪枝和 GC 均不回退。一个连续有序数组支持 O(1) 正查和 O(log N) 反查，跟随 Host 版本计费和回收。
- #165 渲染和拾取在 FP32 深度相等时使用原节点、原稳定 ID 排序，保留与未参与节点之间的遮挡顺序。命中报告新身份。合并结果的额外实例使用各自的新节点顺序。仅余合并节点时仍走统一排序。
- `history.undo(&mut viewer)` 和 `history.redo(&mut viewer)` 使用 CommandHistory 暂存步骤。命令只留参与节点、版本、父组、焦点、实例状态及每版本一个 History 引用。临时 Project 只含图元数据，校验边后原子替换，失败不推进游标。重做复用版本及 GPU 驻留。剪枝或释放历史后调用 `viewer.collect()` 回收无人持有的版本。
- `history.storage()` 的 entries 是已用槽，spare 是备用槽。commands 为实际装箱大小，labels 和 nested 统计标签、节点向量、名称和引用向量容量。总量按 Rust 请求的容量计，排除分配器私有开销、临时工作区、版本数据和既有目录令牌。固定名称长度下单条记录随节点数线性增长。

在 macOS Metal 运行 `RUST_TEST_THREADS=1 cargo test --workspace --offline --locked --test merge_models_undo_metal -- --nocapture`，另加 `--release` 复测。验证合并、三轮重放、单节点渲染、独占引用、剪枝回收、负例和不同规模记录。范围为当前编辑会话，未增加跨会话历史序列化或 Studio 按钮。
