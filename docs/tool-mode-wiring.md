# 编辑训练检查点与双入口回放（#163）

## 打开与切换

使用 [RunStore](retrain-branch.md) 的项目训练目录。目录中需有对应的 run-N 和已保存的 step-K.bin（K 大于零）。Studio 的 **Edit Run** 可以直接填写目录、Run、步号、实例和相机，也可指定 [JSON 脚本](../tests/tool_mode/script.json) 载入完整校准及命令。打开后可以手动操作，也可以按 Replay script 从当前状态逐步执行。样例使用测试生成的 Run 10 第 1 步。换项目时请同步替换相机、点 ID 和输出 ID。

~~~sh
cargo build --locked --offline -p pensieve-cli -p pensieve-studio
./target/debug/pensieve-cli edit "$TRAINING_DIR" --script "$SCRIPT_JSON"
./target/debug/pensieve-studio
~~~

- Running 取自 EditScheduler 的步边界状态。Pause 确认暂停后仍只读。Lock snapshot 取得新租约才允许写入。完成最后一步的检查点直接进入待锁状态。Return 撤销租约，保留同会话历史。返回主视图会关闭会话并释放目录锁。要保留编辑结果，请先发布或再训练。
- 入口固定当前训练器及其检查点。宿主也可在 Run::step 与下一步之间用 with_run 借用已保存的活跃 Run。编辑期间不能推进优化器。独立打开检查点不会启动后台训练。旧版 Training 合成预览没有可持久化的 RunStore 检查点，保持只读。
- 每次打开绑定一个实例。源空间为训练资产坐标，实例使用单位变换。视口按相机投影绘制通过可见性和裁剪检查的中心点，用球谐颜色和不透明度着色，金环表示选中。屏幕输入按显示比例转换成相机图像的物理像素。Click 使用高斯贡献，Rectangle、Lasso 和 Brush 使用原工具的中心投影与遮挡规则。按 Esc 或右键取消拖动。
- 节点的 Selected 作用域冻结执行时的稳定 ID。选中已有节点可回填参数。更改 Node ID 后可增加独立节点。Index 从零计。Sort by stage 执行 §6.1 稳定排序。Undo、Redo 和 Seek 共用增量历史，新的编辑会截断 redo。
- Publish 将模型及来源映射写到训练目录下的新文件夹。Retrain 继承源学习率设置，使用新步数、Run 和资产 ID，创建独立的第 0 步训练器并校验来源封存。后续训练从新 Run 恢复。禁止覆盖已有输出。

## 脚本与结果

顶层字段为 run、step、instance、view、commands。view 给出像素宽高、PINHOLE 的 fx/fy/cx/cy、世界到相机的 WXYZ 四元数和平移、近远裁剪面。格式见 [Action](../crates/pensieve-editor/src/workspace/mod.rs) 和 [Tool](../crates/pensieve-editor/src/workspace/tools.rs)。无参命令用字符串，带参命令用命令名作为对象的唯一键。命令包含 State、Pause、Lock、Return、Select、Add、Update、Remove、Scope、Enable、Stack、Reorder、SortDefault、Undo、Redo、Seek、Deliver 和 Retrain。

CLI 标准输出为一行 JSON。steps 记录每次执行后的状态。出错时退出码为 1，index 从零计，message 给出原因，final 为停止时的真实状态。每条命令独立提交，已成功的步骤保留。比较使用检查点、参数、稳定 ID、版本和历史摘要，省略进程局部的会话编号。选区同时返回稳定 ID 和设备位图。交付和分支步骤还返回来源映射、烘焙平面或血缘、封存与初始化维度。完整读回及哈希会增加大模型回放开销。

~~~sh
RUST_TEST_THREADS=1 cargo test --offline --locked -p pensieve-studio --test tool_mode_wiring_metal -- --nocapture
PENSIEVE_WIRING_EVIDENCE="$PWD/target/replay" RUST_TEST_THREADS=1 cargo test --offline --locked -p pensieve-cli --test tool_mode_cli -- --nocapture
~~~

第二条命令保存可复制的 source 训练目录、脚本、两个入口的原始结果和对照表。请将 source 复制到空闲位置再运行样例。成功后同目录再次回放会在首个已存在的交付目录处被拒绝。
