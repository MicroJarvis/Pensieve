# 单击拾取（#142）

在 Studio 导入 PLY，打开工具栏的 **Select**，等模型显示后用主键单击。左键拖动仍环绕，右键或中键拖动平移，滚轮缩放。点击工具栏、视口外部、未完成帧或拖动不会触发选择。隐藏或切换实例会保留各自的选择。

选择面板默认使用 Visible 和 Replace。Visible 取贡献达到阈值的最近可见点，Dominant 取可见点中贡献最大的点，Through 取局部命中表内的全部点。沿用 #139 单像素上限 64 个槽，读回量不超过整帧 RGBA8 的 1/16。极小窗口无法容纳一个槽时拒绝查询。

| 操作 | 有命中 | 空命中 |
| --- | --- | --- |
| Replace | 替换 | 清空 |
| Union | 并集 | 保留 |
| Subtract | 移除命中点 | 保留 |
| Intersect | 交集 | 清空 |
| Clear 按钮 | 无须查询，清空活动实例 | 同左 |

当前 Studio 一次预览一个未经修改器求值的实例。选择锁共享已上传的只读点表，按实例维护稳定 ID 和 GPU 位图。切换场景或关闭工具时释放锁。高亮叠加到完成的原始图像上，下一次绘制从原始模型重新生成。计数来自已发布的活动集合。

`tool.last_record()` 返回会话内的结构化 ClickRecord。它保存实际相机、编辑帧、实例、像素对齐的视口、DPI 和操作。单击还保存逻辑坐标、物理像素、拾取模式与集合运算。调用 `tool.replay(gpu, brush, record)` 会重新验证上下文、重算像素并执行 GPU 查询。仅原显示帧及锁有效期间可回放。新帧、版本变化、实例切换或重新加锁都会拒绝旧记录。记录不跨进程持久化。

在 macOS 上运行无窗实测，并在 `--` 之前加上 `--release` 重验优化构建。

    cargo test -p pensieve-ui --offline --locked --test click_metal -- --exact headless_metal_click_pick --nocapture
