# P1-E3-S3 场景树与属性联动（#116）

## 操作

在默认准入通过的机器运行 `cargo run --offline --locked -p pensieve-studio`。拖入普通 3DGS PLY。第一次成功后，树中会出现 Models → Imports → 文件名。窗口宽度小于 720 逻辑点时，用 Scene 按钮展开合并的场景与属性栏。宽窗口的左右面板可调整宽度。

- 点击名称选中节点。右侧只读显示节点 ID、类型、名称、本地开关和有效可见性。模型还显示资产 ID、来源名称、点数、每通道 SH 系数数目、参数字节数、拓扑及数据版本。
- 点击模型切换中央单模型预览。选择分组保留上次预览的模型，左栏 Preview 显示其节点 ID。V 和工具栏 Visible 只控制预览实例。树中每项左边的复选框控制自己的开关，变暗表示自身或上级关闭。关掉上级后，即使点击其中的模型也只会显示清屏结果。重新打开上级会保留所有子项各自的开关。
- 后续成功导入和 + Group 使用完成时选中的组，选中模型时使用其父组。R 重开会分配新资产。已加载实例留在同一场景。失败时顶部显示文件名与原因，悬停可看截断的文字。加载中可用 Esc 取消。
- 此阶段沿用 [#114](single-model-viewport.md) 的单模型共享纹理和 [#115](free-camera.md) 的相机。多模型合成、分组开关持久化和工程编辑不在本阶段范围内。

## 复验

使用已有离线缓存、Rust 1.100.0、Python 3.11+、LLDB 和 Apple Silicon macOS 的 Metal 窗口会话。从仓库根目录或无 Git 的独立源码副本执行以下命令。

```sh
python3 -B tools/recheck_scene.py
python3 -B tools/recheck_navigation.py
python3 -B tools/recheck_viewport.py
python3 -B benchmarks/zero_copy.py --purpose internal-training --regression
cargo fmt --all -- --check
```

Git 树另运行 `git diff --check 6fc41df44759bd4e2e6eab1e21c033d84c53799b`。最后一个 Python 命令覆盖两种构建的七组门禁、正负控、离线锁定全工作区全目标 check/test/clippy 和文档测试。默认构建禁止 brush-train、lpips 和已知权重。内部特性仅限事项 173 本机合成验证，`lpips_loss_weight=0.0`，禁止加载权重、外发、打包、安装或再分发。

[场景专项](../tools/recheck_scene.py) 每次重新准入并启动 [Metal 探针](../apps/studio/tests/metal/scene.rs)。真实 Native → Studio 输入、后台加载、egui 布局和绘制，使用离屏合成目标与注入事件。没有验证物理屏幕呈现。四份本机合成文件分别含 5、4、3、2 个高斯。用绘制文字定位点击区，从高亮、复选框勾线和只读属性文字核对选择及开关。切换父组与嵌套组，选择每个后代，验证组外兄弟、已关闭实例和先关闭的子组。缩放后依次拖入截断、非有限数、缺失文件，逐帧比对原项目、选择及预览请求，终态另核对合成像素和常驻参数。

证据写入 `target/scene-replay-*`。保留本轮进程 ID、随机标识、JSONL、独立 RGBA 帧、wgpu-core 记录与负控结果。核验器独立推导每步的树、属性和帧序。[轨迹核验](../tools/scene_trace.py) 核对唯一 Metal 设备、纹理及视图的完整标识，按帧追踪编码、提交、完成与读槽。每轮合成会核对注册图像、索引绘制时生效的槽 1 绑定、队列返回及等待。每步末次合成目标须与读回源一致，并核对目标缓冲区与映射。加载和绘制可交错，提交序号可跳号。

[自动对照](../tools/test_recheck_scene.py) 保留原 64 项负控，追加首审 26 个变体、25 个资源和时序变体、4 次只改 stderr 的实跑。4 次均由同一探针重新生成 UI 记录和像素，保留改动前后的日志。原始轨迹、提交跳号及并发交错作为正控。任一检查失败都会让专项非零退出，成功标记只在全部检查结束后输出。

600×480 合成图使用本机 M5 Max 的逐字节基线，其他 GPU 或驱动可能需要复核像素差异。#114 另以解析参考校验投影与混合。负控覆盖空跑、跨轮日志、类型、字段、顺序、渲染及像素篡改。检查范围为本机受信源码和工具链，不提供对恶意替换工具链的证明。
