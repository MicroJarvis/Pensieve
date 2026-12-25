# P1-E3-S1 单模型视口（#114）

## 使用

在已准入的默认构建运行 `cargo run --offline --locked -p pensieve-studio`。拖入普通 3DGS PLY。Esc 取消，R 重开，V 切换活动节点的可见性，G 开关左上角的方向标记。红为 +X，绿为 +Y，蓝点表示沿 +Z 观察。启动色卡仅用于未加载时验证共享设备。

[原生入口](../apps/studio/src/app.rs)保持私有 Existing 装配。Painter 未绑定时保存拖放句柄，按路径去重，不读取文件内容。每轮未就绪的绘制重发绑定请求，同一个 Painter 的重复 prepare 幂等，换设备或队列失败。首次就绪的 UI 从队列取走事件，Studio 按路径顺序逐个启动 #112 后台任务。仅成功发布的版本可进入[应用会话](../crates/pensieve-application/src/viewer.rs)。每个新资产建独立场景和一个默认实例，显示最近一次成功加载的场景。之前的资产及引用保留到会话结束。失败或取消不替换当前模型。

## 绘制与所有权

- [资产库](../crates/pensieve-gpu/src/assets/upload.rs)沿用批量限流、预留、取消和原子发布。Studio 选择 [Brush 存储](../crates/pensieve-brush/src/viewer.rs)，逐批直接写入同一模型的三块常驻切片。通用路径仍可用连续单缓冲。适配器一次导入 Existing，GPU 管理器持有不透明的存储及计费凭证，命令完成回调持有强引用。模型 N × (11 + 3K) × 4 B，附加 N × 40 + 4 B 的排序索引、投影和占位，排序期间另预留 4N B 主机额度。物理池页和驱动开销另计。
- [视口请求](../crates/pensieve-viewport/src/model.rs)从场景节点和实例状态解析资产 ID。隐藏时用同一双缓冲提交透明清屏，跳过投影。零尺寸挂起。采用 #113 的相机约定，中心针孔沿 +Z，焦距为短边物理像素数。每个中心以两倍最大标准差扩展包围盒，半最长边为 r，眼距 4r，裁剪区间为 [r, 8r]，中心全部位于区间内。按世界 Z 从远到近的索引只需在后台建立一次，同深度按行号，行和稳定 ID 不重排。
- [真实 Brush project_visible](../crates/pensieve-brush/src/viewer.rs)处理旋转、尺度、SH 和不透明度。flush 后同设备[实例化绘制](../crates/pensieve-brush/src/viewer.wgsl)直接消费九通道投影。以 1/255 截止椭圆的包围矩形裁切，在像素中心取值，alpha 上限 0.999，预乘后从远到近在 RGBA8Unorm 累积。每层发生 UNORM 量化。高重叠场景的精度与速度不等同于 Brush 训练用的 FP32 分块合成。当前只支持单个默认姿态实例，未做自由视角、实例变换、百万点性能或训练质量验收。
- [双缓冲](double-buffer.md)每代两张仅具 RENDER_ATTACHMENT 和 TEXTURE_BINDING 的纹理。全局只有一个显示读租约。一次至多一个生产请求，尺寸、资产或显隐改变才生产，轮询真实完成回调，期间不提交旧图。egui 每槽注册一次，实际绘制提交完成前固定读租约，跨尺寸代际延迟回收。方向标记仅为 egui 图元，开关不改变模型或触发 Brush 重新投影。

## 实机复验

基线 `45a4f3ca0583f941e1160d573ed0b903f8cfb223`。使用评审过的 Apple Silicon macOS、Rust 1.100.0、Python 3.11+、LLDB arm64 调试 ABI、Metal 窗口会话和离线 Cargo 缓存。脚本从自身和锁定的 Cargo 元数据定位源码与 Brush 检出。无 Git、无旧 target 的普通源码副本可重放。

```sh
python3 -B tools/recheck_viewport.py
python3 -B benchmarks/zero_copy.py --purpose internal-training --regression
cargo fmt --all -- --check
git diff --check 45a4f3ca0583f941e1160d573ed0b903f8cfb223
```

第一条只用默认构建，输出 `target/viewport-<随机后缀>`。第二条重放 [#100](zero-copy.md) 和两种构建的七组门禁、正负控、离线锁定全工作区全目标 check/test/clippy 及文档测试。仅限事项 173 本机合成验证，`lpips_loss_weight=0.0`。含权重产物禁止加载权重、外发、打包、安装或再分发。最后一条只在 Git 工作树执行。

[测试入口](../apps/studio/tests/metal/viewport.rs)自行生成五个不对称、含遮叠且深度乱序的 SH0 高斯，比较独立 f64 闭式投影、协方差、SH0、sigmoid 和逐层混合参考。容差为 RGBA8 每通道绝对误差 ≤2。诊断只从独立 UI 合成目标读取，显示槽无复制用途。M5 Max Metal 本轮结果如下。

| 路径 | 物理视口 | 每幅像素 | 加载 / 隐藏 / 再显最大误差 | 缩放后最大误差 |
| --- | --- | ---: | --- | --- |
| 原生窗口 2× | 840×448 | 376320 | 1 / 0 / 1 | — |
| 原生窗口 2× | 1074×590 | 633660 | — | 0 |
| 离屏 Studio 1× | 420×224 | 94080 | 0 / 0 / 0 | — |
| 离屏 Studio 1× | 537×295 | 158415 | — | 0 |

`window.log` 由原生窗口实际发出 resize，捕获本轮提交的视口网格和完成回调，合成到独立黑底 BGRA8 目标。系统报告窗口遮挡，未验证交换链呈现或物理屏幕。`viewport.log` 含完整离屏 Studio UI、首轮重复拖放、丢弃首个绘制、重复绑定回调、仅消费一次和遮挡无关的图像验证。隐藏全黑，再显逐字节恢复。开轴改变 280 个像素，关轴精确恢复。检查六次同一资产地址、版本、引用、位图、ID 1–5、反查和高水位，并将全部 70 个主机 FP32 的位模式与逐次设备读回比对。`load.log` 另验单次启动投递、取消和重开。

[核验器](../tools/check_viewport.py)用 `python3 -B tools/check_viewport.py <本轮目录>` 复核。读取独立 LLDB 记录，复用 #100 断点与 wgpu-core 计数交叉核对。每次采样确认工具栏和黑底相邻的同一字体组重复绑定，core 会省去第二次记录。按完整代号连接参数上传、投影绑定、绘制、附件、egui 注册和索引绘制。诊断与跟踪分进程，启动标量仅回读 4 B。六次采样对应生产帧 1、2、3、4、4、4，槽位 0、1、0、0、0、0，第 4 帧起换代。

- `capture.jsonl` 中写入和采样视图及父纹理均一致。常驻 200、60、20 B 三段每段初始上传一次，全帧中转及重传均为 0 B。
- `relay.jsonl` 检出额外的整张 UI 目标复制 537 × 391 × 4 = 839868 B。`reupload.jsonl` 在独立默认源码副本插入同址重传，三个可见生产帧各检出 280 B。变更仅在本地负控副本，见 `control.diff`。另拒绝六种证据缺失。#100 独立重放还覆盖真实纹理、缓冲、CPU、队列写入和异设备反例。
- 范围限实测输入、指定 wgpu-core API 和提交。未探测驱动内部拷贝、统一内存迁移或任意着色器行为。日志含本机路径与调试身份，仅本机保留。
