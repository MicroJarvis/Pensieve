# P0-E2-S5 零拷贝复核（#100）

基线 `c10eb3fe7187a0b192d64308267a9a71a57fc0b7`。复用 [#97 合成训练与准入](build-admission.md)、[#98 显示参考](direct-texture.md) 和 [#99 双缓冲](double-buffer.md)。只在本机 Apple M5 Max、Metal、arm64 macOS、Rust 1.100.0 调试构建、Apple LLDB 2103、Python 3.11+ 验证。需要已经审查的离线 Cargo 缓存、Cargo 元数据定位的 Brush 固定对象和本机调试权限。[单模型视口](single-model-viewport.md)另验真实 PLY 路径。日志含本地路径和进程身份，仅保存在本机。

## 重新捕获

在本工作树根目录运行。下列命令显式启用事项 173 的本机合成验证。只训练 synthetic-97 一步，LPIPS 关闭。禁止外发、打包、安装及再分发含权重产物。

```sh
python3 -B benchmarks/zero_copy.py --purpose internal-training --regression
```

首行和成功时的末行打印新建的 `target/zero-copy-*` 目录。每次创建独立目录。脚本先验证默认构建，再进入单独的 `target/internal-training`。从各自准入清单定位测试程序，训练二进制 SHA-256 须命中隔离门禁的完整 BPK 阳性记录。两个被常规测试忽略的捕获入口由脚本分别用 `--ignored --exact` 运行。各进程独立初始化和计数，最多两个同时运行。冷缓存时 CubeCL 调优和调试器会显著延长初始化。省略 `--regression` 仍执行双准入、双隔离、全部七份捕获与删改套件，跳过附加工作区回归和 #99 独立延迟负载。

目录中的 `replay.sh` 从当前源码重新捕获。检查现有记录时，把下列路径换成本轮目录。先查完整性，再运行套件，套件会重算 JSONL。每份日志也能独立核验。

```sh
out=target/zero-copy-替换此项
(cd "$out" && shasum -a 256 -c SHA256SUMS)
python3 -B tests/rendering/test_zero_copy.py "$out"
python3 -B tools/check_zero_copy.py "$out/direct.log"
python3 -B tools/check_zero_copy.py "$out/cpu.log"   # 预期退出 1
```

单份检查先校验全程再输出。退出 0 表示通过，1 表示观察到违规，2 表示证据不足（stderr 输出原因，stdout 为空）。套件要求各反例确实返回 1 并匹配类型、帧数和字节数。被损坏的证据不能充当反例检测成功。SHA256SUMS 仅供核对本地归档完整性，不证明日志来源。删改测试直接调用核验器，不依赖归档摘要。

## 原始记录与逐帧表

- `head.log`、`status.log`、`rust.log`、`os.log`、`lldb.log`、各级 `commands.txt`、两份 `probe.sha256` 和 `trace.lldb` 固定运行环境、命令和断点。default 和 training 分存门禁与回归输出。ownership.log 为 #99 无调试器独立负载，其中的零超时探测只描述当时是否在途。
- 每个 `<case>.log` 是单进程原始文本。LLDB 位置、`(lldb) run`、探针 `hit <符号> <十进制参数...>`、`wgpu_event=<API>`、Rust 句柄与状态、像素、测试退出和 `breakpoint list` 双重计数共同组成记录。按 [断点定义](../tools/zero_copy_trace.py) 的寄存器顺序读取。RawId 低 32 位为索引，高 32 位为代号。只在同一进程内比较。绑定项每项 48 B，依次打印 `binding:类型:RawId:offset:size`，类型 0/2/4 为缓冲、采样器、视图。未指定的缓冲大小记 0。读回布局为 offset 和两项 Option<u32>，低 32 位 1 表示存在。ABI、锁源或日志变更后需重新确认。
- `ready` 前独立记录启动标量、3×5 预览（仅训练进程）、参数更新和独立 Brush 可微光栅 FP32 参考。setup 中的写入量只计启动阶段 Queue::write_buffer，缓冲拷贝按显式 copy 计，含训练、调优及诊断。各阶段分派和提交序号取实际值，序号允许跳号。首个显示帧前的 16 B 索引和首次/变尺寸的 368 B 投影参数按计算绑定核销。
- `produce` 到 `produced` 逐帧核对三个模型切片及分配号、投影组的八项绑定、一次分派、计算提交、144 B 输出、片元组、实际附件和设备完成回调。投影绑定 6 和片元绑定 1 必须是同一切片，片元绑定 2 必须来自常驻位置参数。每代两个独立 RGBA8 槽只允许 TEXTURE_BINDING 和 RENDER_ATTACHMENT。第 1 帧持读，2 被 3 替换，依次采样 1、3、4、5。4 复用 1 的注册，5 从 17×13 切换到 65×31。第 2 帧只验生产和替换，不计为采样。
- 每次采样核对用户图像、注册视图、实际组 1、egui 索引绘制与独立合成附件。只在对应提交完成后允许从该附件读取，独占一次诊断提交，核对 BufferId、行距、范围、映射和等待。按 FP32 参考重新量化或按色卡公式重算期望值，逐像素逐通道容差 1。最终注销、两槽销毁、启动图释放和 QueueEmpty 全部成立才可出结果。在 ready 后按顺序消耗所有事件，没有忽略区间。启动写入与诊断字节单独计量。UI uniform 直接写入和索引、顶点暂存写入按完整 BufferId（含代号）与半开字节区间逐笔核对，只有与常驻模型无交集才豁免。相邻区间允许，重叠表示用途证据矛盾，退出 2 且 stdout 为空。独立确认的模型重传退出 1，报告帧号、资源号和字节数。
- `<case>.jsonl`（schema 1）每个生产帧一行。按 case 和 frame_id 定位，查 generation、slot、setup、compute_bindings、compute_output、render_group、attachment、texture_id、sample_view、sample_texture、ui_group、screen_view、screen 及各 *_submit。诊断列包含 diagnostic_buffer、diagnostic_bytes、pitch、pixels 和 max_abs。被替换帧有 superseded_by，无采样与诊断列。result、violation、resource_id、bytes 给出判定及有效字节总量，多跳另列 bytes_per_hop。模型全部目标见 uploads 与 setup.model。常驻上传和 UI 写入均按实际区间核对。

| case | 实际路径 | 期望违规字节 |
| --- | --- | ---: |
| direct | 常驻模型，完成槽原视图采样 | 0 |
| texture | 65×5 色卡，纹理直拷到另一纹理 | 1300 |
| buffer | 色卡经 GPU 暂存缓冲转入另一纹理 | 2600 |
| cpu | 色卡 map 回读，去掉行填充后整帧队列重传 | 2600 |
| write | 队列写相同色卡到展示纹理 | 1300 |
| reupload | 同一模型原地重传三片，五帧各一次 | 每帧 224 |
| device | 同适配器实际新建 Device、Queue 和纹理，身份校验在交接前拒绝 | 0 |

色卡反例使用允许 COPY_SRC 的专用附件，保留生产槽无拷贝能力的约束。设备反例不发起非法跨设备绘制。范围限固定样本、真实 wgpu-core 调用和离屏 egui 合成（present=false）。未测交换链呈现、驱动内部搬运、统一内存迁移、任意着色器内部行为、绕过 wgpu-core 的 HAL、性能或大模型。逐帧捕获与性能测量须分轮进行。
