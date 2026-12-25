# P0-E4-S3 百万点实机裁决（#106）

基线 `0e183cb114b3aa93b685287abf4d74c9717b7816`。按[共用协议](story-points.md#p0-至-p5-性能基准与预算)与[架构 §5、§9](architecture.md)分开报告可见窗口、静态账本和增密诊断。只适用于本机[事项 173](build-admission.md)的调试验证，无发布许可。

## 裁决

**暂不放行。#106 仍需在解锁的桌面完成九轮。** M5 Max 的 A、B、C 各取得 0/3 轮有效样本。未观察到可计量的呈现帧，FPS、各轮中位数和目标差值均不可计算。不能记为 0 FPS，也不能据离屏完成率判断达标。

本树 `target/p0/window-preflight/` 的 locked.log 和 displays.log 记录会话锁定、两台显示器均休眠。A1/power.log 记录交流供电，A1/device.log 记录同一组句柄和原生纹理注册，随后 52,953 次 Occluded。A1/raw.jsonl 有启动记录和 1,518 次显存采样，未收到计时起点。录像权限预检通过，但 A1/window.log 报告找不到该进程的可见窗口，A1/screen.jsonl 为 0 字节，未生成 window.mp4。预检失败即停止，没有进入预热或采样。未录制其他窗口。

| 指标与目标 | 第一轮 | 第二轮 | 第三轮 | 中位数及差距 | 缺口原因、责任和复验决策 |
| --- | --- | --- | --- | --- | --- |
| A 独立旋转 60 FPS | 缺 | 缺 | 缺 | 待测 | 窗口被遮挡。Studio 在解锁桌面复跑，以同轨迹 30 秒显示事件裁决 |
| B 活跃训练拖动 30 FPS | 缺 | 缺 | 缺 | 待测 | A1 未进入计时。Studio 和调度组核验每段训练推进及拖动期间真实显示 |
| A/B 帧间隔 P50/P95、首响应、输入延迟 | 缺 | 缺 | 缺 | 无数值门槛，待测 | 缺 WindowServer 时间。视口组核对首显操作号和输入时间，单列离屏及等待显示开销 |
| A/B 仅保留最新帧、丢帧和积压 | 缺 | 缺 | 缺 | 待测 | 没有可配对的显示记录。调度组分别检查输入合并、晚到、未观测帧、提交配对和显示落后帧数 |
| B/C 步速、C 稳态和 B 恢复至配对 C ±10% | 缺 | 缺 | 缺 | 待测 | 未建立可见窗口下的同期对照。训练组按各段步数与连续两秒恢复规则复验 |
| B/C 遥测 5–10 Hz | 缺 | 缺 | 缺 | 待测 | 未产生采样段训练事件。应用组按每轮 60 秒事件数复算，A 无训练 |
| A/B/C 显存、池高水位、Standard 4 GiB 预算 | 缺 | 缺 | 缺 | 待测 | 启动采样不足以覆盖各负载。GPU 组分别复核基线、绝对峰值、增量与阶段，再做瞬态追踪 |
| 九段独立应用录像、完整复算和破坏性反例 | 缺 | 缺 | 缺 | 缺 9 段 | 窗口不可见。测试组解码逐帧比对后运行全套替换、复用、截断和类型反例，再提审 |

所需最小操作为解锁该 Mac，接电并保留约 15 分钟可见桌面给九轮采集，回归另计。保持屏幕录制权限，无需提供凭证。使用下方命令从 A1 重新开始，禁止拼接预检和其他批次。

## 复验

Apple Silicon、Metal、macOS 27.3、Rust 1.100.0、Python 3.11+、Xcode Swift 工具链、ffmpeg / ffprobe、离线 Cargo 缓存和 `~/Projects/brush` 固定 Git 对象。连接交流电，保持已解锁的图形会话和稳定显示配置，允许启动端录制屏幕。全过程勿移动、遮挡或关闭 Pensieve 窗口，避免并行 GPU 任务。仅录应用窗口，关闭音频、鼠标、子窗口和阴影。压力诊断不打开窗口或录制。

```sh
set -e
python3 -B benchmarks/verdict.py --purpose internal-training --pressure
caffeinate -di python3 -B benchmarks/verdict.py --purpose internal-training
```

首行输出新建的 target/verdict-* 目录。两次各做默认、内部训练准入和隔离。在采集命令末尾加 `--regression` 时两种配置各跑七组门禁及控制、全工作区 --all-targets check / test / clippy -D warnings 和文档测试，固定 --locked --offline --target aarch64-apple-darwin，另查 fmt 及差异空白。默认和内部测试目录独立。只启动本轮 Cargo 清单选中且命中载荷阳性摘要的 verdict。普通 cargo test 不启动长测。禁止发送含权重程序和整个 target。

## 采集路径

1. [主线程测试](../benchmarks/verdict.rs)仅编入 pensieve-brush 的内部测试目标。[Studio 窗口](../apps/studio/tests/verdict/window.rs)复用生产 Existing 组装函数。仅一次 Source::open，登记的 Handles 同时用于 CubeCL、附件、提交及 eframe。设备日志核三处绑定、Existing 服务和原生视图。无公开后端类型。固定 [#105 的百万点布局、种子、SH3、相机和训练设置](yield-scheduling.md)，每步检查点数、阶数、有限损失、设备，前向还查可见点及交叠。B/C 自始至终各一份训练器和模型。
2. Brush Packed 1920×1080 完成后，在同队列用 [WGSL](../benchmarks/packed.wgsl) 读取该常驻切片，绘制到 #100 的 NativeImage RGBA8 视图，egui 注册和采样同一个视图。持有切片至附件绘完，上一 UI 读者排空后才重写。只有一个附件和一个在途操作。此路径保留 Brush 整帧 Packed 缓冲及额外着色通道，**未通过百万点严格零中转门禁**。#100 四点直写与反例结论只对原夹具有效。窗口内没有逐帧 CPU 模型或图像回读。系统合成后另进程录制有额外开销。
3. 单独进程按 ABC、BCA、CAB 串行。计时前各渲染初始静态画面，窗口成功写入首个带本轮标识的录像帧才开始。0–10 s 预热，10–70 s 采样。A 持续旋转，B/C 训练。B 的静止、拖动、恢复三段为 [10,20)、[20,50)、[50,70)，C 固定初始画面，持续更新训练 HUD。A/B 比较用同一 [20,50) 窗口。计划输入每 5 ms 一次，每秒 [400,500) ms 停发，绕 (0,0,2) 偏航 0.55 sin(2π(t−20)/6)，窗口内 5,400 次。每个调度边界只保留最新位姿，无输入才执行一步。
4. 每轮 raw.jsonl 记录计划、派发、Brush 离屏完成、附件完成或训练完成、UI 绘制编码与真实提交完成回调、内存及首尾记号。主时钟为 NSProcessInfo.systemUptime × 10⁹，host 为开机单调纳秒，操作时间相对 start。UI 回调可能晚于实际执行，不能据此计 FPS。应用顶部 64 位标记为 0xA5、32 位随机轮次码和 24 位操作号（frame + step），0 和 0xffffff 界定首尾。窗口 HUD 的 step 是诊断计数，telemetry 为单独限频的训练状态事件。
5. [Swift 录像器](../benchmarks/window.swift)仅匹配实测 PID 且屏幕内唯一 960×540 点的应用窗口，使用 SCContentFilter(desktopIndependentWindow:)。screen.jsonl 保留 WindowServer 的 SCStreamFrameInfo.displayTime、mach_timebase_info 分子分母、完成状态、显示器和解码操作号。按 SDK SCStream.h 的定义，displayTime 为窗口服务器显示本帧的 mach absolute time，转为开机纳秒后减 start。首帧允许 started，计数只认 complete。H.264 MP4 为 960×540 可变帧率，PTS 源自相对首帧的显示时间。该口径观测到合成器，未测物理面板扫描及输入设备延迟。捕获可能漏帧，未见的画面不计。
6. [复算](../benchmarks/verdict.py)逐包核 PTS（90 kHz 时基，容差 50 μs），完整解码视频，再对每帧复解标记。依次核对原始事件、输入序列、时间、模型、计数、设备、绘制完成、录像、分段、首尾及硬件一致性。跨轮检查 PID、窗口号、随机码、操作时间、内存采样间隔序列、显示时间序列和录像摘要。单轮成功不能产出全套结果。清单和原始文件都可能被改写，校验用于发现错配、损坏及复用，不提供防伪签名。[控制](../benchmarks/test_verdict.py)在临时副本替换文件或整轮、截断及改写非法类型，重算文件摘要后也要求失败，标准输出为空。

## 指标

- 以显示事件中每个已完成视口 frame 编号的**首次**出现计数。相同图像的训练 HUD 更新及重绘不增加 FPS。区间内出现数除 30 为比较值，跨入另列 carry。aligned_fps 还要求输入在区间内。首帧响应从 20 s 至首个区间内输入的对应显示。其余延迟为保留输入至该画面首次显示。相邻呈现间隔、Brush 和附件耗时、延迟均用最近秩 P50/P95。skipped 是输入被合并或未派发，unseen 是选中后整轮未观察到首次显示，late 为选中后越过 50 s 才显示，三者不重复。pending 表示消费相机请求后调度器中剩余的请求数，单槽取出后为零。max_display_lag_frames 为每次附件完成时其序号与已观测最新显示帧序号之差的最大值，包含在途帧及捕获遗漏，不能直接推断系统队列深度。
- 训练按段内完成步数除秒数，遥测在完成边界间隔至少 125 ms，按 60 秒计频。恢复沿用 #105 同轮 C 的 60 个一秒桶中位数 ±10%，B 松手后连续两个完整桶均命中时以第二桶结束计时。超过 20 秒记未确认，中位数按右删失排序。首恢复步只计松手后开始并完成的步。
- MTLDevice.currentAllocatedSize 为本进程在默认 Metal 设备上的当前分配，登记后且导入 CubeCL 前取空载。单独线程每次采样后等 10 ms，实频按首尾间隔计算。全程观测峰值含初始化和排空，增量减空载。每个操作完成后另取 CubeCL memory_report(Device) 的 bytes_in_use 与 bytes_reserved，各自取最大。统一内存不能等同独占 VRAM，未用 RSS 代替，几个口径不可相加。可能漏掉短暂分配和驱动内部占用，需 Metal System Trace 补查。Standard 4 GiB 逻辑预算只预留 A 参数或 B/C 核心，加 8,294,400 B 附件，尚未覆盖全部临时区和 GPU 池。
- [静态核心](allocation-ledger.md) 756,125,000 B（721.097 MiB）与历史 Truck 约 159 万点、30,000 步约 5299 MiB 只作参考。压力诊断 D 独立进程，复用合成模型与训练目标，200 步后执行一次 refine，增长阈值设 0，点数上限 125 万，旧布局仍活跃时另预留完整新布局。随后离屏渲染并再训练一步。独立报告增密阶段采样和全程峰值，不参与 A/B/C 比较。

## 复算与反例

从各自命令的首行取目录。复算只需要工作区源码、Python 与 ffmpeg / ffprobe，不执行训练程序。日志保存在目录内，勿在同一目录补写别轮结果。任何校验失败均终止，保留失败目录，重采另起目录。

```sh
set -e
pressure=target/verdict-替换为压力目录
out=target/verdict-替换为九轮目录
python3 -B benchmarks/verdict.py --verify "$pressure" --pressure > "$pressure/recomputed.json"
cmp "$pressure/results.json" "$pressure/recomputed.json"
python3 -B benchmarks/verdict.py --verify "$out" > "$out/recomputed.json"
cmp "$out/results.json" "$out/recomputed.json"
python3 -B benchmarks/test_verdict.py "$out"
```

九轮目录下按 A1、B1、C1 至 A3、B3、C3 分目录，分别保留 raw.jsonl、screen.jsonl、window.mp4、device.log、power.log 和启动命令。manifest.json 记录逐文件摘要、编译输入与程序身份。每个测试的默认及训练准入日志均在 default、training 子目录。增密诊断单独保存 D.log 及 pressure-manifest.json。

## 复验责任

| 范围 | 缺口、原因与决策 | 责任 |
| --- | --- | --- |
| 发布构建、照片训练 | 事项 173 限制及 BPK 授权链未闭合。优先验证获准裁切方案，补齐权重、样本和发布许可后重测，调试数据不能放行安装和分发 | Brush 适配与合规，P5-E4 |
| 百万点严格零拷贝 | 上游输出 Packed 缓冲，#100 自有直接投影着色器只覆盖四个 SH0。补原生最终着色接口后复跑同纹理及三类反例 | Brush、GPU、视口，P0-E2-S3 / P5-E2-S1 |
| 显存瞬态、生产交叠 | Metal 离散采样及步末池报告可能错过峰值。用分配事件跟踪补测全局并发，并复核排序、增密、释放、高水位和安全余量 | GPU 预算，P5-E1 |
| Lite 2 GiB、Pro 8 GiB、Custom | 本次只用 Standard 账本。不同上限、设备和跨档场景缺实测，分档做逐次申请、拒绝、降级与长跑 | GPU 预算、测试，P5-E1 |
| Windows DX12、Linux Vulkan、其他 GPU | 本机仅 Apple Silicon Metal，现有内部训练例外也未覆盖这些平台。先复核目标构建准入，再换同口径的呈现时钟和专用显存采样器，重做三负载九轮与录像 | 平台组与合规，P5-E4 |
| 物理输入至发光 | 时钟起点为计划轨迹，终点为 WindowServer。USB、鼠标和面板延迟待高速摄影或光电测试 | Studio、硬件测试，P5-E2 |

## 2026-12-25 本机记录

M5 Max 40 核 GPU、64 GiB 统一内存、Metal 4、macOS 27.3 (26C62)，wgpu 的 driver_info 为空，独立驱动版本缺失，平台组复测时继续锁定系统构建号并检查驱动信息。默认及内部两种配置的七组检查和控制通过。按 serial.stdout 中无过滤的顶层测试结果计，全目标分别 117、118 项通过，忽略 2、3 项。若包含子进程重复执行的测试，则分别通过 122、124 次。文档测试各 9 项通过。内部训练调试链接有 ld 警告，__eh_frame 超过 16 MiB，异常展开可能变慢。两套 Clippy -D warnings 均通过。由构建组在获准发布构建后复查链接和异常路径。#105 修复计数类型检查后重跑 12 个进程，8 项控制通过，复算逐字节相同。工作区 14/14 包继承 unsafe_code forbid，engine 零依赖，只有 pensieve-brush 直接依赖 Brush。准入输入 SHA-256 为 `70770abf7a373b7f06457743085aed8ba27988978fbc3d6fbf1905a0c114943c`。上述回归日志在本树 `target/p0/final-gates` 和 `target/yield-9t07ns88`，离屏记录不计入实机 FPS。

### 独立压力诊断

`target/verdict-41uw0o7y` 中 pressure-manifest.json 的 SHA-256 为 `3c758b92bad40445910428793c2d9cd439b52923b881c748de1cdc78c5ee6dd2`，D.log 复算与 results.json 相同。前一次压力测试与窗口预检时间重叠，单独保留在 `target/verdict-sbs3f8s9`，不用于本表。

| 步骤 | 实测 |
| --- | --- |
| 第 200 步后 refine | 耗时 1.805 s，新增 11,085，剪去 0，结果 1,011,085 点 SH3 |
| 更新后渲染与再训练 | 可见 1,010,659，交叠 1,756,591，随后一步损失 0.0091721 |
| Metal 进程分配 | 1,045 次周期采样，实频 75.43 Hz。空载 1.0625 MiB，增密阶段采样峰值 1745.625 MiB，全程峰值 2327.172 MiB 位于增密后首个训练步，增量 2326.109 MiB |
| 账本与池 | 新旧核心预留转活跃后连同附件 1630.378 MiB。前 200 个训练步末的 CubeCL 在用和保留高水位分别为 507.451、1705.552 MiB，未覆盖 refine 内部池瞬态 |

本机只验证了一次增密与随后的重绘、训练。点数超出 Standard 建议初始上限 11,085 点，实际账本按字节核准。未校准动态容量上限，不能从该峰值外推多次增密或照片训练。由 GPU 预算组按 P5-E1 复测。

### 已有证据复核

在本工作树根目录执行以下整段，或运行本树 `bash target/p0/recheck.sh`。本地文件摘要表包含预检、D 和 #105 原始记录，独立于采集程序的清单。复核 D 和 #105 的既有输出，断言预检缺件被拒绝。测试临时合成短标记片验证解码、错码、错误时间戳、缺帧和重复画面，另在真实 D 日志副本重写字段和摘要。测试短片不含操作画面，不能计入九轮。完整九轮的正负控仍待实窗归档。

```sh
set -e
echo '0f3f4bebd2ee92eef789ee7a8bf97d1a8baeb44d4fb7a1d8a90057a9ed07c883  target/p0/evidence.sha256' | shasum -a 256 -c -
shasum -a 256 -c target/p0/evidence.sha256
d=target/verdict-41uw0o7y
y=target/yield-9t07ns88
p=target/p0/window-preflight
python3 -B benchmarks/verdict.py --pressure --verify "$d" > "$d/recomputed.json"
cmp "$d/results.json" "$d/recomputed.json"
python3 -B benchmarks/test_verdict_units.py --pressure "$d"
python3 -B benchmarks/yield_scheduling.py --verify "$y" > "$y/recomputed.json"
cmp "$y/results.json" "$y/recomputed.json"
python3 -B benchmarks/test_yield_scheduling.py "$y"
if python3 -B benchmarks/verdict.py --verify "$p" > "$p/invalid.stdout" 2> "$p/invalid.stderr"; then exit 1; fi
test ! -s "$p/invalid.stdout"
test ! -e "$p/results.json"
```

### 附录 · #105 离屏回归

同树同模型，按 #105 的调度与计时口径运行，未创建窗口。期间有编译任务，系统负载未完全隔离。表中时延终点为离屏完成，合并数指 5,400 个计划输入中未选中的数量，晚到指选中后越过 50 秒才完成。所有数值仅用于复核调度和类型修复，不能与 #106 呈现门槛比较。

| 指标 | 第一轮 | 第二轮 | 第三轮 | 中位数 |
| --- | --- | --- | --- | --- |
| B 步/秒，静止、拖动、恢复 | 25.40 / 2.10 / 25.30 | 25.90 / 2.40 / 25.80 | 24.80 / 2.07 / 24.70 | 25.40 / 2.10 / 25.30 |
| C 步/秒，同期三段 | 25.80 / 25.77 / 25.70 | 25.80 / 25.63 / 25.65 | 24.70 / 24.53 / 24.55 | 25.80 / 25.63 / 25.65 |
| B 首恢复步 ms / 恢复确认 s | 64.13 / 2 | 65.53 / 2 | 62.04 / 2 | 64.13 / 2 |
| B / C 遥测 Hz | 6.92 / 6.45 | 7.00 / 6.45 | 6.87 / 6.15 | 6.92 / 6.45 |
| A 首响应、延迟 P50/P95 ms | 15.36 / 11.93 / 14.24 | 16.85 / 13.60 / 18.53 | 22.15 / 13.73 / 16.74 | 16.85 / 13.60 / 16.74 |
| B 首响应、延迟 P50/P95 ms | 43.27 / 12.04 / 14.26 | 56.45 / 11.98 / 14.25 | 43.03 / 12.62 / 14.88 | 43.27 / 12.04 / 14.26 |
| A 合并 / 晚到 / 调度积压 | 2570 / 1 / 0 | 3020 / 1 / 0 | 2971 / 1 / 0 | 2971 / 1 / 0 |
| B 合并 / 晚到 / 调度积压 | 2557 / 1 / 0 | 2575 / 2 / 0 | 2716 / 1 / 0 | 2575 / 1 / 0 |
