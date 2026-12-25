# P0-E2-S4 双缓冲与帧所有权（#99）

基线 `6beabca8bc52aca0d15a326ba83b535b5fd3b3b1`。沿用 [#98 格式、色彩、诊断和传输判定](direct-texture.md)、[#104 逻辑账本](allocation-ledger.md)及[事项 173 本机合成验证范围](build-admission.md)。Studio 启动用的单张 3×5 静态预览维持原有生命周期。连续帧通过 Brush 的 Engine::render、Preview 和 UI 的 sample_viewport 交接，P0 使用真实 egui 离屏渲染，present=false。

## 状态与顺序

[DoubleBuffer](../crates/pensieve-viewport/src/frames.rs) 的单个可变借用串行化 CPU 决策。每代恰有两张独立的 RGBA8 纹理，各保留一个同格式的写入和采样共用视图。两张都通过登记 GPU 的全局 AllocationLedger 收费，共 8 × 宽 × 高 B。代号与提交帧号各自递增。帧号从 1 开始，跨代持续。设备、队列、视图、提交序号、槽号和通知记录在诊断日志中。

| 起态 | 条件与事件 | 终态 |
|---|---|---|
| Free | 首选空槽，编码成功并提交 | Writing(n) |
| Ready(k) | 没有空槽时复用尚未被 UI 取得的槽，提交 n > k | Writing(n)，原帧撤下 |
| Writing(n) | 本代该槽与帧号都匹配的完成通知，n 高于已接纳的最大帧号 | Ready(n)，释放另一槽上更旧的 Ready |
| Writing(n) | 匹配但过时的完成通知 | Free，保留原待显或在读槽 |
| Ready(n) | 期望帧号匹配或取最新，且无未结束的读租约 | Reading(n)，移交唯一 ReadFrame |
| Reading(n) | 未采样直接丢弃，或实际采样批次完成 | Free |

每次选择写槽、查询或领取之前先处理本代通知。写入未完成或正在读取的槽都不能被复用，两槽都忙时拒绝写入，调用者可在驱动设备轮询后重试。读租约跨代互斥。复用待显槽会有短暂的零待显窗口，已接纳帧号的高水位仍保留。错槽、重复或过期的通知不能释放新租约。提交成功只返回帧号，UI 在设备轮询或后续提交驱动回调后用 take_latest 或 take_frame 领取。等待超时不会生成通知。

[Brush](../crates/pensieve-brush/src/training/direct.rs) 将固定投影与位置切片的 CubeCL 租约保留到实际绘制完成。句柄由 [GPU](../crates/pensieve-gpu/src/lib.rs) 将回调绑定到该批末尾的 CommandBuffer，回调持有整代资源。UI 将使用该图的全部命令一次移交 [sample_viewport](../crates/pensieve-ui/src/lib.rs)，每槽首次采样才注册，后续复用。编码闭包不能另行提交、留存句柄或在持有渲染器锁时等待设备。实际提交和等待在锁外进行。调用者负责驱动设备轮询直至尾笔完成。

resize 主动换代，render 尺寸变化也会重建。先成功建立新对再切换，部分申请失败或编码返回错误会回滚。峰值需计入新旧代同时在账。suspend 丢弃当前代、允许恢复，close 永久停止接受新帧。每代有独立通知通道。退役后旧回调无法接触新状态。管理器、未交回的读租约及每笔在途提交各自保活整代，最后一个持有者退出时依字段顺序注销所有已注册 ID，随后释放视图、销毁底层纹理并归还额度。账本只反映受管逻辑载荷，不能据此推断驱动或池内存。

## 重放

完成[双构建准入与隔离](direct-texture.md#重放)后，取同一工作树下扫描过的测试程序。复用该节的 find_probe 函数以及 chart、probe、out 变量和训练程序 SHA-256 检查。运行默认测试程序的慢读、跨代及尾笔用例，再运行训练测试程序的单步合成模型。按 #98 命令独立复验色卡、每帧改尺寸的六帧模型和三种中转反例。

```sh
PENSIEVE_BUFFER_CHILD=1 "$chart" --exact display::buffered::ownership_on_metal --nocapture > "$out/metal.log" 2>&1
PENSIEVE_BUFFER_TRAINING_CHILD=1 lldb -b -x -s tools/texture_transfers.lldb -- "$probe" \
  --exact training::probe::buffered_training --nocapture > "$out/slow-model.log" 2>&1
cargo test --locked --offline --workspace --all-targets --target aarch64-apple-darwin
```

- viewport 的纯状态测试将晚到通知分别插在新帧领取前、在读期间和释放后。Metal 测试从真实回调通道截留先完成的通知，随后投递到待显及在读两种状态。这里模拟的是投递乱序，单条 Metal 队列仍顺序执行。单独构建 viewport 无 Metal 后端，实机验收需工作区构建并核对两条 simulated delivery 记录。
- [默认探针](../crates/pensieve-brush/src/display/buffered.rs) 长持 17×5 色卡，另一槽依次写入八种不同的红色。核对帧 1、9、10 的像素和同槽注册复用，检查陈旧帧、零尺寸、编码失败、第二槽超预算、持读换代和关闭后拒绝。训练探针使用同一个 synthetic-97 常驻模型重绘九次 17×13，对照 #98 参考核对帧 1、9。诊断回读只从独立合成目标发生。
- 17×5、65×5 交替四代，前三次重建，最后关闭。尾笔交替为渲染和 UI 采样。沿用 #108 的原子负载，另记测试用 56 B。重建或关闭后、等待首笔后分别以零超时探测尾笔。只有 Err(Timeout) 证明当时 GPU 仍未完成。若队列已空，仅说明完成后回收正确，需另测以取得在途证据。核对注册存在、两槽仍在账、尾笔完成后注销一次、两槽销毁、最终 active 和 reserved 归零。
- 这些是正确性测试。调试器和逐像素日志会改变时序，负载延长仅用于无调试器的在途测试。未测交换链实际呈现、设备丢失恢复、帧率或大模型性能。
