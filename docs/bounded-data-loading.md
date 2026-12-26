# P2-E2-S1 有界数据加载（#127）

[Dataset::synthetic](../crates/pensieve-application/src/dataset.rs) 接收已验证的 v1 重建、同一个受信根目录、裁剪面和显式留出的图像 ID。仅供本机自建样本，调用方须确认来源、权限和文件在使用期间不变。限定 `Source::External("pensieve-synthetic")`，标签本身不能授予权限。未接入求解器、真实结果或外部数据入口。沿用 [#120 受审入口](pose-tools.md)与事项 265 的数据隔离。

## 取样与取消

- 按图像 ID 关联帧、按相机 ID 关联内参。两组均保留图像清单顺序。拒绝重复或未知的评测 ID、空训练集、指向根外或同一文件的栅格。Unix 按设备和 inode 查重，其余平台按规范路径查重。允许没有评测视图。预取线程只取得训练组，评测由调用方单独读取 `evaluation()`。
- `Cursor { seed, position }` 中 position 为下一项在全部轮次的零基序号。N 为训练组大小，轮次为 position / N，轮内索引为 position % N。每轮从原顺序开始，以 seed 异或轮次乘 `0xd1342543de82ef95` 的低 64 位为 SplitMix64 初值，倒序 Fisher–Yates 取随机值乘剩余长度的高 64 位为交换索引。每轮恰好遍历一次。只在成功交付时推进，u64::MAX 终止。恢复要求有相同的有序划分和不可变输入，重新注入同种加载器并调用 `prefetch(queue.cursor(), capacity, loader)` 可重建未交付的顺序。这里只覆盖采样游标。
- 一个生产线程，解码前在有界通道预留一个槽。每槽包含一张图及其可选 Mask。容量范围为 1 至 Tokio 信号量上限。`queued()` 给出已排队项数，`occupied()` 包括正在解码的预留槽。两个值分别采样。队内常驻像素每张为 4 × 宽 × 高字节。峰值另有单次解码与打包的临时空间、元数据和消费者已取走的批次。没有额外的跨轮像素缓存。沿用 [#119](media.md) 每文件 256 MiB 和 64 Mi 像素限制。
- 在工作线程调用阻塞式 `next()`。加载失败返回图像 ID 和错误后停止，游标停在失败项。`cancel()` 关闭接收端以唤醒等待者，等待当前解码结束并回收线程，再丢弃所有未消费项。返回后队列与占槽数均为零。Drop 也等待回收。阻塞文件读取无法强行中断。

## 像素与适配边界

[engine](../crates/pensieve-engine/src/dataset.rs) 以零依赖定义同步加载端口 `BatchLoader`、只读主机批次 `HostBatch` 和 `BatchError`。应用用自己的 View、Camera 和 MediaError 确定端口类型。组装方传入 `Box::new(BrushLoader)` 或其他实现，生产线程独占这一实例。批次只公开相机、RGBA8 字节和 Mask、alpha 标志。媒体错误保留原图、失败文件与类别，相机转换错误保留诊断文字。替换实现必须同步返回单份批次，不得在端口内另行预取或缓存。测试用另一实现通过相同入口交付不同像素并在第二项报错，核对成功游标和停止位置。

[IO](../crates/pensieve-io/src/dataset.rs) 使用原存储轴向，不做 EXIF 旋转和缩放。复查图像和 Mask 尺寸，要求 Mask 为 L8。显式 Mask 覆盖源 alpha，保留 RGB。无 Mask 的透明像素按 alpha 预乘，无 alpha 的像素补 255。[Brush 适配器](../crates/pensieve-brush/src/dataset.rs) 在两种配置下都执行 #113 相机转换检查。默认构建以 CPU 存储 RGBA8。显式内部构建使用锁定的 brush-dataset 的 view_to_packed_data 和私有 SceneBatch，形状为高、宽。上游 SceneLoader 按并发完成顺序交付，本路径由应用层确定顺序与队列容量。

保持 [事项 173](payload-isolation.md) 限制。默认不引入训练依赖与权重。专项不启动设备、训练器或权重加载，未修改训练端口的输入与损失配置。内部训练仅限既有本机合成验证，lpips_loss_weight=0.0，禁止含权重产物外发、打包、安装和再分发。

## 复验

在 Apple Silicon macOS 的离线缓存环境执行。默认专项不启用内部特性。内部专项先按[事项 173](payload-isolation.md) 执行本机合成验证准入，显式声明用途和载荷，构建目录与默认隔离。两个专项都只执行主机测试。

```sh
python3 -B tools/recheck_dataset.py
# BRUSH 指向本机已核验的锁定上游源码
python3 -B tools/check_isolation.py --purpose internal-training --sample synthetic-97 --contains-weights --brush "$BRUSH"
python3 -B tools/recheck_dataset.py --purpose internal-training --sample synthetic-97 --contains-weights
```

每次写入新目录 `target/127/R2/dataset-*`。记录 Cargo 构建、可执行文件摘要、当次完整测试清单、参数、种子、退出码及原始双流。校验器从同一程序列出测试，拒绝缺失或重复的必验项。精确选择 13 项并按身份逐行核对，检查运行数、通过数和由清单推导的过滤数。新增的同模块测试另行运行和检查，不要求输出既有样本协议。固定 127 与随机高位种子各执行 22 项原负控和 16 项新增负控。

- 仅使用测试在独立临时目录生成的图像、L8 Mask 和乱序帧。针对 4294967304 与 8 的低 32 位碰撞核对整轮交付，使用两台相机核对焦距，使用非对称图像和 Mask 逐像素核对配准。检查硬链接别名、失败的 Mask 文件、原图路径和失败游标。
- Python 独立重算排列与像素。慢消费占满 1、2、3 槽，分别核对真实批次解码次数、队长、占槽和取消排空。第 5 项中断后恢复，并以种子 0 在位置 4 和 8 从整轮边界恢复。检查不同种子、重复或未知留出项、空训练集、非法容量、游标终点、未支持来源及损坏文件。
- macOS 测试在路径验证后用系统 `/usr/bin/mkfifo` 临时替换自建图或 Mask。真实读端连接后暂不发送 EOF，检查队长为 0、占槽为 1，解除阻塞后取消、回收并验证游标不动。另对留出图和 Mask 分别监听，直至预取和取消结束，要求从未打开。文件替换仅用于测试故障注入。

其余回归沿用 [#122](colmap-import.md) 的顺序，两种工作区配置都运行上述 Rust 断言。
