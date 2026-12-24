# P0-E4-S1 全局显存预算与分配基准（#104）

## 受管范围

四档均为**初始配置目标，待实机标定**。Lite 2 GiB、Standard 4 GiB（默认）、Pro 8 GiB、Custom 指定字节，1 GiB = 2³⁰ B。Custom(0) 也可用于故障注入。§9 的 50 万、100 万、300 万是初始容量参考值，不能代替逐次按字节验算。用户切换档位、动态点数上限和完整进程策略留在 P5。

- Gpu::register_with_budget 将唯一设备凭证和 AllocationLedger 一起登记。重复登记不会替换账本。通过 gpu.ledger() 或 Gpu::global_ledger() 取同一账户。Studio 默认调用 Gpu::register。
- 每笔申请先在互斥锁内比较 requested ≤ limit − active − reserved。通过才增加 reserved，释放锁后调用设备，成功才由 Reservation::commit 原子转入 active。直接丢弃预留即可取消。两个阶段的令牌都不能复制，离开作用域、错误返回或栈展开均按当前阶段扣回一次。处理多笔时用局部容器持有已完成项，整批成功后才移交。
- Gpu::create_buffer 按描述符 size 记账，Gpu::create_target 限单层单采样单 mip 的 RGBA8，按宽 × 高 × 4 记账。计数器在直接调用 wgpu 创建函数前递增，包含实际失败的调用，排除预检拒绝。使用原生线程的 wgpu 错误作用域捕获验证、内部和内存不足错误。Managed 必须持有至队列完成、最后消费结束，退役时销毁资源再释放额度。Preview 由 Studio 保留至排空和注销纹理。
- Brush 适配器的私有 with_scalar 只从登记的 GPU 初始化 CubeCL。创建张量前预留 4 B，以同一张量的句柄取得租约。Scalar 同时借用该张量、租约里的资源、登记设备和已激活额度。绘制只从租约读取缓冲和偏移，先核对账本身份、4 B 额度、张量及切片长度、存储用途、对齐和范围，再申请 60 B 目标。借用持续到提交完成，退出作用域时依次释放租约、张量和额度。GPU 不再公开 register_scalar，裸句柄和另一份额度都不能用来构造 Scalar。预览类型随消费端迁至 pensieve_brush::Preview，Studio 沿用原来的持有和注销顺序。
- CubeCL 创建不计入直接 wgpu 创建次数。CubeCL 可能按整页分配和延迟归还，池、驱动缓存、着色器、egui 与交换链等内部申请不受此逻辑额度约束。裸 wgpu 句柄仍用于互操作，新增受管申请必须走上述入口。实际设备内存仍可能不足。

## 静态公式

对 N 点及非负整数 SH 阶数 d，令 P = 4N × [3 位置 + 3 缩放 + 4 四元数 + 1 不透明度 + 3(d+1)² 颜色系数]。采用 FP32。按固定 Brush 的 train.rs 和 adam_scaled.rs，只有 SH 的二阶矩约简至每点一个值。GaussianLayout::estimate 使用检查算术，零点返回零，超出 u64 返回 None。单个位图按字节向上取整，后端实际对齐另计。

| 分项 | 字节 | 1,000,000 点 SH3（B） | MiB |
| --- | --- | ---: | ---: |
| 基础参数 | P | 236000000 | 225.067139 |
| 稠密梯度 | P | 236000000 | 225.067139 |
| Adam 一阶矩 | P | 236000000 | 225.067139 |
| Adam 二阶矩 | 4N × (10 + 1 + 1) | 48000000 | 45.776367 |
| 单选择位图 | ⌈N / 8⌉ | 125000 | 0.119209 |
| 核心 | 3P + 48N + ⌈N / 8⌉ | 756125000 | 721.096992 |

1 MiB = 2²⁰ B。相对 §9 的约 721 MiB 多 0.096992 MiB，源于取整。按表中已舍入分项相加为 721.12 MiB，较精确值高 0.023008 MiB。该估算不含预览、临时工作区和内存池。§9 的 Truck 历史约 5299 MiB 来自不同点数和训练负载。

## 本地复验

仅限 [内部无权重组合](payload-isolation.md) 的 macOS arm64 测试配置。需要 Python 3.11+、Rust 1.100.0 和已缓存的锁定依赖。根目录执行以下命令，输出目录须为新目录。

```sh
set -e
python3 -B tools/check_admission.py --purpose internal --sample mock-11
python3 -B tools/check_isolation.py --purpose internal --brush "$HOME/Projects/brush"
cargo test --workspace --locked --offline
python3 -B benchmarks/allocation.py run target/allocation
python3 -B benchmarks/allocation.py verify target/allocation
python3 -B benchmarks/test_allocation.py target/allocation/round-1.jsonl
```

普通测试在三个独立 Metal 进程中分别注入 63、64、65 B 限额。4 B 活跃时再预留 0、1、2 B，均只剩 59 B。拒绝 60 B 申请前后比较完整账本快照以及 wgpu-core 的缓冲创建、纹理创建和队列提交事件数。拒绝窗口之外回读同一张量再验 121。64、65 B 两组释放 1 B 额度后重试，检查只创建一张纹理、提交一次且活跃恰为 64 B。63 B 无法容纳这两项。

[采样与核验脚本](../benchmarks/allocation.py) 从准入日志取已扫描的 pensieve-brush 单元测试程序，启动三个独立进程。长测通过 [专用测试](../benchmarks/allocation.rs) 逐轮执行，保存 round-*.jsonl 和同名日志。每行记录进程 PID、设备及注册表 ID、阶段、进程内单调相对 ns 和父进程 UTC Unix ns，容量单位均为 B。核验可脱离 GPU 重放。三组数值存在交叠，不能跨组相加。

核验器按阶段的已知分配顺序逐行重算三项高水位，包含每次激活前的短暂预留。针对本探针的 100 ms 休眠，预热和持有窗口要求两种时钟相邻间隔均在 [95, 200) ms，含跨至下一阶段的末段。实测频率须在 8 至 10.1 Hz，时长允许比目标短 0.01 s 或长 0.2 s。长暂停、时钟跳变和缺样会使该轮无效，需保留原始记录并另起目录重测。[负控](../benchmarks/test_allocation.py) 在临时副本验证单样本窗口、缺样、时钟重复、阶段截断和中间高水位篡改。

| 平台及实际受管资源采样 | 分配器、池和账本 | 静态估算 |
| --- | --- | --- |
| 父进程通过 proc_pid_rusage v0 读取测试 PID 的 ri_resident_size 与 ri_phys_footprint。子进程通过 MTLCreateSystemDefaultDevice 的 currentAllocatedSize 读本进程默认设备，核对 Metal 后端和设备名。managed 读取实际 CubeCL 切片 size、wgpu Buffer::size 及 RGBA8 纹理尺寸计算逻辑载荷。 | wgpu generate_allocator_report 缺失时 allocator 为 null。CubeCL memory_report(Device).usage() 汇总全部流和辅助池的 bytes_in_use、bytes_reserved，初始化前为 null。账本记录当前 reserved、active、各自和同时在账高水位、直接创建次数。 | layout、total 为上表五项及合计。Python 用独立整数公式核对，逐阶段检查资源与账本、取消及释放。 |

空载基线取打开设备后、导入 CubeCL 前。执行 11² = 121 和 3×5 预览，随后按五项尺寸逐个创建真实空缓冲区，逐次提交 GPU 清零并等待完成。额外预留 1 MiB 后取消，持有全部资源预热 10 秒、采样 60 秒，每次握手后休眠 100 ms。最后分批释放并等待。阶段切换也采样。峰值为全轮观测最大值，增量相对于空载，打印首次峰值阶段、时点与末值。预留瞬时高水位以锁内记录为准。进程读数在子进程发出设备快照且资源仍存活时采集，有 IPC 时差和采样开销，可能漏掉阶段内瞬时峰值。取不到的字段保留 null，必要时补用 Instruments Metal System Trace 或驱动分配跟踪。

Apple 统一内存下 RSS、物理 footprint 和 Metal 分配口径不同。默认设备计数适用于本次单 GPU 主机，未证明多 GPU 对应关系。这里仅测无窗口分配与持有，缓冲区大小模拟核心布局，无模型、训练、投影、排序、交叠、图像、增密及 1080p 视口负载。不能从中推导 FPS、独占显存或校准后的预算。发布构建和 A/B/C 场景待相应故事与准入条件具备后补测。
