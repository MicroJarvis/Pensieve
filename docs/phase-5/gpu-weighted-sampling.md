# S00 / S13 seam：WGSL 加权 donor 抽样

归属 P5-F02，延续[真实增长抽样观测与 CPU 重放](refinement-sampling.md)。本切片
把同一整数hash、Efraimidis–Spirakis key及完整稳定排序放到真实GPU执行，提供
`native_weighted_sample_gpu`；25次dispatch后读回完整draw。默认worker、模型增长、
relocation/MCMC、全状态迁移与resident refinement仍待后续切片，不推进P5-F02。

## 参考与输入输出

固定参考pin仍为`9a24f09927944a795e7ba1bd8243a625bf419479`，算法与采集来源
沿用[已有契约](refinement-sampling.md#参考行为与采集边界)。未增加或改写native
采集工具，既有21个draw、2,385个key及raw身份/源绑定由严格IO reader准入。
本次不修改production-stage、production-RNG、refinement-sampling fixture或旧checkpoint。

输入借用`[[f32;2]]`、可选int32 mask、K与seed；shape须`0<K<=N`，两lane均finite，
lane0非负；lane1只保留输入语义，不作为概率分母。CPU与GPU共用shape/单行准入，
CPU计算及排序策略保持原样。输出沿用`NativeWeightedSample`：按源索引的原始
可排序key、完整source rank、前K个selected、严格负key的eligible和host payload界。
GPU输出另附bounds、25次dispatch、上传/读回字节，失败不发布draw。

## Shader 和窄 GPU 边界

train拥有[WGSL](../../crates/spirula-train/shaders/native-weighted-sample.wgsl)及
[编排](../../crates/spirula-train/src/gpu_weighted_sample.rs)。gpu只新增
`dispatch_native_weighted_sample`，限定`native-weighted-sample/1/layout1`与
`keys|histogram|prefix|scatter`，复用已验证的uniform16 + readonly storage +
readwrite storage ABI、context/generation/alias/usage/range校验和资源账本。
不暴露wgpu类型，不增加application/UI边。

| 缓冲/阶段 | 布局或规则 |
|---|---|
| Params16 | N、seed、radix shift、use_mask四个u32；每轮参数独立保留，不原地覆写在途uniform |
| input | 每源12B：weight0 bits、weight1 bits、mask是否非零 |
| 双state | 每源16B：sortable key、source index、实际GPU hash、flags（eligible/NaN状态）；其后16×ceil(N/64)个hist/prefix u32 |
| keys | 实际wrapping hash仍使用256宽block/lane坐标，与WGSL的64线程dispatch宽度分开；生成key/iota/hash/flags |
| 八轮radix | 4-bit LSD histogram→prefix→scatter；workgroup内按原lane顺序求rank，group前缀维持全局稳定性；仅按key排序，tie保留source初始顺序 |
| readback | 最终state的16N字节记录前缀；host只解码/重排到输出索引，不排序或重算浮点key |

原P4-F04的histogram/prefix/scatter结构作为已验证的实现方式，训练shader按
自己的32-bit key/record布局实现；不把densify包装成render tile/depth，也不扩张
通用GPU API。host逐行验证GPU实际hash、完整source permutation、key全序与
tie、flags/eligible及NaN；hash复算用于检查GPU输出身份，不替代GPU key生成。

GPU快速数学可能抹掉signed zero或假定除法finite，因此只对IEEE边界显式写bit：
mask赋+0，零权重按除数符号产生±0；`log(1)=0`且正权重时写+Infinity；0/0
用flags标记并拒绝。finite key仍用原始f32表达式，没有换分布、归一化权重或
近似排序。既有正常权重与边界probe均对原版直接验收；尚不从这组证据外推
所有subnormal/极端权重、近tie或其它GPU后端的完整生产轨迹一致性。

## 预算、取消和失败

`NativeWeightedSampleGpuBounds::for_shape`在分配前计算，G=ceil(N/64)：

| 项目 | payload字节 |
|---|---|
| input | 12N |
| 每个state | 16N+64G |
| readback | 16N |
| 9个uniform | 144 |
| GPU同时存活峰值 | **72N+128G+288**，包含input/uniform的全部upload staging、两个state及readback staging |
| host同时存活上界 | **36N+4K**：packed input、mapped bytes、keys/order/selected；输入借用、容器/allocator/cache/driver额外开销不计 |

operation的source/host/GPU预算和context剩余预算独立检查；最大buffer/binding、
u32寻址、dispatch组数和320B workgroup scratch也预检。64线程组沿用现有ABI
要求，pipeline creation再由设备验证。超限不先pack输入或创建GPU资源。

API独占空的unsubmitted queue，外部pending任务拒绝且保持原样。准入后在输入
验证/pack、每个dispatch前与decode每256行检查取消。submit前错误丢弃本次pending；
accepted submission超时由context保留，调用者显式settle后重试；map超时释放
本次ticket。GPU等待使用既有30秒上限，不声称等待内部可被token立即抢占。
关闭/lost/stale/foreign handle均拒绝；不静默降到CPU，不改任何模型状态。

## 验证与范围

2026-11-07，Apple M5 Max / macOS arm64 / wgpu Metal。测试直接读取严格原版
fixture，沿用首次CPU重放前冻结的`abs<=2e-6+3e-6*abs(reference)`；±0/+Infinity、
完整rank/eligible/selected精确比较。2,385个GPU key全部通过，最大finite相对
误差`2.1537449388788725e-7`；21个draw的完整排序和donor精确相同。
未放宽门槛，亦未把此前原版84通道差异作为Rust容差。

65,537源、K257、跨1,025个64线程组的压力使用非均匀权重、零权重与mask：
key对CPU满足同门限，完整GPU rank精确等于GPU实际key的独立host全排序，
ties稳定；GPU账本peak **4,850,152B**，等于bounds，返回current=0；host payload
界 **2,360,360B**。压力排序证明使用独立host sort做测试期对照，运行API无host
sort。该生成样本不冒充原版golden，也不要求所有近tie样本的CPU/GPU浮点排序
天然相同。debug非隔离调用约47ms仅为诊断，不构成训练性能或加速承诺。

专项6/6：原版全draw、IEEE/mask边界、预算/非法输入/取消、完整所有权与故障
恢复、压力、窄dispatch准入；原CPU回归5/5，decode完整性单测1/1。
OOM、submit failure、map deadline、accepted timeout→settle→retry、foreign
pending/context/pipeline、alias/短uniform/范围、family/version/entry与lost均覆盖。
最终required-GPU完整verify **9/9（566.9秒）**，workspace tests
516.2秒、clippy39.6秒；310 fixtures / 13 format checks，docs75 features /
122 files / 824 links / 26 error codes。代码tip/FF合并记录在phase README；外部artifact ID为
`gpu-weighted-sampling`，记录最终源码hash、原版fixture身份、日志与合并保留证据。

此API提供staged GPU draw。接入完整refinement仍须消费同owner积累的conditioned
score、真实死亡mask和step seed，实施split/迁移/增长事务并核对参数、moments、
counters与量化状态；完整S00/S13及默认生产worker的门禁继续保持开放。
