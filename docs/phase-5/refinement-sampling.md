# S00.6 / S00.7：真实增长抽样与独立重放

归属 P5-F02；在[生产阶段观测](production-stage-oracle.md)与
[采样后态](production-rng-state.md)之后，补齐本配方的 revised growth 随机
选择证据。实际 TrainerSession 的两次 LAS-add 仍调用原始算法，保存权重、原始
浮点排序键、稳定排序全序和 donor，Rust 独立重算。它不关闭完整 S00、S12/S13
或 P5-F02，不切换默认 worker，也不把固定 donor 重放当作完整生产 RNG。

## 参考行为与采集边界

固定 pin `9a24f09927944a795e7ba1bd8243a625bf419479`：

| 来源 | 行为 |
|---|---|
| `EngineDensify.cpp:525–595` | revised relocate 先于 growth；本配方无死点，两次 growth seed 为 `2*step+1`，即5/9；sample weight为空时使用原始accum float2 |
| Vulkan `kernels/Densify.cpp:364–419` | `wswr_sample`固定stride=2，lane0作为权重；每行生成key，iota后按原始unsigned32稳定radix排序，再拷贝前K个index；eligible计数不是截断样本数 |
| Vulkan `shaders/densify.slang:258–274,417–450` | wrapping integer hash(seed,block,lane)，block/lane按256线程计算；`u=float(hash)*2^-32`；`w/log(max(1-u,1e-30))`；mask为0将key设为+0；float bit翻转为可排序u32 |
| Vulkan `kernels/Densify.cpp:856–912` | 原始LAS-add消费选中的donor，继续原始split、全状态迁移与量化copy；不另行抽取host RNG |

[工具](../../tools/native-refinement-sampling-golden/README.md)复用原版stage入口与
仅改变DataManager seed的setup接缝。四个Engine单元仍仅重命名导出符号；新增
backend wrapper直接include原始Vulkan Densify.cpp，只将LAS-add与sort调用转发到
只读observer。原始函数各执行一次，shader、key生成、radix sort和split未改。
backend对象放在原静态archive之前，archive本身不写入；原单元重编control与
admitted object逐字节相同：106,896B，SHA-256
`e730f9a401b458808d0be995829a1a12cb10b5835c6c672118efc18b6914b129`。
命令、depfiles、替代对象和binary都归档，base receipt前后核对。

三次新进程均执行真实六步训练、两次增长、完整checkpoint。实际step2为
source4→选1，seed5、donor3；step4为source5→选1，seed9、donor4。seed42两次
权重/key相同；seed7权重不同，但这两次donor仍相同。实际frame/count trace再与
现有production-stage fixture核对，不从最终模型倒推donor。

完整checkpoint与stage输出保存后，reset转发边界额外调用原始内部sampler做
五个operator probe：零权重、mask且K>eligible、seed0、257/513源和高位seed。
它们不改变已保存训练轨迹，也不表示这些都是已覆盖的生产配置分支。
首次失败构建仅因backend对象位于archive而不是直接link列表，已按真实link修正；
未修改参考构建或算法。

## Rust 消费与冻结门禁

[独立fixture](../../fixtures/oracle/refinement-sampling-v1.json)保留三份原始JSON
字符串及各自bytes/hash，共21次draw、2,385个key。文件135,081B，hard cap
256KiB；caller只能降低。六份新/复用工具源码独立绑定；原stage fixture与
旧checkpoint字节保持原样。IO的[严格读取器](../../crates/spirula-io/src/oracle_manifest/refinement_sampling.rs)
检查精确schema、所有profile/seed/step/shape、probe输入、finite权重、raw身份、
完整稳定排序/prefix/eligibility、生产frame/count与健康stage身份链。

train的[CPU算子](../../crates/spirula-train/src/native_weighted_sample.rs)从原始
weights重算wrapping hash、u/log/key和离散draw。使用`(key,index)`原地排序保持
稳定tie语义，不复制C++源码。lane1不作为分母；mask不改变source index。
owned向量payload峰值为`8*N+4*K`，输入借用不计；分配前检查预算和shape，
每256行检查取消，排序前后检查取消。排序本身同步，未宣称中途可抢占或GPU常驻。
没有在此实现WGSL refinement、model增长或发布完整训练generation。

首次Rust重放前固定finite key门槛：`abs_error <= 2e-6 + 3e-6*abs(reference)`；
signed zero/+Infinity、eligible、完整rank与selected全部精确比较。实际2,385个
key全部通过，最大finite相对误差`2.2212236587862834e-7`。该门槛只适用于
本key算子，不能传递为参数/像素/完整训练容差，也未因Rust失败调整门槛。

零权重得到−0，mask赋值为+0，raw unsigned翻转后−0排在+0之前；相同key按
source index稳定排序。seed0首个hash=0，正权重除以`log(1)=+0`得到+Infinity，
在本probe中合法且排末尾；其它stage/checkpoint没有非finite豁免。CPU算子对
0/0 NaN明确拒绝，未把这个尚未覆盖的native异常位模式当作已对齐分支。

反例覆盖漏draw、错序、relabel、重算hash后的iota/sort/prefix/eligible/mask、
无效权重/word/seed/split参数、raw/stage/setup/frame/count、duplicate JSON、预算
与symlink。独立训练重放反例还伪造可保持完整sort和donor的key并重算raw hash：
IO结构校验通过，数值重算仍检出，不能靠排序一致或文件hash冒充算法对照。

## 证据与未完成项

2026-11-07 macOS arm64 / Apple M5 Max / Vulkan-MoltenVK，artifact ID
`refinement-sampling`：final/repeat各独立build并运行三进程，21/21对应抽样记录
逐字节相同，见`repeat.json`；同一capture重复打包字节相同。直接提交来源为
`final-sampling-trace.json`，SHA-256
`19ab1a013bd3a649c48fcdf654f700d53df2c50fef3f9634c1ee06e2bb0da593`。
五项existing/workspace/nested输出拒绝通过，1228个capture文件和package保持
字节不变；六个native进程的356个stage float段及24个checkpoint float数组逐一
finite，分别见`refusals.json`和`finite-audit.json`。

IO专项7/7、fixtures3/3、训练重放/边界5/5、源码绑定6/6（含旧stage/RNG用例）及
相关all-target/all-feature clippy通过。最终完整verify结果在phase README登记。

最终 required-GPU 完整verify **9/9（552.3秒）**，workspace tests502.7秒、
clippy38.3秒，310 fixtures / 13 format checks；门禁时docs 75 features /
121 files / 810 links / 26 error codes。最后仅同步验收结果及两条交叉引用，
再次docs（812 links）/fixtures/diff检查，代码tip与FF合并对应本切片提交。

仍开放：真实relocate的mask/原子dst配对、oversize/learned/ROI与零/异常权重
生产路径、MCMC的CDF与抽样、float-hash noise/random walk、背景、初始化随机
分布缓存后态、DISK/validation/deficit/progressive全会话；WGSL设备态消费与
完整refinement状态迁移；Rust连续生产轨迹、冻结分支门禁及正式质量/时间。
额外同步会改变时序，本切片不测训练性能，也不撤销此前84通道张量差异。

后续[WGSL加权抽样](gpu-weighted-sampling.md)已消费本页原始21个draw，GPU key
生成和完整稳定radix排序通过同一冻结门限及离散序硬对照。新增staged GPU draw
的预算/释放/失败重试已验收；完整refinement的score/模型状态消费仍保持开放，
本页native工具及所有fixture字节不变。
