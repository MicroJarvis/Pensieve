# S00.6：真实生产 DataManager 的随机后态

本切片补充[生产张量观测](production-stage-oracle.md)：同一原版会话的采样
证据由seed/frame推进到实际MT状态、持续group顺序、epoch schedule和游标。
范围仍为FP32/nonfused/CPU/B1/uniform、四个8×8图像、六步、无validation fetch，
不关闭完整S00.6/S00.7或P5-F02，不新增产品checkpoint或默认worker路径。

## 来源与只读接缝

[工具](../../tools/native-production-rng-golden/README.md)复用已准入fresh CMake
receipt、production-stage的原版调用顺序与仅改seed的setup接缝。四个Engine单元
仍只重命名导出符号；TrainerCore、EngineTrainStep和shader沿用原生产对象。
新wrapper直接include原始`data/DataManager.cpp`，在同一编译单元末尾增加只读
函数，使用`-fno-access-control`访问真实私有实现。参考源码/头文件字节、class
定义、layout和算法均未改，不通过结构体复制、指针偏移或另造采样器猜测状态。

原DataManager单元使用真实compile-db参数，在开关该flag时分别重新编译，
两个object逐字节相同，且实际也与基础receipt中的原object相同：239,976B，
SHA-256为`477e227acfc780e0eb248a6b59b2c6c72b19c98aa2bfa1f4e8d5ef2a931ad1ac`。
新增observer函数使最终wrapper object不同，不能拿整个wrapper hash充当生产
原object hash。来源证据分别记录原对象、新对象、控制对象、命令、depfiles和
binary；receipt在采集前后核对。它不是跨编译器ABI保证。

entry通过include复用原production-stage observer，只在其managed forwarding
调用处增加before/after观测。每个函数仍调用原managed函数一次，实际DataManager
和preprocess/group/epoch/refinement顺序不替换。观测在sampling mutex内读取；
本profile只接受CPU，不把锁内快照当作DISK在途/ready队列的一致快照。

每条原始记录保存：实际seed/cache/B/deficit/first_step；issued和schedule cursor；
last divisor；train/val索引；group的尺寸/model/distortion/redistort/K/cursor和
持续indices；完整schedule的sub-batch group/divisor/picks；MT19937-64标准stream
的312个u64字和由克隆得到的8个peek。std stream使用classic locale。原始JSON文本
和长度/hash同时提交，读取时重新验证；不能改state再只更新外层文件hash蒙混。

observer用标准`operator>>`恢复克隆，核对engine相等并比较624个后续输出。
它只抽取克隆，不推进live RNG，最后再次核对live RNG未变。Apple libc++的
`operator<<`输出从下一个lazy-twist位置开始旋转的312字，不输出内部cursor；
不能误读为其他STL的312字+cursor格式，也不能把它逐字与Rust eager-twist内部
数组相比。Rust将该标准stream作为twist输入，然后对照现有sampler的克隆输出，
跨两组312输出核对完整continuation，没有复制第二套训练调度实现。

## 真实后态与 Rust 消费

[fixture](../../fixtures/oracle/production-rng-v1.json)独立保存三次新进程的36条
边界记录，保留`production-stage-v1`所有字节。当前fixture为263,807B，hard cap
512KiB，caller只能降低。六份新/复用工具的源字节由xtask独立绑定；fixture根
可由`SPIRULA_FIXTURES`外置。stage manifest hash绑定原始输入/profile，stage reader
先验证所有typed payload，再由现有COLMAP reader读取四图metadata供Rust sampler
构造。不执行C++/Python/GPU，也不解析不受预算约束的大数据集。

IO的[严格读取器](../../crates/spirula-io/src/oracle_manifest/production_rng.rs)
验证精确schema/来源/3 runs/12 boundaries、raw记录hash、完整状态字数/十进制范围、
group几何/索引、schedule/游标/issued、seed转发、实际consumed frame与生产stage
fixture一致，再使用[现有uniform sampler](../../crates/spirula-io/src/native_uniform_schedule.rs)
验证真实后态。每个边界比较624个输出，共**22,464个**，并核对group order、实际
schedule、跨epoch前后游标和已消费帧。8个peek是额外核对，不替代312字的完整
continuation；修改第301个状态字、保持peek不变且重算hash仍拒绝。

| 边界 | issued / cursor | seed42行为 |
|---|---|---|
| before step0 | 0 / 0 | group与schedule均为0,2,1,3；已完成constructor及首轮双shuffle |
| after step0..3 | 1..4 / 1..4 | 不额外抽取RNG，首轮schedule逐项消费 |
| after step4 | 5 / 1 | 跨epoch；group变为2,3,1,0；schedule变为1,2,3,0；RNG同步推进 |
| after step5 | 6 / 2 | 消费第二轮第二项，不额外抽取RNG |

seed42-a/b的12组对应状态相同，seed7状态不同；三个run共36条记录，帧序分别为
`0,2,1,3,1,2`和`3,1,2,0,0,2`。两个最终工具的独立build/capture（final/repeat）的36条RNG原始记录逐字节
相同；更早第一版仅克隆比较8输出，与最终624输出版的记录也相同。
这把本配方的离散采样后态与[张量重复差异](production-stage-oracle.md)区分开：
前一次同seed张量存在84通道差异，不能归因成已证明的DataManager seed/顺序差异，
也不能据此认定已排除所有GPU或其他随机来源。没有放宽任何Rust浮点门槛。

## S00.6 随机来源清单与边界

下表是固定pin相关路径的源码盘点，动态验收仅限上述sampler profile；表中的
“无持久RNG”指函数从seed/参数计算，不代表输入浮点与GPU执行顺序完全确定。

| 来源 | 固定参考位置 | 状态、分布和抽取顺序 | 本切片证据 |
|---|---|---|---|
| 普通点云splat seed | `TrainerCore.cpp:230–321` | 局部mt19937(42)；超cap先shuffle；repeat jitter的normal先于每点4个quat normal；all_same分量再uni；最后每SB lobe两个uni | 既有seed golden和实际初态；局部normal distribution缓存/函数退出后态未在此捕获 |
| PLY补基与append | `TrainerCore.cpp:324–424` | PLY路径另建mt19937(42)/uni用于缺SB；append再次调用seed_splats建立局部流 | 不提升扩展初始化验收 |
| 随机点云 | `RandomPoints.cpp:110–143` / `RandomPoints.h` | mt19937_64(cfg.seed)；box每点3uni，Gaussian每点3normal，ellipsoid再uni半径；之后RGB byte分布 | 本配方已有点，未激活；后态/合法分布逐项仍待 |
| DataManager构造/epoch | `DataManager.cpp:1198–1215,1875–2013` | seed0取clock，否则明确seed；group rewind先shuffle；build再shuffle groups；uniform复制，deficit按u01随机取整并shuffle multiset；最后shuffle schedule | CPU/uniform/B1实际全MT后态和group/schedule已对照；deficit/progressive/多组/validation动态分支仍待完整会话证据 |
| validation取组/rewind | `DataManager.cpp:1850–1863,2272–2294` | GroupSampler discrete_distribution与train共享_rng；train fallback rewind也消耗它 | val为空且未fetch；不能继承为启用validation的后态证明 |
| randomized background | `TrainerCore.cpp:719–729`；`EngineBackground.cpp:112–122`；`background_noise.slang` | step低31bit seed；host临时mt19937的一次输出按levels取余；shader按seed/cell/batch hash生成颜色，无持续engine流 | 仅源码盘点；背景启用/组合、pixel结果与所有参数仍待动态验证 |
| revised/MCMC donor与growth | `EngineDensify.cpp:525–595`；Vulkan `densify.slang:258–274,417–431,885–960` | revised growth seed=2step+1，oversize额外偏移；MCMC relocate/add用2step及2step+1；整数hash keyed by seed/block/tid；CDF与float key还依赖实际score/归约 | 后续[真实growth重放](refinement-sampling.md)已捕获本配方两次实际weight/key/rank/donor并独立CPU对照；relocate的dst配对、MCMC/CDF及更广分支仍开放 |
| score random walk / per-step noise | Vulkan `densify.slang:33–109,201–250`；`shaders/densify.slang:24–80` | float hash14 / randn3由实际mean/quat等输入计算；无另存host RNG流；浮点hash敏感于输入与执行 | 源码盘点；噪声/输入/分支及误差机制仍待逐通道golden |

因此仍开放：其他随机源的完整动态抽取与缓存后态；DISK发号/完成/消费及在途边界；
validation/deficit/progressive全会话；default quantized/fused及广覆盖；真实Rust连续
轨迹重放和冻结门槛；正式质量/时间。读取器不是product resume reader；std stream
虽可在克隆中恢复RNG，仅保存这份fixture不能恢复GPU、decode队列或整个训练会话。

## 验证与外部证据

IO production RNG专项9/9；原uniform/batch/异尺寸回归6/6；fixtures3/3；source
binding5/5（含此前stage3项和本次2项）；io/xtask all-target/all-feature clippy通过。
拒绝测试含重算hash后的远端state字、peek、跨epoch group/schedule/issued/cursor、
错误seed/frame/validation/deficit、缺字/溢出/非规范十进制/全零、缺段/错序、raw/stage
身份、duplicate JSON、预算、symlink与六份过时工具。正常Rust门禁不启动native工具。

2026-11-07，macOS arm64 / Apple M5 Max / headless Vulkan-MoltenVK；artifact ID
`production-rng`，`first capture with spaces`和`final capture with spaces`保留原始
构建/运行及状态，`final-rng.json`为提交fixture的直接来源。基础receipt SHA-256仍为
`c067cf9e3ee01b78c35a5831478fc17b11971be4c585a7f4c1ee5b63bf56d161`。
fixture SHA-256为`b26f77bb7b5564162216362d64e94ae8bea88d0bb0003cf8a8b1d2df69b4381d`。
同一最终capture重复打包字节相同。`repeat-state.json`记录final/repeat的36条
状态一致；`refusals.json`记录existing capture/fixture、workspace build/package、
嵌入capture输出五项拒绝。拒绝后1265个capture文件及package字节不变，workspace/
nested输出未创建。六个最终/重复native进程的原始stage/checkpoint f32另经finite审计全部通过，
见`native-finite-audit.json`；不从中推断数值确定性或Rust轨迹通过。完整最终verify
在同次提交的phase README登记；P5-F02保持当前。

最终 required-GPU 完整门禁**9/9（260.1秒）**，309 fixtures / 12 format checks；
docs 75 features / 120 files / 799 links / 26 error codes。首轮打包回归的临时target
路径错误已修正，专项2/2及完整复跑通过；没有修改产品/打包代码。最终记录补齐后
再查docs/fixtures/diff，代码tip与FF合并对应本切片提交。
