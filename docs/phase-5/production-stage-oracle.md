# S00.5 / S00.6：受限生产会话的 typed 阶段观测

本切片归属 P5-F02，以固定 `9a24f09927944a795e7ba1bd8243a625bf419479`
的真实 TrainerSession 建立可由 Rust 读取的生产张量证据。范围为 FP32、非 fused、
CPU cache、B1、六步和两次增长；bilateral grid / PPISP 保持启用。它不关闭完整
S00.5、S00.6、S00.7 或 P5-F02，也不改变默认 Rust worker 的执行路径。

## 生产调用与阶段

[离线工具](../../tools/native-production-stage-golden/README.md)复用已准入 fresh
CMake receipt，前后完整核对基础对象、源码、shader 和依赖。仅将四个原始单元
`EngineDataManager.cpp` / `EngineLoss.cpp` / `EngineOptim.cpp` / `EngineDensify.cpp`
以导出符号重命名重新编译，使用记录的真实 argv；原算法字节不改。observer
替代 entry 并提供转发拦截器，各调用原函数一次。`TrainerCore.cpp`、
`EngineTrainStep.cpp` 与所有 shader 沿用原始生产对象，不重组训练阶段。

setup 拦截器只将 `DataManagerConfig.seed` 从 0 改为指定非零值，其余参数原样
转交；不替换分组、采样或预处理。每个 seed 使用新进程。执行真实 3dgs preset、
显式 recipe 和 `train_resolve_macros`，再 `check_config` / `load_dataset` /
`setup_engine` / 六次 `train_step` / 完整 checkpoint 保存。

| 记录 | 实际边界 | 已保存内容 |
|---|---|---|
| initialized | setup_engine 返回 | full-capacity 模型，4 个有效 splat / 容量16 |
| forward | 生产 loss 入口，已完成原版 appearance 前向 | 原版 query 导出的 render/GT、Ts、已安装 viewmats/内参/畸变 |
| backward | 原版 loss + raster/projection backward 返回 | full-capacity world gradients、conditioned loss map、RGB/Ts cotangents |
| optimized | splat optimizer 返回，appearance optimizer 之前 | 模型、m1/m2、radii/scores/age/packed visits |
| densified | 原版 densify 返回，appearance optimizer 之后 | 同上，含真实增长后的状态 |
| committed | managed step 返回 | 实际 post-camera frame slot 和生产返回的 loss/count 字段 |
| final | 第六步后 | full-capacity 核心状态，随后保存原始完整 checkpoint |

每次运行 32 records / 388 stage tensors，另存 checkpoint 全部 26 arrays 和
原始 state.json。这里“完整”指原版writer的`full_resume=1`产物全量保存，
不证明其中包含DataManager RNG或能够位级恢复。三次合计 **96 records / 1,242 typed segments**。source=4，
逐步有效数量为 **4、4、5、5、6、6**，容量始终16；不将 source/valid/capacity
混为同一数。`num_added` 在原版 step2/4 各为1。

输入是提交的小型四相机 8×8 COLMAP 和四个彩色点。`images.txt`保留最后图像
的空observation行，根.gitattributes仅为该路径关闭blank-at-eof检查，不改采集字节。未从 PLY 导出筛选后的值
反推模型；正常 stage/checkpoint f32 全部 finite，不过滤异常。forward、GT、
gradients 和 optimizer moments 非零，首次 optimizer 后 means 实际改变。
生产返回的 loss 标量包含异步读回/占位语义，只保留原始返回值，不作为同一步
独立质量指标。observer 使用 roundtrip double 输出返回的 f32 值，避免文本截断。

原 checkpoint 的 `sh_degree=5` 是第六步请求值，`num_sh=15` 是实际 SH3 的
非 DC 存储布局。原版 `TrainerSession::train_step` 按 step/warmup_every 请求
0..5；Vulkan `KernelCommon.h::color_spec` 按存储 stride 限制实际求值阶数。
读取器分别验证请求值和存储值，不将它解释成 SH5，也不修改 pinned 行为。

## schema、消费与拒绝

[fixture manifest](../../fixtures/oracle/production-stage-v1/manifest.json)的独立
production schema 绑定 profile、来源 hash、15 个必需 payload、三个 run、阶段
序号/step、输入、完整251字段 effective config 和精确 recipe。仅把 portable
config 的 `data` 记为 `input`；机器绝对路径的运行配置留外部。原始数字正
Infinity 仍只在 `outlier_threshold` / `max_world_size` 允许，复用既有 normalizer，
不替换普通字符串。host-observation profile 的预算不变。

[IO reader](../../crates/spirula-io/src/oracle_manifest/production.rs)先校验全部
metadata，再载入 payload：dtype 仅 little-endian f32/i32/u32，rank≤4，非零 shape，
C byte strides、checked element/offset/byte arithmetic，连续覆盖 blob，不允许
重叠/空洞/尾段；身份、shape、units、顺序和各阶段张量集合严格匹配。之后验证
whole-file/segment hash、finite、checkpoint全部标量/appearance布局，以及 final
核心模型/moments/counters 与原 checkpoint 的字节一致性。

硬限为 manifest **512 KiB**、blob **4 MiB**、payload 总计 **8 MiB**、每张量
**262,144 elements**；caller只能降低。较大的 tensor cap 用于实际73728元素的
bilateral grid checkpoint，不是放宽数值容差。当前 blob **2,396,232 B**，manifest
**296,555 B**。读取只使用 host 内存；缓存已准入 blob，后续文件改动不会改变读取
结果。公开 metadata 仅从 bundle 借用，外部/克隆 tensor 不能寻址其他 bundle；
单次 f32 decode 按张量界限分配。源目录读取期间仍需保持私有，无并发敌对变更。

普通 fixtures 检查所有 production payload 均被根清单列出；xtask 再将
observer/build/repackager hash 绑定实际仓库源码，`SPIRULA_FIXTURES` 独立于源码根。
Rust 门禁不启动 Python/C++。仅重复报告的`max_abs`从core保留的原始数字token
经std解析为精确舍入f64，再与实际张量重算结果严格比较；不允许通过解析的1 ULP
差异调整比较容差，也不改变旧checkpoint/digest使用的serde_json解析语义。

## 同 seed 重复与未关闭条件

最终三进程的实际帧序：

| run | seed | 六步 frame slots |
|---|---|---|
| seed42-a | 42 | 0,2,1,3,1,2 |
| seed42-b | 42 | 0,2,1,3,1,2 |
| seed7 | 7 | 3,1,2,0,0,2 |

[repeat.json](../../fixtures/oracle/production-stage-v1/repeat.json)保存414个
配对通道的 changed count、首个差异元素和 max_abs，由 Rust 从实际字节重新计算。
最终采集中330通道数值相同、**84通道有差异**；最早为 ordinal26（step5 forward）
的 render_rgb，最大绝对差约 **1.05724e-5**；后续梯度、参数和 moments 亦有差异。
checkpoint bilateral grid 的5865元素不同，最大绝对差 **0.07999999821186066**；
其 AdaGrad accum 的6202元素不同，max_abs **7.556839265454585e-9**。
完整逐通道原始统计保留，不筛选成仅支持成功结论的子集。

较早的第四次采集中核心张量相同、仅两个 appearance checkpoint通道不同；
最终重建并独立运行后出现上述84通道差异，以最终 fixture 为准。固定 CPU/B1
和 sampler seed 可固定本配方帧序，尚不能证明完整状态可确定重放。这里不归因
到某一随机源/原子顺序，也不将0.08或其他观测差值直接接受为Rust容差。

仍待：默认量化/fused与更广生产分支；中间投影/appearance/donor等完整观测；
DataManager其他模式的RNG后态、其余随机源算法/状态/抽取顺序；DISK issue/complete/
consume trace；真实Rust逐算子/轨迹重放和冻结阈值；正式质量/时间门禁。
此 observer 额外同步/读回会影响执行时序，不提供训练性能结论。
后续[生产采样后态](production-rng-state.md)已在同一受限CPU/uniform/B1配方中
捕获真实312字MT状态、group/schedule/cursor，并对照Rust完整continuation；
该新增证据不关闭上述其他模式/随机源，也不修改本页张量重复差异结论。
后续[真实growth抽样](refinement-sampling.md)另存本配方两次LAS-add的实际
weight/key/stable-rank/donor，并由Rust CPU独立重算；完整relocation/appearance/
noise及连续生产轨迹仍开放，本页96个stage与checkpoint原始字节不变。

## 2026-11-07：生产阶段边界的 Rust 重放

新增 `spirula-train/tests/production_stage_replay.rs` 读取同一 typed bundle：三个
真实进程的 initialized full-capacity 模型共 **2,832 个 f32** 与 Rust
`ReferenceSplatModel::initialize` 逐位一致（包含 SH3 存储和容量尾部零填充）。随后
以每一步真实 backward 的梯度、更新前模型、moments、packed visits/ages 和只读
radii 作为固定输入，分别执行 Rust CPU（显式设备 bias）和真实 Metal GPU 更新；
三进程六步共 **18 个 optimizer boundary** 均满足既有
`abs <= 2e-5 + 3e-5 * abs(reference)` 门限，最大门限占比分别为 CPU **0.00176**、
GPU **0.00163**。

重放暴露并修复了预分配容量下 plain-color Adam 的生产 stride/计数器语义：诊断
active-row fixture 保持原行为，生产 `NativeStepSchedule` 明确使用 allocated-row
profile；GPU flags、CPU bias 读取和 regularization denominator 一致。该测试仍是
step-boundary replay，不把固定输入重放宣称为完整前向、loss、sampler、growth 或
checkpoint resume；默认 worker 切换和完整生产轨迹继续开放。

## 重现与验证记录

生成命令见工具 README。2026-11-07，macOS arm64 / Apple M5 Max，headless
Vulkan / MoltenVK，外部 artifact ID为 `production-stage`：`final capture with spaces`
保留compile/link/binary/raw，`final package with spaces`为提交fixture的直接来源。
提交的manifest SHA-256为
`d2896266c00a51db590b02467cdf745e93a4502ac69d4e75404ce54bd4a1198b`；
blob SHA-256为
`f654b782e8b8481a92ac4ebfd49db9d9a9e00c92b6d65d4aecf65611beb09096`。
同一最终capture独立打包两次，16/16文件逐字节一致，记录见
`final-packaging-repeat.json`。基础 receipt SHA-256为
`c067cf9e3ee01b78c35a5831478fc17b11971be4c585a7f4c1ee5b63bf56d161`。

`final-refusals.json`记录5类拒绝：existing capture/package、workspace build/
package、嵌入capture的package。拒绝后原capture的1220文件和package的16文件
hash不变，未创建workspace/nested输出。失败目录保留，不宣称此直接离线采集已
实现host observer的原子发布协议。

IO production测试11/11（健康实际内容、immutable/bundle归属、阶段/布局/字节/
预算、rehashed NaN/final/checkpoint/report/config、frame/seed、路径/symlink）；
fixtures3/3；源码绑定3/3（外置fixture根、三个过时工具、symlink）；focused
all-target/all-feature clippy通过；历史plan/checkpoint兼容10/10通过。首次完整
verify发现广域启用`float_roundtrip`会改变旧checkpoint摘要，已撤回该Cargo特性，
将精确解析限定于本报告的原始`max_abs` token。完整最终verify结果在同次提交的
phase README登记。

最终required-GPU verify **9/9（489.4秒）**，workspace tests451.2秒、clippy30.2秒；
308 fixtures / 11 format checks，docs75 features / 119 files / 786 links / 26 error
codes。代码tip和FF合并对应本切片提交；S00/P5-F02保持开放。
