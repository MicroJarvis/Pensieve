# S03：参考种子初始化数值实现与生产接入边界

P5-F02 仍为当前。`spirula-train::initialize_seed_points` 是可执行的 CPU 初始化
入口；`SeedLayout::for_points` 提供无分配布局/预算查询，`seed_knn_distances`
提供精确邻域尺度。数值算法已实现并与固定源码对照，**生产 `run_gpu_dataset`
仍使用旧初始化，S03.1/S03.2/S03.3 尚未整体完成**。必须先同步真实模型数量、
容量、颜色基/训练存储及内存计划，不能把 initializer 接入后截掉 SH/SB，或
扩充点数而沿用原始点数的估算。此中间结果不提升最终训练或恢复验收状态。

## 参考行为及实现

固定源码 `9a24f099` 的 `src/app/TrainerCore.cpp::seed_splats`，
`src/data/Knn.h` 和 `src/core/ColorBasis.h` 是事实来源。新的
[离线 observer](../../tools/seed-golden/README.md)直接调用从 `git archive`
导出的生产函数；编译/链接只保留可达 CPU seeding，不链接已有参考 object、
GPU/GUI 或训练运行时，不改参考树。它与尚未验收的 S00 整体 oracle 分开。

- `min_init=max(trunc(f32(min(fraction,1)×cap_max)),1)`，再限于 cap。
  超 cap 时 shuffle 全部源行再截取，否则按源行 modulo 重复到 min_init。
  有效数量、distinct 数量和 preallocate 容量分别记录，不能相互代替。
- 在选中 distinct 行上求 min(4,n−1) 个近邻，按源索引排除自身；其它行的
  相同坐标仍是邻居。n≤1 返回距离 0.01。距离平方为 f32，按升序用 f64
  累加、开方，再转 f32；保留参考的 `1e30` 最差距离哨兵及无邻居回落。
  所谓精确是该参考距离/哨兵语义下的精确查询，不是任意浮点范围的实数距离。
- 平衡 kd-tree 按包围盒最宽轴 median 分割，避免远离群点导致原均匀网格的
  全局退化。相同键使用确定的索引 tie-break，遍历顺序可与原生 STL 不同；
  查询只输出距离，重复/tie 不改变精确最近距离。没有近似搜索或全点两两表。
- `scale=log(scale_init×distance+1e-8)`；重复源的均值先按
  `0.25×distance×normal(0,1)` jitter。之后才生成 Gaussian quaternion 并
  归一化，按 **WXYZ** 保存。opacity 是配置概率的 logit。optional scale
  为空时 fallback 0.5，不能与配置通常默认的 0.35 混淆。
- `all_same` 严格保留原生“每个 RGB 分量与首点 R 标量比较”的行为：均匀灰云
  随机颜色，均匀红云走原色分支。DC 使用原生 f32 常量，不在此进行 tone/gamut
  的简化替代。
- 高阶 SH 初始化为零，随后存 SB lobe 的 amplitude/theta/phi/beta；inactive
  容量全部为零，包含 quaternion/opacity。SH degree 0–4 和 SB 0–8 的布局
  已实现。渲染和 plan 当前仍有限制，初始化支持不代表训练支持。

线性代数统一使用 nalgebra `Vector3<f32>`；WXYZ/SH/SB 的数组是格式边界。
距离和范数的显式 `mul_add` 是该 f32 参考编译器配置的数值适配，非另造通用
向量算法。最初十进制样本出现 KNN 1 ULP 差异，核对 arm64 clang O3 汇编后
按 `fmul(y²)→fmadd(x²)→fmadd(z²)` 修复；四元数范数同理继续一次 fmadd。
没有放宽测试容差来接受该差异。

## RNG 与颜色边界

`SEED_RNG_PROFILE=mt19937-libcpp-macos-f32-v1` 固定模型初始化 seed 42、
MT19937、libc++ canonical uniform、带 spare 的 polar normal，以及向前
shuffle/低位 rejection sampling。STL 的 distribution/shuffle 不是 C++
跨工具链标准；不能把本 profile 宣称所有参考平台都同一序列。当前只报告
本地 draw 数量，不声称取得原生内部 RNG 的完整后态。它也不是 session
sampler/增长 RNG，不能据此关闭 S00/S04 的随机控制门禁。

API 消费已经展开的 effective TrainConfig，不复制 preset/macro 引擎。
颜色声明沿用原生 image fallback 与 unset/Rec.709 归一规则；原始切片只接受
相同空间，当前已接入[共享 point→splat 颜色转换](seed-color-conversion.md)，
支持六个 gamut、五个 transfer 和两种存储编码。相同 resolved 空间仍保留
identity bits，相同 tone curve 跳过不可逆的 round-trip。未知色彩声明、
非有限/不可表达坐标、非法配置、空点云或超限布局返回类型化错误。
完整 image/GT/GPU 颜色管线、random/seed cloud、init-ply/add-points、resume
来源优先级仍未实现于此 API。

## 预算、取消和失败

设有效数量 n、容量 c、原始源数量 s、distinct 数 d、颜色系数 K：

```text
retained = c × (14 + 3K) × sizeof(f32)
KNN bound = d × (sizeof(usize) + sizeof(u8) + sizeof(f32)) + 16384
seed peak = retained + max(s,n) × sizeof(usize) + KNN bound + 8192
```

查询在分配前检查乘加溢出、索引/配置范围；执行先检查峰值预算再申请数组。
Vec 使用 fallible reserve；初始化、shuffle、KNN build/search/query 和最终返回
都有合作式取消边界，长循环按 1024 行/访问点检查。median selection 内部无
取消 hook，调用前后检查；它是单个 range 的有界同步段，不声称任意输入下
固定毫秒响应。树平衡递归；随机分布拒绝循环不是用户可配置的任意循环。
失败不修改输入，不发布部分 SeedInitialization，调用者可用新 token 重试。

这些是逻辑 payload 界限，含 KNN 输出、索引/轴和 seeding scratch 的同时存活
阶段。借用的已解析输入、分配器元数据、全进程 RSS、线程栈和后续 GPU/model
布局不在其内。完整 S01.3 必须使用该 owner 查询并计入阶段重叠，不能沿用
原始点数裁 cap 的旧估算或拿这些 payload 数字冒充端到端 RSS。

后续的[原生模型 owner](initialized-model.md)补充明确的 stored/active SH/SB
布局与完整张量移交。`SeedLayout` 现在同时保存 ColorBasis，不能把相同 K 的
SH2/SB0 与 SH0/SB4 当作同一布局。其预算公式未改，生产 plan 仍未消费该模型。

## 可复算证据

本节记录最初数值切片的 19 组证据。当前 fixture 随
[初始化模型契约](initialized-model.md)扩充为 **20 组、19 组输出、3,578 个
f32 和 140 个活动布局描述**；原先 19 组的已有字段与数值保持不变。新增
SH4+8 SB/预分配组合及 `color_spec` 的新鲜原生观测不改变下列历史验收结论。

`fixtures/train-init/seed-splats.json` 包含 **19 组**，其中 18 组完整 native
输出加空输入拒绝；所有 native 数组以 f32 bits/u32 保存，包括零容量尾部。
fixture 同时记录 reference commit/src tree/TrainerCore SHA、observer SHA、
clang 与 libc++ 版本。MT raw words/uniform/normal 各 1,024 项及 7/1,000 行 shuffle 单独检查，
覆盖 MT twist 换块和 shuffle rejection 的长序列。

本地 2026-11-02 / Apple M5 Max / macOS clang 21 / libc++ 220106：

- `cargo test -p spirula-train --test seed_initialization --lib`：新增 7 项
  集成测试加 RNG unit test；最终全部输出实测最大绝对误差 **0**，KNN bits、
  离散数量/容量和 padding 精确一致。数学断言保留预先选择的 `2e-6` 绝对门禁，
  不将这一次的零误差外推为所有系统/工具链位级一致。
- 独立小样本穷举对照，包含重复和远离群点；实际查询中的取消、失败后重试、
  预算精确边界、输出 Vec capacity 计数、输入不变和确定重复均有验证。
- debug 模式 20,001 行规则云+1e9 离群点：KNN payload bound **276,397 B**，
  一次实测 **318 ms**。这是算法压力样本，不是 release/reference 性能比较，
  不计作最终训练耗时验收。

最终门禁：

```sh
SPIRULA_REFERENCE_REPO=<clean pinned reference checkout> \
SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify
```

**8/8 通过，108.7 秒**；包含最终 1,024 项 RNG 与 1,000 行 shuffle、所有
新增 initializer 测试、既有 required-GPU 测试、fixtures/docs/policy/reference、
fmt/check/workspace test/clippy/diff。文档检查 75 features、75 files、414 links、
26 error codes；fixture 检查 75 files、8 format checks。最后一次从 pin 新鲜
编译重新生成的 fixture 与提交候选逐字节一致。早期 Clippy 的 modulo 写法
已修为 `is_multiple_of`，精度样本暴露的距离收缩次序已按汇编修复；最终无
跳过 GPU 的证据替代。这个 gate 不将尚未接入的 seed API 提升为生产训练。


## 接下来必须采用的生产方案

1. ~~将 SeedLayout 的有效 n、capacity、K 与配置/数据身份纳入新模型契约和预算~~：
   opt-in 消费者见[native-production-init.md](native-production-init.md)；
   默认 `run_gpu_dataset` 仍未切换。保留已有 plan schema/digest 的历史读取。
2. 共享模型必须保存更高 SH/SB 和预分配状态；初始化到 GPU、参数 stride、
   active degree、optimizer、checkpoint/result/viewport 都消费同一布局。
   禁止转换成当前 TrainableSplat 后丢弃高阶/容量来“完成”初始化。
3. point→splat 已由共享 CPU owner 接入；继续实现 S02 的 image/GT/GPU
   颜色/预处理和其它 seed 来源，不以该 CPU 转换冒充完整 HDR/color parity。
4. 生产入口替换旧统一初始化后，重跑一步/短程/恢复/资源失败与原生轨迹，
   包括[各向同性组合更新门禁](isotropic-update-evidence.md)。最终三场景
   PSNR/完整 wall time 和 UI 目标保持不变。
