# C01 减少训练 RGB 重复分配

固定 C++ 参考 `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`EngineAppearance.cpp` 从设备池取得图像存储。半精度前向保留舍入后的原始
RGB，反向可以重放 appearance，按同一舍入输入计算。Rust 本轮核对主机路径
的相同边界，沿用现有渲染、loss、VJP、参数更新和模型 digest。

验收覆盖合法通道无逐元素字符串分配、首个非法像素与通道、原值、错误码、
FP16 极值和舍入。对照冻结输入、公共打包结果和已有前后向 fixture，核对缓冲
生命周期与预算。实际入口使用 C00 的 Truck、默认 medium、seed 42、4 GiB
和 Metal 设置。跨轨迹工作量与 C00 的口径一致，按诊断样本记录。

## 实现与对账

- 正式入口按选定存储类型逐像素、逐通道检查，只为首个非法通道构造
  `render[像素].通道`，并附原始通道值。
  公开 pack/unpack 入口继续提供原有 RGB 对打包、奇数尾填充和预算。
  owner 只消费解码视图，直接在像素存储中作 binary16 RTE、再扩宽为 f32。
  预算预检在域扫描前执行，FP32 接受有限的 65,505，FP16 在遇到该通道时
  先于后续 NaN 报错。
- PPISP 和网格直接变换原像素存储。损失计算结束后复用同一存储恢复原始 RGB。
  联合路径借用已完成损失消费的目标 RGB 存储重放 pre-grid，纯网格路径
  借用原始 RGB 切片。VJP 按需从 `PixelGradient` 读取三个上游通道，
  免去整帧 loss cotangent 转换。独立的渲染 RGB 梯度输出、联合路径的中间梯度
  和参数梯度仍由 VJP 按既有契约分配。
  光栅反向和模型保存前按原生命周期归还 RGB 存储。
- 固定回放覆盖纯 PPISP、纯网格及两者联合，使用非零 PPISP、变化的非零网格和
  固定上游梯度。逐项比较输出、pre-grid、原始 RGB 梯度、参数梯度、一步
  AdaGrad 更新和更新后状态摘要。三个模式均在 CPU 和真实 Metal 上各提交一步，
  Q1 常驻的取消、重试和物化回归另行通过。
  测试检查前向、重放及 FP16 投影的缓冲地址保持，覆盖最大有限半精度数、
  次正规数、舍入中点、带符号零和奇数像素尾。首个越界或非有限通道
  诊断保留错误码、位置及原值，验证失败前的像素未被舍入。

## 固定输入的 CPU 投影

[`tools/c01-rgb/run-image16.sh`](../../tools/c01-rgb/run-image16.sh) 用同一优化等级编译基准 `a912054` 的
生产 pack/decode 路径及本工作树的 owner 原位路径。输入是确定的
979×546 RGB，逐轮改变执行先后。每个进程先预热一次，再计六次。
表中耗时包含分配计数探针。输入复制及 SHA-256 计算在计时和分配窗口之外。

| 路径 | 每帧分配调用 | 每帧 realloc 调用 | 三轮平均 CPU 时间 ms |
|---|---:|---:|---|
| C00 pack/decode | 1,603,604 | 0 | 50.862 / 54.051 / 51.182 |
| C01 原位投影 | 0 | 0 | 0.774 / 0.731 / 0.721 |

所有解码摘要均为 `904f9fba809f582b097d7a358d69c5dc7ad1b5fd50fd1a25f0e3e3250e6fff74`。
基准总数包含每通道一次格式化分配和两次图像缓冲分配。
本实验只计 RGB 投影函数。完整训练另外计序列中的处理、评估和保存。

```sh
export C01_BASELINE_WORKTREE=/path/to/c00-step-baseline
export C01_BASELINE_RELEASE_DEPS="$C01_BASELINE_WORKTREE/target/worktree-verify/release/deps"
export C01_EVIDENCE="$PWD/artifacts/c01-rgb/final/image16"
bash tools/c01-rgb/run-image16.sh
```

测试分配器仅用于离线实验，转发系统分配请求，工作区构建和训练入口不加载它。

## 正式入口复跑

最终 Release SHA-256 为
`f2d0d64e947ad89c027871419d03f6c471cd5530b61da5dd0bfa41e69869c45d`。
原始配置、逐次命令和二进制摘要在工作树的 `artifacts/c01-rgb/final/`。
基准使用 C00 冻结 SHA，三个组按基准 → 候选、候选 → 基准、基准 → 候选
运行，关闭探针。短跑另用同一最终构建开启探针，归档真实 Metal 4/48 步。

```sh
# TRUCK_DATASET 指向固定 Truck；两个 SHA 取自各自二进制归档
export C01_BASELINE_BINARY=/path/to/spirula-c00 C01_BASELINE_SHA256="$C00_SHA"
export C01_BINARY=/path/to/spirula-c01 C01_SHA256="$C01_SHA"
export C01_EVIDENCE="$PWD/artifacts/c01-rgb/reproduction"
bash tools/c01-rgb/run-truck.sh
```

`owner_appearance_forward` 覆盖渲染 RGB 提取、存储投影和 PPISP/网格前向。
`owner_appearance_backward` 覆盖原始 RGB 和 pre-grid 重放、VJP 及回写。
独立 C00 测量副本只应用
[`c00-owner-probe.patch`](../../tools/c01-rgb/c00-owner-probe.patch)，与候选
各进行一次开启探针的 48 步短跑。逐步日志和汇总见 `owner-stage-timing.tsv`。

| owner 阶段 | C00 平均 ms | C01 平均 ms | 每侧样本 |
|---|---:|---:|---:|
| RGB 提取、投影和前向校正 | 72.961 | 20.733 | 48 |
| RGB 重放、VJP 及回写 | 153.724 | 84.322 | 48 |

RGB 前向保有一份来源像素和既有目标，反向复用这两份存储。loss 自身的梯度、
VJP 输出、中间梯度及参数梯度另计。此处阶段耗时来自开启探针的真实短跑，
和关闭探针的整程配对分别归档。

| 轮次和构建 | 第 102–201 步均值 ms | P50 ms | P95 ms | P99 ms | 完整墙钟 s |
|---|---:|---:|---:|---:|---:|
| 1 基准 | 362.760 | 362 | 371 | 374 | 121.30 |
| 1 候选 | 231.860 | 232 | 235 | 238 | 81.41 |
| 2 基准 | 359.580 | 359 | 366 | 367 | 120.42 |
| 2 候选 | 230.980 | 230 | 236 | 239 | 81.18 |
| 3 基准 | 359.830 | 360 | 366 | 368 | 120.46 |
| 3 候选 | 231.290 | 231 | 237 | 241 | 81.63 |

每轮提交 300 个噪声步，完成一次 32 张留出评估和一次保存。
`truck-timing.tsv` 分别给出热窗与全步分位数、评估、保存和完整进程墙钟。
`truck-trajectory.tsv` 核对输入摘要、评估划分和尺寸、帧序、活跃数以及
上传、回读、提交、等待和映射。两构建的三轮配对均在第 2 步出现首个
loss 差异，各轮最大绝对差为 0.00314–0.00353。基准同一二进制的重复
也在第 2 步出现差异。跨轨迹变化用于诊断。固定 RGB 输入投影和前后向
回放提供同工作量证据。

## 评审与门禁

Elon 的三项评审意见分别通过混合非法输入测试、三种模式的固定前后向与
更新回放，以及原位网格与直接读取 `PixelGradient` 处理。完整
`cargo run -p spirula-xtask -- verify` 使用固定 C++ 参考和真实 Metal，
9 项检查全部通过，用时 447.3 s。全库 1,823 项通过，另有 1 项既有忽略。
首次 Clippy 要求改用定长切片 API，修正限于测试代码。重建的 Release 与
冻结二进制逐字节一致，产物和两轮门禁日志均已归档。
