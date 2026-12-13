# C03 Appearance 设备重放与 VJP

固定 C++ `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`EngineAppearance.cpp` 在同一步使用前向保存的原始渲染。
`appearance_chain.slang` 的 `appearance_bwd` 解码 Raw RGB16，从背景混合开始
重放中间量，逆序计算 PPISP 和显示编码的梯度。背景颜色与 RGB 上游梯度的
内积累加到透射率梯度。PPISP 先在工作组内归约，再写入帧所选参数槽。
Rust 固定参考 `fixed_appearance_vjp.rs` 定义 PPISP 与 Bilagrid 的
色彩、曝光、插值和梯度边界，半精度舍入使用直通梯度。

保存策略让 Bilagrid VJP 直接读取前向写出的 F32 pre-grid。
重放策略从同一设备 Raw RGB16 在反向调用内重算这一中间量。
两种策略均保留同一步的背景与参数快照，直至 VJP 完成。
校验分别比较 RGB 与透射率梯度、PPISP 与网格梯度和一次 AdaGrad，
并单独记录归约顺序带来的差异。网格比较分块归约和受控原子加法。
C03 的设备边界不要求 C04 的光栅或损失设备交接。

## PPISP 固定输入

第一组 Metal 对照使用 15×9 图像，涵盖跨工作组归约、奇数像素尾部、
非零透射率和背景、零上游梯度及非零相机参数槽。前向提交后保留设备
Raw RGB16。反向上传固定上游梯度，复用校正输出区，直接在设备读取
原始半精度像素并回传 RGB、透射率和九个 PPISP 参数梯度。PPISP
工作组先归约曝光与色彩单应矩阵的伴随量，第二次派发全局归约并将
单应矩阵梯度映射到八个颜色参数。

与 CPU 对照的参数梯度最大绝对误差为 `2.98e-7`。以同一批 GPU
工作组部分和的 F64 总和为对照，全局归约最大绝对误差为 `6.85e-7`。
RGB、透射率、参数梯度以及一步 AdaGrad 的参数和累积量均通过
已有容差。非恒等 sRGB 矩阵的 CPU 对照也通过，覆盖 PPISP 位于
显示编码前后两种次序的 RGB 和参数梯度。

## Bilagrid 与正式入口

17×13 固定输入覆盖纯 Bilagrid 和联合 PPISP 的两种策略。设备端
重放时使用前向保留的 Raw RGB16、背景、透射率及参数表。保存策略
从同一输出缓冲的独立区间读取 pre-grid，重放策略减少一份 12 字节
每像素的 F32 存储。两者均在设备上计算 RGB、透射率及参数梯度，
并以 CPU VJP 和一步 AdaGrad 为对照。

单组累加使用有上限的 CAS。分块累加按工作组分散到八个独立梯度区间，
再以固定分块次序归约。固定输入的分块和单组结果的最大绝对差为
`3.73e-9`，低于既有梯度容差。CAS 超出尝试上限或累加溢出时，
通过状态字阻止发布。

正式 owner 通过 `SPIRULA_GPU_APPEARANCE_VJP=save` 或 `replay`
选择 FP16 策略，未设置时仍沿用 C02 路径。GPU 前向保留资源到反向，
宿主损失依然接收校正 RGB，宿主光栅反向依然接收像素梯度。
两个 GPU 反向策略均在原始半精度像素上重放，无需宿主重建整帧
原始 RGB 或 pre-grid。显式请求设备 VJP 时，存储格式、设备布局或
资源不足会返回错误，保持 FP16 的舍入顺序。Save 与 Replay 分别覆盖
GPU 超预算、取消、提交失败、等待超时和设备丢失，分别核对模型、
优化器、采样及提交游标。
等待超时保留已提交资源，等待完成后归还预算，再重试同一步。

## 派发边界

单维上限为 65,535 组的 Metal 设备将 65,536 组折叠为 32,768×2。
前向、重放、Bilagrid 及 PPISP 像素入口共用二维行优先索引。PPISP
部分和和 Bilagrid 分块都按同一全局工作组号定位。PPISP 不写入
折叠矩形补齐部分的槽。

专项使用 4080×1028 和 2048×2048，分别对应 65,535 与 65,536 组。
两种策略都检查两次前向及四次反向设备派发，逐像素确认
`raw=0.5002`、`T×bg=0.0002` 得到 `0.5`。稀疏梯度横跨折叠行
边界及末像素，并对照 RGB、透射率、PPISP 和 Bilagrid 梯度。
边界的一步 AdaGrad 使用相同的 `0.125` 初始累积量，沿用既有容差。

```sh
SPIRULA_REQUIRE_RENDER_GPU=1 RUST_TEST_THREADS=1 \
  cargo test -p spirula-train --lib device_appearance -- --nocapture
SPIRULA_REQUIRE_RENDER_GPU=1 RUST_TEST_THREADS=1 \
  cargo test -p spirula-train --lib owner_c03 -- --nocapture
```

## Truck 配对

[`run-truck.sh`](../../tools/c03-appearance/run-truck.sh)以 C02 冻结
Release 为基准，两侧均开启 GPU Appearance 前向。候选分别以
`save` 和 `replay` 跑 4/48 步，计时证据要求每步确有四个
Appearance 反向派发。三组 300 步以 `replay` 为候选，关闭探针，
按基准→候选、候选→基准、基准→候选的顺序执行。
两种策略的短轨迹同时写入 `truck-smoke.tsv` 和 `truck-trajectory.tsv`。

两种策略的 4/48 步均完成，逐步记录均有四个反向派发。
48 步 GPU 反向平均耗时分别为保存 `22.46 ms`、重放 `22.51 ms`，
每步上传 `6,414,408` 字节、回读 `8,626,324` 字节。重放省去
979×546 pre-grid 的 `6,414,408` 字节设备存储，分块梯度工作区为
`589,824` 字节，两种策略均支付这项开销。

Apple M5 Max、Truck 默认 medium、seed 42、4 GiB 下的热窗为第
102–201 步。三组配对均用相同的帧序、图像尺寸和活跃高斯计数。
两构建的 loss 从第 2 步出现差异，C02 的重复运行也从该步出现差异，
所以跨轨迹耗时仅作诊断。完整分位数、评估和保存耗时分别归档在
`artifacts/c03-vjp/review-final/truck-timing.tsv` 和同目录的轨迹汇总。

| 轮次 | C02 热窗均值 ms | C03 热窗均值 ms | C02 墙钟 s | C03 墙钟 s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 214.40 | 145.12 | 76.27 | 55.77 |
| 2 | 212.41 | 144.30 | 75.99 | 55.54 |
| 3 | 213.66 | 144.42 | 76.01 | 55.49 |

固定参考源码身份检查及 Metal 专项回归通过，333 项通过，
1 项既有忽略。真实 Metal 完整 `verify` 通过 9 项检查（496.2 s），
1,834 项测试通过、1 项既有忽略。冻结 Release、源码差异及门禁日志位于
`artifacts/c03-vjp/review-final/`。候选等待独立复审，尚未勾选或提交。

```sh
export C03_BASELINE_BINARY=/path/to/spirula-c02 C03_BASELINE_SHA256="$C02_SHA"
export C03_BINARY=/path/to/spirula-c03 C03_SHA256="$C03_SHA"
export TRUCK_DATASET=/path/to/Truck C03_EVIDENCE="$PWD/artifacts/c03-vjp/reproduction"
bash tools/c03-appearance/run-truck.sh
```
