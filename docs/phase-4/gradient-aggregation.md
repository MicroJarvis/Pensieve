# P4-F10：GPU 梯度聚合与可微渲染验收

状态：**已完成**。Owner：`spirula-render` / `spirula-gpu`。基线 `8a1898b`；
P4-F09 参数 VJP 代码 tip `8cde820` 已合入 main。

## 入口和参考

`GpuRasterVjp::run` / `run_cancellable` 消费 request、P4-F07 Save 状态和
每像素 RGB/alpha/expected-depth 梯度，输出 dense full-source raster gradients、
refinement 统计和测量值。`GpuBackward::run` 串联真实 raster VJP → GPU 参数
VJP；没有 CPU 梯度填充或隐式回退。范围仍为 3dgs、无畸变 pinhole、SH0、
linear RGB。median-depth VJP 和未支持模式稳定拒绝；尚无 loss/Adam/worker/UI。

固定 C++ `9a24f099…`：`RasterizationEval3DBwd_kernel.cuh:227-240,448-520`
的 compositing recursion，`:567-609` 的每源最大 `alpha*T_before`。
CPU oracle 为 P4-F08 `CpuRasterVjp` 和 P4-F09 `CpuProjectionVjp`。

## GPU 算法、能力和索引

`dispatch_raster_vjp` 只接纳 raster-vjp v1/layout1 的 `clear`、`raster_vjp`
entry，复用现有三 buffer ABI 的范围、usage、alias、context/generation 检查。
先显式 clear，再一 invocation 一像素：前向重放 cutoff/early-out，记录最后
接受的 pair、T 和 depth accumulator；逆序以 `T_before=T_after/(1-alpha)`
重建 transmittance。生产硬阈值、终止层不贡献、alpha clamp 和 depth 分母
夹取均保留。每像素至多扫描前后各一次，无每像素反向栈。

固定策略 `GPU_GRADIENT_STRATEGY="u32-cas-f32-v1"`：WGSL 基础 u32
`atomicCompareExchangeWeak` 累加 f32 位型，不要求可选原生 float atomic、
subgroup 或 f16，也不隐式切换算法。跨像素/tile 始终累加到 full source。
浮点累加顺序不确定，不承诺逐位可复现。记录最大 CAS 重试次数。

`RefinementStat` 含完整源索引、每像素屏幕梯度绝对值之和、贡献像素数和
最大 visibility；绝对值在跨像素抵消之前计算。被裁剪源保留零梯度/零统计。
这是增长策略的输入，并未实现增长/剪枝。全局记录像素、接受层、cutoff 和
early-out 计数。输出验证检查索引、有限性、维度与统计范围。

## 预算和失败语义

N=完整源数、P=pairs、T=tiles、M=pixels。输入 `I=64+64N+16P+8T+32M` B，
输出 `O=64*(N+1)` B；GPU buffer/staging 上界 `2I+2O+4096` B。
host 上界包含两份输入 pack、readback、最终 raster/refinement Vec、24N
颜色表、P 字节验证 bitmap、两份 WGSL source 和固定余量。caller-owned
request、saved forward、pixel gradients 不重复计入。

参数 VJP 同样补计两份 source，三源 host 上界由初始证据 5928 B 改为 15216 B。
完整 backward 在 raster 分配前预检已知参数阶段的预算；参数阶段扣除已保留的
raster/refinement。`max_candidate_visits` 限制 `P*tile_size²`（默认一亿），
反向至多再访问一次；同时限于 u32 范围以防计数溢出。storage、dispatch、
operation/context 和 host 预算在分配前检查。

非有限/溢出、f32 非零 underflow、变更 request identity、损坏状态、非法
梯度和预算不足稳定失败，不发布部分梯度或模型。取消在入场、打包、dispatch
前及 readback 后检查。已接受 GPU wait 上限 30 s；timeout 返回
`SP-GPU-003`，context 保留在途资源，owner 完成 `wait_retained_submissions`
后回收和重试。只放弃本次未提交 pending，不清除外部队列。

资源为可核算 payload，排除编译器/driver 内部分配、整体显存和进程 RSS。
训练 step 仍须合并图像缓存、模型、saved forward、梯度与 Adam 的预算。
OOM 故障注入不代表制造了真实硬件 OOM。

## 数值证据与失败样本

定位命令：`SPIRULA_REQUIRE_RENDER_GPU=1 cargo test -p spirula-render
--test p4_f10_gpu_backward -- --nocapture`。Apple M5 Max / Metal，wgpu 30.0.1。
首轮 6/6 focused 通过，扩展故障检查后由最终完整门禁复核。

- 17×9、3 源（含一个 behind-camera），全部 42 参数的完整 GPU 前向中心
  差分：eps `3e-3`，容差 `3e-3+3e-3*abs(reference)`；同时与完整 CPU VJP
  比较，容差 `3e-4+3e-4*abs(reference)`。初次最大 CPU 差
  `3.880753013163485e-6`，最大直接 GPU FD 差 `2.3227905487246403e-3`。
- refinement 对照逐像素 CPU oracle；生产 cutoff 相等、early-out 相等、alpha
  clamp、全裁剪；非法输入/身份、预算、取消、timeout 回收、shader 非有限
  累加、OOM/submit 注入及完整阶段预检。
- 直接 GPU FD 选每像素 weight>0.1 的样本控制深度归一化条件数，未使用
  平滑阈值。窄 footprint 仍保留全部 CPU/GPU VJP 对照。

保留诊断：原窄 footprint 最小 weight `0.0035932064056396484`，尺度参数
CPU VJP `-0.7136968651180489`、同 eps CPU FD `-0.7136871004765529`、GPU
VJP 约 `-0.7137552`，但直接 GPU FD `-0.723455689419931`。两侧 tile bounds
均 `[0,0,3,2]`；GPU/CPU 深度最大差 `1.509205709204764e-5`，经求和再除
差分步长放大。保留尾部 VJP 对照和条件更好的直接 GPU FD；没有放宽容差或
修改生产导数。P4-F09 的 CPU f64 全参数 FD（eps1e-5）证据继续有效。

## 高重叠、非确定性和资源样本

160×120、65 源（64 可见）、19200 pairs，候选访问上界 1228800，接受层数
345010。三次 wall-clock 为 92.338333 / 77.721917 / 72.449125 ms；host 上界
1902918 B，GPU 上界 1868992 B，实际 accounted 峰值 1864928 B。每次完成后
current/pending/retained 归零，CAS 最大重试 4744 / 6047 / 4935。

三次参数与 CPU 最大绝对差为 0.12577443 / 0.07889943 / 0.04374318，运行间
最大参数差 0.08203125。目标梯度随像素序号增长，逐参数比较使用
`0.03+0.003*abs(reference)`，运行间亦同。此为原子竞争/正确性压力样本，
不是训练吞吐保证；pipeline cache 温度未知。更大场景须先通过资源/访问量门禁。

完整 workspace 验证在功能收尾时记入 [Phase 4 README](README.md)。

早期受阻记录（已解除）：自动审批服务额度限制使沙箱外最终 verify 未执行。后续 combined
预算/统计验证和 OOM/submit 扩展仅经编译与 clippy；沙箱内 verify 的 test
在 application GPU adapter 枚举失败处提前停止。完整 GPU 验证和提交/合并
仍待执行，保持 P4-F10 当前。具体记录见 Phase 4 README。

补充回归：再次继续时，沙箱外最终门禁两次自动审批均超时，命令未执行。
在不绕过审批的前提下补强回读安全边界：每 256 个源检查取消，发布前再次
检查；全局接受层数必须等于每源贡献像素计数之和，early-out 像素数不得超过
处理像素数，无贡献源必须零梯度。两个不一致输入的回归在修复前 0/2，修复后
连同取消解码回归 **3/3**；`cargo clippy -p spirula-render -p spirula-gpu
--all-targets --all-features -- -D warnings` 通过。没有重写 shader 或更改容差。
这证明 host 回读/发布边界，仍不能替代待执行的真实 GPU 完整门禁。

再次核验现有实现：render unit runner **38/38** 通过；P4-F09 integration
runner **10/10** 返回成功，其中五个 GPU 用例因 `EnumerateEmpty` 跳过，
只采纳其余五个 CPU 用例的证据。CPU 全参数中心差分最大绝对误差
`1.3805025567137363e-8`。未因此添加通过声明或推进计划。沙箱外唯一 verify
在本轮初次和一次重试均因自动审批超时而未启动；不是 GPU 运行失败。

## 最终验收（权限恢复后）

首轮完整门禁复现了故障注入缺陷：pipeline 缓存命中前取走 scope 注入，
命中返回时却没有观察任何 scope，导致后续 OOM 注入无声丢失。新增不依赖
设备的 cache-hit→buffer regression 先失败，修复为缓存命中保留注入后通过；
真实 GPU 的 OOM/submit/timeout→回收→重试均通过。

最新 focused **6/6** 通过（Apple M5 Max / Metal）。完整 42 参数最大 CPU
差 `1.1510147544413485e-5`，直接 GPU FD 最大差
`2.3304199432558903e-3`，均在原定容差内。三次压力 wall-clock
77.052541 / 75.0475 / 73.287625 ms，最大 CAS 重试 5968 / 4924 / 4611，
参数运行间最大差 `0.0322265625`。预算与 accounted 峰值同前，完成后资源归零。

显式指定固定参考 checkout 和 `SPIRULA_REQUIRE_RENDER_GPU=1` 执行唯一
`cargo run -p spirula-xtask -- verify`：**8/8（96.7 s）**，workspace tests
完整执行，含 application、GPU、CLI 与隔离打包；fmt/check/clippy/diff 通过。
代码、完成状态与证据同属 `feat(P4-F10): add GPU raster gradient aggregation`
提交；独立 worktree 基线 `8a1898b`，收尾以 fast-forward 合入主线。
当前移至 P5-F01；尚无 loss/Adam、真实训练循环或 UI 训练功能。
