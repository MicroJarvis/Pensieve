# S08：原生模型 FP32 更新切片

P5-F02 保持当前。本切片实现完整 f32 模型 owner 的 staged GPU 更新，以及独立
CPU 更新计算；CPU 的 Metal 数值对照使用**显式设备幂运算输入**。纯 host `powf`
仍有已记录的中间轨迹偏差，不声明其复现 Metal SFU。生产 worker、完整调度、
默认量化/fused、GPU 常驻、refinement、恢复和最终 PSNR/耗时门禁仍开放。

## 入口、范围与身份

`NativeFp32Optimizer::{new,from_parts,update_cpu,update_cpu_with_device_bias,
update_gpu}` 拥有 full-capacity m1/m2、per-splat steps、visits、scores。
`NativeFp32UpdateConfig` 是受限 kernel 输入，不是生产 `TrainConfig` 准入；
quantized/FPBO/fused 和时间调度没有在此静默替换为 FP32 固定参数。

`NativeModelIdentity` 绑定 count/capacity、stored SH/SB、工作颜色空间和完整
六组 f32 张量；反向输出和 optimizer state 都持有精确模型身份。相同形状的
其它模型、旧梯度和旧 forward 均不能跨更新重用。`bind_raw` 是显式外部 adjoint
导入，不表示 renderer 已计算这些值。成功后保留模型张量分配地址，按新内容
更新身份；梯度必须重新计算或显式绑定。inactive capacity 保持正零。

数值 profile 为 `spirula-9a24f099-apple-moltenvk-fp32-post-scale-v1`，依照
[真实原生 oracle](native-optimizer-oracle.md)与实际 MoltenVK Metal 代码：

- beta1=.9、beta2=.999、epsilon=1e-15，支持 SH0–4/SB0–8。
- 顺序 geometry→DC→SH/SB；先 normalize 旧 WXYZ，梯度投影到切空间，更新
  坐标 moments，再 normalize 新 WXYZ。SAM mean m1 和 score 在此 profile
  读取更新后 scale、旧 normalized quat 与旧 opacity。其它设备的读时序未验证。
- geometry 正则除以 N，包含 ratio、entropy/min-scale、opacity、quat 与读取
  旧 m2 的 screen hinge；plain/trust 的正则、分组 LR、step 来源分别实现。
  trust 读取新 opacity/DC，linear DC 使用原 encode/decode，SB 绕过 SH 正则和限幅。
- visits 低16位累计 rendered，高16位累计连续 unrendered，分别饱和。rendered
  根据原始 opacity data gradient 非零；`reg_rendered_only` gate 正则和 hinge。
- scalar/per-splat step、grad_scale、zero_grad 明确输入。`new` 设活动 step=1、
  inactive=0；kernel 不递增 counter，`from_parts` 可接收 Engine 已递增的整容量
  counters。固定 counter 的重复调用是 kernel 诊断，不是生产 scheduler。生产式
  pre-step 年龄事务见 [native-step-counters.md](native-step-counters.md)，与本
  诊断构造分离。
- CPU old-moment 侧 FMA、tangent FMA 和 inverse-sqrt 舍入有原生轨迹证据；
  WGSL beta 常量显式为 f32，避免 abstract 常量折叠改变 `1-beta`。
- plain color 保留原生非有限 data gradient/moment 自愈；非有限几何、溢出和
  非法输出拒绝发布，不能据此声明完整原生失败策略已复刻。

## 幂运算边界与 CPU 数值参考

原生 `optim_geometry.slang` 在**设备**计算 `1-pow(beta,step)`；plain color
采用相应设备系数。`Optimizer.cpp` 的 trust DC/SH launch 在**主机**计算
`1-std::pow(beta,float(step))` 并传入，不能把两者一并改成设备系数。
GPU 更新独立执行这些路径，没有从 CPU 获得参数/moments 或更新结果。

真实 Apple Metal `powr(.999_f32,2)` 与 host `powf` 相差一个 pow ULP，减法
`1-pow` 后放大为256个 correction ULP。原始 host-only CPU29 的第二个 source
opacity 为 `-0.034918882`，原生 `-0.034949347`，超过固定门限。独立 libm、
f64 exp/log、整数乘方和 Accelerate 调查均未提供通用 Metal SFU 仿真；仅对
step2 调常量或拟合32个样本没有依据，因此没有进入实现。

`capture_native_device_bias(ctx,steps,budget,cancel)` 对任意显式正 i32 step
列表运行与更新 kernel 相同的 typed `pow` helper，返回私有构造的
`NativeDeviceBias`，含 source 顺序的 step/factor、context/generation 身份和
实际 retained 容量。它不存储张量或原生更新答案，不查测量表、不特判 step2；
生产 GPU 更新也不依赖该额外 dispatch。快照可在设备释放后用于 host 回放，
身份记录来源，不将它冒充仍持有设备资源的 handle。

`update_cpu_with_device_bias` 先校验模型/state/gradient 身份，逐行核对快照的
数量和当前 scalar/per-splat step，然后用这些**显式算术输入**独立计算其余
CPU 更新。trust color 仍使用原主机 `powf` 系数。所有 source、全参数/moments/
score/gradient/visit 对照保留原门限 `2e-5+3e-5*abs(reference)`，未扩大。
这是 GPU 辅助的 CPU 数值参考，不能宣称纯 host Metal 轨迹等价。

原 `cpu_native_29_update_intermediate_trajectory` 完整17组对照保留，现显式
使用此输入契约；新增 host-only counterexample 回归仍验证同一原偏差可观察。
短/100步 host-only诊断也保留；不能用其终点通过推导中间轨迹通过。

## GPU、资源、失败与发布

train 拥有 `native-update.wgsl`；gpu 仅允许 family/version/layout
`native-update/1/1`、entries `native_update` 和 `native_bias`。uniform128B；
其它三 buffer family 的 uniform16B 保留，没有 wgpu 类型外泄。

capacity=C，D=`14+stored-color-row-floats`（最多134），pack P=`C*4*(4D+4)`：
每行是 paramsD/data-gradD/m1D/m2D/radius/stepbits/visitbits/score。每 source
一个 invocation，workgroup64，padding 行完整输出。

`NativeUpdateBounds` 在分配前检查：state=`C*(8D+12)+512`；host peak=实际
model容量+gradient payload+实际state容量+`P+2*WGSL.len()+16384`（upload 后释放 pack），额外输入
Vec capacity 补计；GPU peak=`4P+4096`。context 当前 live bytes 加入 GPU
准入，并校验 binding/buffer/workgroup/u32 寻址限制。forward/loss/loader 等
其它 live host owner 必须由 caller 先扣除。这是受控 payload/缓冲上界，不是
进程RSS或driver VRAM保证。

bias capture 有 N 个输入 step：I=4N，O=8N，retained上界=12N+512；host上界
`2I+2O+retained+16384+2*WGSL.len()`，GPU上界`2I+2O+4096`。shape/step/预算
检查先于分配；分配可失败，循环取消有界。CPU 回放额外计入借用快照的 retained
bytes，不能以主更新预算通过掩盖该 owner。快照私有构造且所有 factor 必须有限、
在(0,1]内；数量/step不匹配拒绝，不进行部分更新。

CPU/GPU 都先产出 staging；完整检查 finite、m2非负、WXYZ、padding、counter/
radius不变、visits、gradient清理规则后才独占发布。最后cancel在发布前，发布
不分配或失败。pending外部工作原样拒绝；OOM/submit/cancel不产生部分host状态；
accepted timeout保留资源，显式settle后回收并可重试。此处仍有每阶段全量
upload/readback，**不是S09常驻设备训练**。

## 实际组合与验证

同一初始化模型→真实GPU forward→[基础RGB/YUV loss](native-rgb-loss.md)→完整
native backward→GPU optimizer→新图像/新loss。实际
[normalized view radii](native-view-radius.md)借用 full-capacity/source 顺序，
活动两行 `[.07899569,.07154473]`，其余0。受控 old-m2 活动行`.001`、mean三行0，
分别关闭SAM/screen的对照验证mean moments/参数和scale更新改变；这是为可观察性
导入的状态，不声明原生初始化如此。mean-L2 loss `.00016734499333400285`→
`.00016659209840478675`；关闭SAM→`.00016704616283883902`，关闭screen→
`.0001667786873819447`。不是完整生产loss/schedule或场景质量验收。

2026-11-02 Apple M5 Max / Metal，当前focused **15/15**：原生17组短程、29/100步、
CPU+显式设备系数29/100步、host-only旧反例、同owner组合、身份/资源/失败测试。
独立原生SAM/isotropic各100个prefix，与Rust CPU+设备系数/GPU的**400条**全参数/
moment记录对照，原门限内失败0；最大门限比CPU`.012642133`，GPU`.009053758`。
该prefix证据覆盖每个中间步，不能替代变化数据梯度的真实训练轨迹。

SH4/SB8 pressure count2049/cap2112，CPU/GPU max parameter error
`5.9604645e-8`；tracked GPU peak18,247,936B≤18,251,776B，释放后0；debug update约
225ms。含极大SAM均值的诊断组，参数绝对误差可能达到数万（参考约1e11），必须
按原混合门限逐元素报告，不只报道小绝对误差。未证明最终完整训练耗时。

完整命令 `SPIRULA_REFERENCE_REPO=<pinned checkout> SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- verify` 在同机 **8/8通过，207.8秒**；workspace
测试 **191.8秒**，fixtures **85 files / 8 formats**，docs **75 features /
83 files / 501 links / 26 errors**。policy/reference baseline/fmt/check/test/
clippy/diff均通过；其中native optimizer15项全部执行。此结果是此次最终代码，
未继承回归加入前的门禁，也不宣称P5-F02或最终质量/耗时已完成。

## 保留的历史证据

旧证据不改写，均有独立 manifest；旧失败不会因本次算术输入接缝而标为成功：

| 证据ID | manifest SHA-256 | 范围 |
|---|---|---|
| `2026-11-02/native-fp32-update-20261102T053315` | `6c0de6548c3b99d7abc72de8679896167a206652d2d5bb5542fe017c3b9fce08` | 223文件，原生短/29/100步、200prefix、host-only失败和临时因果干预；unaccepted |
| `2026-11-02/native-fp32-normalized-base-20261102T060807` | `582bac270d75113e9b17189220ecfe4568beb6a97126d2c6a61e2818f2d56a9c` | 33文件，投影normalize基线更新，仍CPU29失败 |
| `2026-11-02/native-radius-update-integration-20261102T081734` | `5c9078699abb9600521a10323956d1356a63b6544db36405e90644339a1364c6` | 11文件，真实半径组合，11/12回归，未验收 |

共享build helper版本变化后投影normalize、view-radius和RGB-loss三份fixture均
重新实际采集，与已验收主线capture张量逐bit相同，只刷新provenance。固定原生
源码从未被本适配器修改。[近零VJP放大](isotropic-update-evidence.md)、生产新
lifecycle/真实变化梯度、调度/默认量化/fused/常驻/多相机/恢复仍需后续组合验收。

本次代码与原生/CPU/GPU证据单独归档：
`2026-11-02/native-fp32-device-bias-20261102T091611`，1,184文件 /
546,504,694B，逐项长度与SHA-256复核。manifest SHA-256：
`a40fb69f1d6fd8d3bdbce8685d74cc5c723329e2512a708b3d22b03242f97220`。
包含当前候选源码、真实原生source/library/shader、原生200prefix、Rust400条
回放记录、host-only旧反例和当前完整门禁；归档源码文档早于本归档指针追加。
