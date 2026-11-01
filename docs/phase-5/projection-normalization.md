# S05：原生投影入口的四元数归一化修正

P5-F02 保持当前，本切片不关闭完整 S05、训练策略或 PSNR/耗时门禁。
此前 native 颜色接入将“保存 raw WXYZ”误解为“投影不归一化 WXYZ”。
本修正保留模型原始 f32 数组，在实际投影前归一化，并将 VJP 传回原存储参数。
它不修改初始化/optimizer/checkpoint 的参数值，也不重签旧 TrainPlan。

## 原生调用点与可复现失败

固定参考为 `9a24f09927944a795e7ba1bd8243a625bf419479`。
`src/shaders/primitive_3dgs.slang` 的 `projection_3dgs` 在非 eval3d 分支调用
`quat_scale_to_covar(normalize(quat), exp(scale), covar)`；其下未归一化版本是
注释，不是执行分支。eval3d 的 sigma-point 分支也归一化 quaternion。
`projection_utils.slang` 中低层 `normalized_quat_to_rotmat` 的名字描述输入已是
单位四元数，不表示 caller 可以跳过 normalize。

[离线 observer](../../tools/native-projection-golden/README.md)实际调用原始 Vulkan
forward/backward API，输入相同 mean/log-scale/opacity/DC，五组 WXYZ 为
`[.8,.3,-.2,.5]` 乘以 `0.5,1,2,-2,3`。真实原生 screen/conic 不随尺度变化，
存储 WXYZ 的 gradient 随倍数按倒数变化；负倍数同时翻转梯度。
这直接区分归一化与 raw 旋转公式，不以 Rust 的有限差分自证参考等价。

修正前 CPU 投影 covariance xx 为 `16.876849245252156`，同一原生 conic 逆矩阵
为 `56.431508752152304`，差 `39.55465950690015`。此前 raw 分支内部 FD 通过
仅说明它对自己的错误公式可微，不能支持生产入口参数化正确的结论。
该失败日志保留在本切片归档，原 raw/tiny 解释已在旧契约中明确撤回。

## 实现与边界

- train 继续拥有完整 f32/raw-WXYZ 模型；native snapshot 保存原始值。
  CPU 旋转使用 nalgebra `UnitQuaternion::new_normalize`，投影不改模型数组。
- WGSL projection 无条件 normalize 输入；移除错误 native/raw 数学分支。
  旧三 buffer 布局不增长，旧 raw-mode header 字段置为保留的零。
- CPU/GPU VJP 先计算单位四元数旋转导数，再执行
  `(g_unit - q_unit * dot(q_unit,g_unit)) / norm(q_stored)`。
  `native_storage` 只标记从 native 数组打包原始值，不再表示跳过归一化。
- native 请求与 snapshot 校验要求活动 WXYZ 的 f32 norm-squared 有限且大于零。
  `[1e-30,0,0,0]` 会平方下溢；`[f32::MAX,0,0,0]` 会溢出；两者在分配/dispatch
  前明确拒绝。旧测试将前者视为合法 raw 旋转的断言撤回，改为覆盖 underflow、
  overflow、全零输入的准入失败。此限制不声称参考对这些输入有有限输出。
- saved native request 的 digest 域升级为 `native-fp32-render-request-v2-normalized-wxyz`。
  旧内部 forward 不能冒充新语义；没有公开 snapshot/checkpoint 格式迁移。
- 沿用既有 bounds/预算、取消、失败/timeout 和 host snapshot 生命周期；不增加
  GPU/host 张量或常驻 owner，不引入 wgpu 外泄或 C++ 运行时依赖。

## Oracle 与验证

[固定样本](../../fixtures/render/native-projection-normalization.json)绑定原始源码、
1,837-file archive 校验、observer/build helper、真实 Vulkan backend 库与编译命令、
Slang、实际 runtime Metal/SPIR-V。复用已有完整 source archive/build 做增量重新
配置和编译，不称为新建独立 backend。跟踪的参考源码未修改。

新增回归比较五组 CPU/GPU projected covariance、pixel，以及原生 backward 的
world mean、stored WXYZ、log-scale、opacity-logit，CPU 门限 `4e-6+4e-6*abs(ref)`，
GPU `6e-6+6e-6*abs(ref)`；covariance 使用 `3e-5+3e-5*abs(ref)`。
原生上游是 conic adjoint，Rust 使用矩阵逆的独立 VJP 转到自身 covariance
边界；不复制原生投影/反向公式。另验证 quaternion 径向导数为零。

2026-11-02，Apple M5 Max / Metal：原生 API 回归 **1/1**，完整 native render
回归 **6/6**。134 参数 CPU forward FD 最大误差 `8.801889e-6`，GPU forward
FD 最大误差 `1.0103414e-5`；完整 GPU VJP vs CPU 最大绝对误差 `6.3329935e-8`。
33-source 高重叠测试 GPU tracked peak `401,696 B <= 405,760 B`，释放后为零；
同一样本 forward 93.41 ms、backward 44.43/17.93/17.12 ms 为 debug 阶段实测，
不是完整训练性能验收。现有 FD/压力门限未扩大。render all-target/all-feature
clippy 通过。两次重新编译 observer、独立进程 native capture 的完整张量 payload
逐 bit 一致；不据此声明其它设备或完整训练天然确定。

完整命令 `SPIRULA_REFERENCE_REPO=<pinned checkout> SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- verify` 同机 **8/8 通过，176.2 秒**，workspace
test **160.7 秒**。fixtures **83 files / 8 format checks**，docs **75 features /
80 files / 468 links / 26 errors**；policy、reference baseline、fmt/check/test/
clippy/diff 全部通过。该门禁验证本独立投影修复分支，不包含另一个未合并
optimizer worktree 的失败候选。P5-F02 当前和全部最终质量/耗时要求保持不变。

原生模型的优化器候选切片仍有独立 CPU `powf`/设备 `powr` 中间轨迹失败，未合并；
本修正不绕过它。接下来的原生 normalized-radius、schedule/loss、默认量化、
常驻生命周期/生产接入、refinement、eval/resume 以及最终三场景 PSNR/耗时/UI
门禁保持原目标，不能因这组投影通过而提前关闭。


本地不可覆盖证据 ID：`2026-11-02/native-projection-normalization-20261102T060048`；manifest
包含 56 文件 / 287,835,465 B（不含 manifest 本身），已独立复核全部长度/哈希。
manifest SHA-256：

```text
4226bf7383b3e30386398a7224f24d8cba9868ef11882c3901858f084bdca23d
```

归档含两次原生 tensor capture、完整 pin source archive、实际 backend 库、
编译/链接/工具身份、runtime Metal/SPIR-V、修正前失败及修正后/压力/完整门禁
日志、候选源码与 patch。源码快照早于本 manifest 指针追加，无递归自引用。

[view-radius 切片](native-view-radius.md)扩展同一 offline observer，增加 per-camera
与 cull-mask/prior 元数据并重新采集当前 fixture 的工具身份。五源原始 input、
screen、radii、screen-gradient 和 world-gradient 与本修正历史 payload 逐 bit
一致；上面的不可覆盖归档仍指向当时的原始 observer，不被新采集替换。
