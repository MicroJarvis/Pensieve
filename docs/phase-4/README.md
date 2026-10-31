# Phase 4：渲染与可微内核

| 编号 | 功能点 | 契约 | 状态 |
|---|---|---|---|
| P4-F01 | 渲染场景与相机接口 | [render-scene-camera.md](render-scene-camera.md) | 已完成 |
| P4-F02 | splat 上传与资源绑定 | [splat-buffer.md](splat-buffer.md) | 已完成 |
| P4-F03 | 投影与 tile/bin 构建 | [projection-tiles.md](projection-tiles.md) | 已完成 |
| P4-F04 | 排序与光栅化 | [sort-raster.md](sort-raster.md) | 已完成 |
| P4-F05 | 合成与深度 | [compositing-depth.md](compositing-depth.md) | 已完成 |
| P4-F06 | readback 与预览输出 | [preview-output.md](preview-output.md) | 已完成 |
| P4-F07 | 训练前向状态与索引契约 | [training-forward.md](training-forward.md) | 已完成 |
| P4-F08 | 光栅化与合成反向传播 | [raster-vjp.md](raster-vjp.md) | 已完成 |
| P4-F09 | 投影与 SH 反向传播 | [projection-vjp.md](projection-vjp.md) | 已完成 |
| P4-F10 | 梯度聚合与可微渲染验收 | [gradient-aggregation.md](gradient-aggregation.md) | 已完成 |

P4-F01 只建立 host 侧 scene/camera/render request 和 CPU projection reference；
后续功能再接入 GPU resource、kernel、raster、readback 和训练前向。
唯一验证入口为 `cargo run -p spirula-xtask -- verify`。

P4-F03 已完成并合入 main：代码 tip `04e4ab42af78fd91191e2b883885c94e526ce962`，
合并提交 `4bfe999d32b0133b69eae8b20d7adfac8c45d26b`。契约
[projection-tiles.md](projection-tiles.md) 记录 3dgs/无畸变 pinhole 的 CPU f64
与真实 GPU projection/count/scan/emission、source-major 中间 buffer、
预算预检、C++ golden 对照与保守 AABB 的额外交点成本。未实现的 primitive、
畸变与 ellipse rejection 保持显式不可用；不声称已能生成预览图。

2026-10-31 独立审核通过；`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p
spirula-xtask -- verify` 在 Apple M5 Max / Metal 上 **8/8 通过（22.5 s）**；
文档同步后复核 **8/8（20.6 s）**。render 测试 18/18，GPU retained-owner
生命周期回归 2/2。487500 交点样本的 accounted 峰值为 7804192 B，返回后
current bytes 与 retained submissions 为零。

P4-F04 已完成并合入 main：代码 tip `de76f79b502d8f4f8905f95f73051dcad7d3a6ab`，
合并提交 `e415f9e521674abb1203c27fb4568496ff7b939c`。契约
[sort-raster.md](sort-raster.md) 记录真实 GPU 16×4-bit 稳定 LSD radix、tile
ranges 与 conic/alpha 像素覆盖；TileBins v2 固定投影与光栅阈值关系。

2026-10-31 独立审核通过；`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p
spirula-xtask -- verify` **8/8（23.2 s）**，render 测试 30/30，其中独立解析与
GPU 审核 4/4、排序/覆盖/失败路径 6/6。GPU F03→F04 的 800×600、65 sources、
487500 pairs / 3120 万次 raster tests 与 CPU 整条参考相符；radix scratch
16575104 B，accounted 峰值 32373472 B（上界 32375968 B），返回后 current
与 retained submissions 均为零。此为 buffers+staging 记账，非设备整体显存。
完成状态与上述文档同步后，同一 GPU 必需 verify 复核 **8/8（22.0 s）**。
P4-F07 已完成（代码 tip `d76078e`）：`CpuTrainingForward` 复用 F03–F05 CPU
reference 管线，提供
版本化 `TrainingForwardState`、visible/full 索引映射、Save/Recompute 策略和
按最终 Vec capacity 核算的 retained host bytes。契约见
[training-forward.md](training-forward.md)。
P4-F08 已完成（代码 tip `4f524b4`）：`CpuRasterVjp` 在保存的 CPU 前向状态上
回传 RGB/alpha/expected-depth 梯度到颜色、opacity、屏幕位置、协方差和 ray
depth，并保留硬 cutoff/early-out 语义。契约见
[raster-vjp.md](raster-vjp.md)。当前功能为 P5-F01。

P4-F05 已完成并合入 main：代码 tip `74c537e5d97c150979cf681e480de58777cbea8d`，
合并提交 `9ea81be6d95e28a0944964fcbc7c4bc65e814026`。契约
[compositing-depth.md](compositing-depth.md) 固定 SH0 下限 clamp、front-to-back
RGB/alpha/T、expected ray depth、early-out 前的 median log-T 插值，以及真实
GPU 空图/未覆盖像素写入。公开 `RenderRequest` 入口串联 F03→F04→F05，prepared
输入保持私有；已知 GPU 预算下界在投影分配前检查，颜色表精确容量与跨阶段
host 预算有回归证据。CLI/图像文件、训练状态和 VJP 仍属后续功能。

2026-10-31 独立审核通过；`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p
spirula-xtask -- verify` **8/8（29.1 s）**。render 测试 **54/54**：16 unit、
3 reference、8 F03、4 F04 独立审核、6 F04、7 F05 focused、10 F05 独立审核。
独立解析 TSV 含 12 行 golden；17×9 全图末像素有非零贡献；还验证 10000
culled sources/P=0、已知不可能预算在 GPU 分配前拒绝、F05 自身 OOM/timeout
保留→等待→回收→成功重试，以及 family/layout/version/entry/range/alias/
cross-context/reopen 等拒绝路径。

800×600、65 sources、487500 pairs 的完整 GPU 链与 CPU f64 参考相比，样本
最大绝对误差 `5.00991022445163e-7`（含 alpha），验收容限 `2e-4`。实际
accounted 峰值 **46448480 B（44.30 MiB）**，上界 **46452544 B**；host
payload 上界 **89137168 B**。返回后 current/retained/pending 均为零。
一次 focused 测量：CPU 1.575464250 s，GPU 完整调用 570.072125 ms，F05
encode 84.343500 ms、submit/wait/map 2.943166 ms。Metal / Apple M5 Max，
新 context 首次合成调用，driver/pipeline cache 温度未知；这是 wall-clock
样本与 buffers/staging 记账，非正式性能保证、GPU timestamp、VRAM 或 RSS。
early-out 限制实际累积层数，F03/F04 仍处理全部交点。

完成状态、capability matrix 与唯一当前功能同步后，同一 GPU 必需 verify
复核 **8/8（24.5 s）**。

P4-F06 已完成并合入 main：代码 tip `b0b80452e0bac53ba252621050d71a148ca67ca1`，
合并提交 `234031884eac65ebaaa29f63c3b993cd5c0e536b`。契约 [preview-output.md](preview-output.md)
记录不透明 RGB8 PNG、request v1、真实 GPU facade、共享 Preview command、
原子 rename 提交点与 CLI 退出码、host/GPU 上界和实际 buffer-copy 请求量。
独立审核 render3/3、IO6/6、application3/3、CLI3/3、package2/2 通过；包括
真实 rename 后 SIGINT 保持 exit0、临时文件写入后取消保留旧文件并可重试、
已接受 GPU 提交 timeout→settle→current/pending/retained 归零→重试成功，
以及 BMP/IHDR-only 负例、篡改/符号链接/额外文件拒绝和 schema1 兼容。

2026-10-31 Apple M5 Max / Metal：GPU 必需 verify **8/8（80.1 s）**；Cursor
最终门禁 **8/8（107.1 s）**。800×600、65 sources、487500 pairs：最终 facade
open+compose+pack 574.543833 ms，RGB8 1440000 B、float+RGB8 reserve 28320000 B。
按已执行 buffer ranges 审核的 D2H staging 请求总量 34804160 B，mapped
host Vec 复制同量（非总线计数器）；实测 CLI 进程 wall1.084638958 s，PNG
2166591 B，完整解码像素与独立解析预期一致。具体阶段和限制见契约。

`cargo run -p spirula-xtask -- package --from-ref b0b80452e0bac53ba252621050d71a148ca67ca1 --profile dev
--out <fresh-dir>` 的干净 git archive 构建通过；同包 package-check 与 source-free
package-run 的 preview3×2/full RGB golden、Metal smoke `cpu_exact` 均通过，
smoke current=0。包内不依赖源码、Cargo、C++ 或 Python。

P4-F07 与 P4-F08 已在独立 worktree 完成并保留其契约；后续 P4-F10 已完成。

完成状态、capability matrix 与唯一当前行同步后，main 上同一 GPU 必需 verify
复核 **8/8（118.7 s）**。


2026-10-31 P4-F07/P4-F08 验收补齐：训练前向状态升级 v2，新增真实
`GpuTrainingForward`，绑定原始请求，分配前检查阶段/保存预算；修复 CPU
expected-depth 反向符号、分母夹取和 alpha clamp，补多层/跨 tile 数值证明。
GPU focused **3/3**，CPU forward **4/4**，CPU raster VJP **9/9**。新增证据与
限制见各契约；当次修复时 P4-F09 为唯一当前功能，GPU 参数反向与聚合尚未完成。

CPU raster 30 参数中心差分最大绝对误差 **1.2761812939743322e-8**，
`eps=1e-5`，验收容限 `1e-6 + 2e-5*abs(reference)`；该样本 backward
host 峰值上界 **1136 B**，retained gradients **520 B**（不含 caller-owned
forward state）。首次完整 verify 使用共享 `CARGO_TARGET_DIR`，核心测试和
clippy 通过，但两个既有 package 测试硬编码 worktree-local `target/debug`，
因而找不到二进制；已改用默认 worktree target 重新执行，不修改 package 逻辑。

默认 worktree target 重跑结果：
`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`
**8/8 通过（125.0 s）**，显式指定固定 C++ 参考 checkout；workspace tests
完整执行（含 application presentation、真实 GPU、CLI 和隔离 package），
fmt/check/test/clippy/diff 均通过。设备 Apple M5 Max / Metal、wgpu 30.0.1。

P4-F09 实现与 focused 验证：CPU nalgebra reference + 真实 WGSL 参数 VJP，
覆盖当前 3dgs/无畸变 pinhole/SH0 的所有可训练参数。10/10 focused 测试通过；
完整门禁已通过。契约 [projection-vjp.md](projection-vjp.md)。

P4-F09 完整验收：Apple M5 Max / Metal，固定 C++ baseline 检查通过，
`SPIRULA_REQUIRE_RENDER_GPU=1 cargo run -p spirula-xtask -- verify`
**8/8 通过（90.1 s）**。workspace tests 完整执行，含新增 CPU/GPU 10/10、
所有前向/预览回归及隔离 CLI package；fmt/check/test/clippy/diff 全部通过。

P4-F09 收尾：代码 tip `8cde820`，在独立 worktree 的完整验证通过后以
fast-forward 合入 main（基线 `01367cb`）。计划与能力状态同步为已完成，
唯一当前功能移到 P4-F10；不宣称已完成训练 worker 或 GUI 训练。

P4-F10 实现中：真实 GPU raster/compositing VJP、u32 CAS full-source
聚合、refinement 统计与 GPU 参数 VJP 串联。初次 focused 6/6，完整门禁执行中。
证据和数值失败诊断见 [gradient-aggregation.md](gradient-aggregation.md)。

P4-F10 最终门禁暂未通过（2026-10-31）：沙箱外真实 GPU verify 的审批
先超时，重试返回自动审批服务用量限制，命令未执行。该拒绝是审批服务故障，
不是 unsafe 判定；未绕过审批，也未标完成或合入 main。首轮 GPU focused
6/6 的证据只覆盖当时版本；随后补的 combined-budget、refinement validation
及 OOM/submit 测试仍须真实 GPU 复验。

最新版本在沙箱内执行唯一 verify：fixtures/docs/policy/reference、fmt、
workspace check、workspace clippy、diff 通过；workspace test 在
`spirula-application/tests/presentation_path.rs:254` 因 `NoAdapter /
no adapters enumerated on host` 失败并提前结束，后续 suite 未完整运行，
不能宣称只有这一项失败。独立 render unit 35/35 通过（其中依赖设备的测试
在沙箱内会跳过，不能作为 GPU 证据）。保留独立功能 worktree 和未提交实现，
审批恢复后先运行 GPU 必需完整门禁，再决定收尾与合并。

P4-F10 继续开发记录：沙箱外最终 verify 的自动审批两次超时，命令未启动。
继续补齐回读解码取消和统计一致性：全局接受层数与源贡献计数守恒、early-out
计数范围以及无贡献源零梯度。先复现两个错误输入被错误接受，再修复；新增
host-only 回归 **3/3**，render/gpu all-target clippy 与 diff 检查通过。
不作新的 GPU 通过声明，保持独立 worktree 未提交、未合入。

最近一次状态核验：render unit runner 38/38 返回成功，仍有依赖设备的跳过
路径；P4-F09 integration runner 10/10 返回成功，其中五个 GPU 用例跳过，
五个 CPU 用例执行。CPU 全参数有限差分最大绝对误差约 `1.38e-8`。本轮两次
沙箱外完整门禁请求均在启动前自动审批超时，未产生新的 GPU 验收结果。

P4-F10 最终验收（权限恢复后）：首先在真实 Metal 发现并修复 pipeline cache
hit 吞掉 scope 故障注入的问题；新增无设备 regression 先失败后通过。完整
GPU backward focused **6/6**，GPU 必需唯一 verify **8/8（96.7 s）**，
workspace tests 完整执行且没有依赖 GPU 的 skip。设备 Apple M5 Max / Metal，
wgpu 30.0.1；数值、压力、CAS 变化和资源回收见功能契约。
代码与完成文档同属 `feat(P4-F10): add GPU raster gradient aggregation`，
独立 worktree 基线 `8a1898b`，合并方式 fast-forward；计划当前移至 P5-F01。
