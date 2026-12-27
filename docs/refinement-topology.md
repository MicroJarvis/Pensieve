# P2-E2-S3 增密拓扑事件（#129）

[engine::refinement](../crates/pensieve-engine/src/refinement.rs) 无外部依赖。一次 Refinement 交付两个只读 Model 和一个 Event。每个端点带资产号、拓扑代次、数据代次、逐行稳定点号、含退役号的分配高水位及三块 FP32 参数。调用 replay(event, from) 从指定端点重建另一端。仅接受该次操作的完整版本，不能跨资产或跨轮重放。

## 从原生操作取证

[内部适配器](../crates/pensieve-brush/src/full_step/refinement.rs)沿用 [#128](full-training-step.md) 的 SyntheticDevice、逐字节校验、32² 主机批次、SH1 模型与种子 128。使用锁定 Brush 的 SplatTrainer::step 初始化可见性、梯度统计及优化器。为了强制测试同轮替换，在该步后把原始透明度设为 [-5.4, -9, 2, -5.4]，记录这个实际模型作为前版。B 低于 1/255，原生按透明度与可见性抽样补点，固定种子抽中 C。关闭高梯度增长、过大点分裂和透明度衰减。测试单独检查抽中的行。

锁定修订 f0c682c 的 SplatTrainer::refine 只返回统计，内部 prune_points 按有效行稳定压紧，refine_splats 原位写被选父点并按实际抽样索引追加。该段仅检查 SH 有限性、按行选择和复制。适配器在 refine 期间给每行临时追加五个 RGB 系数，15 个 FP32 分量都保存原行号加一。标签只取 1 到 2²⁴ 的整数，原系数全部保留。标记期间不训练、不渲染。读回要求整行标签合法且一致，再去掉临时系数。按原生剪除数划分压紧前缀和追加后缀，交叉检查新增数、最终行数、父点幸存和稳定压紧次序。每个前缀标签给出幸存原行，每个后缀标签给出真实父行，缺失原行即删除。最后重新标记压紧与追加后的槽，三块设备张量执行同一排列，再读出真实槽次序并去标。第二次标记区分 C 和 E。更新上游时必须复核上述写入和复制语义。

同一私有 AssetPoints 顺序执行前版参数替换、压紧、幸存参数更新、子点追加及重排。逐端点按版本读 ID，核对主机参数和实际设备读回的所有位。仅在整轮验证成功后交付。当前返回终态审计结果。没有恢复原生私有优化器或向运行中的场景发布中间状态。跨轮侧表继承和场景同步留给 #130。

## 逐行重放

专项使用资产 129，A 至 E 点号依次为 4294967296 至 4294967300。前版拓扑 0、数据 1，后版拓扑 3、数据 5。B 退役。C 的原行是 2，压紧后在槽 1 原位更新，E 在槽 3 追加。最终排列按新行读取槽 [2,1,3,0]。

| 后行 | 点 | 原行 | 操作 | 重排前槽 |
| --- | --- | --- | --- | --- |
| 0 | D | 3 | 幸存 | 2 |
| 1 | C | 2 | 父点原位更新，保留点号 | 1 |
| 2 | E | 2 | 分裂追加，父为 C | 3 |
| 3 | A | 0 | 幸存 | 0 |

反查按旧行给出 [[3],[],[1,2],[0]]。Split 同时记录旧父、保留的父、新子和两个槽。行记录存储变换 10 项和透明度 1 项的逐位异或差量。SH 必须与来源逐位一致。删除记录含完整旧行。正放按来源读取并施加差量。逆放跳过新子、逆用幸存差量并恢复删行。两向均逐位与实际模型核对，包含负零。验证还对照原生操作产生的只读事件，防止数值相同的点冒用身份。

## 复验与边界

内部构建沿用事项 173、265。仅限本机 Apple Silicon Metal 和 [synthetic-128](build-admission.toml)，lpips_loss_weight=0.0。不得使用私有数据、加载权重或将含权重构建外发、打包、安装、再分发。默认构建只含中立事件与 CPU 测试。

在 Git 树和无 Git、无旧 target 的源码副本各执行一次。BRUSH 指向本机已核验的锁定检出。保留调试符号。先设 CARGO_INCREMENTAL=0，执行默认准入、隔离及 [#122](colmap-import.md)、[#127](bounded-data-loading.md) 两配置专项，再运行以下两项专项。最后按 #122 的完整回归顺序执行，Git 树另检查基线差异。

```sh
cargo test --workspace --offline --locked --target aarch64-apple-darwin --lib -- refinement::tests
python3 -B tools/recheck_training.py --purpose internal-training --sample synthetic-128 --contains-weights --brush "$BRUSH"

# 仅在 Git 树检查差异
git diff --check d7ca7e45285257dd25a6fb00484c60bfef01e4cd HEAD
```

[脚本](../tools/recheck_training.py)保留 #128 的轨迹及负控，另在同一准入程序的新进程运行 [Metal 专项](../crates/pensieve-brush/src/full_step/refinement/tests.rs)。保留 target/128/steps-*/refinement 的 JSON 命令、摘要、退出码和原始双流。独立的无标记原生运行按相同配置重做训练与细化，逐元素绝对差限 2e-4。事件对本次实际前后版的回放要求逐位相同。[Python](../tools/refinement_trace.py)独立重建每个旧行与新行，核对角色、双向映射、点号、分裂槽、原生对照、收缩和父子位移方向。

逐案修改实际事件，要求从任一端重放都因对应错误拒收，恢复原事件后两向逐位复核。覆盖漏分裂、漏剪、漏行、错父、父子点号互换、重复点号、重复目标、漏重排、前版或后版错误、跨资产、误报子点为旧行幸存、漏父更新、错反查、父变换或子透明度差一位、错幸存来源。另有[主机测试](../crates/pensieve-engine/src/refinement/tests.rs)覆盖相同参数、非单调点号、退役高水位、双父逆序追加、纯删除、纯重排及非法操作输入。完整快照和同步读回仅用于小规模验证，不作大模型吞吐或内存保证。

## P2-E2-S4 场景同步

`AssetPoints::apply_refinement` 消费 `Refinement` 的完整端点和事件。它先核对资产、拓扑代次、数据代次、稳定 ID 和高水位，再调用 #129 的双向 `replay` 验证事件。用回放的参数、逐行 ID、逆索引、选择和可见位图、父系、编辑属性构造候选版本。暂存历史快照和双向版本映射，预留两表空间后，最后用 `verify_parameters` 将事件前版与当前资产三段参数逐位核对。通过后在独占借用内移动两表并写入预留槽，整体替换资产。`sync_refinement` 是同一入口的语义别名。

幸存行沿用原稳定 ID、父系、位图和属性。子行从事件标出的直接父行复制位图和属性，并取得严格高于旧高水位的新 ID。删除只移除当前索引，历史快照保留已发布状态，所以退役父点仍可由子点引用而不会指向同槽的新点。`PointSnapshot` 保留版本、ID、父系、属性、位图和参数，`VersionMapping` 保留事件两端的双向行映射。

场景专项测试覆盖两轮 `ABCD → DCEA → DCEAF → FADEC → FADC → FAC`，逐 ID 检查父系、属性、位图、历史和高水位。另有掩码反例令初始 C 为未选中且可见，编辑后 E 为选中且不可见，验证 FADC 为 `(1,10)`、FAC 为 `(1,6)`，从而拒绝追加默认位。每次删除后验证旧命令被拒，旧选择仍属于原 ID。另从 FAC 退役最高号 F 后由 C 分裂 G，确认不复用点号。

[主机专项](../crates/pensieve-scene/src/points/tests.rs)用合成观察值调用 #129 的 `Refinement::capture`。重复目标、错父和反查缺失由 `replay` 拒绝。场景入口仅接收封装好的 `Refinement`，验证错误资产、过期版本及提交前失败。`refinement_sync_late_parameter_mismatch_rolls_back_and_retries` 将第二轮源 E 的透明度 logit 改动一位，使引擎内部两向回放通过、场景最后校验失败。逐项比较失败前后的版本、ID、行索引、参数位、位图、属性、父系、全部历史及映射。用正确源重试只增加一个版本记录，发号从 E 进到 F。此处历史为内存中的版本快照，保存完整参数，尚未实现编辑器撤销栈或持久化。

```sh
cargo test -p pensieve-engine -p pensieve-scene --offline --locked
cargo test -p pensieve-scene --offline --locked --lib refinement_sync -- --nocapture --test-threads=1
```
