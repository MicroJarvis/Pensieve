# AE0102 R7 scale-order follow-up

状态为离线定位完成，正式 paired-step 仍保持阻断。本文基于 bb2f2ea 的 scale-order 修复记录当前 CPU/WGSL 语义、quaternion 更新顺序、row49779 的可见证据和未验证边界。正式 quarantine 原件保持原路径和原名称，本文没有改写或重新标记。

## 目标与 producer 身份

- 当前 source target commit `0f5bde726a838704be3429962653de0edb6f69e2`
- 当前 source target tree `ba40a441c83d9388ab1d8821dafdea1d940125e7`
- 当前 source target parent `2eaca46d37b1cc06c4522eb38158d7c53d3262cc`
- formal Rust producer commit `bb2f2ea82f97e6da0cc1554c393224994fd9ae76`
- formal Rust producer tree `e29f1e2893ef3f4ac39243f180511a6187cc1310`
- formal Rust producer parent `d0b9aa08e9a3ec8f51db8c01333eb2fd2940a4bb`
- 当前工作分支 `sukie91/ae0102-reference` 的 local、origin 和 `git ls-remote` 均指向文档 candidate commit `34544480a2171891e2c6d28eec697adc1afe0e5b`、tree `17773904ac3e16f318253f1bdd0000f4b42521ca`
- formal producer 与当前 source target 不一致，formal 原件不能认证当前 candidate 或 target

## 当前修复语义

CPU `cpu_row` 在 scale Adam 之前保存 `old_s`，之后以该快照计算 densification score、scale-agnostic mean numerator 和 mean moments。WGSL `update_parameters` 在 `s0` 处保存同一快照，随后执行 scale Adam，仍以 `s0` 计算 score 与 `vnum`。两端 quaternion 都先归一化旧四元数，再投影切空间梯度，更新 Adam moments，归一化新四元数。

对应源码位置如下

- `crates/spirula-train/src/native_update.rs` 的 `cpu_row`
- `crates/spirula-train/shaders/native-update.wgsl` 的 `update_parameters`
- `crates/spirula-render/shaders/projection-vjp.wgsl` 的 16-float projection gradient ABI
- 新增 CPU-only 回归 `native_shader_keeps_scale_and_quaternion_snapshots_before_updates`，检查 scale snapshot、quaternion projection 和 post-update normalize 的顺序

## 历史 fixture 失配

历史 `fixtures/train-optim/native-fp32*.json` 来自旧 native optimizer oracle，仍记录 post-scale score 和 SAM mean 期望。bb2f2ea 的当前 profile 是 pre-scale，因此现有 `native_fp32_update` 回放中出现 7/15 失败属于 profile 断言失配。历史 fixture 没有被改写，不能被用作当前 Rust paired-step 通过证据。

本次离线定向结果如下

- `cargo fmt --all -- --check` 通过
- `git diff --check` 通过
- `cargo test -p spirula-train native_update::tests::scale_agnostic_mean_uses_pre_update_scale_snapshot --lib --no-default-features` 通过
- `cargo test -p spirula-train native_update::tests::native_shader_keeps_scale_and_quaternion_snapshots_before_updates --lib --no-default-features` 通过
- `cargo test -p spirula-train --test native_optimizer_oracle --no-default-features -- --nocapture` 通过 3/3，结果属于历史 oracle 形状和时序诊断
- 本轮离线文档和证据核对没有新增正式 GPU step、formal capture、训练或 publication。既有复核报告已单独披露误触发的 host-test GPU dispatch，该记录不计入历史 formal GPU steps，也不与正式 capture、训练和 publication 计数混同。

本次新增离线复核证据位于 `/private/tmp/ae0102-r7-scale-order-followup-20261222`。CPU debug build、Release build、三组定向测试、fmt 和 diff-check 均成功。Release 产物 `target/release/libspirula_train.rlib` 的 SHA256 为 `2929a1c7373b26b28990cb1885c5f79e484060bd06079e3dbffaa09e8cc7e2e1`，对应证据文件 `release-artifacts.sha256` 已修正为 `sha256sum -c` 可直接消费的两行格式，文件 SHA256 为 `f4932e7be511b14d59d06b150c7b03b6b07f2c58c5ba4f8de4b90a72a244f70c`，独立校验日志 SHA256 为 `9722a66820e896f93c4f72cd62509288910ff053ce1b52e7feab4d81e52aa18e`，校验结果为两项 `OK`。本次 `cpu-build.log`、`release-build.log`、`cpu-tests.log`、`format-diff.log` 的 SHA256 依次为 `1570687340d50b7740472d3c7619f785aae98a90168d978046487132baacc254`、`a8c9659fee576b0f356d7d4dd2bbb9cd75100e08a3f26b10a97edd04da65fad1`、`f5e124f09998ccc63677e68a34729768ea7632512fdbf45458388b087c10e572`、`a225c5c0b1a9870746b731c71190ac1a92e853a4190afcff26ac74af1082c4bd`。

历史 fixture 诊断原件仍位于 `/private/tmp/ae0102-scale-order-check`，`native-fp32-integration.log` SHA256 为 `3345737f4dab71bad19b7e9e8386727d6b7b0fcd0c3dfbea9feee4d07797ea68`，`report.txt` SHA256 为 `5021d2e5d0379a9196d6a01eaf1dabaefbf4ef912ce13a1b1cb5ee597f54d4ad`。正式 quarantine 的 `cpu.sha256`、`entry.status`、`entry-results.log`、`counts.txt`、`build/build.sha256`、`review.sha256` 和 `artifact-sha256.txt` SHA256 依次为 `28cbe6dd02b45546e8702e290948b67620bee2a6bce31487bd363fd07f99e099`、`9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`、`0735eacbe8365a24baedfe07be589fa078b5c6c1d73e1a96c3b4e70e69776080`、`bb9c8c51a66a98743584b5e1da5cdf254fa668cf7552b670105c9aa572a190de`、`b24e50a61f4f2b25f386f8d9a0dca68aa2365984e739896079d30fc87ed2d2f7`、`dfedd66371577e5fdb203d5d2ae96acb14c06dcfb48f0749c85f19477fd45e9d` 和 `90781f6fb169ea29a2221a697e06120c477b8a00b7ff1004e86049991937131c`。这些路径均为只读取证来源，本次没有改写或重标正式 quarantine。

## 正式 quarantine

根目录 `/private/tmp/ae0102-r7-formal.bb2f2ea-3`

formal C++ capture 1 次，exit 0，生成 `complete-cpp.json`。formal Rust capture 1 次，exit 1，生成六件 Rust 原件，没有 `complete-rust.json`。supervisor exit 101，fail-closed 停止，publication 保持 `0/12`。

C++ source `1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a`，tree `e9c21062730752b832ee7434a0c8a36f4583ecf4`。Rust source `bb2f2ea82f97e6da0cc1554c393224994fd9ae76`，tree `e29f1e2893ef3f4ac39243f180511a6187cc1310`。两端实际输入是 `000240.jpg`，RGB SHA `a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748`。

### 原件 SHA256

#### cpp
- `cpp.S0`  `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`  33191076 bytes
- `cpp.S1`  `b1b6fbacf558cc9afe25e7aee62d476dbdb064654110693549e1dd9d4bfbd396`  33191076 bytes
- `cpp.delta`  `e453cea37b277fb600e6c20213cef32a2c9e9d5f9bf3d9d6636073b47c5edaed`  33191076 bytes
- `cpp.optimizer`  `294f9743fc8a9fe4efd4f5cd1194bd95f5dafa28f65abaae6665256d0ed262b0`  129499608 bytes
- `cpp.loss`  `fd1c22f64890572d302a1d28117ba2a8a79d1ed2664e0cccc6456cea6fe4c0bc`  190 bytes
- `cpp.event`  `28a98858ac5770a55c722999ce0eb678637e71c57c075685ae6c847ac962f3f0`  1896 bytes

#### rust
- `rust.S0`  `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`  33191076 bytes
- `rust.S1`  `0103b0146ae1023a046a0d0a8d4d76c4c9a27b312c5cc9e31522c4183d56e65f`  33191076 bytes
- `rust.delta`  `f3ce72bd87641635a68add2939b0081707641517e75422631890f0cbf35db745`  33191076 bytes
- `rust.optimizer`  `0ae257d7be1bc3cd10aad257abdca0af93c9dcbecbd38f5c583f5c50d230d237`  129499608 bytes
- `rust.loss`  `e681b3da16dcd382bf7c1d5baf93b9225171d18fe78af04a9d38ed8b68e8a816`  190 bytes
- `rust.event`  `9a6b772abd8076fbb58cdbe1a4ab4f3e02fa20ef0e976c8fd549e98411741494`  2156 bytes

## 首差和 row49779

S0 两端 SHA 相同，为 `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`。row 0 的 mean x/y/z 在 bb2f2ea quarantine 原件中已经一致，三项分别为 `-0.12452559173107147`、`1.4398763179779053`、`-0.6007978320121765`。row 0 的 scale 也一致，三项为 `-5.797035217285156`。

Rust S1 的首个原始字节差异是 row 0、point ID `60830`、`quat.w`，C++ 为 `-0.2954549789428711`，Rust 为 `-0.29572218656539917`，绝对差 `0.00026720762252807617`。paired validator 首个超阈值差异是同一行 `quat.y`，C++ 为 `0.4125659465789795`，Rust 为 `0.41470614075660706`，绝对差 `0.0021401941776275635`，阈值 `0.00042256594657897955`。这组原件的首差属于 quaternion 路径，不能写成 scale-order 首差。

row49779 的保全原件显示 C++ delta 的 geometry 三项为零，Rust delta 为 mean `39836.15234375, -55740.41796875, -47769.9609375`，quat `-0.000572829507291317, 0.0009937584400177002, 0.00019347667694091797, -0.001663893461227417`，scale 三项均为 `0.019999980926513672`。Rust S1 mean 为 `39833.28515625, -55739.24609375, -47769.578125`，scale 为 `-3.5048279762268066`，C++ S1 保持 row49779 的 S0 geometry。

### active-gradient 消费链

Rust WGSL 在 `update_parameters` 中用 `r[dim+10u] != 0.0` 产生 `rendered`。`load_device_gradients` 将 projection VJP 输出的 logit gradient 放入该位置。projection VJP 的 16-float ABI 将 `g.logit` 写到 output offset `11`，无效标志写到 offset `15`。C++ fused projection path 以 `v_splat_world.opacity != 0.0f` 判定 rendered。两端的门禁入口语义都依赖 opacity/logit gradient。

row49779 的 retained state 证明 Rust 获得了与 C++ 不同的 active-gradient 消费结果，但正式 quarantine 没有保存该行的 projection gradient buffer、color gradient buffer 或 active-row bitmap。因此可以确认首差数值、入口消费语义和 fail-closed 结果，无法仅凭现有原件把 row49779 唯一归因到 projection producer、color direction、active mask 或梯度读回中的某一项。该项仍列为 Elon 复核前的未验证项。

## fail-closed 和计数

- C++ formal capture 1 次，GPU formal step 1 次，训练首步完成 1 次，exit 0
- Rust formal capture 1 次，GPU formal step 1 次，训练首步到达 `StepCommitted` 后 paired validator 失败，exit 1
- formal capture 总数 2，GPU formal steps 2，training attempts 2
- retry 0，长训 0，publication `0/12`
- 本轮只做离线文档和证据核对，没有新增正式 GPU step、formal capture、训练或 publication。既有 host-test GPU dispatch 保持单列，不能用 `GPU=0` 概括整个运行范围。
- Rust 非零退出后 supervisor 以 101 停止，没有 `complete-rust.json`，没有继续采集

## 证据摘要 SHA256

- `build/build.sha256` 文件 SHA `b24e50a61f4f2b25f386f8d9a0dca68aa2365984e739896079d30fc87ed2d2f7`
- `cpu.sha256` 文件 SHA `28cbe6dd02b45546e8702e290948b67620bee2a6bce31487bd363fd07f99e099`
- `entry.status` 文件 SHA `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`
- `entry-results.log` 文件 SHA `0735eacbe8365a24baedfe07be589fa078b5c6c1d73e1a96c3b4e70e69776080`
- `review.sha256` 文件 SHA `dfedd66371577e5fdb203d5d2ae96acb14c06dcfb48f0749c85f19477fd45e9d`
- `postmortem.json` 文件 SHA `a80521ef48ac63bead020af0de698569e0c3317401a422260575001ee3566cd7`
- `artifact-sha256.txt` 文件 SHA `90781f6fb169ea29a2221a697e06120c477b8a00b7ff1004e86049991937131c`

## 未验证项

- 未重跑正式首步，未追加正式 GPU step 或 capture，未启动训练，未写入 publication。既有 host-test GPU dispatch 记录与历史 formal GPU steps 分开保留。
- row49779 的原始 projection/color gradient buffer 未保全，具体 producer 仍待独立 CPU 或同版证据复核
- row 0 quaternion 首差需要单独定位 projection VJP arithmetic、gradient source 或消费顺序
- 历史 native_fp32 fixture 需要另行决定是否建立 pre-scale 版本，当前任务没有改写历史 fixture

## 本轮离线 producer 和原件追补

本轮只读取 `/private/tmp/ae0102-r7-formal.bb2f2ea-3`，没有写入该目录。row0 point60830 的真实 producer 身份由 formal build 的 `capture-cpp` SHA `9a12838215edbdcdbc63695a7870adfad25960b338c4aead45df0d66094d627b` 和 `capture-rust` SHA `507839e5d9a1ec379c53a6b595a72a699166ecfa972b34323dce680a35b31be5` 绑定，Rust source/tree 仍是 `bb2f2ea82f97e6da0cc1554c393224994fd9ae76/e29f1e2893ef3f4ac39243f180511a6187cc1310`，C++ source/tree 仍是 `1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a/e9c21062730752b832ee7434a0c8a36f4583ecf4`。源码链文件 SHA 记录在 `producer-consumer-chain.json`，其中 `projection-vjp.wgsl` 为 `b04f4f9bc8414cfe791991ec06a24b0d3568250581f216ef599d231267d4f002`，`projection-vjp-math.inc.wgsl` 为 `7b2a0065751dece7669ef4dd5abcf95a523a77bfc6e5b21ef19d9c7d16cb5400`，`native-update.wgsl` 为 `908271381ae9ec61e0b2eb48f9a61197000a56e3d1be1e7a05c383a461e0b426`，`native-fused-projection.inc.wgsl` 为 `d53496ee3867c93b91ab10e38d17e5780d5199eca7c71182a02002c5c784aa58`。

row0 evidence 记录了 point60830 的 S0/S1/delta 原始行、C++/Rust S1 首个原始 geometry 差异 `quat.w`，C++ `-0.2954549789428711`，Rust `-0.29572218656539917`，差值 `-0.00026720762252807617`，以及 paired 超阈值首差 `quat.y`，C++ `0.4125659465789795`，Rust `0.41470614075660706`，差值 `0.0021401941776275635`。row49779 evidence 记录了两端原始状态、delta、optimizer 前后矩和由 Adam 矩反推的 consumed geometry gradient，保全原件路径和 SHA 绑定见 `originals-manifest.json`。

本轮检索确认 quarantine 及相邻证据目录没有 projection gradient 原件、color gradient 原件或 active-row bitmap 原件。正式 capture 的 `cpp.packed0/1` 和 `rust.packed0/1` 是 optimizer state，不能替代这三类输入，故不能把反推的 consumed gradient 伪装成 producer 原件，也不能在禁止重跑正式流程的条件下补造 raw buffers。补充证据目录为 `/private/tmp/ae0102-gradient-evidence-20261222`，`producer-consumer-chain.json`、`originals-manifest.json`、`row0-point60830.json`、`row49779.json`、`cpu-validation.log` 的 SHA256 依次为 `b1bc24533d723f22b2b285c306aaf370a003f3c4774daeca12535e55b82c4af0`、`674b88bf4392798d687180eb02631262e2ad48b93bf7a478cb25a48c561ead5a`、`bf1bf126f2bfcea5c98be4a662d4d2a048b4d2e5cd7fdc03423769d8ded131a3`、`518f5aba856d14e02684883f387904befdd980bb01c06f3c04b1c7f674588191`、`313fa57044ea6ca67dde77605a74651059de64a219af9e73d5f4e9b6b7c2de34`，清单 `evidence.sha256` 已在最终 CPU-only 回归后重新生成。因此当前状态是 raw gradient originals 阻塞，正式 quarantine 保持只读，未重跑、未发布。

## 离线证据消费门禁和当前阻断

本轮把现有 formal 原件的身份闭环固定在同一次 run binding。C++ 与 Rust 的 event producer、build、输入 RGB、source commit/tree 和 artifact SHA 均与 `/private/tmp/ae0102-r7-formal.bb2f2ea-3/attempt/run.json` 及 `artifact-sha256.txt` 一致。受测 Rust source target 是 commit `0f5bde726a838704be3429962653de0edb6f69e2`、tree `ba40a441c83d9388ab1d8821dafdea1d940125e7`，formal Rust producer 仍来自 commit `bb2f2ea82f97e6da0cc1554c393224994fd9ae76`、tree `e29f1e2893ef3f4ac39243f180511a6187cc1310`。两者不一致，因此现有 Rust formal 原件不能认证当前 source target。本文后续文档提交只更新证据说明，不改变该 source target 的绑定。

formal paired consumption 继续阻断。缺失项明确为 projection-gradient original、color-gradient original 和 active-row bitmap original，三类原件从未保存在 formal quarantine 或相邻证据目录。derived consumed-gradient、`cpp.packed0/1`、`rust.packed0/1`、S0/S1/delta 和 optimizer 原件都不能替代这三类 raw producer input。`complete-rust.json` 也不存在，因此离线架构证据只能用于 CPU/source-chain 回归，不能标作正式 paired evidence。

清单消费说明位于 `/private/tmp/ae0102-gradient-evidence-20261222/consumption-policy.json`，SHA256 为 `0b28ad93e0d321ae2511c6f285b3e22218cb7ea3a2ac87971745cfad27db5d5e`。验证脚本 `validate_manifest.py` 的 SHA256 为 `39a51960886039eaaa2856464d6f99231b56ea447dc65048907149a6ae146bd8`，manifest 回归日志 `manifest-regression.log` 的 SHA256 为 `7d8cd6ea68d7ec0c7255f367b04e64eaa6239d77bd8440ffb4d522d1f45fff61`。验证结果为 `identity-closure=OK`、`artifact-manifest=OK`、`input-rgb-binding=OK`、`paired-S0=OK`、`raw-originals=BLOCKED`、`current-target-identity=BLOCKED`、`formal-paired-consumption=BLOCKED`、`offline-architecture-consumption=CPU-ONLY` 和 `publication=0/12`。

证据目录为 `/private/tmp/ae0102-gradient-evidence-20261222`。`originals-manifest.json` SHA256 为 `674b88bf4392798d687180eb02631262e2ad48b93bf7a478cb25a48c561ead5a`，`cpu-validation-rerun.log` SHA256 为 `62c7457f13afb854c550f2bdeb99f9745a7c80beb482f5d34e1c7db1746f94ae`，`evidence.sha256` SHA256 为 `b7fbc4adffa93a226b0787290a1bfe1405cc3964a61d1425ddd41421fea18d92`，`evidence.verify.log` SHA256 为 `6a91e8cf4c36340f5e6b5fab78f1139623205068fc599c15db363d6e8bda43c6`。`sha256sum -c evidence.sha256` 对清单列出的九个证据文件全部返回 `OK`。正式 quarantine `/private/tmp/ae0102-r7-formal.bb2f2ea-3` 在本轮只读核对，未发起正式流程。该目录没有可用的 literal quarantine sentinel，因此不能用 sentinel 直接证明未改写，隔离结论改由 `artifact-sha256.txt`、`review.sha256`、`entry.status`、`entry-results.log`、`counts.txt` 和 `supervisor.log` 的既有 hash 与 fail-closed 状态共同支持，publication 仍为 `0/12`。


## 运行范围和 quarantine 隔离证据修订

此前记录中把离线分析写成 GPU=0，表述不完整。历史 formal run 的 GPU steps 为 2，formal capture 为 2，training attempts 为 2，retry 为 0，publication 为 `0/12`。另有既有复核报告披露的误触发 host-test GPU dispatch，该记录单独保留，不计入 formal GPU steps，也不计入正式 capture、训练或 publication。当前文档修正本身只做 CPU、manifest、hash 和文档核对，没有新增正式 GPU step、capture、训练或 publication。

formal quarantine 中没有名为 sentinel 的 literal 文件。未改写、未重跑和旧 quarantine 隔离的证据采用既有 artifact/status 链，`artifact-sha256.txt` SHA256 为 `90781f6fb169ea29a2221a697e06120c477b8a00b7ff1004e86049991937131c`，`review.sha256` SHA256 为 `dfedd66371577e5fdb203d5d2ae96acb14c06dcfb48f0749c85f19477fd45e9d`，`entry.status` SHA256 为 `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`，`entry-results.log` SHA256 为 `0735eacbe8365a24baedfe07be589fa078b5c6c1d73e1a96c3b4e70e69776080`，`counts.txt` SHA256 为 `bb9c8c51a66a98743584b5e1da5cdf254fa668cf7552b670105c9aa572a190de`，`supervisor.log` SHA256 为 `2890afa34fc68980989d178e74905cb11f4ece7edccee704f21a8b52fd3affc0`。counts 内容记录 formal capture 2、GPU steps 2、training attempts 2 和 publication `0/12`，Rust exit 1 后 supervisor 以 101 fail-closed 停止。上述 artifact、status 和日志证据支持旧 quarantine 保持隔离及未继续正式流程，但不把缺失 sentinel 当作直接证明。

三类 projection-gradient-original、color-gradient-original、active-row-bitmap-original、row49779 producer raw input、`complete-rust.json` 和 formal producer identity gap 结论保持不变。derived gradient、packed artifact、历史 formal run 或离线架构证据都不能替代这些缺失项。

## 最终只读证据定位复核

本次复核以事项 122 的目标 `0724d4fe5185ed1211abf4f911ee2136adf1245e`、tree `e16c148b256da35f075840590a02e9944a8a014c` 为记录基线，并单独核对当前 source target `0f5bde726a838704be3429962653de0edb6f69e2/tree ba40a441c83d9388ab1d8821dafdea1d940125e7`。当前工作树实际为 candidate commit `34544480a2171891e2c6d28eec697adc1afe0e5b`、tree `17773904ac3e16f318253f1bdd0000f4b42521ca`，local、`origin/sukie91/ae0102-reference` 和 `git ls-remote` 均指向该 candidate，工作树保持 clean。清单 `originals-manifest.json` 内的 `current_worktree` 仍是生成时的 `0f5bde726a838704be3429962653de0edb6f69e2/tree ba40a441c83d9388ab1d8821dafdea1d940125e7` 快照，该字段可作为 target binding 读取，但不能替代本段记录的当前 candidate HEAD 身份。

只读检索范围为 `/private/tmp/ae0102-r7-formal.bb2f2ea-3`、`/private/tmp/ae0102-scale-order-check`、`/private/tmp/ae0102-r7-scale-order-followup-20261222` 和 `/private/tmp/ae0102-gradient-evidence-20261222`。按文件名检索 `projection-gradient`、`color-gradient`、`active-row-bitmap`、`complete-rust.json` 以及 `row49779` producer raw input 均没有结果。formal 目录存在 `attempt/complete-cpp.json`，不存在 `attempt/complete-rust.json`，并保有两端 `S0`、`S1`、`delta`、`optimizer`、`loss`、`event` 和 packed artifacts。packed artifacts 只记录 optimizer 状态，derived consumed gradients 只记录诊断反推结果，二者都不能替代三类 raw producer buffer 或 row49779 原始输入。

现有 formal producer 的身份闭环仅在其自身 run 内成立。Rust formal producer 仍绑定 `bb2f2ea82f97e6da0cc1554c393224994fd9ae76/tree e29f1e2893ef3f4ac39243f180511a6187cc1310`，当前目标则是上段记录的后续 HEAD，因此 producer identity gap 仍为 blocked。C++ 和 Rust 的 producer binary、build、RGB 输入、event 与 artifact SHA 仍由 `/private/tmp/ae0102-r7-formal.bb2f2ea-3/attempt/run.json`、`artifact-sha256.txt`、`originals-manifest.json` 和 `producer-consumer-chain.json` 绑定，绑定在同一 formal run 内通过，但不能认证当前 HEAD。

row0 point `60830` 的可验证链路是 `projection-vjp.wgsl` 或 `native-fused-projection.inc.wgsl` 产生 16-float projection ABI，`native-update.wgsl` 读取 quaternion slots 并在旧 quaternion 归一化后做切空间投影、Adam 更新和新 quaternion 归一化，CPU mirror 位于 `native_update.rs::cpu_row`。保全的 formal C++/Rust `S0` SHA 都是 `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`。`S1` SHA 分别为 C++ `b1b6fbacf558cc9afe25e7aee62d476dbdb064654110693549e1dd9d4bfbd396` 和 Rust `0103b0146ae1023a046a0d0a8d4d76c4c9a27b312c5cc9e31522c4183d56e65f`。row 证据的首个 geometry 差异是 `quat.w`，C++ `-0.2954549789428711`、Rust `-0.29572218656539917`，差值 `-0.00026720762252807617`。paired validator 的首个超阈值差异是同一行 `quat.y`，C++ `0.4125659465789795`、Rust `0.41470614075660706`，差值 `0.0021401941776275635`。完整文件首个不同字节位于 offset `20`，该文件偏移不能与 row geometry field index 混写。

本轮保持 CPU/只读范围，没有启动 formal capture、GPU、训练或 publication，也没有写入旧 quarantine。历史 formal 计数仍为 capture `2`、GPU steps `2`、training attempts `2`、retry `0`、publication `0/12`，既有 host-test GPU dispatch 单独记录，不能合并成 GPU=0。Rust exit `1` 后 supervisor exit `101` fail-closed，未生成 `complete-rust.json`，不允许重跑或用邻近 run 补证。现有清单 SHA 仍为 `originals-manifest.json` `674b88bf4392798d687180eb02631262e2ad48b93bf7a478cb25a48c561ead5a`、`evidence.sha256` `b7fbc4adffa93a226b0787290a1bfe1405cc3964a61d1425ddd41421fea18d92`，验证日志 SHA 为 `6a91e8cf4c36340f5e6b5fab78f1139623205068fc599c15db363d6e8bda43c6`。结论仍为 raw originals、complete-rust 和 current-target identity 缺失，formal paired consumption fail-closed。
