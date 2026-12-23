# AE0102 R7 scale-order follow-up

状态为离线定位完成，正式 paired-step 仍保持阻断。本文记录固定历史基线、CPU/WGSL 消费语义、真实 row/point 映射和可验证的正式原件边界。正式 quarantine 原件保持原路径、原 producer 和原名称，本文没有改写或重新标记。

## 记录边界与身份

本文引用的固定历史基线是 commit
`8dbe085f4459369422c086fc1f4f5e8a68ca4755`、tree
`8091c01ad2454cec94b0ac505c0ad952b7d0a752`。该值只表示文档审阅时采用的历史基线，不表示当前 HEAD，也不表示目标 worktree 的提交状态。

review checkout 与目标 worktree 是两个独立对象。每次复核都必须在实际目标 worktree 执行下列命令，并把结果写入外部回执。本文不把命令结果预先写死。

```sh
git -C "$TARGET_WORKTREE" show -s --format="%H %T" HEAD
git -C "$REVIEW_CHECKOUT" show -s --format="%H %T" HEAD
git -C "$TARGET_WORKTREE" status --short --branch
```

formal Rust producer 仍绑定 commit
`bb2f2ea82f97e6da0cc1554c393224994fd9ae76`、tree
`e29f1e2893ef3f4ac39243f180511a6187cc1310`。formal C++ producer 仍绑定 commit
`1f7d670d517afd8f2fff8cf4c35ca98af21b5d9a`、tree
`e9c21062730752b832ee7434a0c8a36f4583ecf4`。这些值来自 formal run 原件，不能替代目标 worktree 的现场身份核对。

历史清单生成时的 target 快照为 commit
`0f5bde726a838704be3429962653de0edb6f69e2`、tree
`ba40a441c83d9388ab1d8821dafdea1d940125e7`。该 commit 和 tree 已在当前 Git 对象库中用
`git show -s --format="%H %T %P" <target-commit>` 只读复核，formal Rust producer 是它的祖先，距离为 2 个 commit。清单同时记录
`source_matches_current_target=false` 和
`blocked-formal-producer-identity-gap`，因此可以证明 target 对象存在并能计算祖先关系，仍不能形成 producer 与 target 的同版 identity closure。

## 当前修复语义

CPU `cpu_row` 在 scale Adam 之前保存 `old_s`，之后以该快照计算 densification score、scale-agnostic mean numerator 和 mean moments。WGSL `update_parameters` 在 `s0` 处保存同一快照，随后执行 scale Adam，仍以 `s0` 计算 score 与 `vnum`。两端 quaternion 都先归一化旧四元数，再投影切空间梯度，更新 Adam moments，归一化新四元数。

对应源码位置如下

- `crates/spirula-train/src/native_update.rs` 的 `cpu_row`
- `crates/spirula-train/shaders/native-update.wgsl` 的 `update_parameters`
- `crates/spirula-render/shaders/projection-vjp.wgsl` 的 16-float projection gradient ABI
- `crates/spirula-train/src/native_model_owner_step.rs` 的 staged GPU backward 路径
- 新增 CPU-only 回归 `native_shader_keeps_scale_and_quaternion_snapshots_before_updates`

历史 `fixtures/train-optim/native-fp32*.json` 来自旧 native optimizer oracle，仍记录 post-scale score 和 SAM mean 期望。当前 profile 使用 pre-scale 语义，因此旧回放中的 7/15 失败属于 profile 断言失配。历史 fixture 没有被改写，不能作为当前 Rust paired-step 通过证据。

## 正式 quarantine 原件

根目录为
`/private/tmp/ae0102-r7-formal.bb2f2ea-3`。

formal C++ capture 1 次，exit 0，生成 `complete-cpp.json`。formal Rust capture 1 次，exit 1，生成六件 Rust 原件，没有 `complete-rust.json`。supervisor exit 101 后 fail-closed 停止，publication 保持 `0/12`。

两端实际输入是 `000240.jpg`，RGB SHA 为
`a4eb882d89790cc1a7345c4149162f3e1d4a46cfa13e3144ed3712c2ddaf9748`。

formal 原件 SHA 如下

- C++ `S0`  `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`
- C++ `S1`  `b1b6fbacf558cc9afe25e7aee62d476dbdb064654110693549e1dd9d4bfbd396`
- C++ `delta`  `e453cea37b277fb600e6c20213cef32a2c9e9d5f9bf3d9d6636073b47c5edaed`
- C++ `optimizer`  `294f9743fc8a9fe4efd4f5cd1194bd95f5dafa28f65abaae6665256d0ed262b0`
- C++ `loss`  `fd1c22f64890572d302a1d28117ba2a8a79d1ed2664e0cccc6456cea6fe4c0bc`
- C++ `event`  `28a98858ac5770a55c722999ce0eb678637e71c57c075685ae6c847ac962f3f0`
- Rust `S0`  `d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`
- Rust `S1`  `0103b0146ae1023a046a0d0a8d4d76c4c9a27b312c5cc9e31522c4183d56e65f`
- Rust `delta`  `f3ce72bd87641635a68add2939b0081707641517e75422631890f0cbf35db745`
- Rust `optimizer`  `0ae257d7be1bc3cd10aad257abdca0af93c9dcbecbd38f5c583f5c50d230d237`
- Rust `loss`  `e681b3da16dcd382bf7c1d5baf93b9225171d18fe78af04a9d38ed8b68e8a816`
- Rust `event`  `9a6b772abd8076fbb58cdbe1a4ab4f3e02fa20ef0e976c8fd549e98411741494`

formal producer binary SHA 为 C++ `9a12838215edbdcdbc63695a7870adfad25960b338c4aead45df0d66094d627b` 和 Rust
`507839e5d9a1ec379c53a6b595a72a699166ecfa972b34323dce680a35b31be5`。源码链文件记录的关键 SHA 如下

- `projection-vjp.wgsl`
  `b04f4f9bc8414cfe791991ec06a24b0d3568250581f216ef599d231267d4f002`
- `projection-vjp-math.inc.wgsl`
  `7b2a0065751dece7669ef4dd5abcf95a523a77bfc6e5b21ef19d9c7d16cb5400`
- `native-update.wgsl`
  `908271381ae9ec61e0b2eb48f9a61197000a56e3d1be1e7a05c383a461e0b426`
- `native-fused-projection.inc.wgsl`
  `d53496ee3867c93b91ab10e38d17e5780d5199eca7c71182a02002c5c784aa58`

## row 与 point 映射

状态和 optimizer 文件按原始 point 文件顺序写入。每个状态行是
`u64 point_id + 59 个 little-endian f32`，状态行宽 244 字节。optimizer 行宽 952 字节。索引证据显示

| zero-based row | point id | state offset | optimizer offset |
| --- | --- | ---: | ---: |
| 0 | 60830 | 0 | 0 |
| 49779 | 87597 | 12146076 | 47389608 |
| 38526 | 49779 | 9400344 | 36676752 |

因此真实的 row 49779 是 point 87597。历史诊断文件 `row49779.json` 按 point 49779 查找，实际对应 row 38526，不能把文件名当作行号。旧 JSON 和 derived 文件均保持原样。新探针按源行读取 point ID。

## 首差与 quaternion 消费链

两端 S0 相同，SHA 为
`d1bab2d456ce79fc260fc8604025e033026efbb95258c71a8a60f56a65f49039`。真实 row 0 是 point 60830。Rust S1 的首个原始字节差异位于该行的 `quat.w`，C++ 为
`-0.2954549789428711`，Rust 为
`-0.29572218656539917`，差值为
`-0.00026720762252807617`。paired validator 的首个超阈值差异是同一行 `quat.y`，C++ 为
`0.4125659465789795`，Rust 为
`0.41470614075660706`，差值为
`0.0021401941776275635`，阈值为
`0.00042256594657897955`。完整文件首个不同字节位于 offset 20，该文件偏移不能与 row geometry field index 混写。

## 71e3d82 正式首步后的离线修复

`/private/tmp/ae0102-formal-71e3d82-20261223` 的当前首差仍位于 row 0、point 60830、quaternion field 3。冻结 C++ producer 在 `FusedGeometryOptim.cu` 使用普通的
`v_quat -= dot(quat, v_quat) * quat` 投影。Rust 的 WGSL 和 CPU mirror 已恢复同一普通乘减后相减语义，shader snapshot 断言也绑定该文本。该修复只依据已保存的 producer 行为和离线测试，不宣称新的正式 paired-step 通过。

正式证据中的 `release-artifact-summary.sha256` 曾保存旧的 `formal-audit.sha256` 与校验日志摘要，且 formal 目录缺少独立 `entry.status` 和 `resource.status`。`tools/ae0102/record-audit-receipts.sh` 在独立输出目录复核当前 audit 后生成这两类状态回执、显式记录当前 audit SHA 的 JSON summary 以及新的 checksum summary。回执生成器不写入 formal 目录，存在于首步 work 目录时，entry、resource 和 summary 的 SHA 会绑定进 `attempt/run.json` 与每端 event。

默认 staged 路径在 `gpu_projection_vjp.rs` 读回每行 16 个字，其中 4–7 为四元数梯度，11 为 logit 梯度。`seed_pose_gradients` 按源行写入，`apply_color_gradients_range` 把方向梯度加到 mean 并写入 DC 和 SH。`pack_rows` 将四元数和 logit 梯度分别放到 `dim+3..=dim+6` 和 `dim+10`。`native-update.wgsl` 依次归一化旧四元数、投影切空间梯度、更新 Adam 并归一化新四元数。resident 路径中的 `load_device_gradients` 与融合投影不属于这条 staged 路径。C++ fused projection 用 `v_splat_world.opacity != 0.0f` 判定 rendered。历史批次缺少这些中间值，无法从源码单独确定首差成因。

## row 49779 观察

真实 row 49779 是 point 87597。C++ delta 的 mean、scale 和 logit 为零，quaternion 仅有浮点残差
`[-9.313225746154785e-10, 2.9802322387695312e-8, -5.9604644775390625e-8, 0]`。Rust delta 为 mean
`39836.15234375, -55740.41796875, -47769.9609375`，quaternion
`-0.000572829507291317, 0.0009937584400177002, 0.00019347667694091797, -0.001663893461227417`，三项 scale 均为
`0.019999980926513672`，logit 为
`0.02500009536743164`。Rust S1 mean 为
`39833.28515625, -55739.24609375, -47769.578125`，scale 为
`-3.5048279762268066`。这说明两端 retained state 的消费结果不同，但不能仅凭 retained state 唯一归因到 projection producer、color direction、active mask 或 readback。

如果讨论 point 49779，必须使用 row 38526 的原件。该行两端都有独立变化，不能替代真实 row 49779，也不能作为 producer raw input。

## 新批次的 Rust 原始输入导出

`build-host.sh` 为探针启用 `staged-observation`。`capture.rs` 只在默认 worker 的一次 `execute_step` 作用域内安装同步观察器。普通构建和 CPU 接口检查均不安装。以下八件侧文件均在 `attempt/rust/` 下独占创建，文件名前加 `rust.`，布局为小端序，每个字 4 字节。

| 文件后缀 | 来源与布局 |
| --- | --- |
| `projection-input`、`projection-gradient-original` | 32 字相机头和每行 32 字模型及光栅伴随量。输出是解码前的每行 16 字原始读回。 |
| `color-input`、`color-gradient-original` | 按实际块顺序串接上传前的 12+k 字输入和合并前的 9+k 字输出。k 为该块的系数列数，全裁剪块可以为 0。 |
| `update-input` | 32 字 uniform 和每行 240 字更新前输入，包含 59 列参数、梯度、一阶矩、二阶矩及半径、步龄、访问计数、分数。 |
| `rendered-words`、`active-row-bitmap-original` | 更新着色器在写 visits 前将实际 rendered 判定写入同次输出尾部，每行 u32，位 1 标识已写入，位 0 保存判定。按源行将位 0 压成低位在先的位图，末字节高位补零。 |
| `row49779-producer-input` | 两个 u64 保存行号及实际 point ID，后接投影头和行、颜色输入行、更新头和行。第 4 个块内的行偏移为 627。 |

`rust.raw.json` 绑定布局、分块、流式 SHA-256、编译时源提交及 tree、入口、构建、run、claim、计划、输入映射和首帧。CPU 门禁及封存校验都从固定哈希的 COLMAP 文件读取源行顺序，逐行对照 CPU 初态。校验器还逐行核对投影与颜色的实际合并、活动位与上传输入，逐字节比对选中行。探针核对封存的清单哈希与内存中计算的值。只有正常零退出且 supervisor 独立复验通过才生成 `complete-rust.json`。

CPU 合成样例验证格式及拒绝行为。真实设备的输出尾部、资源峰值、两端首步与容差仍待同版独立复核和另行授权。此改动不补写历史批次。

## 历史采集路径与缺失原件

历史 bb2f2ea 批次保留了 state、optimizer、packed、loss 和 event，缺少原始梯度、活动位图与 row 49779 的 producer 输入。

只读检索范围包括

- `/private/tmp/ae0102-r7-formal.bb2f2ea-3`
- `/private/tmp/ae0102-scale-order-check`
- `/private/tmp/ae0102-r7-scale-order-followup-20261222`
- `/private/tmp/ae0102-gradient-evidence-20261222`
- `/Users/tfjiang/Projects/ae0102-r7/originals/r7`
- `/Users/tfjiang/Projects/rust-spirula/.worktrees/c16-01-candidate/artifacts/c16-01/truck`

按文件名和内容检索没有发现同版可追溯的 projection-gradient raw、color-gradient raw、active-row bitmap raw、row49779 producer raw input 或 `complete-rust.json`。formal 目录只有 `attempt/complete-cpp.json`。现有 `cpp.packed0/1` 和 `rust.packed0/1` 记录了量化矩、SH 值及边界，derived consumed gradient 只表示诊断反推结果，均不能替代 raw producer input。缺失项从未保存的结论保持 fail-closed，不能伪造、回填或使用邻近 run。

历史缺件无法通过离线导出补齐。后续如获授权，必须在新的空目录使用同一版本的正式构建与真实输入，独立核验两端退出状态、原件哈希与完成链。

## fail-closed 和运行计数

历史 formal C++ capture 1 次，GPU formal step 1 次，训练首步完成 1 次，exit 0。formal Rust capture 1 次，GPU formal step 1 次，训练首步到达 `StepCommitted` 后 paired validator 失败，exit 1。formal capture 总数 2，GPU formal steps 2，training attempts 2，retry 0，长训 0，publication `0/12`。

已有复核报告单独披露过 host-test GPU dispatch。该 dispatch 与历史 formal GPU steps 分开记录，不能概括为 GPU=0，也不能计入正式 capture、训练或 publication。新探针开发期间仅进行离线编译和 CPU 验证，未新增 GPU dispatch、capture、训练或 publication。

formal quarantine 没有 literal sentinel 文件。未改写、未重跑和旧 quarantine 隔离由既有 artifact、status、review hash、entry log、counts 和 supervisor fail-closed 状态共同支持。不能把不存在的 sentinel 写成直接证明。

## 历史离线验证和证据清单

下列记录属于历史版本。新探针的编译和定向测试结果见同版外部回执。

- `cargo fmt --all -- --check` 通过
- `git diff --check` 通过
- `cargo test -p spirula-train --lib --no-default-features native_update::tests::scale_agnostic_mean_uses_pre_update_scale_snapshot` 通过
- `cargo test -p spirula-train --lib --no-default-features native_update::tests::native_shader_keeps_scale_and_quaternion_snapshots_before_updates` 通过
- `cargo test -p spirula-train --test native_optimizer_oracle --no-default-features` 通过 3/3
- 根目录执行 `sha256sum -c /private/tmp/ae0102-r7-scale-order-followup-20261222/release-artifacts.sha256` 通过 2/2

`evidence.sha256` 的条目是证据目录内的 basename。进入
`/private/tmp/ae0102-gradient-evidence-20261222` 后执行
`sha256sum -c evidence.sha256` 通过 9/9。直接从仓库根目录执行同一清单会因这些 basename 不在根目录而失败，不能把该失败写成证据文件损坏。`release-artifacts.sha256` 使用仓库相对路径，因此从仓库根目录执行其 `sha256sum -c` 通过 2/2。

release artifact 清单文件 SHA 为
`f4932e7be511b14d59d06b150c7b03b6b07f2c58c5ba4f8de4b90a72a244f70c`，独立校验日志 SHA 为
`9722a66820e896f93c4f72cd62509288910ff053ce1b52e7feab4d81e52aa18e`。

证据目录为 `/private/tmp/ae0102-gradient-evidence-20261222`。关键清单 SHA 如下

- `originals-manifest.json`
  `674b88bf4392798d687180eb02631262e2ad48b93bf7a478cb25a48c561ead5a`
- `evidence.sha256`
  `b7fbc4adffa93a226b0787290a1bfe1405cc3964a61d1425ddd41421fea18d92`
- `evidence.verify.log`
  `6a91e8cf4c36340f5e6b5fab78f1139623205068fc599c15db363d6e8bda43c6`
- `producer-consumer-chain.json`
  `b1bc24533d723f22b2b285c306aaf370a003f3c4774daeca12535e55b82c4af0`
- `row0-point60830.json`
  `bf1bf126f2bfcea5c98be4a662d4d2a048b4d2e5cd7fdc03423769d8ded131a3`
- `row49779.json`
  `518f5aba856d14e02684883f387904befdd980bb01c06f3c04b1c7f674588191`
- `cpu-validation.log`
  `313fa57044ea6ca67dde77605a74651059de64a219af9e73d5f4e9b6b7c2de34`

formal 证据清单文件 SHA 如下

- `cpu.sha256`
  `28cbe6dd02b45546e8702e290948b67620bee2a6bce31487bd363fd07f99e099`
- `entry.status`
  `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`
- `entry-results.log`
  `0735eacbe8365a24baedfe07be589fa078b5c6c1d73e1a96c3b4e70e69776080`
- `counts.txt`
  `bb9c8c51a66a98743584b5e1da5cdf254fa668cf7552b670105c9aa572a190de`
- `build/build.sha256`
  `b24e50a61f4f2b25f386f8d9a0dca68aa2365984e739896079d30fc87ed2d2f7`
- `review.sha256`
  `dfedd66371577e5fdb203d5d2ae96acb14c06dcfb48f0749c85f19477fd45e9d`
- `artifact-sha256.txt`
  `90781f6fb169ea29a2221a697e06120c477b8a00b7ff1004e86049991937131c`

## 结论

Rust 新探针已具备上述导出与消费检查。历史批次的三类原始缓冲、row 49779 的 producer 输入和 Rust 完成回执仍缺失。历史 producer 不能认证后续提交。

formal paired consumption 保持 fail-closed。本文没有启动正式流程、GPU、训练、重试或 publication，没有改写旧 quarantine，也没有写入目标 worktree 以外的正式原件。提交后的真实 commit、tree、local、origin、`git ls-remote` 和工作树状态只在外部回执报告。
