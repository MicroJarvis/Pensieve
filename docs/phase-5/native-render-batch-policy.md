# S04.2：原生 render-floor batch 推导

P5-F02 保持当前。本切片扩展既有 native owner 与 application bridge 的 uniform
profile，消费 `min_renders_per_refine`、`render_quantile`、`refine_every` 和
`max_train_batch_size` 的原生 batch 推导；不切换默认 worker，不关闭 refinement、
DISK/deficit/progressive、完整恢复或 S00。

## 固定参考与验收

Pin `9a24f09927944a795e7ba1bd8243a625bf419479`，
`TrainerCore.cpp:1176–1227` 的私有 `estimate_views_per_point` 与 `:1357–1381`
的 setup batch policy 是事实来源。[离线 observer](../../tools/native-render-batch-golden/README.md)
直接包含完整原版 TU 调用私有函数；batch statements 逐字节截取，只抑制 log。
不是完整 TrainerSession 执行或独立关闭 S00 的证据。

- 基础 B 为 `max(1, int(max(N/max(max_batch_per_epoch,1),1)+.5))`。
- 仅在 render floor >0 时估计视图；原始 seed points 使用
  `stride=max(1,P/20000)`，最多 39,999 个样本，不能擅自改为恰好 20,000 个。
- 只使用 train cameras；c2w 与点先转 f32，OpenGL 朝 −Z。pinhole 采用
  `atan(sqrt((W/2fx)^2+(H/2fy)^2))` 对角圆锥，忽略遮挡和 principal point。
  以可见相机数的第 `min(M-1,max(0,q*M))` 项作分位数，不作插值。
- `need=ceil(floor*N/(max(refine_every,1)*max(views,1)))`。
  **只有 `max_train_batch_size>0` 时**才设置
  `B=max(1,min(max(base,need),cap))`；cap=-1 时保留 base，cap<base 可以缩小 B。
  render floor 关闭时 cap 不参与此规则。允许 B>N，sampler 的实际短批仍按实际图数更新。
- 相同 prepared points/cameras 在 setup 只读估计，不消耗初始化或 sampler RNG。

## 实现与资源边界

train 的 `resolve_native_train_batch_size` 是 owner 与 bridge 共享的查询，避免
application 用旧 base-only 公式低估事件中完整来源 ID 的 retention。
查询本身不替代完整 TrainConfig/plan/相机准入；owner 仍先核对全部有效配置，
在 seed/model/lifecycle/sampler 分配前求解 B，并保留 split=false 的多图拒绝。
其他 lens/warp 路径保留既有明确拒绝。

向量、距离与点积使用 nalgebra。临时 payload 为
`N*sizeof(Camera)+ceil(P/stride)*sizeof(i32)`，当前 64-bit Camera 为 28 B；
checked budget 在 fallible reserve 前检查，实际 Vec capacity 也须等于准入。
相机/点对循环每 256 次检查取消；`select_nth_unstable` 前后检查，内部是至多
39,999 个 i32 的同步段，不承诺固定毫秒延迟。输入不变，scratch 在返回前释放，
不与后续 seed/model/sampler payload 重叠；借用 prepared metadata、allocator、
栈与进程 RSS 不属于此 payload。NaN/不可表示输入、native i32 batch cast 域
溢出在执行前拒绝，不模仿 C++ 未定义转换。

bridge 在 transcript 分配前调用同一查询，来源界限取 `min(B,N)`，再将事件
payload 从 owner budget 扣除。owner 在剩余预算内重新预检，没有新增缓存或
会话状态机；v4 事件字段、历史 plan/checkpoint 字节均不变。

## 验证记录

2026-11-07 / macOS / Apple M5 Max / Metal。两次 fresh-source/observer/binary
采集的全部数组精确相同，9 datasets / 108 policy cases / 93 个逐点 visibility
结果。39,999/40,000/60,001 的交替可见样本证明 stride 边界；23 个 f32 邻点
证明圆锥判断边界。Rust 与原版的离散 views 和 B 全部精确相同。

预算精确/少 1 B、预取消、估计已进行后的确定性取消及新 token 重试、输入不变、
非有限/超 i32 域都有拒绝证明；无时钟竞争测试。真实 owner CPU 跨三 epoch
精确消费原版 B3 schedule，B>N 消费实际短批；render-floor B4 与显式 B4 的
CPU loss/model/moments/ages/visit/score 六步精确相同。GPU 独立重放逐字节比较
暴露既有各向同性分支差异：连完全相同配置的两次 GPU 更新也可不同，保留原始
失败日志，不修改既有数值门槛或声称此切片关闭组合更新门禁；参见
[各向同性更新审计](isotropic-update-evidence.md)。

focused policy **3/3**、owner **2/2**、application **2/2**，train/application
all-target/all-feature clippy 通过。GPU 实际跨三 epoch 提交 6 步，第二视图注入
submit/OOM/timeout/cancel 共 24 次，每次保留模型、moments、年龄和 sampler，
settle 后同批重试；成功/settle GPU current=0，tracked peak **1,056,896 B**。
application 另真实提交 9 步，完整 source IDs 等于原版 B3 schedule，Finished 仅一次；
transcript 少 1 B 在发出任何事件前以 events/AllocationFailed 拒绝。

39,999 points / 129 cameras 的压力查询 payload bound **163,608 B**，debug
单次约 **1.306 s**；这是 metadata 查询样本，不是完整训练 wall time 或 RSS。
代码 tip 为本切片提交，采用验证后 fast-forward 合并；保持历史 reader 和分支边界。

首轮完整门禁的训练/算子测试通过，但旧 `p4_f06_review` 固定查找 worktree
`target/debug`，与本轮共享 `CARGO_TARGET_DIR` 不一致，两个打包测试找不到已构建
binary 而失败。只补任务临时 target 链接，不改测试或产品代码，随后重跑完整门禁；
链接在提交前移除。最终 required-GPU `cargo run -p spirula-xtask -- verify` **8/8 通过（216.4 秒）**，
workspace tests **214.5 秒**；112 fixtures / 8 formats；75 features / 111 docs /
720 links / 26 error codes。补链后 focused package **2/2**，完整复跑无失败。

```sh
CARGO_TARGET_DIR=<shared-target> SPIRULA_FIXTURES=<worktree>/fixtures \
SPIRULA_REFERENCE_REPO=<clean-pinned-checkout> SPIRULA_REQUIRE_RENDER_GPU=1 \
cargo run -p spirula-xtask -- verify
```

外置归档 `2026-11-07/native-render-batch-20261107T010810`，manifest SHA-256
`58c5b0597822aa8fc607e56c5f521c168960c2e7aaef187fe01e7ecddd90e2b1`；3,717 files / 170,832,284 B，
逐项长度/SHA-256 校验通过。候选源码与完整门禁一致；归档中的文档快照先于
本段归档指针补记。
