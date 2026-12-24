# S05/S08：原生 normalized view radius

P5-F02 保持当前。本切片提供原生模型 CPU/GPU forward 的真实半径统计，作为
SAM、screen 正则和后续 refinement 的输入；不关闭完整 S05/S08，也不宣称
生产 optimizer、常驻训练或最终 PSNR/耗时/UI 已通过。

## 参考语义与入口

固定参考 `9a24f09927944a795e7ba1bd8243a625bf419479`：
`src/shaders/projection_utils.slang::view_radius_3dgs` 使用
`e = sqrt(2*log(max(255*sigmoid(logit),1)))`，
`r = exp(max(log_scale))*e`，`d = length(mean-camera_position)`，输出
`r / (max(d,r)+sqrt(max(d*d-r*r,0)))`。这是无量纲世界空间支撑球相对距离，
范围 `[0,1]`；不能以屏幕像素 footprint 代替。相机在支撑球内且 projection
有效时为 1；改变焦距不直接改变公式，但可能改变可见性。

`primitive_3dgs.slang` 在投影/协方差/opacity/image cull 后计算半径；Vulkan
`backend/vulkan/shaders/projection_fwd.slang` 的 epilogue 将 AABB 裁到
`[0,width-1] × [0,height-1]`，两边长度均大于 `1e-3` 后才 atomic max 写入。
`EngineTrainStep.cpp` 仅在第一相机前清空 grads/radii，后续视角累积最大值。
`optim_geometry.slang` 的 SAM 使用 `radii[gid]*.6`，screen hinge 也消费它。
原生 cutoff 为 `1/255`；Rust 历史请求默认仍为 `1e-4`，参考对照显式指定
`1/255`，不冒称历史默认与参考相同。

## 实现、布局和所有权

- `ProjectedTileSplat.normalized_radius` 保存 CPU f64 / GPU f32 原始投影统计，
  CPU 使用 nalgebra 距离，WGSL 独立计算；没有 host 数值填充 GPU 输出。
- `TileBins` 内部 contract v3。projection-tiles shader v4/layout2 沿用 v2 引入的
  17 字输出，第 16 字为 status，第 17 字为 radius。普通入口输入 splat 为
  16 字 / 64 B，常驻入口按模型步幅读取。非有限或越界统计明确失败。
- 原生模型的主机快照和常驻帧显式使用 `ProjectionPolicy::NativeTraining`。
  按 Vulkan `run_packed_mask` 在分配瓦片前剔除裁剪后宽或高不超过 `1e-3` 的行。
  CPU 返回 `None`，WGSL 保留清零的投影记录。通用 `RenderRequest` 默认使用
  `Conservative`，保留图像边缘半像素覆盖，裁剪退化只令统计半径为零。
  两种策略都以原 AABB 计算保留行的瓦片。策略独立于 cutoff、半径和瓦片掩码。
  [Truck 首帧离线回归](ae0102-clipped-projection.md)记录了影响和验证范围。
- `NativeForwardState::normalized_radii()` 返回无分配、full-capacity/full-source
  顺序的借用 iterator，culled/inactive 为 0。caller 若收集或跨相机 max，须拥有
  并预先预算该数组。forward 不擅自清空或覆盖 caller 的旧统计。
- 没有新增 session/worker/GPU 常驻 owner，没有修改模型值、历史 TrainPlan 或
  checkpoint payload；现有 SHA 身份、取消、失败/timeout/retry 路径保持。

## 预算和验收

host projected record 从 104 B 增到 112 B（Option 从 112 B 增到 120 B），既有
`256*N+32*P+4096` projection payload 上界仍覆盖 projected/word readback/count
同时存活；retained bounds 按 `size_of` 自动纳入。GPU projection/scan/readback
上界从 `320*N+256+32*(steps+1)` 增到 `340*N+256+32*(steps+1)`；emission 为
`68*N+16*P+32`。单 buffer query 纳入 `68*N`；输入实际仍为 `64*N+128`。
这是 tracked buffer/staging 及 owned host payload，不是设备 VRAM/RSS。

[原始 API observer](../../tools/native-projection-golden/README.md)产生
[14-source/2-camera fixture](../../fixtures/render/native-view-radius.json)：
一次多相机/prior-max 和两次零初值单相机 launch。包含 scaled/signed WXYZ、
behind/offscreen、低 opacity、tiny/anisotropic、inside support、near-cutoff、
clipped-AABB 退化及 prior-preservation。radius 模式不执行 backward，序列化中
未定义 screen row 的零仅是 offline mask canonicalization。工具不实现半径公式。
样本绑定完整 1,837-file source archive、observer/driver/helper、编译/库/实际
runtime SPIR-V/Metal 身份。旧归一化 observer 随工具变更重新采集，既有 forward/
gradient 张量必须保持；[原始修正记录](projection-normalization.md)保留历史证据。

2026-11-02，Apple M5 Max / Metal：原生半径与归一化 API 回归 **2/2**，比较每
相机 CPU/GPU、full capacity 16 中的 2 个 inactive、累积 max 和 prior；半径
门限 `3e-6+3e-6*abs(reference)`。该样本 tracked GPU peak `209,600 B`，不超过
`226,816 B`；每次返回后 tracked current 为零。既有 native render **6/6**、
原始 projection **3/3**、tiles **8/8** 和 render-bounds **3/3** 通过，包含
资源拒绝、取消、submit/OOM、timeout/reap/retry 和身份检查。134 参数 CPU FD
最大误差 `8.801889e-6`，GPU forward FD `1.0103414e-5`；GPU VJP vs CPU
`6.3329935e-8`。33-source pressure GPU peak `401,696 <= 405,760 B`，释放归零。
800×600 / 487,500 pairs 的 projection peak `7,804,452 B`，等于其 accounted bound；
原有误差和压力门限未放宽。这些是 debug 阶段验证，不是正式训练性能基准。

完整命令 `SPIRULA_REFERENCE_REPO=<pinned checkout> SPIRULA_REQUIRE_RENDER_GPU=1
cargo run -p spirula-xtask -- verify` 同机 **8/8 通过，230.5 秒**，workspace test
**206.3 秒**；fixtures **84 files / 8 formats**，docs **75 features / 81 files /
480 links / 26 errors**，policy、reference baseline、fmt/check/test/clippy/diff
通过。此门禁属于独立 radius 分支，不包含仍失败的未合并 optimizer 候选。

下一步把此 iterator 的统计接到同 owner 的 native update，并复核 SAM/screen
轨迹；另一个 optimizer 候选的 CPU bias-correction 中间步失败保持开放。
生产 schedule/loss、量化、常驻生命周期、refinement、eval/resume 和三场景正式
PSNR/耗时/UI 目标继续按原计划执行。

本地不可覆盖证据 ID：`2026-11-02/native-view-radius-20261102T070651`；manifest 的 1181 文件 /
539,117,064 B 已逐项复核长度/哈希，包含原始 source archive、实际 backend/
MoltenVK 库、runtime shader、原生样本、候选源码与完整门禁日志。manifest SHA-256：

```text
fcf538b89a47d142f17404cf501e54585cf373589f303b4228c90483ac222500
```

源码快照早于本指针，无递归自引用；归档不包含或接受另一个 optimizer 候选。
