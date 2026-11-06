# S00.4 / S01：参考训练入口的共同拒绝分支

本切片只关闭固定 `9a24f09927944a795e7ba1bd8243a625bf419479` 的
`TrainerCore.cpp::train_config_unsupported` 在 `SS_BACKEND_VULKAN` 构建中的
共同 guards。它不把现有 TrainPlan 的 251 个兼容字段标签当作执行账本，也不关闭
S00.4 的完整字段→实际 consumer/调用条件映射。

## 原版观测与调用链

[observer](../../tools/native-config-admission-golden/main.cpp)只构造配置并调用
生产 `spirula::train_config_unsupported`；academic 观测还调用生产
`train_apply_preset` / `train_resolve_macros`。没有在 C++ adapter 复制拒绝公式。
离线 builder 在既有 fresh CMake receipt 准入前后，使用同一实际编译参数和完整
production link，仅把 `Main.cpp.o` 换为 observer entry object。原 source/build/
CLI/step observer 保持只读，保留新 observer source/object/binary、depfile、实际
compile/link argv、raw 和证据。新增目录是独占 build/evidence 树，不是 S00.2 的
已发布 host capture，也不扩展其 receipt profile。

[提交的小型观测](../../fixtures/oracle/config-admission-v1.json)保存 63 个 case
的 input override、preset、原始接受结果和原始错误字符串；`rust_field` 是 adapter
的预期 Rust 字段标注，区别于参考返回值。unknown-string 直接调用 pure guard
的探针与经过 closed-choice codec 的 plan 准入分别测试。

## 分支账本：仅本函数的作用域

下表保持原版 first-return 顺序。后续 guards 只在之前全部通过时执行。

| 分支 | 字段与触发条件 | 观测证据 | Rust consumer |
|---|---|---|---|
| G01 | `use_bvh=true` | on/off、与 camera 同时开启 | common guard → plan / worker / native owner |
| G02 | `use_camera_optimizer=true` | on/off、与 deblur 同时开启 | 同上 |
| G03 | `deblur_training_images=true` | on/off | 同上 |
| G04 | 任意非空 `optimizer_offload` | empty、sh/all、cpu/gpu/空格 | 同上 |
| G05 | `cache_images=gpu` | cpu/disk/gpu | 同上 |
| G06 | `train_frame!=points` | points/cameras/empty | 同上 |
| G07 | primitive 不为 3dgs/mip/3dgut | 三个正例和 2dgs 反例 | 同上；plan 另有限定 3dgs |
| G08 | quantization 不为 0/1 | -1/0/1/2 | 同上；native owner 另限 FP32 |
| G09 | `sb_lobes` 小于 0 或大于 8 | -1/0/1/8/9 | 同上，范围复用 core ColorBasis |
| G10 | 非 opacity dead criterion 且 revised 关闭 | 两种 revised 状态 × opacity/either/visibility，首错组合 | 同上 |
| G11 | learned 开启且 revised 关闭、map=none、world-grad 非零、score power 非正或 NaN、map power 非正或 NaN | 每个条件独立改变，learned=false 对照；zero/negative/NaN | 同上 |

非 Vulkan 编译的 `sb_lobes>0` 拒绝是另一个编译分支，本 profile 未观测；不能用
本表宣称已完成其它 backend 或任意组合的能力审计。合法 learned-score 组合通过
common guard，只表示参考本函数没有拒绝；未完成的 Rust learned/refinement
consumer 仍须由所属切片明确准入和实现。

## 产品入口与兼容性

Rust owner 为 train 的 `reference_admission.rs`。新 plan 在预算/GPU 准入前先
运行 common guard，默认 `TrainingWorker::new*` 在 loader/sampler 分配前检查
签名配置，native owner 在模型初始化前检查实际有效配置，再做既有完整 plan
同值校验。错误含稳定字段上下文；范围为 `SP-INP-003`，不支持的选项/组合为
`SP-INP-004`。这些检查不申请 GPU 或模型 buffer。

旧 plan/checkpoint 的读取仍沿用原 schema/digest 校验，不追加新的运行要求。
自洽历史 plan 中的 `use_bvh=true` 保持可读和原摘要；重新准入、启动默认 worker
或 native owner 均拒绝执行，修复后可用有效配置重新准入。正常默认配置不变。

`academic-baseline` 可展开，但其默认 `use_revised_densification=false` 与继承的
`dead_criterion=either` 触发 G10；原版已实测拒绝。显式
`dead_criterion=opacity` 后原版通过本函数，Rust plan 也通过，并保留
`max_screen_size=Infinity`、LR horizon 和其它 preset 值。这不是替用户自动修复
预设，也不声称完整 academic 训练已经实现。既有 offload 检查与 closed-choice
codec 合起来本来已拒绝全部非空模式；本切片将其统一到参考的 first-error 顺序。

## 复现与验证

```sh
python3 -B tools/native-config-admission-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<existing-external-parent>/new observer with spaces'
cargo test -p spirula-train --lib reference_admission
cargo test -p spirula-train --test reference_admission --test s01_strategy_admission --test plan_compatibility
cargo run -p spirula-xtask -- verify
```

正常 Rust verify 只读已提交 fixture，不运行 Python/C++。生成的便携 fixture 只
记录 hash/profile；机器专属绝对 argv 和原始构建文件保留在外部证据目录。
完整字段账本、其它校验入口、生产张量、会话随机流和 replay 仍开放，P5-F02
保持当前。

### 2026-11-07 原始证据

外部 artifact ID：`config-admission-20261107T033000`。两个完整的 63-case capture
来自 `preset observer with spaces` / `reviewed observer with spaces`；raw 逐字节
一致，32 接受 / 31 拒绝。各目录保留 compile/link 日志、depfile、binary、raw、
fixture 及 `evidence.json`。已有输出目录拒绝且其 10 个文件 hash 未变，workspace
输出路径拒绝。失败的早期 builder 探针保留在同一 artifact，未用于最终 fixture。

- 基础 fresh build receipt SHA-256：`c067cf9e3ee01b78c35a5831478fc17b11971be4c585a7f4c1ee5b63bf56d161`。
- 最终便携 fixture SHA-256：`3c878d69a818b23ef70925e99500b1186c5f79d0b6beb3cf56911fa429b1390b`。
- 两次 raw SHA-256：`b07191c82e35892f97ae857bda34238d88c76c4cd5869a36f20a26fea6ced9e4`。

最终 required-GPU `verify` **9/9（452.4 秒）**，288 fixtures / 9 format checks；
包含逐例原版 guard 对照、两个历史/执行入口回归、15 个 strategy 测试和 10 个
历史 plan 兼容测试。首次广泛 train 回归在旧 academic 成功断言失败，补充原版
默认拒绝/显式 opacity 修复观测后更新断言；未放宽数值或错误门禁。
