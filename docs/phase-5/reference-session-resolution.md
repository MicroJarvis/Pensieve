# S00.4 / S01：会话的分辨率 schedule 准入

本切片复刻固定 `9a24f09927944a795e7ba1bd8243a625bf419479` 中
`TrainerSession::check_config` 对 `resolution_setpoints` 的条件调用与拒绝行为。
它补充[共同 guards](reference-config-admission.md)，不实现 progressive 图像
重采样/epoch 切换，也不关闭 S00.4、S04、S17 或 P5-F02。

## 参考调用与实际观测

[observer](../../tools/native-session-resolution-golden/main.cpp)构造真实
`TrainerSession`，设置配置后调用生产 `check_config()` 并保留 exception 原文。
仅把 log callback 设为空；未加载数据、创建 GPU、复制 parser 或修改参考源码。
[builder](../../tools/native-session-resolution-golden/build.py)在基础 fresh CMake
receipt 准入前后核对完整来源，仅将 production link 中的 `Main.cpp.o` 替换为
新 entry object；实际参数、depfile、日志、binary 与 raw 均留外部。

[91 个小型观测](../../fixtures/oracle/session-resolution-v1.json)中 61 个接受、
30 个拒绝，逐项保存输入 override、原始接受结果与原始错误；`rust_field` 是
adapter 的预期字段标注，区别于参考返回值。`Infinity` / `NaN` 仅在嵌套的原始
override 字符串中，用于直接 guard 探针，不是正常 plan 的非有限数准入承诺。

| 条件 / 分支 | 已观测行为 | Rust 执行前检查 |
|---|---|---|
| progressive 关闭 | 不解析 schedule，不检查 start / full_at | 同样跳过本次会话检查 |
| progressive 开启且 schedule 是空字符串 | 调用 automatic_setpoints | start 至少 2 且为 2 的幂；然后 full_at 在 (0,1] |
| start 的范围 | 2、4、64、128、2^30 接受；负值、0、1、3 拒绝 | 不误用显式 divisor 的 64 上限 |
| full_at 的范围 | 正的极小 f32、0.3、1 接受；负值、0、>1、Infinity、NaN 拒绝 | 保留 first-error 顺序 |
| 非空显式 schedule | 跳过自动 start / full_at 检查 | 不拒绝合法手工 schedule 的 start=3 / full_at=0 控制 |
| step:divisor token | ASCII 十进制有符号整数；step>=0；divisor 1..64；整串消费且检查溢出 | i64 checked parser；拒绝小数、尾缀、hex、缺项、额外冒号 |
| 分隔与排序 | 逗号及 classic ASCII whitespace（含 vertical tab）；先排序 | 同步分隔；允许乱序、前导 +、-0、相同相邻 divisor |
| 排序后条件 | 任意重复 step 拒绝；divisor 只能不变或减小 | 重复/倒退检查；允许晚于 0 的首个显式 step |
| 共同 guard 与 schedule 同时非法 | 共同 guard 先失败 | `use_bvh` 仍先于 schedule |

这里仅验证输入是否能通过 `resolution_setpoints`，没有导出、计算或消费实际
setpoints。尤其，i64 最大 step 在本函数通过，不表示后续 epoch 算术已证明安全。

## 产品入口、兼容与资源

复用 train 的 `validate_reference_training_options`，共同 guard 通过后再检查
分辨率 schedule。新 plan 在 GPU/预算检查前执行；默认 worker 与 opt-in native
owner 继续在 loader/sampler/model 分配前执行同一检查。错误使用 `SP-INP-003`
和稳定字段上下文；不要求错误消息翻译与 C++ exception 逐字相同。

历史 plan 的读取、序列化和 digest 不调用新检查。三个重新计算历史 digest 的
正例保持逐值/摘要可读，但非法 start、full_at、重复 step 在两个执行 owner 中
拒绝。关闭 progressive、显式合法 schedule 和自动默认值仍可通过本次检查进入
设备准入；这不代表这些入口已经实现合法 progressive 的训练消费。

现有 plan 的通用有限数安全检查保留：即使 progressive 关闭，非有限 full_at
仍可能在之后被 plan 拒绝。这是既有 Rust 安全边界；不能把直接参考函数接受
的 NaN 解释为产品配置可用。本次不改变历史读取或这条安全限制。

parser 只分配与 schedule token 数成比例的临时 pair 列表并排序；无 GPU/IO、
模型或图像分配。输入仍受现有配置读取边界约束，没有新增运行时依赖。

本切片不覆盖 `progressive_splat_budget_schedule` 的独立 parser、PLY 文件检查、
日志 warning、实际分辨率/预算执行与恢复。参考默认 `progressive_splat_budget=true`
在本次合法 resolution 配方中使用其自动值；这不是完整 budget 分支覆盖。

## 重放与证据

```sh
python3 -B tools/native-session-resolution-golden/build.py \
  --base '<admitted-fresh-CMake-bundle>' \
  --root '<existing-external-parent>/new observer with spaces'
cargo test -p spirula-train --lib reference_admission
cargo test -p spirula-train --test reference_admission --test s01_strategy_admission --test plan_compatibility
cargo test -p spirula-xtask --test field_ledger
cargo run -p spirula-xtask -- verify
```

正常 Rust 门禁只读提交的 fixture，不执行 C++/Python。更新参考输入后必须重新
观测；不能依据 Rust 返回值重写 reference expected。字段账本同时重新打包，
新增六个本次 guard 的词法读取，当前总计 302 个，仍非完整 consumer 覆盖。

2026-11-07 外部 artifact ID：`session-resolution`。`first observer with spaces`
和 `repeat observer with spaces` 保留两次完整生产链接与 raw；raw 逐字节一致。
已有输出和 workspace 输出拒绝证据及文件保全结果见同目录的 `refusals.json`。

- raw SHA-256：`2b555bdbcf96707b51ec12e9482994fe80f28f18f956b042f40b833d8e270cc0`。
- 提交的 session fixture SHA-256：`28dd445ed836f5fbc49a9464bd88c7fa1839d0aa8d9d0cf3b4d7ab7bd6714f0e`。
- 更新后的 ledger SHA-256：`efdda5cd516510fc8d31d63858ee954c5ebed98d0acf91175d41d07ed425b3aa`。

guard 对照 2/2（共同 63 case + 本次 91 case）；入口/兼容/策略 29/29，账本
9/9 通过。已有输出拒绝后，其 10 个文件 hash 保持不变；workspace 输出未创建。
S00.4/P5-F02 仍开放。

最终 required-GPU `verify` **9/9（355.6 秒）**，292 fixtures / 10 format
checks；docs 75 features / 118 files / 774 links / 26 error codes。首次完整
门禁 workspace test 通过（452.8 秒），随后 clippy 指出分隔字符 closure 的写法，
改为等价字符数组并重打包账本；以上最终门禁是修正后的验收结果。
代码 tip 与 FF 合并对应本切片提交；完整 S00.4 和 P5-F02 保持开放。
