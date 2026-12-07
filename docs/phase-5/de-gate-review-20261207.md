# D/E 评估与门禁审查（2026-12-07）

## 结论

当前代码和文档保持 P5-F02 为唯一 当前。P5-F04 仍为 未开始，P5-F07 仍为 未开始，C-TRN-05 仍为 进行中。本次没有发现应在 P5-F02 范围内修补的确定性回归。现有固定留出帧入口和 common eval 测试证明了隔离与失败语义，不能关闭正式评估或端到端质量/耗时门禁。

## 可复现检查

- cargo test -p spirula-application --lib endpoint_eval_tests -- --nocapture：7/7 通过。覆盖两帧 held-out common eval、同一已提交模型的独立 PSNR 复算、train-only/越界索引拒绝、取消、GPU submit/OOM/timeout settle、同长度文件篡改后的完整性拒绝。
- cargo run -p spirula-xtask -- verify：9 checks passed in 282.1 s。fixtures、docs、policy、fmt、check、workspace tests、clippy 和 diff 全部通过。
- 代码核对路径：crates/spirula-application/src/native_owner_bridge.rs:636-856（训练只使用 split.train，common eval 在最后一次 committed step 后读取 split.eval），crates/spirula-application/src/native_train_artifacts.rs:227-277（逐图 metrics 发布），crates/spirula-application/src/native_endpoint_eval_tests.rs（隔离/来源/失败回归）。

## 阻塞缺口

1. **正式评估仍未落地。** docs/project-plan.md:288 要求按 ID 固定 eval、参考颜色校正、只读快照、来源 step，以及 GPU/host/IO 分开测量。当前 NativeTrainArtifacts 只发布 l1/psnr/ssim、training_elapsed_ms 和 eval_elapsed_ms（native_train_artifacts.rs:21-29,42-65）。没有 cc_* 颜色校正指标、独立的阶段计时字段或可复算的正式端点/快照账本。受限路径明确拒绝 appearance、辅助输入和其他颜色/codec 分支，见 docs/phase-5/native-endpoint-eval.md 的验证与限制。
2. **PSNR 只有算术 seam 证据。** NativeEvalMetrics 的 f32 返回和逐图等权平均已有原始 C++ 数值 fixture，但没有同一模型/同一 eval split 的 C++ TrainerCore::evaluate 与 Rust 完整渲染配对。当前结果不能作为最终质量门禁，也不能用固定单帧诊断替代多帧正式 eval。
3. **阶段资源证据不完整。** bridge 只记录步骤 elapsed 和 GPU transfer/pipeline counters。held-out 事件和 metrics.json 没有 host peak、GPU peak/VRAM、render、metric、IO 分项。NativeRenderBounds 是预算上界，不是三场景运行的实际峰值记录。
4. **三场景验收没有证据。** 当前没有 Truck、bicycle、room 各至少三次同 seed 配对的正式 metrics、阶段耗时、资源峰值和 wall-clock 汇总。P5-F07 的状态和验收描述（docs/project-plan.md:291）因此必须保持未开始。缺少设备不是放宽条件的理由。

## 合并顺序

优先合并负责 **P5-F04** 的工作，先完成正式多帧评估、颜色口径和 host/GPU/IO telemetry，再由 **P5-F07** 接入默认及可选组合、三场景三次配对和隔离训练包。P5-F07 依赖 P5-F04，当前不应提升任一状态，也不应把 NativeEvalMetrics、fixed-view 或单个 Truck 结果写成最终质量/时间通过。

## 状态

本审查只新增报告，不改生产行为或门禁状态。
