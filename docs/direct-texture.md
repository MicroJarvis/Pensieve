# P0-E2-S3 同纹理直写与采样（#98）

基线 `1b8511e38c0a954679a556386ac6486340ed71ae`。沿用 [#96 单设备](build-admission.md)与 [#97 本机合成样本准入](build-admission.md)。仅在本机 Apple Silicon Metal 上显式启用 internal-training，限 synthetic-97 和事项 173 的一步验证。禁止加载 LPIPS、真实输入、外发、打包、安装和再分发含权重产物。

## 约定与边界

- [gpu](../crates/pensieve-gpu/src/managed.rs) 预留宽 × 高 × 4 B，创建 D2 Rgba8Unorm，单层、单采样、单 mip，usage 恰为 RENDER_ATTACHMENT | TEXTURE_BINDING。禁止替代格式和 COPY_SRC、COPY_DST。[viewport](../crates/pensieve-viewport/src/image.rs) 持有创建者的 Handles、计费对象和唯一 TextureView。视图显式指定相同格式和用途、D2、All、mip 0 和 layer 0，计数各 1。
- [Brush 适配层](../crates/pensieve-brush/src/training/direct.rs) 使用绑定到 Existing 的 CubeCL 服务。默认启动预览继续消费 #96 的 GPU 标量。内部训练完成后，每次 Engine::render 从同一模型的变换、SH、透明度切片调用固定版 Brush project_visible。固定中心针孔相机、单位姿态、四个全可见 SH0 高斯，支持 32×32、17×13、65×31。常驻索引 0–3，无最小尺度，投影输出 4 × 9 个 FP32。上游九通道顺序为 xy、二次型三项、opacity、RGB。计算队列 flush 后持有真实租约至绘制完成。
- [最终片元着色](../crates/pensieve-brush/src/compute/preview.wgsl) 在像素中心按常驻变换中的 Z 排序，前向累积覆盖率与颜色，采用 Brush 的 1/255 截止、0.999 上限和 1e-4 透射率阈值。透明清屏，最终写入关闭硬件混合。显示路径无逐像素图像缓冲。这个小样本验证没有实现通用视锥裁剪、分块排序或百万点路径。
- 本样本的显示空间为 sRGB 原色、D65、sRGB 编码，alpha 为线性覆盖率。#97 的 L1 目标为归一化的编码值，SH 颜色已在该空间中，透明黑背景下按 alpha 与剩余透射率预乘累积。线性直通色卡在片元内按 0.0031308 分段做一次 sRGB 编码，随后预乘。两者 RGB 限制在 [0, alpha]。透明边没有残留 RGB。UNORM 读写不做自动 sRGB 转换。
- [UI](../crates/pensieve-ui/src/lib.rs) 和 Studio 使用同一注册函数，取图像自身设备，将同一个视图交给 egui-wgpu。线性过滤、默认边缘钳制、白色顶点，采样已预乘的编码值。Metal 数值验证固定 Rgba8Unorm 合成目标、关闭抖动，按 `src + dst × (1 − src.a)` 合成。该约定针对 egui 的 gamma 合成，未验证线性帧缓冲、广色域、系统显示色彩管理或物理屏幕。实际离屏 render 和 draw_indexed 执行并等待完成，日志记 present=false。
- Engine 只返回 FrameId。自 [#99 双缓冲](double-buffer.md) 起，提交后由真实队列回调发布，Preview::take_frame 只取匹配帧一次。六帧逐次变换尺寸，每代取槽 0，采样和诊断后显式挂起该代，检查先注销再释放两槽。另有固定尺寸长持槽 0、反复重写槽 1 的独立运行。

## 样本和测量

[Metal 测试](../crates/pensieve-brush/src/display.rs) 用 CPU f64 独立计算混色、RGB、黑、白、18% 灰和分段阈值附近的色卡，五行覆盖率为 1、0.75、0.5、0.25、0。源尺寸 17×5、63×5、65×5，每行 68、252、260 B。另将 17×5 放大到 34×10，用四点双线性参考检查边缘。背景为透明黑或不透明 (31,97,211)。先定量到 RGBA8，再过滤、混合并舍入，逐像素逐通道容差为 1 个码值。

[训练测试](../crates/pensieve-brush/src/training/probe.rs) 在采集六个显示阶段前单独跑 Brush 原可微栅格参考，检查可见数、首幅梯度、取值和覆盖范围。它与显示路径共用已训练参数和上游投影算法，独立分块、排序和光栅化。三种尺寸各比对透明黑与不透明背景下的 egui 实际输出。测试的 FP32 参考、参数与梯度诊断不作为显示输入。每次 display end 后才从独立 UI 合成目标 copy_texture_to_buffer、map，行距向上对齐至 256 B，去填充后比较并输出每个坐标的参考、实测和绝对误差。

### 重放

先执行 [准入](build-admission.md)、[隔离](payload-isolation.md)与其余工作区门禁。固定 Rust 1.100.0、arm64 macOS、Apple LLDB 2103、未优化调试构建，使用同一工作树下通过隔离的测试程序。默认和训练产物分目录。记录内含本机路径及资源身份，只在本机保留。

```sh
set -e
out=target/s3
mkdir -p "$out"
python3 -B tools/check_admission.py --purpose internal --sample mock-11
python3 -B tools/check_isolation.py --purpose internal
python3 -B tools/check_admission.py --purpose internal-training --sample synthetic-97
python3 -B tools/check_isolation.py --purpose internal-training --sample synthetic-97 --contains-weights > "$out/probe-isolation-training.log"
find_probe() {
  python3 -c 'import json, pathlib, sys
p, = [pathlib.Path(m["executable"]).resolve() for m in map(json.loads, open(sys.argv[1]))
      if m.get("target", {}).get("name") == "pensieve_brush" and m.get("executable")]
assert p.is_relative_to(pathlib.Path("target").resolve())
assert p.is_relative_to(pathlib.Path("target/internal-training").resolve()) == ("-training" in sys.argv[1])
print(p)' "$1"
}
chart=$(find_probe target/admission/cargo-test.jsonl)
probe=$(find_probe target/admission-training/cargo-test.jsonl)
grep -F "sha256=$(shasum -a 256 "$probe" | cut -d' ' -f1)" "$out/probe-isolation-training.log"
PENSIEVE_NATIVE_CHART_CHILD=1 lldb -b -x -s tools/texture_transfers.lldb -- "$chart" \
  --exact display::native_chart --nocapture > "$out/chart.log" 2>&1
PENSIEVE_NATIVE_TRAINING_CHILD=1 lldb -b -x -s tools/texture_transfers.lldb -- "$probe" \
  --exact training::probe::native_training --nocapture > "$out/model.log" 2>&1
PENSIEVE_NATIVE_TRAINING_CHILD=1 lldb -b -x -s tools/model_transfers.lldb -- "$probe" \
  --exact training::probe::native_training --nocapture > "$out/transfers.log" 2>&1
python3 -B tools/check_texture_transfers.py "$out/chart.log" "$out/model.log" > "$out/texture.jsonl"
python3 -B tools/check_model_transfers.py "$out/transfers.log" > "$out/transfers.jsonl"
python3 -B tools/test_check_texture_transfers.py "$out/chart.log" "$out/model.log" "$out/transfers.log"
```

### 证据范围

- [断点](../tools/texture_transfers.lldb)取 wgpu-core Global 入口，RawId 低 32 位为索引、高 32 位为代号。Texture::create_view 的输入 x1 与 API 日志配对，关联底层 TextureId 与 TextureViewId。render pass 描述符 x2 的 +8 指向附件数组、+16 为长度，首附件偏移 0 是实际写视图。egui 注册入口启用一次 bind group 创建断点，读取同布局的 entries，第一项标签 4 表示纹理视图，+8 是视图 ID。与返回的 BindGroupId、egui renderer.texture(user) 及 render_pass_set_bind_group 的 x2 组号、x3 ID 逐项核对，随后要求出现用户纹理绑定、索引绘制和对应提交。断点 1 在捕获后禁用，其位置的累计命中数仍须吻合。其余断点全程开启。ABI 或锁源变化须重新验证。
- [检查器](../tools/check_texture_transfers.py)核对 LLDB 总数、底层成功创建、队列写入、暂存配对、映射和四种显式拷贝。拷贝方向、源、目标与范围取 wgpu-core API 事件。display begin 到 display end 包含最终着色、注册、采样及队列完成，正例必须同纹理同视图，除 UI 合成目标外，色卡正例只创建一张原生纹理，训练正例每代恰好创建两个独立同规格槽。额外槽不参与该帧的写入、采样或拷贝。小缓冲写入包括投影参数、索引、egui uniform、顶点和索引。独立记录启动、训练及参考、UI 合成和诊断。日志通过 [删改测试](../tools/test_check_texture_transfers.py)复验。
- 对照实际把 65×5 整帧复制到另一张纹理并让 UI 改采样。分别测试 texture→texture、texture→buffer→texture，另测队列写入同值 CPU 色卡。三者像素仍应正确，路径应分别判为 reject texture、reject buffer 和 reject write。脚本仅在全部正例通过且反例各自按预期被拒时成功。字节数按有效像素计，每跳 1300 B，另列诊断回读。
- 这些探针不观测驱动私有内存、统一内存迁移、硬件流量、任意着色器内部读写或绕过 wgpu-core 的 HAL 调用。同一性限已固定的一组设备、单进程内带代号的 wgpu-core 资源。S5 的完整捕获、同卡新设备及整帧 CPU 回读再上传场景仍须单独验收。
