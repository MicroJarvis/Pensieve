# P2-E2-S2 完整训练步（#128）

## 接口与训练路径

[训练端口](../crates/pensieve-engine/src/training.rs)保持 engine 零依赖。调用方借出 [#127](bounded-data-loading.md) 的 HostBatch 和样本号，成功返回本次更新使用的六组学习率、更新前损失、可见数及从 1 起算的完成步号。错误不发布模型、矩或步号。预取游标按交付推进，重试时须保留当前主机批次。

[适配器](../crates/pensieve-brush/src/full_step.rs)仅在 Apple Silicon macOS 的 internal-training 编译。SyntheticDevice 对已有 Gpu 走一次 Existing 导入，和 #97 预览入口互斥。每个独立运行使用新 AssetId，选择固定稀疏点或已有 SH1 参数。前者通过 brush_train::to_init_splats 做 KNN 尺度初始化及默认旋转、颜色和透明度初始化。后者通过 #109 的 SplatFields 按 WXYZ、对数尺度、SH、logit 装载全部参数。两者都使用 brush_train::train::get_splat_bounds 和 BOUND_PERCENTILE，锁定第一个包围盒的中位边长。仅验证固定拓扑，无细化和恢复。

- 每次按 TrainConfig 计算均值学习率，其余组使用固定值。第 t 步的均值学习率为 `lr_mean × (lr_mean_end / lr_mean)^((t-1)/8) × median_size`。高阶 SH 使用 DC 学习率除以 lr_coeffs_sh_scale。
- 可微前向调用 brush_render::bwd::render_splats，brush_loss::image_loss 在黑底上使用 RGB L1。Apply 模式将逐像素损失乘 Mask/255，Ignore 模式保留全部 RGB，二者都不做 alpha 匹配。归一化分母保持整张图的 RGB 元素数。SSIM、背景噪声、位置噪声、尺度下限和 LPIPS 均关闭。
- Splats::bwd_validate 反传到三组叶子。锁定版 SplatTrainer 的优化器和步号私有。[适配器 Adam](../crates/pensieve-brush/src/full_step/adam.rs)持有并直接使用 Burn 设备上的一二阶矩，β₁=0.9、β₂=0.999、ε=1e-15。SH 二阶矩来自可微渲染反向输出的逐点平方均值，形状 [N,1,1]，其余组逐元素。先校验候选状态再提交。为小样本在每步同步读回完整的参数与矩。模型常驻设备，[#110](architecture.md#p1-e1-s4-稳定点身份110) 的 AssetPoints::replace_parameters 只替换同序主机参数，数据版本递增，拓扑、双位图及点号不变。
- [原生参考](../crates/pensieve-brush/src/full_step/tests.rs)独立构造相机、打包像素和模型，单独持有 SplatTrainer::new_seeded，逐次调用未经修改的 SplatTrainer::step。初始值逐项相等，参考步号按成功调用次数记。参考侧和适配器共享固定生成输入、配置与交付样本号，各自持有模型与优化器。脚本独立验证批次顺序和学习率，不读取原生私有字段。

## 样本与范围

稀疏点初态使用 Brush 的 KNN 尺度，在 XYZ 对数尺度上分别加 −0.125、0、0.125，保留体积，使旋转参与实际优化。参考侧独立计算这四点的 KNN 上限 0.1 × (0.41 + 0.37)，按同一轴比构造参数，核对两条路径初态一致。原球形输入在第二步出现四元数差异，尺度相等时旋转不可辨识，接近零的梯度会被 Adam 放大。此专项不对球形初态作逐项旋转一致性保证。

2026-12-26，按事项 173 与 265 限定本机离线验证。synthetic-128 完全由项目内[公式](../crates/pensieve-brush/src/full_step/synthetic.rs)生成，在临时目录写 32×32 PNG 和 L8 Mask。无外部数据、求解器、重建作业、模型文件或网络输入。样本、入口和测试源码指纹见[准入清单](build-admission.toml)。内部构建含未获使用授权的载荷，lpips_loss_weight=0.0，禁止加载权重、打包、安装、外发或再分发含权重产物。默认构建无此训练入口。保留 #97 的一步限制。

种子 128，预取容量 2，训练 ID 为 41、93、17、3，留出 62，乱序帧按 ID 关联。每种初态训练 8 步。相机焦距为 29、31 像素，中心为 (16,16)，世界到相机平移为 (ID/1024,0,0)。RGB 为 (ID,2x+y,y+9)，x+floor(y/4)≥19 有效。入口对样本号、整张图的字节、两项标志和相机复核，允许基准、仅遮挡区刷白、仅有效区刷白三种输入。每次对照均重置模型与优化器。

## 本机复验

使用 [#127](bounded-data-loading.md) 和 [#122](colmap-import.md) 所列环境与串行回归。在两个源码目录分别执行下列专项，BRUSH 指向已核验的本机锁定上游检出。脚本自行执行隔离准入、关联本次 Cargo 报告及载荷阳性程序摘要。单独运行普通 cargo test 不执行此 Metal 专项。

```sh
python3 -B tools/recheck_training.py --purpose internal-training --sample synthetic-128 --contains-weights --brush "$BRUSH"
```

每次写入新目录 `target/128/steps-*`，保存命令、环境、退出码、可执行文件摘要、原始双流、配置、初态、批次顺序、逐步参数与矩。所有数值均须有限。逐步损失最大允许偏差为 2e-6 加参考绝对值的 1e-5 倍，六组学习率绝对误差 ≤1e-12，模型逐项绝对误差 ≤2e-4。另由 Python 按 FP32 偏差校正和逐组学习率，用记录的两类矩与前一步参数还原当前值，绝对误差 ≤3e-6。步号、交付次序和点号精确匹配。

遮挡区刷白时损失绝对变化 ≤2e-6，参数、一阶矩、二阶矩最大变化分别 ≤2e-5、1e-6、1e-8。有效区刷白及关闭屏蔽后遮挡区刷白，两组分别要求损失增加 >0.1 且参数最大变化 >1e-4。

[复验脚本](../tools/recheck_training.py)逐案在独立测试进程中关闭屏蔽、偏移 Adam 步号、翻倍位置学习率、污染候选透明度、污染 SH 一阶或约简二阶矩、改变原生参考损失。测试钩子只在 cfg(test) 编译。每次要求实际测试退出 101、命中对应错误和失败统计，随后清除注入重新验证两条完整轨迹。测试清单由本次程序列出，同模块其他测试单独按名称和数量执行。
