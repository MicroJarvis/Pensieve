# P0-E3-S2 · Brush 内嵌权重溯源（#102）

**上游权重使用与再分发依据仍未核实。** 默认路径排除 brush-train、lpips、lpips-convert。事项 173（e3241、e3262）仅允许 [#97 本机合成验证](build-admission.md#重放-97)和 [#105 合成重放](yield-scheduling.md)显式编译并运行含 BPK 的训练程序，`lpips_loss_weight=0.0`，不加载权重。台账 local_exception 单列内部裁定，未改变 VGG、校准头、重映射输入或 BPK 的各项授权字段。一般权重使用、转换、商业用途、外发、安装和再分发继续阻断。

2026-12-25（上海），Codex（Orca task_01129bd3ebab）完成技术核查。独立审核与权利人授权仍待取得。[结构化台账](vgg-provenance.toml)逐项记录日期、审核人、范围、依据和决定。approved 表示本项目在该范围的准入决定。unknown 表示无法确认实际输入，不能用候选文件或整个 BPK 的指纹填充。依据见[架构 §10](architecture.md)、[共用核验协议第 2–3 条](story-points.md#p0-依赖与授权)。

## 固定提交能证明什么

[Brush 1.0.0](https://github.com/ArthurBrussee/brush/tree/f0c682ccd370c4d1b7fa6ef60c02531587de82d2) 的 Git 提交为 `f0c682ccd370c4d1b7fa6ef60c02531587de82d2`。下列行号相对此提交。台账 code.files 记录所查九份文本的字节数和 SHA-256。

1. 根 Cargo.toml:33 声明 Apache-2.0，三个包的 Cargo.toml:6 继承。核对[根 LICENSE 原文](attribution/Brush-LICENSE)及 [S1 归属](attribution.md)。§2 允许复制、修改及分发代码，未限制商业目的。§3 专利授权有范围及终止条件。§4 要求随附许可、标记修改、保留适用归属及按需传递 NOTICE，本提交未见单独 NOTICE。代码核查获准，实际构建范围仍由 S4 限定。未见将这些代码条款明确关联到两类权重的文件。
2. crates/brush-train/Cargo.toml:16 的 lpips 是普通必选路径依赖。src/config.rs:104–105 默认 0.0，src/train.rs:182–183 在非 wasm 且值大于零时调用 load_vgg_lpips。此条件只控制运行时加载。crates/lpips/src/lib.rs:154 的 `include_bytes!("../burn_mapped.bpk")` 在编译期引用数据，不能靠损失置零证明最终包中无权重。
3. 同一 lib.rs:62–64、116–138 分列五组 VGG 卷积块（2、2、3、3、3）与五个无偏置 1×1 头。后者作用于归一化特征差的平方。结构可用于寻找候选实现，无法判定具体训练版本或逐张量出处。
4. crates/lpips-convert/src/main.rs:10–29 在非 wasm 路径从 `./lpips_vgg_remapped.pth` 加载 LpipsModel，用 CastF16 将浮点参数转为 F16，into_record 后保存到 `./burn_mapped.bpk`。相对路径取决于工作目录，未见输入文件、重映射脚本、生成命令和输入输出配对证明。lib.rs:156–159 读取时转到模块类型。未运行转换或加载模型。
5. Git 树中 `crates/lpips/burn_mapped.bpk` 的 blob ID 为 `28089b0ae929ca8b864ed3d7516777248e5e1984`，**29,435,648 字节**，SHA-256 为 `ff80f1f56a24c6021d1e82b9957f92ee9a28d1b2fef4198e8ad1eedfbb93c252`。历史提交 [#517](https://github.com/ArthurBrussee/brush/commit/3da02ecfe91aae9c011a8c8c482d82860b88eb1f) 说明迁移到 Burnpack。[早期注释](https://github.com/ArthurBrussee/brush/blob/46da7ceb10f90835b85e6d38dd4e04d83269b663/crates/lpips/src/lib.rs#L181-L207) 提到 vgg16_conv_float32.pth，[#209](https://github.com/ArthurBrussee/brush/blob/97174d819c7c717fcb2f40fcc608a5c5cc3f05ee/crates/lpips-convert/src/main.rs) 已用 remapped 文件名。这些记录没有证明当前 BPK 由哪个输入、哪次执行生成。

## 一手资料与授权缺口

| 对象 | 公开原件和条件 | 本次未能确认的关联 |
| --- | --- | --- |
| VGG 原模型 | Simonyan、Zisserman 在 [Oxford VGG Models](https://www.robots.ox.ac.uk/~vgg/research/very_deep/) 发布 D、E 两个 Caffe 模型并要求引用论文。[16 层模型说明](https://gist.github.com/ksimonyan/211839e770f7b538e2d8) 对应 D。[CC BY 4.0 §§2–3](https://creativecommons.org/licenses/by/4.0/legalcode.en) 允许在许可权利范围内商用、复制、改编和分享。分享时要署名，保留适用版权、许可和免责信息，给出许可及可行的来源链接，说明修改，禁止附加限制。专利、商标不在授权内。 | 未证明 Brush 的 blocks 来自该 Caffe 文件或有可追溯的移植链。 |
| VGG 的另一条线索 | LPIPS [预训练网络](https://github.com/richzhang/PerceptualSimilarity/blob/082bb24f84c091ea94de2867d34c4544f68e0963/lpips/pretrained_networks.py#L96-L100) 调用 torchvision 的 vgg16。以 [TorchVision v0.15.2](https://github.com/pytorch/vision/blob/v0.15.2/torchvision/models/vgg.py#L411) 为例，pretrained=True 映射到 IMAGENET1K_V1（vgg16-397923af.pth）。[官方声明](https://github.com/pytorch/vision/blob/v0.15.2/README.rst#L195) 明示预训练模型可能有独立条款及训练数据相关条件。 | 该版本仅为可核对的示例。未确定 Brush 是否经过此路径，也不能将 Oxford 条款套到 TorchVision 权重。 |
| LPIPS 校准 | Zhang 等人的 [README](https://github.com/richzhang/PerceptualSimilarity/blob/082bb24f84c091ea94de2867d34c4544f68e0963/README.md#L84) 说明线性校准。[加载器](https://github.com/richzhang/PerceptualSimilarity/blob/082bb24f84c091ea94de2867d34c4544f68e0963/lpips/lpips.py#L73-L108) 分别选择骨干和版本路径。[仓库许可](https://github.com/richzhang/PerceptualSimilarity/blob/082bb24f84c091ea94de2867d34c4544f68e0963/LICENSE) 为 BSD-2-Clause，允许软件使用、修改和再分发，源代码须保留版权、条件及免责声明，二进制须在随附材料重现。 | 未见与 Brush 的 heads 对应的版本、参数映射或明确适用于实物及其派生的许可证明。默认版本不能作为来源证据。 |
| 重映射及 BPK | 仅有上述转换代码和输出身份。 | 缺两类输入的原件指纹、版本、权利范围、合并与重映射记录、转换环境和输出关联。不能确认内部使用、商用及嵌入分发权。 |

只查 [LPIPS Git 树元数据](https://api.github.com/repos/richzhang/PerceptualSimilarity/git/trees/082bb24f84c091ea94de2867d34c4544f68e0963?recursive=1)。候选 lpips/weights/v0.0/vgg.pth 为 6,735 字节，Git blob `90f4e134588da7a73a55ed074aa210afde7b35fc`。v0.1/vgg.pth 为 7,289 字节，Git blob `47e943cfacabf7040b4af8cf4084ab91177f1b88`。未下载候选权重，未计算其 SHA-256。台账 references 的指纹只对应书面资料及树元数据。

## 离线重放

使用 Python 3.11+、支持 --no-lazy-fetch 的 Git 和已含固定对象的本地 Brush 仓库。工具只读取指定提交，不使用检出目录中的未提交改动。

```sh
python3 -B tools/check_vgg_provenance.py --brush "$HOME/Projects/brush"
python3 -B tools/test_check_vgg_provenance.py --brush "$HOME/Projects/brush"
```

- 两条命令应退出 0。默认 audit 核对 S4 排除项、项目锁、固定提交源码、转换链、输入缺失、BPK 身份和审核台账。输出 BLOCKED 表示权重用途均未获准。另跑 [S4 完整准入](build-admission.md#离线重放) 和 [S1 署名核验](attribution.md)。
- 有本次原文归档时给第一条命令加 `--references target/vgg/references`。每份原文以 references 子表键命名，逐份核对长度和 SHA-256。默认不联网也不重取网页。网页会更新，差异需人工复审。审核快照摘要固定于工具，禁止仅刷新摘要放行。
- 将 `--purpose internal`、`--purpose commercial`、`--purpose bundle` 或 `--release` 分别加到第一条命令均应退出 1。这里检查含权重组合。第二条命令逐次只变更临时台账中的一个字段，核对拒绝原因和退出码。S4 另直接扫描缓存原件作阳性对照，不复制载荷。
- 补证需逐项关联原件、授权原文、转换记录、制品和具体用途，经独立复审后再改准入。否则维持阻断。按 P0-E3-S3 另验无依赖和无载荷的组合或获准替代物，回归基础训练并核对特性、依赖树、二进制资源及安装包解包内容。当前未生成安装包，S4 的完整连续字节扫描无法排除重编码、压缩或拆分形式。
