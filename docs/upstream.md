# P0-E1-S3 后端边界与维护分支

按[架构 §3、§10](architecture.md) 和[共用验收协议](story-points.md#共用验收协议与本地依据)复验。S2 基线为 `7955e1c855243b64157bb3e13af2b94cc836f174`。锁文件只增加 `pensieve-brush → pensieve-engine` 本地边，外部包、特性和来源保持不变。

## 单后端装配

装配端调用 `pensieve_brush::engine()`，向上层交付 `pensieve_engine::Engine`。替换时只改装配端，调用 `Engine::new(backend)`。每个实例持有一个同时实现 `DevicePort`、`TrainingEngine` 和 `RenderEngine` 的对象。设备标识、样本、训练结果修订号和输出帧标识只在该会话内有意义。渲染请求携带模型修订号和非零宽高。上层不持有原始设备、张量或纹理。

- `crates/pensieve-brush/tests/substitution.rs` 中的同一个 `probe` 查询设备、训练并传递修订号给渲染。模拟后端两轮返回设备 7、修订 11 和 22、帧 26 和 37，拒绝过期修订 11。
- Brush 骨架逐端口返回 `Unavailable`，不创建设备、不运行训练或渲染。S3 不引入 brush-train、lpips 或权重。构建准入和实际 GPU 共享分别留给 P0-E1-S4 与 P0-E2-S1。

[#97](build-admission.md#重放-97) 沿用上述未绑定替换测试。仅显式内部验证构建通过 `pensieve_brush::attach` 装配共享 Metal 设备后能训练固定样本。引擎以 `latest_step()` 返回修订号、损失和可见数，所有上游模型和渲染存储由适配器持有。未修改上游或增加维护补丁。

## 维护分支差异与回合并

[台账](brush-maintenance.toml)是唯一记录。S3 仅预留分支名，未创建维护分支或修改上游。基线、当前头和整体回退点相同，差异与待回合并项均为空。根清单已有的图形和计算依赖补丁见 [S2](dependencies.md)。

每个补丁只允许下表一个 `scope`，其他变更（含去权重补丁）须先单独裁决。产品逻辑保留在 Pensieve。

| scope | 允许的改动 |
| --- | --- |
| `gpu-device-resource-interop` | GPU 设备与底层资源互操作访问接口 |
| `full-training-state-exact-resume` | 完整训练状态保存与精确断点恢复 |
| `editing-picking-visibility-aux-outputs` | 编辑拾取、可见性掩码与辅助渲染输出 |

1. 首个补丁落账时删除 `patches = []`，按应用顺序追加 `[[patches]]`。记录 `scope`、差异摘要 `summary`、完整提交 `commit`、上一步回退点 `rollback` 和回合并状态 `status`。首项回退到 `base`，后续回退到上一提交，顶层 `head` 指向末项。
2. 回合并状态从 `pending` 到 `submitted`，上游接收后记为 `merged` 并填写完整 `upstream_commit`。升级时核对上游接收的改动，归档旧台账并移除已覆盖补丁，复验锁源和特性差异。
3. 脚本校验声明的类别、字段、提交格式与回退链。审查人仍须对照实际提交范围逐项核对差异内容和回合并证据。台账不会修改 Cargo 锁定值或操作上游仓库。

## 离线复验

使用 S2 已缓存依赖、固定工具链和 Python 3.11+。在仓库根目录执行以下命令。本机没有 Brush 检出时可省略 `--brush`，会跳过上游锁文件对照。

```sh
python3 -B tools/check_deps.py --brush "$HOME/Projects/brush" --output target/deps
cmp target/deps/snapshot-1.jsonl target/deps/snapshot-2.jsonl
python3 -B tools/test_check_deps.py
python3 -B tools/check_upstream.py
python3 -B tools/test_check_upstream.py
cargo fmt --all -- --check
cargo check --workspace --locked --offline
cargo check --workspace --all-targets --locked --offline
cargo test --workspace --locked --offline
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
git diff --check 7955e1c855243b64157bb3e13af2b94cc836f174 HEAD
```

审计和控制套件均应退出 0。Cargo 声明按包名和源检查，解析边按实际包 ID 检查。只有 pensieve-brush 直连 Brush。S3 的 engine 保持零依赖，包括改名、可选、特定目标、构建、测试和间接转出上游类型的包装包。脚本另用本机 rustc 独立编译整个 engine 库，不传外部库搜索路径或 `--extern`，让编译器解析别名、嵌套模块和重导出。此检查覆盖主机当前编译配置，依赖声明检查跨目标。

正控使用本地域类型和三类合规的合成补丁。负控注入改名依赖、额外 Brush 边、上游类型别名与重导出，另用临时台账验证非法类别、回退链和回合并记录。可用 `python3 -B tools/check_upstream.py --ledger FILE` 复查独立台账，越界项应退出 1 并报告序号、提交和非法类别。
