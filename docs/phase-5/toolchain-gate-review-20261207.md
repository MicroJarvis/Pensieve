# 工具链与门禁审查（2026-12-07）

## 结论

当前 workspace 的 Cargo 声明为 rust-version = 1.99，但它与实际依赖和验收工具链存在一致性待核查。不能在依赖最低版本尚未核对前把 1.99 写成已验证的 MSRV。

当前完整验收使用 1.100.0-aarch64-apple-darwin。该版本的完整 verify 已通过 9/9。

主机默认 rustc 1.99 执行完整 verify 时，在依赖解析阶段明确报告 spirula-* requires rustc 1.100，随后 check、test 和 clippy 没有运行通过。当前应先核对 workspace rust-version 与实际依赖最低版本，再决定是否把声明提升到 1.100 或降低依赖要求。

## 证据

- Cargo.toml:23-26 的 workspace.package 设定 edition 2024、resolver 3 和 rust-version = 1.99。各成员通过 rust-version.workspace = true 继承。
- 1.99.0-aarch64-apple-darwin 的 rustc 版本为 1.99.0（commit b940084d7）。在该版本执行完整 verify 时，依赖解析报告 spirula-* requires rustc 1.100，check、test 和 clippy 未形成通过证据。
- 1.100.0-aarch64-apple-darwin 的完整 cargo run -p spirula-xtask -- verify 通过 9/9。该门禁动态读取 rustc host triple 并把 --target 固定到 host，不在当前实现中检查 rustc release，见 tools/xtask/src/gate.rs:34-82 与 tools/xtask/src/main.rs:435-464。
- cargo metadata --format-version 1 --no-deps 只能反映 workspace 清单中的声明，不能替代依赖解析阶段的 rustc 最低版本检查。

## 版本边界

1.99 当前不能作为已验证的 MSRV。主机默认 rustc 1.99 的完整 verify 在依赖解析阶段失败。1.100 是当前完整验收证据所使用的版本，9/9 通过。rust-version = 1.99 与实际依赖及验收要求的关系仍待核查。

历史文档中的“Rust 1.99.0 workspace toolchain”记录的是 Phase 0 基线环境。它与当前 1.100 验收运行可以并存，不构成状态矛盾。tools/xtask/src/package.rs 中测试用的 1.99.0 toolchain 字段属于固定假 manifest，不应替换为本机版本。

## 建议门禁命令

当前完整验收：

    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo run -p spirula-xtask -- verify

下一步应先核对 Cargo.lock、直接依赖和各 crate 的 rust-version 来源，确定 1.100 要求来自哪一层。修正方案确定后，再同步 Cargo.toml、AGENTS、门禁文档和 Phase 0 基线。

