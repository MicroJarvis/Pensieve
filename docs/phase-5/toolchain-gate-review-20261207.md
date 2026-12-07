# 工具链与门禁审查（2026-12-07）

## 结论

当前 workspace 的 Cargo 声明为 rust-version = 1.99。依赖最低版本已按锁定依赖清单核对，当前最高依赖声明为 Rust 1.92；workspace 的 1.99 声明与这些依赖相容。

当前完整验收使用 1.100.0-aarch64-apple-darwin。该版本的完整 verify 已通过 9/9。

此前记录的 1.99 依赖解析失败在当前锁定依赖和工作树上无法复现。当前 1.99 已完成 workspace check 和 all-target/all-feature clippy，完整 verify 仍以 1.100 的证据为准。

## 证据

- Cargo.toml:23-26 的 workspace.package 设定 edition 2024、resolver 3 和 rust-version = 1.99。各成员通过 rust-version.workspace = true 继承。
- 1.99.0-aarch64-apple-darwin 的 rustc 版本为 1.99.0（commit b940084d7）。当前工作树在该版本执行 `cargo check --locked --workspace` 和 `cargo clippy --locked --workspace --all-targets --all-features -- -D warnings` 均通过。此前失败记录没有对应的当前锁定依赖复现日志，应视为过时观察。
- 1.100.0-aarch64-apple-darwin 的完整 cargo run -p spirula-xtask -- verify 通过 9/9。该门禁动态读取 rustc host triple 并把 --target 固定到 host，不在当前实现中检查 rustc release，见 tools/xtask/src/gate.rs:34-82 与 tools/xtask/src/main.rs:435-464。
- `cargo metadata --locked --format-version 1` 显示第三方依赖中最高的 `rust_version` 为 1.92；设置显式版本的 workspace crate 仍为 1.99。

## 版本边界

1.99 当前可作为声明相容的最低工具链，已有 check/clippy 证据。完整验收证据仍使用 1.100，9/9 通过。由于尚未在本轮重新跑完 1.99 的九项 verify，不能把 1.99 宣称为完整 verify 版本。

历史文档中的“Rust 1.99.0 workspace toolchain”记录的是 Phase 0 基线环境。它与当前 1.100 验收运行可以并存，不构成状态矛盾。tools/xtask/src/package.rs 中测试用的 1.99.0 toolchain 字段属于固定假 manifest，不应替换为本机版本。

## 建议门禁命令

当前完整验收：

    RUSTUP_TOOLCHAIN=1.100.0-aarch64-apple-darwin cargo run -p spirula-xtask -- verify

若要把完整验收工具链降到 1.99，应另行运行带固定参考和真实 GPU 的九项 verify，并同步记录其结果。

