# P2-E1-S9 重建检查与交接（#126）

## 本机复验

在有离线缓存的 Apple Silicon 主机上，从工作区根执行。无需 Git、原始照片或外部求解器。

```sh
python3 -B tools/recheck_handoff.py
python3 -B tools/recheck_handoff.py --verify target/126/handoff-<本次目录后缀>
python3 -B tools/recheck_colmap.py
cargo test --workspace --lib --offline --locked --target aarch64-apple-darwin -- handoff:: colmap::tests point_links --nocapture --test-threads=1
```

第一条命令输出独立目录。第二条用该目录重算四份证据和篡改负控。完整回归沿用 [#122 末尾的串行命令](colmap-import.md#复验)，Git 树差异起点用 `d7f99dc62d474fec7479633180b14e4e65e9754a`。事项 173 仅限既定本机合成验证，`lpips_loss_weight=0.0`。默认构建禁入训练依赖和已知权重，含权重产物禁止外发、打包、安装和再分发。

## 在 Studio 中检查

在 PLY 提示右侧打开 **Inspect reconstruction**。把第一条命令输出目录下的以下子目录绝对路径填入同一个向导。

| 选择 | 子目录 | 核对 |
| --- | --- | --- |
| Frontend · reviewed v1 | frontend | [#118](reconstruction.md) 的三张原图、一张 Mask、两个相机和五条观测，走 [受审导入](pose-tools.md)。 |
| Existing · three tables | masked | [#122](colmap-import.md) 四张图及四张 Mask、三台相机，显式允许未知尺度。图 33 没有观测。 |
| Existing · three tables | outlier | 在上一组上给图 7 的未匹配特征添加双向点轨，检查偏轴 OPENCV 畸变和大残差。 |

点击 **Inspect**。图号前的 ! 可直接选中异常图，选择会更新同一张原图上的观测环、投影点和残差线、逐点编号及世界 X/Z 视图中的相机选中环。原图用未经 EXIF 旋转的栅格坐标。相机是 Hamilton WXYZ 世界到相机，视图箭头表示世界系中的相机前向在 X/Z 平面的投影。无轨迹、投影失败、残差超过 2 原图像素会提示。该阈值只用于显示，不能判定训练质量。图 33 可定位空轨迹，图 7 可定位具体异常点和关键点。

点击 **Confirm this review** 后才能 **Send to local receiver**。应用层传递同一只读 `Reconstruction` 引用与同一版本标识，回调前即消耗确认。Studio 只显示本机接收摘要。**Back to source**、取消、换源、编辑目录都会撤销。GLOMAP 和 LoopMap 只查询准入，当前都被拒绝。向导不启动真实前端。另以 [#121](external-jobs.md) 测试专用进程核验成功后重新确认、写出部分结果后退出 23 时旧确认失效。

## 快照和边界

- [应用层](../crates/pensieve-application/src/handoff.rs) 在受信、隔离的自建目录中读取固定文件集。按 UTF-8 路径、零分隔、长度 u64 小端及内容计算 SHA-256。每文件上限 64 KiB，私有副本用于解析、完整校验及绘制。#118 经原字节与空白 PNG 核验。#122 仅放行上述两套字节，包括三表、原图和 Mask。输入是本机固定夹具，PNG 编码变化需重新审查。无通用外部结果或实拍数据授权。
- 版本在单个会话递增，附来源、内容摘要和不可重建的实例标识。确认、交付两次重新检查版本、原文件和检查年龄。Studio 采用 15 分钟有效期，超时需重新检查。进程失败、已撤销、无许可、重复回放或真实训练请求不能进入回调。没有监听文件系统瞬时变动，检查间被修改又完全还原的字节视为同一内容。回调只读内存中的原快照。
- 本地接收回调只验证接口和次数。#125 的真实结果须按原样本和门限复验，另核格式、导入、数据与输出权利、训练构建许可，再接 #127 和真实训练会话。本项未使用 #125 拒收数据、事项 265 受限输出，未运行 COLMAP 求解、训练或加载权重。

## 证据

[脚本](../tools/recheck_handoff.py) 用 Python 标准库生成 #122 自建三表与两组坏输入，按 #118 原 JSON 及 #122 独立预期校核。Rust 测试实际执行应用状态转换和 egui 输入回放。自动检查四份文件，另在内存中篡改真实采集以检验判定器。

| 文件 | 核对方式 |
| --- | --- |
| wizard.jsonl | 逐事件核来源、摘要、请求和活动版本、确认状态和累计接收数。 |
| overlay-reference.csv | 按图号联接相机与点轨，独立构造旋转矩阵、相机中心和三轴，再按针孔或 Brown–Conrady 公式重投影。核原图 RGB 摘要、点号、索引、像素和残差。几何绝对误差上限 1e-12，空轨迹保留图像行。 |
| diagnostics.json | 逐版本比较完整异常图号列表。 |
| handoff.json | 按三次接收顺序逐字段比较完整模型、版本和输入指纹，包括高位 u64、浮点类型及有符号零。 |

`application.log` 和 `ui.log` 记录测试及真实控件点击。坏 Mask、错相机映射先由夹具指纹阻断，再独立调用 #122 校验精确报错。另在确认前后改原图、Mask，或整体替换为另一份可接受的三表，要求旧版本失效。`rejected.txt` 列出证据负控。界面回放检查 egui 绘制指令，非实体屏幕截图。
