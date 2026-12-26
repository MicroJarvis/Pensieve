# P2-E1-S6 COLMAP 稀疏重建（#123，实机验收待核）

## 当前状态

[准入台账](../crates/pensieve-reconstruction/src/pose-tools.json)的 3.11.1 是书面核查版本。当前没有获准调用或导入真实产物的 COLMAP 版本。默认复验要求两项均被拒绝。[#120 规则](pose-tools.md)与台账摘要保持不变。候选构建的指纹、参数和输入约束也不能赋予权限。2026-12-26 首次检查环境时曾在读到探测限制前执行一次帮助命令，已上报。此后仅做静态核查，没有运行求解或导入实际产物。

候选为 Apple Silicon 上 Homebrew 的 arm64 4.2.0_2 bottle，固定规范路径 `/opt/homebrew/Cellar/colmap/4.2.0_2/bin/colmap`，程序 SHA-256 为 `fc961acaa4b317250a87f73b7e5e134d405a8acf1b652f73da68fbdb36f45056`。本机配方记录源码标签 4.2.0、独立 PoseLib 修订 `fa7280fee27f97aff31ae7f98bab7f583fac7d08`、关闭 CUDA。按 Mach-O 加载命令静态解析了主程序、216 个非系统动态库和 32 个系统库引用。[库摘要](../crates/pensieve-reconstruction/src/colmap/libraries.sha256)含别名。安装收据的 100 个运行依赖含 22 个直接依赖，cairo 记录 1.18.6，当前 opt 为 1.18.4，静态图未引用。源码下载摘要、bottle 来源及安装后摘要的关系、单独许可、动态插件、系统共享缓存、实际链接与数据及结果使用权仍需独立复核。暂不下载、安装、随包或分发。

## 受控路径

1. 将数据集根目录作为 [Job](../crates/pensieve-application/src/external.rs) 的 input，前端选择 Frontend::Colmap。调用与格式两项审查均通过才允许查找，执行前复核候选路径、字节及依赖。仅适用于受信且任务期间不变的安装和隔离数据目录。静态检查不排除运行时替换或额外加载。
2. [固定数据](../tools/colmap_views.py)为项目自建的八张灰度 PNG，800×600，四个不同深度的纹理平面和八个相机中心。目录 images 下为 view 00.png 至 view 07.png，按[清单](../crates/pensieve-reconstruction/src/colmap/views.sha256)逐张核验完整字节。没有使用第三方摄影作品、真实用户照片、外部模型或权重。该合成集能否作为最终固定照片集待复核。
3. [流程](../crates/pensieve-application/src/external/process/sparse.rs)复用 [#121](external-jobs.md) 的同一超时预算、取消、隔离工作目录、清空环境、argv、独立进程组、日志与清理。核对帮助首行后，以共享 PINHOLE 内参 (720,720,400,300) 运行 CPU SIFT 提取、穷举匹配和增量建图。固定线程数、建图种子及内参，使用私有 database.db 和 sparse/0。参数来自本机头文件和库字符串，具体命令行兼容性待实测。
4. 仅接收单个模型，通过 [#122](colmap-import.md) 读取 cameras.bin、images.bin 和 points3D.bin，无 Mask、尺度未知。忽略不属于三表契约的其他字段，不承诺多 rig 或新版原生格式兼容性。八个名称须逐一匹配，全部视图参与轨迹，至少一个点，每条轨迹至少两张图。按 Hamilton WXYZ 归一化后将每点变换到对应相机，拒绝非正深度。逐点核对观测欧氏残差均值与表内 error，绝对容差 1e-6 px。拟定固定集门限为全观测 RMS ≤ 1 px，最大值 ≤ 4 px。专项实测另要求至少 100 点，排除过小结果。阈值有待真实数据验证。
5. 进度 30、60、90、100 分别对应提取、匹配、建图、导入与质量检查完成。失败保留阶段与错误，程序非零退出保留退出码或信号。成功 Candidate.reconstruction 持有只读契约和统计量，输出目录随 Candidate 释放。没有项目提交、训练或导出动作。

## 复验

在 aarch64-apple-darwin、锁定工具链与离线缓存上执行。每次在 target/123 下新建目录。默认命令只验固定集、拒绝和单元测试。第二条是独立实机验收入口，当前预期退出 3 并报告 NoInvocationGrant，获准前无法生成真实结果。

```sh
python3 -B tools/recheck_colmap_job.py
python3 -B tools/recheck_colmap_job.py --live
```

[专项](../tools/recheck_colmap_job.py)只链接当次 Cargo 列出的库，无外部捕获输入。默认逐项核对原始输出、标准错误、拒绝原因和退出码。输入替换、互换、缺失、额外文件及软链须退出 2，未准入须退出 3。篡改用例覆盖缺项、重复、乱序、伪造输出、错误原因和退出码。仅 Rust 单元测试的私有 Perl 夹具运行三阶段协议。它验证退出 13、14、15、错版本、缺数据库或表、模型歧义、空点表、映射、几何、取消与回收。缺库由独立 Rust 测试覆盖。Python 单测仅检查校验逻辑。两者均不计入实机通过条件。

实机入口只有在生产路径成功后，才会由[独立检查器](../tools/verify_colmap_job.py)核对照片、SQLite 图像 ID 和名称、相机、关键点、描述子与匹配索引。它根据 JSON 逐字节重建三表含反向引用，以显式旋转矩阵重算误差和汇总，再对实际捕获做破坏性副本测试。任何执行失败或证据冲突均非零退出。实机注册数、点数、观测数和误差当前均无测量值。

其余回归按 [#122 顺序](colmap-import.md) 串行执行，另执行 `rustfmt --edition 2024 --check tools/colmap_job.rs`。两种模式沿用事项 173 约束，默认排除 brush-train、lpips 与已知权重，internal-training 只允许本机合成验证，lpips_loss_weight=0.0，禁止含权重产物外发、打包、安装与再分发。
