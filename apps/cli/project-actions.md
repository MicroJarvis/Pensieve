# 本机工程往返（#181）

Studio 顶栏打开 **Project actions**，填写工程目录和单条 JSON，检查按钮上的动作名称再单击执行。面板同步使用 Studio 已注册的 Metal 设备。CLI 执行 `pensieve-cli project apply PATH ACTION.json`，PATH 是同一个 .pensieve 入口。命令成功返回一行 JSON，失败返回非零退出码。两个入口共用相同的动作结构。工程检查、回退选择和只读诊断仍可用原有 Project 面板或 project check / project recover。

下面每行是一次动作。新建时 PATH 尚不存在。输入目录包含 Reconstruction::to_json 的 reconstruction.json、#168 Sampling 的 sampling.json、记录 [点数, SH 系数数] 的 shape.json 和 #158 encode_bake 的 gaussians.f32。图像和遮罩按清单里的相对路径放在同一目录。仅用于既有 synthetic-128 本机合成验证范围。

~~~json
{"action":"create","input":"/tmp/inputs","project_id":"review","name":"Review","run":10,"asset":100,"steps":8}
{"action":"train","run":10,"asset":100,"branch":"root-10","cursor":0,"from":0,"to":2,"seed":128,"end":1e-6,"edits":[{"select":1},"undo"]}
{"action":"save_as","destination":"/tmp/review-copy"}
~~~

另存从已发布快照建立独立的目录。新目录须不存在，内部包含 project.pensieve、同名代次目录和重定位的媒体。为保留检查点绑定，工程 ID 不变，副本只继承当前代及其完整编辑历史与所有检查点。媒体索引沿用 #168 的绝对根目录。若需换位置，再次另存。后续动作的 PATH 可换成 /tmp/review-copy/project.pensieve。

~~~json
{"action":"open","generation":1}
{"action":"train","run":10,"asset":100,"branch":"root-10","cursor":0,"from":2,"to":3,"seed":128,"end":1e-6,"auto":true,"edits":["redo"]}
{"action":"train","run":10,"asset":100,"branch":"root-10","cursor":0,"from":2,"to":6,"seed":128,"end":1e-6}
{"action":"branch","source":10,"step":2,"cursor":1,"run":20,"asset":200,"translate":[0.1,0,0],"seed":128,"end":1e-6}
{"action":"train","run":20,"asset":200,"branch":"edit-20","cursor":2,"from":0,"to":8,"seed":128}
{"action":"train","run":10,"asset":100,"branch":"root-10","cursor":0,"from":2,"to":8,"seed":128,"end":1e-6}
{"action":"export","run":20,"step":8,"output":"/tmp/review-export","sog_version":2}
~~~

- Open 显式选择健康代，选上一代会按 #174 实施回退。先检查候选，不自动接受损坏代。每次新建训练使用 from=0。之后选择已发布步点和该步记录的 cursor，不能用当前编辑的游标冒充另一步。preview=true 仅计算。audit=true 输出原始 PCTX 和逐步更新，只用于小规模本机审计。新增位置记录只对经本动作发布的检查点可用，既有 #179 文件继续使用 checkpoint list / resume。
- 首次训练发布的固定拓扑结果成为实例 1 的编辑来源。Branch 在 #162 复演该步，核对模型、矩和统计，用 #164 的来源引用绑定实例，添加位移并撤销和重做后烘焙。当前工作流支持一对父子 Run。子 Run 沿用封存调度。子分支激活后，父 Run 可从历史步独立续训，保持子分支的场景与游标。训练使用 #180 的逐步屏障，跨增密仅在 internal-training 的合成初模和每次训练均传入 replace=4 时按 #180 检查。
- CLI 的 --interactive 供需要取消或检查回执的客户端使用。训练首批写完后 stderr 发出 writing，输入一行 continue 才继续发布。持久化确认后发出 saved，输入换行或 EOF 结束。普通调用直接执行。auto=true 经 #174 保存协调器发布自动恢复点。
- 导出写入新目录，回读 model.ply 与 model.sog 并报告各分量误差。SOG 版本显式指定 2 或 3。若回读旋转误差超过 1.2°，返回 sog_rotation 并丢弃本次暂存。SOG v2 在本例 SH1 资产上满足误差限制。PLY 和 SOG 都不能用于精确续训。

在 macOS 运行 cargo test --workspace --test project_roundtrip_metal --features internal-training -- --test-threads=1 --nocapture。默认构建去掉特性选项。P181_OUTPUT 可指向树外尚不存在的证据目录。测试通过真实 CLI 和新进程中的 egui 点击驱动同一个 Studio 面板，使用 Python 3.10+ 标准库逐项审计。
