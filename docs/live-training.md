# Studio 训练预览（#133）

在 Studio 的工具栏打开 Training。默认构建会显示 LPIPS 权重限制，并禁用 Start。按[本机准入](build-admission.md)核验的 internal-training 构建仅限事项 173 许可的 synthetic-97。在同一设备运行 Brush SplatTrainer，固定四点、SH0、32×32 渐变目标，最多 30,000 步。LPIPS 权重系数为零，不加载权重。此入口不接收用户文件或重建交接，不允许对外分发含权重构建。

- Start 创建独立的 TrainingSession 和训练线程。Pause 等待已派发的一步完成后不再派步，仍可拖动与缩放。Resume 接着训练。Stop 保留已完成预览，Cancel 丢弃预览。关闭面板会终止活动会话并收回线程。新会话等待旧工作线程退出。
- 一次只派发一张 #132 票据。每个步边界先检查最新相机，持续输入可使训练让步。静止时从上次预览完成算起至少间隔 125 ms 才请求新模型。中间模型采用已提交 GPU 参数的只读视图，Brush Packed 输出在 GPU 内写入 640×360 原生纹理。窗口按比例绘制。
- 成功帧携带请求所用的相机、已完成步号、模型修订号、本步优化使用的损失及从训练开始到该步完成的单调耗时（含暂停）。无遥测显示破折号。新请求和渲染失败均保留可用帧。迟到回调不能回退已发布序号。
- 一张待取完成帧，固定三张原生纹理。绘制和队列完成回调持有租约。没有空闲纹理就推迟渲染，仅保存最新位姿与步信息。

## 无窗复验

默认构建在 Apple Silicon 上运行 `PENSIEVE_METAL=training cargo test --offline --locked --target aarch64-apple-darwin -p pensieve-studio --test metal`，检查禁用状态。仅在独立的 internal-training 目录通过 synthetic-97 准入、隔离与载荷核验后，以相同环境变量执行清单内的 Studio metal 测试程序，操作实际按钮、停读三次、统计十秒内不同步的绘制完成、暂停旋转、恢复拖动、取消和重开。测试只在计时窗口外回读离屏 UI 中央小块用于像素变化断言。该频率不代表屏幕呈现帧率。

另按 [P0 #105](yield-scheduling.md) 独立复测百万点拖动、让步与松手恢复。两个夹具的数据量、完成条件和时钟各自独立。
