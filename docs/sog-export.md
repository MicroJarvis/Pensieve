# SOG 导出与导入

`pensieve-application` 继续接受旧的 `export_path` 字段作为 PLY 输出路径。新增 `sog_path` 可启用 SOG 输出，`sog_version` 可选为 `2` 或 `3`，省略时使用 v3。仅填写 `sog_path` 会只输出 SOG，同时填写两个路径会从同一份训练终态快照输出两种格式。

```json
{
  "photos": "照片目录",
  "output_dir": "结果目录",
  "steps": 3,
  "sog_path": "step-3.sog",
  "sog_version": 3
}
```

相对路径以 `output_dir` 为基准。PLY 的旧默认值仍是 `model.ply`。SOG 和 PLY 发布均使用本任务临时文件和无覆盖提交，目标已经存在、取消或编码失败时会保留原目标并清理本任务临时文件。

CLI 的 `inspect` 与 `render` 按 `.ply` 或 `.sog` 后缀选择读取器。Studio 的主窗口拖拽提示、异步导入和训练结果栏均接受 `.sog`，坏包错误会显示在导入状态行。
