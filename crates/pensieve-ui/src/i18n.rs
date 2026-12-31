//! Complete bilingual UI catalog and safe interpolation helpers.
//!
//! The catalog is deliberately data-only. Selecting a language changes the
//! process-local UI preference and never touches a project document or history.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Language {
    #[default]
    En,
    Zh,
}

impl Language {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::En => "en-US",
            Self::Zh => "zh-CN",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "en" | "en-US" | "EN" | "EN-US" => Some(Self::En),
            "zh" | "zh-CN" | "ZH" | "ZH-CN" => Some(Self::Zh),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Entry {
    pub key: &'static str,
    pub zh: &'static str,
    pub en: &'static str,
}

macro_rules! entries {
    ($(($key:literal, $zh:literal, $en:literal)),+ $(,)?) => {
        pub const CATALOG: &[Entry] = &[
            $(Entry { key: $key, zh: $zh, en: $en }),+
        ];
    };
}

entries![
    ("mode.inspect", "浏览", "Inspect"),
    ("mode.clean", "清理", "Clean"),
    ("mode.edit", "编辑", "Edit"),
    ("mode.train", "训练", "Train"),
    ("mode.animate", "运镜", "Animate"),
    ("dock.scene", "场景", "Scene"),
    ("dock.assets", "资产", "Assets"),
    ("dock.history", "历史", "History"),
    ("dock.search_placeholder", "筛选场景", "Filter scene"),
    ("dock.clear_search", "清空搜索", "Clear search"),
    ("dock.add_group_hint", "添加一个场景组", "Add a scene group"),
    ("dock.local_visibility", "本地可见性", "Local visibility"),
    (
        "dock.search_empty",
        "没有找到“{query}”",
        "No results for “{query}”"
    ),
    ("dock.history_empty", "暂无历史记录", "No history yet"),
    ("dock.add_group", "添加组", "Add group"),
    ("dock.project_history", "工程历史", "Project history"),
    ("dock.edit_run", "编辑运行", "Edit Run"),
    ("inspector.title", "检查器", "Inspector"),
    ("scene.overview", "场景概览", "Scene overview"),
    (
        "scene.selected_nodes",
        "已选 {count} 个节点",
        "{count} nodes selected"
    ),
    ("scene.node", "节点 #{id}", "Node #{id}"),
    ("scene.type", "类型 {kind}", "Type {kind}"),
    ("scene.name", "名称 {name}", "Name {name}"),
    ("scene.local", "本地 {value}", "Local {value}"),
    ("scene.effective", "生效 {value}", "Effective {value}"),
    ("scene.asset", "资产 #{id}", "Asset #{id}"),
    ("scene.source", "来源 {name}", "Source {name}"),
    ("scene.points", "点数 {count}", "Points {count}"),
    ("scene.sh", "SH 系数 {count}", "SH coefficients {count}"),
    ("scene.parameters", "参数 {bytes} B", "Parameters {bytes} B"),
    ("scene.visible", "可见", "Visible"),
    ("scene.hidden", "隐藏", "Hidden"),
    ("scene.type.group", "组", "Group"),
    ("scene.type.model", "模型", "Model"),
    ("scene.type.camera", "相机", "Camera"),
    ("scene.type.crop", "裁剪体", "Crop volume"),
    ("scene.menu.focus", "聚焦", "Focus"),
    ("scene.menu.new_group", "新建组", "New group"),
    ("scene.menu.duplicate", "复制", "Duplicate"),
    ("scene.menu.rename", "重命名", "Rename"),
    ("scene.menu.merge_selected", "合并所选", "Merge selected"),
    (
        "scene.menu.merge_hint",
        "需选中 2 个及以上高斯模型",
        "Select at least 2 Gaussian models"
    ),
    ("scene.menu.export_selected", "导出所选", "Export selected"),
    ("scene.menu.delete", "删除  ·  Del", "Delete  ·  Del"),
    ("scene.menu.import_model", "导入模型", "Import model"),
    ("scene.menu.expand_all", "全部展开", "Expand all"),
    ("scene.menu.collapse_all", "全部折叠", "Collapse all"),
    (
        "scene.action_unavailable",
        "该场景操作尚未接入，未作任何修改。",
        "This scene action is not available yet and made no changes."
    ),
    ("drawer.timeline", "时间轴", "Timeline"),
    ("drawer.histogram", "数据直方图", "Splat Data"),
    ("drawer.jobs", "任务与训练曲线", "Jobs & Curves"),
    ("overlay.centers", "点中心模式", "Centers"),
    ("overlay.xray", "穿透拾取", "X-Ray Pick"),
    ("overlay.wipe", "前后对比", "Split Wipe"),
    ("modifier.stack", "非破坏性修改器栈", "Modifier Stack"),
    ("modifier.bake", "烘焙为新资产", "Bake Asset"),
    ("modifier.retrain", "发起再训练分支", "Branch Retrain"),
    ("project.saved", "已保存", "Saved"),
    ("project.dirty", "未保存改动", "Unsaved"),
    ("project.saving", "异步保存中…", "Saving…"),
    ("project.readonly", "只读", "Read-Only"),
    ("project.new", "新建工程", "New Project"),
    ("project.open", "打开工程", "Open Project"),
    ("project.save", "保存工程", "Save Project"),
    ("project.save_as", "另存为", "Save As"),
    ("project.recent", "最近打开", "Recent Projects"),
    ("project.copy_path", "复制路径", "Copy Path"),
    ("vram.lite", "轻量 2G", "Lite 2G"),
    ("vram.std", "标准 4G", "Std 4G"),
    ("vram.pro", "专业 8G", "Pro 8G"),
    ("vram.custom", "自定义", "Custom"),
    ("vram.lite_short", "轻", "Lite"),
    ("vram.std_short", "标", "Std"),
    ("vram.pro_short", "专", "Pro"),
    ("vram.custom_short", "自", "Custom"),
    ("top.vram_health", "显存健康", "VRAM health"),
    ("top.vram_unavailable", "不可用", "Unavailable"),
    ("top.vram_gpu", "GPU", "GPU"),
    ("top.vram_host", "主机", "Host"),
    (
        "top.vram_reserved_b5b6",
        "B5/B6 数据位预留",
        "B5/B6 data slots reserved"
    ),
    (
        "export.contract_notice",
        "PLY/SOG 为交付交换格式，不含稳定点 ID 与优化器动量；需断点续训请保存 `.pensieve` 工程。",
        "PLY/SOG are delivery formats without stable point IDs or optimizer state. Save a `.pensieve` project to resume training."
    ),
    ("export.title", "导出", "Export"),
    ("export.ply", "标准二进制 PLY", "Binary PLY"),
    ("export.sog", "SOG 模型", "SOG Model"),
    ("export.start", "开始导出", "Start Export"),
    ("export.cancel", "取消导出", "Cancel Export"),
    ("state.loading", "正在加载…", "Loading…"),
    ("state.ready", "就绪", "Ready"),
    ("state.paused", "已暂停", "Paused"),
    ("state.running", "运行中", "Running"),
    ("state.completed", "已完成", "Completed"),
    ("state.canceled", "已取消", "Canceled"),
    ("state.retry", "重试", "Retry"),
    (
        "camera.fly_hint",
        "飞行：WASD 移动，Q/E 升降，Shift 速度 ×3",
        "Fly: WASD move, Q/E rise/fall, Shift speed ×3"
    ),
    ("camera.speed", "速度 {speed}×", "Speed {speed}×"),
    ("loading.reading", "读取中", "Reading"),
    ("loading.converting", "转换中", "Converting"),
    ("loading.uploading", "上传中", "Uploading"),
    ("loading.indexing", "建立索引中", "Indexing"),
    ("loading.cancelling", "正在安全取消…", "Cancelling safely…"),
    ("loading.cancel", "取消", "Cancel"),
    ("loading.completed", "加载完成", "Import complete"),
    ("state.no_project", "尚未打开工程", "No project open"),
    ("state.empty_scene", "场景为空", "Scene is empty"),
    (
        "error.generic",
        "操作失败，请重试。",
        "The operation failed. Try again."
    ),
    (
        "error.open_project",
        "无法打开工程：{path}",
        "Could not open project: {path}"
    ),
    (
        "error.save_project",
        "无法保存工程：{path}",
        "Could not save project: {path}"
    ),
    (
        "error.font_unavailable",
        "中文字体不可用，已回退到英文界面。",
        "CJK font unavailable. Falling back to English UI."
    ),
    (
        "error.font_invalid",
        "系统字体无效，已安全忽略。",
        "Invalid system font was safely ignored."
    ),
    (
        "error.preference_invalid",
        "界面偏好无效，已恢复默认值。",
        "Invalid UI preferences. Defaults were restored."
    ),
    (
        "error.preference_unreadable",
        "无法读取界面偏好，已恢复默认值。",
        "UI preferences could not be read. Defaults were restored."
    ),
    (
        "error.path_unrenderable",
        "路径包含无法直接显示的字符，请复制转义文本。",
        "The path contains unrenderable characters. Copy the escaped text."
    ),
    (
        "tooltip.language",
        "切换界面语言，不修改工程内容。",
        "Switch the UI language without changing project content."
    ),
    (
        "tooltip.copy_path",
        "复制原始路径的安全转义展示。",
        "Copy a safe escaped rendering of the original path."
    ),
    (
        "tooltip.unsaved",
        "工程有未保存改动。",
        "The project has unsaved changes."
    ),
    (
        "tooltip.readonly",
        "只读模式不会写入工程。",
        "Read-only mode does not write to the project."
    ),
    (
        "tooltip.font_fallback",
        "按平台使用受信系统字体作为中文回退。",
        "Use a trusted platform system font for CJK fallback."
    ),
    ("action.ok", "确定", "OK"),
    ("action.close", "关闭", "Close"),
    ("action.back", "返回", "Back"),
    ("action.reset", "重置", "Reset"),
    ("action.copy", "复制", "Copy"),
    ("action.language_zh", "中文", "Chinese"),
    ("action.language_en", "English", "English"),
    ("numeric.mixed", "混合值", "Mixed values"),
    ("numeric.invalid", "数值无效", "Invalid number"),
    ("numeric.readonly", "只读值", "Read-only value"),
    ("numeric.reset_default", "复位默认", "Reset default"),
    ("numeric.copy_current", "复制当前值", "Copy current value"),
    ("numeric.copy_xyz", "复制 XYZ", "Copy XYZ"),
    ("numeric.paste_triple", "粘贴三元组", "Paste XYZ tuple"),
    ("hud.focus", "聚焦  F", "Focus  F"),
    ("hud.reset", "复位  Home", "Reset  Home"),
    ("hud.front", "前视", "Front"),
    ("hud.top", "顶视", "Top"),
    ("hud.right", "右视", "Right"),
    ("hud.isometric", "等轴测", "Isometric"),
    ("hud.axis_x", "X 轴", "X axis"),
    ("hud.axis_y", "Y 轴", "Y axis"),
    ("hud.axis_z", "Z 轴", "Z axis"),
];

pub fn entry(key: &str) -> Option<&'static Entry> {
    CATALOG.iter().find(|entry| entry.key == key)
}

pub fn text(key: &str, language: Language) -> Option<&'static str> {
    entry(key).map(|entry| match language {
        Language::En => entry.en,
        Language::Zh => entry.zh,
    })
}

/// Substitute `{name}` placeholders without interpreting any other syntax.
pub fn format(key: &str, language: Language, values: &[(&str, &str)]) -> Option<String> {
    let mut output = text(key, language)?.to_owned();
    for (name, value) in values {
        output = output.replace(&format!("{{{name}}}"), value);
    }
    Some(output)
}

/// Verify the hard catalog invariants used by tests and admission tooling.
pub fn validate_catalog() -> Result<(), String> {
    let mut keys = BTreeSet::new();
    for entry in CATALOG {
        if !keys.insert(entry.key) {
            return Err(format!("duplicate key {}", entry.key));
        }
        if placeholders(entry.zh) != placeholders(entry.en) {
            return Err(format!("placeholder mismatch for {}", entry.key));
        }
    }
    Ok(())
}

fn placeholders(value: &str) -> BTreeSet<String> {
    let mut result = BTreeSet::new();
    let mut rest = value;
    while let Some(start) = rest.find('{') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('}') else { break };
        result.insert(after[..end].to_owned());
        rest = &after[end + 1..];
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_placeholders_are_equal() {
        validate_catalog().unwrap();
        let keys: BTreeSet<_> = CATALOG.iter().map(|entry| entry.key).collect();
        assert_eq!(keys.len(), CATALOG.len());
        for entry in CATALOG {
            assert_eq!(
                placeholders(entry.zh),
                placeholders(entry.en),
                "{}",
                entry.key
            );
        }
    }

    #[test]
    fn interpolation_and_language_switch_are_local() {
        assert_eq!(
            format("error.open_project", Language::Zh, &[("path", "x")]),
            Some("无法打开工程：x".into())
        );
        assert_eq!(text("project.dirty", Language::En), Some("Unsaved"));
        assert_eq!(text("project.dirty", Language::Zh), Some("未保存改动"));
    }
}
