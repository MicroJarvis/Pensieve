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
    ("exit.title", "离开工作台", "Leave workbench"),
    (
        "exit.unsaved",
        "当前工程有未保存改动。",
        "This project has unsaved changes."
    ),
    (
        "exit.active_task",
        "仍有任务未完成，请选择如何处理。",
        "A task is still running. Choose how to proceed."
    ),
    ("exit.save_leave", "保存并离开", "Save and leave"),
    ("exit.discard_leave", "放弃改动并离开", "Discard and leave"),
    ("exit.cancel", "取消", "Cancel"),
    (
        "exit.save_readonly",
        "只读工程无法保存，请使用另存为。",
        "Read-only projects cannot be saved. Use Save As."
    ),
    (
        "exit.save_busy",
        "保存正在进行中，请稍候。",
        "A save is already in progress. Please wait."
    ),
    (
        "exit.save_missing_path",
        "工程没有可写入的磁盘路径。",
        "The project has no writable disk path."
    ),
    (
        "exit.save_failed",
        "保存失败，工程和当前场景保持不变。",
        "Save failed. The project and current scene were left unchanged."
    ),
    (
        "exit.task_active",
        "任务未完成。",
        "The task is not finished."
    ),
    (
        "exit.safe_checkpoint_failed",
        "训练尚未安全落盘，窗口保持打开。",
        "Training could not be safely checkpointed. The window remains open."
    ),
    ("picker.model", "3DGS 模型", "3DGS model"),
    ("picker.project", "Pensieve 工程", "Pensieve project"),
    ("picker.video", "视频", "Video"),
    (
        "picker.model_error",
        "模型入口只接受 .ply 或 .sog 文件。",
        "Choose a .ply or .sog file."
    ),
    (
        "picker.project_error",
        "工程入口只接受 .pensieve、project.json 或含 project.json 的目录。",
        "Choose a .pensieve project or project.json."
    ),
    (
        "picker.media_error",
        "媒体入口只接受照片目录或视频文件，当前选择已拒收。",
        "Choose a photo folder or video file."
    ),
    (
        "picker.media_pending",
        "照片/视频重建配置向导尚未接入（Phase 2），未创建任务或修改场景。",
        "Media setup is planned for Phase 2. No tasks or scene changes were made."
    ),
    (
        "picker.unavailable",
        "文件选择器当前不可用，请拖入受支持的文件或目录。",
        "File picker unavailable. Drop a supported file or folder."
    ),
    (
        "picker.denied",
        "文件选择器被系统拒绝，请检查权限后重试。",
        "File selection denied. Check permissions and try again."
    ),
    ("menu.files", "工程", "Project files"),
    (
        "loading.toast",
        "加载完成 {file} · {points} 个点",
        "Import complete {file} · {points} points"
    ),
    ("welcome.darkroom", "光学暗房", "Optical darkroom"),
    (
        "welcome.drop",
        "拖入模型、照片或工程",
        "Drop a model, photos or a project"
    ),
    (
        "welcome.drop_formats_hint",
        "拖入 3DGS PLY、SOG、照片文件夹或视频",
        "Drop a 3DGS PLY, SOG, photo folder, or video"
    ),
    (
        "welcome.formats",
        ".ply / .sog / 照片文件夹 / 视频 / .pensieve",
        ".ply / .sog / photo folder / video / .pensieve"
    ),
    ("welcome.open", "打开文件…", "Open file…"),
    ("welcome.begin", "从一个清晰的入口开始", "Get started"),
    (
        "welcome.model",
        "导入 3DGS 模型\n.ply / .sog\n导入为当前场景新资产",
        "Import a 3DGS model\n.ply / .sog\nAdd to this scene"
    ),
    (
        "welcome.media",
        "照片 / 视频重建\n照片目录 / 视频\n进入重建与训练配置",
        "Photo / video reconstruction\nPhoto folder / video\nConfigure training"
    ),
    (
        "welcome.project",
        "恢复 Pensieve 工程\n.pensieve / project.json\n打开工程工作区",
        "Restore a Pensieve project\n.pensieve / project.json\nOpen workspace"
    ),
    ("welcome.video", "视频文件", "Video file"),
    ("project.properties", "工程属性", "Project Properties"),
    ("project.failed", "保存失败", "Save failed"),
    ("project.untitled", "未命名工程", "Untitled project"),
    (
        "project.local",
        "本地工程，尚未保存到磁盘",
        "Local project, not saved to disk yet"
    ),
    (
        "project.readonly_hint",
        "当前为只读模式，请使用另存为",
        "Read-only mode. Please use Save As."
    ),
    (
        "project.busy",
        "保存期间不可重复操作",
        "Wait for the current save to finish."
    ),
    (
        "project.missing_save",
        "请先新建工程或导入模型再保存",
        "Create a project or import a model before saving."
    ),
    (
        "project.missing_copy",
        "请先打开工程或导入模型再另存为",
        "Open a project or import a model before saving a copy."
    ),
    (
        "project.missing_info",
        "打开工程后可查看工程属性",
        "Open a project to view its properties."
    ),
    (
        "project.recent_hint",
        "最近工程列表尚未开放",
        "Recent projects are not available yet."
    ),
    ("project.welcome", "返回欢迎页", "Return to Welcome"),
    (
        "project.discard",
        "放弃未保存的改动并继续？",
        "Discard unsaved changes and continue?"
    ),
    ("project.discard_confirm", "放弃改动", "Discard changes"),
    (
        "project.path",
        "工程目录（.pensieve）",
        "Project directory (.pensieve)"
    ),
    (
        "project.destination",
        "请输入新的 .pensieve 目录路径，已有目录不会被替换。",
        "Enter a new .pensieve directory path. Existing directories will be preserved."
    ),
    ("project.browse", "浏览…", "Browse…"),
    (
        "project.open_failed",
        "无法打开此工程，请核对路径或使用工程恢复。",
        "Cannot open this project. Check the path or use project recovery."
    ),
    (
        "project.save_failed",
        "无法保存，请检查权限、磁盘空间或另存到新目录。",
        "Could not save. Check permissions and disk space or save to a new directory."
    ),
    (
        "project.save_busy",
        "已有保存正在进行，请等待完成后再保存。",
        "A save is already running. Wait for it to finish before saving again."
    ),
    (
        "project.save_cancelled",
        "保存已取消，当前文档仍保持未保存状态。",
        "Save cancelled. The current document remains unsaved."
    ),
    ("project.cancel_save", "取消保存", "Cancel save"),
    (
        "project.save_staging",
        "暂存中 {completed}/{total}",
        "Staging {completed}/{total}"
    ),
    ("project.save_staging_indeterminate", "暂存中", "Staging"),
    (
        "project.save_committing",
        "提交中 {completed}/{total}",
        "Committing {completed}/{total}"
    ),
    (
        "project.save_published",
        "已发布 {completed}/{total}",
        "Published {completed}/{total}"
    ),
    (
        "project.durability_unknown",
        "磁盘同步状态未知，工程仍保持打开。请重试、另存为或检查磁盘。",
        "Disk durability is unknown. The project stays open. Retry, use Save As, or check the disk."
    ),
    (
        "project.disk_full",
        "磁盘空间不足，工程仍保持打开。请释放空间或另存为。",
        "The disk is full. The project stays open. Free space or use Save As."
    ),
    (
        "project.write_failed",
        "写入失败，工程和当前场景保持不变。请重试或另存为。",
        "The write failed. The project and current scene remain unchanged. Retry or use Save As."
    ),
    (
        "project.migration_required",
        "这是 v1 工程。请选择迁移到新目录，原目录不会被静默改写。",
        "This is a v1 project. Choose a migration copy. The original directory will not be changed silently."
    ),
    (
        "project.migration_copy",
        "迁移副本",
        "Create migration copy"
    ),
    (
        "project.migration_destination",
        "迁移副本将写入源目录旁的新 .pensieve 目录，原目录不会被修改。",
        "A new .pensieve directory will be written beside the source. The original will not be changed."
    ),
    (
        "project.migration_exists",
        "迁移目标已存在，请选择其他目录后重试。",
        "The migration destination already exists. Choose another directory and retry."
    ),
    ("project.overwrite_title", "确认覆盖", "Confirm overwrite"),
    (
        "project.overwrite_body",
        "目标工程已存在。确认后仅在能够取得系统写锁时写入，无法取得锁时保留原工程。",
        "The destination already exists. Writing proceeds only after acquiring its system write lock. The original is preserved when the lock cannot be acquired."
    ),
    ("project.overwrite_confirm", "确认覆盖", "Overwrite"),
    ("project.recovery_title", "工程恢复", "Project recovery"),
    (
        "project.recovery_read_only",
        "没有已验证的版本，只能只读查看。",
        "No verified generation. Read only."
    ),
    (
        "project.recovery_current_missing",
        "当前版本不可用，恢复操作会替换工程指针。",
        "Current version unavailable. Recovering replaces the project pointer."
    ),
    (
        "project.recovery_autosave",
        "发现自动保存版本，请选择要打开的版本。",
        "An autosave is available. Choose which version to open."
    ),
    (
        "project.recovery_previous_hint",
        "恢复旧版本会使它成为当前版本，打开当前版本会保留两个版本。",
        "Recovering a previous version makes it current. Opening current leaves both versions in place."
    ),
    ("project.recovery_autosave_label", "自动保存", "Autosave"),
    (
        "project.recovery_close_label",
        "关闭时保存",
        "Saved on close"
    ),
    (
        "project.recovery_manual_label",
        "手动 · 稳定",
        "Manual · stable"
    ),
    ("project.recovery_legacy_label", "旧版本", "Legacy"),
    ("project.recovery_time_unknown", "时间未知", "Time unknown"),
    ("project.recovery_current_label", "当前", "Current"),
    ("project.recovery_previous_label", "旧版本", "Previous"),
    ("project.recovery_verified", "已验证", "Verified"),
    (
        "project.recovery_candidate",
        "第 {generation} 代 · {source} · {state}",
        "Generation {generation} · {source} · {state}"
    ),
    (
        "project.recovery_cancel",
        "取消并保持原样",
        "Cancel and keep files"
    ),
    (
        "project.recovery_failed",
        "恢复失败，工程文件保持原样。",
        "Recovery failed. Project files were left unchanged."
    ),
    (
        "project.recovery_open_current",
        "打开当前版本",
        "Open current"
    ),
    (
        "project.recovery_previous",
        "恢复旧版本",
        "Recover previous"
    ),
    ("project.busy_title", "工程正在使用", "Project is in use"),
    (
        "project.busy_body",
        "另一个 Studio 实例持有写锁。请选择只读固定代、克隆独立副本或取消。",
        "Another Studio instance holds the write lock. Choose a pinned read-only generation, an independent clone, or cancel."
    ),
    (
        "project.busy_readonly",
        "只读固定代",
        "Pinned read-only generation"
    ),
    ("project.busy_clone", "克隆可写副本", "Clone writable copy"),
    ("project.busy_cancel", "取消", "Cancel"),
    (
        "project.clone_failed",
        "克隆失败，原工程和写锁保持不变。",
        "Clone failed. The original project and write lock were left unchanged."
    ),
    (
        "project.media_reconnect_title",
        "重新连接媒体",
        "Reconnect media"
    ),
    (
        "project.media_reconnect_body",
        "发现 {count} 个缺失或已变化的图片 / Mask。请选择新的媒体根目录，匹配会按内容哈希验证。",
        "Found {count} missing or changed image or mask files. Choose a new media root. Matches are verified by content hash."
    ),
    (
        "project.media_reconnect_pick",
        "选择媒体根目录",
        "Choose media root"
    ),
    (
        "project.media_reconnect_cancel",
        "取消并保持原映射",
        "Cancel and keep mappings"
    ),
    (
        "project.media_reconnect_pending",
        "正在选择媒体根目录",
        "Media root selection is in progress"
    ),
    (
        "project.media_reconnect_failed",
        "媒体重连失败，请按新数据集重新导入。",
        "Media reconnect failed. Import a new dataset instead."
    ),
    (
        "project.remount_source_missing",
        "重新挂载前未找到源模型或版本。当前场景、节点和历史保持不变。",
        "The source model or version is missing. The current scene, nodes, and history were left unchanged."
    ),
    (
        "project.remount_checksum_failed",
        "源模型或高斯块校验失败。当前场景、节点和历史保持不变。",
        "The source model or Gaussian chunk checksum failed. The current scene, nodes, and history were left unchanged."
    ),
    (
        "project.remount_failed",
        "重新挂载失败。当前场景、节点和历史保持不变。",
        "GPU remount failed. The current scene, nodes, and history were left unchanged."
    ),
    ("runs.title", "训练运行与分支", "Training runs and branches"),
    ("runs.id", "运行 {id}", "Run {id}"),
    (
        "runs.empty",
        "当前工程没有训练运行。",
        "This project has no training runs."
    ),
    ("runs.branch", "分支 {branch}", "Branch {branch}"),
    ("runs.parent", "父 Run {parent}", "Parent run {parent}"),
    ("runs.checkpoints", "检查点 {steps}", "Checkpoints {steps}"),
    ("runs.fixed_topology", "固定拓扑", "Fixed topology"),
    ("runs.exact_resume", "精确续训", "Exact resume"),
    ("runs.damaged", "已损坏", "Damaged"),
    (
        "runs.archived",
        "已封存，只能派生分支",
        "Archived, derive branches only"
    ),
    ("runs.active", "可继续训练", "Available for training"),
    ("runs.inspect", "只读检查", "Inspect read-only"),
    (
        "runs.read_only",
        "Run 检查不会修改场景。",
        "Run inspection never edits the scene."
    ),
    (
        "runs.damaged_checkpoints",
        "损坏检查点：{steps}",
        "Damaged checkpoints: {steps}"
    ),
    ("runs.ancestry", "血缘：{chain}", "Lineage: {chain}"),
    ("runs.resume", "继续训练", "Resume training"),
    (
        "runs.resume_loaded",
        "已加载 Run {id} 的检查点 {step}，训练面板已启动。",
        "Loaded checkpoint {step} from Run {id}; the training panel is ready."
    ),
    (
        "runs.resume_failed",
        "检查点续训加载失败，原工程保持不变。",
        "Checkpoint resume could not be loaded. The project is unchanged."
    ),
    (
        "runs.no_checkpoint",
        "没有可验证的检查点",
        "No verified checkpoint is available"
    ),
    (
        "runs.archived_resume_blocked",
        "已封存 Run 不能原地续训，请派生新分支。",
        "Archived runs cannot resume in place. Derive a new branch."
    ),
    ("runs.derive_branch", "派生新分支", "Derive new branch"),
    (
        "runs.derive_branch_hint",
        "从只读检查点派生新分支，不修改已封存 Run。",
        "Derive a new branch from the read-only checkpoint without changing the archived run."
    ),
    (
        "runs.derive_branch_created",
        "已派生分支 {id}",
        "Derived branch {id}"
    ),
    (
        "runs.derive_branch_failed",
        "派生分支失败，已封存 Run 保持不变。",
        "Branch derivation failed. The archived run is unchanged."
    ),
    (
        "runs.exact_resume_static_blocked",
        "PLY/SOG 是静态导出，不能作为精确续训输入。",
        "PLY/SOG are static exports and cannot be used as exact training resume inputs."
    ),
    (
        "runs.static_export_resume",
        "以 PLY/SOG 精确续训",
        "Resume exactly from PLY/SOG"
    ),
    (
        "dock.history_redo_disabled",
        "当前无法重做",
        "Redo is currently unavailable"
    ),
    ("project.recovery_damaged", "已损坏", "Damaged"),
    ("project.recovery_inspect", "只读检查", "Inspect read-only"),
    ("project.open_title", "打开工程", "Open project"),
    (
        "project.path_hint",
        ".pensieve 工程目录路径",
        "Path to .pensieve directory"
    ),
    (
        "project.path_required",
        "请输入工程路径",
        "Enter a project path"
    ),
    ("project.check", "检查工程", "Check project"),
    (
        "project.read_only_diagnostics",
        "只读诊断",
        "Read-only diagnostics"
    ),
    ("project.back", "返回", "Back"),
    ("project.editor_title", "工程", "Project"),
    ("project.undo", "撤销", "Undo"),
    ("project.redo", "重做", "Redo"),
    ("project.close", "关闭工程", "Close project"),
    (
        "project.invalid_name",
        "关闭前请输入有效的工程名称。",
        "Enter a valid project name before closing."
    ),
    (
        "project.saving_generation",
        "正在保存 #{id}",
        "Saving #{id}"
    ),
    (
        "project.autosave_hint",
        "每 30 秒自动保存。关闭时创建恢复点，保存会创建稳定版本。",
        "Autosave every 30 seconds. Closing saves a recovery point. Save creates a stable version."
    ),
    (
        "project.unsupported",
        "此工程含本视图无法完整复制的数据，请使用工程工具。",
        "This view cannot copy all project data. Use the project tools."
    ),
    (
        "project.loaded",
        "工程已打开，可在工程工具中查看场景及历史。",
        "Project opened. Use project tools to inspect its scene and history."
    ),
    (
        "project.generation",
        "修订 {revision}",
        "Revision {revision}"
    ),
    (
        "project.import_busy",
        "请等待导入完成",
        "Wait for import to finish."
    ),
    ("menu.project", "工程", "Project"),
    ("menu.actions", "工程操作", "Project actions"),
    ("menu.import", "导入", "Import"),
    ("menu.media", "导入照片或视频", "Import photos or video"),
    ("menu.photos", "照片 / 视频训练", "Train photos / video"),
    ("menu.inspect", "检查重建", "Inspect reconstruction"),
    ("menu.training", "训练", "Training"),
    (
        "menu.busy",
        "当前任务进行中，请稍候。",
        "A task is in progress. Please wait."
    ),
    (
        "photos.drop_hint",
        "拖入照片目录、视频或 job.json",
        "Drop a photo folder, video, or job.json"
    ),
    ("photos.input", "照片 / 视频", "Photos / Video"),
    ("photos.output_folder", "输出目录", "Output folder"),
    ("photos.ply_path", "PLY 路径", "PLY path"),
    ("photos.sog_path", "SOG 路径", "SOG path"),
    (
        "photos.max_frames",
        "视频帧上限（3-64）",
        "Max video frames (3-64)"
    ),
    (
        "photos.max_frames_hint",
        "在完整视频时长内均匀采样 3 到 64 帧（默认 32）。",
        "Uniformly sample 3 to 64 frames across the full video duration (default 32)."
    ),
    ("photos.steps", "步数", "Steps"),
    ("photos.steps_presets", "步数预设", "Step presets"),
    (
        "photos.path_hint",
        "相对导出路径使用输出目录，已有文件会保留。",
        "Relative export paths use the output folder. Existing files are preserved."
    ),
    ("photos.solve", "求姿并训练", "Solve and train"),
    ("photos.close", "关闭", "Close"),
    (
        "photos.browse",
        "返回浏览 / 最小化",
        "Back to browse / Minimize"
    ),
    ("photos.stop_close", "停止并关闭", "Stop and close"),
    (
        "photos.cancel_requested",
        "取消已提交",
        "Cancellation already requested"
    ),
    (
        "photos.confirm_disabled",
        "任务已取消，无法确认。",
        "The task was cancelled and cannot be confirmed."
    ),
    ("photos.pause", "暂停", "Pause"),
    ("photos.resume", "继续", "Resume"),
    ("photos.stop", "停止", "Stop"),
    ("photos.cancel", "取消", "Cancel"),
    ("photos.cancelling", "正在取消…", "Cancelling…"),
    (
        "photos.locked_edit_ready",
        "快照已锁定 · 只读编辑视图已就绪",
        "Snapshot locked · read-only edit view ready"
    ),
    (
        "photos.locked_edit_inspect",
        "只读检查框选",
        "Inspect selection read-only"
    ),
    (
        "photos.locked_edit_inspect_disabled",
        "锁定照片快照仅支持只读检查",
        "Locked photo snapshots only support read-only inspection"
    ),
    (
        "photos.locked_edit_step",
        "有效步 {step}",
        "Effective step {step}"
    ),
    (
        "photos.locked_edit_points",
        "点数 {count}",
        "Points {count}"
    ),
    ("photos.stage.config", "配置", "Config"),
    ("photos.stage.extracting", "抽取帧", "Extracting frames"),
    ("photos.stage.preparing", "准备中", "Preparing"),
    ("photos.stage.solving", "求姿中", "Solving"),
    ("photos.stage.inspecting", "检查中", "Inspecting"),
    ("photos.stage.training", "训练中", "Training"),
    ("photos.stage.paused", "已暂停", "Paused"),
    ("photos.stage.evaluating", "评估中", "Evaluating"),
    ("photos.stage.exporting", "导出中", "Exporting"),
    ("photos.stage.finished", "已完成", "Finished"),
    (
        "photos.inspection_ready",
        "求姿结果已准备好，请先检查。",
        "Reconstruction is ready for review."
    ),
    (
        "photos.confirm_inspection",
        "确认求姿结果并训练",
        "Confirm reconstruction and train"
    ),
    (
        "photos.reason_missing_input",
        "请选择照片目录或视频文件。",
        "Choose a photo folder or video file."
    ),
    (
        "photos.reason_input",
        "请选择照片目录或受支持的视频文件。",
        "Choose a photo folder or supported video file."
    ),
    (
        "photos.reason_output",
        "输出目录不能为空。",
        "Output folder is required."
    ),
    (
        "photos.reason_output_absolute",
        "输出目录必须是绝对路径，请填写完整路径或先选择绝对路径输入。",
        "Output folder must resolve to an absolute path."
    ),
    (
        "photos.reason_steps",
        "步数必须大于 0。",
        "Steps must be greater than 0."
    ),
    (
        "photos.reason_sog_version",
        "SOG 版本必须是 2 或 3。",
        "SOG version must be 2 or 3."
    ),
    (
        "photos.reason_max_frames",
        "视频帧上限必须在 3 到 64 之间。",
        "The video frame limit must be between 3 and 64."
    ),
    (
        "photos.reason_invalid_images",
        "存在 {count} 张空文件或损坏图片。",
        "{count} empty or corrupt image file(s) found."
    ),
    (
        "photos.reason_min_images",
        "至少需要 {min} 张有效图片，当前 {count} 张。",
        "At least {min} valid images are required, found {count}."
    ),
    (
        "photos.reason_max_images",
        "最多支持 {max} 张有效图片，当前 {count} 张。",
        "At most {max} valid images are supported, found {count}."
    ),
    (
        "photos.reason_aspect_ratio",
        "照片旋转后的宽高比不一致，请统一横屏或竖屏方向。",
        "Photos have inconsistent upright aspect ratios; use consistent orientation."
    ),
    (
        "inspection.reason_path",
        "请输入可检查的已准入目录。",
        "Enter an admitted folder to inspect."
    ),
    (
        "inspection.reason_solver",
        "当前求姿来源未通过准入，已禁用执行。",
        "This reconstruction source has not passed admission, so execution is disabled."
    ),
    ("inspection.title", "重建检查", "Reconstruction"),
    ("inspection.cancel", "取消", "Cancel"),
    (
        "inspection.fixtures",
        "仅项目夹具 · 本地接收器 · 禁止训练",
        "Project fixtures only · local receiver · training disabled"
    ),
    (
        "inspection.source_reviewed",
        "前端 · 已审查 v1",
        "Frontend · reviewed v1"
    ),
    (
        "inspection.source_loopmap_fixture",
        "LoopMap · 合成",
        "LoopMap · synthetic"
    ),
    (
        "inspection.source_existing",
        "现有 · 三张表",
        "Existing · three tables"
    ),
    (
        "inspection.source_glomap",
        "GLOMAP · 已禁用",
        "GLOMAP · blocked"
    ),
    (
        "inspection.source_loopmap_blocked",
        "LoopMap 运行 · 已禁用",
        "LoopMap run · blocked"
    ),
    (
        "inspection.no_execution",
        "没有执行授权，请选择已审查夹具或现有表。",
        "No execution grant. Choose the reviewed fixture or existing tables."
    ),
    (
        "inspection.reviewed_path",
        "包含 fixture.json 和原始 PNG 的目录",
        "Folder containing fixture.json and original PNGs"
    ),
    (
        "inspection.loopmap_path",
        "合成 samples.json 和图像 · 允许未知尺度",
        "Synthetic samples.json and images · unknown scale allowed"
    ),
    (
        "inspection.existing_path",
        "包含 sparse/0、图像和掩码的目录 · 允许未知尺度",
        "Folder containing sparse/0, images and masks · unknown scale allowed"
    ),
    ("inspection.inspect", "检查", "Inspect"),
    ("inspection.back_source", "返回来源", "Back to source"),
    (
        "inspection.send_receiver",
        "发送到本地接收器",
        "Send to local receiver"
    ),
    (
        "inspection.confirm_review",
        "确认此检查结果",
        "Confirm this review"
    ),
    (
        "inspection.blocked",
        "检查被阻止 · {error}",
        "Inspection blocked · {error}"
    ),
    (
        "inspection.received",
        "已接收检查 {id} · {source} · {images} 张图像 · 不训练",
        "Received review {id} · {source} · {images} images · no training"
    ),
    (
        "inspection.handoff_blocked",
        "交接被阻止 · {error}",
        "Handoff blocked · {error}"
    ),
    (
        "inspection.expired",
        "检查已过期或发生变化 · {error}",
        "Review expired or changed · {error}"
    ),
    (
        "inspection.image",
        "{warning}图像 {id}",
        "{warning}Image {id}"
    ),
    (
        "inspection.camera_info",
        "{path} · {width} × {height} · 相机 {camera} · {model} {parameters}",
        "{path} · {width} × {height} · camera {camera} · {model} {parameters}"
    ),
    (
        "inspection.world_camera",
        "世界到相机 · WXYZ {rotation} · t {translation}",
        "World to camera · WXYZ {rotation} · t {translation}"
    ),
    (
        "inspection.center",
        "中心 {center} · 前向 {forward}",
        "Center {center} · forward {forward}"
    ),
    (
        "inspection.legend",
        "圆环 = 测量 · 点 = 投影 · ! = 无轨迹、投影失败或超过 {pixels} px",
        "Ring = measured · dot = projected · ! = no tracks, failed projection or > {pixels} px"
    ),
    ("inspection.no_tracks", "没有跟踪点", "No tracked points"),
    (
        "inspection.point",
        "点 {point} · 关键点 {keypoint} · {error}",
        "Point {point} · keypoint {keypoint} · {error}"
    ),
    (
        "inspection.axes",
        "世界 X / Z · 相机和前向轴 · 稀疏点",
        "World X / Z · cameras and forward axes · sparse points"
    ),
    (
        "inspection.summary",
        "{source} {version} · v{model} · 检查 {review} · {scale} · {points} 个稀疏点",
        "{source} {version} · v{model} · review {review} · {scale} · {points} sparse points"
    ),
    (
        "inspection.original_missing",
        "原图离线或缺失，仍可交互 3D 稀疏点和视锥。",
        "Original image is offline or missing. 3D sparse points and frustum remain interactive."
    ),
    (
        "training.pending",
        "训练操作正在处理，请稍候。",
        "Training is processing. Please wait."
    ),
    ("training.title", "训练", "Training"),
    ("training.start", "开始", "Start"),
    ("training.pause", "暂停", "Pause"),
    ("training.resume", "继续", "Resume"),
    ("training.stop", "停止", "Stop"),
    ("training.cancel", "取消", "Cancel"),
    (
        "training.browse",
        "返回浏览 / 最小化",
        "Back to browse / Minimize"
    ),
    ("training.stop_close", "停止并关闭", "Stop and close"),
    (
        "training.preview_hint",
        "本地 synthetic-97 · 拖动旋转 · 滚轮缩放",
        "Local synthetic-97 · drag to orbit · scroll to zoom"
    ),
    (
        "training.session_readonly",
        "训练会话 {id} · 只读预览",
        "Training session {id} · read-only preview"
    ),
    ("training.step", "步数", "Step"),
    ("training.loss", "损失", "Loss"),
    (
        "training.loss_missing",
        "损失缺测 / N/A",
        "Loss missing / N/A"
    ),
    ("training.elapsed", "耗时", "Elapsed"),
    (
        "training.no_metrics",
        "暂无可用曲线数据",
        "No curve metrics available"
    ),
    ("evaluation.step", "评测步 {step}", "Evaluation step {step}"),
    (
        "evaluation.metric_missing",
        "{metric} 缺测 / N/A · {reason}",
        "{metric} missing / N/A · {reason}"
    ),
    (
        "evaluation.view_step",
        "视角 {view} · 第 {step} 步",
        "View {view} · step {step}"
    ),
    (
        "evaluation.view_metric_missing",
        "{view_step} · {metric} 缺测 / N/A · {reason}",
        "{view_step} · {metric} missing / N/A · {reason}"
    ),
    (
        "evaluation.metric_not_reported",
        "{view_step} · {metric} 缺测 / N/A · 未返回指标",
        "{view_step} · {metric} missing / N/A · metric not reported"
    ),
    (
        "evaluation.failed",
        "评测失败，训练状态保持不变。",
        "Evaluation failed. Training state was left unchanged."
    ),
    (
        "training.unavailable",
        "训练不可用，当前构建缺少 LPIPS 权重。",
        "Training is unavailable because this build lacks LPIPS weights."
    ),
    ("menu.view", "视图", "View"),
    ("menu.preferences", "偏好设置", "Preferences"),
    ("menu.language", "语言", "Language"),
    ("menu.zoom", "界面缩放", "UI scale"),
    ("menu.reset", "重置面板宽度", "Reset panel widths"),
    ("menu.developer", "开发者工具", "Developer"),
    ("menu.script", "回放 Edit Script", "Replay Edit Script"),
    ("menu.diagnostics", "场景诊断", "Scene diagnostics"),
    ("menu.reopen", "重新打开", "Reopen"),
    ("menu.navigation", "导航", "Navigation"),
    ("menu.commands", "命令", "Commands"),
    ("menu.focus", "专注", "Focus"),
    ("menu.toggle", "切换抽屉", "Toggle drawer"),
    ("menu.tasks", "任务", "Tasks"),
    ("menu.histogram", "直方图", "Histogram"),
    ("menu.axes", "坐标轴", "Axes"),
    (
        "menu.nav_help",
        "拖动旋转 · 滚动缩放\n右键拖动飞行 · F 适配视图",
        "Drag to orbit · scroll to zoom\nRight drag to fly · F to fit"
    ),
    ("menu.load_first", "请先加载模型", "Load a model first"),
    ("menu.model_path", "PLY 或 SOG 路径", "Path to PLY or SOG"),
    ("menu.open", "打开", "Open"),
    ("menu.play", "播放", "Play"),
    ("menu.pause", "暂停", "Pause"),
    ("menu.frame", "帧 {frame}", "Frame {frame}"),
    (
        "menu.no_distribution",
        "尚无分布数据",
        "No distribution computed"
    ),
    ("menu.export_ply", "导出 PLY", "Export PLY"),
    ("menu.export_sog", "导出 SOG", "Export SOG"),
    ("menu.ply_path", "PLY 路径", "PLY path"),
    ("menu.sog_path", "SOG 路径", "SOG path"),
    (
        "menu.export_error",
        "导出失败，请查看任务详情。",
        "Export failed. See Tasks for details."
    ),
    ("menu.export_complete", "导出完成", "Export complete"),
    (
        "error.preference_write",
        "无法保存界面偏好，请检查配置目录权限。",
        "Could not save preferences. Check access to the configuration directory."
    ),
    ("mode.inspect", "浏览", "Inspect"),
    ("mode.clean", "清理", "Clean"),
    ("mode.edit", "编辑", "Edit"),
    ("mode.train", "训练", "Train"),
    ("mode.animate", "运镜", "Animate"),
    ("selection.tool.click", "点选", "Click"),
    ("selection.tool.rectangle", "矩形", "Rectangle"),
    ("selection.tool.lasso", "套索", "Lasso"),
    ("selection.tool.brush", "笔刷", "Brush"),
    ("selection.tool.sphere", "球体", "Sphere"),
    ("selection.tool.box", "盒体", "Box"),
    ("selection.tool.color", "颜色", "Color"),
    ("selection.tool.opacity", "透明度", "Opacity"),
    ("selection.tool.outlier", "离群点", "Outlier"),
    ("selection.radius", "半径", "Radius"),
    ("selection.world_center", "世界中心", "World center"),
    ("selection.world_a", "世界 A", "World A"),
    ("selection.world_b", "世界 B", "World B"),
    ("selection.wireframe", "线框", "Wireframe"),
    ("selection.cancel", "取消", "Cancel"),
    ("selection.threshold", "阈值", "Threshold"),
    ("selection.eyedropper", "吸管", "Eyedropper"),
    (
        "selection.invalid_box",
        "盒体必须有非零尺寸",
        "Box must have non-zero size"
    ),
    (
        "selection.transparent_sample",
        "透明背景不能作为颜色样本",
        "Transparent background cannot be sampled"
    ),
    ("selection.apply_sphere", "应用球体", "Apply sphere"),
    ("selection.apply_box", "应用盒体", "Apply box"),
    (
        "selection.apply_disabled",
        "当前没有可提交的选择帧",
        "No selectable frame is ready"
    ),
    ("selection.opacity_min", "最小透明度", "Min opacity"),
    ("selection.opacity_max", "最大透明度", "Max opacity"),
    (
        "selection.outlier_radius",
        "邻域半径",
        "Neighborhood radius"
    ),
    (
        "selection.outlier_neighbors",
        "最少邻居",
        "Minimum neighbors"
    ),
    (
        "selection.outlier_empty",
        "没有命中邻域条件，保留当前选区",
        "No points matched the neighborhood query. The current selection was kept."
    ),
    (
        "selection.outlier_running",
        "正在查询邻域…",
        "Querying neighborhood…"
    ),
    (
        "selection.outlier_cancel",
        "取消查询（Esc）",
        "Cancel query (Esc)"
    ),
    ("selection.apply", "应用选择", "Apply selection"),
    ("selection.clear", "清除", "Clear"),
    (
        "selection.delete_all_title",
        "确认删除全部点",
        "Confirm deleting all points"
    ),
    (
        "selection.delete_all_message",
        "这会删除当前实例的全部点，且无法在本次操作前恢复。是否继续？",
        "This deletes every point in the current instance. Continue?"
    ),
    ("selection.delete_all_confirm", "确认删除", "Delete all"),
    ("selection.delete_all_cancel", "取消", "Cancel"),
    (
        "selection.confirm_stale",
        "选区已变化，删除已取消",
        "The selection changed, so deletion was cancelled"
    ),
    (
        "selection.clear_disabled",
        "当前没有选中点",
        "No points are selected"
    ),
    ("selection.mode.visible", "可见", "Visible"),
    ("selection.mode.through", "穿透", "Through"),
    ("selection.mode.dominant", "主贡献", "Dominant"),
    ("selection.op.replace", "替换", "Replace"),
    ("selection.op.add", "添加", "Add"),
    ("selection.op.union", "并集", "Union"),
    ("selection.op.intersect", "交集", "Intersect"),
    ("selection.op.subtract", "减去", "Subtract"),
    ("selection.op.toggle", "切换", "Toggle"),
    ("selection.selected", "已选 {count}", "Selected {count}"),
    ("dock.scene", "场景", "Scene"),
    (
        "asset.empty",
        "拖入模型或完成训练后资产将在此建立血缘库",
        "Drop a model or finish training to start an asset library with version history."
    ),
    ("asset.in_use", "当前使用", "In use"),
    ("asset.training", "训练中", "Training"),
    ("asset.run", "源 Run", "Source run"),
    ("asset.metadata", "仅元数据", "Metadata only"),
    ("asset.available", "可用", "Available"),
    ("asset.sh", "SH 阶数 {count}", "SH degree {count}"),
    ("asset.instances", "实例 {count}", "Instances {count}"),
    (
        "asset.scene_refs",
        "场景中引用该版本的实例数为 {count}",
        "Instances using this version in the scene · {count}"
    ),
    ("asset.instantiate", "实例化", "Instantiate"),
    ("asset.replace", "替换选中", "Replace selected"),
    (
        "asset.replace_confirm_title",
        "确认替换资产",
        "Confirm asset replacement"
    ),
    (
        "asset.replace_confirm_body",
        "替换将保留兼容的全局修改器，清理不兼容局部修改器和旧选区，且不会迁移旧 StablePointId。是否继续？",
        "Replacement keeps compatible global modifiers, clears incompatible local modifiers and old selections, and never migrates old StablePointId values. Continue?"
    ),
    ("asset.replace_confirm_accept", "确认替换", "Replace"),
    ("asset.reimport", "重导入", "Reimport"),
    ("asset.reload", "重载至 GPU", "Reload to GPU"),
    ("asset.lineage", "血缘", "Lineage"),
    (
        "asset.lineage_hint",
        "查看此版本的直接来源资产与版本血缘",
        "Inspect the direct source assets and version lineage for this version."
    ),
    (
        "asset.replace_cleared",
        "替换完成：保留 {modifiers} 个全局修改器，清理 {cleared} 个局部修改器和 {selection} 个旧选区。新拓扑未迁移 StablePointId。",
        "Replacement complete: kept {modifiers} global modifiers and cleared {cleared} local modifiers plus {selection} old selections. StablePointId values were not migrated to the new topology."
    ),
    (
        "asset.lineage_sources",
        "来源版本：{sources}",
        "Source versions: {sources}"
    ),
    (
        "asset.metadata_hint",
        "仅保留元数据，请先重载至 GPU",
        "Only metadata is available. Reload the asset to GPU first."
    ),
    (
        "asset.lock",
        "请先暂停并锁定快照",
        "Pause training and lock the snapshot first."
    ),
    (
        "asset.need_instance",
        "请先在场景中选中一个高斯实例",
        "Select one Gaussian instance in the scene first."
    ),
    (
        "asset.same",
        "选中实例已使用此版本",
        "The selected instance already uses this version."
    ),
    (
        "asset.shared",
        "已实例化 {name}（共享显存，0 MB 增量）",
        "Instantiated {name} · shared GPU memory, 0 MB added"
    ),
    (
        "asset.stale",
        "目标实例或绑定已变更，请重新选择。",
        "The target or its binding changed. Select the instance again."
    ),
    (
        "asset.failed",
        "无法更新 GPU 绑定，场景保持不变。",
        "Could not update the GPU binding. The scene is unchanged."
    ),
    (
        "asset.catalog_failed",
        "部分工程版本无法验证，请检查资产文件。",
        "Some project versions could not be verified. Check the asset files."
    ),
    ("dock.assets", "资产", "Assets"),
    ("dock.history", "历史", "History"),
    ("dock.search_placeholder", "筛选场景", "Filter scene"),
    ("dock.clear_search", "清空搜索", "Clear search"),
    ("dock.add_group_hint", "添加一个场景组", "Add a scene group"),
    ("dock.local_visibility", "本地可见性", "Local visibility"),
    (
        "dock.solo_visibility",
        "Alt+点击独显，恢复原显隐",
        "Alt-click to solo, click again to restore"
    ),
    (
        "dock.search_empty",
        "没有找到“{query}”",
        "No results for “{query}”"
    ),
    ("dock.history_empty", "暂无历史记录", "No history yet"),
    ("dock.add_group", "添加组", "Add group"),
    ("dock.project_history", "工程历史", "Project history"),
    ("dock.document_history", "文档历史", "Document history"),
    (
        "dock.history_read_only",
        "暗房历史为只读，请先锁定快照。",
        "Darkroom history is read-only until a snapshot is locked."
    ),
    (
        "dock.history_undo_disabled",
        "当前分支没有可撤销记录，或暗房历史为只读。",
        "Undo is unavailable on this branch or the darkroom history is read-only."
    ),
    (
        "dock.history_summary",
        "撤销 {undo} · 游标 {cursor} · 分支 {branch} · {bytes} B · {records} 条 · 重做 {redo}",
        "undo {undo} · cursor {cursor} · branch {branch} · {bytes} B · {records} records · redo {redo}"
    ),
    ("dock.history_branch", "目标分支", "Target branch"),
    (
        "dock.history_branch_value",
        "分支 {branch}",
        "Branch {branch}"
    ),
    (
        "dock.history_record",
        "v{version} · {bytes} B",
        "v{version} · {bytes} B"
    ),
    (
        "edit.history_title",
        "历史 · 游标 {cursor} · {bytes} 字节 · 分支 {undo} / {redo}",
        "History · cursor {cursor} · {bytes} bytes · branch {undo} / {redo}"
    ),
    (
        "edit.history_left",
        "撤销 {undo} · 当前 {current} · 代数 {generation}",
        "undo {undo} · current {current} · generation {generation}"
    ),
    (
        "edit.history_initial",
        "v0 · 初始状态 · 0 B",
        "v0 · initial state · 0 B"
    ),
    (
        "edit.history_command",
        "v{version} · {label} · {bytes} B",
        "v{version} · {label} · {bytes} B"
    ),
    (
        "edit.history_read_only",
        "检查点尚未锁定，历史为只读。",
        "Checkpoint is not locked, so history is read-only."
    ),
    (
        "edit.run_step",
        "运行 {run} · 步骤 {step} · {status}",
        "Run {run} · step {step} · {status}"
    ),
    ("edit.completed", "已完成", "Completed"),
    ("edit.unavailable", "不可用", "Unavailable"),
    (
        "edit.locked_snapshot",
        "已锁定编辑 #{epoch} · 快照 {snapshot}",
        "Edit locked #{epoch} · snapshot {snapshot}"
    ),
    (
        "edit.readonly_lock",
        "只读 · 锁定快照后可编辑",
        "Read-only · lock a snapshot to edit"
    ),
    (
        "edit.readonly_pause",
        "只读 · 暂停训练后可编辑",
        "Read-only · pause training before editing"
    ),
    ("edit.lock_snapshot", "锁定快照", "Lock snapshot"),
    ("edit.pause", "暂停", "Pause"),
    ("edit.return", "返回", "Return"),
    (
        "edit.instance_summary",
        "实例 {instance} · 已选 {selected} · 版本 {version}",
        "Instance {instance} · {selected} selected · version {version}"
    ),
    ("edit.undo", "撤销", "Undo"),
    ("edit.redo", "重做", "Redo"),
    ("edit.version", "版本", "Version"),
    ("edit.seek", "跳转", "Seek"),
    (
        "edit.edit_guard",
        "暂停并锁定 Metal 快照后才能编辑或跳转。",
        "Pause and lock a Metal snapshot before editing or jumping."
    ),
    ("edit.modifiers", "修改器", "Modifiers"),
    ("edit.modifier_transform", "变换", "Transform"),
    ("edit.modifier_unknown", "修改器", "Modifier"),
    ("edit.modifier_crop", "裁剪体", "Crop volume"),
    ("edit.modifier_hide", "隐藏", "Hide"),
    ("edit.modifier_delete", "逻辑删除", "Logical delete"),
    ("edit.modifier_noise", "噪声移除", "Noise removal"),
    ("edit.modifier_color", "颜色校正", "Color correction"),
    (
        "edit.modifier_opacity",
        "不透明度调整",
        "Opacity adjustment"
    ),
    ("edit.modifier_remove", "移除", "Remove"),
    (
        "edit.modifier_stack_enabled",
        "启用修改器栈",
        "Stack enabled"
    ),
    (
        "edit.modifier_sort",
        "按阶段排序（§6.1）",
        "Sort by stage (§6.1)"
    ),
    ("edit.modifier_node_id", "节点 ID", "Node ID"),
    ("edit.modifier_index", "索引", "Index"),
    ("edit.modifier_move", "移动到索引", "Move to index"),
    ("edit.modifier_up", "上移", "Move up"),
    ("edit.modifier_down", "下移", "Move down"),
    ("edit.modifier_scope_all", "全部", "All"),
    ("edit.modifier_scope_selected", "已选", "Selected"),
    ("edit.modifier_set_scope", "设置范围", "Set scope"),
    ("edit.modifier_add", "添加节点", "Add node"),
    ("edit.modifier_update", "更新", "Update"),
    (
        "edit.modifier_limit",
        "修改器栈最多支持 32 层。",
        "A modifier stack supports at most 32 layers."
    ),
    (
        "edit.modifier_limit_hint",
        "已达到 32 层上限。",
        "The 32-layer limit has been reached."
    ),
    (
        "edit.modifier_limit_error",
        "修改器栈最多支持 32 层。",
        "A modifier stack supports at most 32 layers."
    ),
    ("edit.modifier_translation", "平移", "Translation"),
    ("edit.modifier_rotation", "旋转", "Rotation"),
    ("edit.modifier_scale", "缩放", "Scale"),
    ("edit.modifier_center", "中心", "Center"),
    ("edit.modifier_half_extents", "半尺寸", "Half extents"),
    ("edit.modifier_radius", "半径", "Radius"),
    ("edit.modifier_box", "盒体裁剪", "Box crop"),
    ("edit.modifier_sphere", "球体裁剪", "Sphere crop"),
    ("edit.modifier_inside", "内部", "Inside"),
    ("edit.modifier_outside", "外部", "Outside"),
    ("edit.modifier_gain", "增益", "Gain"),
    ("edit.modifier_bias", "偏置", "Bias"),
    ("edit.modifier_saturation", "饱和度", "Saturation"),
    ("edit.modifier_contrast", "对比度", "Contrast"),
    ("edit.modifier_offset", "偏移", "Offset"),
    ("edit.modifier_k", "K", "K"),
    ("edit.crop_wireframe", "裁剪线框", "Crop wireframe"),
    ("edit.modifier_new_asset", "新资产", "New asset"),
    ("edit.modifier_bake", "烘焙", "Bake"),
    ("edit.modifier_ply", "PLY", "PLY"),
    ("edit.modifier_sog2", "SOG v2", "SOG v2"),
    ("edit.modifier_sog3", "SOG v3", "SOG v3"),
    ("edit.modifier_new_folder", "新文件夹", "New folder"),
    ("edit.modifier_publish", "发布", "Publish"),
    ("edit.modifier_new_run", "新运行", "New run"),
    ("edit.modifier_steps", "步数", "Steps"),
    ("edit.modifier_retrain", "再训练", "Retrain"),
    ("edit.form_run", "运行", "Run"),
    ("edit.form_saved_step", "已保存步骤", "Saved step"),
    ("edit.form_instance", "实例", "Instance"),
    ("edit.form_focal", "焦距（像素）", "Focal length (px)"),
    (
        "edit.form_translation",
        "世界到相机平移",
        "World to camera translation"
    ),
    ("edit.delivery", "交付", "Delivery"),
    ("edit.tool_click", "点击", "Click"),
    ("edit.tool_rectangle", "矩形", "Rectangle"),
    ("edit.tool_lasso", "套索", "Lasso"),
    ("edit.tool_brush", "笔刷", "Brush"),
    ("edit.tool_sphere", "球体", "Sphere"),
    ("edit.tool_box", "盒体", "Box"),
    ("edit.tool_color", "颜色", "Color"),
    ("edit.tool_opacity", "不透明度", "Opacity"),
    ("edit.tool_outlier", "离群点", "Outlier"),
    (
        "edit.mode_visible_frontmost",
        "可见前景",
        "Visible frontmost"
    ),
    ("edit.mode_depth_filtered", "深度过滤", "Depth filtered"),
    ("edit.mode_all_projected", "全部投影", "All projected"),
    ("edit.op_replace", "替换", "Replace"),
    ("edit.op_add", "添加", "Add"),
    ("edit.op_subtract", "减去", "Subtract"),
    ("edit.op_intersect", "相交", "Intersect"),
    ("edit.op_toggle", "切换", "Toggle"),
    ("edit.brush_px", "笔刷像素", "Brush px"),
    ("edit.xyz", "XYZ", "XYZ"),
    ("edit.radius", "半径", "Radius"),
    ("edit.other_corner", "另一角", "Other corner"),
    ("edit.linear_rgb", "线性 RGB", "Linear RGB"),
    ("edit.distance", "距离", "Distance"),
    ("edit.min_opacity", "最小不透明度", "Min opacity"),
    ("edit.max_opacity", "最大不透明度", "Max opacity"),
    ("edit.neighborhood", "邻域", "Neighborhood"),
    ("edit.neighbors", "邻居数", "Neighbors"),
    ("edit.apply_selection", "应用选择", "Apply selection"),
    ("editor.waiting_gpu", "等待 GPU…", "Waiting for GPU…"),
    ("editor.working", "处理中…", "Working…"),
    (
        "editor.not_ready",
        "编辑器尚未就绪",
        "Editor is not ready yet"
    ),
    (
        "editor.failed",
        "编辑器启动失败：{error}",
        "Editor failed to start: {error}"
    ),
    ("editor.reopen", "重新打开检查点", "Reopen checkpoint"),
    ("editor.back_viewer", "返回视图", "Back to viewer"),
    (
        "editor.title",
        "编辑已保存的训练检查点",
        "Edit a saved training checkpoint"
    ),
    (
        "editor.project_dir",
        "训练工程目录",
        "Project training directory"
    ),
    (
        "editor.script_hint",
        "可选 JSON 脚本，支持 Run、step、instance 和 camera",
        "Optional JSON script with Run, step, instance and camera"
    ),
    ("editor.open_checkpoint", "打开检查点", "Open checkpoint"),
    ("editor.replay", "回放脚本", "Replay script"),
    (
        "editor.worker",
        "Metal 编辑命令正在工作线程运行。",
        "The Metal edit command is running on the worker thread."
    ),
    (
        "editor.started_run",
        "已开始运行 {run}，包含 {points} 个点。源数据已封存。",
        "Started run {run} with {points} points. Source sealed."
    ),
    ("editor.published", "已发布 {format}", "Published {format}"),
    ("dock.edit_run", "编辑运行", "Edit Run"),
    ("inspector.title", "检查器", "Inspector"),
    ("scene.overview", "场景概览", "Scene overview"),
    (
        "scene.selected_nodes",
        "已选 {count} 个节点",
        "{count} nodes selected"
    ),
    ("scene.node", "节点 #{id}", "Node #{id}"),
    ("scene.transform_position", "位置", "Position"),
    ("scene.transform_rotation", "旋转", "Rotation"),
    ("scene.transform_scale", "缩放", "Scale"),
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
    ("scene.visible_hotkey", "可见（V）", "Visible (V)"),
    ("scene.select", "选择", "Select"),
    (
        "scene.select_hint",
        "选择点击、矩形、套索、笔刷、球体或盒体。Esc 或右键取消笔画或世界预览。",
        "Choose Click, Rectangle, Lasso, Brush, Sphere or Box. Esc or right-click cancels the stroke or world preview."
    ),
    ("scene.navigation", "导航", "Navigation"),
    (
        "scene.select_instance_before_edit",
        "请先选择一个实例再编辑",
        "Select an instance before editing"
    ),
    (
        "scene.select_points_before_hide",
        "请先选择点再隐藏",
        "Select points before hiding them"
    ),
    (
        "scene.hide_selected_points",
        "隐藏选中点",
        "Hide selected points"
    ),
    (
        "scene.edit_read_only",
        "训练或编辑锁定期间为只读，请先取消等待或解锁快照。",
        "The darkroom is read-only while training or an edit lock is active. Cancel waiting or unlock the snapshot first."
    ),
    (
        "scene.selected_instance_unavailable",
        "选中的实例不可用",
        "Selected instance is unavailable"
    ),
    (
        "scene.modifier_id_exhausted",
        "修改器 ID 已耗尽",
        "Modifier ID exhausted"
    ),
    (
        "scene.navigation_studio",
        "左键拖动旋转，中键拖动平移，滚轮缩放。\n按住右键使用 WASDQE 飞行，Shift 加速，滚轮调速。F 聚焦，Home 重置。",
        "Left drag to orbit, middle drag to pan, scroll to zoom.\nHold right to fly with WASDQE, Shift to speed up, scroll to adjust speed. F to fit, Home to reset."
    ),
    (
        "scene.navigation_diagnostic",
        "选择关闭时左键拖动旋转，右键或中键拖动平移，滚轮缩放。\n使用 WASD 飞行，F 聚焦，Home 重置，Esc 停止。",
        "Left drag to orbit when Select is off, right or middle drag to pan, scroll to zoom.\nWASD to fly, F to fit, Home to reset, Esc to stop."
    ),
    ("scene.hidden", "隐藏", "Hidden"),
    (
        "scene.restore_all_visibility",
        "恢复全部显示",
        "Restore all visibility"
    ),
    (
        "scene.transform_invalid",
        "变换无效或父变换不可逆，整批操作已拒绝。",
        "The transform is invalid or a parent is singular. The batch was rejected."
    ),
    (
        "scene.transform_readonly",
        "只读工程不能编辑变换。",
        "Transforms cannot be edited in read-only projects."
    ),
    ("scene.transform", "变换", "Transform"),
    ("scene.transform_current", "当前变换", "Current transform"),
    ("scene.mixed", "混合", "Mixed"),
    ("scene.local_space", "局部空间", "Local space"),
    ("scene.world_space", "世界空间", "World space"),
    ("scene.transform_delta", "平移增量", "Translation delta"),
    (
        "scene.rotation_quaternion",
        "旋转四元数",
        "Rotation quaternion"
    ),
    ("scene.scale_delta", "缩放增量", "Scale delta"),
    (
        "scene.apply_transform",
        "应用相对变换",
        "Apply relative transform"
    ),
    ("scene.type.group", "组", "Group"),
    ("scene.type.model", "模型", "Model"),
    ("scene.type.camera", "相机", "Camera"),
    ("scene.type.crop", "裁剪体", "Crop volume"),
    ("scene.menu.focus", "聚焦", "Focus"),
    ("scene.menu.new_group", "新建组", "New group"),
    ("scene.menu.duplicate", "复制", "Duplicate"),
    ("scene.menu.rename", "重命名", "Rename"),
    (
        "scene.rename_invalid",
        "名称不能为空且最多 128 个字符。",
        "Name must contain 1–128 characters."
    ),
    (
        "scene.rename_protected",
        "Scene Root 不能重命名。",
        "Scene Root cannot be renamed."
    ),
    ("scene.add_group", "+ 新建组", "+ New group"),
    ("scene.import", "+ 导入", "+ Import"),
    (
        "scene.import_filter",
        "模型、项目、照片和视频",
        "Models, projects, photos and videos"
    ),
    (
        "scene.vram_warning",
        "显存使用已超过 95%，导入可能失败。",
        "VRAM usage exceeds 95%. Import may fail."
    ),
    ("scene.drag_ghost", "移动：", "Move: "),
    ("scene.menu.merge_selected", "合并所选", "Merge selected"),
    (
        "scene.menu.merge_hint",
        "需选中 2 个及以上高斯模型",
        "Select at least 2 Gaussian models"
    ),
    ("scene.menu.export_selected", "导出所选", "Export selected"),
    ("scene.menu.delete", "删除  ·  Del", "Delete  ·  Del"),
    ("scene.menu.import_model", "导入模型", "Import model"),
    (
        "scene.menu.import_model_hint",
        "导入 .ply 或 .sog 模型",
        "Import a .ply or .sog model"
    ),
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
    ("overlay.opacity", "点中心透明度", "Center opacity"),
    ("overlay.xray", "穿透拾取", "X-Ray Pick"),
    ("overlay.wipe", "前后对比", "Split Wipe"),
    ("modifier.stack", "非破坏性修改器栈", "Modifier Stack"),
    ("modifier.bake", "烘焙为新资产", "Bake Asset"),
    ("modifier.retrain", "发起再训练分支", "Branch Retrain"),
    ("project.saved", "已保存", "Saved"),
    ("project.dirty", "未保存改动", "Unsaved"),
    ("project.saving", "异步保存中…", "Saving…"),
    ("project.readonly", "只读", "Read-only"),
    ("project.new", "新建工程", "New Project"),
    ("project.open", "打开工程", "Open Project"),
    ("project.save", "保存工程", "Save Project"),
    ("project.save_as", "另存为", "Save As"),
    ("project.recent", "最近打开", "Recent Projects"),
    ("project.recent_missing", "路径不存在", "Path not found"),
    ("project.recent_remove", "从列表移除", "Remove from recent"),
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
    ("top.vram_budget", "显存预算", "VRAM budget"),
    (
        "top.vram_budget_failed",
        "无法应用显存预算",
        "Could not apply VRAM budget"
    ),
    (
        "top.vram_budget_in_use",
        "当前占用高于目标预算",
        "Current usage exceeds the target budget"
    ),
    ("top.vram_budget_started", "预算已更新", "Budget updated"),
    ("top.vram_budget_current", "当前预算", "Current budget"),
    ("top.vram_custom_bytes", "自定义（字节）", "Custom (bytes)"),
    ("top.vram_breakdown", "显存分项", "Allocation breakdown"),
    ("top.vram_parameters", "参数", "Parameters"),
    ("top.vram_training", "训练", "Training"),
    ("top.vram_editing", "编辑", "Editing"),
    ("top.vram_rendering", "呈递", "Rendering"),
    ("top.vram_other", "其他", "Other"),
    (
        "top.vram_reclaim",
        "释放可回收显存与缓存",
        "Release reclaimable memory and caches"
    ),
    (
        "top.vram_reclaim_disabled",
        "当前没有可安全回收的显存",
        "No memory can be safely reclaimed"
    ),
    (
        "top.vram_reclaimed",
        "已释放可回收显存与缓存",
        "Reclaimable memory and caches released"
    ),
    (
        "top.vram_reclaim_none",
        "没有可安全回收的显存",
        "No memory could be safely reclaimed"
    ),
    (
        "top.vram_budget_invalid",
        "预算必须是正整数（字节）",
        "Budget must be a positive integer in bytes"
    ),
    (
        "top.vram_budget_startup",
        "预算低于启动固定开销",
        "Budget is below fixed startup overhead"
    ),
    (
        "export.contract_notice",
        "PLY/SOG 为交付交换格式，不含稳定点 ID 与优化器动量，不可用于精确断点续训。需续训请保存 .pensieve 工程。",
        "PLY/SOG are delivery and interchange formats. They omit stable point IDs and optimizer momentum and cannot resume training exactly from a checkpoint. Save a .pensieve project to resume training."
    ),
    (
        "export.exact_resume_entry",
        "从静态导出精确续训",
        "Resume exactly from static export"
    ),
    (
        "export.ply_exact_resume_blocked",
        "PLY 不包含优化器状态，不能作为精确续训输入。",
        "PLY does not contain optimizer state and cannot be used for exact training resume."
    ),
    (
        "export.sog_exact_resume_blocked",
        "SOG 不包含优化器状态，不能作为精确续训输入。",
        "SOG does not contain optimizer state and cannot be used for exact training resume."
    ),
    ("export.title", "导出", "Export"),
    ("export.wizard", "导出 3DGS 模型", "Export 3DGS model"),
    (
        "export.load_first",
        "请先加载或训练模型后再导出",
        "Load or train a model before exporting."
    ),
    ("export.format", "模型格式", "Model format"),
    ("export.ply", "标准二进制 PLY", "Standard binary PLY"),
    ("export.sog", "SOG 模型", "SOG model"),
    (
        "export.v3_hint",
        "推荐 · 超压缩单文件",
        "Recommended · Ultra-compressed single file"
    ),
    (
        "export.v2_hint",
        "旧版引擎兼容 · 最高 SH3",
        "Legacy engines · Up to SH3"
    ),
    (
        "export.ply_hint",
        "通用 DCC / 归档",
        "DCC interchange / archiving"
    ),
    ("export.units", "单位比例（每米）", "Units per meter"),
    ("export.axis", "世界竖直轴", "World up axis"),
    ("export.scope", "导出范围", "Export scope"),
    ("export.scene", "合并完整场景", "Entire scene"),
    ("export.current", "当前资产实例", "Current asset instance"),
    (
        "export.no_current",
        "当前未选中可导出的资产实例。",
        "No exportable current asset instance is selected."
    ),
    ("export.selected", "仅导出选中模型", "Selected models only"),
    (
        "export.no_selection",
        "未选中可导出的模型。",
        "No exportable models selected."
    ),
    ("export.path", "目标文件", "Output file"),
    ("export.browse", "浏览…", "Browse…"),
    (
        "export.estimate",
        "估算 · {points} 个点 · {size}",
        "Est. {points} pts · {size}"
    ),
    (
        "export.extension",
        "默认扩展名 .{ext}",
        "Default extension .{ext}"
    ),
    (
        "export.zero",
        "输出点数为零，无法导出。",
        "Cannot export zero points."
    ),
    (
        "export.bad_axis",
        "世界竖直轴仅支持 +Y、-Y 或 +Z。",
        "Choose +Y, -Y or +Z as the world up axis."
    ),
    (
        "export.bad_units",
        "单位比例必须为有限正数。",
        "Units per meter must be finite and positive."
    ),
    (
        "export.empty_path",
        "请选择目标文件。",
        "Choose an output file."
    ),
    (
        "export.bad_extension",
        "文件扩展名与所选格式不匹配。",
        "The file extension does not match the format."
    ),
    (
        "export.parent_missing",
        "目标父目录不存在或不是目录。",
        "The output folder is missing or is not a directory."
    ),
    (
        "export.not_writable",
        "目标目录或文件不可写。",
        "The output folder or file is not writable."
    ),
    (
        "export.v2_sh4",
        "SOG v2 最高支持 SH3，不支持无损保留 SH4。请切换至 SOG v3 或 PLY。",
        "SOG v2 supports up to SH3 and cannot retain SH4 without loss. Choose SOG v3 or PLY."
    ),
    (
        "export.v2_limit",
        "点数超出 SOG v2 上限。请切换至 SOG v3 或 PLY。",
        "Too many points for SOG v2. Choose SOG v3 or PLY."
    ),
    (
        "export.v3_limit",
        "点数超出 SOG v3 上限。请选择 PLY。",
        "Too many points for SOG v3. Choose PLY."
    ),
    (
        "export.bad_sh",
        "不支持此球谐系数数量。",
        "Unsupported spherical harmonic coefficient count."
    ),
    (
        "export.draft_only",
        "多模型合并仅支持预检。请选择单个实例后导出，确认草稿不会写入文件。",
        "Multi-model merging is preview only. Select one instance to export. Confirming this draft writes no file."
    ),
    (
        "export.import_history",
        "导入记录与诊断",
        "Import history and diagnostics"
    ),
    ("export.publish", "开始导出", "Start export"),
    (
        "export.no_replace",
        "仅导出该资产的原始版本，不合并场景变换。已有文件将保留，请使用新文件名。",
        "Exports the asset in its own frame. Choose a new name to preserve existing files."
    ),
    (
        "export.snapshot",
        "导出发起时冻结的实例快照，包含当前范围中的可见性与世界变换。",
        "Exports the instance snapshot frozen at start, including visibility and world transforms in the selected range."
    ),
    ("export.busy", "导出中 {percent}%", "Exporting {percent}%"),
    (
        "export.busy_hint",
        "当前导出正在进行，请等待完成后再开始新的导出。",
        "An export is already running. Wait for it to finish before starting another."
    ),
    ("export.encoding", "正在编码", "Encoding"),
    ("export.writing", "正在写入", "Writing"),
    ("export.publishing", "正在发布", "Publishing"),
    (
        "export.wait",
        "正在等待导出安全结束…",
        "Waiting for export to finish safely…"
    ),
    (
        "export.exists",
        "目标文件已存在。请确认是否覆盖。",
        "File already exists. Confirm overwrite to continue."
    ),
    (
        "export.overwrite_title",
        "确认覆盖目标文件",
        "Confirm target overwrite"
    ),
    (
        "export.overwrite_detail",
        "确认前不会写入目标。目标指纹：{identity}",
        "The target is untouched before confirmation. Target fingerprint: {identity}"
    ),
    ("export.overwrite_confirm", "确认覆盖", "Confirm overwrite"),
    ("export.overwrite_cancel", "取消", "Cancel"),
    (
        "export.target_changed",
        "目标文件在确认后发生变化，已拒绝发布，外部内容未被覆盖。",
        "The target changed after confirmation. Publication was rejected and external content was preserved."
    ),
    (
        "export.target_symlink",
        "目标在发布前变为符号链接，已拒绝发布。",
        "The target became a symbolic link before publication. Publication was rejected."
    ),
    (
        "export.target_appeared",
        "确认时目标不存在，但发布前出现了外部文件，已拒绝发布。",
        "The target was absent at confirmation but appeared before publication. Publication was rejected."
    ),
    (
        "export.atomic_unsupported",
        "当前平台不支持安全的同卷原子覆盖，旧文件已保留。",
        "This platform cannot safely perform same-volume atomic replacement. The old file was preserved."
    ),
    (
        "export.empty_output",
        "导出范围没有有效点，已拒绝生成空文件。",
        "The export range has no valid points. No empty file was generated."
    ),
    (
        "export.unavailable",
        "源版本不可用，请重新选择模型。",
        "Source version unavailable. Select the model again."
    ),
    (
        "export.encode_error",
        "编码失败，请检查模型数据和参数。",
        "Encoding failed. Check the model and settings."
    ),
    (
        "export.write_error",
        "写入失败，请检查输出路径、权限和磁盘空间。",
        "Write failed. Check the path, permissions and free space."
    ),
    ("export.failed", "导出失败", "Export failed"),
    ("export.details", "查看原因", "View reason"),
    ("export.copy_details", "复制详情", "Copy details"),
    ("export.locate", "定位结果", "Locate result"),
    ("export.clear", "清除导出记录", "Clear completed exports"),
    ("export.dismiss", "收起", "Dismiss"),
    ("export.version", "SOG 版本", "SOG version"),
    ("export.exported", "已导出 {path}", "Exported {path}"),
    ("export.step", "第 {step} 步", "Step {step}"),
    ("export.start", "确认草稿", "Confirm draft"),
    ("export.cancel", "取消", "Cancel"),
    ("menu.legacy_export", "旧版直接导出", "Legacy direct export"),
    ("state.loading", "正在加载…", "Loading…"),
    ("state.ready", "就绪", "Ready"),
    ("state.paused", "已暂停", "Paused"),
    ("state.running", "运行中", "Running"),
    ("state.completed", "已完成", "Completed"),
    ("state.canceled", "已取消", "Canceled"),
    ("state.stopped", "已停止", "Stopped"),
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
    (
        "loading.budget_recovery_title",
        "导入预算恢复",
        "Import budget recovery"
    ),
    (
        "loading.budget_recovery_body",
        "当前预算不足。可以释放安全可回收显存、升档，或重试导入。",
        "The current budget is insufficient. Release safely reclaimable memory, raise the tier, or retry the import."
    ),
    ("loading.budget_requested", "请求", "Requested"),
    ("loading.budget_available", "可用", "Available"),
    ("loading.budget_limit", "上限", "Limit"),
    ("loading.budget_resource", "资源", "Resource"),
    ("loading.budget_stage", "阶段", "Stage"),
    (
        "loading.budget_release",
        "释放可回收显存",
        "Release reclaimable memory"
    ),
    (
        "loading.budget_release_disabled",
        "当前没有可安全回收的显存",
        "No memory can be safely reclaimed"
    ),
    ("loading.budget_raise", "升档预算", "Raise budget"),
    ("loading.budget_retry", "重试导入", "Retry import"),
    (
        "loading.budget_retry_disabled",
        "重试已在进行中",
        "Retry is already in progress"
    ),
    (
        "loading.budget_retrying",
        "正在按原替换目标重试…",
        "Retrying with the original replacement target…"
    ),
    (
        "loading.budget_applying",
        "正在应用预算…",
        "Applying budget…"
    ),
    (
        "loading.budget_released",
        "已释放 {bytes} B，可用额度 {available} B",
        "Released {bytes} B, available {available} B"
    ),
    (
        "loading.budget_released_bytes",
        "实际释放",
        "Actually released"
    ),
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
    ("hud.overlays", "叠层 ▾", "Overlays ▾"),
    ("hud.grid", "地平面网格", "Ground grid"),
    ("hud.backdrop", "底色", "Backdrop"),
    ("hud.charcoal", "炭黑", "Charcoal"),
    ("hud.dark", "极暗", "Dark"),
    ("hud.gray", "中灰", "Gray"),
    ("hud.checker", "棋盘格", "Checker"),
    ("hud.inspect_view", "浏览视图", "Inspect view"),
    ("hud.focus", "聚焦  F", "Focus  F"),
    ("hud.reset", "复位  Home", "Reset  Home"),
    ("hud.front", "前视", "Front"),
    ("hud.top", "顶视", "Top"),
    ("hud.right", "右视", "Right"),
    ("hud.isometric", "等轴测", "Isometric"),
    ("hud.axis_x", "X 轴", "X axis"),
    ("hud.axis_y", "Y 轴", "Y axis"),
    ("hud.axis_z", "Z 轴", "Z axis"),
    (
        "hud.ortho_disabled",
        "运镜播放中禁用正交投影",
        "Orthographic projection is disabled during playback"
    ),
    ("hud.ortho", "正交", "Ortho"),
    ("hud.persp", "透视", "Persp"),
    ("hud.orbit", "环绕", "Orbit"),
    ("hud.fly", "飞行", "Fly"),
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
