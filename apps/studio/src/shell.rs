//! The scoped desktop and the diagnostic inspector share one Studio and
//! draw_view. A mode change never reopens an asset or rebuilds a Viewer.
use super::telemetry::TelemetryReadout;
use super::{Studio, egui, egui_wgpu, photos};
use egui::{
    Align2, Button, Event, Key, Label, Rect, ScrollArea, Sense, TextEdit, Ui,
    text::{LayoutJob, TextFormat},
    vec2,
};
use pensieve_studio::input::Action;
use pensieve_ui::{
    chrome::{self, Chrome, Side, tool},
    commands::{Command, Disabled, Mode},
    drawer::Drawer,
    icons::Icon,
    theme,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

#[path = "jobs.rs"]
mod jobs;

const MODES: [(Mode, Icon, &str, &str); 5] = [
    (Mode::Inspect, Icon::Eye, "Inspect", "mode.inspect"),
    (Mode::Clean, Icon::Clean, "Clean", "mode.clean"),
    (Mode::Edit, Icon::Edit, "Edit", "mode.edit"),
    (Mode::Train, Icon::Train, "Train", "mode.train"),
    (Mode::Animate, Icon::Animate, "Replay", "mode.animate"),
];

#[derive(Default, Clone, Copy, PartialEq, Debug)]
enum Page {
    #[default]
    Scene,
    Assets,
    History,
}

#[derive(Default, Clone, Copy, PartialEq, Debug)]
enum Dialog {
    #[default]
    None,
    Import,
    Export,
    Commands,
}

#[derive(Default)]
pub(super) struct Shell {
    pub(super) diagnostic: bool,
    chrome: Chrome,
    mode: Mode,
    playing: bool,
    playhead: f64,
    page: Page,
    filter: String,
    pending_filter: String,
    filter_since: Option<f64>,
    collapsed_groups: BTreeSet<pensieve_application::viewer::SceneNodeId>,
    dialog: Dialog,
    queued: Option<&'static str>,
    path: String,
    busy: bool,
    jobs: jobs::Tasks,
    center: Option<Rect>,
    overlay: Option<Rect>,
    vram: pensieve_ui::budget::CapsuleState,
}

impl Shell {
    pub(super) fn clear_filter(&mut self) {
        self.filter.clear();
        self.pending_filter.clear();
        self.filter_since = None;
    }

    pub(super) fn search_nonempty(&self) -> bool {
        !self.filter.is_empty() || !self.pending_filter.is_empty()
    }

    fn submit_filter_if_ready(&mut self, ctx: &egui::Context) {
        let Some(since) = self.filter_since else {
            return;
        };
        let now = ctx.input(|input| input.time);
        if now - since >= 0.05 {
            self.filter.clone_from(&self.pending_filter);
            self.filter_since = None;
        } else {
            ctx.request_repaint_after(Duration::from_secs_f64((0.05 - (now - since)).max(0.001)));
        }
    }

    pub(super) fn filter_changed(&mut self, ctx: &egui::Context) {
        self.filter_since = Some(ctx.input(|input| input.time));
        ctx.request_repaint_after(Duration::from_millis(50));
    }

    pub(super) fn covered(&self) -> bool {
        self.jobs.covered() || self.dialog != Dialog::None || self.chrome.layout.overlay.is_some()
    }
}

fn highlighted_job(ui: &Ui, text: &str, query: &str, color: egui::Color32) -> LayoutJob {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let normal = TextFormat::simple(font.clone(), color);
    let highlight = TextFormat::simple(font, theme::FOCUS);
    let spans = pensieve_ui::search::match_spans(query, text);
    let mut job = LayoutJob::default();
    let mut cursor = 0;
    for span in spans {
        if span.start > cursor {
            job.append(&text[cursor..span.start], 0., normal.clone());
        }
        job.append(&text[span.start..span.end], 0., highlight.clone());
        cursor = span.end;
    }
    if cursor < text.len() {
        job.append(&text[cursor..], 0., normal);
    }
    if text.is_empty() {
        job.append("", 0., highlight);
    }
    job
}

fn prefixed_highlighted_job(
    ui: &Ui,
    prefix: &str,
    text: &str,
    query: &str,
    color: egui::Color32,
) -> LayoutJob {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let normal = TextFormat::simple(font.clone(), color);
    let mut job = LayoutJob::default();
    job.append(prefix, 0., normal.clone());
    let body = highlighted_job(ui, text, query, color);
    for section in body.sections {
        let start = section.byte_range.start.0;
        let end = section.byte_range.end.0;
        job.append(&body.text[start..end], 0., section.format);
    }
    job
}

fn collapsed_by_ancestor(
    row: &pensieve_application::viewer::Row<'_>,
    parents: &BTreeMap<
        pensieve_application::viewer::SceneNodeId,
        Option<pensieve_application::viewer::SceneNodeId>,
    >,
    collapsed: &BTreeSet<pensieve_application::viewer::SceneNodeId>,
    expanded: &BTreeSet<pensieve_application::viewer::SceneNodeId>,
) -> bool {
    let mut parent = row.node.parent;
    while let Some(id) = parent {
        if collapsed.contains(&id) && !expanded.contains(&id) {
            return true;
        }
        parent = parents.get(&id).copied().flatten();
    }
    false
}

fn matching_ancestors(
    direct: &BTreeSet<pensieve_application::viewer::SceneNodeId>,
    parents: &BTreeMap<
        pensieve_application::viewer::SceneNodeId,
        Option<pensieve_application::viewer::SceneNodeId>,
    >,
) -> BTreeSet<pensieve_application::viewer::SceneNodeId> {
    let mut expanded = BTreeSet::new();
    for id in direct {
        let mut parent = parents.get(id).copied().flatten();
        while let Some(ancestor) = parent {
            expanded.insert(ancestor);
            parent = parents.get(&ancestor).copied().flatten();
        }
    }
    expanded
}

impl Studio {
    fn populated(&self) -> bool {
        !self.viewer.versions().is_empty()
    }

    // The dispatcher owns keyboard scope, repeats, IME and pointer capture.
    // Don't let a panel edge grab or dismiss click start an orbit underneath.
    pub(super) fn guard_docks(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        self.shell.vram.consume_dismissals(&mut input.events);
        if self.shell.diagnostic || self.shell.jobs.covered() || self.input.is_none() {
            return;
        }
        if let Some(rect) = self.shell.center {
            let overlay = self.shell.overlay;
            let mut dismiss = false;
            for event in &input.events {
                if let Event::PointerButton {
                    pos, pressed: true, ..
                } = event
                {
                    if rect.contains(*pos) && !rect.shrink(5.).contains(*pos) {
                        self.input.as_mut().unwrap().suspend();
                    }
                    if rect.contains(*pos) && overlay.is_some_and(|r| !r.contains(*pos)) {
                        dismiss = true;
                    }
                }
            }
            if dismiss {
                self.shell.chrome.layout.overlay = None;
                input
                    .events
                    .retain(|e| !matches!(e, Event::PointerButton { .. }));
            }
        }
        if !ctx.text_edit_focused()
            && !egui::Popup::is_any_open(ctx)
            && self.shell.chrome.layout.overlay.is_some()
            && let Some(i) = input.events.iter().position(|e| {
                matches!(
                    e,
                    Event::Key {
                        key: Key::Escape,
                        pressed: true,
                        ..
                    }
                )
            })
        {
            input.events.remove(i);
            self.shell.chrome.layout.overlay = None;
        }
    }

    fn sync_shell(&mut self) {
        let d = self.input.as_mut().unwrap();
        d.context.mode = self.shell.mode;
        d.selecting = self.selecting;
        d.zen = self.shell.chrome.focused();
        let tray = self.shell.chrome.layout.tray;
        d.context.timeline = tray.open && tray.tab == Drawer::Timeline;
    }

    pub(super) fn dispatch_shell(&mut self) {
        if self.shell.diagnostic {
            return;
        }
        let populated = self.populated();
        let mut commands = Vec::new();
        let mut clear_search = false;
        {
            let d = self.input.as_mut().unwrap();
            for delivery in &mut d.deliveries {
                match &delivery.action {
                    Some(Action::ClearSearch) => clear_search = true,
                    Some(Action::Command(intent)) => {
                        if !populated && intent.command == Command::Train {
                            // Phase 1 welcome screen is stricter than TOP-06.
                            delivery.action =
                                Some(Action::Disabled(Command::Train, Disabled::EmptyScene));
                        } else {
                            commands.push(intent.command);
                        }
                    }
                    _ => {}
                }
            }
        }
        for c in commands {
            self.execute_shell(c);
        }
        if clear_search {
            self.shell.clear_filter();
        }
        self.sync_shell();
    }

    // Buttons and the palette invoke the same registry and availability
    // checks as the raw hook. Never accept an empty-scene Train shortcut.
    fn invoke_shell(&mut self, id: &str) {
        let d = self.input.as_mut().unwrap();
        d.sync_scene(&self.viewer, self.selecting, self.shell.busy);
        if let Some(Action::Command(intent)) = d.invoke(id) {
            self.execute_shell(intent.command);
        }
        self.sync_shell();
    }

    fn execute_shell(&mut self, command: Command) {
        use Command::*;
        if !self.populated() {
            return;
        }
        let next = match command {
            Inspect => Mode::Inspect,
            Clean | Pick | Rectangle | Lasso | Brush => Mode::Clean,
            Edit | Translate | Rotate | Scale => Mode::Edit,
            Train => Mode::Train,
            Animate => Mode::Animate,
            _ => {
                match command {
                    Zen => self.shell.chrome.focus(),
                    Timeline => self.shell.chrome.toggle_drawer(Drawer::Timeline),
                    Histogram => self.shell.chrome.toggle_drawer(Drawer::Histogram),
                    Export => self.shell.dialog = Dialog::Export,
                    Palette => self.shell.dialog = Dialog::Commands,
                    Play if self.shell.mode == Mode::Animate => {
                        self.shell.playing = !self.shell.playing
                    }
                    Grid => self.guides = !self.guides,
                    _ => {}
                }
                return;
            }
        };
        if next == self.shell.mode {
            return;
        }
        self.suspend_selection();
        self.input.as_mut().unwrap().suspend();
        self.shell.playing = false;
        self.selecting = next == Mode::Clean;
        self.shell.mode = next;
        if !self.shell.chrome.focused() {
            let tray = &mut self.shell.chrome.layout.tray;
            match next {
                Mode::Train => {
                    tray.tab = Drawer::Tasks;
                    tray.open = true;
                }
                Mode::Animate => {
                    tray.tab = Drawer::Timeline;
                    tray.open = true;
                }
                _ => tray.open = false,
            }
        }
    }

    fn menu(&mut self, ui: &mut Ui) {
        ui.set_min_width(theme::MENU_WIDTH);
        ui.add_enabled_ui(!self.shell.busy, |ui| {
            if ui.button("Import model").clicked() {
                self.shell.dialog = Dialog::Import;
                ui.close();
            }
            if ui.button("Project").clicked() {
                self.project = Some(Default::default());
                ui.close();
            }
            if ui.button("Project actions").clicked() {
                self.actions = Some(Default::default());
                ui.close();
            }
            ui.separator();
            if ui.button("Train photos / video").clicked() {
                self.photos = Some(Default::default());
                ui.close();
            }
            if ui.button("Inspect reconstruction").clicked() {
                self.inspection = Some(Default::default());
                ui.close();
            }
            if ui.button("Training").clicked() {
                self.training = Some(Default::default());
                ui.close();
            }
            ui.separator();
            if ui.button("Edit Run").clicked() {
                self.editor = Some(Default::default());
                ui.close();
            }
            ui.weak("Developer");
            if ui.button("Replay Edit Script").clicked() {
                self.editor = Some(Default::default());
                ui.close();
            }
            if ui.button("Scene diagnostics").clicked() {
                self.shell.diagnostic = true;
                ui.close();
            }
        });
        if ui.button("Reset panel sizes").clicked() {
            if self.shell.chrome.focused() {
                self.shell.chrome.focus();
            }
            self.shell.chrome.layout.widths = [None; 2];
            self.shell.chrome.layout.tray.height = None;
            ui.close();
        }
    }

    fn top(&mut self, ui: &mut Ui, width: f32, telemetry: TelemetryReadout) {
        let compact = width < 960.;
        let loaded = self.populated();
        ui.menu_button(if width < 520. { "P" } else { "Pensieve" }, |ui| {
            self.menu(ui)
        });
        ui.add_enabled_ui(loaded, |ui| {
            self.side_toggle(ui, Side::Left, compact);
            for (i, (mode, icon, label, id)) in MODES.iter().enumerate() {
                let enabled = *mode != Mode::Edit || self.viewer.visible() == Some(true);
                ui.add_enabled_ui(enabled, |ui| {
                    if tool(
                        ui,
                        *icon,
                        label,
                        compact,
                        self.shell.mode == *mode,
                        &format!("{label} ({})", i + 1),
                    )
                    .clicked()
                    {
                        self.invoke_shell(id);
                    }
                });
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            self.shell.vram.show(ui, telemetry, compact);
            ui.add_space(4.);
            ui.add_enabled_ui(loaded, |ui| self.side_toggle(ui, Side::Right, compact));
            if ui
                .add_enabled(
                    loaded || self.result.is_some(),
                    Button::new(egui::RichText::new("Export").color(egui::Color32::WHITE))
                        .fill(theme::ACCENT),
                )
                .clicked()
            {
                self.shell.dialog = Dialog::Export;
            }
            if self.path.is_some()
                && !self.shell.busy
                && width >= 740.
                && ui.button("Reopen").clicked()
            {
                self.pending.push_back(self.path.clone().unwrap());
            }
        });
    }

    fn side_toggle(&mut self, ui: &mut Ui, side: Side, compact: bool) {
        let layout = &self.shell.chrome.layout;
        let active = if compact {
            layout.overlay == Some(side)
        } else {
            !layout.collapsed[side as usize]
        };
        let (icon, text) = if side == Side::Left {
            (Icon::LeftPanel, "Navigation")
        } else {
            (Icon::RightPanel, "Inspector")
        };
        if tool(ui, icon, text, true, active, text).clicked() {
            self.shell.chrome.toggle_side(side, compact);
        }
    }

    fn bottom(&mut self, ui: &mut Ui, width: f32) {
        let tray = self.shell.chrome.layout.tray;
        let loaded = self.populated();
        ui.add_enabled_ui(loaded, |ui| {
            for (tab, icon, name) in Drawer::TABS {
                if tool(
                    ui,
                    icon,
                    name,
                    width < 740.,
                    tray.open && tray.tab == tab,
                    name,
                )
                .clicked()
                {
                    self.shell.chrome.toggle_drawer(tab);
                }
            }
            if tool(
                ui,
                if tray.open { Icon::Down } else { Icon::Up },
                "Toggle",
                true,
                false,
                "Toggle drawer",
            )
            .clicked()
            {
                self.shell.chrome.toggle_drawer(tray.tab);
            }
        });
        self.shell.jobs.badge(ui, &mut self.shell.chrome, loaded);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(4.);
            ui.add_enabled_ui(loaded, |ui| {
                if tool(
                    ui,
                    Icon::Zen,
                    "Focus",
                    width < 740.,
                    self.shell.chrome.focused(),
                    "Focus (Tab)",
                )
                .clicked()
                {
                    self.invoke_shell("view.zen");
                }
                if tool(ui, Icon::Command, "Commands", true, false, "Commands").clicked() {
                    self.shell.dialog = Dialog::Commands;
                }
            });
        });
    }

    fn sidebar(&mut self, ui: &mut Ui, side: Side) {
        if side == Side::Right {
            ScrollArea::vertical().id_salt("properties").show(ui, |ui| {
                ui.heading(MODES.iter().find(|m| m.0 == self.shell.mode).unwrap().2);
                ui.separator();
                if let Some(mut visible) = self.viewer.visible()
                    && ui.checkbox(&mut visible, "Visible").changed()
                    && let Err(e) = self.viewer.set_visible(visible)
                {
                    self.error = Some(e.to_string());
                }
                ui.checkbox(&mut self.guides, "Axes");
                if let Some(asset) = self.viewer.selected_asset() {
                    ui.strong(asset.name);
                    ui.monospace(format!(
                        "{} points\n{} SH coefficients\n{} bytes",
                        asset.points, asset.sh_count, asset.bytes
                    ));
                }
                ui.separator();
                match self.shell.mode {
                    Mode::Inspect => {
                        ui.label("Drag to orbit · scroll to zoom\nRight drag to fly · F to fit");
                    }
                    Mode::Clean => {
                        if let Some(node) = self.viewer.preview()
                            && let Some(asset) = self.viewer.request([1, 1]).and_then(|r| r.asset())
                            && let Some(tool) = self.selections.get_mut(&asset)
                        {
                            tool.controls(ui, node);
                        }
                    }
                    Mode::Edit => {
                        if ui.button("Edit Run").clicked() {
                            self.editor = Some(Default::default());
                        }
                    }
                    Mode::Train => {
                        ui.add_enabled_ui(!self.shell.busy, |ui| {
                            if ui.button("Train photos / video").clicked() {
                                self.photos = Some(Default::default());
                            }
                            if ui.button("Training").clicked() {
                                self.training = Some(Default::default());
                            }
                        });
                    }
                    Mode::Animate => {
                        if ui.button("Timeline").clicked() {
                            self.shell.chrome.toggle_drawer(Drawer::Timeline);
                        }
                    }
                }
            });
            return;
        }
        let language = self.preferences.language;
        self.shell.submit_filter_if_ready(ui.ctx());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.;
            let tab_width = (ui.available_width() / 3.).max(1.);
            let tabs = [
                (Page::Scene, "dock.scene"),
                (Page::Assets, "dock.assets"),
                (Page::History, "dock.history"),
            ];
            for (page, key) in tabs {
                let label = pensieve_ui::i18n::text(key, language).unwrap_or(key);
                let (id, rect) = ui.allocate_space(vec2(tab_width, 30.));
                let response = ui.interact(rect, id, Sense::click());
                if response.clicked() {
                    self.shell.page = page;
                }
                let active = self.shell.page == page;
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    egui::TextStyle::Button.resolve(ui.style()),
                    if active {
                        theme::PRIMARY
                    } else if response.hovered() {
                        egui::Color32::from_rgb(190, 196, 207)
                    } else {
                        theme::SECONDARY
                    },
                );
                if active {
                    ui.painter().rect_filled(
                        Rect::from_min_max(
                            egui::pos2(rect.left(), rect.bottom() - 2.),
                            egui::pos2(rect.right(), rect.bottom()),
                        ),
                        0.,
                        theme::ACCENT,
                    );
                }
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            let clear_width =
                if self.shell.pending_filter.is_empty() && self.shell.filter.is_empty() {
                    0.
                } else {
                    28.
                };
            let edit_width = (ui.available_width() - clear_width - 4.).max(40.);
            let response = ui.add_sized(
                vec2(edit_width, theme::CONTROL_HEIGHT),
                TextEdit::singleline(&mut self.shell.pending_filter)
                    .id(egui::Id::new("studio.filter"))
                    .hint_text(
                        pensieve_ui::i18n::text("dock.search_placeholder", language)
                            .unwrap_or("Search"),
                    ),
            );
            if response.changed() {
                self.shell.filter_changed(ui.ctx());
            }
            if response.has_focus() {
                ui.painter().rect_stroke(
                    response.rect,
                    theme::CONTROL_RADIUS,
                    egui::Stroke::new(2., theme::FOCUS),
                    egui::StrokeKind::Inside,
                );
            }
            if clear_width > 0.
                && ui
                    .add_sized(
                        vec2(clear_width, theme::CONTROL_HEIGHT),
                        Button::new("×").sense(Sense::click()),
                    )
                    .on_hover_text(
                        pensieve_ui::i18n::text("dock.clear_search", language)
                            .unwrap_or("Clear search"),
                    )
                    .clicked()
            {
                self.shell.clear_filter();
                ui.ctx().request_repaint();
            }
        });
        let visible_filter = self.shell.filter.clone();
        ScrollArea::vertical()
            .id_salt(self.shell.page as u8)
            .show(ui, |ui| match self.shell.page {
                Page::Scene => {
                    let (visible, direct) =
                        pensieve_ui::scene::filtered_scene_ids(&self.viewer, &visible_filter);
                    if !visible_filter.trim().is_empty() && visible.is_empty() {
                        self.search_empty(ui, language, &visible_filter);
                        return;
                    }
                    if ui
                        .button(
                            pensieve_ui::i18n::text("dock.add_group", language)
                                .unwrap_or("Add group"),
                        )
                        .clicked()
                        && let Err(e) = self.viewer.add_group()
                    {
                        self.error = Some(e.to_string());
                    }
                    let rows = self.viewer.rows();
                    let parents: BTreeMap<_, _> =
                        rows.iter().map(|row| (row.id, row.node.parent)).collect();
                    let expanded = matching_ancestors(&direct, &parents);
                    let mut select = None;
                    let mut toggle = None;
                    let mut fold = None;
                    for row in &rows {
                        if !visible.contains(&row.id)
                            || collapsed_by_ancestor(
                                row,
                                &parents,
                                &self.shell.collapsed_groups,
                                &expanded,
                            )
                        {
                            continue;
                        }
                        let has_children =
                            rows.iter().any(|child| child.node.parent == Some(row.id));
                        let group =
                            matches!(row.node.kind, pensieve_application::viewer::NodeKind::Group);
                        let folded = self.shell.collapsed_groups.contains(&row.id)
                            && !expanded.contains(&row.id);
                        ui.push_id(row.id, |ui| {
                            ui.horizontal(|ui| {
                                ui.add_space((row.depth as f32 * 10.).min(48.));
                                if group && has_children {
                                    if ui.small_button(if folded { "▸" } else { "▾" }).clicked()
                                    {
                                        fold = Some(row.id);
                                    }
                                } else {
                                    ui.add_space(18.);
                                }
                                let mut visible_state = row.visible;
                                if ui
                                    .add(egui::Checkbox::without_text(&mut visible_state))
                                    .changed()
                                {
                                    toggle = Some((row.id, visible_state));
                                }
                                let prefix = format!("#{}  ", row.id.0);
                                if ui
                                    .add(
                                        Button::selectable(
                                            self.viewer.selected() == Some(row.id),
                                            prefixed_highlighted_job(
                                                ui,
                                                &prefix,
                                                &row.node.name,
                                                &visible_filter,
                                                if row.effective {
                                                    theme::PRIMARY
                                                } else {
                                                    theme::MUTED
                                                },
                                            ),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(format!("{prefix}{}", row.node.name))
                                    .clicked()
                                {
                                    select = Some(row.id);
                                }
                            });
                        });
                    }
                    if let Some(id) = fold
                        && !self.shell.collapsed_groups.insert(id)
                    {
                        self.shell.collapsed_groups.remove(&id);
                    }
                    if let Some(id) = select
                        && let Err(e) = self.viewer.select(id)
                    {
                        self.error = Some(e.to_string());
                    }
                    if let Some((id, visible_state)) = toggle
                        && let Err(e) = self.viewer.set_node_visible(id, visible_state)
                    {
                        self.error = Some(e.to_string());
                    }
                }
                Page::Assets => {
                    if visible_filter.trim().is_empty() {
                        self.asset_panel
                            .show(ui, &mut self.viewer, &self.brush, &mut self.next);
                    } else {
                        let mut found = false;
                        if let Some(project) = self.viewer.project() {
                            for (&id, version) in self.viewer.versions() {
                                let Some(asset) = project.assets().get(&id) else {
                                    continue;
                                };
                                let lineage = format!("{} {:?}", asset.name, version.origin);
                                if pensieve_ui::search::matches(&visible_filter, &lineage) {
                                    found = true;
                                    let prefix = format!("#{}  ", id.0);
                                    ui.add(Label::new(prefixed_highlighted_job(
                                        ui,
                                        &prefix,
                                        &asset.name,
                                        &visible_filter,
                                        theme::PRIMARY,
                                    )));
                                    let details = format!(
                                        "#{} v{}.{}",
                                        id.0, version.version.topology, version.version.data
                                    );
                                    ui.add(Label::new(highlighted_job(
                                        ui,
                                        &details,
                                        &visible_filter,
                                        theme::SECONDARY,
                                    )));
                                }
                            }
                        }
                        if !found {
                            self.search_empty(ui, language, &visible_filter);
                        }
                    }
                }
                Page::History => {
                    let mut found = false;
                    if let Some(report) = self.project.as_ref().and_then(|project| project.report())
                    {
                        for candidate in &report.candidates {
                            let name = candidate.name.as_deref().unwrap_or_else(|| {
                                pensieve_ui::i18n::text("dock.history", language)
                                    .unwrap_or("History")
                            });
                            if visible_filter.trim().is_empty()
                                || pensieve_ui::search::matches(&visible_filter, name)
                            {
                                found = true;
                                let prefix = format!("#{}  ", candidate.generation);
                                ui.add(Label::new(prefixed_highlighted_job(
                                    ui,
                                    &prefix,
                                    name,
                                    &visible_filter,
                                    theme::PRIMARY,
                                )));
                            }
                        }
                    }
                    if !found {
                        if visible_filter.trim().is_empty() {
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    pensieve_ui::i18n::text("dock.history_empty", language)
                                        .unwrap_or("No history yet"),
                                );
                            });
                        } else {
                            self.search_empty(ui, language, &visible_filter);
                            return;
                        }
                    }
                    if ui
                        .button(
                            pensieve_ui::i18n::text("dock.project_history", language)
                                .unwrap_or("Project history"),
                        )
                        .clicked()
                    {
                        self.project = Some(Default::default());
                    }
                    if ui
                        .button(
                            pensieve_ui::i18n::text("dock.edit_run", language)
                                .unwrap_or("Edit Run"),
                        )
                        .clicked()
                    {
                        self.editor = Some(Default::default());
                    }
                }
            });
    }

    fn search_empty(&mut self, ui: &mut Ui, language: pensieve_ui::i18n::Language, query: &str) {
        let text = pensieve_ui::i18n::format("dock.search_empty", language, &[("query", query)])
            .unwrap_or_else(|| format!("No results for “{query}”"));
        ui.add_space(24.);
        ui.vertical_centered(|ui| {
            ui.add(Label::new(text));
            if ui
                .button(
                    pensieve_ui::i18n::text("dock.clear_search", language)
                        .unwrap_or("Clear search"),
                )
                .clicked()
            {
                self.shell.clear_filter();
                ui.ctx().request_repaint();
            }
        });
    }

    fn tray(&mut self, ui: &mut Ui, tab: Drawer) {
        ScrollArea::vertical().show(ui, |ui| match tab {
            Drawer::Tasks => {
                self.job_cards(ui);
                if photos::summary(ui, self) {
                    self.result = None;
                }
            }
            Drawer::Timeline => {
                ui.heading("Timeline");
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.shell.mode == Mode::Animate,
                            Button::new(if self.shell.playing { "Pause" } else { "Play" }),
                        )
                        .clicked()
                    {
                        self.invoke_shell("timeline.play");
                    }
                    ui.monospace(format!("Frame {}", self.shell.playhead as u64));
                });
            }
            Drawer::Histogram => {
                ui.heading("Histogram");
                if let Some(asset) = self.viewer.selected_asset() {
                    ui.monospace(format!("{} points", asset.points));
                }
                ui.weak("No distribution computed");
            }
        });
    }

    fn dialogs(&mut self, ui: &Ui) {
        let dialog = self.shell.dialog;
        if dialog == Dialog::None {
            return;
        }
        let response = egui::Modal::new(egui::Id::new("studio.dialog")).show(ui.ctx(), |ui| {
            ui.set_max_width(460.);
            match dialog {
                Dialog::Import => {
                    ui.heading("Import model");
                    ui.label("Path to PLY or SOG");
                    ui.text_edit_singleline(&mut self.shell.path);
                    if ui.button("Open").clicked() {
                        self.pending.push_back(self.shell.path.trim().into());
                        ui.close();
                    }
                }
                Dialog::Export => {
                    ui.heading("Export");
                    if self.result.is_some() {
                        if photos::summary(ui, self) {
                            self.result = None;
                            ui.close();
                        }
                    } else if let Some(version) = self
                        .viewer
                        .preview()
                        .and_then(|id| self.viewer.target(id).ok())
                        .map(|t| t.expected)
                    {
                        ui.label("PLY path");
                        ui.text_edit_singleline(&mut self.save_as);
                        ui.label("SOG path");
                        ui.text_edit_singleline(&mut self.save_sog_as);
                        let ply = ui.button("Export PLY").clicked();
                        if ui.button("Export SOG").clicked() || ply {
                            let path = if ply {
                                &self.save_as
                            } else {
                                &self.save_sog_as
                            };
                            let job = self.shell.jobs.begin_export();
                            let saved = if ply {
                                pensieve_application::pipeline::export_model(
                                    self.viewer.gpu(),
                                    &self.brush,
                                    version,
                                    std::path::Path::new(path),
                                    &pensieve_core::Cancellation::default(),
                                )
                            } else {
                                pensieve_application::pipeline::export_model_version(
                                    self.viewer.gpu(),
                                    &self.brush,
                                    version,
                                    std::path::Path::new(path),
                                    Some(pensieve_io::sog::SogVersion::V3),
                                    &pensieve_core::Cancellation::default(),
                                )
                            };
                            self.export_status = Some(self.shell.jobs.exported(job, path, saved));
                        }
                        if let Some(s) = &self.export_status {
                            ui.label(s);
                        }
                    }
                }
                Dialog::Commands => {
                    ui.heading("Commands");
                    for (_, _, label, id) in MODES {
                        if ui.button(label).clicked() {
                            self.shell.queued = Some(id);
                            ui.close();
                        }
                    }
                }
                Dialog::None => {}
            }
            if ui.button("Close").clicked() {
                ui.close();
            }
        });
        if response.should_close() {
            self.shell.dialog = Dialog::None;
        }
    }

    pub(super) fn workspace(&mut self, ui: &mut Ui, current: &egui_wgpu::RenderState) {
        let screen = ui.available_rect_before_wrap();
        let width = screen.width();
        let narrow = width < 960.;
        self.job_frame(ui);
        self.collect_scene();
        let loaded = self.populated();
        if !loaded {
            self.shell.chrome = Chrome::default();
            self.shell.mode = Mode::Inspect;
            self.shell.playing = false;
            self.selecting = false;
        }
        if !narrow {
            self.shell.chrome.layout.overlay = None;
        }
        if !ui.memory(|m| m.top_modal_layer().is_some())
            && let Some(id) = self.shell.queued.take()
        {
            self.invoke_shell(id);
        }
        let telemetry = self.telemetry.sample();
        chrome::bar(ui, true, |ui| self.top(ui, width, telemetry));
        chrome::bar(ui, false, |ui| self.bottom(ui, width));
        let (layout, fraction) = self.shell.chrome.reveal(ui);
        if loaded && !narrow && fraction > 0. {
            for side in [Side::Left, Side::Right] {
                let index = side as usize;
                if layout.collapsed[index] {
                    continue;
                }
                let mut preference = layout.widths[index];
                if side == Side::Left && preference.is_none() {
                    preference = Some(240.);
                }
                chrome::dock(ui, side, width, &mut preference, fraction, |ui| {
                    self.sidebar(ui, side)
                });
                if side == Side::Left && preference.is_none() {
                    preference = Some(240.);
                }
                self.shell.chrome.layout.widths[index] = preference;
            }
        }
        if loaded && layout.tray.open && fraction > 0. && ui.available_height() > 40. {
            let mut height = layout.tray.height;
            chrome::drawer(ui, screen, &mut height, fraction, |ui| {
                self.tray(ui, layout.tray.tab)
            });
            self.shell.chrome.layout.tray.height = height;
        }
        if self.shell.playing && ui.ctx().current_pass_index() == 0 {
            self.shell.playhead += f64::from(ui.input(|i| i.stable_dt)) * 30.;
            ui.ctx().request_repaint();
        }
        let center = ui.available_rect_before_wrap();
        self.shell.center = Some(center);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::CANVAS))
            .show(ui, |ui| {
                if !loaded {
                    self.welcome_jobs(ui);
                }
                self.draw_view(ui, current, false);
            });
        self.shell.overlay = self
            .shell
            .chrome
            .layout
            .overlay
            .map(|side| chrome::overlay(ui, center, side, |ui| self.sidebar(ui, side)));
        if self.shell.jobs.covered() {
            self.shell.jobs.dialog(ui);
        } else {
            self.dialogs(ui);
        }
        self.sync_shell();
    }
}

// The standalone legacy Metal binary also imports app.rs without a
// libtest harness. Keep the offscreen fixture local to this test.
#[cfg(target_os = "macos")]
#[test]
fn fixed_layout_mode_shell_metal() {
    #[path = "shell/tests.rs"]
    mod tests;
    // Gpu::register pins one owner for the process lifetime. The scoped
    // desktop test owns a different device in the parent libtest process.
    if std::env::var_os("PENSIEVE_SHELL_METAL_CHILD").is_some() {
        tests::exercise();
        return;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "app::shell::fixed_layout_mode_shell_metal",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PENSIEVE_SHELL_METAL_CHILD", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8(result.stdout).unwrap();
    println!("{stdout}");
    eprintln!("{}", String::from_utf8_lossy(&result.stderr));
    assert!(result.status.success() && stdout.contains("SHELL METAL Existing"));
}

#[cfg(all(test, target_os = "macos"))]
#[allow(unused_imports)]
mod r2_vram_tests {
    use super::super::{Native, Studio, setup};
    use super::egui;
    use eframe::{App, egui_wgpu, wgpu};
    use egui::{Event, Key, PointerButton, Pos2, RawInput, Rect, vec2};
    use pensieve_studio::input::Action;
    use std::time::Duration;

    #[test]
    fn native_studio_dispatcher_keeps_fly_through_vram_popup_dismissal() {
        if std::env::var_os("PENSIEVE_VRAM_POPUP_METAL_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "app::shell::r2_vram_tests::native_studio_dispatcher_keeps_fly_through_vram_popup_dismissal",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("PENSIEVE_VRAM_POPUP_METAL_CHILD", "1")
                .output()
                .unwrap();
            println!("{}", String::from_utf8_lossy(&result.stdout));
            eprintln!("{}", String::from_utf8_lossy(&result.stderr));
            assert!(result.status.success());
            return;
        }
        let source = pollster::block_on(pensieve_gpu::Source::request(wgpu::Backends::METAL))
            .expect("Metal source");
        let owner = pollster::block_on(source.open()).expect("Metal handles");
        let config = egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup(&owner),
            ..Default::default()
        };
        let state = pollster::block_on(egui_wgpu::RenderState::create(
            &config,
            owner.instance(),
            None,
            Default::default(),
        ))
        .expect("egui render state");
        let mut studio = Studio::new(owner.clone(), state.renderer.clone()).expect("Studio");
        studio.input = Some(Default::default());
        let mut native = Native::new(owner, state.renderer.clone(), studio);
        native.app.input.as_mut().unwrap().set_fly(true);
        native.app.shell.vram.open = true;
        native.app.shell.vram.capsule_rect =
            Some(Rect::from_min_size(Pos2::new(700., 16.), vec2(168., 28.)));
        native.app.shell.vram.popup_rect =
            Some(Rect::from_min_size(Pos2::new(600., 52.), vec2(300., 180.)));

        let ctx = egui::Context::default();
        let popup = Pos2::new(700., 100.);
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960., 640.))),
            events: vec![
                Event::PointerMoved(popup),
                Event::PointerButton {
                    pos: popup,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: popup,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        native.raw_input_hook(&ctx, &mut raw);
        assert!(raw.events.is_empty());
        assert!(native.app.input.as_ref().unwrap().flying());
        assert!(native.app.shell.vram.open);

        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960., 640.))),
            events: vec![Event::Key {
                key: Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        native.raw_input_hook(&ctx, &mut raw);
        assert!(raw.events.is_empty());
        assert!(!native.app.shell.vram.open);
        assert!(native.app.input.as_ref().unwrap().flying());
        assert!(
            !native
                .app
                .input
                .as_ref()
                .unwrap()
                .deliveries
                .iter()
                .any(|delivery| delivery.action == Some(Action::ClearSelection))
        );
    }
}
