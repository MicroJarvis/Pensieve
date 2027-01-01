//! Budget telemetry and the darkroom VRAM capsule.
//!
//! Sampling is deliberately separated from rendering. A frame can ask for the
//! same readout from the capsule, tooltip, and floating card without touching a
//! ledger more than once.

use crate::i18n::Language;
use crate::{i18n, theme};
use egui::{Color32, CornerRadius, Rect, Response, Sense, Stroke, StrokeKind, Ui, vec2};
use pensieve_gpu::{AllocationLedger, Budget, BudgetError};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

pub const SAMPLE_PERIOD: Duration = Duration::from_millis(500);
pub const GIB: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetChoice {
    pub active: Budget,
    pub pending: Option<Budget>,
    pub error: Option<BudgetError>,
}
impl BudgetChoice {
    pub const fn new(active: Budget) -> Self {
        Self {
            active,
            pending: None,
            error: None,
        }
    }
    pub fn choose(&mut self, ledger: &AllocationLedger, budget: Budget) -> bool {
        match ledger.change_budget(budget) {
            Ok(()) => {
                self.active = budget;
                self.pending = None;
                self.error = None;
                true
            }
            Err(error) => {
                self.pending = Some(budget);
                self.error = Some(error);
                false
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerReading {
    pub active_bytes: u64,
    pub reserved_bytes: u64,
    pub budget_bytes: u64,
    pub peak_bytes: u64,
    /// Four business buckets plus Other. Their sum equals active+reserved.
    pub parameters_bytes: u64,
    pub training_bytes: u64,
    pub editing_bytes: u64,
    pub rendering_bytes: u64,
    pub other_bytes: u64,
    /// Signed adapter/Metal currentAllocatedSize minus logical GPU bytes.
    pub platform_delta_bytes: Option<i128>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelReading {
    Available(LedgerReading),
    Unavailable { budget_bytes: u64 },
}

impl ChannelReading {
    pub const fn budget_bytes(self) -> u64 {
        match self {
            Self::Available(reading) => reading.budget_bytes,
            Self::Unavailable { budget_bytes } => budget_bytes,
        }
    }

    pub const fn available(self) -> bool {
        matches!(self, Self::Available(_))
    }

    pub const fn reading(self) -> Option<LedgerReading> {
        match self {
            Self::Available(reading) => Some(reading),
            Self::Unavailable { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TelemetryReadout {
    pub host: ChannelReading,
    pub gpu: ChannelReading,
}

impl TelemetryReadout {
    pub const fn unavailable() -> Self {
        Self {
            host: ChannelReading::Unavailable { budget_bytes: 0 },
            gpu: ChannelReading::Unavailable { budget_bytes: 0 },
        }
    }

    pub const fn gpu_reading(self) -> Option<LedgerReading> {
        self.gpu.reading()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramHealth {
    Missing,
    Healthy,
    Warning,
    Danger,
}

impl VramHealth {
    pub fn from_reading(reading: ChannelReading) -> Self {
        let Some(reading) = reading.reading() else {
            return Self::Missing;
        };
        if reading.budget_bytes == 0 {
            return Self::Missing;
        }
        let used = u128::from(reading.active_bytes.saturating_add(reading.reserved_bytes));
        let budget = u128::from(reading.budget_bytes);
        if used.saturating_mul(100) < budget.saturating_mul(75) {
            Self::Healthy
        } else if used.saturating_mul(100) <= budget.saturating_mul(90) {
            Self::Warning
        } else {
            Self::Danger
        }
    }

    pub const fn color(self) -> Color32 {
        match self {
            Self::Missing => theme::MUTED,
            Self::Healthy => theme::SUCCESS,
            Self::Warning => theme::WARNING,
            Self::Danger => theme::DANGER,
        }
    }
}

pub fn reading_from_ledger(ledger: &AllocationLedger) -> ChannelReading {
    let budget_bytes = ledger.budget().bytes();
    if budget_bytes == 0 {
        return ChannelReading::Unavailable { budget_bytes };
    }
    let snapshot = ledger.snapshot();
    let buckets = ledger.breakdown().business_buckets();
    ChannelReading::Available(LedgerReading {
        active_bytes: snapshot.active,
        reserved_bytes: snapshot.reserved,
        budget_bytes,
        peak_bytes: snapshot.peak_total,
        parameters_bytes: buckets[0],
        training_bytes: buckets[1],
        editing_bytes: buckets[2],
        rendering_bytes: buckets[3],
        other_bytes: buckets[4],
        platform_delta_bytes: ledger.platform_delta_bytes(),
    })
}

/// A source may return None when a channel is unavailable. The production
/// source below directly invokes AllocationLedger::snapshot for both ledgers.
pub type SampleSource = Arc<dyn Fn() -> Option<TelemetryReadout> + Send + Sync>;
pub type ClockSource = Arc<dyn Fn() -> Duration + Send + Sync>;
pub type PlatformSource = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

#[derive(Clone)]
struct CachedReadout {
    at: Duration,
    readout: TelemetryReadout,
}

pub struct TelemetrySampler {
    clock: ClockSource,
    source: SampleSource,
    cached: Option<CachedReadout>,
    samples: u64,
}

impl TelemetrySampler {
    pub fn from_ledgers(host: AllocationLedger, gpu: AllocationLedger) -> Self {
        Self::from_ledgers_with_platform(host, gpu, Arc::new(|| None))
    }

    /// Build a sampler whose source records a backend-owned allocation report
    /// before each logical read. Backends without a safe report stay unknown.
    pub fn from_ledgers_with_platform(
        host: AllocationLedger,
        gpu: AllocationLedger,
        platform: PlatformSource,
    ) -> Self {
        let start = Instant::now();
        Self::with_sources(
            Arc::new(move || start.elapsed()),
            Arc::new(move || {
                if let Some(observed) = platform() {
                    gpu.record_platform_bytes(observed);
                }
                Some(TelemetryReadout {
                    host: reading_from_ledger(&host),
                    gpu: reading_from_ledger(&gpu),
                })
            }),
        )
    }

    pub fn with_sources(clock: ClockSource, source: SampleSource) -> Self {
        Self {
            clock,
            source,
            cached: None,
            samples: 0,
        }
    }

    pub fn sample(&mut self) -> TelemetryReadout {
        let now = (self.clock)();
        if let Some(cached) = &self.cached
            && now.saturating_sub(cached.at) < SAMPLE_PERIOD
        {
            return cached.readout;
        }
        let readout = (self.source)().unwrap_or_else(TelemetryReadout::unavailable);
        self.cached = Some(CachedReadout { at: now, readout });
        self.samples = self.samples.saturating_add(1);
        readout
    }

    pub const fn sample_count(&self) -> u64 {
        self.samples
    }

    pub fn invalidate(&mut self) {
        self.cached = None;
    }
}

pub fn format_gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB as f64)
}

fn format_quota(bytes: u64) -> String {
    format!("{} GB", format_gib(bytes))
}

fn short_budget(bytes: u64) -> &'static str {
    if bytes == 2 * GIB {
        i18n::text("vram.lite_short", i18n::Language::En).unwrap_or("Lite")
    } else if bytes == 4 * GIB {
        i18n::text("vram.std_short", i18n::Language::En).unwrap_or("Std")
    } else if bytes == 8 * GIB {
        i18n::text("vram.pro_short", i18n::Language::En).unwrap_or("Pro")
    } else {
        i18n::text("vram.custom_short", i18n::Language::En).unwrap_or("Custom")
    }
}

fn used_bytes(channel: ChannelReading) -> Option<u64> {
    channel
        .reading()
        .map(|reading| reading.active_bytes.saturating_add(reading.reserved_bytes))
}

fn parse_custom_budget(input: &str) -> Result<Budget, &'static str> {
    let bytes = input
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|bytes| *bytes > 0)
        .ok_or("top.vram_budget_invalid")?;
    Budget::Custom(bytes)
        .validate()
        .map_err(|_| "top.vram_budget_startup")
}

pub fn format_capsule(channel: ChannelReading, compact: bool) -> String {
    let quota = channel.budget_bytes();
    let used = used_bytes(channel);
    if compact {
        match used {
            Some(used) if quota != 0 => format!(
                "{:.1}/{}G",
                used as f64 / GIB as f64,
                format_gib(quota).trim_end_matches(".0")
            ),
            _ => format!("--/{}G", format_gib(quota).trim_end_matches(".0")),
        }
    } else {
        match used {
            Some(used) if quota != 0 => format!(
                "VRAM {:.1} / {} [{}]",
                used as f64 / GIB as f64,
                format_quota(quota),
                short_budget(quota)
            ),
            _ => format!(
                "VRAM -- / {} [{}]",
                format_quota(quota),
                short_budget(quota)
            ),
        }
    }
}

fn paint_meter(ui: &Ui, rect: Rect, channel: ChannelReading) {
    let health = VramHealth::from_reading(channel);
    let pixels = 1. / ui.ctx().pixels_per_point();
    let mut meter = rect.shrink2(vec2(6., 0.));
    meter.min.y = meter.bottom() - 2. * pixels;
    ui.painter().rect_filled(meter, 0., theme::BORDER);
    let Some(used) = used_bytes(channel) else {
        ui.painter().rect_filled(meter, 0., theme::MUTED);
        return;
    };
    let budget = channel.budget_bytes();
    if budget == 0 {
        ui.painter().rect_filled(meter, 0., theme::MUTED);
        return;
    }
    let ratio = (used as f64 / budget as f64).clamp(0., 1.) as f32;
    meter.set_width(meter.width() * ratio);
    ui.painter().rect_filled(meter, 0., health.color());
    if health == VramHealth::Danger {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(pixels, theme::DANGER),
            StrokeKind::Inside,
        );
    }
}

#[derive(Default, Debug, Clone)]
pub struct CapsuleState {
    pub open: bool,
    pub capsule_rect: Option<Rect>,
    pub popup_rect: Option<Rect>,
    capsule_pressed: bool,
    toggle_requested: bool,
    budget_requested: Option<Budget>,
    custom_input: String,
    custom_input_budget: Option<u64>,
    budget_error: Option<&'static str>,
    reclaim_requested: bool,
    reclaimable_bytes: u64,
}

impl CapsuleState {
    /// Close on external pointer presses and consume Escape before the scene
    /// dispatcher sees either event.
    pub fn consume_dismissals(&mut self, events: &mut Vec<egui::Event>) {
        let capsule = self.capsule_rect;
        let popup = self.popup_rect;
        let was_open = self.open;
        let mut capsule_sequence = self.capsule_pressed;
        let mut dismiss = false;
        let mut consume_escape = false;
        let mut consume_capsule = false;
        let mut consume_dismiss_press = false;
        let mut toggle_capsule = false;
        for event in events.iter() {
            match event {
                egui::Event::PointerButton {
                    pos,
                    pressed: true,
                    button: egui::PointerButton::Primary,
                    ..
                } if capsule.is_some_and(|rect| rect.contains(*pos)) => {
                    self.capsule_pressed = true;
                    capsule_sequence = true;
                    consume_capsule = true;
                }
                egui::Event::PointerButton {
                    pos,
                    pressed: false,
                    button: egui::PointerButton::Primary,
                    ..
                } if self.capsule_pressed => {
                    toggle_capsule = capsule.is_some_and(|rect| rect.contains(*pos));
                    self.capsule_pressed = false;
                    consume_capsule = true;
                }
                egui::Event::PointerButton {
                    pos, pressed: true, ..
                } if was_open
                    && !capsule.is_some_and(|rect| rect.contains(*pos))
                    && !popup.is_some_and(|rect| rect.contains(*pos)) =>
                {
                    dismiss = true;
                    consume_dismiss_press = true;
                }
                egui::Event::Key {
                    key: egui::Key::Escape,
                    pressed: true,
                    ..
                } if was_open => {
                    dismiss = true;
                    consume_escape = true;
                }
                _ => {}
            }
        }
        if dismiss {
            self.open = false;
            self.popup_rect = None;
            self.capsule_pressed = false;
        } else if toggle_capsule {
            self.toggle_requested = true;
        }
        events.retain(|event| {
            if consume_escape
                && matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Escape,
                        pressed: true,
                        ..
                    }
                )
            {
                return false;
            }
            match event {
                egui::Event::PointerButton { pos, pressed, .. } => {
                    let in_capsule = capsule.is_some_and(|rect| rect.contains(*pos));
                    let in_popup = was_open && popup.is_some_and(|rect| rect.contains(*pos));
                    if consume_capsule && (in_capsule || (capsule_sequence && !*pressed)) {
                        return false;
                    }
                    if consume_dismiss_press && *pressed && !in_capsule && !in_popup {
                        return false;
                    }
                    true
                }
                _ => true,
            }
        });
    }

    pub fn take_budget_request(&mut self) -> Option<Budget> {
        self.budget_requested.take()
    }

    pub fn take_budget_error(&mut self) -> Option<&'static str> {
        self.budget_error.take()
    }

    pub fn take_reclaim_request(&mut self) -> bool {
        std::mem::take(&mut self.reclaim_requested)
    }

    pub fn set_reclaimable_bytes(&mut self, bytes: u64) {
        self.reclaimable_bytes = bytes;
    }

    pub fn restore_budget_input(&mut self, budget: Budget) {
        self.custom_input = budget.bytes().to_string();
        self.custom_input_budget = Some(budget.bytes());
    }

    pub fn show(&mut self, ui: &mut Ui, telemetry: TelemetryReadout, compact: bool) -> Response {
        self.show_with_language(ui, telemetry, compact, Language::En)
    }

    pub fn show_with_language(
        &mut self,
        ui: &mut Ui,
        telemetry: TelemetryReadout,
        compact: bool,
        language: Language,
    ) -> Response {
        let channel = telemetry.gpu;
        let health = VramHealth::from_reading(channel);
        let label = format_capsule(channel, compact);
        let response = ui
            .allocate_response(vec2(if compact { 82. } else { 168. }, 28.), Sense::click())
            .on_hover_ui(|ui| {
                ui.label(i18n::text("top.vram_health", language).unwrap_or("VRAM health"));
                match channel {
                    ChannelReading::Available(reading) if reading.budget_bytes > 0 => {
                        ui.monospace(format!(
                            "active={} B  reserved={} B",
                            reading.active_bytes, reading.reserved_bytes
                        ));
                    }
                    _ => {
                        let unavailable =
                            i18n::text("top.vram_unavailable", language).unwrap_or("Unavailable");
                        let quota = channel.budget_bytes();
                        if quota == 0 {
                            ui.colored_label(theme::MUTED, unavailable);
                        } else {
                            ui.colored_label(
                                theme::MUTED,
                                format!("{unavailable} / {}", format_quota(quota)),
                            );
                        }
                    }
                }
            });
        if std::mem::take(&mut self.toggle_requested) || response.clicked() {
            self.open = !self.open;
        }
        self.capsule_rect = Some(response.rect);
        ui.painter()
            .rect_filled(response.rect, CornerRadius::same(8), theme::ELEVATED);
        ui.painter().text(
            response.rect.center_top() + vec2(0., 7.),
            egui::Align2::CENTER_TOP,
            label,
            egui::FontId::monospace(theme::NUMERIC_SIZE),
            health.color(),
        );
        paint_meter(ui, response.rect, channel);
        self.popup_rect = None;
        if self.open {
            let popup = egui::Area::new(egui::Id::new("studio.vram-card"))
                .order(egui::Order::Foreground)
                .fixed_pos(response.rect.left_bottom() + vec2(-100., 8.))
                .show(ui.ctx(), |ui| {
                    egui::Frame::NONE
                        .fill(theme::FLOATING)
                        .stroke(Stroke::new(1., theme::BORDER))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            // The frame adds 10pt inner margin and a 1pt
                            // stroke on both sides. Keep the measured outer
                            // card at exactly 300pt across all window sizes.
                            ui.set_width(278.);
                            ui.strong(
                                i18n::text("top.vram_health", language).unwrap_or("VRAM health"),
                            );
                            ui.colored_label(
                                health.color(),
                                match health {
                                    VramHealth::Healthy => {
                                        i18n::text("state.ready", language).unwrap_or("Ready")
                                    }
                                    VramHealth::Warning => "75–90%",
                                    VramHealth::Danger => ">90%",
                                    VramHealth::Missing => {
                                        i18n::text("top.vram_unavailable", language)
                                            .unwrap_or("Unavailable")
                                    }
                                },
                            );
                            ui.separator();
                            show_channel(
                                ui,
                                i18n::text("top.vram_gpu", language).unwrap_or("GPU"),
                                telemetry.gpu,
                            );
                            show_channel(
                                ui,
                                i18n::text("top.vram_host", language).unwrap_or("Host"),
                                telemetry.host,
                            );
                            ui.separator();
                            ui.strong(
                                i18n::text("top.vram_breakdown", language)
                                    .unwrap_or("Allocation breakdown"),
                            );
                            show_breakdown(ui, telemetry, language);
                            let reclaimable = self.reclaimable_bytes;
                            let reclaim = ui
                                .add_enabled(
                                    reclaimable > 0,
                                    egui::Button::new(
                                        i18n::text("top.vram_reclaim", language)
                                            .unwrap_or("Release reclaimable memory"),
                                    ),
                                )
                                .on_disabled_hover_text(
                                    i18n::text("top.vram_reclaim_disabled", language)
                                        .unwrap_or("No reclaimable memory"),
                                );
                            if reclaim.clicked() {
                                self.reclaim_requested = true;
                            }
                            ui.separator();
                            ui.strong(
                                i18n::text("top.vram_budget", language).unwrap_or("VRAM budget"),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for (budget, key) in [
                                    (Budget::Lite, "vram.lite"),
                                    (Budget::Standard, "vram.std"),
                                    (Budget::Pro, "vram.pro"),
                                ] {
                                    let active = telemetry.gpu.budget_bytes() == budget.bytes();
                                    let response = ui
                                        .add_enabled(
                                            !active,
                                            egui::Button::new(
                                                i18n::text(key, language).unwrap_or("Budget"),
                                            ),
                                        )
                                        .on_disabled_hover_text(
                                            i18n::text("top.vram_budget_current", language)
                                                .unwrap_or("Current budget"),
                                        );
                                    if response.clicked() {
                                        self.budget_error = None;
                                        self.budget_requested = Some(budget);
                                    }
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(
                                    i18n::text("top.vram_custom_bytes", language)
                                        .unwrap_or("Custom (bytes)"),
                                );
                                let budget_bytes = telemetry.gpu.budget_bytes();
                                let edit_id = ui.make_persistent_id("studio.vram.custom_budget");
                                let edit = ui.add(
                                    egui::TextEdit::singleline(&mut self.custom_input)
                                        .id(edit_id)
                                        .desired_width(130.),
                                );
                                // A focused edit owns its transient text,
                                // including an intentionally empty value.
                                // Synchronize only after focus has left or a
                                // different effective budget was applied.
                                if !edit.has_focus()
                                    && self.custom_input_budget != Some(budget_bytes)
                                {
                                    self.custom_input = budget_bytes.to_string();
                                    self.custom_input_budget = Some(budget_bytes);
                                }
                                if edit.lost_focus()
                                    && ui.input(|input| input.key_pressed(egui::Key::Enter))
                                {
                                    let old = telemetry.gpu.budget_bytes();
                                    match parse_custom_budget(&self.custom_input) {
                                        Ok(budget) => {
                                            self.budget_error = None;
                                            self.budget_requested = Some(budget);
                                        }
                                        Err(key) => {
                                            self.custom_input = old.to_string();
                                            self.budget_error = Some(key);
                                        }
                                    }
                                }
                            });
                            if let Some(key) = self.budget_error {
                                ui.colored_label(
                                    theme::DANGER,
                                    i18n::text(key, language).unwrap_or("Invalid budget"),
                                );
                            }
                        });
                });
            self.popup_rect = Some(popup.response.rect);
        }
        response
    }
}

fn show_channel(ui: &mut Ui, label: &str, channel: ChannelReading) {
    ui.strong(label);
    match channel {
        ChannelReading::Available(reading) => {
            for (name, value) in [
                ("active_bytes", reading.active_bytes),
                ("reserved_bytes", reading.reserved_bytes),
                ("budget_bytes", reading.budget_bytes),
                ("peak_bytes", reading.peak_bytes),
            ] {
                ui.monospace(format!("{name} {value} B"));
            }
        }
        ChannelReading::Unavailable { budget_bytes } => {
            ui.colored_label(theme::MUTED, format!("-- / {}", format_quota(budget_bytes)));
        }
    }
}

fn show_breakdown(ui: &mut Ui, telemetry: TelemetryReadout, language: Language) {
    let labels = [
        ("top.vram_parameters", "Parameters", 0),
        ("top.vram_training", "Training", 1),
        ("top.vram_editing", "Editing", 2),
        ("top.vram_rendering", "Rendering", 3),
        ("top.vram_other", "Other", 4),
    ];
    let reading = telemetry.gpu.reading();
    for (key, fallback, index) in labels {
        let label = i18n::text(key, language).unwrap_or(fallback);
        ui.monospace(match reading {
            Some(reading) => {
                let value = [
                    reading.parameters_bytes,
                    reading.training_bytes,
                    reading.editing_bytes,
                    reading.rendering_bytes,
                    reading.other_bytes,
                ][index];
                format!("{label} {value} B")
            }
            None => format!("{label} --"),
        });
    }
    if let Some(reading) = reading {
        let platform = match reading.platform_delta_bytes {
            Some(delta) => format!("Platform delta {delta} B"),
            None => "Platform delta unknown".to_owned(),
        };
        ui.monospace(platform);
        let buckets = reading
            .parameters_bytes
            .saturating_add(reading.training_bytes)
            .saturating_add(reading.editing_bytes)
            .saturating_add(reading.rendering_bytes)
            .saturating_add(reading.other_bytes);
        debug_assert_eq!(
            buckets,
            reading.active_bytes.saturating_add(reading.reserved_bytes)
        );
    }
}

pub fn budget_name(budget: Budget) -> &'static str {
    short_budget(budget.bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    fn reading(active: u64, reserved: u64, budget: u64) -> ChannelReading {
        ChannelReading::Available(LedgerReading {
            active_bytes: active,
            reserved_bytes: reserved,
            budget_bytes: budget,
            peak_bytes: active.max(reserved),
            parameters_bytes: 0,
            training_bytes: 0,
            editing_bytes: 0,
            rendering_bytes: 0,
            other_bytes: active.saturating_add(reserved),
            platform_delta_bytes: Some(0),
        })
    }

    #[test]
    fn unknown_platform_remains_unknown() {
        let reading = LedgerReading {
            active_bytes: 7,
            reserved_bytes: 0,
            budget_bytes: 1024,
            peak_bytes: 7,
            parameters_bytes: 0,
            training_bytes: 0,
            editing_bytes: 0,
            rendering_bytes: 0,
            other_bytes: 7,
            platform_delta_bytes: None,
        };
        assert_eq!(reading.platform_delta_bytes, None);
        assert_eq!(reading.other_bytes, reading.active_bytes);
    }

    #[test]
    fn exact_thresholds_and_over_budget_clamp() {
        let budget = 100;
        assert_eq!(
            VramHealth::from_reading(reading(74, 0, budget)),
            VramHealth::Healthy
        );
        assert_eq!(
            VramHealth::from_reading(reading(75, 0, budget)),
            VramHealth::Warning
        );
        assert_eq!(
            VramHealth::from_reading(reading(90, 0, budget)),
            VramHealth::Warning
        );
        assert_eq!(
            VramHealth::from_reading(reading(91, 0, budget)),
            VramHealth::Danger
        );
        assert_eq!(
            VramHealth::from_reading(reading(101, 0, budget)),
            VramHealth::Danger
        );
    }

    #[test]
    fn zero_budget_and_missing_are_unavailable() {
        assert_eq!(
            VramHealth::from_reading(ChannelReading::Unavailable { budget_bytes: 0 }),
            VramHealth::Missing
        );
        assert_eq!(
            VramHealth::from_reading(reading(1, 0, 0)),
            VramHealth::Missing
        );
    }

    #[test]
    fn custom_budget_rejects_empty_negative_zero_overflow_and_startup() {
        for input in ["", "-1", "0", "18446744073709551616"] {
            assert_eq!(parse_custom_budget(input), Err("top.vram_budget_invalid"));
        }
        assert_eq!(
            parse_custom_budget(&(Budget::STARTUP_BYTES - 1).to_string()),
            Err("top.vram_budget_startup")
        );
        assert_eq!(
            parse_custom_budget(&Budget::STARTUP_BYTES.to_string()),
            Ok(Budget::Custom(Budget::STARTUP_BYTES))
        );
    }

    #[test]
    fn cache_samples_once_until_period_elapses() {
        let now = Arc::new(AtomicU64::new(0));
        let calls = Arc::new(AtomicU64::new(0));
        let clock_now = now.clone();
        let source_calls = calls.clone();
        let mut sampler = TelemetrySampler::with_sources(
            Arc::new(move || Duration::from_millis(clock_now.load(Ordering::Relaxed))),
            Arc::new(move || {
                source_calls.fetch_add(1, Ordering::Relaxed);
                Some(TelemetryReadout::unavailable())
            }),
        );
        for _ in 0..4 {
            sampler.sample();
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        now.store(499, Ordering::Relaxed);
        sampler.sample();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        now.store(500, Ordering::Relaxed);
        sampler.sample();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(sampler.sample_count(), 2);
    }
}
