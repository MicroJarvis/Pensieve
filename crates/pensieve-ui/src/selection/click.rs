use super::{
    Failure, Operation, PickQuery, PickingMode, SelectionPanel, SelectionSet, SelectionTool,
};
use egui::{Event, PointerButton, Pos2, Rect, Ui};
use pensieve_application::{
    editing::{EditError, EditFrame, EditKind, EditLease, EditScheduler},
    picking::pick,
    scheduling::{ScheduledWork, Work},
};
use pensieve_brush::BrushViewer;
use pensieve_gpu::{Gpu, HostPoints};
use pensieve_scene::{SceneNodeId, camera::Camera};
use pensieve_viewport::{
    DoubleBuffer, ModelRequest, ReadFrame,
    click::{PixelPolygon, PixelRect, PixelViewport},
};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum ClickAction {
    Pick {
        logical: [f32; 2],
        pixel: [u32; 2],
        mode: PickingMode,
        operation: Operation,
    },
    /// A normalized physical-pixel rectangle derived from the two logical
    /// endpoints. The duplicate endpoint data makes replay deterministic.
    Rectangle {
        first: [f32; 2],
        second: [f32; 2],
        rect: PixelRect,
        mode: PickingMode,
        operation: Operation,
    },
    /// Compatibility spelling for callers that used the short action name.
    RectPick {
        first: [f32; 2],
        second: [f32; 2],
        rect: PixelRect,
        mode: PickingMode,
        operation: Operation,
    },
    /// A deterministic logical pointer path plus its physical polygon.
    Lasso {
        path: Vec<[f32; 2]>,
        polygon: PixelPolygon,
        mode: PickingMode,
        operation: Operation,
    },
    Clear,
}

/// Replay resolves the pixel or rectangle from its original logical input
/// and queries the locked point table again under the original camera.
#[derive(Clone, Debug, PartialEq)]
pub struct ClickRecord {
    pub viewport: PixelViewport,
    pub camera: Camera,
    pub instance: SceneNodeId,
    pub frame: EditFrame,
    pub action: ClickAction,
}

type Sample = (Arc<ReadFrame>, ModelRequest);

struct Pending {
    node: SceneNodeId,
    viewport: PixelViewport,
    work: ScheduledWork<ModelRequest>,
    camera: Camera,
}

struct Display {
    request: ModelRequest,
    camera: Camera,
    viewport: PixelViewport,
    instance: SceneNodeId,
    frame: EditFrame,
    image: Arc<ReadFrame>,
}

/// Single-instance Studio preview. A new instance of the same uploaded asset
/// shares the point table and keeps its own stable-ID set and GPU bitmap.
pub struct ClickViewport {
    run: EditScheduler<ModelRequest, (), ()>,
    lease: Option<EditLease>,
    frames: DoubleBuffer,
    sequence: u64,
    pending: Option<Pending>,
    shown: Option<Display>,
    panel: SelectionPanel,
    selection: SelectionSet,
    pressed: Option<Pos2>,
    dragged: bool,
    clear: bool,
    path: Vec<Pos2>,
    dirty: bool,
    last: Option<ClickRecord>,
}

impl ClickViewport {
    pub fn new(host: Arc<HostPoints>) -> Result<Self, Failure> {
        let run = EditScheduler::published(host)?;
        Ok(Self {
            run,
            lease: None,
            frames: Default::default(),
            sequence: 0,
            pending: None,
            shown: None,
            panel: Default::default(),
            selection: Default::default(),
            pressed: None,
            dragged: false,
            clear: false,
            path: Vec::new(),
            dirty: false,
            last: None,
        })
    }

    /// Keep the per-instance sets across hide/show and workspace changes.
    pub fn suspend(&mut self) {
        self.pressed = None;
        self.dragged = false;
        self.clear = false;
        self.path.clear();
        self.shown = None;
        self.frames.suspend();
        if let Some(lease) = self.lease.take() {
            self.run.release(lease).expect("exclusive selection lease");
        }
        if let Some(pending) = self.pending.take() {
            let _ = self.run.complete_preview_or_io(&pending.work, false);
        }
    }

    pub fn selection(&self) -> &SelectionSet {
        &self.selection
    }
    pub fn last_record(&self) -> Option<&ClickRecord> {
        self.last.as_ref()
    }

    pub fn controls(&mut self, ui: &mut Ui, node: SceneNodeId) {
        let count = self
            .selection
            .published(node)
            .map_or(0, |(_, ids)| ids.len());
        self.clear = self.panel.controls(ui, count);
    }

    fn validate_host(&self, gpu: &Gpu) -> Result<(), Failure> {
        let points = self.run.points()?;
        let host = gpu
            .asset_store()
            .get(points.version().asset)
            .ok_or(EditError::StaleFrame)?;
        if !std::ptr::eq(host.points(), points) {
            return Err(EditError::SnapshotChanged.into());
        }
        Ok(())
    }

    /// Replace and Intersect with a background pixel empty the active set.
    /// Union and Subtract preserve it. Clear is a separate panel command.
    pub fn replay(
        &mut self,
        gpu: &Gpu,
        brush: &BrushViewer,
        record: &ClickRecord,
    ) -> Result<(), Failure> {
        self.validate_host(gpu)?;
        let shown = self.shown.as_ref().ok_or(EditError::StaleFrame)?;
        if record.viewport != shown.viewport
            || record.camera != shown.camera
            || record.frame != shown.frame
            || record.instance != shown.instance
            || record.frame.rendered_camera() != Some(shown.image.id())
        {
            return Err(EditError::StaleFrame.into());
        }
        let active = self.run.pick_instance(
            self.lease.ok_or(EditError::StaleLease)?,
            &record.frame,
            record.instance,
        )?;
        self.selection.selected(&active)?;
        match record.action {
            ClickAction::Clear => self.selection.clear(gpu, &active)?,
            ClickAction::Pick {
                logical,
                pixel,
                mode,
                operation,
            } => {
                if record.viewport.pixel(logical) != Some(pixel) || operation == Operation::Clear {
                    return Err(EditError::InvalidSelection.into());
                }
                // Use the largest local hit table permitted by the frame budget.
                let query = (1..=64)
                    .rev()
                    .find_map(|slots| PickQuery::new(record.camera, pixel, [1, 1], slots))
                    .ok_or(EditError::InvalidSelection)?;
                let sources = [active];
                let hits = pick(brush, gpu, query, &sources)?;
                self.selection
                    .apply_picks(gpu, &sources, query, hits, mode, operation)?;
            }
            ClickAction::Rectangle {
                first,
                second,
                rect,
                mode,
                operation,
            }
            | ClickAction::RectPick {
                first,
                second,
                rect,
                mode,
                operation,
            } => {
                if rect.is_empty()
                    || record.viewport.rectangle(first, second) != Some(rect)
                    || operation == Operation::Clear
                {
                    return Err(EditError::InvalidSelection.into());
                }
                let points =
                    brush.pick_rectangle(gpu, record.camera, rect, active.input(), mode)?;
                self.selection.apply(gpu, &active, operation, &points)?;
            }
            ClickAction::Lasso {
                ref path,
                ref polygon,
                mode,
                operation,
            } => {
                if operation == Operation::Clear
                    || record.viewport.polygon(path) != Some(polygon.clone())
                {
                    return Err(EditError::InvalidSelection.into());
                }
                let points = brush.pick_lasso(gpu, record.camera, polygon, active.input(), mode)?;
                self.selection.apply(gpu, &active, operation, &points)?;
            }
        }
        self.dirty = true;
        self.last = Some(record.clone());
        Ok(())
    }

    fn submit(
        &mut self,
        gpu: &Gpu,
        brush: &BrushViewer,
        request: ModelRequest,
        node: SceneNodeId,
        viewport: PixelViewport,
    ) -> Result<(), Failure> {
        self.sequence = self.sequence.checked_add(1).ok_or(EditError::Exhausted)?;
        self.run.request_camera(self.sequence, request.clone());
        let work = self.run.dispatch_boundary().ok_or(EditError::InFlight)?;
        match brush.render_pickable(gpu, &mut self.frames, self.sequence, request) {
            Ok(camera) => {
                self.pending = Some(Pending {
                    work,
                    camera,
                    node,
                    viewport,
                })
            }
            Err(error) => {
                self.run.complete_preview_or_io(&work, false)?;
                return Err(error);
            }
        }
        Ok(())
    }

    fn update(
        &mut self,
        gpu: &Gpu,
        brush: &BrushViewer,
        request: ModelRequest,
        node: SceneNodeId,
        viewport: PixelViewport,
    ) -> Result<Option<Sample>, Failure> {
        if !self.dirty
            && let Some(s) = &self.shown
            && s.request == request
            && s.instance == node
            && s.viewport == viewport
        {
            return Ok(Some((s.image.clone(), request)));
        }
        self.shown = None;
        self.pressed = None;
        self.path.clear();
        self.dirty = false;
        if request.asset() != Some(self.run.points()?.version().asset) {
            return Err(EditError::SnapshotChanged.into());
        }
        if self.lease.is_none() {
            let pause = self.run.request_edit(EditKind::Select)?;
            self.run.confirm_pause(pause)?;
            self.lease = Some(self.run.acquire(pause)?);
        }
        let mut transient = None;
        if self.pending.is_some() {
            gpu.handles().device().poll(eframe::wgpu::PollType::Poll)?;
            let Some(mut image) = self.frames.take(Some(self.sequence)) else {
                return Ok(None);
            };
            let pending = self.pending.take().unwrap();
            let Pending { work, camera, .. } = pending;
            let Work::Render { sequence, pose } = work.work() else {
                return Err(EditError::StaleFrame.into());
            };
            let compatible =
                *sequence == image.id() && pending.node == node && pending.viewport == viewport;
            let current = compatible && *pose == request;
            if self.run.complete_preview_or_io(&work, current)? {
                let frame = self.run.preview()?;
                let active = self.run.pick_instance(
                    self.lease.ok_or(EditError::StaleLease)?,
                    &frame,
                    node,
                )?;
                self.selection.sync(gpu, &active)?;
                if !self.selection.selected(&active)?.is_empty() {
                    image.overlay(|target| {
                        self.selection.render(
                            gpu,
                            target,
                            camera,
                            &[(&active, Default::default())],
                            true,
                        )
                    })?;
                }
                let image = Arc::new(image);
                self.shown = Some(Display {
                    request: request.clone(),
                    viewport,
                    camera,
                    instance: node,
                    frame,
                    image: image.clone(),
                });
                return Ok(Some((image, request)));
            }
            // Keep navigation moving during a continuous drag. A completed
            // but superseded pose may be painted, never used for selection.
            if compatible {
                transient = Some((Arc::new(image), pose.clone()));
            }
        }
        self.submit(gpu, brush, request, node, viewport)?;
        Ok(transient)
    }

    /// Drive once per egui pass, after controls and camera navigation. A
    /// pending or failed frame never supplies a click or a background miss.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        gpu: &Gpu,
        brush: &BrushViewer,
        node: SceneNodeId,
        request: ModelRequest,
        rect: Rect,
    ) -> Result<Option<Sample>, Failure> {
        let clear = std::mem::take(&mut self.clear);
        let viewport = PixelViewport {
            min: rect.min.into(),
            max: rect.max.into(),
            pixels_per_point: ui.ctx().pixels_per_point(),
            size: request.size(),
        };
        let response = ui.interact(
            rect,
            ui.id().with("point selection"),
            egui::Sense::click_and_drag(),
        );
        self.validate_host(gpu)?;
        let was_ready = self.shown.is_some();
        let sample = self.update(gpu, brush, request, node, viewport)?;
        let Some(display) = self.shown.as_ref() else {
            ui.ctx().request_repaint();
            return Ok(sample);
        };
        if was_ready && ui.ctx().current_pass_index() == 0 {
            let clicked = pointer_click(
                &response,
                &mut self.pressed,
                &mut self.dragged,
                &mut self.path,
                viewport,
                self.panel.tool,
            );
            let action = if clear {
                Some(ClickAction::Clear)
            } else {
                clicked.and_then(|gesture| match gesture {
                    PointerGesture::Click { logical, pixel } => Some(ClickAction::Pick {
                        logical,
                        pixel,
                        mode: self.panel.mode,
                        operation: self.panel.operation(),
                    }),
                    PointerGesture::Rectangle { first, second } => {
                        let rect = viewport
                            .rectangle(first, second)
                            .unwrap_or(PixelRect::EMPTY);
                        (rect != PixelRect::EMPTY).then_some(ClickAction::Rectangle {
                            first,
                            second,
                            rect,
                            mode: self.panel.mode,
                            operation: self.panel.operation(),
                        })
                    }
                    PointerGesture::Lasso { path } => {
                        let polygon = viewport.polygon(&path)?;
                        Some(ClickAction::Lasso {
                            path,
                            polygon,
                            mode: self.panel.mode,
                            operation: self.panel.operation(),
                        })
                    }
                })
            };
            if let Some(action) = action {
                let record = ClickRecord {
                    action,
                    viewport,
                    camera: display.camera,
                    instance: node,
                    frame: display.frame.clone(),
                };
                self.replay(gpu, brush, &record)?;
                ui.ctx().request_repaint();
            }
        }
        if self.path.len() >= 2 {
            let points = self.path.to_vec();
            let painter = ui.painter();
            painter.line(
                points.clone(),
                egui::Stroke::new(1.5, egui::Color32::LIGHT_BLUE),
            );
            if let (Some(first), Some(last)) = (points.first(), points.last()) {
                painter.line(
                    vec![*last, *first],
                    egui::Stroke::new(1.5, egui::Color32::LIGHT_BLUE),
                );
            }
        }
        Ok(sample)
    }
}

// Preserve both endpoints until release, including presses outside the
// image. Only clicks require egui hit testing. Drags are clipped geometrically.
enum PointerGesture {
    Click { logical: [f32; 2], pixel: [u32; 2] },
    Rectangle { first: [f32; 2], second: [f32; 2] },
    Lasso { path: Vec<[f32; 2]> },
}

fn pointer_click(
    response: &egui::Response,
    pressed: &mut Option<Pos2>,
    dragged: &mut bool,
    path: &mut Vec<Pos2>,
    view: PixelViewport,
    tool: SelectionTool,
) -> Option<PointerGesture> {
    let clicked = response.clicked_by(PointerButton::Primary) && response.contains_pointer();
    response.ctx.input(|input| {
        let mut release = None;
        if !input.focused {
            *pressed = None;
            *dragged = false;
            path.clear();
            return None;
        }
        for event in &input.events {
            match *event {
                Event::PointerButton {
                    button: PointerButton::Primary,
                    pos,
                    pressed: true,
                    ..
                } => {
                    *pressed = Some(pos);
                    *dragged = false;
                    path.clear();
                    path.push(pos);
                }
                Event::PointerMoved(pos) => {
                    if let Some(start) = *pressed {
                        *dragged |= start != pos;
                        if path.last().is_none_or(|last| *last != pos) {
                            path.push(pos);
                        }
                    }
                }
                Event::PointerButton {
                    button: PointerButton::Primary,
                    pos,
                    pressed: false,
                    ..
                } => {
                    if let Some(start) = pressed.take() {
                        if path.last().is_none_or(|last| *last != pos) {
                            path.push(pos);
                        }
                        if *dragged || start != pos {
                            release = match tool {
                                SelectionTool::Rectangle => Some(PointerGesture::Rectangle {
                                    first: start.into(),
                                    second: pos.into(),
                                }),
                                SelectionTool::Lasso if path.len() >= 3 => {
                                    Some(PointerGesture::Lasso {
                                        path: path.iter().map(|p| (*p).into()).collect(),
                                    })
                                }
                                SelectionTool::Click | SelectionTool::Lasso => None,
                            };
                        } else if clicked && tool == SelectionTool::Click {
                            release = view.pixel(pos.into()).map(|pixel| PointerGesture::Click {
                                logical: pos.into(),
                                pixel,
                            });
                        }
                    }
                    *dragged = false;
                    path.clear();
                }
                Event::PointerGone
                | Event::WindowFocused(false)
                | Event::Zoom(_)
                | Event::MouseWheel { .. }
                | Event::Key {
                    key: egui::Key::Escape,
                    ..
                } => {
                    *pressed = None;
                    *dragged = false;
                    path.clear();
                }
                _ => (),
            }
        }
        release
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, Id, Key, MouseWheelUnit, RawInput, Rect, Sense, vec2};

    fn cancellation_clears_path(cancel: Event) {
        let ctx = Context::default();
        let mut path = Vec::new();
        let mut pressed = None;
        let mut dragged = false;
        let mut output = ctx.run_ui(
            RawInput {
                events: vec![
                    Event::PointerButton {
                        button: PointerButton::Primary,
                        pos: Pos2::new(10., 10.),
                        pressed: true,
                        modifiers: Default::default(),
                    },
                    Event::PointerMoved(Pos2::new(20., 20.)),
                    cancel,
                ],
                ..Default::default()
            },
            |ui| {
                let response = ui.interact(
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(100., 100.)),
                    Id::new("lasso cancellation"),
                    Sense::click_and_drag(),
                );
                pointer_click(
                    &response,
                    &mut pressed,
                    &mut dragged,
                    &mut path,
                    PixelViewport {
                        min: [0., 0.],
                        max: [100., 100.],
                        pixels_per_point: 1.,
                        size: [100, 100],
                    },
                    SelectionTool::Lasso,
                );
            },
        );
        output.textures_delta.clear();
        assert!(path.is_empty());
        assert!(pressed.is_none());
        assert!(!dragged);
    }

    #[test]
    fn escape_clears_lasso_preview() {
        cancellation_clears_path(Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        });
    }

    #[test]
    fn pointer_gone_clears_lasso_preview() {
        cancellation_clears_path(Event::PointerGone);
    }

    #[test]
    fn mouse_wheel_clears_lasso_preview() {
        cancellation_clears_path(Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0., 1.),
            modifiers: Default::default(),
            phase: egui::TouchPhase::Move,
        });
    }

    #[test]
    fn zoom_clears_lasso_preview() {
        cancellation_clears_path(Event::Zoom(1.1));
    }

    #[test]
    fn window_focus_loss_clears_lasso_preview() {
        cancellation_clears_path(Event::WindowFocused(false));
    }

    fn dragged_gesture(tool: SelectionTool) -> Option<PointerGesture> {
        let ctx = Context::default();
        let mut path = Vec::new();
        let mut pressed = None;
        let mut dragged = false;
        let mut gesture = None;
        let mut output = ctx.run_ui(
            RawInput {
                events: vec![
                    Event::PointerMoved(Pos2::new(10., 10.)),
                    Event::PointerButton {
                        button: PointerButton::Primary,
                        pos: Pos2::new(10., 10.),
                        pressed: true,
                        modifiers: Default::default(),
                    },
                    Event::PointerMoved(Pos2::new(20., 20.)),
                    Event::PointerButton {
                        button: PointerButton::Primary,
                        pos: Pos2::new(20., 20.),
                        pressed: false,
                        modifiers: Default::default(),
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let response = ui.interact(
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(100., 100.)),
                    Id::new("tool routing"),
                    Sense::click_and_drag(),
                );
                gesture = pointer_click(
                    &response,
                    &mut pressed,
                    &mut dragged,
                    &mut path,
                    PixelViewport {
                        min: [0., 0.],
                        max: [100., 100.],
                        pixels_per_point: 1.,
                        size: [100, 100],
                    },
                    tool,
                );
            },
        );
        output.textures_delta.clear();
        gesture
    }

    #[test]
    fn explicit_tool_mode_keeps_two_point_drag_out_of_lasso() {
        assert!(matches!(
            dragged_gesture(SelectionTool::Rectangle),
            Some(PointerGesture::Rectangle { .. })
        ));
        assert!(dragged_gesture(SelectionTool::Lasso).is_none());
    }
}
