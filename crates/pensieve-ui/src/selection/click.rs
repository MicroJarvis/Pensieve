use super::{
    Failure, Operation, PickQuery, PickingMode, SelectionPanel, SelectionSet, SelectionTool,
};
use crate::i18n;
use egui::{Event, PointerButton, Pos2, Rect, Ui, vec2};
use pensieve_application::{
    editing::{EditError, EditFrame, EditKind, EditLease, EditScheduler},
    picking::pick,
    scheduling::{ScheduledWork, Work},
};
use pensieve_brush::BrushViewer;
use pensieve_editor::outlier::{OutlierQuery, OutlierSelection, select_cpu_cancellable};
use pensieve_gpu::{BoxSelectQuery, Gpu, HostPoints, SphereSelectQuery};
use pensieve_gpu::{
    color_select::ColorSelectQuery,
    opacity_select::{OpacitySelectQuery, OpacitySelection},
};
use pensieve_scene::Mask;
use pensieve_scene::{DVec2, DVec3};
use pensieve_scene::{InstanceState, SceneNodeId, camera::Camera};
use pensieve_viewport::{
    DoubleBuffer, Frustum, ModelRequest, ProjectionMode, ReadFrame,
    click::{PixelBrush, PixelPolygon, PixelRect, PixelViewport},
};
use std::{
    collections::BTreeSet,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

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
    /// Logical path/radius plus a checked physical sweep for replay.
    Brush {
        path: Vec<[f32; 2]>,
        radius: f32,
        stroke: PixelBrush,
        mode: PickingMode,
        operation: Operation,
    },
    Sphere {
        query: SphereSelectQuery,
        state: InstanceState,
        operation: Operation,
    },
    Box {
        query: BoxSelectQuery,
        state: InstanceState,
        operation: Operation,
    },
    Color {
        query: ColorSelectQuery,
        operation: Operation,
    },
    Opacity {
        query: OpacitySelectQuery,
        operation: Operation,
    },
    Outlier {
        query: OutlierQuery,
        operation: Operation,
    },
    Clear,
}

/// Replay resolves the physical geometry from its original logical input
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

#[derive(Clone)]
struct Display {
    request: ModelRequest,
    camera: Camera,
    viewport: PixelViewport,
    instance: SceneNodeId,
    frame: EditFrame,
    image: Arc<ReadFrame>,
}

struct OutlierJob {
    cancel: Arc<AtomicBool>,
    receiver: Receiver<Result<OutlierSelection, String>>,
    query: OutlierQuery,
    operation: Operation,
    node: SceneNodeId,
    frame: EditFrame,
    camera: Camera,
    viewport: PixelViewport,
    evaluated_source: Option<pensieve_scene::PointVersion>,
    evaluated_stack: Option<u64>,
}

impl Drop for OutlierJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OpacityPreviewKey {
    frame: EditFrame,
    evaluated_source: Option<pensieve_scene::PointVersion>,
    evaluated_stack: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
enum WorldDrag {
    SphereCenter {
        initial: SphereSelectQuery,
        start: DVec3,
        plane_point: DVec3,
        plane_normal: DVec3,
    },
    SphereRadius {
        initial: SphereSelectQuery,
        axis: usize,
        sign: f64,
        start: DVec3,
        plane_point: DVec3,
    },
    BoxFace {
        initial: BoxSelectQuery,
        axis: usize,
        sign: f64,
        start: DVec3,
        plane_point: DVec3,
    },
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
    sphere: SphereSelectQuery,
    box_corners: BoxSelectQuery,
    wireframe: bool,
    apply_world: bool,
    selection: SelectionSet,
    hover: Option<Pos2>,
    skip_pointer: bool,
    locked: bool,
    isolated: bool,
    pressed: Option<Pos2>,
    press_modifiers: Option<egui::Modifiers>,
    dragged: bool,
    clear: bool,
    path: Vec<Pos2>,
    dirty: bool,
    last: Option<ClickRecord>,
    selection_history: Vec<BTreeSet<pensieve_scene::StablePointId>>,
    selection_cursor: usize,
    world_drag: Option<WorldDrag>,
    world_cancel: Option<(SelectionTool, SphereSelectQuery, BoxSelectQuery)>,
    commit_world: bool,
    world_error: Option<String>,
    candidate_ids: BTreeSet<pensieve_scene::StablePointId>,
    candidate_points: Vec<Pos2>,
    candidate_cache: Option<CandidateCacheKey>,
    opacity_preview: Option<OpacitySelection>,
    opacity_preview_key: Option<OpacityPreviewKey>,
    opacity_preview_generation: u64,
    opacity_preview_due: Option<Instant>,
    clear_after_frame: bool,
    outlier_job: Option<OutlierJob>,
    outlier_preview: Option<OutlierSelection>,
    outlier_reason: Option<String>,
    color_preview: Option<ColorPreview>,
    last_sample_pixel: Option<[u32; 2]>,
    sample_pipeline: OnceLock<eframe::wgpu::ComputePipeline>,
    last_camera: Option<Camera>,
}

// DragValue clamps parsed NaN and infinities to finite endpoints before
// returning them. Reject those inputs first, preserving egui's minus sign
// and whitespace handling for ordinary numbers.
fn sphere_number(text: &str) -> Option<f64> {
    text.replace(char::is_whitespace, "")
        .replace('−', "-")
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

// Parse directly at the precision of the stored corner. A finite f64
// such as 1e40 must not be clamped into an apparently valid f32.
fn box_number(text: &str) -> Option<f64> {
    text.trim()
        .replace('−', "-")
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
        .map(f64::from)
}

const WORLD_HANDLE_RADIUS: f32 = 11.0;
const MIN_WORLD_SIZE: f32 = 1.0e-4;

fn camera_normal(camera: Camera) -> DVec3 {
    camera.pose.orientation() * DVec3::Z
}

fn world_to_ui(camera: Camera, rect: Rect, pixels_per_point: f32, world: [f32; 3]) -> Option<Pos2> {
    let projected = Frustum(camera)
        .project(DVec3::from_array(world.map(f64::from)))
        .ok()?
        .pixel;
    let scale = f64::from(pixels_per_point);
    Some(rect.min + vec2((projected.x / scale) as f32, (projected.y / scale) as f32))
}

fn ui_ray(
    camera: Camera,
    rect: Rect,
    pixels_per_point: f32,
    point: Pos2,
) -> Option<pensieve_viewport::Ray> {
    let scale = f64::from(pixels_per_point);
    Frustum(camera)
        .ray(DVec2::new(
            f64::from(point.x - rect.min.x) * scale,
            f64::from(point.y - rect.min.y) * scale,
        ))
        .ok()
}

fn ray_plane(ray: pensieve_viewport::Ray, point: DVec3, normal: DVec3) -> Option<DVec3> {
    let normal = normal.try_normalize()?;
    let denominator = ray.direction.dot(normal);
    if denominator.abs() < 1.0e-9 {
        return None;
    }
    let distance = (point - ray.origin).dot(normal) / denominator;
    (distance.is_finite() && distance >= 0.0).then_some(ray.origin + ray.direction * distance)
}

fn ray_axis_nearest(
    ray: pensieve_viewport::Ray,
    axis_point: DVec3,
    axis: DVec3,
    screen_normal: DVec3,
) -> Option<DVec3> {
    let direction = ray.direction.try_normalize()?;
    let axis = axis.try_normalize()?;
    let offset = ray.origin - axis_point;
    let parallel = direction.dot(axis);
    let denominator = 1. - parallel * parallel;
    if denominator.abs() < 1.0e-9 {
        // A view ray parallel to the handle axis has no unique common point.
        // Intersect the ray with the screen plane through the handle, then
        // project that stable point back onto the axis.
        let on_screen = ray_plane(ray, axis_point, screen_normal)?;
        let distance = axis.dot(on_screen - axis_point);
        let point = axis_point + axis * distance;
        return point.is_finite().then_some(point);
    }
    let ray_distance = (parallel * axis.dot(offset) - direction.dot(offset)) / denominator;
    if !ray_distance.is_finite() || ray_distance < 0. {
        return None;
    }
    let axis_distance = axis.dot(offset) + parallel * ray_distance;
    let point = axis_point + axis * axis_distance;
    point.is_finite().then_some(point)
}

fn sphere_handles(query: SphereSelectQuery) -> [[f32; 3]; 7] {
    let axes = [
        [1., 0., 0.],
        [-1., 0., 0.],
        [0., 1., 0.],
        [0., -1., 0.],
        [0., 0., 1.],
        [0., 0., -1.],
    ];
    std::array::from_fn(|index| {
        if index == 0 {
            query.center
        } else {
            std::array::from_fn(|axis| query.center[axis] + axes[index - 1][axis] * query.radius)
        }
    })
}

fn box_face_handles(query: BoxSelectQuery) -> [[f32; 3]; 6] {
    let center = std::array::from_fn(|axis| (query.corner_a[axis] + query.corner_b[axis]) * 0.5);
    std::array::from_fn(|index| {
        let axis = index / 2;
        let sign = if index % 2 == 0 { 0. } else { 1. };
        let mut point = center;
        point[axis] = query.corner_a[axis] * (1. - sign) + query.corner_b[axis] * sign;
        point
    })
}

fn box_is_degenerate(query: BoxSelectQuery) -> bool {
    (0..3).any(|axis| (query.corner_a[axis] - query.corner_b[axis]).abs() < MIN_WORLD_SIZE)
}

fn clamp_box_coordinate(query: BoxSelectQuery, axis: usize, sign: f64, value: f64) -> f32 {
    let value = if sign < 0. {
        value.min(f64::from(query.corner_b[axis] - MIN_WORLD_SIZE))
    } else {
        value.max(f64::from(query.corner_a[axis] + MIN_WORLD_SIZE))
    };
    value as f32
}

#[derive(Clone, Debug)]
struct ColorPreview {
    pointer: Pos2,
    blocks: Vec<[u8; 4]>,
    extent: usize,
}

#[derive(Clone, PartialEq)]
struct CandidateCacheKey {
    tool: SelectionTool,
    camera: Camera,
    viewport: PixelViewport,
    frame: EditFrame,
    state: InstanceState,
    sphere: SphereSelectQuery,
    box_corners: BoxSelectQuery,
    color: Option<ColorSelectQuery>,
    opacity: Option<OpacitySelectQuery>,
}

fn sample_rgba8(
    gpu: &Gpu,
    frame: &ReadFrame,
    center: [u32; 2],
    pipeline_cache: &OnceLock<eframe::wgpu::ComputePipeline>,
) -> Result<Vec<[u8; 4]>, Failure> {
    use eframe::wgpu;

    const EXTENT: u32 = 5;
    const COUNT: usize = (EXTENT * EXTENT) as usize;
    let view = frame.sample_view(|image| image.view().clone());
    let size = view.texture().size();
    if size.width == 0 || size.height == 0 {
        return Err("empty color sample frame".into());
    }
    let max_origin = [
        size.width.saturating_sub(EXTENT),
        size.height.saturating_sub(EXTENT),
    ];
    let origin: [u32; 2] = std::array::from_fn(|axis| {
        let requested = i64::from(center[axis]) - i64::from(EXTENT / 2);
        requested.clamp(0, i64::from(max_origin[axis])) as u32
    });
    let output = gpu.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selection color sample output"),
        size: (COUNT * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })?;
    let staging = gpu.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selection color sample readback"),
        size: (COUNT * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })?;
    let params = gpu.create_buffer(&wgpu::BufferDescriptor {
        label: Some("selection color sample params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })?;
    gpu.handles().queue().write_buffer(
        params.resource(),
        0,
        &[
            origin[0].to_ne_bytes(),
            origin[1].to_ne_bytes(),
            size.width.to_ne_bytes(),
            size.height.to_ne_bytes(),
        ]
        .concat(),
    );
    let device = gpu.handles().device();
    let pipeline = pipeline_cache.get_or_init(|| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection color sample"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
                @group(0) @binding(0) var source: texture_2d<f32>;
                @group(0) @binding(1) var<uniform> params: vec4u;
                @group(0) @binding(2) var<storage, read_write> pixels: array<u32>;

                @compute @workgroup_size(32)
                fn sample(@builtin(global_invocation_id) id: vec3u) {
                    if (id.x >= 25u) { return; }
                    let dx = id.x % 5u;
                    let dy = id.x / 5u;
                    let x = min(params.x + dx, params.z - 1u);
                    let y = min(params.y + dy, params.w - 1u);
                    pixels[id.x] = pack4x8unorm(textureLoad(source, vec2u(x, y), 0));
                }
                "#
                .into(),
            ),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("selection color sample"),
            layout: None,
            module: &shader,
            entry_point: Some("sample"),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("selection color sample"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params.resource().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.resource().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("selection color sample"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("selection color sample"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(
        output.resource(),
        0,
        staging.resource(),
        0,
        (COUNT * 4) as u64,
    );
    let submission = gpu.handles().submit_tracked(vec![encoder.finish()], || {});
    let raw = staging.resource();
    let (tx, rx) = std::sync::mpsc::channel();
    raw.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    gpu.handles().wait(Some(submission))?;
    rx.try_recv()??;
    let bytes = raw.get_mapped_range(..)?;
    let result = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
        .collect();
    drop(bytes);
    raw.unmap();
    Ok(result)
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
            sphere: SphereSelectQuery {
                center: [0.; 3],
                radius: 1.,
            },
            box_corners: BoxSelectQuery {
                corner_a: [-1.; 3],
                corner_b: [1.; 3],
            },
            wireframe: false,
            apply_world: false,
            selection: Default::default(),
            hover: None,
            skip_pointer: false,
            locked: false,
            isolated: false,
            pressed: None,
            press_modifiers: None,
            dragged: false,
            clear: false,
            path: Vec::new(),
            dirty: false,
            last: None,
            selection_history: vec![BTreeSet::new()],
            selection_cursor: 0,
            world_drag: None,
            world_cancel: None,
            commit_world: false,
            world_error: None,
            candidate_ids: BTreeSet::new(),
            candidate_points: Vec::new(),
            candidate_cache: None,
            opacity_preview: None,
            opacity_preview_key: None,
            opacity_preview_generation: 0,
            opacity_preview_due: None,
            clear_after_frame: false,
            outlier_job: None,
            outlier_preview: None,
            outlier_reason: None,
            color_preview: None,
            last_sample_pixel: None,
            sample_pipeline: OnceLock::new(),
            last_camera: None,
        })
    }

    fn cancel_gesture(&mut self) {
        self.pressed = None;
        self.press_modifiers = None;
        self.dragged = false;
        self.hover = None;
        self.path.clear();
    }

    /// Keep the per-instance sets across hide/show and workspace changes.
    pub fn suspend(&mut self) {
        self.clear_after_frame = false;
        self.cancel_gesture();
        self.clear = false;
        self.wireframe = false;
        self.apply_world = false;
        self.shown = None;
        self.frames.suspend();
        if let Some(lease) = self.lease.take() {
            self.run.release(lease).expect("exclusive selection lease");
        }
        if let Some(job) = self.outlier_job.take() {
            drop(job);
        }
        self.outlier_preview = None;
        if let Some(pending) = self.pending.take() {
            let _ = self.run.complete_preview_or_io(&pending.work, false);
        }
    }

    pub fn uses_scene_click(&self) -> bool {
        self.panel.tool == SelectionTool::Click
    }

    pub fn uses_scene_area(&self) -> bool {
        matches!(
            self.panel.tool,
            SelectionTool::Rectangle | SelectionTool::Brush
        )
    }

    pub fn tool(&self) -> SelectionTool {
        self.panel.tool()
    }

    pub fn set_tool(&mut self, tool: SelectionTool) {
        self.cancel_gesture();
        if let Some(job) = self.outlier_job.take() {
            drop(job);
        }
        self.outlier_reason = None;
        self.outlier_preview = None;
        self.opacity_preview = None;
        self.opacity_preview_key = None;
        self.opacity_preview_due = None;
        self.candidate_cache = None;
        if tool != self.panel.tool {
            self.world_drag = None;
            self.world_error = None;
            self.world_cancel = if tool.is_world() {
                Some((tool, self.sphere, self.box_corners))
            } else {
                None
            };
        }
        self.panel.set_tool(tool);
        self.skip_pointer = true;
    }

    pub fn set_language(&mut self, language: crate::i18n::Language) {
        self.panel.set_language(language);
    }

    pub fn sample_color_rgba(
        &mut self,
        rgba: [u8; 4],
    ) -> Result<[f32; 3], super::ColorSampleError> {
        self.panel.set_color_from_rgba(rgba)
    }

    pub fn preview_ids(&self) -> &BTreeSet<pensieve_scene::StablePointId> {
        &self.candidate_ids
    }

    pub fn escapes_to_viewport(&self) -> bool {
        self.panel.tool.is_world() || self.panel.eyedropper() || self.outlier_job.is_some()
    }

    pub fn adjust_radius(&mut self, delta: f32) {
        self.panel.adjust_radius(delta);
    }

    pub fn set_opacity_range(&mut self, min: f32, max: f32) {
        self.panel.set_opacity_range(min, max);
        self.candidate_cache = None;
    }

    pub fn set_outlier_query(&mut self, radius: f32, neighbors: u32) {
        self.panel.set_outlier_query(radius, neighbors);
    }

    pub fn trigger_special_apply(&mut self) {
        self.panel.trigger_special_apply();
    }

    pub fn apply_opacity(
        &mut self,
        gpu: &Gpu,
        brush: &BrushViewer,
        node: SceneNodeId,
    ) -> Result<(), Failure> {
        let shown = self.shown.as_ref().ok_or(EditError::StaleFrame)?;
        let record = ClickRecord {
            viewport: shown.viewport,
            camera: shown.camera,
            instance: node,
            frame: shown.frame.clone(),
            action: ClickAction::Opacity {
                query: self.panel.opacity_query(),
                operation: self.panel.operation(),
            },
        };
        self.replay(gpu, brush, &record)
    }

    pub fn radius(&self) -> f32 {
        self.panel.radius()
    }

    pub fn mode(&self) -> PickingMode {
        self.panel.mode()
    }

    pub fn toggle_depth_mode(&mut self) {
        self.panel.toggle_depth_mode();
    }

    pub fn set_depth_mode(&mut self, mode: PickingMode) {
        self.panel.set_depth_mode(mode);
    }

    pub fn selection(&self) -> &SelectionSet {
        &self.selection
    }

    pub fn selected_ids(&self, node: SceneNodeId) -> BTreeSet<pensieve_scene::StablePointId> {
        self.selection.selected_ids(node).unwrap_or_default()
    }

    pub fn isolated(&self) -> bool {
        self.isolated
    }

    pub fn toggle_isolate(&mut self) {
        self.isolated = !self.isolated;
    }

    pub fn clear_selection(&mut self, gpu: &Gpu, node: SceneNodeId) -> Result<bool, Failure> {
        self.clear_selection_impl(gpu, node, false)
    }

    pub fn clear_selection_for_edit(
        &mut self,
        gpu: &Gpu,
        node: SceneNodeId,
    ) -> Result<bool, Failure> {
        self.clear_selection_impl(gpu, node, true)
    }

    pub fn request_clear_selection_for_edit(&mut self) {
        self.clear_after_frame = true;
    }

    fn clear_selection_impl(
        &mut self,
        gpu: &Gpu,
        node: SceneNodeId,
        reset_history: bool,
    ) -> Result<bool, Failure> {
        if self.locked {
            return Ok(false);
        }
        let display = self.shown.as_ref().ok_or(EditError::StaleFrame)?;
        let lease = self.lease.ok_or(EditError::StaleLease)?;
        let active = self.run.pick_instance(lease, &display.frame, node)?;
        let before = self.selected_ids(node);
        if before.is_empty() {
            return Ok(false);
        }
        self.selection.clear(gpu, &active)?;
        if reset_history {
            self.selection_history.clear();
            self.selection_history.push(BTreeSet::new());
            self.selection_cursor = 0;
        } else {
            self.record_selection(before, BTreeSet::new());
        }
        self.dirty = true;
        self.last = None;
        Ok(true)
    }

    pub fn cancel_outlier(&mut self) {
        self.outlier_job.take();
        self.outlier_preview = None;
        self.outlier_reason = None;
    }

    pub fn invert_selection(&mut self, gpu: &Gpu, node: SceneNodeId) -> Result<bool, Failure> {
        if self.locked {
            return Ok(false);
        }
        let display = self.shown.as_ref().ok_or(EditError::StaleFrame)?;
        let lease = self.lease.ok_or(EditError::StaleLease)?;
        let active = self.run.pick_instance(lease, &display.frame, node)?;
        let active = match display.request.evaluated() {
            Some(scene) => active.with_evaluated(scene.clone())?,
            None => active,
        };
        let input = active.input();
        let parameters = active
            .evaluated()
            .map_or_else(|| input.points.parameters(), |scene| scene.parameters());
        let points = (0..parameters.len())
            .filter_map(|row| {
                let visible = input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && active.evaluated().is_none_or(|scene| scene.is_visible(row));
                visible
                    .then(|| input.points.point_at(input.version, row).ok())
                    .flatten()
            })
            .collect::<Vec<_>>();
        let before = self.selected_ids(node);
        self.selection
            .apply(gpu, &active, Operation::Toggle, &points)?;
        let after = self.selected_ids(node);
        self.dirty = true;
        self.record_selection(before, after);
        Ok(true)
    }

    pub fn source_version(&self) -> Option<pensieve_scene::PointVersion> {
        self.run.points().ok().map(|points| points.version())
    }

    pub fn can_undo(&self) -> bool {
        self.selection_cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.selection_cursor + 1 < self.selection_history.len()
    }

    fn record_selection(
        &mut self,
        before: BTreeSet<pensieve_scene::StablePointId>,
        after: BTreeSet<pensieve_scene::StablePointId>,
    ) {
        if before == after {
            return;
        }
        self.selection_history.truncate(self.selection_cursor + 1);
        self.selection_history.push(after);
        self.selection_cursor = self.selection_history.len() - 1;
    }

    fn restore_selection_snapshot(
        &mut self,
        gpu: &Gpu,
        node: SceneNodeId,
        ids: &BTreeSet<pensieve_scene::StablePointId>,
    ) -> Result<(), Failure> {
        self.clear_after_frame = false;
        let display = self.shown.as_ref().ok_or(EditError::StaleFrame)?;
        let lease = self.lease.ok_or(EditError::StaleLease)?;
        let active = self.run.pick_instance(lease, &display.frame, node)?;
        self.selection
            .replace_ids(gpu, &active, ids.iter().copied())?;
        self.dirty = true;
        Ok(())
    }

    pub fn restore_ids(
        &mut self,
        gpu: &Gpu,
        node: SceneNodeId,
        ids: &BTreeSet<pensieve_scene::StablePointId>,
    ) -> Result<(), Failure> {
        self.restore_selection_snapshot(gpu, node, ids)
    }

    pub fn restore_ids_if_ready(
        &mut self,
        gpu: &Gpu,
        node: SceneNodeId,
        ids: &BTreeSet<pensieve_scene::StablePointId>,
    ) -> Result<bool, Failure> {
        self.clear_after_frame = false;
        if self.shown.is_none() || self.lease.is_none() {
            return Ok(false);
        }
        self.restore_selection_snapshot(gpu, node, ids)?;
        Ok(true)
    }

    pub fn undo_selection(&mut self, gpu: &Gpu, node: SceneNodeId) -> Result<bool, Failure> {
        self.clear_after_frame = false;
        if self.selection_cursor == 0 {
            return Ok(false);
        }
        let target = self.selection_history[self.selection_cursor - 1].clone();
        self.restore_selection_snapshot(gpu, node, &target)?;
        self.selection_cursor -= 1;
        Ok(true)
    }

    pub fn redo_selection(&mut self, gpu: &Gpu, node: SceneNodeId) -> Result<bool, Failure> {
        self.clear_after_frame = false;
        if self.selection_cursor + 1 >= self.selection_history.len() {
            return Ok(false);
        }
        let target = self.selection_history[self.selection_cursor + 1].clone();
        self.restore_selection_snapshot(gpu, node, &target)?;
        self.selection_cursor += 1;
        Ok(true)
    }
    pub fn last_record(&self) -> Option<&ClickRecord> {
        self.last.as_ref()
    }

    /// A read-only selection still displays its published bitmap. Locking
    /// invalidates any held pointer so unlocking cannot commit an old drag.
    pub fn set_locked(&mut self, locked: bool) {
        if self.locked != locked {
            self.cancel_gesture();
            self.clear = false;
            self.wireframe = false;
            self.apply_world = false;
            self.locked = locked;
        }
    }

    pub fn set_sphere(
        &mut self,
        query: SphereSelectQuery,
    ) -> Result<(), pensieve_gpu::SphereSelectError> {
        self.sphere = query.normalized()?;
        if self.panel.tool == SelectionTool::Sphere
            && self.world_drag.is_none()
            && let Some((tool, _, box_corners)) = self.world_cancel
        {
            self.world_cancel = Some((tool, self.sphere, box_corners));
        }
        Ok(())
    }

    pub fn set_box(&mut self, query: BoxSelectQuery) -> Result<(), pensieve_gpu::BoxSelectError> {
        self.box_corners = query.normalized()?;
        if self.panel.tool == SelectionTool::Box
            && self.world_drag.is_none()
            && let Some((tool, sphere, _)) = self.world_cancel
        {
            self.world_cancel = Some((tool, sphere, self.box_corners));
        }
        Ok(())
    }

    fn begin_world_drag(
        &mut self,
        display: &Display,
        rect: Rect,
        pixels_per_point: f32,
        point: Pos2,
    ) {
        self.world_cancel
            .get_or_insert((self.panel.tool, self.sphere, self.box_corners));
        let Some(ray) = ui_ray(display.camera, rect, pixels_per_point, point) else {
            return;
        };
        let normal = camera_normal(display.camera);
        let pick = |world: [f32; 3]| {
            world_to_ui(display.camera, rect, pixels_per_point, world).map(|handle| {
                (
                    handle.distance(point),
                    DVec3::from_array(world.map(f64::from)),
                )
            })
        };
        let threshold = WORLD_HANDLE_RADIUS;
        match self.panel.tool {
            SelectionTool::Sphere => {
                let query = self.sphere;
                let handles = sphere_handles(query);
                let Some((index, (_, world))) = handles
                    .into_iter()
                    .enumerate()
                    .filter_map(|(index, world)| pick(world).map(|hit| (index, hit)))
                    .filter(|(_, (distance, _))| *distance <= threshold)
                    .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
                else {
                    return;
                };
                let start = if index == 0 {
                    ray_plane(ray, world, normal)
                } else {
                    let axis = (index - 1) / 2;
                    ray_axis_nearest(
                        ray,
                        world,
                        DVec3::from_array(std::array::from_fn(|i| f64::from(u8::from(i == axis)))),
                        normal,
                    )
                };
                let Some(start) = start else {
                    return;
                };
                self.world_drag = Some(if index == 0 {
                    WorldDrag::SphereCenter {
                        initial: query,
                        start,
                        plane_point: world,
                        plane_normal: normal,
                    }
                } else {
                    let axis = (index - 1) / 2;
                    let sign = if (index - 1) % 2 == 0 { 1. } else { -1. };
                    WorldDrag::SphereRadius {
                        initial: query,
                        axis,
                        sign,
                        start,
                        plane_point: world,
                    }
                });
            }
            SelectionTool::Box => {
                let query = self.box_corners;
                let handles = box_face_handles(query);
                let Some((index, (_, world))) = handles
                    .into_iter()
                    .enumerate()
                    .filter_map(|(index, world)| pick(world).map(|hit| (index, hit)))
                    .filter(|(_, (distance, _))| *distance <= threshold)
                    .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
                else {
                    return;
                };
                let Some(start) = ray_axis_nearest(
                    ray,
                    world,
                    DVec3::from_array(std::array::from_fn(|i| f64::from(u8::from(i == index / 2)))),
                    normal,
                ) else {
                    return;
                };
                self.world_drag = Some(WorldDrag::BoxFace {
                    initial: query,
                    axis: index / 2,
                    sign: if index % 2 == 0 { -1. } else { 1. },
                    start,
                    plane_point: world,
                });
            }
            _ => {}
        }
    }

    fn update_world_drag(
        &mut self,
        display: &Display,
        rect: Rect,
        pixels_per_point: f32,
        point: Pos2,
    ) {
        let Some(drag) = self.world_drag else {
            return;
        };
        let Some(ray) = ui_ray(display.camera, rect, pixels_per_point, point) else {
            return;
        };
        let (current, delta) = match drag {
            WorldDrag::SphereCenter {
                start,
                plane_point,
                plane_normal,
                ..
            } => {
                let Some(current) = ray_plane(ray, plane_point, plane_normal) else {
                    return;
                };
                (current, current - start)
            }
            WorldDrag::SphereRadius {
                start,
                plane_point,
                axis,
                ..
            }
            | WorldDrag::BoxFace {
                start,
                plane_point,
                axis,
                ..
            } => {
                let direction = DVec3::from_array(std::array::from_fn(|index| {
                    f64::from(u8::from(index == axis))
                }));
                let Some(current) =
                    ray_axis_nearest(ray, plane_point, direction, camera_normal(display.camera))
                else {
                    return;
                };
                (current, current - start)
            }
        };
        match drag {
            WorldDrag::SphereCenter { initial, .. } => {
                let center = (DVec3::from_array(initial.center.map(f64::from)) + delta)
                    .as_vec3()
                    .to_array();
                self.sphere.center = center;
            }
            WorldDrag::SphereRadius {
                initial,
                axis,
                sign,
                ..
            } => {
                let radius = f64::from(initial.radius) + sign * delta[axis];
                self.sphere = initial;
                self.sphere.radius = (radius as f32).max(MIN_WORLD_SIZE);
            }
            WorldDrag::BoxFace {
                initial,
                axis,
                sign,
                ..
            } => {
                let mut query = initial;
                let coordinate = f64::from(if sign < 0. {
                    initial.corner_a[axis]
                } else {
                    initial.corner_b[axis]
                }) + delta[axis];
                if sign < 0. {
                    query.corner_a[axis] = clamp_box_coordinate(query, axis, sign, coordinate);
                } else {
                    query.corner_b[axis] = clamp_box_coordinate(query, axis, sign, coordinate);
                }
                if let Ok(normalized) = query.normalized() {
                    self.box_corners = normalized;
                }
            }
        }
        let _ = current;
    }

    fn cancel_world(&mut self) {
        if let Some((_, sphere, box_corners)) = self.world_cancel.take() {
            self.sphere = sphere;
            self.box_corners = box_corners;
        }
        self.panel.tool = SelectionTool::Click;
        self.world_drag = None;
        self.commit_world = false;
        self.apply_world = false;
        self.wireframe = false;
        self.world_error = None;
        self.skip_pointer = true;
    }

    fn world_keyboard(&mut self, ui: &Ui) {
        if self.locked {
            return;
        }
        if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            if self.outlier_job.is_some() {
                self.cancel_outlier();
            } else if self.panel.eyedropper() {
                self.panel.eyedropper = false;
                self.color_preview = None;
                self.last_sample_pixel = None;
                self.skip_pointer = true;
            } else if self.panel.tool.is_world() {
                self.cancel_world();
            }
            return;
        }
        if self.panel.tool.is_world()
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Enter))
        {
            self.commit_world = true;
        }
    }

    fn world_pointer(&mut self, ui: &Ui, display: &Display, rect: Rect) {
        if self.locked || !self.panel.tool.is_world() {
            return;
        }
        let pixels_per_point = ui.ctx().pixels_per_point();
        for event in ui.input(|input| input.events.clone()) {
            match event {
                Event::PointerButton {
                    pos,
                    pressed: true,
                    button: PointerButton::Primary,
                    ..
                } if rect.contains(pos) => {
                    self.begin_world_drag(display, rect, pixels_per_point, pos);
                }
                Event::PointerMoved(pos) if self.world_drag.is_some() => {
                    self.update_world_drag(display, rect, pixels_per_point, pos);
                }
                Event::PointerButton {
                    pressed: false,
                    button: PointerButton::Primary,
                    ..
                } => self.world_drag = None,
                Event::PointerButton {
                    pressed: true,
                    button: PointerButton::Secondary,
                    ..
                } => self.cancel_world(),
                _ => {}
            }
        }
    }

    fn color_pointer(
        &mut self,
        ui: &Ui,
        gpu: &Gpu,
        display: &Display,
        viewport: PixelViewport,
        rect: Rect,
    ) -> Result<(), Failure> {
        if !self.panel.eyedropper() {
            return Ok(());
        }
        for event in ui.input(|input| input.events.clone()) {
            match event {
                Event::PointerMoved(pointer) if rect.contains(pointer) => {
                    let Some(pixel) = viewport.pixel([pointer.x, pointer.y]) else {
                        continue;
                    };
                    if self.last_sample_pixel == Some(pixel) {
                        if let Some(preview) = &mut self.color_preview {
                            preview.pointer = pointer;
                        }
                        continue;
                    }
                    let blocks = sample_rgba8(gpu, &display.image, pixel, &self.sample_pipeline)?;
                    self.last_sample_pixel = Some(pixel);
                    self.color_preview = Some(ColorPreview {
                        pointer,
                        blocks,
                        extent: 5,
                    });
                }
                Event::PointerButton {
                    pos,
                    pressed: false,
                    button: PointerButton::Primary,
                    ..
                } if rect.contains(pos) => {
                    let Some(pixel) = viewport.pixel([pos.x, pos.y]) else {
                        continue;
                    };
                    if self.last_sample_pixel != Some(pixel) {
                        let blocks =
                            sample_rgba8(gpu, &display.image, pixel, &self.sample_pipeline)?;
                        self.last_sample_pixel = Some(pixel);
                        self.color_preview = Some(ColorPreview {
                            pointer: pos,
                            blocks,
                            extent: 5,
                        });
                    }
                    let Some(preview) = &self.color_preview else {
                        continue;
                    };
                    let rgba = preview.blocks[preview.extent * preview.extent / 2];
                    if self.panel.set_color_from_rgba(rgba).is_ok() {
                        self.panel.eyedropper = false;
                        self.color_preview = None;
                        self.last_sample_pixel = None;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn draw_world_handles(&self, ui: &Ui, camera: Camera, rect: Rect) {
        if self.locked || !self.panel.tool.is_world() {
            return;
        }
        let ppp = ui.ctx().pixels_per_point();
        let painter = ui
            .ctx()
            .layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                ui.id().with("world handles"),
            ))
            .with_clip_rect(rect.intersect(ui.clip_rect()));
        let color = egui::Color32::from_rgb(100, 190, 255);
        let active = egui::Color32::from_rgb(255, 205, 80);
        match self.panel.tool {
            SelectionTool::Sphere => {
                for (index, world) in sphere_handles(self.sphere).into_iter().enumerate() {
                    let Some(point) = world_to_ui(camera, rect, ppp, world) else {
                        continue;
                    };
                    if index == 0 {
                        painter.circle_filled(point, 5., active);
                        painter.line_segment(
                            [point - vec2(10., 0.), point + vec2(10., 0.)],
                            (1., color),
                        );
                        painter.line_segment(
                            [point - vec2(0., 10.), point + vec2(0., 10.)],
                            (1., color),
                        );
                    } else {
                        painter.circle_filled(point, 4., color);
                        painter.circle_stroke(point, 7., (1., color));
                    }
                }
            }
            SelectionTool::Box => {
                for world in box_face_handles(self.box_corners) {
                    if let Some(point) = world_to_ui(camera, rect, ppp, world) {
                        painter.rect_filled(Rect::from_center_size(point, vec2(9., 9.)), 1., color);
                    }
                }
            }
            _ => {}
        }
    }

    fn draw_candidate_preview(&self, ui: &Ui, rect: Rect) {
        if self.locked || self.candidate_points.is_empty() {
            return;
        }
        let painter = ui
            .ctx()
            .layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                ui.id().with("selection candidates"),
            ))
            .with_clip_rect(rect.intersect(ui.clip_rect()));
        let stroke = egui::Color32::from_rgb(255, 190, 70);
        for point in &self.candidate_points {
            painter.circle_filled(
                *point,
                3.5,
                egui::Color32::from_rgba_unmultiplied(255, 180, 40, 150),
            );
            painter.circle_stroke(*point, 6.0, (1.0, stroke));
        }
    }

    pub fn controls(&mut self, ui: &mut Ui, node: SceneNodeId) {
        let count = self
            .selection
            .published(node)
            .map_or(0, |(_, ids)| ids.len());
        let before = self.panel;
        let controls = ui.scope(|ui| self.panel.toolbar(ui, count, true));
        self.apply_world = false;
        if self.panel.tool != before.tool {
            self.world_drag = None;
            self.world_error = None;
            if self.panel.tool.is_world() {
                self.world_cancel = Some((self.panel.tool, self.sphere, self.box_corners));
            } else {
                self.world_cancel = None;
            }
        }
        if self.panel.tool == SelectionTool::Sphere {
            let mut draft = self.sphere;
            ui.horizontal_wrapped(|ui| {
                ui.label(i18n::text("selection.world_center", self.panel.language).unwrap());
                for (axis, value) in ["X ", "Y ", "Z "].into_iter().zip(&mut draft.center) {
                    ui.add(
                        egui::DragValue::new(value)
                            .prefix(axis)
                            .speed(0.01)
                            .range(-f32::MAX..=f32::MAX)
                            .custom_parser(sphere_number),
                    );
                }
                ui.label(i18n::text("selection.radius", self.panel.language).unwrap());
                let radius = ui.add(
                    egui::DragValue::new(&mut draft.radius)
                        .speed(0.01)
                        .range(-f32::MAX..=f32::MAX)
                        .custom_parser(sphere_number),
                );
                if radius.changed() && draft.radius != self.sphere.radius {
                    draft.radius = draft.radius.max(MIN_WORLD_SIZE);
                }
            });
            if let Ok(valid) = draft.normalized() {
                self.sphere = valid;
            }
        } else if self.panel.tool == SelectionTool::Box {
            // Keep A and B attached to their controls while crossing a face.
            // Canonical order is used by guides, dispatch and replay.
            let mut draft = self.box_corners;
            ui.horizontal_wrapped(|ui| {
                for (label, corner) in [
                    (
                        i18n::text("selection.world_a", self.panel.language).unwrap(),
                        &mut draft.corner_a,
                    ),
                    (
                        i18n::text("selection.world_b", self.panel.language).unwrap(),
                        &mut draft.corner_b,
                    ),
                ] {
                    ui.label(label);
                    for (axis, value) in ["X ", "Y ", "Z "].into_iter().zip(corner) {
                        ui.add(
                            egui::DragValue::new(value)
                                .prefix(axis)
                                .speed(0.01)
                                .range(-f32::MAX..=f32::MAX)
                                .update_while_editing(false)
                                .custom_parser(box_number),
                        );
                    }
                }
            });
            if draft.normalized().is_ok() {
                self.box_corners = draft;
            }
        }
        if self.panel.tool.is_world() {
            if self.panel.tool != before.tool {
                self.wireframe = false;
            }
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut self.wireframe,
                    i18n::text("selection.wireframe", self.panel.language).unwrap(),
                );
                let apply = ui
                    .add_enabled(
                        !self.locked && self.shown.is_some(),
                        egui::Button::new(if self.panel.tool == SelectionTool::Box {
                            i18n::text("selection.apply_box", self.panel.language).unwrap()
                        } else {
                            i18n::text("selection.apply_sphere", self.panel.language).unwrap()
                        }),
                    )
                    .on_disabled_hover_text(
                        i18n::text("selection.apply_disabled", self.panel.language).unwrap(),
                    );
                self.apply_world = apply.clicked();
                if ui
                    .button(i18n::text("selection.cancel", self.panel.language).unwrap())
                    .clicked()
                    || ui.input(|i| {
                        i.key_pressed(egui::Key::Escape) || i.pointer.secondary_pressed()
                    })
                {
                    self.cancel_world();
                }
            });
        }
        if let Some(error) = &self.world_error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
        if let Some(reason) = &self.outlier_reason {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        if self.outlier_job.is_some() {
            ui.horizontal(|ui| {
                ui.label(i18n::text("selection.outlier_running", self.panel.language).unwrap());
                if ui
                    .button(i18n::text("selection.outlier_cancel", self.panel.language).unwrap())
                    .clicked()
                {
                    self.cancel_outlier();
                }
            });
        }
        if let Some(error) = self.panel.sample_error {
            let key = match error {
                super::ColorSampleError::Transparent => "selection.transparent_sample",
                super::ColorSampleError::NonFinite => "selection.transparent_sample",
            };
            let fallback = match error {
                super::ColorSampleError::Transparent => "Transparent background cannot be sampled",
                super::ColorSampleError::NonFinite => "Non-finite color sample",
            };
            ui.colored_label(
                ui.visuals().error_fg_color,
                i18n::text(key, self.panel.language).unwrap_or(fallback),
            );
        }
        if !self.panel.tool.is_world() || self.locked {
            self.wireframe = false;
        }
        self.clear = controls.inner;
        // Do not reinterpret a toolbar press as an outside brush sample,
        // even when the selected radius reaches into the viewport.
        self.skip_pointer = self.locked
            || self.clear
            || self.panel != before
            || (self.panel.tool == SelectionTool::Brush
                && ui.input(|i| {
                    i.events.iter().any(|event| {
                        matches!(event, Event::PointerButton {
                            button: PointerButton::Primary, pressed: true, pos, ..
                        } if controls.response.rect.contains(*pos))
                    })
                }));
        if self.skip_pointer {
            self.cancel_gesture();
        }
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

    fn update_candidate_ids(
        &mut self,
        gpu: &Gpu,
        display: &Display,
        node: SceneNodeId,
    ) -> Result<(), Failure> {
        let mut candidate_ids = BTreeSet::new();
        let active = self.run.pick_instance(
            self.lease.ok_or(EditError::StaleLease)?,
            &display.frame,
            node,
        )?;
        let active = match display.request.evaluated() {
            Some(scene) => active.with_evaluated(scene.clone())?,
            None => active,
        };
        let input = active.input();
        let parameters = active
            .evaluated()
            .map_or_else(|| input.points.parameters(), |scene| scene.parameters());
        let visible: Vec<bool> = (0..parameters.len())
            .map(|row| {
                input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && active.evaluated().is_none_or(|scene| scene.is_visible(row))
            })
            .collect();
        let color_query = if self.panel.tool == SelectionTool::Color {
            let sh = match parameters.sh_count() {
                1 => pensieve_gpu::color_select::ShEvaluation::Degree0,
                4 => pensieve_gpu::color_select::ShEvaluation::Degree1,
                9 => pensieve_gpu::color_select::ShEvaluation::Degree2,
                _ => pensieve_gpu::color_select::ShEvaluation::Degree3,
            };
            Some(
                self.panel
                    .color_query(display.camera.pose.center().as_vec3().to_array(), sh),
            )
        } else {
            None
        };
        let opacity_query =
            (self.panel.tool == SelectionTool::Opacity).then(|| self.panel.opacity_query());
        if self.panel.tool == SelectionTool::Opacity
            && self.opacity_preview_generation != self.panel.opacity_generation()
        {
            self.opacity_preview_generation = self.panel.opacity_generation();
            self.opacity_preview_due = Some(Instant::now() + Duration::from_millis(80));
            self.opacity_preview = None;
            self.opacity_preview_key = None;
            self.candidate_ids.clear();
            self.candidate_points.clear();
            self.candidate_cache = None;
        }
        let opacity_key = OpacityPreviewKey {
            frame: display.frame.clone(),
            evaluated_source: display
                .request
                .evaluated()
                .map(|scene| scene.source_version()),
            evaluated_stack: display
                .request
                .evaluated()
                .map(|scene| scene.stack_version()),
        };
        if self.panel.tool == SelectionTool::Opacity
            && self.opacity_preview_key.as_ref() != Some(&opacity_key)
        {
            self.opacity_preview = None;
        }
        let key = CandidateCacheKey {
            tool: self.panel.tool,
            camera: display.camera,
            viewport: display.viewport,
            frame: display.frame.clone(),
            state: display.request.instance().1,
            sphere: self.sphere,
            box_corners: self.box_corners,
            color: color_query,
            opacity: opacity_query,
        };
        if self.candidate_cache.as_ref() == Some(&key) {
            return Ok(());
        }
        if self.panel.tool == SelectionTool::Opacity
            && self
                .opacity_preview_due
                .is_some_and(|due| Instant::now() < due)
        {
            return Ok(());
        }
        let opacity_selection = match (self.panel.tool, opacity_query) {
            (SelectionTool::Opacity, Some(query)) => Some(
                pensieve_gpu::opacity_select::select_gpu(gpu, parameters, &visible, query)?,
            ),
            _ => None,
        };
        let words = match self.panel.tool {
            SelectionTool::Sphere => pensieve_gpu::sphere_select::select_gpu(
                gpu,
                parameters,
                &visible,
                display.request.instance().1,
                self.sphere,
            )?
            .words()
            .to_vec(),
            SelectionTool::Box if !box_is_degenerate(self.box_corners) => {
                pensieve_gpu::box_select::select_gpu(
                    gpu,
                    parameters,
                    &visible,
                    display.request.instance().1,
                    self.box_corners,
                )?
                .words()
                .to_vec()
            }
            SelectionTool::Color => pensieve_gpu::color_select::select_gpu(
                gpu,
                parameters,
                &visible,
                color_query.expect("color candidate query"),
            )?
            .words()
            .to_vec(),
            SelectionTool::Opacity => opacity_selection
                .as_ref()
                .expect("opacity candidate query")
                .words()
                .to_vec(),
            _ => Vec::new(),
        };
        for row in 0..parameters.len() {
            if words
                .get(row / 32)
                .is_some_and(|word| word & (1 << (row % 32)) != 0)
            {
                candidate_ids.insert(
                    input
                        .points
                        .point_at(input.version, row)
                        .map_err(EditError::Points)?
                        .id,
                );
            }
        }
        let mut candidate_points = Vec::new();
        let state = display.request.instance().1;
        let transforms = parameters.transforms().as_chunks::<10>().0;
        let ppp = f64::from(display.viewport.pixels_per_point);
        for (row, transform) in transforms.iter().enumerate().take(parameters.len()) {
            if !candidate_ids.contains(
                &input
                    .points
                    .point_at(input.version, row)
                    .map_err(EditError::Points)?
                    .id,
            ) {
                continue;
            }
            let local = pensieve_scene::Vec3::new(transform[0], transform[1], transform[2]);
            let world = state.local.matrix().transform_point3(local);
            let Ok(projected) =
                Frustum(display.camera).project(DVec3::from_array(world.to_array().map(f64::from)))
            else {
                continue;
            };
            candidate_points.push(Pos2::new(
                display.viewport.min[0] + (projected.pixel.x / ppp) as f32,
                display.viewport.min[1] + (projected.pixel.y / ppp) as f32,
            ));
        }
        self.candidate_ids = candidate_ids;
        self.candidate_points = candidate_points;
        self.opacity_preview = opacity_selection;
        self.opacity_preview_key =
            (self.panel.tool == SelectionTool::Opacity).then_some(opacity_key);
        self.opacity_preview_due = None;
        self.candidate_cache = Some(key);
        Ok(())
    }

    fn start_outlier_job(
        &mut self,
        display: &Display,
        node: SceneNodeId,
        query: OutlierQuery,
        operation: Operation,
    ) -> Result<(), Failure> {
        if let Some(job) = self.outlier_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        self.outlier_preview = None;
        self.outlier_reason = None;
        let lease = self.lease.ok_or(EditError::StaleLease)?;
        let active = self.run.pick_instance(lease, &display.frame, node)?;
        let active = match display.request.evaluated() {
            Some(scene) => active.with_evaluated(scene.clone())?,
            None => active,
        };
        let input = active.input();
        let parameters = active
            .evaluated()
            .map_or_else(|| input.points.parameters(), |scene| scene.parameters())
            .clone();
        let visible: Vec<bool> = (0..parameters.len())
            .map(|row| {
                input.points.masks().get(Mask::Visibility, row) == Ok(true)
                    && active.evaluated().is_none_or(|scene| scene.is_visible(row))
            })
            .collect();
        let ids: Vec<_> = (0..parameters.len())
            .map(|row| {
                input
                    .points
                    .point_at(input.version, row)
                    .map(|point| point.id)
            })
            .collect::<Result<_, _>>()
            .map_err(EditError::Points)?;
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let (sender, receiver) = mpsc::channel();
        thread::Builder::new()
            .name("studio-outlier-query".into())
            .spawn(move || {
                let result = select_cpu_cancellable(&parameters, &visible, &ids, query, || {
                    worker_cancel.load(Ordering::Acquire)
                })
                .map_err(|error| error.to_string());
                let _ = sender.send(result);
            })?;
        self.outlier_job = Some(OutlierJob {
            cancel,
            receiver,
            query,
            operation,
            node,
            frame: display.frame.clone(),
            camera: display.camera,
            viewport: display.viewport,
            evaluated_source: display
                .request
                .evaluated()
                .map(|scene| scene.source_version()),
            evaluated_stack: display
                .request
                .evaluated()
                .map(|scene| scene.stack_version()),
        });
        Ok(())
    }

    fn poll_outlier_job(
        &mut self,
        gpu: &Gpu,
        brush: &BrushViewer,
        display: &Display,
    ) -> Result<(), Failure> {
        let Some(job) = self.outlier_job.as_ref() else {
            return Ok(());
        };
        if self.panel.tool != SelectionTool::Outlier || self.panel.outlier_query() != job.query {
            let job = self.outlier_job.take().unwrap();
            job.cancel.store(true, Ordering::Release);
            return Ok(());
        }
        let result = match job.receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => {
                return Ok(());
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.outlier_job = None;
                return Ok(());
            }
        };
        let job = self.outlier_job.take().unwrap();
        if let Err(error) = result {
            if error.contains("Cancelled") {
                return Ok(());
            }
            self.outlier_reason = Some(error);
            return Ok(());
        }
        let selection = result.unwrap();
        if display.instance != job.node
            || display.frame != job.frame
            || display.camera != job.camera
            || display.viewport != job.viewport
            || display
                .request
                .evaluated()
                .map(|scene| scene.source_version())
                != job.evaluated_source
            || display
                .request
                .evaluated()
                .map(|scene| scene.stack_version())
                != job.evaluated_stack
        {
            return Ok(());
        }
        if selection.count() == 0 {
            self.outlier_reason = Some(
                i18n::text("selection.outlier_empty", self.panel.language)
                    .unwrap_or("No points matched the neighborhood query")
                    .to_owned(),
            );
            self.outlier_preview = None;
            return Ok(());
        }
        self.outlier_reason = None;
        self.outlier_preview = Some(selection);
        let record = ClickRecord {
            action: ClickAction::Outlier {
                query: job.query,
                operation: job.operation,
            },
            viewport: job.viewport,
            camera: job.camera,
            instance: job.node,
            frame: job.frame.clone(),
        };
        self.replay(gpu, brush, &record)?;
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
        if self.locked {
            return Err(EditError::Busy.into());
        }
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
        let before_selection = self.selected_ids(record.instance);
        let active = self.run.pick_instance(
            self.lease.ok_or(EditError::StaleLease)?,
            &record.frame,
            record.instance,
        )?;
        self.selection.selected(&active)?;
        let scene_area = shown.request.instances().is_some()
            && shown.request.projection() == ProjectionMode::Orthographic
            && matches!(
                record.action,
                ClickAction::Rectangle { .. }
                    | ClickAction::RectPick { .. }
                    | ClickAction::Brush { .. }
            );
        let scene_click = matches!(record.action, ClickAction::Pick { .. })
            && shown.request.instances().is_some();
        let local = !scene_area
            && !scene_click
            && !matches!(
                record.action,
                ClickAction::Sphere { .. } | ClickAction::Box { .. } | ClickAction::Clear
            );
        if local
            && (shown.request.preview_state() != InstanceState::default()
                || (shown.request.evaluated().is_some()
                    && !matches!(record.action, ClickAction::Brush { .. })))
        {
            return Err(EditError::InvalidSelection.into());
        }
        let active = match record.action {
            ClickAction::Sphere { state, .. } | ClickAction::Box { state, .. } => {
                if state != shown.request.instance().1 || state != shown.request.preview_state() {
                    return Err(EditError::StaleFrame.into());
                }
                match shown.request.evaluated() {
                    Some(scene) => active.with_evaluated(scene.clone())?,
                    None => active,
                }
            }
            _ => active,
        };
        // Composite queries resolve the projection from the complete scene in Brush.
        let orthographic = (local && shown.request.projection() == ProjectionMode::Orthographic)
            .then(|| brush.local_pick_projection(&shown.request, record.camera, active.input()));
        let mut normalized = record.clone();
        match record.action {
            ClickAction::Sphere {
                query,
                state,
                operation,
            } => {
                let hits = self
                    .selection
                    .apply_sphere_select(gpu, &active, state, query, operation)?;
                normalized.action = ClickAction::Sphere {
                    query: hits.query,
                    state,
                    operation,
                };
            }
            ClickAction::Box {
                query,
                state,
                operation,
            } => {
                let hits = self
                    .selection
                    .apply_box_select(gpu, &active, state, query, operation)?;
                normalized.action = ClickAction::Box {
                    query: hits.query,
                    state,
                    operation,
                };
            }
            ClickAction::Color { query, operation } => {
                self.selection
                    .apply_color_select(gpu, &active, query, operation)?;
            }
            ClickAction::Opacity { query, operation } => {
                let opacity_key = OpacityPreviewKey {
                    frame: shown.frame.clone(),
                    evaluated_source: shown
                        .request
                        .evaluated()
                        .map(|scene| scene.source_version()),
                    evaluated_stack: shown.request.evaluated().map(|scene| scene.stack_version()),
                };
                let cached = self.opacity_preview.as_ref().filter(|selection| {
                    self.opacity_preview_key.as_ref() == Some(&opacity_key)
                        && selection.replay().min_bits == query.min.to_bits()
                        && selection.replay().max_bits == query.max.to_bits()
                        && selection.rows() as usize == active.input().points.parameters().len()
                });
                if let Some(selection) = cached {
                    self.selection
                        .apply_opacity_selection(gpu, &active, selection, operation)?;
                } else {
                    self.selection
                        .apply_opacity_select(gpu, &active, query, operation)?;
                }
            }
            ClickAction::Outlier { query, operation } => {
                let cached = self.outlier_preview.as_ref().filter(|selection| {
                    selection.replay().radius_bits == query.radius.to_bits()
                        && selection.replay().min_neighbors_bits == query.min_neighbors.to_bits()
                        && selection.rows() as usize == active.input().points.parameters().len()
                });
                if let Some(selection) = cached {
                    self.selection
                        .apply_outlier_selection(gpu, &active, selection, operation)?;
                } else {
                    self.selection
                        .apply_outlier_select(gpu, &active, query, operation)?;
                }
                self.outlier_preview = None;
            }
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
                    .find_map(|slots| {
                        PickQuery::new_with_projection(
                            record.camera,
                            pixel,
                            [1, 1],
                            slots,
                            shown.request.projection(),
                            orthographic,
                        )
                    })
                    .ok_or(EditError::InvalidSelection)?;
                if shown.request.instances().is_some() {
                    // All visible peers occlude. Only the locked instance can be edited.
                    let hits = brush.pick_scene(gpu, &shown.request, query)?;
                    let input = active.input();
                    let points = pensieve_viewport::picking::select(&hits, mode)
                        .points
                        .into_iter()
                        .filter(|p| p.instance == input.node && p.asset == input.version.asset)
                        .map(|p| pensieve_scene::PointRef {
                            version: input.version,
                            id: p.stable_id,
                        })
                        .collect::<Vec<_>>();
                    active.validate_publication(gpu)?;
                    self.selection.apply(gpu, &active, operation, &points)?;
                } else {
                    let sources = [active];
                    let hits = pick(brush, gpu, query, &sources)?;
                    self.selection
                        .apply_picks(gpu, &sources, query, hits, mode, operation)?;
                }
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
                let points = if scene_area {
                    let end = rect.end();
                    brush.pick_scene_centers(
                        gpu,
                        &shown.request,
                        record.camera,
                        active.input(),
                        mode,
                        |pixel| {
                            (0..2).all(|i| {
                                (f64::from(rect.origin[i])..f64::from(end[i])).contains(&pixel[i])
                            })
                        },
                    )?
                } else {
                    brush.pick_rectangle_with_projection(
                        gpu,
                        record.camera,
                        rect,
                        active.input(),
                        mode,
                        orthographic,
                    )?
                };
                active.validate_publication(gpu)?;
                self.selection.apply(gpu, &active, operation, &points)?;
            }
            ClickAction::Brush {
                ref path,
                radius,
                ref stroke,
                mode,
                operation,
            } => {
                if operation == Operation::Clear
                    || record.viewport.brush(path, radius).as_ref() != Some(stroke)
                {
                    return Err(EditError::InvalidSelection.into());
                }
                let active = match shown.request.evaluated() {
                    Some(scene) => active.with_evaluated(scene.clone())?,
                    None => active,
                };
                let points = if scene_area {
                    brush.pick_scene_centers(
                        gpu,
                        &shown.request,
                        record.camera,
                        active.input(),
                        mode,
                        |pixel| stroke.contains(pixel),
                    )?
                } else {
                    brush.pick_brush_with_projection(
                        gpu,
                        record.camera,
                        stroke,
                        active.input(),
                        active.evaluated(),
                        mode,
                        orthographic,
                    )?
                };
                active.validate_publication(gpu)?;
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
                let points = brush.pick_lasso_with_projection(
                    gpu,
                    record.camera,
                    polygon,
                    active.input(),
                    mode,
                    orthographic,
                )?;
                self.selection.apply(gpu, &active, operation, &points)?;
            }
        }
        self.cancel_gesture();
        self.dirty = true;
        self.last = Some(normalized);
        self.record_selection(before_selection, self.selected_ids(record.instance));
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
        let render = if self.panel.tool.is_world()
            || self.panel.tool.is_special()
            || request.evaluated().is_some()
        {
            BrushViewer::render_selection
        } else {
            BrushViewer::render_pickable
        };
        match render(brush, gpu, &mut self.frames, self.sequence, request) {
            Ok(camera) => {
                self.last_camera = Some(camera);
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
            && self
                .selection
                .published(node)
                .is_none_or(|(frame, _)| *frame == s.frame)
        {
            return Ok(Some((s.image.clone(), request)));
        }
        self.shown = None;
        self.cancel_gesture();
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
                let active = match request.evaluated() {
                    Some(scene) => active.with_evaluated(scene.clone())?,
                    None => active,
                };
                self.selection.sync(gpu, &active)?;
                if !self.selection.selected(&active)?.is_empty() {
                    let orthographic = (request.projection() == ProjectionMode::Orthographic)
                        .then(|| brush.local_pick_projection(&request, camera, active.input()));
                    image.overlay(|target| {
                        self.selection.render_with_projection(
                            gpu,
                            target,
                            camera,
                            orthographic,
                            &[(&active, request.preview_state())],
                            true,
                        )
                    })?;
                }
                let image = Arc::new(image);
                self.last_camera = Some(camera);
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
            if compatible
                && pose.sphere_overlay() == request.sphere_overlay()
                && pose.box_overlay() == request.box_overlay()
                && pose.preview_state() == request.preview_state()
            {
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
        if request.instance().0.is_some_and(|id| id != node) {
            return Err(EditError::StaleFrame.into());
        }
        let request = if self.isolated {
            request.with_isolated_ids(node, self.selected_ids(node))
        } else {
            request
        };
        let world = self.panel.tool.is_world() && !self.locked;
        let request = match self.panel.tool {
            SelectionTool::Box => {
                let query = self.box_corners.normalized()?;
                request.with_box_tool(true, (world && self.wireframe).then_some(query))?
            }
            SelectionTool::Sphere => {
                self.sphere = self.sphere.normalized()?;
                request.with_sphere_tool(true, (world && self.wireframe).then_some(self.sphere))?
            }
            _ => request.without_world_tool(),
        };
        let apply = std::mem::take(&mut self.apply_world) && world;
        let apply_special = self.panel.take_special_apply() && !self.locked;
        let clear = std::mem::take(&mut self.clear) && !self.locked;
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
        // Cancellation must clear an in-progress gesture even when the
        // displayed frame is still reusable or a replacement frame is not
        // ready yet. Otherwise a cached preview can survive Escape, right
        // click, focus loss, or PointerGone for one or more frames.
        if ui.input(|input| input.events.iter().any(cancels)) {
            self.cancel_gesture();
        }
        if let Err(error) = self.validate_host(gpu) {
            self.cancel_gesture();
            return Err(error);
        }
        let skip_pointer = std::mem::take(&mut self.skip_pointer);
        let was_ready = self.shown.is_some();
        let mut sample = self.update(gpu, brush, request, node, viewport)?;
        if self.clear_after_frame && sample.is_some() {
            let clear_result = self.clear_selection_impl(gpu, node, true);
            if clear_result.is_ok() {
                self.clear_after_frame = false;
            } else {
                // The evaluator can publish one more frame after an edit. Keep
                // the request pending and retry against the next stable frame.
                ui.ctx().request_repaint();
            }
        }
        // The caller compares its scene request for navigation freshness.
        // The guide is owned solely by this tool.
        if let Some((_, pose)) = &mut sample {
            *pose = pose.clone().without_world_tool();
        }
        self.world_keyboard(ui);
        let Some(display) = self.shown.clone() else {
            if world && let Some(camera) = self.last_camera {
                self.draw_world_handles(ui, camera, rect);
            }
            if apply {
                self.apply_world = true;
            }
            if clear {
                self.clear = true;
            }
            if apply_special {
                self.panel.trigger_special_apply();
            }
            ui.ctx().request_repaint();
            return Ok(sample);
        };
        self.poll_outlier_job(gpu, brush, &display)?;
        if self.outlier_job.is_some() {
            ui.ctx().request_repaint();
        }
        if matches!(
            self.panel.tool,
            SelectionTool::Sphere
                | SelectionTool::Box
                | SelectionTool::Color
                | SelectionTool::Opacity
        ) {
            if let Err(error) = self.update_candidate_ids(gpu, &display, node) {
                self.candidate_ids.clear();
                self.world_error.get_or_insert_with(|| error.to_string());
            }
            if self.panel.tool == SelectionTool::Opacity
                && let Some(due) = self.opacity_preview_due
            {
                let remaining = due.saturating_duration_since(Instant::now());
                if !remaining.is_zero() {
                    ui.ctx().request_repaint_after(remaining);
                } else {
                    ui.ctx().request_repaint();
                }
            }
        } else {
            self.candidate_ids.clear();
            self.candidate_points.clear();
            self.candidate_cache = None;
        }
        self.color_pointer(ui, gpu, &display, viewport, rect)?;
        if world && !was_ready {
            ui.ctx().request_repaint();
        }
        // Control buttons are one-shot state captured before `show()`. They
        // must be handled even when egui is on a later layout pass. Pointer
        // gestures remain restricted to the first pass so they cannot replay.
        let control_action = clear || apply || apply_special || self.commit_world;
        if was_ready && (ui.ctx().current_pass_index() == 0 || control_action) {
            let clicked = if skip_pointer || self.locked || world || self.panel.eyedropper() {
                None
            } else {
                if self.panel.tool == SelectionTool::Brush {
                    ui.input(|input| {
                        if !input.focused {
                            self.hover = None;
                        } else {
                            for event in &input.events {
                                match event {
                                    Event::PointerMoved(p) => {
                                        self.hover = rect.contains(*p).then_some(*p)
                                    }
                                    Event::PointerButton { .. } => self.hover = None,
                                    e if cancels(e) => self.hover = None,
                                    _ => {}
                                }
                            }
                        }
                    });
                }
                pointer_click(
                    &response,
                    &mut self.pressed,
                    &mut self.dragged,
                    &mut self.path,
                    &mut self.press_modifiers,
                    viewport,
                    self.panel.tool,
                )
            };
            let commit_world = std::mem::take(&mut self.commit_world);
            let world_apply = apply || commit_world;
            if world_apply && self.panel.tool == SelectionTool::Box {
                if box_is_degenerate(self.box_corners) {
                    self.world_error = Some(
                        i18n::text("selection.invalid_box", self.panel.language)
                            .unwrap_or("Box must have non-zero size")
                            .to_owned(),
                    );
                } else {
                    self.world_error = None;
                }
            }
            let action = if clear {
                Some(ClickAction::Clear)
            } else if world_apply
                && self.panel.tool == SelectionTool::Box
                && !box_is_degenerate(self.box_corners)
            {
                Some(ClickAction::Box {
                    query: self.box_corners.normalized()?,
                    operation: self.panel.operation(),
                    state: display.request.instance().1,
                })
            } else if world_apply && self.panel.tool == SelectionTool::Sphere {
                Some(ClickAction::Sphere {
                    query: self.sphere.normalized()?,
                    operation: self.panel.operation(),
                    state: display.request.instance().1,
                })
            } else if apply_special {
                let operation = self.panel.operation();
                match self.panel.tool() {
                    SelectionTool::Color => {
                        let sh = match display
                            .request
                            .evaluated()
                            .as_ref()
                            .map(|scene| scene.parameters().sh_count())
                            .or_else(|| {
                                self.run
                                    .points()
                                    .ok()
                                    .map(|points| points.parameters().sh_count())
                            })
                            .unwrap_or(1)
                        {
                            1 => pensieve_gpu::color_select::ShEvaluation::Degree0,
                            4 => pensieve_gpu::color_select::ShEvaluation::Degree1,
                            9 => pensieve_gpu::color_select::ShEvaluation::Degree2,
                            _ => pensieve_gpu::color_select::ShEvaluation::Degree3,
                        };
                        Some(ClickAction::Color {
                            query: self
                                .panel
                                .color_query(display.camera.pose.center().as_vec3().to_array(), sh),
                            operation,
                        })
                    }
                    SelectionTool::Opacity => Some(ClickAction::Opacity {
                        query: self.panel.opacity_query(),
                        operation,
                    }),
                    SelectionTool::Outlier => {
                        self.start_outlier_job(
                            &display,
                            node,
                            self.panel.outlier_query(),
                            operation,
                        )?;
                        None
                    }
                    _ => None,
                }
            } else {
                clicked.and_then(|gesture| match gesture {
                    PointerGesture::Click {
                        logical,
                        pixel,
                        modifiers,
                    } => Some(ClickAction::Pick {
                        logical,
                        pixel,
                        mode: self.panel.mode,
                        operation: self.panel.operation_with_modifiers(modifiers),
                    }),
                    PointerGesture::Rectangle {
                        first,
                        second,
                        modifiers,
                    } => {
                        let rect = viewport
                            .rectangle(first, second)
                            .unwrap_or(PixelRect::EMPTY);
                        (rect != PixelRect::EMPTY).then_some(ClickAction::Rectangle {
                            first,
                            second,
                            rect,
                            mode: self.panel.mode,
                            operation: self.panel.operation_with_modifiers(modifiers),
                        })
                    }
                    PointerGesture::Brush { path, modifiers } => {
                        let radius = self.panel.radius;
                        let stroke = viewport.brush(&path, radius)?;
                        Some(ClickAction::Brush {
                            path,
                            radius,
                            stroke,
                            mode: self.panel.mode,
                            operation: self.panel.operation_with_modifiers(modifiers),
                        })
                    }
                    PointerGesture::Lasso { path, modifiers } => {
                        let polygon = viewport.polygon(&path)?;
                        Some(ClickAction::Lasso {
                            path,
                            polygon,
                            mode: self.panel.mode,
                            operation: self.panel.operation_with_modifiers(modifiers),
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
                if matches!(
                    record.action,
                    ClickAction::Sphere { .. } | ClickAction::Box { .. }
                ) {
                    self.world_cancel = None;
                }
                ui.ctx().request_repaint();
            }
            if self.panel.eyedropper() {
                let pointer = ui.input(|input| input.pointer.hover_pos());
                if let Some(pointer) = pointer.filter(|point| rect.contains(*point)) {
                    let painter = ui
                        .ctx()
                        .layer_painter(egui::LayerId::new(
                            egui::Order::Foreground,
                            response.id.with("color eyedropper"),
                        ))
                        .with_clip_rect(rect.intersect(ui.clip_rect()));
                    painter.circle_stroke(pointer, 18., (2., egui::Color32::WHITE));
                    painter.circle_stroke(pointer, 8., (1., egui::Color32::LIGHT_BLUE));
                    if let Some(preview) = &self.color_preview {
                        let cell = 8.0;
                        let origin =
                            preview.pointer + vec2(24., -cell * preview.extent as f32 - 24.);
                        painter.rect_filled(
                            Rect::from_min_size(
                                origin - vec2(2., 2.),
                                vec2(
                                    cell * preview.extent as f32 + 4.,
                                    cell * preview.extent as f32 + 4.,
                                ),
                            ),
                            2.,
                            egui::Color32::from_rgb(20, 24, 32),
                        );
                        for (index, rgba) in preview.blocks.iter().enumerate() {
                            let x = index % preview.extent;
                            let y = index / preview.extent;
                            let top_left = origin + vec2(x as f32 * cell, y as f32 * cell);
                            painter.rect_filled(
                                Rect::from_min_size(top_left, vec2(cell, cell)),
                                0.,
                                egui::Color32::from_rgba_unmultiplied(
                                    rgba[0], rgba[1], rgba[2], rgba[3],
                                ),
                            );
                        }
                        let center = origin
                            + vec2(
                                (preview.extent as f32 * 0.5 - 0.5) * cell,
                                (preview.extent as f32 * 0.5 - 0.5) * cell,
                            );
                        painter.rect_stroke(
                            Rect::from_center_size(center, vec2(cell + 2., cell + 2.)),
                            0.,
                            (1.5, egui::Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }
                }
            }
        }
        // World direct manipulation and its guides remain live while a new
        // frame is being prepared. They use the newest completed camera and
        // never depend on the pointer-action pass gate above.
        self.world_pointer(ui, &display, rect);
        self.draw_candidate_preview(ui, rect);
        if world || self.world_drag.is_some() {
            self.draw_world_handles(ui, display.camera, rect);
        }
        if self.panel.tool == SelectionTool::Brush {
            // Studio paints the native image after show(). Draw above it.
            let painter = ui
                .ctx()
                .layer_painter(egui::LayerId::new(egui::Order::Foreground, response.id))
                .with_clip_rect(rect.intersect(ui.clip_rect()));
            if let Some(&center) = self.path.last().or(self.hover.as_ref())
                && center.is_finite()
                && self.path.iter().all(|p| p.is_finite())
            {
                let r = self.panel.radius;
                let tint = egui::Color32::from_rgba_unmultiplied(90, 180, 255, 50);
                for segment in self.path.windows(2) {
                    painter.line_segment([segment[0], segment[1]], (2. * r, tint));
                }
                for &p in &self.path {
                    painter.circle_filled(p, r, tint);
                }
                // Keep the feather boundary visible while the hard hit test
                // continues to use the deterministic PixelBrush geometry.
                painter.circle_stroke(
                    center,
                    r * 0.72,
                    (1., egui::Color32::from_rgba_unmultiplied(180, 220, 255, 70)),
                );
                painter.circle_stroke(
                    center,
                    r * 0.88,
                    (1., egui::Color32::from_rgba_unmultiplied(180, 220, 255, 45)),
                );
                painter.circle_stroke(center, r, (1.5, egui::Color32::LIGHT_BLUE));
            }
        } else if self.path.len() >= 2 {
            let painter = ui
                .ctx()
                .layer_painter(egui::LayerId::new(egui::Order::Foreground, response.id))
                .with_clip_rect(rect.intersect(ui.clip_rect()));
            let stroke = egui::Stroke::new(1.5, egui::Color32::LIGHT_BLUE);
            let fill = egui::Color32::from_rgba_unmultiplied(90, 180, 255, 35);
            if self.panel.tool == SelectionTool::Rectangle {
                if let (Some(first), Some(last)) = (self.path.first(), self.path.last()) {
                    let preview = egui::Rect::from_two_pos(*first, *last);
                    painter.rect_filled(preview, 0., fill);
                    painter.rect_stroke(preview, 0., stroke, egui::StrokeKind::Inside);
                }
            } else {
                let points = self.path.to_vec();
                painter.add(egui::Shape::closed_line(points, stroke));
            }
        }
        Ok(sample)
    }
}

// Preserve both endpoints until release, including presses outside the
// image. Only clicks require egui hit testing. Drags are clipped geometrically.
enum PointerGesture {
    Click {
        logical: [f32; 2],
        pixel: [u32; 2],
        modifiers: egui::Modifiers,
    },
    Rectangle {
        first: [f32; 2],
        second: [f32; 2],
        modifiers: egui::Modifiers,
    },
    Lasso {
        path: Vec<[f32; 2]>,
        modifiers: egui::Modifiers,
    },
    Brush {
        path: Vec<[f32; 2]>,
        modifiers: egui::Modifiers,
    },
}

fn cancels(event: &Event) -> bool {
    matches!(
        event,
        Event::PointerGone
            | Event::WindowFocused(false)
            | Event::Zoom(_)
            | Event::MouseWheel { .. }
            | Event::PointerButton {
                button: PointerButton::Secondary,
                pressed: true,
                ..
            }
            | Event::Key {
                key: egui::Key::Escape,
                ..
            }
    )
}

fn pointer_click(
    response: &egui::Response,
    pressed: &mut Option<Pos2>,
    dragged: &mut bool,
    path: &mut Vec<Pos2>,
    press_modifiers: &mut Option<egui::Modifiers>,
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
            *press_modifiers = None;
            return None;
        }
        for event in &input.events {
            match *event {
                Event::PointerButton {
                    button: PointerButton::Primary,
                    pos,
                    pressed: true,
                    modifiers,
                    ..
                } => {
                    *pressed = Some(pos);
                    *dragged = false;
                    path.clear();
                    path.push(pos);
                    *press_modifiers = Some(modifiers);
                }
                Event::PointerMoved(pos) => {
                    if let Some(start) = *pressed {
                        *dragged |= start != pos;
                        if path.last().is_none_or(|last| *last != pos) {
                            path.push(pos);
                        }
                    }
                }
                Event::ModifiersChanged(modifiers) => {
                    if pressed.is_some() {
                        *press_modifiers = Some(modifiers);
                    }
                }
                Event::PointerButton {
                    button: PointerButton::Primary,
                    pos,
                    pressed: false,
                    modifiers,
                    ..
                } => {
                    if let Some(start) = pressed.take() {
                        let modifiers = if modifiers == egui::Modifiers::default() {
                            press_modifiers.take().unwrap_or_default()
                        } else {
                            modifiers
                        };
                        if path.last().is_none_or(|last| *last != pos) {
                            path.push(pos);
                        }
                        if tool == SelectionTool::Brush || *dragged || start != pos {
                            release = match tool {
                                SelectionTool::Brush => Some(PointerGesture::Brush {
                                    path: path.iter().map(|p| (*p).into()).collect(),
                                    modifiers,
                                }),
                                SelectionTool::Rectangle => Some(PointerGesture::Rectangle {
                                    first: start.into(),
                                    second: pos.into(),
                                    modifiers,
                                }),
                                SelectionTool::Lasso if path.len() >= 3 => {
                                    Some(PointerGesture::Lasso {
                                        path: path.iter().map(|p| (*p).into()).collect(),
                                        modifiers,
                                    })
                                }
                                SelectionTool::Click
                                | SelectionTool::Lasso
                                | SelectionTool::Sphere
                                | SelectionTool::Box
                                | SelectionTool::Color
                                | SelectionTool::Opacity
                                | SelectionTool::Outlier => None,
                            };
                        } else if clicked && tool == SelectionTool::Click {
                            release = view.pixel(pos.into()).map(|pixel| PointerGesture::Click {
                                logical: pos.into(),
                                pixel,
                                modifiers,
                            });
                        }
                    }
                    *dragged = false;
                    path.clear();
                    *press_modifiers = None;
                }
                ref event if cancels(event) => {
                    release = None;
                    *pressed = None;
                    *dragged = false;
                    path.clear();
                    *press_modifiers = None;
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
        let mut press_modifiers = None;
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
                    &mut press_modifiers,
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
        let mut press_modifiers = None;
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
                    &mut press_modifiers,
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

    #[test]
    fn world_handles_cover_sphere_center_radius_and_box_faces() {
        let sphere = sphere_handles(SphereSelectQuery {
            center: [1., 2., 3.],
            radius: 4.,
        });
        assert_eq!(sphere.len(), 7);
        assert_eq!(sphere[0], [1., 2., 3.]);
        assert_eq!(sphere[1], [5., 2., 3.]);
        assert_eq!(sphere[6], [1., 2., -1.]);

        let box_handles = box_face_handles(BoxSelectQuery {
            corner_a: [-2., -4., -6.],
            corner_b: [2., 4., 6.],
        });
        assert_eq!(box_handles.len(), 6);
        assert_eq!(box_handles[0], [-2., 0., 0.]);
        assert_eq!(box_handles[1], [2., 0., 0.]);
        assert!(!box_is_degenerate(BoxSelectQuery {
            corner_a: [-1.; 3],
            corner_b: [1.; 3],
        }));
        assert!(box_is_degenerate(BoxSelectQuery {
            corner_a: [0., -1., -1.],
            corner_b: [0., 1., 1.],
        }));
    }
}
