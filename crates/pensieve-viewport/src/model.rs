use crate::{Navigation, ProjectionMode};
use glam::DVec3;
use pensieve_scene::{
    AssetId, EvaluatedScene, InstanceState, NodeKind, PointVersion, Project, SceneNodeId,
    StablePointId,
    camera::{Camera, CameraError},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

/// A visible node and the exact modifier publication used for this frame.
#[derive(Clone, Debug)]
pub struct SceneInstance {
    pub node: SceneNodeId,
    pub asset: AssetId,
    pub state: InstanceState,
    pub evaluated: Option<Arc<EvaluatedScene>>,
}

impl PartialEq for SceneInstance {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
            && self.asset == other.asset
            && self.state == other.state
            && match (&self.evaluated, &other.evaluated) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

/// Physical pixels. Hidden instances still request a new cleared attachment.
#[derive(Clone, Debug)]
pub struct ModelRequest {
    asset: Option<AssetId>,
    scene: Option<Arc<[SceneInstance]>>,
    size: [u32; 2],
    navigation: Navigation,
    projection: ProjectionMode,
    camera: Option<Camera>,
    evaluated: Option<Arc<EvaluatedScene>>,
    crop_overlay: bool,
    node: Option<SceneNodeId>,
    state: InstanceState,
    world_preview: bool,
    sphere: Option<pensieve_gpu::SphereSelectQuery>,
    box_guide: Option<pensieve_gpu::BoxSelectQuery>,
    center_overlay: bool,
    center_opacity: f32,
    interactive_preview: bool,
    selected_ids: Arc<BTreeMap<SceneNodeId, BTreeSet<StablePointId>>>,
    isolated_ids: Arc<BTreeMap<SceneNodeId, BTreeSet<StablePointId>>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelRequestError {
    WrongAsset,
    StalePointVersion {
        node: SceneNodeId,
        expected: PointVersion,
        actual: PointVersion,
    },
    MissingEvaluation(SceneNodeId),
}

impl std::fmt::Display for ModelRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StalePointVersion {
                node,
                expected,
                actual,
            } => write!(
                f,
                "stale point version for node {}: expected {:?}, got {:?}",
                node.0, expected, actual
            ),
            Self::MissingEvaluation(node) => {
                write!(f, "missing evaluated scene for node {}", node.0)
            }
            Self::WrongAsset => write!(f, "model request error: wrong asset"),
        }
    }
}

impl std::error::Error for ModelRequestError {}

impl PartialEq for ModelRequest {
    fn eq(&self, other: &Self) -> bool {
        self.asset == other.asset
            && self.scene == other.scene
            && self.size == other.size
            && self.node == other.node
            && self.state == other.state
            && self.world_preview == other.world_preview
            && self.sphere == other.sphere
            && self.box_guide == other.box_guide
            && self.crop_overlay == other.crop_overlay
            && self.center_overlay == other.center_overlay
            && self.center_opacity == other.center_opacity
            && self.interactive_preview == other.interactive_preview
            && self.selected_ids == other.selected_ids
            && self.isolated_ids == other.isolated_ids
            && self.navigation == other.navigation
            && self.projection == other.projection
            && self.camera == other.camera
            // Independent stacks may have identical generation counters.
            && match (&self.evaluated, &other.evaluated) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

impl Eq for ModelRequest {}

impl ModelRequest {
    pub fn from_scene(project: &Project, node: SceneNodeId, size: [u32; 2]) -> Option<Self> {
        let NodeKind::Instance(asset) = project.nodes().get(&node)?.kind else {
            return None;
        };
        if size.contains(&0) {
            return None;
        }
        let state = *project.instance(node).ok()?;
        Some(Self {
            asset: state.visible.then_some(asset),
            size,
            scene: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            camera: None,
            evaluated: None,
            crop_overlay: false,
            node: Some(node),
            state,
            world_preview: false,
            sphere: None,
            box_guide: None,
            center_overlay: false,
            center_opacity: 1.0,
            interactive_preview: false,
            selected_ids: Arc::default(),
            isolated_ids: Arc::default(),
        })
    }

    /// Freeze the effective instance traversal supplied by the scene owner.
    /// Group visibility is session state. Local visibility is checked here too.
    /// The active node identifies the edit target, never the draw order.
    pub fn from_instances(
        project: &Project,
        active: Option<SceneNodeId>,
        nodes: impl IntoIterator<Item = SceneNodeId>,
        size: [u32; 2],
    ) -> Option<Self> {
        if size.contains(&0) {
            return None;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut instances = Vec::new();
        for node in nodes {
            if !seen.insert(node) {
                return None;
            }
            let NodeKind::Instance(asset) = project.nodes().get(&node)?.kind else {
                return None;
            };
            let state = *project.instance(node).ok()?;
            if state.visible {
                instances.push(SceneInstance {
                    node,
                    asset,
                    state,
                    evaluated: None,
                });
            }
        }
        let selected = instances.iter().find(|i| Some(i.node) == active);
        Some(Self {
            asset: selected.map(|i| i.asset),
            state: selected.map(|i| i.state).unwrap_or_default(),
            node: active,
            size,
            scene: Some(instances.into()),
            camera: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            evaluated: None,
            crop_overlay: false,
            world_preview: true,
            sphere: None,
            box_guide: None,
            center_overlay: false,
            center_opacity: 1.0,
            interactive_preview: false,
            selected_ids: Arc::default(),
            isolated_ids: Arc::default(),
        })
    }

    pub fn instances(&self) -> Option<&[SceneInstance]> {
        self.scene.as_deref()
    }

    pub fn instances_mut_for_viewer(&mut self) -> Option<&mut [SceneInstance]> {
        self.scene.as_mut().map(Arc::make_mut)
    }

    pub fn with_instance_evaluated(
        mut self,
        node: SceneNodeId,
        evaluated: Arc<EvaluatedScene>,
    ) -> Result<Self, ModelRequestError> {
        let scene = self.scene.as_mut().ok_or(ModelRequestError::WrongAsset)?;
        let instance = Arc::make_mut(scene)
            .iter_mut()
            .find(|i| i.node == node && i.asset == evaluated.asset())
            .ok_or(ModelRequestError::WrongAsset)?;
        if self.node == Some(node) {
            self.evaluated = Some(evaluated.clone());
        }
        instance.evaluated = Some(evaluated);
        Ok(self)
    }

    /// Attach an evaluation to one scene instance after checking the exact
    /// published point version. Asset IDs alone are insufficient because an
    /// asset can have several topology/data generations in one workspace.
    pub fn with_instance_evaluated_for_version(
        self,
        node: SceneNodeId,
        expected: PointVersion,
        evaluated: Arc<EvaluatedScene>,
    ) -> Result<Self, ModelRequestError> {
        if evaluated.source_version() != expected {
            return Err(ModelRequestError::StalePointVersion {
                node,
                expected,
                actual: evaluated.source_version(),
            });
        }
        self.with_instance_evaluated(node, evaluated)
    }

    /// Attach several per-instance publications without rebuilding the scene
    /// traversal. The request keeps each Arc identity, so an unchanged sibling
    /// can continue sharing its evaluated buffers with the prior frame.
    pub fn with_evaluated_instances(
        mut self,
        evaluated: impl IntoIterator<Item = (SceneNodeId, Arc<EvaluatedScene>)>,
    ) -> Result<Self, ModelRequestError> {
        for (node, scene) in evaluated {
            self = self.with_instance_evaluated(node, scene)?;
        }
        Ok(self)
    }

    /// Version-fenced variant used by Studio's document bridge.
    pub fn with_evaluated_instances_for_versions(
        mut self,
        evaluated: impl IntoIterator<Item = (SceneNodeId, PointVersion, Arc<EvaluatedScene>)>,
    ) -> Result<Self, ModelRequestError> {
        for (node, expected, scene) in evaluated {
            self = self.with_instance_evaluated_for_version(node, expected, scene)?;
        }
        Ok(self)
    }

    pub fn with_camera(mut self, camera: Camera) -> Self {
        self.size = camera.intrinsics.size().to_array();
        self.camera = Some(camera);
        self
    }

    /// Override the immutable per-instance appearance carried by this request.
    /// Scene requests update their active instance, while authored model
    /// requests use the same state for the single-model projection path.
    pub fn with_instance_state(mut self, state: InstanceState) -> Self {
        self.state = state;
        if let (Some(scene), Some(node)) = (&mut self.scene, self.node)
            && let Some(instance) = Arc::make_mut(scene)
                .iter_mut()
                .find(|item| item.node == node)
        {
            instance.state = state;
        }
        self
    }

    /// Construct an immutable render request for an authored camera. Offline
    /// evaluation uses this path so the held-out view is rendered at its own
    /// calibrated pose and extent instead of being fitted to the viewport.
    pub fn from_camera(asset: AssetId, camera: Camera) -> Self {
        Self {
            asset: Some(asset),
            size: camera.intrinsics.size().to_array(),
            scene: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            camera: Some(camera),
            evaluated: None,
            crop_overlay: false,
            node: None,
            state: InstanceState::default(),
            world_preview: false,
            sphere: None,
            box_guide: None,
            center_overlay: false,
            center_opacity: 1.0,
            interactive_preview: false,
            selected_ids: Arc::default(),
            isolated_ids: Arc::default(),
        }
    }
    /// Keep the physical extent when an ancestor gates this preview.
    pub fn cleared(self) -> Self {
        Self {
            asset: None,
            size: self.size,
            scene: None,
            navigation: Navigation::default(),
            projection: ProjectionMode::Perspective,
            camera: None,
            evaluated: None,
            crop_overlay: false,
            node: None,
            state: InstanceState::default(),
            world_preview: false,
            sphere: None,
            box_guide: None,
            center_overlay: false,
            center_opacity: 1.0,
            interactive_preview: false,
            selected_ids: Arc::default(),
            isolated_ids: Arc::default(),
        }
    }

    pub fn asset(&self) -> Option<AssetId> {
        self.asset
    }

    pub fn evaluated(&self) -> Option<&Arc<EvaluatedScene>> {
        self.evaluated.as_ref()
    }

    /// Stable cache identity for a published scene evaluation. The parameter
    /// plane addresses identify the immutable payload, while generation and
    /// revision fence history branches that reuse numeric stack versions.
    pub fn evaluation_identity(&self) -> Option<([usize; 3], u64, usize)> {
        self.evaluated.as_ref().map(|scene| {
            (
                scene.parameter_identity(),
                scene.generation(),
                scene.revision_identity(),
            )
        })
    }

    pub fn with_evaluated(
        mut self,
        evaluated: Arc<EvaluatedScene>,
    ) -> Result<Self, ModelRequestError> {
        let asset = self.asset.ok_or(ModelRequestError::WrongAsset)?;
        if evaluated.asset() != asset {
            return Err(ModelRequestError::WrongAsset);
        }
        if self.scene.is_some() {
            let node = self.node.ok_or(ModelRequestError::WrongAsset)?;
            return self.with_instance_evaluated(node, evaluated);
        }
        self.evaluated = Some(evaluated);
        Ok(self)
    }
    /// Display outlines from this publication only. Export and ordinary
    /// previews omit editor guides by default.
    pub fn with_crop_overlay(mut self, show: bool) -> Self {
        self.crop_overlay = show;
        self
    }

    pub fn crop_overlay(&self) -> bool {
        self.crop_overlay
    }

    pub fn instance(&self) -> (Option<SceneNodeId>, InstanceState) {
        (self.node, self.state)
    }

    /// Associate a single-asset request with its authored scene node so
    /// selection overlays can use the exact stable-ID namespace.
    pub fn with_instance_node(mut self, node: SceneNodeId) -> Self {
        self.node = Some(node);
        self
    }

    /// Legacy screen picks use asset coordinates. Only a world tool opts
    /// into a transformed transient preview and a world-space guide.
    pub fn with_sphere_tool(
        mut self,
        active: bool,
        guide: Option<pensieve_gpu::SphereSelectQuery>,
    ) -> Result<Self, pensieve_gpu::SphereSelectError> {
        self.world_preview = active && self.state != InstanceState::default();
        self.box_guide = None;
        self.sphere = guide
            .filter(|_| active)
            .map(|s| s.normalized())
            .transpose()?;
        Ok(self)
    }

    pub fn with_box_tool(
        mut self,
        active: bool,
        guide: Option<pensieve_gpu::BoxSelectQuery>,
    ) -> Result<Self, pensieve_gpu::BoxSelectError> {
        self.world_preview = active && self.state != InstanceState::default();
        self.sphere = None;
        self.box_guide = guide
            .filter(|_| active)
            .map(|s| s.normalized())
            .transpose()?;
        Ok(self)
    }

    /// Restore the scene request used for navigation comparisons.
    pub fn without_world_tool(mut self) -> Self {
        self.world_preview = self.scene.is_some();
        self.sphere = None;
        self.box_guide = None;
        self
    }

    pub fn preview_state(&self) -> InstanceState {
        if self.world_preview {
            self.state
        } else {
            InstanceState::default()
        }
    }

    pub fn sphere_overlay(&self) -> Option<pensieve_gpu::SphereSelectQuery> {
        self.sphere
    }

    pub fn box_overlay(&self) -> Option<pensieve_gpu::BoxSelectQuery> {
        self.box_guide
    }

    pub fn guide_lines(&self, camera: Camera) -> Vec<[f32; 2]> {
        let mut lines = self.crop_lines(camera);
        if let Some(query) = self.sphere {
            crate::crop::CropGeometry::append_sphere(query, camera, &mut lines);
        }
        if let Some(query) = self.box_guide {
            crate::crop::CropGeometry::append_box(query, camera, &mut lines);
        }
        lines
    }

    pub fn crop_lines(&self, camera: Camera) -> Vec<[f32; 2]> {
        let mut lines = Vec::new();
        if self.crop_overlay
            && let Some(scene) = self.evaluated()
        {
            for &volume in scene.crops() {
                crate::crop::CropGeometry::validated(volume).append_lines(camera, &mut lines);
            }
        }
        lines
    }
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    pub fn with_navigation(mut self, navigation: Navigation) -> Self {
        if self.asset.is_some() || self.scene.is_some() {
            self.navigation = navigation;
            self.camera = None;
        }
        self
    }

    /// Request the GPU center-marker pass as part of the same Metal frame.
    /// The marker pass never samples or reads back the display attachment.
    pub fn with_center_overlay(mut self, enabled: bool, opacity: f32) -> Self {
        self.center_overlay = enabled;
        self.center_opacity = if opacity <= 0. {
            0.
        } else {
            opacity.clamp(0.2, 1.)
        };
        self
    }

    pub fn center_overlay(&self) -> bool {
        self.center_overlay
    }

    /// Mark a frame as an interaction preview. Renderers may omit expensive
    /// diagnostic passes while the gesture is active and the next committed
    /// frame returns to the normal quality path.
    pub fn with_interactive_preview(mut self, active: bool) -> Self {
        self.interactive_preview = active;
        self
    }

    pub fn interactive_preview(&self) -> bool {
        self.interactive_preview
    }

    /// Draw the center pass when it is enabled globally or when a selected
    /// point needs the warm-gold marker to remain visible with M disabled.
    /// Zero opacity is an explicit hide state and suppresses both paths.
    pub fn draw_centers(&self) -> bool {
        if self.interactive_preview || self.center_opacity <= 0.0 {
            return false;
        }
        let selected = match (self.node, self.scene.as_deref()) {
            (Some(node), _) => self
                .selected_ids
                .get(&node)
                .is_some_and(|ids| !ids.is_empty()),
            (None, Some(instances)) => instances.iter().any(|instance| {
                self.selected_ids
                    .get(&instance.node)
                    .is_some_and(|ids| !ids.is_empty())
            }),
            (None, None) => false,
        };
        self.center_overlay || selected
    }

    pub fn center_opacity(&self) -> f32 {
        self.center_opacity
    }

    pub fn with_selected_ids(mut self, node: SceneNodeId, ids: BTreeSet<StablePointId>) -> Self {
        Arc::make_mut(&mut self.selected_ids).insert(node, ids);
        self
    }

    pub fn selected_ids(&self, node: SceneNodeId) -> Option<&BTreeSet<StablePointId>> {
        self.selected_ids.get(&node)
    }

    pub fn with_isolated_ids(mut self, node: SceneNodeId, ids: BTreeSet<StablePointId>) -> Self {
        Arc::make_mut(&mut self.isolated_ids).insert(node, ids);
        self
    }

    pub fn isolated_ids(&self, node: SceneNodeId) -> Option<&BTreeSet<StablePointId>> {
        self.isolated_ids.get(&node)
    }

    pub fn navigation(&self) -> Navigation {
        self.navigation
    }

    pub fn with_projection(mut self, projection: ProjectionMode) -> Self {
        self.projection = projection;
        self
    }

    pub fn projection(&self) -> ProjectionMode {
        self.projection
    }

    pub fn uses_authored_camera(&self) -> bool {
        self.camera.is_some()
    }

    pub fn camera(&self, min: DVec3, max: DVec3) -> Result<Camera, CameraError> {
        match self.camera {
            Some(camera) => Ok(camera),
            None => self.navigation.camera(self.size, Some((min, max))),
        }
    }
}

impl crate::Frustum {
    /// Transient navigation guides in NDC. Keep these separate from baked
    /// crop/selection wires so toggling them does not invalidate a frame.
    /// Batches are the neutral grid followed by X, Y and Z respectively.
    pub fn guide_lines(
        &self,
        projection: ProjectionMode,
        grid: bool,
        axes: bool,
    ) -> [Vec<[[f32; 2]; 2]>; 4] {
        let camera = self.0;
        let k = camera.intrinsics;
        let near = camera.clip.near();
        let far = camera.clip.far();
        // Navigation::camera sets near to one quarter of the clamped
        // eye-to-pivot distance. Use the displayed pose even during a drag.
        let distance = near * 4.;
        let project = |p: DVec3| {
            let denominator = match projection {
                ProjectionMode::Perspective => p.z,
                ProjectionMode::Orthographic => distance,
            };
            k.screen_ndc(k.focal() * (p.truncate() / denominator) + k.center())
        };
        let mut batches: [Vec<_>; 4] = Default::default();
        let mut segment = |index: usize, start, end| {
            let [mut a, mut b] = [start, end].map(|p| camera.pose.view_point(p, camera.clip));
            if a.z > b.z {
                std::mem::swap(&mut a, &mut b);
            }
            if b.z < near || a.z > far {
                return;
            }
            if a.z < near {
                a = a.lerp(b, (near - a.z) / (b.z - a.z));
            }
            if b.z > far {
                b = a.lerp(b, (far - a.z) / (b.z - a.z));
            }
            let [a, b] = [a, b].map(project);
            // Clip in f64 before converting to egui points. A line may cross
            // the image even when neither endpoint is on screen.
            let delta = b - a;
            let (mut lo, mut hi) = (0_f64, 1_f64);
            for i in 0..2 {
                if delta[i] == 0. {
                    if a[i].abs() > 1. {
                        return;
                    }
                } else {
                    let s = (-1. - a[i]) / delta[i];
                    let t = (1. - a[i]) / delta[i];
                    lo = lo.max(s.min(t));
                    hi = hi.min(s.max(t));
                }
            }
            if lo < hi && delta.is_finite() && delta.length_squared() > 1e-14 {
                batches[index].push([lo, hi].map(|t| (a + t * delta).as_vec2().to_array()));
            }
        };
        // Snap spacing to powers of two and anchor to the world origin. A
        // bounded patch follows the eye along the horizontal XZ plane.
        let step = 2_f64.powf((distance / 12.).log2().round());
        let extent = 32. * step;
        if grid {
            let eye = camera.pose.center();
            let center = DVec3::new(eye.x, 0., eye.z);
            for (line, other) in [(DVec3::X, DVec3::Z), (DVec3::Z, DVec3::X)] {
                let base = (center.dot(other) / step).round();
                for offset in -32..=32 {
                    let n = base + f64::from(offset);
                    if axes && n == 0. {
                        continue;
                    }
                    let mid = other * (n * step) + line * center.dot(line);
                    segment(0, mid - extent * line, mid + extent * line);
                }
            }
        }
        if axes {
            for (i, direction) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                let mid = direction * camera.pose.center().dot(direction);
                segment(i + 1, mid - extent * direction, mid + extent * direction);
            }
        }
        batches
    }
}
