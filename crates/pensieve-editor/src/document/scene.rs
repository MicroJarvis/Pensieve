use super::*;
use glam::Mat4;
use pensieve_scene::{
    AnimationId, InstanceState, LocalTransform, NodeKind, Project, SceneId, SceneNode,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub size: [u32; 2],
    pub model: String,
    pub parameters: Vec<f64>,
    pub rotation_wxyz: [f64; 4],
    pub translation: [f64; 3],
    pub clip: [f64; 2],
}

impl Calibration {
    fn camera(&self) -> Result<Camera> {
        Ok(Camera {
            intrinsics: Intrinsics::from_colmap(self.size.into(), &self.model, &self.parameters)
                .map_err(|_| "camera intrinsics")?,
            pose: Pose::from_colmap(self.rotation_wxyz, self.translation.into())
                .map_err(|_| "camera pose")?,
            clip: ClipPlanes::new(self.clip[0], self.clip[1]).map_err(|_| "camera clip")?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Instance {
    pub version: PointVersion,
    pub tint: [u8; 3],
    pub opacity: u8,
    pub enabled: bool,
    pub stack_version: u64,
    pub modifiers: Vec<ModifierNode>,
    pub selected: BTreeSet<StablePointId>,
    pub selections: BTreeMap<String, BTreeSet<StablePointId>>,
    pub mode: u8,
}

impl Instance {
    pub fn new(version: PointVersion) -> Self {
        Self {
            version,
            tint: [255; 3],
            opacity: 255,
            enabled: true,
            stack_version: 0,
            modifiers: vec![],
            selected: Default::default(),
            selections: Default::default(),
            mode: 0,
        }
    }

    fn editor(&self, assets: &Assets) -> Result<EditCommandState> {
        let mut stack = assets.source(self.version)?.clone();
        for node in &self.modifiers {
            stack.add(node.clone()).map_err(|_| "modifier definition")?;
        }
        stack
            .set_stack_enabled(self.enabled)
            .map_err(|_| "stack switch")?;
        if self.stack_version < self.modifiers.len() as u64
            || self.stack_version == u64::MAX
            || self.mode > 1
        {
            return Err("stack revision or mode");
        }
        stack.restore_stack_version(self.stack_version);
        let points = assets.points(self.version)?;
        stack.evaluate(points).map_err(|_| "modifier evaluation")?;
        if self.selections.keys().any(|key| key.trim().is_empty())
            || self
                .selections
                .values()
                .chain([&self.selected])
                .any(|set| !valid_selection(points, set))
        {
            return Err("selection reference");
        }
        Ok(EditCommandState {
            modifiers: stack,
            selected: self.selected.clone(),
            application_mode: self.mode,
        })
    }

    pub(super) fn update(&mut self, state: &EditCommandState) {
        self.selected.clone_from(&state.selected);
        self.mode = state.application_mode;
        self.enabled = state.modifiers.stack_enabled();
        self.stack_version = state.modifiers.stack_version();
        self.modifiers = state.modifiers.nodes().to_vec();
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Kind {
    Group,
    Camera(Option<Calibration>),
    CropVolume,
    Instance(Instance),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub id: u64,
    pub parent: Option<u64>,
    pub name: String,
    pub kind: Kind,
    pub local: Transform,
    pub visible: bool,
    pub locked: bool,
}

impl Node {
    pub fn new(id: u64, parent: Option<u64>, name: impl Into<String>, kind: Kind) -> Self {
        Self {
            id,
            parent,
            name: name.into(),
            kind,
            local: Transform::default(),
            visible: true,
            locked: false,
        }
    }

    pub fn instance(&self) -> Option<&Instance> {
        if let Kind::Instance(instance) = &self.kind {
            Some(instance)
        } else {
            None
        }
    }
}

/// Node order is explicit. Parents precede their children, including when
/// sibling IDs are unrelated to the order chosen in the inspector.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub id: u64,
    pub nodes: Vec<Node>,
    pub animations: BTreeMap<u64, Vec<u64>>,
    pub selected: Option<u64>,
    pub preview: Option<u64>,
    pub camera: Option<u64>,
}

impl Scene {
    pub fn versions(&self) -> impl Iterator<Item = PointVersion> + '_ {
        self.nodes
            .iter()
            .filter_map(|node| node.instance().map(|i| i.version))
    }
}

#[derive(Clone, Debug)]
pub struct LiveScene {
    pub(super) scene: Scene,
    graph: Project,
    indices: BTreeMap<u64, usize>,
    world: BTreeMap<u64, (Mat4, bool, bool)>,
    pub(super) editors: BTreeMap<u64, EditCommandState>,
    pub(super) maps: BTreeMap<PointVersion, Arc<MergeMap>>,
}

impl LiveScene {
    pub(super) fn build(scene: Scene, assets: &Assets) -> Result<Self> {
        let mut graph = Project::new(SceneId(scene.id));
        let mut indices = BTreeMap::new();
        let mut world = BTreeMap::new();
        let mut editors = BTreeMap::new();
        for (index, n) in scene.nodes.iter().enumerate() {
            let id = SceneNodeId(n.id);
            let kind = match &n.kind {
                Kind::Group => NodeKind::Group,
                Kind::Camera(_) => NodeKind::Camera,
                Kind::CropVolume => NodeKind::CropVolume,
                Kind::Instance(i) => {
                    let asset = i.version.asset;
                    if !graph.assets().contains_key(&asset) {
                        graph
                            .add_asset(asset, n.name.clone())
                            .map_err(|_| "asset record")?;
                    }
                    editors.insert(n.id, i.editor(assets)?);
                    NodeKind::Instance(asset)
                }
            };
            graph
                .add_node(
                    id,
                    SceneNode {
                        name: n.name.clone(),
                        parent: n.parent.map(SceneNodeId),
                        kind,
                    },
                )
                .map_err(|_| "node identity or parent")?;
            indices.insert(n.id, index);
            let t = n.local;
            t.validate().map_err(|_| "node transform")?;
            let local = LocalTransform::from_trs(t.translation, t.rotation_xyzw, t.scale)
                .ok_or("node matrix")?;
            let (parent, visible, locked) =
                n.parent
                    .map(|p| world[&p])
                    .unwrap_or((Mat4::IDENTITY, true, false));
            let matrix = parent * local.matrix();
            if !matrix.is_finite() {
                return Err("world transform");
            }
            world.insert(n.id, (matrix, visible && n.visible, locked || n.locked));
            match &n.kind {
                Kind::Instance(i) => graph
                    .set_instance(
                        id,
                        InstanceState {
                            local,
                            visible: n.visible,
                            tint: i.tint,
                            opacity: i.opacity,
                        },
                    )
                    .map_err(|_| "instance overrides")?,
                Kind::Camera(Some(camera)) => graph
                    .set_camera(id, camera.camera()?)
                    .map_err(|_| "camera node")?,
                _ => (),
            }
        }
        for (&id, path) in &scene.animations {
            graph
                .add_animation(
                    AnimationId(id),
                    path.iter().copied().map(SceneNodeId).collect(),
                )
                .map_err(|_| "animation camera path")?;
        }
        if scene
            .camera
            .is_some_and(|id| !matches!(graph.camera(SceneNodeId(id)), Ok(Some(_))))
        {
            return Err("active camera");
        }
        if scene.selected.is_some_and(|id| !indices.contains_key(&id))
            || scene.preview.is_some_and(|id| !editors.contains_key(&id))
        {
            return Err("scene focus");
        }
        Ok(Self {
            scene,
            graph,
            indices,
            world,
            editors,
            maps: BTreeMap::new(),
        })
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }
    pub fn graph(&self) -> &Project {
        &self.graph
    }
    pub fn node(&self, id: u64) -> Result<&Node> {
        self.indices
            .get(&id)
            .map(|i| &self.scene.nodes[*i])
            .ok_or("missing node")
    }
    pub fn instance(&self, id: u64) -> Result<&Instance> {
        self.node(id)?.instance().ok_or("expected instance")
    }
    pub fn world(&self, id: u64) -> Result<([f32; 16], bool, bool)> {
        self.world
            .get(&id)
            .map(|(m, v, l)| (m.to_cols_array(), *v, *l))
            .ok_or("missing node")
    }
    pub fn editor(&self, id: u64) -> Result<&EditCommandState> {
        self.editors.get(&id).ok_or("missing editor")
    }
    pub fn merge_map(&self, version: PointVersion) -> Option<&MergeMap> {
        self.maps.get(&version).map(Arc::as_ref)
    }

    pub(super) fn sync(&mut self, id: u64) -> Result<()> {
        let Kind::Instance(i) = &mut self.scene.nodes[self.indices[&id]].kind else {
            return Err("expected editor");
        };
        i.update(&self.editors[&id]);
        Ok(())
    }
}
