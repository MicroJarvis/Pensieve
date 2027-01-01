use super::*;
use glam::Mat4;
use pensieve_scene::{
    AnimationId, InstanceState, LocalTransform, NodeKind, Project, SceneId, SceneNode,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneOperation {
    Rename,
    Visibility,
    Reparent,
    Reorder,
    ReparentWithIndex,
    Replace,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneEditError {
    MissingNode(u64),
    RootProtected,
    InvalidName,
    NameTooLong { chars: usize, max: usize },
    ExpectedGroup(u64),
    SelfParent(u64),
    Cycle { node: u64, parent: u64 },
    NoOp,
    InvalidScene(&'static str),
}

impl std::fmt::Display for SceneEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingNode(id) => write!(f, "missing scene node {id}"),
            Self::RootProtected => f.write_str("scene root is protected"),
            Self::InvalidName => f.write_str("scene node name is blank"),
            Self::NameTooLong { chars, max } => {
                write!(
                    f,
                    "scene node name has {chars} Unicode scalar values, maximum is {max}"
                )
            }
            Self::ExpectedGroup(id) => write!(f, "scene parent {id} is not a group"),
            Self::SelfParent(id) => write!(f, "scene node {id} cannot parent itself"),
            Self::Cycle { node, parent } => {
                write!(
                    f,
                    "moving scene node {node} under descendant {parent} creates a cycle"
                )
            }
            Self::NoOp => f.write_str("scene edit is a no-op"),
            Self::InvalidScene(reason) => write!(f, "invalid scene: {reason}"),
        }
    }
}

impl std::error::Error for SceneEditError {}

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
    /// One-based explicit sibling position. Zero is the legacy encoding.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub order: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

pub(super) fn validate_name(name: &str) -> std::result::Result<(), SceneEditError> {
    let chars = name.chars().count();
    if name.trim().is_empty() {
        return Err(SceneEditError::InvalidName);
    }
    if chars > 128 {
        return Err(SceneEditError::NameTooLong { chars, max: 128 });
    }
    Ok(())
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
            order: 0,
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

    /// Return a canonical preorder with explicit sibling positions. A legacy
    /// scene with zero order fields keeps its serialized node order exactly.
    pub fn canonicalize(&self) -> std::result::Result<Self, &'static str> {
        if self.nodes.is_empty() {
            return Ok(self.clone());
        }
        let mut by_id = BTreeMap::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if by_id.insert(node.id, index).is_some() {
                return Err("duplicate scene node id");
            }
        }
        for node in &self.nodes {
            if let Some(parent) = node.parent {
                let parent_node = self
                    .nodes
                    .get(*by_id.get(&parent).ok_or("unknown scene parent")?)
                    .ok_or("unknown scene parent")?;
                if parent == node.id {
                    return Err("self parent");
                }
                if !matches!(parent_node.kind, Kind::Group) {
                    return Err("scene parent is not a group");
                }
            }
        }
        for node in &self.nodes {
            let mut seen = BTreeMap::new();
            let mut current = Some(node.id);
            while let Some(id) = current {
                if seen.insert(id, ()).is_some() {
                    return Err("scene parent cycle");
                }
                current = self.nodes[*by_id.get(&id).ok_or("unknown scene node")?].parent;
            }
        }

        let mut children = BTreeMap::<Option<u64>, Vec<&Node>>::new();
        for node in &self.nodes {
            children.entry(node.parent).or_default().push(node);
        }
        for siblings in children.values_mut() {
            let legacy = siblings.iter().all(|node| node.order == 0);
            if !legacy {
                siblings.sort_by_key(|node| {
                    if node.order == 0 {
                        u64::MAX
                    } else {
                        node.order
                    }
                });
                if siblings.windows(2).any(|pair| {
                    pair[0].order != 0 && pair[0].order == pair[1].order && pair[1].order != 0
                }) {
                    return Err("duplicate scene sibling order");
                }
            }
        }

        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut stack = children
            .remove(&None)
            .ok_or("scene has no root nodes")?
            .into_iter()
            .rev()
            .map(|node| (node, 1_u64))
            .collect::<Vec<_>>();
        let mut sibling_positions = BTreeMap::<Option<u64>, u64>::new();
        while let Some((node, _)) = stack.pop() {
            let position = sibling_positions.entry(node.parent).or_insert(0);
            *position += 1;
            let mut node = node.clone();
            node.order = *position;
            let id = node.id;
            nodes.push(node);
            if let Some(descendants) = children.get(&Some(id)) {
                stack.extend(descendants.iter().rev().map(|child| (*child, 1)));
            }
        }
        if nodes.len() != self.nodes.len() {
            return Err("unreachable scene node");
        }
        let mut scene = self.clone();
        scene.nodes = nodes;
        Ok(scene)
    }

    fn node_index(&self, id: u64) -> std::result::Result<usize, SceneEditError> {
        self.nodes
            .iter()
            .position(|node| node.id == id)
            .ok_or(SceneEditError::MissingNode(id))
    }

    fn renumber_siblings(&mut self, parent: Option<u64>) {
        for (index, node) in self
            .nodes
            .iter_mut()
            .filter(|node| node.parent == parent)
            .enumerate()
        {
            node.order = index as u64 + 1;
        }
    }

    pub(super) fn rename_node(
        &mut self,
        id: u64,
        name: String,
    ) -> std::result::Result<(), SceneEditError> {
        validate_name(&name)?;
        let index = self.node_index(id)?;
        let node = &mut self.nodes[index];
        if node.name == name {
            return Err(SceneEditError::NoOp);
        }
        node.name = name;
        Ok(())
    }

    pub(super) fn set_node_visible(
        &mut self,
        id: u64,
        visible: bool,
    ) -> std::result::Result<(), SceneEditError> {
        let index = self.node_index(id)?;
        let node = &mut self.nodes[index];
        if node.visible == visible {
            return Err(SceneEditError::NoOp);
        }
        node.visible = visible;
        Ok(())
    }

    pub(super) fn reparent_node(
        &mut self,
        id: u64,
        parent: Option<u64>,
        index: usize,
    ) -> std::result::Result<(), SceneEditError> {
        let node_index = self.node_index(id)?;
        if parent == Some(id) {
            return Err(SceneEditError::SelfParent(id));
        }
        if let Some(parent_id) = parent {
            let parent_index = self.node_index(parent_id)?;
            if !matches!(self.nodes[parent_index].kind, Kind::Group) {
                return Err(SceneEditError::ExpectedGroup(parent_id));
            }
            let mut current = Some(parent_id);
            while let Some(ancestor) = current {
                if ancestor == id {
                    return Err(SceneEditError::Cycle {
                        node: id,
                        parent: parent_id,
                    });
                }
                current = self.nodes[self.node_index(ancestor)?].parent;
            }
        }
        let old_parent = self.nodes[node_index].parent;
        let old_position = self
            .nodes
            .iter()
            .filter(|node| node.parent == old_parent)
            .position(|node| node.id == id)
            .ok_or(SceneEditError::MissingNode(id))?;
        let mut siblings = self
            .nodes
            .iter()
            .filter(|node| node.parent == old_parent && node.id != id)
            .map(|node| node.id)
            .collect::<Vec<_>>();
        let target_len = if old_parent == parent {
            siblings.len()
        } else {
            self.nodes
                .iter()
                .filter(|node| node.parent == parent)
                .count()
        };
        let target_index = index.min(target_len);
        if old_parent == parent && target_index == old_position {
            return Err(SceneEditError::NoOp);
        }
        if old_parent != parent {
            siblings = self
                .nodes
                .iter()
                .filter(|node| node.parent == parent)
                .map(|node| node.id)
                .collect();
        }
        siblings.insert(target_index, id);
        for (position, sibling) in siblings.into_iter().enumerate() {
            let index = self.node_index(sibling)?;
            self.nodes[index].parent = parent;
            self.nodes[index].order = position as u64 + 1;
        }
        if old_parent != parent {
            self.renumber_siblings(old_parent);
        }
        Ok(())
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
        let scene = scene
            .canonicalize()
            .map_err(|_| "node identity or parent")?;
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
    pub fn effective_visible(&self, id: u64) -> Result<bool> {
        self.world(id).map(|(_, visible, _)| visible)
    }
    pub fn is_visible(&self, id: u64) -> Result<bool> {
        self.effective_visible(id)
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
