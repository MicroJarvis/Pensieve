use super::*;
use pensieve_engine::PackedGaussians;
use pensieve_scene::{Mask, SourcePoint};

/// Canonical #166 source order plus the new node. Its mapping is derived
/// from immutable source IDs and visibility at this edge, including depth ties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Merge {
    pub inputs: Vec<(u64, PointVersion)>,
    pub output: PointVersion,
    pub node: u64,
    pub parent: Option<u64>,
    pub name: String,
}

impl Document {
    /// Attach a published merge result. Verify the complete bake before
    /// accepting it, including when attaching a result from MergeHistory.
    pub fn merge(&mut self, merge: Merge, output: Arc<AssetPoints>) -> Result<()> {
        if output.version() != merge.output
            || self.assets.0.keys().any(|v| v.asset == merge.output.asset)
        {
            return Err("merge publication");
        }
        let mut staged = self.assets.clone();
        staged.insert(output)?;
        let mut live = self.live.clone();
        live.merge(&merge, &staged)?;
        self.assets = staged;
        self.live = live;
        self.history.append(Change::Merge(merge));
        Ok(())
    }
}

impl LiveScene {
    pub(super) fn merge(&mut self, m: &Merge, assets: &Assets) -> Result<()> {
        if m.inputs.len() < 2
            || !m.inputs.windows(2).all(|w| w[0].0 < w[1].0)
            || self.graph().assets().contains_key(&m.output.asset)
            || self.node(m.node).is_ok()
            || m.parent
                .is_some_and(|id| !matches!(self.world(id), Ok((_, true, false))))
        {
            return Err("merge participants");
        }
        let output = assets.points(m.output)?;
        let dest = output.parameters();
        let retired = output
            .last_issued()
            .checked_sub(dest.len() as u64)
            .ok_or("merge ID range")?;
        if m.output.data != 0
            || m.output.topology != 0
            || retired < u64::from(u32::MAX)
            || output.masks()
                != &pensieve_scene::EditMasks::new(dest.len()).map_err(|_| "merge masks")?
        {
            return Err("invalid merged publication");
        }
        let mut rows = vec![];
        let mut max_sh = 0;
        for &(id, version) in &m.inputs {
            if self.instance(id)?.version != version || !matches!(self.world(id)?, (_, true, false))
            {
                return Err("merge input");
            }
            let points = assets.points(version)?;
            if points.last_issued() > retired {
                return Err("merge ID reuse");
            }
            let evaluated = self
                .editor(id)?
                .modifiers
                .clone()
                .evaluate(points)
                .map_err(|_| "merge evaluation")?;
            let source = evaluated.parameters();
            max_sh = max_sh.max(source.sh_count());
            let mut indices: Vec<_> = (0..source.len())
                .filter(|&row| {
                    evaluated.is_visible(row)
                        && points.masks().get(Mask::Visibility, row) == Ok(true)
                })
                .collect();
            indices.sort_unstable_by_key(|&row| evaluated.ids()[row]);
            if indices.is_empty() {
                continue;
            }
            let instance = SceneNodeId(id);
            let state = *self.graph().instance(instance).map_err(|_| "merge state")?;
            let mut model = PackedGaussians::from_parts(
                indices.len(),
                source.sh_count(),
                gather(source.transforms(), 10, &indices),
                gather(source.sh(), 3 * source.sh_count(), &indices),
                gather(source.opacity_logits(), 1, &indices),
            )
            .map_err(|_| "merge layout")?;
            state.bake_instance(&mut model).map_err(|_| "merge bake")?;
            for (local, &row) in indices.iter().enumerate() {
                let stable = evaluated.ids()[row];
                let key = self.merge_map(version).map_or((instance, stable), |map| {
                    map.depth_key(instance, row, stable)
                });
                let index = rows.len();
                let target = output
                    .point_at(m.output, index)
                    .map_err(|_| "merge count")?;
                if target.id.0 != retired + index as u64 + 1
                    || !same_row(&model, local, dest, index)
                {
                    return Err("merge output mismatch");
                }
                rows.push((
                    SourcePoint {
                        instance,
                        asset: version.asset,
                        stable,
                    },
                    key,
                ));
            }
        }
        if rows.len() != dest.len() || dest.sh_count() != max_sh {
            return Err("merge shape");
        }
        let map = MergeMap::new(SceneNodeId(m.node), retired, rows).map_err(|_| "merge mapping")?;
        let mut scene = self.scene.clone();
        scene
            .nodes
            .retain(|n| m.inputs.binary_search_by_key(&n.id, |i| i.0).is_err());
        scene.nodes.push(Node::new(
            m.node,
            m.parent,
            &m.name,
            Kind::Instance(Instance::new(m.output)),
        ));
        scene.selected = Some(m.node);
        scene.preview = Some(m.node);
        let mut next = Self::build(scene, assets)?;
        next.maps = std::mem::take(&mut self.maps);
        next.maps.insert(m.output, Arc::new(map));
        *self = next;
        Ok(())
    }
}

fn gather(field: &[f32], stride: usize, indices: &[usize]) -> Vec<f32> {
    indices
        .iter()
        .flat_map(|&i| field[i * stride..(i + 1) * stride].iter().copied())
        .collect()
}

fn same_row(a: &PackedGaussians, i: usize, b: &PackedGaussians, j: usize) -> bool {
    let sh = 3 * a.sh_count();
    let width = 3 * b.sh_count();
    sh <= width
        && a.transforms()[10 * i..10 * i + 10] == b.transforms()[10 * j..10 * j + 10]
        && a.opacity_logits()[i] == b.opacity_logits()[j]
        && a.sh()[i * sh..i * sh + sh] == b.sh()[j * width..j * width + sh]
        && b.sh()[j * width + sh..(j + 1) * width]
            .iter()
            .all(|v| *v == 0.)
}

impl Document {
    /// Capture the just-published #166 transition without reaching into the
    /// viewer's private command storage. Compare its actual map and depth keys
    /// before replacing our previous state.
    pub fn record_merge(&mut self, viewer: &pensieve_application::viewer::Viewer) -> Result<()> {
        let graph = viewer.project().ok_or("no merge scene")?;
        let id = viewer.selected().ok_or("no merged instance")?;
        let node = graph.nodes().get(&id).ok_or("missing merge node")?;
        let output = viewer.target(id).map_err(|_| "merge target")?.expected;
        let host = viewer
            .resolve(output)
            .map_err(|_| "missing merged publication")?;
        let published = host.merge_map().ok_or("not a merged publication")?;
        let mut inputs = vec![];
        for n in &self.live.scene.nodes {
            if !graph.nodes().contains_key(&SceneNodeId(n.id)) {
                let v = self.live.instance(n.id)?.version;
                let source = viewer.resolve(v).map_err(|_| "missing merge participant")?;
                if !self
                    .points(v)?
                    .history()
                    .last()
                    .is_some_and(|s| s.matches(source.points()))
                {
                    return Err("merge source differs");
                }
                inputs.push((n.id, v));
            }
        }
        inputs.sort_unstable();
        let merge = Merge {
            inputs,
            output,
            node: id.0,
            parent: node.parent.map(|p| p.0),
            name: node.name.clone(),
        };
        let snapshot = host
            .points()
            .snapshot_at(output)
            .map_err(|_| "merge snapshot")?;
        let points = AssetPoints::restore(snapshot).map_err(|_| "invalid merge snapshot")?;
        let mut next = self.clone();
        next.merge(merge, Arc::new(points))?;
        let map = next.live.merge_map(output).ok_or("missing computed map")?;
        if map.count() != published.count()
            || map.retired() != published.retired()
            || viewer.preview() != Some(id)
        {
            return Err("merge publication differs");
        }
        for row in 0..map.count() {
            let stable = StablePointId(map.retired() + row as u64 + 1);
            if map.source(stable) != published.source(stable)
                || map.depth_key(id, row, stable) != published.depth_key(id, row, stable)
            {
                return Err("merge mapping differs");
            }
        }
        *self = next;
        Ok(())
    }
}
