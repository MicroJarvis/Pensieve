//! Self-contained v1 continuation at an exclusive, flushed step boundary.
//! Inputs (including holdout and masks) must remain immutable. As in the
//! contract, the dataset owner supplies the independently computed binding.
//! The digest detects damage, it does not authenticate a writer.
mod codec;

use super::{Cursor, Dataset, SampleStream, View, permutation};
use pensieve_brush::{BrushLoader, SplitHistory, StepBoundary};
use pensieve_engine::{
    PackedGaussians, StepReport, TrainingSample,
    checkpoint::{Contract, Dtype, Manifest, Path, Rejection, Snapshot, VERSION},
    retrain::{AdamState, Plane},
};
use pensieve_scene::camera::{Camera, Distortion};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Contract(Rejection),
    Truncated,
    Integrity,
    Layout,
    Camera,
    Permutation,
    Rng,
    Prefetch,
    Report,
}
impl From<Rejection> for Error {
    fn from(e: Rejection) -> Self {
        Self::Contract(e)
    }
}

/// The target resources come from the application, never from a checkpoint.
#[derive(Clone, Copy)]
pub enum Inputs<'a> {
    Shuffled(&'a Dataset),
    Photo(&'a [View]),
}

impl<'a> Inputs<'a> {
    fn views(self, c: &Contract) -> Result<&'a [View], Error> {
        let views = match (self, c.path) {
            (Self::Photo(v), Path::Photo) => v,
            (Self::Shuffled(d), Path::Internal | Path::Fixed) => &d.training,
            _ => return Err(Rejection::Configuration.into()),
        };
        if !views.iter().map(|v| v.id().0).eq(c.split.iter().copied()) {
            return Err(Rejection::Dataset.into());
        }
        Ok(views)
    }

    pub fn capture(self, gate: &StepBoundary<'_>) -> Result<Vec<u8>, Error> {
        let views = self.views(gate.contract())?;
        let state = gate.capture()?;
        Ok(codec::encode(
            views,
            &state,
            gate.last_report()?,
            gate.split_history(),
        ))
    }

    /// Recreate all unconsumed reservations starting at the consumer, even
    /// when the old producer had already shuffled one or more future epochs.
    /// Capacity is a local resource limit. It cannot affect sample selection.
    pub fn restore(
        self,
        gate: &mut StepBoundary<'_>,
        bytes: &[u8],
        capacity: usize,
    ) -> Result<(), Error> {
        let c = gate.contract();
        let views = self.views(c)?;
        let decoded = codec::decode(views, c, bytes)?;
        let stream: Option<Box<dyn SampleStream<Camera>>> = match self {
            Self::Photo(_) => None,
            Self::Shuffled(data) => {
                let cursor = Cursor {
                    seed: c.seed.ok_or(Error::Rng)?,
                    position: decoded.state.manifest.cursor,
                };
                let queue = data
                    .start(cursor, capacity, Box::new(BrushLoader), Some(decoded.order))
                    .map_err(|_| Error::Prefetch)?;
                Some(Box::new(queue))
            }
        };
        gate.restore(decoded.state, decoded.report, decoded.split, stream)?;
        Ok(())
    }
}

struct Decoded {
    state: Snapshot,
    report: StepReport,
    split: Option<SplitHistory>,
    order: Vec<usize>,
}

// Generate canonical metadata using only the trusted contract and validated
// step. The decoder compares these blocks byte-for-byte, including -0.0.
fn cameras(views: &[View]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for view in views {
        let cam = view.camera();
        let k = cam.intrinsics;
        bytes.extend(k.size().to_array().into_iter().flat_map(u32::to_le_bytes));
        let (kind, distortion) = match k.distortion() {
            Distortion::None => (0, [0.; 4]),
            Distortion::OpenCv { k1, k2, p1, p2 } => (1, [k1, k2, p1, p2]),
        };
        bytes.push(kind);
        let values = k
            .focal()
            .to_array()
            .into_iter()
            .chain(k.center().to_array())
            .chain(distortion)
            .chain(cam.pose.center().to_array())
            .chain(cam.pose.orientation().to_array())
            .chain([cam.clip.near(), cam.clip.far()]);
        bytes.extend(values.flat_map(f64::to_le_bytes));
    }
    bytes
}

fn words(items: impl IntoIterator<Item = u64>) -> Vec<u8> {
    items.into_iter().flat_map(u64::to_le_bytes).collect()
}

type Block = (&'static [u8; 4], Vec<u8>, Error);
fn binding(c: &Contract, views: &[View]) -> Vec<Block> {
    let b = &c.binding;
    let mut branch = words([b.run, b.asset]);
    branch.push(b.lineage.is_some() as u8);
    if let Some(l) = &b.lineage {
        branch.extend(l.source_run.to_le_bytes());
        branch.extend(l.source_step.to_le_bytes());
        branch.extend(l.record);
    }
    let mut config = words(c.schedule.initial.named().map(|(_, r)| r.to_bits()));
    config.extend(c.schedule.position_end.to_le_bytes());
    config.extend(c.schedule.steps.to_le_bytes());
    config.push(c.path as u8);
    config.extend(c.split_step.unwrap_or_default().to_le_bytes());
    vec![
        (
            b"ENGN",
            c.engine.as_bytes().to_vec(),
            Rejection::Engine.into(),
        ),
        (
            b"BACK",
            c.backend.as_bytes().to_vec(),
            Rejection::Backend.into(),
        ),
        (b"DATA", b.dataset.to_vec(), Rejection::Dataset.into()),
        (b"RUNS", branch, Rejection::Branch.into()),
        (
            b"VIEW",
            words(c.split.iter().copied()),
            Rejection::Dataset.into(),
        ),
        (b"CONF", config, Rejection::Configuration.into()),
        (
            b"SIZE",
            words([c.initial_count]),
            Rejection::Dimensions.into(),
        ),
        (b"TYPE", vec![Dtype::F32 as u8], Rejection::Dtype.into()),
        (
            b"BBOX",
            words(c.bounds.into_iter().flatten().map(f64::to_bits)),
            Rejection::Bounds.into(),
        ),
        (b"CAMS", cameras(views), Error::Camera),
        // Default render mode, no scale floor or refresh/freeze schedule.
        (b"FILT", vec![0, 0, 0], Rejection::Filter.into()),
        // Current degree, maximum degree, promotions, next promotion.
        (
            b"SHLV",
            words([c.degree.into(), c.degree.into(), 0, 0]),
            Rejection::Degree.into(),
        ),
    ]
}

fn progress(c: &Contract, step: u32, parent: Option<u64>) -> Vec<Block> {
    let trigger = c.split_step.unwrap_or_default();
    let done = trigger != 0 && step >= trigger;
    let phase = if trigger == 0 {
        0
    } else if !done {
        1
    } else if trigger == step {
        2
    } else {
        3
    };
    let last = if done { trigger } else { 0 };
    // Single native pass. Pruning is evaluated but a deletion is outside
    // v1. No recurrent interval, cooldown, clone or gradient-growth stream.
    let refine = words([
        phase, // disabled / waiting / reset / accumulating
        trigger.into(),
        last.into(),
        (step - last).into(),
        0,           // repeat interval
        0,           // cooldown
        done as u64, // refinement operations
        done as u64, // densifications (all splits)
        0,           // clones
        0,           // pruned rows
        parent.unwrap_or_default(),
        if done { 5 } else { 0 }, // issued child
        if trigger == 0 {
            0
        } else {
            0.1_f32.to_bits().into()
        }, // screen threshold
        if trigger == 0 { 0 } else { c.initial_count + 1 }, // point cap
    ]);
    let position = u64::from(step);
    let n = c.split.len() as u64;
    let mut blocks: Vec<Block> = vec![
        (b"REFN", refine, Rejection::Refinement.into()),
        (
            b"EPCH",
            words([position / n, position % n]),
            Rejection::Cursor.into(),
        ),
    ];
    if let Some(seed) = c.seed {
        // Fisher-Yates is eager. Its only state is the post-draw SplitMix
        // word. There are no cached variates and every epoch is re-keyed.
        let state = (seed ^ (position / n).wrapping_mul(0xd1342543de82ef95))
            .wrapping_add((n - 1).wrapping_mul(0x9e3779b97f4a7c15));
        blocks.push((b"RNGS", words([seed, n - 1, state]), Error::Rng));
        // Logical restart head and slot. No physical decode or RNG work
        // before this position can ever be delivered a second time.
        blocks.push((b"HEAD", words([position, position % n]), Error::Prefetch));
    }
    // No live native stream crosses the barrier. Synthetic split resets
    // CPU/device seed 128, draws one zero-weight normal tensor, then drops
    // both generators. Persist its lifecycle to reject a pending half-step.
    let native = if trigger == 0 { 0 } else { 128 };
    blocks.push((b"NATV", words([native, done as u64, 0, 0]), Error::Rng));
    blocks
}
