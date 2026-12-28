//! Closed world-space balls. See docs/sphere-select.md for the exact
//! comparison and why neither side needs a floating-point tolerance.
use crate::{
    Gpu,
    world_select::{dispatch, positions},
};
use pensieve_engine::PackedGaussians;
use pensieve_scene::InstanceState;

type Failure = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereSelectQuery {
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum SphereSelectError {
    InvalidSphere,
    VisibilityLength,
    StorageLimit,
}

impl std::fmt::Display for SphereSelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sphere selection: {self:?}")
    }
}
impl std::error::Error for SphereSelectError {}

impl SphereSelectQuery {
    pub fn normalized(self) -> Result<Self, SphereSelectError> {
        if !self.center.into_iter().all(f32::is_finite)
            || !self.radius.is_finite()
            || self.radius < 0.
        {
            return Err(SphereSelectError::InvalidSphere);
        }
        Ok(Self {
            center: self.center.map(|x| if x == 0. { 0. } else { x }),
            radius: self.radius.abs(),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SphereSelection {
    pub query: SphereSelectQuery,
    words: Vec<u32>,
}

impl SphereSelection {
    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

// Independent scalar reference. Grow a non-overlapping expansion with
// error-free TwoSum and fused product residuals. All nonzero products
// and residuals are normal f64 in this input domain.
fn contains(query: SphereSelectQuery, world: [f64; 3]) -> bool {
    let mut expansion = [0.; 20];
    let mut len = 0;
    let mut product = |a: f64, b: f64| {
        let p = a * b;
        for mut value in [a.mul_add(b, -p), p] {
            let mut kept = 0;
            for i in 0..len {
                let x = expansion[i];
                let sum = x + value;
                let v = sum - x;
                let error = (x - (sum - v)) + (value - v);
                if error != 0. {
                    expansion[kept] = error;
                    kept += 1;
                }
                value = sum;
            }
            expansion[kept] = value;
            len = kept + 1;
        }
    };
    for (x, c) in world.into_iter().zip(query.center.map(f64::from)) {
        product(x, x);
        product(-2. * x, c);
        product(c, c);
    }
    product(-f64::from(query.radius), f64::from(query.radius));
    expansion[..len]
        .iter()
        .rev()
        .find(|&&v| v != 0.)
        .is_none_or(|&v| v < 0.)
}

pub fn select_cpu(
    points: &PackedGaussians,
    visible: &[bool],
    state: InstanceState,
    query: SphereSelectQuery,
) -> Result<SphereSelection, SphereSelectError> {
    let query = query.normalized()?;
    let positions = positions(points, visible, state, SphereSelectError::VisibilityLength)?;
    let mut words = vec![0; points.len().div_ceil(32)];
    for (row, p) in positions.enumerate() {
        if p.is_some_and(|world| contains(query, world)) {
            words[row / 32] |= 1 << (row % 32);
        }
    }
    Ok(SphereSelection { query, words })
}

// Signed magnitude, split at a multiple of 11 bits. Products of two
// finite f32 values (and their sums) are multiples of 2^-298. Thus even
// the smallest leading bit leaves room for 52 fraction bits at bias 352.
fn encode(x: f64) -> [u32; 3] {
    if x == 0. {
        return [0; 3];
    }
    let bits = x.abs().to_bits();
    let shift = (bits >> 52) + 352 - 1023 - 52;
    let significand = ((bits & ((1 << 52) - 1)) | (1 << 52)) << (shift % 11);
    [
        significand as u32,
        (significand >> 32) as u32,
        (shift / 11) as u32 | (u32::from(x < 0.) << 31),
    ]
}

pub fn select_gpu(
    gpu: &Gpu,
    points: &PackedGaussians,
    visible: &[bool],
    state: InstanceState,
    query: SphereSelectQuery,
) -> Result<SphereSelection, Failure> {
    use SphereSelectError::StorageLimit;
    let query = query.normalized()?;
    let positions = positions(points, visible, state, SphereSelectError::VisibilityLength)?;
    let header = [
        query.center[0],
        query.center[1],
        query.center[2],
        query.radius,
    ]
    .map(|x| encode(x.into()));
    let encoded = positions.map(|p| {
        let mut encoded = [0u32; 10];
        if let Some(world) = p {
            encoded[..9].copy_from_slice(world.map(encode).as_flattened());
            encoded[9] = 1;
        }
        encoded
    });
    let words = dispatch(
        gpu,
        &gpu.sphere_select,
        "world sphere",
        include_str!("sphere_select.wgsl"),
        header.as_flattened(),
        encoded,
        StorageLimit,
    )?;
    Ok(SphereSelection { query, words })
}
