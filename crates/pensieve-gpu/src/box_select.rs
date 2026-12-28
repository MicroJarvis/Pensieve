//! Closed world-space boxes. See docs/box-select.md.
use crate::{
    Gpu,
    world_select::{dispatch, positions},
};
use pensieve_engine::PackedGaussians;
use pensieve_scene::InstanceState;

type Failure = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxSelectQuery {
    pub corner_a: [f32; 3],
    pub corner_b: [f32; 3],
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum BoxSelectError {
    InvalidBox,
    VisibilityLength,
    StorageLimit,
}

impl std::fmt::Display for BoxSelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "box selection: {self:?}")
    }
}
impl std::error::Error for BoxSelectError {}

impl BoxSelectQuery {
    pub fn normalized(self) -> Result<Self, BoxSelectError> {
        // min/max would silently drop a single NaN. Validate both corners first.
        if !self
            .corner_a
            .into_iter()
            .chain(self.corner_b)
            .all(f32::is_finite)
        {
            return Err(BoxSelectError::InvalidBox);
        }
        let canonical = |value: f32| if value == 0. { 0. } else { value };
        let a = self.corner_a.map(canonical);
        let b = self.corner_b.map(canonical);
        Ok(Self {
            corner_a: std::array::from_fn(|i| a[i].min(b[i])),
            corner_b: std::array::from_fn(|i| a[i].max(b[i])),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoxSelection {
    pub query: BoxSelectQuery,
    words: Vec<u32>,
}

impl BoxSelection {
    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

pub fn select_cpu(
    points: &PackedGaussians,
    visible: &[bool],
    state: InstanceState,
    query: BoxSelectQuery,
) -> Result<BoxSelection, BoxSelectError> {
    let query = query.normalized()?;
    let positions = positions(points, visible, state, BoxSelectError::VisibilityLength)?;
    let mut words = vec![0; points.len().div_ceil(32)];
    for (row, p) in positions.enumerate() {
        if p.is_some_and(|world| {
            (0..3).all(|i| {
                f64::from(query.corner_a[i]) <= world[i] && world[i] <= f64::from(query.corner_b[i])
            })
        }) {
            words[row / 32] |= 1 << (row % 32);
        }
    }
    Ok(BoxSelection { query, words })
}

// Monotonic unsigned key for a finite binary64 coordinate. The shader
// compares high then low, including bits lost by conversion to f32.
fn key(x: f64) -> [u32; 2] {
    let bits = if x == 0. { 0 } else { x.to_bits() };
    let sign = 1 << 63;
    let ordered = if bits & sign != 0 { !bits } else { bits ^ sign };
    [(ordered >> 32) as u32, ordered as u32]
}

pub fn select_gpu(
    gpu: &Gpu,
    points: &PackedGaussians,
    visible: &[bool],
    state: InstanceState,
    query: BoxSelectQuery,
) -> Result<BoxSelection, Failure> {
    use BoxSelectError::StorageLimit;
    let query = query.normalized()?;
    let positions = positions(points, visible, state, BoxSelectError::VisibilityLength)?;
    let header = [query.corner_a, query.corner_b].map(|corner| corner.map(|x| key(x.into())));
    let encoded = positions.map(|p| {
        let mut row = [0; 7];
        if let Some(world) = p {
            row[..6].copy_from_slice(world.map(key).as_flattened());
            row[6] = 1;
        }
        row
    });
    let words = dispatch(
        gpu,
        &gpu.box_select,
        "world box",
        include_str!("box_select.wgsl"),
        header.as_flattened().as_flattened(),
        encoded,
        StorageLimit,
    )?;
    Ok(BoxSelection { query, words })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_keys_resolve_adjacent_values_across_zero() {
        let tiny = f64::from(f32::from_bits(1)).powi(2);
        let large = f64::from(f32::MAX).powi(2);
        assert_eq!(key(-0.), key(0.));
        let values = [
            -large,
            -1.,
            -tiny,
            0.,
            tiny,
            1f64.next_down(),
            1.,
            1f64.next_up(),
            large,
        ];
        assert!(values.map(key).windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn reversed_closed_plane_requires_valid_visibility_and_bounds() {
        let points =
            PackedGaussians::from_parts(1, 1, vec![0.; 10], vec![0.; 3], vec![0.]).unwrap();
        let select = |visible: &[bool], z| {
            select_cpu(
                &points,
                visible,
                InstanceState::default(),
                BoxSelectQuery {
                    corner_a: [1., -1., -0.],
                    corner_b: [0., 1., z],
                },
            )
        };
        assert_eq!(select(&[], 0.), Err(BoxSelectError::VisibilityLength));
        assert_eq!(select(&[true], f32::NAN), Err(BoxSelectError::InvalidBox));
        assert_eq!(select(&[false], 0.).unwrap().words(), [0]);
        let result = select(&[true], 0.).unwrap();
        assert_eq!(result.words(), [1]);
        assert_eq!(result.query.corner_a, [0., -1., 0.]);
        assert_eq!(result.query.corner_a[2].to_bits(), 0);
    }
}
