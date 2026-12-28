//! Spatial outlier selection over the locked, evaluated point snapshot.
//!
//! Coordinates come from `LockedInstance::evaluated()` when a modifier
//! evaluation is attached and otherwise from the source asset parameters.
//! Visibility is the conjunction of the source visibility mask and the
//! evaluated visibility mask. Hidden, deleted, and cropped rows are excluded
//! from both the query domain and the neighbor index.

use pensieve_engine::PackedGaussians;
use pensieve_scene::StablePointId;
use std::collections::HashMap;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// A replayable spatial outlier query.
///
/// A point is an outlier when its number of other visible points at distance
/// `<= radius` is less than `min_neighbors`. `min_neighbors` is represented as
/// `f32` so non-finite and fractional values can be rejected at the query
/// boundary. Valid values are finite, non-negative integers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutlierQuery {
    pub radius: f32,
    pub min_neighbors: f32,
}

impl OutlierQuery {
    pub const fn new(radius: f32, min_neighbors: f32) -> Self {
        Self {
            radius,
            min_neighbors,
        }
    }
}

/// Structured validation failures. Validation happens before any GPU
/// allocation or selection publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlierError {
    InvalidRadius,
    InvalidMinNeighbors,
    VisibilityLength { expected: usize, actual: usize },
}

impl std::fmt::Display for OutlierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "outlier selection rejected: {self:?}")
    }
}

impl std::error::Error for OutlierError {}

/// A stable-ID neighborhood statistic. Only visible, finite-coordinate rows
/// are present. A coincident point with a different stable ID contributes to
/// the count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeighborhoodStat {
    pub id: StablePointId,
    pub neighbor_count: u32,
}

/// Exact parameter bits and result words for deterministic replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlierReplay {
    pub radius_bits: u32,
    pub min_neighbors_bits: u32,
    pub rows: u32,
    pub words: Vec<u32>,
}

/// The query operand. `words` are row-order bits, while `stats` are keyed by
/// stable point identity and therefore remain useful after row reordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlierSelection {
    rows: u32,
    words: Vec<u32>,
    count: u32,
    stats: Vec<NeighborhoodStat>,
    replay: OutlierReplay,
}

impl OutlierSelection {
    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn stats(&self) -> &[NeighborhoodStat] {
        &self.stats
    }

    pub fn replay(&self) -> &OutlierReplay {
        &self.replay
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Cell(i64, i64, i64);

fn validate_query(query: OutlierQuery) -> Result<u32, OutlierError> {
    if !query.radius.is_finite() || query.radius <= 0. {
        return Err(OutlierError::InvalidRadius);
    }
    if !query.min_neighbors.is_finite()
        || query.min_neighbors < 0.
        || query.min_neighbors.fract() != 0.
        // u32::MAX rounds up to 2^32 in f32. Check before the saturating cast.
        || f64::from(query.min_neighbors) > f64::from(u32::MAX)
    {
        return Err(OutlierError::InvalidMinNeighbors);
    }
    Ok(query.min_neighbors as u32)
}

pub fn validate(query: OutlierQuery) -> Result<(), OutlierError> {
    validate_query(query).map(|_| ())
}

fn tail_mask(rows: usize) -> u32 {
    if rows == 0 {
        0
    } else {
        u32::MAX >> ((32 - rows % 32) % 32)
    }
}

fn coordinate(transforms: &[f32], row: usize) -> [f64; 3] {
    let base = row * 10;
    [
        f64::from(transforms[base]),
        f64::from(transforms[base + 1]),
        f64::from(transforms[base + 2]),
    ]
}

fn cell_for(point: [f64; 3], cell_size: f64) -> Cell {
    let index = |value: f64| {
        let value = (value / cell_size).floor();
        if value <= i64::MIN as f64 {
            i64::MIN
        } else if value >= i64::MAX as f64 {
            i64::MAX
        } else {
            value as i64
        }
    };
    Cell(index(point[0]), index(point[1]), index(point[2]))
}

fn neighbor_cell(value: i64, delta: i64) -> Option<i64> {
    value.checked_add(delta)
}

fn distance_squared(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx.mul_add(dx, dy.mul_add(dy, dz * dz))
}

fn make_result(
    query: OutlierQuery,
    rows: usize,
    words: Vec<u32>,
    stats: Vec<NeighborhoodStat>,
) -> OutlierSelection {
    OutlierSelection {
        rows: rows as u32,
        count: words.iter().map(|word| word.count_ones()).sum(),
        replay: OutlierReplay {
            radius_bits: query.radius.to_bits(),
            min_neighbors_bits: query.min_neighbors.to_bits(),
            rows: rows as u32,
            words: words.clone(),
        },
        words,
        stats,
    }
}

/// Independent scalar implementation used by the editor and by replay
/// verification. The spatial hash limits normal work to nearby cells instead
/// of enumerating every pair of rows.
pub fn select_cpu(
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    query: OutlierQuery,
) -> Result<OutlierSelection, Failure> {
    if visible.len() != parameters.len() {
        return Err(OutlierError::VisibilityLength {
            expected: parameters.len(),
            actual: visible.len(),
        }
        .into());
    }
    if ids.len() != parameters.len() {
        return Err("outlier selection ID length mismatch".into());
    }
    let min_neighbors = validate_query(query)?;
    let rows = parameters.len();
    if rows == 0 {
        return Ok(make_result(query, 0, Vec::new(), Vec::new()));
    }

    let transforms = parameters.transforms();
    let points: Vec<Option<[f64; 3]>> = (0..rows)
        .map(|row| {
            if !visible[row] {
                return None;
            }
            let point = coordinate(transforms, row);
            point.iter().all(|value| value.is_finite()).then_some(point)
        })
        .collect();
    let radius = f64::from(query.radius);
    let radius_squared = radius * radius;
    // For (-epsilon, radius), f64 subtraction can round to radius. Keep
    // these points in adjacent cells without widening the distance test.
    let cell_size = radius.next_up();
    let mut grid: HashMap<Cell, Vec<usize>> = HashMap::new();
    for (row, point) in points.iter().enumerate() {
        if let Some(point) = point {
            grid.entry(cell_for(*point, cell_size))
                .or_default()
                .push(row);
        }
    }

    let mut words = vec![0; rows.div_ceil(32)];
    let mut stats = Vec::with_capacity(grid.values().map(Vec::len).sum());
    for (row, point) in points.iter().enumerate() {
        let Some(point) = point else {
            continue;
        };
        let cell = cell_for(*point, cell_size);
        let mut count = 0u32;
        for dx in -1..=1 {
            let Some(x) = neighbor_cell(cell.0, dx) else {
                continue;
            };
            for dy in -1..=1 {
                let Some(y) = neighbor_cell(cell.1, dy) else {
                    continue;
                };
                for dz in -1..=1 {
                    let Some(z) = neighbor_cell(cell.2, dz) else {
                        continue;
                    };
                    let Some(candidates) = grid.get(&Cell(x, y, z)) else {
                        continue;
                    };
                    for &other in candidates {
                        if other != row
                            && distance_squared(*point, points[other].expect("indexed point"))
                                <= radius_squared
                        {
                            count = count.saturating_add(1);
                        }
                    }
                }
            }
        }
        stats.push(NeighborhoodStat {
            id: ids[row],
            neighbor_count: count,
        });
        if count < min_neighbors {
            words[row / 32] |= 1 << (row % 32);
        }
    }
    if let Some(last) = words.last_mut() {
        *last &= tail_mask(rows);
    }
    stats.sort_unstable_by_key(|stat| stat.id);
    Ok(make_result(query, rows, words, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_scene::StablePointId;

    fn model(points: &[[f32; 3]]) -> PackedGaussians {
        let mut transforms = Vec::with_capacity(points.len() * 10);
        let mut sh = Vec::with_capacity(points.len() * 3);
        let opacity = vec![0.; points.len()];
        for [x, y, z] in points {
            transforms.extend([*x, *y, *z, 1., 0., 0., 0., 0., 0., 0.]);
            sh.extend([0.; 3]);
        }
        PackedGaussians::from_parts(points.len(), 1, transforms, sh, opacity).unwrap()
    }

    fn reference(
        points: &[[f32; 3]],
        visible: &[bool],
        radius: f64,
        min_neighbors: u32,
    ) -> (Vec<u32>, Vec<NeighborhoodStat>) {
        let mut words = vec![0; points.len().div_ceil(32)];
        let mut stats = Vec::new();
        for row in 0..points.len() {
            if !visible[row] {
                continue;
            }
            let mut count = 0;
            for other in 0..points.len() {
                if other == row || !visible[other] {
                    continue;
                }
                let dx = f64::from(points[row][0]) - f64::from(points[other][0]);
                let dy = f64::from(points[row][1]) - f64::from(points[other][1]);
                let dz = f64::from(points[row][2]) - f64::from(points[other][2]);
                if dx.mul_add(dx, dy.mul_add(dy, dz * dz)) <= radius * radius {
                    count += 1;
                }
            }
            let id = StablePointId(row as u64 + 1);
            stats.push(NeighborhoodStat {
                id,
                neighbor_count: count,
            });
            if count < min_neighbors {
                words[row / 32] |= 1 << (row % 32);
            }
        }
        (words, stats)
    }

    #[test]
    fn spatial_selection_matches_independent_reference_and_boundaries() {
        let points = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [3., 0., 0.],
            [-3., 0., 0.],
            [0., 0., 0.],
        ];
        let visible = [true, true, true, true, true, true, false];
        let ids: Vec<_> = (1..=points.len() as u64).map(StablePointId).collect();
        let parameters = model(&points);
        for (radius, min_neighbors) in [(1., 1.), (1., 3.), (2., 2.), (0.5, 1.)] {
            let query = OutlierQuery::new(radius, min_neighbors);
            let actual = select_cpu(&parameters, &visible, &ids, query).unwrap();
            let expected = reference(&points, &visible, f64::from(radius), min_neighbors as u32);
            assert_eq!(actual.words(), expected.0);
            assert_eq!(actual.stats(), expected.1);
            assert_eq!(actual.replay().radius_bits, radius.to_bits());
        }
    }

    #[test]
    fn invalid_queries_and_tail_bits_are_rejected_or_zeroed() {
        let points = vec![[0., 0., 0.]; 4097];
        let parameters = model(&points);
        let visible = vec![true; points.len()];
        let ids: Vec<_> = (1..=points.len() as u64).map(StablePointId).collect();
        let selection =
            select_cpu(&parameters, &visible, &ids, OutlierQuery::new(1., 4096.)).unwrap();
        assert_eq!(selection.count(), 0);
        assert_eq!(selection.words().len(), 129);
        assert_eq!(selection.words().last().copied().unwrap() & !1, 0);
        for query in [
            OutlierQuery::new(0., 1.),
            OutlierQuery::new(-1., 1.),
            OutlierQuery::new(f32::NAN, 1.),
            OutlierQuery::new(f32::INFINITY, 1.),
            OutlierQuery::new(1., -1.),
            OutlierQuery::new(1., f32::NAN),
            OutlierQuery::new(1., f32::INFINITY),
            OutlierQuery::new(1., 1.5),
        ] {
            assert!(validate(query).is_err(), "query should reject: {query:?}");
        }
    }

    #[test]
    fn empty_and_single_assets_have_zero_neighbor_semantics() {
        let ids = vec![StablePointId(9)];
        let single = model(&[[f32::from_bits(0x8000_0000), 0., 0.]]);
        let visible = vec![true];
        let result = select_cpu(&single, &visible, &ids, OutlierQuery::new(1., 1.)).unwrap();
        assert_eq!(
            result.stats(),
            [NeighborhoodStat {
                id: StablePointId(9),
                neighbor_count: 0,
            }]
        );
        assert_eq!(result.count(), 1);
        assert_eq!(result.words(), [1]);

        let empty = model(&[]);
        let result = select_cpu(&empty, &[], &[], OutlierQuery::new(1., 1.)).unwrap();
        assert_eq!(result.rows(), 0);
        assert_eq!(result.count(), 0);
        assert!(result.words().is_empty());
        assert!(result.stats().is_empty());
    }
}
