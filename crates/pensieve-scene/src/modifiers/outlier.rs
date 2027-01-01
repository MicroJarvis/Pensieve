//! Spatial statistics over immutable visible rows, shared by selection and cleanup.

use crate::StablePointId;
use pensieve_engine::PackedGaussians;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// A replayable spatial outlier query.
///
/// A point is an outlier when its number of other visible points at distance
/// `<= radius` is less than `min_neighbors`. `min_neighbors` is represented as
/// `f32` so non-finite and fractional values can be rejected at the query
/// boundary. Valid values are finite, non-negative integers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct OutlierQuery {
    pub radius: f32,
    #[serde(serialize_with = "serialize_count")]
    pub min_neighbors: f32,
}

// Match the wire precision used for validation, including large integers
// whose shortest f32 decimal spelling differs from the exact count.
fn serialize_count<S: serde::Serializer>(value: &f32, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(f64::from(*value))
}

impl<'de> Deserialize<'de> for OutlierQuery {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            radius: f32,
            min_neighbors: f64,
        }
        let fields = Fields::deserialize(deserializer)?;
        // Reject fractions before narrowing can round them to whole counts.
        let min = fields.min_neighbors as f32;
        if f64::from(min) != fields.min_neighbors {
            return Err(serde::de::Error::custom(OutlierError::InvalidMinNeighbors));
        }
        let query = Self::new(fields.radius, min);
        validate(query).map_err(serde::de::Error::custom)?;
        Ok(query)
    }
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
    Cancelled,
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

/// Build a replayable selection with statistics sorted by stable ID.
pub fn select_cpu(
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    query: OutlierQuery,
) -> Result<OutlierSelection, Failure> {
    select_cpu_cancellable(parameters, visible, ids, query, || false)
}

/// Cancellable CPU reference for large neighborhood queries. The callback is
/// checked while building the spatial grid and while visiting candidate cells,
/// so a superseded Studio query releases its worker without waiting for the
/// full scene to finish.
pub fn select_cpu_cancellable(
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    query: OutlierQuery,
    cancelled: impl Fn() -> bool,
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
    let mut stats = Vec::new();
    let words = outlier_words_cancellable(
        parameters,
        visible,
        ids,
        query,
        |stat| stats.push(stat),
        &cancelled,
    )?;
    stats.sort_unstable_by_key(|stat| stat.id);
    Ok(make_result(query, parameters.len(), words, stats))
}

// The modifier needs only row bits. Avoid allocating and sorting a separate
// statistics table or copying replay data on every parameter change.
pub(super) fn outlier_words(
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    query: OutlierQuery,
    record: impl FnMut(NeighborhoodStat),
) -> Result<Vec<u32>, OutlierError> {
    outlier_words_cancellable(parameters, visible, ids, query, record, &|| false)
}

fn outlier_words_cancellable(
    parameters: &PackedGaussians,
    visible: &[bool],
    ids: &[StablePointId],
    query: OutlierQuery,
    mut record: impl FnMut(NeighborhoodStat),
    cancelled: &impl Fn() -> bool,
) -> Result<Vec<u32>, OutlierError> {
    let min_neighbors = validate_query(query)?;
    let rows = parameters.len();
    if rows == 0 {
        return Ok(Vec::new());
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
        if cancelled() {
            return Err(OutlierError::Cancelled);
        }
        if let Some(point) = point {
            grid.entry(cell_for(*point, cell_size))
                .or_default()
                .push(row);
        }
    }

    let mut words = vec![0; rows.div_ceil(32)];
    for (row, point) in points.iter().enumerate() {
        if cancelled() {
            return Err(OutlierError::Cancelled);
        }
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
                        if cancelled() {
                            return Err(OutlierError::Cancelled);
                        }
                        if ids[other] != ids[row]
                            && distance_squared(*point, points[other].expect("indexed point"))
                                <= radius_squared
                        {
                            count = count.saturating_add(1);
                        }
                    }
                }
            }
        }
        record(NeighborhoodStat {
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
    Ok(words)
}
