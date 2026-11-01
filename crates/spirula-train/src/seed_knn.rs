//! Exact four-neighbor seed distances with a balanced, outlier-safe kd-tree.
use nalgebra::Vector3;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};

fn error(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("message")
        .with_context(ContextKey::Field, "seed_knn")
        .expect("field")
}

/// Output and workspace bound; excludes borrowed caller points and allocator
/// overhead. O(n) storage, balanced recursion; duplicate rows remain neighbors.
pub fn seed_knn_host_bytes(count: usize) -> Result<u64, DomainError> {
    if count > i32::MAX as usize {
        return Err(error("seed point count exceeds reference i32 index range"));
    }
    (count as u64)
        .checked_mul((size_of::<usize>() + size_of::<u8>() + size_of::<f32>()) as u64)
        .and_then(|bytes| bytes.checked_add(16 * 1024))
        .ok_or_else(|| error("seed KNN byte bound overflow"))
}

/// sqrt(mean squared distance to min(4,n-1) neighbors), excluding only own
/// index. Distances round in f32; accumulation/sqrt use f64 like the reference.
/// Empty input returns empty; one point returns 0.01. Output order is input order.
pub fn seed_knn_distances(
    points: &[Vector3<f32>],
    max_host_bytes: u64,
    cancel: &CancelToken,
) -> Result<Vec<f32>, DomainError> {
    cancel.check()?;
    if seed_knn_host_bytes(points.len())? > max_host_bytes {
        return Err(error("seed KNN payload exceeds host budget"));
    }
    for (i, point) in points.iter().enumerate() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        if point.iter().any(|value| !value.is_finite()) {
            return Err(error("seed points must be finite f32"));
        }
    }
    let mut indices = allocate(points.len())?;
    for i in 0..points.len() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        indices.push(i);
    }
    let mut axes = allocate(points.len())?;
    while axes.len() < points.len() {
        cancel.check()?;
        axes.resize((axes.len() + 1024).min(points.len()), 0u8);
    }
    build(points, &mut indices, &mut axes, cancel)?;
    let mut result = allocate(points.len())?;
    for i in 0..points.len() {
        cancel.check()?;
        if points.len() <= 1 {
            result.push(0.01);
            continue;
        }
        let mut nearest = Nearest {
            values: [0.0; 4],
            len: 0,
            k: 4.min(points.len() - 1),
            visits: 0,
        };
        search(points, &indices, &axes, i, &mut nearest, cancel)?;
        let distance = if nearest.len == 0 {
            0.01
        } else {
            (nearest.values[..nearest.len]
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / nearest.len as f64)
                .sqrt() as f32
        };
        if !distance.is_finite() {
            return Err(error("seed distance is not finite"));
        }
        result.push(distance);
    }
    cancel.check()?;
    Ok(result)
}

fn allocate<T>(len: usize) -> Result<Vec<T>, DomainError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| error("seed KNN allocation failed"))?;
    Ok(values)
}

fn build(
    points: &[Vector3<f32>],
    indices: &mut [usize],
    axes: &mut [u8],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    if indices.len() <= 1 {
        return Ok(());
    }
    let mut low = Vector3::repeat(1e30_f32);
    let mut high = Vector3::repeat(-1e30_f32);
    for (i, &index) in indices.iter().enumerate() {
        if i % 1024 == 0 {
            cancel.check()?;
        }
        for axis in 0..3 {
            low[axis] = low[axis].min(points[index][axis]);
            high[axis] = high[axis].max(points[index][axis]);
        }
    }
    let mut axis = 0;
    for i in 1..3 {
        if high[i] - low[i] > high[axis] - low[axis] {
            axis = i;
        }
    }
    let mid = indices.len() / 2;
    // Deterministic tie order changes tree traversal only, not exact distances.
    // This selection pass is bounded by this range; cancellation brackets it.
    indices.select_nth_unstable_by(mid, |&a, &b| {
        points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b))
    });
    cancel.check()?;
    axes[mid] = axis as u8;
    let (left, right) = indices.split_at_mut(mid);
    let (left_axes, right_axes) = axes.split_at_mut(mid);
    build(points, left, left_axes, cancel)?;
    build(points, &mut right[1..], &mut right_axes[1..], cancel)
}

struct Nearest {
    values: [f32; 4],
    len: usize,
    k: usize,
    visits: u64,
}
impl Nearest {
    fn worst(&self) -> f32 {
        if self.len < self.k {
            1e30
        } else {
            self.values[self.k - 1]
        }
    }
    fn push(&mut self, value: f32) {
        let mut i = if self.len < self.k {
            self.len += 1;
            self.len - 1
        } else {
            self.k - 1
        };
        while i > 0 && value < self.values[i - 1] {
            self.values[i] = self.values[i - 1];
            i -= 1;
        }
        self.values[i] = value;
    }
}
fn search(
    points: &[Vector3<f32>],
    indices: &[usize],
    axes: &[u8],
    own: usize,
    nearest: &mut Nearest,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    if indices.is_empty() {
        return Ok(());
    }
    nearest.visits += 1;
    if nearest.visits.is_multiple_of(1024) {
        cancel.check()?;
    }
    let mid = indices.len() / 2;
    let point = points[indices[mid]];
    if indices[mid] != own {
        let d = points[own] - point;
        // Frozen arm64 clang O3: fmul dy²; fmadd dx²; fmadd dz².
        let distance = d.z.mul_add(d.z, d.x.mul_add(d.x, d.y * d.y));
        if distance < nearest.worst() {
            nearest.push(distance);
        }
    }
    if indices.len() == 1 {
        return Ok(());
    }
    let axis = axes[mid] as usize;
    let delta = points[own][axis] - point[axis];
    let (left, right) = indices.split_at(mid);
    let (la, ra) = axes.split_at(mid);
    let branches = [(left, la), (&right[1..], &ra[1..])];
    let side = usize::from(delta >= 0.0);
    search(
        points,
        branches[side].0,
        branches[side].1,
        own,
        nearest,
        cancel,
    )?;
    if delta * delta < nearest.worst() {
        search(
            points,
            branches[1 - side].0,
            branches[1 - side].1,
            own,
            nearest,
            cancel,
        )?;
    }
    Ok(())
}
