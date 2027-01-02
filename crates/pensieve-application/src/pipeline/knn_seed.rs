//! Pure-Rust, zero-`unsafe` 3D KD-Tree kNN (`k = 3`) local initial scale
//! estimation for Gaussian splat seeding.

/// Number of nearest non-coincident neighbors averaged per point (standard 3DGS).
const KNN_K: usize = 3;

/// Bucket size for KD-Tree leaves (16 entries × 16 B = 256 B = 4 cache lines).
const LEAF_SIZE: usize = 16;

/// Minimum squared Euclidean distance (`(1e-7)^2`) required to count as a
/// distinct neighbor, filtering self-matches and coincident duplicates.
const MIN_NEIGHBOR_DIST_SQ: f32 = 1e-14;

/// Absolute floor on initial Gaussian radius.
const MIN_RADIUS_FLOOR: f32 = 1e-5;

/// Minimum radius as a fraction of the scene's bounding-box extent.
const MIN_EXTENT_FRACTION: f32 = 1e-4;

/// Maximum radius as a fraction of the scene's bounding-box extent.
const MAX_EXTENT_FRACTION: f32 = 0.1;

/// Legacy global radius formula kept as fallback for degenerate clouds
/// (`N < 2` or all points coincident) and as an outlier upper cap.
#[inline]
pub(super) fn fallback_global_radius(n: usize, extent: f32) -> f32 {
    let safe_extent = if extent.is_finite() && extent > 0.0 {
        extent
    } else {
        0.0
    };
    if n == 0 {
        MIN_RADIUS_FLOOR
    } else {
        (safe_extent / (n as f32).sqrt() * 0.6).max(MIN_RADIUS_FLOOR)
    }
}

/// Safe `[min_radius, max_radius]` clamping bounds for kNN local scales.
#[inline]
pub(super) fn scale_bounds(n: usize, extent: f32) -> (f32, f32) {
    let safe_extent = if extent.is_finite() && extent > 0.0 {
        extent
    } else {
        0.0
    };
    let min_radius = (safe_extent * MIN_EXTENT_FRACTION).max(MIN_RADIUS_FLOOR);
    let fallback = fallback_global_radius(n, safe_extent);
    let max_radius = fallback
        .min(safe_extent * MAX_EXTENT_FRACTION)
        .max(min_radius);
    (min_radius, max_radius)
}

/// Compute per-point initial Gaussian radii via exact 3D KD-Tree `k = 3`
/// nearest-neighbor RMS distance `sqrt(mean(d_i^2))`, clamped to safe bounds.
///
/// Falls back gracefully to the global heuristic `extent / sqrt(N) * 0.6` when
/// `N < 2` or a point has no distinct neighbors farther than `1e-7`.
pub(super) fn knn_initial_radii(points: &[[f32; 3]], extent: f32) -> Vec<f32> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    let fallback = fallback_global_radius(n, extent);
    if n < 2 {
        return vec![fallback; n];
    }

    let (min_radius, max_radius) = scale_bounds(n, extent);
    let tree = KdTree3::build(points);
    let mut stack = Vec::with_capacity(64);
    let mut radii = Vec::with_capacity(n);

    for &query in points {
        let radius = match tree.knn_mean_sq_dist(query, &mut stack) {
            Some(mean_sq) if mean_sq.is_finite() && mean_sq > 0.0 => {
                mean_sq.sqrt().clamp(min_radius, max_radius)
            }
            _ => fallback,
        };
        radii.push(radius);
    }

    radii
}

#[derive(Clone, Copy)]
enum Node {
    Leaf {
        start: usize,
        end: usize,
        /// True when every point in `start..end` has bit-identical coordinates,
        /// allowing O(1) handling of dense duplicate clusters.
        coincident: bool,
    },
    Split {
        axis: u8,
        split_val: f32,
        left: usize,
        right: usize,
    },
}

struct KdTree3 {
    entries: Vec<([f32; 3], u32)>,
    nodes: Vec<Node>,
}

impl KdTree3 {
    fn build(points: &[[f32; 3]]) -> Self {
        let mut entries: Vec<([f32; 3], u32)> = points
            .iter()
            .enumerate()
            .map(|(idx, &coords)| (coords, idx as u32))
            .collect();
        let estimated_nodes = (points.len() / LEAF_SIZE).saturating_mul(2).max(1) + 1;
        let mut nodes = Vec::with_capacity(estimated_nodes);
        if !entries.is_empty() {
            let len = entries.len();
            Self::build_node(&mut nodes, &mut entries, 0, len);
        }
        Self { entries, nodes }
    }

    fn build_node(
        nodes: &mut Vec<Node>,
        entries: &mut [([f32; 3], u32)],
        start: usize,
        end: usize,
    ) -> usize {
        let slice = &mut entries[start..end];
        if slice.len() <= LEAF_SIZE {
            let first = slice[0].0;
            let coincident = slice.iter().all(|(p, _)| *p == first);
            let id = nodes.len();
            nodes.push(Node::Leaf {
                start,
                end,
                coincident,
            });
            return id;
        }

        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &(p, _) in slice.iter() {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let spans = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
            0
        } else if spans[1] >= spans[2] {
            1
        } else {
            2
        };

        if spans[axis] == 0.0 {
            let id = nodes.len();
            nodes.push(Node::Leaf {
                start,
                end,
                coincident: true,
            });
            return id;
        }
        if !spans[axis].is_finite() {
            let id = nodes.len();
            nodes.push(Node::Leaf {
                start,
                end,
                coincident: false,
            });
            return id;
        }

        let mid_rel = slice.len() / 2;
        slice.select_nth_unstable_by(mid_rel, |a, b| {
            a.0[axis].total_cmp(&b.0[axis]).then_with(|| a.1.cmp(&b.1))
        });
        let split_val = slice[mid_rel].0[axis];
        let mid = start + mid_rel;

        let id = nodes.len();
        nodes.push(Node::Leaf {
            start,
            end,
            coincident: false,
        });
        let left = Self::build_node(nodes, entries, start, mid);
        let right = Self::build_node(nodes, entries, mid, end);
        nodes[id] = Node::Split {
            axis: axis as u8,
            split_val,
            left,
            right,
        };
        id
    }

    /// Return the mean squared distance to up to `KNN_K` nearest neighbors with
    /// squared distance strictly greater than `MIN_NEIGHBOR_DIST_SQ`, or `None`
    /// if no such neighbor exists.
    fn knn_mean_sq_dist(&self, query: [f32; 3], stack: &mut Vec<(usize, f32)>) -> Option<f32> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best = [f32::INFINITY; KNN_K];
        let mut count = 0usize;

        stack.clear();
        stack.push((0, 0.0));

        while let Some((node_idx, min_dist_sq)) = stack.pop() {
            if count == KNN_K && min_dist_sq >= best[KNN_K - 1] {
                continue;
            }
            match self.nodes[node_idx] {
                Node::Leaf {
                    start,
                    end,
                    coincident: true,
                } => {
                    let d2 = dist_sq(query, self.entries[start].0);
                    if d2 > MIN_NEIGHBOR_DIST_SQ && d2.is_finite() {
                        let copies = (end - start).min(KNN_K);
                        for _ in 0..copies {
                            push_neighbor(&mut best, &mut count, d2);
                        }
                    }
                }
                Node::Leaf {
                    start,
                    end,
                    coincident: false,
                } => {
                    for &(cand, _) in &self.entries[start..end] {
                        let d2 = dist_sq(query, cand);
                        if d2 > MIN_NEIGHBOR_DIST_SQ && d2.is_finite() {
                            push_neighbor(&mut best, &mut count, d2);
                        }
                    }
                }
                Node::Split {
                    axis,
                    split_val,
                    left,
                    right,
                } => {
                    let diff = query[axis as usize] - split_val;
                    let (near, far) = if diff <= 0.0 {
                        (left, right)
                    } else {
                        (right, left)
                    };
                    let diff_sq = diff * diff;
                    if count < KNN_K || diff_sq < best[KNN_K - 1] {
                        stack.push((far, diff_sq));
                    }
                    stack.push((near, 0.0));
                }
            }
        }

        if count == 0 {
            None
        } else {
            let sum: f32 = best[..count].iter().sum();
            Some(sum / count as f32)
        }
    }
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn push_neighbor(best: &mut [f32; KNN_K], count: &mut usize, d2: f32) {
    if *count < KNN_K {
        let mut i = *count;
        best[i] = d2;
        *count += 1;
        while i > 0 && best[i] < best[i - 1] {
            best.swap(i, i - 1);
            i -= 1;
        }
    } else if d2 < best[KNN_K - 1] {
        best[KNN_K - 1] = d2;
        let mut i = KNN_K - 1;
        while i > 0 && best[i] < best[i - 1] {
            best.swap(i, i - 1);
            i -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(debug_assertions))]
    use std::time::Duration;
    use std::time::Instant;

    fn extent_of(points: &[[f32; 3]]) -> f32 {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in points {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        (0..3).map(|i| hi[i] - lo[i]).fold(0.0_f32, f32::max)
    }

    fn brute_force_radii(points: &[[f32; 3]], extent: f32) -> Vec<f32> {
        let n = points.len();
        if n == 0 {
            return Vec::new();
        }
        let fallback = fallback_global_radius(n, extent);
        if n < 2 {
            return vec![fallback; n];
        }
        let (min_r, max_r) = scale_bounds(n, extent);
        points
            .iter()
            .map(|&q| {
                let mut d2s: Vec<f32> = points
                    .iter()
                    .map(|&p| dist_sq(q, p))
                    .filter(|&d2| d2 > MIN_NEIGHBOR_DIST_SQ && d2.is_finite())
                    .collect();
                if d2s.is_empty() {
                    fallback
                } else {
                    d2s.sort_by(f32::total_cmp);
                    let take = d2s.len().min(KNN_K);
                    let mean_sq: f32 = d2s[..take].iter().sum::<f32>() / take as f32;
                    mean_sq.sqrt().clamp(min_r, max_r)
                }
            })
            .collect()
    }

    #[test]
    fn dense_cluster_radii_are_significantly_smaller_than_sparse_region() {
        let mut points = Vec::new();
        // Dense 3x3x3 cluster (spacing 0.02) near the origin.
        for ix in 0..3 {
            for iy in 0..3 {
                for iz in 0..3 {
                    points.push([ix as f32 * 0.02, iy as f32 * 0.02, iz as f32 * 0.02]);
                }
            }
        }
        let dense_count = points.len();
        // Sparse 3x3x3 cluster (spacing 0.35) shifted along +X.
        for ix in 0..3 {
            for iy in 0..3 {
                for iz in 0..3 {
                    points.push([4.0 + ix as f32 * 0.35, iy as f32 * 0.35, iz as f32 * 0.35]);
                }
            }
        }

        let extent = extent_of(&points);
        let radii = knn_initial_radii(&points, extent);
        let expected = brute_force_radii(&points, extent);

        assert_eq!(radii.len(), points.len());
        for (got, want) in radii.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "got={got} want={want}");
        }

        let dense_max = radii[..dense_count].iter().copied().fold(0.0_f32, f32::max);
        let sparse_min = radii[dense_count..]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        assert!(
            dense_max * 5.0 < sparse_min,
            "expected dense cluster ({dense_max}) << sparse cluster ({sparse_min})"
        );
    }

    #[test]
    fn exact_match_against_brute_force_with_clusters_duplicates_and_outliers() {
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_f32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };

        let mut points = Vec::with_capacity(300);
        // Cluster A (tight)
        for _ in 0..100 {
            points.push([next_f32() * 0.1, next_f32() * 0.1, next_f32() * 0.1]);
        }
        // Cluster B (medium)
        for _ in 0..100 {
            points.push([2.0 + next_f32() * 2.0, next_f32() * 2.0, next_f32() * 2.0]);
        }
        // Duplicate block (larger than LEAF_SIZE to exercise coincident leaf)
        for _ in 0..32 {
            points.push([1.0, 1.0, 1.0]);
        }
        // Near-duplicates within 1e-7
        points.push([1.0 + 1e-8, 1.0, 1.0]);
        points.push([1.0, 1.0 - 2e-8, 1.0]);
        // Isolated outliers far from the main cloud
        points.push([25.0, 0.0, 0.0]);
        points.push([-25.0, 10.0, -15.0]);

        let extent = extent_of(&points);
        let (min_r, max_r) = scale_bounds(points.len(), extent);
        let radii = knn_initial_radii(&points, extent);
        let expected = brute_force_radii(&points, extent);

        for (i, (&got, &want)) in radii.iter().zip(&expected).enumerate() {
            assert!(got.is_finite() && got >= min_r && got <= max_r);
            assert!(
                (got - want).abs() <= 1e-6 * want.max(1.0),
                "mismatch at {i}: got={got}, want={want}"
            );
        }
        // Outliers must be capped at max_r (never unbounded).
        assert!((radii[radii.len() - 1] - max_r).abs() < 1e-6);
        assert!((radii[radii.len() - 2] - max_r).abs() < 1e-6);
    }

    #[test]
    fn coincident_points_never_produce_nan_or_neg_inf() {
        // Case 1: All points identical -> graceful fallback to global radius.
        let identical = vec![[1.25_f32, -0.5, 3.0]; 40];
        let radii = knn_initial_radii(&identical, 0.0);
        assert_eq!(radii.len(), 40);
        for &r in &radii {
            assert!(r.is_finite() && r > 0.0 && r.ln().is_finite());
            assert_eq!(r, MIN_RADIUS_FLOOR);
        }

        // Case 2: Large coincident cluster + one distinct neighbor.
        let mut mixed = vec![[0.0_f32, 0.0, 0.0]; 32];
        mixed.push([0.0, 0.0, 1e-8]); // within 1e-7 -> ignored as coincident
        mixed.push([0.5, 0.0, 0.0]);
        let extent = extent_of(&mixed);
        let radii = knn_initial_radii(&mixed, extent);
        assert_eq!(radii.len(), mixed.len());
        for &r in &radii {
            assert!(r.is_finite() && r > 0.0 && r.ln().is_finite());
        }
    }

    #[test]
    fn degenerate_small_point_counts_are_safe() {
        assert!(knn_initial_radii(&[], 0.0).is_empty());

        for n in 1..=4 {
            let points: Vec<[f32; 3]> = (0..n).map(|i| [i as f32 * 0.25, 0.0, 0.0]).collect();
            let extent = extent_of(&points);
            let radii = knn_initial_radii(&points, extent);
            let expected = brute_force_radii(&points, extent);
            assert_eq!(radii.len(), n);
            for (&got, &want) in radii.iter().zip(&expected) {
                assert!(got.is_finite() && got > 0.0 && got.ln().is_finite());
                assert!((got - want).abs() < 1e-6, "n={n}: got={got}, want={want}");
            }
        }
    }

    #[test]
    fn knn_initial_radii_is_bit_deterministic() {
        let mut state: u64 = 42;
        let mut points = Vec::with_capacity(512);
        for _ in 0..512 {
            let mut xyz = [0.0_f32; 3];
            for coord in &mut xyz {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Quantize slightly to intentionally introduce coordinate ties.
                *coord = (((state >> 48) as i16) as f32) * 0.01;
            }
            points.push(xyz);
        }
        let extent = extent_of(&points);
        let first = knn_initial_radii(&points, extent);
        let second = knn_initial_radii(&points, extent);
        let first_bits: Vec<u32> = first.iter().map(|v| v.to_bits()).collect();
        let second_bits: Vec<u32> = second.iter().map(|v| v.to_bits()).collect();
        assert_eq!(first_bits, second_bits);
    }

    #[test]
    fn kdtree_handles_22k_and_50k_points_within_budget() {
        for n in [22_748usize, 50_000usize] {
            let mut state: u64 = 0x1234_5678_9ABC_DEF0 ^ (n as u64);
            let mut next_f32 = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 40) as f32) / ((1u32 << 24) as f32)
            };
            let mut points = Vec::with_capacity(n);
            for i in 0..n {
                // Mix dense surface-like clusters and room-wide background points.
                let base = if i % 4 == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [(i % 10) as f32 * 2.0, ((i / 10) % 5) as f32, 0.0]
                };
                points.push([
                    base[0] + next_f32() * 1.5,
                    base[1] + next_f32() * 1.5,
                    base[2] + next_f32() * 1.5,
                ]);
            }
            let extent = extent_of(&points);
            let (min_r, max_r) = scale_bounds(n, extent);
            let started = Instant::now();
            let radii = knn_initial_radii(&points, extent);
            let elapsed = started.elapsed();

            assert_eq!(radii.len(), n);
            assert!(
                radii
                    .iter()
                    .all(|&r| r.is_finite() && r >= min_r && r <= max_r)
            );
            eprintln!("knn_initial_radii N={n} elapsed={elapsed:?}");
            #[cfg(not(debug_assertions))]
            assert!(
                elapsed < Duration::from_millis(100),
                "N={n} kNN seed took {:?}, expected < 100 ms in release",
                elapsed
            );
        }
    }
}
