//! Stable sparse sampling for inspection and lightweight viewport overlays.
//!
//! Sampling is presentation-only. The source order is retained and the
//! explicitly selected row is always included, even when the source has more
//! rows than the display budget.

use std::collections::BTreeSet;

/// The maximum number of sparse rows used by a compact inspection overview.
pub const INSPECTION_SAMPLE_LIMIT: usize = 500;

/// Return ordered source indices for a bounded display sample.
///
/// The selected index is retained whenever it belongs to the source. The
/// returned indices are strictly increasing and contain no duplicates.
pub fn sample_indices(len: usize, selected: Option<usize>, limit: usize) -> Vec<usize> {
    if len == 0 || limit == 0 {
        return Vec::new();
    }
    if len <= limit {
        return (0..len).collect();
    }

    let target = limit.max(1).min(len);
    let mut indices = BTreeSet::new();
    if let Some(selected) = selected.filter(|&index| index < len) {
        indices.insert(selected);
    }

    let slots = target.saturating_sub(indices.len()).max(1);
    let stride = (len.saturating_add(slots - 1) / slots).max(1);
    for index in (0..len).step_by(stride) {
        indices.insert(index);
        if indices.len() == target {
            break;
        }
    }
    if indices.len() < target {
        for index in (0..len).rev() {
            indices.insert(index);
            if indices.len() == target {
                break;
            }
        }
    }
    indices.into_iter().collect()
}

/// Sample a slice while retaining source indices for selection and labels.
pub fn sample<T>(items: &[T], selected: Option<usize>, limit: usize) -> Vec<(usize, &T)> {
    sample_indices(items.len(), selected, limit)
        .into_iter()
        .map(|index| (index, &items[index]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_sample_keeps_selected_row_and_order() {
        let sampled = sample_indices(10_000, Some(9_999), INSPECTION_SAMPLE_LIMIT);
        assert_eq!(sampled.len(), INSPECTION_SAMPLE_LIMIT);
        assert!(sampled.contains(&9_999));
        assert!(sampled.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn small_sources_are_not_resampled() {
        assert_eq!(sample_indices(3, Some(1), 500), vec![0, 1, 2]);
        assert!(sample_indices(3, None, 0).is_empty());
    }
}
