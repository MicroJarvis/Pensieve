/// Packed logical bytes, before GPU alignment or any transient workspace.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct GaussianLayout {
    pub parameters: u64,
    pub dense_gradients: u64,
    pub adam_first: u64,
    pub adam_second: u64,
    pub selection: u64,
    pub total: u64,
}

impl GaussianLayout {
    /// Returns None if the byte count cannot be represented by u64.
    pub fn estimate(points: u64, degree: u32) -> Option<Self> {
        if points == 0 {
            return Some(Self::default());
        }
        // xyz + scale + quaternion + opacity, then RGB for each SH basis.
        let basis = (u64::from(degree) + 1).checked_pow(2)?;
        let channels = basis.checked_mul(3)?.checked_add(11)?;
        let parameters = channels.checked_mul(points)?.checked_mul(4)?;
        // Brush reduces only the SH row to one value per point.
        let adam_second = points.checked_mul(12 * 4)?;
        let selection = points.div_ceil(8);
        let total = parameters
            .checked_mul(3)?
            .checked_add(adam_second)?
            .checked_add(selection)?;
        Some(Self {
            parameters,
            dense_gradients: parameters,
            adam_first: parameters,
            adam_second,
            selection,
            total,
        })
    }
}

#[test]
fn packed_layout() {
    assert_eq!(
        GaussianLayout::estimate(1_000_000, 3),
        Some(GaussianLayout {
            parameters: 236_000_000,
            dense_gradients: 236_000_000,
            adam_first: 236_000_000,
            adam_second: 48_000_000,
            selection: 125_000,
            total: 756_125_000,
        })
    );
    assert_eq!(
        GaussianLayout::estimate(0, u32::MAX),
        Some(GaussianLayout::default())
    );
    assert_eq!(
        GaussianLayout::estimate(8, 0).unwrap().total,
        8 * (3 * 56 + 48) + 1
    );
    assert_eq!(
        GaussianLayout::estimate(9, 4).unwrap().total,
        9 * (3 * 344 + 48) + 2
    );
    assert_eq!(GaussianLayout::estimate(1, u32::MAX), None);
    assert_eq!(GaussianLayout::estimate(u64::MAX, 0), None);
    assert_eq!(GaussianLayout::estimate(u64::MAX / 216, 0), None);
}
