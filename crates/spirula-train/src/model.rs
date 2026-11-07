//! Native f32 model ownership for the reference strategy. This is distinct
//! from the historical SH0/f64 `TrainableSplat` step and checkpoint. No implicit
//! conversion between those contracts is provided.
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use spirula_core::{
    CancelToken, ColorBasis, ContextKey, DomainError, ErrorCode, TrainConfig, WorkingColorSpace,
};
use spirula_io::colmap::ColmapPoints3D;

pub use spirula_core::ReferenceModelTensors;

use crate::{SeedInitialization, SeedLayout, initialize_seed_points};

pub const REFERENCE_MODEL_CONTRACT: &str = "reference-f32-soa-v2";

fn error(field: &str, message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::IntegrityMismatch, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

/// Allocation-free initialized model facts. Raw input count stays separate
/// from initialized count and allocated capacity. Getters prevent a consumer
/// from relabelling SH/SB rows or editing an admitted layout in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceModelLayout {
    seed: SeedLayout,
}

impl ReferenceModelLayout {
    /// Accepts an already effective config, just like the initializer. Does not
    /// create/re-sign a TrainPlan or claim lifecycle admission.
    pub fn for_points(source_count: usize, config: &TrainConfig) -> Result<Self, DomainError> {
        let seed = SeedLayout::for_points(source_count, config)?;
        Ok(Self { seed })
    }

    pub fn source_count(self) -> usize {
        self.seed.source_count
    }

    pub fn distinct_count(self) -> usize {
        self.seed.distinct_count
    }

    pub fn count(self) -> usize {
        self.seed.count
    }

    pub fn capacity(self) -> usize {
        self.seed.capacity
    }

    pub fn basis(self) -> ColorBasis {
        self.seed.color_basis
    }

    /// Meaning of the stored color values after point→splat conversion.
    /// This cannot be relabelled by mutating a caller's configuration.
    pub fn color_space(self) -> WorkingColorSpace {
        self.seed.splat_color_space
    }

    pub fn storage_payload_bytes(self) -> u64 {
        self.seed.retained_payload_bytes
    }

    pub fn initialization_peak_bytes(self) -> u64 {
        self.seed.host_peak_bound_bytes
    }
}

/// Initialized native parameter state. Moving an initializer into this owner
/// retains all six tensors and their allocations, rather than truncating to
/// active SH0 rows. Updates, growth and full checkpoint codecs must adopt this
/// same contract before it replaces the historical production step.
#[derive(Debug)]
pub struct ReferenceSplatModel {
    layout: ReferenceModelLayout,
    tensors: SeedInitialization,
    retained_host_bytes: u64,
}

impl ReferenceSplatModel {
    pub fn initialize(
        points: &ColmapPoints3D,
        effective_config: &TrainConfig,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let seed = initialize_seed_points(points, effective_config, max_host_bytes, cancel)?;
        let retained_bound = seed.layout.retained_payload_bytes.min(max_host_bytes);
        Self::try_from_seed(seed, effective_config, retained_bound, cancel)
    }

    /// Moves already allocated output without a tensor copy. Public seed
    /// fields are untrusted at this boundary: re-derive the layout, check every
    /// length/value/padding row and account actual Vec capacities before use.
    /// The supplied config binds layout; this does not attest source content
    /// or the complete effective-config/dataset digest of a future checkpoint.
    pub fn try_from_seed(
        seed: SeedInitialization,
        effective_config: &TrainConfig,
        max_retained_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let layout = ReferenceModelLayout::for_points(seed.layout.source_count, effective_config)?;
        if layout.seed != seed.layout {
            return Err(error(
                "model_layout",
                "seed layout differs from effective configuration",
            ));
        }
        let capacity = layout.capacity();
        let color_len = capacity
            .checked_mul(layout.basis().row_floats())
            .ok_or_else(|| error("model_layout", "model color length overflow"))?;
        if seed.means.len() != capacity
            || seed.quats_wxyz.len() != capacity
            || seed.scales_log.len() != capacity
            || seed.opacities_logit.len() != capacity
            || seed.features_dc.len() != capacity
            || seed.features_sh.len() != color_len
        {
            return Err(error(
                "model_tensors",
                "model tensor lengths differ from allocated capacity",
            ));
        }
        let bytes = |count: usize, stride: usize| {
            (count as u64)
                .checked_mul(stride as u64)
                .ok_or_else(|| error("model_bytes", "model payload overflow"))
        };
        let retained_host_bytes = [
            bytes(seed.means.capacity(), size_of::<Vector3<f32>>())?,
            bytes(seed.quats_wxyz.capacity(), size_of::<[f32; 4]>())?,
            bytes(seed.scales_log.capacity(), size_of::<Vector3<f32>>())?,
            bytes(seed.opacities_logit.capacity(), size_of::<f32>())?,
            bytes(seed.features_dc.capacity(), size_of::<Vector3<f32>>())?,
            bytes(seed.features_sh.capacity(), size_of::<f32>())?,
        ]
        .into_iter()
        .try_fold(0_u64, |total, part| {
            total
                .checked_add(part)
                .ok_or_else(|| error("model_bytes", "model payload overflow"))
        })?;
        if retained_host_bytes > max_retained_bytes {
            return Err(DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                "model Vec capacities exceed retained payload budget",
            )
            .expect("message")
            .with_context(ContextKey::Field, "model_bytes")
            .expect("field"));
        }
        for row in 0..capacity {
            if row.is_multiple_of(1024) {
                cancel.check()?;
            }
            let color_at = row * layout.basis().row_floats();
            let color = &seed.features_sh[color_at..color_at + layout.basis().row_floats()];
            for &value in seed.means[row]
                .iter()
                .chain(&seed.quats_wxyz[row])
                .chain(seed.scales_log[row].iter())
                .chain(std::iter::once(&seed.opacities_logit[row]))
                .chain(seed.features_dc[row].iter())
                .chain(color)
            {
                if !value.is_finite() || (row >= layout.count() && value.to_bits() != 0) {
                    return Err(error(
                        "model_tensors",
                        "model values must be finite with zero inactive rows",
                    ));
                }
            }
            if row < layout.count() && seed.quats_wxyz[row].iter().all(|v| *v == 0.0) {
                return Err(error("quats_wxyz", "active quaternion must be nonzero"));
            }
        }
        cancel.check()?;
        Ok(Self {
            layout,
            tensors: seed,
            retained_host_bytes,
        })
    }

    pub fn layout(&self) -> ReferenceModelLayout {
        self.layout
    }

    pub fn retained_host_bytes(&self) -> u64 {
        self.retained_host_bytes
    }

    pub fn initialization_rng_draws(&self) -> u64 {
        self.tensors.rng_draws
    }

    pub fn tensors(&self) -> ReferenceModelTensors<'_> {
        ReferenceModelTensors {
            means: &self.tensors.means,
            quats_wxyz: &self.tensors.quats_wxyz,
            scales_log: &self.tensors.scales_log,
            opacities_logit: &self.tensors.opacities_logit,
            features_dc: &self.tensors.features_dc,
            features_sh: &self.tensors.features_sh,
        }
    }

    /// Apply the parameter half of pinned long-axis split relocation. The
    /// caller must stage optimizer state separately and publish both owners at
    /// one transaction boundary.
    #[allow(dead_code)]
    pub(crate) fn apply_long_axis_split_rows(
        &mut self,
        donors: &[u32],
        destinations: &[u32],
        opacity_k: f32,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        if donors.len() != destinations.len()
            || !opacity_k.is_finite()
            || opacity_k <= 0.0
            || opacity_k >= 1.0
        {
            return Err(error("split", "split row shape/opacity factor"));
        }
        let n = self.layout.count();
        let cap = self.layout.capacity();
        let stride = self.layout.basis().row_floats();
        let mut seen = std::collections::BTreeSet::new();
        for (i, (&src, &dst)) in donors.iter().zip(destinations).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let (src, dst) = (src as usize, dst as usize);
            if src >= n || dst >= cap || src == dst || !seen.insert(src) || !seen.insert(dst) {
                return Err(error("split", "split row indices"));
            }
        }
        for (&src, &dst) in donors.iter().zip(destinations) {
            let (src, dst) = (src as usize, dst as usize);
            let scale = self.tensors.scales_log[src];
            let max_scale = scale.x.max(scale.y).max(scale.z);
            let d = 00.5 * max_scale.exp();
            let (kl, ks) = (00.5_f32.ln(), 0.85_f32.ln());
            let mut next = scale;
            let mut delta = Vector3::zeros();
            if scale.x > scale.y && scale.x > scale.z {
                next += Vector3::new(kl, ks, ks);
                delta.x = d;
            } else if scale.y > scale.z {
                next += Vector3::new(ks, kl, ks);
                delta.y = d;
            } else {
                next += Vector3::new(ks, ks, kl);
                delta.z = d;
            }
            let q = self.tensors.quats_wxyz[src];
            let uq = UnitQuaternion::new_normalize(Quaternion::new(q[0], q[1], q[2], q[3]));
            let delta = uq.transform_vector(&delta);
            let mean = self.tensors.means[src];
            let opacity = self.tensors.opacities_logit[src];
            let p = 1.0 / (1.0 + (-opacity).exp());
            let new_opacity = (opacity_k / (1.0 + p - opacity_k)).ln();
            self.tensors.means[src] = mean - delta;
            self.tensors.means[dst] = mean + delta;
            self.tensors.scales_log[src] = next;
            self.tensors.scales_log[dst] = next;
            self.tensors.opacities_logit[src] = new_opacity;
            self.tensors.opacities_logit[dst] = new_opacity;
            self.tensors.quats_wxyz[dst] = q;
            self.tensors.features_dc[dst] = self.tensors.features_dc[src];
            let a = src * stride;
            let b = dst * stride;
            self.tensors.features_sh.copy_within(a..a + stride, b);
        }
        Ok(())
    }

    /// Infallible publication after native update validated the complete staged
    /// payload. Retains the six allocations and the original layout/seed facts.
    pub(crate) fn commit_native_rows(&mut self, packed: &[u8], d: usize) {
        use crate::native_update::get_f32;
        let stride = d - 14;
        for i in 0..self.layout.capacity() {
            let at = 4 * i * (4 * d + 4);
            for j in 0..3 {
                self.tensors.means[i][j] = get_f32(packed, at + 4 * j);
                self.tensors.scales_log[i][j] = get_f32(packed, at + 4 * (7 + j));
                self.tensors.features_dc[i][j] = get_f32(packed, at + 4 * (11 + j));
            }
            for j in 0..4 {
                self.tensors.quats_wxyz[i][j] = get_f32(packed, at + 4 * (3 + j));
            }
            self.tensors.opacities_logit[i] = get_f32(packed, at + 40);
            for j in 0..stride {
                self.tensors.features_sh[i * stride + j] = get_f32(packed, at + 4 * (14 + j));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_axis_split_copies_appearance_and_moves_means() {
        let cancel = CancelToken::new();
        let cfg = TrainConfig {
            cap_max: 2,
            min_init_fraction: 0.,
            preallocate_splat_tensors: true,
            sh_degree: 0,
            sb_lobes: 0,
            ..Default::default()
        };
        let layout = SeedLayout::for_points(1, &cfg).unwrap();
        let seed = SeedInitialization {
            layout,
            means: vec![Vector3::new(1., 2., 3.), Vector3::zeros()],
            quats_wxyz: vec![[1., 0., 0., 0.], [0.; 4]],
            scales_log: vec![Vector3::new(0., -1., -1.), Vector3::zeros()],
            opacities_logit: vec![0., 0.],
            features_dc: vec![Vector3::new(0.2, 0.3, 0.4), Vector3::zeros()],
            features_sh: vec![],
            rng_draws: 0,
        };
        let mut model = ReferenceSplatModel::try_from_seed(seed, &cfg, u64::MAX, &cancel).unwrap();
        model
            .apply_long_axis_split_rows(&[0], &[1], 0.5, &cancel)
            .unwrap();
        let t = model.tensors();
        assert!(t.means[0].x < 1. && t.means[1].x > 1.);
        assert_eq!(t.features_dc[0], t.features_dc[1]);
        assert!(t.scales_log[0].x < 0.);
        assert_eq!(t.scales_log[0], t.scales_log[1]);
    }
}
