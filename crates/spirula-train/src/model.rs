//! Native f32 model ownership for the reference strategy. This is distinct
//! from the historical SH0/f64 `TrainableSplat` step and checkpoint. No implicit
//! conversion between those contracts is provided.
use nalgebra::{Quaternion, UnitQuaternion, Vector3, Vector4};
use spirula_core::{
    CancelToken, ColorBasis, ContextKey, DomainError, ErrorCode, PointToSplatTransform, SH_C0,
    TrainConfig, WorkingColorSpace,
};
use spirula_io::colmap::ColmapPoints3D;
use spirula_io::{NativeSplatPly, PreparedDataset};

pub use spirula_core::ReferenceModelTensors;

use crate::initialization::{initialize_seed_points_with_layout, pick_ply_rows};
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
    ply_append: Option<SeedLayout>,
}

impl ReferenceModelLayout {
    /// Accepts an already effective config, just like the initializer. Does not
    /// create/re-sign a TrainPlan or claim lifecycle admission.
    pub fn for_points(source_count: usize, config: &TrainConfig) -> Result<Self, DomainError> {
        let seed = SeedLayout::for_points(source_count, config)?;
        Ok(Self {
            seed,
            ply_append: None,
        })
    }

    pub fn for_prepared(
        prepared: &PreparedDataset,
        config: &TrainConfig,
    ) -> Result<Self, DomainError> {
        crate::native_production_init::admit_native_ply_config(config)?;
        match (config.init_ply.is_empty(), prepared.init_ply()) {
            (true, None) => Self::for_points(prepared.dataset().points.num(), config),
            (false, Some(ply)) => {
                let (seed, ply_append) =
                    SeedLayout::for_ply(ply.means.len(), prepared.dataset().points.num(), config)?;
                Ok(Self { seed, ply_append })
            }
            _ => Err(error(
                "init_ply",
                "prepared PLY does not match the effective config",
            )),
        }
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

pub(crate) type RefinementGeometry<'model> = (
    &'model mut [Vector3<f32>],
    &'model mut [Vector3<f32>],
    &'model [[f32; 4]],
    &'model [f32],
);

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
        Self::try_from_layout_seed(layout, seed, max_retained_bytes, cancel)
    }

    pub(crate) fn initialize_from_ply(
        ply: &NativeSplatPly,
        points: &ColmapPoints3D,
        layout: ReferenceModelLayout,
        config: &TrainConfig,
        max_host_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        if layout.initialization_peak_bytes() > max_host_bytes {
            return Err(DomainError::try_new(
                ErrorCode::AllocationFailed,
                "PLY model payload exceeds initialization budget",
            )
            .expect("message")
            .with_context(ContextKey::Field, "init_ply")
            .expect("field"));
        }
        let scale = config.relative_scale.unwrap_or(1.0);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(error(
                "relative_scale",
                "PLY scale must be finite and positive",
            ));
        }
        let log_scale = scale.max(1e-12).ln();
        let color_transform = PointToSplatTransform::from_config(config)?;
        let ply_count = layout.count() - layout.ply_append.map_or(0, |append| append.count);
        let selected = pick_ply_rows(&ply.opacities_logit, ply_count, cancel)?;
        let mut seed = SeedInitialization::zeroed(layout.seed, cancel)?;
        let source_stride = ply.basis.row_floats();
        let output_stride = layout.basis().row_floats();
        let copied = source_stride.min(output_stride);
        let sh0 = SH_C0 as f32;
        for row in 0..ply_count {
            if row.is_multiple_of(1024) {
                cancel.check()?;
            }
            let source = selected.get(row).copied().unwrap_or(row);
            seed.means[row] = scale * Vector3::from(ply.means[source]);
            seed.scales_log[row] = Vector3::from(ply.scales_log[source]).add_scalar(log_scale);
            let quat = Vector4::from(ply.quats_wxyz[source]);
            seed.quats_wxyz[row] = (quat / quat.norm().max(1e-12)).into();
            seed.opacities_logit[row] = ply.opacities_logit[source];
            let rgb = Vector3::from(ply.features_dc[source]).map(|value| value.mul_add(sh0, 0.5));
            seed.features_dc[row] = color_transform.apply(rgb)?.add_scalar(-0.5) / sh0;
            seed.features_sh[row * output_stride..row * output_stride + copied].copy_from_slice(
                &ply.features_sh[source * source_stride..source * source_stride + copied],
            );
        }
        drop(selected);
        if let Some(append) = layout.ply_append {
            let tail = initialize_seed_points_with_layout(
                points,
                config,
                append,
                max_host_bytes - layout.storage_payload_bytes(),
                cancel,
            )?;
            for (index, row) in (ply_count..layout.count()).enumerate() {
                if index.is_multiple_of(1024) {
                    cancel.check()?;
                }
                seed.means[row] = tail.means[index];
                seed.quats_wxyz[row] = tail.quats_wxyz[index];
                seed.scales_log[row] = tail.scales_log[index];
                seed.opacities_logit[row] = tail.opacities_logit[index];
                seed.features_dc[row] = tail.features_dc[index];
                seed.features_sh[row * output_stride..(row + 1) * output_stride].copy_from_slice(
                    &tail.features_sh[index * output_stride..(index + 1) * output_stride],
                );
            }
            seed.rng_draws = tail.rng_draws;
        }
        Self::try_from_layout_seed(layout, seed, max_host_bytes, cancel)
    }

    fn try_from_layout_seed(
        layout: ReferenceModelLayout,
        seed: SeedInitialization,
        max_retained_bytes: u64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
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

    pub(crate) fn has_host_rows(&self) -> bool {
        !self.tensors.means.is_empty()
    }

    pub(crate) fn discard_host_rows(&mut self) {
        self.tensors.means = Vec::new();
        self.tensors.quats_wxyz = Vec::new();
        self.tensors.scales_log = Vec::new();
        self.tensors.opacities_logit = Vec::new();
        self.tensors.features_dc = Vec::new();
        self.tensors.features_sh = Vec::new();
        self.retained_host_bytes = 0;
    }

    pub(crate) fn allocate_host_rows(
        &self,
        cancel: &CancelToken,
    ) -> Result<SeedInitialization, DomainError> {
        let mut tensors = SeedInitialization::zeroed(self.tensors.layout, cancel)?;
        tensors.rng_draws = self.tensors.rng_draws;
        Ok(tensors)
    }

    pub(crate) fn install_host_rows(&mut self, tensors: SeedInitialization) {
        self.tensors = tensors;
        self.retained_host_bytes = self.layout.storage_payload_bytes();
    }

    /// Mutable higher-SH row storage for level-1 packed hydrate/encode.
    pub(crate) fn features_sh_mut(&mut self) -> &mut [f32] {
        &mut self.tensors.features_sh
    }

    pub(crate) fn stage_refinement(&self, cancel: &CancelToken) -> Result<Self, DomainError> {
        use crate::native_owner_refinement::copy_rows;
        Ok(Self {
            layout: self.layout,
            tensors: SeedInitialization {
                means: copy_rows(&self.tensors.means, cancel)?,
                quats_wxyz: copy_rows(&self.tensors.quats_wxyz, cancel)?,
                scales_log: copy_rows(&self.tensors.scales_log, cancel)?,
                opacities_logit: copy_rows(&self.tensors.opacities_logit, cancel)?,
                features_dc: copy_rows(&self.tensors.features_dc, cancel)?,
                features_sh: copy_rows(&self.tensors.features_sh, cancel)?,
                layout: self.tensors.layout,
                rng_draws: self.tensors.rng_draws,
            },
            retained_host_bytes: self.retained_host_bytes,
        })
    }

    pub(crate) fn finish_growth(&mut self, count: usize) {
        debug_assert!((self.layout.count()..=self.layout.capacity()).contains(&count));
        self.layout.seed.count = count;
    }

    pub(crate) fn refinement_geometry(&mut self) -> RefinementGeometry<'_> {
        (
            &mut self.tensors.means,
            &mut self.tensors.scales_log,
            &self.tensors.quats_wxyz,
            &self.tensors.opacities_logit,
        )
    }

    /// Apply the parameter half of pinned long-axis split relocation. The
    /// caller must stage optimizer state separately and publish both owners at
    /// one transaction boundary.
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
        let mut seen = crate::native_owner_refinement::zero_rows(cap, false)?;
        for (i, (&src, &dst)) in donors.iter().zip(destinations).enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            let (src, dst) = (src as usize, dst as usize);
            if src >= n || dst >= cap || src == dst || seen[src] || seen[dst] {
                return Err(error("split", "split row indices"));
            }
            seen[src] = true;
            seen[dst] = true;
        }
        for (&src, &dst) in donors.iter().zip(destinations) {
            let (src, dst) = (src as usize, dst as usize);
            let scale = self.tensors.scales_log[src];
            let max_scale = scale.x.max(scale.y).max(scale.z);
            let d = 0.5 * max_scale.exp();
            let (kl, ks) = (0.5_f32.ln(), 0.85_f32.ln());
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
            let new_opacity = opacity_k.ln()
                - if opacity < -80.0 {
                    -opacity
                } else {
                    (1.0 + (-opacity).exp() - opacity_k).ln()
                };
            if !(mean - delta)
                .iter()
                .chain((mean + delta).iter())
                .all(|v| v.is_finite())
                || !new_opacity.is_finite()
            {
                return Err(error("split", "split produced nonfinite geometry"));
            }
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
    pub(crate) fn commit_native_rows(
        &mut self,
        packed: &[u8],
        d: usize,
        words: usize,
        rows: usize,
    ) {
        use crate::native_update::get_f32;
        self.commit_native_values(d, rows, |row, column| {
            get_f32(packed, 4 * (row * words + column))
        });
    }

    pub(crate) fn commit_native_values(
        &mut self,
        dimension: usize,
        rows: usize,
        get: impl Fn(usize, usize) -> f32,
    ) {
        let stride = dimension - 14;
        for i in 0..rows {
            for j in 0..3 {
                self.tensors.means[i][j] = get(i, j);
                self.tensors.scales_log[i][j] = get(i, 7 + j);
                self.tensors.features_dc[i][j] = get(i, 11 + j);
            }
            for (j, value) in self.tensors.quats_wxyz[i].iter_mut().enumerate() {
                *value = get(i, 3 + j);
            }
            self.tensors.opacities_logit[i] = get(i, 10);
            for j in 0..stride {
                self.tensors.features_sh[i * stride + j] = get(i, 14 + j);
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
        for &opacity in t.opacities_logit {
            assert!((opacity - (1.0_f32 / 3.0).ln()).abs() < 1e-6);
        }
    }
}
