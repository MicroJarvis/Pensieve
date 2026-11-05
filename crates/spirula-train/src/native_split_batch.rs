//! Staged split-batch adjoints. No model, moments or counters mutate here.
//! The pinned engine adds unscaled per-view data gradients, takes maximum
//! radii and applies `1/B` only in the single final optimizer launch.
use spirula_core::{CancelToken, DomainError, ErrorCode};
use spirula_render::NativeModelGradients;

#[derive(Debug)]
pub struct NativeSplitBatchGradients {
    gradients: NativeModelGradients,
    radii: Vec<f32>,
    views: u32,
    loss_sum: f32,
}

fn invalid(message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::InvalidArgument, message).expect("batch error")
}

/// Actual owned payload, including capacity padding and inactive SH cells.
pub fn native_gradient_bytes(g: &NativeModelGradients) -> u64 {
    ((g.means.capacity() * 3
        + g.quats_wxyz.capacity() * 4
        + g.scales_log.capacity() * 3
        + g.opacities_logit.capacity()
        + g.features_dc.capacity() * 3
        + g.features_sh.capacity())
        * 4) as u64
}

impl NativeSplitBatchGradients {
    pub fn from_frame(
        gradients: NativeModelGradients,
        radii: Vec<f32>,
        loss: f64,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        validate(&gradients, &radii, loss, cancel)?;
        Ok(Self {
            gradients,
            radii,
            views: 1,
            loss_sum: loss as f32,
        })
    }

    /// Failure may discard/mutate this speculative accumulator, but never
    /// publishes model state. Callers discard the whole batch on error.
    pub fn accumulate(
        &mut self,
        gradients: NativeModelGradients,
        radii: Vec<f32>,
        loss: f64,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        validate(&gradients, &radii, loss, cancel)?;
        if self.gradients.model_identity() != gradients.model_identity()
            || self.gradients.means.len() != gradients.means.len()
            || self.gradients.features_sh.len() != gradients.features_sh.len()
            || self.radii.len() != radii.len()
        {
            return Err(invalid(
                "split-batch views must bind the same model and full-capacity shape",
            ));
        }
        let views = self
            .views
            .checked_add(1)
            .ok_or_else(|| invalid("batch count overflow"))?;
        let a = &mut self.gradients;
        let b = gradients;
        for (i, &radius) in radii.iter().enumerate() {
            if i.is_multiple_of(256) {
                cancel.check()?;
            }
            a.means[i] += b.means[i];
            for j in 0..4 {
                a.quats_wxyz[i][j] += b.quats_wxyz[i][j];
            }
            a.scales_log[i] += b.scales_log[i];
            a.opacities_logit[i] += b.opacities_logit[i];
            a.features_dc[i] += b.features_dc[i];
            self.radii[i] = self.radii[i].max(radius);
        }
        for (i, (a, b)) in a.features_sh.iter_mut().zip(b.features_sh).enumerate() {
            if i.is_multiple_of(1024) {
                cancel.check()?;
            }
            *a += b;
        }
        self.loss_sum += loss as f32;
        validate(
            &self.gradients,
            &self.radii,
            f64::from(self.loss_sum),
            cancel,
        )?;
        self.views = views;
        Ok(())
    }
    pub fn gradients(&self) -> &NativeModelGradients {
        &self.gradients
    }
    pub fn radii(&self) -> &[f32] {
        &self.radii
    }
    pub fn view_count(&self) -> u32 {
        self.views
    }
    pub fn grad_scale(&self) -> f32 {
        1.0 / self.views as f32
    }
    pub fn mean_loss(&self) -> f64 {
        f64::from(self.loss_sum / self.views as f32)
    }
    pub fn retained_host_bytes(&self) -> u64 {
        native_gradient_bytes(&self.gradients) + (self.radii.capacity() * 4) as u64
    }
    pub fn into_parts(self) -> (NativeModelGradients, Vec<f32>) {
        (self.gradients, self.radii)
    }
}

fn validate(
    g: &NativeModelGradients,
    radii: &[f32],
    loss: f64,
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    cancel.check()?;
    let n = g.means.len();
    if n == 0
        || g.quats_wxyz.len() != n
        || g.scales_log.len() != n
        || g.opacities_logit.len() != n
        || g.features_dc.len() != n
        || !g.features_sh.len().is_multiple_of(n)
        || radii.len() != n
        || !loss.is_finite()
        || !(loss as f32).is_finite()
    {
        return Err(invalid("split-batch adjoint shape/loss is invalid"));
    }
    for (i, &radius) in radii.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        if !radius.is_finite()
            || !(0.0..=1.0).contains(&radius)
            || g.means[i]
                .iter()
                .chain(&g.quats_wxyz[i])
                .chain(g.scales_log[i].iter())
                .chain(std::iter::once(&g.opacities_logit[i]))
                .chain(g.features_dc[i].iter())
                .any(|x| !x.is_finite())
        {
            return Err(invalid(
                "split-batch adjoints/radii must be finite and radii nonnegative",
            ));
        }
    }
    for chunk in g.features_sh.chunks(1024) {
        cancel.check()?;
        if chunk.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite batch SH gradient"));
        }
    }
    cancel.check()
}
