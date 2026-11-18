//! Fit reconstruction camera size/intrinsics to a probed on-disk image size.
//!
//! Contract (native RGB path, no resampling):
//! - When probed size equals reconstruction metadata, this is a no-op.
//! - When probed width and height are both ≤ metadata, adopt the probed size
//!   and scale fx/cx by width ratio and fy/cy by height ratio (and source
//!   params via [`source_rescale`]).
//! - When either probed axis is larger than metadata, return
//!   [`ErrorCode::UnimplementedOption`]: C++ would clamp then resize decoded
//!   pixels, but the native bounded RGB loader rejects reserved/decoded
//!   mismatches and this slice does not add resampling.
//!
//! Does not rewrite image bytes. Divisor/downscale modes are intentionally
//! absent until a loader that resizes pixels exists.

use spirula_core::{ContextKey, DomainError, ErrorCode, source_rescale};

use crate::colmap::types::RedistortSource;

/// Mutable camera size + pinhole intrinsics for one fit call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraResolutionState {
    pub width: f64,
    pub height: f64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

/// Scale `state` to an already-probed image size.
pub fn fit_camera_to_probed_size(
    state: &mut CameraResolutionState,
    probed_width: u32,
    probed_height: u32,
    source: Option<&mut RedistortSource>,
) -> Result<(), DomainError> {
    if !(state.width > 0.0 && state.height > 0.0) {
        return Ok(());
    }
    if probed_width == 0 || probed_height == 0 {
        return Err(DomainError::try_new(
            ErrorCode::ValueOutOfRange,
            format!("probed image size must be positive, got {probed_width}x{probed_height}"),
        )
        .expect("message")
        .with_context(ContextKey::Field, "image_size")
        .expect("field"));
    }
    let probed_w = f64::from(probed_width);
    let probed_h = f64::from(probed_height);
    if probed_w > state.width || probed_h > state.height {
        return Err(DomainError::try_new(
            ErrorCode::UnimplementedOption,
            format!(
                "image {probed_width}x{probed_height} exceeds reconstruction camera {}x{}; native RGB path does not resize pixels to metadata",
                state.width as u32, state.height as u32
            ),
        )
        .expect("message")
        .with_context(ContextKey::Field, "image_size")
        .expect("field"));
    }
    if probed_w == state.width && probed_h == state.height {
        return Ok(());
    }
    let scale_x = probed_w / state.width;
    let scale_y = probed_h / state.height;
    state.fx *= scale_x;
    state.cx *= scale_x;
    state.fy *= scale_y;
    state.cy *= scale_y;
    if let Some(src) = source
        && src.source_model >= 0
    {
        source_rescale(src.source_model, &mut src.params, scale_x, scale_y);
    }
    state.width = probed_w;
    state.height = probed_h;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_metadata_scales_axes_independently() {
        let mut state = CameraResolutionState {
            width: 128.0,
            height: 100.0,
            fx: 200.0,
            fy: 180.0,
            cx: 64.0,
            cy: 50.0,
        };
        let mut src = RedistortSource {
            source_model: 1,
            params: {
                let mut params = [0.0f32; 16];
                params[0] = 200.0;
                params[1] = 180.0;
                params[2] = 64.0;
                params[3] = 50.0;
                params
            },
            fit_max_px: 0.1,
        };
        fit_camera_to_probed_size(&mut state, 64, 48, Some(&mut src)).unwrap();
        assert_eq!((state.width, state.height), (64.0, 48.0));
        assert!((state.fx - 100.0).abs() < 1e-6);
        assert!((state.fy - 86.4).abs() < 1e-6);
        assert!((state.cx - 32.0).abs() < 1e-6);
        assert!((state.cy - 24.0).abs() < 1e-6);
        assert!((src.params[0] - 100.0).abs() < 1e-5);
        assert!((src.params[1] - 86.4).abs() < 1e-5);
    }

    #[test]
    fn matching_size_is_noop() {
        let mut state = CameraResolutionState {
            width: 64.0,
            height: 48.0,
            fx: 100.0,
            fy: 100.0,
            cx: 32.0,
            cy: 24.0,
        };
        fit_camera_to_probed_size(&mut state, 64, 48, None).unwrap();
        assert_eq!(
            state,
            CameraResolutionState {
                width: 64.0,
                height: 48.0,
                fx: 100.0,
                fy: 100.0,
                cx: 32.0,
                cy: 24.0,
            }
        );
    }

    #[test]
    fn larger_image_than_metadata_is_rejected() {
        let mut state = CameraResolutionState {
            width: 64.0,
            height: 48.0,
            fx: 100.0,
            fy: 100.0,
            cx: 32.0,
            cy: 24.0,
        };
        let err = fit_camera_to_probed_size(&mut state, 128, 48, None).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
    }
}
