use nalgebra::Vector3;

/// Borrowed native storage, including zero-filled inactive rows. WXYZ remains
/// raw f32: creating this view never normalizes via a f64 UnitQuaternion.
/// `features_sh` is row-major with the caller's stored `ColorBasis::row_floats()` scalars/row.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceModelTensors<'a> {
    pub means: &'a [Vector3<f32>],
    pub quats_wxyz: &'a [[f32; 4]],
    pub scales_log: &'a [Vector3<f32>],
    pub opacities_logit: &'a [f32],
    pub features_dc: &'a [Vector3<f32>],
    pub features_sh: &'a [f32],
}
