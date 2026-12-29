use glam::{Mat4, Quat, Vec3, Vec4};

/// A finite local matrix. Column vectors are scaled, rotated, then translated.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalTransform(Mat4);

// Construction rejects NaNs and the matrix cannot be mutated through the wrapper.
impl Eq for LocalTransform {}

impl LocalTransform {
    /// Quaternion components are x, y, z, w. Reject degenerate rotations and overflow.
    pub fn from_trs(position: [f32; 3], rotation: [f32; 4], scale: [f32; 3]) -> Option<Self> {
        let rotation = Quat::from_vec4(Vec4::from_array(rotation).try_normalize()?);
        if !rotation.is_normalized() {
            return None;
        }
        let matrix = Mat4::from_scale_rotation_translation(
            Vec3::from_array(scale),
            rotation,
            Vec3::from_array(position),
        );
        matrix.is_finite().then_some(Self(matrix))
    }

    pub fn with_position(mut self, position: [f32; 3]) -> Option<Self> {
        self.0.w_axis = Vec3::from_array(position).extend(1.);
        self.0.is_finite().then_some(self)
    }

    pub fn matrix(self) -> Mat4 {
        self.0
    }
}

/// Per-node overrides. The tint and opacity multiply the asset's appearance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstanceState {
    pub local: LocalTransform,
    pub visible: bool,
    pub tint: [u8; 3],
    pub opacity: u8,
}

impl Default for InstanceState {
    fn default() -> Self {
        Self {
            local: LocalTransform::default(),
            visible: true,
            tint: [255; 3],
            opacity: 255,
        }
    }
}
