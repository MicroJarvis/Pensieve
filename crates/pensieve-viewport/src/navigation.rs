//! Scene-relative orbit rig. The pivot and eye separation are measured in
//! model radii, so input never needs to wait for an asset or query the GPU.
use crate::OrthographicProjection;
use glam::{DQuat, DVec2, DVec3, UVec2};
use pensieve_scene::camera::{Camera, CameraError, ClipPlanes, Distortion, Intrinsics, Pose};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Navigation {
    yaw: f64,
    pitch: f64,
    pivot: DVec3,
    distance: f64,
}

// All fields are private and only finite values are stored.
impl Eq for Navigation {}

impl Default for Navigation {
    fn default() -> Self {
        Self {
            yaw: 0.,
            pitch: 0.,
            pivot: DVec3::ZERO,
            distance: 4.,
        }
    }
}

impl Navigation {
    /// The physical orbit distance guard shared by every zoom input path.
    pub const MIN_DISTANCE: f64 = 0.05;
    pub const MAX_DISTANCE: f64 = 500.;
    pub const DEFAULT_FOV_Y: f64 = std::f64::consts::FRAC_PI_4;

    fn orientation(self) -> DQuat {
        DQuat::from_rotation_y(self.yaw) * DQuat::from_rotation_x(self.pitch)
    }

    /// Set a standard view direction in world-space yaw and pitch radians.
    pub fn set_angles(&mut self, yaw: f64, pitch: f64) {
        if yaw.is_finite() && pitch.is_finite() {
            self.yaw = yaw % std::f64::consts::TAU;
            self.pitch = pitch.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        }
    }

    /// Radians about world Y, then local X. No look-at cross product at a pole.
    pub fn orbit(&mut self, yaw: f64, pitch: f64) {
        use std::f64::consts::{FRAC_PI_2, TAU};
        if yaw.is_finite() && pitch.is_finite() {
            self.yaw = (self.yaw + yaw) % TAU;
            self.pitch = (self.pitch + pitch).clamp(-FRAC_PI_2, FRAC_PI_2);
        }
    }

    /// Drag the image by fractions of the short side at the pivot depth.
    pub fn pan(&mut self, x: f64, y: f64) {
        self.translate(-DVec3::new(x, y, 0.) * self.distance);
    }

    /// Translate eye and pivot together in local axes, one eye distance/s.
    pub fn fly(&mut self, right: f64, forward: f64, seconds: f64) {
        if let Some(dir) = DVec3::new(right, 0., forward).try_normalize() {
            self.translate(dir * self.distance * seconds);
        }
    }

    fn translate(&mut self, delta: DVec3) {
        let next = self.pivot + self.orientation() * delta;
        if next.is_finite() && next.abs().max_element() <= 1e6 {
            self.pivot = next;
        }
    }

    /// Positive stops halve the distance. Bound it before building the pose.
    pub fn zoom(&mut self, stops: f64) {
        if stops.is_finite() {
            self.distance =
                (self.distance * (-stops).exp2()).clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
        }
    }

    /// Fit the current model without changing the viewing direction.
    pub fn focus(&mut self) {
        self.pivot = DVec3::ZERO;
        self.distance = Self::default().distance;
    }

    /// Focus a world-space extent while preserving the current viewing
    /// direction. Degenerate and non-finite extents use a 0.5 m safety radius
    /// and all physical distances share the navigation clamp.
    pub fn focus_bounds(&mut self, bounds: Option<(DVec3, DVec3)>) {
        let (min, max) = bounds.unwrap_or((DVec3::ZERO, DVec3::ZERO));
        let center = (min + max) * 0.5;
        let extent = (max - min).abs().max_element();
        let radius = if center.is_finite() && extent.is_finite() && extent > 0.0 {
            (extent * 0.5).max(0.5)
        } else {
            0.5
        };
        if center.is_finite() {
            self.pivot = center;
        } else {
            self.pivot = DVec3::ZERO;
        }
        self.distance =
            (radius * Self::default().distance).clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
    }

    /// Return a target camera for a world-space extent without mutating self.
    pub fn focused(self, bounds: Option<(DVec3, DVec3)>) -> Self {
        let mut target = self;
        target.focus_bounds(bounds);
        target
    }

    /// Compute a finite world-space AABB from point positions. This keeps the
    /// scene-boundary calculation available to UI owners without adding a UI
    /// dependency to the viewport crate.
    pub fn bounds_from_points(
        points: impl IntoIterator<Item = [f64; 3]>,
    ) -> Option<([f64; 3], [f64; 3])> {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        let mut any = false;
        for point in points {
            let point = DVec3::from_array(point);
            if point.is_finite() {
                min = min.min(point);
                max = max.max(point);
                any = true;
            }
        }
        any.then_some((min.to_array(), max.to_array()))
    }

    pub fn focused_arrays(self, bounds: Option<([f64; 3], [f64; 3])>) -> Self {
        bounds.map_or_else(
            || self.focused(None),
            |(min, max)| self.focused(Some((DVec3::from_array(min), DVec3::from_array(max)))),
        )
    }

    pub fn focus_bounds_arrays(&mut self, bounds: Option<([f64; 3], [f64; 3])>) {
        *self = self.focused_arrays(bounds);
    }

    /// Smoothly interpolate camera state. Yaw follows the shortest arc and
    /// all interpolated values remain finite.
    pub fn lerp(self, target: Self, amount: f64) -> Self {
        let t = amount.clamp(0.0, 1.0);
        let t = t * t * (3.0 - 2.0 * t);
        let mut yaw = target.yaw - self.yaw;
        use std::f64::consts::PI;
        if yaw > PI {
            yaw -= std::f64::consts::TAU;
        } else if yaw < -PI {
            yaw += std::f64::consts::TAU;
        }
        Self {
            yaw: (self.yaw + yaw * t) % std::f64::consts::TAU,
            pitch: self.pitch + (target.pitch - self.pitch) * t,
            pivot: self.pivot.lerp(target.pivot, t),
            distance: self.distance + (target.distance - self.distance) * t,
        }
    }

    /// Apply the orbit/pivot/distance delta between two navigation samples.
    /// This lets a smooth transition hand control back to a gesture without a
    /// visible jump.
    pub fn apply_delta(self, baseline: Self, updated: Self) -> Self {
        let mut result = self;
        let mut yaw = updated.yaw - baseline.yaw;
        use std::f64::consts::PI;
        if yaw > PI {
            yaw -= std::f64::consts::TAU;
        } else if yaw < -PI {
            yaw += std::f64::consts::TAU;
        }
        result.yaw = (result.yaw + yaw) % std::f64::consts::TAU;
        result.pitch = (result.pitch + updated.pitch - baseline.pitch).clamp(-PI * 0.5, PI * 0.5);
        result.pivot += updated.pivot - baseline.pivot;
        result.distance = (result.distance + updated.distance - baseline.distance)
            .clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
        result
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Physical pinhole calibration and #113 world-to-camera pose. An empty
    /// scene or a single position uses a unit radius.
    pub fn camera(
        self,
        size: [u32; 2],
        bounds: Option<(DVec3, DVec3)>,
    ) -> Result<Camera, CameraError> {
        let size = UVec2::from(size);
        let (min, max) = bounds.unwrap_or_default();
        let center = (min + max) * 0.5;
        let radius = (max - min).max_element() * 0.5;
        let radius = if radius == 0. { 1. } else { radius };
        let rotation = self.orientation().conjugate();
        let pivot = center + self.pivot * radius;
        let distance = self.distance * radius;
        Ok(Camera {
            pose: Pose::new(rotation, DVec3::Z * distance - rotation * pivot)?,
            intrinsics: Intrinsics::new(
                size,
                DVec2::splat(size.min_element() as f64),
                size.as_dvec2() * 0.5,
                Distortion::None,
            )?,
            clip: ClipPlanes::new(
                distance * 0.25,
                distance + (4. + self.pivot.length()) * radius,
            )?,
        })
    }

    /// The physical eye-to-focus distance for the current navigation and
    /// bounds. This is the distance used when converting to orthographic.
    pub fn focus_distance(self, bounds: Option<(DVec3, DVec3)>) -> f64 {
        let (min, max) = bounds.unwrap_or_default();
        let radius = (max - min).max_element() * 0.5;
        let radius = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            1.0
        };
        (self.distance * radius).clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE)
    }

    /// Convert the current perspective fit to an orthographic half-height.
    pub fn ortho_half_height(self, size: [u32; 2], bounds: Option<(DVec3, DVec3)>) -> f64 {
        let height = f64::from(size[1].max(1));
        let focal = f64::from(size[0].min(size[1]).max(1));
        let fov_y = 2.0 * (height / (2.0 * focal)).atan();
        let fov_y = if fov_y.is_finite() && fov_y > 0.0 && fov_y < std::f64::consts::PI {
            fov_y
        } else {
            Self::DEFAULT_FOV_Y
        };
        OrthographicProjection::half_height_for(self.focus_distance(bounds), fov_y)
    }

    /// World axes projected into screen coordinates for the UI overlay.
    pub fn axes(self) -> [[f32; 2]; 3] {
        [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| {
            (self.orientation().conjugate() * axis)
                .truncate()
                .as_vec2()
                .to_array()
        })
    }

    /// Camera-space directions for the six navigation-axis endpoints. The
    /// order is +X, -X, +Y, -Y, +Z, -Z and is stable for hit testing.
    pub fn axis_endpoints(self) -> [[f32; 3]; 6] {
        [
            DVec3::X,
            -DVec3::X,
            DVec3::Y,
            -DVec3::Y,
            DVec3::Z,
            -DVec3::Z,
        ]
        .map(|axis| (self.orientation().conjugate() * axis).as_vec3().to_array())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DMat4, DVec4};

    #[test]
    fn navigation_empty_and_extreme_distance_recover() {
        for bounds in [
            None,
            Some((DVec3::ONE, DVec3::ONE)),
            Some((-DVec3::ONE, DVec3::ONE)),
        ] {
            let mut view = Navigation::default();
            let size = [640, 480];
            let home = view.camera(size, bounds).unwrap();
            for stops in [1e6, 1e6, -1e6, 1e6] {
                view.zoom(stops);
                view.orbit(1.3, stops);
                view.pan(0.25, -0.125);
                view.fly(1., 1., 0.01);
                let camera = view.camera(size, bounds).unwrap();
                let matrix = DMat4::from(camera.pose.world_to_camera());
                let inverse = DMat4::from(camera.pose.camera_to_world());
                assert!(matrix.is_finite() && inverse.is_finite());
                assert!((matrix.determinant() - 1.).abs() < 1e-12);
                assert!((matrix * inverse).abs_diff_eq(DMat4::IDENTITY, 1e-8));
                let near = camera.clip.near();
                let far = camera.clip.far();
                let z = far / (far - near);
                let k = camera.intrinsics;
                let scale = 2. * k.focal() / k.size().as_dvec2();
                let projection = DMat4::from_cols(
                    DVec4::X * scale.x,
                    -DVec4::Y * scale.y,
                    DVec4::new(0., 0., z, 1.),
                    -DVec4::Z * near * z,
                );
                assert!(projection.is_finite() && projection.inverse().is_finite());
                assert!(projection.determinant().abs() > 1e-8);
                println!(
                    "bounds={bounds:?} near={near} far={far} det={} projection_det={}",
                    matrix.determinant(),
                    projection.determinant()
                );
            }
            let previous = view;
            view.pan(f64::INFINITY, 0.);
            view.orbit(f64::NAN, 1.);
            view.zoom(f64::NAN);
            assert_eq!(view, previous);
            view.focus();
            assert_eq!(view.camera(size, bounds).unwrap().clip, home.clip);
            view.reset();
            assert_eq!(view.camera(size, bounds).unwrap(), home);
        }
    }

    #[test]
    fn orthographic_focus_distance_is_clamped_and_uses_shared_scale_conversion() {
        let view = Navigation::default();
        assert_eq!(
            view.focus_distance(Some((DVec3::ZERO, DVec3::splat(1.0e9)))),
            500.0
        );
        assert_eq!(
            view.focus_distance(Some((DVec3::splat(-1.0e9), DVec3::ZERO))),
            500.0
        );
        let bounds = Some((DVec3::splat(-2.0), DVec3::splat(2.0)));
        let size = [800, 400];
        let fov_y = 2.0 * (400.0_f64 / 800.0).atan();
        let expected = OrthographicProjection::half_height_for(view.focus_distance(bounds), fov_y);
        assert_eq!(view.ortho_half_height(size, bounds), expected);
        assert!(view.ortho_half_height(size, bounds).is_finite());
    }

    #[test]
    fn focus_bounds_uses_center_and_half_meter_degenerate_radius() {
        let mut view = Navigation::default();
        view.focus_bounds(Some((DVec3::splat(3.0), DVec3::splat(3.0))));
        assert_eq!(view.pivot, DVec3::splat(3.0));
        assert_eq!(view.distance, 2.0);
        view.focus_bounds(Some((DVec3::ZERO, DVec3::splat(1.0e9))));
        assert_eq!(view.distance, Navigation::MAX_DISTANCE);
    }
}
