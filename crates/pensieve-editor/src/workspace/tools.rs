use super::*;
use crate::{
    BoxSelectQuery, ColorSelectQuery, ColorSpace, OpacitySelectQuery, Operation, OutlierQuery,
    SelectionSet, ShEvaluation, SphereSelectQuery,
};
use pensieve_application::picking::{LockedInstance, pick};
use pensieve_scene::{
    InstanceState,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::{
    click::PixelViewport,
    picking::{PickQuery, PickingMode},
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub size: [u32; 2],
    pub pinhole: [f64; 4],
    pub rotation_wxyz: [f64; 4],
    pub translation: [f64; 3],
    pub clip: [f64; 2],
}
impl View {
    pub fn camera(self) -> Result<Camera, Error> {
        if self.size.iter().any(|&n| n == 0 || n > 8192)
            || self
                .pinhole
                .iter()
                .chain(&self.translation)
                .chain(&self.clip)
                .chain(&self.rotation_wxyz)
                .any(|v| !v.is_finite() || v.abs() > 1e10)
        {
            return Err("invalid viewport or camera".into());
        }
        Ok(Camera {
            intrinsics: Intrinsics::from_colmap(self.size.into(), "PINHOLE", &self.pinhole)?,
            pose: Pose::from_colmap(self.rotation_wxyz, self.translation.into())?,
            clip: ClipPlanes::new(self.clip[0], self.clip[1])?,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Mode {
    VisibleFrontmost,
    DepthFiltered,
    AllProjected,
}
impl From<Mode> for PickingMode {
    fn from(m: Mode) -> Self {
        match m {
            Mode::VisibleFrontmost => Self::VisibleFrontmost,
            Mode::DepthFiltered => Self::DepthFiltered,
            Mode::AllProjected => Self::AllProjected,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SelectionOp {
    Replace,
    Add,
    Subtract,
    Intersect,
    Toggle,
}
impl From<SelectionOp> for Operation {
    fn from(op: SelectionOp) -> Self {
        match op {
            SelectionOp::Replace => Self::Replace,
            SelectionOp::Add => Self::Union,
            SelectionOp::Subtract => Self::Subtract,
            SelectionOp::Intersect => Self::Intersect,
            SelectionOp::Toggle => Self::Toggle,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Tool {
    Click {
        pixel: [f32; 2],
        mode: Mode,
    },
    Rectangle {
        first: [f32; 2],
        second: [f32; 2],
        mode: Mode,
    },
    Lasso {
        path: Vec<[f32; 2]>,
        mode: Mode,
    },
    Brush {
        path: Vec<[f32; 2]>,
        radius: f32,
        mode: Mode,
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Box {
        a: [f32; 3],
        b: [f32; 3],
    },
    Color {
        rgb: [f32; 3],
        threshold: f32,
    },
    Opacity {
        min: f32,
        max: f32,
    },
    Outlier(OutlierQuery),
}
impl Tool {
    pub(super) fn apply(
        self,
        op: SelectionOp,
        view: View,
        gpu: &Gpu,
        brush: &BrushViewer,
        active: LockedInstance<'_>,
        mut selection: SelectionSet,
    ) -> Result<SelectionSet, Error> {
        let camera = view.camera()?;
        let viewport = PixelViewport {
            min: [0.; 2],
            max: view.size.map(|n| n as f32),
            size: view.size,
            pixels_per_point: 1.,
        };
        let op = op.into();
        let scene = active.evaluated().ok_or("missing evaluated snapshot")?;
        match self {
            Self::Click { pixel, mode } => {
                let pixel = viewport.pixel(pixel).ok_or("click outside viewport")?;
                let query = (1..=64)
                    .rev()
                    .find_map(|slots| PickQuery::new(camera, pixel, [1, 1], slots))
                    .ok_or("invalid click")?;
                let sources = [active];
                let hits = pick(brush, gpu, query, &sources)?;
                selection.apply_picks(gpu, &sources, query, hits, mode.into(), op)?;
            }
            Self::Rectangle {
                first,
                second,
                mode,
            } => {
                let rect = viewport
                    .rectangle(first, second)
                    .ok_or("invalid rectangle")?;
                let points = brush.pick_rectangle_evaluated(
                    gpu,
                    camera,
                    rect,
                    active.input(),
                    Some(scene),
                    mode.into(),
                )?;
                selection.apply(gpu, &active, op, &points)?;
            }
            Self::Lasso { path, mode } => {
                let polygon = viewport.polygon(&path).ok_or("invalid polygon")?;
                let points = brush.pick_lasso_evaluated(
                    gpu,
                    camera,
                    &polygon,
                    active.input(),
                    scene,
                    mode.into(),
                )?;
                selection.apply(gpu, &active, op, &points)?;
            }
            Self::Brush { path, radius, mode } => {
                let stroke = viewport.brush(&path, radius).ok_or("invalid stroke")?;
                let points = brush.pick_brush(
                    gpu,
                    camera,
                    &stroke,
                    active.input(),
                    Some(scene),
                    mode.into(),
                )?;
                selection.apply(gpu, &active, op, &points)?;
            }
            Self::Sphere { center, radius } => {
                selection.apply_sphere_select(
                    gpu,
                    &active,
                    InstanceState::default(),
                    SphereSelectQuery { center, radius },
                    op,
                )?;
            }
            Self::Box { a, b } => {
                selection.apply_box_select(
                    gpu,
                    &active,
                    InstanceState::default(),
                    BoxSelectQuery {
                        corner_a: a,
                        corner_b: b,
                    },
                    op,
                )?;
            }
            Self::Color { rgb, threshold } => {
                let degree = match scene.parameters().sh_count() {
                    1 => ShEvaluation::Degree0,
                    4 => ShEvaluation::Degree1,
                    9 => ShEvaluation::Degree2,
                    _ => ShEvaluation::Degree3,
                };
                selection.apply_color_select(
                    gpu,
                    &active,
                    ColorSelectQuery::new(
                        rgb,
                        threshold,
                        ColorSpace::LinearRgb,
                        degree,
                        camera.pose.center().as_vec3().to_array(),
                    ),
                    op,
                )?;
            }
            Self::Opacity { min, max } => {
                selection.apply_opacity_select(
                    gpu,
                    &active,
                    OpacitySelectQuery::new(min, max),
                    op,
                )?;
            }
            Self::Outlier(query) => {
                selection.apply_outlier_select(gpu, &active, query, op)?;
            }
        }
        Ok(selection)
    }
}
