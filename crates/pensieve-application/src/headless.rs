//! One process, one GPU registration. No window, surface or event loop.
use crate::{
    loading::Load,
    viewer::{AssetInfo, Viewer},
};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use pensieve_brush::{BrushPly, BrushViewer};
use pensieve_core::AssetId;
use pensieve_gpu::{Budget, Gpu, Source};
use pensieve_viewport::Navigation;
use std::{path::Path, time::Duration};

type Failure = Box<dyn std::error::Error + Send + Sync>;

pub struct Headless {
    viewer: Viewer,
    brush: BrushViewer,
}

/// Validated physical extent and Studio orbit relative to Home.
pub struct Shot {
    size: [u32; 2],
    navigation: Navigation,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ShotError {
    Size,
    Camera,
}

impl Shot {
    pub fn new(size: [u32; 2], [yaw, pitch, zoom]: [f64; 3]) -> Result<Self, ShotError> {
        if !size.iter().all(|v| (1..=8192).contains(v)) || size[0] * size[1] > 16_777_216 {
            return Err(ShotError::Size);
        }
        if !(-360.0..=360.0).contains(&yaw)
            || !(-90.0..=90.0).contains(&pitch)
            || !(-12.0..=12.0).contains(&zoom)
        {
            return Err(ShotError::Camera);
        }
        let mut navigation = Navigation::default();
        navigation.orbit(yaw.to_radians(), pitch.to_radians());
        navigation.zoom(zoom);
        Ok(Self { size, navigation })
    }
}

impl Headless {
    pub fn open(path: &Path) -> Result<Self, Failure> {
        Self::open_with_budget(path, Budget::default())
    }

    pub fn open_with_budget(path: &Path, budget: Budget) -> Result<Self, Failure> {
        budget.validate()?;
        let backends = if cfg!(target_os = "macos") {
            // MoltenVK can be selected ahead of native Metal by PRIMARY on macOS.
            // Headless rendering shares the native brush path with Studio, so use
            // the same backend deterministically on the supported desktop host.
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::PRIMARY
        };
        let source = pollster::block_on(Source::request(backends))?;
        let gpu = Gpu::register_with_budget(pollster::block_on(source.open())?, budget)?;
        let (brush, _preview) = BrushViewer::attach(&gpu)?;
        let load = if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
        {
            Load::start_sog(
                brush.assets(&gpu),
                AssetId(1),
                path.to_owned(),
                Duration::ZERO,
            )?
        } else {
            Load::start(
                brush.assets(&gpu),
                AssetId(1),
                path.to_owned(),
                BrushPly,
                Duration::ZERO,
            )?
        };
        let mut viewer = Viewer::new(gpu);
        viewer.import(
            load.wait()?,
            path.file_name()
                .ok_or("missing filename")?
                .to_string_lossy()
                .into_owned(),
        )?;
        Ok(Self { viewer, brush })
    }

    pub fn budget(&self) -> Budget {
        self.viewer.gpu().ledger().budget()
    }

    /// Studio selection metadata, plus the AABB of Gaussian centers (XYZ).
    pub fn inspect(&self) -> (AssetInfo<'_>, [[f32; 3]; 2]) {
        let info = self.viewer.selected_asset().expect("imported instance");
        let host = self
            .viewer
            .gpu()
            .asset_store()
            .get(info.version.asset)
            .expect("published asset");
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for row in host.points().parameters().transforms().as_chunks::<10>().0 {
            for axis in 0..3 {
                min[axis] = min[axis].min(row[axis]);
                max[axis] = max[axis].max(row[axis]);
            }
        }
        (info, [min, max])
    }

    /// Commit a complete PNG in the destination directory, never replacing a file.
    pub fn render(&self, shot: &Shot, output: &Path) -> Result<(), Failure> {
        if output
            .extension()
            .is_none_or(|s| !s.eq_ignore_ascii_case("png"))
        {
            return Err("output must have a .png extension".into());
        }
        let parent = output.parent().ok_or("missing output directory")?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        let request = self
            .viewer
            .viewport_request(shot.size)
            .ok_or("missing preview")?
            .with_navigation(shot.navigation);
        let rgb = self.brush.export_rgb(self.viewer.gpu(), request)?;
        PngEncoder::new(tmp.as_file_mut()).write_image(
            &rgb,
            shot.size[0],
            shot.size[1],
            ExtendedColorType::Rgb8,
        )?;
        tmp.as_file().sync_all()?;
        tmp.persist_noclobber(output)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_too_small_before_device_or_file_access() {
        let err = Headless::open_with_budget(Path::new("missing"), Budget::Custom(63))
            .err()
            .unwrap();
        assert_eq!(
            err.downcast_ref(),
            Some(&pensieve_gpu::BudgetError::Startup)
        );
    }

    #[test]
    fn reject_silent_clamps_and_overflow() {
        for size in [[0, 1], [1, u32::MAX], [8192, 8192]] {
            assert!(Shot::new(size, [0.; 3]).is_err());
        }
        for camera in [
            [f64::NAN, 0., 0.],
            [0., 91., 0.],
            [0., 0., f64::INFINITY],
            [0., 0., 13.],
        ] {
            assert!(Shot::new([1, 1], camera).is_err());
        }
        assert!(Shot::new([8192, 2048], [-360., 90., 12.]).is_ok());
    }
}
