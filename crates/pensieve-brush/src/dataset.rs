//! Host-side dataset boundary. This does not attach a device or allow a
//! caller to supply data to the synthetic-only training step.
use crate::{CameraConversionError, RenderCamera};
use pensieve_io::{dataset::View, media::MediaError};
use pensieve_scene::camera::Camera;
#[cfg(feature = "internal-training")]
use {
    brush_dataset::scene::{SceneBatch, view_to_packed_data},
    brush_render::AlphaMode,
};

#[derive(Debug, PartialEq, Eq)]
pub enum BatchError {
    Camera(CameraConversionError),
    Media(MediaError),
}

/// One CPU batch, including any mask in the fourth channel. No tensor or
/// backend handle crosses the adapter boundary.
pub struct DatasetBatch {
    camera: Camera,
    #[cfg(feature = "internal-training")]
    batch: SceneBatch,
    #[cfg(not(feature = "internal-training"))]
    pixels: Vec<u8>,
    #[cfg(not(feature = "internal-training"))]
    masked: bool,
    #[cfg(not(feature = "internal-training"))]
    has_alpha: bool,
}

impl DatasetBatch {
    pub fn load(view: &View) -> Result<Self, BatchError> {
        let camera = view.camera();
        let converted = RenderCamera::try_from(camera).map_err(BatchError::Camera)?;
        let image = view.decode().map_err(BatchError::Media)?;
        let masked = view.masked();
        #[cfg(feature = "internal-training")]
        {
            let alpha_mode = if masked {
                AlphaMode::Masked
            } else {
                AlphaMode::Transparent
            };
            let (img_packed, has_alpha) = view_to_packed_data(image, alpha_mode);
            let batch = SceneBatch {
                img_packed,
                has_alpha,
                alpha_mode,
                camera: converted.raw,
            };
            Ok(Self { camera, batch })
        }
        #[cfg(not(feature = "internal-training"))]
        {
            // Match Brush's packed bytes in the weight-free build. Run the
            // same camera validation in both configurations.
            let _ = converted;
            let has_alpha = image.color().has_alpha();
            let mut rgba = image.into_rgba8();
            if has_alpha && !masked {
                for pixel in rgba.pixels_mut() {
                    let alpha = u16::from(pixel[3]);
                    for c in &mut pixel.0[..3] {
                        *c = ((u16::from(*c) * alpha + 127) / 255) as u8;
                    }
                }
            }
            Ok(Self {
                camera,
                pixels: rgba.into_raw(),
                masked,
                has_alpha,
            })
        }
    }

    pub fn camera(&self) -> Camera {
        self.camera
    }

    pub fn rgba(&self) -> &[u8] {
        #[cfg(feature = "internal-training")]
        return self.batch.img_packed.as_bytes();
        #[cfg(not(feature = "internal-training"))]
        &self.pixels
    }

    pub fn masked(&self) -> bool {
        #[cfg(feature = "internal-training")]
        return self.batch.alpha_mode == AlphaMode::Masked;
        #[cfg(not(feature = "internal-training"))]
        self.masked
    }

    pub fn has_alpha(&self) -> bool {
        #[cfg(feature = "internal-training")]
        return self.batch.has_alpha;
        #[cfg(not(feature = "internal-training"))]
        self.has_alpha
    }
}
