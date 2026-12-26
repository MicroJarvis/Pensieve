//! Internal preprocessing of project-authored rasters. See docs/media.md.
//! The only video backend is a presentation-ordered sequence of stills.

use std::io::{Cursor, Read};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use image::{
    DynamicImage, GrayImage, ImageDecoder, ImageFormat, ImageReader, RgbaImage,
    metadata::Orientation,
};
use pensieve_reconstruction::admission::{Action, Component, Denial, Scope, authorize};
use pensieve_reconstruction::preprocess::RasterMapping;
use pensieve_scene::camera::{CameraError, Intrinsics};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug)]
pub struct Photo<'a> {
    pub path: &'a Path,
    /// L8 in the original stored raster's axes, before applying image EXIF.
    pub mask: Option<&'a Path>,
}

#[derive(Clone, Copy, Debug)]
pub struct Sample<'a> {
    pub number: u64,
    pub timestamp_us: i64,
    pub photo: Photo<'a>,
}

/// Closed port. No callback, executable search or fallback on failure.
pub enum VideoDecoder<'a> {
    Sequence(&'a [Sample<'a>]),
    External {
        component: Component,
        executable: Option<&'a Path>,
    },
}

#[derive(Clone, Copy)]
pub enum Selection<'a> {
    /// Preserve request order. A missing source number is an error.
    Frames(&'a [u64]),
    /// Include the first sample and every Nth source number relative to it.
    EveryNth(NonZeroU64),
    /// Minimum separation in source time, measured from the last selected PTS.
    EveryMicros(NonZeroU64),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameIndex {
    pub media_path: PathBuf,
    pub source_frame: Option<u64>,
    pub timestamp_us: Option<i64>,
    pub processed_index: usize,
    pub raster_path: PathBuf,
    pub mask_path: Option<PathBuf>,
    pub exif_orientation: u8,
    pub source_size: [u32; 2],
    pub output_size: [u32; 2],
}

#[derive(Debug)]
pub struct ProcessedFrame {
    pub index: FrameIndex,
    pub mapping: RasterMapping,
    pub pixels: RgbaImage,
    pub mask: Option<GrayImage>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    Admission(Denial),
    UnsupportedDecoder,
    InvalidTimeline,
    EmptySelection,
    MissingFrame,
    Read(std::io::ErrorKind),
    UnsupportedFormat,
    CorruptRaster,
    TruncatedRaster,
    SizeLimit,
    MaskFormat,
    MaskSize {
        expected: [u32; 2],
        actual: [u32; 2],
    },
    CameraSize {
        expected: [u32; 2],
        actual: [u32; 2],
    },
    Camera(CameraError),
}

#[derive(Debug, PartialEq, Eq)]
pub struct MediaError {
    pub media_path: PathBuf,
    pub source_frame: Option<u64>,
    /// Actual failing raster or mask, if applicable.
    pub file: Option<PathBuf>,
    pub failure: Failure,
}

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} frame {:?} file {:?}: {:?}",
            self.media_path, self.source_frame, self.file, self.failure
        )
    }
}

impl std::error::Error for MediaError {}

/// Indices are contiguous across photos and video selections in this batch.
/// A failed append leaves existing frames and indices unchanged.
#[derive(Default, Debug)]
pub struct Batch(Vec<ProcessedFrame>);

impl Batch {
    pub fn frames(&self) -> &[ProcessedFrame] {
        &self.0
    }

    pub fn photo(
        &mut self,
        photo: Photo<'_>,
        camera: Intrinsics,
        output: Option<[u32; 2]>,
    ) -> Result<(), MediaError> {
        self.0.push(process(
            photo.path,
            None,
            photo,
            self.0.len(),
            camera,
            output,
        )?);
        Ok(())
    }

    pub fn video(
        &mut self,
        media: &Path,
        decoder: VideoDecoder<'_>,
        selection: Selection<'_>,
        camera: Intrinsics,
        output: Option<[u32; 2]>,
    ) -> Result<(), MediaError> {
        let selected = decoder.select(media, selection)?;
        let mut pending = Vec::new();
        for s in selected {
            pending.push(process(
                media,
                Some((s.number, s.timestamp_us)),
                s.photo,
                self.0.len() + pending.len(),
                camera,
                output,
            )?);
        }
        self.0.extend(pending);
        Ok(())
    }
}

impl<'a> VideoDecoder<'a> {
    fn select(
        self,
        media: &Path,
        selection: Selection<'_>,
    ) -> Result<Vec<&'a Sample<'a>>, MediaError> {
        let error = |source_frame, failure| MediaError {
            media_path: media.into(),
            source_frame,
            file: None,
            failure,
        };
        let samples = match self {
            VideoDecoder::Sequence(samples) => samples,
            VideoDecoder::External {
                component,
                executable,
            } => {
                let first = match selection {
                    Selection::Frames(numbers) => numbers.first().copied(),
                    _ => None,
                };
                let request = Action::Invoke(executable.map(Path::to_owned));
                authorize(component, request).map_err(|d| error(first, Failure::Admission(d)))?;
                return Err(error(first, Failure::UnsupportedDecoder));
            }
        };
        if let Some(pair) = samples
            .windows(2)
            .find(|p| p[1].number <= p[0].number || p[1].timestamp_us < p[0].timestamp_us)
        {
            return Err(error(Some(pair[1].number), Failure::InvalidTimeline));
        }
        let selected: Vec<_> = match selection {
            Selection::Frames(numbers) => numbers
                .iter()
                .map(|&number| {
                    samples
                        .binary_search_by_key(&number, |s| s.number)
                        .map(|i| &samples[i])
                        .map_err(|_| error(Some(number), Failure::MissingFrame))
                })
                .collect::<Result<_, _>>()?,
            Selection::EveryNth(step) => samples
                .iter()
                .filter(|s| (s.number - samples[0].number).is_multiple_of(step.get()))
                .collect(),
            Selection::EveryMicros(period) => {
                let mut last = None;
                samples
                    .iter()
                    .filter(|s| {
                        if last.is_none_or(|pts| s.timestamp_us.abs_diff(pts) >= period.get()) {
                            last = Some(s.timestamp_us);
                            true
                        } else {
                            false
                        }
                    })
                    .collect()
            }
        };
        if selected.is_empty() {
            return Err(error(None, Failure::EmptySelection));
        }
        Ok(selected)
    }
}

fn process(
    media: &Path,
    sample: Option<(u64, i64)>,
    photo: Photo<'_>,
    processed_index: usize,
    camera: Intrinsics,
    output: Option<[u32; 2]>,
) -> Result<ProcessedFrame, MediaError> {
    let source_frame = sample.map(|s| s.0);
    let error = |file: &Path, failure| MediaError {
        media_path: media.into(),
        source_frame,
        file: Some(file.into()),
        failure,
    };
    let (raw, orientation) = decode(photo.path).map_err(|e| error(photo.path, e))?;
    let source_size = [raw.width(), raw.height()];
    if camera.size().to_array() != source_size {
        return Err(error(
            photo.path,
            Failure::CameraSize {
                expected: source_size,
                actual: camera.size().to_array(),
            },
        ));
    }
    let mapping = RasterMapping::new(camera, orientation, output)
        .map_err(|e| error(photo.path, Failure::Camera(e)))?;
    let [w, h] = mapping.processed().size().to_array();
    check_size(w, h).map_err(|e| error(photo.path, e))?;
    let original_mask = if let Some(path) = photo.mask {
        let (mask, _) = decode(path).map_err(|e| error(path, e))?;
        let actual = [mask.width(), mask.height()];
        if actual != source_size {
            return Err(error(
                path,
                Failure::MaskSize {
                    expected: source_size,
                    actual,
                },
            ));
        }
        let DynamicImage::ImageLuma8(gray) = mask else {
            return Err(error(path, Failure::MaskFormat));
        };
        Some(gray)
    } else {
        None
    };

    let raw = raw.into_rgba8();
    let mut mask = original_mask.as_ref().map(|_| GrayImage::new(w, h));
    let pixels = RgbaImage::from_fn(w, h, |x, y| {
        let [i, j] = mapping
            .source_index([x, y])
            .expect("output coordinates in range");
        if let (Some(src), Some(dst)) = (&original_mask, &mut mask) {
            dst.put_pixel(x, y, *src.get_pixel(i, j));
        }
        *raw.get_pixel(i, j)
    });
    let index = FrameIndex {
        media_path: media.into(),
        source_frame,
        timestamp_us: sample.map(|s| s.1),
        processed_index,
        raster_path: photo.path.into(),
        mask_path: photo.mask.map(Path::to_owned),
        exif_orientation: orientation.to_exif(),
        source_size,
        output_size: [w, h],
    };
    Ok(ProcessedFrame {
        index,
        mapping,
        pixels,
        mask,
    })
}

fn check_size(w: u32, h: u32) -> Result<(), Failure> {
    if u64::from(w) * u64::from(h) > 64 * 1024 * 1024 {
        return Err(Failure::SizeLimit);
    }
    Ok(())
}

fn require_raster(component: Component) -> Result<(), Failure> {
    match authorize(component, Action::Format).map_err(Failure::Admission)? {
        Scope::InternalRaster => Ok(()),
        Scope::SyntheticV1 => Err(Failure::UnsupportedFormat),
    }
}

pub(crate) fn decode(path: &Path) -> Result<(DynamicImage, Orientation), Failure> {
    require_raster(Component::Image)?;
    const MAX_BYTES: u64 = 256 * 1024 * 1024;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| Failure::Read(e.kind()))?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(Failure::SizeLimit);
    }
    let format = image::guess_format(&bytes).map_err(|_| Failure::UnsupportedFormat)?;
    // The decoders may finish after the last scanline without reading IEND/EOI.
    let codec = match format {
        ImageFormat::Png if !bytes.ends_with(b"\0\0\0\0IEND\xae\x42\x60\x82") => {
            return Err(Failure::TruncatedRaster);
        }
        ImageFormat::Jpeg if !bytes.ends_with(&[0xff, 0xd9]) => {
            return Err(Failure::TruncatedRaster);
        }
        ImageFormat::Png => Component::Png,
        ImageFormat::Jpeg => Component::ZuneJpeg,
        ImageFormat::Tiff => Component::Tiff,
        _ => return Err(Failure::UnsupportedFormat),
    };
    require_raster(codec)?;
    let mut decoder = ImageReader::with_format(Cursor::new(bytes), format)
        .into_decoder()
        .map_err(|_| Failure::CorruptRaster)?;
    let (w, h) = decoder.dimensions();
    check_size(w, h)?;
    image::Limits::default()
        .reserve(decoder.total_bytes())
        .map_err(|_| Failure::SizeLimit)?;
    let orientation = decoder.orientation().map_err(|_| Failure::CorruptRaster)?;
    let pixels = DynamicImage::from_decoder(decoder).map_err(|_| Failure::CorruptRaster)?;
    Ok((pixels, orientation))
}

#[cfg(test)]
mod tests;
