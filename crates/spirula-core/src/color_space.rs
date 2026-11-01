//! CPU color semantics from pinned Spirula `core/ColorSpace.h` and
//! `app/TrainerCore.cpp::PointToSplat`. Storage encoding and output tone curve
//! are independent. Image quantization and GPU display/VJP belong to their
//! respective consumers; this module does not silently quantize or clamp RGB.
use nalgebra::{Matrix3, Vector3};

use crate::{ContextKey, DomainError, ErrorCode, TrainConfig};

fn invalid(field: &str, message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn unset(name: &str) -> bool {
    name.is_empty() || name == "none"
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorGamut {
    Rec709,
    Aces2065,
    AcesCg,
    Rec2020,
    AdobeRgb,
    DciP3,
}

impl ColorGamut {
    fn parse(name: &str, fallback: Self, field: &str) -> Result<Self, DomainError> {
        if unset(name) {
            return Ok(fallback);
        }
        match name {
            "Rec.709" => Ok(Self::Rec709),
            "ACES2065-1" => Ok(Self::Aces2065),
            "ACEScg" => Ok(Self::AcesCg),
            "Rec.2020" => Ok(Self::Rec2020),
            "AdobeRGB" => Ok(Self::AdobeRgb),
            "DCI-P3" => Ok(Self::DciP3),
            _ => Err(invalid(field, "unknown color gamut")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Rec709 => "Rec.709",
            Self::Aces2065 => "ACES2065-1",
            Self::AcesCg => "ACEScg",
            Self::Rec2020 => "Rec.2020",
            Self::AdobeRgb => "AdobeRGB",
            Self::DciP3 => "DCI-P3",
        }
    }

    // Keep the reference's decimal table verbatim; each literal rounds to f32.
    #[allow(clippy::excessive_precision)]
    pub fn to_rec709(self) -> Matrix3<f32> {
        let rows = match self {
            Self::Rec709 => return Matrix3::identity(),
            Self::Aces2065 => [
                2.5247180476,
                -1.1325619434,
                -0.3921561044,
                -0.2776344819,
                1.3709123773,
                -0.0932778953,
                -0.0165202369,
                -0.1479259606,
                1.1644461975,
            ],
            Self::AcesCg => [
                1.7072552160,
                -0.6200352595,
                -0.0872199564,
                -0.1311566587,
                1.1391010566,
                -0.0079443978,
                -0.0245499075,
                -0.1248045805,
                1.1493544880,
            ],
            Self::Rec2020 => [
                1.6604910021,
                -0.5876411388,
                -0.0728498633,
                -0.1245504745,
                1.1328998971,
                -0.0083494226,
                -0.0181507634,
                -0.1005788980,
                1.1187296614,
            ],
            Self::AdobeRgb => [
                1.3983671735,
                -0.3983451225,
                0.0000054016,
                -0.0000103176,
                0.9999916496,
                -0.0000039459,
                -0.0000003709,
                -0.0429269510,
                1.0429319656,
            ],
            Self::DciP3 => [
                1.1548337042,
                -0.1451763523,
                -0.0096573518,
                -0.0393300117,
                1.0378282998,
                0.0015017119,
                -0.0184786235,
                -0.0689101110,
                1.0873887345,
            ],
        };
        Matrix3::from_row_slice(&rows)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorTransfer {
    Srgb,
    SrgbClamped,
    Aces,
    Filmic,
    Uncharted2,
}

// std::min/max in the reference return the first operand on unordered/equal
// comparison. Rust f32::min/max would instead swallow a NaN produced by an
// overflowing tone curve, disguising invalid HDR as a finite display white.
fn nonnegative(x: f32) -> f32 {
    if x < 0.0 { 0.0 } else { x }
}
fn cap(x: f32, upper: f32) -> f32 {
    if upper < x { upper } else { x }
}

pub fn srgb_to_linear(x: f32) -> f32 {
    if x < 0.04045 {
        x * (1.0 / 12.92)
    } else {
        ((x + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

pub fn linear_to_srgb(x: f32) -> f32 {
    if x < 0.0031308 {
        12.92 * x
    } else {
        1.055 * nonnegative(x).powf(1.0 / 2.4) - 0.055
    }
}

const TRANSFER_WHITE: f32 = 11.2;

fn aces(x: f32) -> f32 {
    (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
}
fn hable(x: f32) -> f32 {
    (x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06) - 0.02 / 0.30
}
fn filmic(x: f32) -> f32 {
    let t = nonnegative(x - 0.004);
    (t * (6.2 * t + 0.5)) / (t * (6.2 * t + 1.7) + 0.06)
}
fn positive_root(a: f32, b: f32, c: f32) -> f32 {
    (-b + nonnegative(b * b - 4.0 * a * c).sqrt()) / (2.0 * a)
}

impl ColorTransfer {
    fn parse(name: &str, fallback: Self, field: &str) -> Result<Self, DomainError> {
        if unset(name) {
            return Ok(fallback);
        }
        match name {
            "srgb" => Ok(Self::Srgb),
            "srgb-clamped" => Ok(Self::SrgbClamped),
            "aces" => Ok(Self::Aces),
            "filmic" => Ok(Self::Filmic),
            "uncharted2" => Ok(Self::Uncharted2),
            _ => Err(invalid(field, "unknown color transfer")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::SrgbClamped => "srgb-clamped",
            Self::Aces => "aces",
            Self::Filmic => "filmic",
            Self::Uncharted2 => "uncharted2",
        }
    }

    /// Raw reference f32 curve. Callers validate finite inputs/outputs at the
    /// operation boundary; overflow/singular inverse is not silently repaired.
    pub fn encode(self, x: f32) -> f32 {
        match self {
            Self::Filmic => filmic(x),
            Self::Aces => linear_to_srgb(cap(aces(nonnegative(x)), 1.0)),
            Self::Uncharted2 => {
                linear_to_srgb(cap(hable(nonnegative(x)) / hable(TRANSFER_WHITE), 1.0))
            }
            Self::SrgbClamped => linear_to_srgb(cap(nonnegative(x), 1.0)),
            Self::Srgb => linear_to_srgb(nonnegative(x)),
        }
    }

    pub fn decode(self, display: f32) -> f32 {
        match self {
            Self::Filmic => {
                let y = cap(display, filmic(TRANSFER_WHITE));
                positive_root(6.2 * (1.0 - y), 0.5 - 1.7 * y, -0.06 * y) + 0.004
            }
            Self::Aces => {
                let y = srgb_to_linear(display);
                positive_root(2.51 - 2.43 * y, 0.03 - 0.59 * y, -0.14 * y)
            }
            Self::Uncharted2 => {
                let r = srgb_to_linear(display) * hable(TRANSFER_WHITE) + 0.02 / 0.30;
                positive_root(
                    0.15 * (1.0 - r),
                    0.50 * (0.10 - r),
                    0.20 * (0.02 - r * 0.30),
                )
            }
            Self::Srgb | Self::SrgbClamped => srgb_to_linear(display),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkingColorSpace {
    pub gamut: ColorGamut,
    pub linear: bool,
    pub transfer: ColorTransfer,
}

impl WorkingColorSpace {
    fn resolve(
        gamut: &str,
        linear: Option<bool>,
        transfer: &str,
        fallback: Self,
        gamut_field: &str,
        transfer_field: &str,
    ) -> Result<Self, DomainError> {
        Ok(Self {
            gamut: ColorGamut::parse(gamut, fallback.gamut, gamut_field)?,
            linear: linear.unwrap_or(fallback.linear),
            transfer: ColorTransfer::parse(transfer, fallback.transfer, transfer_field)?,
        })
    }
}

/// Already resolved declarations. Source/destination unset halves inherit the
/// image half separately; explicit Rec.709 overrides a non-Rec709 image gamut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingColorSpaces {
    pub image: WorkingColorSpace,
    pub point: WorkingColorSpace,
    pub splat: WorkingColorSpace,
}

impl TrainingColorSpaces {
    /// No allocation on success; does not expand config presets.
    pub fn resolve(config: &TrainConfig) -> Result<Self, DomainError> {
        let image = WorkingColorSpace::resolve(
            &config.image_color_gamut,
            config.image_color_is_linear,
            &config.image_color_transfer,
            WorkingColorSpace {
                gamut: ColorGamut::Rec709,
                linear: false,
                transfer: ColorTransfer::Srgb,
            },
            "image_color_gamut",
            "image_color_transfer",
        )?;
        Ok(Self {
            image,
            point: WorkingColorSpace::resolve(
                &config.point_color_gamut,
                config.point_color_is_linear,
                &config.point_color_transfer,
                image,
                "point_color_gamut",
                "point_color_transfer",
            )?,
            splat: WorkingColorSpace::resolve(
                &config.splat_color_gamut,
                config.splat_color_is_linear,
                &config.splat_color_transfer,
                image,
                "splat_color_gamut",
                "splat_color_transfer",
            )?,
        })
    }
}

/// Precomputed stack-only point→splat conversion. Output curves are reconciled
/// only when they differ; equal clipped curves must not lose HDR on a roundtrip.
#[derive(Clone, Debug)]
pub struct PointToSplatTransform {
    source: WorkingColorSpace,
    destination: WorkingColorSpace,
    to_709: Matrix3<f32>,
    from_709: Matrix3<f32>,
}

impl PointToSplatTransform {
    pub fn new(
        source: WorkingColorSpace,
        destination: WorkingColorSpace,
    ) -> Result<Self, DomainError> {
        let from_709 = destination
            .gamut
            .to_rec709()
            .try_inverse()
            .ok_or_else(|| invalid("color_matrix", "singular destination color matrix"))?;
        Ok(Self {
            source,
            destination,
            to_709: source.gamut.to_rec709(),
            from_709,
        })
    }

    pub fn from_config(config: &TrainConfig) -> Result<Self, DomainError> {
        let spaces = TrainingColorSpaces::resolve(config)?;
        Self::new(spaces.point, spaces.splat)
    }

    pub fn apply(&self, mut rgb: Vector3<f32>) -> Result<Vector3<f32>, DomainError> {
        if rgb.iter().any(|x| !x.is_finite()) {
            return Err(invalid("point_color", "point color must be finite"));
        }
        if self.source == self.destination {
            return Ok(rgb);
        }
        if !self.source.linear {
            rgb = rgb.map(srgb_to_linear);
        }
        rgb = self.to_709 * rgb;
        if self.source.transfer != self.destination.transfer {
            rgb = rgb.map(|x| {
                self.destination
                    .transfer
                    .decode(self.source.transfer.encode(x))
            });
        }
        rgb = self.from_709 * rgb;
        if !self.destination.linear {
            rgb = rgb.map(linear_to_srgb);
        }
        if rgb.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                "point_color",
                "point-to-splat conversion produced nonfinite values",
            ));
        }
        Ok(rgb)
    }
}
