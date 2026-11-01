//! Stored color layout from pinned Spirula `core/ColorBasis.h`. The DC lives
//! in its own tensor. A features_sh row holds higher SH cells, then SB lobes;
//! each cell is a float3 and each lobe occupies two cells.
use crate::{ContextKey, DomainError, ErrorCode};

/// The stored maximum basis. Equal row lengths do not imply equal bases:
/// SH2/SB0 and SH0/SB4 both have eight cells, with different meanings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorBasis {
    sh_degree: u32,
    sb_lobes: u32,
}

/// Per-launch active SH degree with the original stored row stride and SB
/// offset. Reducing active SH during warmup never moves or removes SB cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveColorBasis {
    stored: ColorBasis,
    sh_degree: u32,
}

impl ActiveColorBasis {
    pub fn stored(self) -> ColorBasis {
        self.stored
    }

    pub fn sh_degree(self) -> u32 {
        self.sh_degree
    }

    pub fn sb_lobes(self) -> u32 {
        self.stored.sb_lobes()
    }

    /// SB starts after all stored SH cells, regardless of active degree.
    pub fn sb_first_cell(self) -> usize {
        self.stored.sh_cells()
    }
}

impl ColorBasis {
    pub const MAX_SH_DEGREE: u32 = 4;
    pub const MAX_SB_LOBES: u32 = 8;

    pub fn try_new(sh_degree: u32, sb_lobes: u32) -> Result<Self, DomainError> {
        if sh_degree > Self::MAX_SH_DEGREE || sb_lobes > Self::MAX_SB_LOBES {
            return Err(DomainError::try_new(
                ErrorCode::ValueOutOfRange,
                "stored color basis exceeds SH4 or eight SB lobes",
            )
            .expect("message")
            .with_context(ContextKey::Field, "color_basis")
            .expect("field"));
        }
        Ok(Self {
            sh_degree,
            sb_lobes,
        })
    }

    pub fn sh_degree(self) -> u32 {
        self.sh_degree
    }

    pub fn sb_lobes(self) -> u32 {
        self.sb_lobes
    }

    /// Higher SH float3 cells, excluding the separately stored DC.
    pub fn sh_cells(self) -> usize {
        (self.sh_degree * (self.sh_degree + 2)) as usize
    }

    pub fn sb_cells(self) -> usize {
        (2 * self.sb_lobes) as usize
    }

    pub fn row_cells(self) -> usize {
        self.sh_cells() + self.sb_cells()
    }

    pub fn row_floats(self) -> usize {
        3 * self.row_cells()
    }

    /// Matches Vulkan `color_spec` for an exact, fully stored ColorBasis row.
    /// The scheduler supplies the requested degree; this does not own warmup
    /// scheduling or imply that the existing renderer executes higher colors.
    pub fn activate_sh(self, requested_degree: i32) -> ActiveColorBasis {
        ActiveColorBasis {
            stored: self,
            sh_degree: requested_degree.max(0).min(self.sh_degree as i32) as u32,
        }
    }
}
