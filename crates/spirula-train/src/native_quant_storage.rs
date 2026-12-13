//! Default level-1 fused quantization storage (S11/FT6 narrow slice).
//!
//! Canonical store between steps is packed bytes + block bounds. Decode is a
//! bounded transient for existing split arithmetic. Gradients stay f32 on the
//! fused path. This module does not admit `quantization_level=1` into the
//! production training entry.
use crate::ReferenceModelLayout;
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode, TrainConfig};

pub const NATIVE_QUANT_STORAGE_CONTRACT: &str = "spirula-9a24f099-level1-fused-storage-v1";
pub const LEVEL1_FPBO_BLOCK: usize = 256;
const ADAM_EPS: f32 = 1e-15;
const VALUE_RANGE_EPS: f32 = 1e-30;

fn error(field: &str, message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn unimplemented(field: &str, message: &str) -> DomainError {
    DomainError::try_new(ErrorCode::UnimplementedOption, message)
        .expect("message")
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn q_finite(v: f32) -> bool {
    (v.to_bits() & 0x7f80_0000) != 0x7f80_0000
}

fn q_round(x: f32) -> f32 {
    (x + 0.5).floor()
}

fn q_clamp_code(x: f32, qmax: f32) -> f32 {
    if !q_finite(x) {
        return 0.0;
    }
    q_round(x).clamp(0.0, qmax)
}

/// Bit depths resolved from `TrainerCore.cpp:622` for levels 0/1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level1BitDepths {
    pub quantization_level: i32,
    pub sh_optim_bits: u8,
    pub sh_value_bits: u8,
    pub non_sh_optim_bits: u8,
    pub image_bits: u8,
    /// Fused path keeps gradients as f32 transients (`EngineTrainStep.cpp:158`).
    pub fused_gradients_f32: bool,
}

impl Level1BitDepths {
    pub fn resolve(quantization_level: i32) -> Result<Self, DomainError> {
        match quantization_level {
            0 => Ok(Self {
                quantization_level: 0,
                sh_optim_bits: 32,
                sh_value_bits: 32,
                non_sh_optim_bits: 32,
                image_bits: 32,
                fused_gradients_f32: true,
            }),
            1 => Ok(Self {
                quantization_level: 1,
                sh_optim_bits: 8,
                sh_value_bits: 16,
                non_sh_optim_bits: 16,
                image_bits: 16,
                fused_gradients_f32: true,
            }),
            _ => Err(error(
                "quantization_level",
                "quantization_level must be 0 or 1",
            )),
        }
    }

    pub fn is_default_level1_fused_storage(self) -> bool {
        self.quantization_level == 1
            && self.sh_optim_bits == 8
            && self.sh_value_bits == 16
            && self.non_sh_optim_bits == 16
            && self.image_bits == 16
            && self.fused_gradients_f32
    }
}

/// FPBO cell count: whole 256-splat blocks of whole u32 words (`sh_fpbo_cells`).
pub fn sh_fpbo_cells(n: u64, num_sh_buffer: u64) -> Result<u64, DomainError> {
    let r = num_sh_buffer
        .checked_mul(3)
        .ok_or_else(|| error("sh_fpbo_cells", "R overflow"))?;
    let words = r.div_ceil(2);
    let cells_per_padded_splat = words
        .checked_mul(2)
        .ok_or_else(|| error("sh_fpbo_cells", "padded R overflow"))?;
    let blocks = n.div_ceil(LEVEL1_FPBO_BLOCK as u64);
    blocks
        .checked_mul(LEVEL1_FPBO_BLOCK as u64)
        .and_then(|v| v.checked_mul(cells_per_padded_splat))
        .ok_or_else(|| error("sh_fpbo_cells", "cell count overflow"))
}

pub fn sh_fpbo_bounds_count(n: u64) -> u64 {
    n.div_ceil(LEVEL1_FPBO_BLOCK as u64)
}

/// Transposed per-splat-block cell index (`docs/notes/sh-quant-layout.md`).
pub fn sh_fpbo_cell_index(gid: u64, cell: u64, cells_per_splat: u64) -> u64 {
    let word = sh_fpbo_base_word(gid, cells_per_splat) + (cell / 2) * LEVEL1_FPBO_BLOCK as u64;
    word * 2 + cell % 2
}

fn sh_fpbo_base_word(gid: u64, cells_per_splat: u64) -> u64 {
    let block_size = LEVEL1_FPBO_BLOCK as u64;
    let words_per_splat = cells_per_splat.div_ceil(2);
    (gid / block_size) * words_per_splat * block_size + gid % block_size
}

fn write_sh_fpbo_row(
    packed: &mut [u8],
    gid: usize,
    cells_per_splat: usize,
    mut encode_cell: impl FnMut(usize) -> u16,
) {
    let base_word = sh_fpbo_base_word(gid as u64, cells_per_splat as u64) as usize;
    for (pair, cell) in (0..cells_per_splat).step_by(2).enumerate() {
        let low = encode_cell(cell);
        let high = if cell + 1 < cells_per_splat {
            encode_cell(cell + 1)
        } else {
            0
        };
        let word = u32::from(low) | (u32::from(high) << 16);
        let offset = (base_word + pair * LEVEL1_FPBO_BLOCK) * size_of::<u32>();
        packed[offset..offset + size_of::<u32>()].copy_from_slice(&word.to_le_bytes());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level1StorageLayout {
    pub capacity: usize,
    pub count: usize,
    pub num_sh_buffer: usize,
    pub cells_per_splat: usize,
    pub sh_fpbo_cells: usize,
    pub splat_blocks: usize,
}

impl Level1StorageLayout {
    pub fn for_model_layout(layout: ReferenceModelLayout) -> Result<Self, DomainError> {
        Self::try_new(
            layout.capacity(),
            layout.count(),
            layout.basis().row_cells(),
        )
    }

    pub fn try_new(
        capacity: usize,
        count: usize,
        num_sh_buffer: usize,
    ) -> Result<Self, DomainError> {
        if capacity == 0 || count > capacity {
            return Err(error(
                "level1_layout",
                "capacity must be positive and count <= capacity",
            ));
        }
        if num_sh_buffer == 0 || num_sh_buffer > 3 * 5 + 2 * 8 {
            return Err(error(
                "level1_layout",
                "num_sh_buffer out of supported SH/SB range",
            ));
        }
        let cells_per_splat = num_sh_buffer
            .checked_mul(3)
            .ok_or_else(|| error("level1_layout", "cells_per_splat overflow"))?;
        let sh_cells = sh_fpbo_cells(capacity as u64, num_sh_buffer as u64)? as usize;
        let splat_blocks = capacity.div_ceil(LEVEL1_FPBO_BLOCK);
        Ok(Self {
            capacity,
            count,
            num_sh_buffer,
            cells_per_splat,
            sh_fpbo_cells: sh_cells,
            splat_blocks,
        })
    }

    pub fn non_sh_cells(self, prims: usize) -> Result<usize, DomainError> {
        self.capacity
            .checked_mul(prims)
            .ok_or_else(|| error("level1_layout", "non-SH cell overflow"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level1StorageBounds {
    /// Canonical packed SH/Adam + bounds retained between steps.
    pub retained_bytes: u64,
    /// Full second packed allocation while a post-update candidate is staged
    /// alongside the live canonical store (same size as [`Self::retained_bytes`]).
    pub candidate_allocation_bytes: u64,
    /// One 256-row encode/decode tile workspace (SH values + Adam tiles).
    pub tile_staging_bytes: u64,
    /// Full-capacity FP32 decode scratch used by hydrate helpers.
    pub decode_transient_bytes: u64,
    /// Peak while live retained + candidate + tile staging coexist.
    /// Does **not** include the separate full-capacity FP32 model/optimizer
    /// buffers that the existing split update path still retains.
    pub host_peak_bytes: u64,
}

impl Level1StorageBounds {
    pub fn for_layout(layout: Level1StorageLayout) -> Result<Self, DomainError> {
        let sh_value_packed = (layout.sh_fpbo_cells as u64)
            .checked_mul(2)
            .ok_or_else(|| error("level1_bounds", "SH value packed overflow"))?;
        let sh_value_bounds = (layout.splat_blocks as u64)
            .checked_mul(8)
            .ok_or_else(|| error("level1_bounds", "SH value bounds overflow"))?;
        let sh_adam_packed = (layout.sh_fpbo_cells as u64)
            .checked_mul(2)
            .ok_or_else(|| error("level1_bounds", "SH Adam packed overflow"))?;
        let sh_adam_bounds = (layout.splat_blocks as u64)
            .checked_mul(16)
            .ok_or_else(|| error("level1_bounds", "SH Adam bounds overflow"))?;
        // means3 + quats4 + scales3 + opac1 + dc3 = 14 prims, 4 bytes/cell (BITS=16)
        let non_sh_cells = layout.non_sh_cells(14)? as u64;
        let non_sh_packed = non_sh_cells
            .checked_mul(4)
            .ok_or_else(|| error("level1_bounds", "non-SH packed overflow"))?;
        let non_sh_bounds = (layout.splat_blocks as u64)
            .checked_mul(5 * 16)
            .ok_or_else(|| error("level1_bounds", "non-SH bounds overflow"))?;
        let retained_bytes = sh_value_packed
            .checked_add(sh_value_bounds)
            .and_then(|v| v.checked_add(sh_adam_packed))
            .and_then(|v| v.checked_add(sh_adam_bounds))
            .and_then(|v| v.checked_add(non_sh_packed))
            .and_then(|v| v.checked_add(non_sh_bounds))
            .ok_or_else(|| error("level1_bounds", "retained overflow"))?;
        let candidate_allocation_bytes = retained_bytes;
        // One FPBO block: SH values + SH g1/g2 + non-SH g1/g2 (max 4 prims).
        let stride = layout.cells_per_splat as u64;
        let block = LEVEL1_FPBO_BLOCK as u64;
        let sh_tile = block
            .checked_mul(stride)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("level1_bounds", "SH tile overflow"))?;
        let non_sh_tile = block
            .checked_mul(4 * 4 * 2)
            .ok_or_else(|| error("level1_bounds", "non-SH tile overflow"))?;
        let tile_staging_bytes = sh_tile
            .checked_mul(3)
            .and_then(|v| v.checked_add(non_sh_tile))
            .ok_or_else(|| error("level1_bounds", "tile staging overflow"))?;
        // Transient f32 decode: SH values + SH (g1,g2) + non-SH (g1,g2)
        let sh_value_f32 = (layout.capacity as u64)
            .checked_mul(layout.cells_per_splat as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("level1_bounds", "SH value transient overflow"))?;
        let sh_adam_f32 = sh_value_f32
            .checked_mul(2)
            .ok_or_else(|| error("level1_bounds", "SH Adam transient overflow"))?;
        let non_sh_f32 = non_sh_cells
            .checked_mul(8)
            .ok_or_else(|| error("level1_bounds", "non-SH transient overflow"))?;
        let decode_transient_bytes = sh_value_f32
            .checked_add(sh_adam_f32)
            .and_then(|v| v.checked_add(non_sh_f32))
            .ok_or_else(|| error("level1_bounds", "transient overflow"))?;
        // Live retained + candidate allocation + tile staging (+ small header).
        let host_peak_bytes = retained_bytes
            .checked_add(candidate_allocation_bytes)
            .and_then(|v| v.checked_add(tile_staging_bytes))
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(|| error("level1_bounds", "host peak overflow"))?;
        Ok(Self {
            retained_bytes,
            candidate_allocation_bytes,
            tile_staging_bytes,
            decode_transient_bytes,
            host_peak_bytes,
        })
    }

    /// Extra host bytes the owner must reserve beyond live packed retained for a
    /// fallible post-update candidate build (candidate allocation + tile staging).
    pub fn post_update_candidate_peak_bytes(self) -> Result<u64, DomainError> {
        self.candidate_allocation_bytes
            .checked_add(self.tile_staging_bytes)
            .ok_or_else(|| error("level1_bounds", "candidate peak overflow"))
    }
}

#[derive(Clone, Debug)]
struct PackedAdamAttr {
    prims: usize,
    packed: Vec<u8>,
    bounds: Vec<[f32; 4]>,
}

impl PackedAdamAttr {
    fn zero(capacity: usize, blocks: usize, prims: usize, bytes_per_cell: usize) -> Self {
        Self {
            prims,
            packed: vec![0u8; capacity * prims * bytes_per_cell],
            bounds: vec![[0.0; 4]; blocks],
        }
    }

    fn retained_bytes(&self) -> u64 {
        (self.packed.len() + self.bounds.len() * 16) as u64
    }
}

#[derive(Clone, Debug)]
struct StorageSnapshot {
    sh_value_packed: Vec<u8>,
    sh_value_bounds: Vec<[f32; 2]>,
    sh_adam_packed: Vec<u8>,
    sh_adam_bounds: Vec<[f32; 4]>,
    means: PackedAdamAttr,
    quats: PackedAdamAttr,
    scales: PackedAdamAttr,
    opacities: PackedAdamAttr,
    features_dc: PackedAdamAttr,
}

/// Canonical level-1 fused packed owner. Never stores rounded FP32 as the
/// committed SH / Adam representation.
#[derive(Debug)]
pub struct Level1QuantStorage {
    layout: Level1StorageLayout,
    bits: Level1BitDepths,
    sh_value_packed: Vec<u8>,
    sh_value_bounds: Vec<[f32; 2]>,
    sh_adam_packed: Vec<u8>,
    sh_adam_bounds: Vec<[f32; 4]>,
    means: PackedAdamAttr,
    quats: PackedAdamAttr,
    scales: PackedAdamAttr,
    opacities: PackedAdamAttr,
    features_dc: PackedAdamAttr,
}

impl Level1QuantStorage {
    pub fn try_new(layout: Level1StorageLayout) -> Result<Self, DomainError> {
        let bits = Level1BitDepths::resolve(1)?;
        if !bits.is_default_level1_fused_storage() {
            return Err(error(
                "level1_storage",
                "storage consumer only owns default level-1 fused bit depths",
            ));
        }
        let blocks = layout.splat_blocks;
        Ok(Self {
            layout,
            bits,
            sh_value_packed: vec![0u8; layout.sh_fpbo_cells * 2],
            sh_value_bounds: vec![[0.0; 2]; blocks],
            sh_adam_packed: vec![0u8; layout.sh_fpbo_cells * 2],
            sh_adam_bounds: vec![[0.0; 4]; blocks],
            means: PackedAdamAttr::zero(layout.capacity, blocks, 3, 4),
            quats: PackedAdamAttr::zero(layout.capacity, blocks, 4, 4),
            scales: PackedAdamAttr::zero(layout.capacity, blocks, 3, 4),
            opacities: PackedAdamAttr::zero(layout.capacity, blocks, 1, 4),
            features_dc: PackedAdamAttr::zero(layout.capacity, blocks, 3, 4),
        })
    }

    pub fn for_model_layout(layout: ReferenceModelLayout) -> Result<Self, DomainError> {
        Self::try_new(Level1StorageLayout::for_model_layout(layout)?)
    }

    /// Materialize a validated device codec payload without re-encoding it.
    pub fn from_device_packed(
        layout: Level1StorageLayout,
        bytes: &[u8],
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        if layout
            != Level1StorageLayout::try_new(layout.capacity, layout.count, layout.num_sh_buffer)?
            || bytes.len() as u64 != Level1StorageBounds::for_layout(layout)?.retained_bytes
        {
            return Err(error(
                "level1_device_packed",
                "level-1 packed payload layout or length mismatch",
            ));
        }
        let mut storage = Self::try_new(layout)?;
        let mut remaining = bytes;
        import_packed_chunks(&mut remaining, &mut storage.sh_value_packed, cancel)?;
        import_packed_chunks(&mut remaining, &mut storage.sh_adam_packed, cancel)?;
        for state in [
            &mut storage.means,
            &mut storage.quats,
            &mut storage.scales,
            &mut storage.opacities,
            &mut storage.features_dc,
        ] {
            import_packed_chunks(&mut remaining, &mut state.packed, cancel)?;
        }
        import_packed_bounds(&mut remaining, &mut storage.sh_value_bounds, cancel)?;
        import_packed_bounds(&mut remaining, &mut storage.sh_adam_bounds, cancel)?;
        for state in [
            &mut storage.means,
            &mut storage.quats,
            &mut storage.scales,
            &mut storage.opacities,
            &mut storage.features_dc,
        ] {
            import_packed_bounds(&mut remaining, &mut state.bounds, cancel)?;
        }
        debug_assert!(remaining.is_empty());
        cancel.check()?;
        Ok(storage)
    }

    #[cfg(test)]
    pub(crate) fn to_device_packed(&self, cancel: &CancelToken) -> Result<Vec<u8>, DomainError> {
        let mut bytes =
            crate::native_owner_refinement::reserve_rows(self.retained_host_bytes() as usize)?;
        let attributes = [
            &self.means,
            &self.quats,
            &self.scales,
            &self.opacities,
            &self.features_dc,
        ];
        for packed in [&self.sh_value_packed, &self.sh_adam_packed]
            .into_iter()
            .chain(attributes.map(|attr| &attr.packed))
        {
            for chunk in packed.chunks(65536) {
                cancel.check()?;
                bytes.extend_from_slice(chunk);
            }
        }
        for bounds in [
            self.sh_value_bounds.as_flattened(),
            self.sh_adam_bounds.as_flattened(),
        ]
        .into_iter()
        .chain(attributes.map(|attr| attr.bounds.as_flattened()))
        {
            for chunk in bounds.chunks(4096) {
                cancel.check()?;
                for value in chunk {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        Ok(bytes)
    }

    // While resident, packed bytes belong to the GPU. They are imported by
    // materialization before any host decode. Growth changes only active rows.
    pub(crate) fn set_resident_count(&mut self, count: usize) {
        debug_assert!((self.layout.count..=self.layout.capacity).contains(&count));
        self.layout.count = count;
    }

    pub fn layout(&self) -> Level1StorageLayout {
        self.layout
    }

    pub fn bits(&self) -> Level1BitDepths {
        self.bits
    }

    pub fn retained_host_bytes(&self) -> u64 {
        (self.sh_value_packed.len()
            + self.sh_value_bounds.len() * 8
            + self.sh_adam_packed.len()
            + self.sh_adam_bounds.len() * 16) as u64
            + self.means.retained_bytes()
            + self.quats.retained_bytes()
            + self.scales.retained_bytes()
            + self.opacities.retained_bytes()
            + self.features_dc.retained_bytes()
    }

    pub fn sh_value_packed(&self) -> &[u8] {
        &self.sh_value_packed
    }

    pub fn sh_value_bounds(&self) -> &[[f32; 2]] {
        &self.sh_value_bounds
    }

    pub fn sh_adam_packed(&self) -> &[u8] {
        &self.sh_adam_packed
    }

    pub fn sh_adam_bounds(&self) -> &[[f32; 4]] {
        &self.sh_adam_bounds
    }

    fn snapshot(&self) -> StorageSnapshot {
        StorageSnapshot {
            sh_value_packed: self.sh_value_packed.clone(),
            sh_value_bounds: self.sh_value_bounds.clone(),
            sh_adam_packed: self.sh_adam_packed.clone(),
            sh_adam_bounds: self.sh_adam_bounds.clone(),
            means: self.means.clone(),
            quats: self.quats.clone(),
            scales: self.scales.clone(),
            opacities: self.opacities.clone(),
            features_dc: self.features_dc.clone(),
        }
    }

    fn restore(&mut self, snap: StorageSnapshot) {
        self.sh_value_packed = snap.sh_value_packed;
        self.sh_value_bounds = snap.sh_value_bounds;
        self.sh_adam_packed = snap.sh_adam_packed;
        self.sh_adam_bounds = snap.sh_adam_bounds;
        self.means = snap.means;
        self.quats = snap.quats;
        self.scales = snap.scales;
        self.opacities = snap.opacities;
        self.features_dc = snap.features_dc;
    }

    /// Decode one SH value cell from canonical packed storage.
    pub fn decode_sh_value_cell(&self, gid: usize, cell: usize) -> Result<f32, DomainError> {
        if gid >= self.layout.count || cell >= self.layout.cells_per_splat {
            return Err(error(
                "sh_value",
                "SH value decode index out of active range",
            ));
        }
        let idx = sh_fpbo_cell_index(gid as u64, cell as u64, self.layout.cells_per_splat as u64)
            as usize;
        let block = gid / LEVEL1_FPBO_BLOCK;
        let mm = self.sh_value_bounds[block];
        Ok(decode_value_u16(&self.sh_value_packed, idx, mm))
    }

    pub fn decode_sh_adam_g1g2(&self, gid: usize, cell: usize) -> Result<(f32, f32), DomainError> {
        if gid >= self.layout.count || cell >= self.layout.cells_per_splat {
            return Err(error("sh_adam", "SH Adam decode index out of active range"));
        }
        let idx = sh_fpbo_cell_index(gid as u64, cell as u64, self.layout.cells_per_splat as u64)
            as usize;
        let block = gid / LEVEL1_FPBO_BLOCK;
        Ok(decode_adam_u8_g1g2(
            &self.sh_adam_packed,
            idx,
            self.sh_adam_bounds[block],
        ))
    }

    pub fn decode_non_sh_adam_g1g2(
        &self,
        attr: NonShAdamAttr,
        gid: usize,
        prim: usize,
    ) -> Result<(f32, f32), DomainError> {
        let state = self.attr(attr);
        if gid >= self.layout.count || prim >= state.prims {
            return Err(error(
                "non_sh_adam",
                "non-SH Adam decode index out of active range",
            ));
        }
        let idx = gid * state.prims + prim;
        let block = gid / LEVEL1_FPBO_BLOCK;
        Ok(decode_adam_u16_g1g2(
            &state.packed,
            idx,
            state.bounds[block],
        ))
    }

    fn attr(&self, attr: NonShAdamAttr) -> &PackedAdamAttr {
        match attr {
            NonShAdamAttr::Means => &self.means,
            NonShAdamAttr::Quats => &self.quats,
            NonShAdamAttr::Scales => &self.scales,
            NonShAdamAttr::Opacities => &self.opacities,
            NonShAdamAttr::FeaturesDc => &self.features_dc,
        }
    }

    fn attr_mut(&mut self, attr: NonShAdamAttr) -> &mut PackedAdamAttr {
        match attr {
            NonShAdamAttr::Means => &mut self.means,
            NonShAdamAttr::Quats => &mut self.quats,
            NonShAdamAttr::Scales => &mut self.scales,
            NonShAdamAttr::Opacities => &mut self.opacities,
            NonShAdamAttr::FeaturesDc => &mut self.features_dc,
        }
    }

    /// Open a transactional encode window. Failure paths must rollback.
    pub fn begin_transaction(&mut self) -> Level1StorageTransaction<'_> {
        let snapshot = self.snapshot();
        Level1StorageTransaction {
            storage: self,
            snapshot: Some(snapshot),
            committed: false,
        }
    }

    fn build_candidate(
        layout: Level1StorageLayout,
        cancel: &CancelToken,
        encode: impl FnOnce(Level1StorageTransaction<'_>) -> Result<(), DomainError>,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let mut candidate = Self::try_new(layout)?;
        encode(Level1StorageTransaction {
            storage: &mut candidate,
            snapshot: None,
            committed: false,
        })?;
        Ok(candidate)
    }

    /// Decode packed SH values into the model's higher-SH rows (active only).
    /// Uses one FPBO block of transient floats at a time.
    pub fn hydrate_sh_values(
        &self,
        features_sh: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let layout = self.layout;
        let stride = layout.cells_per_splat;
        if features_sh.len() < layout.capacity * stride {
            return Err(error("sh_value", "features_sh shorter than layout"));
        }
        let mut tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        for block in 0..layout.splat_blocks {
            cancel.check()?;
            let base = block * LEVEL1_FPBO_BLOCK;
            let active = layout.count.saturating_sub(base).min(LEVEL1_FPBO_BLOCK);
            for lane in 0..active {
                let gid = base + lane;
                for c in 0..stride {
                    tile[lane * stride + c] = self.decode_sh_value_cell(gid, c)?;
                }
            }
            for lane in 0..active {
                let gid = base + lane;
                let dst = &mut features_sh[gid * stride..(gid + 1) * stride];
                dst.copy_from_slice(&tile[lane * stride..(lane + 1) * stride]);
            }
        }
        Ok(())
    }

    /// Decode packed Adam moments into full-capacity first/second rows.
    /// Geometry/DC occupy the leading 14 floats; higher SH follows.
    pub fn hydrate_adam_moments(
        &self,
        first: &mut [f32],
        second: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let layout = self.layout;
        let stride = layout.cells_per_splat;
        let d = 14 + stride;
        if first.len() != layout.capacity * d || second.len() != layout.capacity * d {
            return Err(error("adam", "moment buffers must be full-capacity rows"));
        }
        for gid in 0..layout.count {
            if gid.is_multiple_of(64) {
                cancel.check()?;
            }
            let row = gid * d;
            for (prim, attr) in [
                (0, NonShAdamAttr::Means),
                (1, NonShAdamAttr::Means),
                (2, NonShAdamAttr::Means),
                (0, NonShAdamAttr::Quats),
                (1, NonShAdamAttr::Quats),
                (2, NonShAdamAttr::Quats),
                (3, NonShAdamAttr::Quats),
                (0, NonShAdamAttr::Scales),
                (1, NonShAdamAttr::Scales),
                (2, NonShAdamAttr::Scales),
                (0, NonShAdamAttr::Opacities),
                (0, NonShAdamAttr::FeaturesDc),
                (1, NonShAdamAttr::FeaturesDc),
                (2, NonShAdamAttr::FeaturesDc),
            ]
            .into_iter()
            .enumerate()
            {
                let (g1, g2) = self.decode_non_sh_adam_g1g2(attr.1, gid, attr.0)?;
                first[row + prim] = g1;
                second[row + prim] = g2;
            }
            for c in 0..stride {
                let (g1, g2) = self.decode_sh_adam_g1g2(gid, c)?;
                first[row + 14 + c] = g1;
                second[row + 14 + c] = g2;
            }
        }
        // Inactive capacity rows stay zero (fresh lifecycle / padding contract).
        first[layout.count * d..].fill(0.0);
        second[layout.count * d..].fill(0.0);
        Ok(())
    }

    /// Commit model SH values + Adam moments into packed storage (tiled).
    /// On failure the transaction rolls back and retained packed is unchanged.
    pub fn commit_from_model_and_moments(
        &mut self,
        features_sh: &[f32],
        first: &[f32],
        second: &[f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        self.begin_transaction()
            .encode_model_and_moments(features_sh, first, second, cancel)
    }

    pub(crate) fn from_model_and_moments(
        layout: Level1StorageLayout,
        features_sh: &[f32],
        first: &[f32],
        second: &[f32],
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        Self::build_candidate(layout, cancel, |tx| {
            tx.encode_model_and_moments(features_sh, first, second, cancel)
        })
    }
}

impl Level1StorageTransaction<'_> {
    fn encode_model_and_moments(
        mut self,
        features_sh: &[f32],
        first: &[f32],
        second: &[f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let layout = self.storage.layout;
        let stride = layout.cells_per_splat;
        let d = 14 + stride;
        if features_sh.len() < layout.capacity * stride {
            return Err(error("sh_value", "features_sh shorter than layout"));
        }
        if first.len() != layout.capacity * d || second.len() != layout.capacity * d {
            return Err(error("adam", "moment buffers must be full-capacity rows"));
        }
        let mut sh_tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        let mut g1_tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        let mut g2_tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        let mut non_sh_g1 = vec![0.0f32; LEVEL1_FPBO_BLOCK * 4];
        let mut non_sh_g2 = vec![0.0f32; LEVEL1_FPBO_BLOCK * 4];
        for block in 0..layout.splat_blocks {
            cancel.check()?;
            let base = block * LEVEL1_FPBO_BLOCK;
            let active = layout.count.saturating_sub(base).min(LEVEL1_FPBO_BLOCK);
            for lane in 0..active {
                let gid = base + lane;
                let src = &features_sh[gid * stride..(gid + 1) * stride];
                sh_tile[lane * stride..(lane + 1) * stride].copy_from_slice(src);
                let row = gid * d;
                for c in 0..stride {
                    g1_tile[lane * stride + c] = first[row + 14 + c];
                    g2_tile[lane * stride + c] = second[row + 14 + c];
                }
            }
            self.encode_sh_value_block(block, &sh_tile[..active * stride], cancel)?;
            self.encode_sh_adam_block(
                block,
                &g1_tile[..active * stride],
                &g2_tile[..active * stride],
                cancel,
            )?;
            for (attr, prims, offset) in [
                (NonShAdamAttr::Means, 3usize, 0usize),
                (NonShAdamAttr::Quats, 4, 3),
                (NonShAdamAttr::Scales, 3, 7),
                (NonShAdamAttr::Opacities, 1, 10),
                (NonShAdamAttr::FeaturesDc, 3, 11),
            ] {
                let expect = active * prims;
                for lane in 0..active {
                    let gid = base + lane;
                    let row = gid * d;
                    for p in 0..prims {
                        let i = lane * prims + p;
                        non_sh_g1[i] = first[row + offset + p];
                        non_sh_g2[i] = second[row + offset + p];
                    }
                }
                self.encode_non_sh_adam_block(
                    attr,
                    block,
                    &non_sh_g1[..expect],
                    &non_sh_g2[..expect],
                    cancel,
                )?;
            }
        }
        self.commit(cancel)
    }
}

impl Level1QuantStorage {
    /// Build a packed candidate from a validated native-update readback.
    ///
    /// Reads parameters / Adam moments in 256-row tiles directly from the
    /// update buffer (no full-capacity `to_vec` of model or moment owners).
    /// On failure the live canonical store is untouched because this returns a
    /// fresh candidate rather than mutating `self`.
    pub fn candidate_from_native_update_readback(
        layout: Level1StorageLayout,
        packed_update: &[u8],
        d: usize,
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        let stride = layout.cells_per_splat;
        if d != 14 + stride {
            return Err(error(
                "level1_readback",
                "native update row width does not match level-1 SH stride",
            ));
        }
        let words = 4 * d + 4;
        let expect = layout
            .capacity
            .checked_mul(words)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("level1_readback", "update readback length overflow"))?;
        if packed_update.len() != expect && packed_update.len() != layout.count * words * 4 {
            return Err(error(
                "level1_readback",
                "native update readback length mismatch for level-1 pack",
            ));
        }
        Self::build_candidate(layout, cancel, |tx| {
            tx.encode_update_readback(packed_update, d, cancel)
        })
    }
}

impl Level1StorageTransaction<'_> {
    fn encode_update_readback(
        mut self,
        packed_update: &[u8],
        d: usize,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let layout = self.storage.layout;
        let stride = layout.cells_per_splat;
        let words = 4 * d + 4;
        let mut sh_tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        let mut g1_tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        let mut g2_tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        let mut non_sh_g1 = vec![0.0f32; LEVEL1_FPBO_BLOCK * 4];
        let mut non_sh_g2 = vec![0.0f32; LEVEL1_FPBO_BLOCK * 4];
        for block in 0..layout.count.div_ceil(LEVEL1_FPBO_BLOCK) {
            cancel.check()?;
            let base = block * LEVEL1_FPBO_BLOCK;
            let active = layout.count.saturating_sub(base).min(LEVEL1_FPBO_BLOCK);
            for lane in 0..active {
                let gid = base + lane;
                let row = gid * words;
                for c in 0..stride {
                    sh_tile[lane * stride + c] = read_update_f32(packed_update, row + 14 + c);
                    g1_tile[lane * stride + c] =
                        read_update_f32(packed_update, row + 2 * d + 14 + c);
                    g2_tile[lane * stride + c] =
                        read_update_f32(packed_update, row + 3 * d + 14 + c);
                }
            }
            self.encode_sh_value_block(block, &sh_tile[..active * stride], cancel)?;
            self.encode_sh_adam_block(
                block,
                &g1_tile[..active * stride],
                &g2_tile[..active * stride],
                cancel,
            )?;
            for (attr, prims, offset) in [
                (NonShAdamAttr::Means, 3usize, 0usize),
                (NonShAdamAttr::Quats, 4, 3),
                (NonShAdamAttr::Scales, 3, 7),
                (NonShAdamAttr::Opacities, 1, 10),
                (NonShAdamAttr::FeaturesDc, 3, 11),
            ] {
                let expect = active * prims;
                for lane in 0..active {
                    let gid = base + lane;
                    let row = gid * words;
                    for p in 0..prims {
                        let i = lane * prims + p;
                        non_sh_g1[i] = read_update_f32(packed_update, row + 2 * d + offset + p);
                        non_sh_g2[i] = read_update_f32(packed_update, row + 3 * d + offset + p);
                    }
                }
                self.encode_non_sh_adam_block(
                    attr,
                    block,
                    &non_sh_g1[..expect],
                    &non_sh_g2[..expect],
                    cancel,
                )?;
            }
        }
        self.commit(cancel)
    }
}

impl Level1QuantStorage {
    /// Decode this candidate's quantized SH into the parameter region of a
    /// native-update readback (256-row tiles). Call before identity/model
    /// publication so the published digest matches quantized endpoints.
    pub fn write_quantized_sh_into_update_readback(
        &self,
        packed_update: &mut [u8],
        d: usize,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        let layout = self.layout;
        let stride = layout.cells_per_splat;
        if d != 14 + stride {
            return Err(error(
                "level1_readback",
                "native update row width does not match level-1 SH stride",
            ));
        }
        let words = 4 * d + 4;
        let expect = layout
            .capacity
            .checked_mul(words)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("level1_readback", "update readback length overflow"))?;
        if packed_update.len() != expect && packed_update.len() != layout.count * words * 4 {
            return Err(error(
                "level1_readback",
                "native update readback length mismatch for SH hydrate",
            ));
        }
        let mut tile = vec![0.0f32; LEVEL1_FPBO_BLOCK * stride];
        for block in 0..layout.splat_blocks {
            cancel.check()?;
            let base = block * LEVEL1_FPBO_BLOCK;
            let active = layout.count.saturating_sub(base).min(LEVEL1_FPBO_BLOCK);
            for lane in 0..active {
                let gid = base + lane;
                for c in 0..stride {
                    tile[lane * stride + c] = self.decode_sh_value_cell(gid, c)?;
                }
            }
            for lane in 0..active {
                let gid = base + lane;
                let row = gid * words;
                for c in 0..stride {
                    write_update_f32(packed_update, row + 14 + c, tile[lane * stride + c]);
                }
            }
        }
        Ok(())
    }

    /// Replace this owner's packed bytes with a prepared candidate. Called only
    /// after native model/lifecycle publish; layout is fixed at construction.
    pub fn install_candidate(&mut self, candidate: Self) {
        debug_assert_eq!(self.layout, candidate.layout);
        debug_assert_eq!(self.bits, candidate.bits);
        *self = candidate;
    }
}

fn import_packed_chunks(
    source: &mut &[u8],
    destination: &mut [u8],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let (bytes, remaining) = source.split_at(destination.len());
    for (target, chunk) in destination
        .chunks_mut(64 * 1024)
        .zip(bytes.chunks(64 * 1024))
    {
        cancel.check()?;
        target.copy_from_slice(chunk);
    }
    *source = remaining;
    Ok(())
}

fn import_packed_bounds<const WIDTH: usize>(
    source: &mut &[u8],
    destination: &mut [[f32; WIDTH]],
    cancel: &CancelToken,
) -> Result<(), DomainError> {
    let (bytes, remaining) = source.split_at(std::mem::size_of_val(destination));
    for (block, (bounds, scalars)) in destination
        .iter_mut()
        .zip(bytes.chunks_exact(4 * WIDTH))
        .enumerate()
    {
        if block.is_multiple_of(256) {
            cancel.check()?;
        }
        for (bound, word) in bounds.iter_mut().zip(scalars.as_chunks::<4>().0) {
            *bound = f32::from_le_bytes(*word);
        }
        if bounds
            .as_chunks::<2>()
            .0
            .iter()
            .any(|pair| !q_finite(pair[0]) || !q_finite(pair[1]) || pair[0] > pair[1])
        {
            return Err(error(
                "level1_device_packed",
                "level-1 device bounds must be finite and ordered",
            ));
        }
    }
    *source = remaining;
    Ok(())
}

fn read_update_f32(packed: &[u8], word: usize) -> f32 {
    let at = word * 4;
    f32::from_le_bytes(packed[at..at + 4].try_into().expect("f32"))
}

fn write_update_f32(packed: &mut [u8], word: usize, v: f32) {
    let at = word * 4;
    packed[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonShAdamAttr {
    Means,
    Quats,
    Scales,
    Opacities,
    FeaturesDc,
}

/// Production-connected storage transaction: packed remains canonical until
/// commit; rollback restores the prior packed snapshot.
pub struct Level1StorageTransaction<'a> {
    storage: &'a mut Level1QuantStorage,
    snapshot: Option<StorageSnapshot>,
    committed: bool,
}

impl<'a> Level1StorageTransaction<'a> {
    pub fn storage(&self) -> &Level1QuantStorage {
        self.storage
    }

    /// Re-encode SH values for one FPBO block from transient f32 cells.
    /// `values` length is `active_in_block * cells_per_splat` in splat-major,
    /// cell-minor order for active lanes only (gid = block*256 + lane).
    pub fn encode_sh_value_block(
        &mut self,
        block: usize,
        values: &[f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if self.committed {
            return Err(error("level1_tx", "transaction already committed"));
        }
        let layout = self.storage.layout;
        if block >= layout.splat_blocks {
            return Err(error("sh_value", "SH value block out of range"));
        }
        let base_gid = block * LEVEL1_FPBO_BLOCK;
        let active = layout.count.saturating_sub(base_gid).min(LEVEL1_FPBO_BLOCK);
        let expect = active
            .checked_mul(layout.cells_per_splat)
            .ok_or_else(|| error("sh_value", "SH value encode length overflow"))?;
        if values.len() != expect {
            return Err(error(
                "sh_value",
                "SH value encode length does not match active block cells",
            ));
        }
        if values.iter().any(|v| !q_finite(*v)) {
            return Err(error("sh_value", "SH value encode requires finite values"));
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in values {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if active == 0 {
            lo = 0.0;
            hi = 0.0;
        }
        self.storage.sh_value_bounds[block] = [lo, hi];
        let mm = [lo, hi];
        for lane in 0..active {
            let row_start = lane * layout.cells_per_splat;
            write_sh_fpbo_row(
                &mut self.storage.sh_value_packed,
                base_gid + lane,
                layout.cells_per_splat,
                |cell| sh_value_u16_code(values[row_start + cell], mm),
            );
        }
        // Tail padding lanes inside the allocation stay zero; nothing reads them.
        Ok(())
    }

    pub fn encode_sh_adam_block(
        &mut self,
        block: usize,
        g1: &[f32],
        g2: &[f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if self.committed {
            return Err(error("level1_tx", "transaction already committed"));
        }
        let layout = self.storage.layout;
        if block >= layout.splat_blocks {
            return Err(error("sh_adam", "SH Adam block out of range"));
        }
        let base_gid = block * LEVEL1_FPBO_BLOCK;
        let active = layout.count.saturating_sub(base_gid).min(LEVEL1_FPBO_BLOCK);
        let expect = active
            .checked_mul(layout.cells_per_splat)
            .ok_or_else(|| error("sh_adam", "SH Adam encode length overflow"))?;
        if g1.len() != expect || g2.len() != expect {
            return Err(error(
                "sh_adam",
                "SH Adam encode length does not match active block cells",
            ));
        }
        if g1.iter().chain(g2.iter()).any(|v| !q_finite(*v)) {
            return Err(error("sh_adam", "SH Adam encode requires finite moments"));
        }
        let mut mm = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for i in 0..expect {
            let (u, log_s) = g1g2_to_us(g1[i], g2[i]);
            mm[0] = mm[0].min(u);
            mm[1] = mm[1].max(u);
            mm[2] = mm[2].min(log_s);
            mm[3] = mm[3].max(log_s);
        }
        if active == 0 {
            mm = [0.0; 4];
        }
        self.storage.sh_adam_bounds[block] = mm;
        for lane in 0..active {
            let row_start = lane * layout.cells_per_splat;
            write_sh_fpbo_row(
                &mut self.storage.sh_adam_packed,
                base_gid + lane,
                layout.cells_per_splat,
                |cell| {
                    let index = row_start + cell;
                    sh_adam_u8_pair_code(g1[index], g2[index], mm)
                },
            );
        }
        Ok(())
    }

    pub fn encode_non_sh_adam_block(
        &mut self,
        attr: NonShAdamAttr,
        block: usize,
        g1: &[f32],
        g2: &[f32],
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        cancel.check()?;
        if self.committed {
            return Err(error("level1_tx", "transaction already committed"));
        }
        let layout = self.storage.layout;
        let prims = self.storage.attr(attr).prims;
        if block >= layout.splat_blocks {
            return Err(error("non_sh_adam", "non-SH Adam block out of range"));
        }
        let base_gid = block * LEVEL1_FPBO_BLOCK;
        let active = layout.count.saturating_sub(base_gid).min(LEVEL1_FPBO_BLOCK);
        let expect = active
            .checked_mul(prims)
            .ok_or_else(|| error("non_sh_adam", "non-SH encode length overflow"))?;
        if g1.len() != expect || g2.len() != expect {
            return Err(error(
                "non_sh_adam",
                "non-SH Adam encode length does not match active block prims",
            ));
        }
        if g1.iter().chain(g2.iter()).any(|v| !q_finite(*v)) {
            return Err(error(
                "non_sh_adam",
                "non-SH Adam encode requires finite moments",
            ));
        }
        let mut mm = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for i in 0..expect {
            let (u, log_s) = g1g2_to_us(g1[i], g2[i]);
            mm[0] = mm[0].min(u);
            mm[1] = mm[1].max(u);
            mm[2] = mm[2].min(log_s);
            mm[3] = mm[3].max(log_s);
        }
        if active == 0 {
            mm = [0.0; 4];
        }
        {
            let state = self.storage.attr_mut(attr);
            state.bounds[block] = mm;
            for lane in 0..active {
                let gid = base_gid + lane;
                for p in 0..prims {
                    let i = lane * prims + p;
                    let idx = gid * prims + p;
                    encode_adam_u16_g1g2(&mut state.packed, idx, g1[i], g2[i], mm);
                }
            }
        }
        Ok(())
    }

    pub fn commit(mut self, cancel: &CancelToken) -> Result<(), DomainError> {
        cancel.check()?;
        self.committed = true;
        self.snapshot = None;
        Ok(())
    }

    pub fn rollback(mut self) {
        if let Some(snap) = self.snapshot.take() {
            self.storage.restore(snap);
        }
        self.committed = true;
    }
}

impl Drop for Level1StorageTransaction<'_> {
    fn drop(&mut self) {
        if !self.committed
            && let Some(snap) = self.snapshot.take()
        {
            self.storage.restore(snap);
        }
    }
}

fn g1g2_to_us(g1: f32, g2: f32) -> (f32, f32) {
    let sqrt_g2 = g2.max(0.0).sqrt();
    let u = g1 / (sqrt_g2 + ADAM_EPS);
    let log_s = (sqrt_g2.max(0.0) * (1.0 / ADAM_EPS)).ln_1p();
    (u, log_s)
}

fn us_to_g1g2(u: f32, log_s: f32) -> (f32, f32) {
    let sqrt_g2 = ADAM_EPS * log_s.exp_m1();
    (u * (sqrt_g2 + ADAM_EPS), sqrt_g2 * sqrt_g2)
}

fn decode_value_u16(packed: &[u8], idx: usize, mm: [f32; 2]) -> f32 {
    let mut lo = mm[0];
    let mut hi = mm[1];
    if !q_finite(lo) || !q_finite(hi) {
        lo = 0.0;
        hi = 0.0;
    }
    let off = idx * 2;
    let q = u16::from_le_bytes([packed[off], packed[off + 1]]) as f32;
    lo + (hi - lo) * (q * (1.0 / 65535.0))
}

fn sh_value_u16_code(v: f32, mm: [f32; 2]) -> u16 {
    let range = (mm[1] - mm[0]).max(VALUE_RANGE_EPS);
    q_clamp_code(65535.0 * (v - mm[0]) / range, 65535.0) as u16
}

fn decode_adam_u8_g1g2(packed: &[u8], idx: usize, mm: [f32; 4]) -> (f32, f32) {
    let mut m = mm;
    if !q_finite(m[0]) || !q_finite(m[1]) {
        m[0] = 0.0;
        m[1] = 0.0;
    }
    if !q_finite(m[2]) || !q_finite(m[3]) {
        m[2] = 0.0;
        m[3] = 0.0;
    }
    let off = idx * 2;
    let u_q = packed[off] as f32;
    let s_q = packed[off + 1] as f32;
    let u = m[0] + (m[1] - m[0]) * (u_q * (1.0 / 255.0));
    let log_s = m[2] + (m[3] - m[2]) * (s_q * (1.0 / 255.0));
    us_to_g1g2(u, log_s)
}

fn sh_adam_u8_pair_code(g1: f32, g2: f32, mm: [f32; 4]) -> u16 {
    let (u, log_s) = g1g2_to_us(g1, g2);
    let u_range = (mm[1] - mm[0]).max(ADAM_EPS);
    let s_range = (mm[3] - mm[2]).max(ADAM_EPS);
    let u_q = q_clamp_code(255.0 * (u - mm[0]) / u_range, 255.0) as u8;
    let s_q = q_clamp_code(255.0 * (log_s - mm[2]) / s_range, 255.0) as u8;
    u16::from_le_bytes([u_q, s_q])
}

fn decode_adam_u16_g1g2(packed: &[u8], idx: usize, mm: [f32; 4]) -> (f32, f32) {
    let mut m = mm;
    if !q_finite(m[0]) || !q_finite(m[1]) {
        m[0] = 0.0;
        m[1] = 0.0;
    }
    if !q_finite(m[2]) || !q_finite(m[3]) {
        m[2] = 0.0;
        m[3] = 0.0;
    }
    let off = idx * 4;
    let u_q = u16::from_le_bytes([packed[off], packed[off + 1]]) as f32;
    let s_q = u16::from_le_bytes([packed[off + 2], packed[off + 3]]) as f32;
    let u = m[0] + (m[1] - m[0]) * (u_q * (1.0 / 65535.0));
    let log_s = m[2] + (m[3] - m[2]) * (s_q * (1.0 / 65535.0));
    us_to_g1g2(u, log_s)
}

fn encode_adam_u16_g1g2(packed: &mut [u8], idx: usize, g1: f32, g2: f32, mm: [f32; 4]) {
    let (u, log_s) = g1g2_to_us(g1, g2);
    let u_range = (mm[1] - mm[0]).max(ADAM_EPS);
    let s_range = (mm[3] - mm[2]).max(ADAM_EPS);
    let u_q = q_clamp_code(65535.0 * (u - mm[0]) / u_range, 65535.0) as u16;
    let s_q = q_clamp_code(65535.0 * (log_s - mm[2]) / s_range, 65535.0) as u16;
    let off = idx * 4;
    let ub = u_q.to_le_bytes();
    let sb = s_q.to_le_bytes();
    packed[off] = ub[0];
    packed[off + 1] = ub[1];
    packed[off + 2] = sb[0];
    packed[off + 3] = sb[1];
}

/// Narrow default level-1 fused admission for B1 owner training.
///
/// Accepts only `quantization_level=0` or the real default fused layout:
/// `quantization_level=1` + `use_fused_proj_bwd_optim=true` with inactive
/// progressive. Appearance/PPISP is admitted separately by FT4 gates and uses
/// the FT6 render→loss FP16 seam. Resolved batch must be 1 (enforced by the
/// owner after [`crate::resolve_native_train_batch_size`]). Unsupported variants
/// keep precise rejects without rewriting the requested fused/quant flags.
pub fn admit_level1_quant_training(config: &TrainConfig) -> Result<(), DomainError> {
    if config.quantization_level == 0 {
        return Ok(());
    }
    if config.quantization_level != 1 {
        return Err(error(
            "quantization_level",
            "quantization_level must be 0 or 1",
        ));
    }
    if !config.use_fused_proj_bwd_optim {
        return Err(unimplemented(
            "quantization_level",
            "quantization_level=1 requires use_fused_proj_bwd_optim=true (default fused layout)",
        ));
    }
    crate::admit_native_progressive_splat_budget(config)?;
    if config.max_train_batch_size > 1 {
        return Err(unimplemented(
            "max_train_batch_size",
            "q1 fused owner path admits only B1 (max_train_batch_size must be <=1 when set)",
        ));
    }
    let bits = Level1BitDepths::resolve(1)?;
    if !bits.is_default_level1_fused_storage() {
        return Err(error(
            "quantization_level",
            "q1 fused owner path requires default level-1 fused bit depths",
        ));
    }
    Ok(())
}

/// Owner-resolved B1 gate for the narrow q1 fused path.
pub fn admit_level1_quant_batch(batch: usize) -> Result<(), DomainError> {
    if batch == 1 {
        Ok(())
    } else {
        Err(unimplemented(
            "train_batch_size",
            "q1 fused owner path admits only B1 (resolved batch must be 1)",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirula_core::TrainConfig;

    fn layout(capacity: usize, count: usize, sh_degree: u32) -> Level1StorageLayout {
        let num_sh = (sh_degree * (sh_degree + 2)) as usize;
        Level1StorageLayout::try_new(capacity, count, num_sh).unwrap()
    }

    #[test]
    fn level1_bit_depths_match_trainer_core() {
        let z = Level1BitDepths::resolve(0).unwrap();
        assert_eq!(
            (
                z.sh_optim_bits,
                z.sh_value_bits,
                z.non_sh_optim_bits,
                z.image_bits
            ),
            (32, 32, 32, 32)
        );
        let o = Level1BitDepths::resolve(1).unwrap();
        assert!(o.is_default_level1_fused_storage());
        assert!(Level1BitDepths::resolve(2).is_err());
    }

    #[test]
    fn sh_fpbo_tail_padding_and_block_boundaries() {
        // SH3 => 15 float3 cells => R=45, padded cells/splat = 46.
        let n = 257usize;
        let num_sh = 15u64;
        let cells = sh_fpbo_cells(n as u64, num_sh).unwrap();
        assert_eq!(cells, 2 * 256 * 46);
        assert_eq!(sh_fpbo_bounds_count(n as u64), 2);
        assert_eq!(sh_fpbo_bounds_count(256), 1);
        assert_eq!(sh_fpbo_cells(256, num_sh).unwrap(), 256 * 46);
        let l = layout(n, n, 3);
        assert_eq!(l.sh_fpbo_cells, cells as usize);
        assert_eq!(l.splat_blocks, 2);
        // Odd R leaves one unused cell slot per splat in the word padding.
        assert_eq!(l.cells_per_splat, 45);
        let padded_per = ((45 + 1) >> 1) * 2;
        assert_eq!(padded_per, 46);
        assert_eq!(sh_fpbo_cell_index(256, 44, 45), 23_040);
        assert_eq!(sh_fpbo_cell_index(99_999_999, 44, 45), 4_599_999_998);
    }

    #[test]
    fn sh_fpbo_word_bytes_match_transposed_q1_layout() {
        let layout = Level1StorageLayout::try_new(258, 257, 1).unwrap();
        let mut storage = Level1QuantStorage::try_new(layout).unwrap();
        let cancel = CancelToken::new();
        let mut values = vec![0.0; 768];
        let mut g1 = vec![0.0; 768];
        let mut g2 = vec![0.0; 768];
        let eps_squared = ADAM_EPS * ADAM_EPS;
        values[765..].copy_from_slice(&[-1.0, 0.0, 1.0]);
        g1[765..].copy_from_slice(&[-ADAM_EPS, 0.0, 2.0 * ADAM_EPS]);
        g2[767] = eps_squared;

        let mut tx = storage.begin_transaction();
        tx.encode_sh_value_block(0, &values, &cancel).unwrap();
        tx.encode_sh_adam_block(0, &g1, &g2, &cancel).unwrap();
        tx.encode_sh_value_block(1, &[-1.0, 1.0, 0.0], &cancel)
            .unwrap();
        tx.encode_sh_adam_block(
            1,
            &[-ADAM_EPS, 2.0 * ADAM_EPS, 0.0],
            &[0.0, eps_squared, 0.0],
            &cancel,
        )
        .unwrap();
        tx.commit(&cancel).unwrap();

        assert_eq!(storage.sh_value_packed().len(), 4096);
        assert_eq!(storage.sh_adam_packed().len(), 4096);
        assert_eq!(storage.sh_value_bounds(), &[[-1.0, 1.0]; 2]);
        for (word, expected_value, expected_adam) in [
            (255, [0, 0, 0, 128], [0, 0, 128, 0]),
            (511, [255, 255, 0, 0], [255, 255, 0, 0]),
            (512, [0, 0, 255, 255], [0, 0, 255, 255]),
            (513, [0; 4], [0; 4]),
            (768, [0, 128, 0, 0], [128, 0, 0, 0]),
            (769, [0; 4], [0; 4]),
        ] {
            let offset = word * 4;
            assert_eq!(
                storage.sh_value_packed()[offset..offset + 4],
                expected_value
            );
            assert_eq!(storage.sh_adam_packed()[offset..offset + 4], expected_adam);
        }
    }

    #[test]
    fn sh_value_scale_and_endpoints() {
        let mut storage = Level1QuantStorage::try_new(layout(4, 4, 1)).unwrap();
        let cells = storage.layout.cells_per_splat;
        let mut values = vec![0.0f32; 4 * cells];
        // Distinct per-splat scales inside one block.
        for gid in 0..4 {
            for c in 0..cells {
                values[gid * cells + c] = (gid as f32) * 0.25 + (c as f32) * 0.01;
            }
        }
        let cancel = CancelToken::new();
        let mut tx = storage.begin_transaction();
        tx.encode_sh_value_block(0, &values, &cancel).unwrap();
        tx.commit(&cancel).unwrap();
        let lo = storage.sh_value_bounds()[0][0];
        let hi = storage.sh_value_bounds()[0][1];
        assert!(lo < hi);
        // Endpoints decode exactly.
        let mut saw_lo = false;
        let mut saw_hi = false;
        for gid in 0..4 {
            for c in 0..cells {
                let v = storage.decode_sh_value_cell(gid, c).unwrap();
                let src = values[gid * cells + c];
                if (src - lo).abs() < 1e-7 {
                    assert!((v - lo).abs() < 1e-6);
                    saw_lo = true;
                }
                if (src - hi).abs() < 1e-7 {
                    assert!((v - hi).abs() < 1e-6);
                    saw_hi = true;
                }
                assert!((v - src).abs() <= (hi - lo) / 65535.0 + 1e-5);
            }
        }
        assert!(saw_lo && saw_hi);
        // Packed bytes are not a rounded-FP32 mirror: length is FPBO cells*2.
        assert_eq!(
            storage.sh_value_packed().len(),
            storage.layout.sh_fpbo_cells * 2
        );
        assert_ne!(storage.sh_value_packed().len(), 4 * cells * 4);
    }

    #[test]
    fn non_sh_and_sh_adam_roundtrip_scale() {
        let mut storage = Level1QuantStorage::try_new(layout(3, 3, 1)).unwrap();
        let cancel = CancelToken::new();
        let cells = storage.layout.cells_per_splat;
        let mut g1 = vec![0.0f32; 3 * cells];
        let mut g2 = vec![0.0f32; 3 * cells];
        for i in 0..g1.len() {
            g1[i] = 0.01 * (i as f32 + 1.0);
            g2[i] = 1e-6 * (i as f32 + 1.0) * (i as f32 + 1.0);
        }
        {
            let mut tx = storage.begin_transaction();
            tx.encode_sh_adam_block(0, &g1, &g2, &cancel).unwrap();
            let means_g1 = [0.1f32, -0.2, 0.05, 0.3, -0.1, 0.0, 0.25, 0.15, -0.05];
            let means_g2 = [1e-4f32, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 9e-4];
            tx.encode_non_sh_adam_block(NonShAdamAttr::Means, 0, &means_g1, &means_g2, &cancel)
                .unwrap();
            tx.commit(&cancel).unwrap();
        }
        for gid in 0..3 {
            for c in 0..cells {
                let (d1, d2) = storage.decode_sh_adam_g1g2(gid, c).unwrap();
                assert!(d1.is_finite() && d2.is_finite() && d2 >= 0.0);
            }
            for p in 0..3 {
                let (d1, d2) = storage
                    .decode_non_sh_adam_g1g2(NonShAdamAttr::Means, gid, p)
                    .unwrap();
                assert!(d1.is_finite() && d2.is_finite() && d2 >= 0.0);
            }
        }
    }

    fn varied_sh_values(count: usize, cells: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut values = vec![0.0f32; count * cells];
        for gid in 0..count {
            for c in 0..cells {
                values[gid * cells + c] = bias + scale * ((gid * cells + c) as f32);
            }
        }
        values
    }

    #[test]
    fn transaction_rollback_restores_packed() {
        let mut storage = Level1QuantStorage::try_new(layout(2, 2, 1)).unwrap();
        let cancel = CancelToken::new();
        let cells = storage.layout.cells_per_splat;
        let first = varied_sh_values(2, cells, 0.1, 1.0);
        {
            let mut tx = storage.begin_transaction();
            tx.encode_sh_value_block(0, &first, &cancel).unwrap();
            tx.commit(&cancel).unwrap();
        }
        let before = storage.sh_value_packed().to_vec();
        let before_bounds = storage.sh_value_bounds().to_vec();
        assert!(
            before.iter().any(|b| *b != 0),
            "varied encode must touch packed"
        );
        {
            let mut tx = storage.begin_transaction();
            let second = varied_sh_values(2, cells, -0.2, -3.0);
            tx.encode_sh_value_block(0, &second, &cancel).unwrap();
            assert_ne!(tx.storage().sh_value_packed(), before.as_slice());
            assert_ne!(tx.storage().sh_value_bounds(), before_bounds.as_slice());
            tx.rollback();
        }
        assert_eq!(storage.sh_value_packed(), before.as_slice());
        assert_eq!(storage.sh_value_bounds(), before_bounds.as_slice());
    }

    #[test]
    fn drop_without_commit_rollbacks() {
        let mut storage = Level1QuantStorage::try_new(layout(2, 2, 1)).unwrap();
        let cancel = CancelToken::new();
        let cells = storage.layout.cells_per_splat;
        let first = varied_sh_values(2, cells, 0.05, 0.5);
        {
            let mut tx = storage.begin_transaction();
            tx.encode_sh_value_block(0, &first, &cancel).unwrap();
            tx.commit(&cancel).unwrap();
        }
        let before = storage.sh_value_packed().to_vec();
        let before_bounds = storage.sh_value_bounds().to_vec();
        {
            let mut tx = storage.begin_transaction();
            let second = varied_sh_values(2, cells, 0.3, 9.0);
            tx.encode_sh_value_block(0, &second, &cancel).unwrap();
            // drop without commit
            drop(tx);
        }
        assert_eq!(storage.sh_value_packed(), before.as_slice());
        assert_eq!(storage.sh_value_bounds(), before_bounds.as_slice());
    }

    #[test]
    fn two_step_packed_state() {
        let mut storage = Level1QuantStorage::try_new(layout(2, 2, 1)).unwrap();
        let cancel = CancelToken::new();
        let cells = storage.layout.cells_per_splat;
        let step0 = varied_sh_values(2, cells, 0.02, 0.0);
        {
            let mut tx = storage.begin_transaction();
            tx.encode_sh_value_block(0, &step0, &cancel).unwrap();
            let mut g1 = vec![0.0f32; 2 * cells];
            let mut g2 = vec![0.0f32; 2 * cells];
            for i in 0..g1.len() {
                g1[i] = 0.01 * (i as f32 + 1.0);
                g2[i] = 1e-6 * (i as f32 + 1.0);
            }
            tx.encode_sh_adam_block(0, &g1, &g2, &cancel).unwrap();
            tx.commit(&cancel).unwrap();
        }
        let after0_packed = storage.sh_value_packed().to_vec();
        let after0_bounds = storage.sh_value_bounds().to_vec();
        let after0_adam = storage.sh_adam_packed().to_vec();
        let after0_adam_bounds = storage.sh_adam_bounds().to_vec();
        // Step 1: decode transient, apply a finite non-uniform shift, re-encode.
        let mut transient = Vec::with_capacity(2 * cells);
        for gid in 0..2 {
            for c in 0..cells {
                transient
                    .push(storage.decode_sh_value_cell(gid, c).unwrap() + 0.1 * (c as f32 + 1.0));
            }
        }
        {
            let mut tx = storage.begin_transaction();
            tx.encode_sh_value_block(0, &transient, &cancel).unwrap();
            let mut g1 = vec![0.0f32; 2 * cells];
            let mut g2 = vec![0.0f32; 2 * cells];
            for i in 0..g1.len() {
                // Non-affine vs step0 so relative (u, log_s) codes move.
                g1[i] = 0.02 * (i as f32 + 1.0) * if i % 2 == 0 { 1.0 } else { -0.5 };
                g2[i] = 2e-5 * ((i as f32 + 1.0).powi(2));
            }
            tx.encode_sh_adam_block(0, &g1, &g2, &cancel).unwrap();
            tx.commit(&cancel).unwrap();
        }
        let after1_packed = storage.sh_value_packed().to_vec();
        let after1_bounds = storage.sh_value_bounds().to_vec();
        assert_ne!(after0_packed, after1_packed);
        assert_ne!(after0_bounds, after1_bounds);
        assert_ne!(after0_adam_bounds, storage.sh_adam_bounds());
        assert_ne!(after0_adam, storage.sh_adam_packed());
        // Step 2 continues from packed state, not from a silent FP32 owner.
        // A uniform shift can keep codes identical; change the shape so packed
        // bytes and bounds both move.
        let mut transient2 = Vec::with_capacity(2 * cells);
        for gid in 0..2 {
            for c in 0..cells {
                let v = storage.decode_sh_value_cell(gid, c).unwrap();
                transient2.push(v * 1.5 + 0.05 * (gid + c + 1) as f32);
            }
        }
        {
            let mut tx = storage.begin_transaction();
            tx.encode_sh_value_block(0, &transient2, &cancel).unwrap();
            tx.commit(&cancel).unwrap();
        }
        assert_ne!(storage.sh_value_packed(), after1_packed.as_slice());
        assert_ne!(storage.sh_value_bounds(), after1_bounds.as_slice());
        let v = storage.decode_sh_value_cell(0, 0).unwrap();
        assert!(v.is_finite() && v > 0.05);
    }

    #[test]
    fn precise_q1_admission_rejection() {
        let missing_fused = TrainConfig {
            quantization_level: 1,
            use_fused_proj_bwd_optim: false,
            ..Default::default()
        };
        let err = admit_level1_quant_training(&missing_fused).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        assert!(
            err.message().contains("use_fused_proj_bwd_optim=true"),
            "{}",
            err.message()
        );
        let admitted = TrainConfig {
            quantization_level: 1,
            use_fused_proj_bwd_optim: true,
            progressive_resolution: false,
            progressive_splat_budget: true,
            use_ppisp: false,
            use_bilateral_grid: false,
            use_bilateral_grid_for_geometry: false,
            max_train_batch_size: 1,
            ..Default::default()
        };
        admit_level1_quant_training(&admitted).unwrap();
        let active_progression = TrainConfig {
            progressive_resolution: true,
            ..admitted
        };
        let err = admit_level1_quant_training(&active_progression).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnimplementedOption);
        assert_eq!(
            err.context_value(ContextKey::Field),
            Some("progressive_resolution")
        );
        admit_level1_quant_batch(1).unwrap();
        let batch_err = admit_level1_quant_batch(2).unwrap_err();
        assert_eq!(batch_err.code(), ErrorCode::UnimplementedOption);
        assert!(
            batch_err.message().contains("B1"),
            "{}",
            batch_err.message()
        );
        let cfg0 = TrainConfig {
            quantization_level: 0,
            ..Default::default()
        };
        admit_level1_quant_training(&cfg0).unwrap();
    }

    #[test]
    fn encode_rejects_wrong_length_and_non_finite() {
        let mut storage = Level1QuantStorage::try_new(layout(2, 2, 1)).unwrap();
        let cells = storage.layout.cells_per_splat;
        let cancel = CancelToken::new();
        let mut tx = storage.begin_transaction();
        let err = tx.encode_sh_value_block(0, &[1.0], &cancel).unwrap_err();
        assert!(err.message().contains("length"), "{}", err.message());
        let bad = vec![f32::NAN; 2 * cells];
        let err = tx.encode_sh_value_block(0, &bad, &cancel).unwrap_err();
        assert!(err.message().contains("finite"), "{}", err.message());
        tx.rollback();
    }

    #[test]
    fn update_readback_candidate_packs_by_tiles_and_cancel_leaves_live_untouched() {
        use spirula_core::CancelReason;
        let layout = layout(800, LEVEL1_FPBO_BLOCK + 1, 3);
        let d = 14 + layout.cells_per_splat;
        let words = 4 * d + 4;
        let mut packed = vec![0u8; layout.capacity * words * 4];
        let mut features_sh = vec![0.0; layout.capacity * layout.cells_per_splat];
        let mut first = vec![0.0; layout.capacity * d];
        let mut second = vec![0.0; layout.capacity * d];
        for gid in 0..layout.count {
            let row = gid * words;
            for cell in 0..layout.cells_per_splat {
                let value = 0.01 * (gid + cell + 1) as f32;
                features_sh[gid * layout.cells_per_splat + cell] = value;
                write_update_f32(&mut packed, row + 14 + cell, value);
            }
            for cell in 0..d {
                let offset = gid * d + cell;
                first[offset] = 0.0001 * ((gid % 13) as f32 - 6.0) * (cell + 1) as f32;
                second[offset] = 1e-6 * (gid + cell) as f32;
                write_update_f32(&mut packed, row + 2 * d + cell, first[offset]);
                write_update_f32(&mut packed, row + 3 * d + cell, second[offset]);
            }
        }
        packed[layout.count * words * 4..].fill(0xff);
        let cancel = CancelToken::new();
        let live = Level1QuantStorage::try_new(layout).unwrap();
        let before = live.sh_value_packed().to_vec();
        let stopped = CancelToken::new();
        stopped.request(CancelReason::User);
        let err =
            Level1QuantStorage::candidate_from_native_update_readback(layout, &packed, d, &stopped)
                .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Canceled);
        assert_eq!(live.sh_value_packed(), before.as_slice());
        let candidate =
            Level1QuantStorage::candidate_from_native_update_readback(layout, &packed, d, &cancel)
                .unwrap();
        let reference = Level1QuantStorage::from_model_and_moments(
            layout,
            &features_sh,
            &first,
            &second,
            &cancel,
        )
        .unwrap();
        let active_prefix = &packed[..layout.count * words * 4];
        let compact = Level1QuantStorage::candidate_from_native_update_readback(
            layout,
            active_prefix,
            d,
            &cancel,
        )
        .unwrap();
        let assert_bounds_equal = |actual: &[f32], expected: &[f32]| {
            assert!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(expected.iter().map(|value| value.to_bits()))
            );
        };
        for actual in [&candidate, &compact] {
            assert_eq!(actual.sh_value_packed(), reference.sh_value_packed());
            assert_eq!(actual.sh_adam_packed(), reference.sh_adam_packed());
            assert_bounds_equal(
                actual.sh_value_bounds().as_flattened(),
                reference.sh_value_bounds().as_flattened(),
            );
            assert_bounds_equal(
                actual.sh_adam_bounds().as_flattened(),
                reference.sh_adam_bounds().as_flattened(),
            );
            for attr in [
                NonShAdamAttr::Means,
                NonShAdamAttr::Quats,
                NonShAdamAttr::Scales,
                NonShAdamAttr::Opacities,
                NonShAdamAttr::FeaturesDc,
            ] {
                let actual = actual.attr(attr);
                let expected = reference.attr(attr);
                assert_eq!(actual.packed, expected.packed);
                assert_bounds_equal(actual.bounds.as_flattened(), expected.bounds.as_flattened());
            }
        }
        assert_ne!(candidate.sh_value_packed(), before.as_slice());
        candidate
            .write_quantized_sh_into_update_readback(&mut packed, d, &cancel)
            .unwrap();
        for gid in 0..layout.count {
            for c in 0..layout.cells_per_splat {
                let q = read_update_f32(&packed, gid * words + 14 + c);
                let decoded = candidate.decode_sh_value_cell(gid, c).unwrap();
                assert_eq!(q.to_bits(), decoded.to_bits());
            }
        }
        let mut live = live;
        live.install_candidate(candidate);
        assert_ne!(live.sh_value_packed(), before.as_slice());
    }

    #[test]
    fn bounds_account_retained_and_transient() {
        let l = layout(300, 257, 3);
        let b = Level1StorageBounds::for_layout(l).unwrap();
        assert!(b.retained_bytes > 0);
        assert_eq!(b.candidate_allocation_bytes, b.retained_bytes);
        assert!(b.tile_staging_bytes > 0);
        assert!(b.decode_transient_bytes > 0);
        assert!(
            b.host_peak_bytes
                >= b.retained_bytes + b.candidate_allocation_bytes + b.tile_staging_bytes
        );
        let storage = Level1QuantStorage::try_new(l).unwrap();
        assert_eq!(storage.retained_host_bytes(), b.retained_bytes);
    }
}
