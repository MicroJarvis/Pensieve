//! P2-F04: narrow compute shader / pipeline key / cache / dispatch.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use spirula_core::{ContextKey, DomainError, ErrorCode, UserAction};

use crate::context::{ContextGeneration, ContextId, ContextStatus, GpuContext};
use crate::resource::{
    BufferHandle, COPY_BUFFER_ALIGNMENT, GpuBuffer, check_copy_buffer_align, wgpu_scoped,
};

/// Embedded affine-u32 WGSL (`shaders/affine-u32.wgsl`; header name matches path).
pub const AFFINE_U32_WGSL: &str = include_str!("../shaders/affine-u32.wgsl");
pub const AFFINE_U32_NAME: &str = "affine-u32";
pub const AFFINE_U32_VERSION: u32 = 1;
pub const AFFINE_U32_ENTRY: &str = "main";
/// Default / primary affine bind-layout epoch (same ABI as v2).
pub const AFFINE_U32_BIND_LAYOUT_VERSION: u32 = 1;
/// Second supported epoch: identical binding ABI; exists so key-field
/// `bind_layout_version` changes produce a real cache miss / new pipeline id.
pub const AFFINE_U32_BIND_LAYOUT_VERSION_V2: u32 = 2;
pub const AFFINE_U32_WORKGROUP_SIZE: u32 = 64;
/// Bound size for affine `Params` uniform (narrow range; not entire buffer).
pub const AFFINE_U32_PARAMS_BYTES: u64 = 16;

/// P2-F04 narrow affine ABI supports exactly these layout epochs (not a
/// general layout registry). Unsupported versions → typed reject.
pub fn affine_bind_layout_supported(version: u32) -> bool {
    version == AFFINE_U32_BIND_LAYOUT_VERSION || version == AFFINE_U32_BIND_LAYOUT_VERSION_V2
}

fn uses_resident_render_input(family: &str, entry: &str) -> bool {
    matches!(
        (family, entry),
        (
            "projection-tiles",
            "project_resident"
                | "projection_device_metadata"
                | "projection_reduce_compact_metadata"
                | "scan_tile_counts"
                | "emit_tile_offsets"
        ) | ("view-color", "view_color_resident" | "view_color_projected")
            | ("native-update", "native_update_device_radii")
            | ("projection-vjp", "parameter_vjp_resident")
            | ("sort-raster", "keys_resident")
            | ("compositing", "pack_resident")
            | ("compositing", "composite_saved" | "composite_saved_macro")
            | ("raster-vjp", "raster_vjp_saved" | "raster_vjp_tile")
            | ("native-pixel-adjoint", "rgb" | "ssim" | "compact_metrics")
            | ("native-loss-images", "pack" | "pack_rgb8")
            | (
                "native-appearance-forward",
                "forward"
                    | "diagnose"
                    | "replay"
                    | "ppisp_vjp_pixels"
                    | "ppisp_vjp_reduce"
                    | "appearance_adagrad"
            )
    )
}

fn render_uniform_bytes(family: &str, entry: &str) -> u64 {
    match (family, entry) {
        ("native-update", _) => 128,
        ("native-refinement", _) => 64,
        ("native-appearance-forward", _) => 112,
        ("native-ssim-bt" | "native-multiscale", _) => 64,
        (
            "view-color",
            "view_color_projected" | "view_color_projected_raster" | "view_color_compact_raster",
        ) => 48,
        _ => AFFINE_U32_PARAMS_BYTES,
    }
}

fn native_grid_vjp(family: &str, entry: &str) -> bool {
    family == "native-appearance-forward"
        && matches!(
            entry,
            "grid_vjp_pixels"
                | "grid_vjp_8"
                | "grid_vjp_16"
                | "grid_vjp_reduce"
                | "import_loss_adjoint"
                | "export_raster_adjoint"
        )
}

static NEXT_PIPELINE_ID: AtomicU64 = AtomicU64::new(1);

pub struct SortRadixDispatch<'a> {
    pub pipeline: &'a ComputePipelineHandle,
    pub params: &'a BufferHandle,
    pub reverse: bool,
    pub invocations: u32,
}

fn shader_err(msg: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::ShaderFailed, msg)
        .expect("non-empty")
        .with_user_action(UserAction::CorrectInput)
}

fn inp(msg: impl Into<String>, field: &str) -> DomainError {
    DomainError::try_new(ErrorCode::InvalidArgument, msg)
        .expect("non-empty")
        .with_user_action(UserAction::CorrectInput)
        .with_context(ContextKey::Field, field)
        .expect("field")
}

fn range_err(msg: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::ValueOutOfRange, msg)
        .expect("non-empty")
        .with_user_action(UserAction::CorrectInput)
}

fn folded_sort_workgroups(groups: u32, dimension_limit: u32) -> Option<(u32, u32)> {
    if groups == 0 || dimension_limit == 0 {
        return None;
    }
    let rows = groups.div_ceil(dimension_limit);
    let columns = groups.div_ceil(rows);
    let dispatch_groups = u64::from(columns) * u64::from(rows);
    if rows > dimension_limit || dispatch_groups * 64 > u64::from(u32::MAX) + 1 {
        return None;
    }
    Some((columns, rows))
}

#[cfg(test)]
mod sort_dispatch_tests {
    use super::folded_sort_workgroups;

    #[test]
    fn folds_across_rows_without_overflow_or_exceeding_device_axes() {
        assert_eq!(folded_sort_workgroups(65_535, 65_535), Some((65_535, 1)));
        assert_eq!(folded_sort_workgroups(65_536, 65_535), Some((32_768, 2)));
        assert_eq!(folded_sort_workgroups(125_000, 65_535), Some((62_500, 2)));
        assert_eq!(folded_sort_workgroups(129, 8), None);
        assert_eq!(folded_sort_workgroups(0, 65_535), None);
        assert_eq!(folded_sort_workgroups(1, 0), None);
        assert_eq!(folded_sort_workgroups(u32::MAX.div_ceil(64), 65_535), None);
    }
}

fn gpu_lost(msg: impl Into<String>) -> DomainError {
    DomainError::try_new(ErrorCode::DeviceLost, msg)
        .expect("non-empty")
        .with_user_action(UserAction::RecreateDevice)
}

/// CPU reference for the affine-u32 kernel.
pub fn cpu_affine_u32(input: &[u32], scale: u32, bias: u32, mode: u32) -> Vec<u32> {
    input
        .iter()
        .map(|&x| x.wrapping_mul(scale).wrapping_add(bias).wrapping_add(mode))
        .collect()
}

/// 16-byte uniform params matching `shaders/affine-u32.wgsl` `Params`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineU32Params {
    pub scale: u32,
    pub bias: u32,
    pub count: u32,
    pub _pad: u32,
}

impl AffineU32Params {
    pub fn new(scale: u32, bias: u32, count: u32) -> Self {
        Self {
            scale,
            bias,
            count,
            _pad: 0,
        }
    }

    pub fn as_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.scale.to_le_bytes());
        out[4..8].copy_from_slice(&self.bias.to_le_bytes());
        out[8..12].copy_from_slice(&self.count.to_le_bytes());
        out[12..16].copy_from_slice(&self._pad.to_le_bytes());
        out
    }
}

/// Parsed `// spirula-shader: <name> version: <n>` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderHeader {
    pub name: String,
    pub version: u32,
}

pub fn parse_shader_header(source: &str) -> Result<ShaderHeader, DomainError> {
    let first = source
        .lines()
        .next()
        .ok_or_else(|| shader_err("empty shader source"))?;
    let rest = first
        .strip_prefix("// spirula-shader:")
        .ok_or_else(|| {
            shader_err("shader first line must be '// spirula-shader: <name> version: <n>'")
        })?
        .trim();
    let mut parts = rest.split_whitespace();
    let name = parts
        .next()
        .ok_or_else(|| shader_err("missing shader name in header"))?
        .to_owned();
    if parts.next() != Some("version:") {
        return Err(shader_err("shader header missing 'version:' token"));
    }
    let version: u32 = parts
        .next()
        .ok_or_else(|| shader_err("shader header missing version number"))?
        .parse()
        .map_err(|_| shader_err("shader version must be an integer"))?;
    if !name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(shader_err(
            "shader name must be lowercase kebab (ascii alnum/dash)",
        ));
    }
    Ok(ShaderHeader { name, version })
}

fn source_digest(source: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut h);
    h.finish()
}

/// Sorted override constants (name → u32) included in the pipeline key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpecConstants {
    pub values: Vec<(String, u32)>,
}

impl SpecConstants {
    pub fn empty() -> Self {
        Self { values: Vec::new() }
    }

    pub fn single(name: &str, value: u32) -> Self {
        Self {
            values: vec![(name.to_owned(), value)],
        }
    }

    pub fn sorted(mut self) -> Self {
        self.values.sort_by(|a, b| a.0.cmp(&b.0));
        self
    }
}

/// Cache key: any field change must miss.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub shader_name: String,
    pub shader_version: u32,
    pub entry_point: String,
    pub spec: SpecConstants,
    pub bind_layout_version: u32,
}

#[derive(Debug, Clone)]
pub struct ComputePipelineDesc {
    pub source: String,
    pub entry_point: String,
    pub spec: SpecConstants,
    pub bind_layout_version: u32,
    pub label: crate::resource::ResourceLabel,
}

#[derive(Clone)]
pub struct ComputePipelineHandle {
    inner: Arc<PipelineInner>,
}

impl std::fmt::Debug for ComputePipelineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputePipelineHandle")
            .field("id", &self.inner.id)
            .field("context_id", &self.inner.context_id)
            .field("generation", &self.inner.generation)
            .field("key", &self.inner.key)
            .finish()
    }
}

struct PipelineInner {
    context_id: ContextId,
    generation: ContextGeneration,
    id: u64,
    key: PipelineKey,
    source_digest: u64,
    tile_emission_source: Option<Box<str>>,
    #[allow(dead_code)]
    cache: Arc<Mutex<PipelineCache>>,
}

impl ComputePipelineHandle {
    pub fn context_id(&self) -> ContextId {
        self.inner.context_id
    }
    pub fn generation(&self) -> ContextGeneration {
        self.inner.generation
    }
    pub fn id(&self) -> u64 {
        self.inner.id
    }
    pub fn key(&self) -> &PipelineKey {
        &self.inner.key
    }

    pub(crate) fn source_identity(&self) -> u64 {
        self.inner.source_digest
    }

    pub(crate) fn tile_emission_source(&self) -> Option<&str> {
        self.inner.tile_emission_source.as_deref()
    }
}

pub(crate) struct PipelineCache {
    context_id: ContextId,
    generation: ContextGeneration,
    invalidated: bool,
    entries: HashMap<PipelineKey, CachedPipeline>,
    pub hits: u64,
    pub misses: u64,
}

enum CachedPipeline {
    Wgpu {
        pipeline: wgpu::ComputePipeline,
        bind_layout: wgpu::BindGroupLayout,
        source_digest: u64,
        id: u64,
    },
    Synthetic {
        source_digest: u64,
        id: u64,
        mode: u32,
    },
}

impl PipelineCache {
    pub(crate) fn new(context_id: ContextId, generation: ContextGeneration) -> Self {
        Self {
            context_id,
            generation,
            invalidated: false,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn invalidate_all(&mut self) {
        self.invalidated = true;
        self.entries.clear();
    }

    fn ensure_live(
        &self,
        ctx_id: ContextId,
        generation: ContextGeneration,
    ) -> Result<(), DomainError> {
        if self.invalidated {
            return Err(gpu_lost("pipeline cache invalidated (closed/lost/reopen)"));
        }
        if ctx_id != self.context_id {
            return Err(inp(
                "pipeline handle belongs to a different context",
                "pipeline",
            ));
        }
        if generation != self.generation {
            return Err(gpu_lost("pipeline handle generation is stale"));
        }
        Ok(())
    }

    fn entry_id(entry: &CachedPipeline) -> u64 {
        match entry {
            CachedPipeline::Wgpu { id, .. } | CachedPipeline::Synthetic { id, .. } => *id,
        }
    }

    /// Resolve by pipeline **id** (not key). Same-key source rebuild must not
    /// let an old handle dispatch the new body.
    fn lookup_by_handle(
        &self,
        handle: &ComputePipelineHandle,
    ) -> Result<&CachedPipeline, DomainError> {
        self.ensure_live(handle.context_id(), handle.generation())?;
        for (key, entry) in &self.entries {
            if Self::entry_id(entry) == handle.id() {
                if key != handle.key() {
                    return Err(inp(
                        "pipeline handle key does not match cached entry",
                        "pipeline",
                    ));
                }
                return Ok(entry);
            }
        }
        Err(inp(
            "pipeline handle is stale or unknown (replaced source or never cached)",
            "pipeline",
        ))
    }
}

/// Observable cache counters for tests/diagnose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    /// Elapsed nanoseconds spent building and inserting successful cache misses
    /// over the context's lifetime, including across device reopens.
    pub successful_build_ns: u64,
}

impl GpuContext {
    pub(crate) fn pipeline_cache_arc(&self) -> Arc<Mutex<PipelineCache>> {
        Arc::clone(&self.pipeline_cache)
    }

    pub fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        self.pipeline_cache
            .lock()
            .map(|c| PipelineCacheStats {
                hits: c.hits,
                misses: c.misses,
                entries: c.entries.len(),
                successful_build_ns: self.successful_pipeline_build_ns,
            })
            .unwrap_or(PipelineCacheStats {
                hits: 0,
                misses: 0,
                entries: 0,
                successful_build_ns: self.successful_pipeline_build_ns,
            })
    }

    /// Obtain (create or cache-hit) a compute pipeline for the given source/key.
    pub fn obtain_compute_pipeline(
        &mut self,
        desc: ComputePipelineDesc,
    ) -> Result<ComputePipelineHandle, DomainError> {
        self.require_live_for_pipeline()?;
        let header = parse_shader_header(&desc.source)?;
        if !affine_bind_layout_supported(desc.bind_layout_version) {
            return Err(inp(
                format!(
                    "unsupported bind_layout_version {} (affine supports {} and {})",
                    desc.bind_layout_version,
                    AFFINE_U32_BIND_LAYOUT_VERSION,
                    AFFINE_U32_BIND_LAYOUT_VERSION_V2
                ),
                "bind_layout_version",
            ));
        }
        let digest = source_digest(&desc.source);
        let key = PipelineKey {
            shader_name: header.name.clone(),
            shader_version: header.version,
            entry_point: desc.entry_point.clone(),
            spec: desc.spec.clone().sorted(),
            bind_layout_version: desc.bind_layout_version,
        };
        let tile_emission = key.shader_name == "projection-tiles"
            && key.shader_version == 4
            && key.bind_layout_version == 2
            && key.entry_point == "emit_tile_offsets";

        let mut scope_inject = self.take_scope_inject();
        let inject_oom_meta = scope_inject
            .as_ref()
            .map(crate::diagnostics::ScopeErrorInject::oom_meta)
            .unwrap_or((None, None, None));
        let mut cache = self.pipeline_cache.lock().expect("pipeline cache");
        cache.ensure_live(self.id(), self.generation())?;

        if let Some(existing) = cache.entries.get(&key) {
            let (id, cached_digest) = match existing {
                CachedPipeline::Wgpu {
                    id, source_digest, ..
                }
                | CachedPipeline::Synthetic {
                    id, source_digest, ..
                } => (*id, *source_digest),
            };
            if cached_digest == digest {
                cache.hits = cache.hits.saturating_add(1);
                drop(cache);
                // A cache hit observes no error scope. Preserve the fault for
                // the next actual resource/dispatch scope instead of losing it.
                self.pending_scope_inject = scope_inject;
                return Ok(ComputePipelineHandle {
                    inner: Arc::new(PipelineInner {
                        context_id: self.id(),
                        generation: self.generation(),
                        id,
                        key,
                        source_digest: digest,
                        tile_emission_source: tile_emission.then(|| desc.source.into_boxed_str()),
                        cache: self.pipeline_cache_arc(),
                    }),
                });
            }
            // Digest differs: rebuild below. Keep the old entry until the new
            // pipeline is fully created so a failed replace cannot drop the
            // prior body, and old handles stay id-addressable until replace.
        }

        cache.misses = cache.misses.saturating_add(1);
        let build_started = Instant::now();
        let id = NEXT_PIPELINE_ID.fetch_add(1, Ordering::SeqCst);
        let mode = key
            .spec
            .values
            .iter()
            .find(|(n, _)| n == "MODE")
            .map(|(_, v)| *v)
            .unwrap_or(0);

        match self.backend_device_queue() {
            Some((device, _)) => {
                let module = match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    scope_inject.take(),
                    || {
                        device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(desc.label.as_str()),
                            source: wgpu::ShaderSource::Wgsl(desc.source.as_str().into()),
                        })
                    },
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        drop(cache);
                        let err = enrich_shader_error(e, &header.name);
                        return Err(self.fail_gpu(
                            err,
                            crate::diagnostics::GpuOperation::Create,
                            Some(&desc.label),
                            inject_oom_meta.0,
                            inject_oom_meta.1,
                            inject_oom_meta.2,
                        ));
                    }
                };

                // v1 and v2 share the same binding ABI; epoch is a key field only.
                let layout_label =
                    format!("spirula:gpu:bgl:affine-u32-v{}", desc.bind_layout_version);
                let pl_label = format!("spirula:gpu:pl:affine-u32-v{}", desc.bind_layout_version);
                let bind_layout = match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                            label: Some(layout_label.as_str()),
                            entries: &[
                                wgpu::BindGroupLayoutEntry {
                                    binding: 0,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Uniform,
                                        has_dynamic_offset: false,
                                        min_binding_size: std::num::NonZeroU64::new(
                                            render_uniform_bytes(&header.name, &desc.entry_point),
                                        ),
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 1,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 2,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 3,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage {
                                            read_only: !matches!(
                                                desc.entry_point.as_str(),
                                                "composite_saved"
                                                    | "composite_saved_macro"
                                                    | "native_color_pack"
                                            ) && desc.entry_point
                                                != "projection_device_metadata"
                                                && desc.entry_point
                                                    != "projection_compact_metadata"
                                                && desc.entry_point
                                                    != "projection_reduce_compact_metadata"
                                                && desc.entry_point != "scan_tile_counts"
                                                && header.name != "native-pixel-adjoint",
                                        },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 4,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage {
                                            read_only: desc.entry_point
                                                != "projection_compact_metadata"
                                                && !native_grid_vjp(
                                                    &header.name,
                                                    &desc.entry_point,
                                                ),
                                        },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 5,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 6,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 7,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer {
                                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                                        has_dynamic_offset: false,
                                        min_binding_size: None,
                                    },
                                    count: None,
                                },
                            ][..if header.name == "native-update"
                                && desc.entry_point == "native_projection_compact_adam"
                            {
                                8
                            } else if header.name == "native-update"
                                && desc.entry_point == "native_projection_adam"
                            {
                                7
                            } else if header.name == "native-update"
                                && desc.entry_point == "native_color_pack"
                            {
                                5
                            } else if matches!(
                                (header.name.as_str(), desc.entry_point.as_str()),
                                (
                                    "native-update",
                                    "native_update_device_gradients"
                                        | "native_update_device_color"
                                        | "native_update_device_geometry"
                                )
                            ) || matches!(
                                (header.name.as_str(), desc.entry_point.as_str()),
                                ("native-refinement", "accumulate")
                                    | ("projection-vjp", "parameter_vjp_compact_raster")
                                    | ("view-color", "view_color_compact_raster")
                            ) {
                                6
                            } else if matches!(
                                (header.name.as_str(), desc.entry_point.as_str()),
                                ("projection-vjp", "parameter_vjp_device_raster")
                                    | (
                                        "view-color",
                                        "view_color_device_raster" | "view_color_projected_raster"
                                    )
                            ) || matches!(
                                (
                                    header.name.as_str(),
                                    desc.entry_point.as_str(),
                                    desc.bind_layout_version
                                ),
                                ("projection-tiles", "projection_compact_metadata", 2)
                                    | ("raster-vjp", "raster_vjp_tile", 2)
                            ) || native_grid_vjp(&header.name, &desc.entry_point)
                                || matches!(
                                    (header.name.as_str(), desc.entry_point.as_str()),
                                    ("native-refinement", "pair_relocate")
                                )
                            {
                                5
                            } else if uses_resident_render_input(&header.name, &desc.entry_point)
                                || matches!(
                                    (header.name.as_str(), desc.entry_point.as_str()),
                                    ("native-refinement", "pair_growth")
                                )
                            {
                                4
                            } else {
                                3
                            }],
                        })
                    },
                ) {
                    Ok(l) => l,
                    Err(e) => {
                        drop(cache);
                        let err = enrich_shader_error(e, &header.name);
                        return Err(self.fail_gpu(
                            err,
                            crate::diagnostics::GpuOperation::Create,
                            Some(&desc.label),
                            inject_oom_meta.0,
                            inject_oom_meta.1,
                            inject_oom_meta.2,
                        ));
                    }
                };
                let pipeline_layout = match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some(pl_label.as_str()),
                            bind_group_layouts: &[Some(&bind_layout)],
                            immediate_size: 0,
                        })
                    },
                ) {
                    Ok(l) => l,
                    Err(e) => {
                        drop(cache);
                        let err = enrich_shader_error(e, &header.name);
                        return Err(self.fail_gpu(
                            err,
                            crate::diagnostics::GpuOperation::Create,
                            Some(&desc.label),
                            inject_oom_meta.0,
                            inject_oom_meta.1,
                            inject_oom_meta.2,
                        ));
                    }
                };

                let constants: Vec<(&str, f64)> = key
                    .spec
                    .values
                    .iter()
                    .map(|(n, v)| (n.as_str(), f64::from(*v)))
                    .collect();
                let pipeline = match wgpu_scoped(
                    &device,
                    crate::diagnostics::ScopeClass::Resource,
                    None,
                    || {
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(desc.label.as_str()),
                            layout: Some(&pipeline_layout),
                            module: &module,
                            entry_point: Some(desc.entry_point.as_str()),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &constants,
                                ..Default::default()
                            },
                            cache: None,
                        })
                    },
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        drop(cache);
                        let err = enrich_shader_error(e, &header.name);
                        return Err(self.fail_gpu(
                            err,
                            crate::diagnostics::GpuOperation::Create,
                            Some(&desc.label),
                            inject_oom_meta.0,
                            inject_oom_meta.1,
                            inject_oom_meta.2,
                        ));
                    }
                };

                cache.entries.insert(
                    key.clone(),
                    CachedPipeline::Wgpu {
                        pipeline,
                        bind_layout,
                        source_digest: digest,
                        id,
                    },
                );
            }
            None => {
                cache.entries.insert(
                    key.clone(),
                    CachedPipeline::Synthetic {
                        source_digest: digest,
                        id,
                        mode,
                    },
                );
            }
        }
        let build_ns = u64::try_from(build_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.successful_pipeline_build_ns =
            self.successful_pipeline_build_ns.saturating_add(build_ns);
        drop(cache);

        Ok(ComputePipelineHandle {
            inner: Arc::new(PipelineInner {
                context_id: self.id(),
                generation: self.generation(),
                id,
                key,
                source_digest: digest,
                tile_emission_source: tile_emission.then(|| desc.source.into_boxed_str()),
                cache: self.pipeline_cache_arc(),
            }),
        })
    }

    /// Convenience: obtain the embedded affine-u32 pipeline with the given MODE.
    pub fn obtain_affine_u32_pipeline(
        &mut self,
        mode: u32,
    ) -> Result<ComputePipelineHandle, DomainError> {
        self.obtain_compute_pipeline(ComputePipelineDesc {
            source: AFFINE_U32_WGSL.to_owned(),
            entry_point: AFFINE_U32_ENTRY.to_owned(),
            spec: SpecConstants::single("MODE", mode),
            bind_layout_version: AFFINE_U32_BIND_LAYOUT_VERSION,
            label: crate::resource::ResourceLabel::parse("spirula:gpu:pipeline:affine-u32")
                .expect("label"),
        })
    }

    /// Encode affine-u32 dispatch (pending until submit).
    ///
    /// `count` is the launch extent (workgroups cover `0..count`). The uniform
    /// `Params.count` is the shader write guard: only indices `i < Params.count`
    /// are written (CPU / synthetic / host agree). Buffers must be sized for the
    /// launch extent; elements beyond `Params.count` are left unchanged.
    pub fn dispatch_affine_u32(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        count: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if count == 0 {
            return Ok(());
        }
        let bytes = u64::from(count)
            .checked_mul(4)
            .ok_or_else(|| range_err("affine count*4 overflow"))?;
        check_copy_buffer_align(0, bytes)?;
        let _ = COPY_BUFFER_ALIGNMENT;

        validate_affine_aliases(params_buf, input, output)?;

        let limits = self.report().map(|r| r.device_limits);
        let max_wg = limits
            .map(|l| l.max_compute_workgroups_per_dimension)
            .unwrap_or(65535);
        let max_uniform = limits
            .map(|l| l.max_uniform_buffer_binding_size)
            .unwrap_or(64 << 10);
        let max_storage = limits
            .map(|l| l.max_storage_buffer_binding_size)
            .unwrap_or(128 << 20);
        let groups = count.div_ceil(AFFINE_U32_WORKGROUP_SIZE);
        if groups == 0 || groups > max_wg {
            return Err(range_err(format!(
                "dispatch workgroups {groups} exceeds device max_compute_workgroups_per_dimension {max_wg}"
            )));
        }
        if AFFINE_U32_PARAMS_BYTES > max_uniform {
            return Err(range_err(format!(
                "affine params bind size {AFFINE_U32_PARAMS_BYTES} exceeds max_uniform_buffer_binding_size {max_uniform}"
            )));
        }
        if bytes > max_storage {
            return Err(range_err(format!(
                "affine storage bind size {bytes} exceeds max_storage_buffer_binding_size {max_storage}"
            )));
        }

        let scope_inject = self.take_scope_inject();
        if let Some(inj) = scope_inject {
            let (req, cur, bud) = inj.oom_meta();
            // Deterministic probe on both host and synthetic — preserve typed code + bytes.
            return Err(self.fail_gpu(
                inj.into_domain_error(crate::diagnostics::ScopeClass::Resource),
                crate::diagnostics::GpuOperation::Dispatch,
                None,
                req,
                cur,
                bud,
            ));
        }
        let is_synthetic = self.backend_device_queue().is_none();
        if is_synthetic {
            return self.dispatch_affine_synthetic(pipeline, params_buf, input, output, count);
        }

        let (device, _) = self
            .backend_device_queue()
            .ok_or_else(|| gpu_lost("device missing during dispatch"))?;

        let cache = self.pipeline_cache.lock().expect("pipeline cache");
        let (gpu_pipe, bind_layout) = match cache.lookup_by_handle(pipeline)? {
            CachedPipeline::Wgpu {
                pipeline: p,
                bind_layout,
                ..
            } => (p.clone(), bind_layout.clone()),
            CachedPipeline::Synthetic { .. } => {
                return Err(inp("pipeline not in wgpu cache", "pipeline"));
            }
        };
        drop(cache);

        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(pipeline.context_id(), pipeline.generation())?;
        led.ensure_live(params_buf.context_id(), params_buf.generation())?;
        led.ensure_live(input.context_id(), input.generation())?;
        led.ensure_live(output.context_id(), output.generation())?;

        validate_affine_buffers(&led, params_buf, input, output, bytes)?;

        let params_b = led
            .wgpu_buffer(&params_buf.id())
            .ok_or_else(|| gpu_lost("params gpu missing"))?;
        let in_b = led
            .wgpu_buffer(&input.id())
            .ok_or_else(|| gpu_lost("input gpu missing"))?;
        let out_b = led
            .wgpu_buffer(&output.id())
            .ok_or_else(|| gpu_lost("output gpu missing"))?;

        let params_size = std::num::NonZeroU64::new(AFFINE_U32_PARAMS_BYTES).expect("16");
        let storage_size = std::num::NonZeroU64::new(bytes).expect("count*4");

        // Narrow ranges: bind Params as 16B and storage as count*4 so a larger
        // buffer allocation cannot exceed enabled max_*_buffer_binding_size.
        // Error-scope bind/encode/finish so validation cannot panic exit 101.
        let finished = match wgpu_scoped(
            &device,
            crate::diagnostics::ScopeClass::Resource,
            None,
            || {
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spirula:gpu:bg:affine-u32"),
                    layout: &bind_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &params_b,
                                offset: 0,
                                size: Some(params_size),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &in_b,
                                offset: 0,
                                size: Some(storage_size),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &out_b,
                                offset: 0,
                                size: Some(storage_size),
                            }),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spirula:gpu:encoder:affine-u32"),
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("spirula:gpu:compute:affine-u32"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&gpu_pipe);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
                encoder.finish()
            },
        ) {
            Ok(cmd) => cmd,
            Err(e) => {
                // No pending_commands / note_pending on failure.
                // Keep typed GPU identity (SP-GPU-004 OOM, SP-GPU-003 submit-class,
                // SP-INP-003 resource validation) — do not remap all scopes to input.
                drop(led);
                return Err(self.fail_gpu(
                    e,
                    crate::diagnostics::GpuOperation::Dispatch,
                    None,
                    None,
                    None,
                    None,
                ));
            }
        };

        led.pending_commands
            .push(crate::resource::PendingGpuCommand {
                command: finished,
                staging_id: None,
            });
        led.note_pending_buffer(params_buf.id());
        led.note_pending_buffer(input.id());
        led.note_pending_buffer(output.id());
        Ok(())
    }

    /// Encode one P4-F03 projection/count/scan/emission stage. Uses the existing
    /// 16-byte uniform + read/write storage ABI, with explicit checked ranges.
    /// Only the versioned projection-tiles shader family is admitted; synthetic
    /// contexts must not masquerade as GPU numerical evidence.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_projection_tiles(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "projection-tiles"
            || !matches!(
                (
                    pipeline.key().shader_version,
                    pipeline.key().bind_layout_version
                ),
                (1, 1) | (2..=4, 2)
            )
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "project"
                    | "scan"
                    | "emit"
                    | "projection_metadata"
                    | "projection_reduce_metadata"
                    | "scan_tile_blocks"
                    | "validate_tile_emission"
                    | "reduce_tile_verification"
            )
        {
            return Err(inp(
                "not a supported projection-tiles three-buffer pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// S06 basic RGB/YUV loss. Train owns WGSL and normalization; this
    /// boundary admits only the versioned pixels entry on the three-buffer ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_rgb_loss(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "native-rgb-loss"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || pipeline.key().entry_point != "pixels"
        {
            return Err(inp(
                "not a native-rgb-loss v1/layout1 pixels pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// Revised weighted donor selection. Train owns hash/key and stable radix
    /// WGSL; this admits only its v1/layout1 entries on the proven Params16 ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_weighted_sample(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "native-weighted-sample"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "keys" | "histogram" | "prefix" | "scatter"
            )
        {
            return Err(inp(
                "not a native-weighted-sample v1/layout1 pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// C07 resident refinement. Storage order is input, output, then read-only
    /// operands specific to the entry. Each operand retains GPU range and
    /// generation checks through the existing narrow buffer dispatcher.
    pub fn dispatch_native_refinement(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        operands: &[(&BufferHandle, u64)],
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        let expected = match key.entry_point.as_str() {
            "accumulate" => 3,
            "pair_relocate" => 2,
            "pair_growth" => 1,
            "weights" | "count_dead" | "prefix_dead" | "draw_status" | "migrate" | "reset" => 0,
            _ => return Err(inp("unsupported native-refinement entry", "pipeline")),
        };
        if key.shader_name != "native-refinement"
            || key.shader_version != 1
            || key.bind_layout_version != 1
            || operands.len() != expected
        {
            return Err(inp(
                "not a native-refinement v1/layout1 dispatch",
                "pipeline",
            ));
        }
        self.dispatch_render_buffers(
            pipeline,
            params,
            input.0,
            output.0,
            input.1,
            output.1,
            invocations,
            operands,
        )
    }

    /// S06 plain one-scale SSIM. Train owns WGSL; this admits only the
    /// versioned moments/gather entries on the three-buffer ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_ssim(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "native-ssim"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(pipeline.key().entry_point.as_str(), "moments" | "gather")
        {
            return Err(inp(
                "not a native-ssim v1/layout1 moments|gather pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// S06 blur-tolerant SSIM multipass. Train owns WGSL; admits versioned
    /// blur/moments/gather/adjoint entries with a 64-byte Params ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_ssim_bt(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "native-ssim-bt"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "blur_h"
                    | "blur_v"
                    | "embed"
                    | "moments"
                    | "gather"
                    | "gather_blur"
                    | "blur_adj_h"
                    | "blur_adj_v"
            )
        {
            return Err(inp(
                "not a native-ssim-bt v1/layout1 multipass pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    pub fn supports_sort_raster_dispatch(&self, invocations: u32) -> bool {
        self.report().is_some_and(|report| {
            folded_sort_workgroups(
                invocations.div_ceil(64),
                report.device_limits.max_compute_workgroups_per_dimension,
            )
            .is_some()
        })
    }

    /// Encode the stable-radix/raster family through the v1 binding ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sort_raster(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        let supported = matches!(
            (
                key.shader_name.as_str(),
                key.shader_version,
                key.entry_point.as_str()
            ),
            (
                "sort-raster",
                1..=3,
                "keys" | "histogram" | "prefix" | "scatter" | "ranges" | "raster"
            ) | ("sort-raster", 3, "prefix_blocks" | "ranges_in_place")
                | ("sort-radix-scatter", 1, "scatter")
        );
        if !supported || key.bind_layout_version != 1 {
            return Err(inp("not a supported sort-raster pipeline", "pipeline"));
        }
        if pipeline.key().entry_point == "prefix_blocks" && invocations > 64 {
            return Err(range_err("sort block prefix requires a single workgroup"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// Record radix rounds against alternating state buffers in one compute pass.
    pub fn dispatch_sort_radix_pass(
        &mut self,
        state: [&BufferHandle; 2],
        state_bytes: u64,
        dispatches: &[SortRadixDispatch<'_>],
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let [first, second] = state;
        let limits = self
            .report()
            .ok_or_else(|| gpu_lost("device report missing"))?
            .device_limits;
        if dispatches.is_empty()
            || dispatches.len() > 64
            || state_bytes == 0
            || !state_bytes.is_multiple_of(4)
            || state_bytes > limits.max_storage_buffer_binding_size
        {
            return Err(range_err(
                "invalid radix pass dispatch list or storage range",
            ));
        }
        if let Some(inj) = self.take_scope_inject() {
            let (requested, current, budget) = inj.oom_meta();
            return Err(self.fail_gpu(
                inj.into_domain_error(crate::diagnostics::ScopeClass::Resource),
                crate::diagnostics::GpuOperation::Dispatch,
                None,
                requested,
                current,
                budget,
            ));
        }
        let (device, _) = self
            .backend_device_queue()
            .ok_or_else(|| inp("radix compute requires a real GPU context", "context"))?;
        let timing_start = self.stage_timing.as_ref().map(|_| Instant::now());
        let cache = self.pipeline_cache.lock().expect("pipeline cache");
        let mut led = self.resource_ledger.lock().expect("ledger");
        for buffer in state {
            led.ensure_live(buffer.context_id(), buffer.generation())?;
        }
        let mut prepared = Vec::with_capacity(dispatches.len());
        for dispatch in dispatches {
            let pipeline = dispatch.pipeline;
            let key = pipeline.key();
            if key.bind_layout_version != 1
                || !matches!(
                    (
                        key.shader_name.as_str(),
                        key.shader_version,
                        key.entry_point.as_str()
                    ),
                    (
                        "sort-raster",
                        3,
                        "histogram" | "prefix" | "prefix_blocks" | "scatter"
                    ) | ("sort-radix-scatter", 1, "scatter")
                )
            {
                return Err(inp("not a supported radix pass pipeline", "pipeline"));
            }
            if key.entry_point == "prefix_blocks" && dispatch.invocations > 64 {
                return Err(range_err("sort block prefix requires a single workgroup"));
            }
            let groups = folded_sort_workgroups(
                dispatch.invocations.div_ceil(64),
                limits.max_compute_workgroups_per_dimension,
            )
            .ok_or_else(|| range_err("radix pass dispatch exceeds device limit"))?;
            validate_affine_aliases(dispatch.params, first, second)?;
            led.ensure_live(dispatch.params.context_id(), dispatch.params.generation())?;
            validate_affine_buffers(&led, dispatch.params, first, second, state_bytes)?;
            let CachedPipeline::Wgpu {
                pipeline,
                bind_layout,
                ..
            } = cache.lookup_by_handle(pipeline)?
            else {
                return Err(inp("pipeline not in wgpu cache", "pipeline"));
            };
            let params = led
                .wgpu_buffer(&dispatch.params.id())
                .ok_or_else(|| gpu_lost("radix params gpu missing"))?;
            prepared.push((pipeline, bind_layout, params, dispatch.reverse, groups));
        }
        let first_gpu = led
            .wgpu_buffer(&first.id())
            .ok_or_else(|| gpu_lost("radix state gpu missing"))?;
        let second_gpu = led
            .wgpu_buffer(&second.id())
            .ok_or_else(|| gpu_lost("radix state gpu missing"))?;
        let encoder_label =
            self.stage_encoder_label("spirula:gpu:encoder:sort-radix", "sort_radix_pass");
        let pass_label = if self.stage_timing_active() {
            encoder_label.as_ref()
        } else {
            "spirula:gpu:compute:sort-radix"
        };
        let encode = || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&encoder_label),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(pass_label),
                    timestamp_writes: self
                        .stage_timing
                        .as_ref()
                        .and_then(|capture| capture.compute_writes()),
                });
                for (pipeline, layout, params, reverse, (groups_x, groups_y)) in prepared {
                    let (input, output) = if reverse {
                        (&second_gpu, &first_gpu)
                    } else {
                        (&first_gpu, &second_gpu)
                    };
                    let buffers = [
                        (&params, AFFINE_U32_PARAMS_BYTES),
                        (input, state_bytes),
                        (output, state_bytes),
                    ];
                    let entries: [_; 3] = std::array::from_fn(|binding| {
                        let (buffer, size) = buffers[binding];
                        wgpu::BindGroupEntry {
                            binding: binding as u32,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer,
                                offset: 0,
                                size: std::num::NonZeroU64::new(size),
                            }),
                        }
                    });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("spirula:gpu:bg:sort-radix"),
                        layout,
                        entries: &entries,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
            }
            encoder.finish()
        };
        let result = wgpu_scoped(
            &device,
            crate::diagnostics::ScopeClass::Resource,
            None,
            encode,
        );
        drop(cache);
        let command = match result {
            Ok(command) => command,
            Err(error) => {
                drop(led);
                return Err(self.fail_gpu(
                    error,
                    crate::diagnostics::GpuOperation::Dispatch,
                    None,
                    None,
                    None,
                    None,
                ));
            }
        };
        led.pending_commands
            .push(crate::resource::PendingGpuCommand {
                command,
                staging_id: None,
            });
        for buffer in state {
            led.note_pending_buffer(buffer.id());
        }
        for dispatch in dispatches {
            led.note_pending_buffer(dispatch.params.id());
        }
        drop(led);
        if let (Some(start), Some(capture)) = (timing_start, &mut self.stage_timing) {
            capture.record_pass("sort_radix_pass", start);
            self.record_stage_work_count("sort_radix_dispatches", dispatches.len() as u32);
        }
        Ok(())
    }

    /// Encode the P4-F05 compositing family through the proven v1 three-buffer ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compositing(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "compositing"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "composite" | "pack_resident_colors"
            )
        {
            return Err(inp("not a compositing v1 pipeline", "pipeline"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// P4-F09 parameter VJP: the same three-buffer ABI, with a separate family.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_projection_vjp(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "projection-vjp"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || pipeline.key().entry_point != "parameter_vjp"
        {
            return Err(inp("not a projection-vjp v1 pipeline", "pipeline"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// Projection VJP with separate read-only resident model and raster inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_projection_vjp_device_raster(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        camera: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        model: (&BufferHandle, u64),
        raster: (&BufferHandle, u64),
        slots: Option<(&BufferHandle, u64)>,
        sources: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if key.shader_name != "projection-vjp"
            || key.shader_version != 1
            || key.bind_layout_version != 1
            || key.entry_point
                != if slots.is_some() {
                    "parameter_vjp_compact_raster"
                } else {
                    "parameter_vjp_device_raster"
                }
        {
            return Err(inp(
                "not a device-raster projection-vjp pipeline",
                "pipeline",
            ));
        }
        let bindings = [model, raster, slots.unwrap_or(raster)];
        self.dispatch_render_buffers(
            pipeline,
            params,
            camera.0,
            output.0,
            camera.1,
            output.1,
            sources,
            &bindings[..2 + usize::from(slots.is_some())],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_view_color_device_raster(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        model: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        visibility: (&BufferHandle, u64),
        raster: (&BufferHandle, u64),
        slots: Option<(&BufferHandle, u64)>,
        sources: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if key.shader_name != "view-color"
            || key.shader_version != 2
            || key.bind_layout_version != 1
            || !matches!(
                key.entry_point.as_str(),
                "view_color_device_raster"
                    | "view_color_projected_raster"
                    | "view_color_compact_raster"
            )
            || (key.entry_point == "view_color_compact_raster") != slots.is_some()
        {
            return Err(inp("not a device-raster view-color pipeline", "pipeline"));
        }
        let bindings = [visibility, raster, slots.unwrap_or(raster)];
        self.dispatch_render_buffers(
            pipeline,
            params,
            model.0,
            output.0,
            model.1,
            output.1,
            sources,
            &bindings[..2 + usize::from(slots.is_some())],
        )
    }

    /// Native fp32 stored SH/SB forward and VJP with a runtime coefficient stride.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_view_color(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "view-color"
            || pipeline.key().shader_version != 2
            || pipeline.key().bind_layout_version != 1
            || pipeline.key().entry_point != "view_color"
        {
            return Err(inp("not a view-color v2 pipeline", "pipeline"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// S06 multiscale pyramid downsample/upsample/mask. Train owns WGSL;
    /// admits versioned entry points on the three-buffer ABI with 64-byte Params.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_multiscale(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "native-multiscale"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "downsample_box"
                    | "downsample_masked"
                    | "downsample_mask"
                    | "upsample"
                    | "zero_masked"
            )
        {
            return Err(inp(
                "not a native-multiscale v1/layout1 pyramid pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// Native fp32 optimizer, exactly the 128-byte uniform/three-buffer ABI v1.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_update(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "native-update"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "native_update"
                    | "native_bias"
                    | "native_read_step"
                    | "native_validate_publication"
                    | "native_scatter_color"
                    | "native_scatter_projection"
                    | "native_refinement_resize"
                    | "native_refinement_split"
            )
        {
            return Err(inp("not a native-update v1 pipeline", "pipeline"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    /// P4-F10 pixel backward with portable u32 CAS accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_raster_vjp(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "raster-vjp"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(pipeline.key().entry_point.as_str(), "raster_vjp" | "clear")
        {
            return Err(inp("not a raster-vjp v1 pipeline", "pipeline"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    pub fn supports_native_level1_codec(&self, max_binding_bytes: u64, groups: u32) -> bool {
        self.backend_device_queue().is_some_and(|(device, _)| {
            let limits = device.limits();
            groups != 0
                && groups <= limits.max_compute_workgroups_per_dimension
                && max_binding_bytes <= limits.max_buffer_size
                && max_binding_bytes <= limits.max_storage_buffer_binding_size
                && limits.max_storage_buffers_per_shader_stage >= 2
                && limits.max_uniform_buffer_binding_size >= 16
                && limits.max_compute_invocations_per_workgroup >= 64
                && limits.max_compute_workgroup_size_x >= 64
                && limits.max_compute_workgroup_storage_size >= 64 * 16
        })
    }

    pub fn dispatch_native_level1_codec(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        work_items: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if key.shader_name != "native-level1-codec"
            || key.shader_version != 1
            || key.bind_layout_version != 1
            || !matches!(
                key.entry_point.as_str(),
                "pack" | "pack_geometry" | "unpack" | "validate" | "validate_refined"
            )
        {
            return Err(inp(
                "not a native-level1-codec v1/layout1 pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_three_buffer(
            pipeline, params, input.0, output.0, input.1, output.1, work_items,
        )
    }

    /// S07.2 pixel score → per-source densify accum_weight (Max/Sum/Avg).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_raster_score(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        if pipeline.key().shader_name != "raster-score"
            || pipeline.key().shader_version != 1
            || pipeline.key().bind_layout_version != 1
            || !matches!(
                pipeline.key().entry_point.as_str(),
                "raster_score" | "clear"
            )
        {
            return Err(inp("not a raster-score v1 pipeline", "pipeline"));
        }
        self.dispatch_render_three_buffer(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
        )
    }

    pub fn dispatch_native_pixel_adjoint(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: (&BufferHandle, u64),
        summary: (&BufferHandle, u64),
        gradients: (&BufferHandle, u64),
        pixels: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if key.shader_name != "native-pixel-adjoint"
            || key.shader_version != 1
            || key.bind_layout_version != 1
            || !matches!(key.entry_point.as_str(), "rgb" | "ssim" | "compact_metrics")
        {
            return Err(inp(
                "not a native-pixel-adjoint v1/layout1 pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_buffers(
            pipeline,
            params,
            input.0,
            summary.0,
            input.1,
            summary.1,
            pixels,
            &[gradients],
        )
    }

    /// `raster_vjp_tile` takes a tile count, with one workgroup per tile.
    /// Other resident render kernels take a count of individual invocations.
    pub fn dispatch_resident_render(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        additional_input: (&BufferHandle, u64),
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if !uses_resident_render_input(&key.shader_name, &key.entry_point)
            || !matches!(
                (
                    key.shader_name.as_str(),
                    key.shader_version,
                    key.bind_layout_version
                ),
                ("projection-tiles", 3 | 4, 2)
                    | ("view-color", 2, 1)
                    | ("projection-vjp", 1, 1)
                    | ("sort-raster", 2 | 3, 1)
                    | ("compositing", 1, 1)
                    | ("raster-vjp", 1, 1)
                    | ("native-loss-images", 1..=3, 1)
                    | ("native-appearance-forward", 1, 1)
                    | ("native-update", 1, 1)
            )
        {
            return Err(inp("not a supported resident render pipeline", "pipeline"));
        }
        self.dispatch_render_buffers(
            pipeline,
            params,
            input.0,
            output.0,
            input.1,
            output.1,
            invocations,
            &[additional_input],
        )
    }

    pub fn dispatch_native_appearance_grid_vjp(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        buffers: [(&BufferHandle, u64); 4],
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if !native_grid_vjp(&key.shader_name, &key.entry_point)
            || key.shader_version != 1
            || key.bind_layout_version != 1
        {
            return Err(inp("not a native appearance grid VJP pipeline", "pipeline"));
        }
        let [source, output, table, gradients] = buffers;
        self.dispatch_render_buffers(
            pipeline,
            params,
            source.0,
            output.0,
            source.1,
            output.1,
            invocations,
            &[table, gradients],
        )
    }

    /// Check the enabled device, not the adapter's advertised maximum.
    pub fn supports_native_grid_square(&self, side: u32) -> bool {
        matches!(side, 8 | 16)
            && self.backend_device_queue().is_some_and(|(device, _)| {
                let limits = device.limits();
                limits.max_compute_invocations_per_workgroup >= side * side
                    && limits.max_compute_workgroup_size_x >= side
                    && limits.max_compute_workgroup_size_y >= side
            })
    }

    pub fn supports_native_appearance_dispatch(&self, invocations: u32) -> bool {
        self.report().is_some_and(|report| {
            folded_sort_workgroups(
                invocations.div_ceil(64),
                report.device_limits.max_compute_workgroups_per_dimension,
            )
            .is_some()
        })
    }

    pub fn supports_native_update_device_color(&self, rows: u32) -> bool {
        self.backend_device_queue().is_some_and(|(device, _)| {
            let limits = device.limits();
            limits.max_compute_invocations_per_workgroup >= 256
                && limits.max_compute_workgroup_size_x >= 64
                && limits.max_compute_workgroup_size_y >= 4
                && limits.max_compute_workgroup_storage_size >= 16
                && folded_sort_workgroups(
                    rows.div_ceil(4),
                    limits.max_compute_workgroups_per_dimension,
                )
                .is_some()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compact_raster(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        input: (&BufferHandle, u64),
        output: (&BufferHandle, u64),
        retained: (&BufferHandle, u64),
        slots: (&BufferHandle, u64),
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if !matches!(
            (
                key.shader_name.as_str(),
                key.shader_version,
                key.entry_point.as_str(),
                key.bind_layout_version
            ),
            ("projection-tiles", 4, "projection_compact_metadata", 2)
                | ("raster-vjp", 1, "raster_vjp_tile", 2)
        ) {
            return Err(inp("not a compact raster pipeline", "pipeline"));
        }
        self.dispatch_render_buffers(
            pipeline,
            params,
            input.0,
            output.0,
            input.1,
            output.1,
            invocations,
            &[retained, slots],
        )
    }

    /// One workgroup per Q1 block, or one invocation per geometry row.
    pub fn dispatch_native_fusion(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        current: (&BufferHandle, u64),
        candidate: (&BufferHandle, u64),
        inputs: &[(&BufferHandle, u64)],
        items: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if key.shader_name != "native-update"
            || key.shader_version != 1
            || key.bind_layout_version != 1
            || !matches!(
                (key.entry_point.as_str(), inputs.len()),
                ("native_color_pack", 2)
                    | ("native_projection_adam", 4)
                    | ("native_projection_compact_adam", 5)
            )
        {
            return Err(inp("invalid fusion bindings", "pipeline"));
        }
        self.dispatch_render_buffers(
            pipeline,
            params,
            current.0,
            candidate.0,
            current.1,
            candidate.1,
            items,
            inputs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native_update_device_gradients(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params: &BufferHandle,
        current: (&BufferHandle, u64),
        candidate: (&BufferHandle, u64),
        inputs: [(&BufferHandle, u64); 3],
        rows: u32,
    ) -> Result<(), DomainError> {
        self.require_live_for_pipeline()?;
        let key = pipeline.key();
        if key.shader_name != "native-update"
            || key.shader_version != 1
            || key.bind_layout_version != 1
            || !matches!(
                key.entry_point.as_str(),
                "native_update_device_gradients"
                    | "native_update_device_color"
                    | "native_update_device_geometry"
            )
        {
            return Err(inp(
                "not a device-gradient native-update pipeline",
                "pipeline",
            ));
        }
        self.dispatch_render_buffers(
            pipeline,
            params,
            current.0,
            candidate.0,
            current.1,
            candidate.1,
            rows,
            &inputs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_render_three_buffer(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
    ) -> Result<(), DomainError> {
        self.dispatch_render_buffers(
            pipeline,
            params_buf,
            input,
            output,
            input_bytes,
            output_bytes,
            invocations,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_render_buffers(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        input_bytes: u64,
        output_bytes: u64,
        invocations: u32,
        metadata: &[(&BufferHandle, u64)],
    ) -> Result<(), DomainError> {
        let timing = self
            .stage_timing
            .as_ref()
            .and_then(|_| crate::timing::compute_stage(pipeline.key()))
            .map(|stage| (stage, std::time::Instant::now()));
        validate_affine_aliases(params_buf, input, output)?;
        let limits = self
            .report()
            .ok_or_else(|| gpu_lost("device report missing"))?
            .device_limits;
        if input_bytes == 0
            || output_bytes == 0
            || !input_bytes.is_multiple_of(4)
            || !output_bytes.is_multiple_of(4)
            || input_bytes > limits.max_storage_buffer_binding_size
            || output_bytes > limits.max_storage_buffer_binding_size
        {
            return Err(range_err(
                "render-three-buffer storage range exceeds device limit",
            ));
        }
        let dimension_limit = limits.max_compute_workgroups_per_dimension;
        let tile_dispatch = pipeline.key().shader_name == "raster-vjp"
            && pipeline.key().entry_point == "raster_vjp_tile";
        let color_dispatch = pipeline.key().shader_name == "native-update"
            && pipeline.key().entry_point == "native_update_device_color";
        let level1_pack = pipeline.key().shader_name == "native-level1-codec"
            && matches!(
                pipeline.key().entry_point.as_str(),
                "pack" | "pack_geometry"
            )
            || (pipeline.key().shader_name == "native-update"
                && pipeline.key().entry_point == "native_color_pack");
        let groups = if pipeline.key().shader_name == "native-appearance-forward"
            && pipeline.key().entry_point == "grid_vjp_16"
        {
            invocations.div_ceil(256)
        } else if color_dispatch {
            invocations.div_ceil(4)
        } else if tile_dispatch || level1_pack {
            invocations
        } else {
            invocations.div_ceil(64)
        };
        let sort_fold = matches!(
            (
                pipeline.key().shader_name.as_str(),
                pipeline.key().shader_version
            ),
            ("sort-raster", 2 | 3) | ("sort-radix-scatter", 1)
        ) || (pipeline.key().shader_name == "compositing"
            && pipeline.key().entry_point == "pack_resident");
        let appearance_fold = pipeline.key().shader_name == "native-appearance-forward"
            && matches!(
                pipeline.key().entry_point.as_str(),
                "forward"
                    | "replay"
                    | "grid_vjp_pixels"
                    | "grid_vjp_8"
                    | "grid_vjp_16"
                    | "ppisp_vjp_pixels"
                    | "import_loss_adjoint"
                    | "export_raster_adjoint"
                    | "appearance_adagrad"
            );
        let (groups_x, groups_y) = if sort_fold || color_dispatch || appearance_fold {
            folded_sort_workgroups(groups, dimension_limit)
        } else {
            (groups != 0 && groups <= dimension_limit).then_some((groups, 1))
        }
        .ok_or_else(|| range_err("render-three-buffer dispatch exceeds device limit"))?;
        let scope_inject = self.take_scope_inject();
        if let Some(inj) = scope_inject {
            let (req, cur, bud) = inj.oom_meta();
            // Deterministic probe on both host and synthetic — preserve typed code + bytes.
            return Err(self.fail_gpu(
                inj.into_domain_error(crate::diagnostics::ScopeClass::Resource),
                crate::diagnostics::GpuOperation::Dispatch,
                None,
                req,
                cur,
                bud,
            ));
        }
        let is_synthetic = self.backend_device_queue().is_none();
        if is_synthetic {
            return Err(inp("render compute requires a real GPU context", "context"));
        }

        let (device, _) = self
            .backend_device_queue()
            .ok_or_else(|| gpu_lost("device missing during dispatch"))?;

        let cache = self.pipeline_cache.lock().expect("pipeline cache");
        let (gpu_pipe, bind_layout) = match cache.lookup_by_handle(pipeline)? {
            CachedPipeline::Wgpu {
                pipeline: p,
                bind_layout,
                ..
            } => (p.clone(), bind_layout.clone()),
            CachedPipeline::Synthetic { .. } => {
                return Err(inp("pipeline not in wgpu cache", "pipeline"));
            }
        };
        drop(cache);

        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(pipeline.context_id(), pipeline.generation())?;
        led.ensure_live(params_buf.context_id(), params_buf.generation())?;
        led.ensure_live(input.context_id(), input.generation())?;
        led.ensure_live(output.context_id(), output.generation())?;

        validate_affine_buffers(&led, params_buf, input, output, 4)?;
        let mut metadata_bindings = [const { None }; 5];
        for (index, &(buffer, bytes)) in metadata.iter().enumerate() {
            led.ensure_live(buffer.context_id(), buffer.generation())?;
            if [params_buf.id(), input.id(), output.id()].contains(&buffer.id())
                || metadata[..index]
                    .iter()
                    .any(|(bound, _)| bound.id() == buffer.id())
            {
                return Err(inp(
                    "resident render metadata aliases a binding",
                    "metadata",
                ));
            }
            let entry = led
                .buffers
                .get(&buffer.id())
                .ok_or_else(|| inp("unknown metadata buffer", "metadata"))?;
            if !entry.usage.storage
                || bytes == 0
                || !bytes.is_multiple_of(4)
                || bytes > entry.size
                || bytes > limits.max_storage_buffer_binding_size
            {
                return Err(range_err(
                    "resident render metadata range exceeds storage bounds",
                ));
            }
            metadata_bindings[index] = Some((
                led.wgpu_buffer(&buffer.id())
                    .ok_or_else(|| gpu_lost("metadata gpu missing"))?,
                bytes,
            ));
        }
        if led.buffers[&input.id()].size < input_bytes
            || led.buffers[&output.id()].size < output_bytes
        {
            return Err(range_err("projection-tile storage range exceeds buffer"));
        }

        let params_b = led
            .wgpu_buffer(&params_buf.id())
            .ok_or_else(|| gpu_lost("params gpu missing"))?;
        let in_b = led
            .wgpu_buffer(&input.id())
            .ok_or_else(|| gpu_lost("input gpu missing"))?;
        let out_b = led
            .wgpu_buffer(&output.id())
            .ok_or_else(|| gpu_lost("output gpu missing"))?;

        let params_bytes =
            render_uniform_bytes(&pipeline.key().shader_name, &pipeline.key().entry_point);
        if led.buffers[&params_buf.id()].size < params_bytes {
            return Err(range_err("compute params buffer smaller than family ABI"));
        }
        let params_size = std::num::NonZeroU64::new(params_bytes).expect("params ABI");
        let input_size = std::num::NonZeroU64::new(input_bytes).expect("validated input bytes");
        let output_size = std::num::NonZeroU64::new(output_bytes).expect("validated output bytes");

        // Narrow ranges: bind Params at its family ABI size and storage at the
        // buffer allocation cannot exceed enabled max_*_buffer_binding_size.
        // Error-scope bind/encode/finish so validation cannot panic exit 101.
        let finished = match wgpu_scoped(
            &device,
            crate::diagnostics::ScopeClass::Resource,
            None,
            || {
                let mut entries = Vec::with_capacity(3 + metadata.len());
                entries.extend([
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params_b,
                            offset: 0,
                            size: Some(params_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &in_b,
                            offset: 0,
                            size: Some(input_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &out_b,
                            offset: 0,
                            size: Some(output_size),
                        }),
                    },
                ]);
                for (index, (buffer, bytes)) in metadata_bindings.iter().flatten().enumerate() {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 3 + index as u32,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset: 0,
                            size: std::num::NonZeroU64::new(*bytes),
                        }),
                    });
                }
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spirula:gpu:bg:render-three-buffer"),
                    layout: &bind_layout,
                    entries: &entries,
                });
                let encoder_label = self.stage_encoder_label(
                    "spirula:gpu:encoder:render-three-buffer",
                    timing.map_or("unclassified-compute", |(stage, _)| stage),
                );
                let pass_label = if self.stage_timing_active() {
                    encoder_label.as_ref()
                } else {
                    "spirula:gpu:compute:render-three-buffer"
                };
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(&encoder_label),
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(pass_label),
                        timestamp_writes: timing.and_then(|_| {
                            self.stage_timing
                                .as_ref()
                                .and_then(|capture| capture.compute_writes())
                        }),
                    });
                    pass.set_pipeline(&gpu_pipe);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                encoder.finish()
            },
        ) {
            Ok(cmd) => cmd,
            Err(e) => {
                // No pending_commands / note_pending on failure.
                // Keep typed GPU identity (SP-GPU-004 OOM, SP-GPU-003 submit-class,
                // SP-INP-003 resource validation) — do not remap all scopes to input.
                drop(led);
                return Err(self.fail_gpu(
                    e,
                    crate::diagnostics::GpuOperation::Dispatch,
                    None,
                    None,
                    None,
                    None,
                ));
            }
        };

        led.pending_commands
            .push(crate::resource::PendingGpuCommand {
                command: finished,
                staging_id: None,
            });
        led.note_pending_buffer(params_buf.id());
        led.note_pending_buffer(input.id());
        led.note_pending_buffer(output.id());
        for (buffer, _) in metadata {
            led.note_pending_buffer(buffer.id());
        }
        if let Some((stage, start)) = timing
            && let Some(capture) = &mut self.stage_timing
        {
            capture.record_pass(stage, start);
        }
        Ok(())
    }

    fn dispatch_affine_synthetic(
        &mut self,
        pipeline: &ComputePipelineHandle,
        params_buf: &BufferHandle,
        input: &BufferHandle,
        output: &BufferHandle,
        count: u32,
    ) -> Result<(), DomainError> {
        let bytes = u64::from(count) * 4;
        let cache = self.pipeline_cache.lock().expect("pipeline cache");
        let mode = match cache.lookup_by_handle(pipeline)? {
            CachedPipeline::Synthetic { mode, .. } => *mode,
            CachedPipeline::Wgpu { .. } => {
                return Err(inp("pipeline not in synthetic cache", "pipeline"));
            }
        };
        drop(cache);

        let mut led = self.resource_ledger.lock().expect("ledger");
        led.ensure_live(pipeline.context_id(), pipeline.generation())?;
        led.ensure_live(params_buf.context_id(), params_buf.generation())?;
        led.ensure_live(input.context_id(), input.generation())?;
        led.ensure_live(output.context_id(), output.generation())?;
        validate_affine_buffers(&led, params_buf, input, output, bytes)?;

        let (scale, bias, params_count) = {
            let v = match led
                .buffers
                .get(&params_buf.id())
                .and_then(|e| e.gpu.as_ref())
            {
                Some(GpuBuffer::Synthetic(v)) => v,
                _ => return Err(gpu_lost("params synthetic missing")),
            };
            if v.len() < AFFINE_U32_PARAMS_BYTES as usize {
                return Err(range_err("params synthetic too small"));
            }
            (
                u32::from_le_bytes(v[0..4].try_into().unwrap()),
                u32::from_le_bytes(v[4..8].try_into().unwrap()),
                u32::from_le_bytes(v[8..12].try_into().unwrap()),
            )
        };
        // Match WGSL: write only i < Params.count within the launch extent.
        let write_count = count.min(params_count) as usize;
        let input_words = {
            let v = match led.buffers.get(&input.id()).and_then(|e| e.gpu.as_ref()) {
                Some(GpuBuffer::Synthetic(v)) => v,
                _ => return Err(gpu_lost("input synthetic missing")),
            };
            let mut words = Vec::with_capacity(write_count);
            for i in 0..write_count {
                let o = i * 4;
                words.push(u32::from_le_bytes(v[o..o + 4].try_into().unwrap()));
            }
            words
        };
        let out_words = cpu_affine_u32(&input_words, scale, bias, mode);
        if let Some(GpuBuffer::Synthetic(v)) = led
            .buffers
            .get_mut(&output.id())
            .and_then(|e| e.gpu.as_mut())
        {
            for (i, w) in out_words.iter().enumerate() {
                let o = i * 4;
                v[o..o + 4].copy_from_slice(&w.to_le_bytes());
            }
            // Indices in [write_count, count) remain unchanged (shader guard).
        }
        led.note_pending_buffer(params_buf.id());
        led.note_pending_buffer(input.id());
        led.note_pending_buffer(output.id());
        Ok(())
    }

    fn require_live_for_pipeline(&mut self) -> Result<(), DomainError> {
        self.poll_host_lost();
        if self.status() != ContextStatus::Live {
            return Err(gpu_lost(match self.status() {
                ContextStatus::Lost => "device lost; pipelines unavailable",
                ContextStatus::Closed => "context closed; pipelines unavailable",
                ContextStatus::CreateFailed => "create failed; pipelines unavailable",
                ContextStatus::Live => "context not live; pipelines unavailable",
            }));
        }
        Ok(())
    }
}

fn validate_affine_aliases(
    params_buf: &BufferHandle,
    input: &BufferHandle,
    output: &BufferHandle,
) -> Result<(), DomainError> {
    if input.id() == output.id() {
        return Err(inp(
            "affine input and output must not alias the same buffer (STORAGE_READ vs STORAGE_READ_WRITE)",
            "buffer",
        ));
    }
    if params_buf.id() == input.id() || params_buf.id() == output.id() {
        return Err(inp(
            "affine params must not alias input/output storage buffers",
            "buffer",
        ));
    }
    Ok(())
}

fn validate_affine_buffers(
    led: &crate::resource::ResourceLedger,
    params_buf: &BufferHandle,
    input: &BufferHandle,
    output: &BufferHandle,
    bytes: u64,
) -> Result<(), DomainError> {
    let params_entry = led
        .buffers
        .get(&params_buf.id())
        .ok_or_else(|| inp("unknown params buffer", "buffer"))?;
    if !params_entry.usage.uniform {
        return Err(inp("params buffer missing uniform usage", "usage"));
    }
    if params_entry.size < AFFINE_U32_PARAMS_BYTES {
        return Err(range_err("params buffer must be at least 16 bytes"));
    }

    let in_entry = led
        .buffers
        .get(&input.id())
        .ok_or_else(|| inp("unknown input buffer", "buffer"))?;
    if !in_entry.usage.storage {
        return Err(inp("input buffer missing storage usage", "usage"));
    }
    if in_entry.size < bytes {
        return Err(range_err("input buffer smaller than count*4"));
    }

    let out_entry = led
        .buffers
        .get(&output.id())
        .ok_or_else(|| inp("unknown output buffer", "buffer"))?;
    if !out_entry.usage.storage {
        return Err(inp("output buffer missing storage usage", "usage"));
    }
    if out_entry.size < bytes {
        return Err(range_err("output buffer smaller than count*4"));
    }
    Ok(())
}

fn enrich_shader_error(err: DomainError, name: &str) -> DomainError {
    if err.code() == ErrorCode::AllocationFailed {
        return err;
    }
    let msg = err.message().to_owned();
    let line = parse_wgsl_error_line(&msg).unwrap_or(1);
    shader_err(format!("shader '{name}' compile/pipeline failed: {msg}"))
        .with_context(
            ContextKey::Path,
            if name == "native-update" {
                "crates/spirula-train/shaders/native-update.wgsl".to_owned()
            } else if matches!(
                name,
                "projection-tiles"
                    | "sort-raster"
                    | "sort-radix-scatter"
                    | "compositing"
                    | "projection-vjp"
                    | "raster-vjp"
                    | "raster-score"
                    | "view-color"
            ) {
                format!("crates/spirula-render/shaders/{name}.wgsl")
            } else {
                format!("shaders/{name}.wgsl")
            },
        )
        .expect("path once")
        .with_context(ContextKey::Line, line.to_string())
        .expect("line once")
}

fn parse_wgsl_error_line(msg: &str) -> Option<u32> {
    if let Some(i) = msg.find("line ") {
        let rest = &msg[i + 5..];
        let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(line) = n.parse::<u32>() {
            return Some(line);
        }
    }
    for token in msg.split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')') {
        let parts: Vec<&str> = token.split(':').collect();
        if parts.len() >= 2
            && let Ok(line) = parts[parts.len().saturating_sub(2)].parse::<u32>()
            && line > 0
            && line < 100_000
        {
            return Some(line);
        }
    }
    None
}
